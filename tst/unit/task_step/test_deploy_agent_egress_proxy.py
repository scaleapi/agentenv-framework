"""deploy_agent's egress_proxy: an allowlisted agent reaches the web only through the run's proxy sandbox. Its exact
tunnel host joins the agent's allowlist, the agent's proxy variables name it, and the proxy's public CA certificate is
read from the proxy's container and appended to the agent's trust files, with nothing stored."""

import asyncio
import datetime
import os
import subprocess
from dataclasses import asdict
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from cryptography import x509
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import ec
from cryptography.x509.oid import NameOID

from agent_env.a2a_agent.a2a_agent import A2AAgent, DeployedA2AAgent
from agent_env.env.env import DeployedGatewayEnv
from agent_env.task_step.context import DeployedAgent, DeployedSandbox, StepContextError, TaskStepContext
from agent_env.task_step.task_steps import egress_proxy as proxying
from agent_env.task_step.task_steps.deploy_agent import DeployAgentTaskStep

PROXY_URL = "https://px-8080.tunnel.example"
MODEL_URL = "https://models.example/v1"
ALLOW = {"mode": "allowlist", "allow_hosts": ["models.example", "pypi.org"]}
SPEC = {"sandbox_name": "proxy", "port": 8080, "container_name": "fetch", "ca_cert_path": "/app/ca/cert.pem"}


def _cert(ca: bool, key=None) -> tuple[bytes, object]:
    key = key or ec.generate_private_key(ec.SECP256R1())
    name = x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, "proxy CA")])
    now = datetime.datetime.now(datetime.UTC)
    cert = (x509.CertificateBuilder().subject_name(name).issuer_name(name).public_key(key.public_key())
            .serial_number(x509.random_serial_number()).not_valid_before(now)
            .not_valid_after(now + datetime.timedelta(days=1))
            .add_extension(x509.BasicConstraints(ca=ca, path_length=None), critical=True)
            .sign(key, hashes.SHA256()))
    return cert.public_bytes(serialization.Encoding.PEM), key


CA_PEM, CA_KEY = _cert(True)
KEY_PEM = CA_KEY.private_bytes(serialization.Encoding.PEM, serialization.PrivateFormat.PKCS8,
                               serialization.NoEncryption())


class _Sandbox:
    def __init__(self, mode: str, answers: dict[str, tuple[int, str, str]]):
        self.mode, self.answers, self.calls = mode, answers, []
        self.container_name = "agent-api"
        self.write_file_from_text = self.write_file_from_object = self.write_file_from_url = AsyncMock()

    def scoped_name(self, name: str) -> str:
        return f"run1-{name}"

    async def exec_with_output(self, *args: str) -> tuple[int, str, str]:
        self.calls.append(args)
        for needle, answer in self.answers.items():
            if needle in args:
                return answer
        return 0, "", ""


class _Run:
    def __init__(self, proxy_pem: bytes = CA_PEM):
        self.proxy = _Sandbox("vm", {"cat": (0, proxy_pem.decode(), "")})
        self.agent_box = _Sandbox("vm", {"ps": (0, "agent-api\n", "")})
        self.context = TaskStepContext()
        self.context.deployed_sandboxes.append(DeployedSandbox(
            sandbox_name="proxy", sandbox_id="sb-proxy", sandbox_mode="vm", sandbox_type="cloud",
            tunnel_urls={"8080": PROXY_URL}))
        self.agent = MagicMock(metadata={})
        self.agent.close = AsyncMock()
        self.agent.model_base_url = MagicMock(return_value=MODEL_URL)
        self.agent.deploy = AsyncMock(return_value=DeployedA2AAgent(
            agent_id="solver", agent_version=1, a2a_url="https://agent.example", sandbox_id="sb-agent",
            sandbox_type="cloud", agent_card={}, control_token="tok"))

    def provider(self):
        return SimpleNamespace(get_sandbox=AsyncMock(
            side_effect=lambda sid: {"sb-proxy": self.proxy, "sb-agent": self.agent_box}[sid]))

    async def deploy(self, overrides: dict | None = None, **step) -> TaskStepContext:
        step = DeployAgentTaskStep(id="ag", version=None, env_ids=step.pop("env_ids", []), agent_name="writer", **step)
        if overrides:
            self.context.metadata["user_overrides"] = overrides
        provider = self.provider()
        with (
            patch.object(A2AAgent, "get", return_value=self.agent),
            patch("agent_env.task_step.task_steps.deploy_agent.get_config") as get_config,
            patch("agent_env.providers.sandbox_providers.sandbox_provider.build_sandbox_provider",
                  return_value=provider),
        ):
            get_config.return_value.get_model_for_role.return_value = None
            return await step.execute(self.context)

    @property
    def kwargs(self) -> dict:
        return self.agent.deploy.await_args.kwargs


@pytest.mark.asyncio
async def test_the_agent_is_allowlisted_to_the_proxys_exact_host_and_sent_through_it():
    run = _Run()
    context = await run.deploy(network_policy=ALLOW, egress_proxy={"sandbox_name": "proxy", "port": 8080})

    policy = run.kwargs["network_policy"]
    assert policy.allow_hosts == ("models.example", "pypi.org", "px-8080.tunnel.example")
    assert not any("*" in h for h in policy.allow_hosts)
    env = run.kwargs["env_vars"]
    assert {env[k] for k in ("HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY", "http_proxy", "https_proxy")} == {PROXY_URL}
    assert env["NO_PROXY"] == env["no_proxy"] == "localhost,127.0.0.1,::1,models.example"
    assert env["NODE_USE_ENV_PROXY"] == "1"
    assert context.deployed_agents[0].egress_proxy == {"host": "px-8080.tunnel.example", "ca_sha256": None}
    assert run.proxy.calls == [] and run.agent_box.calls == []


@pytest.mark.asyncio
@pytest.mark.parametrize("policy", [None, {"mode": "allow_all"}], ids=["unset", "allow-all"])
async def test_a_policy_that_lets_everything_out_is_refused_before_anything_is_deployed(policy):
    run = _Run()
    with pytest.raises(ValueError, match="egress_proxy needs an allowlist network_policy"):
        await run.deploy(network_policy=policy, egress_proxy=SPEC)
    run.agent.deploy.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize("spec, match", [
    ({"sandbox_name": "elsewhere", "port": 8080}, "egress_proxy sandbox 'elsewhere' is not deployed"),
    ({"sandbox_name": "proxy", "port": 9090}, "egress_proxy sandbox 'proxy' exposes no port 9090"),
], ids=["no-sandbox", "port-not-exposed"])
async def test_a_proxy_the_run_does_not_serve_is_refused_before_anything_is_deployed(spec, match):
    run = _Run()
    with pytest.raises(StepContextError, match=match):
        await run.deploy(network_policy=ALLOW, egress_proxy=spec)
    run.agent.deploy.assert_not_awaited()


@pytest.mark.asyncio
async def test_the_proxys_ca_is_read_from_its_container_and_added_to_the_agents_trust_files_unstored():
    run = _Run()
    context = await run.deploy(network_policy=ALLOW, egress_proxy=SPEC)

    assert run.proxy.calls == [("sudo", "docker", "exec", "run1-fetch", "cat", "/app/ca/cert.pem")]
    (append,) = [c for c in run.agent_box.calls if "sh" in c]
    assert append[:7] == ("sudo", "docker", "exec", "-u", "0", "agent-api", "sh")
    assert CA_PEM.decode().strip() in append[-1]
    assert all(f in append[-1] for f in proxying.TRUST_FILES)
    expected = x509.load_pem_x509_certificate(CA_PEM).fingerprint(hashes.SHA256()).hex()
    assert context.deployed_agents[0].egress_proxy == {"host": "px-8080.tunnel.example", "ca_sha256": expected}
    for box in (run.proxy, run.agent_box):
        box.write_file_from_text.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize("pem, match", [
    (CA_PEM + KEY_PEM, "exactly one PEM certificate and no key"),
    (CA_PEM + _cert(True)[0], "exactly one PEM certificate and no key"),
    (_cert(False)[0], "not a CA"),
    (b"", "exactly one PEM certificate"),
], ids=["with-key", "two-certs", "leaf", "empty"])
async def test_anything_but_one_ca_certificate_is_refused_before_the_agent_is_deployed(pem, match):
    run = _Run(proxy_pem=pem)
    with pytest.raises(ValueError, match=match):
        await run.deploy(network_policy=ALLOW, egress_proxy=SPEC)
    run.agent.deploy.assert_not_awaited()
    assert run.agent_box.calls == []


def test_the_trust_script_appends_to_both_files_and_refuses_an_image_without_them(tmp_path, monkeypatch):
    files = (tmp_path / "ca.pem", tmp_path / "ca-bundle.pem")
    monkeypatch.setattr(proxying, "TRUST_FILES", tuple(str(f) for f in files))
    box = _Sandbox("container", {})
    files[0].write_text("old\n")

    async def run_script(*args):
        out = subprocess.run(list(args), capture_output=True, text=True, timeout=30)
        return out.returncode, out.stdout, out.stderr

    box.exec_with_output = run_script

    with pytest.raises(RuntimeError, match="no .*ca-bundle.pem"):
        asyncio.run(proxying.trust_ca(box, None, CA_PEM))
    assert files[0].read_text() == "old\n"
    files[1].write_text("roots\n")
    asyncio.run(proxying.trust_ca(box, None, CA_PEM))
    assert files[0].read_text() == "old\n" + CA_PEM.decode()
    assert files[1].read_text() == "roots\n" + CA_PEM.decode()


@pytest.mark.skipif(os.geteuid() == 0, reason="root writes a read-only file")
def test_the_trust_script_fails_when_an_append_fails_though_a_later_one_succeeds(tmp_path, monkeypatch):
    files = (tmp_path / "ca.pem", tmp_path / "ca-bundle.pem")
    monkeypatch.setattr(proxying, "TRUST_FILES", tuple(str(f) for f in files))
    for f in files:
        f.write_text("old\n")
    files[0].chmod(0o444)
    box = _Sandbox("container", {})

    async def run_script(*args):
        out = subprocess.run(list(args), capture_output=True, text=True, timeout=30)
        return out.returncode, out.stdout, out.stderr

    box.exec_with_output = run_script

    with pytest.raises(RuntimeError, match="could not add the proxy's CA"):
        asyncio.run(proxying.trust_ca(box, None, CA_PEM))
    assert files[1].read_text() == "old\n"


@pytest.mark.parametrize("bad, match", [
    ({"port": 8080}, "needs the sandbox_name"),
    ({"sandbox_name": "p", "port": "8080"}, "must be a port number"),
    ({"sandbox_name": "p", "port": True}, "must be a port number"),
    ({"sandbox_name": "p", "port": 8080, "ca_cert_path": "cert.pem"}, "absolute path"),
    ({"sandbox_name": "p", "port": 8080, "allow": ["x"]}, "takes no"),
])
def test_a_malformed_egress_proxy_is_refused_when_the_step_is_built(bad, match):
    with pytest.raises(ValueError, match=match):
        DeployAgentTaskStep(id="ag", version=None, egress_proxy=bad)


def test_the_step_and_the_deployed_agent_keep_the_egress_proxy_through_a_round_trip():
    step = DeployAgentTaskStep(id="ag", version=None, egress_proxy=SPEC, network_policy=ALLOW)
    assert DeployAgentTaskStep.from_dict(step.to_dict()).to_dict()["egress_proxy"] == SPEC
    agent = DeployedAgent(agent_name="w", api_url="u", egress_proxy={"host": "h", "ca_sha256": "ab"})
    assert DeployedAgent.from_dict(asdict(agent)).egress_proxy == {"host": "h", "ca_sha256": "ab"}


@pytest.mark.asyncio
async def test_a_run_override_that_lets_everything_out_is_refused_over_a_step_allowlist():
    run = _Run()
    with pytest.raises(ValueError, match="egress_proxy needs an allowlist network_policy"):
        await run.deploy(overrides={"network_policy": {"mode": "allow_all"}}, network_policy=ALLOW, egress_proxy=SPEC)
    run.agent.deploy.assert_not_awaited()


@pytest.mark.asyncio
async def test_an_agent_whose_trust_files_cannot_take_the_ca_is_closed_and_the_step_fails():
    run = _Run()
    run.agent_box.answers["sh"] = (3, "", "no /etc/agentenv/ca-bundle.pem")
    with pytest.raises(RuntimeError, match="could not add the proxy's CA"):
        await run.deploy(network_policy=ALLOW, egress_proxy=SPEC)
    run.agent.close.assert_awaited()
    assert run.context.deployed_agents == []


@pytest.mark.asyncio
@pytest.mark.parametrize("mode, read", [("vm", ("sudo", "cat", "/app/ca/cert.pem")),
                                        ("container", ("cat", "/app/ca/cert.pem"))])
async def test_a_proxy_without_a_container_has_its_ca_read_from_the_sandbox_itself(mode, read):
    run = _Run()
    run.context.deployed_sandboxes[0].sandbox_mode = mode
    await run.deploy(network_policy=ALLOW, egress_proxy={**SPEC, "container_name": None})
    assert run.proxy.calls == [read]


def test_a_ca_file_over_the_size_cap_is_refused():
    with pytest.raises(ValueError, match="exactly one PEM certificate"):
        proxying.checked_ca(CA_PEM + b"\n" * proxying.CA_MAX_BYTES)


def test_the_model_the_envs_and_the_steps_own_no_proxy_stay_direct_but_allowlisted_hosts_and_the_proxy_do_not():
    direct = proxying.direct_hosts([MODEL_URL, "https://8000-env.tunnel.example/mcp", PROXY_URL], PROXY_URL)
    env = proxying.proxy_env(PROXY_URL, direct, {"NO_PROXY": "internal.example, ", "TZ": "UTC"})
    assert env["NO_PROXY"].split(",") == ["localhost", "127.0.0.1", "::1", "models.example",
                                          "8000-env.tunnel.example", "internal.example"]


@pytest.mark.asyncio
async def test_the_envs_the_agent_is_registered_with_are_reached_without_the_proxy():
    run = _Run()
    run.context.deployed_envs.append(DeployedGatewayEnv(
        env_id="crm", env_version=1, gateway_url="https://8000-env.tunnel.example",
        mcp_url="https://8000-env.tunnel.example/mcp", sandbox_id="sb-env",
        environment_card_url="https://8000-env.tunnel.example/.well-known/agent-env.json", environment_card={}))
    await run.deploy(network_policy=ALLOW, egress_proxy={"sandbox_name": "proxy", "port": 8080}, env_ids=["crm"])
    assert "8000-env.tunnel.example" in run.kwargs["env_vars"]["NO_PROXY"].split(",")


@pytest.mark.asyncio
@pytest.mark.parametrize("name", ["HTTPS_PROXY", "https_proxy", "all_proxy", "Https_Proxy"])
async def test_a_step_that_sets_its_own_proxy_is_refused_before_anything_is_deployed(name):
    run = _Run()
    with pytest.raises(ValueError, match=rf"must not set \['{name}'\]"):
        await run.deploy(network_policy=ALLOW, egress_proxy=SPEC, env_vars={name: "http://other:3128"})
    run.agent.deploy.assert_not_awaited()


@pytest.mark.asyncio
async def test_the_model_endpoint_and_the_steps_no_proxy_stay_direct_even_when_the_allowlist_omits_them():
    run = _Run()
    await run.deploy(network_policy={"mode": "allowlist", "allow_hosts": ["pypi.org"]},
                     egress_proxy={"sandbox_name": "proxy", "port": 8080}, env_vars={"no_proxy": "internal.example"})
    env = run.kwargs["env_vars"]
    direct = env["NO_PROXY"].split(",")
    assert "models.example" in direct and "internal.example" in direct
    assert env["no_proxy"] == env["NO_PROXY"]


@pytest.mark.asyncio
async def test_a_live_env_the_agent_is_registered_with_is_reached_without_the_proxy():
    run = _Run()
    with patch("agent_env.task_step.task_steps.deploy_agent.Env.get",
               return_value=SimpleNamespace(mcp_url="https://live-env.example/mcp")):
        await run.deploy(network_policy=ALLOW, egress_proxy={"sandbox_name": "proxy", "port": 8080}, env_ids=["live"])
    assert "live-env.example" in run.kwargs["env_vars"]["NO_PROXY"].split(",")


def test_a_mixed_case_no_proxy_of_the_step_is_kept():
    assert "internal.example" in proxying.proxy_env(PROXY_URL, [], {"No_Proxy": "internal.example"})["NO_PROXY"]
