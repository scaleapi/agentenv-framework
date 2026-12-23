"""Unit tests for InstallAgentTaskStep's workspace_dir plumbing, and what its install logs show (no I/O)."""

from __future__ import annotations

import asyncio
import json
import logging
import shlex
import uuid
from types import SimpleNamespace

import pytest

from agent_env.a2a_agent import A2AAgent
from agent_env.config.model import ModelConfig
from agent_env.providers.sandbox_providers import sandbox_provider
from agent_env.store.secret_store.local_secret_store import LocalSecretStore
from agent_env.task_step.context import DeployedSandbox, TaskStepContext
from agent_env.task_step.task_steps import install_agent as install_agent_module
from agent_env.task_step.task_steps.install_agent import (
    PROXY_PARAM,
    HostPlace,
    InstallAgentTaskStep,
    _build_param_resolvers,
)


def _resolvers(workspace_dir):
    return _build_param_resolvers(
        container_name="c", work_dir="/tmp/stage", agent_ctx_tar="/tmp/stage/ctx.tar.gz",
        a2a_port=8000, config=object(), agent_name="default-agent", workspace_dir=workspace_dir,
    )


def test_workspace_dir_resolver_returns_value_when_set():
    assert _resolvers("/repo")["workspace_dir"]() == "/repo"


def test_workspace_dir_resolver_raises_when_unset():
    # Mirrors an agent declaring required_param 'workspace_dir' without the
    # step supplying one — the execute() loop turns this KeyError into a clear
    # RuntimeError naming the param.
    with pytest.raises(KeyError, match="workspace_dir"):
        _resolvers(None)["workspace_dir"]()


def test_other_resolvers_unaffected():
    r = _resolvers(None)
    assert r["container"]() == "c"
    assert r["a2a_port"]() == "8000"
    assert "workspace_dir" in r  # always registered, even when value is None


def test_to_dict_from_dict_roundtrips_workspace_dir():
    step = InstallAgentTaskStep(
        id="s", version=None, sandbox_name="h", container_name="c",
        a2a_agent_id="claude-code-cli", agent_name="harbor_agent", workspace_dir="/repo",
    )
    restored = InstallAgentTaskStep.from_dict(step.to_dict())
    assert restored.workspace_dir == "/repo"
    assert restored.agent_name == "harbor_agent"


def test_workspace_dir_defaults_none():
    step = InstallAgentTaskStep(
        id="s", version=None, sandbox_name="h", container_name="c", a2a_agent_id="x",
    )
    assert step.workspace_dir is None
    assert step.to_dict()["workspace_dir"] is None


def test_container_resolver_raises_in_host_mode():
    resolvers = _build_param_resolvers(
        container_name=None, work_dir="/tmp/stage", agent_ctx_tar="/tmp/stage/ctx.tar.gz",
        a2a_port=8000, config=object(), agent_name="default-agent", workspace_dir=None,
    )
    with pytest.raises(KeyError, match="host-mode install"):
        resolvers["container"]()


def test_host_mode_roundtrips_without_container_name():
    step = InstallAgentTaskStep(id="s", version=None, sandbox_name="vm", a2a_agent_id="agent")
    assert step.container_name is None
    restored = InstallAgentTaskStep.from_dict(step.to_dict())
    assert restored.container_name is None
    assert restored.a2a_agent_id == "agent"


def test_a_step_naming_no_agent_builds_and_round_trips_without_one():
    step = InstallAgentTaskStep.from_dict({"id": "s", "type": "install_agent", "sandbox_name": "vm"})

    assert step.a2a_agent_id is None
    assert InstallAgentTaskStep.from_dict(step.to_dict()).a2a_agent_id is None


def test_agent_name_resolver_supplies_step_name():
    resolvers = _build_param_resolvers(
        container_name=None, work_dir="/tmp/w", agent_ctx_tar="/tmp/w/c.tgz",
        a2a_port=8000, config=object(), agent_name="solver-a", workspace_dir=None,
    )
    assert resolvers["agent_name"]() == "solver-a"


class _FakeConfig:
    def get_sandbox_litellm_api_key(self, how):
        return "config-key"

    def refuse_kept_model_key(self, values, who):
        pass

    def resolve_reference(self, value):
        return value


def test_litellm_key_resolver_prefers_per_run_override():
    r = _build_param_resolvers(
        container_name="c", work_dir="/tmp/stage", agent_ctx_tar="/tmp/stage/ctx.tar.gz",
        a2a_port=8000, config=_FakeConfig(), agent_name="default-agent", workspace_dir=None,
        litellm_api_key_override="run-key",
    )
    assert r["litellm_api_key"]() == "run-key"


def test_litellm_key_resolver_falls_back_to_config():
    r = _build_param_resolvers(
        container_name="c", work_dir="/tmp/stage", agent_ctx_tar="/tmp/stage/ctx.tar.gz",
        a2a_port=8000, config=_FakeConfig(), agent_name="default-agent", workspace_dir=None,
    )
    assert r["litellm_api_key"]() == "config-key"


def test_a2a_port_roundtrip():
    step = InstallAgentTaskStep(id="s", version=None, sandbox_name="vm", a2a_agent_id="agent", a2a_port=8010)
    assert InstallAgentTaskStep.from_dict(step.to_dict()).a2a_port == 8010
    step2 = InstallAgentTaskStep(id="s", version=None, sandbox_name="vm", a2a_agent_id="agent")
    assert InstallAgentTaskStep.from_dict(step2.to_dict()).a2a_port is None


class _InstallSandbox:
    ON_THIS_MACHINE = False
    type = "modal_vm"

    def __init__(self):
        self.scripts: list[str] = []

    def scoped_name(self, name):
        return name

    def host_port(self, port):
        return port

    async def load_docker_images(self, images):
        return None

    async def load_object_file(self, url, destination):
        return None

    async def exec_script(self, script):
        self.scripts.append(script)
        return ""


def _resolved(value):
    return lambda *args, **kwargs: asyncio.sleep(0, result=value)


@pytest.mark.asyncio
async def test_install_logs_show_the_command_template_not_the_model_key_headers_or_control_token(
    monkeypatch, caplog, local_stores,
):
    monkeypatch.setenv("LITELLM_BASE_URL", "http://localhost:4000/v1")
    monkeypatch.setenv("LITELLM_API_KEY", "sk-never-logged")
    monkeypatch.setattr(local_stores, "_model_cfg", ModelConfig(headers={"X-Bill-To": "org-never-logged"}))
    sandbox = _InstallSandbox()
    monkeypatch.setattr(sandbox_provider, "build_sandbox_provider",
                        lambda name: SimpleNamespace(get_sandbox=_resolved(sandbox)))
    image = SimpleNamespace(image_name="img", build_context_object_url="s3://bucket/ctx.tar.gz")
    monkeypatch.setattr(A2AAgent, "get", staticmethod(lambda *args: SimpleNamespace(
        id="agent-x", version=1, metadata={}, docker_image_artifact=image)))
    step = InstallAgentTaskStep(id="i", version=None, sandbox_name="vm", a2a_agent_id="agent-x", agent_name="solver")
    monkeypatch.setattr(step, "_extract_install_extension", _resolved({"params": {
        "install_commands_host": ["start --key {litellm_api_key} --headers {litellm_extra_headers}"],
        "required_params_host": ["litellm_api_key", "litellm_extra_headers"],
        "optional_params_host": ["control_token", "a-param-this-runner-doesnt-know"], "a2a_port": 8000}}))
    monkeypatch.setattr(step, "_wait_for_agent_card", _resolved({}))
    recorded: list[str] = []
    monkeypatch.setattr(step, "_register_instance", lambda agent, url, ds, card, token: recorded.append(token)
                        or SimpleNamespace(instance_id="solver-1", control_token=token))
    context = TaskStepContext(deployed_sandboxes=[DeployedSandbox(
        sandbox_name="vm", sandbox_id="sb-1", sandbox_mode="vm", sandbox_type="local",
        tunnel_urls={"8000": "http://127.0.0.1:8000"})])

    with caplog.at_level(logging.INFO, logger="agent_env.task_step.task_steps.install_agent"):
        await step.execute(context)

    [token] = recorded
    [script] = [s for s in sandbox.scripts if "start " in s]
    assert script.startswith(f"export AGENTENV_CONTROL_TOKEN={token}\nstart --key sk-never-logged --headers ")
    assert "org-never-logged" in script and context.deployed_agents[0].control_token == token
    assert context.deployed_agents[0].model_endpoint_host == "localhost:4000"
    assert "start --key {litellm_api_key} --headers {litellm_extra_headers}" in caplog.text
    assert "never-logged" not in caplog.text and token not in caplog.text


@pytest.mark.asyncio
async def test_a_per_run_key_given_by_reference_is_resolved_through_the_secret_store(monkeypatch, local_stores):
    monkeypatch.setenv("LITELLM_BASE_URL", "http://localhost:4000/v1")
    local_stores.set_secret_store(LocalSecretStore(values={"team_key": "sk-from-the-store"}, use_env=False))
    sandbox = _InstallSandbox()
    monkeypatch.setattr(sandbox_provider, "build_sandbox_provider",
                        lambda name: SimpleNamespace(get_sandbox=_resolved(sandbox)))
    image = SimpleNamespace(image_name="img", build_context_object_url="s3://bucket/ctx.tar.gz")
    monkeypatch.setattr(A2AAgent, "get", staticmethod(lambda *args: SimpleNamespace(
        id="agent-x", version=1, metadata={}, docker_image_artifact=image)))
    step = InstallAgentTaskStep(id="i", version=None, sandbox_name="vm", a2a_agent_id="agent-x", agent_name="solver")
    monkeypatch.setattr(step, "_extract_install_extension", _resolved({"params": {
        "install_commands_host": ["start --key {litellm_api_key}"],
        "required_params_host": ["litellm_api_key"], "a2a_port": 8000}}))
    monkeypatch.setattr(step, "_wait_for_agent_card", _resolved({}))
    monkeypatch.setattr(step, "_register_instance", lambda *args: SimpleNamespace(instance_id="solver-1", control_token=None))
    context = TaskStepContext(
        deployed_sandboxes=[DeployedSandbox(
            sandbox_name="vm", sandbox_id="sb-1", sandbox_mode="vm", sandbox_type="local",
            tunnel_urls={"8000": "http://127.0.0.1:8000"})],
        metadata={"user_overrides": {"litellm_api_key": "secret:team_key"}},
    )

    await step.execute(context)

    assert [s for s in sandbox.scripts if s.startswith("start ")] == ["start --key sk-from-the-store"]


def test_a_per_run_reference_is_resolved_only_when_the_install_asks_for_the_key():
    resolved = []

    class _Config(_FakeConfig):
        def resolve_reference(self, value):
            resolved.append(value)
            return "sk-resolved"

    r = _build_param_resolvers(
        container_name="c", work_dir="/tmp/stage", agent_ctx_tar="/tmp/stage/ctx.tar.gz",
        a2a_port=8000, config=_Config(), agent_name="default-agent", workspace_dir=None,
        litellm_api_key_override="secret:team_key",
    )
    assert resolved == []
    assert r["litellm_api_key"]() == "sk-resolved"
    assert resolved == ["secret:team_key"]


@pytest.mark.asyncio
async def test_a_step_naming_no_agent_installs_the_configured_default(monkeypatch, local_stores):
    asked = []

    class _Stop(Exception):
        pass

    def get(agent_id, version=None):
        asked.append(agent_id)
        raise _Stop

    monkeypatch.setattr(sandbox_provider, "build_sandbox_provider",
                        lambda name: SimpleNamespace(get_sandbox=_resolved(_InstallSandbox())))
    monkeypatch.setattr(A2AAgent, "get", staticmethod(get))
    step = InstallAgentTaskStep(id="i", version=None, sandbox_name="vm")
    context = TaskStepContext(deployed_sandboxes=[DeployedSandbox(
        sandbox_name="vm", sandbox_id="sb-1", sandbox_mode="vm", sandbox_type="local",
        tunnel_urls={"8000": "http://127.0.0.1:8000"})])

    with pytest.raises(_Stop):
        await step.execute(context)

    assert asked == [local_stores.get_default_a2a_agent_id()]


class _TrustingSandbox:
    """A sandbox that records the CA files it's given."""

    def __init__(self, on_this_machine):
        self.ON_THIS_MACHINE = on_this_machine
        self.copied, self.written = [], {}

    async def copy_trust_dir_into_container(self, trust_dir, container, destination):
        self.copied.append((trust_dir, container, destination))

    async def write_host_file(self, data, vm_path):
        self.written[vm_path] = data


@pytest.fixture
def ca(monkeypatch, tmp_path):
    trust = tmp_path / "trust"
    trust.mkdir()
    (trust / "ca.pem").write_text("ca")
    (trust / "ca-bundle.pem").write_text("bundle")
    monkeypatch.setattr(install_agent_module, "local_grant_trust", lambda: trust)
    return trust


def test_an_install_in_a_container_on_this_machine_gets_the_ca_copied_in_and_the_lines_that_find_it(ca):
    sandbox = _TrustingSandbox(on_this_machine=True)

    lines = asyncio.run(InstallAgentTaskStep._trust_lines(sandbox, "box-task", "/tmp/work"))

    assert sandbox.copied == [(ca, "box-task", "/etc/agentenv")]
    assert lines.splitlines() == ["SSL_CERT_FILE=/etc/agentenv/ca-bundle.pem",
                                  "REQUESTS_CA_BUNDLE=/etc/agentenv/ca-bundle.pem",
                                  "NODE_EXTRA_CA_CERTS=/etc/agentenv/ca.pem"]


def test_an_install_on_a_host_on_this_machine_gets_the_ca_beside_its_work_dir(ca):
    sandbox = _TrustingSandbox(on_this_machine=True)

    lines = asyncio.run(InstallAgentTaskStep._trust_lines(sandbox, None, "/tmp/work dir"))

    assert sandbox.written == {"/tmp/work dir/trust/ca-bundle.pem": b"bundle", "/tmp/work dir/trust/ca.pem": b"ca"}
    assert lines.splitlines()[-1] == "NODE_EXTRA_CA_CERTS='/tmp/work dir/trust/ca.pem'"


def test_an_install_elsewhere_or_without_a_local_ca_gets_no_lines(ca, monkeypatch):
    remote = _TrustingSandbox(on_this_machine=False)
    assert asyncio.run(InstallAgentTaskStep._trust_lines(remote, "box-task", "/tmp/work")) == ""
    monkeypatch.setattr(install_agent_module, "local_grant_trust", lambda: None)
    assert asyncio.run(InstallAgentTaskStep._trust_lines(_TrustingSandbox(True), "box-task", "/tmp/work")) == ""
    assert remote.copied == [] and remote.written == {}


def test_the_trust_lines_resolve_as_the_trust_env_param():
    resolvers = _build_param_resolvers(container_name="c", work_dir="/w", agent_ctx_tar="/w/a.tgz", a2a_port=8000,
                                       config=None, agent_name="a", trust_lines="SSL_CERT_FILE=/x\n")
    assert resolvers["trust_env"]() == "SSL_CERT_FILE=/x\n"
PROXY = "@local/agentenv-framework/agents/proxy"
CODEX_INSTALL = {"params": {"workdir_host": "/opt/agent-{agent_name}/workspace", "user_host": "agent-{agent_name}",
                            "install_commands_host": ["install codex"], "a2a_port": 8000}}
PROXY_INSTALL = {"params": {"install_commands_host": ["serve as {host_user} in {host_workdir} on {a2a_port}"],
                               "required_params_host": ["host_user", "host_workdir", "a2a_port"],
                               "install_commands": ["serve in {container} on {a2a_port}"],
                               "required_params": ["container", "a2a_port"], "a2a_port": 8000}}


def _installing_in_place(monkeypatch, *, codex=CODEX_INSTALL, sandbox=None, container_name=None):
    """An install of ``agent-x`` that the step's ``proxy`` param replaces with the proxy."""
    sandbox = sandbox or _InstallSandbox()
    monkeypatch.setattr(sandbox_provider, "build_sandbox_provider",
                        lambda name: SimpleNamespace(get_sandbox=_resolved(sandbox)))
    agents = {agent_id: SimpleNamespace(id=agent_id, version=1, metadata={}, docker_image_artifact=SimpleNamespace(
        image_name=f"{agent_id}-image", build_context_object_url=f"s3://bucket/{agent_id}.tar.gz"))
        for agent_id in ("agent-x", PROXY)}
    monkeypatch.setattr(A2AAgent, "get", staticmethod(lambda agent_id, version=None: agents[agent_id]))
    step = InstallAgentTaskStep(id="i", version=None, sandbox_name="vm", a2a_agent_id="agent-x", agent_name="solver",
                                container_name=container_name)
    cards = {"agent-x-image": codex, f"{PROXY}-image": PROXY_INSTALL}
    monkeypatch.setattr(step, "_extract_install_extension",
                        lambda sandbox, image: _resolved(cards[image.image_name])())
    monkeypatch.setattr(step, "_wait_for_agent_card", _resolved({}))
    monkeypatch.setattr(step, "_register_instance", lambda *args: SimpleNamespace(instance_id="solver-1", control_token=None))
    context = TaskStepContext(
        deployed_sandboxes=[DeployedSandbox(
            sandbox_name="vm", sandbox_id="sb-1", sandbox_mode="vm", sandbox_type="modal_vm",
            tunnel_urls={"8000": "https://vm-8000.example"})],
        metadata={"user_overrides": {"step_params": {"i": {PROXY_PARAM: PROXY}}},
                  "deployed_docker_containers": [{"container_name": "task", "sandbox_name": "vm"}]},
    )
    return step, context, sandbox


@pytest.mark.asyncio
async def test_a_proxy_is_installed_where_the_agent_it_replaces_says_it_works(monkeypatch, local_stores):
    step, context, sandbox = _installing_in_place(monkeypatch)

    await step.execute(context)

    assert [s for s in sandbox.scripts if s.startswith(("serve", "install"))] == [
        "serve as agent-solver in /opt/agent-solver/workspace on 8000"]
    assert [(agent.agent_name, agent.on_host, agent.installed_container) for agent in context.deployed_agents] == [
        ("solver", True, None)]


@pytest.mark.asyncio
async def test_a_proxy_needs_the_replaced_agent_to_say_where_it_works(monkeypatch, local_stores):
    step, context, _ = _installing_in_place(monkeypatch, codex={"params": {"install_commands_host": ["install codex"],
                                                                         "workdir_host": "/opt/agent"}})

    with pytest.raises(RuntimeError, match="needs 'workdir_host' and 'user_host'"):
        await step.execute(context)


@pytest.mark.asyncio
async def test_a_proxy_is_installed_into_the_container_the_agent_it_replaces_would_be(monkeypatch, local_stores):
    step, context, sandbox = _installing_in_place(monkeypatch, container_name="task",
                                                  codex={"params": {"install_commands": ["install codex"]}})

    await step.execute(context)

    assert [s for s in sandbox.scripts if s.startswith(("serve", "install"))] == [
        f"serve in {sandbox.scoped_name('task')} on 8000"]
    assert [(agent.agent_name, agent.on_host, agent.installed_container) for agent in context.deployed_agents] == [
        ("solver", False, sandbox.scoped_name("task"))]


@pytest.mark.asyncio
async def test_a_proxy_isnt_installed_on_a_sandbox_that_runs_on_this_machine(monkeypatch, local_stores):
    here = _InstallSandbox()
    here.ON_THIS_MACHINE = True
    step, context, _ = _installing_in_place(monkeypatch, sandbox=here)

    with pytest.raises(RuntimeError, match="runs on this machine"):
        await step.execute(context)


def test_only_an_install_in_another_agents_place_gives_its_workdir_and_user():
    with pytest.raises(KeyError, match="proxy"):
        _resolvers(None)["host_workdir"]()
    placed = _build_param_resolvers(
        container_name=None, work_dir="/tmp/w", agent_ctx_tar="/tmp/w/c.tgz", a2a_port=8000, config=object(),
        agent_name="solver", replaced=HostPlace(workdir="/opt/agent-solver/workspace", user="agent-solver"),
    )
    assert (placed["host_workdir"](), placed["host_user"]()) == ("/opt/agent-solver/workspace", "agent-solver")


class _CardSandbox:
    """Runs an agent image's card dump, answering after ``delay`` with a card offering ``INSTALL``, or failing first
    ``failures`` times; each run recorded."""

    def __init__(self, delay: float = 0, failures: int = 0):
        self.runs, self.delay, self.failures = [], delay, failures

    async def exec_with_output(self, *args):
        self.runs.append(args[-3])
        await asyncio.sleep(self.delay)
        if len(self.runs) <= self.failures:
            return 1, "", "the image's Python exited"
        return 0, json.dumps({"capabilities": {"extensions": [INSTALL]}}), ""


INSTALL = {"uri": A2AAgent.EXT_INSTALL, "params": {"a2a_port": 8000}}


def _card_image(version: int, name: str | None = None):
    return SimpleNamespace(id=f"agent-image-{uuid.uuid4().hex}" if name is None else name, version=version,
                           image_name="agent:latest")


def _card_step():
    return InstallAgentTaskStep(id="i", version=None, sandbox_name="vm", a2a_agent_id="agent-x", agent_name="solver")


@pytest.mark.asyncio
async def test_an_images_install_extension_is_read_once_for_each_version_of_its_artifact():
    """A tarball's images carry no digest, so two versions under one name differ only as versions."""
    sandbox, name = _CardSandbox(), f"agent-image-{uuid.uuid4().hex}"

    read = [await _card_step()._extract_install_extension(sandbox, _card_image(version, name)) for version in (1, 1, 2)]

    assert read == [INSTALL] * 3 and sandbox.runs == ["agent:latest", "agent:latest"]


@pytest.mark.asyncio
async def test_installs_at_once_share_one_read_of_an_images_install_extension():
    sandbox, image = _CardSandbox(delay=0.05), _card_image(1)

    read = await asyncio.gather(*(_card_step()._extract_install_extension(sandbox, image) for _ in range(8)))

    assert read == [INSTALL] * 8 and len(sandbox.runs) == 1


@pytest.mark.asyncio
async def test_a_failed_read_of_an_images_install_extension_is_made_again():
    sandbox, image = _CardSandbox(failures=1), _card_image(1)

    with pytest.raises(RuntimeError, match="the image's Python exited"):
        await _card_step()._extract_install_extension(sandbox, image)

    assert await _card_step()._extract_install_extension(sandbox, image) == INSTALL and len(sandbox.runs) == 2


class _HeadersConfig(_FakeConfig):
    def get_litellm_base_url(self):
        return "http://localhost:4000/v1"

    def get_model_headers(self, base_url):
        return {"x-litellm-tags": "useCase:agent-env"}

    get_sandbox_model_headers = get_model_headers


def test_the_agents_model_headers_are_the_steps_else_the_configured_ones():
    def headers(**kwargs):
        resolvers = _build_param_resolvers(
            container_name="c", work_dir="/w", agent_ctx_tar="/w/ctx.tar.gz", a2a_port=8000, config=_HeadersConfig(),
            agent_name="default-agent", **kwargs,
        )
        return json.loads(resolvers["litellm_extra_headers"]())

    assert headers() == {"x-litellm-tags": "useCase:agent-env"}
    assert headers(model_headers={"x-litellm-tags": "agentEnvInstanceId:run-1"}) == {
        "x-litellm-tags": "agentEnvInstanceId:run-1"}
    assert headers(model_headers={}) == {"x-litellm-tags": "useCase:agent-env"}


def test_model_headers_round_trip_and_are_left_out_when_unset():
    step = InstallAgentTaskStep(id="s", version=None, sandbox_name="vm", model_headers={"x-a": "1"})
    assert InstallAgentTaskStep.from_dict(step.to_dict()).model_headers == {"x-a": "1"}
    assert "model_headers" not in InstallAgentTaskStep(id="s", version=None, sandbox_name="vm").to_dict()
    empty = InstallAgentTaskStep(id="s", version=None, sandbox_name="vm", model_headers={})
    assert empty.model_headers is None and "model_headers" not in empty.to_dict()


@pytest.mark.parametrize("bad", [["x-a"], {"x-a": 1}, "x-a: 1"])
def test_model_headers_that_arent_header_names_to_strings_are_refused(bad):
    with pytest.raises(ValueError, match="must map header names to strings"):
        InstallAgentTaskStep(id="s", version=None, sandbox_name="vm", model_headers=bad)


@pytest.mark.parametrize(("bad", "why"), [
    ({"bad name": "v"}, "'bad name' is not an HTTP header name"),
    ({"x-a": "a\r\nx-b: b"}, "'x-a' has a value HTTP can't carry"),
    ({"x-a": "caf\u00e9"}, "'x-a' has a value HTTP can't carry"),
])
def test_model_headers_http_cant_carry_are_refused_naming_the_step(bad, why):
    with pytest.raises(ValueError, match=f"install_agent 's': `model_headers` {why}"):
        InstallAgentTaskStep(id="s", version=None, sandbox_name="vm", model_headers=bad)


def test_a_runs_model_headers_http_cant_carry_are_refused_naming_the_run():
    step = InstallAgentTaskStep(id="i", version=None, sandbox_name="vm", model_headers={"x-a": "step"})
    context = TaskStepContext(metadata={"user_overrides": {"step_params": {"i": {"model_headers": {"x-a": "a\nb"}}}}})
    with pytest.raises(ValueError, match="install_agent 'i': the run's `model_headers` 'x-a' has a value HTTP can't"):
        step._model_headers(context)


@pytest.mark.asyncio
@pytest.mark.parametrize(("step_headers", "run_headers", "sent"), [
    (None, None, {"X-Bill-To": "configured"}),
    ({"x-litellm-tags": "step"}, None, {"x-litellm-tags": "step"}),
    ({"x-litellm-tags": "step"}, {"x-litellm-tags": "run"}, {"x-litellm-tags": "run"}),
    ({}, None, {"X-Bill-To": "configured"}),
    ({"x-litellm-tags": "step"}, {}, {"x-litellm-tags": "step"}),
])
async def test_the_install_gives_its_agent_the_run_s_then_the_step_s_then_the_configured_headers(
    monkeypatch, local_stores, step_headers, run_headers, sent,
):
    monkeypatch.setenv("LITELLM_BASE_URL", "http://localhost:4000/v1")
    monkeypatch.setenv("LITELLM_API_KEY", "sk-key")
    monkeypatch.setattr(local_stores, "_model_cfg", ModelConfig(headers={"X-Bill-To": "configured"}))
    sandbox = _InstallSandbox()
    monkeypatch.setattr(sandbox_provider, "build_sandbox_provider",
                        lambda name: SimpleNamespace(get_sandbox=_resolved(sandbox)))
    image = SimpleNamespace(image_name="img", build_context_object_url="s3://bucket/ctx.tar.gz")
    monkeypatch.setattr(A2AAgent, "get", staticmethod(lambda *args: SimpleNamespace(
        id="agent-x", version=1, metadata={}, docker_image_artifact=image)))
    step = InstallAgentTaskStep(id="i", version=None, sandbox_name="vm", a2a_agent_id="agent-x",
                                agent_name="solver", model_headers=step_headers)
    monkeypatch.setattr(step, "_extract_install_extension", _resolved({"params": {
        "install_commands_host": ["start --headers {litellm_extra_headers}"],
        "required_params_host": ["litellm_extra_headers"], "a2a_port": 8000}}))
    monkeypatch.setattr(step, "_wait_for_agent_card", _resolved({}))
    monkeypatch.setattr(step, "_register_instance", lambda agent, url, ds, card, token:
                        SimpleNamespace(instance_id="solver-1", control_token=token))
    overrides = {"step_params": {"i": {"model_headers": run_headers}}} if run_headers is not None else {}
    context = TaskStepContext(
        deployed_sandboxes=[DeployedSandbox(sandbox_name="vm", sandbox_id="sb-1", sandbox_mode="vm",
                                            sandbox_type="local", tunnel_urls={"8000": "http://127.0.0.1:8000"})],
        metadata={"user_overrides": overrides})

    await step.execute(context)

    [script] = [s for s in sandbox.scripts if "start " in s]
    assert script.endswith(f"start --headers {shlex.quote(json.dumps(sent))}")
