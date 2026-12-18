"""EnvironmentServerProvider: one MCP server in its own container on any sandbox provider, with no gateway in front and no
state store, whose own card is the env card and whose record has no gateway. The container is faked; the base _run() runs for real."""

from __future__ import annotations

import asyncio
import dataclasses
import logging
import time
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

import pytest

from agent_env.artifact.artifacts.docker_image import DockerImageArtifact
from agent_env.config import get_config
from agent_env.env.env import DeployedEnv, DeployedSandboxEnv
from agent_env.env.envs.mcp_server import MCPServerEnv
from agent_env.env.gateway.constants import WELL_KNOWN_PATH
from agent_env.providers.sandbox_providers.chained_sandbox_provider import ChainedSandboxProvider
from agent_env.providers.sandbox_providers.deployed import SandboxImage, recording
from agent_env.providers.sandbox_providers.sandbox import RanImage
from agent_env.providers.env_providers import env_server_provider
from agent_env.providers.env_providers.env_provider import build_env_provider, record_class_for
from agent_env.providers.env_providers.env_gateway_provider import EnvironmentGatewayProvider
from agent_env.providers.env_providers.env_server_provider import EnvironmentServerProvider
from agent_env.providers.sandbox_providers.modal_sandbox import ModalSandboxProvider
from agent_env.providers.sandbox_providers.sandbox_provider import SandboxProvider
from agent_env.store.secret_store import LocalSecretStore

_SERVER_CARD = {"name": "slack", "additionalInterfaces": [{"url": "/custom-mcp", "transport": "mcp"}]}
_SERVER_URL = "https://mcp-slack.fake.host"
_ENV = SimpleNamespace(id="slack-bare", version=2, environment_name="slack", settings={},
                       docker_image_artifact=DockerImageArtifact(id="slack-image", description="d", image_name="mcp-slack"))


class _Container:
    type, booted_image = "fake", None

    def __init__(self, sandbox_id: str, port: int, url: str):
        self.sandbox_id, self.tunnel_urls, self.terminated = sandbox_id, {port: url}, False

    async def terminate(self) -> None:
        self.terminated = True


@pytest.mark.asyncio
async def test_a_deploy_returns_a_sandbox_record_of_the_servers_own_card_and_its_one_container():
    run = await _run_server_deploy()
    [server], record = run.created, run.result
    assert type(record) is DeployedSandboxEnv and not hasattr(record, "gateway_url")
    assert (record.env_id, record.env_version, record.env_provider_type) == ("slack-bare", 2, "server")
    assert (record.environment_card_url, record.environment_card) == (f"{_SERVER_URL}{WELL_KNOWN_PATH}", _SERVER_CARD)
    assert record.environment_card_read_at_utc is not None
    assert (record.mcp_url, record.mcp_server_name) == (f"{_SERVER_URL}/custom-mcp", "slack")  # from the card
    assert (record.sandbox_id, record.sandbox_type, record.sandbox_ids) == (server.sandbox_id, "fake", {"mcp_server": {"slack": server.sandbox_id}})
    assert run.gp.environment_sandbox("slack") is server
    run.gp._wait_for_tunnel.assert_awaited_once_with(_SERVER_URL, timeout=180)
    run.tool_names.assert_awaited_once_with(f"{_SERVER_URL}/custom-mcp")  # the card's MCP path, not the /mcp convention


@pytest.mark.asyncio
async def test_a_deploy_notes_the_image_its_server_ran_with_its_artifacts_identity():
    image = _ENV.docker_image_artifact.model_copy(update={"source_digest": "sha256:slack"})

    with recording() as noted:
        run = await _run_server_deploy(env=SimpleNamespace(**{**vars(_ENV), "docker_image_artifact": image}))

    [server] = run.created
    assert noted.images == [SandboxImage(server.sandbox_id, "slack", RanImage("mcp-slack", identity="source:sha256:slack"))]


@pytest.mark.asyncio
async def test_a_deploy_starts_only_the_server_on_sqlite_with_its_sizing():
    run = await _run_server_deploy(cpu=2.0, memory_mb=4096, attribution={"team": "t1"})
    [call] = run.calls
    assert (call["image_name"], call["port"], call["cpu"], call["memory"], call["timeout"]) == ("mcp-slack", 18765, 2.0, 4096, 60)
    assert call["attribution"] == {"team": "t1"} and "i6pn" not in call
    assert call["env"] == {"ENVIRONMENT_NAME": "slack", "MCP_HOST": "0.0.0.0", "DATABASE_URL": "sqlite:////tmp/slack.sqlite"}


@pytest.mark.asyncio
async def test_a_server_is_handed_its_settings_each_reference_resolved(monkeypatch, caplog):
    get_config().set_secret_store(LocalSecretStore({"slack-bot-token": "tk-r5k2pq"}, use_env=False))
    monkeypatch.setenv("SLACK_REGION", "eu-1")
    caplog.set_level(logging.DEBUG)
    env = MCPServerEnv(id="slack-bare", version=2, docker_image_artifact=_ENV.docker_image_artifact,
                       environment_name="slack", env_provider_type="server", secret_settings=["SLACK_BOT_TOKEN"],
                       settings={"SLACK_BOT_TOKEN": "secret:slack-bot-token", "SLACK_REGION": "env:SLACK_REGION",
                                 "SLACK_PAGE_SIZE": 50})

    run = await _run_server_deploy(env=env)

    [call] = run.calls
    assert call["env"] == {"SLACK_BOT_TOKEN": "tk-r5k2pq", "SLACK_REGION": "eu-1", "SLACK_PAGE_SIZE": "50",
                           "ENVIRONMENT_NAME": "slack", "MCP_HOST": "0.0.0.0", "DATABASE_URL": "sqlite:////tmp/slack.sqlite"}
    assert "r5k2pq" not in caplog.text


_CONTEXT_ONLY = DockerImageArtifact(id="slack-image", version=3, description="d", image_name="local/slack-0123456789ab:v3",
                                    build_context_object_url="s3://bucket/ctx.tar.gz", dockerfile_path="Dockerfile")


@pytest.mark.asyncio
async def test_a_server_whose_image_is_only_a_build_context_is_refused_before_any_container():
    run = await _run_server_deploy(env=SimpleNamespace(**{**vars(_ENV), "docker_image_artifact": _CONTEXT_ONLY}))

    assert ("Can't deploy 'slack' as a server on _FakeSandboxProvider, which runs its image by name: 'slack-image' v3 is "
            "only a build context") in str(run.result)
    assert run.calls == []


_IN_THIS_MACHINES_REGISTRY = DockerImageArtifact(id="slack-image", version=3, description="d",
                                                 image_name="localhost:5000/local/slack:v3")


@pytest.mark.asyncio
async def test_a_server_whose_image_is_in_this_machines_registry_is_refused_by_a_provider_elsewhere():
    run = await _run_server_deploy(env=SimpleNamespace(**{**vars(_ENV), "docker_image_artifact": _IN_THIS_MACHINES_REGISTRY}))

    assert ("Can't deploy 'slack' as a server on _FakeSandboxProvider, which runs its image by name: "
            "localhost:5000/local/slack:v3 is in a registry on this machine, which a sandbox elsewhere can't pull from"
            ) in str(run.result)
    assert run.calls == []


class _ModalProvider(ModalSandboxProvider):
    """Modal with its build and its container faked, recording the order they're asked for."""

    def __init__(self):
        super().__init__()
        self.steps, self.attributions = [], []

    async def prepare_image(self, image, *, attribution=None):
        self.steps.append(("prepare", image.image_name))
        self.attributions.append(attribution)

    async def create_container(self, **kwargs):
        self.steps.append(("create", kwargs["image_name"]))
        raise RuntimeError("created")


@pytest.mark.asyncio
async def test_modal_builds_a_server_whose_image_is_only_a_build_context_before_its_container():
    modal = _ModalProvider()
    await _run_server_deploy(modal, env=SimpleNamespace(**{**vars(_ENV), "docker_image_artifact": _CONTEXT_ONLY}),
                             attribution={"project_id": "0123456789abcdef01234567"})

    assert modal.steps == [("prepare", "local/slack-0123456789ab:v3"), ("create", "local/slack-0123456789ab:v3")]
    assert modal.attributions == [{"project_id": "0123456789abcdef01234567"}]


@pytest.mark.asyncio
@pytest.mark.parametrize("card, tools, error", [
    (None, ["slack_list"], "did not serve its env card at https://mcp-slack.fake.host/.well-known/agent-env.json in time; an env deployed without a gateway must serve its own card"),
    ({"name": "mail"}, ["slack_list"], "'slack' serves a card named 'mail'; an env deployed without a gateway must serve its card under its environment_name"),
    (_SERVER_CARD, [], "'slack' lists no MCP tools at"),
    (_SERVER_CARD, ["slack_send", "slack_list", "slack_send"], "'slack' lists duplicate MCP tool names at https://mcp-slack.fake.host/custom-mcp: slack_send"),
], ids=["no-card", "card-named-otherwise", "zero-tools", "duplicate-tools"])
async def test_a_deploy_that_fails_tears_the_server_down(card, tools, error):
    run = await _run_server_deploy(card=card, tools=tools)
    assert isinstance(run.result, RuntimeError) and error in str(run.result)
    assert len(run.created) == 1 and run.created[0].terminated
    assert run.gp._container_sandboxes == [] and run.gp._environment_sandboxes == {}


@pytest.mark.asyncio
async def test_a_server_whose_tunnel_hangs_fails_readiness_on_the_clock(monkeypatch):
    """Each probe attempt can hang for its own timeout, so the attempt count alone doesn't bound readiness."""
    monkeypatch.setattr(env_server_provider, "_READINESS_TIMEOUT_S", 0.05)
    run = await _run_server_deploy(wait_for_tunnel=_never_answers)
    assert isinstance(run.result, RuntimeError) and "must serve its own card" in str(run.result)
    assert run.created[0].terminated


@pytest.mark.asyncio
@pytest.mark.parametrize("tool_names, cause", [
    (lambda: _never_answers, "TimeoutError"),
    (lambda: _hangs_in_cleanup, "TimeoutError"),
    (lambda: AsyncMock(side_effect=ExceptionGroup("unhandled errors in a TaskGroup", [ConnectionError("refused")])), "ConnectionError('refused')"),
], ids=["never-answers", "hangs-in-cleanup", "transport-error"])
async def test_a_tools_list_that_fails_fails_the_deploy_readably_within_its_cap(monkeypatch, tool_names, cause):
    """The MCP client's session-closing DELETE runs in cleanup, so the cap must hold there too."""
    monkeypatch.setattr(env_server_provider, "_TOOLS_GATE_TIMEOUT_S", 0.05)
    start = time.monotonic()
    run = await _run_server_deploy(tool_names=tool_names())
    assert time.monotonic() - start < 10
    assert isinstance(run.result, RuntimeError)
    assert str(run.result).startswith(f"'slack' did not list its MCP tools at {_SERVER_URL}/custom-mcp: ") and cause in str(run.result)
    assert run.created[0].terminated


@pytest.mark.asyncio
async def test_a_chain_falls_back_past_a_member_that_fails_and_logs_both_attempts(caplog):
    caplog.set_level(logging.INFO, logger="agent_env.providers.env_providers.env_provider")
    run = await _run_server_deploy(ChainedSandboxProvider([_FakeSandboxProvider(), _FakeSandboxProvider()]), wait_for_tunnel=[None, _SERVER_CARD])
    [first, second] = run.created
    assert run.result.sandbox_id == second.sandbox_id and first.terminated and not second.terminated
    assert run.gp._container_sandboxes == [second] and run.gp.environment_sandbox("slack") is second
    lines = [m for m in caplog.messages if m.startswith("env_deploy_provider_attempt ")]
    assert len(lines) == 2 and " status=failure " in lines[0] and " status=success " in lines[1]


@pytest.mark.asyncio
async def test_a_chain_whose_members_all_fail_names_each_error():
    run = await _run_server_deploy(ChainedSandboxProvider([_FakeSandboxProvider(error=RuntimeError("no capacity")), _FakeSandboxProvider()]),
                                   card={"name": "mail"})
    assert isinstance(run.result, RuntimeError) and str(run.result).startswith("All 2 chained providers failed to deploy: ")
    assert "RuntimeError('no capacity')" in str(run.result) and "serves a card named 'mail'" in str(run.result)
    assert all(c.terminated for c in run.created)


@pytest.mark.parametrize("name, cls", [("gateway", EnvironmentGatewayProvider), ("server", EnvironmentServerProvider)])
def test_build_env_provider_builds_a_new_provider_of_the_declared_type(name, cls):
    first, second = build_env_provider(name), build_env_provider(name)
    assert type(first) is cls and first is not second


def test_build_env_provider_rejects_an_unknown_type():
    with pytest.raises(ValueError, match=r"Unknown env_provider_type: 'vm' \(expected one of \['computer', 'gateway', 'server'\]\)"):
        build_env_provider("vm")


@pytest.mark.asyncio
async def test_its_records_load_back_as_sandbox_records():
    record = (await _run_server_deploy()).result
    assert record_class_for("server") is DeployedSandboxEnv
    assert DeployedEnv.from_dict(dataclasses.asdict(record)) == record


@pytest.mark.asyncio
async def test_it_has_no_changelog_triggers_to_install():
    assert await EnvironmentServerProvider().install_changelog_triggers("slack") is None


async def _never_answers(_url: str, **_kwargs) -> list[str]:
    await asyncio.sleep(60)
    return []


async def _hangs_in_cleanup(_url: str) -> list[str]:
    try:
        await asyncio.sleep(60)
    finally:
        await asyncio.sleep(60)  # like the MCP client's session-closing DELETE, which a one-shot cancel doesn't interrupt
    return []


async def _run_server_deploy(sandbox_provider=None, *, env=_ENV, card=_SERVER_CARD, tools=("slack_list", "slack_send"), tool_names=None,
                             wait_for_tunnel=None, **deploy_kwargs) -> SimpleNamespace:
    """deploy() with the container faked: the provider, its card URL (or the error it raised), each create_container's
    kwargs, the containers they returned, and the tools/list fake."""
    gp, calls, created = EnvironmentServerProvider(), [], []
    tool_names = tool_names or AsyncMock(return_value=list(tools))

    async def fake_create_container(provider, **kwargs):
        calls.append(kwargs)
        if provider.error:
            raise provider.error
        created.append(_Container(f"sb-{kwargs['image_name']}-{len(calls)}", kwargs["port"], f"https://{kwargs['image_name']}.fake.host"))
        return created[-1]

    gp._wait_for_tunnel = AsyncMock(side_effect=wait_for_tunnel) if wait_for_tunnel else AsyncMock(return_value=card)
    with patch.object(_FakeSandboxProvider, "create_container", new=fake_create_container), \
         patch.object(env_server_provider, "_tool_names", new=tool_names):
        try:
            result = await gp.deploy(env, sandbox_provider or _FakeSandboxProvider(), ttl_seconds=60, **deploy_kwargs)
        except Exception as e:  # noqa: BLE001  the failure is the result
            result = e
    return SimpleNamespace(gp=gp, result=result, calls=calls, created=created, tool_names=tool_names)


class _FakeSandboxProvider(SandboxProvider):
    """Any sandbox provider: create_container is patched per run, and ``error`` makes it fail."""

    def __init__(self, error: Exception | None = None):
        self.error = error

    async def create_sandbox(self, **kwargs):
        raise AssertionError("the server provider starts containers, not sandboxes")
