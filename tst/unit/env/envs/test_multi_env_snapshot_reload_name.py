"""The snapshot reload edits the compose file the deploy wrote: it starts the servicedb from the snapshot and leaves
every other service as deployed, whatever config names now."""

from __future__ import annotations

import shlex
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
import yaml

from agent_env.artifact import DockerImageArtifact
from agent_env.env.envs.multi_env import MultiEnv, snapshot_compose
from agent_env.env.envs.service_db import ServiceDBConfig
from agent_env.env.gateway import AGENT_ENV_GATEWAY_MCP_PORT
from agent_env.providers import EnvironmentGatewayProvider, MCPServerConfig, WebsiteConfig
from agent_env.providers.env_providers.stack_layout import DEFAULT_STACK_LAYOUT
from agent_env.providers.sandbox_providers.deployed import SandboxImage, recording
from agent_env.providers.sandbox_providers.sandbox import RanImage
from agent_env.providers.env_state import LocalPostgresStateProvider


class _Stop(Exception):
    """Abort once the gateway is waited on; the rest needs a real sandbox."""


def _deployed_compose(browser="website-browser"):
    """The compose file a deploy with a website writes, its browser named ``browser``."""
    return EnvironmentGatewayProvider().create_docker_compose(
        mcp_servers=[MCPServerConfig(image="mcp-slack", environment_name="slack"),
                     MCPServerConfig(image="browser:v1", environment_name=browser)],
        website_configs=[WebsiteConfig(backend_image="shop-be", frontend_image="shop-fe", environment_name="shop")],
        gateway_image="gateway:v38", gateway_port=AGENT_ENV_GATEWAY_MCP_PORT,
        state_provider=LocalPostgresStateProvider(service_db_config=ServiceDBConfig(
            db_web_image="db-web:v1", db_mcp_image="db-mcp:v1")),
        state_instance=LocalPostgresStateProvider.default_instance(), mcp_server_name="crm")


def _env(compose):
    env = MultiEnv(id="crm-suite", version=1, mcp_server_envs=[], name="crm")
    env.mcp_server_envs = [MagicMock(environment_name="slack")]
    env.website_envs = [MagicMock(environment_name="shop")]
    env._sandbox = MagicMock(mode="vm", load_docker_images=AsyncMock(), host_ips=("127.0.0.1",),
                             host_port=lambda port: port + 1000,
                             exec_script=AsyncMock(side_effect=lambda script, **k: compose + "\n" if script.startswith("cat ") else ""),
                             exec_with_output=AsyncMock(return_value=(0, "", "")), write_secret_file=AsyncMock())
    return env


async def _reload(env, identity=None):
    db_image = MagicMock(spec=DockerImageArtifact, image_name="snap:1", image_identity=identity)
    snapshot = MagicMock(db_image_artifact_id="snap", db_image_artifact_version=1)
    with patch("agent_env.artifact.Artifact.get", return_value=db_image), \
         patch("agent_env.env.env.Env.get", return_value=MagicMock()) as get, \
         patch("agent_env.config.get_config", return_value=MagicMock(default_service_db_env_id="db-id")), \
         patch("agent_env.providers.env_state.LocalPostgresStateProvider"), \
         patch.object(EnvironmentGatewayProvider, "_compose_up", AsyncMock()) as up, \
         patch.object(EnvironmentGatewayProvider, "_wait_for_gateway", side_effect=_Stop) as wait:
        with pytest.raises(_Stop):
            await env._load_from_snapshot(snapshot)
    return get, up, wait


def _written(env):
    (written,) = env._sandbox.write_secret_file.await_args_list
    assert written.args[1] == DEFAULT_STACK_LAYOUT.compose_file
    return written.args[0].decode().removesuffix("\n")


@pytest.mark.asyncio
@pytest.mark.parametrize("browser", ["website-browser", "browseruse-mcp"])
async def test_the_reload_starts_the_servicedb_from_the_snapshot_and_keeps_every_other_service_as_deployed(browser):
    deployed = _deployed_compose(browser)
    env = _env(deployed)

    get, _, _ = await _reload(env)

    assert _written(env) == snapshot_compose(deployed, "snap:1")  # byte for byte, with no blank line added
    before, after = yaml.safe_load(deployed)["services"], yaml.safe_load(_written(env))["services"]
    assert after["servicedb"]["image"] == "snap:1" and "volumes" not in after["servicedb"]
    assert {name: service for name, service in after.items() if name != "servicedb"} == {
        name: service for name, service in before.items() if name != "servicedb"}
    assert [call.args[0] for call in get.call_args_list] == ["db-id"]  # the store it connects to; no image is read


@pytest.mark.asyncio
async def test_the_reload_keeps_the_browsers_card_where_an_older_deploy_read_it():
    """A deploy before the browser's card moved to its MCP port read it, and proxied its REST, on the recorder's 18766,
    which the image still serves; a reload of such a deploy leaves that as it was."""
    newer = _deployed_compose("playwright-mcp")
    older = newer.replace("mcp-playwright-mcp=http://playwright-mcp:18765",
                          "mcp-playwright-mcp=http://playwright-mcp:18766")
    assert older != newer
    env = _env(older)

    await _reload(env)

    assert "mcp-playwright-mcp=http://playwright-mcp:18766" in _written(env)


@pytest.mark.asyncio
async def test_the_reload_recreates_every_service_but_the_servicedb_the_browser_included():
    env = _env(_deployed_compose("browseruse-mcp"))

    _, up, wait = await _reload(env)

    (args,) = [call.args[1] for call in up.await_args_list]
    assert set(shlex.split(args.removeprefix("--force-recreate "))) == {
        "slack", "browseruse-mcp", "shop-website-backend", "shop-website-frontend", "gateway", "pgweb", "db-mcp"}
    assert wait.call_args.args[1] == AGENT_ENV_GATEWAY_MCP_PORT + 1000


@pytest.mark.asyncio
@pytest.mark.parametrize("name", ["on", "123", "null"])
async def test_a_service_whose_name_yaml_reads_as_another_type_is_recreated_by_its_name(name):
    env = _env(_deployed_compose().replace("slack", name))

    _, up, _ = await _reload(env)

    (args,) = [call.args[1] for call in up.await_args_list]
    assert name in shlex.split(args.removeprefix("--force-recreate "))


@pytest.mark.asyncio
async def test_the_reload_writes_its_compose_over_stdin_on_no_command_line():
    env = _env(_deployed_compose().replace("  slack:\n", "  slack:\n    labels:\n      note: \"$(touch pwned) 'q' `x`\"\n", 1))

    await _reload(env)

    assert "$(touch pwned) 'q' `x`" in _written(env)
    assert not any("touch pwned" in call.args[0] for call in env._sandbox.exec_script.await_args_list)


def test_the_snapshot_servicedb_keeps_the_command_the_deploy_started_it_with():
    servicedb = yaml.safe_load(snapshot_compose(_deployed_compose(), "snap:1"))["services"]["servicedb"]
    assert servicedb["command"] == ["postgres", "-c", "max_connections=300"]


def test_a_second_reload_swaps_the_image_again():
    once = snapshot_compose(_deployed_compose(), "snap:1")
    assert yaml.safe_load(snapshot_compose(once, "snap:2"))["services"]["servicedb"]["image"] == "snap:2"


@pytest.mark.parametrize("compose, problem", [
    ("services:\n  slack:\n    image: mcp-slack\n", "names a servicedb image 0 times"),
    ("services:\n  servicedb:\n    image: a\n  servicedb:\n    image: b\n", "names a servicedb image 2 times"),
])
def test_a_compose_file_without_exactly_one_servicedb_image_is_refused(compose, problem):
    with pytest.raises(RuntimeError, match=problem):
        snapshot_compose(compose, "snap:1")


def test_a_snapshot_image_that_would_change_what_the_file_says_is_refused():
    with pytest.raises(ValueError):
        snapshot_compose(_deployed_compose(), "snap:1\n  evil:\n    image: x")


@pytest.mark.asyncio
async def test_the_reload_notes_the_snapshot_image_servicedb_runs_now_for_the_run_with_its_identity():
    """The deploy noted the image servicedb started from; a run that restores a snapshot ran another."""
    env = _env(_deployed_compose())

    with recording() as noted:
        await _reload(env, identity="source:sha256:snap")

    assert ("sudo", *DEFAULT_STACK_LAYOUT.compose_argv, "ps", "-a", "-q", "servicedb") in [
        c.args for c in env._sandbox.exec_with_output.await_args_list]
    assert noted.images == [SandboxImage(env._sandbox.sandbox_id, "servicedb",
                                         RanImage("snap:1", identity="source:sha256:snap"))]
