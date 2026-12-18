"""A multi env declares which of its gateway's containers reach which, as named segments: it keeps the topology through
a save and an env.toml, refuses one that names what it doesn't hold, and deploys it only through a provider that can
keep it. An MCP server env and a website env take no topology."""

from __future__ import annotations

from unittest.mock import MagicMock, patch

import pytest
from click.testing import CliRunner

from agent_env.cli import cli
from agent_env.env.envs._deployment import deploy_refusal
from agent_env.env.envs.mcp_server import MCPServerEnv
from agent_env.env.envs.multi_env import MultiEnv
from agent_env.env.envs.website import WebsiteEnv
from agent_env.providers.env_providers.env_gateway_provider import EnvironmentGatewayProvider
from agent_env.providers.env_providers.env_provider import EnvironmentProvider
from agent_env.providers.env_providers.env_server_provider import EnvironmentServerProvider

ISOLATED = {"segments": {"env": ["@servers", "-shell", "@sites", "@db", "@sidecars"], "dev": ["shell", "github"]}}


def _server(name: str) -> MCPServerEnv:
    return MCPServerEnv(id=f"mcp-{name}", version=1, docker_image_artifact=MagicMock(image_name=f"mcp-{name}"),
                        environment_name=name)


def _multi(topology=None, **kwargs) -> MultiEnv:
    return MultiEnv(id="dev-world", version=1, mcp_server_envs=[_server("shell"), _server("github")],
                    topology=topology, **kwargs)


def test_a_multi_env_keeps_its_topology_through_a_save():
    saved = _multi(ISOLATED).to_dict()
    assert saved["topology"] == ISOLATED
    with patch("agent_env.env.envs.multi_env.Env.get", side_effect=lambda id, version=None: _server(id.removeprefix("mcp-"))):
        assert MultiEnv.from_dict(saved).topology == ISOLATED


@pytest.mark.parametrize("empty", [None, {}, {"segments": {}}])
def test_a_multi_env_that_names_no_segment_saves_no_topology(empty):
    env = _multi(empty)
    assert env.topology is None and "topology" not in env.to_dict()


@pytest.mark.parametrize("topology, problem", [
    ({"segments": {"dev": ["shell", "gitlab"]}}, "topology.segments.dev: the env has no server or site named 'gitlab'"),
    ({"segments": {"dev": ["shell", "gateway"]}}, "the gateway is in every segment, so leave it out"),
    ({"edges": [["shell", "github"]]}, "topology takes segments only, not 'edges'"),
])
def test_a_multi_env_refuses_a_topology_that_cant_place_its_children(topology, problem):
    with pytest.raises(ValueError, match=problem):
        _multi(topology)


def test_only_a_provider_that_keeps_a_topology_deploys_an_env_that_names_one():
    class Pods(EnvironmentProvider):
        type = "pods"

        async def deploy(self, env, sandbox_provider, **options): ...

        async def close(self): ...

    env = _multi(ISOLATED)
    assert deploy_refusal(env, EnvironmentGatewayProvider, {}) is None
    assert deploy_refusal(_multi(), Pods, {}) is None
    assert "can't keep an env's containers to the segments its topology names" in deploy_refusal(env, Pods, {})
    assert not EnvironmentServerProvider.supports_topology


@pytest.mark.parametrize("env_class", [MCPServerEnv, WebsiteEnv])
def test_a_server_or_website_env_takes_no_topology(env_class):
    assert "topology" not in env_class.toml_keys and "topology" in MultiEnv.toml_keys


def test_env_multi_put_takes_segments():
    server = MagicMock(type="mcp_server", id="shell", version=3)
    with patch("agent_env.cli.env.multi.Env.get", return_value=server), \
            patch("agent_env.cli.env.multi.detect_base_metadata", return_value={}), \
            patch("agent_env.cli.env.multi.MultiEnv") as multi_env:
        multi_env.return_value.save_refusal.return_value = None
        multi_env.put.return_value = MagicMock(id="dev-world", version=1)
        result = CliRunner().invoke(cli, ["env", "multi", "put", "--id", "dev-world", "--mcp-server", "shell",
                                          "--segment", "env=@servers,-shell,@db", "--segment", "dev=shell, github"])
    assert result.exit_code == 0, result.output
    assert multi_env.put.call_args.kwargs["topology"] == {"segments": {"env": ["@servers", "-shell", "@db"],
                                                                       "dev": ["shell", "github"]}}


@pytest.mark.parametrize("segment", ["dev", "=shell"])
def test_env_multi_put_refuses_a_segment_it_cant_read(segment):
    with patch("agent_env.cli.env.multi.Env.get", return_value=MagicMock(type="mcp_server")):
        result = CliRunner().invoke(cli, ["env", "multi", "put", "--id", "x", "--mcp-server", "shell", "--segment", segment])
    assert result.exit_code == 1 and "Invalid --segment" in result.output
