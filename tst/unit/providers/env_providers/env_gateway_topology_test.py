from __future__ import annotations

import asyncio
import dataclasses
from unittest.mock import AsyncMock, MagicMock

import pytest
import yaml

from agent_env.env.envs.mcp_server import MCPServerEnv
from agent_env.env.envs.multi_env import MultiEnv
from agent_env.env.envs.service_db import ServiceDBConfig
from agent_env.providers.env_providers import env_gateway_provider
from agent_env.providers.env_providers.env_gateway_provider import (
    EnvironmentGatewayProvider,
    MCPServerConfig,
    WebsiteConfig,
)
from agent_env.providers.env_state import LocalPostgresStateProvider
from tst.util.sandbox_providers import mock_provider

ISOLATED = {"segments": {"env": ["@servers", "-shell", "@sites", "@db", "@sidecars"], "dev": ["shell", "github"]}}


def _compose(topology: dict | None, *, sites: bool = False, browser: bool = False) -> dict:
    provider = EnvironmentGatewayProvider()
    provider._topology = topology
    servers = [MCPServerConfig(image=f"mcp-{name}", environment_name=name) for name in ("slack", "github", "shell")]
    if browser:
        servers.append(MCPServerConfig(image="browser", environment_name="playwright-mcp", networks=("website-network",)))
    websites = [WebsiteConfig(backend_image="shop-be", frontend_image="shop-fe", environment_name="shop")] if sites else None
    return yaml.safe_load(provider.create_docker_compose(
        mcp_servers=servers, website_configs=websites,
        state_provider=LocalPostgresStateProvider(service_db_config=ServiceDBConfig(db_web_image="pgweb", db_mcp_image="db-mcp")),
        state_instance=LocalPostgresStateProvider.default_instance(),
    ))


def _environment(service: dict) -> dict[str, str]:
    return dict(line.split("=", 1) for line in service["environment"])


def test_a_segment_keeps_a_server_to_the_gateway_and_the_server_it_names():
    compose = _compose(ISOLATED)
    services = compose["services"]
    assert list(compose["networks"]) == ["env-network", "dev-segment"]
    assert services["shell"]["networks"] == ["dev-segment"]
    assert services["github"]["networks"] == ["env-network", "dev-segment"]
    assert services["slack"]["networks"] == ["env-network"]
    assert services["gateway"]["networks"] == ["env-network", "dev-segment"]
    assert {services[name]["networks"][0] for name in ("servicedb", "pgweb", "db-mcp")} == {"env-network"}


def test_a_server_off_the_databases_segment_gets_no_database():
    services = _compose(ISOLATED)["services"]
    assert "DATABASE_URL" not in _environment(services["shell"]) and "depends_on" not in services["shell"]
    assert "DATABASE_URL" in _environment(services["github"])
    assert "shell" in services["gateway"]["depends_on"]


def test_the_database_joins_every_segment_that_names_it():
    compose = _compose({"segments": {"env": ["@servers", "-shell", "@db"], "tools": ["shell", "@db"]}})
    for name in ("servicedb", "pgweb", "db-mcp"):
        assert compose["services"][name]["networks"] == ["env-network", "tools-segment"]
    assert "DATABASE_URL" in _environment(compose["services"]["shell"])


def test_a_site_off_the_databases_segment_gets_no_database_and_its_frontend_still_reaches_its_backend():
    compose = _compose({"segments": {"env": ["@servers", "@db"], "web": ["shell", "@sites"]}}, sites=True)
    backend, frontend = compose["services"]["shop-website-backend"], compose["services"]["shop-website-frontend"]
    assert "DATABASE_URL" not in _environment(backend) and "depends_on" not in backend
    assert frontend["networks"] == ["web-segment", "shop-site"] and backend["networks"] == ["shop-site"]


def test_the_browsers_segment_stays_as_it_was_beside_a_named_one():
    compose = _compose(ISOLATED, sites=True, browser=True)
    assert list(compose["networks"]) == ["env-network", "website-network", "dev-segment"]
    assert compose["services"]["playwright-mcp"]["networks"] == ["website-network"]
    assert compose["services"]["shop-website-frontend"]["networks"] == ["env-network", "website-network"]


def test_a_gateway_fronts_a_multi_env_with_the_topology_it_declares():
    def server(name):
        return MCPServerEnv(id=f"mcp-{name}", version=1, docker_image_artifact=MagicMock(image_name=f"mcp-{name}"),
                            environment_name=name)

    env = MultiEnv(id="dev-world", version=1, mcp_server_envs=[server("shell"), server("github")], topology=ISOLATED)
    assert env_gateway_provider._gateway_topology(env).segments == ISOLATED
    assert env_gateway_provider._gateway_topology(server("shell")).segments is None


def test_a_deploy_in_containers_refuses_segments_before_it_acquires_state(monkeypatch):
    env = MultiEnv(id="dev-world", version=1, mcp_server_envs=[_server("shell"), _server("github")], topology=ISOLATED)
    acquired = MagicMock()
    monkeypatch.setattr("agent_env.providers.env_state.acquire_state_for_deploy", acquired)
    containers_only = mock_provider(SUPPORTED_SANDBOX_MODES=("container",), PRIVATE_NETWORK=True)
    assert EnvironmentGatewayProvider.sandbox_problem(containers_only, websites=False) is None
    assert "doesn't support the segments" in EnvironmentGatewayProvider.sandbox_problem(
        containers_only, websites=False, segments=True)
    with pytest.raises(ValueError, match="doesn't support the segments the env's topology sets"):
        asyncio.run(EnvironmentGatewayProvider().deploy(env, containers_only))
    acquired.assert_not_called()


SPLIT_DB = {"segments": {"env": ["@servers", "-shell"], "data": ["shell", "@db"]}}


class _OldStore(LocalPostgresStateProvider):
    """A store written before segments: its render takes no ``networks``."""

    def render_compose_containers(self, environment_names, *, instance, host_port=None, host_ips=None):
        return ["  servicedb:", "    image: postgres:16"]


def _compose_on(store, topology):
    provider = EnvironmentGatewayProvider()
    provider._topology = topology
    servers = [MCPServerConfig(image="mcp-shell", environment_name="shell"),
               MCPServerConfig(image="mcp-github", environment_name="github")]
    return provider.create_docker_compose(mcp_servers=servers, state_provider=store, state_instance=store.default_instance())


def test_a_store_that_cant_take_the_segments_networks_is_named_when_they_move_its_containers():
    with pytest.raises(ValueError, match="State store _OldStore can't place its containers in the segments"):
        _compose_on(_OldStore(service_db_config=ServiceDBConfig(db_web_image=None, db_mcp_image=None)), SPLIT_DB)


def test_such_a_store_still_renders_segments_that_leave_the_database_where_it_was():
    compose = yaml.safe_load(_compose_on(_OldStore(service_db_config=ServiceDBConfig(db_web_image=None, db_mcp_image=None)), ISOLATED))
    assert compose["services"]["shell"]["networks"] == ["dev-segment"]
    assert compose["services"]["servicedb"] == {"image": "postgres:16"}


def test_a_chain_never_tries_a_link_that_cant_keep_segments(monkeypatch):
    env = MultiEnv(id="dev-world", version=1, mcp_server_envs=[_server("shell"), _server("github")], topology=ISOLATED)
    launched = []
    monkeypatch.setattr("agent_env.providers.env_state.acquire_state_for_deploy", AsyncMock(return_value=MagicMock(state_type="external")))

    async def launch(self, sandbox_provider, *args, **kwargs):
        launched.append(sandbox_provider.links)
        raise RuntimeError("launched")

    monkeypatch.setattr(EnvironmentGatewayProvider, "_launch", launch)
    containers, vms = mock_provider(SUPPORTED_SANDBOX_MODES=("container",), PRIVATE_NETWORK=True), mock_provider()
    chain = mock_provider(SUPPORTED_SANDBOX_MODES=("container",))
    chain.links = (containers, vms)
    with pytest.raises(RuntimeError, match="launched"):
        asyncio.run(EnvironmentGatewayProvider().deploy(env, chain))
    assert launched == [(vms,)]


def test_segments_deploy_on_a_chain_when_one_of_its_links_creates_vms(monkeypatch):
    env = MultiEnv(id="dev-world", version=1, mcp_server_envs=[_server("shell"), _server("github")], topology=ISOLATED)
    monkeypatch.setattr("agent_env.providers.env_state.acquire_state_for_deploy", MagicMock(side_effect=RuntimeError("acquired")))
    chain = mock_provider(SUPPORTED_SANDBOX_MODES=("container",))
    chain.links = (mock_provider(SUPPORTED_SANDBOX_MODES=("container",), PRIVATE_NETWORK=True), mock_provider())
    with pytest.raises(RuntimeError, match="acquired"):
        asyncio.run(EnvironmentGatewayProvider().deploy(env, chain))


def _server(name):
    return MCPServerEnv(id=f"mcp-{name}", version=1, docker_image_artifact=MagicMock(image_name=f"mcp-{name}"),
                        environment_name=name)


def test_a_deploy_refuses_a_segment_that_names_no_container_of_its_stack_before_any_sandbox(monkeypatch):
    env = MultiEnv(id="dev-world", version=1, mcp_server_envs=[_server("shell"), _server("github")], topology=ISOLATED)
    env.topology = {"segments": {"dev": ["shell", "gitlab"]}}
    acquired = MagicMock()
    monkeypatch.setattr("agent_env.providers.env_state.acquire_state_for_deploy", acquired)
    with pytest.raises(ValueError, match="Can't deploy 'dev-world' behind a gateway: .*no server or site named 'gitlab'"):
        asyncio.run(EnvironmentGatewayProvider().deploy(env, mock_provider()))
    acquired.assert_not_called()


def test_a_deploy_refuses_a_segment_for_a_browser_that_runs_on_a_sandbox_of_its_own():
    stack = env_gateway_provider._gateway_topology(
        MultiEnv(id="dev-world", version=1, mcp_server_envs=[_server("shell")]))
    stack = dataclasses.replace(stack, segments={"segments": {"sites": ["@browser", "@sites"], "dev": ["shell"]}})
    assert env_gateway_provider._segment_problems(stack) == []
    assert env_gateway_provider._segment_problems(dataclasses.replace(stack, browser_on_own_sandbox=True)) == [
        "topology.segments.sites: @browser names the website browser, which runs on a sandbox of its own here and "
        "joins no segment"]


def test_a_store_whose_healthcheck_cant_take_the_networks_is_named_too():
    class OldHealthcheck(LocalPostgresStateProvider):
        def render_healthcheck_service(self, environment_names, *, instance=None):
            return ["  servicedb:", "    image: postgres:16"]

        def render_sidecar_containers(self, environment_names, *, host_port=None, host_ips=None, networks=()):
            return []

    with pytest.raises(ValueError, match="State store OldHealthcheck can't place its containers in the segments"):
        _compose_on(OldHealthcheck(service_db_config=ServiceDBConfig(db_web_image=None, db_mcp_image=None)), SPLIT_DB)


def test_a_server_config_still_takes_the_networks_it_took_before_segments():
    assert MCPServerConfig("mcp-shell", "shell", None, ("env-network",), {"a": 1}, ("token",)).settings == {"a": 1}
    assert MCPServerConfig(image="browser", environment_name="playwright-mcp", networks=["website-network"]).is_website_browser
    with pytest.raises(ValueError, match="the env's topology places a server in any other network"):
        MCPServerConfig(image="mcp-shell", environment_name="shell", networks=("env-network", "website-network"))
