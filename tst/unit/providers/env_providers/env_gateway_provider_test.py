"""Unit tests for EnvironmentGatewayProvider container-mode deploy."""

from __future__ import annotations

import asyncio
import contextlib
import dataclasses
import json
import logging
import re
import socket
import subprocess
from datetime import datetime
from types import SimpleNamespace

from unittest.mock import AsyncMock, MagicMock, patch

import httpx
from starlette.testclient import TestClient
import pytest
import uvicorn
import yaml
from agentenv_protocol.website import SESSION_SECRET_ENV, WebsiteReadiness
from mcp.server.fastmcp import FastMCP
from pytest_socket import enable_socket

from agent_env.artifact.artifacts.docker_image import DockerImageArtifact
from agent_env.env.env import DeployedEnv, DeployedGatewayEnv, _mcp_url
from agent_env.providers.env_providers.stack_layout import DEFAULT_STACK_LAYOUT, StackLayout
from agent_env.env.envs.mcp_server import MCPServerEnv
from agent_env.env.envs.multi_env import MultiEnv
from agent_env.env.envs.service_db import SERVICE_DB_PORT
from agent_env.env.envs.website import WebsiteEnv
from agent_env.env.gateway.constants import WEBSITE_LISTED_BY_NAME_ENV, WEBSITE_NAMES_ENV
from agent_env.providers.env_providers import env_gateway_provider, env_provider
from agent_env.providers.env_providers.constants import GATEWAY_APP_DIR, GATEWAY_SERVICE_NAME
from agent_env.providers.env_providers.env_gateway_provider import (
    DeployedGateway,
    MCPServerConfig,
    EnvironmentGatewayProvider,
    SidecarConfig,
    WebsiteConfig,
    _compose_services,
    _service_images,
    mcp_server_config,
)
from agent_env.providers.env_providers.env_provider import DeployRefused
from agent_env.providers.sandbox_providers.chained_sandbox_provider import ChainedSandboxProvider
from agent_env.providers.sandbox_providers.modal_sandbox import ModalSandboxProvider
from agent_env.providers.sandbox_providers.local_docker.provider import LocalSandbox
from agent_env.providers.sandbox_providers.deployed import recording
from agent_env.providers.sandbox_providers.sandbox import RanImage, Sandbox, VmSandbox
from agent_env.providers.sandbox_providers.sandbox_provider import Accepts
from agent_env.providers.env_state import LocalPostgresStateProvider
from agent_env.config import get_config, set_document_store
from agent_env.config.errors import ConfigError
from agent_env.store import EcrImageStore, NotFoundError
from agent_env.store.secret_store import LocalSecretStore
from tst.unit.providers.env_state.fakes import (
    EXTERNAL_READINESS_SERVICE,
    EXTERNAL_STATE_TYPE,
    registered_external_provider as registered_external_provider,
)
from tst.util.config import config_with_document
from tst.util.sandbox_providers import CONTAINERS, VMS_AND_CONTAINERS


def _image(image_name: str) -> DockerImageArtifact:
    return DockerImageArtifact(id=image_name, description="d", image_name=image_name)


def _loadable(image_name: str) -> DockerImageArtifact:
    """An image a VM loads from its tar.gz, as a gateway's VM checks every image it runs before it's created."""
    return DockerImageArtifact(id=image_name, description="d", image_name=image_name,
                               tar_gz_object_url="s3://bucket/image.tar.gz")


@pytest.fixture(autouse=True)
def _fake_env_state_store():
    """Keep acquire()'s persist step off a real backend — real store over an in-memory DocumentStore."""
    from agent_env.providers.env_state import (
        EnvStateInstanceStore,
        reset_env_state_instance_store,
        set_env_state_instance_store,
    )
    from tst.unit.store.fakes import FakeDocumentStore

    store = EnvStateInstanceStore()
    set_document_store(FakeDocumentStore())
    set_env_state_instance_store(store)
    yield store
    reset_env_state_instance_store()


_CARD = {"name": "env1234", "additionalInterfaces": [{"url": "/mcp", "transport": "mcp"}]}

class _FakeSandbox(Sandbox):
    type = "modal"

    _private_counter = 0

    def __init__(self, sandbox_id: str, port: int, endpoint: str):
        self.sandbox_id = sandbox_id
        self.tunnel_urls = {port: endpoint}
        self.vnc_url = None
        self.mode = "container"
        _FakeSandbox._private_counter += 1
        self.private_host = f"[fdaa::fake:{_FakeSandbox._private_counter:x}]"
        self.terminated = False
        self.exec_calls: list[tuple] = []
        self.write_calls: list[tuple] = []

    async def terminate(self) -> None:
        self.terminated = True

    async def exec_with_output(self, *args: str):
        self.exec_calls.append(args)
        # pg_isready returns 0; psql -f returns 0
        return (0, "", "")

    async def write_file_from_text(self, content: str, destination_path: str) -> None:
        self.write_calls.append((destination_path, content))


@pytest.mark.parametrize("facts, in_vm, accepts", [
    ({"SUPPORTED_SANDBOX_MODES": VMS_AND_CONTAINERS, "CONTAINER_ACCEPTS": Accepts.NAME}, True, Accepts.LOADABLE),
    ({"SUPPORTED_SANDBOX_MODES": CONTAINERS, "CONTAINER_ACCEPTS": Accepts.NAME_OR_CONTEXT}, False, Accepts.NAME_OR_CONTEXT),
    ({"SUPPORTED_SANDBOX_MODES": CONTAINERS, "CONTAINER_ACCEPTS": Accepts.NAME}, False, Accepts.NAME),
], ids=["vm", "containers-that-build", "containers-by-name"])
def test_a_gateway_runs_in_a_vm_where_its_provider_creates_them_and_else_in_containers(facts, in_vm, accepts):
    """In containers, every image the deploy prepares (its servers', the gateway's and its service-db's) runs as the
    provider's containers run them."""
    provider = MagicMock(**facts)

    assert EnvironmentGatewayProvider.in_vm(provider) is in_vm
    assert EnvironmentGatewayProvider.accepts(provider) is accepts


@pytest.mark.parametrize("facts, websites, problem", [
    ({"SUPPORTED_SANDBOX_MODES": VMS_AND_CONTAINERS, "PRIVATE_NETWORK": False}, True, None),
    ({"SUPPORTED_SANDBOX_MODES": CONTAINERS, "PRIVATE_NETWORK": True}, False, None),
    ({"SUPPORTED_SANDBOX_MODES": CONTAINERS, "PRIVATE_NETWORK": True}, True, "they can't serve websites"),
    ({"SUPPORTED_SANDBOX_MODES": CONTAINERS, "PRIVATE_NETWORK": False}, False, "can't put the gateway's containers on a private network"),
], ids=["vm-with-websites", "containers", "containers-with-websites", "containers-without-a-private-network"])
def test_a_gateway_in_containers_needs_their_private_network_and_serves_no_websites(facts, websites, problem):
    found = EnvironmentGatewayProvider.sandbox_problem(MagicMock(**facts), websites=websites)
    assert (found is None) if problem is None else (problem in found)


@pytest.mark.asyncio
async def test_a_gateway_deploy_on_a_provider_with_no_vm_and_no_private_network_creates_nothing():
    provider = MagicMock(SUPPORTED_SANDBOX_MODES=CONTAINERS, PRIVATE_NETWORK=False, create_container=AsyncMock())

    with pytest.raises(ValueError, match="private network"):
        await EnvironmentGatewayProvider()._deploy_gateway(provider, state_instance=None, mcp_servers=[],
                                                          mcp_server_images=[])

    provider.create_container.assert_not_called()
    provider.prepare_image.assert_not_called()


@pytest.mark.asyncio
async def test_container_mode_rejects_websites():
    provider = ModalSandboxProvider()
    with patch.object(provider, "create_container", side_effect=AssertionError("created a container")), \
         pytest.raises(ValueError, match="can't serve websites"):
        await EnvironmentGatewayProvider()._deploy_gateway(
            provider, state_instance=None, mcp_servers=[], mcp_server_images=[],
            website_configs=[WebsiteConfig(backend_image="b", frontend_image="f", environment_name="x")],
        )


def _vm_provider(**attrs) -> MagicMock:
    """A sandbox provider that creates VMs, where a gateway runs, as every VM provider does."""
    provider = MagicMock(ON_THIS_MACHINE=False, SUPPORTED_SANDBOX_MODES=VMS_AND_CONTAINERS, SANDBOX_ACCEPTS=Accepts.LOADABLE, **attrs)
    provider.links = (provider,)
    return provider


_CONTEXT_ONLY = DockerImageArtifact(id="slack-image", version=2, description="d", image_name="local/slack-0123456789ab:v2",
                                    build_context_object_url="s3://bucket/ctx.tar.gz", dockerfile_path="Dockerfile")


@pytest.mark.asyncio
@pytest.mark.parametrize("gateway_image, server_image", [(_CONTEXT_ONLY, _image("mcp-slack")),
                                                         (_image("agent-gateway"), _CONTEXT_ONLY)],
                         ids=["gateway", "server"])
async def test_container_mode_builds_a_context_only_image_before_creating_anything(gateway_image, server_image):
    provider = ModalSandboxProvider()
    gp = EnvironmentGatewayProvider()
    gp._build_local_store = AsyncMock()
    async def build(image, *, attribution=None):
        if image.context_only:
            raise RuntimeError("the build failed")

    with patch.object(provider, "prepare_image", side_effect=build) as prepare, \
         patch.object(provider, "create_container", side_effect=AssertionError("created a container")), \
         patch("agent_env.env.env.Env.get", return_value=MagicMock(docker_image_artifact=gateway_image)):
        with pytest.raises(RuntimeError, match="the build failed"):
            await gp._deploy_via_containers(
                sandbox_provider=provider, mcp_servers=[MCPServerConfig(image=server_image.image_name, environment_name="slack")],
                mcp_server_images=[server_image], gateway_port=18765, website_configs=None,
                gateway_mode=MagicMock(value="performance"), ttl_seconds=60, disk_size_gb=10,
                attribution={"project_id": "0123456789abcdef01234567"},
            )
    assert [(call.args, call.kwargs) for call in prepare.await_args_list] == [
        ((image,), {"attribution": {"project_id": "0123456789abcdef01234567"}}) for image in (gateway_image, server_image)]
    gp._build_local_store.assert_not_awaited()


_IN_THIS_MACHINES_REGISTRY = DockerImageArtifact(id="slack-image", version=2, description="d",
                                                 image_name="localhost:5000/local/slack:v2")


@pytest.mark.asyncio
@pytest.mark.parametrize("gateway_image, server_image", [(_IN_THIS_MACHINES_REGISTRY, _image("mcp-slack")),
                                                         (_image("agent-gateway"), _IN_THIS_MACHINES_REGISTRY)],
                         ids=["gateway", "server"])
async def test_container_mode_refuses_an_image_in_this_machines_registry_before_preparing_anything(gateway_image,
                                                                                                  server_image):
    provider = ModalSandboxProvider()
    gp = EnvironmentGatewayProvider()
    gp._build_local_store = AsyncMock()

    with patch.object(provider, "prepare_image", side_effect=AssertionError("prepared an image")), \
         patch.object(provider, "create_container", side_effect=AssertionError("created a container")), \
         patch("agent_env.env.env.Env.get", return_value=MagicMock(docker_image_artifact=gateway_image)):
        with pytest.raises(ValueError, match="Can't deploy a gateway on ModalSandboxProvider, which runs its images by "
                                             "name: localhost:5000/local/slack:v2 is in a registry on this machine, "
                                             "which a sandbox elsewhere can't pull from"):
            await gp._deploy_via_containers(
                sandbox_provider=provider, mcp_servers=[MCPServerConfig(image=server_image.image_name, environment_name="slack")],
                mcp_server_images=[server_image], gateway_port=18765, website_configs=None,
                gateway_mode=MagicMock(value="performance"), ttl_seconds=60, disk_size_gb=10,
            )
    gp._build_local_store.assert_not_awaited()


@pytest.mark.asyncio
async def test_container_mode_refuses_a_servicedb_image_in_this_machines_registry_before_preparing_anything():
    provider = ModalSandboxProvider()
    gp = EnvironmentGatewayProvider()
    gp._state_provider = MagicMock(spec=LocalPostgresStateProvider)
    gp._state_provider.container_images.return_value = ["localhost:5000/local/servicedb:v1"]

    with patch.object(provider, "prepare_image", side_effect=AssertionError("prepared an image")), \
         patch("agent_env.env.env.Env.get", return_value=MagicMock(docker_image_artifact=_image("agent-gateway"))):
        with pytest.raises(ValueError, match="localhost:5000/local/servicedb:v1 is in a registry on this machine"):
            await gp._deploy_via_containers(
                sandbox_provider=provider, mcp_servers=[MCPServerConfig(image="mcp-slack", environment_name="slack")],
                mcp_server_images=[_image("mcp-slack")], gateway_port=18765, website_configs=None,
                gateway_mode=MagicMock(value="performance"), ttl_seconds=60, disk_size_gb=10,
            )


_SERVICEDB_BUILT_HERE = DockerImageArtifact(id="default-db__db_image", version=1, description="d",
                                            image_name="localhost:5000/local/servicedb:v1",
                                            tar_gz_object_url="file:///state/servicedb.tar.gz",
                                            build_context_object_url="file:///state/ctx.tar.gz",
                                            dockerfile_path="Dockerfile", platform="linux/arm64")


@pytest.mark.asyncio
async def test_container_mode_prepares_the_servicedb_images_it_starts_as_it_does_the_gateways():
    """As the infra bootstrap writes them: in this machine's registry, which Modal can't pull from, with the build
    contexts Modal builds them from."""
    provider = ModalSandboxProvider()
    gp = EnvironmentGatewayProvider()
    gp._state_provider = MagicMock(spec=LocalPostgresStateProvider)
    gp._state_provider.container_images.return_value = [_SERVICEDB_BUILT_HERE.image_name]
    gp._state_provider.store_images_to_load.return_value = [_SERVICEDB_BUILT_HERE]
    prepared = []

    async def prepare(image, *, attribution=None):
        prepared.append(image)

    with patch.object(provider, "prepare_image", side_effect=prepare), \
         patch.object(provider, "create_container", side_effect=RuntimeError("stop")), \
         patch("agent_env.env.env.Env.get", return_value=MagicMock(docker_image_artifact=_image("agent-gateway"))):
        with pytest.raises(RuntimeError, match="stop"):
            await gp._deploy_via_containers(
                sandbox_provider=provider, mcp_servers=[MCPServerConfig(image="mcp-slack", environment_name="slack")],
                mcp_server_images=[_image("mcp-slack")], gateway_port=18765, website_configs=None,
                gateway_mode=MagicMock(value="performance"), ttl_seconds=60, disk_size_gb=10,
            )
    assert [image.id for image in prepared] == ["agent-gateway", "mcp-slack", "default-db__db_image"]


@pytest.mark.asyncio
@pytest.mark.parametrize("unloadable", ["gateway", "server", "sidecar"])
async def test_a_vm_gateway_refuses_an_image_its_vm_cant_get_before_creating_the_vm(unloadable):
    """A VM elsewhere can't pull from this machine's registry; nothing is created to find that out."""
    from agent_env.env.gateway import GatewayMode

    here = DockerImageArtifact(id="here", description="d", image_name="localhost:5000/local/here:v1")
    pick = {name: here if name == unloadable else _loadable(name) for name in ("gateway", "server", "sidecar")}
    gp = EnvironmentGatewayProvider()
    gp._state_provider = MagicMock()
    provider = _vm_provider(create_vm=AsyncMock(side_effect=AssertionError("created a VM")))

    with patch("agent_env.env.env.Env.get", return_value=MagicMock(docker_image_artifact=pick["gateway"])):
        with pytest.raises(ValueError, match="whose VM can't run its images: localhost:5000/local/here:v1 is in a "
                                             "registry on this machine"):
            await gp._deploy_via_vm(
                sandbox_provider=provider, mcp_servers=[MCPServerConfig(image="server", environment_name="slack")],
                mcp_server_images=[pick["server"]], gateway_port=18765, website_configs=None, website_images=None,
                gateway_mode=GatewayMode.PERFORMANCE, ttl_seconds=60, disk_size_gb=10,
                sidecars=[SidecarConfig(environment_name="relay", image_artifact=pick["sidecar"], container_port=8000,
                                        host_port=18768)],
            )
    provider.create_vm.assert_not_awaited()


@pytest.mark.asyncio
async def test_container_mode_constructs_internal_mcp_servers_url_format(monkeypatch):
    """Container mode must pass INTERNAL_MCP_SERVERS as 'name=url,name=url' to the gateway, and the names of the
    providers' request headers, which it takes off what it forwards."""
    monkeypatch.setattr(env_gateway_provider, "sandbox_request_header_names", lambda: ("cf-access-client-id", "x-a"))
    provider = ModalSandboxProvider()
    gp = EnvironmentGatewayProvider()
    gp._state_provider = LocalPostgresStateProvider()  # normally set by create_gateway

    # Track every create_container call so we can inspect the gateway env var
    create_calls: list[dict] = []
    fake_sandboxes = []

    async def fake_create_container(**kwargs):
        create_calls.append(kwargs)
        port = kwargs["port"]
        if kwargs.get("is_tcp"):
            sb = _FakeSandbox(f"db-{port}", port, f"tcp://db.modal.host:{port}")
        else:
            # MCP servers and gateway both use HTTPS; differentiate by image
            image = kwargs["image_name"]
            sb = _FakeSandbox(f"sb-{image}-{port}", port, f"https://{image}.modal.host")
        fake_sandboxes.append(sb)
        return sb

    # Spy on the provider's acquire() (wrapping the real impl) to assert wiring.
    acquire_calls: list = []
    _real_acquire = LocalPostgresStateProvider.acquire

    async def _spy_acquire(self, ctx):
        acquire_calls.append(ctx)
        return await _real_acquire(self, ctx)

    # Patch create_container on the provider
    with patch.object(provider, "create_container", side_effect=fake_create_container):
        # Patch _init_service_db_via_exec to skip real psql
        gp._init_service_db_via_exec = AsyncMock()
        # Patch _wait_for_tunnel to skip the real HTTP poll; it returns the card it read
        gp._wait_for_tunnel = AsyncMock(return_value=_CARD)
        gp._refuse_tool_name_clashes = AsyncMock()
        gp._served_consoles = AsyncMock(return_value={})
        # Patch Env.get and config to return mock envs
        with patch("agent_env.env.env.Env.get") as env_get, \
             patch("agent_env.config.get_config") as get_cfg, \
             patch.object(LocalPostgresStateProvider, "acquire", _spy_acquire):
            gateway_env = MagicMock()
            gateway_env.docker_image_artifact = _image("agent-gateway")
            db_env = MagicMock()
            db_env.to_config.return_value.db_image = "postgres:16-alpine"
            db_env.to_config.return_value.db_web_image = None
            db_env.to_config.return_value.db_mcp_image = None
            cfg = MagicMock()
            cfg.default_gateway_env_id = "gw-id"
            cfg.default_service_db_env_id = "db-id"
            get_cfg.return_value = cfg
            env_get.side_effect = lambda env_id, *a, **k: gateway_env if env_id == "gw-id" else db_env

            mcp_servers = [
                MCPServerConfig(image="mcp-slack", environment_name="slack"),
                MCPServerConfig(image="mcp-email", environment_name="email"),
            ]
            mcp_images = [_image("mcp-slack"), _image("mcp-email")]

            from agent_env.env.gateway import GatewayMode
            result = await gp._deploy_via_containers(
                sandbox_provider=provider,
                mcp_servers=mcp_servers,
                mcp_server_images=mcp_images,
                gateway_port=18765,
                website_configs=None,
                gateway_mode=GatewayMode.PERFORMANCE,
                ttl_seconds=60,
                disk_size_gb=10,
                mcp_server_name="crm",
                control_token="t0k",
                require_role_tokens=True,
            )

    # Last create_container call is the gateway. Inspect its env var.
    gateway_call = create_calls[-1]
    env = gateway_call["env"]
    assert [c["image_name"] for c in create_calls if "REQUIRE_ROLE_TOKENS" in (c.get("env") or {})] == ["agent-gateway"]
    assert env["REQUIRE_ROLE_TOKENS"] == "true"
    assert [c["image_name"] for c in create_calls if "AGENTENV_CONTROL_TOKEN" in (c.get("env") or {})] == ["agent-gateway"]
    assert (env["AGENTENV_CONTROL_TOKEN"], result.control_token) == ("t0k", "t0k")
    assert "INTERNAL_MCP_SERVERS" in env
    spec = env["INTERNAL_MCP_SERVERS"]
    # Container mode puts every container on the private network, and the gateway reaches each server there.
    import re
    assert re.search(r"slack=http://\[fdaa::fake:[0-9a-f]+\]:\d+/mcp", spec), spec
    assert re.search(r"email=http://\[fdaa::fake:[0-9a-f]+\]:\d+/mcp", spec), spec
    # REST_PROXY_URLS routes /svc/mcp-<name>/<path> to each MCP's base URL (no /mcp suffix).
    rest = env["REST_PROXY_URLS"]
    assert re.search(r"mcp-slack=http://\[fdaa::fake:[0-9a-f]+\]:\d+(?!/mcp)", rest), rest
    assert re.search(r"mcp-email=http://\[fdaa::fake:[0-9a-f]+\]:\d+(?!/mcp)", rest), rest
    assert "/mcp," not in rest and not rest.endswith("/mcp"), rest
    assert env["GATEWAY_MODE"] == GatewayMode.PERFORMANCE.value
    assert re.search(r"^postgresql://agentenv:agentenv@\[fdaa::fake:[0-9a-f]+\]:5432/agentenv", env["SERVICE_DB_URL"]), env["SERVICE_DB_URL"]
    assert env["MCP_SERVER_NAME"] == "crm"
    assert result.mcp_server_name == "crm"
    assert env["AGENTENV_PROVIDER_REQUEST_HEADERS"] == "cf-access-client-id,x-a"

    # Each MCP got DATABASE_URL with its scoped search_path
    mcp_calls = [c for c in create_calls if c["image_name"].startswith("mcp-")]
    assert len(mcp_calls) == 2
    assert "search_path%3D%22slack%22" in mcp_calls[0]["env"]["DATABASE_URL"]
    assert "search_path%3D%22email%22" in mcp_calls[1]["env"]["DATABASE_URL"]

    assert len(gp._container_sandboxes) == 4

    # The deploy routes DB state through the provider.
    # servicedb container env comes from the provider's store-spec
    db_call = next(c for c in create_calls if c["port"] == SERVICE_DB_PORT)
    assert db_call["env"] == LocalPostgresStateProvider().store_spec(["slack", "email"]).env
    # acquire() runs once, after the db container exists; its context carries the
    # universe's services and the private host the compute layer stood up.
    assert len(acquire_calls) == 1
    assert acquire_calls[0].environment_names == ["slack", "email"]
    assert re.search(r"^\[fdaa::fake:[0-9a-f]+\]$", acquire_calls[0].host), acquire_calls[0].host
    # The deploy records the EnvStateInstance id it acquired on the result (forward pointer
    # the env deploy path copies onto DeployedEnv.env_state_instance_ids).
    assert len(result.env_state_instance_ids) == 1
    assert result.env_state_instance_ids[0].startswith("esi-")
    # db sandbox slot populated (MultiEnv bookkeeping / from_deployed_env restore)
    assert gp._db_sandbox is not None

    # Result has the gateway URL but no db_web/db_mcp
    assert result.gateway_url == "https://agent-gateway.modal.host"
    assert result.mcp_url == "https://agent-gateway.modal.host/mcp"
    # The card the readiness probe read is the card the deploy records
    gp._wait_for_tunnel.assert_awaited_once_with("https://agent-gateway.modal.host", timeout=120)
    assert result.environment_card == _CARD
    assert datetime.fromisoformat(result.environment_card_read_at_utc).utcoffset().total_seconds() == 0
    assert result.db_web_gateway_url is None
    assert result.db_mcp_gateway_url is None


@pytest.mark.asyncio
async def test_container_mode_remote_skips_servicedb_and_points_at_remote():
    """Modal/container path with a pre-acquired EXTERNAL instance (remote Postgres): no servicedb
    container is stood up, and the MCP + gateway containers connect out to the remote run-db handle."""
    from agent_env.env.gateway import GatewayMode
    from agent_env.providers.env_state import EnvStateInstance
    from tst.unit.providers.env_state.fakes import ExternalDbStateProvider

    provider = ModalSandboxProvider()
    gp = EnvironmentGatewayProvider()
    # Simulate create_gateway having consumed a pre-acquired external instance.
    db_url_base = "postgresql://runrole_x:pw@rds.example.internal:5432/run_x?sslmode=require"
    gp._state_instance = EnvStateInstance(state_type=EXTERNAL_STATE_TYPE, _db_url_base=db_url_base)
    gp._state_provider = ExternalDbStateProvider()

    create_calls: list[dict] = []

    async def fake_create_container(**kwargs):
        create_calls.append(kwargs)
        image = kwargs["image_name"]
        return _FakeSandbox(f"sb-{image}-{kwargs['port']}", kwargs["port"], f"https://{image}.modal.host")

    with patch.object(provider, "create_container", side_effect=fake_create_container):
        gp._wait_for_tunnel = AsyncMock(return_value=_CARD)
        gp._refuse_tool_name_clashes = AsyncMock()
        gp._served_consoles = AsyncMock(return_value={})
        with patch("agent_env.env.env.Env.get") as env_get, \
             patch("agent_env.config.get_config") as get_cfg:
            gateway_env = MagicMock()
            gateway_env.docker_image_artifact = _image("agent-gateway")
            db_env = MagicMock()
            db_env.to_config.return_value.db_image = "postgres:16-alpine"
            db_env.to_config.return_value.db_web_image = None
            db_env.to_config.return_value.db_mcp_image = None
            cfg = MagicMock()
            cfg.default_gateway_env_id = "gw-id"
            cfg.default_service_db_env_id = "db-id"
            get_cfg.return_value = cfg
            env_get.side_effect = lambda env_id, *a, **k: gateway_env if env_id == "gw-id" else db_env

            await gp._deploy_via_containers(
                sandbox_provider=provider,
                mcp_servers=[MCPServerConfig(image="mcp-slack", environment_name="slack")],
                mcp_server_images=[_image("mcp-slack")],
                gateway_port=18765,
                website_configs=None,
                gateway_mode=GatewayMode.PERFORMANCE,
                ttl_seconds=60,
                disk_size_gb=10,
            )

    # No servicedb container was stood up (no container on the servicedb port), and no db sandbox.
    assert all(c["port"] != SERVICE_DB_PORT for c in create_calls)
    assert gp._db_sandbox is None
    # Only the MCP server + gateway containers exist (no servicedb, no sidecars).
    assert len(gp._container_sandboxes) == 2
    # The MCP server's DATABASE_URL is the remote base scoped to its schema.
    mcp_call = next(c for c in create_calls if c["image_name"] == "mcp-slack")
    assert mcp_call["env"]["DATABASE_URL"] == gp._state_provider.url_for_environment("slack", instance=gp._state_instance)
    assert "search_path%3D%22slack%22" in mcp_call["env"]["DATABASE_URL"]
    # The gateway points at the remote base (not a private-network servicedb address).
    gateway_call = create_calls[-1]
    assert gateway_call["env"]["SERVICE_DB_URL"] == db_url_base


@pytest.mark.asyncio
async def test_container_mode_mcp_url_follows_the_card():
    """The recorded MCP URL is the one the gateway's card declares, joined onto the gateway URL."""
    from agent_env.env.gateway import GatewayMode
    from agent_env.providers.env_state import EnvStateInstance
    from tst.unit.providers.env_state.fakes import ExternalDbStateProvider

    provider = ModalSandboxProvider()
    gp = EnvironmentGatewayProvider()
    gp._state_instance = EnvStateInstance(state_type=EXTERNAL_STATE_TYPE, _db_url_base="postgresql://db.example.internal:5432/run")
    gp._state_provider = ExternalDbStateProvider()
    card = {"name": "env1234", "additionalInterfaces": [{"url": "/custom-mcp", "transport": "mcp"}]}

    async def fake_create_container(**kwargs):
        image = kwargs["image_name"]
        return _FakeSandbox(f"sb-{image}", kwargs["port"], f"https://{image}.modal.host")

    with patch.object(provider, "create_container", side_effect=fake_create_container):
        gp._wait_for_tunnel = AsyncMock(return_value=card)
        gp._refuse_tool_name_clashes = AsyncMock()
        gp._served_consoles = AsyncMock(return_value={})
        with patch("agent_env.env.env.Env.get") as env_get, patch("agent_env.config.get_config") as get_cfg:
            env_get.return_value.docker_image_artifact = _image("agent-gateway")
            get_cfg.return_value = MagicMock(default_gateway_env_id="gw-id")
            result = await gp._deploy_via_containers(
                sandbox_provider=provider,
                mcp_servers=[MCPServerConfig(image="mcp-slack", environment_name="slack")],
                mcp_server_images=[_image("mcp-slack")],
                gateway_port=18765, website_configs=None, gateway_mode=GatewayMode.PERFORMANCE,
                ttl_seconds=60, disk_size_gb=10,
            )
    assert result.mcp_url == "https://agent-gateway.modal.host/custom-mcp"
    assert result.environment_card == card


@pytest.mark.parametrize("gateway_url,declared,expected", [
    ("https://gw.example", None, "https://gw.example/mcp"),
    ("https://gw.example", "/custom-mcp", "https://gw.example/custom-mcp"),
    ("https://gw.example", "custom-mcp", "https://gw.example/custom-mcp"),
    ("https://gw.example/", "/mcp", "https://gw.example/mcp"),
    # a sandbox proxy's path prefix survives, which URL resolution would drop
    ("https://sandbox.example/sandbox/sb-01abc-18765", "/mcp", "https://sandbox.example/sandbox/sb-01abc-18765/mcp"),
], ids=["undeclared", "declared", "relative", "trailing-slash", "path-prefix"])
def test_mcp_url_joins_the_declared_path_onto_the_gateway_url(gateway_url, declared, expected):
    card = {"name": "env1234", "additionalInterfaces": [{"url": declared, "transport": "mcp"}] if declared else []}
    assert _mcp_url(gateway_url, card) == expected

async def _probe(monkeypatch, *replies, timeout: int = 3) -> tuple[dict | None, list[str]]:
    """Run _wait_for_tunnel against scripted replies (a Response factory or an exception per attempt; the last repeats)."""
    real_client, seen, queue = httpx.AsyncClient, [], list(replies)

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(str(request.url))
        reply = queue.pop(0) if len(queue) > 1 else queue[0]
        if isinstance(reply, Exception):
            raise reply
        return reply()

    monkeypatch.setattr(httpx, "AsyncClient", lambda *a, **k: real_client(transport=httpx.MockTransport(handler)))
    monkeypatch.setattr("agent_env.providers.env_providers.env_provider.asyncio.sleep", AsyncMock())
    return await EnvironmentGatewayProvider()._wait_for_tunnel("https://gw.example", timeout=timeout), seen


@pytest.mark.asyncio
async def test_wait_for_tunnel_returns_the_card_it_reads(monkeypatch):
    card, seen = await _probe(monkeypatch, lambda: httpx.Response(200, json=_CARD))
    assert card == _CARD
    assert seen == ["https://gw.example/.well-known/agent-env.json"]


@pytest.mark.parametrize("reply", [
    lambda: httpx.Response(404, text="Not Found"),
    lambda: httpx.Response(200, text="<html>sign in</html>", headers={"content-type": "text/html"}),
    lambda: httpx.Response(200, json=[_CARD]),
    lambda: httpx.Response(200, json={"protocolVersion": "1.0"}),
    lambda: httpx.Response(302, headers={"location": "https://login.example"}),
], ids=["404", "html", "json-list", "no-name", "redirect"])
@pytest.mark.asyncio
async def test_wait_for_tunnel_accepts_only_a_card(monkeypatch, reply):
    card, seen = await _probe(monkeypatch, reply)
    assert card is None and len(seen) == 3


@pytest.mark.asyncio
async def test_wait_for_tunnel_polls_through_connection_errors(monkeypatch):
    card, seen = await _probe(monkeypatch, httpx.ConnectError("refused"), lambda: httpx.Response(200, json=_CARD))
    assert card == _CARD and len(seen) == 2

@contextlib.contextmanager
def _slack_in_containers(gp: EnvironmentGatewayProvider, provider: ModalSandboxProvider, create_container):
    """``gp`` ready to deploy the slack server on ``provider`` in containers, every I/O but ``create_container``
    mocked. ECR-style db images, so the pgweb and db-mcp sidecars are provisioned too. Yields the deploy's arguments."""
    from agent_env.env.gateway import GatewayMode

    gp._state_provider = LocalPostgresStateProvider()  # normally set by create_gateway
    # The servicedb images are in the image store, so the containers run them.
    get_config().set_image_store(EcrImageStore(registry_host="123.dkr.ecr.us-west-2.amazonaws.com"))
    with patch.object(provider, "create_container", side_effect=create_container):
        gp._init_service_db_via_exec = AsyncMock()
        gp._wait_for_tunnel = AsyncMock(return_value=_CARD)
        gp._refuse_tool_name_clashes = AsyncMock()
        gp._served_consoles = AsyncMock(return_value={})
        with patch("agent_env.env.env.Env.get") as env_get, \
             patch("agent_env.config.get_config") as get_cfg:
            gateway_env = MagicMock()
            gateway_env.docker_image_artifact = _image("agent-gateway")
            db_env = MagicMock()
            db_cfg = db_env.to_config.return_value
            db_cfg.db_image = "123.dkr.ecr.us-west-2.amazonaws.com/postgres"
            db_cfg.db_web_image = "123.dkr.ecr.us-west-2.amazonaws.com/pgweb"
            db_cfg.db_mcp_image = "123.dkr.ecr.us-west-2.amazonaws.com/db-mcp"
            cfg = MagicMock()
            cfg.default_gateway_env_id = "gw-id"
            cfg.default_service_db_env_id = "db-id"
            get_cfg.return_value = cfg
            env_get.side_effect = lambda env_id, *a, **k: gateway_env if env_id == "gw-id" else db_env
            yield dict(mcp_servers=[MCPServerConfig(image="mcp-slack", environment_name="slack")],
                       mcp_server_images=[_image("mcp-slack")], gateway_port=18765, website_configs=None,
                       gateway_mode=GatewayMode.PERFORMANCE, ttl_seconds=60, disk_size_gb=10)


async def _run_container_deploy(*, cpu=None, memory_mb=None) -> list[dict]:
    """Run _deploy_via_containers with all I/O mocked, returning the list of
    create_container kwargs (one per provisioned component: db, mcp, pgweb,
    db-mcp, gateway)."""
    provider = ModalSandboxProvider()
    gp = EnvironmentGatewayProvider()
    create_calls: list[dict] = []

    async def fake_create_container(**kwargs):
        create_calls.append(kwargs)
        port = kwargs["port"]
        image = kwargs["image_name"]
        if kwargs.get("is_tcp"):
            return _FakeSandbox(f"db-{port}", port, f"tcp://db.modal.host:{port}")
        return _FakeSandbox(f"sb-{image}-{port}", port, f"https://{image}.modal.host")

    with _slack_in_containers(gp, provider, fake_create_container) as args:
        await gp._deploy_via_containers(sandbox_provider=provider, cpu=cpu, memory_mb=memory_mb, **args)
    return create_calls


@pytest.mark.asyncio
async def test_a_container_deploy_notes_the_image_each_of_its_containers_ran_with_its_artifacts_identity():
    provider, gp = ModalSandboxProvider(), EnvironmentGatewayProvider()

    async def create_container(**kwargs):
        name = kwargs["image_name"].rsplit("/", 1)[-1]
        return _FakeSandbox(name, kwargs["port"], f"https://{name}.modal.host")

    with _slack_in_containers(gp, provider, create_container) as args, recording() as noted:
        args["mcp_server_images"] = [_image("mcp-slack").model_copy(update={"source_digest": "sha256:slack"})]
        await gp._deploy_via_containers(sandbox_provider=provider, **args)

    noted_by = {(i.sandbox_id, i.service): i.image for i in noted.images}
    assert sorted(noted_by) == [("agent-gateway", "gateway"), ("db-mcp", "db-mcp"), ("mcp-slack", "slack"),
                                ("pgweb", "pgweb"), ("postgres", "servicedb")]
    assert noted_by["agent-gateway", "gateway"] == RanImage("agent-gateway")
    assert noted_by["mcp-slack", "slack"] == RanImage("mcp-slack", identity="source:sha256:slack")
    assert all(noted_by[name, service].reference.endswith(f"/{name}")
               for name, service in (("db-mcp", "db-mcp"), ("pgweb", "pgweb"), ("postgres", "servicedb")))


@pytest.mark.asyncio
async def test_a_deploy_cancelled_while_its_containers_are_created_closes_those_already_made():
    """Each container is recorded as it's created, so the close a cancelled deploy gets terminates the ones made
    before the cancel, not only those a finished batch would have recorded."""
    provider = ModalSandboxProvider()
    gp = EnvironmentGatewayProvider()
    created: list[_FakeSandbox] = []
    made, never = asyncio.Event(), asyncio.Event()

    async def create_container(**kwargs):
        if kwargs["image_name"].endswith("db-mcp"):
            await never.wait()  # still being created when the deploy is cancelled
        name = kwargs["image_name"].rsplit("/", 1)[-1]
        sandbox = _FakeSandbox(name, kwargs["port"], f"https://{name}.modal.host")
        created.append(sandbox)
        if len(created) == 3:  # the servicedb, the slack server and pgweb
            made.set()
        return sandbox

    with _slack_in_containers(gp, provider, create_container) as args:
        deploy = asyncio.create_task(
            gp._run(provider, "slack", lambda p: gp._deploy_via_containers(sandbox_provider=p, **args)))
        await asyncio.wait_for(made.wait(), timeout=10)
        deploy.cancel()
        with pytest.raises(asyncio.CancelledError):
            await deploy

    assert [sandbox.sandbox_id for sandbox in created] == ["postgres", "mcp-slack", "pgweb"]
    assert [sandbox.terminated for sandbox in created] == [True, True, True]


def _serve_state(monkeypatch, reply) -> list[str]:
    """Answer every HTTP request with ``reply`` (a Response factory, or an exception to raise); returns the URLs asked."""
    real_client, seen = httpx.AsyncClient, []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(str(request.url))
        if isinstance(reply, Exception):
            raise reply
        return reply()

    monkeypatch.setattr(httpx, "AsyncClient", lambda *a, **k: real_client(transport=httpx.MockTransport(handler)))
    return seen


_CLASH_STATE = {"mcp_servers": [], "tool_name_clashes": {"list_items": ["items", "stock"]}}


@pytest.mark.asyncio
async def test_a_gateway_reporting_a_tool_name_clash_is_refused_naming_the_tool_and_its_servers(monkeypatch):
    seen = _serve_state(monkeypatch, lambda: httpx.Response(200, json=_CLASH_STATE))

    with pytest.raises(DeployRefused) as raised:
        await EnvironmentGatewayProvider()._refuse_tool_name_clashes("https://gw.example")

    assert seen == ["https://gw.example/state"]
    assert str(raised.value) == (
        "The env's MCP servers serve duplicate tool names, which an agent couldn't tell apart, so its gateway serves "
        "none of their tools: 'list_items' from 'items' and 'stock'. Rename the tools, or deploy those servers in "
        "separate envs")


@pytest.mark.parametrize("reply", [
    lambda: httpx.Response(200, json={"mcp_servers": [], "tool_name_clashes": {}}),
    lambda: httpx.Response(200, json={"mcp_servers": []}),
    lambda: httpx.Response(200, json=[]),
    lambda: httpx.Response(200, text="<html></html>"),
    lambda: httpx.Response(500, text="boom"),
    httpx.ConnectError("refused"),
], ids=["no-clash", "older-gateway", "not-an-object", "not-json", "server-error", "unreachable"])
@pytest.mark.asyncio
async def test_a_gateway_reporting_no_clash_or_whose_state_cant_be_read_is_let_through(monkeypatch, reply):
    _serve_state(monkeypatch, reply)

    await EnvironmentGatewayProvider()._refuse_tool_name_clashes("https://gw.example")


@pytest.mark.asyncio
async def test_a_container_deploy_whose_gateway_reports_a_tool_name_clash_is_refused_and_leaves_nothing_running(
        monkeypatch):
    provider = ModalSandboxProvider()
    gp = EnvironmentGatewayProvider()
    created: list[_FakeSandbox] = []

    async def create_container(**kwargs):
        name = kwargs["image_name"].rsplit("/", 1)[-1]
        sandbox = _FakeSandbox(name, kwargs["port"], f"https://{name}.modal.host")
        created.append(sandbox)
        return sandbox

    _serve_state(monkeypatch, lambda: httpx.Response(200, json=_CLASH_STATE))
    with _slack_in_containers(gp, provider, create_container) as args:
        del gp._refuse_tool_name_clashes  # the real check, reading the gateway's /state
        with pytest.raises(DeployRefused, match="'list_items' from 'items' and 'stock'"):
            await gp._run(ChainedSandboxProvider([provider, ModalSandboxProvider()]), "slack",
                          lambda p: gp._deploy_via_containers(sandbox_provider=p, **args))

    assert "agent-gateway" in [sandbox.sandbox_id for sandbox in created]
    assert all(sandbox.terminated for sandbox in created)


@pytest.mark.asyncio
async def test_deploy_level_size_tunes_the_gateway_only():
    """cpu/memory_mb are the gateway's; the per-service sandboxes have their own
    parameters, and with none set they reach the provider unsized."""
    calls = await _run_container_deploy(cpu=1.0, memory_mb=2048)
    gateway = next(c for c in calls if c["image_name"] == "agent-gateway")
    mcp = next(c for c in calls if c["image_name"] == "mcp-slack")
    db = next(c for c in calls if c["image_name"].endswith("postgres"))
    aux = [c for c in calls if c["image_name"].endswith(("pgweb", "db-mcp"))]
    assert (gateway["cpu"], gateway["memory"]) == (1.0, 2048)
    for call in (mcp, db, *aux):
        assert call["cpu"] == 1.0 and "memory" not in call


@pytest.mark.asyncio
async def test_the_deploys_cpu_reaches_every_container():
    """A caller sizes the deploy through the existing cpu/memory_mb; nothing is baked in."""
    calls = await _run_container_deploy(cpu=2.0, memory_mb=2048)
    gateway = next(c for c in calls if c["image_name"] == "agent-gateway")
    mcp = next(c for c in calls if c["image_name"] == "mcp-slack")
    db = next(c for c in calls if c["image_name"].endswith("postgres"))
    aux = [c for c in calls if c["image_name"].endswith(("pgweb", "db-mcp"))]
    assert (gateway["cpu"], gateway["memory"]) == (2.0, 2048)
    # One cpu for the deploy: every container in it takes that size, memory only the gateway.
    assert mcp["cpu"] == 2.0 and "memory" not in mcp
    assert db["cpu"] == 2.0 and "memory" not in db
    assert aux and all(c["cpu"] == 2.0 and "memory" not in c for c in aux)


@pytest.mark.asyncio
async def test_container_mode_injects_the_registered_environment_name():
    """As in compose mode, the MCP server gets its registered name, which the SDK serves as its card name."""
    calls = await _run_container_deploy()
    mcp = next(c for c in calls if c["image_name"] == "mcp-slack")
    assert mcp["env"]["ENVIRONMENT_NAME"] == "slack"


@pytest.mark.asyncio
async def test_a_container_deploy_hands_the_mcp_server_its_settings_resolved_and_logs_no_secret(monkeypatch, caplog):
    get_config().set_secret_store(LocalSecretStore({"slack-bot-token": "tk-m4v8hd"}, use_env=False))
    monkeypatch.setenv("SLACK_REGION", "eu-1")
    caplog.set_level(logging.DEBUG)
    slack = MCPServerEnv(id="slack", version=1, docker_image_artifact=_image("mcp-slack"), environment_name="slack",
                         settings={"SLACK_BOT_TOKEN": "secret:slack-bot-token", "SLACK_REGION": "env:SLACK_REGION",
                                   "SLACK_DRY_RUN": False}, secret_settings=["SLACK_BOT_TOKEN"])
    provider, gp, calls = ModalSandboxProvider(), EnvironmentGatewayProvider(), []

    async def create_container(**kwargs):
        calls.append(kwargs)
        return _FakeSandbox(kwargs["image_name"], kwargs["port"], f"https://{kwargs['image_name']}.modal.host")

    with _slack_in_containers(gp, provider, create_container) as args:
        await gp._deploy_via_containers(sandbox_provider=provider, **{**args, "mcp_servers": [mcp_server_config(slack)]})

    [mcp] = [call["env"] for call in calls if call["image_name"] == "mcp-slack"]
    assert {name: mcp[name] for name in slack.settings} == {
        "SLACK_BOT_TOKEN": "tk-m4v8hd", "SLACK_REGION": "eu-1", "SLACK_DRY_RUN": "false"}
    assert mcp["ENVIRONMENT_NAME"] == "slack" and mcp["DATABASE_URL"].startswith("postgresql")
    assert "m4v8hd" not in caplog.text


@pytest.mark.asyncio
async def test_nothing_set_means_nothing_sent():
    """An unsized deploy must reach the provider with no cpu at all, so its per-backend
    floor applies. Passing None would instead mean "no reservation" to the backend."""
    calls = await _run_container_deploy()
    gateway = next(c for c in calls if c["image_name"] == "agent-gateway")
    mcp = next(c for c in calls if c["image_name"] == "mcp-slack")
    for call in (gateway, mcp):
        assert "cpu" not in call and "memory" not in call


@pytest.mark.asyncio
async def test_close_terminates_all_container_sandboxes():
    gp = EnvironmentGatewayProvider()
    fake1 = _FakeSandbox("sb1", 8000, "https://a.modal.host")
    fake2 = _FakeSandbox("sb2", 5432, "tcp://b.modal.host:5432")
    gp._container_sandboxes = [fake1, fake2]
    await gp.close()
    assert fake1.terminated
    assert fake2.terminated
    assert gp._container_sandboxes == []


@pytest.mark.asyncio
async def test_close_tears_the_state_down_before_the_containers_and_clears_every_slot():
    """The gateway's state teardown runs first; then the base terminates the containers; then every slot is empty."""
    gp, order = EnvironmentGatewayProvider(), []
    db, pgweb, db_mcp, server = (_FakeSandbox(i, 5432, f"https://{i}.modal.host") for i in ("db", "pg", "dm", "srv"))
    db.terminate = AsyncMock(side_effect=lambda: order.append("containers"))
    state_provider, instance = MagicMock(teardown=AsyncMock(side_effect=lambda inst: order.append("state"))), MagicMock()
    gp._state_provider, gp._state_instance = state_provider, instance
    gp._container_sandboxes, gp._environment_sandboxes = [db, pgweb, db_mcp, server], {"slack": server}
    gp._db_sandbox, gp._pgweb_sandbox, gp._db_mcp_sandbox = db, pgweb, db_mcp

    await gp.close()

    state_provider.teardown.assert_awaited_once_with(instance)
    assert order == ["state", "containers"]
    assert (gp._state_provider, gp._state_instance, gp._db_sandbox, gp._pgweb_sandbox, gp._db_mcp_sandbox) == (None,) * 5
    assert (gp._container_sandboxes, gp._environment_sandboxes) == ([], {})


@pytest.mark.asyncio
async def test_modal_vm_provider_routes_to_vm_path_not_containers():
    """A ModalVmSandboxProvider must dispatch to _deploy_via_vm (one VM + docker-compose),
    NOT _deploy_via_containers. This is the whole point of the standalone class: it is not a
    ModalSandboxProvider, so create_gateway's isinstance check falls through to the VM path
    and the container-only private-network gate never fires."""
    from agent_env.env.gateway import GatewayMode
    from agent_env.providers.sandbox_providers.modal_vm_sandbox import ModalVmSandboxProvider

    provider = ModalVmSandboxProvider()
    gp = EnvironmentGatewayProvider()
    gp._deploy_via_vm = AsyncMock(return_value="VM_RESULT")
    gp._deploy_via_containers = AsyncMock(return_value="CONTAINER_RESULT")

    result = await gp.create_gateway(
        sandbox_provider=provider,
        mcp_servers=[MCPServerConfig(image="mcp-a", environment_name="a")],
        mcp_server_images=[_image("mcp-a")],
        gateway_mode=GatewayMode.PERFORMANCE,
        ttl_seconds=60,
        disk_size_gb=10,
    )
    assert result == "VM_RESULT"
    gp._deploy_via_vm.assert_awaited_once()
    gp._deploy_via_containers.assert_not_awaited()


@pytest.mark.asyncio
async def test_read_trajectory_retries_a_read_whose_transport_failed():
    gp = EnvironmentGatewayProvider()
    gp._get_container_id = AsyncMock(return_value="gw")
    sandbox = MagicMock()
    sandbox.exec_with_output = AsyncMock(side_effect=[(-1, "", "host lost"), (0, '{"a": 1}\n{"b": 2}\n', "")])

    assert await gp.read_trajectory(sandbox) == [{"a": 1}, {"b": 2}]
    assert sandbox.exec_with_output.await_count == 2


@pytest.mark.asyncio
async def test_read_trajectory_raises_rather_than_parse_a_read_that_keeps_failing():
    gp = EnvironmentGatewayProvider()
    gp._get_container_id = AsyncMock(return_value="gw")
    sandbox = MagicMock()
    sandbox.exec_with_output = AsyncMock(return_value=(-1, '{"a": 1}\n', "host lost"))

    with pytest.raises(RuntimeError, match="exec transport failed 3 times"):
        await gp.read_trajectory(sandbox)


@pytest.mark.asyncio
async def test_a_container_lookup_whose_transport_keeps_failing_raises_rather_than_read_as_no_container():
    gp = EnvironmentGatewayProvider()
    sandbox = MagicMock()
    sandbox.exec_with_output = AsyncMock(return_value=(-1, "", "host lost"))

    with pytest.raises(RuntimeError, match="Could not look up the .* container: exec transport failed 3 times"):
        await gp.read_trajectory(sandbox)


@pytest.mark.asyncio
async def test_a_container_lookup_retries_a_failed_transport():
    gp = EnvironmentGatewayProvider()
    sandbox = MagicMock()
    sandbox.exec_with_output = AsyncMock(side_effect=[(-1, "", "host lost"), (0, "gw\n", ""), (0, '{"a": 1}\n', "")])

    assert await gp.read_trajectory(sandbox) == [{"a": 1}]


@pytest.mark.asyncio
async def test_read_trajectory_of_a_gateway_with_no_history_yet_is_empty():
    gp = EnvironmentGatewayProvider()
    gp._get_container_id = AsyncMock(return_value="gw")
    sandbox = MagicMock()
    sandbox.exec_with_output = AsyncMock(return_value=(1, "", "cat: /var/log/agentenv/trajectory.jsonl: No such file"))

    assert await gp.read_trajectory(sandbox) == []


@pytest.mark.asyncio
async def test_sail_vm_provider_routes_to_vm_path_not_containers():
    """A Sailbox is a Docker-capable VM: the gateway deploys onto it with docker-compose."""
    from agent_env.env.gateway import GatewayMode
    from agent_env.providers.sandbox_providers.sail_vm.provider import SailVmSandboxProvider

    gp = EnvironmentGatewayProvider()
    gp._deploy_via_vm = AsyncMock(return_value="VM_RESULT")
    gp._deploy_via_containers = AsyncMock(return_value="CONTAINER_RESULT")

    result = await gp.create_gateway(
        sandbox_provider=SailVmSandboxProvider(api_key="sail-test-key"),
        mcp_servers=[MCPServerConfig(image="mcp-a", environment_name="a")],
        mcp_server_images=[_image("mcp-a")],
        gateway_mode=GatewayMode.PERFORMANCE,
        ttl_seconds=60,
        disk_size_gb=10,
    )
    assert result == "VM_RESULT"
    gp._deploy_via_containers.assert_not_awaited()


@pytest.mark.asyncio
async def test_build_local_store_no_services():
    """No services at all (and website_configs left unset, as the container path calls it) must
    self-build local Postgres without raising — guards the empty service list + website_configs=None
    default. The instance/provider land on self; the spec is returned."""
    from agent_env.providers.env_state import EnvStateInstance, LOCAL_POSTGRES_STATE_TYPE

    gp = EnvironmentGatewayProvider()
    gp._state_provider = LocalPostgresStateProvider()  # normally set by create_gateway

    async def _stand_up(spec):
        return "servicedb"

    await gp._build_local_store([], _stand_up)
    assert isinstance(gp._state_instance, EnvStateInstance)
    assert gp._state_instance.state_type == LOCAL_POSTGRES_STATE_TYPE
    assert gp._state_instance.metadata == {"host": "servicedb"}


@pytest.mark.asyncio
async def test_build_local_store_dedups_service_names_from_mcp_and_websites():
    """environment_names are derived inside _build_local_store from BOTH MCP servers and websites
    (deduplicated by environment_name) and passed to store_spec — one schema per distinct name."""
    gp = EnvironmentGatewayProvider()
    gp._state_provider = LocalPostgresStateProvider()  # normally set by create_gateway
    seen_names: list = []
    _real_store_spec = LocalPostgresStateProvider.store_spec

    def _spy_store_spec(self, names):
        seen_names.append(names)
        return _real_store_spec(self, names)

    async def _stand_up(spec):
        return "servicedb"

    with patch.object(LocalPostgresStateProvider, "store_spec", _spy_store_spec):
        await gp._build_local_store(
            [MCPServerConfig(image="mcp-slack", environment_name="slack")],
            _stand_up,
            website_configs=[
                WebsiteConfig(backend_image="shop-be", frontend_image="shop-fe", environment_name="shop"),
                # shares a environment_name with the MCP server -> deduped
                WebsiteConfig(backend_image="slack-be", frontend_image="slack-fe", environment_name="slack"),
            ],
        )
    assert seen_names == [["slack", "shop"]]


@pytest.mark.asyncio
async def test_install_changelog_triggers_delegates_to_provider():
    """The gateway shim delegates changelog install to the state provider, supplying a
    store_exec that runs the provider's psql argv against the db sandbox (container mode)."""
    from agent_env.env.envs.service_db import DB_NAME, DB_USER

    gp = EnvironmentGatewayProvider()
    gp._state_provider = LocalPostgresStateProvider()
    gp._state_instance = LocalPostgresStateProvider.default_instance()
    db_sb = _FakeSandbox("db-5432", SERVICE_DB_PORT, "tcp://db.modal.host:5432")
    gp._db_sandbox = db_sb

    await gp.install_changelog_triggers("slack")

    # The provider built the psql argv; the gateway's store_exec ran it on the db sandbox.
    assert db_sb.exec_calls == [
        ("psql", "-U", DB_USER, "-d", DB_NAME, "-c", "SELECT _install_changelog_triggers('slack')"),
    ]


@pytest.mark.asyncio
async def test_install_changelog_triggers_noop_without_state():
    """No implicit local default: if no state provider/instance is set (e.g. a standalone env
    reattached without acquiring a store), install is a no-op — it skips rather than guessing a
    local backend or raising (a store-less deploy has no changelog to install)."""
    # Must not raise and must not touch a store (no sandbox is wired).
    await EnvironmentGatewayProvider().install_changelog_triggers("slack")


def test_create_docker_compose_requires_explicit_provider():
    """provider is a required keyword-only arg — no implicit Local default — so every caller
    (live deploy, export, snapshot) declares its backend at the call site."""
    with pytest.raises(TypeError):
        EnvironmentGatewayProvider().create_docker_compose(mcp_servers=[])


# --- remote_postgres backend wiring -------------------------------------------

@pytest.mark.asyncio
async def test_install_changelog_triggers_noop_when_no_state_provider_but_sandbox_wired():
    """A db sandbox is wired but no state provider => still a no-op, NOT a silent local-Postgres
    assumption (which would be wrong for a remote backend). Nothing runs against the store."""
    gp = EnvironmentGatewayProvider()  # _state_provider stays None
    db_sb = _FakeSandbox("db-5432", SERVICE_DB_PORT, "tcp://db.modal.host:5432")
    gp._db_sandbox = db_sb

    await gp.install_changelog_triggers("slack")  # must not raise

    assert db_sb.exec_calls == []  # nothing ran — no fallback to local psql


def test_compose_remote_renders_probe_and_points_at_remote():
    """External backend: no servicedb/pgweb/db-mcp store containers, but the backend's OWN readiness
    probe is rendered, clients depend_on it, and per-service DATABASE_URL + gateway SERVICE_DB_URL
    point at the remote run-db handle."""
    from agent_env.providers.env_state import EnvStateInstance
    from tst.unit.providers.env_state.fakes import ExternalDbStateProvider

    provider = ExternalDbStateProvider()
    db_url_base = "postgresql://runrole_x:pw@rds.example.internal:5432/run_x?sslmode=require"
    instance = EnvStateInstance(state_type=EXTERNAL_STATE_TYPE, _db_url_base=db_url_base)
    gp = EnvironmentGatewayProvider()
    compose = gp.create_docker_compose(
        mcp_servers=[MCPServerConfig(image="mcp-slack", environment_name="slack")],
        gateway_image="agent-gateway",
        gateway_port=18765,
        state_provider=provider,  # remote: renders no servicedb/sidecars regardless of config
        state_instance=instance,
    )
    # No local store or its direct-SQL sidecars — but the readiness probe IS rendered.
    assert "  servicedb:" not in compose
    assert "pgweb" not in compose and "db-mcp" not in compose
    assert f"  {EXTERNAL_READINESS_SERVICE}:" in compose
    # Clients gate on the probe via the same service_healthy mechanism as local.
    assert f"      {EXTERNAL_READINESS_SERVICE}:\n        condition: service_healthy" in compose
    # The MCP server's DATABASE_URL is the remote base scoped to its schema.
    assert f"DATABASE_URL={provider.url_for_environment('slack', instance=instance)}" in compose
    # Gateway points at the remote base.
    assert f"SERVICE_DB_URL={db_url_base}" in compose


def test_each_service_a_compose_renders_is_asked_for_by_the_image_it_names():
    """What a VM gateway's stack notes for a service its lookup doesn't find."""
    from agent_env.env.envs.service_db import ServiceDBConfig

    compose = EnvironmentGatewayProvider().create_docker_compose(
        mcp_servers=[MCPServerConfig(image="mcp-slack", environment_name="slack")],
        gateway_image="agent-gateway",
        state_provider=LocalPostgresStateProvider(service_db_config=ServiceDBConfig()),
        state_instance=LocalPostgresStateProvider.default_instance(),
    )

    images = _service_images(compose)

    assert list(images) == _compose_services(compose)
    assert (images["slack"], images["gateway"], images["servicedb"]) == ("mcp-slack", "agent-gateway",
                                                                         ServiceDBConfig().db_image)


def test_an_image_the_local_store_starts_is_asked_for_with_its_artifacts_identity_and_any_other_without():
    """Container mode's servicedb, pgweb and db-mcp get the identities a VM's compose stack gives them."""
    gp = EnvironmentGatewayProvider()
    store = _image("pg:16").model_copy(update={"image_digest": "sha256:" + "d" * 64})
    gp._state_provider = MagicMock(store_images_to_load=lambda: [store, _image("pgweb:v1")])

    assert gp._asked_store_image("pg:16") == RanImage("pg:16", identity="registry:sha256:" + "d" * 64)
    assert gp._asked_store_image("postgres:16-alpine") == RanImage("postgres:16-alpine")


def test_compose_local_still_renders_servicedb():
    """Sanity: a LocalPostgres provider still renders the local servicedb service + healthcheck."""
    from agent_env.env.envs.service_db import ServiceDBConfig

    gp = EnvironmentGatewayProvider()
    compose = gp.create_docker_compose(
        mcp_servers=[MCPServerConfig(image="mcp-slack", environment_name="slack")],
        gateway_image="agent-gateway",
        state_provider=LocalPostgresStateProvider(service_db_config=ServiceDBConfig()),
        state_instance=LocalPostgresStateProvider.default_instance(),
    )
    assert "  servicedb:" in compose
    assert "condition: service_healthy" in compose


@pytest.mark.parametrize("extra_hosts", [(), ("host.docker.internal:host-gateway",)])
def test_compose_maps_extra_hosts_into_the_gateway(extra_hosts):
    """The gateway calls out to agents, as a trigger's executor, so it carries the sandbox's host mappings."""
    from agent_env.env.envs.service_db import ServiceDBConfig

    compose = EnvironmentGatewayProvider().create_docker_compose(
        mcp_servers=[MCPServerConfig(image="mcp-slack", environment_name="slack")],
        gateway_image="agent-gateway",
        state_provider=LocalPostgresStateProvider(service_db_config=ServiceDBConfig()),
        state_instance=LocalPostgresStateProvider.default_instance(),
        extra_hosts=extra_hosts,
    )

    services = yaml.safe_load(compose)["services"]
    mapped = {name: service["extra_hosts"] for name, service in services.items() if "extra_hosts" in service}
    assert mapped == ({GATEWAY_SERVICE_NAME: list(extra_hosts)} if extra_hosts else {})


def test_compose_reads_every_servers_card_and_mcp_on_its_mcp_port_the_website_browsers_included():
    """The gateway's REST proxy, which it reads each server's card and extensions through, points at the server's MCP
    port, where its MCP connection and health check are: the website browser's too, whose recorder fronts that port."""
    from agent_env.env.envs.service_db import ServiceDBConfig

    compose = EnvironmentGatewayProvider().create_docker_compose(
        mcp_servers=[MCPServerConfig(image="mcp-slack", environment_name="slack"),
                     MCPServerConfig(image="browser", environment_name="website-browser")],
        gateway_image="agent-gateway",
        gateway_port=18765,
        state_provider=LocalPostgresStateProvider(service_db_config=ServiceDBConfig()),
        state_instance=LocalPostgresStateProvider.default_instance(),
    )

    services = yaml.safe_load(compose)["services"]
    gateway = dict(item.split("=", 1) for item in services[GATEWAY_SERVICE_NAME]["environment"])
    assert gateway["REST_PROXY_URLS"] == "mcp-slack=http://slack:18765,mcp-website-browser=http://website-browser:18765"
    assert (gateway["INTERNAL_MCP_SERVERS"], gateway["INTERNAL_MCP_PORT"]) == ("slack,website-browser", "18765")
    assert "18765" in services["website-browser"]["healthcheck"]["test"][1]


@pytest.mark.parametrize("browsing", [True, False], ids=["with-browser", "without"])
def test_the_website_browser_reaches_only_the_gateway_and_the_sites_and_no_database(browsing):
    from agent_env.env.envs.service_db import ServiceDBConfig

    sites = ["website-network"] if browsing else []
    mcp_servers = [MCPServerConfig(image="mcp-slack", environment_name="slack"),
                   MCPServerConfig(image="browser", environment_name="website-browser",
                                   **({"networks": ("website-network",)} if browsing else {}))]
    website_configs = [WebsiteConfig(backend_image="shop-be", frontend_image="shop-fe", environment_name="shop"),
                       WebsiteConfig(backend_image="notes-be", frontend_image=None, environment_name="notes")]
    provider = EnvironmentGatewayProvider()
    compose = yaml.safe_load(provider.create_docker_compose(
        mcp_servers=mcp_servers,
        gateway_image="agent-gateway",
        gateway_port=18765,
        website_configs=website_configs,
        state_provider=LocalPostgresStateProvider(service_db_config=ServiceDBConfig(db_web_image="pgweb", db_mcp_image="db-mcp")),
        state_instance=LocalPostgresStateProvider.default_instance(),
    ))

    networks = {name: service["networks"] for name, service in compose["services"].items()}
    assert networks == {
        "servicedb": ["env-network"], "pgweb": ["env-network"], "db-mcp": ["env-network"],
        "slack": ["env-network"], "website-browser": sites or ["env-network"],
        GATEWAY_SERVICE_NAME: ["env-network", *sites],
        "shop-website-backend": ["env-network"], "shop-website-frontend": ["env-network", *sites],
        "notes-website-backend": ["env-network", *sites],
    }
    assert list(compose["networks"]) == ["env-network", *sites]
    browser = compose["services"]["website-browser"]
    database = ("depends_on" in browser, any(e.startswith("DATABASE_URL=") for e in browser["environment"]))
    assert database == (not browsing, not browsing)
    assert provider._all_environments(mcp_servers, website_configs) == [
        "slack", *([] if browsing else ["website-browser"]), "shop", "notes"]


# --- sidecar rendering --------------------------------------------------------

class _FakeImageArtifact:
    """Stand-in DockerImageArtifact: create_docker_compose only reads `.image_name`
    (the tag load_docker_images restores on the VM)."""
    def __init__(self, image_name):
        self.image_name = image_name


def _sidecar_with_secret():
    return SidecarConfig(
        environment_name="relay",
        image_artifact=_FakeImageArtifact("ecr/relay:1.0.4"),
        container_port=8000,
        host_port=18768,
        env={
            "RELAY_MODE": "remote",
            "UPSTREAM_URL": "https://upstream.sandbox.example.com/abc",
            "UPSTREAM_PORT": "5000",
            "UPSTREAM_CLIENT_SECRET": "s3cr3t-token-value",
        },
    )


def _compose_with_sidecar():
    """One MCP server plus a sidecar carrying a secret in its env."""
    from agent_env.env.envs.service_db import ServiceDBConfig

    gp = EnvironmentGatewayProvider()
    return gp.create_docker_compose(
        mcp_servers=[MCPServerConfig(image="mcp-slack", environment_name="slack")],
        gateway_image="agent-gateway",
        gateway_port=18765,
        sidecars=[_sidecar_with_secret()],
        control_token="ctl-token-value",
        # Explicit ServiceDBConfig so rendering never resolves the default-db env
        # from the store (which would hit the network — blocked in unit tests).
        state_provider=LocalPostgresStateProvider(service_db_config=ServiceDBConfig()),
        state_instance=LocalPostgresStateProvider.default_instance(),
    )


def test_sidecar_image_is_the_artifact_image_name():
    """The compose image tag is the side-loaded artifact's image_name (so it matches what
    load_docker_images restores on the VM) — no external registry ref is invented."""
    assert _sidecar_with_secret().image == "ecr/relay:1.0.4"


def test_sidecar_rendered_as_compose_service():
    """The sidecar becomes its own compose service: image, env (incl. the secret), a published
    host->container port, and the shared env-network. Its env rides `environment:`, not a cmdline."""
    compose = _compose_with_sidecar()
    assert "  relay:" in compose
    assert "    image: ecr/relay:1.0.4" in compose
    assert "      - RELAY_MODE=remote" in compose
    assert "      - UPSTREAM_URL=https://upstream.sandbox.example.com/abc" in compose
    assert '      - "18768:8000"' in compose
    assert "restart: unless-stopped" in compose
    # The secret reaches the container via the compose environment block.
    assert "      - UPSTREAM_CLIENT_SECRET=s3cr3t-token-value" in compose


def test_no_sidecars_renders_no_extra_service():
    """An env that passes no sidecars gets no sidecar service."""
    from agent_env.env.envs.service_db import ServiceDBConfig

    gp = EnvironmentGatewayProvider()
    compose = gp.create_docker_compose(
        mcp_servers=[MCPServerConfig(image="mcp-slack", environment_name="slack")],
        gateway_image="agent-gateway",
        state_provider=LocalPostgresStateProvider(service_db_config=ServiceDBConfig()),
        state_instance=LocalPostgresStateProvider.default_instance(),
    )
    assert "  relay:" not in compose


def test_compose_hands_the_control_token_to_the_gateway_alone():
    from agent_env.env.envs.service_db import ServiceDBConfig

    services = yaml.safe_load(_compose_with_sidecar())["services"]
    holders = {name: [item for item in service.get("environment", []) if item.startswith("AGENTENV_CONTROL_TOKEN=")]
               for name, service in services.items()}
    assert {name: items for name, items in holders.items() if items} == {
        GATEWAY_SERVICE_NAME: ["AGENTENV_CONTROL_TOKEN=ctl-token-value"]}
    assert "AGENTENV_CONTROL_TOKEN" not in EnvironmentGatewayProvider().create_docker_compose(
        mcp_servers=[MCPServerConfig(image="mcp-slack", environment_name="slack")], gateway_image="agent-gateway",
        state_provider=LocalPostgresStateProvider(service_db_config=ServiceDBConfig()),
        state_instance=LocalPostgresStateProvider.default_instance())


@pytest.mark.parametrize("require_role_tokens, rendered", [(True, ["REQUIRE_ROLE_TOKENS=true"]), (False, [])])
def test_compose_tells_the_gateway_alone_to_require_role_tokens_when_the_deploy_asks(require_role_tokens, rendered):
    from agent_env.env.envs.service_db import ServiceDBConfig

    services = yaml.safe_load(EnvironmentGatewayProvider().create_docker_compose(
        mcp_servers=[MCPServerConfig(image="mcp-slack", environment_name="slack")], gateway_image="agent-gateway",
        state_provider=LocalPostgresStateProvider(service_db_config=ServiceDBConfig()),
        state_instance=LocalPostgresStateProvider.default_instance(), control_token="ctl-token-value",
        require_role_tokens=require_role_tokens))["services"]
    told = {name: [item for item in service.get("environment", []) if item.startswith("REQUIRE_ROLE_TOKENS")]
            for name, service in services.items()}
    assert {name: items for name, items in told.items() if items} == ({GATEWAY_SERVICE_NAME: rendered} if rendered else {})


def test_the_compose_services_a_deploy_logs_are_its_rendered_services_and_none_of_its_networks():
    shop = WebsiteConfig(backend_image="shop-be", frontend_image="shop-fe", environment_name="shop")
    for compose in (_compose_with_sidecar(),
                    _compose_for([MCPServerConfig(image="mcp-slack", environment_name="slack")], [shop])):
        networks = yaml.safe_load(compose)["networks"]
        assert networks and _compose_services(compose) == list(yaml.safe_load(compose)["services"])
        assert not set(networks) & set(_compose_services(compose))


@pytest.mark.parametrize("names", [("cf-access-client-id", "cf-access-client-secret"), ()], ids=["named", "none"])
def test_compose_gives_the_gateway_the_names_of_the_providers_request_headers_alone(names, monkeypatch):
    from agent_env.env.envs.service_db import ServiceDBConfig

    monkeypatch.setattr(env_gateway_provider, "sandbox_request_header_names", lambda: names)
    compose = EnvironmentGatewayProvider().create_docker_compose(
        mcp_servers=[MCPServerConfig(image="mcp-slack", environment_name="slack")],
        gateway_image="agent-gateway",
        website_configs=[WebsiteConfig(backend_image="notes-be", frontend_image=None, environment_name="notes")],
        state_provider=LocalPostgresStateProvider(service_db_config=ServiceDBConfig()),
        state_instance=LocalPostgresStateProvider.default_instance(),
    )

    services = yaml.safe_load(compose)["services"]
    named = {name: [entry for entry in service.get("environment") or [] if "PROVIDER_REQUEST_HEADERS" in entry]
             for name, service in services.items()}
    expected = {GATEWAY_SERVICE_NAME: [f"AGENTENV_PROVIDER_REQUEST_HEADERS={','.join(names)}"]} if names else {}
    assert {name: entries for name, entries in named.items() if entries} == expected


@pytest.mark.asyncio
async def test_acquire_state_for_deploy_local_returns_none():
    """Local Postgres cannot be pre-provisioned (its container's host doesn't exist yet), so the
    helper returns None and the gateway self-provisions it. Covers the default (env_state_type=None)."""
    from agent_env.providers.env_state import acquire_state_for_deploy

    assert await acquire_state_for_deploy() is None
    assert await acquire_state_for_deploy(env_state_type="local_postgres") is None


@pytest.mark.asyncio
async def test_create_gateway_consumes_external_instance(registered_external_provider):
    """create_gateway records a pre-acquired external instance up front — deriving the consume-only
    provider from its state_type — so the deploy paths + close() read it off self. It does NOT
    re-acquire, and it no longer threads the instance as a deploy-path kwarg."""
    from agent_env.env.gateway import GatewayMode
    from agent_env.providers.sandbox_providers.modal_vm_sandbox import ModalVmSandboxProvider
    from agent_env.providers.env_state import EnvStateInstance
    from tst.unit.providers.env_state.fakes import ExternalDbStateProvider

    gp = EnvironmentGatewayProvider()
    gp._deploy_via_vm = AsyncMock(return_value="VM_RESULT")
    external = EnvStateInstance(
        state_type=EXTERNAL_STATE_TYPE,
        _db_url_base="postgresql://r:pw@rds.example.internal:5432/run_x?sslmode=require",
    )

    await gp.create_gateway(
        sandbox_provider=ModalVmSandboxProvider(),
        mcp_servers=[MCPServerConfig(image="mcp-a", environment_name="a")],
        mcp_server_images=[_image("mcp-a")],
        gateway_mode=GatewayMode.PERFORMANCE,
        state_instance=external,
    )
    # Consumed up front: instance recorded as-is + consume-only provider derived from its tag.
    assert gp._state_instance is external
    assert isinstance(gp._state_provider, ExternalDbStateProvider)
    # The deploy path reads it off self — not passed as a kwarg anymore.
    _, kwargs = gp._deploy_via_vm.call_args
    assert "state_instance" not in kwargs


@pytest.mark.asyncio
async def test_create_gateway_local_sets_provider_but_defers_instance():
    """With no external instance (local Postgres), create_gateway sets the local state PROVIDER
    immediately (so the store-image + compose wiring can go through it) but leaves _state_instance
    unset — the deploy path self-builds the instance (its container's host doesn't exist yet)."""
    from agent_env.env.gateway import GatewayMode
    from agent_env.providers.sandbox_providers.modal_vm_sandbox import ModalVmSandboxProvider

    gp = EnvironmentGatewayProvider()
    gp._deploy_via_vm = AsyncMock(return_value="VM_RESULT")

    await gp.create_gateway(
        sandbox_provider=ModalVmSandboxProvider(),
        mcp_servers=[MCPServerConfig(image="mcp-a", environment_name="a")],
        mcp_server_images=[_image("mcp-a")],
        gateway_mode=GatewayMode.PERFORMANCE,
    )
    assert gp._state_instance is None  # instance self-built later in the deploy path
    assert isinstance(gp._state_provider, LocalPostgresStateProvider)


@pytest.mark.asyncio
async def test_close_tears_down_env_state_then_sandboxes():
    """close() releases the acquired env state (drops the per-run DB for remote) and still
    terminates sandboxes even if teardown fails."""
    class _RecordingProvider:
        def __init__(self):
            self.torn = "not-called"

        async def teardown(self, instance):
            self.torn = instance

    gp = EnvironmentGatewayProvider()
    provider = _RecordingProvider()
    gp._state_provider = provider
    gp._state_instance = "INSTANCE"
    await gp.close()
    assert provider.torn == "INSTANCE"
    assert gp._state_provider is None and gp._state_instance is None


@pytest.mark.asyncio
async def test_close_teardown_failure_does_not_block_sandbox_teardown():
    class _BoomProvider:
        async def teardown(self, instance):
            raise RuntimeError("teardown failed")

    gp = EnvironmentGatewayProvider()
    gp._state_provider = _BoomProvider()
    gp._state_instance = "INSTANCE"
    fake = _FakeSandbox("sb1", 8000, "https://a.modal.host")
    gp._container_sandboxes = [fake]
    await gp.close()  # must not raise
    assert fake.terminated


def test_needs_local_postgres_reflects_provider_type():
    """The single local-vs-external check driving image loading / store standup / init: True only
    for a LocalPostgres provider (servicedb images + containers are pulled/rendered iff local)."""
    from agent_env.providers.env_state import LocalPostgresStateProvider
    from tst.unit.providers.env_state.fakes import ExternalDbStateProvider

    gp = EnvironmentGatewayProvider()
    assert gp._needs_local_postgres is False  # no provider set yet
    gp._state_provider = LocalPostgresStateProvider()
    assert gp._needs_local_postgres is True
    gp._state_provider = ExternalDbStateProvider()
    assert gp._needs_local_postgres is False


@pytest.mark.asyncio
@pytest.mark.parametrize("overrides, browser_name", [
    ({}, "website-browser"),
    ({"website_browser_env_id": "wb-run"}, "wb-run"),
], ids=["configured-default", "run-override"])
async def test_deploy_via_vm_adds_the_website_browser_and_prepares_schemas_without_it(overrides, browser_name):
    """The gateway auto-adds the browser MCP when websites are present, the run's own when it names one, on the sites'
    network alone, then drives stage 2 (prepare) with the post-append service list, which leaves the browser out:
    it reaches no database, so a remote store provisions it no schema."""
    from agent_env.config import run_env_ids
    from agent_env.env.gateway import GatewayMode
    from agent_env.providers.env_state import DatabaseStateProvider

    gp = EnvironmentGatewayProvider()
    # An external (consume-only) DB provider whose prepare we spy on; not local, so the VM path
    # skips the local store-build/image-load entirely.
    state_provider = MagicMock(spec=DatabaseStateProvider)
    state_provider.prepare = AsyncMock()
    gp._state_provider = state_provider
    gp._state_instance = MagicMock()

    sandbox = AsyncMock()
    sandbox_provider = MagicMock()
    sandbox_provider.create_vm = AsyncMock(return_value=sandbox)

    class _Stop(Exception):
        """Abort right after prepare — the rest of the VM deploy needs a real VM."""

    def _fake_env_get(env_id, *a, **k):
        env = MagicMock(docker_image_artifact=_loadable(env_id), reaches=None)
        env.environment_name = "website-browser" if env_id == "wb-id" else env_id
        return env

    with run_env_ids(overrides), patch("agent_env.env.env.Env.get", side_effect=_fake_env_get), \
         patch("agent_env.config.get_config", return_value=MagicMock(
             default_gateway_env_id="gw-id", default_website_browser_env_id="wb-id")), \
         patch.object(gp, "create_docker_compose", side_effect=_Stop) as compose:
        with pytest.raises(_Stop):
            await gp._deploy_via_vm(
                sandbox_provider=sandbox_provider,
                mcp_servers=[MCPServerConfig(image="mcp-slack", environment_name="slack")],
                mcp_server_images=[_loadable("mcp-slack")],
                gateway_port=18765,
                website_configs=[WebsiteConfig(backend_image="b", frontend_image="f", environment_name="shop")],
                website_images=[_loadable("b"), _loadable("f")],
                gateway_mode=GatewayMode.PERFORMANCE,
                ttl_seconds=60,
                disk_size_gb=10,
                mcp_server_name="crm",
            )

    state_provider.prepare.assert_awaited_once()
    names = state_provider.prepare.call_args.args[0]
    assert set(names) == {"slack", "shop"}
    assert compose.call_args.kwargs["mcp_server_name"] == "crm"
    browser = next(s for s in compose.call_args.kwargs["mcp_servers"] if s.environment_name == browser_name)
    assert browser == MCPServerConfig(image=browser.image, environment_name=browser_name, networks=("website-network",))


@pytest.mark.asyncio
async def test_deploy_via_vm_side_loads_sidecar_image():
    """A sidecar's image_artifact is side-loaded onto the VM via load_docker_images alongside
    the gateway/MCP images — so `docker compose up` never pulls it from a registry."""
    from agent_env.env.gateway import GatewayMode
    from agent_env.providers.env_state import DatabaseStateProvider

    gp = EnvironmentGatewayProvider()
    state_provider = MagicMock(spec=DatabaseStateProvider)
    state_provider.prepare = AsyncMock()
    gp._state_provider = state_provider
    gp._state_instance = MagicMock()

    sandbox = AsyncMock()
    sandbox_provider = MagicMock()
    sandbox_provider.create_vm = AsyncMock(return_value=sandbox)

    sidecar_art = _loadable("ecr/relay:1.0.4")
    gateway_port, sidecar_port = 18765, 18768

    class _Stop(Exception):
        pass

    def _fake_env_get(env_id, *a, **k):
        env = MagicMock(docker_image_artifact=_loadable(env_id)); env.environment_name = env_id; return env

    with patch("agent_env.env.env.Env.get", side_effect=_fake_env_get), \
         patch("agent_env.config.get_config", return_value=MagicMock(default_gateway_env_id="gw-id")), \
         patch.object(gp, "create_docker_compose", side_effect=_Stop):
        with pytest.raises(_Stop):
            await gp._deploy_via_vm(
                sandbox_provider=sandbox_provider,
                mcp_servers=[MCPServerConfig(image="mcp-slack", environment_name="slack")],
                mcp_server_images=[_loadable("mcp-slack")],
                gateway_port=gateway_port,
                website_configs=None,
                website_images=None,
                gateway_mode=GatewayMode.PERFORMANCE,
                ttl_seconds=60,
                disk_size_gb=10,
                sidecars=[SidecarConfig(
                    environment_name="relay", image_artifact=sidecar_art,
                    container_port=8000, host_port=sidecar_port,
                )],
            )

    sandbox.load_docker_images.assert_awaited_once()
    loaded = sandbox.load_docker_images.call_args.args[0]
    assert sidecar_art in loaded, "sidecar image_artifact was not side-loaded onto the VM"
    # The VM exposes the gateway and the sidecars, and no port of pgweb's or db-mcp's: the gateway serves both.
    assert sandbox_provider.create_vm.call_args.kwargs["exposed_ports"] == [gateway_port, sidecar_port]


# --- name injection: SERVICE_NAME + ENVIRONMENT_NAME --------------------------
#
# The compose emitter injects the env's own name into every environment container so the
# server can identify itself (agentenv-protocol resolves its EnvironmentCard name from it).
# During the service_name -> environment_name rename BOTH vars are emitted with the same
# value; a later pass drops SERVICE_NAME once the fleet reads ENVIRONMENT_NAME.

# Deliberately un-guessable values: the name shares no substring with the image, so a wrong
# substitution (image tag, compose service name, schema) is visible rather than accidentally right.
_ENV_NAME = "quebec-crm"
_ENV_IMAGE = "ecr/mcp-zulu:9.9.9"
_SITE_NAME = "sierra-shop"


def _compose_for(mcp_servers, website_configs=None):
    """Render a compose the way a live deploy does. Explicit ServiceDBConfig so rendering never
    resolves the default-db env from the store (which would hit the network — blocked here)."""
    from agent_env.env.envs.service_db import ServiceDBConfig

    return EnvironmentGatewayProvider().create_docker_compose(
        mcp_servers=list(mcp_servers),
        gateway_image="agent-gateway",
        gateway_port=18765,
        website_configs=list(website_configs) if website_configs else None,
        state_provider=LocalPostgresStateProvider(service_db_config=ServiceDBConfig()),
        state_instance=LocalPostgresStateProvider.default_instance(),
    )


def _service_block(compose: str, service_name: str) -> list[str]:
    """The lines of one compose service — from `  <name>:` to the next 2-space-indented key — so
    an assertion can never be satisfied by an env line belonging to a neighbouring container."""
    lines = compose.splitlines()
    start = lines.index(f"  {service_name}:")
    for i, line in enumerate(lines[start + 1:], start + 1):
        if line.startswith("  ") and not line.startswith("   "):
            return lines[start:i]
    return lines[start:]


def _env_values(block: list[str], key: str) -> list[str]:
    """Every value bound to `key` by a `      - KEY=VALUE` line, in emission order (compose
    applies last-wins for repeated keys, so the order is behaviour, not cosmetics)."""
    prefix = f"      - {key}="
    return [line[len(prefix):] for line in block if line.startswith(prefix)]


def test_mcp_server_gets_both_service_name_and_environment_name():
    """Dual-inject: one MCP container's own block carries BOTH names, bound once each to
    the same value, so a server reading either var during the migration resolves the same identity."""
    compose = _compose_for([MCPServerConfig(image=_ENV_IMAGE, environment_name=_ENV_NAME)])
    block = _service_block(compose, _ENV_NAME)

    assert _env_values(block, "SERVICE_NAME") == [_ENV_NAME]
    assert _env_values(block, "ENVIRONMENT_NAME") == [_ENV_NAME]
    # Both land inside the fixed block, ahead of DATABASE_URL — not appended after the container's
    # other env (which is where a caller override goes, see the shadowing test).
    assert block.index(f"      - ENVIRONMENT_NAME={_ENV_NAME}") < block.index("    healthcheck:")


def test_website_backend_gets_both_service_name_and_environment_name():
    """Website backends are environments too (their own schema), so they get the same pair. The
    frontend is a static container with no identity and keeps carrying neither."""
    compose = _compose_for(
        [],
        website_configs=[WebsiteConfig(
            backend_image="ecr/shop-be:1", frontend_image="ecr/shop-fe:1", environment_name=_SITE_NAME,
        )],
    )
    backend = _service_block(compose, f"{_SITE_NAME}-website-backend")

    assert _env_values(backend, "SERVICE_NAME") == [_SITE_NAME]
    assert _env_values(backend, "ENVIRONMENT_NAME") == [_SITE_NAME]

    frontend = _service_block(compose, f"{_SITE_NAME}-website-frontend")
    assert _env_values(frontend, "SERVICE_NAME") == []
    assert _env_values(frontend, "ENVIRONMENT_NAME") == []


def test_each_website_backend_gets_a_session_secret_of_its_own():
    compose = _compose_for([], website_configs=[
        WebsiteConfig(backend_image="ecr/shop-be:1", frontend_image=None, environment_name="shop"),
        WebsiteConfig(backend_image="ecr/notes-be:1", frontend_image=None, environment_name="notes"),
    ])
    (shop,) = _env_values(_service_block(compose, "shop-website-backend"), SESSION_SECRET_ENV)
    (notes,) = _env_values(_service_block(compose, "notes-website-backend"), SESSION_SECRET_ENV)
    assert re.fullmatch(r"[0-9a-f]{64}", shop) and re.fullmatch(r"[0-9a-f]{64}", notes) and shop != notes


def test_the_gateway_is_handed_each_synthetic_sites_stored_names_and_the_sites_it_lists_by_name():
    compose = _compose_for([], website_configs=[
        WebsiteConfig(backend_image="b", frontend_image=None, environment_name="shop",
                      domains=("shop.test", "*.shop.test"), listed_by_name=True),
        WebsiteConfig(backend_image="b", frontend_image=None, environment_name="notes", listed_by_name=True),
        WebsiteConfig(backend_image="b", frontend_image=None, environment_name="docs", domains=("docs.test",)),
        WebsiteConfig(backend_image="b", frontend_image=None, environment_name="github", live=True,
                      domains=("github.com",), listed_by_name=True),
    ])
    gateway = _service_block(compose, "gateway")
    assert _env_values(gateway, WEBSITE_NAMES_ENV) == ["shop=shop.test|*.shop.test,docs=docs.test"]
    assert _env_values(gateway, WEBSITE_LISTED_BY_NAME_ENV) == ["shop,notes"]
    plain = _service_block(_compose_for([], website_configs=[
        WebsiteConfig(backend_image="b", frontend_image=None, environment_name="notes")]), "gateway")
    assert _env_values(plain, WEBSITE_NAMES_ENV) == _env_values(plain, WEBSITE_LISTED_BY_NAME_ENV) == []


def test_injected_names_are_the_environment_name_not_the_image_or_container_name():
    """Both vars carry environment_name verbatim. The image tags here differ from the names, and
    the website backend's container name is `<name>-website-backend`, so substituting the wrong
    field (image, compose service name) cannot coincidentally produce the expected value."""
    compose = _compose_for(
        [MCPServerConfig(image=_ENV_IMAGE, environment_name=_ENV_NAME)],
        website_configs=[WebsiteConfig(
            backend_image="ecr/shop-be:1", frontend_image="ecr/shop-fe:1", environment_name=_SITE_NAME,
        )],
    )
    mcp = _service_block(compose, _ENV_NAME)
    backend = _service_block(compose, f"{_SITE_NAME}-website-backend")

    assert _env_values(mcp, "SERVICE_NAME") == _env_values(mcp, "ENVIRONMENT_NAME") == [_ENV_NAME]
    assert _env_values(backend, "SERVICE_NAME") == _env_values(backend, "ENVIRONMENT_NAME") == [_SITE_NAME]
    # ...and neither var picked up a neighbour's value or the image tag.
    assert _ENV_IMAGE not in _env_values(mcp, "SERVICE_NAME") + _env_values(mcp, "ENVIRONMENT_NAME")
    assert _SITE_NAME not in _env_values(mcp, "ENVIRONMENT_NAME")
    assert f"{_SITE_NAME}-website-backend" not in _env_values(backend, "ENVIRONMENT_NAME")


def test_extra_env_vars_shadow_both_names_symmetrically():
    """extra_env_vars are emitted AFTER the fixed block, so compose's last-wins makes a caller
    override effective — and identically for both keys: each override sits the same distance
    behind its fixed line, so overriding both keeps SERVICE_NAME and ENVIRONMENT_NAME in agreement."""
    compose = _compose_for([MCPServerConfig(
        image=_ENV_IMAGE,
        environment_name=_ENV_NAME,
        extra_env_vars={"SERVICE_NAME": "override-name", "ENVIRONMENT_NAME": "override-name"},
    )])
    block = _service_block(compose, _ENV_NAME)

    assert _env_values(block, "SERVICE_NAME") == [_ENV_NAME, "override-name"]
    assert _env_values(block, "ENVIRONMENT_NAME") == [_ENV_NAME, "override-name"]
    svc = [i for i, line in enumerate(block) if line.startswith("      - SERVICE_NAME=")]
    envn = [i for i, line in enumerate(block) if line.startswith("      - ENVIRONMENT_NAME=")]
    assert svc[1] - svc[0] == envn[1] - envn[0]


def test_extra_env_vars_overriding_only_service_name_diverges_the_pair():
    """Pinning what the code actually does: the shadowing is per-key, so a caller that overrides
    only the legacy SERVICE_NAME leaves ENVIRONMENT_NAME on the env's own name and the two
    disagree — the dual-inject does not keep an overridden pair in sync."""
    compose = _compose_for([MCPServerConfig(
        image=_ENV_IMAGE,
        environment_name=_ENV_NAME,
        extra_env_vars={"SERVICE_NAME": "override-name"},
    )])
    block = _service_block(compose, _ENV_NAME)

    assert _env_values(block, "SERVICE_NAME") == [_ENV_NAME, "override-name"]
    assert _env_values(block, "ENVIRONMENT_NAME") == [_ENV_NAME]


def test_service_name_still_emitted_until_fd1730_removes_it():
    """REGRESSION GUARD — the dual-inject is additive-only: SERVICE_NAME must keep being emitted
    for MCP servers AND website backends, because the deployed fleet still reads it. Dropping that
    line belongs to a later pass (after the fleet moves to ENVIRONMENT_NAME); until then it must
    fail here."""
    compose = _compose_for(
        [MCPServerConfig(image=_ENV_IMAGE, environment_name=_ENV_NAME)],
        website_configs=[WebsiteConfig(
            backend_image="ecr/shop-be:1", frontend_image="ecr/shop-fe:1", environment_name=_SITE_NAME,
        )],
    )
    assert f"      - SERVICE_NAME={_ENV_NAME}" in _service_block(compose, _ENV_NAME)
    assert f"      - SERVICE_NAME={_SITE_NAME}" in _service_block(compose, f"{_SITE_NAME}-website-backend")


def test_each_mcp_server_gets_its_own_scoped_name_pair():
    """Multi-server universes (the common case) scope the pair per container: every block binds
    both vars to its own env name and to no other server's — no leakage from the loop variable."""
    names = ["quebec-crm", "romeo-mail", "tango-docs"]
    compose = _compose_for([
        MCPServerConfig(image=f"ecr/mcp-{i}:1", environment_name=n) for i, n in enumerate(names)
    ])
    for name in names:
        block = _service_block(compose, name)
        assert _env_values(block, "SERVICE_NAME") == [name]
        assert _env_values(block, "ENVIRONMENT_NAME") == [name]
        assert not [n for n in names if n != name and n in "".join(block)]


def test_gateway_service_carries_neither_name_var():
    """The gateway is not an environment: it must not gain either var (its SERVICE_DB_URL is the
    only SERVICE_*-prefixed key it owns), so the dual-inject didn't widen who gets an identity."""
    compose = _compose_for([MCPServerConfig(image=_ENV_IMAGE, environment_name=_ENV_NAME)])
    gateway = _service_block(compose, "gateway")

    assert _env_values(gateway, "SERVICE_NAME") == []
    assert _env_values(gateway, "ENVIRONMENT_NAME") == []
    assert any(line.startswith("      - SERVICE_DB_URL=") for line in gateway)


@pytest.mark.asyncio
@pytest.mark.parametrize("provider, deploy_method", [(ModalSandboxProvider(), "_deploy_via_containers"), (_vm_provider(), "_deploy_via_vm")])
async def test_create_gateway_passes_the_env_name_to_both_deploy_paths(provider, deploy_method):
    """A declared name reaches the gateway on either provider."""
    gp = EnvironmentGatewayProvider()
    with patch.object(gp, deploy_method, new=AsyncMock(return_value=MagicMock())) as deploy:
        await gp.create_gateway(sandbox_provider=provider, mcp_servers=[], mcp_server_images=[], env_id="crm-suite", mcp_server_name="crm")
    assert deploy.call_args.kwargs["mcp_server_name"] == "crm"


@pytest.mark.asyncio
@pytest.mark.parametrize("provider, deploy_method", [(ModalSandboxProvider(), "_deploy_via_containers"), (_vm_provider(), "_deploy_via_vm")])
async def test_create_gateway_draws_a_random_env_name_when_none_is_declared(provider, deploy_method):
    gp = EnvironmentGatewayProvider()
    with patch.object(gp, deploy_method, new=AsyncMock(return_value=MagicMock())) as deploy:
        await gp.create_gateway(sandbox_provider=provider, mcp_servers=[], mcp_server_images=[], env_id="crm-suite")
    assert re.fullmatch(r"env\d{4}", deploy.call_args.kwargs["mcp_server_name"])


@pytest.mark.parametrize("name, rendered", [(None, "env"), ("crm", "crm"), ("a$b", "a$$b")])
def test_compose_writes_the_env_name_literally(name, rendered):
    """Default `env`, a declared name verbatim, and `$` escaped so compose does not interpolate it."""
    from agent_env.env.envs.service_db import ServiceDBConfig

    compose = EnvironmentGatewayProvider().create_docker_compose(
        mcp_servers=[MCPServerConfig(image="mcp-slack", environment_name="slack")],
        gateway_image="agent-gateway",
        state_provider=LocalPostgresStateProvider(service_db_config=ServiceDBConfig()),
        state_instance=LocalPostgresStateProvider.default_instance(),
        mcp_server_name=name,
    )
    assert f"      - MCP_SERVER_NAME={rendered}\n" in compose


_DIGEST = "sha256:" + "0" * 64
_ESCAPES = ["slack\nCOMPOSE_EOF\ntouch pwned", "slack\n    privileged: true", "a b", "-x", "$x", "it's", "[::1]:5000/x", ""]
_NAME_FIELDS = ["server_name", "website_name", "sidecar_name"]
_IMAGE_FIELDS = ["server_image", "backend_image", "frontend_image", "sidecar_image", "gateway_image"]


@pytest.mark.parametrize("field, value", [(field, value) for field in _NAME_FIELDS + _IMAGE_FIELDS for value in _ESCAPES]
                         + [(field, "a:b") for field in _NAME_FIELDS]
                         + [("mcp_server_name", value) for value in _ESCAPES if "\n" in value])
def test_compose_refuses_a_name_or_image_that_would_change_what_it_says(field, value):
    from agent_env.env.envs.service_db import ServiceDBConfig

    values = {"server_name": "slack", "server_image": "mcp-slack", "website_name": "shop", "backend_image": "shop-be",
              "frontend_image": "shop-fe", "sidecar_name": "proxy", "sidecar_image": "proxy", "gateway_image": "gw",
              "mcp_server_name": "crm", field: value}
    with pytest.raises(ValueError, match="Can't render the gateway's docker-compose.yml"):
        EnvironmentGatewayProvider().create_docker_compose(
            mcp_servers=[MCPServerConfig(image=values["server_image"], environment_name=values["server_name"])],
            website_configs=[WebsiteConfig(backend_image=values["backend_image"], frontend_image=values["frontend_image"],
                                           environment_name=values["website_name"])],
            sidecars=[SidecarConfig(environment_name=values["sidecar_name"], image_artifact=_image(values["sidecar_image"]),
                                    container_port=80, host_port=8080)],
            gateway_image=values["gateway_image"],
            state_provider=LocalPostgresStateProvider(service_db_config=ServiceDBConfig()),
            state_instance=LocalPostgresStateProvider.default_instance(),
            mcp_server_name=values["mcp_server_name"],
        )


def _render(mcp_servers, website_configs=None):
    from agent_env.env.envs.service_db import ServiceDBConfig

    return EnvironmentGatewayProvider().create_docker_compose(
        mcp_servers=mcp_servers, website_configs=website_configs, gateway_image="agent-gateway", gateway_port=18765,
        state_provider=LocalPostgresStateProvider(service_db_config=ServiceDBConfig()),
        state_instance=LocalPostgresStateProvider.default_instance())


@pytest.mark.parametrize("browser", ["playwright-mcp", "browseruse-mcp"])
def test_compose_takes_a_browser_of_any_name_and_refuses_an_env_named_like_it(browser):
    browser_server = MCPServerConfig(image="browser", environment_name=browser)
    shop = WebsiteConfig(backend_image="shop-be", frontend_image="shop-fe", environment_name="slack")

    services = yaml.safe_load(_render([MCPServerConfig(image="mcp-slack", environment_name="slack"), browser_server],
                                      [shop]))["services"]
    assert {browser, "slack", "slack-website-backend", "slack-website-frontend"} <= set(services)
    with pytest.raises(ValueError, match=f"two of its services would both be named '{browser}'"):
        _render([MCPServerConfig(image="mcp-x", environment_name=browser), browser_server], [shop])


@pytest.mark.parametrize("name", ["gateway", "servicedb", "pgweb", "db-mcp"])
def test_compose_refuses_an_env_named_like_a_service_every_gateway_deploy_runs(name):
    with pytest.raises(ValueError, match=f"environment name '{name}' is one a gateway deploy names its own containers"):
        _render([MCPServerConfig(image="mcp-x", environment_name=name)])


@pytest.mark.parametrize("name, image", [
    ("slack", "mcp-slack"), ("Items.v2_x-1", "localhost:5000/local/items-0123abcd:v1"),
    ("google_calendar", f"ghcr.io/acme/calendar:1.2@{_DIGEST}"), ("crm", f"public.ecr.aws/acme/crm@{_DIGEST}"),
    ("db", "a:b"), ("x", "084828598639.dkr.ecr.us-west-2.amazonaws.com/team/x__y:latest"),
])
def test_compose_takes_the_names_and_images_compose_and_docker_take(name, image):
    from agent_env.env.envs.service_db import ServiceDBConfig

    compose = yaml.safe_load(EnvironmentGatewayProvider().create_docker_compose(
        mcp_servers=[MCPServerConfig(image=image, environment_name=name)], gateway_image="gw",
        state_provider=LocalPostgresStateProvider(service_db_config=ServiceDBConfig()),
        state_instance=LocalPostgresStateProvider.default_instance(),
    ))
    assert compose["services"][name]["image"] == image


@pytest.mark.parametrize("field", ["db_image", "db_web_image", "db_mcp_image"])
def test_compose_refuses_a_state_store_image_that_would_change_what_it_says(field):
    from agent_env.env.envs.service_db import ServiceDBConfig

    config = ServiceDBConfig()
    setattr(config, field, "postgres:16\n    privileged: true")
    with pytest.raises(ValueError, match="state store's compose services"):
        EnvironmentGatewayProvider().create_docker_compose(
            mcp_servers=[MCPServerConfig(image="mcp-slack", environment_name="slack")], gateway_image="gw",
            state_provider=LocalPostgresStateProvider(service_db_config=config),
            state_instance=LocalPostgresStateProvider.default_instance(),
        )


@pytest.mark.parametrize("bad", ["slack\nCOMPOSE_EOF\ntouch pwned", "a b"])
@pytest.mark.asyncio
async def test_a_gateway_deploy_refuses_a_name_that_isnt_one_before_anything_starts(bad):
    gp = EnvironmentGatewayProvider()
    env = MCPServerEnv(id="mail", version=1, docker_image_artifact=_loadable("mcp-mail"), environment_name=bad)
    with patch("agent_env.providers.env_state.acquire_state_for_deploy", new=AsyncMock()) as acquire, \
         patch.object(gp, "_launch", new=AsyncMock()) as launch:
        with pytest.raises(ValueError, match="Can't deploy 'mail' behind a gateway"):
            await gp.deploy(env, _vm_provider())
    acquire.assert_not_awaited()
    launch.assert_not_awaited()


class _BashVm(VmSandbox):
    """A VM host that runs each script with bash in ``cwd`` and takes no stdin on exec; each of its execs counted in
    ``drops``, from 0, ends with no exit code and runs nothing."""

    def __init__(self, cwd, drops=()):
        self.sandbox_id, self.cwd, self.drops, self.execs = "vm-bash", cwd, set(drops), 0

    async def exec_with_output(self, *args):
        self.execs += 1
        if self.execs - 1 in self.drops:
            return -1, "", "closed with no exit"
        done = subprocess.run(["bash", "-c", args[-1]], cwd=self.cwd, capture_output=True, text=True)
        return done.returncode, done.stdout, done.stderr

    async def exec(self, *command):
        raise AssertionError("not used")

    async def terminate(self):
        pass


@pytest.mark.asyncio
@pytest.mark.parametrize("over_stdin", [True, False], ids=["stdin", "exec"])
async def test_a_written_file_holds_its_content_as_it_is_and_runs_none_of_it(tmp_path, over_stdin):
    content = "services:\nCOMPOSE_EOF\ntouch pwned\nINIT_EOF\n$(touch pwned) `touch pwned` 'it''s' %s \\n"
    host = LocalSandbox(work_dir=tmp_path) if over_stdin else _BashVm(tmp_path)
    path = "/app/docker-compose.yml" if over_stdin else str(tmp_path / "docker-compose.yml")

    await EnvironmentGatewayProvider._write_file(host, path, content)

    assert (tmp_path / "docker-compose.yml").read_text() == content + "\n"
    assert not (tmp_path / "pwned").exists()


@pytest.mark.asyncio
@pytest.mark.parametrize("dropped", [0, 1], ids=["mkdir", "write"])
async def test_a_file_written_over_exec_is_written_again_after_an_exec_that_ended_with_no_exit(
        tmp_path, monkeypatch, dropped):
    monkeypatch.setattr(asyncio, "sleep", AsyncMock())
    host = _BashVm(tmp_path, drops={dropped})

    await EnvironmentGatewayProvider._write_file(host, str(tmp_path / "docker-compose.yml"), "services: {}")

    assert (tmp_path / "docker-compose.yml").read_text() == "services: {}\n"


@pytest.mark.asyncio
async def test_a_file_written_over_exec_whose_every_try_ends_with_no_exit_is_raised(tmp_path, monkeypatch):
    monkeypatch.setattr(asyncio, "sleep", AsyncMock())

    with pytest.raises(RuntimeError, match=r"Writing .*docker-compose.yml failed \(exit -1\)"):
        await EnvironmentGatewayProvider._write_file(_BashVm(tmp_path, drops={0, 1, 2}),
                                                     str(tmp_path / "docker-compose.yml"), "services: {}")


@pytest.mark.asyncio
async def test_a_file_written_over_exec_whose_script_fails_is_raised_after_one_try_naming_its_exit(tmp_path, monkeypatch):
    monkeypatch.setattr(asyncio, "sleep", AsyncMock())
    (tmp_path / "a-file").write_text("")
    host = _BashVm(tmp_path)

    with pytest.raises(RuntimeError, match=r"Script failed \(exit 1\)"):
        await EnvironmentGatewayProvider._write_file(host, str(tmp_path / "a-file" / "sub" / "docker-compose.yml"),
                                                     "services: {}")

    assert host.execs == 1


@pytest.mark.asyncio
async def test_a_vm_deploy_writes_its_compose_file_over_stdin_on_no_command_line():
    from agent_env.env.gateway import GatewayMode
    from agent_env.providers.env_state import DatabaseStateProvider

    gp = EnvironmentGatewayProvider()
    gp._state_provider = MagicMock(spec=DatabaseStateProvider, prepare=AsyncMock())
    gp._state_instance = MagicMock()
    sandbox = AsyncMock()
    sandbox_provider = MagicMock(create_vm=AsyncMock(return_value=sandbox))
    compose = "services:\nCOMPOSE_EOF\ntouch pwned\n"

    class _Stop(Exception):
        """Abort at compose up: the files are written by then."""

    with patch("agent_env.env.env.Env.get", return_value=MagicMock(docker_image_artifact=_loadable("gw"))), \
         patch("agent_env.config.get_config", return_value=MagicMock(default_gateway_env_id="gw-id")), \
         patch.object(gp, "create_docker_compose", return_value=compose), \
         patch.object(gp, "_compose_up", side_effect=_Stop):
        with pytest.raises(_Stop):
            await gp._deploy_via_vm(
                sandbox_provider=sandbox_provider, mcp_servers=[MCPServerConfig(image="mcp-slack", environment_name="slack")],
                mcp_server_images=[_loadable("mcp-slack")], gateway_port=18765, website_configs=None, website_images=None,
                gateway_mode=GatewayMode.PERFORMANCE, ttl_seconds=60, disk_size_gb=10,
            )

    sandbox.write_secret_file.assert_any_await(f"{compose}\n".encode(), f"{GATEWAY_APP_DIR}/docker-compose.yml",
                                               max_retries=2)
    assert not any("COMPOSE_EOF" in call.args[0] for call in sandbox.exec_script.await_args_list)


_PROBE_CARD = {"name": "env1234", "children_environments": [
    {"name": "a", "capabilities": {"tools": [{"name": "a_list"}, {"name": "a_get"}]}},
    {"name": "b", "capabilities": {"tools": [{"name": "b_send"}]}},
]}


def _probed(mcp_url: str = "https://gw.example/mcp") -> DeployedGateway:
    return DeployedGateway(gateway_url="https://gw.example", mcp_url=mcp_url, environment_card=_PROBE_CARD)


def _probe_records(caplog) -> list[logging.LogRecord]:
    return [r for r in caplog.records if r.getMessage().startswith("env_deploy_tools_probe ")]


@pytest.mark.asyncio
@pytest.mark.parametrize("tools, status, missing", [
    ({"a_list", "a_get", "b_send", "get_time"}, "ok", ""),
    ({"a_list", "a_get"}, "missing", "b"),
    (set(), "missing", "a,b"),
], ids=["covered", "one-child-short", "zero-tools"])
async def test_probe_compares_the_gateway_tools_with_the_stored_card(monkeypatch, caplog, tools, status, missing):
    """Gateway-native tools (get_time) count toward the total but no child has to cover them."""
    monkeypatch.setattr(env_gateway_provider, "_tool_names", AsyncMock(return_value=tools))
    caplog.set_level(logging.INFO, logger=env_gateway_provider.logger.name)
    await env_gateway_provider._probe_tools("crm-suite", _probed())
    [record] = _probe_records(caplog)
    assert record.levelno == (logging.INFO if status == "ok" else logging.WARNING)
    assert f"env_id=crm-suite status={status} tools={len(tools)} " in record.getMessage()
    assert record.getMessage().endswith(f" children=a,b missing={missing}")
    env_gateway_provider._tool_names.assert_awaited_once_with("https://gw.example/mcp")


async def _never_answers(_mcp_url: str) -> set[str]:
    await asyncio.sleep(60)
    return set()


@pytest.mark.asyncio
@pytest.mark.parametrize("provider, deploy_method", [(ModalSandboxProvider(), "_deploy_via_containers"), (_vm_provider(), "_deploy_via_vm")])
@pytest.mark.parametrize("tool_names, error_type", [
    (lambda: AsyncMock(side_effect=RuntimeError("boom")), "RuntimeError"),
    (lambda: _never_answers, "TimeoutError"),
], ids=["raises", "times-out"])
async def test_a_failed_probe_never_fails_the_deploy(monkeypatch, caplog, provider, deploy_method, tool_names, error_type):
    """The probe runs once, after the success timing line, and a probe failure only logs."""
    monkeypatch.setattr(env_gateway_provider, "_TOOLS_PROBE_TIMEOUT_S", 0.05)
    monkeypatch.setattr(env_gateway_provider, "_tool_names", tool_names())
    caplog.set_level(logging.INFO, logger=env_gateway_provider.logger.name)
    deployed, gp = _probed(), EnvironmentGatewayProvider()
    with patch.object(gp, deploy_method, new=AsyncMock(return_value=deployed)):
        assert await gp.create_gateway(sandbox_provider=provider, mcp_servers=[], mcp_server_images=[], env_id="crm-suite") is deployed
    messages = [r.getMessage() for r in caplog.records]
    timing = [i for i, m in enumerate(messages) if m.startswith("env_deploy_provider_attempt ") and "status=success" in m]
    probe = [i for i, m in enumerate(messages) if m.startswith("env_deploy_tools_probe ")]
    assert len(timing) == len(probe) == 1 and timing[0] < probe[0]
    assert "status=failed" in messages[probe[0]] and f"error_type={error_type} " in messages[probe[0]]


@pytest.mark.asyncio
async def test_a_chained_gateway_falls_back_under_one_name_from_fresh_state_and_probes_once(monkeypatch, caplog):
    """A failed member is logged and closed; the next starts from the caller's state, under the same drawn name."""
    monkeypatch.setattr(env_gateway_provider, "_tool_names", AsyncMock(return_value={"a_list", "a_get", "b_send"}))
    caplog.set_level(logging.INFO, logger="agent_env.providers.env_providers")
    gp, deployed, seen = EnvironmentGatewayProvider(), _probed(), []

    def deploy_path(result):
        async def run(*args, **kwargs):
            seen.append((kwargs["mcp_server_name"], gp._state_provider, gp._state_instance))
            if isinstance(result, Exception):
                raise result
            return result
        return run

    with patch.object(gp, "_deploy_via_containers", side_effect=deploy_path(RuntimeError("boom"))), \
         patch.object(gp, "_deploy_via_vm", side_effect=deploy_path(deployed)), \
         patch.object(gp, "close", wraps=gp.close) as close:
        chain = ChainedSandboxProvider([ModalSandboxProvider(), _vm_provider()])
        assert await gp.create_gateway(sandbox_provider=chain, mcp_servers=[], mcp_server_images=[], env_id="e1") is deployed

    [(first_name, first_state, first_instance), (second_name, second_state, second_instance)] = seen
    assert first_name == second_name and re.fullmatch(r"env\d{4}", first_name)
    assert isinstance(first_state, LocalPostgresStateProvider) and isinstance(second_state, LocalPostgresStateProvider)
    assert first_state is not second_state and first_instance is second_instance is None
    close.assert_awaited_once()
    messages = [r.getMessage() for r in caplog.records if r.getMessage().startswith(("env_deploy_provider_attempt ", "env_deploy_tools_probe "))]
    assert len(messages) == 3
    assert re.fullmatch(r"env_deploy_provider_attempt env_id=e1 provider=ModalSandboxProvider status=failure duration_s=\d+\.\d "
                        r"error_type=RuntimeError error=RuntimeError\('boom'\)", messages[0])
    assert re.fullmatch(r"env_deploy_provider_attempt env_id=e1 provider=MagicMock status=success duration_s=\d+\.\d", messages[1])
    assert messages[2].startswith("env_deploy_tools_probe env_id=e1 status=ok ")


def _vm(sandbox_id: str) -> _FakeSandbox:
    vm = _FakeSandbox(sandbox_id, 8080, f"http://{sandbox_id}")
    vm.mode = "vm"
    return vm


def _creates(gp: EnvironmentGatewayProvider, vm: _FakeSandbox, outcome):
    """A VM deploy path that creates ``vm``, then raises ``outcome`` or returns it."""
    async def run(*args, existing_sandbox=None, **kwargs):
        gp._sandbox = existing_sandbox or vm
        if isinstance(outcome, BaseException):
            raise outcome
        return outcome
    return run


@pytest.mark.asyncio
@pytest.mark.parametrize("ended_by", [RuntimeError("compose up failed"), asyncio.CancelledError()], ids=["fails", "cancelled"])
async def test_a_vm_deploy_that_ends_after_creating_its_vm_terminates_it(ended_by):
    gp, vm = EnvironmentGatewayProvider(), _vm("vm-1")
    with patch.object(gp, "_deploy_via_vm", side_effect=_creates(gp, vm, ended_by)):
        with pytest.raises(type(ended_by)):
            await gp.create_gateway(sandbox_provider=_vm_provider(), mcp_servers=[], mcp_server_images=[], env_id="e1")
    assert vm.terminated and gp.sandbox is None


@pytest.mark.asyncio
@pytest.mark.parametrize("on_this_machine", [True, False], ids=["local", "remote"])
async def test_a_failed_deploy_removes_a_local_vms_work_folder_once_it_is_down(monkeypatch, on_this_machine):
    """No record names the VM, so the run's teardown, which removes a local sandbox's folder, never reaches it."""
    removed: list[str] = []
    monkeypatch.setattr(env_gateway_provider, "remove_local_work_dir", removed.append)
    gp, vm = EnvironmentGatewayProvider(), _vm("vm-1")
    vm.ON_THIS_MACHINE = on_this_machine
    with patch.object(gp, "_deploy_via_vm", side_effect=_creates(gp, vm, RuntimeError("gateway not ready"))):
        with pytest.raises(RuntimeError):
            await gp.create_gateway(sandbox_provider=_vm_provider(), mcp_servers=[], mcp_server_images=[], env_id="e1")
    assert vm.terminated and removed == (["vm-1"] if on_this_machine else [])


@pytest.mark.asyncio
async def test_a_failed_deploy_leaves_the_callers_vm_alone():
    gp, callers = EnvironmentGatewayProvider(), _vm("callers-vm")
    with patch.object(gp, "_deploy_via_vm", side_effect=_creates(gp, _vm("unused"), RuntimeError("boom"))):
        with pytest.raises(RuntimeError):
            await gp.create_gateway(sandbox_provider=_vm_provider(), mcp_servers=[], mcp_server_images=[], env_id="e1",
                                    existing_sandbox=callers)
    assert not callers.terminated


@pytest.mark.asyncio
async def test_each_failed_chained_member_terminates_its_own_vm_and_the_winner_keeps_its(monkeypatch):
    monkeypatch.setattr(env_gateway_provider, "_tool_names", AsyncMock(return_value=set()))
    gp, first, second, deployed = EnvironmentGatewayProvider(), _vm("vm-1"), _vm("vm-2"), _probed()
    paths = iter([_creates(gp, first, RuntimeError("first")), _creates(gp, second, deployed)])

    async def each_member(*args, **kwargs):
        return await next(paths)(*args, **kwargs)

    with patch.object(gp, "_deploy_via_vm", side_effect=each_member):
        chain = ChainedSandboxProvider([_vm_provider(), _vm_provider()])
        assert await gp.create_gateway(sandbox_provider=chain, mcp_servers=[], mcp_server_images=[], env_id="e1") is deployed
    assert first.terminated and not second.terminated and gp.sandbox is second


@pytest.mark.asyncio
async def test_a_deploy_cancelled_while_its_tools_are_probed_terminates_its_vm(monkeypatch):
    monkeypatch.setattr(env_gateway_provider, "_tool_names", AsyncMock(side_effect=asyncio.CancelledError()))
    gp, vm = EnvironmentGatewayProvider(), _vm("vm-1")
    with patch.object(gp, "_deploy_via_vm", side_effect=_creates(gp, vm, _probed())):
        with pytest.raises(asyncio.CancelledError):
            await gp.create_gateway(sandbox_provider=_vm_provider(), mcp_servers=[], mcp_server_images=[], env_id="e1")
    assert vm.terminated and gp.sandbox is None


@pytest.mark.asyncio
async def test_a_chained_gateway_that_fails_everywhere_names_every_member():
    gp = EnvironmentGatewayProvider()
    with patch.object(gp, "_deploy_via_containers", side_effect=RuntimeError("c")), patch.object(gp, "_deploy_via_vm", side_effect=RuntimeError("v")):
        with pytest.raises(RuntimeError) as raised:
            await gp.create_gateway(sandbox_provider=ChainedSandboxProvider([ModalSandboxProvider(), _vm_provider()]),
                                    mcp_servers=[], mcp_server_images=[], env_id="e1")
    assert str(raised.value) == "All 2 chained providers failed to deploy: ModalSandboxProvider: RuntimeError('c'); MagicMock: RuntimeError('v')"


@pytest.mark.asyncio
@pytest.mark.parametrize("attribution, forwarded", [({"team": "t1"}, {"team": "t1"}), (None, {})], ids=["set", "unset"])
async def test_create_gateway_hands_the_deploy_path_every_argument(attribution, forwarded):
    """The topology entry point loses nothing on its way to the VM path; attribution arrives as a fresh dict."""
    from agent_env.env.gateway import GatewayMode

    gp, provider = EnvironmentGatewayProvider(), _vm_provider()
    args = dict(mcp_servers=[MagicMock()], mcp_server_images=[MagicMock()], gateway_port=18999, website_configs=[MagicMock()],
                website_images=[MagicMock()], gateway_mode=GatewayMode.CONSISTENT, ttl_seconds=61, disk_size_gb=11, cpu=1.5,
                memory_mb=3072, existing_sandbox=MagicMock(), sidecars=[MagicMock()], mcp_server_name="crm", control_token="t0k",
                require_role_tokens=True)
    with patch.object(gp, "_deploy_via_vm", AsyncMock(return_value=_probed())) as vm, \
         patch.object(env_gateway_provider, "_tool_names", AsyncMock(return_value=set())):
        await gp.create_gateway(sandbox_provider=provider, env_id="crm-env", attribution=attribution, **args)

    [call] = vm.await_args_list
    assert call.args == (provider, args.pop("mcp_servers"), args.pop("mcp_server_images"))
    assert call.kwargs == {**args, "attribution": forwarded, "children": None,
                           "website_browser": env_gateway_provider._THE_RUNS}
    assert call.kwargs["attribution"] is not attribution


@pytest.mark.asyncio
async def test_deploy_returns_the_gateway_record_for_the_env(caplog):
    """deploy(env) on a scripted VM: the env's image behind the gateway, its state acquired, and main's record plus its provider type."""
    from agent_env.env.gateway import GatewayMode
    from agent_env.providers.env_state import DatabaseStateProvider

    caplog.set_level(logging.INFO, logger="agent_env.providers.env_providers")
    gp, external = EnvironmentGatewayProvider(), MagicMock(state_type="remote", instance_id="st-ext")
    state_provider = MagicMock(spec=DatabaseStateProvider, prepare=AsyncMock(), teardown=AsyncMock())
    vm = MagicMock(sandbox_id="vm-1", type="modal_vm", tunnel_urls={18765: "https://vm.example"}, host_port=lambda port: port, host_ips=(),
                   load_docker_images=AsyncMock(), exec_script=AsyncMock(), write_secret_file=AsyncMock(), exec_with_output=AsyncMock(return_value=(0, "gateway", "")))
    env = MagicMock(id="crm-env", version=3, environment_name="slack", docker_image_artifact=_loadable("mcp-slack"))
    card = {"name": "env1234", "children_environments": []}
    acquire = AsyncMock(return_value=external)

    with patch("agent_env.providers.env_state.acquire_state_for_deploy", acquire), \
         patch("agent_env.providers.env_state.build_state_provider", return_value=state_provider), \
         patch("agent_env.env.env.Env.get", MagicMock(return_value=MagicMock(docker_image_artifact=_loadable("gw")))), \
         patch("agent_env.config.get_config", return_value=MagicMock(default_gateway_env_id="gw-id")), \
         patch.object(gp, "create_docker_compose", return_value="services: {}") as compose, \
         patch.object(gp, "_wait_for_gateway", AsyncMock(return_value=True)), \
         patch.object(gp, "_get_container_id", AsyncMock(return_value=None)), \
         patch.object(gp, "_wait_for_tunnel", AsyncMock(return_value=card)), \
         patch.object(gp, "_refuse_tool_name_clashes", AsyncMock()) as clashes_checked, \
         patch.object(env_gateway_provider, "_tool_names", AsyncMock(return_value={"slack_send"})), \
         patch("agent_env.providers.env_providers.env_gateway_provider.asyncio.sleep", AsyncMock()):
        record = await gp.deploy(env, _vm_provider(create_vm=AsyncMock(return_value=vm)), gateway_mode=GatewayMode.CONSISTENT,
                                   ttl_seconds=60, env_state_type="remote", require_role_tokens=True)

    clashes_checked.assert_awaited_once_with("https://vm.example")

    acquire.assert_awaited_once_with(env_state_type="remote", ttl_seconds=60, name_hint="crm-env", env_state_instance_id=None)
    [server] = compose.call_args.kwargs["mcp_servers"]
    assert (server.image, server.environment_name, compose.call_args.kwargs["gateway_mode"]) == ("mcp-slack", "slack", GatewayMode.CONSISTENT)
    assert re.fullmatch(r"env\d{4}", compose.call_args.kwargs["mcp_server_name"])
    assert compose.call_args.kwargs["host_ips"] == ()
    assert dataclasses.asdict(record) == dataclasses.asdict(DeployedGatewayEnv(
        env_id="crm-env", env_version=3, gateway_url="https://vm.example", mcp_url="https://vm.example/mcp", sandbox_id="vm-1", sandbox_type="modal_vm", sandbox_ids={}, environment_card_url="https://vm.example/.well-known/agent-env.json", environment_card=card,
        environment_card_read_at_utc=record.environment_card_read_at_utc, gateway_mode="consistent", env_state_instance_ids=["st-ext"],
        control_token=record.control_token, require_role_tokens=True))
    assert len(record.control_token) >= 43 and compose.call_args.kwargs["control_token"] == record.control_token
    assert compose.call_args.kwargs["require_role_tokens"] is True
    assert record.environment_card_read_at_utc and record.instance_id is None  # unregistered: the env registers it
    assert (record.mcp_url, record.mcp_server_name, record.env_provider_type) == ("https://vm.example/mcp", "env1234", "gateway")
    messages = [r.getMessage() for r in caplog.records if r.getMessage().startswith(("env_deploy_provider_attempt ", "env_deploy_tools_probe "))]
    assert messages[0].startswith("env_deploy_provider_attempt env_id=crm-env ") and messages[1].startswith("env_deploy_tools_probe env_id=crm-env status=ok")

    await gp.close()
    state_provider.teardown.assert_awaited_once_with(external)


@pytest.mark.asyncio
async def test_a_deploy_with_websites_records_the_card_read_once_they_are_ready():
    """The gateway composes its card from its children's as it reads them, so the card read before the sites were up
    may lack them; the one recorded is read once they're ready, as what reads the sites from it expects."""
    from agent_env.providers.env_state import DatabaseStateProvider

    gp, external = EnvironmentGatewayProvider(), MagicMock(state_type="remote", instance_id="st-ext")
    state_provider = MagicMock(spec=DatabaseStateProvider, prepare=AsyncMock(), teardown=AsyncMock())
    vm = MagicMock(sandbox_id="vm-1", type="modal_vm", tunnel_urls={18765: "https://vm.example"}, host_port=lambda port: port, host_ips=(),
                   load_docker_images=AsyncMock(), exec_script=AsyncMock(), write_secret_file=AsyncMock(), exec_with_output=AsyncMock(return_value=(0, "gateway", "")))
    env = WebsiteEnv(id="web-shop", version=1, backend_docker_image_artifact=_loadable("shop-be"),
                     frontend_docker_image_artifact=_loadable("shop-fe"), environment_name="shop")
    before, after = {"name": "env1234", "children_environments": []}, {"name": "env1234", "children_environments": [{"name": "shop"}]}

    with patch("agent_env.providers.env_state.acquire_state_for_deploy", AsyncMock(return_value=external)), \
         patch("agent_env.providers.env_state.build_state_provider", return_value=state_provider), \
         patch("agent_env.env.env.Env.get", MagicMock(return_value=MagicMock(docker_image_artifact=_loadable("gw"), reaches=None))), \
         patch("agent_env.config.get_config", return_value=MagicMock(default_gateway_env_id="gw-id")), \
         patch.object(gp, "create_docker_compose", return_value="services: {}"), \
         patch.object(gp, "_wait_for_gateway", AsyncMock(return_value=True)), \
         patch.object(gp, "_get_container_id", AsyncMock(return_value=None)), \
         patch.object(gp, "_wait_for_tunnel", AsyncMock(side_effect=[before, after])), \
         patch.object(gp, "_refuse_tool_name_clashes", AsyncMock()), \
         patch.object(env_gateway_provider, "_wait_for_websites", AsyncMock()) as websites_waited, \
         patch.object(env_gateway_provider, "_tool_names", AsyncMock(return_value=set())), \
         patch("agent_env.providers.env_providers.env_gateway_provider.asyncio.sleep", AsyncMock()):
        record = await gp.deploy(env, _vm_provider(create_vm=AsyncMock(return_value=vm)), ttl_seconds=60, env_state_type="remote")

    websites_waited.assert_awaited_once()
    assert record.environment_card == after
    assert record.website_frontend_urls == {"shop": "https://vm.example/website/shop/"}
    await gp.close()


@pytest.mark.asyncio
async def test_deploy_records_the_gateways_sidecar_urls_and_its_containers():
    gp, sandboxes = EnvironmentGatewayProvider(), {i: _FakeSandbox(i, 18765, f"https://{i}") for i in ("gw", "srv", "db", "pg", "dm")}
    env = MagicMock(id="slack-env", version=1, environment_name="slack", docker_image_artifact=MagicMock(image_name="mcp-slack"))

    async def deploy_gateway(sandbox_provider, **kwargs):
        gp._sandbox, gp._environment_sandboxes = sandboxes["gw"], {"slack": sandboxes["srv"]}
        gp._db_sandbox, gp._pgweb_sandbox, gp._db_mcp_sandbox = sandboxes["db"], sandboxes["pg"], sandboxes["dm"]
        return DeployedGateway(gateway_url="https://gw", mcp_url="https://gw/mcp", db_web_gateway_url="https://gw/svc/pgweb/",
                               db_mcp_gateway_url="https://gw/svc/db-mcp/mcp", environment_card={"name": "env1234"}, env_state_instance_ids=["st-1"])

    with patch.object(gp, "_deploy_gateway", side_effect=deploy_gateway), \
         patch("agent_env.env.env.Env.get", MagicMock()), \
         patch("agent_env.providers.env_state.acquire_state_for_deploy", AsyncMock(return_value=None)), \
         patch.object(env_gateway_provider, "_tool_names", AsyncMock(return_value={"slack_send"})):
        record = await gp.deploy(env, ModalSandboxProvider())

    assert (record.gateway_url, record.db_web_gateway_url, record.db_mcp_gateway_url, record.env_state_instance_ids) == (
        "https://gw", "https://gw/svc/pgweb/", "https://gw/svc/db-mcp/mcp", ["st-1"])
    assert (record.sandbox_id, record.sandbox_type, record.website_frontend_urls, record.mcp_server_name) == ("gw", "modal", None, "env1234")
    assert record.sandbox_ids == {
        "gateway_server": "gw", "mcp_server": {"slack": "srv"}, "service_db": {"servicedb": "db", "pgweb": "pg", "db-mcp": "dm"}}


_ENV_KINDS = [lambda: MagicMock(id="slack-env", environment_name="slack", docker_image_artifact=MagicMock(image_name="mcp-slack")),
              lambda: _site("shop"), lambda: MultiEnv(id="crm-suite", version=2, mcp_server_envs=[_mcp("slack")])]


@pytest.mark.asyncio
@pytest.mark.parametrize("acquired", [None, MagicMock(state_type="local_postgres")], ids=["fresh", "attached"])
@pytest.mark.parametrize("make", _ENV_KINDS, ids=["mcp-server", "website", "multi"])
async def test_a_local_store_without_the_stages_servicedb_env_fails_the_deploy_before_any_sandbox(make, acquired):
    """On a VM the local store is read only after the VM exists, so the servicedb env it runs from is checked first."""
    gp, env = EnvironmentGatewayProvider(), make()
    with patch("agent_env.env.env.Env.get", MagicMock(side_effect=NotFoundError("Env 'default-db' not found"))) as get, \
         patch("agent_env.providers.env_state.acquire_state_for_deploy", AsyncMock(return_value=acquired)), \
         patch.object(gp, "_deploy_gateway", AsyncMock()) as deploy_gateway, pytest.raises(NotFoundError):
        await gp.deploy(env, ModalSandboxProvider())
    get.assert_called_once_with("default-db")
    assert deploy_gateway.called is False


@pytest.mark.asyncio
@pytest.mark.parametrize("make", _ENV_KINDS, ids=["mcp-server", "website", "multi"])
async def test_a_deploy_on_an_external_state_store_needs_no_servicedb_env(make):
    gp = EnvironmentGatewayProvider()

    async def deploy_gateway(sandbox_provider, **kwargs):
        gp._sandbox = MagicMock(sandbox_id="vm-1", type="modal_vm")
        return DeployedGateway(gateway_url="https://gw", mcp_url="https://gw/mcp", env_state_instance_ids=["st-ext"])

    external = MagicMock(state_type="remote", instance_id="st-ext")
    with _deploying(gp, deploy_gateway) as deploying, \
         patch("agent_env.env.env.Env.get", MagicMock(side_effect=NotFoundError("Env 'default-db' not found"))) as get:
        deploying.acquire.return_value = external
        record = await gp.deploy(make(), _vm_provider(), env_state_type="remote")
    assert get.called is False and record.env_state_instance_ids == ["st-ext"]


def _mcp(name: str) -> MCPServerEnv:
    return MCPServerEnv(id=f"mcp-{name}", version=1, docker_image_artifact=MagicMock(image_name=f"mcp-{name}"), environment_name=name)


def _site(name: str) -> WebsiteEnv:
    return WebsiteEnv(id=f"web-{name}", version=1, backend_docker_image_artifact=MagicMock(image_name=f"{name}-be"),
                      frontend_docker_image_artifact=MagicMock(image_name=f"{name}-fe"), environment_name=name)


@contextlib.contextmanager
def _deploying(gp: EnvironmentGatewayProvider, deploy_gateway):
    """deploy() with the gateway itself scripted by deploy_gateway; yields the state acquisition and the tool probe."""
    with patch.object(gp, "_deploy_gateway", side_effect=deploy_gateway), \
         patch("agent_env.env.env.Env.get", MagicMock()), \
         patch("agent_env.providers.env_state.acquire_state_for_deploy", AsyncMock(return_value=None)) as acquire, \
         patch.object(env_gateway_provider, "_tool_names", AsyncMock(return_value=set())) as tool_names:
        yield SimpleNamespace(acquire=acquire, tool_names=tool_names)


@pytest.mark.asyncio
async def test_deploy_fronts_a_multi_envs_servers_and_websites_under_its_name():
    gp, seen = EnvironmentGatewayProvider(), {}
    env = MultiEnv(id="crm-suite", version=2, mcp_server_envs=[_mcp("slack"), _mcp("gmail")], website_envs=[_site("shop"), _site("blog")],
                   name="crm")

    async def deploy_gateway(sandbox_provider, **kwargs):
        seen.update(kwargs)
        gp._sandbox = MagicMock(sandbox_id="vm-1", type="modal_vm")
        return DeployedGateway(gateway_url="https://gw", mcp_url="https://gw/mcp", db_web_gateway_url="https://gw/svc/pgweb/",
                               website_frontend_urls={"shop": "https://shop"},
                               environment_card={"name": "crm"}, env_state_instance_ids=["st-1"])

    with _deploying(gp, deploy_gateway) as deploying:
        record = await gp.deploy(env, _vm_provider(), ttl_seconds=60, env_state_instance_id="st-1")

    assert [(s.image, s.environment_name) for s in seen["mcp_servers"]] == [("mcp-slack", "slack"), ("mcp-gmail", "gmail")]
    assert [i.image_name for i in seen["mcp_server_images"]] == ["mcp-slack", "mcp-gmail"]
    assert seen["website_configs"] == [WebsiteConfig(backend_image="shop-be", frontend_image="shop-fe", environment_name="shop"),
                                       WebsiteConfig(backend_image="blog-be", frontend_image="blog-fe", environment_name="blog")]
    assert [i.image_name for i in seen["website_images"]] == ["shop-be", "shop-fe", "blog-be", "blog-fe"] and seen["mcp_server_name"] == "crm"
    deploying.acquire.assert_awaited_once_with(env_state_type=None, ttl_seconds=60, name_hint="crm-suite", env_state_instance_id="st-1")
    assert dataclasses.asdict(record) == dataclasses.asdict(DeployedGatewayEnv(
        env_id="crm-suite", env_version=2, env_provider_type="gateway", gateway_url="https://gw", db_web_gateway_url="https://gw/svc/pgweb/",
        sandbox_id="vm-1", sandbox_type="modal_vm", sandbox_ids={"gateway_server": "vm-1"}, environment_card_url="https://gw/.well-known/agent-env.json", environment_card={"name": "crm"}, environment_card_read_at_utc=None,
        website_frontend_urls={"shop": "https://shop"}, gateway_mode="performance", env_state_instance_ids=["st-1"]))
    assert (record.mcp_url, record.mcp_server_name, deploying.tool_names.await_count) == ("https://gw/mcp", "crm", 1)


@pytest.mark.asyncio
@pytest.mark.parametrize("servers, sandbox_ids", [
    (["slack"], {"gateway_server": "gw", "mcp_server": {"slack": "srv-slack"}, "service_db": {"servicedb": "db"}}),
    ([], {"gateway_server": "gw", "service_db": {"servicedb": "db"}}),
], ids=["servers", "no-servers"])
async def test_a_container_multi_env_record_names_its_gateway_servers_and_database(servers, sandbox_ids):
    gp = EnvironmentGatewayProvider()

    async def deploy_gateway(sandbox_provider, **kwargs):
        gp._sandbox = _FakeSandbox("gw", 18765, "https://gw")
        gp._environment_sandboxes = {name: _FakeSandbox(f"srv-{name}", 18765, "https://srv") for name in servers}
        gp._db_sandbox = _FakeSandbox("db", SERVICE_DB_PORT, "https://db")
        return DeployedGateway(gateway_url="https://gw", mcp_url="https://gw/mcp")

    with _deploying(gp, deploy_gateway):
        record = await gp.deploy(MultiEnv(id="crm-suite", version=2, mcp_server_envs=[_mcp(n) for n in servers]), ModalSandboxProvider())
    assert record.sandbox_ids == sandbox_ids


@pytest.mark.asyncio
async def test_deploy_fronts_a_website_env():
    gp, seen = EnvironmentGatewayProvider(), {}

    async def deploy_gateway(sandbox_provider, **kwargs):
        seen.update(kwargs)
        gp._sandbox = MagicMock(sandbox_id="vm-1", type="modal_vm")
        return DeployedGateway(gateway_url="https://gw", mcp_url="https://gw/mcp", website_frontend_urls={"shop": "https://shop"},
                               env_state_instance_ids=["st-1"])

    with _deploying(gp, deploy_gateway):
        record = await gp.deploy(_site("shop"), _vm_provider())
    assert (seen["mcp_servers"], seen["mcp_server_images"]) == ([], [])
    assert seen["website_configs"] == [WebsiteConfig(backend_image="shop-be", frontend_image="shop-fe", environment_name="shop")]
    assert [i.image_name for i in seen["website_images"]] == ["shop-be", "shop-fe"] and re.fullmatch(r"env\d{4}", seen["mcp_server_name"])
    assert (record.sandbox_ids, record.website_frontend_urls, record.env_state_instance_ids) == ({}, {"shop": "https://shop"}, ["st-1"])


def _multi_record(env_state_instance_ids: list[str]) -> DeployedGatewayEnv:
    return DeployedGatewayEnv(env_id="crm-suite", env_version=2, gateway_url="https://gw", mcp_url="https://gw/mcp", sandbox_id="gw", sandbox_type="modal", env_state_instance_ids=env_state_instance_ids,
                              sandbox_ids={"gateway_server": "gw", "mcp_server": {"slack": "srv"}, "service_db": {"servicedb": "db", "pgweb": "pg"}})


@pytest.mark.asyncio
async def test_a_multi_env_reattach_rebuilds_its_containers_and_falls_back_to_the_local_store():
    sandboxes = {i: _FakeSandbox(i, 18765, f"https://{i}") for i in ("gw", "srv", "db", "pg")}
    gp = EnvironmentGatewayProvider()
    with patch("agent_env.providers.build_sandbox_provider", return_value=MagicMock(get_sandbox=AsyncMock(side_effect=sandboxes.get))):
        sandbox = await gp._reattach(MultiEnv(id="crm-suite", version=2, mcp_server_envs=[_mcp("slack")]), _multi_record(["st-gone"]))

    assert sandbox is gp.sandbox is sandboxes["gw"] and gp.environment_sandbox("slack") is sandboxes["srv"]
    assert (gp._db_sandbox, gp._pgweb_sandbox, gp._db_mcp_sandbox) == (sandboxes["db"], sandboxes["pg"], None)
    assert gp._container_sandboxes == [sandboxes[i] for i in ("srv", "db", "pg", "gw")]
    assert gp._state_instance.state_type == LocalPostgresStateProvider.type and isinstance(gp._state_provider, LocalPostgresStateProvider)


@pytest.mark.asyncio
async def test_a_multi_env_reattach_raises_for_a_dead_database_container():
    """Unlike a single server's reattach, which skips it: a MultiEnv's loads and snapshots need its database."""
    sandboxes = {i: _FakeSandbox(i, 18765, f"https://{i}") for i in ("gw", "srv", "pg")}

    async def get_sandbox(sandbox_id):
        if sandbox_id not in sandboxes:
            raise RuntimeError(f"{sandbox_id} is gone")
        return sandboxes[sandbox_id]

    with patch("agent_env.providers.build_sandbox_provider", return_value=MagicMock(get_sandbox=get_sandbox)), \
         pytest.raises(RuntimeError, match="db is gone"):
        await EnvironmentGatewayProvider()._reattach(MultiEnv(id="crm-suite", version=2, mcp_server_envs=[_mcp("slack")]), _multi_record([]))


async def _serve_loopback(app) -> tuple[uvicorn.Server, str]:
    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    sock.bind(("127.0.0.1", 0))
    config = uvicorn.Config(app, log_level="critical", access_log=False)
    config.load()
    server = uvicorn.Server(config)
    server.lifespan = config.lifespan_class(config)
    await server.startup(sockets=[sock])
    return server, f"http://127.0.0.1:{sock.getsockname()[1]}"


@pytest.mark.asyncio
async def test_tool_names_lists_a_live_mcp_server():
    """In the server's order with repeats kept, so a server's duplicate tool names reach the gateway-less tools gate."""
    enable_socket()  # loopback only; re-disabled by the autouse fixture's next setup
    app = FastMCP("probe")

    @app.tool()
    def a_list() -> str:
        return "ok"

    listed = app._tool_manager.list_tools()
    app._tool_manager.list_tools = lambda: [*listed, *listed]  # a server that lists one name twice
    server, url = await _serve_loopback(app.streamable_http_app())
    try:
        assert await env_provider._tool_names(f"{url}/mcp") == ["a_list", "a_list"]
    finally:
        await server.shutdown()


@pytest.mark.asyncio
async def test_probe_against_a_server_that_never_answers_logs_a_timeout(monkeypatch, caplog):
    """The real MCP client under the cap: the timeout surfaces as a plain Exception the probe catches."""
    enable_socket()
    release = asyncio.Event()

    async def hold(reader, writer):
        await release.wait()
        writer.close()

    server = await asyncio.start_server(hold, "127.0.0.1", 0)
    monkeypatch.setattr(env_gateway_provider, "_TOOLS_PROBE_TIMEOUT_S", 0.5)
    caplog.set_level(logging.INFO, logger=env_gateway_provider.logger.name)
    try:
        await env_gateway_provider._probe_tools("crm-suite", _probed(f"http://127.0.0.1:{server.sockets[0].getsockname()[1]}/mcp"))
    finally:
        release.set()
        server.close()
        await server.wait_closed()
    [record] = _probe_records(caplog)
    assert "status=failed" in record.getMessage() and "error_type=TimeoutError " in record.getMessage()


# --- MCP server health check --------------------------------------------------

def test_every_mcp_server_gets_the_same_healthcheck_budget():
    compose = _compose_for([
        MCPServerConfig(image="ecr/mcp-0:1", environment_name="quebec-crm"),
        MCPServerConfig(
            image="ecr/mcp-1:1",
            environment_name="romeo-mail",
            extra_env_vars={"UPSTREAM_URL": "http://upstream.example.com:5000"},
        ),
    ])
    for name in ("quebec-crm", "romeo-mail"):
        block = _service_block(compose, name)
        assert "      interval: 5s" in block
        assert "      timeout: 5s" in block
        assert "      retries: 30" in block
        assert "      start_period: 60s" in block


@pytest.mark.asyncio
async def test_a_log_lookup_that_keeps_losing_its_transport_never_stops_a_deploy(caplog):
    gp = EnvironmentGatewayProvider()
    sandbox = MagicMock()
    sandbox.exec_with_output = AsyncMock(return_value=(-1, "", "host lost"))

    assert await gp._log_service(sandbox, "gateway") is True
    assert "Skipping gateway logs" in caplog.text


@pytest.mark.asyncio
async def test_a_service_without_a_container_is_reported_as_missing():
    gp = EnvironmentGatewayProvider()
    sandbox = MagicMock()
    sandbox.exec_with_output = AsyncMock(return_value=(0, "", ""))

    assert await gp._log_service(sandbox, "pgweb") is False


@pytest.mark.asyncio
async def test_a_failing_docker_logs_call_never_stops_a_deploy(caplog):
    gp = EnvironmentGatewayProvider()
    sandbox = MagicMock()
    sandbox.exec_with_output = AsyncMock(side_effect=[(0, "gw\n", ""), RuntimeError("logs unavailable")])

    assert await gp._log_service(sandbox, "gateway") is True
    assert "Skipping gateway logs: logs unavailable" in caplog.text


@pytest.mark.asyncio
async def test_a_docker_logs_call_that_exits_nonzero_is_reported_not_printed_as_logs(caplog):
    gp = EnvironmentGatewayProvider()
    sandbox = MagicMock()
    sandbox.exec_with_output = AsyncMock(side_effect=[(0, "gw\n", ""), (1, "", "Error: No such container: gw\n")])

    assert await gp._log_service(sandbox, "gateway") is True
    assert "Skipping gateway logs: docker logs exited 1: Error: No such container: gw" in caplog.text
    assert "stdout:" not in caplog.text


# --- a failed compose up names what went down -----------------------------------

_TRACEBACK = ("Traceback (most recent call last):\n  File \"/app/server.py\", line 1, in <module>\n"
              "ModuleNotFoundError: No module named 'psycopg'\n")
_COMPOSE_ERROR = RuntimeError(
    "Script failed (exit 1):\nstdout: \nstderr:  Container env-email-1 Waiting\n"
    " Container env-email-1 Error dependency email failed to start\n"
    "dependency failed to start: container env-email-1 exited (1)")


def _ps(rows: list[dict], *, array: bool) -> str:
    """``docker compose ps --format json``'s output, as one array or as an object a line."""
    return json.dumps(rows) if array else "\n".join(json.dumps(row) for row in rows)


def _stack(ps: str, logs: dict[str, str], *, up_error: Exception | None = _COMPOSE_ERROR) -> MagicMock:
    """A VM whose compose up fails with ``up_error``, ``ps`` its services and ``logs`` their output by container id."""
    sandbox = MagicMock()
    sandbox.exec_script = AsyncMock(side_effect=up_error)

    async def exec_with_output(*args):
        if "ps" in args:
            return 0, ps, ""
        container = next((cid for cid in logs if f"docker logs --tail 30 {cid} 2>&1" in args[-1]), None)
        return (0, logs[container], "") if container else (1, "", "Error: No such container")

    sandbox.exec_with_output = AsyncMock(side_effect=exec_with_output)
    return sandbox


@pytest.mark.asyncio
@pytest.mark.parametrize("array", [True, False], ids=["json-array", "json-lines"])
async def test_a_failed_compose_up_names_each_service_that_went_down_and_ends_with_its_output(array):
    rows = [
        {"Service": "email", "ID": "c-email", "State": "exited", "Health": "", "ExitCode": 1},
        {"Service": "crm", "ID": "c-crm", "State": "running", "Health": "unhealthy", "ExitCode": 0},
        {"Service": "chat", "ID": "c-chat", "State": "restarting", "Health": "", "ExitCode": 2},
        {"Service": "calendar", "ID": "c-calendar", "State": "running", "Health": "healthy", "ExitCode": 0},
        {"Service": "gateway", "ID": "c-gateway", "State": "created", "Health": "", "ExitCode": 0},
    ]
    sandbox = _stack(_ps(rows, array=array), {"c-email": _TRACEBACK, "c-crm": "listening on 9000\n", "c-chat": ""})

    with pytest.raises(RuntimeError) as raised:
        await EnvironmentGatewayProvider()._compose_up(sandbox)

    assert str(raised.value) == (
        "The env's services didn't start:\n"
        "email exited (1):\n"
        "    Traceback (most recent call last):\n"
        "      File \"/app/server.py\", line 1, in <module>\n"
        "    ModuleNotFoundError: No module named 'psycopg'\n"
        "crm failed its health check:\n"
        "    listening on 9000\n"
        "chat keeps restarting (last exit 2)"
    )
    assert raised.value.__cause__ is _COMPOSE_ERROR


@pytest.mark.asyncio
async def test_a_failed_compose_up_with_nothing_down_raises_composes_own_error():
    rows = [{"Service": "email", "ID": "c-email", "State": "running", "Health": "healthy", "ExitCode": 0}]
    up_error = RuntimeError("Script failed (exit 1): Bind for 0.0.0.0:18765 failed: port is already allocated")
    sandbox = _stack(_ps(rows, array=False), {}, up_error=up_error)

    with pytest.raises(RuntimeError) as raised:
        await EnvironmentGatewayProvider()._compose_up(sandbox)

    assert raised.value is up_error


@pytest.mark.asyncio
@pytest.mark.parametrize("ps_reply", [(1, "", "unknown flag: --format"), RuntimeError("host lost"), (0, "not json", "")],
                         ids=["ps-fails", "exec-raises", "ps-unreadable"])
async def test_a_service_listing_that_fails_never_hides_composes_own_error(ps_reply, caplog):
    sandbox = MagicMock()
    sandbox.exec_script = AsyncMock(side_effect=_COMPOSE_ERROR)
    sandbox.exec_with_output = AsyncMock(side_effect=[ps_reply])

    with pytest.raises(RuntimeError) as raised:
        await EnvironmentGatewayProvider()._compose_up(sandbox)

    assert raised.value is _COMPOSE_ERROR
    assert "Can't list the stack's services" in caplog.text


@pytest.mark.asyncio
async def test_a_down_services_output_drops_blank_lines_and_cuts_long_ones():
    rows = [{"Service": "email", "ID": "c-email", "State": "dead", "Health": "", "ExitCode": 137}]
    sandbox = _stack(_ps(rows, array=False), {"c-email": "\n" + "x" * 1000 + "\n\n"})

    down = await EnvironmentGatewayProvider()._down_services(sandbox)

    assert down == "email exited (137):\n    " + "x" * 300


@pytest.mark.asyncio
async def test_compose_up_starts_the_stack_detached_with_its_arguments():
    sandbox = MagicMock()
    sandbox.exec_script = AsyncMock(return_value="")

    await EnvironmentGatewayProvider()._compose_up(sandbox, "--force-recreate email gateway")

    sandbox.exec_script.assert_awaited_once_with(
        f"cd {GATEWAY_APP_DIR} && docker compose up -d --force-recreate email gateway", max_retries=2)


@pytest.mark.asyncio
async def test_a_service_whose_logs_cant_be_read_is_still_named(caplog):
    rows = [{"Service": "email", "ID": "c-email", "State": "exited", "Health": "", "ExitCode": 1}]
    sandbox = MagicMock()
    sandbox.exec_with_output = AsyncMock(side_effect=[(0, _ps(rows, array=False), ""), RuntimeError("host lost")])

    assert await EnvironmentGatewayProvider()._down_services(sandbox) == "email exited (1)"
    assert "Can't read container c-email's logs: host lost" in caplog.text


@pytest.mark.asyncio
async def test_a_service_listing_that_stalls_gives_way_to_composes_own_error(monkeypatch, caplog):
    monkeypatch.setattr(env_gateway_provider, "_DOWN_SERVICES_TIMEOUT_S", 0.05)
    sandbox = MagicMock()
    sandbox.exec_script = AsyncMock(side_effect=_COMPOSE_ERROR)

    async def stalls(*args):
        await asyncio.Event().wait()

    sandbox.exec_with_output = AsyncMock(side_effect=stalls)

    with pytest.raises(RuntimeError) as raised:
        await EnvironmentGatewayProvider()._compose_up(sandbox)

    assert raised.value is _COMPOSE_ERROR
    assert "Can't list the stack's services: no answer in 0s" in caplog.text


def test_a_one_image_site_runs_alone_on_its_port_up_once_it_answers_and_its_route_reaches_it():
    """A site whose server image serves its pages gets one container: the gateway's /website/<name>/ and /svc/<name>/
    both reach it, up once it answers its card or, serving none, its declared health path; a site still built on a
    frontend image keeps both."""
    from agent_env.env.envs.service_db import ServiceDBConfig

    compose = EnvironmentGatewayProvider().create_docker_compose(
        mcp_servers=[],
        gateway_image="agent-gateway",
        website_configs=[WebsiteConfig(backend_image="mail-server", frontend_image=None, environment_name="mail",
                                       health_path="/healthz"),
                         WebsiteConfig(backend_image="shop-be", frontend_image="shop-fe", environment_name="shop")],
        state_provider=LocalPostgresStateProvider(service_db_config=ServiceDBConfig()),
        state_instance=LocalPostgresStateProvider.default_instance(),
    )

    services = yaml.safe_load(compose)["services"]
    assert {"mail-website-backend", "shop-website-backend", "shop-website-frontend"} <= set(services)
    assert "mail-website-frontend" not in services
    assert services["mail-website-backend"]["healthcheck"]["test"] == [
        "CMD-SHELL", env_gateway_provider._http_probe(8000, "/.well-known/agent-env.json", "/healthz")]
    assert services["shop-website-backend"]["healthcheck"]["test"] == [
        "CMD-SHELL", env_gateway_provider._http_probe(8000, "/.well-known/agent-env.json", "/api/health")]
    gateway = dict(item.split("=", 1) for item in services[GATEWAY_SERVICE_NAME]["environment"])
    assert gateway["WEBSITE_URLS"] == "mail=http://mail-website-backend:8000,shop=http://shop-website-frontend:80"
    assert gateway["REST_PROXY_URLS"] == "mail=http://mail-website-backend:8000,shop=http://shop-website-backend:8000"


def test_a_one_image_website_env_is_fronted_with_only_its_server_image():
    server = MagicMock(image_name="mail-server")
    env = WebsiteEnv(id="web-mail", version=1, server_docker_image_artifact=server, environment_name="mail",
                     health_path="/healthz")
    topology = env_gateway_provider._gateway_topology(env)
    assert topology.website_configs == [WebsiteConfig(backend_image="mail-server", frontend_image=None,
                                                      environment_name="mail", health_path="/healthz")]
    assert topology.website_images == [server]


def test_a_websites_server_reaches_the_gateways_clock_at_the_url_the_gateway_hands_it():
    """sync_env_clock hands each server http://gateway:<MCP_PORT>/clock/time: the gateway's compose service is that host,
    listening on that port, on the one network the website's server is on."""
    from agent_env.env.gateway.constants import GATEWAY_COMPOSE_HOST

    services = yaml.safe_load(_render([], [WebsiteConfig(backend_image="shop-be", frontend_image=None, environment_name="shop")]))["services"]
    gateway, site = services[GATEWAY_COMPOSE_HOST], services["shop-website-backend"]

    assert "MCP_PORT=18765" in gateway["environment"]
    assert gateway["networks"] == site["networks"] == ["env-network"]


@pytest.mark.parametrize("ready_timeout_s, shm_mb, start_period", [(None, None, "30s"), (240, 1024, "240s"),
                                                                     (0.5, None, "1s")])
def test_a_sites_ready_timeout_starts_its_servers_health_check_and_its_shared_memory_sizes_its_dev_shm(
        ready_timeout_s, shm_mb, start_period):
    site = yaml.safe_load(_render([], [WebsiteConfig(backend_image="gitlab-be", frontend_image=None,
                                                     environment_name="gitlab", ready_timeout_s=ready_timeout_s,
                                                     shm_mb=shm_mb)]))["services"]["gitlab-website-backend"]

    assert site["healthcheck"]["start_period"] == start_period
    assert (site["healthcheck"]["interval"], site["healthcheck"]["retries"]) == ("10s", 3)
    assert site.get("shm_size") == (f"{shm_mb}m" if shm_mb else None)


def _sites(handler):
    """Route the deploy's site checks to ``handler(request) -> httpx.Response``."""
    real = httpx.AsyncClient
    return patch.object(env_gateway_provider.httpx, "AsyncClient",
                        lambda *a, **k: real(transport=httpx.MockTransport(handler)))


_READY_CARD = {"name": "mail", "capabilities": {"extensions": [{"uri": "urn:agentenv:website/v1", "params": {
    "health": "/healthz", "methods": {"ready": {"method": "GET", "endpoint": "/agentenv/ext/website/ready"}}}}]}}


@pytest.mark.asyncio
async def test_a_deploy_waits_for_a_site_until_its_cards_ready_says_so_with_its_token_and_never_reads_its_health_path():
    asked, sent = [], []

    def site(request: httpx.Request) -> httpx.Response:
        asked.append(request.url.path)
        if request.url.path == "/svc/mail/.well-known/agent-env.json":
            return httpx.Response(200, json=_READY_CARD)
        if request.url.path == "/svc/mail/agentenv/ext/website/ready":
            sent.append(request.headers.get("authorization"))
            ready = asked.count(request.url.path) >= 2
            return httpx.Response(200, json={"ready": ready, "problems": [] if ready else ["seeded"]})
        return httpx.Response(500)

    with _sites(site):
        await env_gateway_provider._wait_for_websites(
            "http://gw", [WebsiteConfig(backend_image="m", frontend_image=None, environment_name="mail",
                                        health_path="/healthz")], headers={"Authorization": "Bearer s3cret"}, poll_s=0)
    assert asked.count("/svc/mail/agentenv/ext/website/ready") == 2 and "/svc/mail/healthz" not in asked
    assert sent == ["Bearer s3cret"] * 2


@pytest.mark.asyncio
async def test_a_site_with_no_ready_on_its_card_is_waited_for_at_its_health_path_with_a_deprecation_warning(caplog):
    caplog.set_level(logging.WARNING, logger="agent_env.providers.env_providers")
    health = iter([503, 200])

    def site(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/svc/shop/.well-known/agent-env.json":
            return httpx.Response(404)
        return httpx.Response(next(health)) if request.url.path == "/svc/shop/api/health" else httpx.Response(500)

    with _sites(site):
        await env_gateway_provider._wait_for_websites(
            "http://gw", [WebsiteConfig(backend_image="s", frontend_image=None, environment_name="shop")], poll_s=0)
    assert next(health, "done") == "done"
    assert [r.getMessage() for r in caplog.records].count(
        "website 'shop' has no urn:agentenv:website/v1 ready on its card, so its readiness is read at its health path "
        "/api/health, which is deprecated") == 1


@pytest.mark.asyncio
async def test_a_site_that_never_says_it_is_ready_fails_the_deploy_naming_why(monkeypatch):
    monkeypatch.setattr(env_gateway_provider, "WEBSITE_READY_MARGIN_S", 0)

    def site(request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith("/.well-known/agent-env.json"):
            return httpx.Response(200, json=_READY_CARD)
        return httpx.Response(200, json={"ready": False, "problems": ["seeded"]})

    with _sites(site), pytest.raises(RuntimeError, match=r"websites not ready after \d+s: mail \(seeded\)"):
        await env_gateway_provider._wait_for_websites(
            "http://gw", [WebsiteConfig(backend_image="m", frontend_image=None, environment_name="mail")],
            timeout_s=0, poll_s=0)


@pytest.mark.asyncio
async def test_a_site_whose_ready_answers_no_website_readiness_is_never_ready_and_the_deploy_says_so(monkeypatch):
    monkeypatch.setattr(env_gateway_provider, "WEBSITE_READY_MARGIN_S", 0)

    def site(request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith("/.well-known/agent-env.json"):
            return httpx.Response(200, json=_READY_CARD)
        return httpx.Response(200, json={"ready": "yes"})

    with _sites(site), pytest.raises(RuntimeError, match=r"websites not ready after \d+s: mail \(ValidationError: "):
        await env_gateway_provider._wait_for_websites(
            "http://gw", [WebsiteConfig(backend_image="m", frontend_image=None, environment_name="mail")],
            timeout_s=0, poll_s=0)


@pytest.mark.asyncio
async def test_a_site_that_says_how_long_it_may_take_is_waited_that_long_not_the_default():
    answers = iter([{"ready": False, "problems": ["seeded"], "waited_s": 1, "timeout_s": 600},
                    {"ready": True, "problems": [], "waited_s": 2, "timeout_s": 600}])

    def site(request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith("/.well-known/agent-env.json"):
            return httpx.Response(200, json=_READY_CARD)
        return httpx.Response(200, json=next(answers))

    with _sites(site):
        await env_gateway_provider._wait_for_websites(
            "http://gw", [WebsiteConfig(backend_image="m", frontend_image=None, environment_name="mail")],
            timeout_s=0, poll_s=0)
    assert next(answers, "done") == "done"


@pytest.mark.asyncio
async def test_a_site_past_the_time_it_declared_fails_the_deploy_saying_so(monkeypatch):
    monkeypatch.setattr(env_gateway_provider, "WEBSITE_READY_MARGIN_S", 0)

    def site(request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith("/.well-known/agent-env.json"):
            return httpx.Response(200, json=_READY_CARD)
        return httpx.Response(200, json={"ready": False, "problems": ["@ready_check seeded returned False"],
                                         "waited_s": 61, "timeout_s": 0})

    with _sites(site), pytest.raises(RuntimeError, match=r"websites not ready after \d+s: mail \(not ready after 0 s: "
                                                         r"@ready_check seeded returned False\)"):
        await env_gateway_provider._wait_for_websites(
            "http://gw", [WebsiteConfig(backend_image="m", frontend_image=None, environment_name="mail")],
            timeout_s=300, poll_s=0)


@pytest.mark.asyncio
async def test_a_sites_own_ready_timeout_waits_it_longer_than_its_card_says_and_than_the_default(monkeypatch):
    monkeypatch.setattr(env_gateway_provider, "WEBSITE_READY_MARGIN_S", 0)
    answers = iter([{"ready": False, "problems": ["booting"], "waited_s": 1, "timeout_s": 0},
                    {"ready": True, "problems": [], "waited_s": 2, "timeout_s": 0}])
    health = iter([503, 200])

    def site(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/svc/mail/.well-known/agent-env.json":
            return httpx.Response(200, json=_READY_CARD)
        if request.url.path == "/svc/mail/agentenv/ext/website/ready":
            return httpx.Response(200, json=next(answers))
        if request.url.path == "/svc/shop/.well-known/agent-env.json":
            return httpx.Response(404)
        return httpx.Response(next(health)) if request.url.path == "/svc/shop/api/health" else httpx.Response(500)

    with _sites(site):
        await env_gateway_provider._wait_for_websites(
            "http://gw", [WebsiteConfig(backend_image="m", frontend_image=None, environment_name="mail",
                                        ready_timeout_s=600),
                          WebsiteConfig(backend_image="s", frontend_image=None, environment_name="shop",
                                        ready_timeout_s=600)], timeout_s=0, poll_s=0)
    assert (next(answers, "done"), next(health, "done")) == ("done", "done")


@pytest.mark.asyncio
async def test_a_sites_own_ready_timeout_never_shortens_the_wait_its_card_or_the_default_gives_it(monkeypatch):
    monkeypatch.setattr(env_gateway_provider, "WEBSITE_READY_MARGIN_S", 0)
    answers = iter([{"ready": False, "problems": ["booting"], "waited_s": 1, "timeout_s": 600},
                    {"ready": True, "problems": [], "waited_s": 2, "timeout_s": 600}])

    def site(request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith("/.well-known/agent-env.json"):
            return httpx.Response(200, json=_READY_CARD)
        return httpx.Response(200, json=next(answers))

    with _sites(site):
        await env_gateway_provider._wait_for_websites(
            "http://gw", [WebsiteConfig(backend_image="m", frontend_image=None, environment_name="mail",
                                        ready_timeout_s=1e-9)], timeout_s=300, poll_s=0)
    assert next(answers, "done") == "done"


@pytest.mark.asyncio
async def test_a_deploy_reads_a_sites_readiness_through_the_protocols_website_readiness():
    asked = []

    async def readiness(base_url, card, **kwargs):
        asked.append((base_url, card["name"]))
        return WebsiteReadiness(ready=False, problems=["a", "b"])

    def site(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json=_READY_CARD)

    with _sites(site), patch.object(env_gateway_provider, "website_readiness", readiness):
        assert await env_gateway_provider._website_ready("http://gw/svc/mail", "/healthz") == (False, "a, b", None)
    assert asked == [("http://gw/svc/mail", "mail")]


def test_the_website_v1_ready_a_deploy_reads_is_the_one_the_sdk_serves_and_the_gateways_mirror_names(tmp_path):
    """The deploy reads the protocol's own URI and op; the gateway container, which has no agentenv_protocol, keeps a
    mirror of them in its constants, which must stay equal to the protocol's."""
    from agentenv_protocol import client as protocol_v1
    from agentenv_protocol import website as protocol_website
    from agentenv_protocol.website import WebsiteEnvironment, website

    from agent_env.env.gateway import constants as gateway_constants

    (tmp_path / "index.html").write_text("<html></html>")

    @website(domains=["x.test"], static=str(tmp_path))
    class Site(WebsiteEnvironment):
        pass

    card = TestClient(Site().create_app()).get("/.well-known/agent-env.json").json()
    assert (gateway_constants.EXT_WEBSITE_URI, gateway_constants.WEBSITE_READY_OP) == (
        protocol_website.WEBSITE_EXTENSION_URI, protocol_website.WEBSITE_READY_OP)
    assert (env_gateway_provider.WEBSITE_EXTENSION_URI, env_gateway_provider.WEBSITE_READY_OP) == (
        protocol_website.WEBSITE_EXTENSION_URI, protocol_website.WEBSITE_READY_OP)
    assert protocol_v1.find_extension_method(card, protocol_website.WEBSITE_EXTENSION_URI,
                                             protocol_website.WEBSITE_READY_OP) is not None


@pytest.mark.asyncio
async def test_a_site_serving_a_page_at_its_cards_path_is_refused_at_once_for_breaking_the_contract():
    """website/v1 reserves the card's path, so a 200 page there (a single-page app's index.html) is refused at once,
    however long the deploy would wait and though its health path answers 200."""
    asked = []

    def site(request: httpx.Request) -> httpx.Response:
        asked.append(request.url.path)
        if request.url.path == "/svc/shop/.well-known/agent-env.json":
            return httpx.Response(200, text="<!doctype html><title>Shop</title>", headers={"content-type": "text/html"})
        return httpx.Response(200)

    with _sites(site), pytest.raises(env_gateway_provider.WebsiteContractError,
                                     match=r"answers /\.well-known/agent-env\.json with text/html, not an env card"):
        await env_gateway_provider._wait_for_websites(
            "http://gw", [WebsiteConfig(backend_image="s", frontend_image=None, environment_name="shop")],
            timeout_s=300, poll_s=0)
    assert asked == ["/svc/shop/.well-known/agent-env.json"]


@pytest.mark.asyncio
@pytest.mark.parametrize("status", [404, 503])
async def test_a_site_whose_cards_path_answers_no_card_falls_back_to_its_health_path(status):
    def site(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/svc/shop/.well-known/agent-env.json":
            return httpx.Response(status, text="<html>missing</html>", headers={"content-type": "text/html"})
        return httpx.Response(200) if request.url.path == "/svc/shop/api/health" else httpx.Response(500)

    with _sites(site):
        await env_gateway_provider._wait_for_websites(
            "http://gw", [WebsiteConfig(backend_image="s", frontend_image=None, environment_name="shop")], poll_s=0)


# --- children on sandboxes of their own: the gateway fronts each as it does an MCP server, by its name ---

def test_compose_fronts_each_external_child_as_an_mcp_server_and_a_rest_route_by_its_name():
    from agent_env.env.envs.service_db import ServiceDBConfig
    from agent_env.env.gateway import ExternalChild

    compose = yaml.safe_load(EnvironmentGatewayProvider().create_docker_compose(
        mcp_servers=[MCPServerConfig(image="mcp-slack", environment_name="slack")], gateway_image="agent-gateway",
        state_provider=LocalPostgresStateProvider(service_db_config=ServiceDBConfig()),
        state_instance=LocalPostgresStateProvider.default_instance(),
        external_children=(ExternalChild("desktop", "https://desk.example/mcp", "https://desk.example"),)))

    env = dict(line.split("=", 1) for line in compose["services"][GATEWAY_SERVICE_NAME]["environment"])
    assert env["INTERNAL_MCP_SERVERS"].split(",") == ["slack", "desktop=https://desk.example/mcp"]
    assert "desktop=https://desk.example" in env["REST_PROXY_URLS"].split(",")
    assert "CLOCK_FOLLOWER_TOKENS" not in env


def test_compose_names_the_gateways_computers_with_their_own_tokens_and_logs_none_of_them(caplog):
    from agent_env.env.envs.service_db import ServiceDBConfig
    from agent_env.env.gateway import ExternalChild

    def gateway_env(control_token):
        rendered = EnvironmentGatewayProvider().create_docker_compose(
            mcp_servers=[MCPServerConfig(image="mcp-slack", environment_name="slack")], gateway_image="agent-gateway",
            state_provider=LocalPostgresStateProvider(service_db_config=ServiceDBConfig()),
            state_instance=LocalPostgresStateProvider.default_instance(), control_token=control_token,
            external_children=(ExternalChild("desktop", "https://desk.example/mcp", "https://desk.example",
                                             control_token="desk-own"),
                               ExternalChild("laptop", "https://lap.example/mcp", "https://lap.example",
                                             control_token="lap-own")))
        return dict(line.split("=", 1) for line in yaml.safe_load(rendered)["services"][GATEWAY_SERVICE_NAME]["environment"])

    caplog.set_level(logging.DEBUG)
    assert gateway_env("gw-token")["CHILD_CONTROL_TOKENS"] == gateway_env(None)["CHILD_CONTROL_TOKENS"] == \
        "desktop=desk-own,laptop=lap-own"
    assert "CONTROL_TOKEN_CHILDREN" not in gateway_env("gw-token")
    assert gateway_env("gw-token")["AGENTENV_CONTROL_TOKEN"] == "gw-token"
    assert "AGENTENV_CONTROL_TOKEN_SHA256" not in gateway_env("gw-token")
    assert "AGENTENV_CONTROL_TOKEN" not in gateway_env(None)
    assert gateway_env("gw-token")["COMPUTERS"] == gateway_env(None)["COMPUTERS"] == "desktop,laptop"
    assert "desk-own" not in caplog.text and "lap-own" not in caplog.text


def test_compose_declares_the_children_that_follow_the_clock_by_their_read_tokens():
    from agent_env.env.envs.service_db import ServiceDBConfig
    from agent_env.env.gateway import ExternalChild

    rendered = EnvironmentGatewayProvider().create_docker_compose(
        mcp_servers=[], gateway_image="agent-gateway",
        state_provider=LocalPostgresStateProvider(service_db_config=ServiceDBConfig()),
        state_instance=LocalPostgresStateProvider.default_instance(),
        external_children=(ExternalChild("desktop", "https://desk.example/mcp", "https://desk.example", "read-desk"),
                           ExternalChild("phone", "https://phone.example/mcp", "https://phone.example"),
                           ExternalChild("laptop", "https://lap.example/mcp", "https://lap.example", "read-lap")))

    services = yaml.safe_load(rendered)["services"]
    holders = {name: [item for item in service.get("environment", []) if item.startswith("CLOCK_FOLLOWER_TOKENS=")]
               for name, service in services.items()}
    assert {name: items for name, items in holders.items() if items} == {
        GATEWAY_SERVICE_NAME: ["CLOCK_FOLLOWER_TOKENS=desktop=read-desk,laptop=read-lap"]}


def test_no_service_depends_on_the_gateway_so_a_vm_deploy_can_start_them_all_before_it():
    """A VM deploy with children runs ``compose up --scale gateway=0`` first, which starts a service that depends on the
    gateway with it, before its children answer."""
    from agent_env.env.envs.service_db import ServiceDBConfig

    compose = yaml.safe_load(EnvironmentGatewayProvider().create_docker_compose(
        mcp_servers=[MCPServerConfig(image="mcp-slack", environment_name="slack")], gateway_image="agent-gateway",
        website_configs=[WebsiteConfig(backend_image="shop-back", frontend_image="shop-front", environment_name="shop")],
        state_provider=LocalPostgresStateProvider(service_db_config=ServiceDBConfig(db_web_image="pgweb", db_mcp_image="db-mcp")),
        state_instance=LocalPostgresStateProvider.default_instance()))

    assert {name: service.get("depends_on") for name, service in compose["services"].items()
            if GATEWAY_SERVICE_NAME in (service.get("depends_on") or ())} == {}


@pytest.mark.asyncio
async def test_a_vm_deploy_starts_its_children_beside_its_services_and_the_gateway_after_them_fronting_each():
    """The children get the gateway's address before the gateway starts, which then waits for each to answer; every
    child is reached as the VM reaches it."""
    from agent_env.env.gateway import ExternalChild, GatewayMode
    from agent_env.providers.env_state import DatabaseStateProvider

    gp = EnvironmentGatewayProvider()
    gp._state_provider = MagicMock(spec=DatabaseStateProvider, prepare=AsyncMock())
    gp._state_instance = MagicMock()
    sandbox = AsyncMock(tunnel_urls={18765: "https://gw.example"})
    sandbox.url_from_sandbox = MagicMock(side_effect=lambda url: url.replace("localhost", "host.docker.internal"))
    order, composes = [], []

    async def children(reach):
        order.append(("children", reach))
        return [ExternalChild("desktop", "http://localhost:20001/mcp", "http://localhost:20001", "read-desk")]

    def compose(**kwargs):
        composes.append(kwargs.get("external_children", ()))
        return f"compose {len(composes)}"

    class _Stop(Exception):
        """Abort once the gateway's compose up has run."""

    async def up(sandbox, args=""):
        order.append(("up", args))
        if not args:
            raise _Stop

    with patch("agent_env.env.env.Env.get", return_value=MagicMock(docker_image_artifact=_loadable("gw"))), \
         patch("agent_env.config.get_config", return_value=MagicMock(default_gateway_env_id="gw-id")), \
         patch.object(gp, "create_docker_compose", side_effect=compose), \
         patch.object(gp, "_compose_up", side_effect=up), \
         pytest.raises(_Stop):
        await gp._deploy_via_vm(
            sandbox_provider=MagicMock(create_vm=AsyncMock(return_value=sandbox)),
            mcp_servers=[MCPServerConfig(image="mcp-slack", environment_name="slack")], mcp_server_images=[_loadable("mcp-slack")],
            gateway_port=18765, website_configs=None, website_images=None, gateway_mode=GatewayMode.PERFORMANCE, ttl_seconds=60,
            disk_size_gb=10, children=children, control_token="gw-token")

    assert sorted(order[:2]) == [("children", "https://gw.example"), ("up", f"--scale {GATEWAY_SERVICE_NAME}=0")]
    assert order[2:] == [("up", "")]
    assert composes == [(), (ExternalChild("desktop", "http://host.docker.internal:20001/mcp", "http://host.docker.internal:20001",
                                           "read-desk"),)]
    written = [call.args[:2] for call in sandbox.write_secret_file.await_args_list]
    assert (b"compose 2\n", f"{GATEWAY_APP_DIR}/docker-compose.yml") in written


@pytest.mark.asyncio
@pytest.mark.parametrize("failing", ["children", "up"])
async def test_a_vm_deploy_whose_children_or_services_fail_raises_once_both_have_ended_and_starts_no_gateway(failing):
    from agent_env.env.gateway import GatewayMode
    from agent_env.providers.env_state import DatabaseStateProvider

    gp = EnvironmentGatewayProvider()
    gp._state_provider = MagicMock(spec=DatabaseStateProvider, prepare=AsyncMock())
    gp._state_instance = MagicMock()
    ended = []

    async def children(reach):
        await asyncio.sleep(0.05)
        ended.append("children")
        if failing == "children":
            raise RuntimeError("children")
        return []

    async def up(sandbox, args=""):
        assert args, "the gateway started"
        ended.append("up")
        if failing == "up":
            raise RuntimeError("up")

    with patch("agent_env.env.env.Env.get", return_value=MagicMock(docker_image_artifact=_loadable("gw"))), \
         patch("agent_env.config.get_config", return_value=MagicMock(default_gateway_env_id="gw-id")), \
         patch.object(gp, "create_docker_compose", return_value="compose"), \
         patch.object(gp, "_compose_up", side_effect=up), \
         pytest.raises(RuntimeError, match=f"^{failing}$"):
        await gp._deploy_via_vm(
            sandbox_provider=MagicMock(create_vm=AsyncMock(return_value=AsyncMock(tunnel_urls={}))),
            mcp_servers=[], mcp_server_images=[], gateway_port=18765, website_configs=None, website_images=None,
            gateway_mode=GatewayMode.PERFORMANCE, ttl_seconds=60, disk_size_gb=10, children=children)

    assert sorted(ended) == ["children", "up"]


@pytest.mark.asyncio
async def test_container_mode_starts_children_beside_its_servers_and_hands_the_gateway_each_as_its_provider_reaches_it(monkeypatch):
    """Container mode creates the gateway last, so its children get no address of it."""
    from agent_env.env.gateway import ExternalChild, GatewayMode

    monkeypatch.setattr(env_gateway_provider, "sandbox_request_header_names", lambda: ())
    provider = ModalSandboxProvider()
    gp = EnvironmentGatewayProvider()
    gp._state_provider = LocalPostgresStateProvider()
    create_calls, reaches = [], []

    async def fake_create_container(**kwargs):
        create_calls.append(kwargs)
        port = kwargs["port"]
        if kwargs.get("is_tcp"):
            return _FakeSandbox(f"db-{port}", port, f"tcp://db.modal.host:{port}")
        return _FakeSandbox(f"sb-{kwargs['image_name']}-{port}", port, f"https://{kwargs['image_name']}.modal.host")

    async def children(reach):
        reaches.append(reach)
        return [ExternalChild("desktop", "https://desk.example/mcp", "https://desk.example", "read-desk", "desk-own")]

    gateway_env = MagicMock(docker_image_artifact=_image("agent-gateway"))
    db_env = MagicMock()
    db_env.to_config.return_value = MagicMock(db_image="postgres:16-alpine", db_web_image=None, db_mcp_image=None)
    gp._init_service_db_via_exec = AsyncMock()
    gp._wait_for_tunnel = AsyncMock(return_value=_CARD)
    gp._refuse_tool_name_clashes = AsyncMock()
    gp._served_consoles = AsyncMock(return_value={})
    with patch.object(provider, "create_container", side_effect=fake_create_container), \
         patch("agent_env.env.env.Env.get", side_effect=lambda env_id, *a, **k: gateway_env if env_id == "gw-id" else db_env), \
         patch("agent_env.config.get_config", return_value=MagicMock(default_gateway_env_id="gw-id", default_service_db_env_id="db-id")):
        await gp._deploy_via_containers(
            sandbox_provider=provider, mcp_servers=[MCPServerConfig(image="mcp-slack", environment_name="slack")],
            mcp_server_images=[_image("mcp-slack")], gateway_port=18765, website_configs=None,
            gateway_mode=GatewayMode.PERFORMANCE, ttl_seconds=60, disk_size_gb=10, children=children,
            control_token="gw-token")

    env = create_calls[-1]["env"]
    assert reaches == [None]
    assert env["INTERNAL_MCP_SERVERS"].split(",")[-1] == "desktop=https://desk.example/mcp"
    assert env["REST_PROXY_URLS"].split(",")[-1] == "desktop=https://desk.example"
    assert env["CLOCK_FOLLOWER_TOKENS"] == "desktop=read-desk"
    assert env["CHILD_CONTROL_TOKENS"] == "desktop=desk-own"
    assert "CONTROL_TOKEN_CHILDREN" not in env
    assert env["COMPUTERS"] == "desktop"


def _run_probe(tmp_path, statuses: dict[str, int]) -> int:
    """Run the site health probe the way compose does, in a shell that has python3 but no curl, wget or node, against
    a server that answers each path with its status in ``statuses`` and every other path with 404."""
    import http.server
    import os
    import shutil
    import subprocess
    import sys
    import threading

    from pytest_socket import enable_socket

    enable_socket()

    class Handler(http.server.BaseHTTPRequestHandler):
        def do_GET(self):
            self.send_response(statuses.get(self.path, 404))
            self.end_headers()

        def log_message(self, *args):
            pass

    server = http.server.ThreadingHTTPServer(("localhost", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    (bin_dir / "python3").symlink_to(sys.executable)
    try:
        probe = env_gateway_provider._http_probe(server.server_port, "/.well-known/agent-env.json", "/api/health")
        return subprocess.run([shutil.which("sh"), "-c", probe.replace("$$", "$")], timeout=30,
                              env={**os.environ, "PATH": str(bin_dir)}).returncode
    finally:
        server.shutdown()


def test_a_site_image_without_curl_passes_its_health_probe_once_its_health_path_answers(tmp_path):
    assert _run_probe(tmp_path, {"/api/health": 200}) == 0


def test_a_site_answering_only_errors_fails_its_health_probe(tmp_path):
    assert _run_probe(tmp_path, {"/.well-known/agent-env.json": 500, "/api/health": 503}) != 0


_TIMEOUT = httpx.ReadTimeout("slow")
_REFUSED = httpx.ConnectError("refused")
_DROPPED = httpx.RemoteProtocolError("Server disconnected without sending a response.")
_GUARDED = {"pgweb": ([401], [200]), "db-mcp": ([401], [404])}
_BOTH = {"pgweb": "https://gw.example/svc/pgweb/", "db-mcp": "https://gw.example/svc/db-mcp/mcp"}


@pytest.mark.asyncio
@pytest.mark.parametrize("answers, recorded", [
    pytest.param(_GUARDED, _BOTH, id="both-guarded-and-reached"),
    pytest.param({**_GUARDED, "db-mcp": ([401], [502] * 3)}, {"pgweb": _BOTH["pgweb"]}, id="db-mcp-unreachable"),
    pytest.param({**_GUARDED, "db-mcp": ([401], [502, 404])}, _BOTH, id="db-mcp-up-on-the-second-ask"),
    pytest.param({**_GUARDED, "pgweb": ([_TIMEOUT, 401], [200])}, _BOTH, id="pgweb-slow-once"),
    pytest.param({**_GUARDED, "pgweb": ([_TIMEOUT] * 3, [])}, {"db-mcp": _BOTH["db-mcp"]}, id="pgweb-silent"),
    pytest.param({**_GUARDED, "pgweb": ([_DROPPED, 401], [_REFUSED, 200])}, _BOTH, id="pgweb-tunnel-drops-once"),
    pytest.param({"pgweb": ([404], []), "db-mcp": ([404], [])}, {}, id="older-gateway"),
    pytest.param({"pgweb": ([200], []), "db-mcp": ([200], [])}, {}, id="open"),
    pytest.param({"pgweb": ([_REFUSED] * 3, []), "db-mcp": ([_REFUSED] * 3, [])}, {}, id="unreachable-gateway"),
])
async def test_the_record_names_each_console_the_gateway_guards_and_reaches(monkeypatch, answers, recorded):
    """A console counts when the gateway refuses it without the control token and, with the token, answers for it
    rather than with a 5xx: an older gateway image answers 404, and a console bound where the gateway can't reach it
    leaves the gateway a 502. A timeout, a dropped connection or a 5xx is asked again, three times in all here."""
    queues = {(key, with_token): list(replies) for key, (bare, token) in answers.items()
              for with_token, replies in ((False, bare), (True, token))}

    def reply(request: httpx.Request) -> httpx.Response:
        key = request.url.path.split("/")[2]
        with_token = request.headers.get("authorization") == "Bearer tok"
        answer = queues[key, with_token].pop(0)
        if isinstance(answer, Exception):
            raise answer
        return httpx.Response(answer)

    real = httpx.AsyncClient
    monkeypatch.setattr(httpx, "AsyncClient", lambda **kw: real(transport=httpx.MockTransport(reply), **kw))
    monkeypatch.setattr(env_gateway_provider, "_CONSOLE_RETRY_PAUSE_S", 0)
    monkeypatch.setattr(env_gateway_provider, "_CONSOLE_ATTEMPTS", 3)
    served = await EnvironmentGatewayProvider()._served_consoles("https://gw.example", ["pgweb", "db-mcp"], "tok")
    assert served == recorded


@pytest.mark.asyncio
@pytest.mark.parametrize("consoles, token", [([], "tok"), (["pgweb", "db-mcp"], None)])
async def test_a_deploy_without_consoles_or_a_token_asks_the_gateway_nothing(monkeypatch, consoles, token):
    monkeypatch.setattr(httpx, "AsyncClient", MagicMock(side_effect=AssertionError("asked the gateway")))
    assert await EnvironmentGatewayProvider()._served_consoles("https://gw.example", consoles, token) == {}



@pytest.mark.parametrize("gateway, ancestors", [
    ({}, None),
    ({"console_frame_ancestors": ["https://app.example.com", "https://*.example.org"]},
     "https://app.example.com https://*.example.org")], ids=["none", "two"])
def test_the_gateway_takes_the_configured_frame_ancestors_with_its_consoles(monkeypatch, gateway, ancestors):
    monkeypatch.setattr(env_gateway_provider, "get_config", lambda: config_with_document({"gateway": gateway}))
    environment = env_gateway_provider.consoles_environment({"pgweb": "http://pgweb:8081"})
    assert environment.get("CONSOLE_FRAME_ANCESTORS") == ancestors
    assert environment["CONSOLE_URLS"] == "pgweb=http://pgweb:8081"
    assert env_gateway_provider.consoles_environment({}) == {}


@pytest.mark.parametrize("value", ["https://app.example.com", ["app.example.com"], ["https://app.example.com/x"], [1]],
                         ids=["not-a-list", "no-scheme", "a-path", "not-a-string"])
def test_a_frame_ancestors_setting_that_is_not_a_list_of_origins_is_refused(monkeypatch, value):
    monkeypatch.setattr(env_gateway_provider, "get_config",
                        lambda: config_with_document({"gateway": {"console_frame_ancestors": value}}))
    with pytest.raises(ConfigError, match="console_frame_ancestors"):
        env_gateway_provider.consoles_environment({"pgweb": "http://pgweb:8081"})

@pytest.mark.parametrize("images, consoles", [
    ({"db_web_image": "pgweb:1", "db_mcp_image": "db-mcp:1"}, "pgweb=http://pgweb:8081,db-mcp=http://db-mcp:8000"),
    ({"db_web_image": "pgweb:1"}, "pgweb=http://pgweb:8081"), ({}, None)], ids=["both", "pgweb", "none"])
def test_compose_hands_the_gateway_the_sql_consoles_it_renders_on_their_network(images, consoles):
    from agent_env.env.envs.service_db import ServiceDBConfig

    compose = EnvironmentGatewayProvider().create_docker_compose(
        mcp_servers=[MCPServerConfig(image="mcp-slack", environment_name="slack")], gateway_image="agent-gateway",
        state_provider=LocalPostgresStateProvider(service_db_config=ServiceDBConfig(**images)),
        state_instance=LocalPostgresStateProvider.default_instance(), control_token="t0k")
    services = yaml.safe_load(compose)["services"]
    gateway = dict(item.split("=", 1) for item in services[GATEWAY_SERVICE_NAME]["environment"])
    assert gateway.get("CONSOLE_URLS") == consoles
    for console in (consoles or "").split(","):
        if console:
            name = console.split("=", 1)[0]
            assert set(services[name]["networks"]) & set(services[GATEWAY_SERVICE_NAME]["networks"])


@pytest.mark.asyncio
async def test_container_mode_hands_the_gateway_its_consoles_on_the_private_network_and_records_them_there(monkeypatch):
    """The gateway reaches pgweb and db-mcp at their private hosts, and the record names them under the gateway's URL
    once the gateway refuses them without the token and serves them with it."""
    provider, gp = ModalSandboxProvider(), EnvironmentGatewayProvider()
    made: dict[str, tuple[_FakeSandbox, dict]] = {}

    async def create_container(**kwargs):
        name = kwargs["image_name"].rsplit("/", 1)[-1]
        sandbox = _FakeSandbox(name, kwargs["port"], f"https://{name}.modal.host")
        made[name] = (sandbox, kwargs)
        return sandbox

    real = httpx.AsyncClient
    monkeypatch.setattr(httpx, "AsyncClient", lambda **kw: real(transport=httpx.MockTransport(
        lambda request: httpx.Response(404 if not request.url.path.startswith("/svc/")
                                       else 200 if request.headers.get("authorization") == "Bearer t0k" else 401)),
        **kw))
    with _slack_in_containers(gp, provider, create_container) as args:
        del gp._served_consoles  # the real check, asking the gateway
        deployed = await gp._deploy_via_containers(sandbox_provider=provider, control_token="t0k", **args)
    pgweb, db_mcp = made["pgweb"][0], made["db-mcp"][0]
    assert {name: kwargs.get("expose_externally", True) for name, (_, kwargs) in made.items()
            if name in ("pgweb", "db-mcp")} == {"pgweb": False, "db-mcp": False}
    assert made["agent-gateway"][1]["env"]["CONSOLE_URLS"] == (
        f"pgweb=http://{pgweb.private_host}:8081,db-mcp=http://{db_mcp.private_host}:8000")
    assert (deployed.db_web_gateway_url, deployed.db_mcp_gateway_url) == (
        "https://agent-gateway.modal.host/svc/pgweb/", "https://agent-gateway.modal.host/svc/db-mcp/mcp")


@pytest.mark.parametrize("name", ["pgweb", "db-mcp"])
def test_a_website_cant_take_a_consoles_svc_key(name):
    from agent_env.providers.env_providers.env_gateway_provider import _compose_name_problems

    site = WebsiteConfig(backend_image="be", frontend_image=None, environment_name=name)
    assert any("SQL console" in problem for problem in _compose_name_problems([], [site]))


@pytest.mark.asyncio
async def test_a_reattach_takes_back_the_slot_layout_its_record_kept():
    sandboxes = {i: _FakeSandbox(i, 18765, f"https://{i}") for i in ("gw", "srv", "db", "pg")}
    record = dataclasses.replace(_multi_record([]), stack_layout=StackLayout.for_slot(2).to_record())
    gp = EnvironmentGatewayProvider()
    with patch("agent_env.providers.build_sandbox_provider", return_value=MagicMock(get_sandbox=AsyncMock(side_effect=sandboxes.get))):
        await gp._reattach(MultiEnv(id="crm-suite", version=2, mcp_server_envs=[_mcp("slack")]), record)
    assert gp.stack_layout == StackLayout.for_slot(2)


@pytest.mark.asyncio
async def test_a_reattach_of_a_record_with_no_layout_uses_the_default_stack():
    sandboxes = {i: _FakeSandbox(i, 18765, f"https://{i}") for i in ("gw", "srv", "db", "pg")}
    gp = EnvironmentGatewayProvider()
    gp._stack_layout = StackLayout.for_slot(1)
    with patch("agent_env.providers.build_sandbox_provider", return_value=MagicMock(get_sandbox=AsyncMock(side_effect=sandboxes.get))):
        await gp._reattach(MultiEnv(id="crm-suite", version=2, mcp_server_envs=[_mcp("slack")]), _multi_record([]))
    assert gp.stack_layout is DEFAULT_STACK_LAYOUT


@pytest.mark.asyncio
async def test_a_reattach_of_a_damaged_layout_raises_before_touching_any_sandbox():
    get_sandbox = AsyncMock()
    record = dataclasses.replace(_multi_record([]), stack_layout={"compose_project": "s1"})
    with patch("agent_env.providers.build_sandbox_provider", return_value=MagicMock(get_sandbox=get_sandbox)), \
         pytest.raises(ValueError):
        await EnvironmentGatewayProvider()._reattach(MultiEnv(id="crm-suite", version=2, mcp_server_envs=[_mcp("slack")]), record)
    get_sandbox.assert_not_awaited()


def test_a_gateway_record_keeps_its_slot_layout_through_storage_and_an_older_record_has_none():
    record = dataclasses.replace(_multi_record([]), stack_layout=StackLayout.for_slot(4).to_record())
    assert DeployedEnv.from_dict(dataclasses.asdict(record)).stack_layout == StackLayout.for_slot(4).to_record()
    older = {k: v for k, v in dataclasses.asdict(_multi_record([])).items() if k != "stack_layout"}
    assert DeployedEnv.from_dict(older).stack_layout is None


def _server_env(name: str, reaches=None):
    from agent_env.env.envs.mcp_server import MCPServerEnv

    image = MagicMock(image_name=f"mcp-{name}")
    return MCPServerEnv(id=name, version=1, docker_image_artifact=image, environment_name=name, reaches=reaches)


def test_a_server_that_names_what_it_reaches_shares_a_network_with_only_those_and_the_gateway():
    from agent_env.env.envs.service_db import ServiceDBConfig
    from agent_env.providers.env_providers.env_gateway_provider import _server_configs

    mcp_servers = _server_configs([_server_env("slack"), _server_env("github"), _server_env("shell", reaches=["github"]),
                                   _server_env("lone", reaches=[])])
    compose = yaml.safe_load(EnvironmentGatewayProvider().create_docker_compose(
        mcp_servers=mcp_servers,
        gateway_image="agent-gateway",
        gateway_port=18765,
        state_provider=LocalPostgresStateProvider(service_db_config=ServiceDBConfig(db_web_image="pgweb", db_mcp_image="db-mcp")),
        state_instance=LocalPostgresStateProvider.default_instance(),
    ))

    networks = {name: service["networks"] for name, service in compose["services"].items()}
    assert networks == {
        "servicedb": ["env-network"], "pgweb": ["env-network"], "db-mcp": ["env-network"],
        "slack": ["env-network"], "github": ["env-network", "shell-private-network"],
        "shell": ["shell-private-network"], "lone": ["lone-private-network"],
        GATEWAY_SERVICE_NAME: ["env-network", "shell-private-network", "lone-private-network"],
    }
    assert list(compose["networks"]) == ["env-network", "shell-private-network", "lone-private-network"]
    for name in ("shell", "lone"):
        service = compose["services"][name]
        assert "depends_on" not in service and not any(e.startswith("DATABASE_URL=") for e in service["environment"])
    gateway = dict(item.split("=", 1) for item in compose["services"][GATEWAY_SERVICE_NAME]["environment"])
    assert gateway["INTERNAL_MCP_SERVERS"] == "slack,github,shell,lone"


@pytest.mark.parametrize("name", ["env", "website"])
def test_a_private_servers_network_is_never_the_envs_or_the_sites(name):
    from agent_env.providers.env_providers.env_gateway_provider import _server_configs

    [config] = _server_configs([_server_env(name, reaches=[])])
    assert config.networks == (f"{name}-private-network",) and not config.uses_database


def test_servers_that_name_none_of_what_they_reach_are_all_on_the_envs_network():
    from agent_env.providers.env_providers.env_gateway_provider import _server_configs

    assert [config.networks for config in _server_configs([_server_env("slack"), _server_env("github")])] == [
        ("env-network",), ("env-network",)]


@pytest.mark.parametrize("servers, problem", [
    ([("shell", ["github"])], "'shell' reaches 'github', which is none of the gateway's servers (shell)"),
    ([("shell", ["shell"])], "'shell' reaches itself"),
    ([("shell", ["lone"]), ("lone", [])], "'shell' reaches 'lone', which names what it reaches itself"),
], ids=["absent", "itself", "private"])
def test_a_server_can_reach_only_another_server_of_its_gateway_that_is_on_the_envs_network(servers, problem):
    from agent_env.providers.env_providers.env_gateway_provider import _server_configs

    with pytest.raises(ValueError, match=re.escape(problem)):
        _server_configs([_server_env(name, reaches) for name, reaches in servers])


@pytest.mark.parametrize("reaches", [[], ["github"]], ids=["gateway-only", "a-server"])
def test_a_website_browser_that_names_what_it_reaches_is_refused(reaches):
    from agent_env.providers.env_providers.env_gateway_provider import _with_browser

    with pytest.raises(ValueError, match="the website browser 'playwright' names what it reaches"):
        _with_browser([], [], _server_env("playwright", reaches=reaches))


def test_a_website_browser_that_names_nothing_is_on_the_sites_network():
    from agent_env.providers.env_providers.env_gateway_provider import _with_browser

    servers, _ = _with_browser([], [], _server_env("playwright"))
    assert [config.networks for config in servers] == [("website-network",)]


def test_what_a_server_reaches_is_kept_with_its_env_and_is_a_list_of_names():
    from agent_env.env.envs.mcp_server import reaches_problem

    assert _server_env("shell", reaches=["github"]).to_dict()["reaches"] == ["github"]
    assert _server_env("lone", reaches=[]).to_dict()["reaches"] == []
    assert "reaches" not in _server_env("slack").to_dict()
    assert reaches_problem("github") and reaches_problem(["github", "github"]) and reaches_problem([""])
    with pytest.raises(ValueError, match="reaches is a list"):
        _server_env("shell", reaches="github")
