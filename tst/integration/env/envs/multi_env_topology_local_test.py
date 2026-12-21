"""Multi envs whose topology sets segments, deployed on the local backend's docker compose and checked from inside the
containers, by name and by connecting to their addresses. An isolated server reaches the gateway and the server it
shares a segment with and nothing else, gets no database, still serves its tools and loads its data through the
gateway, and keeps a snapshot from being taken. A site's frontend joins the segments that hold it and its backend only
those with the database, and a replaced built-in segment puts the website browser with the server it names. Closing
an env removes every container and network its stack made. Requires a docker daemon; spins up a throwaway
``registry:2`` and skips if it can't start.
"""

import contextlib
import json
import uuid
from pathlib import Path

import httpx
import pytest
from agentenv_protocol import client as protocol_v1
from mcp import ClientSession
from mcp.client.streamable_http import streamable_http_client

from agent_env.artifact import DockerImageArtifact
from agent_env.env import legacy_protocol
from agent_env.env.env import DeployedGatewayEnv
from agent_env.env.envs.mcp_server import MCPServerEnv
from agent_env.env.envs.multi_env import MultiEnv
from agent_env.env.envs.website import WebsiteEnv
from agent_env.env.snapshot_store import EnvSnapshot
from agent_env.providers.env_providers.constants import (
    AGENT_ENV_WEBSITE_BACKEND_PORT,
    AGENT_ENV_WEBSITE_BACKEND_SUFFIX,
    AGENT_ENV_WEBSITE_FRONTEND_SUFFIX,
)
from tst.integration.env.envs.multi_env_local_test import _items_universe
from tst.integration.env.envs.server_env_local_test import _put_items_image
from tst.integration.store.local_parallel_deploy_test import _docker, _seed_bootstrap_envs, local_stack as local_stack

pytestmark = [pytest.mark.integration, pytest.mark.int_test_slow]

TOPOLOGY = {"segments": {"env": ["@servers", "-items", "@db"], "dev": ["items", "email"]}}
_TST_DATA = Path(__file__).resolve().parents[3] / "data"
_RESOLVES = "import socket, sys\ntry:\n    socket.gethostbyname(sys.argv[1])\nexcept OSError:\n    sys.exit(1)"
_CONNECTS = ("import socket, sys\nfor ip in sys.argv[2:]:\n    try:\n"
             "        socket.create_connection((ip, int(sys.argv[1])), 3).close()\n        sys.exit(0)\n"
             "    except OSError:\n        pass\nsys.exit(1)")
_POSTGRES_PORT = 5432
_NGINX_PORT = 80


@pytest.mark.asyncio
async def test_a_topology_keeps_an_isolated_server_to_the_gateway_and_the_server_it_names(local_stack):
    _seed_bootstrap_envs()
    uid = uuid.uuid4().hex[:8]
    images = {"slack": _put_image(f"topology-slack-{uid}", "slack_mcp/Dockerfile"),
              "email": _put_image(f"topology-email-{uid}", "email_mcp/Dockerfile"),
              "items": _put_items_image(f"topology-items-{uid}")}
    servers = [MCPServerEnv.put(id=f"topology-{name}-{uid}", environment_name=name, docker_image_artifact=image)
               for name, image in images.items()]
    env = MultiEnv.put(id=f"topology-{uid}", mcp_server_envs=servers, name="suite", topology=TOPOLOGY)

    deployed = await env.deploy(sandbox_type="local", ttl_seconds=900)
    stack = _Stack(env._sandbox.work_dir)
    try:
        assert type(deployed) is DeployedGatewayEnv
        assert stack.resolves("items", "email") and stack.resolves("items", "gateway")
        assert not stack.resolves("items", "slack") and not stack.resolves("items", "servicedb")
        assert stack.resolves("slack", "email") and stack.resolves("slack", "servicedb")
        assert not stack.resolves("slack", "items")
        assert all(stack.resolves("gateway", name) for name in ("slack", "email", "items", "servicedb"))
        assert stack.connects("items", "email", stack.mcp_port("email"))
        assert not stack.connects("items", "slack", stack.mcp_port("slack"))
        assert not stack.connects("items", "servicedb", _POSTGRES_PORT)
        assert stack.connects("slack", "servicedb", _POSTGRES_PORT)
        assert "DATABASE_URL" not in stack.environment("items") and "DATABASE_URL" in stack.environment("slack")

        await env.load_environment_universe_artifact(_items_universe(uid))
        items_url = await legacy_protocol.v1_base_url(deployed, deployed.gateway_url, "items")
        loaded = (await protocol_v1.get_data(items_url, headers=deployed.control_headers)).model_dump()
        assert loaded["parts"][0]["data"] == {"items": ["snap-x", "snap-y"]}
        slack_state = f"{legacy_protocol.environment_base_url(deployed.gateway_url, 'slack')}/export-state"
        assert len(httpx.get(slack_state, headers=deployed.control_headers, timeout=30).json()["channels"]) == 10

        async with _session(deployed) as call:
            assert await call("items_add_item", {"item": "from-agent"})
            assert json.loads(await call("list_items", {}))["items"] == ["snap-x", "snap-y", "from-agent"]
            assert json.loads(await call("channels_list", {"channel_types": "public_channel"}))["ok"]

        with pytest.raises(NotImplementedError, match="has a topology that keeps items out of it"):
            await EnvSnapshot.create(deployed.instance_id)

        assert all(stack.leftovers())
        await env.close()
        assert stack.leftovers() == ("", "")
    finally:
        stack.down()


@pytest.mark.asyncio
async def test_a_topology_places_a_site_and_the_website_browser(local_stack):
    _seed_bootstrap_envs()
    uid = uuid.uuid4().hex[:8]
    slack = MCPServerEnv.put(id=f"topology-site-slack-{uid}", environment_name="slack",
                             docker_image_artifact=_put_image(f"topology-site-slack-{uid}", "slack_mcp/Dockerfile"))
    browser = MCPServerEnv.put(id=f"topology-browser-{uid}", environment_name="browser",
                               docker_image_artifact=_put_items_image(f"topology-browser-{uid}"))
    shop = WebsiteEnv.put(
        id=f"topology-shop-{uid}", environment_name="shop",
        server_docker_image_artifact=_put_image(f"topology-shop-be-{uid}", "slack_website/backend/Dockerfile"),
        frontend_docker_image_artifact=_put_image(f"topology-shop-fe-{uid}", "slack_website/frontend/Dockerfile"))
    env = MultiEnv.put(id=f"topology-site-{uid}", mcp_server_envs=[slack], website_envs=[shop], browser_envs=[browser],
                       name="shopfront", topology={"segments": {"sites": ["@browser", "@sites", "slack"]}})
    backend, frontend = f"shop-{AGENT_ENV_WEBSITE_BACKEND_SUFFIX}", f"shop-{AGENT_ENV_WEBSITE_FRONTEND_SUFFIX}"

    deployed = await env.deploy(sandbox_type="local", ttl_seconds=900)
    stack = _Stack(env._sandbox.work_dir)
    try:
        assert stack.resolves("browser", frontend) and stack.resolves("browser", "slack")
        assert stack.resolves("browser", "gateway")
        assert not stack.resolves("browser", backend) and not stack.resolves("browser", "servicedb")
        assert stack.connects("browser", frontend, _NGINX_PORT)
        assert not stack.connects("browser", backend, AGENT_ENV_WEBSITE_BACKEND_PORT)
        assert stack.resolves(backend, "servicedb") and stack.connects(backend, "servicedb", _POSTGRES_PORT)
        assert "DATABASE_URL" in stack.environment(backend) and "DATABASE_URL" not in stack.environment("browser")

        page = httpx.get(f"{deployed.gateway_url}/website/shop/", timeout=30)
        assert page.status_code == 200 and "Slack Workspace" in page.text
        assert httpx.get(f"{deployed.gateway_url}/svc/shop/api/health", timeout=30).status_code == 200
        async with _session(deployed) as call:
            assert await call("browser_add_item", {"item": "opened"})
            assert json.loads(await call("channels_list", {"channel_types": "public_channel"}))["ok"]

        assert all(stack.leftovers())
        await env.close()
        assert stack.leftovers() == ("", "")
    finally:
        stack.down()


class _Stack:
    """A deployed compose stack, looked into from its own containers."""

    def __init__(self, work_dir: Path):
        self.work_dir = work_dir
        self.project = _docker("inspect", "-f", '{{index .Config.Labels "com.docker.compose.project"}}',
                               self.container("gateway")).stdout.strip()
        assert self.project, "the gateway container names no compose project"

    def container(self, service: str) -> str:
        found = _docker("ps", "-q", "--filter", f"label=com.docker.compose.project.working_dir={self.work_dir}",
                        "--filter", f"label=com.docker.compose.service={service}").stdout.split()
        assert len(found) == 1, f"{service}: {found}"
        return found[0]

    def environment(self, service: str) -> dict[str, str]:
        env = json.loads(_docker("inspect", "-f", "{{json .Config.Env}}", self.container(service)).stdout)
        return dict(item.split("=", 1) for item in env)

    def mcp_port(self, service: str) -> int:
        return int(self.environment(service)["MCP_PORT"])

    def resolves(self, source: str, target: str) -> bool:
        return _docker("exec", self.container(source), "python3", "-c", _RESOLVES, target).returncode == 0

    def connects(self, source: str, target: str, port: int) -> bool:
        """Whether ``source`` opens a TCP connection to any of ``target``'s addresses, on any of its networks."""
        addresses = _docker("inspect", "-f", "{{range .NetworkSettings.Networks}}{{.IPAddress}} {{end}}",
                            self.container(target)).stdout.split()
        assert addresses, f"{target} has no address"
        return _docker("exec", self.container(source), "python3", "-c", _CONNECTS, str(port),
                       *addresses).returncode == 0

    def leftovers(self) -> tuple[str, str]:
        """The containers and networks of the stack's compose project still there."""
        label = f"label=com.docker.compose.project={self.project}"
        return (_docker("ps", "-aq", "--filter", label).stdout.strip(),
                _docker("network", "ls", "-q", "--filter", label).stdout.strip())

    def down(self) -> None:
        _docker("compose", "--project-directory", str(self.work_dir), "down", "-v", "--remove-orphans")


@contextlib.asynccontextmanager
async def _session(deployed: DeployedGatewayEnv):
    """A tool caller on the env's gateway MCP endpoint, each tool found by the name it ends with."""
    async with streamable_http_client(deployed.mcp_url) as (read, write, _):
        async with ClientSession(read, write) as session:
            await session.initialize()
            names = [tool.name for tool in (await session.list_tools()).tools]

            async def call(suffix: str, arguments: dict) -> str:
                name = next(name for name in names if name.endswith(suffix))
                result = await session.call_tool(name, arguments)
                assert not result.isError, f"{name}: {result.content}"
                return "".join(getattr(part, "text", "") for part in result.content)
            yield call


def _put_image(tag: str, dockerfile: str) -> DockerImageArtifact:
    """An image built from a tst/data Dockerfile, with tst/data as its context."""
    build = _docker("build", "-t", tag, "-f", str(_TST_DATA / dockerfile), str(_TST_DATA))
    assert build.returncode == 0, f"{dockerfile} build failed: {build.stderr[-2000:]}"
    return DockerImageArtifact.put(id=tag, description="topology e2e", image_name=tag)
