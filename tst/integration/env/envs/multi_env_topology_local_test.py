"""A multi env whose topology isolates one server, deployed on the local backend's docker compose: the isolated items
server resolves the gateway and the email server it shares a segment with and nothing else, gets no database, and the
gateway still fronts it. Requires a docker daemon; spins up a throwaway ``registry:2`` and skips if it can't start.
"""

import json
import uuid
from pathlib import Path

import pytest

from agent_env.artifact import DockerImageArtifact
from agent_env.env.env import DeployedGatewayEnv
from agent_env.env.envs.mcp_server import MCPServerEnv
from agent_env.env.envs.multi_env import MultiEnv
from tst.integration.env.envs.server_env_local_test import _put_items_image
from tst.integration.store.local_parallel_deploy_test import _docker, _seed_bootstrap_envs, local_stack as local_stack

pytestmark = [pytest.mark.integration, pytest.mark.int_test_slow]

TOPOLOGY = {"segments": {"env": ["@servers", "-items", "@db"], "dev": ["items", "email"]}}
_TST_DATA = Path(__file__).resolve().parents[3] / "data"
_RESOLVES = "import socket, sys\ntry:\n    socket.gethostbyname(sys.argv[1])\nexcept OSError:\n    sys.exit(1)"


@pytest.mark.asyncio
async def test_a_topology_keeps_an_isolated_server_to_the_gateway_and_the_server_it_names(local_stack):
    _seed_bootstrap_envs()
    uid = uuid.uuid4().hex[:8]
    images = {"slack": _put_data_image("slack", uid), "email": _put_data_image("email", uid),
              "items": _put_items_image(f"topology-items-{uid}")}
    servers = [MCPServerEnv.put(id=f"topology-{name}-{uid}", environment_name=name, docker_image_artifact=image)
               for name, image in images.items()]
    env = MultiEnv.put(id=f"topology-{uid}", mcp_server_envs=servers, name="suite", topology=TOPOLOGY)

    deployed = await env.deploy(sandbox_type="local", ttl_seconds=900)
    work_dir = env._sandbox.work_dir
    try:
        assert type(deployed) is DeployedGatewayEnv
        assert "items" in [child["name"] for child in deployed.environment_card["children_environments"]]

        def reaches(source: str, target: str) -> bool:
            return _docker("exec", _container(work_dir, source), "python3", "-c", _RESOLVES, target).returncode == 0

        assert reaches("items", "email") and reaches("items", "gateway")
        assert not reaches("items", "slack") and not reaches("items", "servicedb")
        assert reaches("slack", "email") and reaches("slack", "servicedb") and not reaches("slack", "items")
        assert all(reaches("gateway", name) for name in ("slack", "email", "items", "servicedb"))
        assert "DATABASE_URL" not in _environment(work_dir, "items")
        assert "DATABASE_URL" in _environment(work_dir, "slack")
        await env.close()
    finally:
        _docker("compose", "--project-directory", str(work_dir), "down", "-v", "--remove-orphans")


def _put_data_image(name: str, uid: str) -> DockerImageArtifact:
    """The tst/data ``<name>_mcp`` server, built and stored as an image."""
    tag = f"topology-{name}-{uid}"
    build = _docker("build", "-t", tag, "-f", str(_TST_DATA / f"{name}_mcp/Dockerfile"), str(_TST_DATA))
    assert build.returncode == 0, f"{name}_mcp build failed: {build.stderr[-2000:]}"
    return DockerImageArtifact.put(id=tag, description="topology e2e", image_name=tag)


def _container(work_dir: Path, service: str) -> str:
    """The id of the compose stack's container for ``service``."""
    found = _docker("ps", "-q", "--filter", f"label=com.docker.compose.project.working_dir={work_dir}",
                    "--filter", f"label=com.docker.compose.service={service}").stdout.split()
    assert len(found) == 1, f"{service}: {found}"
    return found[0]


def _environment(work_dir: Path, service: str) -> dict[str, str]:
    env = json.loads(_docker("inspect", "-f", "{{json .Config.Env}}", _container(work_dir, service)).stdout)
    return dict(item.split("=", 1) for item in env)
