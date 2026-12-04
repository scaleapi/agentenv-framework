"""A backing server on a task env's clock, end to end on local Docker: its clock/v1 sync_time advertises the follower's
config, so sync_env_clock declares it a follower at the real gateway and hands it the in-compose watch URL; a clock
write that waits for followers waits for it, and once it is retired, writes stop waiting for it."""

import shutil
import subprocess
import tempfile
import time
import uuid
from pathlib import Path

import pytest
from agentenv_protocol.client import ExtensionCallError

from agent_env.a2a_agent.clock import SERVER_FOLLOWING_KEY, retire_server_followers
from agent_env.artifact import DockerImageArtifact
from agent_env.env import MCPServerEnv, MultiEnv
from agent_env.env.gateway.constants import EXT_CLOCK_URI
from agent_env.task_step.context import TaskStepContext
from agent_env.task_step.task_steps.sync_env_clock import SyncEnvClockTaskStep
from tst.integration.store.local_parallel_deploy_test import _seed_bootstrap_envs
from tst.integration.task_step.test_prompt_agent_live_trajectory_local import (
    local_registry as local_registry,
)

pytestmark = [pytest.mark.integration, pytest.mark.int_test_slow]

_REPO = Path(__file__).resolve().parents[3]
VIRTUAL = "2031-03-04T05:06:07Z"
LATER = "2031-03-05T10:00:00Z"
PAUSED = "2031-03-05T12:00:00Z"


def _put_clockapp_image(tag: str) -> DockerImageArtifact:
    with tempfile.TemporaryDirectory() as build_dir:
        bd = Path(build_dir)
        shutil.copytree(_REPO / "packages" / "agentenv-protocol" / "src" / "agentenv_protocol", bd / "agentenv_protocol",
                        ignore=shutil.ignore_patterns("__pycache__"))
        for name in ("server.py", "Dockerfile"):
            shutil.copy(_REPO / "tst" / "data" / "clock_follower_mcp" / name, bd / name)
        build = subprocess.run(["docker", "build", "-t", tag, str(bd)], capture_output=True, text=True)
        assert build.returncode == 0, f"clockapp build failed: {build.stderr[-2000:]}"
    return DockerImageArtifact.put(id=tag, description="server clock e2e", image_name=tag)


def _server_container(needle: str) -> str:
    names = subprocess.run(["docker", "ps", "--format", "{{.Names}}"], capture_output=True, text=True,
                           check=True).stdout.split()
    [name] = [n for n in names if needle in n]
    return name


async def _followers(deployed) -> dict:
    return (await deployed.invoke(EXT_CLOCK_URI, "state", {}, timeout=10)).get("followers") or {}


@pytest.mark.asyncio
async def test_a_backing_server_follows_the_envs_clock_until_it_is_retired(local_registry):
    _seed_bootstrap_envs()
    uid = uuid.uuid4().hex[:8]
    server = MCPServerEnv.put(id=f"clockapp-{uid}", environment_name="warehouse",
                              docker_image_artifact=_put_clockapp_image(f"clockapp-{uid}"))
    env = MultiEnv.put(id=f"serverclock-{uid}", mcp_server_envs=[server], name="suite")
    deployed = await env.deploy(sandbox_type="local", ttl_seconds=900)
    context = TaskStepContext(deployed_envs=[deployed], deployed_agents=[], metadata={})
    try:
        await SyncEnvClockTaskStep(id="clock", version=None, env_id=env.id, virtual_time=VIRTUAL,
                                   virtual_seconds_per_real_second=0, timeout_seconds=60).execute(context)

        [synced] = context.metadata["clock_configurations"][-1]["synced"]
        print("sync outcome:", synced)
        assert (synced["service"], synced["synced"], synced["follower"]) == ("warehouse", True, "svc-warehouse")
        assert [r["follower"] for r in context.metadata[SERVER_FOLLOWING_KEY].values()] == ["svc-warehouse"]
        assert "svc-warehouse" in await _followers(deployed)

        started = time.monotonic()
        await deployed.invoke(EXT_CLOCK_URI, "advance", {"virtual_time": LATER, "wait_followers_s": 20}, timeout=30)
        print(f"advance acknowledged by the server in {time.monotonic() - started:.2f}s")
        state = await deployed.invoke(EXT_CLOCK_URI, "state", {}, timeout=10)
        assert state["followers"]["svc-warehouse"]["version"] is not None

        container = _server_container("warehouse")
        print("server container:", container)
        subprocess.run(["docker", "pause", container], check=True, capture_output=True)
        try:
            with pytest.raises(ExtensionCallError) as frozen:
                await deployed.invoke(EXT_CLOCK_URI, "advance", {"virtual_time": PAUSED, "wait_followers_s": 3},
                                      timeout=30)
        finally:
            subprocess.run(["docker", "unpause", container], check=True, capture_output=True)
        print("advance while the server was frozen:", frozen.value.response.status_code, frozen.value.response.text[:200])
        assert frozen.value.response.status_code == 504 and frozen.value.response.json()["stale"] == ["svc-warehouse"]

        assert await retire_server_followers(context, [env.id]) == ["svc-warehouse"]
        assert "svc-warehouse" not in await _followers(deployed)
        assert not context.metadata[SERVER_FOLLOWING_KEY]

        started = time.monotonic()
        await deployed.invoke(EXT_CLOCK_URI, "advance", {"virtual_time": "2031-03-06T00:00:00Z",
                                                         "wait_followers_s": 20}, timeout=30)
        waited = time.monotonic() - started
        print(f"advance after retiring answered in {waited:.2f}s")
        assert waited < 5
    finally:
        await env.close()
