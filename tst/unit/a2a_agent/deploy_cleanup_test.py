"""``A2AAgent.deploy`` closes the sandbox it created when the deploy fails or is cancelled, so an agent that never
made it into a run's context doesn't outlive it, and the run notes no deployment. One that succeeds is recorded with a
control token of its own, and noted as a deployment on its sandbox. ``close`` removes the work folder of a sandbox it
terminated on this machine, which no run's teardown records, and keeps one that wouldn't terminate."""

import asyncio

import pytest

from agent_env.a2a_agent import a2a_agent
from agent_env.a2a_agent.a2a_agent import DEFAULT_A2A_PORT, A2AAgent
from agent_env.a2a_agent.store import A2AAgentInstanceStore, get_a2a_agent_instance_store
from agent_env.artifact.artifacts.docker_image import DockerImageArtifact
from agent_env.providers.sandbox_providers import sandbox_provider
from agent_env.providers.sandbox_providers.deployed import Deployed, SandboxImage, recording
from agent_env.providers.sandbox_providers.sandbox import RanImage
from agent_env.providers.sandbox_providers.sandbox_provider import SANDBOX_MODE_CONTAINER, SandboxProvider


class _Sandbox:
    sandbox_id, type, mode, network_policy, booted_image = "sb-agent", "fake", SANDBOX_MODE_CONTAINER, None, None
    tunnel_urls = {DEFAULT_A2A_PORT: "http://agent"}
    ON_THIS_MACHINE = False
    terminated = False

    async def terminate(self):
        self.terminated = True


@pytest.mark.asyncio
@pytest.mark.parametrize("ending", ["cancel", "raise"])
async def test_a_deploy_that_stops_waiting_for_its_card_closes_its_sandbox(monkeypatch, local_stores, ending):
    sandbox, waiting = _Sandbox(), asyncio.Event()

    class _Provider(SandboxProvider):
        async def create_sandbox(self, **_):
            return sandbox

    async def wait_for_card(self, url):
        waiting.set()
        if ending == "raise":
            raise RuntimeError("no card")
        await asyncio.Event().wait()

    monkeypatch.setattr(sandbox_provider, "build_sandbox_provider", lambda name: _Provider())
    monkeypatch.setattr(A2AAgent, "_wait_for_agent_card", wait_for_card)
    agent = A2AAgent(id="solver", version=1, docker_image_artifact=DockerImageArtifact(id="img", description="d", image_name="img"))
    with recording() as noted:
        deploying = asyncio.ensure_future(agent.deploy(
            sandbox_type="fake", env_vars={"LITELLM_API_KEY": "k", "LITELLM_BASE_URL": "http://llm"}))
        await waiting.wait()

        deploying.cancel()
        with pytest.raises((asyncio.CancelledError, RuntimeError)):
            await deploying

    assert sandbox.terminated and list(noted) == []


@pytest.mark.asyncio
async def test_each_deploy_is_recorded_with_a_control_token_of_its_own_which_the_agent_is_handed(
    monkeypatch, local_stores,
):
    handed: list[str | None] = []

    class _Provider(SandboxProvider):
        async def create_sandbox(self, *, env, **_):
            handed.append(env.get("AGENTENV_CONTROL_TOKEN"))
            return _Sandbox()

    async def card(self, url):
        return {"name": "solver"}

    monkeypatch.setattr(sandbox_provider, "build_sandbox_provider", lambda name: _Provider())
    monkeypatch.setattr(A2AAgent, "_wait_for_agent_card", card)
    agent = A2AAgent(id="solver", version=1, docker_image_artifact=DockerImageArtifact(id="img", description="d", image_name="img"))
    env_vars = {"LITELLM_API_KEY": "k", "LITELLM_BASE_URL": "http://llm", "AGENTENV_CONTROL_TOKEN": "caller-chosen"}

    with recording() as noted:
        first = await agent.deploy(sandbox_type="fake", env_vars=env_vars)
        second = await agent.deploy(sandbox_type="fake", env_vars=env_vars)

    assert first.control_token and second.control_token and first.control_token != second.control_token
    assert handed == [first.control_token, second.control_token]
    assert first.control_headers == {"AgentEnv-Control-Token": first.control_token}
    assert get_a2a_agent_instance_store().get(first.instance_id).control_token == first.control_token
    assert list(noted) == [Deployed("agent", "solver", "sb-agent", "fake")] * 2
    assert noted.images == [SandboxImage("sb-agent", "agent", RanImage("img"))] * 2


@pytest.mark.asyncio
async def test_a_deploy_cancelled_while_its_image_is_looked_up_saves_no_instance_and_closes_its_sandbox(
        monkeypatch, local_stores):
    sandbox = _Sandbox()

    class _Provider(SandboxProvider):
        async def create_sandbox(self, **_):
            return sandbox

    async def card(self, url):
        return {"name": "solver"}

    async def cancelled(*args, **kwargs):
        raise asyncio.CancelledError

    monkeypatch.setattr(sandbox_provider, "build_sandbox_provider", lambda name: _Provider())
    monkeypatch.setattr(A2AAgent, "_wait_for_agent_card", card)
    monkeypatch.setattr(a2a_agent, "note_image", cancelled)
    saved = []
    monkeypatch.setattr(A2AAgentInstanceStore, "create_instance", lambda self, deployed, ttl: saved.append(deployed))
    agent = A2AAgent(id="solver", version=1, docker_image_artifact=DockerImageArtifact(id="img", description="d", image_name="img"))

    with pytest.raises(asyncio.CancelledError):
        await agent.deploy(sandbox_type="fake", env_vars={"LITELLM_API_KEY": "k", "LITELLM_BASE_URL": "http://llm"})

    assert sandbox.terminated and saved == []


async def _eventually(holds, seconds: float = 5.0) -> None:
    """Wait until ``holds()``: the late teardowns run on the loop, and remove the folder in a worker thread."""
    deadline = asyncio.get_running_loop().time() + seconds
    while not holds():
        assert asyncio.get_running_loop().time() < deadline, "the late teardown didn't finish"
        await asyncio.sleep(0.01)


class _Local(_Sandbox):
    ON_THIS_MACHINE = True

    def __init__(self, error: Exception | None = None) -> None:
        self.error = error

    async def terminate(self):
        if self.error is not None:
            raise self.error
        self.terminated = True


@pytest.mark.asyncio
@pytest.mark.parametrize("sandbox, owned, removed", [
    (_Local(), True, ["sb-agent"]),
    (_Local(RuntimeError("docker is gone")), True, []),
    (_Sandbox(), True, []),
    (_Local(), False, []),
])
async def test_close_removes_the_work_folder_of_a_sandbox_it_terminated_on_this_machine(
        monkeypatch, sandbox, owned, removed):
    gone: list[str] = []
    monkeypatch.setattr(a2a_agent, "remove_local_work_dir", gone.append)
    agent = A2AAgent(id="solver", version=1,
                     docker_image_artifact=DockerImageArtifact(id="img", description="d", image_name="img"))
    agent._sandbox, agent._owns_sandbox = sandbox, owned
    await agent.close()
    await agent.close()
    assert gone == removed and agent._sandbox is None


@pytest.mark.asyncio
async def test_a_close_cancelled_while_its_sandbox_terminates_finishes_tearing_down_first(monkeypatch):
    gone: list[str] = []
    monkeypatch.setattr(a2a_agent, "remove_local_work_dir", gone.append)
    terminating, release = asyncio.Event(), asyncio.Event()

    class _Slow(_Local):
        async def terminate(self):
            terminating.set()
            await release.wait()
            self.terminated = True

    sandbox = _Slow()
    agent = A2AAgent(id="solver", version=1,
                     docker_image_artifact=DockerImageArtifact(id="img", description="d", image_name="img"))
    agent._sandbox, agent._owns_sandbox = sandbox, True
    closing = asyncio.ensure_future(agent.close())
    await terminating.wait()
    for _ in range(2):
        closing.cancel()
        await asyncio.sleep(0.01)
    assert not closing.done() and gone == []
    release.set()
    with pytest.raises(asyncio.CancelledError):
        await closing
    assert sandbox.terminated and gone == ["sb-agent"] and agent._sandbox is None


@pytest.mark.asyncio
async def test_a_deploy_cancelled_while_its_sandbox_is_created_closes_the_sandbox_once_it_exists(
        monkeypatch, local_stores):
    gone: list[str] = []
    monkeypatch.setattr(a2a_agent, "remove_local_work_dir", gone.append)
    creating, made = asyncio.Event(), asyncio.Event()
    sandbox = _Local()

    class _Provider(SandboxProvider):
        async def create_sandbox(self, **_):
            creating.set()
            await made.wait()
            return sandbox

    monkeypatch.setattr(sandbox_provider, "build_sandbox_provider", lambda name: _Provider())
    agent = A2AAgent(id="solver", version=1,
                     docker_image_artifact=DockerImageArtifact(id="img", description="d", image_name="img"))
    deploying = asyncio.ensure_future(agent.deploy(
        sandbox_type="fake", env_vars={"LITELLM_API_KEY": "k", "LITELLM_BASE_URL": "http://llm"}))
    await creating.wait()
    for _ in range(2):
        deploying.cancel()
        await asyncio.sleep(0.01)
    assert not deploying.done() and not getattr(sandbox, "terminated", False)
    made.set()
    with pytest.raises(asyncio.CancelledError):
        await deploying
    assert sandbox.terminated and gone == ["sb-agent"]


@pytest.mark.asyncio
async def test_a_cancelled_close_whose_teardown_hangs_gives_up_after_a_while_and_the_teardown_goes_on(
        monkeypatch, caplog):
    monkeypatch.setattr(a2a_agent, "CANCELLED_WAIT_SECONDS", 0.05)
    gone: list[str] = []
    monkeypatch.setattr(a2a_agent, "remove_local_work_dir", gone.append)
    terminating, release = asyncio.Event(), asyncio.Event()

    class _Hung(_Local):
        async def terminate(self):
            terminating.set()
            await release.wait()
            self.terminated = True

    sandbox = _Hung()
    agent = A2AAgent(id="solver", version=1,
                     docker_image_artifact=DockerImageArtifact(id="img", description="d", image_name="img"))
    agent._sandbox, agent._owns_sandbox = sandbox, True
    closing = asyncio.ensure_future(agent.close())
    await terminating.wait()
    closing.cancel()
    with pytest.raises(asyncio.CancelledError):
        await asyncio.wait_for(closing, 5)
    assert "Sandbox sb-agent (fake) was still being torn down 0.05s after its close was cancelled" in caplog.text
    assert gone == []
    release.set()
    await _eventually(lambda: gone == ["sb-agent"] and not a2a_agent._LATE)
    assert sandbox.terminated


@pytest.mark.asyncio
async def test_a_cancelled_deploy_whose_creation_hangs_gives_up_after_a_while_and_ends_what_it_makes(
        monkeypatch, local_stores, caplog):
    monkeypatch.setattr(a2a_agent, "CANCELLED_WAIT_SECONDS", 0.05)
    gone: list[str] = []
    monkeypatch.setattr(a2a_agent, "remove_local_work_dir", gone.append)
    creating, made = asyncio.Event(), asyncio.Event()
    sandbox = _Local()

    class _Provider(SandboxProvider):
        async def create_sandbox(self, **_):
            creating.set()
            await made.wait()
            return sandbox

    monkeypatch.setattr(sandbox_provider, "build_sandbox_provider", lambda name: _Provider())
    agent = A2AAgent(id="solver", version=1,
                     docker_image_artifact=DockerImageArtifact(id="img", description="d", image_name="img"))
    deploying = asyncio.ensure_future(agent.deploy(
        sandbox_type="fake", env_vars={"LITELLM_API_KEY": "k", "LITELLM_BASE_URL": "http://llm"}))
    await creating.wait()
    deploying.cancel()
    with pytest.raises(asyncio.CancelledError):
        await asyncio.wait_for(deploying, 5)
    assert "Agent 'solver''s sandbox was still being created 0.05s after the deploy was cancelled" in caplog.text
    assert not getattr(sandbox, "terminated", False)
    made.set()
    await _eventually(lambda: gone == ["sb-agent"] and not a2a_agent._LATE)
    assert sandbox.terminated
