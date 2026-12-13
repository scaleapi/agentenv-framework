"""``A2AAgent.deploy`` closes the sandbox it created when the deploy fails or is cancelled, so an agent that never
made it into a run's context doesn't outlive it, and the run notes no deployment. One that succeeds is recorded with a
control token of its own, and noted as a deployment on its sandbox."""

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
