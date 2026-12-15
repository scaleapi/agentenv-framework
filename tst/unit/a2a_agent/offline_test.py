"""agent-env's offline reach to an agent's atif/1 adapter (``agent_env.a2a_agent.offline``), against an SDK agent served
in process: a context it served live converts back to the document it served, with its media, and a document back to
native; the agent's refusals come back typed; an agent whose card offers no adapter, or no ``convert``, is refused
naming the agent; and ``offline_adapter`` deploys the agent with no credentials and tears it down however the block
ends."""
from __future__ import annotations

import asyncio
import base64
import hashlib
import json
import struct
import zlib
from types import SimpleNamespace
from typing import Any

import httpx
import pytest
from agentenv_protocol.a2a_agent import (
    TRAJECTORY_V1,
    AgentEnvAgent,
    AgentIdentity,
    TaskRequest,
    TaskResult,
    a2a_agent,
    enable,
)
from agentenv_protocol.atif import (
    FORMAT as ATIF,
    Adapter,
    Native,
    atif_adapter,
    errors_in,
    native,
    strip_profile,
    validate,
)

from agent_env.a2a_agent import a2a_agent as a2a_agent_module
from agent_env.a2a_agent.a2a_agent import DEFAULT_A2A_PORT, A2AAgent, DeployedA2AAgent
from agent_env.a2a_agent.offline import AdapterUnavailable, ConversionFailed, OfflineAdapter, offline_adapter
from agent_env.artifact.artifacts.docker_image import DockerImageArtifact
from agent_env.providers.sandbox_providers import sandbox_provider
from agent_env.providers.sandbox_providers.deployed import recording
from agent_env.providers.sandbox_providers.sandbox_provider import SANDBOX_MODE_CONTAINER, SandboxProvider
from tst.unit.task_step.prompt_agent_rig import AGENT_URL, card_of, route_clients

NATIVE = "offline-events/1"


def _png() -> bytes:
    def chunk(kind: bytes, body: bytes) -> bytes:
        return struct.pack(">I", len(body)) + kind + body + struct.pack(">I", zlib.crc32(kind + body))

    return (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", 2, 2, 8, 2, 0, 0, 0))
            + chunk(b"IDAT", zlib.compress(b"\x00" + b"\x00" * 6 + b"\x00" + b"\x00" * 6)) + chunk(b"IEND", b""))


SHOT = _png()


@atif_adapter(native_format=NATIVE, version="2.1.0", input_includes_cache=False)
class _Events(Adapter):
    """A spoken step, a screenshot, and a record no adapter can take."""

    @native(type="say")
    def say(self, record: dict, turn: Any) -> None:
        turn.step(key=record["step"], llm_call_count=1)
        turn.message(step=record["step"], text=record["text"])

    @native(type="shot")
    def shot(self, record: dict, turn: Any) -> None:
        turn.step(key=record["step"], llm_call_count=1)
        turn.message(step=record["step"], content=[turn.media(base64.b64decode(record["data"]), "image/png")])

    @native(type="broken")
    def broken(self, record: dict, turn: Any) -> None:
        raise ValueError("this record can't be converted")

    @classmethod
    def from_atif(cls, document: dict) -> Native:
        return Native(log=[{"type": "say", "text": step["message"]} for step in document["steps"]
                           if step["source"] == "agent" and isinstance(step.get("message"), str)])


def _app(*, atif: bool = True):
    @a2a_agent(identity=AgentIdentity(name="offline", description="test", version="1"),
               extensions=(enable(TRAJECTORY_V1, live=True, native=NATIVE, **({"atif": _Events} if atif else {})),))
    class Agent(AgentEnvAgent):
        async def run(self, request: TaskRequest) -> TaskResult:
            tag = request.parts[0].text
            request.trajectory.append({"type": "say", "step": f"{tag}-a", "text": f"{tag}: looking"})
            request.trajectory.append({"type": "shot", "step": f"{tag}-b", "data": base64.b64encode(SHOT).decode()})
            request.trajectory.append({"type": "say", "step": f"{tag}-c", "text": f"{tag}: done"})
            return TaskResult.text(f"{tag}: done")

    return Agent().create_app()


def _deployed(card: dict, version: int = 3) -> DeployedA2AAgent:
    return DeployedA2AAgent(agent_id="@local/offline", agent_version=version, a2a_url=AGENT_URL, sandbox_id="sb",
                            agent_card=card)


async def _turn(client: httpx.AsyncClient, tag: str, context_id: str) -> str:
    message = {"kind": "message", "messageId": f"m-{tag}", "role": "user", "contextId": context_id,
               "parts": [{"kind": "text", "text": tag}]}
    sent = await client.post("/a2a", json={"jsonrpc": "2.0", "id": tag, "method": "message/send",
                                          "params": {"message": message, "configuration": {"blocking": False}}})
    task_id = sent.json()["result"]["id"]
    for _ in range(500):
        got = await client.post("/a2a", json={"jsonrpc": "2.0", "id": "g", "method": "tasks/get",
                                             "params": {"id": task_id}})
        if got.json()["result"]["status"]["state"] == "completed":
            return task_id
        await asyncio.sleep(0.01)
    raise AssertionError(f"turn {tag} didn't end")


async def _served(client: httpx.AsyncClient, tags: list[str]) -> tuple[list[dict], dict]:
    """A context's tasks as their final reads serve them, and the document the last one served."""
    assert (await client.post("/ext/trajectory/prescribe", json={"formats": [ATIF]})).status_code == 200
    tasks, read = [], {}
    for tag in tags:
        task_id = await _turn(client, tag, "ctx-1")
        read = (await client.post("/ext/trajectory", json={"task_id": task_id, "format": ATIF})).json()
        native_read = (await client.post("/ext/trajectory", json={"task_id": task_id})).json()
        tasks.append({"turn": read["turn_context"], "native": native_read["trajectory"], "aux": read["aux"]})
    return tasks, read["trajectory"]


@pytest.fixture
def served_app(monkeypatch):
    app = _app()
    route_clients(monkeypatch, httpx.ASGITransport(app=app))
    return app


@pytest.mark.asyncio
async def test_a_context_converts_offline_to_the_document_it_served_with_its_media(served_app) -> None:
    async with httpx.AsyncClient(base_url=AGENT_URL) as client:
        tasks, live = await _served(client, ["t1", "t2"])
    reach = OfflineAdapter(_deployed(card_of(served_app)))
    conversion = await reach.to_atif(tasks, trajectory_id=live["trajectory_id"])
    path = f"media/{hashlib.sha256(SHOT).hexdigest()}.png"
    assert conversion.document == live and errors_in(validate(live)) == []
    assert conversion.media == {path: SHOT}
    assert conversion.adapter_version == "2.1.0"
    back = await reach.from_atif(strip_profile(live))
    texts = ("t1: looking", "t1: done", "t2: looking", "t2: done")
    assert back.log == [{"type": "say", "text": text} for text in texts]
    assert back.session is None and back.adapter_version == "2.1.0"


@pytest.mark.asyncio
async def test_the_agents_refusals_come_back_typed_with_its_code_and_message(served_app) -> None:
    async with httpx.AsyncClient(base_url=AGENT_URL) as client:
        tasks, _ = await _served(client, ["t1"])
    reach = OfflineAdapter(_deployed(card_of(served_app)))
    tasks[0]["native"].append({"type": "broken"})
    with pytest.raises(ConversionFailed) as failed:
        await reach.to_atif(tasks)
    assert (failed.value.status, failed.value.code) == (422, "conversion_failed")
    assert failed.value.message == "_Events couldn't convert the tasks: ValueError: this record can't be converted"
    assert "@local/offline" in str(failed.value)
    with pytest.raises(ConversionFailed) as refused:
        await reach.to_atif([])
    assert refused.value.status == 400


def _without_convert(card: dict) -> dict:
    card = json.loads(json.dumps(card))
    for extension in card["capabilities"]["extensions"]:
        if extension["uri"] == TRAJECTORY_V1.uri:
            extension["params"]["methods"].pop("convert")
    return card


@pytest.mark.parametrize("card, reason", [
    (lambda: card_of(_app(atif=False)), "offers no atif/1, so it has no adapter"),
    (lambda: {"name": "no extensions", "capabilities": {"extensions": []}}, "offers no atif/1, so it has no adapter"),
    (lambda: _without_convert(card_of(_app())), "offers no trajectory/v1 convert: its image's "
                                                "agentenv-framework-protocol predates it"),
])
def test_an_agent_with_no_adapter_or_no_convert_is_refused_naming_it(card, reason: str) -> None:
    with pytest.raises(AdapterUnavailable) as refused:
        OfflineAdapter(_deployed(card(), version=7))
    assert refused.value.reason.endswith(reason)
    assert str(refused.value).startswith("agent '@local/offline' v7 can't convert through an atif/1 adapter")


class _Agent:
    """Stands in for an A2AAgent: records how it was deployed and whether it was closed."""

    def __init__(self, card: dict, *, deploy_error: Exception | None = None) -> None:
        self.card, self.deploy_error, self.deploys, self.closes = card, deploy_error, [], []

    async def deploy(self, **kwargs: Any) -> DeployedA2AAgent:
        self.deploys.append(kwargs)
        if self.deploy_error is not None:
            raise self.deploy_error
        return _deployed(self.card)

    async def close(self) -> None:
        self.closes.append(1)


@pytest.mark.asyncio
async def test_offline_adapter_deploys_with_no_credentials_and_tears_down_however_the_block_ends(served_app) -> None:
    agent = _Agent(card_of(served_app))
    async with offline_adapter(agent, sandbox_type="local") as reach:
        assert isinstance(reach, OfflineAdapter)
    with pytest.raises(RuntimeError, match="inside"):
        async with offline_adapter(agent):
            raise RuntimeError("inside")
    assert agent.deploys == [{"sandbox_type": "local", "credentials": False},
                             {"sandbox_type": None, "credentials": False}]
    assert len(agent.closes) == 2
    no_adapter = _Agent(card_of(_app(atif=False)))
    with pytest.raises(AdapterUnavailable):
        async with offline_adapter(no_adapter):
            pass
    failing = _Agent({}, deploy_error=RuntimeError("no card"))
    with pytest.raises(RuntimeError, match="no card"):
        async with offline_adapter(failing):
            pass
    assert (len(no_adapter.closes), len(failing.closes)) == (1, 1)


class _Sandbox:
    sandbox_id, type, mode, network_policy, booted_image = "sb-agent", "fake", SANDBOX_MODE_CONTAINER, None, None
    tunnel_urls = {DEFAULT_A2A_PORT: "http://agent"}

    async def terminate(self) -> None:
        pass


@pytest.mark.asyncio
async def test_a_deploy_with_no_credentials_hands_the_agent_no_model_endpoint_key_headers_or_store_credentials(
        monkeypatch, local_stores) -> None:
    handed: list[dict[str, str]] = []

    class _Provider(SandboxProvider):
        async def create_sandbox(self, *, env, **_):
            handed.append(env)
            return _Sandbox()

    async def card(self, url):
        return {"name": "solver"}

    config = a2a_agent_module.get_config()
    store = SimpleNamespace(shared_credentials_env=lambda: {"AWS_ACCESS_KEY_ID": "shared"})
    monkeypatch.setattr(config, "get_object_store", lambda: store)
    monkeypatch.setattr(config, "get_litellm_base_url", lambda: "http://configured-llm")
    monkeypatch.setattr(config, "get_litellm_api_key", lambda: "configured-key")
    monkeypatch.setattr(sandbox_provider, "build_sandbox_provider", lambda name: _Provider())
    monkeypatch.setattr(A2AAgent, "_wait_for_agent_card", card)
    agent = A2AAgent(id="solver", version=1, default_env_vars={"LITELLM_BASE_URL": "http://agent-default", "KEEP": "1"},
                     docker_image_artifact=DockerImageArtifact(id="img", description="d", image_name="img"))
    with recording():
        await agent.deploy(sandbox_type="fake", env_vars={"LITELLM_API_KEY": "given"})
        await agent.deploy(sandbox_type="fake", credentials=False,
                           env_vars={"LITELLM_API_KEY": "given", "LITELLM_EXTRA_HEADERS": "{}", "OTHER": "2"})
    with_credentials, without = handed
    assert (with_credentials["LITELLM_API_KEY"], with_credentials["LITELLM_BASE_URL"],
            with_credentials["AWS_ACCESS_KEY_ID"]) == ("given", "http://agent-default", "shared")
    assert not {"LITELLM_API_KEY", "LITELLM_BASE_URL", "LITELLM_EXTRA_HEADERS", "AWS_ACCESS_KEY_ID"} & without.keys()
    assert (without["KEEP"], without["OTHER"]) == ("1", "2") and without["AGENTENV_CONTROL_TOKEN"]


@pytest.mark.asyncio
async def test_an_answer_with_fields_a_newer_protocol_adds_still_converts(monkeypatch) -> None:
    def answer(request: httpx.Request) -> httpx.Response:
        if "document" in json.loads(request.content):
            return httpx.Response(200, json={"log": [{"type": "say"}], "adapter_version": "2.1.0", "later": 1})
        return httpx.Response(200, json={"trajectory": {"steps": []}, "media": {}, "schema_version": "ATIF-v1.8",
                                         "profile_version": "1.2", "adapter_version": "2.1.0", "later": {"x": 1}})

    route_clients(monkeypatch, httpx.MockTransport(answer))
    reach = OfflineAdapter(_deployed(card_of(_app())))
    assert (await reach.to_atif([{"turn": {}}])).document == {"steps": []}
    assert (await reach.from_atif({"steps": []})).log == [{"type": "say"}]


@pytest.mark.asyncio
async def test_blocks_on_one_agent_each_deploy_and_close_their_own_sandbox(monkeypatch, local_stores) -> None:
    made: list[_Sandbox] = []

    class _Own(_Sandbox):
        ON_THIS_MACHINE = False

        def __init__(self, index: int) -> None:
            self.sandbox_id, self.terminated = f"sb-{index}", False

        async def terminate(self) -> None:
            self.terminated = True

    class _Provider(SandboxProvider):
        async def create_sandbox(self, **_):
            made.append(_Own(len(made)))
            return made[-1]

    async def card(self, url):
        return card_of(_app())

    monkeypatch.setattr(sandbox_provider, "build_sandbox_provider", lambda name: _Provider())
    monkeypatch.setattr(A2AAgent, "_wait_for_agent_card", card)
    agent = A2AAgent(id="solver", version=1,
                     docker_image_artifact=DockerImageArtifact(id="img", description="d", image_name="img"))
    with recording():
        async with offline_adapter(agent, sandbox_type="fake") as outer:
            async with offline_adapter(agent, sandbox_type="fake") as inner:
                assert (outer.deployed.sandbox_id, inner.deployed.sandbox_id) == ("sb-0", "sb-1")
            assert [sandbox.terminated for sandbox in made] == [False, True]
    assert [sandbox.terminated for sandbox in made] == [True, True]
