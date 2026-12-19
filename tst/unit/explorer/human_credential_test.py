"""The credential a deployment gives the framework for its human A2A endpoint, ``[conversations.default_human_a2a_headers]``,
against the explorer's endpoint behind an identity resolver that requires a bearer token. Every request the framework
itself makes to that endpoint carries it: ``deploy_human_agent``'s card fetch, and a ``prompt_agent`` human turn's
``message/send``, ``tasks/get`` and ``tasks/cancel``. It goes to no other host or path, is read from the secret store as
each request is made, and is kept in no record. An agent's peer tool runs in the agent's own sandbox, so the framework
never hands it the credential."""

import asyncio
import json
import logging
import os
import uuid
from pathlib import Path
from typing import ClassVar, Optional

import httpx
import pytest

pytest.importorskip("fastapi")

from agentenv_protocol.a2a_agent import peer_agents
from agentenv_protocol.a2a_agent.extensions import PeerAgent
from fastapi.testclient import TestClient

from agent_env.a2a_agent import conversation_store
from agent_env.a2a_agent.object_transfer import send_and_wait
from agent_env.artifact.store import reset_artifact_store
from agent_env.config import configure, get_config, reset_config
from agent_env.config.runtime import Config
from agent_env.explorer.ask_store import get_ask_store
from agent_env.explorer.identity import Identity, IdentityKind, IdentityResolver
from agent_env.runner import store as run_store
from agent_env.runner.local_runner import LocalRunner
from agent_env.runner.runner import RunStatus
from agent_env.store.secret_store import SecretStore
from agent_env.task import Task
from agent_env.task import record_writer
from agent_env.task import store as task_store
from agent_env.task_step.context import DeployedAgent, TaskStepContext
from agent_env.task_step.task_step import TaskStep
from agent_env.task_step.task_steps.deploy_human_agent import DeployHumanAgentTaskStep
from agent_env.task_step.task_steps.peer_agents import PeerAgentsTaskStep
from agent_env.task_step.task_steps.prompt_agent import PromptAgentTaskStep

RESOLVER = "tst.unit.explorer.human_credential_test:BearerIdentity"
HUMAN_PATH = "/api/v1/human"
BASE = f"http://localhost{HUMAN_PATH}"
SOLVER = "http://solver.test"
SECRET_NAME = "human_a2a_authorization"
HEADERS_TOML = f'[conversations.default_human_a2a_headers]\nAuthorization = "secret:{SECRET_NAME}"\n'

# The bearer tokens the endpoint accepts, each with the caller it names.
TOKENS: dict[str, Identity] = {}


class BearerIdentity(IdentityResolver):
    """A caller is whoever ``Authorization: Bearer <token>`` names in ``TOKENS``, as a deployment's token check would:
    no token it knows, no identity."""

    async def resolve(self, request) -> Optional[Identity]:
        scheme, _, token = (request.headers.get("authorization") or "").partition(" ")
        return TOKENS.get(token) if scheme == "Bearer" else None


class Secrets(SecretStore):
    """The deployment's secret store, whose values a test changes between turns."""

    def __init__(self, **values):
        self.values = dict(values)

    def get(self, name):
        return self.values.get(name)


def _token(name: str) -> str:
    return f"{name}-{uuid.uuid4().hex}"


class Router(httpx.AsyncBaseTransport):
    """Where every request the framework makes goes, each one kept: the human endpoint and the asks to the explorer in
    process, the solver's host to a fake solver, and anything else to a fake A2A peer that is not the endpoint."""

    def __init__(self, app):
        self.explorer = httpx.ASGITransport(app=app)
        self.solver = _a2a_peer(lambda text: f"solver: {text}")
        self.elsewhere = _a2a_peer(lambda text: "from elsewhere")
        self.sent: list[httpx.Request] = []

    async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
        self.sent.append(request)
        if request.url.host == "solver.test":
            return self.solver(request)
        if _at_endpoint(request.url):
            return await self.explorer.handle_async_request(request)
        return self.elsewhere(request)

    def to_endpoint(self) -> list[httpx.Request]:
        return [r for r in self.sent if _at_endpoint(r.url)]

    def not_to_endpoint(self) -> list[httpx.Request]:
        return [r for r in self.sent if not _at_endpoint(r.url)]


def _at_endpoint(url: httpx.URL) -> bool:
    """Whether ``url`` is the explorer's human endpoint or below it."""
    return (url.scheme, url.host, url.port) == ("http", "localhost", None) and (
        url.path == HUMAN_PATH or url.path.startswith(f"{HUMAN_PATH}/"))


def _a2a_peer(answer):
    """A fake A2A peer: ``message/send`` makes a task, ``tasks/get`` finds it completed with ``answer(text)``."""
    tasks: dict[str, dict] = {}

    def handle(request: httpx.Request) -> httpx.Response:
        call = json.loads(request.content)
        params = call.get("params") or {}
        if call["method"] == "message/send":
            message = params["message"]
            task_id = uuid.uuid4().hex
            text = next((p.get("text") for p in message["parts"] if p.get("kind") == "text"), "")
            tasks[task_id] = {"kind": "task", "id": task_id, "contextId": message.get("contextId") or "c",
                              "status": {"state": "completed", "message": {
                                  "role": "agent", "parts": [{"kind": "text", "text": answer(text)}]}}}
            result = {**tasks[task_id], "status": {"state": "working"}}
        elif call["method"] in ("tasks/get", "tasks/cancel"):
            result = tasks[params["id"]]
        else:
            return httpx.Response(404)
        return httpx.Response(200, json={"jsonrpc": "2.0", "id": call.get("id"), "result": result})

    return handle


class RegisterSolver(TaskStep):
    """Registers the fake solver as a deployed agent, as ``deploy_agent`` registers a real one."""

    type: ClassVar[str] = "human_credential_test_solver"
    entity_refs = ()

    async def execute(self, context):
        context.deployed_agents.append(DeployedAgent(agent_name="solver", api_url=SOLVER, a2a_url=SOLVER, a2a_card={}))
        return context


@pytest.fixture
def stack(tmp_path, monkeypatch):
    """Starts the explorer over local stores, its callers named by ``BearerIdentity`` and its human URL its own, with
    the credential configured or not; every ``httpx.AsyncClient`` the framework makes goes through a ``Router``, with
    no headers of its own."""
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("AGENT_ENV_OBJECT_STORE", "local")
    monkeypatch.setenv("AGENT_ENV_DOCUMENT_STORE", "local")
    monkeypatch.delenv("AGENT_ENV_HUMAN_A2A_URL", raising=False)
    monkeypatch.setattr(peer_agents, "_POLL_INTERVAL_SECONDS", 0.01)
    steps = {**Config().task_step_registry(), RegisterSolver.type: RegisterSolver}
    monkeypatch.setattr(Config, "task_step_registry", lambda self: steps)
    real = httpx.AsyncClient
    clients = []

    def start(*, credential: bool) -> "Stack":
        worker, person = _token("worker"), _token("person")
        TOKENS.clear()
        TOKENS.update({worker: Identity(id="worker", tenant="acme", kind=IdentityKind.SERVICE),
                       person: Identity(id="ann", tenant="acme")})
        config = tmp_path / "config.toml"
        config.write_text(f'[explorer.identity]\nimpl = "{RESOLVER}"\n'
                          f'[conversations]\ndefault_human_a2a_url = "{BASE}"\n' + (HEADERS_TOML if credential else ""))
        monkeypatch.setenv("AGENT_ENV_CONFIG", str(config))
        reset_config()
        configure()
        secrets = Secrets(**{SECRET_NAME: f"Bearer {worker}"})
        get_config().set_secret_store(secrets)
        reset_artifact_store()
        run_store.ensure_indexes()

        from agent_env.explorer.app import create_app

        client = TestClient(create_app(), base_url="http://localhost")
        client.__enter__()
        clients.append(client)
        router = Router(client.app)

        class ThroughTheRouter(real):
            def __init__(self, *args, **kwargs):
                kwargs.pop("transport", None)
                super().__init__(*args, transport=router, **kwargs)

        monkeypatch.setattr(httpx, "AsyncClient", ThroughTheRouter)
        person_client = lambda: real(transport=httpx.ASGITransport(app=client.app), base_url="http://localhost",
                                     headers={"authorization": f"Bearer {person}"})
        return Stack(router=router, secrets=secrets, worker=worker, person=person_client)

    yield start
    for client in clients:
        client.__exit__(None, None, None)
    TOKENS.clear()
    reset_config()
    reset_artifact_store()


class Stack:
    def __init__(self, *, router: Router, secrets: Secrets, worker: str, person):
        self.router, self.secrets, self.worker, self.person = router, secrets, worker, person


async def _answer(person: httpx.AsyncClient, text: str, instance_id=None, *, before=None) -> str:
    """Wait for an ask of ``instance_id`` to arrive, run ``before`` once it has, answer it, and return what it asked."""
    while True:
        asks = (await person.get("/api/v1/asks")).json()["items"]
        asked = [a for a in asks if a["instance_id"] == instance_id]
        if asked:
            if before is not None:
                before()
            assert (await person.post(f"/api/v1/asks/{asked[0]['ask_id']}/reply", json={"text": text})).status_code \
                == 200
            return asked[0]["text"]
        await asyncio.sleep(0.01)


def _authorization(requests: list[httpx.Request]) -> list[Optional[str]]:
    return [r.headers.get("authorization") for r in requests]


def _rpc_methods(requests: list[httpx.Request]) -> list[str]:
    return [json.loads(r.content)["method"] for r in requests if r.url.path.endswith("/a2a")]


def _task() -> Task:
    return Task(id="draft", version=1, steps=[
        RegisterSolver("solver", None),
        DeployHumanAgentTaskStep(id="operator", version=None, agent_name="operator"),
        PromptAgentTaskStep(id="solve", version=None, prompt="Draft the release note.", agent_name="solver",
                            max_conversation_turns=2, poll_interval_seconds=0, user_agent_timeout_seconds=30),
    ])


async def _run(monkeypatch, stack: Stack, *, answer: Optional[str]):
    """The task run through the local runner, as ``agent-env run`` runs it, a person answering its ask with
    ``answer``: the run's record once it ends."""
    monkeypatch.setattr(Task, "get", classmethod(lambda cls, task_id, version=None: _task()))
    runner = LocalRunner(workers=1)
    await runner.start()
    try:
        handle = await runner.submit("draft", 1)

        async def ended():
            while not (record := await runner.status(handle.run_id)) or not record.status.is_terminal:
                await asyncio.sleep(0.02)
            return record

        if answer is None:
            return await asyncio.wait_for(ended(), timeout=60)
        async with stack.person() as person:
            record, _ = await asyncio.wait_for(asyncio.gather(ended(), _answer(person, answer)), timeout=60)
        return record
    finally:
        await runner.stop()
        record_writer.flush_run_records(10)


# --- a prompt_agent human turn, and deploy_human_agent's card -----------------------------------------------------


@pytest.mark.asyncio
async def test_a_run_with_a_human_turn_completes_carrying_the_credential_and_keeps_it_in_no_record(
        stack, monkeypatch, caplog):
    caplog.set_level(logging.DEBUG)
    stack = stack(credential=True)

    record = await _run(monkeypatch, stack, answer="Ship it on Friday.")

    assert record.status is RunStatus.COMPLETED, record.error
    instance = task_store.find_task_instance(record.instance_id)
    [operator] = [a for a in instance.context["deployed_agents"] if a["agent_name"] == "operator"]
    assert operator["a2a_card"]["name"] == "human"  # the explorer's card, which it serves only to a caller it names
    conversation = conversation_store.get_conversation(instance.context["metadata"]["a2a_conversations"]["solve"])
    assert [m["parts"][0]["text"] for m in conversation["messages"]] == [
        "Draft the release note.", "solver: Draft the release note.", "Ship it on Friday.",
        "solver: Ship it on Friday."]
    to_endpoint = stack.router.to_endpoint()
    assert [r.url.path for r in to_endpoint if r.method == "GET"] == [
        f"{HUMAN_PATH}/instance/{record.instance_id}/.well-known/agent.json"]
    assert {"message/send", "tasks/get"} <= set(_rpc_methods(to_endpoint))
    assert set(_authorization(to_endpoint)) == {f"Bearer {stack.worker}"}
    assert set(_authorization(stack.router.not_to_endpoint())) == {None}  # the solver never gets it

    token = stack.worker
    stored = [
        get_config().get_document_store().find_one(task_store.TASK_INSTANCES_COLLECTION,
                                                   task_store.Filter.of(instance_id=record.instance_id)),
        instance.context,
        get_config().get_document_store().find_one(run_store.RUNS_COLLECTION,
                                                   task_store.Filter.of(run_id=record.run_id)),
        conversation,
    ]
    for document in stored:
        assert token not in json.dumps(document, default=str)
    assert token not in caplog.text
    roots = (Path(os.environ["XDG_STATE_HOME"]), Path.cwd())
    for root in roots:
        for path in root.rglob("*"):
            if path.is_file():
                assert token.encode() not in path.read_bytes(), path


@pytest.mark.asyncio
async def test_without_the_credential_the_same_run_is_refused_by_the_endpoint(stack, monkeypatch):
    stack = stack(credential=False)

    record = await _run(monkeypatch, stack, answer=None)

    assert record.status is RunStatus.FAILED
    assert "401" in record.error
    instance = task_store.find_task_instance(record.instance_id)
    [operator] = [a for a in instance.context["deployed_agents"] if a["agent_name"] == "operator"]
    assert operator["a2a_card"]["name"] == "operator"  # the card fetch was refused, so its card is synthesized
    assert set(_authorization(stack.router.sent)) == {None}
    assert get_ask_store().waiting(None) == []


@pytest.mark.asyncio
async def test_a_human_turn_that_runs_out_of_time_cancels_its_ask_with_the_credential(stack):
    stack = stack(credential=True)
    asked = []

    with pytest.raises(TimeoutError):
        await send_and_wait(BASE, [{"kind": "text", "text": "Anyone?"}], agent=None, message_id=uuid.uuid4().hex,
                            context_id="conversation-1", timeout_seconds=1, poll_interval_seconds=0,
                            on_sent=asked.append)

    assert get_ask_store().get(asked[0])["state"] == "canceled"
    methods = _rpc_methods(stack.router.to_endpoint())
    assert (methods[0], methods[-1], set(methods[1:-1])) == ("message/send", "tasks/cancel", {"tasks/get"})
    assert set(_authorization(stack.router.to_endpoint())) == {f"Bearer {stack.worker}"}


# --- the credential goes to the configured endpoint alone ---------------------------------------------------------


def _context() -> TaskStepContext:
    context = TaskStepContext(instance_id=f"@local/demo/draft-{uuid.uuid4().hex[:8]}")
    context.deployed_agents.append(DeployedAgent(agent_name="solver", api_url=SOLVER, a2a_url=SOLVER, a2a_card={}))
    return context


@pytest.mark.asyncio
@pytest.mark.parametrize("user_a2a_url", [
    "http://elsewhere.test/api/v1/human", "http://localhost/api/v1/humans", "https://localhost/api/v1/human",
    "http://localhost:8080/api/v1/human",
], ids=["other-host", "other-path", "other-scheme", "other-port"])
async def test_a_user_a2a_url_that_is_not_the_endpoint_gets_no_credential(stack, user_a2a_url):
    stack = stack(credential=True)

    context = await PromptAgentTaskStep(
        id="solve", version=None, prompt="Draft it.", agent_name="solver", max_conversation_turns=2,
        user_a2a_url=user_a2a_url, poll_interval_seconds=0, user_agent_timeout_seconds=30).execute(_context())

    conversation = conversation_store.get_conversation(context.metadata["a2a_conversations"]["solve"])
    assert "from elsewhere" in [m["parts"][0]["text"] for m in conversation["messages"]]
    assert stack.router.to_endpoint() == []
    assert {str(r.url).startswith(user_a2a_url) for r in stack.router.not_to_endpoint() if r.url.host != "solver.test"} \
        == {True}
    assert set(_authorization(stack.router.sent)) == {None}


# --- a secret the store rotates between turns ---------------------------------------------------------------------


@pytest.mark.asyncio
async def test_a_secret_changed_between_two_human_turns_is_what_the_second_turn_sends(stack):
    stack = stack(credential=True)
    rotated = _token("worker")
    TOKENS[rotated] = TOKENS[stack.worker]

    def rotate():
        stack.secrets.values[SECRET_NAME] = f"Bearer {rotated}"

    async def person_answers():
        async with stack.person() as person:
            await _answer(person, "First answer.", before=rotate)
            await _answer(person, "Second answer.")

    context, _ = await asyncio.wait_for(asyncio.gather(PromptAgentTaskStep(
        id="solve", version=None, prompt="Draft it.", agent_name="solver", max_conversation_turns=3,
        poll_interval_seconds=0, user_agent_timeout_seconds=30).execute(_context()), person_answers()), timeout=60)

    conversation = conversation_store.get_conversation(context.metadata["a2a_conversations"]["solve"])
    assert [m["parts"][0]["text"] for m in conversation["messages"]][-2:] == ["Second answer.",
                                                                              "solver: Second answer."]
    sends = [r for r in stack.router.to_endpoint() if _rpc_methods([r]) == ["message/send"]]
    assert _authorization(sends) == [f"Bearer {stack.worker}", f"Bearer {rotated}"]


# --- deploy_human_agent's card, and an agent's peer tool ----------------------------------------------------------


@pytest.mark.asyncio
async def test_the_card_is_fetched_with_the_credential_but_an_agents_peer_tool_is_never_given_it(stack):
    """``deploy_human_agent`` runs in the framework's process, so its card fetch carries the credential. The peer tool
    an agent calls to message the human runs in that agent's own sandbox, so what the framework pushes it (the peer's
    name, URL and card) carries none, and the endpoint refuses the agent's message."""
    stack = stack(credential=True)
    instance_id = f"@local/demo/draft-{uuid.uuid4().hex[:8]}"

    context = await DeployHumanAgentTaskStep(id="human", version=None).execute(TaskStepContext(instance_id=instance_id))

    [human] = context.deployed_agents
    assert human.a2a_card["name"] == "human"
    [card] = stack.router.to_endpoint()
    assert (card.url.path, card.headers.get("authorization")) == (
        f"{HUMAN_PATH}/instance/{instance_id}/.well-known/agent.json", f"Bearer {stack.worker}")
    solver = DeployedAgent(agent_name="solver", api_url=SOLVER, a2a_url=SOLVER, a2a_card={})
    entry = PeerAgentsTaskStep._record(human, solver)
    assert stack.worker not in json.dumps(entry)

    peers = peer_agents.PeerAgents()
    peers.set([PeerAgent(**entry)])
    with pytest.raises(httpx.HTTPStatusError) as refused:
        await peers._peer_send_message(peer_agents._MessageAndWait(name=human.agent_name, prompt="Which region?",
                                                                    timeout_seconds=5))
    assert refused.value.response.status_code == 401
    assert stack.router.sent[-1].headers.get("authorization") is None
