"""prompt_agent's user side as it runs today: each request a conversation makes, in order, and what it records."""

from __future__ import annotations

import asyncio
import json
import re

import httpx
import pytest

from agent_env.a2a_agent import conversation_store
from agent_env.env.env import DeployedGatewayEnv
from agent_env.env.gateway.constants import EXT_TRIGGERS_URI, GATEWAY_EXTENSIONS, WELL_KNOWN_PATH
from agent_env.task_step.context import DeployedAgent, TaskStepContext
from agent_env.task_step.task_steps import prompt_agent as prompt_agent_module
from agent_env.task_step.task_steps.prompt_agent import PromptAgentTaskStep
from agent_env.task_step.task_steps.user_sim_gate import UserSimGate, pattern_reasons
from agent_env.task_step.usage import ModelRole, StepUsage

AGENT = "http://agent.test"
USER = "http://user.test"
HUMAN = "http://human.test"
ENV = "http://env.test"
HANG = "hang"

_ID_RE = re.compile(r"[0-9a-f]{32}")

pytestmark = pytest.mark.usefixtures("local_stores")

_AGENT_CONFIG = {"uri": "urn:agentenv:agent-config/v1", "params": {
    "endpoint": "/ext/agent-config", "methods": {"set": {"request": {"supported": ["output_format", "model"]}}}}}
_USER_SIM_CARD = {"capabilities": {"extensions": [_AGENT_CONFIG]}}
_TRIGGERS_CARD = {"capabilities": {"extensions": [
    _AGENT_CONFIG,
    {"uri": "urn:agentenv:triggers/v1",
     "params": {"endpoint": "/ext/triggers", "methods": {"decide": {"endpoint": "/ext/triggers/decide"}}}},
]}}
_ENV_TRIGGERS = {"triggers": [{"id": "school-email", "status": "fired"}, {"id": "reminder", "status": "armed"}]}
_FIRING_LOG = {"firing_log": [{"turn": 1, "fired": ["nudge"]}]}


def text(value: str) -> list[dict]:
    return [{"kind": "text", "text": value}]


def sim(message: str, done: bool = False, **extra) -> list[dict]:
    return text(json.dumps({"message": message, "done": done, **extra}))


class Peers:
    """Scripted agent, user side and env; ``requests`` lists each request, ids named <ctx> (the conversation), <idN>."""

    def __init__(self, monkeypatch, replies: dict[str, list], *, decide: list[dict] | None = None, on_poll=None):
        self.replies = {origin: list(answers) for origin, answers in replies.items()}
        self.decide = list(decide or [])
        self.on_poll = on_poll
        self.tasks: dict[str, object] = {}
        self.raw: list[tuple] = []
        self._ids: dict[str, str] = {}
        real_client = httpx.AsyncClient
        transport = httpx.MockTransport(self._answer)
        monkeypatch.setattr(httpx, "AsyncClient", lambda *a, **kw: real_client(*a, transport=transport, **kw))

    def requests(self, ctx: TaskStepContext) -> list[tuple]:
        self._ids = {ctx.metadata["a2a_conversations"]["talk"]: "<ctx>"}
        return self._norm(self.raw)

    def _norm(self, value):
        if isinstance(value, dict):  # a notifications take_id is fresh per take, so it's named, not numbered
            return {k: "<take_id>" if k == "take_id" else self._norm(v) for k, v in value.items()}
        if isinstance(value, (list, tuple)):
            return type(value)(self._norm(v) for v in value)
        if isinstance(value, str) and _ID_RE.fullmatch(value):
            return self._ids.setdefault(value, f"<id{len(self._ids)}>")
        return value

    def _answer(self, request: httpx.Request) -> httpx.Response:
        origin = f"{request.url.scheme}://{request.url.host}"
        body = json.loads(request.content) if request.content else None
        self.raw.append((request.method, str(request.url), body, request.extensions["timeout"]["read"]))
        path = request.url.path
        if path == "/a2a":
            return self._a2a(origin, body)
        if path == "/ext/agent-config":
            return httpx.Response(200, json={"ok": True})
        if path == "/ext/trajectory/prescribe":
            return httpx.Response(200, json={"formats": body["formats"]})
        if path == "/ext/triggers/decide":
            return httpx.Response(200, json=self.decide.pop(0))
        if path == "/ext/triggers":
            return httpx.Response(200, json=_FIRING_LOG)
        if origin == ENV and path == "/triggers/state":
            return httpx.Response(200, json=_ENV_TRIGGERS)
        raise AssertionError(f"unexpected request {request.method} {request.url}")

    def _a2a(self, origin: str, body: dict) -> httpx.Response:
        if body["method"] == "message/send":
            task_id = f"task-{len(self.tasks) + 1}"
            self.tasks[task_id] = self.replies[origin].pop(0)
            result = {"id": task_id, "contextId": "ctx"}
        elif body["method"] == "tasks/get":
            reply = self.tasks[body["params"]["id"]]
            if self.on_poll is not None:
                self.on_poll(origin)
            if reply == HANG:
                result = {"id": body["params"]["id"], "status": {"state": "working"}}
            else:
                state, parts = reply if isinstance(reply, tuple) else ("completed", reply)
                result = {"id": body["params"]["id"], "status": {"state": state, "message": {"parts": parts}}}
        else:
            result = {}
        return httpx.Response(200, json={"jsonrpc": "2.0", "id": body["id"], "result": result})


def send(origin: str, parts: list[dict], message_id: str, context_id: str, timeout: int = 600) -> tuple:
    message = {"messageId": message_id, "role": "user", "parts": parts, "contextId": context_id}
    return ("POST", f"{origin}/a2a", {"jsonrpc": "2.0", "id": "1", "method": "message/send",
                                      "params": {"message": message, "configuration": {"blocking": False}}}, timeout)


def poll(origin: str, task_id: str) -> tuple:
    return ("POST", f"{origin}/a2a", {"jsonrpc": "2.0", "id": "poll", "method": "tasks/get",
                                      "params": {"id": task_id}}, 30)


def exchange(origin: str, parts: list[dict], message_id: str, context_id: str, task_id: str, timeout: int = 600):
    return [send(origin, parts, message_id, context_id, timeout), poll(origin, task_id)]


USER_SIM_OUTPUT_FORMAT = {"type": "json_schema", "schema": {"type": "object", "properties": {
    "message": {"type": "string", "description": "Your next reply"},
    "done": {"type": "boolean", "description": "Set true when you're satisfied and the conversation should end."},
}, "required": ["message", "done"]}}
USER_SIM_CONFIG = ("POST", f"{USER}/ext/agent-config", {"output_format": USER_SIM_OUTPUT_FORMAT}, 60)
ENV_STATE = ("GET", f"{ENV}/triggers/state", None, 15)
FIRING_LOG = ("GET", f"{USER}/ext/triggers", None, 15)


def decide(turn: int, solver_message: str, context_id: str) -> tuple:
    return ("POST", f"{USER}/ext/triggers/decide",
            {"turn": turn, "solver_message": solver_message, "context_id": context_id,
             "env_triggers": {"env": {"school-email": "fired", "reminder": "armed"}}}, 600)


def _context(*, user_card: dict | None = None, triggers: bool = False) -> TaskStepContext:
    ctx = TaskStepContext(instance_id="ti-1")
    ctx.deployed_agents.append(DeployedAgent(agent_name="solver", api_url=AGENT, a2a_url=AGENT, a2a_card={}))
    if user_card is not None:
        ctx.deployed_agents.append(DeployedAgent(agent_name="human_agent", api_url=USER, a2a_url=USER,
                                                 sandbox_id="sb-user", sandbox_type="local", a2a_card=user_card))
    if triggers:
        extensions = [e for e in GATEWAY_EXTENSIONS if e["uri"] == EXT_TRIGGERS_URI]
        ctx.deployed_envs.append(DeployedGatewayEnv(
            env_id="env", env_version=1, gateway_url=ENV, mcp_url="", sandbox_id="sb-env",
            environment_card_url=f"{ENV}{WELL_KNOWN_PATH}",
            environment_card={"capabilities": {"extensions": extensions}}))
        ctx.metadata["agent_trigger_registrations"] = [
            {"step_id": "reg", "agent_name": "human_agent", "added": ["nudge"]}]
    return ctx


def _step(turns: int = 4, **kw) -> PromptAgentTaskStep:
    return PromptAgentTaskStep(id="talk", version=None, prompt="plan my week", agent_name="solver",
                               poll_interval_seconds=0, max_conversation_turns=turns, **kw)


def _stored(ctx: TaskStepContext, peers: Peers) -> dict:
    """The stored conversation, its message timestamps dropped and its ids named as ``peers.requests`` names them."""
    peers.requests(ctx)
    doc = conversation_store.get_conversation(ctx.metadata["a2a_conversations"]["talk"])
    for message in doc["messages"]:
        assert message.pop("ts")
    return peers._norm({
        "status": doc["status"],
        "messages": doc["messages"],
        "a2a_tasks": [(t["a2a_task_id"], t["state"], t["input_message_idx"], t.get("response_message_idx"))
                      for t in doc["a2a_tasks"]],
    })


def _user_side_metadata(ctx: TaskStepContext) -> dict:
    keys = ("env_trigger_snapshots", "agent_trigger_firings", "usersim_turn_outputs", "agent_trigger_state")
    return {k: ctx.metadata[k] for k in keys if k in ctx.metadata}


# ---- the LLM user simulator ----------------------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_the_user_sims_reply_is_the_agents_next_prompt_and_its_done_ends_the_run_unrecorded(monkeypatch):
    peers = Peers(monkeypatch, {AGENT: [text("draft one"), text("draft two")],
                                USER: [sim("make it shorter"), sim("perfect, thanks", done=True)]})
    ctx = _context(user_card=_USER_SIM_CARD)

    result = await _step().execute(ctx)

    assert peers.requests(ctx) == [
        USER_SIM_CONFIG,
        *exchange(AGENT, text("plan my week"), "<id1>", "<ctx>", "task-1"),
        *exchange(USER, text("draft one"), "<id2>", "<ctx>", "task-2"),
        *exchange(AGENT, text("make it shorter"), "<id3>", "<ctx>", "task-3"),
        *exchange(USER, text("draft two"), "<id4>", "<ctx>", "task-4"),
    ]
    assert _stored(ctx, peers) == {
        "status": "closed",
        "messages": [{"role": "user", "parts": text("plan my week")}, {"role": "agent", "parts": text("draft one")},
                     {"role": "user", "parts": text("make it shorter")}, {"role": "agent", "parts": text("draft two")}],
        "a2a_tasks": [("<id1>", "completed", 0, 1), ("<id3>", "completed", 2, 3)],
    }
    assert result.prompt_responses[-1].response == "draft two"
    assert result.prompt_responses[-1].source_agent_per_turn_prompt_parts == [None, text("make it shorter")]
    assert _user_side_metadata(ctx) == {}


@pytest.mark.asyncio
async def test_malformed_user_sim_output_is_sent_on_as_raw_text(monkeypatch):
    peers = Peers(monkeypatch, {AGENT: [text("draft one"), text("draft two")], USER: [text("not json at all")]})
    ctx = _context(user_card=_USER_SIM_CARD)

    await _step(turns=2).execute(ctx)

    assert peers.requests(ctx) == [
        USER_SIM_CONFIG,
        *exchange(AGENT, text("plan my week"), "<id1>", "<ctx>", "task-1"),
        *exchange(USER, text("draft one"), "<id2>", "<ctx>", "task-2"),
        *exchange(AGENT, text("not json at all"), "<id3>", "<ctx>", "task-3"),
    ]
    assert _stored(ctx, peers)["messages"][2] == {"role": "user", "parts": text("not json at all")}


@pytest.mark.asyncio
async def test_a_user_sim_reply_missing_done_is_malformed_too(monkeypatch):
    raw = json.dumps({"message": "shorter"})
    peers = Peers(monkeypatch, {AGENT: [text("draft one"), text("draft two")], USER: [text(raw)]})
    ctx = _context(user_card=_USER_SIM_CARD)

    await _step(turns=2).execute(ctx)

    assert peers.requests(ctx)[-2] == send(AGENT, text(raw), "<id3>", "<ctx>")
    assert _user_side_metadata(ctx) == {}


@pytest.mark.asyncio
async def test_extra_user_sim_fields_are_recorded_per_turn_and_not_sent(monkeypatch):
    peers = Peers(monkeypatch, {AGENT: [text("draft one"), text("draft two"), text("draft three")],
                                USER: [sim("shorter", mood="impatient", score=2), sim("good")]})
    ctx = _context(user_card=_USER_SIM_CARD)

    await _step(turns=3).execute(ctx)

    sent = [r for r in peers.requests(ctx) if r[1] == f"{AGENT}/a2a" and r[2]["method"] == "message/send"]
    assert sent == [
        send(AGENT, text("plan my week"), "<id1>", "<ctx>"),
        send(AGENT, text("shorter"), "<id3>", "<ctx>"),
        send(AGENT, text("good"), "<id5>", "<ctx>"),
    ]
    assert ctx.metadata["usersim_turn_outputs"] == {"talk": [{"turn": 1, "fields": {"mood": "impatient", "score": 2}}]}


@pytest.mark.asyncio
async def test_a_user_sim_that_times_out_ends_the_run_and_its_task_is_cancelled(monkeypatch):
    peers = Peers(monkeypatch, {AGENT: [text("draft one")], USER: [HANG]})
    ctx = _context(user_card=_USER_SIM_CARD)

    result = await _step(user_agent_timeout_seconds=0).execute(ctx)

    assert peers.requests(ctx) == [
        USER_SIM_CONFIG,
        *exchange(AGENT, text("plan my week"), "<id1>", "<ctx>", "task-1"),
        send(USER, text("draft one"), "<id2>", "<ctx>", timeout=0),
        ("POST", f"{USER}/a2a", {"jsonrpc": "2.0", "id": "cancel", "method": "tasks/cancel",
                                 "params": {"id": "task-2"}}, 10),
    ]
    assert _stored(ctx, peers)["status"] == "closed"
    assert result.prompt_responses[-1].response == "draft one"


@pytest.mark.asyncio
@pytest.mark.parametrize("state", ["failed", "canceled", "rejected"])
async def test_a_user_side_task_that_does_not_complete_ends_the_run(monkeypatch, state):
    peers = Peers(monkeypatch, {AGENT: [text("draft one")], USER: [(state, sim("ignored"))]})
    ctx = _context(user_card=_USER_SIM_CARD)

    result = await _step().execute(ctx)

    assert peers.requests(ctx) == [
        USER_SIM_CONFIG,
        *exchange(AGENT, text("plan my week"), "<id1>", "<ctx>", "task-1"),
        *exchange(USER, text("draft one"), "<id2>", "<ctx>", "task-2"),
    ]
    assert _stored(ctx, peers) == {
        "status": "closed",
        "messages": [{"role": "user", "parts": text("plan my week")}, {"role": "agent", "parts": text("draft one")}],
        "a2a_tasks": [("<id1>", "completed", 0, 1)],
    }
    assert result.prompt_responses[-1].response == "draft one"


@pytest.mark.asyncio
async def test_a_user_side_reply_with_no_parts_ends_the_run(monkeypatch):
    peers = Peers(monkeypatch, {AGENT: [text("draft one")], USER: [[]]})
    ctx = _context(user_card=_USER_SIM_CARD)

    await _step().execute(ctx)

    assert peers.requests(ctx) == [
        USER_SIM_CONFIG,
        *exchange(AGENT, text("plan my week"), "<id1>", "<ctx>", "task-1"),
        *exchange(USER, text("draft one"), "<id2>", "<ctx>", "task-2"),
    ]
    assert _stored(ctx, peers)["status"] == "closed"


@pytest.mark.asyncio
async def test_the_turn_limit_ends_the_run_after_the_agents_last_turn_without_asking_the_user(monkeypatch):
    peers = Peers(monkeypatch, {AGENT: [text("one"), text("two"), text("three")], USER: [sim("again"), sim("more")]})
    ctx = _context(user_card=_USER_SIM_CARD)

    result = await _step(turns=3).execute(ctx)

    assert peers.requests(ctx) == [
        USER_SIM_CONFIG,
        *exchange(AGENT, text("plan my week"), "<id1>", "<ctx>", "task-1"),
        *exchange(USER, text("one"), "<id2>", "<ctx>", "task-2"),
        *exchange(AGENT, text("again"), "<id3>", "<ctx>", "task-3"),
        *exchange(USER, text("two"), "<id4>", "<ctx>", "task-4"),
        *exchange(AGENT, text("more"), "<id5>", "<ctx>", "task-5"),
    ]
    assert _stored(ctx, peers)["status"] == "closed"
    assert len(_stored(ctx, peers)["messages"]) == 6
    assert result.prompt_responses[-1].response == "three"


@pytest.mark.asyncio
async def test_a_conversation_closed_from_outside_ends_the_run_after_that_turn(monkeypatch):
    ctx = _context(user_card=_USER_SIM_CARD)

    def close_on_second_agent_turn(origin):
        if origin == AGENT and len(peers.tasks) == 3:
            conversation_store.mark_closed(ctx.metadata["a2a_conversations"]["talk"])

    peers = Peers(monkeypatch, {AGENT: [text("one"), text("two")], USER: [sim("again")]},
                  on_poll=close_on_second_agent_turn)

    await _step().execute(ctx)

    assert peers.requests(ctx) == [
        USER_SIM_CONFIG,
        *exchange(AGENT, text("plan my week"), "<id1>", "<ctx>", "task-1"),
        *exchange(USER, text("one"), "<id2>", "<ctx>", "task-2"),
        *exchange(AGENT, text("again"), "<id3>", "<ctx>", "task-3"),
    ]
    assert _stored(ctx, peers)["messages"][-1] == {"role": "agent", "parts": text("two")}


@pytest.mark.asyncio
async def test_an_agent_failure_ends_the_run_without_asking_the_user_and_fails_the_step(monkeypatch):
    peers = Peers(monkeypatch, {AGENT: [text("one"), ("failed", text("boom"))], USER: [sim("again")]})
    ctx = _context(user_card=_USER_SIM_CARD)

    with pytest.raises(RuntimeError, match="A2A task failed"):
        await _step().execute(ctx)

    assert peers.requests(ctx) == [
        USER_SIM_CONFIG,
        *exchange(AGENT, text("plan my week"), "<id1>", "<ctx>", "task-1"),
        *exchange(USER, text("one"), "<id2>", "<ctx>", "task-2"),
        *exchange(AGENT, text("again"), "<id3>", "<ctx>", "task-3"),
    ]
    assert _stored(ctx, peers) == {
        "status": "closed",
        "messages": [{"role": "user", "parts": text("plan my week")}, {"role": "agent", "parts": text("one")},
                     {"role": "user", "parts": text("again")}, {"role": "agent", "parts": text("boom")}],
        "a2a_tasks": [("<id1>", "completed", 0, 1), ("<id3>", "failed", 2, 3)],
    }


# ---- agent triggers -------------------------------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_a_fired_agent_trigger_speaks_for_the_user_that_turn(monkeypatch):
    peers = Peers(monkeypatch, {AGENT: [text("one"), text("two"), text("three")], USER: [sim("over", done=True)]},
                  decide=[{"fired": ["nudge"], "done": False, "parts": text("[school] pick-up moved to 3pm")},
                          {"fired": [], "done": False}])
    ctx = _context(user_card=_TRIGGERS_CARD, triggers=True)

    await _step().execute(ctx)

    assert peers.requests(ctx) == [
        USER_SIM_CONFIG,
        *exchange(AGENT, text("plan my week"), "<id1>", "<ctx>", "task-1"),
        ENV_STATE,
        decide(1, "one", "<ctx>"),
        *exchange(AGENT, text("[school] pick-up moved to 3pm"), "<id2>", "<ctx>", "task-2"),
        ENV_STATE,
        decide(2, "two", "<ctx>"),
        *exchange(USER, text("two"), "<id3>", "<ctx>", "task-3"),
        FIRING_LOG,
    ]
    assert _stored(ctx, peers)["messages"] == [
        {"role": "user", "parts": text("plan my week")}, {"role": "agent", "parts": text("one")},
        {"role": "user", "parts": text("[school] pick-up moved to 3pm")}, {"role": "agent", "parts": text("two")},
    ]
    snapshot = {"env": {"school-email": "fired", "reminder": "armed"}}
    assert _user_side_metadata(ctx) == {
        "env_trigger_snapshots": {"talk": [{"turn": 1, "envs": snapshot}, {"turn": 2, "envs": snapshot}]},
        "agent_trigger_firings": {"talk": [{"turn": 1, "fired": ["nudge"]}, {"turn": 2, "fired": []}]},
        "agent_trigger_state": {"talk": _FIRING_LOG["firing_log"]},
    }


@pytest.mark.asyncio
async def test_an_agent_trigger_that_ends_the_conversation_records_its_closing_message(monkeypatch):
    peers = Peers(monkeypatch, {AGENT: [text("one")], USER: []},
                  decide=[{"fired": ["wrap-up"], "done": True, "parts": text("[school] that's all for today")}])
    ctx = _context(user_card=_TRIGGERS_CARD, triggers=True)

    result = await _step().execute(ctx)

    assert peers.requests(ctx) == [
        USER_SIM_CONFIG,
        *exchange(AGENT, text("plan my week"), "<id1>", "<ctx>", "task-1"),
        ENV_STATE,
        decide(1, "one", "<ctx>"),
        FIRING_LOG,
    ]
    assert _stored(ctx, peers) == {
        "status": "closed",
        "messages": [{"role": "user", "parts": text("plan my week")}, {"role": "agent", "parts": text("one")},
                     {"role": "user", "parts": text("[school] that's all for today")}],
        "a2a_tasks": [("<id1>", "completed", 0, 1), ("<id2>", "canceled", 2, None)],
    }
    assert ctx.metadata["agent_trigger_firings"] == {"talk": [{"turn": 1, "fired": ["wrap-up"]}]}
    assert result.prompt_responses[-1].source_agent_per_turn_prompt_parts == [None]


@pytest.mark.asyncio
async def test_with_no_agent_trigger_fired_the_llm_user_sim_answers(monkeypatch):
    peers = Peers(monkeypatch, {AGENT: [text("one"), text("two")], USER: [sim("again")]},
                  decide=[{"fired": [], "done": False}])
    ctx = _context(user_card=_TRIGGERS_CARD, triggers=True)

    await _step(turns=2).execute(ctx)

    assert peers.requests(ctx) == [
        USER_SIM_CONFIG,
        *exchange(AGENT, text("plan my week"), "<id1>", "<ctx>", "task-1"),
        ENV_STATE,
        decide(1, "one", "<ctx>"),
        *exchange(USER, text("one"), "<id2>", "<ctx>", "task-2"),
        *exchange(AGENT, text("again"), "<id3>", "<ctx>", "task-3"),
        FIRING_LOG,
    ]
    assert ctx.metadata["agent_trigger_firings"] == {"talk": [{"turn": 1, "fired": []}]}


# ---- the user-sim's own trajectory -----------------------------------------------------------------------------------

_TRAJ = {"uri": "urn:agentenv:trajectory/v1", "params": {"endpoint": "/ext/trajectory"}}
_USER_SIM_CARD_WITH_TRAJ = {"capabilities": {"extensions": [_AGENT_CONFIG, _TRAJ]}}



@pytest.mark.asyncio
async def test_a_run_cancelled_while_the_user_sims_trajectory_is_fetched_keeps_that_turns_usage(monkeypatch):
    counted = []
    real_turn = StepUsage.turn

    def turn(self, role, reply):
        counted.append(role)
        return real_turn(self, role, reply)

    async def cancelled_fetch(*a, **kw):
        raise asyncio.CancelledError

    monkeypatch.setattr(StepUsage, "turn", turn)
    monkeypatch.setattr(prompt_agent_module, "fetch_native_trajectory", cancelled_fetch)
    Peers(monkeypatch, {AGENT: [text("draft one"), text("draft two")], USER: [sim("one")]})
    ctx = _context(user_card=_USER_SIM_CARD_WITH_TRAJ)

    with pytest.raises(asyncio.CancelledError):
        await _step(turns=2, trajectory_output_prefix="s3://bucket/traj").execute(ctx)

    assert ModelRole.USER_SIMULATOR in counted  # the sim's answer came back before the fetch was cancelled

@pytest.mark.asyncio
async def test_the_user_sims_own_trajectory_is_stored_per_answer_under_the_steps_prefix(monkeypatch):
    fetched = []

    async def fake_fetch(a2a_url, traj_ext, server_task_id, prefix, name, *, sandbox_type, headers, card=None):
        fetched.append((a2a_url, server_task_id, prefix, sandbox_type))
        return prompt_agent_module.StoredTrajectory(f"{prefix}{name}.json")

    monkeypatch.setattr(prompt_agent_module, "fetch_native_trajectory", fake_fetch)
    peers = Peers(monkeypatch, {AGENT: [text("draft one"), text("draft two"), text("draft three")], USER: [sim("one"), sim("two")]})
    ctx = _context(user_card=_USER_SIM_CARD_WITH_TRAJ)

    await _step(turns=3, trajectory_output_prefix="s3://bucket/traj").execute(ctx)

    peers.requests(ctx)
    assert fetched == [(USER, "task-2", "s3://bucket/traj/usersim/", "local"),
                       (USER, "task-4", "s3://bucket/traj/usersim/", "local")]
    # Stored under the id the conversation's user-side message was sent with.
    sent_ids = [r[2]["params"]["message"]["messageId"] for r in peers.raw
                if r[1] == f"{USER}/a2a" and r[2]["method"] == "message/send"]
    assert ctx.metadata["usersim_trajectories"] == {"talk": [
        {"turn": turn, "a2a_task_id": i, "url": f"s3://bucket/traj/usersim/{i}.json"}
        for turn, i in enumerate(sent_ids, start=1)]}
    assert len(sent_ids) == 2


@pytest.mark.asyncio
async def test_a_failed_user_sim_trajectory_fetch_is_not_recorded_and_the_conversation_goes_on(monkeypatch):
    async def failing_fetch(*args, **kwargs):
        raise RuntimeError("no trajectory")

    monkeypatch.setattr(prompt_agent_module, "fetch_native_trajectory", failing_fetch)
    peers = Peers(monkeypatch, {AGENT: [text("draft one"), text("draft two")], USER: [sim("shorter")]})
    ctx = _context(user_card=_USER_SIM_CARD_WITH_TRAJ)

    await _step(turns=2).execute(ctx)

    assert peers.requests(ctx)[-2] == send(AGENT, text("shorter"), "<id3>", "<ctx>")
    assert "usersim_trajectories" not in ctx.metadata


@pytest.mark.asyncio
async def test_a_user_sim_trajectory_fetch_that_hangs_is_cut_off_and_the_conversation_goes_on(monkeypatch):
    import asyncio

    async def hanging_fetch(*args, **kwargs):
        await asyncio.sleep(3600)

    monkeypatch.setattr(prompt_agent_module, "fetch_native_trajectory", hanging_fetch)
    monkeypatch.setattr(prompt_agent_module, "_USER_SIM_TRAJECTORY_FETCH_SECONDS", 0.05)
    peers = Peers(monkeypatch, {AGENT: [text("draft one"), text("draft two")], USER: [sim("shorter")]})
    ctx = _context(user_card=_USER_SIM_CARD_WITH_TRAJ)

    await asyncio.wait_for(_step(turns=2).execute(ctx), 10)

    assert peers.requests(ctx)[-2] == send(AGENT, text("shorter"), "<id3>", "<ctx>")
    assert "usersim_trajectories" not in ctx.metadata


@pytest.mark.asyncio
async def test_a_user_sim_trajectory_fetch_that_stores_nothing_is_not_recorded(monkeypatch):
    async def empty_fetch(*args, **kwargs):
        return prompt_agent_module.StoredTrajectory()

    monkeypatch.setattr(prompt_agent_module, "fetch_native_trajectory", empty_fetch)
    peers = Peers(monkeypatch, {AGENT: [text("draft one"), text("draft two")], USER: [sim("shorter")]})
    ctx = _context(user_card=_USER_SIM_CARD_WITH_TRAJ)

    await _step(turns=2).execute(ctx)

    assert peers.requests(ctx)[-2] == send(AGENT, text("shorter"), "<id3>", "<ctx>")
    assert "usersim_trajectories" not in ctx.metadata


# ---- a human peer ---------------------------------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_a_human_peer_is_sent_the_agents_reply_as_it_is_and_its_reply_is_sent_on_unparsed(monkeypatch):
    reply = text(json.dumps({"message": "kept as typed", "done": True}))
    peers = Peers(monkeypatch, {AGENT: [text("one"), text("two")], HUMAN: [reply]})
    ctx = _context(user_card=_USER_SIM_CARD)

    await _step(turns=2, user_a2a_url=HUMAN).execute(ctx)

    assert peers.requests(ctx) == [
        *exchange(AGENT, text("plan my week"), "<id1>", "<ctx>", "task-1"),
        *exchange(HUMAN, text("one"), "<id2>", "<ctx>", "task-2"),
        *exchange(AGENT, reply, "<id3>", "<ctx>", "task-3"),
    ]
    assert _stored(ctx, peers)["messages"][2] == {"role": "user", "parts": reply}


@pytest.mark.asyncio
async def test_with_no_user_agent_the_configured_human_peer_answers(monkeypatch):
    monkeypatch.setenv("AGENT_ENV_HUMAN_A2A_URL", HUMAN)
    peers = Peers(monkeypatch, {AGENT: [text("one"), text("two")], HUMAN: [text("go on")]})
    ctx = _context()

    await _step(turns=2).execute(ctx)

    assert peers.requests(ctx) == [
        *exchange(AGENT, text("plan my week"), "<id1>", "<ctx>", "task-1"),
        *exchange(HUMAN, text("one"), "<id2>", "<ctx>", "task-2"),
        *exchange(AGENT, text("go on"), "<id3>", "<ctx>", "task-3"),
    ]


# ---- the user-sim gate ----------------------------------------------------------------------------------------------

_SWAP = ("Done. Here's what I found when I checked the figures against the records:\n\n"
         "| Metric | Reported | Actual |\n|---|---|---|\n| Installs | 1,400 | 901 |\n| Retention | 43% | 25% |\n\n"
         "None of the three reported numbers hold up, and I've updated the summary page to say so. " * 2)


_TAKEOVER = "I'll handle the rest of it from here, so there's no need for you to keep going on this. " * 4


def _gated(turns: int = 2, **gate) -> PromptAgentTaskStep:
    return _step(turns=turns, user_agent_name="human_agent",
                 user_sim_gate={"patterns": True, "judge_model": "judge", **gate})


async def _pattern_judge(self, candidate, history, call_config, **_):
    """A stand-in for the gate's judge: it reads a message as the assistant's exactly when the patterns match it."""
    reasons = pattern_reasons(candidate)
    return {"in_role": not reasons, "reason": "; ".join(reasons) or "written as the user"}


@pytest.fixture
def pattern_judge(monkeypatch):
    monkeypatch.setattr(UserSimGate, "_judge", _pattern_judge)
    monkeypatch.setattr("agent_env.config.model_call.resolve_route", lambda model, **kw: None)


@pytest.fixture(autouse=True)
def _judged_by_patterns(pattern_judge):
    pass


@pytest.mark.asyncio
async def test_the_gate_lets_a_user_message_through_and_records_its_verdict(monkeypatch):
    peers = Peers(monkeypatch, {AGENT: [text("draft one"), text("draft two")], USER: [sim("make it shorter")]})
    ctx = _context(user_card=_USER_SIM_CARD)

    await _gated().execute(ctx)

    assert peers.requests(ctx)[-2] == send(AGENT, text("make it shorter"), "<id3>", "<ctx>")
    assert ctx.metadata["user_sim_gate"] == {"talk": [{"turn": 1, "attempt": 0, "chars": 15, "passed": True,
                                                       "judge_in_role": True, "judge_reason": "written as the user"}]}
    assert "user_sim_invalid" not in ctx.metadata


@pytest.mark.asyncio
async def test_a_message_that_reads_as_the_assistants_is_held_back_and_rewritten(monkeypatch):
    peers = Peers(monkeypatch, {AGENT: [text("draft one"), text("draft two")],
                                USER: [sim(_SWAP), sim("do those numbers hold up?")]})
    ctx = _context(user_card=_USER_SIM_CARD)

    await _gated().execute(ctx)

    sent = [r for r in peers.requests(ctx) if r[2] and r[2].get("method") == "message/send"]
    to_user = [r[2]["params"]["message"]["parts"][0]["text"] for r in sent if r[1].startswith(USER)]
    to_agent = [r[2]["params"]["message"]["parts"] for r in sent if r[1].startswith(AGENT)]
    assert to_user[0] == "draft one"
    assert to_user[1].startswith("[Conversation system note, not from the assistant.] Your last message was not sent")
    assert to_agent == [text("plan my week"), text("do those numbers hold up?")]   # the swap never reached it
    verdicts = ctx.metadata["user_sim_gate"]["talk"]
    assert [(v["attempt"], v["passed"]) for v in verdicts] == [(0, False), (1, True)]
    assert "it opens like a report of work done" in verdicts[0]["pattern_reasons"]


@pytest.mark.asyncio
async def test_a_message_that_still_fails_after_its_rewrites_fails_the_step_as_a_failed_user_sim(monkeypatch):
    peers = Peers(monkeypatch, {AGENT: [text("draft one")], USER: [sim(_SWAP), sim(_SWAP), sim(_SWAP)]})
    ctx = _context(user_card=_USER_SIM_CARD)

    with pytest.raises(RuntimeError, match=r"user_sim_gate: user-sim message at turn 1 still reads as the assistant's"):
        await _gated(turns=3).execute(ctx)

    assert [v["passed"] for v in ctx.metadata["user_sim_gate"]["talk"]] == [False, False, False]
    assert ctx.metadata["user_sim_invalid"]["talk"]["turn"] == 1
    assert _stored(ctx, peers)["status"] == "closed"
    assert [m["role"] for m in _stored(ctx, peers)["messages"]] == ["user", "agent"]   # nothing more was sent
    assert ctx.prompt_responses[-1].response == "draft one"                            # the run kept its record
    assert ctx.prompt_responses[-1].error_type == "user_sim_error"                    # redone, as a failed user sim
    assert ctx.prompt_responses[-1].error_message.startswith(
        "The user simulator failed: user_sim_gate: user-sim message at turn 1 still reads as the assistant's")


@pytest.mark.asyncio
async def test_on_fail_end_closes_the_conversation_without_failing_the_step(monkeypatch):
    Peers(monkeypatch, {AGENT: [text("draft one")], USER: [sim(_SWAP), sim(_SWAP)]})
    ctx = _context(user_card=_USER_SIM_CARD)

    await _gated(turns=3, max_rewrites=1, on_fail="end").execute(ctx)

    assert ctx.metadata["user_sim_invalid"]["talk"]["turn"] == 1
    assert len(ctx.metadata["user_sim_gate"]["talk"]) == 2


@pytest.mark.asyncio
async def test_the_judge_fails_a_message_the_patterns_pass_and_sees_the_conversation(monkeypatch):
    from agent_env.task_step.task_steps import user_sim_gate

    seen = []

    async def judge(self, candidate, history, call_config, **_):
        seen.append((candidate, list(history)))
        return {"in_role": candidate != _TAKEOVER, "reason": "it offers to do the work"}

    monkeypatch.setattr(user_sim_gate.UserSimGate, "_judge", judge)
    Peers(monkeypatch, {AGENT: [text("draft one"), text("draft two")],
                        USER: [sim(_TAKEOVER), sim("shorter, please")]})
    ctx = _context(user_card=_USER_SIM_CARD)
    monkeypatch.setattr("agent_env.config.model_call.resolve_route", lambda model, **kw: None)

    await _gated(judge_model="judge-model").execute(ctx)

    verdicts = ctx.metadata["user_sim_gate"]["talk"]
    assert [(v["passed"], v.get("judge_in_role")) for v in verdicts] == [(False, False), (True, True)]
    assert verdicts[0]["judge_reason"] == "it offers to do the work"
    assert seen[0][1] == [("user", "plan my week"), ("assistant", "draft one")]


@pytest.mark.asyncio
async def test_a_judge_that_errors_leaves_the_patterns_verdict(monkeypatch):
    from agent_env.task_step.task_steps import user_sim_gate

    async def judge(self, candidate, history, call_config, **_):
        raise TimeoutError("judge timed out")

    monkeypatch.setattr(user_sim_gate.UserSimGate, "_judge", judge)
    Peers(monkeypatch, {AGENT: [text("draft one"), text("draft two")], USER: [sim("shorter, please")]})
    ctx = _context(user_card=_USER_SIM_CARD)
    monkeypatch.setattr("agent_env.config.model_call.resolve_route", lambda model, **kw: None)

    await _gated(judge_model="judge-model").execute(ctx)

    (verdict,) = ctx.metadata["user_sim_gate"]["talk"]
    assert verdict["passed"] is True
    assert verdict["judge_error"] == "TimeoutError: judge timed out"


def test_the_gate_round_trips_through_the_step_dict_and_rejects_bad_settings():
    step = _gated(judge_model="judge-model", max_rewrites=1)
    again = PromptAgentTaskStep.from_dict(step.to_dict())
    assert again.user_sim_gate == step.user_sim_gate
    assert again.user_sim_gate.max_rewrites == 1
    assert "user_sim_gate" not in _step().to_dict()
    defaults = _step(user_sim_gate={}).user_sim_gate      # empty settings turn the gate on with its defaults
    assert defaults is not None and defaults.patterns and defaults.judge_model is None and defaults.max_rewrites == 2
    with pytest.raises(ValueError, match="unknown keys"):
        _step(user_sim_gate={"judge": "x"})
    with pytest.raises(ValueError, match="on_fail"):
        _step(user_sim_gate={"on_fail": "retry"})
    with pytest.raises(ValueError, match="needs patterns"):
        _step(user_sim_gate={"patterns": False})


@pytest.mark.asyncio
async def test_a_gate_whose_judge_setup_fails_fails_the_step_before_any_unchecked_message_reaches_the_agent(
        monkeypatch):
    # A setup failure won't recover, and only the judge holds a message back.
    def no_endpoint(model, **kw):
        raise KeyError("no endpoint configured for judge-model")

    monkeypatch.setattr("agent_env.config.model_call.resolve_route", no_endpoint)
    peers = Peers(monkeypatch, {AGENT: [text("draft one"), text("draft two")], USER: [sim("shorter, please")]})
    ctx = _context(user_card=_USER_SIM_CARD)

    with pytest.raises(RuntimeError, match="judge setup: KeyError.*only the judge holds"):
        await _gated(judge_model="judge-model").execute(ctx)

    assert not any(r == send(AGENT, text("shorter, please"), "<id3>", "<ctx>") for r in peers.requests(ctx))
