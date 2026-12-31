"""The advance-to-next-event example hook, turn by turn, against an in-process gateway's real clock, triggers and
notifications, with what came due delivered as prompt_agent delivers it."""

from __future__ import annotations

import asyncio
import importlib.util
from pathlib import Path
from types import SimpleNamespace

import httpx
import pytest
from mcp.types import CallToolResult, TextContent

import agent_env
from agent_env.env.env import DeployedGatewayEnv
from agent_env.env.gateway import gateway as gw_mod
from agent_env.env.gateway.activity import Activity
from agent_env.env.gateway.clock import Clock
from agent_env.env.gateway.constants import GATEWAY_EXTENSIONS, WELL_KNOWN_PATH
from agent_env.env.gateway.gateway import Gateway
from agent_env.task_step.context import TaskStepContext
from agent_env.task_step.task_steps.notification_delivery import delivered_parts, next_message, take_due
from agent_env.task_step.task_steps.post_turn_hooks import PostTurnHook, PostTurnHooks, Turn, _Answer, run_post_turn_hooks

HOOK = Path(agent_env.__file__).parent / "examples" / "advance-to-next-event" / "artifacts" / "advance-to-next-event" / "hook.py"
GATEWAY = "http://gateway.test"
MONDAY = "2026-03-02T08:00:00Z"


@pytest.fixture
def hook(monkeypatch):
    spec = importlib.util.spec_from_file_location("advance_to_next_event_hook", HOOK)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    monkeypatch.setattr(module, "POLL_SECONDS", 0.01)
    return module


@pytest.fixture
def gateway(tmp_path, monkeypatch):
    """A gateway on a frozen clock armed Monday 08:00 whose world writes record the virtual time they ran at."""
    monkeypatch.setattr(gw_mod, "GATEWAY_TRAJECTORY_FILE", str(tmp_path / "trajectory.jsonl"))
    gw = Gateway(host="127.0.0.1", port=0, server_name="AgentEnvGateway", internal_mcp_servers=[])
    gw._clock = Clock()
    gw._clock.set_time(MONDAY, rate=0)
    gw._tool_server_urls = {"items_add_item": "http://items/mcp"}
    gw.calls = []

    async def call_child_tool(server_url, tool_name, arguments, *, caller=None, report):
        gw.calls.append((arguments["item"], gw._clock.read()["virtual_time"]))
        return CallToolResult(content=[TextContent(type="text", text="ok")], isError=False)

    gw._call_child_tool = call_child_tool
    gw._notifications.configure({"roles": ["default"]})
    real_client = httpx.AsyncClient
    transport = httpx.ASGITransport(app=gw._mcp.streamable_http_app())
    monkeypatch.setattr(httpx, "AsyncClient", lambda *a, **kw: real_client(*a, **{**kw, "transport": transport}))
    yield gw
    gw._close_trajectory_file()


def _context() -> TaskStepContext:
    card = {"capabilities": {"extensions": list(GATEWAY_EXTENSIONS)}}
    env = DeployedGatewayEnv(env_id="items", env_version=1, gateway_url=GATEWAY, mcp_url="", sandbox_id="sb",
                             environment_card_url=f"{GATEWAY}{WELL_KNOWN_PATH}", environment_card=card,
                             metadata={"deploy_step_id": "deploy_items"})
    return TaskStepContext(deployed_envs=[env])


async def _turns(hook, context, params=None, on_turn=None, triggers=None) -> list:
    """What prompt_agent sends the agent after each turn until the conversation ends: each message's part texts (what
    came due for the solver's role first, then the hook's or a trigger's reply), then the end. ``on_turn(n)`` plays
    the agent's turn n first."""
    answers = list(triggers or [])

    async def user_triggers():
        return answers.pop(0) if answers else None

    async def ask_user():
        raise AssertionError("the hook never asks the user side")

    hooks = PostTurnHooks()
    hooks.hooks.append(PostTurnHook("advance-to-next-event", None, dict(params or {}), hook.post_turn))
    sent = []
    while not sent or not isinstance(sent[-1], dict):
        assert len(sent) < 12, sent
        number = len(sent) + 1
        if on_turn:
            on_turn(number)
        answer = await run_post_turn_hooks(hooks, context=context, step_id="week", number=number, last=False,
                                           agent_reply="ok", agent_parts=[{"kind": "text", "text": "ok"}],
                                           ask_user=ask_user, user_triggers=user_triggers)
        if "end" in answer:
            sent.append(answer)
            continue
        due = await take_due(context.deployed_envs, "default")
        message = next_message(delivered_parts(due), answer["message"])
        sent.append([p["text"] for p in message] if message else {"end": "nothing_to_send"})
    return sent


def _turn(hook, context, number=1) -> Turn:
    async def never():
        raise AssertionError("not asked")

    async def no_trigger():
        return None

    return Turn(context=context, step_id="week", hook=PostTurnHook("advance-to-next-event", None, {}, hook.post_turn),
                answer=_Answer(never, no_trigger), number=number, last=False, agent_reply="ok",
                agent_parts=[{"kind": "text", "text": "ok"}])


def _register(gw: Gateway, *triggers: dict) -> None:
    gw._trigger_engine.register({"watch_roles": ["default"], "triggers": list(triggers)})


@pytest.mark.asyncio
async def test_the_hook_moves_the_clock_to_what_is_due_and_leaves_it_for_prompt_agent_to_take(hook, gateway):
    gateway._notifications.schedule("check for new rugs", at="2026-03-03T18:00:00Z")

    assert await hook.post_turn(_turn(hook, _context()), {}) == {"message": []}

    assert gateway._clock.read()["virtual_time"] == "2026-03-03T18:00:00Z"
    assert gateway._notifications.state("default")["next_due_at"] == "2026-03-03T18:00:00Z"


@pytest.mark.asyncio
async def test_a_world_event_with_no_channel_happens_silently_and_the_agent_s_own_check_wakes_it(hook, gateway):
    _register(gateway, {"id": "w-1", "when": {"type": "time", "at": "2026-03-03T09:00:00Z"},
                        "actions": [{"type": "tool", "tool": "items_add_item", "args": {"item": "rug listed"}}]})

    def agent(n):
        if n == 1:
            gateway._notifications.schedule("check for new rugs", at="2026-03-03T18:00:00Z")

    sent = await _turns(hook, _context(), on_turn=agent)

    assert sent == [["[Tue Mar 3, 6:00 PM UTC · your scheduled check] check for new rugs"],
                    {"end": "nothing_can_wake_the_agent"}]
    assert gateway.calls == [("rug listed", "2026-03-03T09:00:00Z")]


@pytest.mark.asyncio
async def test_a_notify_action_wakes_the_agent_when_it_fires_with_its_channel(hook, gateway):
    _register(gateway, {"id": "w-2", "when": {"type": "time", "at": "2026-03-03T09:00:00Z"},
                        "actions": [{"type": "notify", "channel": "Curbfinch alert",
                                     "text": 'New for "rug 8x10": 1970s wool rug · $360'}]})
    sent = await _turns(hook, _context())
    assert sent == [['[Tue Mar 3, 9:00 AM UTC · Curbfinch alert] New for "rug 8x10": 1970s wool rug · $360'],
                    {"end": "nothing_can_wake_the_agent"}]


@pytest.mark.asyncio
async def test_only_what_is_due_for_the_agent_s_role_wakes_it(hook, gateway):
    _register(gateway, {"id": "landlord", "when": {"type": "time", "at": "2026-03-03T09:00:00Z"},
                        "actions": [{"type": "notify", "channel": "Gmail", "to": "landlord", "text": "rent is due"}]})
    gateway._notifications.schedule("check for new rugs", at="2026-03-04T09:00:00Z")

    sent = await _turns(hook, _context())

    assert sent == [["[Wed Mar 4, 9:00 AM UTC · your scheduled check] check for new rugs"],
                    {"end": "nothing_can_wake_the_agent"}]
    assert [n["to"] for n in gateway._notifications.state()["pending_notifications"]] == ["landlord"]


@pytest.mark.asyncio
async def test_the_person_s_messages_arrive_at_their_times_once_each(hook, gateway):
    params = {"person_messages": [{"at": "2026-03-04T16:30:00Z", "text": "got Leo, we're home"},
                                  {"at": "2026-03-03T15:00:00Z", "text": "I'm up"}]}
    sent = await _turns(hook, _context(), params=params)
    assert sent == [["[Tue Mar 3, 3:00 PM UTC] I'm up"],
                    ["[Wed Mar 4, 4:30 PM UTC] got Leo, we're home"],
                    {"end": "nothing_can_wake_the_agent"}]


@pytest.mark.asyncio
async def test_the_person_s_messages_are_labelled_in_the_zone_the_clock_was_armed_in(hook, gateway):
    gateway._clock.set_time(MONDAY, rate=0, time_zone="America/Chicago")
    params = {"person_messages": [{"at": "2026-03-03T15:00:00Z", "text": "I'm up"}]}
    sent = await _turns(hook, _context(), params=params)
    assert sent == [["[Tue Mar 3, 9:00 AM CST] I'm up"], {"end": "nothing_can_wake_the_agent"}]


@pytest.mark.asyncio
async def test_another_conversation_delivering_a_message_at_the_same_time_does_not_skip_this_one(hook, gateway):
    context = _context()
    context.metadata["post_turn_hooks"] = {"other": [{"hook": "advance-to-next-event", "turn": 1,
                                                      "person_at": ["2026-03-03T15:00:00Z"]}]}
    params = {"person_messages": [{"at": "2026-03-03T15:00:00Z", "text": "I'm up"}]}
    sent = await _turns(hook, context, params=params)
    assert sent == [["[Tue Mar 3, 3:00 PM UTC] I'm up"], {"end": "nothing_can_wake_the_agent"}]


@pytest.mark.asyncio
async def test_what_comes_due_together_goes_in_one_message_oldest_first(hook, gateway):
    _register(gateway, {"id": "w-3", "when": {"type": "time", "at": "2026-03-03T09:00:00Z"},
                        "actions": [{"type": "notify", "channel": "Gmail", "text": "School: early dismissal"}]})

    def agent(n):
        if n == 1:
            gateway._notifications.schedule("morning sweep", at="2026-03-03T09:00:00Z")

    [first, end] = await _turns(hook, _context(), on_turn=agent,
                                params={"person_messages": [{"at": "2026-03-03T09:00:00Z", "text": "pick up Leo?"}]})
    assert first == ["[Tue Mar 3, 9:00 AM UTC · your scheduled check] morning sweep",
                     "[Tue Mar 3, 9:00 AM UTC · Gmail] School: early dismissal",
                     "[Tue Mar 3, 9:00 AM UTC] pick up Leo?"]


@pytest.mark.asyncio
async def test_it_ends_at_end_time_without_waking_for_what_lies_beyond(hook, gateway):
    gateway._notifications.schedule("next week", at="2026-03-10T09:00:00Z")
    assert await _turns(hook, _context(), params={"end_time": "P5D"}) == [{"end": "end_time"}]


@pytest.mark.asyncio
async def test_a_state_check_the_agents_turn_set_off_finishes_before_the_clock_jumps(hook, gateway, monkeypatch):
    async def slow_check(check, ctx=None, role=None):
        await asyncio.sleep(0.3)
        return True

    monkeypatch.setattr(gateway._trigger_engine, "_run_check", slow_check)
    _register(gateway, {"id": "seen", "when": {"type": "state", "check": {"tool": "items_list", "predicate": {"exists": True}}},
                        "actions": [{"type": "tool", "tool": "items_add_item", "args": {"item": "seen"}}]},
              {"id": "tue", "when": {"type": "time", "at": "2026-03-03T09:00:00Z"},
               "actions": [{"type": "tool", "tool": "items_add_item", "args": {"item": "tue"}}]})
    gateway._trigger_engine.on_tool_call("default", "send_email", {}, CallToolResult(content=[], isError=False))
    await _turns(hook, _context())
    assert gateway.calls[0] == ("seen", MONDAY)


@pytest.mark.asyncio
async def test_a_firing_agent_trigger_answers_before_any_jump(hook, gateway):
    gateway._notifications.schedule("later", at="2026-03-03T09:00:00Z")
    pushback = {"message": [{"kind": "text", "text": "the person pushes back"}]}
    sent = await _turns(hook, _context(), triggers=[pushback])
    assert sent[0] == ["the person pushes back"]
    assert sent[1] == ["[Tue Mar 3, 9:00 AM UTC · your scheduled check] later"]


@pytest.mark.asyncio
async def test_a_repeating_check_wakes_once_per_time_and_the_record_names_why(hook, gateway):
    gateway._notifications.schedule("sweep", every="P1D", until="P2D")
    context = _context()
    sent = await _turns(hook, context)
    assert sent == [["[Tue Mar 3, 8:00 AM UTC · your scheduled check] sweep"],
                    ["[Wed Mar 4, 8:00 AM UTC · your scheduled check] sweep"],
                    {"end": "nothing_can_wake_the_agent"}]
    records = context.metadata["post_turn_hooks"]["week"]
    assert [r.get("for") for r in records[:2]] == [["scheduled_check"], ["scheduled_check"]]


@pytest.mark.asyncio
async def test_what_the_last_allowed_jump_makes_due_still_wakes_the_agent(hook, gateway):
    gateway._notifications.schedule("check for new rugs", at="2026-03-03T18:00:00Z")
    sent = await _turns(hook, _context(), params={"max_jumps_per_turn": 1})
    assert sent[0] == ["[Tue Mar 3, 6:00 PM UTC · your scheduled check] check for new rugs"]


@pytest.mark.asyncio
async def test_triggers_still_firing_at_the_settle_timeout_end_the_run_saying_so(hook, gateway, monkeypatch):
    _register(gateway, {"id": "w-1", "when": {"type": "time", "at": "2026-03-03T09:00:00Z"},
                        "actions": [{"type": "notify", "channel": "Gmail", "text": "late"}]})
    monkeypatch.setattr(hook, "trigger_in_flight", lambda row, now: True)
    context = _context()
    sent = await _turns(hook, context, params={"settle_timeout_seconds": 0.05})
    assert sent == [{"end": "triggers_still_firing"}]
    assert context.metadata["post_turn_hooks"]["week"][-1]["envs"] == ["items"]


def _servers(gateway, monkeypatch) -> SimpleNamespace:
    """The gateway's backing servers reporting the activity set on the result (``running`` labels, and the wakes its
    ``items`` server declares for later), which also keeps the virtual time of each read and of each wake sent
    (``woken``); ``on_wake`` is what the server does when woken."""
    servers = SimpleNamespace(running=[], declared=[], read_at=[], woken=[], on_wake=lambda: None)

    async def send_wake(url, entry, headers=None):
        servers.woken.append(gateway._clock.read()["virtual_time"])
        servers.on_wake()

    monkeypatch.setattr(gw_mod, "send_wake", send_wake)

    async def read(*_):
        servers.read_at.append(gateway._clock.read()["virtual_time"])
        return Activity(running=list(servers.running), declared=[("items", "http://items", "http://items/wake", list(servers.declared))] if servers.declared else [])

    monkeypatch.setattr(gateway._server_activity, "read", read)
    return servers


@pytest.mark.asyncio
async def test_work_under_way_holds_the_clock_until_it_ends(hook, gateway, monkeypatch):
    gateway._notifications.schedule("see if the build passed", at="2026-03-02T08:10:00Z")
    servers = _servers(gateway, monkeypatch)
    servers.running = ["build: unit tests"]
    woken = asyncio.create_task(hook.post_turn(_turn(hook, _context()), {}))
    await asyncio.sleep(0.1)
    assert not woken.done() and gateway._clock.read()["virtual_time"] == MONDAY
    servers.running = []
    assert await woken == {"message": []}
    assert gateway._clock.read()["virtual_time"] == "2026-03-02T08:10:00Z"


def _wake(at: str) -> dict:
    return {"key": at, "at": at}


@pytest.mark.asyncio
async def test_what_a_server_sends_when_woken_between_reads_still_wakes_the_agent(
        hook, gateway, monkeypatch):
    servers = _servers(gateway, monkeypatch)
    servers.declared = [_wake("2026-03-02T08:10:00Z")]
    servers.on_wake = lambda: gateway._notifications.notify("Build", "unit tests passed")
    read = gateway._server_activity.read

    async def read_then_reach_the_call(*args):
        activity = await read(*args)
        if len(servers.read_at) == 2:  # the first read is the settle before the loop
            gateway._clock.advance("2026-03-02T08:11:00Z")
        return activity

    monkeypatch.setattr(gateway._server_activity, "read", read_then_reach_the_call)
    assert await hook.post_turn(_turn(hook, _context()), {}) == {"message": []}
    assert len(servers.woken) == 1


@pytest.mark.asyncio
async def test_a_running_clock_reaching_the_check_wakes_the_agent_while_work_is_under_way(hook, gateway, monkeypatch):
    gateway._clock.set_time(MONDAY, rate=6000)
    gateway._notifications.schedule("see if the build passed", at="2026-03-02T08:10:00Z")
    _servers(gateway, monkeypatch).running = ["build: unit tests"]
    assert await asyncio.wait_for(hook.post_turn(_turn(hook, _context()), {}), 5) == {"message": []}


@pytest.mark.asyncio
async def test_work_still_under_way_at_the_work_timeout_is_jumped_past_and_recorded(hook, gateway, monkeypatch):
    gateway._notifications.schedule("see if the build passed", at="2026-03-02T08:10:00Z")
    _servers(gateway, monkeypatch).running = ["build: unit tests"]
    context = _context()
    assert await hook.post_turn(_turn(hook, context), {"work_timeout_seconds": 0.05}) == {"message": []}
    assert gateway._clock.read()["virtual_time"] == "2026-03-02T08:10:00Z"
    assert context.metadata["post_turn_hooks"]["week"][0]["jumped_past_work"] == ["build: unit tests"]


@pytest.mark.asyncio
async def test_work_under_way_with_nothing_scheduled_keeps_the_conversation_open_until_it_ends(hook, gateway, monkeypatch):
    servers = _servers(gateway, monkeypatch)
    servers.running = ["build: unit tests"]
    ended = asyncio.create_task(hook.post_turn(_turn(hook, _context()), {}))
    await asyncio.sleep(0.1)
    assert not ended.done()
    gateway._notifications.notify("Build", "unit tests passed")  # what the build sends as it ends
    servers.running = []
    assert await ended == {"message": []}


@pytest.mark.asyncio
async def test_what_work_sends_as_it_ends_between_two_of_the_hook_s_reads_still_wakes_the_agent(hook, gateway, monkeypatch):
    servers = _servers(gateway, monkeypatch)
    servers.running = ["build: unit tests"]
    real_due = hook._due

    async def due_then_the_build_ends(envs, role, now):
        found = await real_due(envs, role, now)
        if servers.running:
            gateway._notifications.notify("Build", "unit tests passed")
            servers.running = []
        return found

    monkeypatch.setattr(hook, "_due", due_then_the_build_ends)
    assert await hook.post_turn(_turn(hook, _context()), {}) == {"message": []}


@pytest.mark.asyncio
async def test_a_trigger_set_off_as_work_ends_finishes_before_the_conversation_can_end(hook, gateway, monkeypatch):
    async def slow_check(check, ctx=None, role=None):
        await asyncio.sleep(0.3)
        return True

    monkeypatch.setattr(gateway._trigger_engine, "_run_check", slow_check)
    _register(gateway, {"id": "built", "when": {"type": "state", "check": {"tool": "items_list", "predicate": {"exists": True}}},
                        "actions": [{"type": "notify", "channel": "Build", "text": "unit tests passed"}]})
    servers = _servers(gateway, monkeypatch)
    servers.running = ["build: unit tests"]
    ended = asyncio.create_task(hook.post_turn(_turn(hook, _context()), {}))
    await asyncio.sleep(0.1)
    assert not ended.done()
    gateway._trigger_engine.on_tool_call("default", "build_finish", {}, CallToolResult(content=[], isError=False))
    servers.running = []
    assert await ended == {"message": []}


@pytest.mark.asyncio
async def test_with_nothing_scheduled_the_conversation_ends_at_the_work_timeout_naming_the_work(hook, gateway, monkeypatch):
    _servers(gateway, monkeypatch).running = ["build: unit tests"]
    context = _context()
    assert await hook.post_turn(_turn(hook, context), {"work_timeout_seconds": 0.05}) == {
        "end": "nothing_can_wake_the_agent"}
    assert context.metadata["post_turn_hooks"]["week"][-1]["still_at_work"] == ["build: unit tests"]


@pytest.mark.asyncio
async def test_a_server_is_woken_at_the_time_it_declares_on_the_way(hook, gateway, monkeypatch):
    gateway._notifications.schedule("see if the build passed", at="2026-03-02T08:10:00Z")
    servers = _servers(gateway, monkeypatch)
    servers.declared = [_wake("2026-03-02T08:05:00Z")]
    assert await hook.post_turn(_turn(hook, _context()), {}) == {"message": []}
    assert servers.woken == ["2026-03-02T08:05:00Z"]
    assert gateway._clock.read()["virtual_time"] == "2026-03-02T08:10:00Z"


class _UnarmedEnv:
    env_id = "unarmed"

    def supports(self, extension, method):
        return True

    async def invoke(self, extension, method, args=None):
        return {"armed": False}


@pytest.mark.asyncio
async def test_settling_waits_for_a_deferred_call_the_gateway_says_is_due_and_not_for_one_still_to_come(hook):
    """A running clock may reach a call's time between the hook's clock read and its state read, so the gateway's
    ``due``, not the hook's reading of the time, says the call is under way."""
    turn = SimpleNamespace(heartbeat=lambda: None)
    due = _StateEnv(hook, due_reads=2)
    assert await hook._settle(turn, [due], 5) == [] and due.reads == 3
    later = _StateEnv(hook, due_reads=0)
    assert await hook._settle(turn, [later], 5) == [] and later.reads == 1


@pytest.mark.asyncio
async def test_an_env_whose_clock_was_never_armed_is_left_out(hook, gateway):
    armed = _turn(hook, _context()).envs[0]
    assert await hook._armed([armed, _UnarmedEnv()]) == [armed]
    gateway._clock = Clock()
    assert await _turns(hook, _context()) == [{"end": "no_armed_env_with_clock_and_notifications"}]


def test_unknown_params_are_refused(hook):
    with pytest.raises(ValueError, match="takes"):
        hook._params({"nudge": "x"})


class _StateEnv:
    """An env whose clock reads 09:00:00 while its gateway, a moment on, lists a deferred call at 09:00:01: due and still
    to make for the first ``due_reads`` reads of its triggers state, made after; never due when ``due_reads`` is 0."""

    env_id = "items"

    def __init__(self, hook, due_reads: int):
        self.hook, self.due_reads, self.reads = hook, due_reads, 0

    def supports(self, uri, op):
        return True

    async def invoke(self, uri, op, args=None):
        assert op == "state", op
        if uri == self.hook.CLOCK:
            return {"armed": True, "virtual_time": "2026-03-03T09:00:00Z"}
        self.reads += 1
        due = self.reads <= self.due_reads
        made = self.due_reads and not due
        return {"triggers": [], "next_event_at": None if made else "2026-03-03T09:00:01Z", "deferred_calls": [
            {"key": "m1", "at": "2026-03-03T09:00:01Z", "status": "done" if made else "pending", "due": due}]}
