"""Work mode (FD-7183): a frozen clock moved on by a fixed charge for each answered tool call the agent makes, counted by
the gateway, so the world lives through the agent's work. Clock.advance_by, the /clock/work switch, the charge on every
agent call path and on no one else's, and the hold until the time triggers a charge made due have landed."""
from __future__ import annotations

import asyncio
import json
import threading

import httpx
import pytest
from mcp.types import CallToolResult, TextContent

from agent_env.env.gateway import gateway as gw_mod
from agent_env.env.gateway.caller import Caller
from agent_env.env.gateway.clock import Clock, ClockError
from agent_env.env.gateway.constants import AGENT_ENV_ROLE_HEADER, EXT_CLOCK_URI, GATEWAY_EXTENSIONS
from agent_env.env.gateway.gateway import Gateway
from agent_env.env.gateway.triggers import TriggerEngine
from tst.unit.env.gateway.triggers_time_test import FakeNow

T0 = "2026-11-08T17:00:00Z"
GW = "http://gateway.test"


# ---- Clock.advance_by -----------------------------------------------------------------------------------------------

def _armed(rate: float = 0) -> tuple[Clock, FakeNow]:
    now = FakeNow()
    clock = Clock(now_fn=now)
    clock.set_time(T0, rate=rate)
    return clock, now


def test_advance_by_moves_time_on_and_keeps_t0_rate_and_generation():
    clock, _ = _armed()
    version, generation, lived = clock.version, clock.generation, clock.elapsed()
    state = clock.advance_by(90)
    assert state["virtual_time"] == "2026-11-08T17:01:30Z"
    assert (state["t0"], state["virtual_seconds_per_real_second"]) == (T0, 0)
    assert clock.generation == generation and state["version"] != version
    assert clock.elapsed() == pytest.approx(lived + 90)
    clock.advance_by(0.5)
    assert clock.read()["virtual_time"] == "2026-11-08T17:01:30.500000Z"


def test_advance_by_adds_to_a_running_clock():
    clock, now = _armed(rate=60)
    now.tick(60)  # an hour at 60x
    clock.advance_by(600)
    assert clock.read()["virtual_time"] == "2026-11-08T18:10:00Z"
    now.tick(1)
    assert clock.read()["virtual_time"] == "2026-11-08T18:11:00Z"


def test_advance_by_is_atomic_so_parallel_charges_sum():
    clock, _ = _armed()
    threads = [threading.Thread(target=lambda: [clock.advance_by(1) for _ in range(50)]) for _ in range(8)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert clock.read()["virtual_time"] == "2026-11-08T17:06:40Z"  # 400 s


@pytest.mark.parametrize("bad", [-1, -0.001, float("nan"), float("inf"), True, False, "60", None, [60]])
def test_advance_by_refuses_anything_but_a_finite_non_negative_number(bad):
    clock, _ = _armed()
    version = clock.version
    with pytest.raises(ClockError):
        clock.advance_by(bad)
    assert clock.version == version and clock.read()["virtual_time"] == T0


def test_advance_by_refuses_an_unarmed_clock_and_an_overflow():
    with pytest.raises(ClockError, match="not armed"):
        Clock(now_fn=FakeNow()).advance_by(1)
    clock, _ = _armed()
    with pytest.raises(ClockError):
        clock.advance_by(1e300)
    assert clock.read()["virtual_time"] == T0


# ---- the gateway ----------------------------------------------------------------------------------------------------

@pytest.fixture
def gw(tmp_path, monkeypatch):
    monkeypatch.setattr(gw_mod, "GATEWAY_TRAJECTORY_FILE", str(tmp_path / "trajectory.jsonl"))
    gateway = Gateway(host="127.0.0.1", port=0, server_name="AgentEnvGateway", internal_mcp_servers=[])
    gateway._tools_discovered = True

    def app_lookup() -> str:
        """Look something up."""
        return "found"

    def app_refuses() -> CallToolResult:
        """Answer with an error result."""
        return CallToolResult(content=[TextContent(type="text", text="no such order")], isError=True)

    def app_crashes() -> str:
        """Raise."""
        raise RuntimeError("backend down")

    for fn in (app_lookup, app_refuses, app_crashes):
        gateway._mcp.add_tool(fn, name=fn.__name__)
    yield gateway
    gateway._close_trajectory_file()


def _client(gateway: Gateway) -> httpx.AsyncClient:
    return httpx.AsyncClient(transport=httpx.ASGITransport(app=gateway._mcp.streamable_http_app()), base_url=GW)


async def _arm(client: httpx.AsyncClient) -> None:
    r = await client.put("/clock/set-time", json={"virtual_time": T0, "virtual_seconds_per_real_second": 0})
    assert r.status_code == 200, r.text


async def _work(client: httpx.AsyncClient, on: bool = True) -> httpx.Response:
    return await client.put("/clock/work", json={"on": on})


async def _call(client: httpx.AsyncClient, tool: str, role: str = "default", **body) -> httpx.Response:
    return await client.post("/step", json={"action": "call_tool", "tool_name": tool, "arguments": {}, **body},
                             headers={AGENT_ENV_ROLE_HEADER: role})


async def _now(client: httpx.AsyncClient) -> str:
    return (await client.get("/clock/time")).json()["virtual_time"]


async def _work_state(client: httpx.AsyncClient) -> dict:
    return (await client.get("/clock/state")).json()["work"]


def _logged(gateway: Gateway, event_type: str) -> list[dict]:
    gateway._trajectory_file.flush()
    with open(gateway._trajectory_file.name) as f:
        return [e for e in map(json.loads, filter(str.strip, f)) if e["event_type"] == event_type]


@pytest.mark.asyncio
async def test_state_shows_work_mode_off_until_turned_on(gw):
    async with _client(gw) as client:
        await _arm(client)
        assert await _work_state(client) == {"on": False, "seconds_per_call": 60.0, "roles": ["default"],
                                             "calls": 0, "virtual_seconds": 0.0, "by_role": {}}
        r = await _work(client)
        assert r.status_code == 200, r.text
        assert r.json()["work"]["on"] is True
        assert (await _work_state(client))["on"] is True
        assert (await _work(client, on=False)).json()["work"]["on"] is False


@pytest.mark.asyncio
@pytest.mark.parametrize("body", [
    [], {}, {"on": "yes"}, {"on": 1}, {"on": None}, {"on": True, "seconds_per_call": 30},
    {"on": True, "roles": ["default"]}, {"on": True, "hold_seconds": 5}, {"on": True, "tool_seconds": {"x": 1}},
])
async def test_a_bad_body_is_refused_and_changes_nothing(gw, body):
    async with _client(gw) as client:
        await _arm(client)
        assert (await _work(client)).status_code == 200
        r = await client.put("/clock/work", content=json.dumps(body))
        assert r.status_code == 400, r.text
        assert (await _work_state(client))["on"] is True
        assert (await client.put("/clock/work", content=b"not json")).status_code == 400


@pytest.mark.asyncio
async def test_turning_it_on_needs_an_armed_frozen_clock_and_keeps_the_clocks_version(gw):
    async with _client(gw) as client:
        r = await _work(client)
        assert r.status_code == 400 and "armed" in r.json()["error"]
        assert (await _work(client, on=False)).status_code == 200  # off needs no clock
        r = await client.put("/clock/set-time", json={"virtual_time": T0, "virtual_seconds_per_real_second": 1})
        assert r.status_code == 200
        r = await _work(client)
        assert r.status_code == 400 and "rate 0" in r.json()["error"]
        await _arm(client)
        version = (await client.get("/clock/state")).json()["version"]
        assert (await _work(client)).status_code == 200
        assert (await client.get("/clock/state")).json()["version"] == version


@pytest.mark.asyncio
async def test_set_time_set_rate_and_clear_leave_work_mode_and_advance_doesnt(gw):
    async with _client(gw) as client:
        for leave in (lambda: client.put("/clock/set-rate", json={"virtual_seconds_per_real_second": 0}),
                      lambda: client.put("/clock/set-time", json={"virtual_time": T0,
                                                                  "virtual_seconds_per_real_second": 0}),
                      lambda: client.post("/clock/clear")):
            await _arm(client)
            assert (await _work(client)).status_code == 200
            assert (await client.put("/clock/advance", json={"virtual_time": "2026-11-08T18:00:00Z"})).status_code == 200
            assert (await _work_state(client))["on"] is True
            assert (await leave()).status_code == 200
            assert (await _work_state(client))["on"] is False
        # A write the clock refuses changes nothing, work mode included.
        await _arm(client)
        await _work(client)
        assert (await client.put("/clock/set-rate", json={"virtual_seconds_per_real_second": -1})).status_code == 400
        assert (await _work_state(client))["on"] is True


def test_the_card_offers_work():
    clock_ext = next(e for e in GATEWAY_EXTENSIONS if e["uri"] == EXT_CLOCK_URI)
    work = clock_ext["params"]["methods"]["work"]
    assert (work["method"], work["endpoint"]) == ("PUT", "/clock/work")
    assert set(work["request"]["properties"]) == {"on"} and work["request"]["required"] == ["on"]
    assert "work" in clock_ext["description"] and "60 s" in clock_ext["description"]


@pytest.mark.asyncio
async def test_each_answered_call_by_the_agent_moves_the_clock_a_minute(gw):
    async with _client(gw) as client:
        await _arm(client)
        await _work(client)
        assert (await _call(client, "app_lookup")).status_code == 200
        assert await _now(client) == "2026-11-08T17:01:00Z"
        r = await _call(client, "app_refuses")  # an error result is an answered call
        assert r.status_code == 200 and r.json()["isError"] is True
        assert await _now(client) == "2026-11-08T17:02:00Z"
        work = await _work_state(client)
        assert (work["calls"], work["virtual_seconds"], work["by_role"]) == (
            2, 120.0, {"default": {"calls": 2, "virtual_seconds": 120.0}})
    first, second = _logged(gw, "work_clock_charge")
    assert {k: first[k] for k in ("tool", "role", "seconds", "virtual_time_before", "virtual_time_after", "due",
                                  "still_running")} == {
        "tool": "app_lookup", "role": "default", "seconds": 60.0, "virtual_time_before": T0,
        "virtual_time_after": "2026-11-08T17:01:00Z", "due": [], "still_running": []}
    assert first["held_s"] >= 0 and first["call_real_s"] >= 0
    assert (second["tool"], second["seconds"]) == ("app_refuses", 60.0)


@pytest.mark.asyncio
async def test_a_call_to_a_backing_server_is_charged(gw, monkeypatch):
    gw._tool_server_urls["svc_send"] = "http://svc:8000/mcp"

    async def child(url, tool, arguments, **kw):
        return CallToolResult(content=[TextContent(type="text", text="sent")])
    monkeypatch.setattr(gw, "_call_child_tool", child)
    async with _client(gw) as client:
        await _arm(client)
        await _work(client)
        assert (await _call(client, "svc_send")).status_code == 200
        assert await _now(client) == "2026-11-08T17:01:00Z"
    assert [e["tool"] for e in _logged(gw, "work_clock_charge")] == ["svc_send"]


@pytest.mark.asyncio
async def test_a_call_over_mcp_is_charged(gw):
    async with _client(gw) as client:
        await _arm(client)
        await _work(client)
        token = Caller(role="default").bind()
        try:
            await gw._mcp._tool_manager.call_tool("app_lookup", {})
        finally:
            Caller.reset(token)
        assert await _now(client) == "2026-11-08T17:01:00Z"


@pytest.mark.asyncio
async def test_what_the_agent_does_that_is_not_charged(gw):
    """A call that raised, a disabled tool, and get_time, the agent's own calls all."""
    async with _client(gw) as client:
        await _arm(client)
        await _work(client)
        assert (await _call(client, "app_crashes")).status_code == 500
        gw._apply_rule("default", "app_lookup", True)
        assert (await _call(client, "app_lookup")).status_code == 403
        assert (await _call(client, "get_time")).status_code == 200
        assert await _now(client) == T0
        assert _logged(gw, "work_clock_charge") == []


@pytest.mark.asyncio
@pytest.mark.parametrize("path", ["mcp", "step"])
async def test_no_one_but_the_agent_is_charged(gw, monkeypatch, path):
    """The agent is whose calls provoke triggers (watch_roles) and no executor's. A setup step's, a verifier's, a user
    sim's or a contact's calls, a trigger's own tool action and a post-turn hook's call, even one made as the agent,
    move nothing: only the agent's own call does."""
    gw._trigger_engine.register({
        "watch_roles": ["assistant"], "executors": {"bob": {"a2a_url": "http://bob", "role": "contact-bob"}},
        "triggers": [{"id": "mirror", "when": {"type": "action", "tool": "app_lookup", "repeat": True},
                      "barrier": {"at": "provoking_call"},
                      "actions": [{"type": "tool", "tool": "app_lookup", "args": {}}]}]})

    async def call(tool: str, role: str) -> None:
        if path == "step":
            assert (await _call(client, tool, role)).status_code == 200
            return
        token = Caller(role=role).bind()
        try:
            await gw._mcp._tool_manager.call_tool(tool, {})
        finally:
            Caller.reset(token)

    async with _client(gw) as client:
        await _arm(client)
        await _work(client)
        assert (await _work_state(client))["roles"] == ["assistant"]
        for role in ("default", "setup", "verifier", "user-sim", "contact-bob"):
            await call("app_lookup", role)  # watched only for the agent: a non-agent's call fires nothing either
        r = await _call(client, "app_lookup", "assistant", source="post_turn_hook", hook_artifact_id="next-event")
        assert r.status_code == 200
        assert await _now(client) == T0 and _logged(gw, "work_clock_charge") == []

        await call("app_lookup", "assistant")  # the agent's call, whose trigger's own tool action is free
        assert await _now(client) == "2026-11-08T17:01:00Z"
        mirror = next(t for t in gw._trigger_engine.state()["triggers"] if t["id"] == "mirror")
        # Fired by the hook's call, made as the agent, and the agent's own, never by another role's; its action ran.
        assert mirror["fire_count"] == 2
    assert [(e["tool"], e["role"]) for e in _logged(gw, "work_clock_charge")] == [("app_lookup", "assistant")]


@pytest.mark.asyncio
async def test_the_agents_roles_are_read_at_each_call(gw):
    """Triggers registered after work mode was turned on decide who the agent is from then on."""
    async with _client(gw) as client:
        await _arm(client)
        await _work(client)
        await _call(client, "app_lookup", "assistant")
        assert await _now(client) == T0
        gw._trigger_engine.register({"watch_roles": ["assistant"], "triggers": []})
        await _call(client, "app_lookup", "assistant")
        await _call(client, "app_lookup", "default")
        assert await _now(client) == "2026-11-08T17:01:00Z"


@pytest.mark.asyncio
async def test_parallel_calls_each_pay(gw):
    async with _client(gw) as client:
        await _arm(client)
        await _work(client)
        rs = await asyncio.gather(*(_call(client, "app_lookup") for _ in range(5)))
        assert {r.status_code for r in rs} == {200}
        assert await _now(client) == "2026-11-08T17:05:00Z"


@pytest.mark.asyncio
async def test_a_charge_on_a_clock_disarmed_under_it_is_skipped_and_says_so(gw):
    async with _client(gw) as client:
        await _arm(client)
        await _work(client)
        gw._clock.clear()  # disarmed without the route, which would also have left work mode
        assert (await _call(client, "app_lookup")).status_code == 200
    (skipped,) = _logged(gw, "work_clock_skipped")
    assert (skipped["tool"], skipped["role"], skipped["seconds"]) == ("app_lookup", "default", 60.0)
    assert "armed" in skipped["reason"]
    assert _logged(gw, "work_clock_charge") == []


# ---- what the charge made due ---------------------------------------------------------------------------------------

def _reply_at(gw: Gateway, at: str = "PT1M", **action) -> None:
    gw._trigger_engine.register({
        "watch_roles": ["default"], "executors": {"bob": {"a2a_url": "http://bob", "role": "bob"}},
        "triggers": [{"id": "sellout", "when": {"type": "time", "at": at},
                      "actions": [{"type": "nl", "executor": "bob", "instruction": "reply", **action}]}]})


def _executor(monkeypatch, seconds: float) -> list:
    calls = []

    async def call(engine, ex, instruction, context_id):
        await asyncio.sleep(seconds)
        calls.append(engine._gw._clock.read()["virtual_time"])
        return "replied"
    monkeypatch.setattr(TriggerEngine, "_call_executor", call)
    return calls


def _trigger(gw: Gateway) -> dict:
    return next(t for t in gw._trigger_engine.state()["triggers"] if t["id"] == "sellout")


@pytest.mark.asyncio
async def test_a_trigger_the_charge_made_due_lands_before_the_call_is_answered(gw, monkeypatch):
    replies = _executor(monkeypatch, 0.3)
    async with _client(gw) as client:
        await _arm(client)
        _reply_at(gw)
        await _work(client)
        assert (await _call(client, "app_lookup")).status_code == 200
        assert replies == ["2026-11-08T17:01:00Z"]
        assert (_trigger(gw)["status"], _trigger(gw)["fire_count"]) == ("fired", 1)
    (charge,) = _logged(gw, "work_clock_charge")
    assert (charge["due"], charge["still_running"]) == (["sellout"], [])
    assert charge["held_s"] >= 0.25


@pytest.mark.asyncio
async def test_a_fire_waiting_on_later_task_time_doesnt_hold_the_call(gw, monkeypatch):
    replies = _executor(monkeypatch, 0)
    async with _client(gw) as client:
        await _arm(client)
        _reply_at(gw, delay="PT1H")
        await _work(client)
        assert (await _call(client, "app_lookup")).status_code == 200
        assert replies == [] and _trigger(gw)["waiting"] is True
        (charge,) = _logged(gw, "work_clock_charge")
        assert (charge["due"], charge["still_running"]) == (["sellout"], [])
        assert charge["held_s"] < 2
        await gw._trigger_engine.cancel_scheduled()


@pytest.mark.asyncio
async def test_the_hold_gives_up_after_hold_seconds(gw, monkeypatch):
    _executor(monkeypatch, 30)
    monkeypatch.setattr(gw_mod, "HOLD_SECONDS", 0.2)
    async with _client(gw) as client:
        await _arm(client)
        _reply_at(gw)
        await _work(client)
        assert (await _call(client, "app_lookup")).status_code == 200
        (charge,) = _logged(gw, "work_clock_charge")
        assert (charge["due"], charge["still_running"]) == (["sellout"], ["sellout"])
        assert 0.15 <= charge["held_s"] < 5
        await gw._trigger_engine.cancel_scheduled()


# ---- TriggerEngine.settle_due ---------------------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_settle_due_with_nothing_due_returns_at_once(gw):
    assert await gw._trigger_engine.settle_due([], 5) == []
    assert await gw._trigger_engine.settle_due(["no-such-trigger"], 5) == []
