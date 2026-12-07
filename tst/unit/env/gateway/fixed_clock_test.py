"""Fixed mode (FD-7183): a frozen clock moved on by a charge for each answered tool call the agent makes (the
seconds_per_tool_call it was turned on with), so the world lives through the agent's work. Clock.advance_by, the
/clock/fixed switch, the work windows the agent-running
steps open for the agent's roles, the charge on every call path inside a window and on no one else's, and the hold
until the world's work runnable now has landed."""
from __future__ import annotations

import asyncio
import json
import time

import httpx
import jsonschema
import pytest
from mcp.types import CallToolResult, TextContent

from agent_env.env.gateway import gateway as gw_mod
from agent_env.env.gateway.caller import Caller
from agent_env.env.gateway.clock import Clock, ClockError
from agent_env.env.gateway.constants import (
    AGENT_ENV_DEFERRED_CALLS_META_KEY, AGENT_ENV_ROLE_HEADER, CONTROL_ROUTES, EXT_CLOCK_URI, GATEWAY_EXTENSIONS,
)
from agent_env.env.gateway.gateway import Gateway
from agent_env.env.gateway.triggers import TriggerEngine
from tst.unit.env.gateway.triggers_time_test import FakeNow

T0 = "2026-11-08T17:00:00Z"
GW = "http://gateway.test"
CONTROL_TOKEN = "fixed-clock-test-token"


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

def _gateway(tmp_path, monkeypatch, **kw) -> Gateway:
    monkeypatch.setattr(gw_mod, "GATEWAY_TRAJECTORY_FILE", str(tmp_path / "trajectory.jsonl"))
    gateway = Gateway(host="127.0.0.1", port=0, server_name="AgentEnvGateway", internal_mcp_servers=[], **kw)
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
    return gateway


@pytest.fixture
def gw(tmp_path, monkeypatch):
    gateway = _gateway(tmp_path, monkeypatch)
    yield gateway
    gateway._close_trajectory_file()


@pytest.fixture
def guarded(tmp_path, monkeypatch):
    """A gateway deployed with a control token, served through its own ASGI app (the token check included)."""
    gateway = _gateway(tmp_path, monkeypatch, control_token=CONTROL_TOKEN)
    yield gateway
    gateway._close_trajectory_file()


def _client(gateway: Gateway, *, guarded: bool = False, token: bool = False) -> httpx.AsyncClient:
    app = gateway._asgi_app() if guarded else gateway._mcp.streamable_http_app()
    headers = {"authorization": f"Bearer {CONTROL_TOKEN}"} if token else {}
    return httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url=GW, headers=headers)


async def _arm(client: httpx.AsyncClient) -> None:
    r = await client.put("/clock/set-time", json={"virtual_time": T0, "virtual_seconds_per_real_second": 0})
    assert r.status_code == 200, r.text


async def _fixed(client: httpx.AsyncClient, on: bool = True, seconds: float = 60) -> httpx.Response:
    """Turn fixed mode on, charging ``seconds`` for each call, as the clock steps do (60 unless the task sets it); or
    off."""
    body = {"on": True, "seconds_per_tool_call": seconds} if on else {"on": False}
    return await client.put("/clock/fixed", json=body)


async def _open(client: httpx.AsyncClient, roles=("default",), window: str = "turn-1") -> httpx.Response:
    return await client.put("/clock/fixed/window", json={"window": window, "roles": list(roles)})


async def _close(client: httpx.AsyncClient, window: str = "turn-1") -> httpx.Response:
    return await client.request("DELETE", "/clock/fixed/window", json={"window": window})


async def _working(client: httpx.AsyncClient, roles=("default",)) -> None:
    """Armed frozen, fixed mode on and a window open for ``roles``: the agent's turn, as the steps set it up."""
    await _arm(client)
    assert (await _fixed(client)).status_code == 200
    r = await _open(client, roles)
    assert r.status_code == 200, r.text


async def _call(client: httpx.AsyncClient, tool: str, role: str | None = "default", **body) -> httpx.Response:
    """A /step call_tool as ``role``, or with no AgentEnv-Role header at all for None."""
    return await client.post("/step", json={"action": "call_tool", "tool_name": tool, "arguments": {}, **body},
                             headers={AGENT_ENV_ROLE_HEADER: role} if role is not None else {})


async def _mcp(gateway: Gateway, tool: str, role: str = "default", arguments: dict | None = None):
    """A tools/call through the gateway's MCP filter as ``role``."""
    token = Caller(role=role).bind()
    try:
        return await gateway._mcp._tool_manager.call_tool(tool, arguments or {})
    finally:
        Caller.reset(token)


async def _now(client: httpx.AsyncClient) -> str:
    return (await client.get("/clock/time")).json()["virtual_time"]


async def _fixed_state(client: httpx.AsyncClient) -> dict:
    return (await client.get("/clock/state")).json()["fixed"]


def _logged(gateway: Gateway, event_type: str) -> list[dict]:
    gateway._trajectory_file.flush()
    with open(gateway._trajectory_file.name) as f:
        return [e for e in map(json.loads, filter(str.strip, f)) if e["event_type"] == event_type]


@pytest.mark.asyncio
async def test_state_shows_fixed_mode_off_until_turned_on(gw):
    """The charge per call is the one fixed mode was turned on with, and none (null) while it is off."""
    async with _client(gw) as client:
        await _arm(client)
        assert await _fixed_state(client) == {"on": False, "seconds_per_call": None, "windows": [],
                                             "calls": 0, "virtual_seconds": 0.0, "by_role": {}}
        r = await _fixed(client)
        assert r.status_code == 200, r.text
        assert (r.json()["fixed"]["on"], r.json()["fixed"]["seconds_per_call"]) == (True, 60.0)
        assert (await _fixed_state(client))["on"] is True
        off = (await _fixed(client, on=False)).json()["fixed"]
        assert (off["on"], off["seconds_per_call"]) == (False, None)


@pytest.mark.asyncio
@pytest.mark.parametrize("body", [
    [], {}, {"on": "yes"}, {"on": 1}, {"on": None}, {"on": True, "seconds_per_call": 30},
    {"on": True, "seconds_per_tool_call": 60, "roles": ["default"]}, {"on": True, "hold_seconds": 5},
    {"on": True, "seconds_per_tool_call": 60, "tool_seconds": {"x": 1}},
    {"on": False, "seconds_per_tool_call": 60},  # a charge is what fixed mode makes while on: turning it off takes none
])
async def test_a_bad_body_is_refused_and_changes_nothing(gw, body):
    async with _client(gw) as client:
        await _arm(client)
        assert (await _fixed(client)).status_code == 200
        r = await client.put("/clock/fixed", content=json.dumps(body))
        assert r.status_code == 400, r.text
        assert (await _fixed_state(client))["on"] is True
        assert (await client.put("/clock/fixed", content=b"not json")).status_code == 400


@pytest.mark.asyncio
@pytest.mark.parametrize("seconds", [
    True, False, float("nan"), float("inf"), float("-inf"), 0, 0.0, -0.0, -1, -0.5, "60", None, [60], {"s": 60},
    86400.001, 86401, 1e9, 10**400,
], ids=lambda v: repr(v)[:20])
async def test_turning_it_on_refuses_a_charge_per_call_that_is_no_finite_number_above_0_and_at_most_a_day(gw, seconds):
    """Refused, the switch changes nothing: off stays off, and on stays on at the charge it had."""
    body = json.dumps({"on": True, "seconds_per_tool_call": seconds})
    async with _client(gw) as client:
        await _arm(client)
        r = await client.put("/clock/fixed", content=body)
        assert r.status_code == 400 and "seconds_per_tool_call" in r.json()["error"], r.text
        assert (await _fixed_state(client))["on"] is False
        assert (await _fixed(client, seconds=30)).status_code == 200
        assert (await client.put("/clock/fixed", content=body)).status_code == 400
        fixed = await _fixed_state(client)
        assert (fixed["on"], fixed["seconds_per_call"]) == (True, 30.0)


@pytest.mark.asyncio
async def test_turning_it_on_without_a_charge_per_call_is_refused(gw):
    async with _client(gw) as client:
        await _arm(client)
        r = await client.put("/clock/fixed", json={"on": True})
        assert r.status_code == 400, r.text
        assert "seconds_per_tool_call" in r.json()["error"]
        assert (await _fixed_state(client))["on"] is False


@pytest.mark.asyncio
@pytest.mark.parametrize("seconds", [0.001, 1, 15, 15.5, 60, 86400])
async def test_turning_it_on_takes_any_charge_per_call_above_0_up_to_a_day(gw, seconds):
    async with _client(gw) as client:
        await _arm(client)
        r = await _fixed(client, seconds=seconds)
        assert r.status_code == 200, r.text
        assert r.json()["fixed"]["seconds_per_call"] == seconds


@pytest.mark.asyncio
async def test_each_call_in_a_window_is_charged_the_seconds_fixed_mode_was_turned_on_with(gw):
    async with _client(gw) as client:
        await _arm(client)
        assert (await _fixed(client, seconds=15)).status_code == 200
        assert (await _open(client)).status_code == 200
        await _call(client, "app_lookup")
        await _mcp(gw, "app_lookup")
        assert await _now(client) == "2026-11-08T17:00:30Z"
        fixed = await _fixed_state(client)
        assert (fixed["seconds_per_call"], fixed["calls"], fixed["virtual_seconds"]) == (15.0, 2, 30.0)
        assert fixed["by_role"] == {"default": {"calls": 2, "virtual_seconds": 30.0}}
        assert (await _close(client)).json()["window"]["virtual_seconds"] == 30.0
        # Turned on again at another charge, the calls after are charged that.
        assert (await _fixed(client, seconds=90)).status_code == 200
        await _open(client, window="turn-2")
        await _call(client, "app_lookup")
        assert await _now(client) == "2026-11-08T17:02:00Z"
    assert [e["seconds"] for e in _logged(gw, "fixed_clock_charge")] == [15.0, 15.0, 90.0]


@pytest.mark.asyncio
async def test_turning_it_on_needs_an_armed_frozen_clock_and_keeps_the_clocks_version(gw):
    async with _client(gw) as client:
        r = await _fixed(client)
        assert r.status_code == 400 and "armed" in r.json()["error"]
        assert (await _fixed(client, on=False)).status_code == 200  # off needs no clock
        r = await client.put("/clock/set-time", json={"virtual_time": T0, "virtual_seconds_per_real_second": 1})
        assert r.status_code == 200
        r = await _fixed(client)
        assert r.status_code == 400 and "rate 0" in r.json()["error"]
        await _arm(client)
        version = (await client.get("/clock/state")).json()["version"]
        assert (await _fixed(client)).status_code == 200
        assert (await _open(client)).status_code == 200
        assert (await _close(client)).status_code == 200
        assert (await client.get("/clock/state")).json()["version"] == version


@pytest.mark.asyncio
async def test_set_time_set_rate_and_clear_leave_fixed_mode_and_advance_doesnt(gw):
    async with _client(gw) as client:
        for leave in (lambda: client.put("/clock/set-rate", json={"virtual_seconds_per_real_second": 0}),
                      lambda: client.put("/clock/set-time", json={"virtual_time": T0,
                                                                  "virtual_seconds_per_real_second": 0}),
                      lambda: client.post("/clock/clear")):
            await _arm(client)
            assert (await _fixed(client)).status_code == 200
            assert (await _open(client)).status_code == 200
            assert (await client.put("/clock/advance", json={"virtual_time": "2026-11-08T18:00:00Z"})).status_code == 200
            assert (await _fixed_state(client))["on"] is True
            assert (await leave()).status_code == 200
            fixed = await _fixed_state(client)
            assert fixed["on"] is False and fixed["windows"] == []
            assert (await _close(client)).status_code == 200  # the turn's own close still gets its totals
        # A write the clock refuses changes nothing, fixed mode included.
        await _arm(client)
        await _fixed(client)
        assert (await client.put("/clock/set-rate", json={"virtual_seconds_per_real_second": -1})).status_code == 400
        assert (await _fixed_state(client))["on"] is True


@pytest.mark.asyncio
async def test_a_set_time_that_fails_after_arming_still_leaves_fixed_mode(gw, monkeypatch):
    """set_time arms the clock, then registers get_time: fixed mode is off before the second step can fail."""
    async with _client(gw) as client:
        await _working(client)

        def fails():
            raise ValueError("registering get_time failed")
        monkeypatch.setattr(gw, "_register_get_time_tool", fails)
        with pytest.raises(ValueError):
            await client.put("/clock/set-time", json={"virtual_time": T0, "virtual_seconds_per_real_second": 1})
        assert gw._clock.rate == 1
        assert (await _fixed_state(client))["on"] is False


def test_the_card_offers_fixed_and_its_windows():
    clock_ext = next(e for e in GATEWAY_EXTENSIONS if e["uri"] == EXT_CLOCK_URI)
    methods = clock_ext["params"]["methods"]
    fixed = methods["fixed"]
    assert (fixed["method"], fixed["endpoint"]) == ("PUT", "/clock/fixed")
    assert set(fixed["request"]["properties"]) == {"on", "seconds_per_tool_call"}
    assert fixed["request"]["required"] == ["on"]
    assert fixed["request"]["then"] == {"required": ["seconds_per_tool_call"]}  # when on is true
    opened, closed = methods["open_work_window"], methods["close_work_window"]
    assert (opened["method"], opened["endpoint"]) == ("PUT", "/clock/fixed/window")
    assert set(opened["request"]["required"]) == {"window", "roles"}
    assert (closed["method"], closed["endpoint"]) == ("DELETE", "/clock/fixed/window")
    assert closed["request"]["required"] == ["window"]
    assert "fixed" in clock_ext["description"] and "window" in clock_ext["description"]


@pytest.mark.asyncio
@pytest.mark.parametrize("body,valid", [
    ({"on": True, "seconds_per_tool_call": 60}, True),
    ({"on": True, "seconds_per_tool_call": 0.5}, True),
    ({"on": True, "seconds_per_tool_call": 86400}, True),
    ({"on": False}, True),
    ({"on": True}, False),
    ({"on": True, "seconds_per_tool_call": 0}, False),
    ({"on": True, "seconds_per_tool_call": -1}, False),
    ({"on": True, "seconds_per_tool_call": 86400.5}, False),
    ({"on": True, "seconds_per_tool_call": "60"}, False),
    ({"on": True, "seconds_per_tool_call": True}, False),
    ({"on": True, "seconds_per_tool_call": None}, False),
    ({"on": False, "seconds_per_tool_call": 60}, False),
    ({"on": True, "seconds_per_tool_call": 60, "roles": ["a"]}, False),
    ({}, False),
])
async def test_the_cards_fixed_schema_admits_exactly_the_bodies_the_switch_takes(gw, body, valid):
    """The advertised request schema requires seconds_per_tool_call when on is true, as the gateway does."""
    clock_ext = next(e for e in GATEWAY_EXTENSIONS if e["uri"] == EXT_CLOCK_URI)
    schema = clock_ext["params"]["methods"]["fixed"]["request"]
    assert jsonschema.Draft202012Validator(schema).is_valid(body) is valid
    async with _client(gw) as client:
        await _arm(client)
        assert ((await client.put("/clock/fixed", json=body)).status_code == 200) is valid


def test_the_fixed_routes_are_control_routes():
    assert {"/clock/fixed", "/clock/fixed/window"} <= CONTROL_ROUTES


@pytest.mark.asyncio
async def test_the_fixed_routes_take_the_control_token(guarded):
    async with _client(guarded, guarded=True) as anyone, _client(guarded, guarded=True, token=True) as harness:
        await _arm(harness)
        assert (await _fixed(anyone)).status_code == 401
        assert (await _fixed(harness)).status_code == 200
        assert (await _open(anyone)).status_code == 401
        assert (await _open(harness)).status_code == 200
        assert (await _close(anyone)).status_code == 401
        assert (await _close(harness)).status_code == 200


# ---- work windows ---------------------------------------------------------------------------------------------------

@pytest.mark.asyncio
@pytest.mark.parametrize("body", [
    [], {}, {"window": "w"}, {"roles": ["a"]}, {"window": "", "roles": ["a"]}, {"window": 3, "roles": ["a"]},
    {"window": "w", "roles": []}, {"window": "w", "roles": "a"}, {"window": "w", "roles": [""]},
    {"window": "w", "roles": [" "]}, {"window": "w", "roles": [1]}, {"window": "w", "roles": ["a"], "extra": 1},
])
async def test_opening_a_window_needs_an_id_and_some_roles(gw, body):
    async with _client(gw) as client:
        await _arm(client)
        await _fixed(client)
        r = await client.put("/clock/fixed/window", content=json.dumps(body))
        assert r.status_code == 400, r.text
        assert (await _fixed_state(client))["windows"] == []
    assert _logged(gw, "work_window") == []


@pytest.mark.asyncio
async def test_a_window_opens_only_in_fixed_mode_and_again_only_with_the_same_roles(gw):
    async with _client(gw) as client:
        await _arm(client)
        r = await _open(client, ["solver"])
        assert r.status_code == 409 and "fixed mode" in r.json()["error"]
        await _fixed(client)
        r = await _open(client, ["solver", "solver"])
        assert r.status_code == 200, r.text
        assert r.json()["window"] == {"window": "turn-1", "roles": ["solver"], "calls": 0, "virtual_seconds": 0.0}
        assert (await _open(client, ["solver"])).status_code == 200  # a retried open
        assert (await _open(client, ["planner"])).status_code == 409
        assert (await _fixed_state(client))["windows"] == [
            {"window": "turn-1", "roles": ["solver"], "calls": 0, "virtual_seconds": 0.0}]


@pytest.mark.asyncio
async def test_closing_a_window_answers_what_it_charged_and_a_retry_answers_the_same(gw):
    async with _client(gw) as client:
        await _working(client, ["solver"])
        await _call(client, "app_lookup", "solver")
        await _call(client, "app_lookup", "solver")
        r = await _close(client)
        assert r.status_code == 200, r.text
        assert r.json()["window"] == {"window": "turn-1", "roles": ["solver"], "calls": 2, "virtual_seconds": 120.0}
        assert r.json()["fixed"]["windows"] == []
        again = await _close(client)
        assert again.status_code == 200 and again.json()["window"] == r.json()["window"]
        assert (await _close(client, "no-such-window")).status_code == 404
        assert (await client.request("DELETE", "/clock/fixed/window", json={})).status_code == 400
        # Closed, the agent's calls are charged no more.
        await _call(client, "app_lookup", "solver")
        assert await _now(client) == "2026-11-08T17:02:00Z"
    opened, closed, retried = _logged(gw, "work_window")
    assert (opened["action"], opened["window"], opened["roles"]) == ("open", "turn-1", ["solver"])
    assert (closed["action"], closed["calls"], closed["virtual_seconds"]) == ("close", 2, 120.0)
    assert (retried["action"], retried["calls"]) == ("close", 2)


@pytest.mark.asyncio
async def test_a_window_fixed_mode_ended_still_answers_its_close(gw):
    async with _client(gw) as client:
        await _working(client)
        await _call(client, "app_lookup")
        await client.put("/clock/set-rate", json={"virtual_seconds_per_real_second": 0})  # a hook, say
        r = await _close(client)
        assert r.status_code == 200
        assert (r.json()["window"]["calls"], r.json()["fixed"]["on"]) == (1, False)


@pytest.mark.asyncio
async def test_two_windows_each_count_their_own_roles(gw):
    async with _client(gw) as client:
        await _working(client, ["solver"])
        assert (await _open(client, ["solver", "planner"], window="turn-2")).status_code == 200
        await _call(client, "app_lookup", "solver")
        await _call(client, "app_lookup", "planner")
        assert await _now(client) == "2026-11-08T17:02:00Z"  # each call charged once, whatever windows name it
        fixed = await _fixed_state(client)
        assert [(w["window"], w["calls"]) for w in fixed["windows"]] == [("turn-1", 1), ("turn-2", 2)]
        assert fixed["by_role"] == {"solver": {"calls": 1, "virtual_seconds": 60.0},
                                   "planner": {"calls": 1, "virtual_seconds": 60.0}}


# ---- who is charged -------------------------------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_each_answered_call_in_a_window_moves_the_clock_a_minute(gw):
    async with _client(gw) as client:
        await _working(client)
        assert (await _call(client, "app_lookup")).status_code == 200
        assert await _now(client) == "2026-11-08T17:01:00Z"
        r = await _call(client, "app_refuses")  # an error result is an answered call
        assert r.status_code == 200 and r.json()["isError"] is True
        assert await _now(client) == "2026-11-08T17:02:00Z"
        fixed = await _fixed_state(client)
        assert (fixed["calls"], fixed["virtual_seconds"], fixed["by_role"]) == (
            2, 120.0, {"default": {"calls": 2, "virtual_seconds": 120.0}})
    first, second = _logged(gw, "fixed_clock_charge")
    calls = {e["event_id"]: e for e in _logged(gw, "tool_call")}
    assert {k: first[k] for k in ("tool", "role", "seconds", "virtual_time_before", "virtual_time_after", "due",
                                  "windows")} == {
        "tool": "app_lookup", "role": "default", "seconds": 60.0, "virtual_time_before": T0,
        "virtual_time_after": "2026-11-08T17:01:00Z", "due": [], "windows": ["turn-1"]}
    assert first["call_real_s"] >= 0
    assert calls[first["tool_call_event_id"]]["tool_call"]["function_name"] == "app_lookup"
    assert (second["tool"], second["seconds"]) == ("app_refuses", 60.0)
    holds = _logged(gw, "fixed_clock_hold")
    assert [(h["tool_call_event_id"], h["still_running"], h["cancelled"]) for h in holds] == [
        (first["tool_call_event_id"], [], False), (second["tool_call_event_id"], [], False)]
    assert all(h["held_s"] >= 0 for h in holds)


@pytest.mark.asyncio
async def test_an_agent_on_its_own_role_with_no_triggers_is_charged(gw):
    """The agent deployed with its own AgentEnv-Role (deploy_agent's ``role``, the CLI's ``cli``), no triggers."""
    async with _client(gw) as client:
        await _working(client, ["solver"])
        assert (await _call(client, "app_lookup", "solver")).status_code == 200
        await _mcp(gw, "app_lookup", "solver")
        assert await _now(client) == "2026-11-08T17:02:00Z"


@pytest.mark.asyncio
@pytest.mark.parametrize("when", ["before the agent starts", "after the agent finished"])
async def test_a_header_less_call_outside_the_agents_window_is_free_and_fires_nothing_due(gw, monkeypatch, when):
    """A /step call_tool with no AgentEnv-Role header, as collect_artifacts and a run_code setup script make it, and an
    env_outcome_verifier's read: the default role, but no window is open."""
    replies = _executor(monkeypatch, 0)
    async with _client(gw) as client:
        await _arm(client)
        _reply_at(gw)  # due a minute in: a charge would set it going
        await _fixed(client)
        if when == "after the agent finished":
            await _open(client)
            await _close(client)
        for _ in range(3):
            assert (await _call(client, "app_lookup", role=None)).status_code == 200
        await _mcp(gw, "app_lookup")
        assert await _now(client) == T0
        assert replies == [] and _trigger(gw)["status"] == "armed"
        assert (await _fixed_state(client))["calls"] == 0
    assert _logged(gw, "fixed_clock_charge") == []


@pytest.mark.asyncio
@pytest.mark.parametrize("path", ["mcp", "step"])
async def test_no_one_but_the_windows_roles_is_charged(gw, path):
    """A setup step's, a verifier's, a user sim's or a contact's calls, a trigger's own tool action and a post-turn
    hook's call, even one made as the agent, move nothing: only the agent's own call does."""
    gw._trigger_engine.register({
        "watch_roles": ["assistant"], "executors": {"bob": {"a2a_url": "http://bob", "role": "contact-bob"}},
        "triggers": [{"id": "mirror", "when": {"type": "action", "tool": "app_lookup", "repeat": True},
                      "barrier": {"at": "provoking_call"},
                      "actions": [{"type": "tool", "tool": "app_lookup", "args": {}}]}]})

    async def call(tool: str, role: str) -> None:
        if path == "step":
            assert (await _call(client, tool, role)).status_code == 200
        else:
            await _mcp(gw, tool, role)

    async with _client(gw) as client:
        await _working(client, ["assistant"])
        for role in ("default", "setup", "verifier", "user-sim", "contact-bob"):
            await call("app_lookup", role)
        r = await _call(client, "app_lookup", "assistant", source="post_turn_hook", hook_artifact_id="next-event")
        assert r.status_code == 200
        assert await _now(client) == T0 and _logged(gw, "fixed_clock_charge") == []

        await call("app_lookup", "assistant")  # the agent's call, whose trigger's own tool action is free
        assert await _now(client) == "2026-11-08T17:01:00Z"
        mirror = next(t for t in gw._trigger_engine.state()["triggers"] if t["id"] == "mirror")
        assert mirror["fire_count"] == 2  # the hook's call made as the agent provokes it too; its action ran
    assert [(e["tool"], e["role"]) for e in _logged(gw, "fixed_clock_charge")] == [("app_lookup", "assistant")]


@pytest.mark.asyncio
async def test_an_agents_call_outside_its_window_is_free_and_logged(gw):
    """A late call of a turn cut off: its window closed, so it moves nothing, and the trajectory says so."""
    async with _client(gw) as client:
        await _working(client, ["solver"])
        await _close(client)
        await _call(client, "app_lookup", "solver")
        await _call(client, "get_time", "solver")  # free anyway: not logged
        await _call(client, "app_lookup", "verifier")  # never a window's role: not logged
        assert await _now(client) == T0
    (outside,) = _logged(gw, "fixed_clock_outside_window")
    assert (outside["tool"], outside["role"]) == ("app_lookup", "solver") and outside["tool_call_event_id"]


@pytest.mark.asyncio
async def test_a_call_to_a_backing_server_is_charged(gw, monkeypatch):
    gw._tool_server_urls["svc_send"] = "http://svc:8000/mcp"

    async def child(url, tool, arguments, **kw):
        return CallToolResult(content=[TextContent(type="text", text="sent")])
    monkeypatch.setattr(gw, "_call_child_tool", child)
    async with _client(gw) as client:
        await _working(client)
        assert (await _call(client, "svc_send")).status_code == 200
        assert await _now(client) == "2026-11-08T17:01:00Z"
    assert [e["tool"] for e in _logged(gw, "fixed_clock_charge")] == ["svc_send"]


@pytest.mark.asyncio
async def test_a_call_over_mcp_is_charged(gw):
    async with _client(gw) as client:
        await _working(client)
        await _mcp(gw, "app_lookup")
        assert await _now(client) == "2026-11-08T17:01:00Z"


@pytest.mark.asyncio
async def test_what_the_agent_does_that_is_not_charged(gw, monkeypatch):
    """A call that raised (on /step and over MCP, native and backing), a disabled tool, and get_time."""
    gw._tool_server_urls["svc_send"] = "http://svc:8000/mcp"

    async def child(url, tool, arguments, **kw):
        raise RuntimeError("backing server down")
    monkeypatch.setattr(gw, "_call_child_tool", child)
    async with _client(gw) as client:
        await _working(client)
        assert (await _call(client, "app_crashes")).status_code == 500
        assert (await _call(client, "svc_send")).status_code == 500
        with pytest.raises(Exception):
            await _mcp(gw, "app_crashes")
        gw._apply_rule("default", "app_lookup", True)
        assert (await _call(client, "app_lookup")).status_code == 403
        assert (await _call(client, "get_time")).status_code == 200
        assert await _now(client) == T0
        assert (await _fixed_state(client))["calls"] == 0
        assert _logged(gw, "fixed_clock_charge") == []


@pytest.mark.asyncio
async def test_stay_quiet_is_free_and_message_user_is_charged(gw):
    async with _client(gw) as client:
        r = await client.post("/user_chat/config", json={"roles": ["solver"], "stay_quiet": True})
        assert r.status_code == 200, r.text
        await _working(client, ["solver"])
        assert (await _call(client, "stay_quiet", "solver")).status_code == 200
        assert await _now(client) == T0
        r = await _call(client, "message_user", "solver", arguments={"text": "booked"})
        assert r.status_code == 200 and not r.json().get("isError"), r.text
        assert await _now(client) == "2026-11-08T17:01:00Z"


@pytest.mark.asyncio
async def test_a_backing_servers_tool_named_like_a_free_one_is_charged(gw, monkeypatch):
    """Free means the gateway's own get_time and stay_quiet; a backing server's tool of that name is charged."""
    gw._tool_server_urls["stay_quiet"] = "http://svc:8000/mcp"

    async def child(url, tool, arguments, **kw):
        return CallToolResult(content=[TextContent(type="text", text="ok")])
    monkeypatch.setattr(gw, "_call_child_tool", child)
    async with _client(gw) as client:
        await _working(client)
        assert (await _call(client, "stay_quiet")).status_code == 200
        assert await _now(client) == "2026-11-08T17:01:00Z"


@pytest.mark.asyncio
@pytest.mark.parametrize("backing", [False, True])
async def test_a_post_turn_hooks_call_is_free_only_with_the_control_token(guarded, monkeypatch, backing):
    tool = "app_lookup"
    if backing:
        tool = "svc_lookup"
        guarded._tool_server_urls[tool] = "http://svc:8000/mcp"

        async def child(url, name, arguments, **kw):
            return CallToolResult(content=[TextContent(type="text", text="found")])
        monkeypatch.setattr(guarded, "_call_child_tool", child)
    hook = {"source": "post_turn_hook", "hook_artifact_id": "next-event"}
    async with _client(guarded, guarded=True) as anyone, _client(guarded, guarded=True, token=True) as harness:
        await _working(harness, ["solver"])
        assert (await _call(harness, tool, "solver", **hook)).status_code == 200
        assert await _now(harness) == T0
        assert (await _call(anyone, tool, "solver", **hook)).status_code == 200  # a claim without the token
        assert await _now(harness) == "2026-11-08T17:01:00Z"
    (charge,) = _logged(guarded, "fixed_clock_charge")
    assert (charge["tool"], charge["role"]) == (tool, "solver")


@pytest.mark.asyncio
async def test_parallel_calls_each_pay(gw):
    async with _client(gw) as client:
        await _working(client)
        rs = await asyncio.gather(*(_call(client, "app_lookup") for _ in range(5)))
        assert {r.status_code for r in rs} == {200}
        assert await _now(client) == "2026-11-08T17:05:00Z"


@pytest.mark.asyncio
async def test_a_charge_on_a_clock_disarmed_under_it_is_skipped_and_records_nothing(gw):
    async with _client(gw) as client:
        await _working(client)
        gw._clock.clear()  # disarmed without the route, which would also have left fixed mode
        assert (await _call(client, "app_lookup")).status_code == 200
        fixed = gw._fixed_clock.state()
        assert (fixed["calls"], fixed["virtual_seconds"], fixed["by_role"]) == (0, 0.0, {})
        assert fixed["windows"][0]["calls"] == 0
    (skipped,) = _logged(gw, "fixed_clock_skipped")
    assert (skipped["tool"], skipped["role"], skipped["seconds"]) == ("app_lookup", "default", 60.0)
    assert "armed" in skipped["reason"]
    assert _logged(gw, "fixed_clock_charge") == []


@pytest.mark.asyncio
async def test_a_charge_whose_trigger_check_fails_is_still_recorded_and_wakes_the_clocks_watchers(gw, monkeypatch):
    """The clock moved, so what follows from that happens even if re-evaluating the triggers raises."""
    woken, followers = [], []

    def fails():
        raise RuntimeError("trigger evaluation failed")
    monkeypatch.setattr(gw._trigger_engine, "clock_advanced", fails)
    real_changed = gw._trigger_engine.clock_changed
    monkeypatch.setattr(gw._trigger_engine, "clock_changed", lambda: (woken.append(1), real_changed())[1])
    real_followers = gw._clock_followers.changed
    monkeypatch.setattr(gw._clock_followers, "changed", lambda: (followers.append(1), real_followers())[1])
    async with _client(gw) as client:
        await _working(client)
        woken.clear()
        followers.clear()
        assert (await _call(client, "app_lookup")).status_code == 200  # fail-open
        assert await _now(client) == "2026-11-08T17:01:00Z"
        fixed = await _fixed_state(client)
        assert (fixed["calls"], fixed["windows"][0]["calls"]) == (1, 1)
    assert woken and followers


# ---- the hold: what the charge, or anything else, set going ---------------------------------------------------------

def _reply_at(gw: Gateway, at: str = "PT1M", watch: str = "default", **action) -> None:
    gw._trigger_engine.register({
        "watch_roles": [watch], "executors": {"bob": {"a2a_url": "http://bob", "role": "bob"}},
        "triggers": [{"id": "sellout", "when": {"type": "time", "at": at},
                      "actions": [{"type": "nl", "executor": "bob", "instruction": "reply", **action}]}]})


def _executor(monkeypatch, seconds: float) -> list:
    """bob's replies, each stamped with the task time it was written at, after ``seconds`` real seconds."""
    calls = []

    async def call(engine, ex, instruction, context_id):
        await asyncio.sleep(seconds)
        calls.append(engine._gw._clock.read()["virtual_time"])
        return "replied"
    monkeypatch.setattr(TriggerEngine, "_call_executor", call)
    return calls


def _trigger(gw: Gateway, tid: str = "sellout") -> dict:
    return next(t for t in gw._trigger_engine.state()["triggers"] if t["id"] == tid)


@pytest.mark.asyncio
async def test_a_trigger_the_charge_made_due_lands_before_the_call_is_answered(gw, monkeypatch):
    replies = _executor(monkeypatch, 0.3)
    async with _client(gw) as client:
        await _arm(client)
        _reply_at(gw)
        await _fixed(client)
        await _open(client)
        assert (await _call(client, "app_lookup")).status_code == 200
        assert replies == ["2026-11-08T17:01:00Z"]
        assert (_trigger(gw)["status"], _trigger(gw)["fire_count"]) == ("fired", 1)
    (charge,) = _logged(gw, "fixed_clock_charge")
    (hold,) = _logged(gw, "fixed_clock_hold")
    assert charge["due"] == ["sellout"] and hold["still_running"] == []
    assert hold["held_s"] >= 0.25


@pytest.mark.asyncio
async def test_the_charge_comes_after_the_calls_barriers_settle(gw, monkeypatch):
    """A barrier fire the call provoked lands at the call's own task time; the charge moves the clock after it."""
    replies = _executor(monkeypatch, 0.2)
    gw._trigger_engine.register({
        "watch_roles": ["default"], "executors": {"bob": {"a2a_url": "http://bob", "role": "bob"}},
        "triggers": [{"id": "ack", "when": {"type": "action", "tool": "app_lookup"},
                      "barrier": {"at": "provoking_call"},
                      "actions": [{"type": "nl", "executor": "bob", "instruction": "ack"}]}]})
    async with _client(gw) as client:
        await _working(client)
        assert (await _call(client, "app_lookup")).status_code == 200
        assert replies == [T0]
        assert await _now(client) == "2026-11-08T17:01:00Z"


@pytest.mark.asyncio
@pytest.mark.parametrize("latency_s", [0.05, 0.6])
async def test_what_the_agents_call_sets_going_lands_at_a_task_time_its_latency_doesnt_change(gw, monkeypatch,
                                                                                            latency_s):
    """bob's reply to the agent's call (no barrier) is written before the call is answered, so the agent's later
    calls can't move the clock under it, however long bob takes."""
    replies = _executor(monkeypatch, latency_s)
    gw._trigger_engine.register({
        "watch_roles": ["default"], "executors": {"bob": {"a2a_url": "http://bob", "role": "bob"}},
        "triggers": [{"id": "bob-replies", "when": {"type": "action", "tool": "app_lookup"},
                      "actions": [{"type": "nl", "executor": "bob", "instruction": "reply"}]}]})
    async with _client(gw) as client:
        await _working(client)
        await _call(client, "app_lookup")
        for _ in range(5):
            await asyncio.sleep(0.1)
            await _call(client, "app_refuses")
        assert replies == ["2026-11-08T17:01:00Z"]
        assert await _now(client) == "2026-11-08T17:06:00Z"


@pytest.mark.asyncio
async def test_parallel_calls_are_both_held_for_a_fire_either_set_going(gw, monkeypatch):
    landed: list[float] = []

    async def executor(engine, ex, instruction, context_id):
        await asyncio.sleep(0.4)
        landed.append(time.monotonic())
        return "replied"
    monkeypatch.setattr(TriggerEngine, "_call_executor", executor)
    answered: list[float] = []

    async def call():
        assert (await _call(client, "app_lookup")).status_code == 200
        answered.append(time.monotonic())

    async with _client(gw) as client:
        await _arm(client)
        _reply_at(gw)
        await _fixed(client)
        await _open(client)
        await asyncio.gather(call(), call())
        assert await _now(client) == "2026-11-08T17:02:00Z"
    assert len(landed) == 1 and len(answered) == 2
    assert min(answered) >= landed[0]


@pytest.mark.asyncio
async def test_a_deferred_call_the_charge_made_due_is_held_for_with_what_it_sets_going(gw, monkeypatch):
    gw._tool_server_urls["svc_schedule"] = "http://svc:8000/mcp"
    gw._tool_server_urls["svc_post"] = "http://svc:8000/mcp"
    posted: list[str] = []

    class Sessions:
        async def call(self, url, tool, arguments, meta, *, timeout):
            if tool == "svc_schedule":
                return CallToolResult(content=[TextContent(type="text", text="scheduled")], _meta={
                    AGENT_ENV_DEFERRED_CALLS_META_KEY: [{
                        "key": "post-1", "at": "2026-11-08T17:01:00Z",
                        "call": {"tool": "svc_post", "arguments": {}},
                        "report_as": {"tool": "svc_post", "arguments": {}}}]})
            posted.append("posted")
            return CallToolResult(content=[TextContent(type="text", text="posted")])
    gw._sessions = Sessions()
    monkeypatch.setattr(gw._trigger_engine, "_known_tools", lambda: None)
    replies = _executor(monkeypatch, 0.3)

    async with _client(gw) as client:
        await _arm(client)
        gw._trigger_engine.register({
            "watch_roles": ["default"], "executors": {"bob": {"a2a_url": "http://bob", "role": "bob"}},
            "triggers": [{"id": "reply", "when": {"type": "action", "tool": "svc_post"},
                          "actions": [{"type": "nl", "executor": "bob", "instruction": "reply"}]}]})
        await _fixed(client)
        await _open(client)
        assert (await _call(client, "svc_schedule")).status_code == 200
        # Delivered at 17:01, the charge's end, and bob's reply to it written, before the agent heard back.
        assert posted == ["posted"] and replies == ["2026-11-08T17:01:00Z"]
    (hold,) = _logged(gw, "fixed_clock_hold")
    assert hold["still_running"] == []


@pytest.mark.asyncio
async def test_a_deferred_call_due_at_a_later_task_time_doesnt_hold_the_call(gw):
    gw._tool_server_urls["svc_schedule"] = "http://svc:8000/mcp"
    posted: list[str] = []

    class Sessions:
        async def call(self, url, tool, arguments, meta, *, timeout):
            if tool == "svc_schedule":
                return CallToolResult(content=[TextContent(type="text", text="scheduled")], _meta={
                    AGENT_ENV_DEFERRED_CALLS_META_KEY: [{
                        "key": "post-1", "at": "2026-11-08T17:30:00Z",
                        "call": {"tool": "svc_post", "arguments": {}},
                        "report_as": {"tool": "svc_post", "arguments": {}}}]})
            posted.append("posted")
            return CallToolResult(content=[TextContent(type="text", text="posted")])
    gw._sessions = Sessions()

    async with _client(gw) as client:
        await _working(client)
        started = time.monotonic()
        assert (await _call(client, "svc_schedule")).status_code == 200
        assert time.monotonic() - started < 2 and posted == []
    (hold,) = _logged(gw, "fixed_clock_hold")
    assert hold["still_running"] == []
    await gw._deferred.cancel()


@pytest.mark.asyncio
async def test_a_fire_waiting_on_later_task_time_doesnt_hold_the_call(gw, monkeypatch):
    replies = _executor(monkeypatch, 0)
    async with _client(gw) as client:
        await _arm(client)
        _reply_at(gw, delay="PT1H")
        await _fixed(client)
        await _open(client)
        assert (await _call(client, "app_lookup")).status_code == 200
        assert replies == [] and _trigger(gw)["waiting"] is True
        (charge,) = _logged(gw, "fixed_clock_charge")
        (hold,) = _logged(gw, "fixed_clock_hold")
        assert (charge["due"], hold["still_running"]) == (["sellout"], [])
        assert hold["held_s"] < 2
        await gw._trigger_engine.cancel_scheduled()


@pytest.mark.asyncio
async def test_the_hold_gives_up_after_hold_seconds(gw, monkeypatch):
    _executor(monkeypatch, 30)
    monkeypatch.setattr(gw_mod, "HOLD_SECONDS", 0.2)
    async with _client(gw) as client:
        await _arm(client)
        _reply_at(gw)
        await _fixed(client)
        await _open(client)
        assert (await _call(client, "app_lookup")).status_code == 200
        (hold,) = _logged(gw, "fixed_clock_hold")
        assert hold["still_running"] == ["sellout"]
        assert 0.15 <= hold["held_s"] < 5
        await gw._trigger_engine.cancel_scheduled()


@pytest.mark.asyncio
async def test_the_barrier_wait_and_the_hold_share_one_budget(gw, monkeypatch):
    async def executor(engine, ex, instruction, context_id):
        await asyncio.sleep(0.4 if instruction == "ack" else 30)
        return "replied"
    monkeypatch.setattr(TriggerEngine, "_call_executor", executor)
    monkeypatch.setattr(gw_mod, "HOLD_SECONDS", 0.6)
    gw.TRIGGER_BARRIER_TIMEOUT_S = 0.6
    gw._trigger_engine.register({
        "watch_roles": ["default"], "executors": {"bob": {"a2a_url": "http://bob", "role": "bob"}},
        "triggers": [{"id": "ack", "when": {"type": "action", "tool": "app_lookup"},
                      "barrier": {"at": "provoking_call"},
                      "actions": [{"type": "nl", "executor": "bob", "instruction": "ack"}]},
                     {"id": "sellout", "when": {"type": "time", "at": "PT1M"},
                      "actions": [{"type": "nl", "executor": "bob", "instruction": "late"}]}]})
    async with _client(gw) as client:
        await _working(client)
        started = time.monotonic()
        assert (await _call(client, "app_lookup")).status_code == 200
        took = time.monotonic() - started
        (hold,) = _logged(gw, "fixed_clock_hold")
        assert hold["still_running"] == ["sellout"]
        assert 0.5 <= took < 0.95  # 0.6 s in all, not 0.4 s of barrier plus a fresh 0.6 s of hold
        await gw._trigger_engine.cancel_scheduled()


@pytest.mark.asyncio
async def test_a_barriers_own_longer_timeout_is_the_calls_budget(gw, monkeypatch):
    """A barrier given more time than HOLD_SECONDS gives the hold after it that long too: bob's reply, set going by
    the same call, lands before the answer, though the barrier alone outlasted HOLD_SECONDS."""
    replies: list[str] = []

    async def executor(engine, ex, instruction, context_id):
        await asyncio.sleep(0.4 if instruction == "ack" else 0.6)
        replies.append(instruction)
        return "replied"
    monkeypatch.setattr(TriggerEngine, "_call_executor", executor)
    monkeypatch.setattr(gw_mod, "HOLD_SECONDS", 0.2)
    gw._trigger_engine.register({
        "watch_roles": ["default"], "executors": {"bob": {"a2a_url": "http://bob", "role": "bob"}},
        "triggers": [{"id": "ack", "when": {"type": "action", "tool": "app_lookup"},
                      "barrier": {"at": "provoking_call", "timeout_seconds": 2},
                      "actions": [{"type": "nl", "executor": "bob", "instruction": "ack"}]},
                     {"id": "reply", "when": {"type": "action", "tool": "app_lookup"},
                      "actions": [{"type": "nl", "executor": "bob", "instruction": "reply"}]}]})
    async with _client(gw) as client:
        await _working(client)
        assert (await _call(client, "app_lookup")).status_code == 200
        assert sorted(replies) == ["ack", "reply"]
    (hold,) = _logged(gw, "fixed_clock_hold")
    assert hold["still_running"] == []


def _ack_barrier(gw: Gateway) -> None:
    """bob acknowledges each app_lookup, the call held at its barrier until he has."""
    gw._trigger_engine.register({
        "watch_roles": ["default"], "executors": {"bob": {"a2a_url": "http://bob", "role": "bob"}},
        "triggers": [{"id": "ack", "when": {"type": "action", "tool": "app_lookup"},
                      "barrier": {"at": "provoking_call"},
                      "actions": [{"type": "nl", "executor": "bob", "instruction": "ack"}]}]})


async def _set_time_and_on_again(client: httpx.AsyncClient) -> None:
    """A new timeline, fixed mode on again on it and the window opened again, the same id: a later run's setup."""
    r = await client.put("/clock/set-time", json={"virtual_time": "2026-11-09T09:00:00Z",
                                                  "virtual_seconds_per_real_second": 0})
    assert r.status_code == 200, r.text
    assert (await _fixed(client)).status_code == 200
    assert (await _open(client)).status_code == 200


async def _reopened(client: httpx.AsyncClient) -> None:
    assert (await _close(client)).status_code == 200
    assert (await _open(client)).status_code == 200


@pytest.mark.asyncio
@pytest.mark.parametrize("change,now", [
    (lambda client: client.put("/clock/set-rate", json={"virtual_seconds_per_real_second": 0}), T0),
    (_set_time_and_on_again, "2026-11-09T09:00:00Z"),
    (lambda client: _fixed(client, on=False), T0),
    (_close, T0),
    (_reopened, T0),
], ids=["set_rate", "set_time then on again", "fixed off", "window closed", "window closed and opened again"])
async def test_a_call_whose_window_ended_while_it_waited_on_its_barrier_is_not_charged(gw, monkeypatch, change, now):
    """The charge is decided as the call is answered and made once its barriers settle: if, meanwhile, fixed mode
    ended (a set_rate, a set_time, turned off) or the call's window closed, even to open again by the same id, the
    window it was answered in is gone and the clock is not moved; the skip is logged."""
    _executor(monkeypatch, 0.4)
    _ack_barrier(gw)
    async with _client(gw) as client:
        await _working(client)
        call = asyncio.create_task(_call(client, "app_lookup"))
        await asyncio.sleep(0.2)
        await change(client)
        assert (await call).status_code == 200
        assert await _now(client) == now
        fixed = await _fixed_state(client)
        assert (fixed["calls"], fixed["virtual_seconds"], fixed["by_role"]) == (0, 0.0, {})
        assert all(w["calls"] == 0 for w in fixed["windows"])
        assert (await _close(client)).json()["window"]["calls"] == 0
    (skipped,) = _logged(gw, "fixed_clock_skipped")
    assert (skipped["tool"], skipped["role"]) == ("app_lookup", "default")
    assert "while the call waited" in skipped["reason"]
    assert _logged(gw, "fixed_clock_charge") == [] and _logged(gw, "fixed_clock_hold") == []


@pytest.mark.asyncio
async def test_a_call_whose_window_stayed_open_through_its_barrier_is_charged_in_it(gw, monkeypatch):
    """Another window opened and closed meanwhile changes nothing for the call's own."""
    _executor(monkeypatch, 0.4)
    _ack_barrier(gw)
    async with _client(gw) as client:
        await _working(client)
        call = asyncio.create_task(_call(client, "app_lookup"))
        await asyncio.sleep(0.2)
        await _open(client, ("solver",), window="other")
        await _close(client, "other")
        assert (await call).status_code == 200
        assert await _now(client) == "2026-11-08T17:01:00Z"
        assert (await _close(client)).json()["window"]["calls"] == 1
    assert _logged(gw, "fixed_clock_skipped") == []


@pytest.mark.asyncio
@pytest.mark.parametrize("check_s", [0.05, 0.6])
async def test_a_state_trigger_the_call_sets_off_lands_before_the_answer_however_slow_its_check(gw, monkeypatch,
                                                                                               check_s):
    """A state trigger checks the world after the agent's write; the hold waits for the check, then for the fire it
    starts, so bob's reply is written at the same task time, before the call is answered, for a fast check and a slow
    one, and the agent's later calls can't move the clock under it."""
    replies = _executor(monkeypatch, 0.05)

    async def check(engine, check, ctx=None, role=None):
        await asyncio.sleep(check_s)
        return True
    monkeypatch.setattr(TriggerEngine, "_run_check", check)
    gw._trigger_engine.register({
        "watch_roles": ["default"], "executors": {"bob": {"a2a_url": "http://bob", "role": "bob"}},
        "triggers": [{"id": "restocked", "when": {"type": "state", "check": {"tool": "app_lookup",
                                                                            "predicate": {"exists": True}}},
                      "actions": [{"type": "nl", "executor": "bob", "instruction": "reply"}]}]})
    async with _client(gw) as client:
        await _working(client)
        assert (await _call(client, "app_lookup")).status_code == 200
        assert replies == ["2026-11-08T17:01:00Z"]
        assert _trigger(gw, "restocked")["fire_count"] == 1
    (hold,) = _logged(gw, "fixed_clock_hold")
    assert hold["still_running"] == [] and hold["held_s"] >= check_s


@pytest.mark.asyncio
async def test_a_call_cancelled_during_its_hold_still_leaves_its_charge_in_the_trajectory(gw, monkeypatch):
    _executor(monkeypatch, 5)
    async with _client(gw) as client:
        await _arm(client)
        _reply_at(gw)
        await _fixed(client)
        await _open(client)
        task = asyncio.create_task(_mcp(gw, "app_lookup"))
        await asyncio.sleep(0.3)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        await asyncio.sleep(0.05)
        assert await _now(client) == "2026-11-08T17:01:00Z"
        assert (await _fixed_state(client))["calls"] == 1
        await gw._trigger_engine.cancel_scheduled()
    (charge,) = _logged(gw, "fixed_clock_charge")
    (hold,) = _logged(gw, "fixed_clock_hold")
    assert (charge["tool"], charge["due"]) == ("app_lookup", ["sellout"])
    assert hold["cancelled"] is True and hold["held_s"] >= 0.25


@pytest.mark.asyncio
async def test_a_call_cancelled_again_while_its_hold_is_written_still_leaves_it(gw, monkeypatch):
    """The hold's record waits on another event being written; a second cancel then doesn't drop it."""
    _executor(monkeypatch, 5)
    async with _client(gw) as client:
        await _arm(client)
        _reply_at(gw)
        await _fixed(client)
        await _open(client)
        task = asyncio.create_task(_mcp(gw, "app_lookup"))
        await asyncio.sleep(0.3)
        async with gw._event_lock:  # another event being written
            task.cancel()
            await asyncio.sleep(0.05)
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task
        await asyncio.sleep(0.05)
        await gw._trigger_engine.cancel_scheduled()
    (hold,) = _logged(gw, "fixed_clock_hold")
    assert hold["cancelled"] is True
