"""The clock setup steps' ``clock_mode`` (FD-7183): ``"work"`` arms the clock frozen (rate 0) and turns on the
gateway's work mode, where each tool call the agent makes moves task time on by a fixed charge, so a frozen world
still lives through the agent's work. sync_env_clock and set_env_clock_rate both take it, each driving a real
in-process gateway here. Without clock_mode, either step does exactly what it did before."""
from __future__ import annotations

import json
from types import SimpleNamespace

import httpx
import pytest

from agent_env.env.env import DeployedGatewayEnv
from agent_env.env.gateway import gateway as gw_mod
from agent_env.env.gateway.constants import AGENT_ENV_ROLE_HEADER, WELL_KNOWN_PATH
from agent_env.env.gateway.gateway import Gateway
from agent_env.task_step.context import StepContextError, TaskStepContext
from agent_env.task_step.task_steps.set_env_clock_rate import SetEnvClockRateTaskStep
from agent_env.task_step.task_steps.sync_env_clock import SyncEnvClockTaskStep

T0 = "2026-11-09T14:00:00Z"
GATEWAY = "http://gateway.test"


class _Recording(httpx.AsyncBaseTransport):
    """The gateway's own ASGI app behind a transport that records each request: (method, path, JSON body or None)."""

    def __init__(self, app) -> None:
        self.inner = httpx.ASGITransport(app=app)
        self.sent: list[tuple[str, str, object]] = []

    async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
        body = request.content
        self.sent.append((request.method, request.url.path, json.loads(body) if body else None))
        return await self.inner.handle_async_request(request)


class World:
    """A real gateway, the deploy record a task holds for it, and a native tool for the agent to call."""

    def __init__(self, monkeypatch, tmp_path) -> None:
        monkeypatch.setattr(gw_mod, "GATEWAY_TRAJECTORY_FILE", str(tmp_path / "trajectory.jsonl"))
        self.gw = Gateway(host="127.0.0.1", port=0, server_name="AgentEnvGateway", internal_mcp_servers=[])
        self.gw._tools_discovered = True

        def lookup() -> str:
            return "found"
        self.gw._mcp.add_tool(lookup, name="lookup", description="lookup, for the test")
        self.transport = _Recording(self.gw._mcp.streamable_http_app())
        real = httpx.AsyncClient
        monkeypatch.setattr(httpx, "AsyncClient", lambda *a, **kw: real(*a, **{**kw, "transport": self.transport}))
        self.http = lambda: real(transport=self.transport, base_url=GATEWAY)
        # The env's definition names no servers, so the step syncs none.
        monkeypatch.setattr("agent_env.env.env.Env.get",
                            lambda *a, **k: SimpleNamespace(mcp_server_envs=[], website_envs=[]))

    async def deployed(self, card: dict | None = None) -> DeployedGatewayEnv:
        if card is None:
            card = json.loads((await self.gw._serve_env_card()).body)
        return DeployedGatewayEnv(env_id="e1", env_version=1, gateway_url=GATEWAY, mcp_url=f"{GATEWAY}/mcp",
                                  sandbox_id="sb-1", environment_card_url=f"{GATEWAY}{WELL_KNOWN_PATH}",
                                  environment_card=card)

    async def context(self, card: dict | None = None) -> TaskStepContext:
        return TaskStepContext(deployed_envs=[await self.deployed(card)])

    async def state(self) -> dict:
        async with self.http() as client:
            return (await client.get("/clock/state")).json()

    async def call(self, tool: str = "lookup", role: str | None = None) -> None:
        """A tool call through the gateway's /step, as the agent (no role header: the default role) or ``role``."""
        async with self.http() as client:
            r = await client.post("/step", json={"action": "call_tool", "tool_name": tool, "arguments": {}},
                                  headers={AGENT_ENV_ROLE_HEADER: role} if role else {})
            r.raise_for_status()

    def clock_calls(self) -> list[tuple[str, str, object]]:
        return [(m, p, b) for m, p, b in self.transport.sent if p.startswith("/clock/")]

    def forget(self) -> None:
        self.transport.sent.clear()


@pytest.fixture
def world(monkeypatch, tmp_path) -> World:
    return World(monkeypatch, tmp_path)


def _sync(**kw) -> SyncEnvClockTaskStep:
    return SyncEnvClockTaskStep(id="clock", version=1, env_id="e1", virtual_time=T0, depends_on=[], **kw)


def _rate(rate=None, **kw) -> SetEnvClockRateTaskStep:
    if rate is not None:
        kw["virtual_seconds_per_real_second"] = rate
    return SetEnvClockRateTaskStep(id="clock-rate", version=1, env_id="e1", depends_on=[], **kw)


# ---- sync_env_clock -------------------------------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_sync_env_clock_in_work_mode_arms_frozen_then_turns_work_on(world):
    context = await world.context()

    await _sync(clock_mode="work").execute(context)

    assert world.clock_calls() == [
        ("PUT", "/clock/set-time", {"virtual_time": T0, "virtual_seconds_per_real_second": 0}),
        ("GET", "/clock/state", None),
        ("PUT", "/clock/work", {"on": True}),
    ]
    state = await world.state()
    assert state["virtual_seconds_per_real_second"] == 0
    assert state["work"]["on"] is True and state["work"]["seconds_per_call"] == 60
    record = context.metadata["clock_configurations"][0]
    assert record["clock_mode"] == "work" and record["virtual_seconds_per_real_second"] == 0

    await world.call()
    assert (await world.state())["virtual_time"] == "2026-11-09T14:01:00Z"


@pytest.mark.asyncio
async def test_sync_env_clock_work_mode_takes_an_explicit_rate_of_zero(world):
    step = _sync(clock_mode="work", virtual_seconds_per_real_second=0)
    await step.execute(await world.context())
    assert (await world.state())["work"]["on"] is True


@pytest.mark.parametrize("rate", [1, 1.0, 0.5, 3600])
def test_sync_env_clock_refuses_work_mode_with_a_running_rate(rate):
    with pytest.raises(ValueError, match="clock_mode 'work'.*rate 0"):
        _sync(clock_mode="work", virtual_seconds_per_real_second=rate)


@pytest.mark.parametrize("mode", ["Work", "real", "frozen", "", 1, True])
def test_sync_env_clock_refuses_an_unknown_clock_mode(mode):
    with pytest.raises(ValueError, match="clock_mode"):
        _sync(clock_mode=mode)


def test_sync_env_clock_work_mode_round_trips_and_a_plain_step_has_no_clock_mode():
    d = _sync(clock_mode="work").to_dict()
    assert d["clock_mode"] == "work" and d["virtual_seconds_per_real_second"] == 0
    again = SyncEnvClockTaskStep.from_dict(d)
    assert (again.clock_mode, again.virtual_seconds_per_real_second) == ("work", 0)
    # A task JSON that names the mode and leaves the rate out is armed frozen.
    bare = {k: v for k, v in d.items() if k != "virtual_seconds_per_real_second"}
    assert SyncEnvClockTaskStep.from_dict(bare).virtual_seconds_per_real_second == 0


@pytest.mark.asyncio
async def test_sync_env_clock_work_mode_on_a_gateway_without_work_fails_before_arming(world):
    card = json.loads((await world.gw._serve_env_card()).body)
    for ext in card["capabilities"]["extensions"]:
        (ext.get("params") or {}).get("methods", {}).pop("work", None)  # a gateway image from before work mode

    with pytest.raises(StepContextError, match="work"):
        await _sync(clock_mode="work").execute(await world.context(card))
    assert world.clock_calls() == []
    assert (await world.state())["armed"] is False


# ---- set_env_clock_rate ---------------------------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_set_env_clock_rate_in_work_mode_freezes_the_clock_then_turns_work_on(world):
    await _sync(virtual_seconds_per_real_second=0).execute(await world.context())  # armed frozen during setup
    world.forget()
    context = await world.context()

    await _rate(clock_mode="work").execute(context)

    assert world.clock_calls() == [
        ("PUT", "/clock/set-rate", {"virtual_seconds_per_real_second": 0}),
        ("PUT", "/clock/work", {"on": True}),
    ]
    assert (await world.state())["work"]["on"] is True
    assert context.metadata["clock_configurations"][0]["clock_mode"] == "work"
    await world.call()
    assert (await world.state())["virtual_time"] == "2026-11-09T14:01:00Z"


@pytest.mark.parametrize("rate", [1, 0.25, 86400])
def test_set_env_clock_rate_refuses_work_mode_with_a_running_rate(rate):
    with pytest.raises(ValueError, match="clock_mode 'work'.*rate 0"):
        _rate(rate, clock_mode="work")


def test_set_env_clock_rate_needs_a_rate_or_work_mode():
    with pytest.raises(ValueError, match="virtual_seconds_per_real_second"):
        _rate()
    assert _rate(clock_mode="work").virtual_seconds_per_real_second == 0
    d = _rate(clock_mode="work").to_dict()
    assert d["clock_mode"] == "work"
    assert SetEnvClockRateTaskStep.from_dict({k: v for k, v in d.items()
                                              if k != "virtual_seconds_per_real_second"}).clock_mode == "work"


@pytest.mark.asyncio
async def test_set_env_clock_rate_to_zero_after_the_agent_ends_work_mode(world):
    """The usual stop after the agent's last prompt_agent: a plain rate of 0 leaves work mode, so the harness's own
    calls after it (verifiers, collecting artifacts) move nothing."""
    await _sync(clock_mode="work").execute(await world.context())
    await world.call()

    await _rate(0).execute(await world.context())

    state = await world.state()
    assert state["work"]["on"] is False
    await world.call()
    assert (await world.state())["virtual_time"] == state["virtual_time"]


# ---- no clock_mode: exactly as before -------------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_without_clock_mode_the_steps_send_what_they_always_sent(world):
    sync, rate = _sync(), _rate(0)
    assert "clock_mode" not in sync.to_dict() and "clock_mode" not in rate.to_dict()
    assert sync.to_dict()["virtual_seconds_per_real_second"] == 1.0
    assert SyncEnvClockTaskStep.from_dict(sync.to_dict()).to_dict() == sync.to_dict()
    assert SetEnvClockRateTaskStep.from_dict(rate.to_dict()).to_dict() == rate.to_dict()

    context = await world.context()
    await _sync(virtual_seconds_per_real_second=0).execute(context)
    await rate.execute(context)

    assert world.clock_calls() == [
        ("PUT", "/clock/set-time", {"virtual_time": T0, "virtual_seconds_per_real_second": 0}),
        ("GET", "/clock/state", None),
        ("PUT", "/clock/set-rate", {"virtual_seconds_per_real_second": 0}),
    ]
    assert [set(c) for c in context.metadata["clock_configurations"]] == [
        {"step_id", "env_id", "deploy_step_id", "virtual_time", "virtual_seconds_per_real_second", "env_get_time_url",
         "synced", "skipped", "agents", "require_agent_clock", "agent_clock"},
        {"step_id", "env_id", "virtual_seconds_per_real_second", "virtual_time"},
    ]


@pytest.mark.asyncio
async def test_without_clock_mode_agent_calls_move_no_time(world):
    await _sync(virtual_seconds_per_real_second=0).execute(await world.context())
    for _ in range(3):
        await world.call()
    state = await world.state()
    assert state["virtual_time"] == T0
    assert state["work"]["on"] is False and state["work"]["calls"] == 0


@pytest.mark.asyncio
async def test_a_plain_re_arm_leaves_work_mode(world):
    """A later sync_env_clock without clock_mode arms the clock as it always has: work mode doesn't outlive it."""
    await _sync(clock_mode="work").execute(await world.context())
    await _sync(virtual_seconds_per_real_second=0).execute(await world.context())
    assert (await world.state())["work"]["on"] is False
    await world.call()
    assert (await world.state())["virtual_time"] == T0
