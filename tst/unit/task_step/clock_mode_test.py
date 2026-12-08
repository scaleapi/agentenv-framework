"""The clock setup steps' ``clock_mode`` (FD-7183): ``"fixed"`` arms the clock frozen (rate 0) and turns on the
gateway's fixed mode, where each tool call the agent makes inside a work window moves task time on by a charge (60 s
by default, or the step's fixed_time_increment_on_tool_call_seconds), so a frozen world still lives through the agent's
work. sync_env_clock and set_env_clock_rate both take it, and prompt_agent opens the window around the agent's turns,
each driving a real in-process gateway here. Without clock_mode, every step does exactly what it did before."""
from __future__ import annotations

import json
from types import SimpleNamespace

import httpx
import pytest
from a2a.types import TaskState

from agent_env.env.env import DeployedGatewayEnv
from agent_env.env.gateway import gateway as gw_mod
from agent_env.env.gateway.constants import AGENT_ENV_ROLE_HEADER, EXT_STEP_URI, WELL_KNOWN_PATH
from agent_env.env.gateway.gateway import Gateway
from agent_env.task_step.context import (
    INFRA_ERROR,
    AgentTurnInfraError,
    DeployedAgent,
    PromptResponse,
    StepContextError,
    TaskStepContext,
)
from agent_env.task_step.task_steps import prompt_agent as pa_mod
from agent_env.task_step.task_steps.clock_mode import WorkWindowError
from agent_env.task_step.task_steps.mcp_cli_builder.codegen import DEFAULT_CLI_ROLE
from agent_env.task_step.task_steps.prompt_agent import PromptAgentTaskStep
from agent_env.task_step.task_steps.set_env_clock_rate import SetEnvClockRateTaskStep
from agent_env.task_step.task_steps.sync_env_clock import SyncEnvClockTaskStep
from agent_env.task_step.task_steps.verifiers.agent_prompt_response_verifier import (
    AgentPromptResponseVerifierTaskStep,
)
from agent_env.task_step.task_steps.verifiers.rubrics_verifier import RubricsVerifierTaskStep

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

    async def deployed(self, card: dict | None = None, env_id: str = "e1") -> DeployedGatewayEnv:
        if card is None:
            card = json.loads((await self.gw._serve_env_card()).body)
        return DeployedGatewayEnv(env_id=env_id, env_version=1, gateway_url=GATEWAY, mcp_url=f"{GATEWAY}/mcp",
                                  sandbox_id="sb-1", environment_card_url=f"{GATEWAY}{WELL_KNOWN_PATH}",
                                  environment_card=card, metadata={"deploy_step_id": "deploy"})

    async def context(self, card: dict | None = None) -> TaskStepContext:
        return TaskStepContext(deployed_envs=[await self.deployed(card)])

    async def state(self) -> dict:
        async with self.http() as client:
            return (await client.get("/clock/state")).json()

    async def call(self, tool: str = "lookup", role: str | None = None) -> None:
        """A tool call through the gateway's /step as ``role``, or with no role header (the default role)."""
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
async def test_sync_env_clock_in_fixed_mode_arms_frozen_then_turns_fixed_on(world):
    context = await world.context()

    await _sync(clock_mode="fixed").execute(context)

    assert world.clock_calls() == [
        ("PUT", "/clock/set-time", {"virtual_time": T0, "virtual_seconds_per_real_second": 0}),
        ("GET", "/clock/state", None),
        ("PUT", "/clock/fixed", {"on": True, "seconds_per_tool_call": 60}),  # the default charge
    ]
    state = await world.state()
    assert state["virtual_seconds_per_real_second"] == 0
    assert state["fixed"]["on"] is True and state["fixed"]["seconds_per_call"] == 60
    record = context.metadata["clock_configurations"][0]
    assert record["clock_mode"] == "fixed" and record["virtual_seconds_per_real_second"] == 0
    assert record["fixed_time_increment_on_tool_call_seconds"] == 60
    assert record["fixed"]["on"] is True and record["deploy_step_id"] == "deploy"

    await world.call()  # no agent's turn has opened a work window yet: setup's calls take no time
    assert (await world.state())["virtual_time"] == T0


@pytest.mark.asyncio
async def test_sync_env_clock_fixed_mode_takes_an_explicit_rate_of_zero(world):
    step = _sync(clock_mode="fixed", virtual_seconds_per_real_second=0)
    await step.execute(await world.context())
    assert (await world.state())["fixed"]["on"] is True


@pytest.mark.parametrize("rate", [1, 1.0, 0.5, 3600])
def test_sync_env_clock_refuses_fixed_mode_with_a_running_rate(rate):
    with pytest.raises(ValueError, match="clock_mode 'fixed'.*rate 0"):
        _sync(clock_mode="fixed", virtual_seconds_per_real_second=rate)


@pytest.mark.parametrize("mode", ["work", "Fixed", "real", "frozen", "", 1, True])
def test_sync_env_clock_refuses_an_unknown_clock_mode(mode):
    with pytest.raises(ValueError, match="clock_mode"):
        _sync(clock_mode=mode)


def test_sync_env_clock_fixed_mode_round_trips_and_a_plain_step_has_no_clock_mode():
    d = _sync(clock_mode="fixed").to_dict()
    assert d["clock_mode"] == "fixed" and d["virtual_seconds_per_real_second"] == 0
    again = SyncEnvClockTaskStep.from_dict(d)
    assert (again.clock_mode, again.virtual_seconds_per_real_second) == ("fixed", 0)
    # A task JSON that names the mode and leaves the rate out is armed frozen.
    bare = {k: v for k, v in d.items() if k != "virtual_seconds_per_real_second"}
    assert SyncEnvClockTaskStep.from_dict(bare).virtual_seconds_per_real_second == 0


@pytest.mark.asyncio
@pytest.mark.parametrize("missing", [("fixed", "open_work_window", "close_work_window"),
                                     ("open_work_window", "close_work_window")])
async def test_sync_env_clock_fixed_mode_on_a_gateway_without_fixed_fails_before_arming(world, missing):
    card = _card_without(json.loads((await world.gw._serve_env_card()).body), *missing)

    with pytest.raises(StepContextError, match="clock_mode 'fixed'"):
        await _sync(clock_mode="fixed").execute(await world.context(card))
    assert world.clock_calls() == []
    assert (await world.state())["armed"] is False


def _card_without(card: dict, *methods: str) -> dict:
    """``card`` with its clock/v1 offering none of ``methods``: a gateway image from before them."""
    for ext in card["capabilities"]["extensions"]:
        for method in methods:
            (ext.get("params") or {}).get("methods", {}).pop(method, None)
    return card


# ---- set_env_clock_rate ---------------------------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_set_env_clock_rate_in_fixed_mode_freezes_the_clock_then_turns_fixed_on(world):
    await _sync(virtual_seconds_per_real_second=0).execute(await world.context())  # armed frozen during setup
    world.forget()
    context = await world.context()

    await _rate(clock_mode="fixed").execute(context)

    assert world.clock_calls() == [
        ("PUT", "/clock/set-rate", {"virtual_seconds_per_real_second": 0}),
        ("PUT", "/clock/fixed", {"on": True, "seconds_per_tool_call": 60}),
    ]
    assert (await world.state())["fixed"]["on"] is True
    record = context.metadata["clock_configurations"][0]
    assert (record["clock_mode"], record["deploy_step_id"]) == ("fixed", "deploy")
    assert record["fixed_time_increment_on_tool_call_seconds"] == 60
    await world.call()
    assert (await world.state())["virtual_time"] == T0


@pytest.mark.parametrize("rate", [1, 0.25, 86400])
def test_set_env_clock_rate_refuses_fixed_mode_with_a_running_rate(rate):
    with pytest.raises(ValueError, match="clock_mode 'fixed'.*rate 0"):
        _rate(rate, clock_mode="fixed")


def test_set_env_clock_rate_needs_a_rate_or_fixed_mode():
    with pytest.raises(ValueError, match="virtual_seconds_per_real_second"):
        _rate()
    assert _rate(clock_mode="fixed").virtual_seconds_per_real_second == 0
    d = _rate(clock_mode="fixed").to_dict()
    assert d["clock_mode"] == "fixed"
    assert SetEnvClockRateTaskStep.from_dict({k: v for k, v in d.items()
                                              if k != "virtual_seconds_per_real_second"}).clock_mode == "fixed"


@pytest.mark.asyncio
async def test_set_env_clock_rate_to_zero_ends_fixed_mode_and_the_agents_window(world, monkeypatch):
    """A plain rate of 0 leaves fixed mode, the agent's open window with it."""
    context = await world.context()
    await _sync(clock_mode="fixed").execute(context)
    async with world.http() as client:
        await client.put("/clock/fixed/window", json={"window": "turn", "roles": ["solver"]})
    await world.call(role="solver")
    assert (await world.state())["virtual_time"] == "2026-11-09T14:01:00Z"

    await _rate(0).execute(context)

    state = await world.state()
    assert state["fixed"]["on"] is False and state["fixed"]["windows"] == []
    await world.call(role="solver")
    assert (await world.state())["virtual_time"] == state["virtual_time"]


# ---- the charge per call: fixed_time_increment_on_tool_call_seconds -------------------------------------------------

INCREMENT = "fixed_time_increment_on_tool_call_seconds"


def _clock_step(kind: str, **kw):
    return _sync(**kw) if kind == "sync" else _rate(**kw)


@pytest.mark.parametrize("kind", ["sync", "rate"])
def test_the_charge_per_call_defaults_to_60_and_is_left_out_of_the_step_json_unset(kind):
    step = _clock_step(kind, clock_mode="fixed")
    assert getattr(step, INCREMENT) is None
    assert INCREMENT not in step.to_dict()
    assert getattr(type(step).from_dict(step.to_dict()), INCREMENT) is None


@pytest.mark.parametrize("kind", ["sync", "rate"])
@pytest.mark.parametrize("seconds", [15, 0.5, 86400])
def test_a_charge_per_call_the_task_sets_is_in_the_step_json_and_round_trips(kind, seconds):
    d = _clock_step(kind, clock_mode="fixed", **{INCREMENT: seconds}).to_dict()
    assert d[INCREMENT] == seconds
    again = type(_clock_step(kind, clock_mode="fixed")).from_dict(d)
    assert getattr(again, INCREMENT) == seconds and again.to_dict() == d


@pytest.mark.parametrize("kind", ["sync", "rate"])
def test_a_charge_per_call_without_fixed_mode_is_refused_at_load(kind):
    rate = {} if kind == "sync" else {"virtual_seconds_per_real_second": 0}
    with pytest.raises(ValueError, match=f"{INCREMENT}.*clock_mode 'fixed'"):
        _clock_step(kind, **rate, **{INCREMENT: 15})
    d = _clock_step(kind, **rate).to_dict()
    with pytest.raises(ValueError, match=INCREMENT):
        type(_clock_step(kind, **rate)).from_dict({**d, INCREMENT: 15})


@pytest.mark.parametrize("kind", ["sync", "rate"])
@pytest.mark.parametrize("seconds", [
    True, False, float("nan"), float("inf"), float("-inf"), 0, 0.0, -1, -0.5, "60", [60], {"s": 60}, 86400.001, 1e9, 10**400,
], ids=lambda v: repr(v)[:20])
def test_a_charge_per_call_the_gateway_would_refuse_is_refused_at_load(kind, seconds):
    with pytest.raises(ValueError, match=INCREMENT):
        _clock_step(kind, clock_mode="fixed", **{INCREMENT: seconds})


@pytest.mark.asyncio
@pytest.mark.parametrize("kind", ["sync", "rate"])
async def test_the_clock_step_sends_the_charge_the_task_set_and_the_gateway_charges_it(world, kind):
    context = await world.context()
    if kind == "rate":
        await _sync(virtual_seconds_per_real_second=0).execute(context)  # armed frozen during setup
        world.forget()

    await _clock_step(kind, clock_mode="fixed", **{INCREMENT: 15}).execute(context)

    assert world.clock_calls()[-1] == ("PUT", "/clock/fixed", {"on": True, "seconds_per_tool_call": 15})
    assert (await world.state())["fixed"]["seconds_per_call"] == 15
    record = context.metadata["clock_configurations"][-1]
    assert (record["clock_mode"], record[INCREMENT]) == ("fixed", 15)
    async with world.http() as client:
        await client.put("/clock/fixed/window", json={"window": "turn", "roles": ["solver"]})
    await world.call(role="solver")
    await world.call(role="solver")
    assert (await world.state())["virtual_time"] == "2026-11-09T14:00:30Z"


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
async def test_without_clock_mode_the_steps_work_against_a_gateway_without_fixed(world):
    """A gateway image from before fixed mode: the plain steps never ask for it."""
    card = _card_without(json.loads((await world.gw._serve_env_card()).body), "fixed", "open_work_window",
                         "close_work_window")
    context = await world.context(card)
    await _sync(virtual_seconds_per_real_second=0).execute(context)
    await _rate(0).execute(context)
    assert [p for _, p, _ in world.clock_calls()] == ["/clock/set-time", "/clock/state", "/clock/set-rate"]
    assert "clock_mode" not in context.metadata["clock_configurations"][1]


@pytest.mark.asyncio
async def test_without_clock_mode_agent_calls_move_no_time(world):
    await _sync(virtual_seconds_per_real_second=0).execute(await world.context())
    for _ in range(3):
        await world.call()
    state = await world.state()
    assert state["virtual_time"] == T0
    assert state["fixed"]["on"] is False and state["fixed"]["calls"] == 0


@pytest.mark.asyncio
async def test_a_plain_re_arm_leaves_fixed_mode(world):
    """A later sync_env_clock without clock_mode arms the clock as it always has: fixed mode doesn't outlive it."""
    await _sync(clock_mode="fixed").execute(await world.context())
    await _sync(virtual_seconds_per_real_second=0).execute(await world.context())
    assert (await world.state())["fixed"]["on"] is False
    await world.call()
    assert (await world.state())["virtual_time"] == T0


# ---- prompt_agent: the agent's work window ---------------------------------------------------------------------------

SOLVER = "http://solver.test"


def _agent(monkeypatch, world: World, turn) -> list[str]:
    """The agent prompt_agent prompts: each turn runs ``turn()`` (its tool calls on the gateway) and ends completed.
    The texts it was sent are returned."""
    sent: list[str] = []

    async def post_agent_config(url, fields, headers=None):
        return None

    async def send(url, parts, message_id, context_id, timeout):
        sent.append(" ".join(p.get("text", "") for p in parts))
        return f"task-{message_id}", None

    async def poll(url, task_id, timeout, interval, **_):
        await turn()
        return {"status": {"state": TaskState.completed, "message": {"parts": [{"kind": "text", "text": "done"}]}}}

    monkeypatch.setattr(pa_mod.protocol, "post_agent_config", post_agent_config)
    monkeypatch.setattr(pa_mod.protocol, "send_a2a_message", send)
    monkeypatch.setattr(pa_mod.protocol, "poll_a2a_task", poll)
    return sent


def _prompt(step_id: str = "solve", **kw) -> PromptAgentTaskStep:
    return PromptAgentTaskStep(id=step_id, version=None, prompt="sort the order out", agent_name="solver",
                               max_conversation_turns=1, poll_interval_seconds=0, **kw)


def _with_agent(context: TaskStepContext, role: str | None = "solver") -> TaskStepContext:
    context.deployed_agents.append(DeployedAgent(agent_name="solver", api_url=SOLVER, a2a_url=SOLVER, a2a_card={},
                                                 role=role))
    return context


async def _collect(deployed) -> None:
    """A read through step/v1 exactly as collect_artifacts makes it: DeployedEnv.invoke, no role header."""
    data = await deployed.invoke(EXT_STEP_URI, "step", {"action": "call_tool", "tool_name": "lookup", "arguments": {}},
                                 timeout=600)
    assert not data.get("isError"), data


@pytest.mark.asyncio
@pytest.mark.usefixtures("local_stores")
async def test_prompt_agent_charges_the_agent_in_its_window_and_not_the_harness_before_or_after(world, monkeypatch):
    async def turn():
        await world.call(role="solver")
        await world.call(role="solver")
        await world.call()  # a user sim or a setup script with no role, mid-turn: not the agent

    _agent(monkeypatch, world, turn)
    context = _with_agent(await world.context())
    await _sync(clock_mode="fixed").execute(context)
    deployed = context.deployed_envs[0]
    await _collect(deployed)  # a run_code setup script's read, before the agent starts
    world.forget()

    await _prompt().execute(context)

    windows = [(m, b) for m, p, b in world.clock_calls() if p == "/clock/fixed/window"]
    assert [m for m, _ in windows] == ["PUT", "DELETE"]
    opened = windows[0][1]
    assert opened["roles"] == ["solver"] and windows[1][1] == {"window": opened["window"]}
    state = await world.state()
    assert state["virtual_time"] == "2026-11-09T14:02:00Z"
    assert state["fixed"]["windows"] == [] and state["fixed"]["by_role"] == {
        "solver": {"calls": 2, "virtual_seconds": 120.0}}
    (record,) = context.metadata["work_windows"]
    assert record == {"step_id": "solve", "env_id": "e1", "window": opened["window"], "roles": ["solver"],
                      "calls": 2, "virtual_seconds": 120.0}

    for _ in range(3):  # the verifier's and collect_artifacts' reads, after the agent
        await _collect(deployed)
    assert (await world.state())["virtual_time"] == "2026-11-09T14:02:00Z"


@pytest.mark.asyncio
@pytest.mark.usefixtures("local_stores")
async def test_prompt_agent_closes_its_window_when_the_agent_fails(world, monkeypatch):
    async def turn():
        await world.call()  # an agent with no role sends no role header
        raise RuntimeError("the agent's sandbox died")

    _agent(monkeypatch, world, turn)
    context = _with_agent(await world.context(), role=None)  # an agent with no role of its own: the default one
    await _sync(clock_mode="fixed").execute(context)

    with pytest.raises(RuntimeError, match="sandbox died"):
        await _prompt().execute(context)
    state = await world.state()
    assert state["fixed"]["windows"] == []
    assert state["fixed"]["by_role"] == {"default": {"calls": 1, "virtual_seconds": 60.0}}
    await world.call()
    assert (await world.state())["virtual_time"] == "2026-11-09T14:01:00Z"


@pytest.mark.asyncio
@pytest.mark.usefixtures("local_stores")
async def test_prompt_agent_without_fixed_mode_opens_no_window(world, monkeypatch):
    async def turn():
        await world.call(role="solver")

    _agent(monkeypatch, world, turn)
    context = _with_agent(await world.context())
    await _sync(virtual_seconds_per_real_second=0).execute(context)
    world.forget()
    await _prompt().execute(context)
    assert not [p for _, p, _ in world.clock_calls() if p.startswith("/clock/fixed")]
    assert "work_windows" not in context.metadata


@pytest.mark.asyncio
@pytest.mark.usefixtures("local_stores")
async def test_prompt_agent_after_fixed_mode_was_ended_opens_no_window(world, monkeypatch):
    """A later plain clock step ended fixed mode: the latest step on each env decides."""
    async def turn():
        await world.call(role="solver")

    _agent(monkeypatch, world, turn)
    context = _with_agent(await world.context())
    await _sync(clock_mode="fixed").execute(context)
    await _rate(0).execute(context)
    world.forget()
    await _prompt().execute(context)
    assert not [p for _, p, _ in world.clock_calls() if p.startswith("/clock/fixed")]


@pytest.mark.asyncio
@pytest.mark.usefixtures("local_stores")
async def test_prompt_agent_refuses_more_than_one_env_in_fixed_mode(world, monkeypatch):
    """Two clocks charged for the same calls would drift apart, and their summed totals would match neither."""
    sent = _agent(monkeypatch, world, lambda: None)
    context = _with_agent(await world.context())
    context.deployed_envs.append(await world.deployed(env_id="e2"))
    await _sync(clock_mode="fixed").execute(context)
    await SyncEnvClockTaskStep(id="clock-2", version=1, env_id="e2", virtual_time=T0, depends_on=[],
                               clock_mode="fixed").execute(context)
    world.forget()

    with pytest.raises(StepContextError, match="fixed mode.*e1.*e2"):
        await _prompt().execute(context)
    assert sent == [] and not [p for _, p, _ in world.clock_calls() if p.startswith("/clock/fixed")]


@pytest.mark.asyncio
@pytest.mark.usefixtures("local_stores")
async def test_prompt_agent_opens_the_window_on_the_deployment_in_fixed_mode_only(world, monkeypatch):
    """An env deployed twice: the clock step's deployment is in fixed mode, the other one isn't."""
    async def turn():
        await world.call(role="solver")

    _agent(monkeypatch, world, turn)
    context = _with_agent(await world.context())
    other = await world.deployed()
    other.metadata = {"deploy_step_id": "deploy-b"}
    context.deployed_envs.append(other)
    await _sync(clock_mode="fixed", env_step_id="deploy").execute(context)
    world.forget()

    await _prompt().execute(context)

    assert [m for m, p, _ in world.clock_calls() if p == "/clock/fixed/window"] == ["PUT", "DELETE"]
    (record,) = context.metadata["work_windows"]
    assert (record["env_id"], record["calls"]) == ("e1", 1)


@pytest.mark.asyncio
@pytest.mark.usefixtures("local_stores")
async def test_prompt_agent_runs_without_a_window_when_fixed_mode_ended_outside_the_steps(world, monkeypatch):
    """Fixed mode turned off at the gateway behind the clock steps' backs (a restarted gateway, say): the window is
    refused (409), which is logged, and the agent still runs."""
    async def turn():
        await world.call(role="solver")

    sent = _agent(monkeypatch, world, turn)
    context = _with_agent(await world.context())
    await _sync(clock_mode="fixed").execute(context)
    async with world.http() as client:
        await client.put("/clock/fixed", json={"on": False})

    await _prompt().execute(context)

    assert sent and "work_windows" not in context.metadata
    assert (await world.state())["virtual_time"] == T0


def _close_fails(monkeypatch) -> list[str]:
    """The gateway unreachable for the window's close: each try is returned."""
    tries: list[str] = []
    real = DeployedGatewayEnv.invoke

    async def invoke(self, uri, method, params=None, **kw):
        if method == "close_work_window":
            tries.append(method)
            raise httpx.ConnectError("the gateway is gone")
        return await real(self, uri, method, params, **kw)
    monkeypatch.setattr(DeployedGatewayEnv, "invoke", invoke)
    return tries


@pytest.mark.asyncio
@pytest.mark.usefixtures("local_stores")
async def test_prompt_agent_fails_as_infra_when_its_window_cant_be_closed(world, monkeypatch):
    """A window left open would charge the verifier's and collect_artifacts' reads: the step fails closed."""
    async def turn():
        await world.call(role="solver")

    _agent(monkeypatch, world, turn)
    context = _with_agent(await world.context())
    await _sync(clock_mode="fixed").execute(context)
    tries = _close_fails(monkeypatch)

    with pytest.raises(WorkWindowError, match="closing the agent's work window") as failed:
        await _prompt().execute(context)
    assert isinstance(failed.value, AgentTurnInfraError) and tries == ["close_work_window"] * 2
    assert "work_windows" not in context.metadata


@pytest.mark.asyncio
@pytest.mark.usefixtures("local_stores")
async def test_prompt_agent_whose_window_cant_be_closed_is_left_ungraded_by_its_verifiers(world, monkeypatch):
    """A task that goes on past the failed step (fail_task_on_error off) reaches its verifiers: the response the agent
    gave is saved as an infrastructure failure (error_type infra_error, error_code agent_env.work_window_failed), the
    gateway's failure, not the agent's, so a verifier leaves the run ungraded rather than scoring it 0."""
    async def turn():
        await world.call(role="solver")

    _agent(monkeypatch, world, turn)
    context = _with_agent(await world.context())
    await _sync(clock_mode="fixed").execute(context)
    _close_fails(monkeypatch)

    with pytest.raises(WorkWindowError):
        await _prompt().execute(context)
    [response] = context.prompt_responses
    assert (response.response, response.error_type, response.error_code) == (
        "done", INFRA_ERROR, "agent_env.work_window_failed")
    assert "closing the agent's work window" in response.error_message
    verifier = AgentPromptResponseVerifierTaskStep("check", None, prompt_id=response.prompt_id, verifier_id="words",
                                                   criteria=[{"type": "response_contains", "needles": ["done"]}])
    await verifier.execute(context)
    checked = context.metadata["verifications"]["words"]
    assert (checked["score"], checked["results"]) == (None, []) and "work_window" in checked["skipped"]
    assert context.metadata["grades"]["check"]["verifier_status"] == "skipped"


@pytest.mark.asyncio
@pytest.mark.parametrize("error_code,ungraded", [("agent_env.work_window_failed", True), ("psi.gateway", False)],
                         ids=["its window failed", "another infra error"])
async def test_a_prompt_agent_response_whose_window_failed_is_left_ungraded_and_another_infra_error_scores_0(
        error_code, ungraded):
    """Only a prompt_agent response saved as its agent's work window failing is left ungraded, by the response check
    and the judge alike; any other infra_error a prompt_agent turn ended on still scores 0 unchecked (a prompt_error
    row), as it always has."""
    def context() -> TaskStepContext:
        return TaskStepContext(prompt_responses=[PromptResponse(
            prompt_id="p1", response="done", prompt_text="do it", step_id="solve", error_type=INFRA_ERROR,
            error_code=error_code, error_message="the gateway failed")])

    checked_ctx = context()
    await AgentPromptResponseVerifierTaskStep("check", None, prompt_id="p1", verifier_id="words", criteria=[
        {"type": "response_contains", "needles": ["done"]}]).execute(checked_ctx)
    judged_ctx = context()
    judge = RubricsVerifierTaskStep(id="judge", version=1, prompt_id="p1", verifier_id="vt", use_agent_judge=False,
                                    use_trajectory=False, criteria=[{"id": "done", "title": "Did it", "check": "done"}])
    await judge.execute(judged_ctx)

    for entry in (checked_ctx.metadata["verifications"]["words"], judged_ctx.metadata["verifications"]["vt"]):
        if ungraded:
            assert (entry["score"], entry["results"]) == (None, []) and error_code in entry["skipped"]
        else:
            assert entry["score"] == 0 and [r["id"] for r in entry["results"]] == ["prompt_error"]


@pytest.mark.asyncio
@pytest.mark.usefixtures("local_stores")
async def test_prompt_agent_keeps_the_agents_own_error_when_its_window_cant_be_closed_either(world, monkeypatch):
    async def turn():
        await world.call(role="solver")
        raise RuntimeError("the agent's sandbox died")

    _agent(monkeypatch, world, turn)
    context = _with_agent(await world.context())
    await _sync(clock_mode="fixed").execute(context)
    _close_fails(monkeypatch)

    with pytest.raises(RuntimeError, match="sandbox died") as failed:
        await _prompt().execute(context)
    assert not isinstance(failed.value, WorkWindowError)
    assert any("closing the agent's work window" in note for note in failed.value.__notes__)


@pytest.mark.asyncio
@pytest.mark.usefixtures("local_stores")
async def test_prompt_agent_fails_as_infra_before_the_agent_starts_when_its_window_cant_be_opened(world, monkeypatch):
    async def turn():
        await world.call(role="solver")

    sent = _agent(monkeypatch, world, turn)
    context = _with_agent(await world.context())
    await _sync(clock_mode="fixed").execute(context)
    real = DeployedGatewayEnv.invoke

    async def invoke(self, uri, method, params=None, **kw):
        if method == "open_work_window":
            raise httpx.ConnectError("the gateway is gone")
        return await real(self, uri, method, params, **kw)
    monkeypatch.setattr(DeployedGatewayEnv, "invoke", invoke)

    with pytest.raises(WorkWindowError, match="opening the agent's work window"):
        await _prompt().execute(context)
    assert sent == []


# ---- a role-less agent's CLI ----------------------------------------------------------------------------------------

@pytest.mark.asyncio
@pytest.mark.usefixtures("local_stores")
async def test_prompt_agent_charges_a_role_less_agents_cli_calls_in_its_window(world, monkeypatch):
    """An agent deployed with no role sends its MCP calls with no role header (the default role), and the generated MCP
    CLI, which deploy_agent gives no AGENT_ENV_ROLE then, sends its own default role, ``cli``: the window names both."""
    async def turn():
        await world.call(role=DEFAULT_CLI_ROLE)
        await world.call()

    _agent(monkeypatch, world, turn)
    context = _with_agent(await world.context(), role=None)
    await _sync(clock_mode="fixed").execute(context)
    world.forget()

    await _prompt().execute(context)

    opened = next(b for m, p, b in world.clock_calls() if (m, p) == ("PUT", "/clock/fixed/window"))
    assert opened["roles"] == ["default", DEFAULT_CLI_ROLE]
    state = await world.state()
    assert state["virtual_time"] == "2026-11-09T14:02:00Z"
    assert state["fixed"]["by_role"] == {DEFAULT_CLI_ROLE: {"calls": 1, "virtual_seconds": 60.0},
                                         "default": {"calls": 1, "virtual_seconds": 60.0}}
    await world.call(role=DEFAULT_CLI_ROLE)  # after the agent's window: free
    assert (await world.state())["virtual_time"] == "2026-11-09T14:02:00Z"


# ---- windows left open ----------------------------------------------------------------------------------------------

def _flaky(monkeypatch, method: str, *, reaches: bool) -> dict:
    """``method`` fails while ``flaky["on"]``: its answer lost on the way back (``reaches``: the gateway did it), or the
    gateway gone (it never got it). Each try is counted in ``flaky["tries"]``."""
    flaky = {"on": True, "tries": 0}
    real = DeployedGatewayEnv.invoke

    async def invoke(self, uri, called, params=None, **kw):
        if called == method and flaky["on"]:
            flaky["tries"] += 1
            if reaches:
                await real(self, uri, called, params, **kw)
            raise httpx.ReadError("the answer was lost" if reaches else "the gateway is gone")
        return await real(self, uri, called, params, **kw)
    monkeypatch.setattr(DeployedGatewayEnv, "invoke", invoke)
    return flaky


def _window_calls(world: World) -> list[tuple[str, str]]:
    return [(m, b["window"]) for m, p, b in world.clock_calls() if p == "/clock/fixed/window"]


async def _role_less_run(world: World, monkeypatch) -> tuple[TaskStepContext, list[str]]:
    """A role-less agent, whose window names the default role a verifier's header-less reads have too, in fixed mode;
    each of its turns makes one call. The context and the texts the agent was sent."""
    async def turn():
        await world.call()

    sent = _agent(monkeypatch, world, turn)
    context = _with_agent(await world.context(), role=None)
    await _sync(clock_mode="fixed").execute(context)
    return context, sent


@pytest.mark.asyncio
@pytest.mark.usefixtures("local_stores")
async def test_prompt_agent_closes_a_window_whose_open_lost_its_answer(world, monkeypatch):
    """The gateway opened the window, but its answer never came back: the step fails as infra before the agent starts,
    and closes the window first, so it charges no one after it (a verifier's header-less reads)."""
    context, sent = await _role_less_run(world, monkeypatch)
    _flaky(monkeypatch, "open_work_window", reaches=True)

    with pytest.raises(WorkWindowError, match="opening the agent's work window"):
        await _prompt().execute(context)

    assert sent == []
    assert (await world.state())["fixed"]["windows"] == []
    await _collect(context.deployed_envs[0])
    assert (await world.state())["virtual_time"] == T0


@pytest.mark.asyncio
@pytest.mark.usefixtures("local_stores")
async def test_a_window_a_failed_step_left_open_is_closed_before_the_next_step_opens_its_own(world, monkeypatch):
    """The step's close failed twice, the gateway unreachable then, so its window may still be open; the task goes on
    (fail_task_on_error off) to another prompt_agent step once the gateway is back, which closes it before opening its
    own, so it charges nothing after, the verifier's header-less reads included."""
    context, _ = await _role_less_run(world, monkeypatch)
    gone = _flaky(monkeypatch, "close_work_window", reaches=False)
    with pytest.raises(WorkWindowError, match="closing the agent's work window"):
        await _prompt().execute(context)
    (left,) = (await world.state())["fixed"]["windows"]
    gone["on"] = False
    world.forget()

    await _prompt("solve-2").execute(context)

    (_, closed_first), (_, opened), (_, closed) = _window_calls(world)
    assert closed_first == left["window"] and opened == closed != left["window"]
    assert [m for m, _ in _window_calls(world)] == ["DELETE", "PUT", "DELETE"]
    assert (await world.state())["fixed"]["windows"] == []
    await _collect(context.deployed_envs[0])
    assert (await world.state())["virtual_time"] == "2026-11-09T14:02:00Z"  # the two agent calls, nothing else


@pytest.mark.asyncio
@pytest.mark.usefixtures("local_stores")
async def test_a_retry_closes_the_window_its_failed_attempt_left_open_with_the_attempts_record_gone(world, monkeypatch):
    """A retry of the step (retry_config) runs on a context rolled back to before it, and a worker that died took the
    failed attempt's context with it: what the attempt recorded is gone, but the gateway still shows the window it
    opened, under the step's id, and the retry closes it before opening its own."""
    context, _ = await _role_less_run(world, monkeypatch)
    gone = _flaky(monkeypatch, "close_work_window", reaches=False)
    with pytest.raises(WorkWindowError):
        await _prompt().execute(context)
    (left,) = (await world.state())["fixed"]["windows"]
    gone["on"] = False
    retry = _with_agent(await world.context(), role=None)  # rolled back: what the clock step wrote, nothing after
    retry.metadata["clock_configurations"] = context.metadata["clock_configurations"]
    world.forget()

    await _prompt().execute(retry)

    assert [m for m, _ in _window_calls(world)] == ["DELETE", "PUT", "DELETE"]
    assert _window_calls(world)[0][1] == left["window"]
    assert (await world.state())["fixed"]["windows"] == []
    await _collect(retry.deployed_envs[0])
    assert (await world.state())["virtual_time"] == "2026-11-09T14:02:00Z"


@pytest.mark.asyncio
@pytest.mark.usefixtures("local_stores")
async def test_a_window_left_open_that_still_cant_be_closed_keeps_the_next_agent_from_starting(world, monkeypatch):
    """Fails closed: a window left open that can't be closed now either would go on charging beside the next one."""
    context, sent = await _role_less_run(world, monkeypatch)
    _flaky(monkeypatch, "close_work_window", reaches=False)
    with pytest.raises(WorkWindowError):
        await _prompt().execute(context)
    (left,) = (await world.state())["fixed"]["windows"]
    before = list(sent)
    world.forget()

    with pytest.raises(WorkWindowError, match="left open"):
        await _prompt("solve-2").execute(context)

    assert sent == before
    assert not [m for m, _ in _window_calls(world) if m == "PUT"]
    assert (await world.state())["fixed"]["windows"] == [left]
