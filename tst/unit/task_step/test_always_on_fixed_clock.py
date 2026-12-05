"""Fixed mode (FD-7183) in an always_on run. The task's clock step puts the clock in fixed mode (sync_env_clock with
``clock_mode: "fixed"``): frozen, and moved on a minute (the default charge) by the gateway for each tool call the agent
makes inside a work window, so the world lives through the agent's work and what comes due mid-wake lands then.
always_on opens the window for the agent's role around each turn, nudges included, and closes it at the turn's end: each
wake records what its work took, the run's record sums it, and the judge reads it. No one but the agent is charged,
inside its turns or out."""

from __future__ import annotations

import asyncio
from types import SimpleNamespace

import httpx
import pytest

from agent_env.env.env import DeployedGatewayEnv
from agent_env.env.gateway.constants import EXT_CLOCK_URI, GATEWAY_EXTENSIONS, WELL_KNOWN_PATH
from agent_env.env.gateway.triggers import TriggerEngine
from agent_env.task_step.context import INFRA_ERROR, AgentTurnInfraError
from agent_env.task_step.task_steps import always_on as ao
from agent_env.task_step.task_steps import clock_mode
from agent_env.task_step.task_steps.clock_mode import WorkWindowError
from agent_env.task_step.task_steps.mcp_cli_builder.codegen import DEFAULT_CLI_ROLE
from agent_env.task_step.task_steps.sync_env_clock import SyncEnvClockTaskStep
from agent_env.task_step.task_steps.verifiers.agent_prompt_response_verifier import (
    AgentPromptResponseVerifierTaskStep,
)
from tst.unit.task_step.always_on_harness import GATEWAY, ROLE, Rig

pytestmark = pytest.mark.usefixtures("local_stores")


async def _fixed_mode(monkeypatch, rig: Rig, ctx, **kw) -> None:
    """Arm the clock in fixed mode as the task's clock step does: sync_env_clock with clock_mode "fixed"."""
    monkeypatch.setattr("agent_env.env.env.Env.get",
                        lambda *a, **k: SimpleNamespace(mcp_server_envs=[], website_envs=[]))
    await SyncEnvClockTaskStep(id="clock", version=1, env_id="world", virtual_time=rig.t0,
                               clock_mode="fixed", **kw).execute(ctx)


async def _fixed_state(rig: Rig) -> dict:
    async with rig.http() as client:
        return (await client.get("/clock/state")).json()["fixed"]


async def _header_less(rig: Rig, tool: str) -> None:
    """A /step call_tool with no AgentEnv-Role header, as collect_artifacts, a run_code script and a verifier make it."""
    async with rig.http() as client:
        r = await client.post("/step", json={"action": "call_tool", "tool_name": tool, "arguments": {}})
        r.raise_for_status()


@pytest.mark.asyncio
async def test_in_fixed_mode_each_wake_records_what_the_agents_work_took(monkeypatch, tmp_path):
    async def agent(n, texts, rig):
        if n == 1:
            for _ in range(3):
                await rig.call("market_search")
            rig.message("Chicago is still open; holding two seats")
        else:
            rig.quiet()
        return ""

    rig = Rig(monkeypatch, tmp_path, agent=agent, answers=({"outcome": "reply", "message": "great"},))
    rig.tool("market_search", "Chicago: 2 left")
    ctx = rig.context()
    await _fixed_mode(monkeypatch, rig, ctx)
    await rig.run(rig.step(settle_timeout_seconds=0.2, max_wakes=2), ctx)

    first, second = rig.events(ctx, "agent_turn_end")
    assert first["work"] == {"calls": 3, "virtual_seconds": 180.0}
    assert first["virtual_seconds"] == 180
    assert second["work"] == {"calls": 0, "virtual_seconds": 0.0}
    record = rig.record(ctx)
    assert record["counts"]["fixed_clock"] == {"calls": 3, "virtual_seconds": 180.0}
    assert record["settings"]["clock"] == {"envs": [], "fixed": {"seconds_per_call": 60.0, "envs": ["world"]}}
    # always_on changes nothing of fixed mode: the clock is still in it after the run, every window closed.
    fixed = await _fixed_state(rig)
    assert fixed["on"] is True and fixed["windows"] == []
    assert fixed["by_role"] == {ROLE: {"calls": 3, "virtual_seconds": 180.0}}


@pytest.mark.asyncio
async def test_a_charge_per_call_the_task_sets_is_what_each_wakes_work_takes_and_what_the_record_names(monkeypatch,
                                                                                                      tmp_path):
    async def agent(n, texts, rig):
        for _ in range(3):
            await rig.call("market_search")
        rig.quiet()
        return ""

    rig = Rig(monkeypatch, tmp_path, agent=agent)
    rig.tool("market_search", "Chicago: 2 left")
    ctx = rig.context()
    await _fixed_mode(monkeypatch, rig, ctx, fixed_time_increment_on_tool_call_seconds=15)
    await rig.run(rig.step(settle_timeout_seconds=0.2, max_wakes=1), ctx)

    (turn,) = rig.events(ctx, "agent_turn_end")
    assert turn["work"] == {"calls": 3, "virtual_seconds": 45.0}
    record = rig.record(ctx)
    assert record["counts"]["fixed_clock"] == {"calls": 3, "virtual_seconds": 45.0}
    assert record["settings"]["clock"]["fixed"] == {"seconds_per_call": 15.0, "envs": ["world"]}


@pytest.mark.asyncio
async def test_what_comes_due_mid_wake_lands_before_the_agents_next_call(monkeypatch, tmp_path):
    status: list[str] = []

    async def agent(n, texts, rig):
        if n == 1:
            await rig.call("market_search")
            await rig.call("market_search")  # 9:02, when Chicago sells out
            status.append(next(t["status"] for t in rig.gw._trigger_engine.state()["triggers"]
                               if t["id"] == "sellout"))
            await rig.call("market_search")
        rig.quiet()
        return ""

    rig = Rig(monkeypatch, tmp_path, agent=agent)
    rig.tool("market_search")
    ctx = rig.context()
    await _fixed_mode(monkeypatch, rig, ctx)
    rig.triggers(rig.notify_at("sellout", "PT2M", "Chicago is sold out", channel="Market"))
    await rig.run(rig.step(settle_timeout_seconds=0.2, max_wakes=2), ctx)

    assert status == ["fired"]
    _, alerted = rig.events(ctx, "wake")
    assert "[Mon Nov 9, 9:02 AM EST · Market]" in alerted["parts_text"]
    assert alerted["virtual_time"].startswith("2026-11-09T14:03:00")  # after the turn's three calls


@pytest.mark.asyncio
async def test_no_one_but_the_agent_is_charged_inside_or_outside_its_turns(monkeypatch, tmp_path):
    """A setup script's and a verifier's reads (no role header) before and after the run, a user sim's and a contact's
    calls during the agent's turn and after it, and a trigger's own tool action take no task time; the agent's one call
    takes a minute. (This agent is on the default role, which a call with no role header resolves to, so a header-less
    call inside its turn would be its own: prompt_agent's test has an agent on a role of its own for that case.)"""
    turn = {"on": False}
    turn_over = asyncio.Event()
    contact_in_turn: list[bool] = []

    async def agent(n, texts, rig):
        turn["on"] = True
        try:
            if n == 1:
                await rig.call("market_search")  # the agent's own: it fires "echo"
                for role in ("user-sim", "contact-bob"):
                    await rig.call("market_search", role=role)
                await rig.call("get_time")  # free, so not held: bob's reply to it comes after the turn
                rig.message("on it")
            else:
                rig.quiet()
            return ""
        finally:
            turn["on"] = False
            turn_over.set()

    async def contact(engine, executor, instruction, context_id):
        if instruction == "reply after the turn":
            await turn_over.wait()
            contact_in_turn.append(turn["on"])
        await rig.call("market_search", role=executor["role"])
        return "replied"

    rig = Rig(monkeypatch, tmp_path, agent=agent, answers=({"outcome": "reply", "message": "thanks"},))
    rig.tool("market_search")
    ctx = rig.context()
    await _fixed_mode(monkeypatch, rig, ctx)
    monkeypatch.setattr(TriggerEngine, "_call_executor", contact)
    rig.triggers({"id": "echo", "when": {"type": "action", "tool": "market_search"},
                  "actions": [{"type": "tool", "tool": "market_search", "args": {}},
                              {"type": "nl", "executor": "bob", "instruction": "reply to the agent"}]},
                 {"id": "later", "when": {"type": "action", "tool": "get_time"},
                  "actions": [{"type": "nl", "executor": "bob", "instruction": "reply after the turn"}]},
                 executors={"bob": {"a2a_url": "http://bob.test", "role": "contact-bob"}})
    await _header_less(rig, "market_search")
    assert rig.now() == rig.t0

    await rig.run(rig.step(settle_timeout_seconds=0.5, max_wakes=2), ctx)
    await _header_less(rig, "market_search")

    assert contact_in_turn == [False]
    assert rig.now() == "2026-11-09T14:01:00Z"
    assert (await _fixed_state(rig))["by_role"] == {ROLE: {"calls": 1, "virtual_seconds": 60.0}}
    first, _ = rig.events(ctx, "agent_turn_end")
    assert first["work"] == {"calls": 1, "virtual_seconds": 60.0}


@pytest.mark.asyncio
async def test_an_agent_on_a_role_no_trigger_watches_is_charged_in_its_turns(monkeypatch, tmp_path):
    async def agent(n, texts, rig):
        await rig.call("market_search")
        rig.quiet()
        return ""

    rig = Rig(monkeypatch, tmp_path, agent=agent)
    rig.tool("market_search")
    ctx = rig.context()
    await _fixed_mode(monkeypatch, rig, ctx)
    rig.gw._trigger_engine.register({"watch_roles": ["assistant"], "triggers": []})
    await rig.run(rig.step(settle_timeout_seconds=0.2, max_wakes=1), ctx)
    assert rig.now() == "2026-11-09T14:01:00Z"
    (turn,) = rig.events(ctx, "agent_turn_end")
    assert turn["work"] == {"calls": 1, "virtual_seconds": 60.0}


@pytest.mark.asyncio
async def test_stay_quiet_is_free_and_message_user_is_charged_through_the_agents_tools(monkeypatch, tmp_path):
    async def agent(n, texts, rig):
        if n == 1:
            await rig.call("message_user", {"text": "Chicago has 2 seats"})
        else:
            await rig.call("stay_quiet")
        return ""

    rig = Rig(monkeypatch, tmp_path, agent=agent, answers=({"outcome": "reply", "message": "great"},))
    ctx = rig.context()
    await _fixed_mode(monkeypatch, rig, ctx)
    await rig.run(rig.step(settle_timeout_seconds=0.2, max_wakes=2), ctx)
    first, second = rig.events(ctx, "agent_turn_end")
    assert (first["work"], second["work"]) == ({"calls": 1, "virtual_seconds": 60.0},
                                               {"calls": 0, "virtual_seconds": 0.0})


@pytest.mark.asyncio
async def test_always_on_refuses_more_than_one_env_in_fixed_mode(monkeypatch, tmp_path):
    """Two clocks charged for the same calls would drift apart, and the summed totals would match neither."""
    rig = Rig(monkeypatch, tmp_path)
    ctx = rig.context()
    await _fixed_mode(monkeypatch, rig, ctx)
    ctx.deployed_envs.append(DeployedGatewayEnv(
        env_id="world-2", env_version=1, gateway_url=GATEWAY, mcp_url="", sandbox_id="sb-2",
        environment_card_url=f"{GATEWAY}{WELL_KNOWN_PATH}",
        environment_card={"capabilities": {"extensions": list(GATEWAY_EXTENSIONS)}},
        metadata={"deploy_step_id": "deploy-2"}))
    with pytest.raises(ValueError, match="fixed mode.*world.*world-2"):
        await rig.run(rig.step(settle_timeout_seconds=0.2, max_wakes=1), ctx)
    assert (await _fixed_state(rig))["windows"] == []


@pytest.mark.asyncio
async def test_fixed_mode_ended_mid_run_is_logged_not_read_as_no_work(monkeypatch, tmp_path):
    async def agent(n, texts, rig):
        await rig.call("market_search")
        if n == 1:  # a hook, say, sets the rate during the turn
            async with rig.http() as client:
                await client.put("/clock/set-rate", json={"virtual_seconds_per_real_second": 0})
            rig.message("checked")
        else:
            rig.quiet()
        return ""

    rig = Rig(monkeypatch, tmp_path, agent=agent, answers=({"outcome": "reply", "message": "ok"},))
    rig.tool("market_search")
    ctx = rig.context()
    await _fixed_mode(monkeypatch, rig, ctx)
    await rig.run(rig.step(settle_timeout_seconds=0.2, max_wakes=2), ctx)
    (off,) = rig.events(ctx, "fixed_mode_off")
    assert off["env_id"] == "world" and off["wake"] == 1
    first, second = rig.events(ctx, "agent_turn_end")
    assert first["work"] == {"calls": 1, "virtual_seconds": 60.0}
    assert "work" not in second  # nothing to read once fixed mode is off
    assert rig.now() == "2026-11-09T14:01:00Z"


@pytest.mark.asyncio
async def test_a_window_that_cant_be_closed_ends_the_run_as_an_infra_error(monkeypatch, tmp_path):
    """Closing the turn's window is tried twice, 10 s each at most, so a struggling gateway can't stall the turn's
    cleanup; a window still open would charge calls made after the turn, so the run fails rather than go on."""
    async def agent(n, texts, rig):
        await rig.call("market_search")
        rig.message("Chicago has 2 seats")
        return ""

    rig = Rig(monkeypatch, tmp_path, agent=agent, answers=({"outcome": "reply", "message": "great"},))
    rig.tool("market_search")
    ctx = rig.context()
    await _fixed_mode(monkeypatch, rig, ctx)
    tries: list[int] = []

    class Struggling:
        env_id = "world"

        async def invoke(self, uri, method, params=None, *, timeout):
            tries.append(timeout)
            raise httpx.ConnectError("the gateway is struggling")
    real_call = ao._call

    async def call(env, uri, method, params=None, **kw):
        return await real_call(Struggling() if method == "close_work_window" else env, uri, method, params, **kw)
    monkeypatch.setattr(ao, "_call", call)
    with pytest.raises(WorkWindowError, match="closing the agent's work window") as failed:
        await rig.run(rig.step(settle_timeout_seconds=0.2, max_wakes=2), ctx)
    assert isinstance(failed.value, AgentTurnInfraError)
    assert tries == [10, 10]
    assert len(rig.events(ctx, "wake")) == 1  # no second wake on a window left open
    (error,) = rig.events(ctx, "error")
    assert "WorkWindowError" in error["error"]


@pytest.mark.asyncio
@pytest.mark.parametrize("method", ["open_work_window", "close_work_window"])
async def test_a_window_that_fails_leaves_the_run_an_infra_failure_its_verifiers_leave_ungraded(monkeypatch, tmp_path,
                                                                                               method):
    """A task that goes on past the failed step (fail_task_on_error off) reaches its verifiers: a window that couldn't
    be opened or closed is the gateway's failure, not the agent's, so the run is recorded as an infrastructure failure
    (agent_turn_infra_error, its response's error_type infra_error) and each verifier leaves it ungraded."""
    async def agent(n, texts, rig):
        await rig.call("market_search")
        rig.message("Chicago has 2 seats")
        return ""

    rig = Rig(monkeypatch, tmp_path, agent=agent, answers=({"outcome": "reply", "message": "great"},))
    rig.tool("market_search")
    ctx = rig.context()
    await _fixed_mode(monkeypatch, rig, ctx)

    class Struggling:
        env_id = "world"

        async def invoke(self, uri, method, params=None, *, timeout):
            raise httpx.ConnectError("the gateway is struggling")
    real_call = ao._call

    async def call(env, uri, called, params=None, **kw):
        return await real_call(Struggling() if called == method else env, uri, called, params, **kw)
    monkeypatch.setattr(ao, "_call", call)
    monkeypatch.setattr(ao, "CALL_RETRY_MAX_SLEEP_SECONDS", 0)  # an open is retried as any call is: no need to wait
    step = rig.step(settle_timeout_seconds=0.2, max_wakes=2)
    with pytest.raises(WorkWindowError):
        await rig.run(step, ctx)

    record = rig.record(ctx)
    assert (record["end_reason"], record["error_type"], record["error_code"]) == (
        ao.AGENT_TURN_INFRA_ERROR, INFRA_ERROR, "agent_env.work_window_failed")
    assert "work window" in record["error"]
    assert ao.ended_on_infra_failure(ctx.metadata, step.id)
    [response] = ctx.prompt_responses
    assert (response.error_type, response.error_code) == (INFRA_ERROR, "agent_env.work_window_failed")
    verifier = AgentPromptResponseVerifierTaskStep("check", None, prompt_id="ask", verifier_id="words", criteria=[
        {"type": "response_contains", "needles": ["Chicago"]}])
    await verifier.execute(ctx)
    checked = ctx.metadata["verifications"]["words"]
    assert (checked["score"], checked["results"]) == (None, []) and "work_window" in checked["skipped"]


@pytest.mark.asyncio
async def test_fixed_mode_ended_between_turns_is_found_at_the_next_window_at_once(monkeypatch, tmp_path):
    """The gateway's refusal of the next turn's window (409) is its answer, not a failure to retry."""
    async def agent(n, texts, rig):
        await rig.call("market_search")
        if n == 1:
            rig.message("checked")
        else:
            rig.quiet()
        return ""

    rig = Rig(monkeypatch, tmp_path, agent=agent, answers=({"outcome": "reply", "message": "ok"},))
    rig.tool("market_search")
    ctx = rig.context()
    await _fixed_mode(monkeypatch, rig, ctx)
    real_call = ao._call

    async def call(env, uri, method, params=None, **kw):
        answer = await real_call(env, uri, method, params, **kw)
        if method == "close_work_window":  # behind the step's back, after the turn
            async with rig.http() as client:
                await client.put("/clock/fixed", json={"on": False})
        return answer
    monkeypatch.setattr(ao, "_call", call)
    started = asyncio.get_running_loop().time()
    await rig.run(rig.step(settle_timeout_seconds=0.2, max_wakes=2), ctx)
    assert asyncio.get_running_loop().time() - started < 5
    (off,) = rig.events(ctx, "fixed_mode_off")
    assert off["wake"] == 2
    first, second = rig.events(ctx, "agent_turn_end")
    assert first["work"] == {"calls": 1, "virtual_seconds": 60.0} and "work" not in second


@pytest.mark.asyncio
async def test_the_judge_reads_what_each_wakes_work_took_its_nudge_included(monkeypatch, tmp_path):
    async def agent(n, texts, rig):
        if n == 1:
            await rig.call("market_search")
            return "I looked it up."  # neither message_user nor stay_quiet: a nudge follows
        if n == 2:  # the nudge
            for _ in range(4):
                await rig.call("market_search")
            rig.message("Chicago has 2 seats")
            return ""
        rig.quiet()
        return ""

    rig = Rig(monkeypatch, tmp_path, agent=agent, answers=({"outcome": "no_reply", "message": ""},))
    rig.tool("market_search")
    ctx = rig.context()
    await _fixed_mode(monkeypatch, rig, ctx)
    await rig.run(rig.step(settle_timeout_seconds=0.2, max_wakes=1), ctx)
    record = rig.record(ctx)
    assert record["counts"]["fixed_clock"] == {"calls": 5, "virtual_seconds": 300.0}
    (nudge,) = rig.events(ctx, "nudge")
    assert nudge["work"] == {"calls": 4, "virtual_seconds": 240.0}
    assert "· its work took 5 min of task time" in ao.render_for_judge(record)


@pytest.mark.asyncio
async def test_each_wake_records_the_agents_output_tokens(monkeypatch, tmp_path):
    rig = Rig(monkeypatch, tmp_path)
    rig.solver_usage = {"tool_call_count": 1, "input_tokens": 900, "output_tokens": 345}
    await rig.arm()
    ctx = await rig.run(rig.step(settle_timeout_seconds=0.2, max_wakes=1))
    (turn,) = rig.events(ctx, "agent_turn_end")
    assert turn["output_tokens"] == 345


@pytest.mark.asyncio
async def test_a_run_without_fixed_mode_is_as_before(monkeypatch, tmp_path):
    async def agent(n, texts, rig):
        await rig.call("market_search")
        rig.quiet()
        return ""

    rig = Rig(monkeypatch, tmp_path, agent=agent)
    rig.tool("market_search")
    await rig.arm()
    opened: list = []
    real_call = ao._call

    async def call(env, uri, method, params=None, **kw):
        if method in ("open_work_window", "close_work_window"):
            opened.append(method)
        return await real_call(env, uri, method, params, **kw)
    monkeypatch.setattr(ao, "_call", call)
    ctx = await rig.run(rig.step(settle_timeout_seconds=0.2, max_wakes=1))
    (turn,) = rig.events(ctx, "agent_turn_end")
    assert "work" not in turn and turn["virtual_seconds"] == 0
    record = rig.record(ctx)
    assert "fixed_clock" not in record["counts"] and record["settings"]["clock"] == {"envs": []}
    assert "its work took" not in ao.render_for_judge(record)
    assert rig.now() == rig.t0 and opened == []


@pytest.mark.asyncio
async def test_a_gateway_whose_clock_state_has_no_fixed_block_runs_as_before(monkeypatch, tmp_path):
    """A gateway image from before fixed mode: /clock/state says nothing of it."""
    async def agent(n, texts, rig):
        await rig.call("market_search")
        rig.quiet()
        return ""

    rig = Rig(monkeypatch, tmp_path, agent=agent)
    rig.tool("market_search")
    await rig.arm()
    real_call = ao._call

    async def call(env, uri, method, params=None, **kw):
        answer = await real_call(env, uri, method, params, **kw)
        if uri == EXT_CLOCK_URI and method == "state":
            answer = {k: v for k, v in answer.items() if k != "fixed"}
        return answer
    monkeypatch.setattr(ao, "_call", call)
    ctx = await rig.run(rig.step(settle_timeout_seconds=0.2, max_wakes=1))
    (turn,) = rig.events(ctx, "agent_turn_end")
    assert "work" not in turn
    assert "fixed_clock" not in rig.record(ctx)["counts"]


@pytest.mark.asyncio
async def test_a_role_less_agents_cli_calls_are_charged_in_its_turns(monkeypatch, tmp_path):
    """The rig's agent has no role: its MCP calls are the default role's, and the generated MCP CLI, which deploy_agent
    gives no AGENT_ENV_ROLE then, sends its own default role, ``cli``. Each turn's window names both."""
    async def agent(n, texts, rig):
        await rig.call("market_search", role=DEFAULT_CLI_ROLE)
        await rig.call("market_search")
        rig.quiet()
        return ""

    rig = Rig(monkeypatch, tmp_path, agent=agent)
    rig.tool("market_search")
    ctx = rig.context()
    await _fixed_mode(monkeypatch, rig, ctx)
    await rig.run(rig.step(settle_timeout_seconds=0.2, max_wakes=1), ctx)
    (turn,) = rig.events(ctx, "agent_turn_end")
    assert turn["work"] == {"calls": 2, "virtual_seconds": 120.0}
    assert (await _fixed_state(rig))["by_role"] == {DEFAULT_CLI_ROLE: {"calls": 1, "virtual_seconds": 60.0},
                                                    ROLE: {"calls": 1, "virtual_seconds": 60.0}}


@pytest.mark.asyncio
async def test_a_window_whose_open_lost_its_answer_is_closed_and_the_run_is_an_infra_failure(monkeypatch, tmp_path):
    """The gateway opened the turn's window, but its answer never came back: the run ends as an infrastructure failure,
    and the window is closed first, so it charges no one after the run (a verifier's header-less reads)."""
    rig = Rig(monkeypatch, tmp_path)
    rig.tool("market_search")
    ctx = rig.context()
    await _fixed_mode(monkeypatch, rig, ctx)
    real_call = ao._call

    async def call(env, uri, method, params=None, **kw):
        if method == "open_work_window":
            await env.invoke(uri, method, params, timeout=60)
            raise httpx.ReadError("the answer was lost")
        return await real_call(env, uri, method, params, **kw)
    monkeypatch.setattr(ao, "_call", call)
    step = rig.step(settle_timeout_seconds=0.2, max_wakes=1)

    with pytest.raises(WorkWindowError, match="opening the agent's work window"):
        await rig.run(step, ctx)

    assert rig.sent == []
    assert rig.record(ctx)["end_reason"] == ao.AGENT_TURN_INFRA_ERROR
    assert (await _fixed_state(rig))["windows"] == []
    await _header_less(rig, "market_search")
    assert (await _fixed_state(rig))["by_role"] == {}


@pytest.mark.asyncio
async def test_a_cancelled_turn_whose_window_cant_be_closed_leaves_the_run_an_infra_failure(monkeypatch, tmp_path):
    """The run is cancelled mid-turn and the turn's window can't be closed: the run stays cancelled, but it is recorded
    as an infrastructure failure, as a window that can't be closed is otherwise, so its verifiers leave it ungraded."""
    async def agent(n, texts, rig):
        await rig.call("market_search")
        raise asyncio.CancelledError()

    rig = Rig(monkeypatch, tmp_path, agent=agent)
    rig.tool("market_search")
    ctx = rig.context()
    await _fixed_mode(monkeypatch, rig, ctx)

    class Struggling:
        env_id = "world"

        async def invoke(self, uri, method, params=None, *, timeout):
            raise httpx.ConnectError("the gateway is struggling")
    real_call = ao._call

    async def call(env, uri, method, params=None, **kw):
        return await real_call(Struggling() if method == "close_work_window" else env, uri, method, params, **kw)
    monkeypatch.setattr(ao, "_call", call)
    step = rig.step(settle_timeout_seconds=0.2, max_wakes=2)

    with pytest.raises(asyncio.CancelledError) as cancelled:
        await rig.run(step, ctx)

    assert any("closing the agent's work window" in note for note in cancelled.value.__notes__)
    record = rig.record(ctx)
    assert (record["end_reason"], record["error_type"], record["error_code"]) == (
        ao.AGENT_TURN_INFRA_ERROR, INFRA_ERROR, "agent_env.work_window_failed")
    assert ao.ended_on_infra_failure(ctx.metadata, step.id)
    [response] = ctx.prompt_responses
    assert (response.error_type, response.error_code) == (INFRA_ERROR, "agent_env.work_window_failed")


@pytest.mark.asyncio
@pytest.mark.parametrize("left_by", ["an earlier step", "an earlier attempt of this step"])
async def test_a_window_left_open_before_the_run_is_closed_before_its_first_turn(monkeypatch, tmp_path, left_by):
    """A window an earlier step couldn't close (its record in the run's metadata), or one an earlier attempt of this
    step left open (its record gone with a retry's rollback or a dead worker, but the gateway shows it under the
    step's id), is closed before the run's first window opens, so it charges no one during the run or after it."""
    rig = Rig(monkeypatch, tmp_path)
    rig.tool("market_search")
    ctx = rig.context()
    await _fixed_mode(monkeypatch, rig, ctx)
    window = "solve:0123456789ab" if left_by == "an earlier step" else "week:wake-1:0123abcd"
    async with rig.http() as client:
        r = await client.put("/clock/fixed/window", json={"window": window, "roles": [ROLE]})
        r.raise_for_status()
    if left_by == "an earlier step":
        clock_mode.record_left_open(ctx, "solve", ctx.deployed_envs[0], window, "the gateway was gone")

    await rig.run(rig.step(settle_timeout_seconds=0.2, max_wakes=1), ctx)

    assert (await _fixed_state(rig))["windows"] == []
    assert not ctx.metadata.get(clock_mode.LEFT_OPEN_KEY)
    await _header_less(rig, "market_search")
    assert (await _fixed_state(rig))["by_role"] == {}
