"""Work mode (FD-7183) in an always_on run. The task's clock step puts the clock in work mode (sync_env_clock with
``clock_mode: "work"``): frozen, and moved on a minute by the gateway for each tool call the agent makes, so the world
lives through the agent's work and what comes due mid-wake lands then. always_on only reports it, as the gateway's
/clock/state says: each wake records what its work took, the run's record sums it, and the judge reads it. No one but
the agent is charged, inside its turns or out."""

from __future__ import annotations

import asyncio
from types import SimpleNamespace

import pytest

from agent_env.env.gateway.triggers import TriggerEngine
from agent_env.task_step.task_steps import always_on as ao
from agent_env.task_step.task_steps.sync_env_clock import SyncEnvClockTaskStep
from tst.unit.task_step.always_on_harness import ROLE, Rig

pytestmark = pytest.mark.usefixtures("local_stores")


async def _work_mode(monkeypatch, rig: Rig, ctx) -> None:
    """Arm the clock in work mode as the task's clock step does: sync_env_clock with clock_mode "work"."""
    monkeypatch.setattr("agent_env.env.env.Env.get",
                        lambda *a, **k: SimpleNamespace(mcp_server_envs=[], website_envs=[]))
    await SyncEnvClockTaskStep(id="clock", version=1, env_id="world", virtual_time=rig.t0,
                               clock_mode="work").execute(ctx)


async def _work_state(rig: Rig) -> dict:
    async with rig.http() as client:
        return (await client.get("/clock/state")).json()["work"]


@pytest.mark.asyncio
async def test_in_work_mode_each_wake_records_what_the_agents_work_took(monkeypatch, tmp_path):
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
    await _work_mode(monkeypatch, rig, ctx)
    await rig.run(rig.step(settle_timeout_seconds=0.2, max_wakes=2), ctx)

    first, second = rig.events(ctx, "agent_turn_end")
    assert first["work"] == {"calls": 3, "virtual_seconds": 180.0}
    assert first["virtual_seconds"] == 180
    assert second["work"] == {"calls": 0, "virtual_seconds": 0.0}
    record = rig.record(ctx)
    assert record["counts"]["work_clock"] == {"calls": 3, "virtual_seconds": 180.0}
    assert record["settings"]["clock"] == {"envs": [], "work": {"seconds_per_call": 60.0, "envs": ["world"]}}
    # always_on reports work mode and changes nothing of it: the clock is still in it after the run.
    work = await _work_state(rig)
    assert work["on"] is True and work["by_role"] == {ROLE: {"calls": 3, "virtual_seconds": 180.0}}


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
    await _work_mode(monkeypatch, rig, ctx)
    rig.triggers(rig.notify_at("sellout", "PT2M", "Chicago is sold out", channel="Market"))
    await rig.run(rig.step(settle_timeout_seconds=0.2, max_wakes=2), ctx)

    assert status == ["fired"]
    _, alerted = rig.events(ctx, "wake")
    assert "[Mon Nov 9, 9:02 AM EST · Market]" in alerted["parts_text"]
    assert alerted["virtual_time"].startswith("2026-11-09T14:03:00")  # after the turn's three calls


@pytest.mark.asyncio
async def test_no_one_but_the_agent_is_charged_inside_or_outside_its_turns(monkeypatch, tmp_path):
    """A setup step's, a verifier's and a user sim's calls, a contact's (a trigger's executor), and a trigger's own
    tool action, made before the run, during the agent's turn, between its turns and after the run, take no task time;
    the agent's one call takes a minute."""
    others = ("setup", "verifier", "user-sim", "contact-bob")
    turn = {"on": False}
    contact_in_turn: list[bool] = []

    async def agent(n, texts, rig):
        turn["on"] = True
        try:
            if n == 1:
                await rig.call("market_search")  # the agent's own: it fires "echo"
                for role in others:
                    await rig.call("market_search", role=role)
                rig.message("on it")
            else:
                rig.quiet()
            return ""
        finally:
            turn["on"] = False

    async def contact(engine, executor, instruction, context_id):
        await asyncio.sleep(0.05)  # past the end of the agent's turn
        contact_in_turn.append(turn["on"])
        await rig.call("market_search", role=executor["role"])
        return "replied"

    rig = Rig(monkeypatch, tmp_path, agent=agent, answers=({"outcome": "reply", "message": "thanks"},))
    rig.tool("market_search")
    ctx = rig.context()
    await _work_mode(monkeypatch, rig, ctx)
    monkeypatch.setattr(TriggerEngine, "_call_executor", contact)
    rig.triggers({"id": "echo", "when": {"type": "action", "tool": "market_search"},
                  "actions": [{"type": "tool", "tool": "market_search", "args": {}},
                              {"type": "nl", "executor": "bob", "instruction": "reply to the agent"}]},
                 executors={"bob": {"a2a_url": "http://bob.test", "role": "contact-bob"}})
    for role in others:
        await rig.call("market_search", role=role)
    assert rig.now() == rig.t0

    await rig.run(rig.step(settle_timeout_seconds=0.5, max_wakes=2), ctx)
    for _ in range(100):
        if contact_in_turn:
            break
        await asyncio.sleep(0.01)
    for role in others:
        await rig.call("market_search", role=role)

    assert contact_in_turn == [False]
    assert rig.now() == "2026-11-09T14:01:00Z"
    assert (await _work_state(rig))["by_role"] == {ROLE: {"calls": 1, "virtual_seconds": 60.0}}
    first, _ = rig.events(ctx, "agent_turn_end")
    assert first["work"] == {"calls": 1, "virtual_seconds": 60.0}


@pytest.mark.asyncio
async def test_an_agent_whose_role_work_mode_doesnt_charge_is_refused(monkeypatch, tmp_path):
    rig = Rig(monkeypatch, tmp_path)
    ctx = rig.context()
    await _work_mode(monkeypatch, rig, ctx)
    rig.gw._trigger_engine.register({"watch_roles": ["assistant"], "triggers": []})
    with pytest.raises(ValueError, match="work mode.*'default'"):
        await rig.run(rig.step(settle_timeout_seconds=0.2, max_wakes=1), ctx)


@pytest.mark.asyncio
async def test_the_judge_reads_what_each_wakes_work_took(monkeypatch, tmp_path):
    async def agent(n, texts, rig):
        for _ in range(3):
            await rig.call("market_search")
        rig.quiet()
        return ""

    rig = Rig(monkeypatch, tmp_path, agent=agent)
    rig.tool("market_search")
    ctx = rig.context()
    await _work_mode(monkeypatch, rig, ctx)
    await rig.run(rig.step(settle_timeout_seconds=0.2, max_wakes=1), ctx)
    assert "· its work took 3 min of task time" in ao.render_for_judge(rig.record(ctx))


@pytest.mark.asyncio
async def test_each_wake_records_the_agents_output_tokens(monkeypatch, tmp_path):
    rig = Rig(monkeypatch, tmp_path)
    rig.solver_usage = {"tool_call_count": 1, "input_tokens": 900, "output_tokens": 345}
    await rig.arm()
    ctx = await rig.run(rig.step(settle_timeout_seconds=0.2, max_wakes=1))
    (turn,) = rig.events(ctx, "agent_turn_end")
    assert turn["output_tokens"] == 345


@pytest.mark.asyncio
async def test_a_run_without_work_mode_is_as_before(monkeypatch, tmp_path):
    async def agent(n, texts, rig):
        await rig.call("market_search")
        rig.quiet()
        return ""

    rig = Rig(monkeypatch, tmp_path, agent=agent)
    rig.tool("market_search")
    await rig.arm()
    ctx = await rig.run(rig.step(settle_timeout_seconds=0.2, max_wakes=1))
    (turn,) = rig.events(ctx, "agent_turn_end")
    assert "work" not in turn and turn["virtual_seconds"] == 0
    record = rig.record(ctx)
    assert "work_clock" not in record["counts"] and record["settings"]["clock"] == {"envs": []}
    assert "its work took" not in ao.render_for_judge(record)
    assert rig.now() == rig.t0


def test_always_on_takes_no_work_setting_of_its_own(monkeypatch, tmp_path):
    """Work mode is the clock step's to choose; always_on has no field for it."""
    with pytest.raises(TypeError):
        Rig(monkeypatch, tmp_path).step(work_clock={"seconds_per_call": 60})
