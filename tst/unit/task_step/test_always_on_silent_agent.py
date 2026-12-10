"""An agent whose sandbox stops answering during a turn: the run ends as an infrastructure error, graded by none,
however the turn ended: given up on mid-turn, or out of time while its last request to the agent went unanswered
(agent-env's limit for the turn, or the step's own cut-off past it), wake or nudge, with continue_after_wake_limit
on or off. Never agent_turn_timeout, which is the model's failure and judged. An agent that answers again in time
to confirm the stop was only out of reach for a moment: its wake is cut off at the time limit as any other.

The PSI runs psi-ts-sc-trail-picture-book-qwtmhood, psi-ts-ag-folded-map-close-or47sehb,
psi-ts-ag-camping-log-uivpfdt0 and psi-ts-rw-xmas-tickets-ip20z69m ended agent_turn_timeout with
"agent turn timed out after 3600s: The agent on sandbox ... stopped answering: 3 polls in a row over 113s got no
reply (last: ConnectTimeout)", from always_on code older than its unreachable rule; the first tests pin that end."""

from __future__ import annotations

import asyncio

import pytest

from agent_env.task_step.context import AgentTurnInfraError
from agent_env.task_step.task_steps import always_on as ao
from tst.unit.task_step.always_on_harness import Rig, Slow

pytestmark = pytest.mark.usefixtures("local_stores")

SANDBOX = "sb-solver"
GONE = (f"The agent on sandbox {SANDBOX} stopped answering: 3 requests in a row over 113s got no reply "
        "(last: ConnectTimeout)")


@pytest.fixture(autouse=True)
def _quick(monkeypatch):
    monkeypatch.setattr(ao, "TURN_GRACE_SECONDS", 0)  # the step gives up on a turn at its time limit itself
    monkeypatch.setattr(ao, "CUT_OFF_GRACE_SECONDS", 0)
    monkeypatch.setattr(ao, "STOP_TURN_SECONDS", 0.3)


def _on_a_sandbox(rig: Rig):
    ctx = rig.context()
    ctx.deployed_agents[0].sandbox_id = SANDBOX  # the solver
    return ctx


async def _run(rig: Rig, ctx=None, **settings):
    """The run, an alert waking the agent again after its first wake."""
    ctx = ctx or _on_a_sandbox(rig)
    await rig.arm()
    rig.triggers(rig.notify_at("live-oak", "2026-11-09T16:00:00Z", "Live Oak: we can come Friday", channel="Gmail"))
    try:
        await rig.run(rig.step(timeout_seconds=1, **settings), ctx)
    finally:
        await rig.close()
    return ctx


async def _run_unreachable(rig: Rig, **settings):
    """The run, which must end failing its step as an infrastructure error naming the agent unreachable."""
    ctx = _on_a_sandbox(rig)
    with pytest.raises(AgentTurnInfraError, match="error_code=agent_env.agent_unreachable"):
        await _run(rig, ctx, **settings)
    record = rig.record(ctx)
    assert (record["end_reason"], record["error_type"], record["error_code"]) == (
        ao.AGENT_TURN_INFRA_ERROR, "infra_error", ao.AGENT_UNREACHABLE_CODE)
    assert "timed out" not in record["error"] and f"The agent on sandbox {SANDBOX} stopped answering" in record["error"]
    [response] = ctx.prompt_responses
    assert response.error_type == "infra_error"  # not agent_turn_timeout: no judge scores it
    [failed] = record["failed_turns"]
    assert (failed["error_type"], failed["error_code"], failed["went_on"]) == (
        "infra_error", ao.AGENT_UNREACHABLE_CODE, False)
    assert not rig.events(ctx, "wake_cut_off")
    return ctx, record


def _dies_after(seconds: float, rig: Rig) -> None:
    asyncio.get_running_loop().call_later(seconds, rig.sandbox_dies)


ON_OFF = pytest.mark.parametrize("continue_after_wake_limit", [True, False], ids=["on", "off"])


# ---- given up on mid-turn: the PSI runs' end ---------------------------------------------------------------------------

@pytest.mark.asyncio
@ON_OFF
async def test_a_wake_whose_agent_stopped_answering_ends_as_infra_not_agent_turn_timeout(monkeypatch, tmp_path,
                                                                                         continue_after_wake_limit):
    def agent(n, texts, rig):
        rig.sandbox_dies()
        raise ao.protocol.AgentUnreachableError(GONE)

    rig = Rig(monkeypatch, tmp_path, agent=agent)
    ctx, record = await _run_unreachable(rig, continue_after_wake_limit=continue_after_wake_limit)

    assert record["error"] == f"agent turn: {GONE}"
    assert rig.cancels == [] and len(rig.sent) == 1  # given up on before its time ran out: no stop is tried
    [turn] = rig.events(ctx, "agent_turn_end")
    assert turn["state"] == "unreachable"


@pytest.mark.asyncio
@ON_OFF
async def test_a_nudge_whose_agent_stopped_answering_ends_as_infra_not_agent_turn_timeout(monkeypatch, tmp_path,
                                                                                          continue_after_wake_limit):
    def agent(n, texts, rig):
        if n == 1:
            return "Booked the house."  # closing text, no message_user: a nudge follows
        rig.sandbox_dies()
        raise ao.protocol.AgentUnreachableError(GONE)

    rig = Rig(monkeypatch, tmp_path, agent=agent)
    ctx, record = await _run_unreachable(rig, continue_after_wake_limit=continue_after_wake_limit)

    assert record["error"] == f"agent nudge turn: {GONE}"
    [nudge] = rig.events(ctx, "nudge")
    assert nudge["state"] == nudge["outcome"] == "unreachable"


# ---- out of time while the agent wasn't answering ---------------------------------------------------------------------

@pytest.mark.asyncio
@ON_OFF
async def test_a_wake_out_of_time_after_its_sandbox_died_ends_as_infra(monkeypatch, tmp_path,
                                                                       continue_after_wake_limit):
    """The sandbox died too close to the turn's time limit for the poll to give up on it first: the step's own
    cut-off ends the turn, its last poll unanswered. On, the stop's cancel and polls go unanswered too."""
    def agent(n, texts, rig):
        rig.message("on it: comparing the three houses")
        _dies_after(0.3, rig)
        return Slow(5)

    rig = Rig(monkeypatch, tmp_path, agent=agent)
    ctx, record = await _run_unreachable(rig, continue_after_wake_limit=continue_after_wake_limit)

    assert "stopped answering before its 1s ran out" in record["error"] and "(last: ConnectTimeout)" in record["error"]
    assert rig.cancels == (["task-1"] if continue_after_wake_limit else []) and len(rig.sent) == 1
    [turn] = rig.events(ctx, "agent_turn_end")
    assert turn["state"] == "unreachable"
    assert ("stop" in turn) == continue_after_wake_limit


@pytest.mark.asyncio
@ON_OFF
async def test_a_turn_the_poll_found_quiet_as_its_time_ran_out_ends_as_infra(monkeypatch, tmp_path,
                                                                             continue_after_wake_limit):
    """agent-env's own limit for the turn passed with the poll's last request unanswered: the poll names the agent
    unreachable as its time ran out (``out_of_time``), and on, the stop finds it gone too."""
    def agent(n, texts, rig):
        rig.sandbox_dies()
        raise rig.contacts[-1].unreachable(" before its 1s ran out", out_of_time=True)

    rig = Rig(monkeypatch, tmp_path, agent=agent)
    ctx, record = await _run_unreachable(rig, continue_after_wake_limit=continue_after_wake_limit)

    assert "stopped answering before its 1s ran out" in record["error"]
    assert rig.cancels == (["task-1"] if continue_after_wake_limit else [])


@pytest.mark.asyncio
async def test_a_nudge_out_of_time_after_its_sandbox_died_ends_as_infra(monkeypatch, tmp_path):
    def agent(n, texts, rig):
        if n == 1:
            return "Booked the house."
        _dies_after(0.3, rig)
        return Slow(5)

    rig = Rig(monkeypatch, tmp_path, agent=agent)
    ctx, record = await _run_unreachable(rig)

    assert record["error"].startswith("agent nudge turn: ") and "before its 1s ran out" in record["error"]
    [nudge] = rig.events(ctx, "nudge")
    assert nudge["state"] == "unreachable"


@pytest.mark.asyncio
async def test_a_sandbox_that_dies_as_the_cut_off_turn_is_stopped_ends_as_infra(monkeypatch, tmp_path):
    """The agent answered every poll until its time ran out, then nothing the stop sent it: whether the turn would
    have stopped is the sandbox's doing, not the model's."""
    def agent(n, texts, rig):
        return Slow(5)

    rig = Rig(monkeypatch, tmp_path, agent=agent)
    cancel = rig._cancel_a2a_task

    async def dies_first(url, task_id, **kw):
        rig.dead = True
        await cancel(url, task_id, **kw)

    monkeypatch.setattr(ao.protocol, "cancel_a2a_task", dies_first)
    ctx, record = await _run_unreachable(rig, continue_after_wake_limit=True)

    assert rig.cancels == ["task-1"]
    [turn] = rig.events(ctx, "agent_turn_end")
    assert (turn["state"], turn["stop"]) == ("unreachable", "unconfirmed")


@pytest.mark.asyncio
@ON_OFF
async def test_a_wake_out_of_time_with_a_poll_still_out_to_its_dead_sandbox_ends_as_infra(monkeypatch, tmp_path,
                                                                                         continue_after_wake_limit):
    """The sandbox died with a poll out to it that neither failed nor came back before the step's own cut-off stopped
    waiting on it, so nothing yet said the agent went quiet. Off, the agent is asked once more, and doesn't answer; on,
    the stop's cancel finds it gone first."""
    def agent(n, texts, rig):
        rig.message("on it: comparing the three houses")
        asyncio.get_running_loop().call_later(0.3, rig.sandbox_dies_while_asked)
        return Slow(5)

    rig = Rig(monkeypatch, tmp_path, agent=agent)
    ctx, record = await _run_unreachable(rig, continue_after_wake_limit=continue_after_wake_limit)

    assert "stopped answering before its 1s ran out" in record["error"]
    assert rig.asked == ([] if continue_after_wake_limit else ["task-1"])


@pytest.mark.asyncio
async def test_a_sandbox_that_dies_after_answering_the_stops_cancel_ends_as_infra(monkeypatch, tmp_path):
    """The agent answered the stop's cancel, then its sandbox died with the stop's poll out to it, which the stop's own
    limit cut off before it failed: the agent is asked once more, and doesn't answer."""
    def agent(n, texts, rig):
        return Slow(5)

    rig = Rig(monkeypatch, tmp_path, agent=agent)
    rig.dies_on_cancel = True
    ctx, record = await _run_unreachable(rig, continue_after_wake_limit=True)

    assert "stopped answering before its 1s ran out: 1 request in a row" in record["error"]
    assert rig.cancels == rig.asked == ["task-1"]
    [turn] = rig.events(ctx, "agent_turn_end")
    assert (turn["state"], turn["stop"]) == ("unreachable", "unconfirmed")


# ---- an agent that answers is the model's to judge -------------------------------------------------------------------

@pytest.mark.asyncio
async def test_an_agent_out_of_reach_for_a_moment_that_confirms_the_stop_is_cut_off_and_the_run_goes_on(
        monkeypatch, tmp_path):
    def agent(n, texts, rig):
        if n == 1:
            rig.message("on it: comparing the three houses")
            asyncio.get_running_loop().call_later(0.3, rig.sandbox_blips)
            return Slow(5)
        rig.quiet()
        return ""

    rig = Rig(monkeypatch, tmp_path, agent=agent)
    ctx = await _run(rig, _on_a_sandbox(rig), continue_after_wake_limit=True)

    assert rig.cancels == ["task-1"] and len(rig.sent) == 2  # the run went on to its next wake
    record = rig.record(ctx)
    assert (record["end_reason"], record["error_type"]) == ("finished_nothing_pending", None)
    [cut] = rig.events(ctx, "wake_cut_off")
    assert (cut["wake"], cut["limit"]) == (1, "time_limit")


@pytest.mark.asyncio
async def test_a_turn_the_poll_found_quiet_as_its_time_ran_out_that_then_confirms_the_stop_is_cut_off(
        monkeypatch, tmp_path):
    def agent(n, texts, rig):
        if n == 1:
            rig.sandbox_blips()
            raise rig.contacts[-1].unreachable(" before its 1s ran out", out_of_time=True)
        rig.quiet()
        return ""

    rig = Rig(monkeypatch, tmp_path, agent=agent)
    ctx = await _run(rig, _on_a_sandbox(rig), continue_after_wake_limit=True)

    assert rig.record(ctx)["end_reason"] == "finished_nothing_pending" and len(rig.sent) == 2
    [cut] = rig.events(ctx, "wake_cut_off")
    assert cut["limit"] == "time_limit" and "stopped answering" not in cut["error"]


@pytest.mark.asyncio
async def test_an_agent_answering_as_its_time_runs_out_still_times_out(monkeypatch, tmp_path):
    def agent(n, texts, rig):
        return Slow(5)

    rig = Rig(monkeypatch, tmp_path, agent=agent)
    ctx = await _run(rig, _on_a_sandbox(rig))

    record = rig.record(ctx)
    assert (record["end_reason"], record["error_type"]) == ("agent_turn_timeout", "agent_turn_timeout")
    assert record["error"].startswith("agent turn timed out after 1s")


@pytest.mark.asyncio
async def test_an_agent_whose_poll_was_only_slow_as_its_time_ran_out_still_times_out(monkeypatch, tmp_path):
    """A poll was out to the agent when the step's own cut-off stopped waiting on it, but the agent answers when asked
    once more: its turn ran out of time, the model's to judge."""
    def agent(n, texts, rig):
        asyncio.get_running_loop().call_later(0.3, rig.request_out)
        return Slow(5)

    rig = Rig(monkeypatch, tmp_path, agent=agent)
    ctx = await _run(rig, _on_a_sandbox(rig))

    assert rig.asked == ["task-1"]
    record = rig.record(ctx)
    assert (record["end_reason"], record["error_type"]) == ("agent_turn_timeout", "agent_turn_timeout")


@pytest.mark.asyncio
async def test_an_agent_that_answers_the_cancel_and_is_only_slow_to_confirm_the_stop_still_times_out(
        monkeypatch, tmp_path):
    def agent(n, texts, rig):
        return Slow(5)

    rig = Rig(monkeypatch, tmp_path, agent=agent)
    cancel = rig._cancel_a2a_task

    async def then_slow(url, task_id, **kw):
        await cancel(url, task_id, **kw)
        rig.hangs = True

    monkeypatch.setattr(ao.protocol, "cancel_a2a_task", then_slow)
    ctx = await _run(rig, _on_a_sandbox(rig), continue_after_wake_limit=True)

    assert rig.cancels == rig.asked == ["task-1"]
    record = rig.record(ctx)
    assert (record["end_reason"], record["error_type"]) == ("agent_turn_timeout", "agent_turn_timeout")


@pytest.mark.asyncio
async def test_an_agent_that_answers_but_will_not_stop_still_times_out(monkeypatch, tmp_path):
    def agent(n, texts, rig):
        return Slow(5, stops_on_cancel=False)

    rig = Rig(monkeypatch, tmp_path, agent=agent)
    ctx = await _run(rig, _on_a_sandbox(rig), continue_after_wake_limit=True)

    assert rig.cancels == ["task-1"]
    record = rig.record(ctx)
    assert (record["end_reason"], record["error_type"]) == ("agent_turn_timeout", "agent_turn_timeout")


@pytest.mark.asyncio
async def test_an_agent_with_no_sandbox_is_never_named_unreachable(monkeypatch, tmp_path):
    """No sandbox, nothing to hear from: a turn out of time is a timeout, as it always was."""
    def agent(n, texts, rig):
        rig.sandbox_dies()
        return Slow(5)

    rig = Rig(monkeypatch, tmp_path, agent=agent)
    ctx = await _run(rig, rig.context())

    assert rig.contacts == [None]
    assert rig.record(ctx)["end_reason"] == "agent_turn_timeout"
