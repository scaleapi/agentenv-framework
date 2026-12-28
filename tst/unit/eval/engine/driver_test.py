"""The eval engine on a fake runner: an instance recorded before its first submit and driven planning, running,
finished; slots that take their runs' recorded results; the submit order and the concurrency cap; refusals before
anything is written; and a cancel passed to the runs in flight, the instance released interrupted."""

import asyncio
import dataclasses

import pytest

from agent_env.entity.pins import PINS_KEY
from agent_env.eval.engine import EvalDriver, EventKind, plan_eval
from agent_env.eval.engine import driver as driver_module
from agent_env.eval.instance import Attempt, EvalInstanceStatus, SlotState
from agent_env.eval.instance_store import (EVAL_INSTANCES_COLLECTION, DriverLease, LeaseLostError, get_eval_instance, get_slots,
                                           list_eval_instances)
from agent_env.eval.summary.load import read_summary_inputs
from agent_env.runner.local_runner import LocalRunner
from agent_env.runner.runner import RunStatus
from agent_env.store import Filter, UpdateSpec
from agent_env.task.store import EVAL_SLOT_KEY, find_task_instance
from tst.unit.eval.engine.helpers import FakeRunner, passed, request, task, usage
from tst.unit.eval.summary.helpers import grade, result


@pytest.fixture
def stores(local_stores, monkeypatch):
    monkeypatch.setattr(EvalDriver, "POLL_SECONDS", 0.001)
    return local_stores


async def drive(req, runner, on_event=None):
    driver = EvalDriver(plan_eval(req, runner), runner, on_event)
    return await driver.run(), driver


def replicas(runner):
    return [(run.task_id, int(run.slot["slot"].rsplit("#", 1)[1])) for run in runner.submitted]


async def until(holds, seconds=10):
    async with asyncio.timeout(seconds):
        while not holds():
            await asyncio.sleep(0.001)


@pytest.mark.asyncio
async def test_the_instance_is_recorded_planning_before_its_first_submit_runs_and_ends_finished(stores):
    seen = []

    def watch(event):
        seen.append((event.kind, str(get_eval_instance(event.instance_id).status)))

    runner = FakeRunner(usage=[usage("solver", "opus", 0.5)])
    run, _ = await drive(request(task("tasks/a"), task("tasks/b"), k=2), runner, watch)

    assert seen[0] == (EventKind.CREATED, "planning") and seen[-1] == (EventKind.RELEASED, "finished")
    assert get_eval_instance(run.instance_id).error is None
    assert {r.instance_status for r in runner.submitted} == {"running"} and len(runner.submitted) == 4
    stored = get_eval_instance(run.instance_id)
    assert run.status is EvalInstanceStatus.FINISHED and stored.driver is None
    assert stored.final_summary == run.summary.stored() and run.summary.stats.to_dict()["headline"]["tasks"] == 2
    assert run.summary.usage.cost_usd == pytest.approx(4 * 0.5)
    slots = get_slots(run.instance_id)
    assert [(s.id, str(s.state), len(s.attempts)) for s in slots] == [
        ("tasks/a@1#1", "graded", 1), ("tasks/b@1#1", "graded", 1), ("tasks/a@1#2", "graded", 1),
        ("tasks/b@1#2", "graded", 1)]
    runs = [find_task_instance(s.attempts[0].instance_id) for s in slots]
    assert len({r.instance_id for r in runs}) == 4
    assert [(r.eval_instance_id, r.slot, r.attempt) for r in runs] == [(run.instance_id, s.id, 1) for s in slots]


@pytest.mark.asyncio
async def test_each_run_is_handed_its_slot_pins_and_overrides_with_the_callers_metadata(stores):
    req = dataclasses.replace(request(task("tasks/a")), agent_model="opus", metadata={"agent_env_hub": {"caller": "x"}},
                              user_overrides={"judge_model": "sonnet"})
    runner = FakeRunner()
    run, _ = await drive(req, runner)
    [submitted] = runner.submitted
    assert submitted.metadata[EVAL_SLOT_KEY] == {"eval_instance_id": run.instance_id, "slot": "tasks/a@1#1",
                                                 "attempt": 1}
    overrides = submitted.metadata["user_overrides"]
    assert overrides["judge_model"] == "sonnet" and PINS_KEY in overrides and submitted.agent_model == "opus"
    assert submitted.metadata["agent_env_hub"] == {"caller": "x"}


@pytest.mark.asyncio
async def test_a_slot_takes_its_runs_recorded_result_and_never_a_score_in_its_metadata(stores):
    below = result("below_threshold", grades={"check": grade(0.25)})
    req = dataclasses.replace(request(task("tasks/a")), metadata={"score": 1.0})
    run, _ = await drive(req, FakeRunner(lambda r: below))
    [slot] = get_slots(run.instance_id)
    assert (slot.state, slot.result) == (SlotState.GRADED, below)
    assert run.summary.stats.to_dict()["headline"]["mean"]["value"] == 0.25


@pytest.mark.asyncio
async def test_a_grader_failure_leaves_its_slot_ungraded_flagged_and_is_never_run_again(stores):
    events = []
    broken = result("ungraded", cause="verifier_failed")
    runner = FakeRunner(lambda r: broken if r.task_id == "tasks/b" else passed(r))
    run, _ = await drive(request(task("tasks/a"), task("tasks/b")), runner, events.append)
    slots = {s.task_id: s for s in get_slots(run.instance_id)}
    assert (slots["tasks/b"].state, len(slots["tasks/b"].attempts)) == (SlotState.UNGRADED, 1)
    assert len(runner.submitted) == 2
    assert [e.slot.task_id for e in events if e.task_bug] == ["tasks/b"]
    assert run.summary.stats.to_dict()["runs"]["ungraded_by_cause"] == {"verifier_failed": 1}


@pytest.mark.asyncio
async def test_a_slot_with_an_ended_attempt_gets_the_next_and_counts_only_its_last(stores):
    runner = FakeRunner()
    plan = plan_eval(request(task("tasks/a")), runner)
    infra = result("ungraded", cause="infra_environment")
    plan.slots[0].attempts.append(Attempt("old-run", "old-instance", SlotState.UNGRADED, infra))
    run = await EvalDriver(plan, runner).run()
    [slot] = get_slots(run.instance_id)
    assert [a.run_id for a in slot.attempts][0] == "old-run" and len(slot.attempts) == 2
    assert runner.submitted[0].slot["attempt"] == 2 and slot.state == SlotState.GRADED
    stats = run.summary.stats.to_dict()
    assert stats["runs"]["graded"] == 1 and stats["runs"]["ungraded_by_cause"] == {}


@pytest.mark.asyncio
async def test_replica_i_of_every_task_is_submitted_before_replica_i_plus_1_of_any(stores):
    runner = FakeRunner(polls=2)
    await drive(request(task("tasks/c"), task("tasks/a"), task("tasks/b"), k=3, max_concurrency=2), runner)
    assert replicas(runner) == [(t, r) for r in (1, 2, 3) for t in ("tasks/c", "tasks/a", "tasks/b")]


@pytest.mark.asyncio
@pytest.mark.parametrize("n", [1, 3])
async def test_the_runs_in_flight_never_exceed_max_concurrency_and_reach_it(stores, n):
    runner = FakeRunner(polls=3)
    await drive(request(*(task(f"tasks/{i}") for i in range(5)), k=2, max_concurrency=n), runner)
    assert runner.peak == n and len(runner.submitted) == 10


@pytest.mark.asyncio
async def test_a_max_concurrency_above_the_runners_configured_workers_is_refused_before_anything_is_written(stores):
    runner = FakeRunner(limit=2)
    with pytest.raises(ValueError, match="at most 2 runs at once"):
        plan_eval(request(task("tasks/a"), max_concurrency=3), runner)
    plan_eval(request(task("tasks/a"), max_concurrency=2), runner)
    assert list_eval_instances() == [] and runner.submitted == []


@pytest.mark.asyncio
@pytest.mark.parametrize(("settings", "refusal"), [
    ({"grade": "style"}, r"1 of 2 tasks have no grade named 'style': tasks/a v1"),
    ({"grade": "speed"}, r"no task has a grade named 'speed'"),
    ({"k": 0}, "k counts the runs"),
    ({"max_concurrency": 0}, "max_concurrency must be at least 1"),
    ({"min_passing_score": 0}, "min_passing_score must be above 0"),
])
async def test_settings_out_of_range_or_a_grade_some_task_lacks_are_refused_before_anything_is_written(
        stores, settings, refusal):
    with pytest.raises(ValueError, match=refusal):
        plan_eval(request(task("tasks/a"), task("tasks/b", "check", "style"), **settings), FakeRunner())
    assert list_eval_instances() == []


@pytest.mark.asyncio
async def test_the_scoring_settings_are_recorded_in_the_lock_and_score_the_summary_as_a_rebuild_does(stores):
    half = result("below_threshold", grades={"check": grade(0.5), "style": grade(1.0)})
    req = request(task("tasks/a", "check", "style"), grade="check", min_passing_score=0.5)
    run, driver = await drive(req, FakeRunner(lambda r: half))
    stored = get_eval_instance(run.instance_id)
    assert stored.intent_lock.scoring == {"grade": "check", "min_passing_score": 0.5}
    assert (stored.settings.grade, stored.settings.min_passing_score) == ("check", 0.5)
    stats = run.summary.stats.to_dict()
    assert stats["settings"] == {"grade": "check", "min_passing_score": 0.5}
    assert stats["headline"]["pass_rate"]["value"] == 1.0
    rebuilt = read_summary_inputs(run.instance_id, tasks=driver.plan.grades, agents=driver.plan.agents).summarize()
    rebuilt = rebuilt.stored()
    assert {**rebuilt, "computed_at": None} == {**stored.final_summary, "computed_at": None}


@pytest.mark.asyncio
async def test_the_progress_summary_is_written_as_slots_get_results(stores):
    summaries = []

    def watch(event):
        if event.kind is EventKind.SUBMITTED:
            summaries.append(get_eval_instance(event.instance_id).summary)

    await drive(request(task("tasks/a"), task("tasks/b"), max_concurrency=1), FakeRunner(), watch)
    first, second = summaries
    assert first is None and (second["form"], second["partial"], second["runs"]["graded"]) == ("stored", True, 1)


@pytest.mark.asyncio
async def test_a_run_that_recorded_no_result_ends_ungraded_with_its_error_or_cancelled(stores):
    runner = FakeRunner(polls=None)

    def end_without_results(event):
        if event.kind is EventKind.SUBMITTED and event.slot.task_id == "tasks/a":
            runner.end(event.run_id, None, RunStatus.FAILED, "LookupError: Task tasks/a v1 not found")
        elif event.kind is EventKind.SUBMITTED:
            runner.end(event.run_id, None, RunStatus.CANCELED)

    run, _ = await drive(request(task("tasks/a"), task("tasks/b")), runner, end_without_results)
    slots = {s.task_id: s for s in get_slots(run.instance_id)}
    assert (slots["tasks/a"].state, slots["tasks/a"].result) == (SlotState.UNGRADED, {
        "result": "ungraded", "cause": "unclassified", "error": "LookupError: Task tasks/a v1 not found",
        "decided_by": "eval_engine"})
    assert (slots["tasks/b"].state, slots["tasks/b"].result) == (SlotState.CANCELLED, None)
    assert run.summary.stats.to_dict()["runs"]["ungraded_by_cause"] == {"unclassified": 1}


@pytest.mark.asyncio
async def test_a_run_interrupted_by_its_runner_leaves_its_slot_interrupted(stores):
    run, _ = await drive(request(task("tasks/a")), FakeRunner(lambda r: result("ungraded", cause="interrupted")))
    assert [s.state for s in get_slots(run.instance_id)] == [SlotState.INTERRUPTED]


@pytest.mark.asyncio
async def test_a_cancel_reaches_every_run_in_flight_and_releases_the_instance_interrupted(stores):
    runner = FakeRunner(polls=None)
    driver = EvalDriver(plan_eval(request(task("tasks/a"), task("tasks/b"), k=2, max_concurrency=2), runner), runner)
    running = asyncio.ensure_future(driver.run())
    await until(lambda: len(runner.submitted) == 2)
    running.cancel()
    with pytest.raises(asyncio.CancelledError):
        await running

    stored = get_eval_instance(driver.instance_id)
    assert (stored.status, stored.driver, driver.result.status) == ("interrupted", None, "interrupted")
    assert sorted(runner.cancelled) == sorted(runner.torn_down) == ["fake-1", "fake-2"]
    assert [str(s.state) for s in get_slots(driver.instance_id)] == ["cancelled", "cancelled", "planned", "planned"]
    assert stored.final_summary["runs"]["not_run_by_reason"] == {"cancelled": 2, "interrupted": 2}


@pytest.mark.asyncio
async def test_a_run_that_finished_as_the_cancel_came_keeps_its_result(stores):
    class FinishesFirst(FakeRunner):
        async def cancel(self, run_id):
            self.end(run_id, passed(self.runs[run_id]))
            return False

    runner = FinishesFirst(polls=None)
    driver = EvalDriver(plan_eval(request(task("tasks/a")), runner), runner)
    running = asyncio.ensure_future(driver.run())
    await until(lambda: runner.submitted)
    running.cancel()
    with pytest.raises(asyncio.CancelledError):
        await running
    assert [s.state for s in get_slots(driver.instance_id)] == [SlotState.GRADED]
    assert driver.result.status is EvalInstanceStatus.INTERRUPTED


@pytest.mark.asyncio
async def test_a_second_cancel_stops_waiting_and_ends_the_attempts_still_in_flight_cancelled(stores):
    events = []
    runner = FakeRunner(polls=None, ignore_cancel=True)
    driver = EvalDriver(plan_eval(request(task("tasks/a")), runner), runner, events.append)
    running = asyncio.ensure_future(driver.run())
    await until(lambda: runner.submitted)
    running.cancel()
    await until(lambda: EventKind.CANCELLING in [e.kind for e in events])
    await asyncio.sleep(0.01)
    assert not running.done()
    running.cancel()
    with pytest.raises(asyncio.CancelledError):
        await running
    [slot] = get_slots(driver.instance_id)
    assert (slot.state, slot.result, runner.cancelled) == (SlotState.CANCELLED, None, ["fake-1"])
    assert get_eval_instance(driver.instance_id).status == "interrupted"
    assert [e.kind for e in events][-2:] == [EventKind.STOPPED_WAITING, EventKind.RELEASED]


@pytest.mark.asyncio
async def test_a_run_submitted_as_the_cancel_came_is_recorded_and_cancelled(stores):
    gate = asyncio.Event()
    runner = FakeRunner(polls=None, submit_gate=gate)
    driver = EvalDriver(plan_eval(request(task("tasks/a")), runner), runner)
    running = asyncio.ensure_future(driver.run())
    await asyncio.sleep(0.01)
    running.cancel()
    await asyncio.sleep(0.01)
    gate.set()
    with pytest.raises(asyncio.CancelledError):
        await running
    [slot] = get_slots(driver.instance_id)
    assert (slot.state, [a.run_id for a in slot.attempts], runner.cancelled) == (
        SlotState.CANCELLED, ["fake-1"], ["fake-1"])


@pytest.mark.asyncio
async def test_a_driver_whose_lease_moved_on_stops(stores):
    runner = FakeRunner(polls=None)

    def take_over(event):
        if event.kind is EventKind.SUBMITTED:
            stores.get_document_store().update(EVAL_INSTANCES_COLLECTION, Filter.of(id=event.instance_id),
                                               UpdateSpec(inc={"driver_epoch": 1}))
            runner.end(event.run_id, passed(runner.runs[event.run_id]))

    with pytest.raises(LeaseLostError):
        await drive(request(task("tasks/a"), task("tasks/b"), max_concurrency=1), runner, take_over)
    assert len(runner.submitted) == 1


@pytest.mark.asyncio
async def test_a_driver_that_fails_cancels_its_runs_in_flight_and_releases_the_instance_interrupted(stores):
    class RefusesTheSecond(FakeRunner):
        async def submit(self, task_id, task_version=None, **kwargs):
            if self.runs:
                raise RuntimeError("the runner is down")
            return await super().submit(task_id, task_version, **kwargs)

    runner = RefusesTheSecond(polls=None)
    driver = EvalDriver(plan_eval(request(task("tasks/a"), task("tasks/b")), runner), runner)
    with pytest.raises(RuntimeError, match="the runner is down"):
        await driver.run()
    assert (runner.cancelled, get_eval_instance(driver.instance_id).status) == (["fake-1"], "interrupted")
    assert get_eval_instance(driver.instance_id).error == {"type": "RuntimeError", "message": "the runner is down"}
    assert [str(s.state) for s in get_slots(driver.instance_id)] == ["cancelled", "planned"]


@pytest.mark.asyncio
async def test_the_lease_is_renewed_while_the_driver_waits_for_its_cancelled_runs(stores, monkeypatch):
    monkeypatch.setattr(EvalDriver, "RENEW_SECONDS", 0)
    runner = FakeRunner(polls=None, ignore_cancel=True)
    driver = EvalDriver(plan_eval(request(task("tasks/a")), runner), runner)
    running = asyncio.ensure_future(driver.run())
    await until(lambda: runner.submitted)
    running.cancel()
    seen = get_eval_instance(driver.instance_id).driver.seen_at
    await until(lambda: get_eval_instance(driver.instance_id).driver.seen_at != seen)
    runner.end("fake-1", None, RunStatus.CANCELED)
    with pytest.raises(asyncio.CancelledError):
        await running
    assert get_eval_instance(driver.instance_id).status == "interrupted"


@pytest.mark.asyncio
async def test_the_final_summary_waits_for_what_the_runs_write_after_they_end(stores):
    runner = FakeRunner(usage=[usage("solver", "opus", 0.5)], teardown_usage=[usage("executor", "haiku", 0.25)])
    run, _ = await drive(request(task("tasks/a"), task("tasks/b")), runner)
    assert sorted(runner.settled) == ["fake-1", "fake-2"]
    assert run.summary.usage.cost_usd == pytest.approx(2 * 0.75)
    assert get_eval_instance(run.instance_id).final_summary["usage"]["cost_usd"] == pytest.approx(2 * 0.75)


@pytest.mark.asyncio
async def test_a_cancel_the_runner_fails_still_follows_every_run_to_its_end(stores):
    class FailsTheFirstCancel(FakeRunner):
        async def cancel(self, run_id):
            if run_id == "fake-1":
                self.end(run_id, result("cancelled", cause="cancelled"), RunStatus.CANCELED)
                raise ConnectionError("the cancel's answer was lost")
            return await super().cancel(run_id)

    runner = FailsTheFirstCancel(polls=None)
    driver = EvalDriver(plan_eval(request(task("tasks/a"), task("tasks/b")), runner), runner)
    running = asyncio.ensure_future(driver.run())
    await until(lambda: len(runner.submitted) == 2)
    running.cancel()
    with pytest.raises(asyncio.CancelledError):
        await running
    assert [str(s.state) for s in get_slots(driver.instance_id)] == ["cancelled", "cancelled"]
    assert (runner.cancelled, get_eval_instance(driver.instance_id).status) == (["fake-2"], "interrupted")


@pytest.mark.asyncio
async def test_runs_the_runner_cant_say_the_end_of_leave_their_attempts_interrupted_and_the_instance_released(stores):
    class StatusDown(FakeRunner):
        async def status(self, run_id):
            if self.cancelled:
                raise ConnectionError("the runner's status read lost its connection")
            return await super().status(run_id)

    runner = StatusDown(polls=None, ignore_cancel=True)
    driver = EvalDriver(plan_eval(request(task("tasks/a")), runner), runner)
    running = asyncio.ensure_future(driver.run())
    await until(lambda: runner.submitted)
    running.cancel()
    with pytest.raises(asyncio.CancelledError):
        await running
    [slot] = get_slots(driver.instance_id)
    assert (slot.state, slot.result) == (SlotState.INTERRUPTED, None)
    stored = get_eval_instance(driver.instance_id)
    assert (stored.status, stored.driver) == ("interrupted", None)


@pytest.mark.asyncio
@pytest.mark.parametrize("landed", [False, True], ids=["write-lost", "answer-lost"])
async def test_a_run_whose_slot_write_fails_is_still_cancelled_and_no_attempt_stays_live(stores, monkeypatch, landed):
    append, calls = DriverLease.append_attempt, []

    def flaky_append(self, *args, **kwargs):
        calls.append(args)
        if len(calls) == 2:
            if landed:
                append(self, *args, **kwargs)
            raise ConnectionError("the store dropped the answer")
        return append(self, *args, **kwargs)

    monkeypatch.setattr(DriverLease, "append_attempt", flaky_append)
    runner = FakeRunner(polls=None)
    driver = EvalDriver(plan_eval(request(task("tasks/a"), task("tasks/b")), runner), runner)
    with pytest.raises(ConnectionError):
        await driver.run()
    assert sorted(runner.cancelled) == ["fake-1", "fake-2"]
    stored = get_eval_instance(driver.instance_id)
    assert (stored.status, stored.driver) == ("interrupted", None)
    states = {s.task_id: str(s.state) for s in get_slots(driver.instance_id)}
    assert states == {"tasks/a": "cancelled", "tasks/b": "cancelled" if landed else "planned"}


@pytest.mark.asyncio
async def test_an_event_callback_that_fails_stops_nothing(stores):
    def broken_pipe(event):
        raise BrokenPipeError("the output was closed")

    run, _ = await drive(request(task("tasks/a"), task("tasks/b")), FakeRunner(), broken_pipe)
    assert run.status is EvalInstanceStatus.FINISHED
    assert [s.state for s in get_slots(run.instance_id)] == [SlotState.GRADED, SlotState.GRADED]


@pytest.mark.asyncio
async def test_a_final_release_that_fails_once_releases_the_instance_interrupted(stores, monkeypatch):
    read, reads = driver_module.read_summary_inputs, []

    def flaky_read(*args, **kwargs):
        reads.append(kwargs)
        if len(reads) == 1:
            raise ConnectionError("the store timed out")
        return read(*args, **kwargs)

    monkeypatch.setattr(driver_module, "read_summary_inputs", flaky_read)
    runner = FakeRunner()
    driver = EvalDriver(plan_eval(request(task("tasks/a")), runner), runner)
    with pytest.raises(ConnectionError):
        await driver.run()
    stored = get_eval_instance(driver.instance_id)
    assert (stored.status, stored.driver, str(driver.failure)) == ("interrupted", None, "the store timed out")


@pytest.mark.asyncio
async def test_the_lease_is_renewed_within_a_burst_of_submits(stores, monkeypatch):
    monkeypatch.setattr(EvalDriver, "RENEW_SECONDS", 0)
    renew, renewals, at_last_submit = DriverLease.renew, [], []
    monkeypatch.setattr(DriverLease, "renew", lambda self, **kw: (renewals.append(1), renew(self, **kw)))
    runner = FakeRunner(polls=None)

    def watch(event):
        if event.kind is EventKind.SUBMITTED and len(runner.submitted) == 8:
            at_last_submit.append(len(renewals))
            for run_id in list(runner.runs):
                runner.end(run_id, passed(runner.runs[run_id]))

    await drive(request(*(task(f"tasks/{i}") for i in range(8)), max_concurrency=8), runner, watch)
    assert at_last_submit[0] >= 8


@pytest.mark.asyncio
async def test_two_cancels_before_the_driver_wakes_stop_the_wait(stores):
    runner = FakeRunner(polls=None, ignore_cancel=True)
    driver = EvalDriver(plan_eval(request(task("tasks/a")), runner), runner)
    running = asyncio.ensure_future(driver.run())
    await until(lambda: runner.submitted)
    running.cancel()
    running.cancel()
    with pytest.raises(asyncio.CancelledError):
        await asyncio.wait_for(running, 5)
    [slot] = get_slots(driver.instance_id)
    assert (slot.state, runner.cancelled, get_eval_instance(driver.instance_id).status) == (
        SlotState.CANCELLED, ["fake-1"], "interrupted")


@pytest.mark.asyncio
async def test_a_second_cancel_during_a_submit_the_first_cut_short_stops_the_wait_and_spares_the_submit(stores):
    gate = asyncio.Event()
    runner = FakeRunner(polls=None, submit_gate=gate)
    driver = EvalDriver(plan_eval(request(task("tasks/a")), runner), runner)
    running = asyncio.ensure_future(driver.run())
    await asyncio.sleep(0.01)
    running.cancel()
    await asyncio.sleep(0.01)
    running.cancel()
    with pytest.raises(asyncio.CancelledError):
        await asyncio.wait_for(running, 5)
    gate.set()
    await until(lambda: runner.submitted)
    assert get_eval_instance(driver.instance_id).status == "interrupted"


@pytest.mark.asyncio
async def test_a_refused_plan_leaves_the_runner_as_it_was_and_an_unset_concurrency_fits_the_configured_workers(
        stores):
    runner = LocalRunner()
    with pytest.raises(ValueError, match="no task has a grade named 'speed'"):
        plan_eval(request(task("tasks/a"), grade="speed", max_concurrency=50), runner)
    assert runner.workers == 2
    assert plan_eval(request(task("tasks/a")), FakeRunner(limit=2)).instance.settings.max_concurrency == 2
    assert plan_eval(request(task("tasks/a")), FakeRunner()).instance.settings.max_concurrency == 4
    assert plan_eval(request(task("tasks/a")), runner).instance.settings.max_concurrency == 4 == runner.workers


@pytest.mark.asyncio
async def test_an_attempt_whose_end_fails_to_write_is_ended_by_the_interrupt(stores, monkeypatch):
    end, calls = DriverLease.end_attempt, []

    def dropped_once(self, *args, **kwargs):
        calls.append(args)
        if len(calls) == 1:
            raise ConnectionError("the store dropped the write")
        return end(self, *args, **kwargs)

    monkeypatch.setattr(DriverLease, "end_attempt", dropped_once)
    runner = FakeRunner()
    driver = EvalDriver(plan_eval(request(task("tasks/a"), task("tasks/b"), max_concurrency=1), runner), runner)
    with pytest.raises(ConnectionError):
        await driver.run()
    stored = get_eval_instance(driver.instance_id)
    assert (stored.status, stored.driver) == ("interrupted", None)
    assert [str(s.state) for s in get_slots(driver.instance_id)] == ["graded", "planned"]


@pytest.mark.asyncio
async def test_a_runner_that_never_settles_holds_the_final_summary_no_longer_than_settle_seconds(
        stores, monkeypatch, caplog):
    class NeverSettles(FakeRunner):
        async def settle(self, run_ids):
            await asyncio.Event().wait()

    monkeypatch.setattr(EvalDriver, "SETTLE_SECONDS", 0.05)
    run, _ = await asyncio.wait_for(drive(request(task("tasks/a")), NeverSettles()), 5)
    assert run.status is EvalInstanceStatus.FINISHED and "hadn't settled within" in caplog.text


@pytest.mark.asyncio
async def test_the_runs_in_flight_are_asked_about_all_at_once(stores):
    class SlowStatus(FakeRunner):
        asking, most = 0, 0

        async def status(self, run_id):
            SlowStatus.asking += 1
            SlowStatus.most = max(SlowStatus.most, SlowStatus.asking)
            await asyncio.sleep(0.01)
            SlowStatus.asking -= 1
            return await super().status(run_id)

    await drive(request(*(task(f"tasks/{i}") for i in range(5)), max_concurrency=5), SlowStatus(polls=2))
    assert SlowStatus.most == 5


@pytest.mark.asyncio
async def test_the_lease_is_renewed_within_a_poll_whose_status_reads_answer_one_after_another(stores, monkeypatch):
    monkeypatch.setattr(EvalDriver, "RENEW_SECONDS", 0)
    renew, renewals = DriverLease.renew, []
    monkeypatch.setattr(DriverLease, "renew", lambda self, **kw: (renewals.append(1), renew(self, **kw)))

    runner = FakeRunner(polls=None)  # its status reads don't await, so a poll answers them one after another
    driver = EvalDriver(plan_eval(request(*(task(f"tasks/{i}") for i in range(4)), max_concurrency=4), runner),
                        runner)
    running = asyncio.ensure_future(driver.run())
    await until(lambda: len(runner.submitted) == 4)
    before = len(renewals)
    await driver._poll()
    assert len(renewals) - before >= 4
    for run_id in list(runner.runs):
        runner.end(run_id, passed(runner.runs[run_id]))
    await asyncio.wait_for(running, 5)


@pytest.mark.asyncio
async def test_the_lease_is_renewed_between_the_final_summarys_ledger_reads(stores, monkeypatch):
    runner = FakeRunner()
    driver = EvalDriver(plan_eval(request(*(task(f"tasks/{i}") for i in range(3)), k=2), runner), runner)
    renew, renewals = DriverLease.renew, []
    monkeypatch.setattr(DriverLease, "renew", lambda self, **kw: (renewals.append(1), renew(self, **kw)))
    read = driver_module.read_summary_inputs

    def final_read_renewing_each_time(*args, **kwargs):
        monkeypatch.setattr(EvalDriver, "RENEW_SECONDS", 0)
        before = len(renewals)
        inputs = read(*args, **kwargs)
        assert len(renewals) - before == 6
        return inputs

    monkeypatch.setattr(driver_module, "read_summary_inputs", final_read_renewing_each_time)
    assert (await driver.run()).status is EvalInstanceStatus.FINISHED


@pytest.mark.asyncio
async def test_a_start_whose_running_mark_fails_releases_the_instance_interrupted(stores, monkeypatch):
    update, calls = DriverLease.update, []

    def fails_once(self, **kwargs):
        calls.append(kwargs)
        if len(calls) == 1:
            raise ConnectionError("the store timed out")
        return update(self, **kwargs)

    monkeypatch.setattr(DriverLease, "update", fails_once)
    runner = FakeRunner()
    driver = EvalDriver(plan_eval(request(task("tasks/a")), runner), runner)
    with pytest.raises(ConnectionError):
        await driver.run()
    stored = get_eval_instance(driver.instance_id)
    assert (stored.status, stored.driver, runner.submitted) == ("interrupted", None, [])
