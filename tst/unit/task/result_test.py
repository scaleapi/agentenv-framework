"""A run's result: decided once, under a versioned set of rules, and kept on its task instance outside the context, the
same however the run was launched."""

import asyncio
import itertools
import threading
from datetime import datetime, timezone
from typing import ClassVar

import pytest

from agent_env.bundle.run import _OUTCOMES, Outcome, TaskRun, _mark_cancelled
from agent_env.config.runtime import Config
from agent_env.runner.local_runner import LocalRunner
from agent_env.runner.runner import RunStatus
from agent_env.task import Task
from agent_env.task import store as task_store
from agent_env.task import result as result_module
from agent_env.task.result import (
    GRADE_FIELDS,
    RESULT_RULES,
    RESULT_RULES_VERSION,
    UNCLASSIFIED,
    RunResult,
    grade_version,
    record_cancelled_run,
    record_run_end,
    record_run_result,
    rules_v0,
)
from agent_env.task.store import (
    EVAL_SLOT_KEY,
    RESULT_KEY,
    TaskStepStatus,
    find_task_instance,
    get_task_instance_store,
    record_step_complete,
    register_task_instance,
)
from agent_env.task_step.context import TaskStepContext
from agent_env.task_step.context_ops import build_context_update_ops
from agent_env.task_step.task_step import RetryConfig, TaskStep
from agent_env.task_step.task_steps.verifiers.verifier import Grade, Verification, VerifierTaskStep


class _Score(VerifierTaskStep):
    """A verifier whose score is given."""

    type: ClassVar[str] = "result_test_score"
    entity_refs = ()

    def __init__(self, id, score=1.0, **kwargs):
        super().__init__(id, None, verifier_id=f"{id}-vid", **kwargs)
        self.fixed = score

    async def verify(self, context):
        return Verification(score=self.fixed)


class _Step(TaskStep):
    """Does nothing, fails when ``fails``, fails once when ``flaky``, or waits until cancelled when ``hangs``."""

    type: ClassVar[str] = "result_test_step"
    entity_refs = ()
    tried: ClassVar[set] = set()

    def __init__(self, id, *, fails=False, flaky=False, hangs=False, **kwargs):
        super().__init__(id, None, **kwargs)
        self.fails, self.flaky, self.hangs = fails, flaky, hangs

    async def execute(self, context):
        if self.hangs:
            await asyncio.Event().wait()
        if self.fails or (self.flaky and self.id not in _Step.tried):
            _Step.tried.add(self.id)
            raise RuntimeError(f"step {self.id} failed")
        return context


@pytest.fixture(autouse=True)
def registries(monkeypatch):
    steps = {**Config().task_step_registry(), _Score.type: _Score, _Step.type: _Step}
    monkeypatch.setattr(Config, "task_step_registry", lambda self: steps)
    monkeypatch.setattr(_Step, "tried", set())


def _stored(instance_id: str) -> dict:
    return get_task_instance_store()._doc_store.find_one(
        task_store.TASK_INSTANCES_COLLECTION, task_store.Filter.of(instance_id=instance_id))


def _without_time(entries: list[dict]) -> list[dict]:
    return [{k: v for k, v in entry.items() if k != "at"} for entry in entries]


def _bundle_outcome_before(cancelled, error, failed_steps, scores) -> Outcome:
    """bundle/run.py's ``TaskRun.outcome`` as it stood before the result rules, which v0 ports."""
    if cancelled:
        return Outcome.CANCELLED
    if error is not None or [f for f in failed_steps if not f.get("retried")]:
        return Outcome.FAILED
    if not scores:
        return Outcome.UNSCORED
    return Outcome.PASSED if all(score >= 1 for score in scores.values()) else Outcome.BELOW_THRESHOLD


# The bundle's outcome for each v0 result, as it stood: a run with no score was unscored.
_V0_OUTCOMES = {**_OUTCOMES, RunResult.GRADED: Outcome.UNSCORED}


_FAILED_STEPS = ([], [{"step_id": "a", "retried": True}], [{"step_id": "a"}],
                 [{"step_id": "a", "retried": True}, {"step_id": "b"}])
_VERIFICATIONS = ({}, {"v-vid": {"score": 1.0}}, {"v-vid": {"score": 1}}, {"v-vid": {"score": 0.99}},
                  {"v-vid": {"score": 1.0}, "w-vid": {"score": 0.0}}, {"v-vid": {"score": 2.5}},
                  {"v-vid": {"score": None}}, {"v-vid": {"score": "1"}}, {"other": {"score": 1.0}},
                  {"v-vid": {"results": []}})


@pytest.mark.parametrize(("cancelled", "error", "failed_steps", "verifications"), list(itertools.product(
    (False, True), (None, RuntimeError("boom")), _FAILED_STEPS, _VERIFICATIONS)))
def test_rules_v0_give_every_finished_bundle_run_the_outcome_the_bundle_gave_it(cancelled, error, failed_steps,
                                                                                verifications):
    """A stored v0 result keeps meaning what it meant: rules 0 still give the bundle's outcome as it stood."""
    steps = [_Score("v"), _Score("w")]
    context = TaskStepContext()
    context.metadata.update(failed_steps=failed_steps, verifications=verifications)
    scores = {key: float(v["score"]) for key, v in verifications.items() if isinstance(v.get("score"), (int, float))}
    scores = {{"v-vid": "v", "w-vid": "w"}.get(key, key): score for key, score in scores.items()}

    assert _V0_OUTCOMES[rules_v0(steps, context, error, cancelled).result] is _bundle_outcome_before(
        cancelled, error, failed_steps, scores)
    assert grade_version(steps, context, headlines=None, error=error, cancelled=cancelled)["scores"] == scores


def test_v0_names_each_outcome_by_its_result_and_says_why_a_run_is_ungraded():
    context = TaskStepContext()
    assert rules_v0([], context, None, False).result is RunResult.GRADED
    assert rules_v0([], context, RuntimeError("boom"), False) == rules_v0([], context, RuntimeError("other"), False)
    assert rules_v0([], context, RuntimeError("boom"), False).result is RunResult.UNGRADED
    assert rules_v0([], context, RuntimeError("boom"), False).cause == UNCLASSIFIED
    assert rules_v0([], context, None, True).result is RunResult.CANCELLED
    assert rules_v0([], context, None, True).cause is None
    assert RESULT_RULES_VERSION == 1 and set(RESULT_RULES) == {0, 1}


def test_a_grade_version_copies_fields_a_named_grade_has():
    assert set(GRADE_FIELDS) <= Grade.__required_keys__ | Grade.__optional_keys__


@pytest.mark.asyncio
async def test_a_run_records_one_grade_version_on_its_instance_and_none_in_its_context(local_stores):
    task = Task(id="t", version=1, steps=[_Step("a"), _Score("good", 1.0), _Score("low", 0.5, min_passing_score=0.4)])

    context = await task.run(context=TaskStepContext())

    stored = find_task_instance(context.instance_id)
    [entry] = stored.result
    assert {k: v for k, v in entry.items() if k not in ("at", "grades")} == {
        "result_rules_version": 1, "result": "graded", "cause": "none", "cause_step": None, "flags": [],
        "scores": {"good": 1.0, "low": 0.5}}
    assert set(entry["grades"]) == {"good", "low"}
    assert entry["grades"]["low"] == {
        **{field: context.metadata["grades"]["low"][field] for field in GRADE_FIELDS}, "passed": True}
    assert set(entry["grades"]["low"]) == set(GRADE_FIELDS)
    assert RESULT_KEY not in context.metadata and RESULT_KEY not in context.to_safe_dict()["metadata"]
    assert RESULT_KEY not in _stored(context.instance_id)["context"]["metadata"]


@pytest.mark.asyncio
async def test_a_task_step_that_stops_the_run_leaves_it_ungraded_and_a_tolerated_one_is_flagged(local_stores):
    failing = Task(id="t", version=1, steps=[_Step("a", fails=True), _Score("v")])
    with pytest.raises(RuntimeError):
        await failing.run(context=(failed := TaskStepContext()))
    [entry] = find_task_instance(failed.instance_id).result
    assert (entry["result"], entry["cause"], entry["cause_step"], entry["flags"]) == ("ungraded", "task_error", "a", [])

    tolerated = Task(id="t", version=1, steps=[_Step("a", fails=True, fail_task_on_error=False), _Score("v")])
    context = await tolerated.run(context=TaskStepContext())
    [entry] = find_task_instance(context.instance_id).result
    assert (entry["result"], entry["cause"], entry["flags"]) == ("passed", "none",
                                                                 [{"step_id": "a", "cause": "task_error"}])

    retried = Task(id="t", version=1, steps=[
        _Step("b", flaky=True, retry_config=RetryConfig(retry_from_step_id="b", max_retries=1)), _Score("v")])
    context = await retried.run(context=TaskStepContext())
    assert [f.get("retried") for f in context.metadata["failed_steps"]] == [True]
    assert find_task_instance(context.instance_id).result[0]["result"] == "passed"


@pytest.mark.asyncio
async def test_a_cancelled_run_is_recorded_cancelled(local_stores):
    task = Task(id="t", version=1, steps=[_Score("v"), _Step("wait", hangs=True)])
    context = TaskStepContext()
    run = asyncio.ensure_future(task.run(context=context))
    while not (context.instance_id and find_task_instance(context.instance_id).completed_steps):
        await asyncio.sleep(0.01)
    run.cancel()
    with pytest.raises(asyncio.CancelledError):
        await run

    stored = find_task_instance(context.instance_id)
    assert stored.status == "cancelled"
    [entry] = stored.result
    assert (entry["result"], entry["scores"]) == ("cancelled", {"v": 1.0})


@pytest.mark.asyncio
async def test_only_the_call_that_ends_the_run_records_its_result_and_a_resumed_run_replaces_it(local_stores):
    task = Task(id="t", version=1, steps=[_Step("a"), _Score("v"), _Step("c")])

    context = await task.run(context=TaskStepContext(), end_step=2)
    assert find_task_instance(context.instance_id).result == []
    await task.run(context=context, start_step=2, instance_id=context.instance_id)
    first = find_task_instance(context.instance_id).result
    assert [entry["result"] for entry in first] == ["passed"]

    await task.run(context=context, start_step=1, instance_id=context.instance_id)
    again = find_task_instance(context.instance_id).result
    assert len(again) == 1 and again[0]["at"] >= first[0]["at"]


def test_a_result_from_an_attempt_a_later_one_replaced_is_refused(local_stores):
    instance = register_task_instance("t", 1, 1)
    register_task_instance("t", 1, 1, instance_id=instance.instance_id)  # a retry: attempt epoch 1

    assert record_run_result(instance.instance_id, [], TaskStepContext(), headlines=None, attempt_epoch=0) is None
    assert find_task_instance(instance.instance_id).result == []
    assert record_run_result(instance.instance_id, [], TaskStepContext(), headlines=None,
                             attempt_epoch=1)["result"] == "ungraded"
    assert record_run_result(instance.instance_id, [], TaskStepContext(), headlines=None)["cause"] == "none"


def test_a_rerun_clears_the_result_until_it_ends_again(local_stores):
    instance = register_task_instance("t", 1, 1)
    record_run_result(instance.instance_id, [], TaskStepContext(), headlines=None)

    register_task_instance("t", 1, 1, instance_id=instance.instance_id)

    assert find_task_instance(instance.instance_id).result == []


@pytest.mark.asyncio
async def test_a_run_an_eval_submitted_names_its_slot_and_attempt_on_its_instance(local_stores):
    slot = {"eval_instance_id": "evals/e-k3m8q1zt", "slot": "t@1#2", "attempt": 3}
    task = Task(id="t", version=1, steps=[_Score("v")])

    context = TaskStepContext()
    context.metadata[EVAL_SLOT_KEY] = dict(slot)
    await task.run(context=context)

    stored = find_task_instance(context.instance_id)
    assert (stored.eval_instance_id, stored.slot, stored.attempt) == ("evals/e-k3m8q1zt", "t@1#2", 3)
    register_task_instance("t", 1, 1, instance_id=context.instance_id)  # continued outside its eval
    assert find_task_instance(context.instance_id).slot == "t@1#2"
    plain = await task.run(context=TaskStepContext())
    assert find_task_instance(plain.instance_id).eval_instance_id is None


@pytest.mark.parametrize("eval_slot", [
    {"eval_instance_id": "e", "slot": "t@1#1"},
    {"eval_instance_id": "e", "slot": "t@1#1", "attempt": 0},
    {"eval_instance_id": "e", "slot": "t@1#1", "attempt": True},
    {"eval_instance_id": "e", "slot": "t@1#1", "attempt": "1"},
    {"eval_instance_id": "e", "slot": 2, "attempt": 1},
    {"eval_instance_id": "e", "slot": "t@1#1", "attempt": 1, "extra": 1},
    "e:t@1#1:1",
])
def test_a_malformed_eval_slot_is_refused_before_anything_is_written(local_stores, eval_slot):
    with pytest.raises(ValueError, match=EVAL_SLOT_KEY):
        register_task_instance("t", 1, 1, eval_slot=eval_slot)
    assert task_store.task_instances("t") == []


@pytest.mark.asyncio
async def test_every_worker_records_the_same_result_for_the_same_run(local_stores, monkeypatch):
    """Task.run (task run, run BUNDLE), LocalRunner (eval run and task run through the configured runner) and a worker
    that dispatches the steps itself, as AgentEnvHub's does, then records the result through the shared function, each
    deciding by the task's headline."""
    def build():
        return Task(id="t", version=1, steps=[
            _Step("a"), _Step("b", fails=True, fail_task_on_error=False), _Score("good", 1.0), _Score("low", 0.25)],
            headline_verifiers=["good"])

    direct = await build().run(context=TaskStepContext())

    monkeypatch.setattr(Task, "get", classmethod(lambda cls, task_id, version=None: build()))
    runner = LocalRunner(workers=1)
    await runner.start()
    try:
        handle = await runner.submit("t", 1)
        while not (record := await runner.status(handle.run_id)) or not record.status.is_terminal:
            await asyncio.sleep(0.02)
    finally:
        await runner.stop()
    assert record.status is RunStatus.FAILED

    task = build()
    instance = register_task_instance(task.id, task.version, len(task.steps))
    context = TaskStepContext()
    context.instance_id = instance.instance_id
    for step in task.steps:
        before = TaskStepContext.from_dict(context.to_dict())
        try:
            context = await step.execute(context) or context
        except RuntimeError as exc:
            context.metadata.setdefault("failed_steps", []).append({"step_id": step.id, "error": str(exc)})
        await record_step_complete(instance.instance_id, step.id, build_context_update_ops(before, context),
                                   len(task.steps), datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC"),
                                   TaskStepStatus.SUCCESS)
    await record_run_end(instance.instance_id, task.steps, context, instance.attempt_epoch,
                         headlines=task.headline_verifiers)

    results = [_without_time(find_task_instance(i).result)
               for i in (direct.instance_id, handle.instance_id, instance.instance_id)]
    assert results[0] == results[1] == results[2]
    assert (results[0][0]["result"], results[0][0]["flags"]) == ("passed", [{"step_id": "b", "cause": "task_error"}])


def _blocking_first_write(monkeypatch):
    """The first result write waits until released; every call is kept."""
    release, calls = threading.Event(), []

    def write(instance_id, steps, context, **kwargs):
        calls.append(kwargs)
        if len(calls) == 1:
            release.wait(10)
        return record_run_result(instance_id, steps, context, **kwargs)

    monkeypatch.setattr(result_module, "record_run_result", write)
    return release, calls


async def _until(done, what: str, seconds: float = 10.0):
    deadline = asyncio.get_running_loop().time() + seconds
    while not done():
        assert asyncio.get_running_loop().time() < deadline, f"no {what} within {seconds} s"
        await asyncio.sleep(0.01)


@pytest.mark.asyncio
async def test_a_cancel_while_the_result_is_written_lets_it_land_then_records_the_run_cancelled(local_stores,
                                                                                               monkeypatch):
    """A caller takes a Task.run that raises CancelledError as cancelled, so its result says so too."""
    release, calls = _blocking_first_write(monkeypatch)
    context = TaskStepContext()
    run = asyncio.ensure_future(Task(id="t", version=1, steps=[_Score("v")]).run(context=context))
    await _until(lambda: calls, "result write")
    run.cancel()
    await asyncio.sleep(0.05)
    release.set()
    with pytest.raises(asyncio.CancelledError):
        await run

    assert [kwargs.get("cancelled", False) for kwargs in calls] == [False, True]
    [entry] = find_task_instance(context.instance_id).result
    assert (entry["result"], entry["scores"]) == ("cancelled", {"v": 1.0})


@pytest.mark.asyncio
async def test_a_cancel_racing_the_end_of_the_result_write_still_records_the_run_cancelled(local_stores, monkeypatch):
    """The cancel lands as the write returns, so either side may see the other first; one of them records it."""
    loop = asyncio.get_running_loop()
    for _ in range(20):
        runs = []

        def write(instance_id, steps, context, **kwargs):
            entry = record_run_result(instance_id, steps, context, **kwargs)
            if not kwargs.get("cancelled"):
                loop.call_soon_threadsafe(runs[0].cancel)
            return entry

        monkeypatch.setattr(result_module, "record_run_result", write)
        context = TaskStepContext()
        runs.append(asyncio.ensure_future(Task(id="t", version=1, steps=[_Score("v")]).run(context=context)))
        with pytest.raises(asyncio.CancelledError):
            await runs[0]
        assert [e["result"] for e in find_task_instance(context.instance_id).result] == ["cancelled"]


@pytest.mark.asyncio
async def test_localrunners_cancel_during_the_result_write_ends_canceled_and_recorded_cancelled(local_stores,
                                                                                               monkeypatch):
    """LocalRunner cancels a run (twice, coalesced): the run waits for its write, then is recorded cancelled."""
    release, calls = _blocking_first_write(monkeypatch)
    monkeypatch.setattr(Task, "get", classmethod(lambda cls, task_id, version=None: Task(
        id="t", version=1, steps=[_Score("v")])))
    runner = LocalRunner(workers=1)
    await runner.start()
    try:
        handle = await runner.submit("t", 1)
        await _until(lambda: calls, "result write")
        assert await runner.cancel(handle.run_id)
        await asyncio.sleep(0.05)
        release.set()
        while not (record := await runner.status(handle.run_id)) or not record.status.is_terminal:
            await asyncio.sleep(0.02)
        await _until(lambda: [e["result"] for e in find_task_instance(handle.instance_id).result] == ["cancelled"],
                     "cancelled result")
    finally:
        release.set()
        await runner.stop()
    assert record.status is RunStatus.CANCELED


@pytest.mark.asyncio
async def test_a_result_write_that_hangs_holds_up_no_other_run(local_stores, monkeypatch):
    release, calls = _blocking_first_write(monkeypatch)
    stuck = asyncio.ensure_future(Task(id="t", version=1, steps=[_Score("v")]).run(context=TaskStepContext()))
    await _until(lambda: calls, "result write")

    other = await asyncio.wait_for(Task(id="t", version=1, steps=[_Score("v", 0.5)]).run(context=TaskStepContext()), 5)

    assert [e["result"] for e in find_task_instance(other.instance_id).result] == ["below_threshold"]
    release.set()
    await stuck


def test_a_bundle_runs_late_cancel_mark_leaves_a_newer_attempts_status_and_result(local_stores):
    instance = register_task_instance("t", 1, 1)
    context = TaskStepContext()
    context.instance_id = instance.instance_id
    run = TaskRun(entry=None, task=Task(id="t", version=1, steps=[_Score("v")]), context=context, error=None,
                  duration=0.0, cancelled=True, attempt_epoch=0)
    retry = register_task_instance("t", 1, 1, instance_id=instance.instance_id)
    record_run_result(instance.instance_id, [], TaskStepContext(), headlines=None, attempt_epoch=retry.attempt_epoch)

    _mark_cancelled((run,), "Ctrl-C")

    stored = find_task_instance(instance.instance_id)
    assert (stored.status, [entry["result"] for entry in stored.result]) == ("running", ["ungraded"])


def test_a_cancelled_run_is_marked_with_its_result_in_one_write(local_stores, monkeypatch):
    """Status and result never disagree, and a running run, a completed one and a later attempt's each take what they
    should: cancelled and cancelled, completed and cancelled, and nothing."""
    writes = []
    real = task_store.TaskInstanceStore.record_task_cancelled_sync
    monkeypatch.setattr(task_store.TaskInstanceStore, "record_task_cancelled_sync",
                        lambda self, *args, **kwargs: writes.append(args) or real(self, *args, **kwargs))
    running, completed, newer = (register_task_instance("t", 1, 1) for _ in range(3))
    get_task_instance_store()._doc_store.update(task_store.TASK_INSTANCES_COLLECTION,
                                                task_store.Filter.of(instance_id=completed.instance_id),
                                                task_store.UpdateSpec(set={"status": "completed"}))
    register_task_instance("t", 1, 1, instance_id=newer.instance_id)  # attempt 1 owns it now

    for instance in (running, completed, newer):
        record_cancelled_run(instance.instance_id, "Ctrl-C", "2026-11-29 12:00 UTC", [], TaskStepContext(),
                             attempt_epoch=0)

    stored = [find_task_instance(i.instance_id) for i in (running, completed, newer)]
    assert [(i.status, _results_of(i)) for i in stored] == [
        ("cancelled", ["cancelled"]), ("completed", ["cancelled"]), ("running", [])]
    assert len(writes) == 3


def _results_of(instance):
    return [entry["result"] for entry in instance.result]


@pytest.mark.asyncio
async def test_the_cancel_follows_a_result_write_answered_as_failed(monkeypatch):
    """A write answered as failed may have landed, so the cancel is recorded after it whatever its answer."""
    release, calls = threading.Event(), []

    def answered_failed(*args, **kwargs):
        calls.append(kwargs)
        if len(calls) == 1:
            release.wait(10)

    monkeypatch.setattr(result_module, "record_run_result", answered_failed)
    end = asyncio.ensure_future(record_run_end("i", [], TaskStepContext(), 0, headlines=None))
    await _until(lambda: calls, "result write")
    end.cancel()
    await asyncio.sleep(0.05)
    release.set()
    with pytest.raises(asyncio.CancelledError):
        await end
    assert [kwargs.get("cancelled", False) for kwargs in calls] == [False, True]
