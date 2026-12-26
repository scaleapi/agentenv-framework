"""LocalRunner (in-process): submit runs Task.run() in this process, bounded by a worker
semaphore. Task execution is Task.run()'s job and covered elsewhere; what these tests pin
is the dispatch layer — a submit that returns before the work finishes, terminal-state
bookkeeping, bounded concurrency, real cancellation, and orphan reconciliation on start().
"""

import asyncio
import os
import socket
import subprocess
import sys
from datetime import datetime, timedelta, timezone

import pytest

from agent_env.config import configure, reset_config, set_document_store
from agent_env.config.runtime import Config
from agent_env.runner import execution, store as run_store
from agent_env.runner.local_runner import ORPHANED_ERROR, LocalRunner
from agent_env.runner.runner import KEEP_KEY, RunRecord, RunStatus
from agent_env.store import Filter, UpdateSpec
from agent_env.store.document_store.sqlite_document_store import LocalSqliteDocumentStore
from agent_env.task import Task
from agent_env.task.store import (
    TASK_INSTANCES_COLLECTION,
    TaskInstanceStore,
    find_task_instance,
    new_instance_id,
    register_task_instance,
)
from agent_env.task.teardown import TeardownReport
from agent_env.task_step.review_store import get_review_store
from agent_env.task_step.task_step import TaskStep
from agent_env.task_step.task_steps.review import ReviewTaskStep
from tst.runner import conformance


@pytest.fixture
def docs(tmp_path):
    configure()
    store = LocalSqliteDocumentStore(str(tmp_path / "documents.db"))
    set_document_store(store)
    run_store.ensure_indexes()
    yield store
    reset_config()


class _FakeTask:
    """Stands in for a stored Task; records how Task.run() was invoked."""

    def __init__(self, on_run=None, failed_steps=None):
        self.on_run = on_run
        self.failed_steps = failed_steps
        self.calls = []

    async def run(self, **kwargs):
        self.calls.append(kwargs)
        if self.on_run:
            await self.on_run(kwargs)
        ctx = kwargs.get("context")
        if self.failed_steps and ctx is not None:
            ctx.metadata["failed_steps"] = self.failed_steps
        return ctx


def _install_task(monkeypatch, task):
    from agent_env.task import Task
    monkeypatch.setattr(Task, "get", classmethod(lambda cls, tid, ver=None: task))


async def _drain(runner, run_id, timeout=5.0):
    """Wait for a run to reach a terminal state."""
    deadline = asyncio.get_event_loop().time() + timeout
    while asyncio.get_event_loop().time() < deadline:
        rec = await runner.status(run_id)
        if rec and rec.status.is_terminal:
            return rec
        await asyncio.sleep(0.02)
    raise AssertionError(f"run {run_id} never reached a terminal state")


@pytest.mark.asyncio
async def test_submit_runs_the_task_and_completes(docs, monkeypatch):
    task = _FakeTask()
    _install_task(monkeypatch, task)

    runner = LocalRunner(workers=1)
    await runner.start()
    handle = await runner.submit("t1", 1, agent_model="claude-x")
    assert handle.run_id.startswith("local-")
    assert handle.instance_id                       # minted at submit, so a caller can link now
    try:
        rec = await _drain(runner, handle.run_id)
    finally:
        await runner.stop()

    assert rec.status is RunStatus.COMPLETED
    kw = task.calls[0]                              # the overrides + run identity reached Task.run()
    assert kw["agent_model"] == "claude-x"
    assert kw["instance_id"] == handle.instance_id
    assert kw["context"].metadata["workflow_id"] == handle.run_id
    assert kw["context"].metadata["runner"] == "local"


@pytest.mark.asyncio
async def test_failed_steps_mark_the_run_failed(docs, monkeypatch):
    # One well-formed entry and one malformed (non-dict) one: the malformed entry must
    # count as a failure, not crash _finish into a misreported outcome.
    _install_task(monkeypatch, _FakeTask(
        failed_steps=[{"step_id": "deploy_env", "error": "boom"}, "legacy-string-entry"],
    ))
    runner = LocalRunner(workers=1)
    await runner.start()
    handle = await runner.submit("t1", 1)
    try:
        rec = await _drain(runner, handle.run_id)
    finally:
        await runner.stop()
    # a step can fail without raising (fail_task_on_error=False); failed_steps is the
    # authoritative signal, whichever runner executed the task
    assert rec.status is RunStatus.FAILED
    assert "deploy_env" in rec.error and "AttributeError" not in rec.error


@pytest.mark.asyncio
async def test_retried_failed_steps_do_not_fail_the_run(docs, monkeypatch):
    # A failure the scheduler recovered via retry_config stays in failed_steps as audit,
    # flagged `retried`; it must not turn a recovered run into FAILED.
    _install_task(monkeypatch, _FakeTask(
        failed_steps=[{"step_id": "prompt", "error": "flaky", "retried": True}],
    ))
    runner = LocalRunner(workers=1)
    await runner.start()
    handle = await runner.submit("t1", 1)
    try:
        rec = await _drain(runner, handle.run_id)
    finally:
        await runner.stop()
    assert rec.status is RunStatus.COMPLETED


@pytest.mark.asyncio
async def test_raising_task_marks_the_run_failed(docs, monkeypatch):
    async def boom(_kw):
        raise RuntimeError("sandbox exploded")
    _install_task(monkeypatch, _FakeTask(on_run=boom))

    runner = LocalRunner(workers=1)
    await runner.start()
    handle = await runner.submit("t1", 1)
    try:
        rec = await _drain(runner, handle.run_id)
    finally:
        await runner.stop()
    assert rec.status is RunStatus.FAILED
    assert "sandbox exploded" in rec.error


@pytest.mark.asyncio
async def test_missing_task_fails_the_run_not_the_runner(docs, monkeypatch):
    from agent_env.task import Task
    monkeypatch.setattr(Task, "get", classmethod(lambda cls, tid, ver=None: None))

    runner = LocalRunner(workers=1)
    await runner.start()
    handle = await runner.submit("nope", 1)
    try:
        rec = await _drain(runner, handle.run_id)
        second = await runner.submit("nope", 1)     # the runner must still be usable
        rec2 = await _drain(runner, second.run_id)
    finally:
        await runner.stop()
    assert rec.status is RunStatus.FAILED and "not found" in rec.error
    assert rec2.status is RunStatus.FAILED


@pytest.mark.asyncio
async def test_workers_bound_concurrency(docs, monkeypatch):
    """workers=N means at most N runs execute Task.run() at once — the semaphore is the queue."""
    gauge = {"cur": 0, "max": 0}

    async def track(_kw):
        gauge["cur"] += 1
        gauge["max"] = max(gauge["max"], gauge["cur"])
        await asyncio.sleep(0.15)
        gauge["cur"] -= 1

    _install_task(monkeypatch, _FakeTask(on_run=track))
    runner = LocalRunner(workers=2)
    await runner.start()
    handles = [await runner.submit("t1", 1) for _ in range(4)]
    try:
        for h in handles:
            await _drain(runner, h.run_id)
    finally:
        await runner.stop()
    assert gauge["max"] == 2, f"ran {gauge['max']} at once, expected 2"


@pytest.mark.asyncio
async def test_a_worker_can_start_the_next_run_while_the_previous_run_tears_down(docs, monkeypatch):
    tearing_down, release = asyncio.Event(), asyncio.Event()

    async def teardown_run(context):
        tearing_down.set()
        await release.wait()
        return TeardownReport()

    monkeypatch.setattr(execution, "teardown_run", teardown_run)
    _install_task(monkeypatch, _FakeTask())
    runner = LocalRunner(workers=1)
    try:
        await runner.submit("t1", 1)
        await asyncio.wait_for(tearing_down.wait(), 5)
        second = await runner.submit("t1", 1)
        assert (await _drain(runner, second.run_id)).status is RunStatus.COMPLETED
    finally:
        release.set()
        await runner.stop()


@pytest.mark.asyncio
async def test_with_no_workers_configured_it_runs_two_at_once_unless_a_caller_admits_more(docs, monkeypatch):
    gauge = {"cur": 0, "max": 0}

    async def track(_kw):
        gauge["cur"] += 1
        gauge["max"] = max(gauge["max"], gauge["cur"])
        await asyncio.sleep(0.15)
        gauge["cur"] -= 1

    _install_task(monkeypatch, _FakeTask(on_run=track))
    runner = LocalRunner()
    assert (runner.workers, runner.workers_limit) == (2, None)
    runner.admit(3)
    runner.admit(1)
    handles = [await runner.submit("t1", 1) for _ in range(5)]
    try:
        for h in handles:
            await _drain(runner, h.run_id)
    finally:
        await runner.stop()
    assert (gauge["max"], runner.workers) == (3, 3)


@pytest.mark.asyncio
async def test_settle_waits_for_the_teardown_of_a_run_already_marked_ended(docs, monkeypatch):
    torn_down = asyncio.Event()

    async def slow_teardown(run_id, context):
        await asyncio.sleep(0.3)
        torn_down.set()

    _install_task(monkeypatch, _FakeTask())
    monkeypatch.setattr(execution, "teardown_and_log", slow_teardown)
    runner = LocalRunner(workers=1)
    handle = await runner.submit("t1", 1)
    try:
        assert (await _drain(runner, handle.run_id)).status is RunStatus.COMPLETED
        assert not torn_down.is_set()
        await asyncio.wait_for(runner.settle([handle.run_id, "no-such-run"]), 5)
        assert torn_down.is_set()
    finally:
        await runner.stop()


@pytest.mark.asyncio
async def test_a_stopped_runner_runs_and_cancels_again(docs, monkeypatch):
    started = asyncio.Event()

    async def slow(_kw):
        started.set()
        await asyncio.sleep(30)

    _install_task(monkeypatch, _FakeTask(on_run=slow))
    runner = LocalRunner(workers=1)
    await runner.stop()
    handle = await runner.submit("t1", 1)
    try:
        await asyncio.wait_for(started.wait(), 5)
        assert await runner.cancel(handle.run_id) is True
        assert (await _drain(runner, handle.run_id)).status is RunStatus.CANCELED
    finally:
        await runner.stop()


def test_configured_workers_are_a_ceiling_a_caller_is_refused_above():
    runner = LocalRunner(workers=2)
    runner.admit(2)
    with pytest.raises(ValueError, match="runs at most 2 runs at once"):
        runner.admit(3)
    assert (runner.workers, runner.workers_limit) == (2, 2)


@pytest.mark.asyncio
async def test_cancel_preempts_a_running_task(docs, monkeypatch):
    """Cancel actually stops the work — Task.run() is preempted at its current await, so a
    later step never runs (not just a relabel to CANCELED)."""
    started = asyncio.Event()
    ran_to_end = []

    async def slow(_kw):
        started.set()
        await asyncio.sleep(2)
        ran_to_end.append(1)                        # must NOT happen

    _install_task(monkeypatch, _FakeTask(on_run=slow))
    runner = LocalRunner(workers=1)
    await runner.start()
    handle = await runner.submit("t1", 1)
    await asyncio.wait_for(started.wait(), 2)
    assert await runner.cancel(handle.run_id) is True
    rec = await _drain(runner, handle.run_id)
    await runner.stop()
    assert rec.status is RunStatus.CANCELED
    assert ran_to_end == [], "cancel did not preempt the in-flight task"


@pytest.mark.asyncio
async def test_cancel_a_queued_run_before_it_starts(docs, monkeypatch):
    started = asyncio.Event()

    async def block(_kw):
        started.set()
        await asyncio.sleep(2)

    task = _FakeTask(on_run=block)
    _install_task(monkeypatch, task)
    runner = LocalRunner(workers=1)
    await runner.start()
    await runner.submit("t1", 1)
    await asyncio.wait_for(started.wait(), 2)        # blocker holds the one slot
    waiting = await runner.submit("t1", 1)           # no free slot → QUEUED

    await asyncio.sleep(0.05)
    assert (await runner.status(waiting.run_id)).status is RunStatus.QUEUED
    assert await runner.cancel(waiting.run_id) is True
    rec = await _drain(runner, waiting.run_id)            # _run records CANCELED once its wait is interrupted
    assert rec.status is RunStatus.CANCELED
    assert await runner.cancel(waiting.run_id) is False   # already terminal
    await runner.stop()
    assert len(task.calls) == 1, "the queued run must never have executed"


@pytest.mark.asyncio
async def test_cancel_racing_completion_reports_completed(docs, monkeypatch):
    """A cancel that lands as the run finishes must report COMPLETED, not CANCELED — the work
    (and its side effects) are done, so `_run` honors the completed Task.run() over the cancel.

    The window is exact: Task.run() has finished but `_run` hasn't persisted COMPLETED. We hit
    it deterministically by scheduling the cancel from inside the work itself, so it fires after
    run_task is done (can no longer be cancelled) but before `_run` resumes."""
    ran = []
    holder = {}

    async def work(_kw):
        ran.append(1)
        asyncio.get_running_loop().call_soon(holder["cancel"])

    _install_task(monkeypatch, _FakeTask(on_run=work))
    runner = LocalRunner(workers=1)
    await runner.start()
    handle = await runner.submit("t1", 1)
    holder["cancel"] = lambda: runner._inflight[handle.run_id].cancel()
    rec = await _drain(runner, handle.run_id)
    await runner.stop()
    assert rec.status is RunStatus.COMPLETED
    assert ran == [1]                                     # the work actually finished


def _exited_pid() -> int:
    gone = subprocess.Popen([sys.executable, "-c", "pass"])
    gone.wait()
    return gone.pid


def _insert_owned_run(docs, run_id, runner, instance_id, pid, host=None, seen=None, task_id="t", renews=None):
    record = RunRecord(run_id=run_id, runner=runner, task_id=task_id, task_version=1, instance_id=instance_id,
                       status=RunStatus.RUNNING)
    owner = {"host": host or socket.gethostname(), "pid": pid, **({"seen": seen.isoformat()} if seen else {})}
    if renews if renews is not None else runner == run_store.EPISODE_RUNNER:
        owner[run_store.OWNER_RENEWS] = True
    docs.insert(run_store.RUNS_COLLECTION, {**record.to_dict(), "owner": owner})


@pytest.mark.asyncio
async def test_start_fails_a_run_left_running_by_a_previous_process(docs):
    # A run the prior process left mid-flight: a fresh process can't be executing it.
    run_store.insert_run(RunRecord(run_id="orphan", runner="local", task_id="t",
                                   task_version=1, instance_id="i", status=RunStatus.RUNNING))
    runner = LocalRunner(workers=1)
    await runner.start()
    await runner.stop()
    rec = run_store.get_run("orphan")
    assert rec.status is RunStatus.FAILED
    assert "restart" in rec.error


@pytest.mark.asyncio
async def test_start_spares_the_runs_a_live_runner_owns_and_fails_a_dead_processes(docs, monkeypatch):
    started = asyncio.Event()

    async def on_run(_):
        started.set()
        await asyncio.sleep(30)

    _install_task(monkeypatch, _FakeTask(on_run=on_run))
    _insert_owned_run(docs, "orphan", "local", "i", _exited_pid())
    owner = LocalRunner(workers=1)
    handle = await owner.submit("t1", 1)
    await asyncio.wait_for(started.wait(), 5)
    explorer = LocalRunner(workers=1)
    try:
        await explorer.start()
        assert (await explorer.status(handle.run_id)).status is RunStatus.RUNNING
        assert run_store.get_run("orphan").status is RunStatus.FAILED
    finally:
        await explorer.stop()
        await owner.stop()


@pytest.mark.asyncio
async def test_only_the_runner_running_a_run_can_cancel_it(docs, monkeypatch):
    torn_down, started, release, cancelled = [], asyncio.Event(), asyncio.Event(), asyncio.Event()

    async def teardown_run(context):
        torn_down.append(context.metadata["workflow_id"])
        return TeardownReport()

    async def on_run(kwargs):
        started.set()
        try:
            await release.wait()
        except asyncio.CancelledError:
            cancelled.set()
            raise

    monkeypatch.setattr(execution, "teardown_run", teardown_run)
    _install_task(monkeypatch, _FakeTask(on_run=on_run))
    owner, other = LocalRunner(workers=2), LocalRunner(workers=1)
    finishes, stopped = await owner.submit("t1", 1), await owner.submit("t1", 1)
    try:
        await asyncio.wait_for(started.wait(), 5)
        assert await other.cancel(finishes.run_id) is False
        assert run_store.get_run(finishes.run_id).status is RunStatus.RUNNING and not cancelled.is_set()
        assert await owner.cancel(stopped.run_id) is True
        assert (await _drain(owner, stopped.run_id)).status is RunStatus.CANCELED and cancelled.is_set()
        release.set()
        assert (await _drain(owner, finishes.run_id)).status is RunStatus.COMPLETED
        await _settled(owner, finishes.run_id)
    finally:
        await other.stop()
        await owner.stop()

    assert sorted(torn_down) == sorted([finishes.run_id, stopped.run_id])


async def _until(condition, timeout=5.0):
    deadline = asyncio.get_event_loop().time() + timeout
    while not condition():
        if asyncio.get_event_loop().time() > deadline:
            raise AssertionError("condition never held")
        await asyncio.sleep(0.01)


@pytest.mark.asyncio
async def test_a_run_owned_on_another_host_is_failed_once_its_owner_stops_seeing_it(docs, monkeypatch):
    monkeypatch.setattr(LocalRunner, "OWNER_SEEN_SECONDS", 0.01)
    monkeypatch.setattr(LocalRunner, "OWNER_LEASE_SECONDS", 0.5)
    now = datetime.now(timezone.utc)
    for run_id, seen in (("gone", now - timedelta(seconds=10)), ("going", now)):
        record = RunRecord(run_id=run_id, runner="local", task_id="t", task_version=1, instance_id=run_id,
                           status=RunStatus.RUNNING)
        docs.insert(run_store.RUNS_COLLECTION, {**record.to_dict(), "owner": {"host": "elsewhere", "pid": 1,
                                                                             "seen": seen.isoformat()}})
    runner = LocalRunner(workers=1)
    try:
        await runner.start()
        assert (run_store.get_run("gone").status, run_store.get_run("going").status) == (RunStatus.FAILED,
                                                                                        RunStatus.RUNNING)
        await _until(lambda: run_store.get_run("going").status is RunStatus.FAILED)
    finally:
        await runner.stop()


@pytest.mark.asyncio
async def test_a_runner_keeps_seeing_the_runs_it_is_running(docs, monkeypatch):
    monkeypatch.setattr(LocalRunner, "OWNER_SEEN_SECONDS", 0.01)
    started = asyncio.Event()

    async def on_run(_):
        started.set()
        await asyncio.sleep(30)

    _install_task(monkeypatch, _FakeTask(on_run=on_run))
    runner = LocalRunner(workers=1)
    handle = await runner.submit("t1", 1)
    try:
        await asyncio.wait_for(started.wait(), 5)
        first_seen = run_store.get_run(handle.run_id).owner["seen"]
        await _until(lambda: run_store.get_run(handle.run_id).owner["seen"] > first_seen)
    finally:
        await runner.stop()


@pytest.mark.asyncio
async def test_start_reconciles_an_orphan_behind_many_terminal_runs(docs):
    # Reconcile is by status, not a window of the newest records: an orphan older than a
    # large backlog of finished runs must still be failed.
    run_store.insert_run(RunRecord(run_id="old-orphan", runner="local", task_id="t",
                                   task_version=1, instance_id="i", status=RunStatus.RUNNING))
    for i in range(600):
        run_store.insert_run(RunRecord(run_id=f"done-{i}", runner="local", task_id="t",
                                       task_version=1, instance_id="i", status=RunStatus.COMPLETED))
    runner = LocalRunner(workers=1)
    await runner.start()
    await runner.stop()
    assert run_store.get_run("old-orphan").status is RunStatus.FAILED


async def _settled(runner, run_id, timeout=5.0):
    """Wait for a run's task to finish, teardown included: its terminal state is recorded first."""
    deadline = asyncio.get_event_loop().time() + timeout
    while run_id in runner._inflight:
        if asyncio.get_event_loop().time() > deadline:
            raise AssertionError(f"run {run_id} never finished")
        await asyncio.sleep(0.02)


@pytest.mark.asyncio
@pytest.mark.parametrize("ending", ["completes", "raises", "is cancelled"])
async def test_what_a_run_deployed_is_torn_down_however_it_ends(docs, monkeypatch, ending):
    torn_down = []

    async def teardown_run(context):
        torn_down.append(context.metadata["workflow_id"])
        return TeardownReport()

    monkeypatch.setattr(execution, "teardown_run", teardown_run)
    started = asyncio.Event()

    async def on_run(_):
        started.set()
        if ending == "raises":
            raise RuntimeError("boom")
        if ending == "is cancelled":
            await asyncio.sleep(30)

    _install_task(monkeypatch, _FakeTask(on_run=on_run))
    runner = LocalRunner(workers=1)
    await runner.start()
    handle = await runner.submit("t1", 1)
    try:
        if ending == "is cancelled":
            await asyncio.wait_for(started.wait(), 5)
            await runner.cancel(handle.run_id)
        await _drain(runner, handle.run_id)
        await _settled(runner, handle.run_id)
    finally:
        await runner.stop()

    assert torn_down == [handle.run_id]


@pytest.mark.asyncio
@pytest.mark.parametrize(("ending", "torn_down_count"), [("completes", 0), ("is cancelled", 1)])
async def test_a_kept_run_is_left_up_unless_it_is_cancelled(docs, monkeypatch, ending, torn_down_count):
    torn_down = []

    async def teardown_run(context):
        torn_down.append(context)
        return TeardownReport()

    async def on_run(_):
        started.set()
        if ending == "is cancelled":
            await asyncio.sleep(30)

    monkeypatch.setattr(execution, "teardown_run", teardown_run)
    started = asyncio.Event()
    _install_task(monkeypatch, _FakeTask(on_run=on_run))
    runner = LocalRunner(workers=1)
    handle = await runner.submit("t1", 1, metadata={KEEP_KEY: True})
    try:
        if ending == "is cancelled":
            await asyncio.wait_for(started.wait(), 5)
            await runner.cancel(handle.run_id)
        await _drain(runner, handle.run_id)
        await _settled(runner, handle.run_id)
    finally:
        await runner.stop()

    assert len(torn_down) == torn_down_count


@pytest.mark.asyncio
async def test_a_run_given_an_instance_continues_it_from_its_stored_context(docs, monkeypatch):
    from agent_env.task.store import register_task_instance, seed_task_instance_context
    from agent_env.task_step.context import TaskStepContext

    from agent_env.task import Task

    register_task_instance("t1", 3, 2, 1, instance_id="inst-1")
    seed_task_instance_context("inst-1", TaskStepContext(metadata={"done": "s0"}))
    task, versions = _FakeTask(), []
    monkeypatch.setattr(Task, "get", classmethod(lambda cls, tid, ver=None: versions.append(ver) or task))
    runner = LocalRunner(workers=1)
    handle = await runner.submit("t1", metadata={"start_step": 1}, instance_id="inst-1")
    try:
        await _drain(runner, handle.run_id)
    finally:
        await runner.stop()

    [call] = task.calls
    assert handle.instance_id == call["instance_id"] == "inst-1"
    assert (call["start_step"], call["context"].metadata["done"], versions) == (1, "s0", [3])


@pytest.mark.asyncio
async def test_a_run_given_an_instance_of_another_version_fails_without_running(docs, monkeypatch):
    from agent_env.task.store import register_task_instance

    register_task_instance("t1", 3, 2, 1, instance_id="inst-1")
    task = _FakeTask()
    _install_task(monkeypatch, task)
    runner = LocalRunner(workers=1)
    handle = await runner.submit("t1", 4, instance_id="inst-1")
    try:
        record = await _drain(runner, handle.run_id)
    finally:
        await runner.stop()

    assert record.status is RunStatus.FAILED and "is a run of t1 v3, not of t1 v4" in record.error
    assert task.calls == []


@pytest.mark.asyncio
async def test_stop_lets_a_teardown_under_way_finish(docs, monkeypatch):
    tearing, finished = asyncio.Event(), []

    async def teardown_run(context):
        tearing.set()
        await asyncio.sleep(0.3)
        finished.append(context.metadata["workflow_id"])
        return TeardownReport()

    monkeypatch.setattr(execution, "teardown_run", teardown_run)
    _install_task(monkeypatch, _FakeTask())
    runner = LocalRunner(workers=1)
    await runner.start()
    handle = await runner.submit("t1", 1)
    await asyncio.wait_for(tearing.wait(), 5)

    await runner.stop()

    assert finished == [handle.run_id]


@pytest.mark.asyncio
async def test_a_teardown_that_never_ends_is_given_up_on_so_stop_ends(docs, monkeypatch):
    tearing = asyncio.Event()

    async def teardown_run(context):
        tearing.set()
        await asyncio.sleep(3600)

    monkeypatch.setattr(execution, "teardown_run", teardown_run)
    monkeypatch.setattr(LocalRunner, "TEARDOWN_WAIT_SECONDS", 0.2)
    _install_task(monkeypatch, _FakeTask())
    runner = LocalRunner(workers=1)
    await runner.start()
    await runner.submit("t1", 1)
    await asyncio.wait_for(tearing.wait(), 5)

    await asyncio.wait_for(runner.stop(), 5)

    assert not runner._inflight



@pytest.mark.asyncio
async def test_a_teardown_gets_its_whole_wait_however_long_the_run_took_to_stop(docs, monkeypatch):
    finished = []

    async def teardown_run(context):
        await asyncio.sleep(0.3)
        finished.append(context.metadata["workflow_id"])
        return TeardownReport()

    async def slow_to_stop(_):
        try:
            await asyncio.sleep(3600)
        except asyncio.CancelledError:
            await asyncio.sleep(0.3)  # a step that takes a while to unwind
            raise

    monkeypatch.setattr(execution, "teardown_run", teardown_run)
    monkeypatch.setattr(LocalRunner, "TEARDOWN_WAIT_SECONDS", 0.5)
    _install_task(monkeypatch, _FakeTask(on_run=slow_to_stop))
    runner = LocalRunner(workers=1)
    await runner.start()
    handle = await runner.submit("t1", 1)
    await asyncio.sleep(0.1)

    await asyncio.wait_for(runner.stop(), 5)

    assert finished == [handle.run_id]



@pytest.mark.asyncio
async def test_stop_ends_even_when_a_step_ignores_its_cancel(docs, monkeypatch):
    torn_down_at = []

    async def teardown_run(context):
        torn_down_at.append(asyncio.get_running_loop().time())
        return TeardownReport()

    started = asyncio.Event()

    loop = asyncio.get_running_loop()
    gives_up_at = loop.time() + 1.5

    async def stubborn(_):
        started.set()
        while loop.time() < gives_up_at:  # swallows every cancel for 1.5 s, then ends so the loop can close
            try:
                await asyncio.sleep(gives_up_at - loop.time())
            except asyncio.CancelledError:
                continue

    monkeypatch.setattr(execution, "teardown_run", teardown_run)
    monkeypatch.setattr(LocalRunner, "STOP_WAIT_SECONDS", 0.2)
    monkeypatch.setattr(LocalRunner, "TEARDOWN_WAIT_SECONDS", 0.1)
    monkeypatch.setattr(LocalRunner, "ABANDON_WAIT_SECONDS", 0.1)
    _install_task(monkeypatch, _FakeTask(on_run=stubborn))
    runner = LocalRunner(workers=1)
    await runner.start()
    await runner.submit("t1", 1)
    await asyncio.wait_for(started.wait(), 5)

    stopping = loop.time()
    await asyncio.wait_for(runner.stop(), 5)

    stopped = loop.time()
    assert stopped - stopping < 1.0, "stop() waited for the step that ignored its cancel"
    assert not runner._inflight
    assert torn_down_at and torn_down_at[0] < stopped, "stop() left the abandoned run's sandboxes up"
    await asyncio.sleep(1.6)  # let the abandoned run end before the loop closes
    assert all(t >= stopped for t in torn_down_at[1:]), "the run's own teardown overlapped stop()'s"


@pytest.mark.asyncio
async def test_a_shutdown_teardown_that_runs_out_of_time_is_reported(docs, monkeypatch, caplog):
    async def teardown_run(context):
        await asyncio.sleep(10)

    loop = asyncio.get_running_loop()
    gives_up_at = loop.time() + 1.0
    started = asyncio.Event()

    async def stubborn(_):
        started.set()
        while loop.time() < gives_up_at:
            try:
                await asyncio.sleep(gives_up_at - loop.time())
            except asyncio.CancelledError:
                continue

    monkeypatch.setattr(execution, "teardown_run", teardown_run)
    for name, value in (("STOP_WAIT_SECONDS", 0.1), ("TEARDOWN_WAIT_SECONDS", 0.1), ("ABANDON_WAIT_SECONDS", 0.1)):
        monkeypatch.setattr(LocalRunner, name, value)
    _install_task(monkeypatch, _FakeTask(on_run=stubborn))
    runner = LocalRunner(workers=1)
    await runner.start()
    handle = await runner.submit("t1", 1)
    await asyncio.wait_for(started.wait(), 5)

    await asyncio.wait_for(runner.stop(), 5)

    assert f"Gave up tearing down {handle.run_id}" in caplog.text
    await asyncio.sleep(1.1)  # let the abandoned run end before the loop closes


@pytest.mark.asyncio
@pytest.mark.parametrize("case", conformance.CASES, ids=lambda case: case.__name__)
async def test_conformance(case, local_stores, monkeypatch):
    steps = {**Config().task_step_registry(), conformance.Step.type: conformance.Step}
    monkeypatch.setattr(Config, "task_step_registry", lambda self: steps)
    runner = LocalRunner()
    try:
        await case(runner)
    finally:
        await runner.stop()


async def _reconcile_once():
    runner = LocalRunner(workers=1)
    await runner.start()
    await runner.stop()


@pytest.mark.asyncio
@pytest.mark.parametrize("runner", ["local", "episode"])
async def test_a_dead_processes_run_and_its_instance_both_end_failed(docs, runner):
    from agent_env.task.store import find_task_instance, register_task_instance

    register_task_instance("t", 1, 2, instance_id="t-orphaned")
    _insert_owned_run(docs, f"{runner}-orphaned", runner, "t-orphaned", _exited_pid())

    await _reconcile_once()

    assert run_store.get_run(f"{runner}-orphaned").status is RunStatus.FAILED
    assert find_task_instance("t-orphaned").status == "failed"


@pytest.mark.asyncio
async def test_an_instance_a_live_run_resumed_is_ended_only_once_that_run_ends_too(docs):
    from agent_env.task.store import find_task_instance, register_task_instance

    register_task_instance("t", 1, 2, instance_id="t-resumed")
    _insert_owned_run(docs, "first", "local", "t-resumed", _exited_pid())
    _insert_owned_run(docs, "resume", "local", "t-resumed", os.getpid())

    await _reconcile_once()
    assert find_task_instance("t-resumed").status == "running"
    assert run_store.get_run("resume").status is RunStatus.RUNNING

    run_store.mark_terminal("resume", RunStatus.FAILED, error="ValueError: a run of another version")
    await _reconcile_once()
    assert run_store.get_run("first").status is RunStatus.FAILED
    assert find_task_instance("t-resumed").status == "failed"


@pytest.mark.asyncio
async def test_a_dead_run_submitted_for_another_tasks_instance_leaves_that_instances_live_run_alone(docs):
    from agent_env.task.store import find_task_instance, register_task_instance

    register_task_instance("t", 1, 2, instance_id="t-claimed")
    _insert_owned_run(docs, "live", "local", "t-claimed", os.getpid())
    _insert_owned_run(docs, "wrong-task", "local", "t-claimed", _exited_pid(), task_id="other")

    await _reconcile_once()

    assert find_task_instance("t-claimed").status == "running"
    assert run_store.get_run("live").status is RunStatus.RUNNING


@pytest.mark.asyncio
@pytest.mark.parametrize("runner", ["local", "episode"])
async def test_a_run_whose_owner_marks_it_seen_after_the_reconciler_listed_it_is_left_running(docs, monkeypatch,
                                                                                              runner):
    from agent_env.task.store import find_task_instance, register_task_instance

    register_task_instance("t", 1, 2, instance_id="t-stalled")
    lapsed = datetime.now(timezone.utc) - timedelta(seconds=LocalRunner.OWNER_LEASE_SECONDS + 10)
    _insert_owned_run(docs, "stalled", runner, "t-stalled", 1, host="elsewhere", seen=lapsed)
    listed = run_store.active_runs

    def active_runs_then_the_owner_marks_seen(runner, *args, **kwargs):
        records = listed(runner, *args, **kwargs)
        if any(record.run_id == "stalled" for record in records):
            run_store.see("stalled")
        return records

    monkeypatch.setattr(run_store, "active_runs", active_runs_then_the_owner_marks_seen)
    await _reconcile_once()

    assert run_store.get_run("stalled").status is RunStatus.RUNNING
    assert find_task_instance("t-stalled").status == "running"


@pytest.mark.asyncio
@pytest.mark.parametrize("runner", ["local", "episode"])
async def test_a_run_on_this_host_name_whose_pid_is_not_visible_but_seen_lately_is_left_running(docs, runner):
    from agent_env.task.store import find_task_instance, register_task_instance

    register_task_instance("t", 1, 2, instance_id="t-other-namespace")
    _insert_owned_run(docs, "other-namespace", runner, "t-other-namespace", _exited_pid(),
                      seen=datetime.now(timezone.utc))

    await _reconcile_once()

    assert run_store.get_run("other-namespace").status is RunStatus.RUNNING
    assert find_task_instance("t-other-namespace").status == "running"


@pytest.mark.asyncio
async def test_a_dead_processes_run_is_failed_but_its_instance_that_already_ended_is_left_alone(docs):
    from agent_env.store import Filter, UpdateSpec
    from agent_env.task.store import TASK_INSTANCES_COLLECTION, find_task_instance, register_task_instance

    register_task_instance("t", 1, 2, instance_id="t-completed")
    docs.update(TASK_INSTANCES_COLLECTION, Filter.of(instance_id="t-completed"), UpdateSpec(set={"status": "completed"}))
    _insert_owned_run(docs, "ended", "local", "t-completed", _exited_pid())

    await _reconcile_once()

    assert run_store.get_run("ended").status is RunStatus.FAILED
    assert find_task_instance("t-completed").status == "completed"


@pytest.mark.asyncio
async def test_a_dead_looking_episode_from_a_version_that_never_renews_its_lease_is_left_running(docs):
    from agent_env.task.store import find_task_instance, register_task_instance

    register_task_instance("t", 1, 2, instance_id="t-old-episode")
    lapsed = datetime.now(timezone.utc) - timedelta(seconds=LocalRunner.OWNER_LEASE_SECONDS + 10)
    _insert_owned_run(docs, "old-episode", "episode", "t-old-episode", 1, host="elsewhere", seen=lapsed,
                      renews=False)

    await _reconcile_once()

    assert run_store.get_run("old-episode").status is RunStatus.RUNNING
    assert find_task_instance("t-old-episode").status == "running"


@pytest.mark.asyncio
async def test_an_instance_an_episode_from_a_version_that_never_renews_is_in_flight_on_is_left_running(docs):
    from agent_env.task.store import find_task_instance, register_task_instance

    register_task_instance("t", 1, 2, instance_id="t-shared")
    lapsed = datetime.now(timezone.utc) - timedelta(seconds=LocalRunner.OWNER_LEASE_SECONDS + 10)
    _insert_owned_run(docs, "dead", "local", "t-shared", _exited_pid())
    _insert_owned_run(docs, "old-episode", "episode", "t-shared", 1, host="elsewhere", seen=lapsed, renews=False)

    await _reconcile_once()

    assert run_store.get_run("dead").status is RunStatus.RUNNING
    assert find_task_instance("t-shared").status == "running"


def _lapsed_time() -> datetime:
    return datetime.now(timezone.utc) - timedelta(seconds=LocalRunner.OWNER_LEASE_SECONDS + 10)


def _age_owner(docs, run_id: str, *, pid: int, host: str | None = None) -> None:
    docs.update(
        run_store.RUNS_COLLECTION,
        Filter.of(run_id=run_id),
        UpdateSpec(set={"owner": {"host": host or socket.gethostname(), "pid": pid, "seen": _lapsed_time().isoformat()}}),
    )


async def _suspend_local_review_run(
    local_stores, monkeypatch, *, task_id: str, run_id: str, after_step: TaskStep, owner: dict | None = None,
) -> RunRecord:
    steps = {**Config().task_step_registry(), after_step.type: type(after_step)}
    monkeypatch.setattr(Config, "task_step_registry", lambda self: steps)
    run_store.ensure_indexes()

    task = Task.put(id=task_id, steps=[ReviewTaskStep("gate", None), after_step])
    record = run_store.insert_run(RunRecord(
        run_id=run_id, runner="local", task_id=task.id, task_version=task.version,
        instance_id=new_instance_id(task.id), status=RunStatus.QUEUED,
        owner=owner or run_store.current_owner(),
    ))
    first = await execution.execute_run(record, runner_type="local", suspend_on_wait=True)
    assert first.status is RunStatus.WAITING
    return run_store.get_run(record.run_id)


@pytest.mark.asyncio
async def test_a_suspended_waiting_review_run_survives_reconciliation_after_its_lease_expires(local_stores, monkeypatch):
    monkeypatch.setattr(LocalRunner, "OWNER_SEEN_SECONDS", 0.01)
    saved = await _suspend_local_review_run(
        local_stores, monkeypatch, task_id="review-suspend-task", run_id="local-suspended-review",
        after_step=conformance.Step(id="after", version=None),
    )
    saved_waiting = saved.waiting
    assert saved_waiting and saved_waiting["step_id"] == "gate"

    _age_owner(local_stores.get_document_store(), saved.run_id, pid=_exited_pid())

    explorer = LocalRunner(workers=1)
    try:
        await explorer.start()
        await asyncio.sleep(0.06)
    finally:
        await explorer.stop()

    after = run_store.get_run(saved.run_id)
    assert after.status is RunStatus.WAITING
    assert after.waiting == saved_waiting
    assert after.error is None
    assert after.finished_at_utc is None
    assert find_task_instance(saved.instance_id).status == "waiting"
    assert get_review_store().get(saved.instance_id, "gate")["state"] == "awaiting"


@pytest.mark.asyncio
async def test_a_run_that_moves_to_waiting_after_the_reconciler_lists_it_is_left_waiting(docs, monkeypatch):
    register_task_instance("t", 1, 2, instance_id="t-suspending")
    _insert_owned_run(docs, "suspending", "local", "t-suspending", _exited_pid())
    listed = run_store.active_runs

    def active_runs_then_run_suspends(runner, *args, **kwargs):
        records = listed(runner, *args, **kwargs)
        if any(record.run_id == "suspending" for record in records):
            docs.update(TASK_INSTANCES_COLLECTION, Filter.of(instance_id="t-suspending"),
                        UpdateSpec(set={"status": "waiting"}))
            run_store.set_waiting("suspending", {"step_id": "gate", "kind": "review"})
        return records

    monkeypatch.setattr(run_store, "active_runs", active_runs_then_run_suspends)
    await _reconcile_once()

    rec = run_store.get_run("suspending")
    assert rec.status is RunStatus.WAITING
    assert rec.waiting == {"step_id": "gate", "kind": "review"}
    assert rec.error is None
    assert find_task_instance("t-suspending").status == "waiting"


@pytest.mark.asyncio
async def test_a_run_that_moves_to_waiting_after_the_instance_check_is_left_waiting(docs, monkeypatch):
    register_task_instance("t", 1, 2, instance_id="t-suspending-late")
    docs.update(TASK_INSTANCES_COLLECTION, Filter.of(instance_id="t-suspending-late"),
                UpdateSpec(set={"status": "waiting"}))
    _insert_owned_run(docs, "suspending-late", "local", "t-suspending-late", _exited_pid())
    original = TaskInstanceStore.fail_unless_held_sync

    def fail_then_run_publishes_waiting(self, instance_id, error, completed_at_utc, *, held):
        ended = original(self, instance_id, error, completed_at_utc, held=held)
        if instance_id == "t-suspending-late":
            assert run_store.set_waiting("suspending-late", {"step_id": "gate", "kind": "review"}) is True
        return ended

    monkeypatch.setattr(TaskInstanceStore, "fail_unless_held_sync", fail_then_run_publishes_waiting)
    await _reconcile_once()

    rec = run_store.get_run("suspending-late")
    assert rec.status is RunStatus.WAITING
    assert rec.waiting == {"step_id": "gate", "kind": "review"}
    assert rec.error is None
    assert rec.finished_at_utc is None
    assert find_task_instance("t-suspending-late").status == "waiting"


@pytest.mark.asyncio
async def test_a_dead_run_sharing_an_instance_with_a_waiting_run_leaves_the_waiting_instance_alone(docs):
    register_task_instance("t", 1, 2, instance_id="t-shared-waiting")
    docs.update(TASK_INSTANCES_COLLECTION, Filter.of(instance_id="t-shared-waiting"),
                UpdateSpec(set={"status": "waiting"}))
    lapsed = _lapsed_time()
    _insert_owned_run(docs, "dead-earlier", "local", "t-shared-waiting", _exited_pid(), seen=lapsed)
    _insert_owned_run(docs, "waiting-later", "local", "t-shared-waiting", _exited_pid(), seen=lapsed)
    assert run_store.set_waiting("waiting-later", {"step_id": "gate", "kind": "review"}) is True

    await _reconcile_once()

    assert run_store.get_run("waiting-later").status is RunStatus.WAITING
    assert run_store.get_run("dead-earlier").status is RunStatus.RUNNING
    assert find_task_instance("t-shared-waiting").status == "waiting"


@pytest.mark.asyncio
async def test_a_non_suspended_review_run_whose_process_died_still_ends_failed(local_stores):
    run_store.ensure_indexes()
    docs = local_stores.get_document_store()
    register_task_instance("t", 1, 2, instance_id="t-in-process-review")
    get_review_store().put_awaiting("t-in-process-review", "gate")
    _insert_owned_run(docs, "dead-review", "local", "t-in-process-review", _exited_pid(), seen=_lapsed_time())

    await _reconcile_once()

    rec = run_store.get_run("dead-review")
    inst = find_task_instance("t-in-process-review")
    assert rec.status is RunStatus.FAILED and rec.error == ORPHANED_ERROR
    assert inst.status == "failed" and inst.error == ORPHANED_ERROR


@pytest.mark.asyncio
async def test_a_queued_local_run_whose_owner_died_still_ends_failed(docs):
    run_store.insert_run(RunRecord(
        run_id="dead-queued", runner="local", task_id="t", task_version=1, instance_id="t-queued",
        status=RunStatus.QUEUED,
        owner={"host": socket.gethostname(), "pid": _exited_pid(), "seen": _lapsed_time().isoformat()},
    ))

    await _reconcile_once()

    rec = run_store.get_run("dead-queued")
    assert rec.status is RunStatus.FAILED and rec.error == ORPHANED_ERROR


@pytest.mark.asyncio
async def test_resuming_a_waiting_local_run_refreshes_owner_survives_reconciliation_and_completes(
    local_stores, monkeypatch,
):
    saved = await _suspend_local_review_run(
        local_stores, monkeypatch, task_id="review-resume-task", run_id="local-resume-lifecycle",
        after_step=conformance.Step(id="after", version=None, nap=0.35),
    )
    exited_first_pid = _exited_pid()
    _age_owner(local_stores.get_document_store(), saved.run_id, pid=exited_first_pid, host="first-pass-host")
    get_review_store().record_decision(saved.instance_id, "gate", "approve")

    # Simulate resuming on another host (distinct from the reconciler's hostname so PID visibility is unavailable)
    # with a short lease, ensuring the live resumed pass survives past OWNER_LEASE_SECONDS solely via lease renewal.
    real_current_owner = run_store.current_owner

    def remote_worker_owner(*, renews: bool = False):
        return {**real_current_owner(renews=renews), "host": "remote-worker-host"}

    monkeypatch.setattr(run_store, "current_owner", remote_worker_owner)
    monkeypatch.setattr(LocalRunner, "OWNER_SEEN_SECONDS", 0.02)
    monkeypatch.setattr(LocalRunner, "OWNER_LEASE_SECONDS", 0.12)
    monkeypatch.setattr(run_store, "OWNER_SEEN_SECONDS", 0.02)

    seen_on_claim = []

    def capture_owner(_context):
        seen_on_claim.append(dict(run_store.get_run(saved.run_id).owner or {}))

    explorer = LocalRunner(workers=1)
    try:
        await explorer.start()
        resumed_record = run_store.get_run(saved.run_id)
        assert resumed_record.status is RunStatus.WAITING
        result = await execution.execute_run(
            resumed_record, runner_type="local", suspend_on_wait=True, on_context=capture_owner,
        )
    finally:
        await explorer.stop()

    assert len(seen_on_claim) == 1
    assert seen_on_claim[0]["host"] == "remote-worker-host"
    assert seen_on_claim[0]["host"] != socket.gethostname()
    assert seen_on_claim[0]["pid"] == os.getpid()
    assert seen_on_claim[0]["pid"] != exited_first_pid
    assert seen_on_claim[0]["seen"] > resumed_record.owner["seen"]

    final = run_store.get_run(saved.run_id)
    assert result.status is RunStatus.COMPLETED
    assert final.status is RunStatus.COMPLETED
    assert final.error is None
    assert final.owner["seen"] > seen_on_claim[0]["seen"]
    assert find_task_instance(saved.instance_id).status == "completed"


@pytest.mark.asyncio
async def test_a_resumed_run_whose_process_crashes_while_running_is_reaped(local_stores, monkeypatch):
    started = asyncio.Event()
    release = asyncio.Event()

    class BlockingAfterReview(TaskStep):
        type = "local_runner_test_blocking_after_review"
        entity_refs = ()

        @classmethod
        def from_dict(cls, data):
            return cls(**cls._base_from_dict(data))

        async def execute(self, context):
            started.set()
            await release.wait()
            return context

    saved = await _suspend_local_review_run(
        local_stores, monkeypatch, task_id="review-resumed-crash-task", run_id="local-resumed-crash",
        after_step=BlockingAfterReview(id="after", version=None),
    )
    _age_owner(local_stores.get_document_store(), saved.run_id, pid=_exited_pid())
    get_review_store().record_decision(saved.instance_id, "gate", "approve")

    resuming = asyncio.create_task(execution.execute_run(
        run_store.get_run(saved.run_id), runner_type="local", suspend_on_wait=True,
        is_stopping=lambda: True,
    ))
    try:
        await asyncio.wait_for(started.wait(), 5)
        live = run_store.get_run(saved.run_id)
        assert live.status is RunStatus.RUNNING
        assert live.owner["pid"] == os.getpid()
        assert find_task_instance(saved.instance_id).status == "running"

        # Simulate the resuming process dying while RUNNING (dead PID + expired lease).
        _age_owner(local_stores.get_document_store(), saved.run_id, pid=_exited_pid())
        await _reconcile_once()

        reaped = run_store.get_run(saved.run_id)
        inst = find_task_instance(saved.instance_id)
        assert reaped.status is RunStatus.FAILED and reaped.error == ORPHANED_ERROR
        assert inst.status == "failed" and inst.error == ORPHANED_ERROR
    finally:
        resuming.cancel()
        await asyncio.gather(resuming, return_exceptions=True)
