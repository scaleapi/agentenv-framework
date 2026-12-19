"""Backend-neutral conformance for a run whose ``review`` step waits for a person, beside ``tst/runner/conformance.py``.

A runner either saves waiting runs (``Runner.saves_waiting_runs``): the run is recorded WAITING with what it waits
for, holding no process, and ``continue_run`` continues it once the decision is in, in a pass that runs each step
once whatever its place in the list; or it doesn't, and the review waits in the run's own process, reading the
decision there, and ``continue_run`` has nothing to continue. Every case holds a runner to whichever it declares, so
every runner must pass every case in ``CASES``, ``LocalRunner`` included.

As in ``conformance``, each case is ``await case(runner)`` on a runner the caller never started, and stops after; the
cases store their tasks with ``Task.put``, read the run index, the task instances and the review store, and decide each
review through ``ReviewStore.set_decision``, so the runner's worker must share the caller's stores and have ``Counted``
in its task-step registry (``register_steps``).
"""

import asyncio
import time
import uuid

from agent_env.config import get_config
from agent_env.config.runtime import Config
from agent_env.runner import store as run_store
from agent_env.runner.runner import RunStatus
from agent_env.store import Filter
from agent_env.task import Task
from agent_env.task.store import find_task_instance
from agent_env.task_step.review_store import AWAITING, CANCELED, DecisionOutcome, get_review_store
from agent_env.task_step.task_step import TaskStep, TaskStepDependency
from agent_env.task_step.task_steps.review import ReviewTaskStep
from tst.runner.conformance import ENDED_WITHIN_SECONDS, POLL_SECONDS, _until, _until_ended

RAN_COLLECTION = "runner_waiting_conformance_ran"
# How long the step beside the review takes, so it is still running when the review asks to wait.
BESIDE_NAP_SECONDS = 0.5
# A review's poll, for a runner whose reviews wait in process.
POLL_INTERVAL_SECONDS = 0.05


class Counted(TaskStep):
    """Naps ``nap`` seconds and records each time it runs, under its instance and id, in the document store."""

    type = "runner_waiting_conformance"
    entity_refs = ()

    def __init__(self, nap=0, **base):
        super().__init__(**base)
        self.nap = nap

    @classmethod
    def from_dict(cls, data):
        return cls(**cls._base_from_dict(data), nap=data.get("nap", 0))

    def to_dict(self):
        return {**super().to_dict(), "nap": self.nap}

    async def execute(self, context):
        await asyncio.sleep(self.nap)
        get_config().get_document_store().insert(RAN_COLLECTION, {"instance_id": context.instance_id,
                                                                  "step_id": self.id})
        return context


async def a_run_at_a_review_waits_and_its_decision_continues_it_running_each_step_once(runner):
    """``before``, then the review ``r`` and, beside it but after it in the list, ``beside``, still running when the
    review asks to wait; ``after`` runs once the review is approved."""
    task = _reviewed(timeout_seconds=10 * ENDED_WITHIN_SECONDS)
    handle = await runner.submit(task.id, task.version)
    await _awaiting(handle.instance_id)
    if runner.saves_waiting_runs:
        record = await _until(runner, handle.run_id, lambda record: record.status is RunStatus.WAITING)
        review = get_review_store().get(handle.instance_id, "r")
        assert (record.waiting["step_id"], record.waiting["kind"]) == ("r", "review")
        assert record.waiting["wait_id"] == f"{handle.instance_id}:r"
        assert record.waiting["review_url"] == f"/reviews/{handle.instance_id}/r"
        assert (record.waiting["since"], record.waiting["deadline"]) == (review["awaiting_at"], review["deadline"])
        assert record.finished_at_utc is None and find_task_instance(handle.instance_id).status == "waiting"
        assert _ran(handle.instance_id) == {"before": 1, "beside": 1}
    else:
        assert (await runner.status(handle.run_id)).status is RunStatus.RUNNING
        assert await runner.continue_run(handle.run_id) is False

    decided = get_review_store().set_decision(handle.instance_id, "r", verdict="approve", comment="fine",
                                              decision_id=uuid.uuid4().hex, decided_by="reviewer")
    assert decided.outcome is DecisionOutcome.RECORDED
    if runner.saves_waiting_runs:
        assert await runner.continue_run(handle.run_id) is True

    record = await _until_ended(runner, handle.run_id)
    assert (record.status, record.error) == (RunStatus.COMPLETED, None)
    assert _ran(handle.instance_id) == {"before": 1, "beside": 1, "after": 1}
    assert (record.decisions["r"]["verdict"], record.decisions["r"]["comment"]) == ("approve", "fine")
    assert run_store.get_run(handle.run_id).decisions == record.decisions
    assert await runner.continue_run(handle.run_id) is False


async def a_rejected_review_fails_the_run_and_nothing_after_it_runs(runner):
    task = _reviewed(timeout_seconds=10 * ENDED_WITHIN_SECONDS)
    handle = await runner.submit(task.id, task.version)
    await _awaiting(handle.instance_id)
    await _until_beside_ran(runner, handle)

    get_review_store().set_decision(handle.instance_id, "r", verdict="reject", comment="no", decided_by="reviewer")
    if runner.saves_waiting_runs:
        assert await runner.continue_run(handle.run_id) is True

    record = await _until_ended(runner, handle.run_id)
    assert record.status is RunStatus.FAILED and "ReviewAbortedError" in record.error
    assert record.decisions["r"]["verdict"] == "reject"
    assert _ran(handle.instance_id) == {"before": 1, "beside": 1}


async def a_cancelled_run_at_a_review_ends_canceled_and_its_review_waits_no_more(runner):
    task = _reviewed(timeout_seconds=10 * ENDED_WITHIN_SECONDS)
    handle = await runner.submit(task.id, task.version)
    await _awaiting(handle.instance_id)
    await _until_beside_ran(runner, handle)

    assert await runner.cancel(handle.run_id) is True

    assert (await _until_ended(runner, handle.run_id)).status is RunStatus.CANCELED
    await _until_true(lambda: get_review_store().get(handle.instance_id, "r")["state"] == CANCELED)
    late = get_review_store().set_decision(handle.instance_id, "r", verdict="approve", decided_by="reviewer")
    assert late.outcome is DecisionOutcome.NOT_WAITING
    assert await runner.continue_run(handle.run_id) is False
    assert "after" not in _ran(handle.instance_id)


async def a_review_past_its_deadline_fails_the_run_with_a_timeout(runner):
    """The deadline is the stored start of the wait plus the review's timeout, whenever the run reads it."""
    task = _reviewed(timeout_seconds=1)
    handle = await runner.submit(task.id, task.version)
    await _awaiting(handle.instance_id)
    if runner.saves_waiting_runs:
        await _until(runner, handle.run_id, lambda record: record.status is RunStatus.WAITING)
        await asyncio.sleep(1.5)
        # Timer-backed runners may already be ending the wait on their own, while
        # sweep-backed runners check the deadline when continued.
        await runner.continue_run(handle.run_id)

    record = await _until_ended(runner, handle.run_id)
    assert record.status is RunStatus.FAILED and "TimeoutError" in record.error
    late = get_review_store().set_decision(handle.instance_id, "r", verdict="approve", decided_by="reviewer")
    assert late.outcome is DecisionOutcome.NOT_WAITING
    assert "after" not in _ran(handle.instance_id)


async def a_continue_before_any_decision_leaves_the_run_waiting(runner):
    task = _reviewed(timeout_seconds=10 * ENDED_WITHIN_SECONDS)
    handle = await runner.submit(task.id, task.version)
    await _awaiting(handle.instance_id)
    if runner.saves_waiting_runs:
        await _until(runner, handle.run_id, lambda record: record.status is RunStatus.WAITING)
        if await runner.continue_run(handle.run_id):
            record = await _until(runner, handle.run_id,
                                  lambda record: record.status is RunStatus.WAITING and record.resumed_at_utc)
        else:
            record = await runner.status(handle.run_id)
            assert record is not None and record.status is RunStatus.WAITING
        assert record.waiting["step_id"] == "r"
    else:
        assert await runner.continue_run(handle.run_id) is False
        assert (await runner.status(handle.run_id)).status is RunStatus.RUNNING
        await _until_beside_ran(runner, handle)
    assert get_review_store().get(handle.instance_id, "r")["state"] == AWAITING
    assert _ran(handle.instance_id) == {"before": 1, "beside": 1}

    get_review_store().set_decision(handle.instance_id, "r", verdict="approve", decided_by="reviewer")
    if runner.saves_waiting_runs:
        assert await runner.continue_run(handle.run_id) is True
    assert (await _until_ended(runner, handle.run_id)).status is RunStatus.COMPLETED
    assert _ran(handle.instance_id) == {"before": 1, "beside": 1, "after": 1}


CASES = [
    a_run_at_a_review_waits_and_its_decision_continues_it_running_each_step_once,
    a_rejected_review_fails_the_run_and_nothing_after_it_runs,
    a_cancelled_run_at_a_review_ends_canceled_and_its_review_waits_no_more,
    a_review_past_its_deadline_fails_the_run_with_a_timeout,
    a_continue_before_any_decision_leaves_the_run_waiting,
]


def register_steps() -> None:
    """Put ``Counted`` in this process's task-step registry."""
    steps = {**Config().task_step_registry(), Counted.type: Counted}
    Config.task_step_registry = lambda self: steps


def _reviewed(timeout_seconds: float) -> Task:
    def after(*ids):
        return [TaskStepDependency(task_step_id=i) for i in ids]

    return Task.put(id=f"runner-waiting-conformance-{uuid.uuid4().hex[:12]}", steps=[
        Counted(id="before", version=None),
        ReviewTaskStep(id="r", version=None, label="Check", timeout_seconds=timeout_seconds,
                       poll_interval_seconds=POLL_INTERVAL_SECONDS, depends_on=after("before")),
        Counted(id="beside", version=None, nap=BESIDE_NAP_SECONDS, depends_on=after("before")),
        Counted(id="after", version=None, depends_on=after("r")),
    ])


def _ran(instance_id: str) -> dict[str, int]:
    counts: dict[str, int] = {}
    for doc in get_config().get_document_store().query(RAN_COLLECTION, Filter.of(instance_id=instance_id)):
        counts[doc["step_id"]] = counts.get(doc["step_id"], 0) + 1
    return counts


async def _awaiting(instance_id: str) -> None:
    await _until_true(lambda: (get_review_store().get(instance_id, "r") or {}).get("state") == AWAITING)


async def _until_beside_ran(runner, handle) -> None:
    """Until the step beside the review has run, and, for a runner that saves waiting runs, the run waits."""
    await _until_true(lambda: _ran(handle.instance_id).get("beside") == 1)
    if runner.saves_waiting_runs:
        await _until(runner, handle.run_id, lambda record: record.status is RunStatus.WAITING)


async def _until_true(check) -> None:
    deadline = time.monotonic() + ENDED_WITHIN_SECONDS
    while not check():
        assert time.monotonic() < deadline, "the condition never held"
        await asyncio.sleep(POLL_SECONDS)
