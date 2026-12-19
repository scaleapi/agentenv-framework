"""A suspended step checkpoints after its siblings finish and resumes from the step journal."""

import asyncio
import uuid
from datetime import datetime, timezone

import pytest

from agent_env.config import get_config
from agent_env.config.runtime import Config
from agent_env.runner.runner import RunStatus, run_outcome
from agent_env.store import Filter
from agent_env.task import SkipRefusedError, StepSuspended, Task
from agent_env.task.store import find_task_instance, resume_paused_instance
from agent_env.task_step.context import SUSPEND_ON_WAIT_KEY, TaskStepContext
from agent_env.task_step.task_step import TaskStep, TaskStepDependency

RAN = "waiting_test_ran"
OPENED = "waiting_test_opened"


def _docs():
    return get_config().get_document_store()


def _ran(instance_id: str) -> dict[str, int]:
    counts: dict[str, int] = {}
    for doc in _docs().query(RAN, Filter.of(instance_id=instance_id)):
        counts[doc["step_id"]] = counts.get(doc["step_id"], 0) + 1
    return counts


def _open(instance_id: str) -> None:
    _docs().insert(OPENED, {"instance_id": instance_id})


def _is_open(instance_id: str) -> bool:
    return _docs().find_one(OPENED, Filter.of(instance_id=instance_id)) is not None


class Counted(TaskStep):
    """Naps ``nap`` seconds, fails when ``fails``, and counts each time it runs in the document store."""

    type = "waiting_test_counted"
    entity_refs = ()

    def __init__(self, nap=0, fails=False, **base):
        super().__init__(**base)
        self.nap, self.fails = nap, fails

    @classmethod
    def from_dict(cls, data):
        return cls(**cls._base_from_dict(data), nap=data.get("nap", 0), fails=data.get("fails", False))

    def to_dict(self):
        return {**super().to_dict(), "nap": self.nap, "fails": self.fails}

    async def execute(self, context):
        await asyncio.sleep(self.nap)
        _docs().insert(RAN, {"instance_id": context.instance_id, "step_id": self.id})
        if self.fails:
            raise RuntimeError(f"{self.id} failed")
        context.metadata[self.id] = True
        return context


class Gate(TaskStep):
    """Passes once its instance is opened; until then it asks the runner to save the run, and, if that is a no-op,
    waits for the opening in this process."""

    type = "waiting_test_gate"
    entity_refs = ()

    @classmethod
    def from_dict(cls, data):
        return cls(**cls._base_from_dict(data))

    async def execute(self, context):
        _docs().insert(RAN, {"instance_id": context.instance_id, "step_id": self.id})
        if not _is_open(context.instance_id):
            if context.metadata.get(SUSPEND_ON_WAIT_KEY):
                raise StepSuspended(self.id, "gate", f"{context.instance_id}:{self.id}",
                                    {"since": datetime.now(timezone.utc).isoformat()})
            while not _is_open(context.instance_id):
                await asyncio.sleep(0.01)
        context.metadata[self.id] = "passed"
        return context


class Refusing(TaskStep):
    """A step a run may never start past."""

    type = "waiting_test_refusing"
    entity_refs = ()

    @classmethod
    def from_dict(cls, data):
        return cls(**cls._base_from_dict(data))

    def skip_refusal(self, instance_id):
        return f"nothing proves {self.id} ran for {instance_id}"

    async def execute(self, context):
        return context


@pytest.fixture(autouse=True)
def stores(local_stores, monkeypatch):
    steps = {**Config().task_step_registry(), **{s.type: s for s in (Counted, Gate, Refusing)}}
    monkeypatch.setattr(Config, "task_step_registry", lambda self: steps)
    return local_stores


def _after(*ids):
    return [TaskStepDependency(task_step_id=i) for i in ids]


def _task():
    """``a``, then the gate ``g`` and, beside it but after it in the list, ``c``, which is still running when ``g``
    asks to wait; ``b`` runs after ``g``."""
    return Task(id=f"waiting-{uuid.uuid4().hex[:8]}", version=1, steps=[
        Counted(id="a", version=None),
        Gate(id="g", version=None, depends_on=_after("a")),
        Counted(id="c", version=None, nap=0.3, depends_on=_after("a")),
        Counted(id="b", version=None, depends_on=_after("g")),
    ])


def _saving() -> TaskStepContext:
    return TaskStepContext(metadata={SUSPEND_ON_WAIT_KEY: True})


async def _pause(task, instance_id):
    context = _saving()
    with pytest.raises(StepSuspended) as waiting:
        await task.run(context=context, instance_id=instance_id)
    assert (waiting.value.step_id, waiting.value.kind) == ("g", "gate")
    return context


@pytest.mark.asyncio
async def test_a_step_that_waits_ends_the_pass_with_nothing_failed_once_the_steps_in_flight_finish():
    task = _task()
    instance_id = f"{task.id}-i"

    context = await _pause(task, instance_id)
    assert not context.metadata.get("failed_steps")
    assert _ran(instance_id) == {"a": 1, "g": 1, "c": 1}
    instance = find_task_instance(instance_id)
    assert instance.status == "waiting" and instance.waiting["step_id"] == "g"
    assert {c.step_id for c in instance.completed_steps} == {"a", "c"}
    assert instance.result == [] and instance.completed_at_utc is None


@pytest.mark.asyncio
async def test_a_continued_pass_runs_only_what_the_journal_has_not_completed_whatever_its_place_in_the_list():
    task = _task()
    instance_id = f"{task.id}-i"
    await _pause(task, instance_id)
    epoch = find_task_instance(instance_id).attempt_epoch
    _open(instance_id)

    context = await task.run(instance_id=instance_id)

    assert run_outcome(context) == (RunStatus.COMPLETED, None)
    assert _ran(instance_id) == {"a": 1, "c": 1, "g": 2, "b": 1}
    instance = find_task_instance(instance_id)
    assert (instance.status, instance.waiting, instance.attempt_epoch) == ("completed", None, epoch + 1)
    assert instance.context["metadata"]["g"] == "passed" and instance.context["metadata"]["b"] is True
    assert instance.result  # the run's end is recorded once it ends


@pytest.mark.asyncio
async def test_a_continued_pass_whose_step_is_still_undecided_waits_again():
    task = _task()
    instance_id = f"{task.id}-i"
    await _pause(task, instance_id)
    await _pause(task, instance_id)
    assert _ran(instance_id) == {"a": 1, "c": 1, "g": 2}
    assert find_task_instance(instance_id).status == "waiting"


@pytest.mark.asyncio
async def test_only_a_waiting_instance_is_continued():
    task = _task()
    instance_id = f"{task.id}-i"
    _open(instance_id)
    await task.run(context=_saving(), instance_id=instance_id)
    assert find_task_instance(instance_id).status == "completed"

    with pytest.raises(RuntimeError, match="not waiting"):
        resume_paused_instance(instance_id)
    assert _ran(instance_id) == {"a": 1, "g": 1, "c": 1, "b": 1}


@pytest.mark.asyncio
async def test_without_a_runner_that_saves_it_the_step_waits_in_its_own_process():
    task = _task()
    instance_id = f"{task.id}-i"
    running = asyncio.ensure_future(task.run(instance_id=instance_id))
    await asyncio.sleep(0.5)
    assert not running.done()
    assert find_task_instance(instance_id).status == "running"

    _open(instance_id)
    context = await asyncio.wait_for(running, 10)

    assert run_outcome(context) == (RunStatus.COMPLETED, None)
    assert _ran(instance_id) == {"a": 1, "g": 1, "c": 1, "b": 1}


@pytest.mark.asyncio
async def test_a_fatal_failure_beside_a_wait_fails_the_run():
    task = Task(id=f"waiting-{uuid.uuid4().hex[:8]}", version=1, steps=[
        Counted(id="a", version=None),
        Gate(id="g", version=None, depends_on=_after("a")),
        Counted(id="c", version=None, nap=0.3, fails=True, depends_on=_after("a")),
    ])
    instance_id = f"{task.id}-i"

    with pytest.raises(RuntimeError, match="c failed"):
        await task.run(context=_saving(), instance_id=instance_id)

    assert find_task_instance(instance_id).status == "failed"


@pytest.mark.asyncio
async def test_a_run_never_starts_past_a_step_that_refuses_to_be_skipped():
    task = Task(id=f"waiting-{uuid.uuid4().hex[:8]}", version=1, steps=[
        Refusing(id="r", version=None), Counted(id="b", version=None)])
    instance_id = f"{task.id}-i"

    with pytest.raises(SkipRefusedError, match=f"nothing proves r ran for {instance_id}"):
        await task.run(start_step=1, instance_id=instance_id)

    assert find_task_instance(instance_id) is None
    assert _ran(instance_id) == {}


def test_the_suspend_flag_is_never_stored():
    context = _saving()
    context.metadata["kept"] = 1
    assert context.to_safe_dict()["metadata"] == {"kept": 1}
