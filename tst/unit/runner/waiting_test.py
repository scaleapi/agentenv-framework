"""Saved waits release sandboxes. A fresh worker may resume or cancel the run."""

import asyncio
import uuid

import pytest

from agent_env.config.runtime import Config
from agent_env.runner import RunRecord, RunStatus, Runner, cancel_waiting_run
from agent_env.runner import execution as execute_module
from agent_env.runner import store as run_store
from agent_env.runner.local_runner import LocalRunner
from agent_env.task import StepSuspended, Task
from agent_env.task.store import find_task_instance, new_instance_id
from agent_env.task.teardown import TeardownReport
from agent_env.task_step.context import DeployedSandbox
from agent_env.task_step.review_store import get_review_store
from agent_env.task_step.task_step import TaskStep, TaskStepDependency
from tst.unit.runner.execute_test import play_record
from tst.unit.task.waiting_test import Counted, Gate, _open, _ran

RUNNER = "saving"


class Deploys(TaskStep):
    """Records a sandbox as deployed, as a deploy step does, without starting one."""

    type = "waiting_test_deploys"
    entity_refs = ()

    @classmethod
    def from_dict(cls, data):
        return cls(**cls._base_from_dict(data))

    async def execute(self, context):
        context.deployed_sandboxes.append(DeployedSandbox(
            sandbox_name="box", sandbox_id=f"box-{self.id}", sandbox_mode="vm", sandbox_type="local"))
        return context


@pytest.fixture
def stores(local_stores, monkeypatch):
    steps = {**Config().task_step_registry(), **{s.type: s for s in (Counted, Gate, Deploys)}}
    monkeypatch.setattr(Config, "task_step_registry", lambda self: steps)
    run_store.ensure_indexes()
    return local_stores


@pytest.fixture
def torn_down(monkeypatch):
    """The workflow id of each run whose teardown was called, with the sandboxes its context still recorded."""
    calls = []

    async def teardown_run(context):
        calls.append((context.metadata["workflow_id"], [s.sandbox_id for s in context.deployed_sandboxes]))
        return TeardownReport()

    monkeypatch.setattr(execute_module, "teardown_run", teardown_run)
    return calls


def _after(*ids):
    return [TaskStepDependency(task_step_id=i) for i in ids]


def _put(*steps) -> Task:
    return Task.put(id=f"waiting-run-{uuid.uuid4().hex[:12]}", steps=list(steps))


def _gated() -> Task:
    return _put(Counted(id="a", version=None), Gate(id="g", version=None, depends_on=_after("a")),
                Counted(id="c", version=None, nap=0.2, depends_on=_after("a")),
                Counted(id="b", version=None, depends_on=_after("g")))


def _record(task) -> RunRecord:
    return run_store.insert_run(RunRecord(
        run_id=f"run-{uuid.uuid4().hex}", runner=RUNNER, task_id=task.id, task_version=task.version,
        instance_id=new_instance_id(task.id), overrides={"metadata": {"carried": "yes"}}))


@pytest.mark.asyncio
async def test_a_run_whose_step_waits_is_saved_waiting_with_what_it_waits_for_and_teardown(stores, torn_down):
    record = _record(_gated())

    saved = await play_record(record.run_id, suspend_on_wait=True)

    assert saved.status is RunStatus.WAITING and saved.finished_at_utc is None and saved.error is None
    assert (saved.waiting["step_id"], saved.waiting["kind"]) == ("g", "gate")
    assert saved.waiting["since"]
    assert run_store.get_run(record.run_id).status is RunStatus.WAITING
    assert find_task_instance(record.instance_id).status == "waiting"
    assert torn_down == [(record.run_id, [])]
    assert _ran(record.instance_id) == {"a": 1, "g": 1, "c": 1}


@pytest.mark.asyncio
async def test_a_waiting_run_releases_its_sandboxes(stores, torn_down):
    task = _put(Deploys(id="d", version=None), Gate(id="g", version=None))
    record = _record(task)

    saved = await play_record(record.run_id, suspend_on_wait=True)

    assert saved.waiting == find_task_instance(record.instance_id).waiting
    assert torn_down == [(record.run_id, ["box-d"])]


@pytest.mark.asyncio
async def test_executing_a_waiting_record_continues_it_until_it_ends_running_each_step_once(stores, torn_down):
    record = _record(_gated())
    await play_record(record.run_id, suspend_on_wait=True)

    again = await play_record(record.run_id, suspend_on_wait=True)
    assert again.status is RunStatus.WAITING  # nothing opened the gate yet
    _open(record.instance_id)
    ended = await play_record(record.run_id, suspend_on_wait=True)

    assert (ended.status, ended.waiting, ended.error) == (RunStatus.COMPLETED, None, None)
    assert ended.finished_at_utc
    assert _ran(record.instance_id) == {"a": 1, "c": 1, "g": 3, "b": 1}
    metadata = find_task_instance(record.instance_id).context["metadata"]
    assert (metadata["workflow_id"], metadata["carried"], metadata["b"]) == (record.run_id, "yes", True)
    assert torn_down == [(record.run_id, [])] * 3


@pytest.mark.asyncio
async def test_only_one_of_two_calls_continues_a_waiting_run(stores, torn_down):
    record = _record(_gated())
    await play_record(record.run_id, suspend_on_wait=True)
    _open(record.instance_id)

    first, second = await asyncio.gather(play_record(record.run_id, suspend_on_wait=True),
                                         play_record(record.run_id, suspend_on_wait=True))

    assert RunStatus.COMPLETED in (first.status, second.status)
    assert _ran(record.instance_id) == {"a": 1, "c": 1, "g": 2, "b": 1}


@pytest.mark.asyncio
async def test_without_saves_waiting_runs_the_step_waits_in_the_runs_own_process(stores, torn_down):
    record = _record(_gated())
    playing = asyncio.ensure_future(play_record(record.run_id))
    await asyncio.sleep(0.5)
    assert not playing.done() and run_store.get_run(record.run_id).status is RunStatus.RUNNING

    _open(record.instance_id)
    ended = await asyncio.wait_for(playing, 10)

    assert ended.status is RunStatus.COMPLETED
    assert _ran(record.instance_id) == {"a": 1, "g": 1, "c": 1, "b": 1}


@pytest.mark.asyncio
async def test_a_waiting_run_is_cancelled_without_a_live_process(stores, torn_down):
    task = _put(Deploys(id="d", version=None), Gate(id="g", version=None))
    record = _record(task)
    await play_record(record.run_id, suspend_on_wait=True)
    get_review_store().put_awaiting(record.instance_id, "g")

    assert await cancel_waiting_run(record.run_id) is True

    ended = run_store.get_run(record.run_id)
    assert ended.status is RunStatus.CANCELED and ended.finished_at_utc and ended.waiting is None
    assert find_task_instance(record.instance_id).status == "cancelled"
    assert find_task_instance(record.instance_id).result
    assert get_review_store().get(record.instance_id, "g")["state"] == "canceled"
    assert get_review_store().list_awaiting(record.instance_id) == []
    assert torn_down == [(record.run_id, ["box-d"])]
    assert await play_record(record.run_id, suspend_on_wait=True) == ended  # nothing left to continue


@pytest.mark.asyncio
async def test_only_a_waiting_run_is_cancelled_that_way(stores, torn_down):
    record = _record(_put(Counted(id="a", version=None)))
    assert await cancel_waiting_run(record.run_id) is False  # queued
    await play_record(record.run_id, suspend_on_wait=True)
    assert await cancel_waiting_run(record.run_id) is False  # completed
    assert await cancel_waiting_run(f"no-such-run-{uuid.uuid4().hex}") is False
    assert run_store.get_run(record.run_id).status is RunStatus.COMPLETED


def test_a_waiting_run_is_continued_by_one_claim_and_remains_in_flight(stores):
    record = _record(_gated())
    run_store.set_running(record.run_id)
    assert run_store.set_waiting(record.run_id, {"step_id": "g"}, {"g": {"decision": "continue"}}) is True

    assert [r.run_id for r in run_store.waiting_runs(RUNNER)] == [record.run_id]
    assert run_store.active_runs(RUNNER) == run_store.in_flight_runs(record.instance_id)
    assert [r.run_id for r in run_store.active_runs(RUNNER)] == [record.run_id]
    assert run_store.get_run(record.run_id).decisions == {"g": {"decision": "continue"}}
    assert run_store.resume(record.run_id) is True
    assert run_store.resume(record.run_id) is False
    assert run_store.get_run(record.run_id).status is RunStatus.RUNNING


def test_a_waiting_run_can_end_and_an_ended_one_never_waits(stores):
    record = _record(_gated())
    run_store.set_running(record.run_id)
    run_store.set_waiting(record.run_id, {"step_id": "g"}, {})
    run_store.mark_terminal(record.run_id, RunStatus.CANCELED)
    assert run_store.get_run(record.run_id).status is RunStatus.CANCELED
    assert run_store.set_waiting(record.run_id, {"step_id": "g"}, {}) is False
    assert run_store.resume(record.run_id) is False


def test_a_run_record_round_trips_what_it_waits_for_and_one_stored_before_loads():
    record = RunRecord(run_id="r", runner=RUNNER, task_id="t", task_version=1, instance_id="i",
                       status=RunStatus.WAITING, waiting={"step_id": "g"}, decisions={"g": {"verdict": "approve"}})
    assert RunRecord.from_dict(record.to_dict()) == record
    old = {k: v for k, v in record.to_dict().items() if k not in ("waiting", "decisions")}
    assert (RunRecord.from_dict(old).waiting, RunRecord.from_dict(old).decisions) == (None, {})
    assert not RunStatus.WAITING.is_terminal


@pytest.mark.asyncio
async def test_a_runner_saves_no_waiting_runs_and_continues_none_unless_it_says_so(stores):
    assert (Runner.saves_waiting_runs, LocalRunner.saves_waiting_runs) == (False, False)
    runner = LocalRunner()
    assert await runner.continue_run(f"no-such-run-{uuid.uuid4().hex}") is False


def test_the_explorer_counts_a_waiting_run_as_waiting():
    from agent_env.explorer.routers.runs import _funnel_counts

    assert _funnel_counts([{"status": "waiting"}, {"status": "running"}])["waiting"] == 1


class CancelledAsItWaits(TaskStep):
    """Ends its run CANCELED, as a cancel landing while the pass saves the run would, then asks to wait."""

    type = "waiting_test_cancelled_as_it_waits"
    entity_refs = ()

    @classmethod
    def from_dict(cls, data):
        return cls(**cls._base_from_dict(data))

    async def execute(self, context):
        get_review_store().put_awaiting(context.instance_id, self.id)
        run_store.mark_terminal(context.metadata["workflow_id"], RunStatus.CANCELED)
        raise StepSuspended(self.id, "review", f"{context.instance_id}:{self.id}", {})


@pytest.mark.asyncio
async def test_a_run_a_cancel_ends_as_its_pass_saves_it_is_torn_down_with_its_instance_and_reviews(
        stores, torn_down, monkeypatch):
    steps = {**Config().task_step_registry(), CancelledAsItWaits.type: CancelledAsItWaits}
    monkeypatch.setattr(Config, "task_step_registry", lambda self: steps)
    record = _record(_put(Deploys(id="d", version=None), CancelledAsItWaits(id="r", version=None)))

    ended = await play_record(record.run_id, suspend_on_wait=True)

    assert ended.status is RunStatus.CANCELED and ended.waiting is None
    assert find_task_instance(record.instance_id).status == "cancelled"
    assert find_task_instance(record.instance_id).result
    assert get_review_store().get(record.instance_id, "r")["state"] == "canceled"
    assert torn_down == [(record.run_id, ["box-d"])]
