"""``execute_run``: what a runner's worker calls to play a run already in the run index to its end in its own process,
the same sequence ``LocalRunner`` plays its runs by. These play a real ``Task.run()`` of the runner conformance kit's
step on the local stores, under a runner type the worker didn't define, as a run another process submitted is."""

import asyncio
import uuid

import pytest

from agent_env.config.runtime import Config
from agent_env.runner import KEEP_KEY, RunRecord, RunStatus, execute_run
from agent_env.runner import execution as execute_module
from agent_env.runner import store as run_store
from agent_env.task import Task
from agent_env.task.store import find_task_instance, new_instance_id, register_task_instance
from agent_env.task.teardown import TeardownReport
from tst.runner.conformance import Step

RUNNER = "elsewhere"


async def play_record(run_id: str, *, suspend_on_wait: bool = False) -> RunRecord:
    """Play one worker pass and read what another process would observe."""
    record = run_store.get_run(run_id)
    if record is None:
        raise LookupError(run_id)
    await execute_run(record, runner_type=record.runner, suspend_on_wait=suspend_on_wait)
    return run_store.get_run(run_id)


@pytest.fixture
def stores(local_stores, monkeypatch):
    steps = {**Config().task_step_registry(), Step.type: Step}
    monkeypatch.setattr(Config, "task_step_registry", lambda self: steps)
    run_store.ensure_indexes()
    return local_stores


@pytest.fixture
def torn_down(monkeypatch):
    """The workflow id of each run whose teardown was called."""
    calls = []

    async def teardown_run(context):
        calls.append(context.metadata["workflow_id"])
        return TeardownReport()

    monkeypatch.setattr(execute_module, "teardown_run", teardown_run)
    return calls


def _put(*steps) -> Task:
    return Task.put(id=f"execute-run-{uuid.uuid4().hex[:12]}", steps=list(steps))


def _record(task, *, instance_id=None, metadata=None, status=RunStatus.QUEUED, run_id=None) -> RunRecord:
    return run_store.insert_run(RunRecord(
        run_id=run_id or f"run-{uuid.uuid4().hex}", runner=RUNNER, task_id=task.id,
        task_version=task.version, instance_id=instance_id or new_instance_id(task.id), status=status,
        overrides={"agent_model": None, "agent_artifact_id": None, "metadata": metadata or {}}))


@pytest.mark.asyncio
async def test_a_recorded_run_plays_to_its_end_and_its_final_record_is_returned(stores, torn_down):
    task = _put(Step(id="a", version=None, needs=["carried"]))
    record = _record(task, metadata={"carried": "yes"})

    ended = await play_record(record.run_id)

    assert (ended.status, ended.run_id, ended.error) == (RunStatus.COMPLETED, record.run_id, None)
    assert ended.started_at_utc and ended.finished_at_utc
    assert run_store.get_run(record.run_id).status is RunStatus.COMPLETED
    metadata = find_task_instance(record.instance_id).context["metadata"]
    assert (metadata["workflow_id"], metadata["instance_id"], metadata["runner"], metadata["carried"], metadata["a"]) == (
        record.run_id, record.instance_id, RUNNER, "yes", True)
    assert torn_down == [record.run_id]


@pytest.mark.asyncio
async def test_a_run_whose_step_fails_is_recorded_failed_with_its_error(stores, torn_down):
    task = _put(Step(id="a", version=None, needs=["never"]))
    record = _record(task)

    ended = await play_record(record.run_id)

    assert ended.status is RunStatus.FAILED and "conformance step needs ['never']" in ended.error
    assert run_store.get_run(record.run_id).status is RunStatus.FAILED
    assert torn_down == [record.run_id]


@pytest.mark.asyncio
async def test_a_cancelled_call_records_the_run_canceled_tears_it_down_and_returns(stores, torn_down):
    task = _put(Step(id="a", version=None, nap=600))
    record = _record(task)
    playing = asyncio.ensure_future(play_record(record.run_id))
    await _until(lambda: (instance := find_task_instance(record.instance_id)) is not None
                 and instance.status == "running")

    playing.cancel()
    assert (await playing).status is RunStatus.CANCELED

    assert run_store.get_run(record.run_id).status is RunStatus.CANCELED
    assert torn_down == [record.run_id]


@pytest.mark.asyncio
async def test_a_run_given_an_instance_continues_it_from_start_step(stores, torn_down):
    task = _put(Step(id="a", version=None, needs=["first"]), Step(id="b", version=None, needs=["a", "resumed"]))
    first = _record(task, metadata={"first": True})
    assert (await play_record(first.run_id)).status is RunStatus.FAILED

    resumed = _record(task, instance_id=first.instance_id, metadata={"start_step": 1, "first": False, "resumed": True})
    ended = await play_record(resumed.run_id)

    assert ended.status is RunStatus.COMPLETED, ended.error
    metadata = find_task_instance(first.instance_id).context["metadata"]
    assert (metadata["workflow_id"], metadata["a"], metadata["b"]) == (resumed.run_id, True, True)


@pytest.mark.asyncio
async def test_a_run_given_an_instance_of_another_version_fails_without_running(stores, torn_down):
    task = _put(Step(id="a", version=None))
    register_task_instance(task.id, task.version + 1, 1, instance_id="inst-other-version")
    record = _record(task, instance_id="inst-other-version")

    ended = await play_record(record.run_id)

    assert ended.status is RunStatus.FAILED
    assert f"is a run of {task.id} v{task.version + 1}, not of {task.id} v{task.version}" in ended.error
    assert "a" not in (find_task_instance("inst-other-version").context or {}).get("metadata", {})
    assert torn_down == []


@pytest.mark.asyncio
async def test_a_run_index_without_the_record_raises_lookup_error(stores, torn_down):
    record = RunRecord("no-such-run", RUNNER, "missing", 1, "missing")
    result = await execute_run(record, runner_type=RUNNER)
    assert isinstance(result.exception, LookupError) and "no-such-run" in result.error


@pytest.mark.asyncio
@pytest.mark.parametrize("status", [RunStatus.COMPLETED, RunStatus.FAILED, RunStatus.CANCELED])
async def test_a_run_that_already_ended_is_returned_as_it_is_and_nothing_plays(stores, torn_down, monkeypatch, status):
    task = _put(Step(id="a", version=None))
    record = _record(task, status=status)
    monkeypatch.setattr(Task, "get", classmethod(lambda cls, *args, **kwargs: pytest.fail("the task was loaded")))

    ended = await play_record(record.run_id)

    assert ended.to_dict() == run_store.get_run(record.run_id).to_dict()
    assert (ended.status, ended.started_at_utc, ended.finished_at_utc) == (status, None, None)
    assert find_task_instance(record.instance_id) is None and torn_down == []


@pytest.mark.asyncio
@pytest.mark.parametrize(("needs", "status"), [((), RunStatus.COMPLETED), (("never",), RunStatus.FAILED)])
async def test_a_kept_run_that_ends_on_its_own_is_left_up(stores, torn_down, needs, status):
    task = _put(Step(id="a", version=None, needs=list(needs)))
    record = _record(task, metadata={KEEP_KEY: True})

    assert (await play_record(record.run_id)).status is status
    assert torn_down == []


@pytest.mark.asyncio
async def test_a_kept_run_that_is_cancelled_is_torn_down(stores, torn_down):
    task = _put(Step(id="a", version=None, nap=600))
    record = _record(task, metadata={KEEP_KEY: True})
    playing = asyncio.ensure_future(play_record(record.run_id))
    await _until(lambda: run_store.get_run(record.run_id).status is RunStatus.RUNNING
                 and find_task_instance(record.instance_id) is not None)

    playing.cancel()
    assert (await playing).status is RunStatus.CANCELED

    assert run_store.get_run(record.run_id).status is RunStatus.CANCELED
    assert torn_down == [record.run_id]


@pytest.mark.asyncio
async def test_a_cancel_that_lands_during_the_teardown_lets_it_finish_and_keeps_the_end(stores, monkeypatch):
    task = _put(Step(id="a", version=None))
    record = _record(task)
    tearing, release, finished = asyncio.Event(), asyncio.Event(), []

    async def teardown_run(context):
        tearing.set()
        await release.wait()
        finished.append(context.metadata["workflow_id"])
        return TeardownReport()

    monkeypatch.setattr(execute_module, "teardown_run", teardown_run)
    playing = asyncio.ensure_future(play_record(record.run_id))
    await asyncio.wait_for(tearing.wait(), 10)

    playing.cancel()
    await asyncio.sleep(0.05)
    assert not playing.done()
    release.set()
    with pytest.raises(asyncio.CancelledError):
        await playing

    assert finished == [record.run_id]
    assert run_store.get_run(record.run_id).status is RunStatus.COMPLETED


async def _until(condition, timeout=10.0):
    deadline = asyncio.get_running_loop().time() + timeout
    while not condition():
        assert asyncio.get_running_loop().time() < deadline, "condition never held"
        await asyncio.sleep(0.02)
