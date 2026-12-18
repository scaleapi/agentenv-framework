import asyncio
from unittest.mock import AsyncMock

import pytest

from agent_env.config import Config
from agent_env.runner import KEEP_KEY, RunExecutionResult, RunRecord, RunStatus, execute_run, execution
from agent_env.runner import store as run_store
from agent_env.task import Task
from agent_env.task.store import find_task_instance
from agent_env.task.teardown import teardown_run
from tst.runner.conformance import Step

pytestmark = pytest.mark.asyncio


@pytest.fixture(autouse=True)
def task_steps(local_stores, monkeypatch):
    steps = {**local_stores.task_step_registry(), Step.type: Step}
    monkeypatch.setattr(Config, "task_step_registry", lambda self: steps)


def _record(task, run_id="run", *, version=1, **metadata):
    return run_store.insert_run(RunRecord(
        run_id=run_id, runner="worker", task_id=task.id, task_version=version, instance_id="instance",
        overrides={"metadata": metadata, "agent_model": "model", "agent_artifact_id": "agent"},
    ))


async def test_execute_run_records_the_run_and_passes_its_identity_and_overrides():
    task = Task.put(id="task", steps=[Step(id="done", version=None, needs=["carried"])])
    record = _record(task, carried=True, runner="old", workflow_id="old", instance_id="old")
    observed = []

    def on_context(context):
        observed.append(run_store.get_run(record.run_id).status)

    result = await execute_run(record, runner_type="worker", on_context=on_context)

    assert observed == [RunStatus.RUNNING]
    assert result == RunExecutionResult(RunStatus.COMPLETED)
    assert run_store.get_run(record.run_id).status is RunStatus.COMPLETED
    context = find_task_instance(record.instance_id).context
    assert (context["agent_model"], context["agent_artifact_id"]) == ("model", "agent")
    metadata = context["metadata"]
    assert (metadata["workflow_id"], metadata["instance_id"], metadata["runner"]) == ("run", "instance", "worker")
    assert metadata["done"]


async def test_a_nonfatal_step_failure_marks_the_run_failed_without_an_exception():
    task = Task.put(id="task", steps=[Step(id="check", version=None, needs=["missing"], fail_task_on_error=False)])
    record = _record(task)
    result = await execute_run(record, runner_type="worker")
    saved = run_store.get_run(record.run_id)
    assert result.status is saved.status is RunStatus.FAILED
    assert result.error == saved.error
    assert "missing" in result.error
    assert result.exception is None


async def test_the_runner_can_classify_the_exception_that_failed_the_task():
    task = Task.put(id="task", steps=[Step(id="connect", version=None, flaky="first")])
    record = _record(task)
    result = await execute_run(record, runner_type="worker")
    saved = run_store.get_run(record.run_id)
    assert result.status is saved.status is RunStatus.FAILED
    assert isinstance(result.exception, ConnectionError)
    assert result.error == saved.error == f"ConnectionError: {result.exception}"


async def test_resuming_uses_the_stored_version_and_context_and_skips_completed_steps():
    task = Task.put(id="task", steps=[Step(id="prepared", version=None, needs=["first"]),
                                      Step(id="done", version=None, needs=["prepared", "resumed"])])
    first = await execute_run(_record(task, first=True), runner_type="worker")
    assert first.status is RunStatus.FAILED

    Task.put(id="task", steps=[Step(id="other", version=None)])
    resumed = _record(task, "resume", version=None, start_step=1, first=False, resumed=True)
    result = await execute_run(resumed, runner_type="worker")
    assert result.status is RunStatus.COMPLETED
    stored = find_task_instance(resumed.instance_id)
    assert stored.task_version == task.version
    assert stored.context["metadata"]["done"]
    assert stored.context["metadata"]["workflow_id"] == "resume"


@pytest.mark.parametrize("keep, fail", [(False, False), (True, False), (True, True)])
async def test_keep_skips_teardown_on_success_or_failure(monkeypatch, keep, fail):
    teardown = AsyncMock(wraps=teardown_run)
    monkeypatch.setattr(execution, "teardown_run", teardown)
    task = Task.put(id="task", steps=[Step(id="check", version=None, needs=["missing"] if fail else [])])
    record = _record(task, **{KEEP_KEY: keep})
    result = await execute_run(record, runner_type="worker")
    assert result.status is (RunStatus.FAILED if fail else RunStatus.COMPLETED)
    assert result.kept is keep
    assert teardown.await_count == (0 if keep else 1)


@pytest.mark.parametrize("stopping", [False, True])
async def test_cancellation_unwinds_the_step_and_tears_down_even_a_kept_run(local_stores, monkeypatch, stopping):
    started = asyncio.Event()
    events = []

    class WaitingStep(Step):
        type = "waiting"

        async def execute(self, context):
            started.set()
            try:
                await asyncio.Future()
            finally:
                events.append("unwound")

    local_stores.task_step_registry()[WaitingStep.type] = WaitingStep
    teardown = AsyncMock(wraps=teardown_run)
    monkeypatch.setattr(execution, "teardown_run", teardown)
    task = Task.put(id="task", steps=[WaitingStep(id="wait", version=None)])
    record = _record(task, **{KEEP_KEY: True})
    worker = asyncio.create_task(execute_run(
        record, runner_type="worker",
        is_stopping=lambda: stopping,
        on_teardown_start=lambda: events.append("tearing down"),
        on_teardown_end=lambda: events.append("finished"),
    ))
    await asyncio.wait_for(started.wait(), 5)
    worker.cancel()
    result = await asyncio.wait_for(worker, 5)

    expected = RunStatus.RUNNING if stopping else RunStatus.CANCELED
    assert result == RunExecutionResult(expected)
    assert run_store.get_run(record.run_id).status is expected
    assert find_task_instance(record.instance_id).status == "cancelled"
    assert events == ["unwound", "tearing down", "finished"]
    teardown.assert_awaited_once()
    assert teardown.await_args.args[0].metadata["workflow_id"] == record.run_id
