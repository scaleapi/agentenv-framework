import asyncio
from unittest.mock import AsyncMock

import pytest

from agent_env.config import Config
from agent_env.runner import KEEP_KEY, RunExecutionResult, RunRecord, RunStatus, execute_run, execution
from agent_env.runner import store as run_store
from agent_env.task import Task, teardown
from agent_env.task.store import find_task_instance
from agent_env.task.teardown import recorded_still_up, teardown_run
from agent_env.task_step import TaskStepContext
from agent_env.task_step.context import DeployedSandbox
from agent_env.task_step.review_store import get_review_store
from agent_env.task_step.task_steps.review import ReviewAbortedError, ReviewTaskStep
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


@pytest.mark.parametrize("keep", [False, True])
async def test_suspending_releases_sandboxes_and_restores_only_finished_branches(local_stores, monkeypatch, keep):
    ran = []
    received = []

    class Work(Step):
        type = "work"

        async def execute(self, context):
            ran.append(self.id)
            if self.id == "join":
                received.append(context.metadata["review_decisions"]["gate"])
            else:
                context.deployed_sandboxes.append(DeployedSandbox(self.id, f"box-{self.id}", "vm", "test"))
            return await super().execute(context)

    local_stores.task_step_registry()[Work.type] = Work
    provider = AsyncMock(ON_THIS_MACHINE=False)
    monkeypatch.setattr(teardown, "build_sandbox_provider", lambda backend: provider)
    task = Task.put(id="task", steps=[
        Work(id="a", version=None, depends_on=[]),
        ReviewTaskStep("gate", None, depends_on=["a"]),
        Work(id="b", version=None, depends_on=[]),
        Work(id="join", version=None, depends_on=["gate", "b"], needs=["a", "b"]),
    ])
    record = _record(task, **{KEEP_KEY: keep})
    result = await execute_run(record, runner_type="worker", suspend_on_wait=True)
    stored = find_task_instance(record.instance_id)
    indexed = run_store.get_run(record.run_id)
    assert result.status is indexed.status is RunStatus.WAITING
    assert not result.kept
    assert result.exception is result.error is None
    assert result.wait_info == stored.wait_info == indexed.wait_info
    assert result.wait_info["wait_id"] == "instance:gate"
    assert not recorded_still_up(TaskStepContext.from_dict(stored.context))
    assert {call.args[0] for call in provider.terminate_sandbox.await_args_list} == {"box-a", "box-b"}
    assert sorted(ran) == ["a", "b"]
    assert "_suspend_on_wait" not in stored.context["metadata"]

    details = dict(comment="Reviewed", values={"count": 2}, edits={"text": b"revised"})
    get_review_store().record_decision(record.instance_id, "gate", "approve", **details)
    resumed = await execute_run(indexed, runner_type="worker", suspend_on_wait=True)
    assert resumed.status == RunStatus.COMPLETED
    assert run_store.get_run(record.run_id).wait_info is None
    assert run_store.get_run(record.run_id).owner is None
    assert sorted(ran) == ["a", "b", "join"]
    assert len(received) == 1
    assert received[0]["values"] == details["values"]
    assert received[0]["comment"] == details["comment"]
    assert received[0]["edits"][0]["path"] == next(iter(details["edits"]))
    assert provider.terminate_sandbox.await_count == 2


@pytest.mark.parametrize("decision", ["abort", "reject"])
async def test_halt_on_resume_reports_the_review_error_and_skips_the_next_step(decision):
    task = Task.put(id="task", steps=[ReviewTaskStep("gate", None), Step(id="c", version=None)])
    record = _record(task)
    assert (await execute_run(record, runner_type="worker", suspend_on_wait=True)).status == RunStatus.WAITING
    get_review_store().record_decision(record.instance_id, "gate", decision)
    result = await execute_run(record, runner_type="worker", suspend_on_wait=True)
    assert result.status == RunStatus.FAILED
    assert isinstance(result.exception, ReviewAbortedError)
    assert "c" not in find_task_instance(record.instance_id).context["metadata"]


async def test_an_infrastructure_retry_can_play_an_already_running_record():
    task = Task.put(id="task", steps=[Step(id="done", version=None)])
    record = _record(task)
    run_store.set_running(record.run_id)
    result = await execute_run(run_store.get_run(record.run_id), runner_type="worker")
    assert result.status is RunStatus.COMPLETED
    assert find_task_instance(record.instance_id).context["metadata"]["done"]
