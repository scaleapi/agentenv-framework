"""Execute a submitted run against the configured stores."""

from __future__ import annotations

import asyncio
import contextlib
import logging
from collections.abc import Callable
from dataclasses import dataclass
from typing import Optional

from agent_env.runner import store as run_store
from agent_env.runner.runner import KEEP_KEY, RunRecord, RunStatus, run_outcome
from agent_env.task import Task
from agent_env.task.store import TaskInstance, find_task_instance
from agent_env.task.teardown import TERMINATE_TIMEOUT_SECONDS, teardown_run
from agent_env.task_step import TaskStepContext

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class RunExecutionResult:
    """The recorded outcome and the original exception, if any, for a runner deciding whether to retry."""

    status: RunStatus
    error: Optional[str] = None
    exception: Optional[BaseException] = None
    kept: bool = False


def seed_context(record: RunRecord, stored: Optional[TaskInstance], runner_type: str) -> TaskStepContext:
    """Restore any prior context, apply overrides and identify the new run to its steps."""
    context = TaskStepContext.from_dict(stored.context) if stored and stored.context else TaskStepContext()
    context.metadata = {
        **context.metadata, **(record.overrides.get("metadata") or {}),
        "workflow_id": record.run_id, "instance_id": record.instance_id, "runner": runner_type,
    }
    return context


async def execute_run(
    record: RunRecord,
    *,
    runner_type: str,
    teardown_timeout: float = 2 * TERMINATE_TIMEOUT_SECONDS,
    on_context: Optional[Callable[[TaskStepContext], None]] = None,
    on_teardown_start: Optional[Callable[[], None]] = None,
    on_teardown_end: Optional[Callable[[], None]] = None,
    skip_teardown: Optional[Callable[[], bool]] = None,
    is_stopping: Optional[Callable[[], bool]] = None,
) -> RunExecutionResult:
    """Run an indexed record once. The synchronous hooks let the runner track and coordinate teardown.
    Cancellation unwinds the task and records CANCELED unless the runner is stopping for later reconciliation.
    """
    run_id = record.run_id
    run_task = None
    context = None
    exception = None
    try:
        if run_store.get_run(run_id).status == RunStatus.CANCELED:
            return RunExecutionResult(RunStatus.CANCELED)
        run_store.set_running(run_id)
        logger.info("Run %s starting (task=%s v%s)", run_id, record.task_id, record.task_version)
        stored = find_task_instance(record.instance_id)
        version = record.task_version if record.task_version is not None or stored is None else stored.task_version
        if stored is not None and (stored.task_id, stored.task_version) != (record.task_id, version):
            raise ValueError(f"Instance {record.instance_id} is a run of {stored.task_id} v{stored.task_version}, "
                             f"not of {record.task_id} v{version}")
        task = Task.get(record.task_id, version)
        if task is None:
            raise LookupError(f"Task {record.task_id} v{version} not found")

        context = seed_context(record, stored, runner_type)
        if on_context is not None:
            on_context(context)
        run_task = asyncio.ensure_future(task.run(
            agent_model=record.overrides.get("agent_model"),
            agent_artifact_id=record.overrides.get("agent_artifact_id"),
            context=context,
            instance_id=record.instance_id,
            start_step=int(context.metadata.get("start_step") or 0),
        ))
        await run_task
        status, error = _finish(run_id, context)
    except asyncio.CancelledError:
        # A cancel can land between Task.run() finishing and this coroutine resuming. Its outcome wins.
        if run_task is not None and run_task.done() and not run_task.cancelled():
            exception = run_task.exception()
            status, error = _finish(run_id, context, exception)
        else:
            if run_task is not None:
                run_task.cancel()
                with contextlib.suppress(asyncio.CancelledError, Exception):
                    await run_task
            if is_stopping is not None and is_stopping():
                logger.info("Run %s interrupted by shutdown", run_id)
                return RunExecutionResult(RunStatus.RUNNING)
            run_store.mark_terminal(run_id, RunStatus.CANCELED)
            logger.info("Run %s canceled", run_id)
            return RunExecutionResult(RunStatus.CANCELED)
    except Exception as exc:
        logger.exception("Run %s failed", run_id)
        exception = exc
        status, error = run_outcome(context, exc)
        run_store.mark_terminal(run_id, status, error=error)
    finally:
        kept = bool(context is not None and context.metadata.get(KEEP_KEY) and run_task is not None
                    and run_task.done() and not run_task.cancelled())
        if context is not None and not kept and not (skip_teardown and skip_teardown()):
            if on_teardown_start is not None:
                on_teardown_start()
            try:
                async with asyncio.timeout(teardown_timeout):
                    await teardown_and_log(run_id, context)
            except TimeoutError:
                logger.warning("Run %s: stopped waiting for its teardown after %ss; what it hadn't "
                               "removed is still up", run_id, teardown_timeout)
            finally:
                if on_teardown_end is not None:
                    on_teardown_end()
    return RunExecutionResult(status, error, exception, kept)


def _finish(run_id: str, context: TaskStepContext, exc: Optional[BaseException] = None) -> tuple[RunStatus, Optional[str]]:
    status, error = run_outcome(context, exc)
    run_store.mark_terminal(run_id, status, error=error)
    if error:
        logger.warning("Run %s failed: %s", run_id, error)
    else:
        logger.info("Run %s completed", run_id)
    return status, error


async def teardown_and_log(run_id: str, context: TaskStepContext) -> None:
    report = await teardown_run(context)
    for sandbox, why in report.failed:
        logger.warning("Run %s: couldn't tear down %s: %s", run_id, sandbox.sandbox_id, why)
    for sandbox in report.left:
        logger.warning("Run %s: %s is still up", run_id, sandbox.sandbox_id)
