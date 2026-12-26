"""Execute a submitted run against the configured stores."""

from __future__ import annotations

import asyncio
import contextlib
import logging
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, Optional

from agent_env.runner import store as run_store
from agent_env.runner.runner import KEEP_KEY, RunRecord, RunStatus, run_outcome
from agent_env.task import StepSuspended, Task
from agent_env.task.result import record_cancelled_run
from agent_env.task.store import TORN_DOWN_KEY, TaskInstance, find_task_instance, record_torn_down
from agent_env.task.teardown import TERMINATE_TIMEOUT_SECONDS, teardown_run
from agent_env.task_step import TaskStepContext
from agent_env.task_step.context import REVIEW_DECISIONS_KEY, SUSPEND_ON_WAIT_KEY
from agent_env.task_step.review_store import get_review_store

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class RunExecutionResult:
    """The recorded outcome and the original exception, if any, for a runner deciding whether to retry."""

    status: RunStatus
    error: Optional[str] = None
    exception: Optional[BaseException] = None
    kept: bool = False
    wait_info: Optional[dict[str, Any]] = None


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
    suspend_on_wait: bool = False,
    teardown_timeout: float = 2 * TERMINATE_TIMEOUT_SECONDS,
    on_context: Optional[Callable[[TaskStepContext], None]] = None,
    on_teardown_start: Optional[Callable[[], None]] = None,
    on_teardown_end: Optional[Callable[[], None]] = None,
    skip_teardown: Optional[Callable[[], bool]] = None,
    is_stopping: Optional[Callable[[], bool]] = None,
    renew_owner: bool = True,
) -> RunExecutionResult:
    """Run an indexed record once. The synchronous hooks let the runner track and coordinate teardown.
    With suspend_on_wait, a review releases the worker and its sandboxes until the instance resumes.
    Cancellation unwinds the task and records CANCELED unless the runner is stopping for later reconciliation.
    """
    run_id = record.run_id
    run_task = None
    context = None
    exception = None
    wait_info = None
    owned = runner_type == run_store.LOCAL_RUNNER or record.runner == run_store.LOCAL_RUNNER or record.owner is not None
    owner = run_store.current_owner(renews=run_store.owner_renews(record.owner)) if owned else None
    claimed = run_store.set_running(run_id, owner=owner)
    current = None
    if not claimed:
        current = run_store.get_run(run_id)
        if current is None:
            exc = LookupError(f"Run {run_id} not found")
            logger.exception("Run %s failed", run_id)
            return RunExecutionResult(RunStatus.FAILED, error=f"LookupError: {exc}", exception=exc)
        # A worker retry can arrive with a RUNNING record. A saved wait must have one claimant.
        if (current.status != RunStatus.RUNNING or record.status != RunStatus.RUNNING
                or current.resumed_at_utc is not None):
            return RunExecutionResult(current.status, error=current.error, wait_info=current.waiting)
    should_renew = renew_owner and owner is not None and (claimed or current.owner is not None)
    if should_renew and not claimed:
        run_store.see(run_id)
    async with _renew_seen(run_id, enabled=should_renew):
        try:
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
            if suspend_on_wait:
                context.metadata[SUSPEND_ON_WAIT_KEY] = True
            else:
                context.metadata.pop(SUSPEND_ON_WAIT_KEY, None)
            resuming = stored is not None and stored.status == "waiting"
            if on_context is not None:
                on_context(context)
            run_task = asyncio.ensure_future(task.run(
                agent_model=record.overrides.get("agent_model"),
                agent_artifact_id=record.overrides.get("agent_artifact_id"),
                context=context,
                instance_id=record.instance_id,
                start_step=0 if resuming else int(context.metadata.get("start_step") or 0),
            ))
            await run_task
            status, error = _finish(run_id, context)
        except StepSuspended as suspended:
            wait_info = suspended.to_dict()
            status, error = RunStatus.WAITING, None
        except asyncio.CancelledError:
            # A cancel can land between Task.run() finishing and this coroutine resuming. Its outcome wins.
            if (run_task is not None and run_task.done() and not run_task.cancelled()
                    and not isinstance(run_task.exception(), StepSuspended)):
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
                run_store.mark_terminal(run_id, RunStatus.CANCELED, decisions=_decisions(context))
                if run_task is not None and not run_task.cancelled() and isinstance(run_task.exception(), StepSuspended):
                    wait_info = run_task.exception().to_dict()
                    _cancel_paused_instance(record.instance_id)
                logger.info("Run %s canceled", run_id)
                return RunExecutionResult(RunStatus.CANCELED)
        except Exception as exc:
            logger.exception("Run %s failed", run_id)
            exception = exc
            status, error = run_outcome(context, exc)
            run_store.mark_terminal(run_id, status, error=error, decisions=_decisions(context))
        finally:
            kept = bool(wait_info is None and context is not None and context.metadata.get(KEEP_KEY) and run_task is not None
                        and run_task.done() and not run_task.cancelled())
            if context is not None and not kept and (wait_info is not None or not (skip_teardown and skip_teardown())):
                if on_teardown_start is not None:
                    on_teardown_start()
                cleanup = asyncio.create_task(_cleanup(record, context, wait_info is not None, teardown_timeout))
                try:
                    await asyncio.shield(cleanup)
                except asyncio.CancelledError:
                    await cleanup
                    if wait_info is not None:
                        run_store.mark_terminal(run_id, RunStatus.CANCELED, decisions=_decisions(context))
                        _cancel_paused_instance(record.instance_id)
                    raise
                finally:
                    if on_teardown_end is not None:
                        on_teardown_end()
        if wait_info is not None:
            # Publish WAITING only after cleanup. Another worker may claim it as soon as it is visible.
            if not run_store.set_waiting(run_id, wait_info, _decisions(context)):
                current = run_store.get_run(run_id)
                if current.status == RunStatus.CANCELED:
                    _cancel_paused_instance(record.instance_id)
                return RunExecutionResult(current.status, error=current.error, wait_info=current.waiting)
        return RunExecutionResult(status, error, exception, kept, wait_info)


@contextlib.asynccontextmanager
async def _renew_seen(run_id: str, *, enabled: bool):
    """Renew an owned run's ``seen`` lease in the background while the block runs, including teardown."""
    if not enabled:
        yield
        return
    seeing = asyncio.create_task(_keep_seen(run_id), name=f"agent-env-run-seen-{run_id}")
    try:
        yield
    finally:
        seeing.cancel()
        with contextlib.suppress(asyncio.CancelledError):
            await seeing


async def _keep_seen(run_id: str) -> None:
    """Keep renewing an owned run's ``seen`` lease while this pass executes, including through teardown."""
    while True:
        await asyncio.sleep(run_store.OWNER_SEEN_SECONDS)
        try:
            if not run_store.see(run_id):
                return
        except Exception:
            logger.warning("Run %s: couldn't mark it seen; trying again in %ss",
                           run_id, run_store.OWNER_SEEN_SECONDS, exc_info=True)


def _decisions(context: Optional[TaskStepContext]) -> Optional[dict]:
    return context.metadata.get(REVIEW_DECISIONS_KEY) if context else None


def _cancel_paused_instance(instance_id: str) -> None:
    instance = find_task_instance(instance_id)
    if instance and instance.status == "waiting":
        task = Task.get(instance.task_id, instance.task_version)
        record_cancelled_run(instance_id, "Canceled while waiting", Task._utc_now_str(),
                             task.steps if task else [], TaskStepContext.from_dict(instance.context or {}),
                             attempt_epoch=instance.attempt_epoch)
    get_review_store().cancel_for_instance(instance_id)


async def cancel_waiting_run(run_id: str) -> bool:
    """End a saved run only if a worker hasn't already claimed it."""
    record = run_store.get_run(run_id)
    if record is None or not run_store.end_waiting(run_id):
        return False
    await asyncio.to_thread(_cancel_paused_instance, record.instance_id)
    return True


def _finish(run_id: str, context: TaskStepContext, exc: Optional[BaseException] = None) -> tuple[RunStatus, Optional[str]]:
    status, error = run_outcome(context, exc)
    run_store.mark_terminal(run_id, status, error=error, decisions=_decisions(context))
    if error:
        logger.warning("Run %s failed: %s", run_id, error)
    else:
        logger.info("Run %s completed", run_id)
    return status, error


async def _cleanup(record: RunRecord, context: TaskStepContext, waiting: bool, timeout: float) -> None:
    try:
        async with asyncio.timeout(timeout):
            await teardown_and_log(record.run_id, context)
            if waiting and (ids := context.metadata.get(TORN_DOWN_KEY)):
                await record_torn_down(record.instance_id, ids)
    except TimeoutError:
        logger.warning("Run %s: stopped waiting for its teardown after %ss; what it hadn't removed is still up",
                       record.run_id, timeout)


async def teardown_and_log(run_id: str, context: TaskStepContext) -> None:
    report = await teardown_run(context)
    for sandbox, why in report.failed:
        logger.warning("Run %s: couldn't tear down %s: %s", run_id, sandbox.sandbox_id, why)
    for sandbox in report.left:
        logger.warning("Run %s: %s is still up", run_id, sandbox.sandbox_id)
