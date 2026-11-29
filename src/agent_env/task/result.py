"""A finished run's result, decided in one place for every worker.

``grade_version`` decides it from the run's steps and context under a version of the result rules, and
``record_run_result`` keeps it on the task instance as ``result``, a top-level field outside the context, so it never
travels with the context between a worker's steps. ``Task.run`` records it when a call ends the run, through
``record_run_end``; a worker that runs the steps itself awaits ``record_run_end`` the same way when its run ends, so a
run gets the same result however it was launched, and ``record_cancelled_run`` when it marks a run cancelled.

Each version of the rules is a function in ``RESULT_RULES``. A stored result keeps the version it was decided under,
so a new version changes no stored result: a run's own grading uses ``RESULT_RULES_VERSION``.
"""

from __future__ import annotations

import asyncio
import contextlib
import logging
import threading
from dataclasses import dataclass
from datetime import datetime, timezone
from enum import StrEnum
from typing import Any, Callable, Optional, Sequence

from agent_env.runner.runner import RunStatus, run_outcome
from agent_env.task import store as _store
from agent_env.task_step.context import TaskStepContext
from agent_env.task_step.task_step import TaskStep
from agent_env.task_step.task_steps.verifiers.verifier import GRADES_KEY

logger = logging.getLogger(__name__)

# What a grade version keeps of each named grade; its rows, output and judge calls stay in the context's grades.
GRADE_FIELDS = ("score", "min_passing_score", "passed", "verifier_status", "verifier_type", "verifier_version",
                "verifier_settings")
UNCLASSIFIED = "unclassified"


class RunResult(StrEnum):
    PASSED = "passed"
    BELOW_THRESHOLD = "below_threshold"
    GRADED = "graded"
    UNGRADED = "ungraded"
    CANCELLED = "cancelled"


@dataclass(frozen=True)
class Decision:
    result: RunResult
    cause: Optional[str] = None


ResultRules = Callable[[Sequence[TaskStep], TaskStepContext, Optional[BaseException], bool], Decision]


def recorded_scores(steps: Sequence[TaskStep], context: TaskStepContext) -> dict[str, float]:
    """Every score a run of ``steps`` recorded, by the id of the step that recorded it, or by its verification's key
    when that isn't a step's verifier id."""
    step_ids = {step.verifier_id: step.id for step in steps if getattr(step, "verifier_id", None)}
    scores = {}
    for key, verification in (context.metadata.get("verifications") or {}).items():
        score = verification.get("score")
        if isinstance(score, (int, float)):
            scores[step_ids.get(key, key)] = float(score)
    return scores


def rules_v0(steps: Sequence[TaskStep], context: TaskStepContext, error: Optional[BaseException],
             cancelled: bool) -> Decision:
    """The bundle classifier as it stood, under O1's names: ``cancelled``; ``ungraded`` with cause ``unclassified``
    when the run raised or a step failed that no retry recovered (``run_outcome``); ``graded`` when it recorded no
    score; ``passed`` when every score is at least 1; ``below_threshold`` otherwise."""
    if cancelled:
        return Decision(RunResult.CANCELLED)
    if run_outcome(context, error)[0] is RunStatus.FAILED:
        return Decision(RunResult.UNGRADED, UNCLASSIFIED)
    scores = recorded_scores(steps, context)
    if not scores:
        return Decision(RunResult.GRADED)
    return Decision(RunResult.PASSED if all(score >= 1 for score in scores.values()) else RunResult.BELOW_THRESHOLD)


RESULT_RULES: dict[int, ResultRules] = {0: rules_v0}
RESULT_RULES_VERSION = 0


def decide(steps: Sequence[TaskStep], context: TaskStepContext, error: Optional[BaseException] = None,
           cancelled: bool = False) -> Decision:
    """The run's result and cause under ``RESULT_RULES_VERSION``."""
    return RESULT_RULES[RESULT_RULES_VERSION](steps, context, error, cancelled)


def grade_version(steps: Sequence[TaskStep], context: TaskStepContext, *, error: Optional[BaseException] = None,
                  cancelled: bool = False, now: Optional[datetime] = None) -> dict[str, Any]:
    """The run's grading as one entry of ``result``: the result and its cause under ``RESULT_RULES_VERSION``, the
    scores they were decided on, each named grade's ``GRADE_FIELDS``, and when."""
    decision = decide(steps, context, error, cancelled)
    grades = context.metadata.get(GRADES_KEY) or {}
    return {
        "result_rules_version": RESULT_RULES_VERSION,
        "result": str(decision.result),
        "cause": decision.cause,
        "scores": recorded_scores(steps, context),
        "grades": {name: {field: grade.get(field) for field in GRADE_FIELDS}
                   for name, grade in grades.items() if isinstance(grade, dict)},
        "at": (now or datetime.now(timezone.utc)).isoformat(),
    }


def record_run_result(instance_id: str, steps: Sequence[TaskStep], context: TaskStepContext, *,
                      error: Optional[BaseException] = None, cancelled: bool = False,
                      attempt_epoch: Optional[int] = None) -> Optional[dict[str, Any]]:
    """Decide how the run ended, ``error`` being what it raised, and keep that as its instance's ``result``, unless an
    attempt later than ``attempt_epoch`` owns the instance. A run that ends again, as a resumed one does, replaces the
    result it recorded before. Returns the entry it recorded, or None, logged, when it recorded none."""
    entry = grade_version(steps, context, error=error, cancelled=cancelled)
    if _store.record_result(instance_id, [entry], attempt_epoch):
        return entry
    logger.warning("The %s result of %s wasn't recorded: the instance wasn't found, or an attempt later than %s owns it",
                   entry["result"], instance_id, attempt_epoch)
    return None


async def record_run_end(instance_id: str, steps: Sequence[TaskStep], context: TaskStepContext, attempt_epoch: int,
                         error: Optional[BaseException] = None) -> None:
    """Record how the run ended, on a thread, so a slow store holds up no other run. A cancel can't stop that write:
    the run is then recorded cancelled after it, as every caller of a run that raises ``CancelledError`` takes it, and
    the cancel is raised. Whichever side sees the other second records the cancel, and a second cancel only cuts the
    wait short. A result that didn't land, as when the store is down, isn't followed by another that would fail the
    same way: the result is left missing, logged. A worker that awaits the result writes itself would reopen that
    window, so it calls this."""
    lock, seen = threading.Lock(), {"cancelled": False, "done": False, "landed": False}

    def write() -> None:
        landed = record_run_result(instance_id, steps, context, error=error, attempt_epoch=attempt_epoch) is not None
        with lock:
            seen.update(done=True, landed=landed)
            cancelled = seen["cancelled"]
        if cancelled and landed:
            record_run_result(instance_id, steps, context, cancelled=True, attempt_epoch=attempt_epoch)

    writing = asyncio.ensure_future(asyncio.to_thread(write))
    try:
        await asyncio.shield(writing)
    except asyncio.CancelledError:
        with lock:
            seen["cancelled"] = True
            follow = seen["done"] and seen["landed"]
        if follow:
            writing = asyncio.ensure_future(asyncio.to_thread(
                record_run_result, instance_id, steps, context, cancelled=True, attempt_epoch=attempt_epoch))
        with contextlib.suppress(asyncio.CancelledError):
            await asyncio.shield(writing)
        raise


def record_cancelled_run(instance_id: str, reason: str, completed_at_utc: str, steps: Sequence[TaskStep],
                         context: TaskStepContext, *, attempt_epoch: Optional[int] = None,
                         usage: Optional[list[dict]] = None) -> None:
    """Mark the run cancelled with ``reason``, its ``usage`` joining the ledger, and record its ``cancelled`` result,
    unless an attempt later than ``attempt_epoch`` owns the instance. When the store didn't take the mark, as when it
    is down, the result isn't tried too, which would fail the same way: it is left missing, logged. Synchronous: a
    bundle calls it once its event loop has closed."""
    if _store.record_task_cancelled(instance_id, reason, completed_at_utc, attempt_epoch, usage):
        record_run_result(instance_id, steps, context, cancelled=True, attempt_epoch=attempt_epoch)
    else:
        logger.warning("The cancelled result of %s wasn't tried: the store didn't take its cancel mark", instance_id)
