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

from agent_env.eval.headline import TaskGrades, task_headline
from agent_env.runner.runner import RunStatus, run_outcome
from agent_env.task import store as _store
from agent_env.task.outcome import FailureCause
from agent_env.task_step.context import INFRA_ERROR, TaskStepContext
from agent_env.task_step.task_step import StepRole, TaskStep
from agent_env.task_step.task_steps.always_on_ends import AGENT_FAILURE_ENDS, ALWAYS_ON_KEY
from agent_env.task_step.task_steps.verifiers.verifier import GRADES_KEY, VerifierStatus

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


class Cause(StrEnum):
    """Why a run ended as it did, under result rules 1."""

    NONE = "none"
    AGENT_TIMEOUT = "agent_timeout"
    AGENT_ERROR = "agent_error"
    AGENT_STOPPED = "agent_stopped"
    INFRA_ENVIRONMENT = "infra_environment"
    INFRA_AGENT_SETUP = "infra_agent_setup"
    INFRA_MODEL_PROVIDER = "infra_model_provider"
    INFRA_TASK_STEP = "infra_task_step"
    INTERRUPTED = "interrupted"
    VERIFIER_FAILED = "verifier_failed"
    TASK_ERROR = "task_error"
    CANCELLED = "cancelled"
    UNCLASSIFIED = UNCLASSIFIED


@dataclass(frozen=True)
class Decision:
    """A run's result and its cause; `flags` are the failures the result stands despite, each a step and its cause."""

    result: RunResult
    cause: Optional[str] = None
    flags: tuple[dict[str, Optional[str]], ...] = ()


ResultRules = Callable[[Sequence[TaskStep], TaskStepContext, Optional[BaseException], bool, Optional[Sequence[str]]],
                       Decision]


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
             cancelled: bool, headlines: Optional[Sequence[str]] = None) -> Decision:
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


# The steps whose failure is the environment's or the agent's setup, not the task's or the agent's own.
ENVIRONMENT_STEPS = frozenset({"deploy_env", "deploy_sandbox"})
AGENT_SETUP_STEPS = frozenset({"deploy_agent", "install_agent", "deploy_human_agent", "deploy_user_sim_agent",
                               "episode_agent"})
_AGENT_CAUSES = (Cause.AGENT_TIMEOUT, Cause.AGENT_ERROR, Cause.AGENT_STOPPED)
# A failure the run's grade can't speak past: the agent never had its environment, its setup or its model.
_UNGRADING_CAUSES = (Cause.INFRA_ENVIRONMENT, Cause.INFRA_AGENT_SETUP, Cause.INFRA_MODEL_PROVIDER)
_ALWAYS_ON_ENDS = {"agent_turn_timeout": Cause.AGENT_TIMEOUT, "agent_turn_failed": Cause.AGENT_ERROR}


def rules_v1(steps: Sequence[TaskStep], context: TaskStepContext, error: Optional[BaseException], cancelled: bool,
             headlines: Optional[Sequence[str]] = None) -> Decision:
    """The task's headline decides: ``passed`` or ``below_threshold`` by the headline grade's own pass, ``graded``
    when the task has no single headline, ``ungraded`` when no grade could speak for the run, with the Grades design's
    causes. A failed grade the result reads (the headline's, or one it aggregates or gates on; with no single
    headline, any) is ``verifier_failed``; so is a failure of the environment, the agent's setup or its model
    provider. Any other failure leaves the result standing and is listed in ``flags``."""
    if cancelled:
        return Decision(RunResult.CANCELLED, Cause.CANCELLED)
    unrecovered = _unrecovered(context)
    failures = [(entry, _failure_cause(entry, context)) for entry in unrecovered if not _verdict(entry)]
    if error is not None and not any(isinstance(entry, dict) and entry.get("is_fatal") for entry in unrecovered):
        failures.append(({"step_id": None}, Cause.UNCLASSIFIED))
    grades = {name: grade for name, grade in (context.metadata.get(GRADES_KEY) or {}).items()
              if isinstance(grade, dict)}
    scores = recorded_scores(steps, context)
    task = TaskGrades.of_steps(steps, headlines)
    decided = task_headline(task)
    by_id = {step.id: step for step in steps}
    read = _read_by_result(decided.grade, task, by_id, steps)
    stopped = {_step_of(entry) for entry, _ in failures}
    failed = [name for name in read
              if name in stopped or (grades.get(name) or {}).get("verifier_status") == VerifierStatus.FAILED]
    if failed:
        return _ungraded(Cause.VERIFIER_FAILED, failures, failed)
    if blocking := next((cause for _, cause in failures if cause in _UNGRADING_CAUSES), None):
        return _ungraded(blocking, failures)
    agent = next((cause for _, cause in failures if cause in _AGENT_CAUSES), None) or _always_on_agent_end(context)
    if decided.grade is not None:
        passed = _headline_pass(grades.get(decided.grade), scores.get(decided.grade))
        if passed is None:
            return _ungraded(_no_grade_cause(failures, task), failures)
        return Decision(RunResult.PASSED if passed else RunResult.BELOW_THRESHOLD, agent or Cause.NONE,
                        _flags(failures, agent))
    if any(grade.get("verifier_status") == VerifierStatus.GRADED for grade in grades.values()) or scores:
        return Decision(RunResult.GRADED, agent or Cause.NONE, _flags(failures, agent))
    return _ungraded(_no_grade_cause(failures, task), failures)


RESULT_RULES: dict[int, ResultRules] = {0: rules_v0, 1: rules_v1}
RESULT_RULES_VERSION = 1


def _verdict(entry: Any) -> bool:
    """A grader that raised on purpose after recording a verdict that isn't passing (``VerifierNotPassingError``): its
    grade stands, so its raise is no failure."""
    return isinstance(entry, dict) and entry.get("cause") == FailureCause.VERDICT


def _unrecovered(context: TaskStepContext) -> list[Any]:
    """The run's failed steps that no retry recovered, a malformed entry included, as ``run_outcome`` counts them."""
    return [entry for entry in context.metadata.get("failed_steps") or []
            if not (isinstance(entry, dict) and entry.get("retried"))]


def _failure_cause(entry: Any, context: TaskStepContext) -> Cause:
    """A failed step's cause, from its type, its role and why it failed (#692's ``step_role`` and ``cause``)."""
    if not isinstance(entry, dict):
        return Cause.UNCLASSIFIED
    why, role, step_type = entry.get("cause"), entry.get("step_role"), entry.get("step_type")
    if why == FailureCause.KEY_BUDGET:
        return Cause.INFRA_MODEL_PROVIDER
    if why == FailureCause.KEY_AUTH:
        return Cause.INFRA_AGENT_SETUP
    if step_type in ENVIRONMENT_STEPS:
        return Cause.INFRA_ENVIRONMENT
    if step_type in AGENT_SETUP_STEPS:
        return Cause.INFRA_AGENT_SETUP
    if role == StepRole.AGENT:
        infra = _turn_error_type(context, entry.get("step_id")) == INFRA_ERROR
        if infra or entry.get("error_type") == "AgentTurnInfraError":
            return Cause.INFRA_MODEL_PROVIDER
        if str(entry.get("error") or "").startswith("user_sim_gate:"):
            return Cause.TASK_ERROR
        return Cause.AGENT_TIMEOUT if entry.get("error_type") == "TimeoutError" else Cause.AGENT_ERROR
    if role == StepRole.GRADER:
        return Cause.VERIFIER_FAILED
    return Cause.INFRA_TASK_STEP if why == FailureCause.TRANSIENT else Cause.TASK_ERROR


def _turn_error_type(context: TaskStepContext, step_id: Optional[str]) -> Optional[str]:
    """The error type the agent reported for the last turn ``step_id`` recorded."""
    responses = [r for r in context.prompt_responses if getattr(r, "step_id", None) == step_id]
    return responses[-1].error_type if responses else None


def _always_on_agent_end(context: TaskStepContext) -> Optional[Cause]:
    """An always_on run the agent's own failure ended, which its step records without failing."""
    for record in (context.metadata.get(ALWAYS_ON_KEY) or {}).values():
        if isinstance(record, dict) and record.get("end_reason") in AGENT_FAILURE_ENDS:
            return _ALWAYS_ON_ENDS[record["end_reason"]]
    return None


def _read_by_result(headline: Optional[str], task: TaskGrades, by_id: dict[str, TaskStep],
                    steps: Sequence[TaskStep]) -> list[str]:
    """The grades the result reads: the headline, or with no single headline the named headlines or every grade, and
    every grade those aggregate or gate on, through aggregates of aggregates."""
    read: list[str] = []
    pending = [headline] if headline is not None else list(task.headline_verifiers or task.grades)
    while pending:
        name = pending.pop()
        if name in read:
            continue
        read.append(name)
        sources = getattr(by_id.get(name), "source_steps", None)
        if callable(sources):
            pending.extend(sources(steps))
    return read


def _headline_pass(grade: Optional[dict], legacy_score: Optional[float]) -> Optional[bool]:
    """Whether the headline passed, or None when it gave no grade: a step that writes only a legacy entry passes at a
    score of 1, as rules 0 had it."""
    if grade is not None:
        return bool(grade.get("passed")) if grade.get("verifier_status") == VerifierStatus.GRADED else None
    return legacy_score >= 1 if legacy_score is not None else None


def _no_grade_cause(failures: list[tuple[Any, Cause]], task: TaskGrades) -> Cause:
    """Why a run gave no grade: the failure that stopped it, else its first failure; with none, ``none`` for a task no
    step grades, ``unclassified`` for one whose grader recorded nothing."""
    fatal = next((cause for entry, cause in failures if isinstance(entry, dict) and entry.get("is_fatal")), None)
    if fatal or failures:
        return fatal or failures[0][1]
    return Cause.UNCLASSIFIED if task.grades else Cause.NONE


def _ungraded(cause: Cause, failures: list[tuple[Any, Cause]], grades: Sequence[str] = ()) -> Decision:
    """Ungraded for ``cause``: the failed ``grades`` that gave it are no flags, else the first failure that did."""
    if grades:
        flags = tuple(_flag(entry, why) for entry, why in failures if _step_of(entry) not in grades)
        return Decision(RunResult.UNGRADED, cause, flags)
    return Decision(RunResult.UNGRADED, cause, _flags(failures, cause))


def _flags(failures: list[tuple[Any, Cause]], cause: Optional[Cause]) -> tuple[dict[str, Optional[str]], ...]:
    """Every failure but the first that gave the run its cause."""
    flags, explained = [], False
    for entry, why in failures:
        if why == cause and not explained:
            explained = True
            continue
        flags.append(_flag(entry, why))
    return tuple(flags)


def _step_of(entry: Any) -> Optional[str]:
    return entry.get("step_id") if isinstance(entry, dict) else None


def _flag(entry: Any, why: Cause) -> dict[str, Optional[str]]:
    return {"step": _step_of(entry), "cause": str(why)}


def decide(steps: Sequence[TaskStep], context: TaskStepContext, error: Optional[BaseException] = None,
           cancelled: bool = False, headlines: Optional[Sequence[str]] = None) -> Decision:
    """The run's result and cause under ``RESULT_RULES_VERSION``; ``headlines`` are its task's
    ``headline_verifiers``."""
    return RESULT_RULES[RESULT_RULES_VERSION](steps, context, error, cancelled, headlines)


def grade_version(steps: Sequence[TaskStep], context: TaskStepContext, *, error: Optional[BaseException] = None,
                  cancelled: bool = False, headlines: Optional[Sequence[str]] = None,
                  now: Optional[datetime] = None) -> dict[str, Any]:
    """The run's grading as one entry of ``result``: the result, its cause and the failures it stands despite under
    ``RESULT_RULES_VERSION``, the scores they were decided on, each named grade's ``GRADE_FIELDS``, and when."""
    decision = decide(steps, context, error, cancelled, headlines)
    grades = context.metadata.get(GRADES_KEY) or {}
    return {
        "result_rules_version": RESULT_RULES_VERSION,
        "result": str(decision.result),
        "cause": None if decision.cause is None else str(decision.cause),
        "flags": [dict(flag) for flag in decision.flags],
        "scores": recorded_scores(steps, context),
        "grades": {name: {field: grade.get(field) for field in GRADE_FIELDS}
                   for name, grade in grades.items() if isinstance(grade, dict)},
        "at": (now or datetime.now(timezone.utc)).isoformat(),
    }


def record_run_result(instance_id: str, steps: Sequence[TaskStep], context: TaskStepContext, *,
                      error: Optional[BaseException] = None, cancelled: bool = False,
                      attempt_epoch: Optional[int] = None,
                      headlines: Optional[Sequence[str]] = None) -> Optional[dict[str, Any]]:
    """Decide how the run ended, ``error`` being what it raised, and keep that as its instance's ``result``, unless an
    attempt later than ``attempt_epoch`` owns the instance. A run that ends again, as a resumed one does, replaces the
    result it recorded before. Returns the entry it recorded, or None, logged, when it recorded none."""
    entry = grade_version(steps, context, error=error, cancelled=cancelled, headlines=headlines)
    if _store.record_result(instance_id, [entry], attempt_epoch):
        return entry
    logger.warning("The %s result of %s wasn't recorded: the instance wasn't found, or an attempt later than %s owns it",
                   entry["result"], instance_id, attempt_epoch)
    return None


async def record_run_end(instance_id: str, steps: Sequence[TaskStep], context: TaskStepContext, attempt_epoch: int,
                         error: Optional[BaseException] = None, headlines: Optional[Sequence[str]] = None) -> None:
    """Record how the run ended, on a thread, so a slow store holds up no other run. A cancel can't stop that write:
    the run is then recorded cancelled after it, as every caller of a run that raises ``CancelledError`` takes it, and
    the cancel is raised. Whichever side sees the other second records the cancel, whatever the first write was
    answered, since a write answered as failed may have landed; a second cancel only cuts the wait short. With the store
    reachable the result agrees with how the caller takes the run; with it down the result may be missing, or the run's
    own if that write landed unanswered, both logged. A worker that awaits the result writes itself would reopen that
    window, so it calls this."""
    lock, seen = threading.Lock(), {"cancelled": False, "done": False}

    def write() -> None:
        record_run_result(instance_id, steps, context, error=error, attempt_epoch=attempt_epoch, headlines=headlines)
        with lock:
            seen["done"] = True
            cancelled = seen["cancelled"]
        if cancelled:
            record_run_result(instance_id, steps, context, cancelled=True, attempt_epoch=attempt_epoch,
                              headlines=headlines)

    writing = asyncio.ensure_future(asyncio.to_thread(write))
    try:
        await asyncio.shield(writing)
    except asyncio.CancelledError:
        with lock:
            seen["cancelled"] = True
            follow = seen["done"]
        if follow:
            writing = asyncio.ensure_future(asyncio.to_thread(
                record_run_result, instance_id, steps, context, cancelled=True, attempt_epoch=attempt_epoch,
                headlines=headlines))
        with contextlib.suppress(asyncio.CancelledError):
            await asyncio.shield(writing)
        raise


def record_cancelled_run(instance_id: str, reason: str, completed_at_utc: str, steps: Sequence[TaskStep],
                         context: TaskStepContext, *, attempt_epoch: Optional[int] = None,
                         usage: Optional[list[dict]] = None, headlines: Optional[Sequence[str]] = None) -> None:
    """Mark the run cancelled with ``reason``, its ``usage`` joining the ledger, and its ``cancelled`` result, in one
    write, so the two never disagree and a store that is down costs one write's retries, unless an attempt later than
    ``attempt_epoch`` owns the instance. A completed run's status stays, its result is set: a run cancelled as it ended
    is taken as cancelled. Synchronous: a bundle calls it once its event loop has closed."""
    entry = grade_version(steps, context, cancelled=True, headlines=headlines)
    _store.record_task_cancelled(instance_id, reason, completed_at_utc, attempt_epoch, usage, [entry])
