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
    """A run's result and its cause, with the step whose failure gave the cause (`cause_step`, None for a run-level
    one); `flags` are the failures the result stands despite, each a step (`step_id`) and its cause."""

    result: RunResult
    cause: Optional[str] = None
    flags: tuple[dict[str, Optional[str]], ...] = ()
    cause_step: Optional[str] = None


def unscored(result: Any, cause: Any) -> bool:
    """A run of a task no step grades: ungraded for no failure, which the commands show as unscored."""
    return result == RunResult.UNGRADED and cause == Cause.NONE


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


# The roles of entries recorded before deploy steps declared theirs, by step type.
_ROLES_BY_TYPE = {"deploy_env": StepRole.ENVIRONMENT, "deploy_sandbox": StepRole.ENVIRONMENT,
                  **dict.fromkeys(("deploy_agent", "install_agent", "deploy_human_agent", "deploy_user_sim_agent",
                                   "episode_agent"), StepRole.AGENT_SETUP)}
# The causes of a run its agent failed: its result stands, and a grade skipped for it counts 0 in the statistics.
AGENT_CAUSES = (Cause.AGENT_TIMEOUT, Cause.AGENT_ERROR, Cause.AGENT_STOPPED)
# A failure the run's grade can't speak past: the agent never had its environment, its setup or its model.
_UNGRADING_CAUSES = (Cause.INFRA_ENVIRONMENT, Cause.INFRA_AGENT_SETUP, Cause.INFRA_MODEL_PROVIDER)
_ALWAYS_ON_ENDS = {"agent_turn_timeout": Cause.AGENT_TIMEOUT, "agent_turn_failed": Cause.AGENT_ERROR}
USER_SIM_ERROR = "user_sim_error"
# What a turn's error type says of a run no step failed: a failed user sim spoils it, an infrastructure error means the
# agent never had its turn.
_TURN_CAUSES = {USER_SIM_ERROR: Cause.INFRA_TASK_STEP, INFRA_ERROR: Cause.INFRA_MODEL_PROVIDER,
                "agent_turn_infra_error": Cause.INFRA_MODEL_PROVIDER}


@dataclass(frozen=True)
class _Failure:
    """A failed step no retry recovered, as the rules read it."""

    step: Optional[str]
    cause: Cause
    fatal: bool


def rules_v1(steps: Sequence[TaskStep], context: TaskStepContext, error: Optional[BaseException], cancelled: bool,
             headlines: Optional[Sequence[str]] = None) -> Decision:
    """The task's headline decides: ``passed`` or ``below_threshold`` by the headline grade's own pass, ``graded``
    when the task has no single headline, ``ungraded`` when no grade can speak for the run, with the Grades design's
    causes. Ungraded, in this order: a failed grade the result reads (the headline's, or one it aggregates or gates on;
    with no single headline, any) as ``verifier_failed``; a failure of the environment, the agent's setup or its model
    provider; a run check's failing verdict (a grade that can't be a reward, as user_sim_judge's gate), as
    ``infra_task_step``, since the run doesn't count; any other failure that stopped the run, but the agent's own.
    Otherwise the result stands, the agent's failure its cause, and every other failure and failed grade is a flag. A
    run check never makes a run graded."""
    if cancelled:
        return Decision(RunResult.CANCELLED, Cause.CANCELLED)
    task = TaskGrades.of_steps(steps, headlines)
    decided = task_headline(task)
    read = _read_by_result(decided.grade, task, {step.id: step for step in steps}, steps)
    grades = {name: grade for name, grade in (context.metadata.get(GRADES_KEY) or {}).items()
              if isinstance(grade, dict)}
    graded = [name for name, grade in grades.items() if grade.get("verifier_status") == VerifierStatus.GRADED]
    failed_grades = [name for name, grade in grades.items() if grade.get("verifier_status") == VerifierStatus.FAILED]
    unrecovered = _unrecovered(context)
    verdicts = [entry for entry in unrecovered if _verdict(entry)]
    failures = [_Failure(_step_of(entry), _failure_cause(entry, context), _fatal(entry))
                for entry in unrecovered if not _verdict(entry)]
    if error is not None and not any(_fatal(entry) for entry in unrecovered):
        failures.append(_Failure(None, Cause.UNCLASSIFIED, True))

    def decided_as(result: RunResult, cause: Cause, by: Optional[_Failure] = None, step: Optional[str] = None,
                   covered: Sequence[str] = ()) -> Decision:
        return _decision(result, cause, failures, failed_grades, by, step, covered)

    stopped = {failure.step for failure in failures}
    if failed := [name for name in read if name in stopped or name in failed_grades]:
        return decided_as(RunResult.UNGRADED, Cause.VERIFIER_FAILED, step=failed[0], covered=failed)
    if blocking := next((failure for failure in failures if failure.cause in _UNGRADING_CAUSES), None):
        return decided_as(RunResult.UNGRADED, blocking.cause, blocking)
    if void := next((entry for entry in verdicts if task.grades.get(_step_of(entry)) is False), None):
        return decided_as(RunResult.UNGRADED, Cause.INFRA_TASK_STEP, step=_step_of(void))
    if fatal := next((failure for failure in failures if failure.fatal and failure.cause not in AGENT_CAUSES), None):
        return decided_as(RunResult.UNGRADED, fatal.cause, fatal)
    agent = next((failure for failure in failures if failure.cause in AGENT_CAUSES), None)
    agent_cause, agent_step = (agent.cause, agent.step) if agent else _always_on_agent_end(context)
    scores = recorded_scores(steps, context)
    if decided.grade is not None:
        passed = _headline_pass(grades.get(decided.grade), scores.get(decided.grade))
        if passed is not None:
            return decided_as(RunResult.PASSED if passed else RunResult.BELOW_THRESHOLD, agent_cause, agent, agent_step)
    elif any(task.grades.get(name, True) for name in (*scores, *graded)):
        return decided_as(RunResult.GRADED, agent_cause, agent, agent_step)
    by = next((failure for failure in failures if failure.fatal), None) or next(iter(failures), None)
    if by is not None:
        return decided_as(RunResult.UNGRADED, by.cause, by)
    cause, step = _no_failure_cause(verdicts, context, task)
    return decided_as(RunResult.UNGRADED, cause, step=step)


RESULT_RULES: dict[int, ResultRules] = {0: rules_v0, 1: rules_v1}
RESULT_RULES_VERSION = 1


def _verdict(entry: Any) -> bool:
    """A grader that raised on purpose after recording a verdict that isn't passing (``VerifierNotPassingError``): its
    grade stands, so its raise is no failure."""
    return isinstance(entry, dict) and entry.get("cause") == FailureCause.VERDICT


def _fatal(entry: Any) -> bool:
    return isinstance(entry, dict) and bool(entry.get("is_fatal"))


def _unrecovered(context: TaskStepContext) -> list[Any]:
    """The run's failed steps that no retry recovered, a malformed entry included, as ``run_outcome`` counts them."""
    return [entry for entry in context.metadata.get("failed_steps") or []
            if not (isinstance(entry, dict) and entry.get("retried"))]


def _failure_cause(entry: Any, context: TaskStepContext) -> Cause:
    """A failed step's cause, from its role and why it failed (#692's ``step_role`` and ``cause``). A rejected or spent
    model key is the agent's setup or provider only on an agent's own step; a judge's is its grader's failure."""
    if not isinstance(entry, dict):
        return Cause.UNCLASSIFIED
    why, role = entry.get("cause"), _role(entry)
    if role in (StepRole.AGENT, StepRole.AGENT_SETUP) and why == FailureCause.KEY_BUDGET:
        return Cause.INFRA_MODEL_PROVIDER
    if role in (StepRole.AGENT, StepRole.AGENT_SETUP) and why == FailureCause.KEY_AUTH:
        return Cause.INFRA_AGENT_SETUP
    if role == StepRole.ENVIRONMENT:
        return Cause.INFRA_ENVIRONMENT
    if role == StepRole.AGENT_SETUP:
        return Cause.INFRA_AGENT_SETUP
    if role == StepRole.AGENT:
        turn = _turn_error_type(context, entry.get("step_id"))
        if turn in _TURN_CAUSES:
            return _TURN_CAUSES[turn]
        if entry.get("error_type") == "AgentTurnInfraError":
            return Cause.INFRA_MODEL_PROVIDER
        return Cause.AGENT_TIMEOUT if entry.get("error_type") == "TimeoutError" else Cause.AGENT_ERROR
    if role == StepRole.GRADER:
        return Cause.VERIFIER_FAILED
    return Cause.INFRA_TASK_STEP if why == FailureCause.TRANSIENT else Cause.TASK_ERROR


def _role(entry: dict) -> Any:
    """The failed step's role; an entry recorded before deploy steps declared theirs reads it from its type."""
    role = entry.get("step_role")
    return _ROLES_BY_TYPE.get(entry.get("step_type"), role) if role in (None, StepRole.OTHER) else role


def _turn_error_type(context: TaskStepContext, step_id: Optional[str]) -> Optional[str]:
    """The error type the agent reported for the last turn ``step_id`` recorded."""
    responses = [r for r in context.prompt_responses if getattr(r, "step_id", None) == step_id]
    return responses[-1].error_type if responses else None


def _always_on_agent_end(context: TaskStepContext) -> tuple[Cause, Optional[str]]:
    """An always_on run the agent's own failure ended, which its step records without failing: its cause and step;
    else ``none``."""
    for step, record in (context.metadata.get(ALWAYS_ON_KEY) or {}).items():
        if isinstance(record, dict) and record.get("end_reason") in AGENT_FAILURE_ENDS:
            return _ALWAYS_ON_ENDS[record["end_reason"]], step
    return Cause.NONE, None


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


def _no_failure_cause(verdicts: list[Any], context: TaskStepContext, task: TaskGrades) -> tuple[Cause, Optional[str]]:
    """Why a run no step failed gave no grade: a grader's verdict that stopped it before its headline graded, as the
    task let it (``task_error``); a turn its user sim or infrastructure failed, which the graders skip; else ``none``
    for a task no step grades for a reward, ``unclassified`` for one whose grader recorded nothing."""
    if stop := next((entry for entry in verdicts if _fatal(entry)), None):
        return Cause.TASK_ERROR, _step_of(stop)
    for response in reversed(context.prompt_responses):
        if (cause := _TURN_CAUSES.get(getattr(response, "error_type", None))) is not None:
            return cause, getattr(response, "step_id", None)
    return (Cause.UNCLASSIFIED if any(task.grades.values()) else Cause.NONE), None


def _decision(result: RunResult, cause: Cause, failures: list[_Failure], failed_grades: list[str],
              by: Optional[_Failure], step: Optional[str], covered: Sequence[str]) -> Decision:
    """``result`` for ``cause``, given by the failure ``by`` or at ``step``, flagged for every other failure, then for
    each failed grade no failure records, but those at its step or of the grades it ``covered``."""
    step = by.step if by is not None else step
    explained = {*covered, step} - {None}
    flags = [_flag(failure.step, failure.cause) for failure in failures
             if failure is not by and failure.step not in explained]
    recorded = {failure.step for failure in failures}
    flags += [_flag(name, Cause.VERIFIER_FAILED) for name in failed_grades if name not in explained | recorded]
    return Decision(result, cause, tuple(flags), step)


def _step_of(entry: Any) -> Optional[str]:
    return entry.get("step_id") if isinstance(entry, dict) else None


def _flag(step: Optional[str], why: Cause) -> dict[str, Optional[str]]:
    return {"step_id": step, "cause": str(why)}


def decide(steps: Sequence[TaskStep], context: TaskStepContext, error: Optional[BaseException] = None,
           cancelled: bool = False, *, headlines: Optional[Sequence[str]]) -> Decision:
    """The run's result and cause under ``RESULT_RULES_VERSION``. ``headlines`` are its task's ``headline_verifiers``,
    required since the result reads the grade they name."""
    return RESULT_RULES[RESULT_RULES_VERSION](steps, context, error, cancelled, headlines)


def grade_version(steps: Sequence[TaskStep], context: TaskStepContext, *, headlines: Optional[Sequence[str]],
                  error: Optional[BaseException] = None, cancelled: bool = False,
                  now: Optional[datetime] = None) -> dict[str, Any]:
    """The run's grading as one entry of ``result``: the result, its cause, the step that gave it and the failures it
    stands despite under ``RESULT_RULES_VERSION``, the scores they were decided on, each named grade's
    ``GRADE_FIELDS``, and when; the run's scrubbed values redacted, as from every record."""
    decision = decide(steps, context, error, cancelled, headlines=headlines)
    grades = context.metadata.get(GRADES_KEY) or {}
    return context.scrub({
        "result_rules_version": RESULT_RULES_VERSION,
        "result": str(decision.result),
        "cause": None if decision.cause is None else str(decision.cause),
        "cause_step": decision.cause_step,
        "flags": [dict(flag) for flag in decision.flags],
        "scores": recorded_scores(steps, context),
        "grades": {name: {field: grade.get(field) for field in GRADE_FIELDS}
                   for name, grade in grades.items() if isinstance(grade, dict)},
        "at": (now or datetime.now(timezone.utc)).isoformat(),
    })


def record_run_result(instance_id: str, steps: Sequence[TaskStep], context: TaskStepContext, *,
                      headlines: Optional[Sequence[str]], error: Optional[BaseException] = None,
                      cancelled: bool = False, attempt_epoch: Optional[int] = None) -> Optional[dict[str, Any]]:
    """Decide how the run ended, ``error`` being what it raised, and keep that as its instance's ``result``, unless an
    attempt later than ``attempt_epoch`` owns the instance. A run that ends again, as a resumed one does, replaces the
    result it recorded before. Returns the entry it recorded, or None, logged, when it recorded none."""
    entry = grade_version(steps, context, headlines=headlines, error=error, cancelled=cancelled)
    if _store.record_result(instance_id, [entry], attempt_epoch):
        return entry
    logger.warning("The %s result of %s wasn't recorded: the instance wasn't found, or an attempt later than %s owns it",
                   entry["result"], instance_id, attempt_epoch)
    return None


async def record_run_end(instance_id: str, steps: Sequence[TaskStep], context: TaskStepContext, attempt_epoch: int,
                         error: Optional[BaseException] = None, *, headlines: Optional[Sequence[str]]) -> None:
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
                         usage: Optional[list[dict]] = None) -> None:
    """Mark the run cancelled with ``reason``, its ``usage`` joining the ledger, and its ``cancelled`` result, in one
    write, so the two never disagree and a store that is down costs one write's retries, unless an attempt later than
    ``attempt_epoch`` owns the instance. A completed run's status stays, its result is set: a run cancelled as it ended
    is taken as cancelled. Synchronous: a bundle calls it once its event loop has closed."""
    entry = grade_version(steps, context, headlines=None, cancelled=True)
    _store.record_task_cancelled(instance_id, reason, completed_at_utc, attempt_epoch, usage, [entry])
