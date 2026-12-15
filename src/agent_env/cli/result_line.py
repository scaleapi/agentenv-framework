"""One line for how a run ended, as ``agent-env run``, ``task run`` and ``eval run`` print it: its result led by the
task's headline grade, the criteria a headline below its threshold missed, why a run is ungraded, and what it was
flagged for."""

from __future__ import annotations

from typing import Any, Mapping, Optional, Sequence

from agent_env.eval.headline import TaskGrades, TaskHeadline, task_headline
from agent_env.task.outcome import FailureCause
from agent_env.task.result import Cause, RunResult

_VERDICTS = {RunResult.PASSED: "passed", RunResult.BELOW_THRESHOLD: "below threshold",
             RunResult.GRADED: "graded, no single headline"}
_MISSED_SHOWN = 3
_COLORS = {RunResult.PASSED: "green", RunResult.BELOW_THRESHOLD: "yellow", RunResult.GRADED: "yellow",
           RunResult.UNGRADED: "red", RunResult.CANCELLED: "yellow"}


def describe(result: str, cause: Optional[str], flags: Sequence[Mapping[str, Any]], scores: Mapping[str, float],
             grades: Mapping[str, Any], headline: TaskHeadline, failed_steps: Sequence[Any],
             error: Optional[BaseException] = None) -> str:
    """The run's line. ``scores`` are its recorded scores by step id, ``grades`` its named grades with their criteria
    rows, ``headline`` its task's (``task_headline``), ``failed_steps`` its ``failed_steps`` entries and ``error`` what
    it raised."""
    if result == RunResult.CANCELLED:
        return "cancelled"
    flagged = {flag.get("step") for flag in flags}
    if result == RunResult.UNGRADED:
        text = ("unscored: no step grades this task" if cause == Cause.NONE
                else f"ungraded: {cause}{_where(failed_steps, flagged, error)}")
    else:
        verdict = _VERDICTS.get(result, result)
        text = f"{verdict} ({_scores(scores, headline.grade)})" if scores else verdict
        if result == RunResult.BELOW_THRESHOLD and (missed := _missed(grades.get(headline.grade or ""))):
            text += f"; failed: {missed}"
        if result == RunResult.GRADED and headline.fix:
            text += f"; {headline.fix}"
        if cause not in (None, Cause.NONE):
            text += f"; {cause}{_where(failed_steps, flagged, None)}"
    if flags:
        text += "; flagged: " + ", ".join(f"{flag.get('step') or 'the run'} ({flag.get('cause')})" for flag in flags)
    return text


def _scores(scores: Mapping[str, float], headline: Optional[str]) -> str:
    """Each score as ``step: value``, the headline first and named so when there are several."""
    names = sorted(scores, key=lambda name: name != headline)
    mark = len(scores) > 1
    return ", ".join(f"{name}: {scores[name]:g}{' headline' if mark and name == headline else ''}" for name in names)


def _missed(grade: Any) -> str:
    """The criteria a grade's rows failed, a few named and the rest counted."""
    rows = grade.get("verifier_criteria") if isinstance(grade, Mapping) else None
    missed = [str(row.get("criterion") or row.get("id")) for row in rows or [] if isinstance(row, Mapping)
              and row.get("passed") is False and not row.get("skipped")]
    if len(missed) > _MISSED_SHOWN:
        return f"{', '.join(missed[:_MISSED_SHOWN])} (+{len(missed) - _MISSED_SHOWN} more)"
    return ", ".join(missed)


def _where(failed_steps: Sequence[Any], flagged: set, error: Optional[BaseException]) -> str:
    """Where the failure that gave the cause happened: its step and error, else what the run raised. A grader's own
    failing verdict is no failure, as the result rules read it."""
    for entry in failed_steps:
        if (isinstance(entry, Mapping) and not entry.get("retried") and entry.get("step_id") not in flagged
                and entry.get("cause") != FailureCause.VERDICT):
            return f" at step {entry.get('step_id')!r}: {entry.get('error_type')}: {entry.get('error')}"
    return f": {type(error).__name__}: {error}" if error is not None else ""



def stored(task: Any, instance: Any) -> Optional[tuple[str, str]]:
    """The line and its colour for ``instance``'s last stored result, a run of ``task``; None when it kept none."""
    entries = getattr(instance, "result", None) or []
    if not entries or not isinstance(entries[-1], Mapping):
        return None
    entry = entries[-1]
    metadata = (getattr(instance, "context", None) or {}).get("metadata") or {}
    result, cause = str(entry.get("result")), entry.get("cause")
    text = describe(result, cause, entry.get("flags") or [], entry.get("scores") or {}, metadata.get("grades") or {},
                    task_headline(TaskGrades.of(task)), metadata.get("failed_steps") or [])
    return text, "yellow" if _unscored(result, cause) else _COLORS.get(result, "red")


def stood(instance: Any, completed: bool) -> bool:
    """Whether a run's result stands, as agent-env run's exit code reads it: passed, below its threshold, graded or
    unscored, not ungraded or cancelled; a run that kept no result by whether it completed."""
    entries = getattr(instance, "result", None) or []
    if not entries or not isinstance(entries[-1], Mapping):
        return completed
    entry = entries[-1]
    return (entry.get("result") not in (RunResult.UNGRADED, RunResult.CANCELLED)
            or _unscored(entry.get("result"), entry.get("cause")))


def _unscored(result: Any, cause: Any) -> bool:
    """A run of a task no step grades: ungraded for no failure."""
    return result == RunResult.UNGRADED and cause == Cause.NONE
