"""One line for how a run ended, as ``agent-env run``, ``task run``, ``eval run`` and the explorer show it: its result
led by the task's headline grade, the criteria a headline below its threshold missed, why a run is ungraded, and what
it was flagged for."""

from __future__ import annotations

import dataclasses
from types import SimpleNamespace
from typing import Any, Mapping, Optional, Sequence

from agent_env.eval.headline import TaskGrades, TaskHeadline, task_headline
from agent_env.task.result import Cause, RunResult, unscored

_VERDICTS = {RunResult.PASSED: "passed", RunResult.BELOW_THRESHOLD: "below threshold",
             RunResult.GRADED: "graded, no single headline"}
# What an ungraded run's cause asks of whoever reads it.
_NOTES = {Cause.INFRA_ENVIRONMENT: "the environment didn't deploy",
          Cause.INFRA_AGENT_SETUP: "the agent didn't set up",
          Cause.INFRA_MODEL_PROVIDER: "the model provider failed; rerun it",
          Cause.INFRA_TASK_STEP: "transient, or the run doesn't count; rerun it",
          Cause.TASK_ERROR: "the task's own step failed; fix the task",
          Cause.VERIFIER_FAILED: "the grader failed, so the agent wasn't scored",
          Cause.UNCLASSIFIED: "no step recorded why"}
_MISSED_SHOWN = 3
_ERROR_CHARS = 300
_TRACEBACK = "Traceback (most recent call last):"
_COLORS = {RunResult.PASSED: "green", RunResult.BELOW_THRESHOLD: "yellow", RunResult.GRADED: "yellow",
           RunResult.UNGRADED: "red", RunResult.CANCELLED: "yellow"}


def describe(result: str, cause: Optional[str], cause_step: Optional[str], flags: Sequence[Mapping[str, Any]],
             scores: Mapping[str, float], grades: Mapping[str, Any], headline: TaskHeadline,
             failed_steps: Sequence[Any], error: Optional[BaseException] = None) -> str:
    """The run's line. ``cause_step`` is the step whose failure gave ``cause``, ``scores`` its recorded scores by step
    id, ``grades`` its named grades with their criteria rows, ``headline`` its task's (``headline_of``),
    ``failed_steps`` its ``failed_steps`` entries and ``error`` what it raised."""
    if result == RunResult.CANCELLED:
        return "cancelled"
    if result == RunResult.UNGRADED:
        note = f" ({_NOTES[cause]})" if cause in _NOTES else ""
        text = ("unscored: no step grades this task" if cause == Cause.NONE
                else f"ungraded: {cause}{note}{_where(cause_step, failed_steps, grades, error)}")
    else:
        verdict = _VERDICTS.get(result, result)
        needs = _needs(grades.get(headline.grade or "")) if result == RunResult.BELOW_THRESHOLD else None
        text = f"{verdict} ({_scores(scores, headline.grade, needs)})" if scores else verdict
        if result == RunResult.BELOW_THRESHOLD and (missed := _missed(grades.get(headline.grade or ""))):
            text += f"; failed: {missed}"
        if result == RunResult.GRADED and headline.fix:
            text += f"; {headline.fix}"
        if cause not in (None, Cause.NONE):
            text += f"; {cause}{_where(cause_step, failed_steps, grades, None)}"
    if flags:
        text += "; flagged: " + ", ".join(f"{flag.get('step_id') or 'the run'} ({flag.get('cause')})" for flag in flags)
    return text


def headline_of(task: Any) -> TaskHeadline:
    """``task``'s headline as its line reads it: a task that names several headlines means them as a multi-reward, so
    its line asks for no fix."""
    headline = task_headline(TaskGrades.of(task))
    if len(task.headline_verifiers or ()) > 1:
        return dataclasses.replace(headline, fix=None)
    return headline


def _scores(scores: Mapping[str, float], headline: Optional[str], needs: Optional[float]) -> str:
    """Each score as ``step: value``, the headline first, named so when there are several, and with the score it
    ``needs`` when it fell below that."""
    several = len(scores) > 1

    def one(name: str) -> str:
        notes = [*(["headline"] if several and name == headline else []),
                 *([f"needs {needs:g}"] if needs is not None and name == headline else [])]
        if not notes:
            return f"{name}: {scores[name]:g}"
        return f"{name}: {scores[name]:g} ({', '.join(notes)})" if several else f"{name}: {scores[name]:g}, {notes[0]}"
    return ", ".join(one(name) for name in sorted(scores, key=lambda name: name != headline))


def _needs(grade: Any) -> Optional[float]:
    """The score a grade needed to pass, when it recorded one."""
    needed = grade.get("min_passing_score") if isinstance(grade, Mapping) else None
    return float(needed) if isinstance(needed, (int, float)) else None


def _missed(grade: Any) -> str:
    """The criteria a grade's rows failed, a few named and the rest counted."""
    rows = grade.get("verifier_criteria") if isinstance(grade, Mapping) else None
    missed = [str(row.get("criterion") or row.get("id")) for row in rows or [] if isinstance(row, Mapping)
              and row.get("passed") is False and not row.get("skipped")]
    if len(missed) > _MISSED_SHOWN:
        return f"{', '.join(missed[:_MISSED_SHOWN])} (+{len(missed) - _MISSED_SHOWN} more)"
    return ", ".join(missed)


def _where(step: Optional[str], failed_steps: Sequence[Any], grades: Mapping[str, Any],
           error: Optional[BaseException]) -> str:
    """Where the cause came from: its step with that step's error (its failure's, else its failed grade's reason), or
    with no step what the run raised."""
    if step is None:
        return f": {type(error).__name__}: {_one_line(error)}" if error is not None else ""
    failure = next((entry for entry in reversed(failed_steps) if isinstance(entry, Mapping)
                    and entry.get("step_id") == step and not entry.get("retried")), None)
    if failure is not None:
        return f" at step {step!r}: {failure.get('error_type')}: {_one_line(failure.get('error'))}"
    grade = grades.get(step)
    reason = grade.get("verifier_error_reasoning") if isinstance(grade, Mapping) else None
    return f" at step {step!r}: {_one_line(reason)}" if reason else f" at step {step!r}"


def full_error(step: Optional[str], failed_steps: Sequence[Any]) -> Optional[str]:
    """The whole error of the failure at ``step`` when the run's line cut it to one line, else None."""
    failure = next((entry for entry in reversed(failed_steps) if isinstance(entry, Mapping)
                    and entry.get("step_id") == step and not entry.get("retried")), None) if step else None
    error = str(failure.get("error")) if failure is not None else ""
    return error.rstrip() if error and _one_line(error) != error.strip() else None


def _one_line(error: Any) -> str:
    """An error as one line: its first line and, when it has more, its last, which is where a traceback names what
    was raised; at most ``_ERROR_CHARS``."""
    lines = [line.strip() for line in str(error).splitlines() if line.strip() and line.strip() != _TRACEBACK]
    first = lines[0].removesuffix(_TRACEBACK).rstrip() if lines else ""
    text = f"{first} … {lines[-1]}" if len(lines) > 1 else first
    return text if len(text) <= _ERROR_CHARS else text[:_ERROR_CHARS - 1] + "…"


def stored(task: Any, instance: Any) -> Optional[tuple[str, str]]:
    """The line and its colour for ``instance``'s last stored result, a run of ``task``; None when it kept none."""
    entries = getattr(instance, "result", None) or []
    if not entries or not isinstance(entries[-1], Mapping):
        return None
    entry = entries[-1]
    metadata = (getattr(instance, "context", None) or {}).get("metadata") or {}
    result, cause = str(entry.get("result")), entry.get("cause")
    text = describe(result, cause, entry.get("cause_step"), entry.get("flags") or [], entry.get("scores") or {},
                    metadata.get("grades") or {}, headline_of(task), metadata.get("failed_steps") or [])
    return text, "yellow" if unscored(result, cause) else _COLORS.get(result, "red")


def shown(task: Any, result: Any, context: Any) -> Optional[dict[str, Any]]:
    """A run's last stored result, from its instance's ``result`` and ``context``, as the explorer shows it: its line
    and colour, and its headline's score when the headline decided it; None when it kept none."""
    line = stored(task, SimpleNamespace(result=result, context=context))
    if line is None:
        return None
    entry, headline = result[-1], headline_of(task).grade
    decided = entry.get("result") in (RunResult.PASSED, RunResult.BELOW_THRESHOLD)
    return {"text": line[0], "color": line[1], "result": entry.get("result"),
            "score": (entry.get("scores") or {}).get(headline) if decided and headline else None}


def stood(instance: Any, completed: bool) -> bool:
    """Whether a run's result stands, as agent-env run's exit code reads it: passed, below its threshold, graded or
    unscored, not ungraded or cancelled; a run that kept no result by whether it completed."""
    entries = getattr(instance, "result", None) or []
    if not entries or not isinstance(entries[-1], Mapping):
        return completed
    entry = entries[-1]
    return (entry.get("result") not in (RunResult.UNGRADED, RunResult.CANCELLED)
            or unscored(entry.get("result"), entry.get("cause")))
