"""The one place an eval instance's slot data meets the statistics: each slot, by its last attempt, as a `RunValue`.

A slot's state and result are its last attempt's, so a retried infrastructure failure counts once. Its grades are the
stored result's named grades, each with its own status, so a grade a judge skipped is never a graded 0, except after
the agent failed the run: then the run counts, each grade it skipped or never recorded as 0 (Results D2). A slot never
submitted is pending while the instance runs and not run once it has ended; one still running when it ended was
interrupted."""

from __future__ import annotations

from collections.abc import Collection
from typing import Any, Mapping, Optional

from agent_env.config.model import ModelRole
from agent_env.eval.instance import ENDED_STATUSES, EvalInstanceStatus, Slot, SlotState
from agent_env.eval.stats import UNCLASSIFIED, GradeStatus, GradeValue, RunState, RunValue
from agent_env.task.result import AGENT_CAUSES, RunResult
from agent_env.task.usage.summary import model_parts

# The first result rules whose `passed` and `below_threshold` are the run's own pass of its headline.
HEADLINE_PASS_RULES = 1
# Why a slot never submitted didn't run, by how its instance ended.
NOT_RUN_BECAUSE = {EvalInstanceStatus.STOPPED_BUDGET: "budget", EvalInstanceStatus.CANCELLED: "cancelled",
                   EvalInstanceStatus.INTERRUPTED: "interrupted", EvalInstanceStatus.FINISHED: "not_submitted"}

_ENDED = frozenset(str(status) for status in ENDED_STATUSES)
_AGENT = frozenset(str(cause) for cause in AGENT_CAUSES)
_ROLE_KEYS = {role.value: role.record_key for role in ModelRole}


def run_value(slot: Slot, status: str, *, agent: Optional[str] = None,
              ledger: Optional[list[Mapping[str, Any]]] = None, grades: Collection[str] = ()) -> RunValue:
    """`slot` as the statistics read it, by its last attempt, its instance's `status` deciding what a slot that hasn't
    ended means. `agent` is the agent its task ran as the solver, `ledger` its last attempt's usage, whose models give
    the model each role ran on, and `grades` the grades its task records, which an agent failure counts as 0."""
    state, last = str(slot.state), slot.attempts[-1] if slot.attempts else None
    base = dict(task_id=slot.task_id, task_version=slot.task_version, replica=slot.replica,
                run_id=last.run_id if last else None, agent=agent, models=models_of(ledger or []))
    status = str(status)
    if state in (SlotState.PLANNED, SlotState.RUNNING):
        if status not in _ENDED:
            return RunValue(state=RunState.PENDING, **base)
        if state == SlotState.RUNNING:
            return RunValue(state=RunState.UNGRADED, cause=str(SlotState.INTERRUPTED), **base)
        return RunValue(state=RunState.NOT_RUN, cause=NOT_RUN_BECAUSE.get(status, status), **base)
    result = slot.result or {}
    cause = result.get("cause") or None
    if state == SlotState.CANCELLED:
        return RunValue(state=RunState.NOT_RUN, cause=cause or str(SlotState.CANCELLED), **base)
    agent_failed = cause in _AGENT
    if state != SlotState.GRADED and not agent_failed:
        reason = cause or (str(SlotState.INTERRUPTED) if state == SlotState.INTERRUPTED else UNCLASSIFIED)
        return RunValue(state=RunState.UNGRADED, cause=reason, **base)
    stored = {name: _grade(value) for name, value in (result.get("grades") or {}).items() if isinstance(value, dict)}
    if agent_failed:
        stored.update({name: GradeValue(GradeStatus.SKIPPED) for name in grades if name not in stored})
    return RunValue(state=RunState.GRADED, grades=stored, passed=_run_pass(result), agent_failed=agent_failed,
                    cause=cause, **base)


def models_of(ledger: list[Mapping[str, Any]]) -> dict[str, str]:
    """The model each role ran on in a run's usage, by the role names the breakdowns read, split by model as the usage
    summary splits it; a role that ran on several names them all, in order."""
    by_role: dict[str, set[str]] = {}
    for entry in ledger:
        role = _ROLE_KEYS.get(entry.get("role"), entry.get("role"))
        by_role.setdefault(role, set()).update(model for model, _ in model_parts(entry) if model)
    return {role: ", ".join(sorted(models)) for role, models in sorted(by_role.items()) if models}


def _grade(value: Mapping[str, Any]) -> GradeValue:
    """A stored named grade; a status this version doesn't know reads as failed, so it gives no value."""
    try:
        status = GradeStatus(value.get("verifier_status"))
    except ValueError:
        status = GradeStatus.FAILED
    score = value.get("score") if status is GradeStatus.GRADED else None
    minimum = value.get("min_passing_score")
    return GradeValue(status, score, bool(value.get("passed")), 1.0 if minimum is None else minimum)


def _run_pass(result: Mapping[str, Any]) -> Optional[bool]:
    """The run's own pass of its headline under the rules that decide it (Results D3); None for a run with no single
    headline, one that wasn't graded, or one decided under rules whose pass followed every grade."""
    version = result.get("result_rules_version")
    if not isinstance(version, int) or version < HEADLINE_PASS_RULES:
        return None
    return {RunResult.PASSED: True, RunResult.BELOW_THRESHOLD: False}.get(result.get("result"))
