"""The one place an eval instance's slot data meets the statistics: each slot, by its last attempt, as a `RunValue`.

A slot's state and result are its last attempt's, so a retried infrastructure failure counts once. Its grades are the
stored result's named grades, each with its own status, so a grade a judge skipped is never a graded 0. A slot never
submitted is pending while the instance runs, and not run once it has ended, its cause the instance's status."""

from __future__ import annotations

from typing import Any, Mapping, Optional

from agent_env.config.model import ModelRole
from agent_env.eval.instance import EvalInstance, EvalInstanceStatus, Slot, SlotState
from agent_env.eval.stats import UNCLASSIFIED, GradeStatus, GradeValue, RunState, RunValue

# The result rules whose `passed` and `below_threshold` are the run's own pass of its headline.
HEADLINE_PASS_RULES = 1
# The causes of a run whose agent failed it: a grade skipped for it counts as 0 (Results D2).
AGENT_CAUSES = frozenset({"agent_timeout", "agent_error", "agent_stopped"})
# A slot never submitted, of an instance its budget stopped.
BUDGET = "budget"

_ENDED = frozenset(str(status) for status in (EvalInstanceStatus.FINISHED, EvalInstanceStatus.STOPPED_BUDGET,
                                              EvalInstanceStatus.INTERRUPTED, EvalInstanceStatus.CANCELLED))
_ROLE_KEYS = {role.value: role.record_key for role in ModelRole}


def run_value(slot: Slot, instance: EvalInstance, *, agent: Optional[str] = None,
              ledger: Optional[list[Mapping[str, Any]]] = None) -> RunValue:
    """`slot` as the statistics read it, by its last attempt. `agent` is the agent its task ran as the solver, and
    `ledger` its last attempt's usage, whose models give the model each role ran on."""
    state, last = str(slot.state), slot.attempts[-1] if slot.attempts else None
    base = dict(task_id=slot.task_id, task_version=slot.task_version, replica=slot.replica,
                run_id=last.run_id if last else None, agent=agent, models=models_of(ledger or []))
    if state in (SlotState.PLANNED, SlotState.RUNNING):
        status = str(instance.status)
        if state == SlotState.PLANNED and status in _ENDED:
            cause = BUDGET if status == EvalInstanceStatus.STOPPED_BUDGET else status
            return RunValue(state=RunState.NOT_RUN, cause=cause, **base)
        return RunValue(state=RunState.PENDING, **base)
    result = slot.result or {}
    cause = result.get("cause") or None
    if state == SlotState.CANCELLED:
        return RunValue(state=RunState.NOT_RUN, cause=cause or str(SlotState.CANCELLED), **base)
    if state != SlotState.GRADED:
        reason = cause or (str(SlotState.INTERRUPTED) if state == SlotState.INTERRUPTED else UNCLASSIFIED)
        return RunValue(state=RunState.UNGRADED, cause=reason, **base)
    grades = {name: _grade(value) for name, value in (result.get("grades") or {}).items() if isinstance(value, dict)}
    return RunValue(state=RunState.GRADED, grades=grades, passed=_run_pass(result), agent_failed=cause in AGENT_CAUSES,
                    **base)


def models_of(ledger: list[Mapping[str, Any]]) -> dict[str, str]:
    """The model each role ran on in a run's usage, by the role names the breakdowns read; a role that ran on several
    names them all, in order."""
    by_role: dict[str, set[str]] = {}
    for entry in ledger:
        role = _ROLE_KEYS.get(entry.get("role"), entry.get("role"))
        models = [part.get("model") for part in entry.get("models") or []] or [entry.get("model")]
        by_role.setdefault(role, set()).update(model for model in models if model)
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
    headline, or under rules whose pass followed every grade."""
    if result.get("result_rules_version") != HEADLINE_PASS_RULES:
        return None
    return {"passed": True, "below_threshold": False}.get(result.get("result"))
