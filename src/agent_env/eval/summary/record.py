"""An eval instance's summary: its slots rolled up with R5's stats block, the result rules its runs were decided
under, who ran, its wall time and its spend, built from what the stores hold and nothing else, so it can always be
rebuilt from the slots.

The record its driver stores on the instance (`EvalSummary.stored`) is a compact view of it: the headline row, the
variance split and the counts, never a row per grade or a list per task, whose number grows with the eval's grade
names and tasks. An instance document stays bounded (DynamoDB caps an item at 400 KB), and a reader that shows
those rows rebuilds the full summary from the slots.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any, Mapping, Optional, Sequence

from agent_env.eval.headline import TaskGrades
from agent_env.eval.instance import EvalInstance, Slot, utc_timestamp
from agent_env.eval.stats import RunValue, TaskKey
from agent_env.eval.stats_block.block import ROLES, StatsBlock, StatsOptions, stats_block
from agent_env.eval.summary.adapter import run_value
from agent_env.task.usage.summary import UsageSummary, summarize as summarize_usage

SUMMARY_VERSION = 1
# Which shape a summary's JSON has: the whole summary with its stats block, or the compact view an instance stores.
FULL, STORED = "full", "stored"
_TIME_PLACES = 3
_ROLE_NAMES = {row_name: name for name, row_name in ROLES.items()}


@dataclass(frozen=True)
class EvalSummary:
    """An eval instance's rollup when `computed_at` was, for the instance's `status` then: how many slots stood in
    each state, how many ended attempts each result rules version decided, who ran (`agents`, and `models` by role,
    over every started slot's last attempt, with or without a headline), R5's stats block over the slots' last attempts, the
    time from the instance's creation to its last result, and the usage of every attempt, retried ones included."""

    computed_at: str
    status: str
    slots: Mapping[str, int]
    result_rules: Mapping[str, int]
    agents: tuple[str, ...]
    models: Mapping[str, tuple[str, ...]]
    stats: StatsBlock
    wall_time_s: Optional[float]
    usage: Optional[UsageSummary]

    def _common(self, form: str) -> dict[str, Any]:
        return {"summary_version": SUMMARY_VERSION, "form": form, "computed_at": self.computed_at,
                "status": self.status, "slots": dict(self.slots), "result_rules": dict(self.result_rules),
                "ran": {"agents": list(self.agents), "models": {role: list(names) for role, names in self.models.items()}},
                "wall_time_s": self.wall_time_s, "usage": self.usage.to_dict(attempts=False) if self.usage else None}

    def to_dict(self) -> dict[str, Any]:
        """The whole summary with its stats block: what `eval run` prints and `eval show` rebuilds."""
        return {**self._common(FULL), "stats": self.stats.to_dict()}

    def stored(self) -> dict[str, Any]:
        """The compact view an instance stores: the stats block's version, settings, headline row, variance split, run
        counts and coverage counts. A view built with a show-time override is refused: it is never the record."""
        if self.stats.options.view:
            raise ValueError("a summary built with a show-time override is a view, never an instance's record")
        stats = self.stats.to_dict()
        coverage = stats["coverage"]
        return {**self._common(STORED), "stats_version": stats["stats_version"], "partial": stats["partial"],
                "settings": stats["settings"], "headline": stats["headline"],
                "variance_split": stats["variance_split"], "runs": stats["runs"],
                "coverage": {name: coverage[name] for name in ("total_tasks", "graded_tasks", "headline_tasks")}}


def summarize(instance: EvalInstance, slots: Sequence[Slot], tasks: Sequence[TaskGrades], *,
              agents: Optional[Mapping[TaskKey, Optional[str]]] = None,
              ledgers: Optional[Mapping[str, list[Mapping[str, Any]]]] = None,
              options: Optional[StatsOptions] = None, status: Optional[str] = None,
              now: Optional[datetime] = None) -> EvalSummary:
    """`instance`'s summary from its `slots`, its `tasks` at the versions they were planned at, the solver agent of
    each task (`agents`) and the usage ledger of each attempt's task instance, by instance id (`ledgers`). `status`,
    by default the instance's, is the one the summary is for: a driver summarizing as it releases the instance passes
    the status it releases it with. `options` are by default the instance's own scoring settings, so a rebuild scores
    as its driver did. It reads nothing else, so the same inputs give the same summary."""
    agents, ledgers, status = agents or {}, ledgers or {}, str(status or instance.status)
    if options is None:
        options = StatsOptions(grade=instance.settings.grade, min_passing_score=instance.settings.min_passing_score)
    grades = {task.key: tuple(task.grades) for task in tasks}
    ordered = sorted(slots, key=lambda slot: (slot.task_id, slot.task_version, slot.replica))
    runs = [run_value(slot, status, agent=agents.get((slot.task_id, slot.task_version)),
                      ledger=ledgers.get(slot.attempts[-1].instance_id, []) if slot.attempts else None,
                      grades=grades.get((slot.task_id, slot.task_version), ()))
            for slot in ordered]
    usage = [entry for slot in ordered for attempt in slot.attempts for entry in ledgers.get(attempt.instance_id, [])]
    ended = [attempt.result for slot in ordered for attempt in slot.attempts if attempt.result]
    versions = Counter(str(result["result_rules_version"]) for result in ended
                       if result.get("result_rules_version") is not None)
    return EvalSummary(
        computed_at=(now or datetime.now(timezone.utc)).isoformat(timespec="microseconds"),
        status=status,
        slots=dict(sorted(Counter(str(slot.state) for slot in ordered).items())),
        result_rules=dict(sorted(versions.items())),
        agents=tuple(sorted({run.agent for slot, run in zip(ordered, runs) if run.agent and slot.attempts})),
        models=_models(runs),
        stats=stats_block(runs, tasks, options),
        wall_time_s=_wall_time(instance.created_at, ended),
        usage=summarize_usage(usage),
    )


def _models(runs: Sequence[RunValue]) -> dict[str, tuple[str, ...]]:
    """Every model each role ran on across the runs, by the role names the stats block's breakdowns use."""
    by_role: dict[str, set[str]] = {}
    for run in runs:
        for role, names in run.models.items():
            by_role.setdefault(_ROLE_NAMES.get(role, role), set()).update(name for name in names.split(", ") if name)
    return {role: tuple(sorted(names)) for role, names in sorted(by_role.items())}


def _wall_time(created_at: str, results: Sequence[Mapping[str, Any]]) -> Optional[float]:
    """Seconds from the instance's creation to its last recorded result; None before any."""
    times = [utc_timestamp(result["at"]) for result in results if isinstance(result.get("at"), str)]
    if not times:
        return None
    elapsed = datetime.fromisoformat(max(times)) - datetime.fromisoformat(utc_timestamp(created_at))
    return round(elapsed.total_seconds(), _TIME_PLACES)
