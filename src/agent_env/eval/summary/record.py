"""An eval instance's summary: its slots rolled up with R5's stats block, the result rules its runs were decided
under, its wall time and its spend, built from what the stores hold and nothing else, so it can always be rebuilt from
the slots.

The record its driver stores on the instance (`EvalSummary.stored`) leaves out the stats block's lists that grow with
the tasks, `per_task` and coverage's `no_graded_run` and `without_headline`, keeping their counts: an instance document
stays bounded (DynamoDB caps an item at 400 KB), and a reader that shows those lists rebuilds the block from the slots.
"""

from __future__ import annotations

import copy
from collections import Counter
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any, Mapping, Optional, Sequence

from agent_env.eval.headline import TaskGrades
from agent_env.eval.instance import EvalInstance, Slot, utc_timestamp
from agent_env.eval.stats import RunValue, TaskKey
from agent_env.eval.stats_block.block import StatsBlock, StatsOptions, stats_block
from agent_env.eval.summary.adapter import run_value
from agent_env.task.usage.summary import UsageSummary, summarize as summarize_usage

SUMMARY_VERSION = 1
# Where a summary's per-task lists are: in the record, or left to a rebuild from the slots.
LISTS_HERE, LISTS_FROM_SLOTS = "here", "slots"
_TIME_PLACES = 3


@dataclass(frozen=True)
class EvalSummary:
    """An eval instance's rollup when `computed_at` was: how many slots stood in each state, how many ended attempts
    each result rules version decided, who ran (`agents`, and `models` by role, over every slot's last attempt, with
    or without a headline), R5's stats block over the slots' last attempts, the time from the instance's creation to
    its last result, and the usage of every attempt, retried ones included (E13's split)."""

    computed_at: str
    status: str
    slots: Mapping[str, int]
    result_rules: Mapping[str, int]
    agents: tuple[str, ...]
    models: Mapping[str, tuple[str, ...]]
    stats: StatsBlock
    wall_time_s: Optional[float]
    usage: Optional[UsageSummary]

    def to_dict(self) -> dict[str, Any]:
        """The whole summary, its per-task lists included: what `eval run` prints and `eval show` rebuilds."""
        return {"summary_version": SUMMARY_VERSION, "computed_at": self.computed_at, "status": self.status,
                "slots": dict(self.slots), "result_rules": dict(self.result_rules),
                "ran": {"agents": list(self.agents), "models": {role: list(names) for role, names in self.models.items()}},
                "stats": self.stats.to_dict(),
                "lists": LISTS_HERE, "wall_time_s": self.wall_time_s,
                "usage": self.usage.to_dict(attempts=False) if self.usage else None}

    def stored(self) -> dict[str, Any]:
        """The summary as an instance stores it: the per-task lists left out, their counts kept."""
        return without_lists(self.to_dict())


def without_lists(summary: Mapping[str, Any]) -> dict[str, Any]:
    """A summary's JSON with the stats block's lists that grow with the tasks written empty, and marked so."""
    record = copy.deepcopy(dict(summary))
    record["stats"]["per_task"] = []
    record["stats"]["coverage"]["no_graded_run"] = []
    record["stats"]["coverage"]["without_headline"] = []
    record["lists"] = LISTS_FROM_SLOTS
    return record


def summarize(instance: EvalInstance, slots: Sequence[Slot], tasks: Sequence[TaskGrades], *,
              agents: Optional[Mapping[TaskKey, Optional[str]]] = None,
              ledgers: Optional[Mapping[str, list[Mapping[str, Any]]]] = None,
              options: StatsOptions = StatsOptions(), now: Optional[datetime] = None) -> EvalSummary:
    """`instance`'s summary from its `slots`, its `tasks` at the versions they were planned at, the solver agent of
    each task (`agents`) and the usage ledger of each attempt's task instance, by instance id (`ledgers`). It reads
    nothing else, so the same inputs give the same summary."""
    agents, ledgers = agents or {}, ledgers or {}
    ordered = sorted(slots, key=lambda slot: (slot.task_id, slot.task_version, slot.replica))
    runs = [run_value(slot, instance, agent=agents.get((slot.task_id, slot.task_version)),
                      ledger=ledgers.get(slot.attempts[-1].instance_id, []) if slot.attempts else None)
            for slot in ordered]
    usage = [entry for slot in ordered for attempt in slot.attempts for entry in ledgers.get(attempt.instance_id, [])]
    ended = [attempt.result for slot in ordered for attempt in slot.attempts if attempt.result]
    return EvalSummary(
        computed_at=(now or datetime.now(timezone.utc)).isoformat(timespec="microseconds"),
        status=str(instance.status),
        slots=dict(sorted(Counter(str(slot.state) for slot in ordered).items())),
        result_rules=dict(sorted(Counter(str(result.get("result_rules_version")) for result in ended).items())),
        agents=tuple(sorted({run.agent for run in runs if run.agent})),
        models=_models(runs),
        stats=stats_block(runs, tasks, options),
        wall_time_s=_wall_time(instance.created_at, ended),
        usage=summarize_usage(usage),
    )


def _models(runs: Sequence[RunValue]) -> dict[str, tuple[str, ...]]:
    """Every model each role ran on across the runs, by role."""
    by_role: dict[str, set[str]] = {}
    for run in runs:
        for role, names in run.models.items():
            by_role.setdefault(role, set()).update(name for name in names.split(", ") if name)
    return {role: tuple(sorted(names)) for role, names in sorted(by_role.items())}


def _wall_time(created_at: str, results: Sequence[Mapping[str, Any]]) -> Optional[float]:
    """Seconds from the instance's creation to its last recorded result; None before any."""
    times = [utc_timestamp(result["at"]) for result in results if isinstance(result.get("at"), str)]
    if not times:
        return None
    elapsed = datetime.fromisoformat(max(times)) - datetime.fromisoformat(utc_timestamp(created_at))
    return round(elapsed.total_seconds(), _TIME_PLACES)
