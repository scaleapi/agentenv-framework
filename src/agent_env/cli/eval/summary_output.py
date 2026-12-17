"""How `eval run`, `eval show` and a bundle run print an eval instance's summary (`eval.summary.record`): a header
naming the eval, the instance, whether the summary is final or progress, and what ran; the stats block's lines; and
the eval's spend, as the run summaries print a run's."""

from __future__ import annotations

from datetime import datetime
from typing import Any, Mapping, Optional

from agent_env.cli.usage_output import cost_line, sources_line
from agent_env.eval.instance import EvalInstance, EvalInstanceStatus, SourceKind
from agent_env.eval.stats_block.block import STATS_LABEL
from agent_env.eval.stats_block.render import LOWEST, render_stats
from agent_env.eval.summary.record import FULL, SUMMARY_VERSION
from agent_env.task.usage.summary import UsageSummary

_ENDED_WORDS = {EvalInstanceStatus.FINISHED: "finished", EvalInstanceStatus.STOPPED_BUDGET: "stopped by its budget",
                EvalInstanceStatus.INTERRUPTED: "interrupted", EvalInstanceStatus.CANCELLED: "cancelled"}
_MINUTE, _HOUR = 60, 3600


def render_summary(instance: EvalInstance, summary: Mapping[str, Any], *, lowest: int = LOWEST) -> list[str]:
    """`summary`'s lines for `instance`: final once no driver holds the instance, progress as of its time before. The
    compact view an instance stores is refused, since it has no rows to print: rebuild the summary from the slots."""
    if summary.get("summary_version") != SUMMARY_VERSION:
        raise ValueError(f"this agent-env prints summary version {SUMMARY_VERSION}, not "
                         f"{summary.get('summary_version')!r}")
    if summary.get("form") != FULL:
        raise ValueError("this is the compact view an instance stores; rebuild the summary from the slots to print it")
    lines = [_title(instance, summary), _ran(summary), "", *render_stats(summary["stats"], lowest=lowest)]
    if summary.get("usage"):
        usage = UsageSummary.from_dict(summary["usage"])
        lines += ["", cost_line(usage, attempts=False) or "", *filter(None, [sources_line(usage)])]
    return lines


def _title(instance: EvalInstance, summary: Mapping[str, Any]) -> str:
    source = instance.source
    named = (f"{source.eval_id} v{source.eval_version}" if source.eval_id and source.eval_version is not None
             else source.eval_id or ("tasks" if source.kind == SourceKind.TASKS else str(source.kind)))
    tasks, k = summary["stats"]["coverage"]["total_tasks"], instance.settings.k
    return (f"{named} · instance {instance.id} · {_standing(instance, summary)} · {tasks} task{'s' * (tasks != 1)}"
            f" × {k} run{'s' * (k != 1)}")


def _standing(instance: EvalInstance, summary: Mapping[str, Any]) -> str:
    if instance.driver is not None:
        return f"in progress, as of {_clock(summary['computed_at'])}"
    words = _ENDED_WORDS.get(instance.status, str(instance.status))
    took = summary.get("wall_time_s")
    return words if took is None else f"{words} in {_duration(took)}"


def _ran(summary: Mapping[str, Any]) -> str:
    """Who and what ran, over every slot's last attempt, then the rules the numbers follow."""
    ran = summary["ran"]
    agents = _named(ran["agents"])
    solver, judge = _named(ran["models"].get("solver", [])), _named(ran["models"].get("judge", []))
    parts = []
    if agents or solver:
        parts.append(" ".join(filter(None, [f"agent {agents}" if agents else "solver", f"on {solver}" if solver else ""])))
    if judge:
        parts.append(f"judge {judge}")
    rules = sorted(version for version in summary.get("result_rules", {}) if version != "None")
    parts += [STATS_LABEL, *([f"result rules {', '.join(rules)}"] if rules else [])]
    return " · ".join(parts)


def _named(names: list[str]) -> Optional[str]:
    return ", ".join(names) if names else None


def _clock(timestamp: str) -> str:
    return datetime.fromisoformat(timestamp).strftime("%Y-%m-%d %H:%M UTC")


def _duration(seconds: float) -> str:
    whole = round(seconds)
    if whole < _MINUTE:
        return f"{whole} s"
    if whole < _HOUR:
        return f"{whole // _MINUTE} min {whole % _MINUTE} s"
    return f"{whole // _HOUR} h {whole % _HOUR // _MINUTE} min"
