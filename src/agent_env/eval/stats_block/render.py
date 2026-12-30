"""A stats block as `eval run` ends and `eval show` prints it: the headline with its intervals and how its uncertainty
splits, where the runs went, coverage and the lowest tasks. It reads the block's JSON, so it prints any stored v1
record; the summary's header and its spend come from records the block doesn't hold. Standard library only."""

from __future__ import annotations

from collections import Counter
from typing import Any, Iterable, Mapping, Optional, Sequence

from agent_env.eval.stats_block.block import PER_TASK
from agent_env.eval.headline import TaskHeadline
from agent_env.eval.stats import Basis, NoSplit, NoSplitReason, SplitAdvice, SplitOf, VarianceSplit

LOWEST = 5
# The stats version whose records this module reads.
RENDERS = 1
NAMED = 5
TASKS_TITLE = "Tasks, lowest first"


def render_stats(block: Mapping[str, Any], *, lowest: int = LOWEST) -> list[str]:
    """The block's lines, the `lowest` tasks by headline mean among them; 0 leaves the tasks out."""
    if lowest < 0:
        raise ValueError(f"lowest must be 0 or more, got {lowest!r}")
    if block.get("stats_version") != RENDERS:
        raise ValueError(f"this agent-env renders stats version {RENDERS}, not {block.get('stats_version')!r}")
    lines = _headline(block) if block["headline"]["single"] else _grades(block)
    lines += ["", _runs(block["runs"]), _coverage(block), *_without(block["coverage"]["without_headline"])]
    if block["per_task"] and lowest:
        lines += ["", *_tasks(block["per_task"], lowest)]
    return lines


def _headline(block: Mapping[str, Any]) -> list[str]:
    head = block["headline"]
    name = "each task's headline" if head["grade"] is None else head["grade"]
    if head["picked"]:
        name += ", picked with --grade"
    if not head["tasks"]:
        return [f"Headline: {name}, no graded value yet"]
    threshold = head["min_passing_score"]
    title = f"Headline: {name}" + (f" (min passing score {_threshold(threshold)})" if threshold is not None else "")
    lines = [f"{title}, {_count(head['tasks'], 'task')}", _estimate_line("mean", head["mean"]),
             _estimate_line("pass rate", head["pass_rate"])]
    k = max(int(key) for key in head["pass_at_k"])
    if k > 1:
        at, hat = head["pass_at_k"][str(k)], head["pass_hat_k"][str(k)]
        left = (f"; {_count(at['left_out'], 'task')} with fewer than {k} graded runs left out"
                if at["left_out"] else "")
        lines += [_estimate_line(f"pass@{k}", at) + left, _estimate_line(f"pass^{k}", hat)]
    return [*lines, f"  {_split(block['variance_split']['mean']).sentence}"]


def _grades(block: Mapping[str, Any]) -> list[str]:
    coverage = block["coverage"]
    if not block["grades"]:
        return [f"No task records a score, so there is no headline ({coverage['total_tasks']} tasks)."]
    lines = [f"No single headline ({coverage['headline_tasks']} of {coverage['total_tasks']} tasks have one): each "
             "grade over the tasks that record it; --grade leads with one."]
    rows = [(row["grade"], f"{row['tasks']} of {row['recorded_by']}", _value(row["mean"]), _bounds(row["mean"]),
             _value(row["pass_rate"]), _bounds(row["pass_rate"])) for row in block["grades"]]
    header = ("grade", "tasks", "mean", "95% CI", "pass rate", "95% CI")
    widths = [max(len(cells[i]) for cells in [header, *rows]) for i in range(len(header))]
    for cells in [header, *rows]:
        lines.append("  " + "   ".join(cell.ljust(width) for cell, width in zip(cells, widths)).rstrip())
    return lines


def _runs(runs: Mapping[str, Any]) -> str:
    parts = [f"{runs['slots']} slots", f"{runs['graded']} graded"]
    for label, causes in (("ungraded", runs["ungraded_by_cause"]), ("not run", runs["not_run_by_reason"])):
        if causes:
            parts.append(f"{sum(causes.values())} {label} ({_causes(causes)})")
    if runs["pending"]:
        parts.append(f"{runs['pending']} pending, so these results are partial")
    return "Runs: " + " · ".join(parts)


def _coverage(block: Mapping[str, Any]) -> str:
    coverage = block["coverage"]
    line = f"Coverage: {coverage['graded_tasks']} of {coverage['total_tasks']} tasks graded"
    if coverage["no_graded_run"]:
        line += f"; no graded run: {_named(coverage['no_graded_run'])}"
    if block["headline"]["single"] and coverage["headline_tasks"] < coverage["total_tasks"]:
        line += f"; headline for {coverage['headline_tasks']} of {coverage['total_tasks']} tasks"
    return line


def _without(without: Sequence[Mapping[str, Any]]) -> list[str]:
    """Why the tasks without a headline have none, the commonest reason first."""
    if not without:
        return []
    by_why: dict[str, list[Mapping[str, Any]]] = {}
    for entry in without:
        why = TaskHeadline.worded(entry["reason"], entry["grades"], entry["eligible"]).sentence
        by_why.setdefault(why, []).append(entry)
    order = sorted(by_why, key=lambda why: (-len(by_why[why]), why))
    return ["Without a headline:", *(f"  {_named(by_why[why])}: {why}" for why in order)]


def _tasks(per_task: Sequence[Mapping[str, Any]], lowest: int) -> list[str]:
    ordered = sorted(per_task, key=lambda task: (task["mean"], task["task_id"], task["version"]))
    shown = ordered[:lowest]
    names = _names(per_task)
    width = max(len(TASKS_TITLE), *(2 + len(names[_key(task)]) for task in shown)) + 2
    passed = [f"{task['passed']} of {task['graded']}" for task in shown]
    lines = [f"{TASKS_TITLE:<{width}}mean   passed"]
    for task, cell in zip(shown, passed):
        lines.append(f"  {names[_key(task)]:<{width - 2}}{task['mean']:.2f}   {cell}")
    if len(ordered) > lowest:
        lines.append(f"  {'...':<{width - 2}}({len(ordered) - lowest} more)")
    return lines


def _estimate_line(label: str, estimate: Mapping[str, Any]) -> str:
    if estimate["lo"] is None:
        interval = "a single value, no interval"
    else:
        interval = f"95% CI {estimate['lo']:.2f}–{estimate['hi']:.2f}" + (
            ", run to run" if estimate["basis"] == Basis.RUNS else "")
    return f"  {label:<11} {estimate['value']:.2f}   {interval}"


def _value(estimate: Optional[Mapping[str, Any]]) -> str:
    return "—" if estimate is None else f"{estimate['value']:.2f}"


def _bounds(estimate: Optional[Mapping[str, Any]]) -> str:
    if estimate is None:
        return "—"
    if estimate["lo"] is None:
        return "no interval"
    return f"{estimate['lo']:.2f}–{estimate['hi']:.2f}" + (" over runs" if estimate["basis"] == Basis.RUNS else "")


def _split(split: Mapping[str, Any]) -> VarianceSplit | NoSplit:
    if "reason" in split:
        return NoSplit(SplitOf(split["of"]), NoSplitReason(split["reason"]), split["tasks"])
    return VarianceSplit(SplitOf(split["of"]), split["task_share"], split["run_share"], split["clamped"],
                         SplitAdvice(split["advice"]), split["more_tasks"], split["more_runs"])


def _threshold(threshold: float | str) -> str:
    return "per task" if threshold == PER_TASK else str(threshold)


def _causes(causes: Mapping[str, int]) -> str:
    """One cause by its name alone; several by count, the commonest first."""
    if len(causes) == 1:
        return next(iter(causes))
    return ", ".join(f"{count} {cause}" for cause, count in sorted(causes.items(), key=lambda item: (-item[1], item[0])))


def _count(n: int, noun: str) -> str:
    return f"{n} {noun}" if n == 1 else f"{n} {noun}s"


def _key(entry: Mapping[str, Any]) -> tuple[str, int]:
    return entry["task_id"], entry["version"]


def _names(entries: Iterable[Mapping[str, Any]]) -> dict[tuple[str, int], str]:
    """Each task's id, with its version where the same id appears at several."""
    entries = list(entries)
    repeated = {task_id for task_id, count in Counter(entry["task_id"] for entry in entries).items() if count > 1}
    return {_key(entry): f"{entry['task_id']} v{entry['version']}" if entry["task_id"] in repeated else entry["task_id"]
            for entry in entries}


def _named(entries: Sequence[Mapping[str, Any]]) -> str:
    names = _names(entries)
    shown = [names[_key(entry)] for entry in entries[:NAMED]]
    more = len(entries) - len(shown)
    return ", ".join(shown) + (f" and {more} more" if more else "")
