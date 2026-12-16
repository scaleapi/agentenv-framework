"""An eval's stats block: one versioned record of its results, built from its runs and its tasks alone, so a newer stats
version rebuilds it from the stored runs with no judge, verifier or agent call. Its JSON is `stats_block_v1.schema.json`.
Standard library only.

The block is built by the stats modules as they are, and the golden fixtures under tst/unit/eval/stats_block/golden pin
version 1's output: a change that moves them is a new STATS_VERSION, which keeps a frozen copy of what version 1 read so
a stored v1 block can still be rebuilt as it was."""

from __future__ import annotations

import dataclasses
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Mapping, Optional, Sequence, Tuple, Union

from agent_env.eval.headline import TaskGrades, TaskHeadline, resolve_headline
from agent_env.eval.rows import JUDGE, SOLVER, USER_SIMULATOR, GradeRow, Group, breakdown, by_agent, by_model, grade_rows
from agent_env.eval.stats import (
    STATS_VERSION,
    UNCLASSIFIED,
    Counts,
    Estimate,
    NoSplit,
    PassRow,
    RunState,
    RunValue,
    SplitOf,
    TaskKey,
    VarianceSplit,
    pass_curve,
    variance_split,
)
from agent_env.utils.canonical import canonical_json

STATS_LABEL = "stats v1, tasks independent"
SCHEMA = Path(__file__).with_name("stats_block_v1.schema.json")
# A row's minimum passing score when its tasks' thresholds differ.
PER_TASK = "per_task"
# The record's computed floats are rounded to this many decimal places: the t quantile's libm calls differ in the last
# bit between platforms, and rounding hides that in all but about 2 intervals in 10,000, which sit on a rounding
# boundary. So the same runs give the same bytes on one machine, and almost always on another: compare a stored block
# by its stats_version, never by its bytes against one built elsewhere. A minimum passing score is a setting, written
# as given.
DECIMALS = 12
ROLES = {"solver": SOLVER, "user_simulator": USER_SIMULATOR, "judge": JUDGE}
# What each graded run of a row's tasks gave its grade; the runs that weren't graded are counted once, in `runs`.
ROW_COUNTS = ("values", "zero_after_agent_failure", "skipped", "failed", "invalid_score", "runs_without_grade")

Split = Union[VarianceSplit, NoSplit]


@dataclass(frozen=True)
class StatsOptions:
    """What a block is built with: the grade `--grade` picked in place of each task's headline, and the minimum passing
    score that re-derives the headline's passes. `view` marks a show-time override (`eval show`'s flags, a hub view),
    which is never stored as an instance's record; `eval run`'s settings build a block without it."""

    grade: Optional[str] = None
    min_passing_score: Optional[float] = None
    view: bool = False


@dataclass(frozen=True)
class GradeStats:
    """One row: a grade, or each task's own headline (`grade` None), over the tasks that have it. `recorded_by` counts
    the tasks that record it and `tasks` those whose runs gave it a value; `min_passing_score` is the one its passes
    were judged at, `PER_TASK` when they differ, None with no value; `pass_curve` has a row for every k from 1 to the
    most values any task has; `counts` says what each graded run of its tasks gave it."""

    grade: Optional[str]
    recorded_by: int
    tasks: int
    min_passing_score: Union[None, float, str]
    mean: Optional[Estimate]
    pass_rate: Optional[Estimate]
    pass_curve: Tuple[PassRow, ...]
    counts: Counts


@dataclass(frozen=True)
class HeadlineStats:
    """The row an eval leads with: one grade, or each task's own headline when they differ (`row.grade` None, each
    task's in `per_task`). Without a `single` headline, as when some task has several grades and names none, the row is
    empty and the grade rows are its results; `picked` when `--grade` chose the grade."""

    single: bool
    picked: bool
    row: GradeStats


@dataclass(frozen=True)
class Splits:
    """How the headline's uncertainty splits, for its mean and for its pass rate."""

    mean: Split
    pass_rate: Split


@dataclass(frozen=True)
class RunCounts:
    """Where the slots went, each counted once: graded, ungraded and not run by cause, and pending."""

    slots: int
    graded: int
    ungraded_by_cause: Mapping[str, int]
    not_run_by_reason: Mapping[str, int]
    pending: int


@dataclass(frozen=True)
class Coverage:
    """How many of the planned tasks have a graded run and a headline; `without_headline` says why each other has
    none, by its `TaskHeadline` reason."""

    total_tasks: int
    graded_tasks: int
    headline_tasks: int
    no_graded_run: Tuple[TaskKey, ...]
    without_headline: Tuple[Tuple[TaskKey, TaskHeadline], ...]


@dataclass(frozen=True)
class TaskStats:
    """A task's headline grade over its runs: its mean, and how many of its values passed (`passed` of `graded`)."""

    task_id: str
    version: int
    grade: str
    mean: float
    passed: int
    graded: int


@dataclass(frozen=True)
class Breakdown:
    """The headline over the runs that share one agent, or one role's model; `value` None for those that record none."""

    value: Optional[str]
    tasks: int
    mean: Optional[Estimate]
    pass_rate: Optional[Estimate]


@dataclass(frozen=True)
class StatsBlock:
    """An eval's results by one stats version's rules, combining its rows, curves, variance split, breakdowns,
    coverage and counts. `to_json` is the record: equal blocks give equal bytes."""

    stats_version: int
    options: StatsOptions
    headline: HeadlineStats
    grades: Tuple[GradeStats, ...]
    variance_split: Optional[Splits]
    runs: RunCounts
    coverage: Coverage
    per_task: Tuple[TaskStats, ...]
    by_agent: Tuple[Breakdown, ...]
    by_model: Mapping[str, Tuple[Breakdown, ...]]

    @property
    def partial(self) -> bool:
        """Whether some run hadn't finished when the block was built."""
        return self.runs.pending > 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "stats_version": self.stats_version,
            "tasks_independent": True,
            "view": self.options.view,
            "partial": self.partial,
            "settings": {"grade": self.options.grade, "min_passing_score": self.options.min_passing_score},
            "headline": {"single": self.headline.single, "picked": self.headline.picked,
                         **_row_dict(self.headline.row)},
            "grades": [_row_dict(row) for row in self.grades],
            "variance_split": None if self.variance_split is None else {
                "mean": _split_dict(self.variance_split.mean),
                "pass_rate": _split_dict(self.variance_split.pass_rate)},
            "runs": {"slots": self.runs.slots, "graded": self.runs.graded,
                     "ungraded_by_cause": dict(self.runs.ungraded_by_cause),
                     "not_run_by_reason": dict(self.runs.not_run_by_reason), "pending": self.runs.pending},
            "coverage": {"total_tasks": self.coverage.total_tasks, "graded_tasks": self.coverage.graded_tasks,
                         "headline_tasks": self.coverage.headline_tasks,
                         "no_graded_run": [_key_dict(key) for key in self.coverage.no_graded_run],
                         "without_headline": [{**_key_dict(key), "reason": str(why.reason), "grades": list(why.grades),
                                               "eligible": list(why.eligible)}
                                              for key, why in self.coverage.without_headline]},
            "per_task": [{"task_id": task.task_id, "version": task.version, "grade": task.grade,
                          "mean": _number(task.mean),
                          "passed": task.passed, "graded": task.graded} for task in self.per_task],
            "breakdowns": {"agent": [_breakdown_dict(group) for group in self.by_agent],
                           "model": {role: [_breakdown_dict(group) for group in groups]
                                     for role, groups in self.by_model.items()}},
        }

    def to_json(self) -> bytes:
        return canonical_json(self.to_dict())


def stats_block(runs: Sequence[RunValue], plan: Sequence[TaskGrades],
                options: StatsOptions = StatsOptions()) -> StatsBlock:
    """The block for `runs`, one per slot, of the tasks in `plan`, every task the eval planned, by this agent-env's
    STATS_VERSION. It reads only its input, in any order, and the same input gives the same bytes."""
    threshold = options.min_passing_score
    if threshold is not None and not 0.0 < threshold <= 1.0:
        raise ValueError(f"min_passing_score must be above 0 and at most 1, got {threshold!r}")
    unversioned = sorted(task.task_id for task in plan if task.task_version is None)
    if unversioned:
        raise ValueError(f"every planned task needs its version; these have none: {', '.join(unversioned)}")
    planned = {task.key for task in plan}
    outside = sorted({(run.task_id, run.task_version) for run in runs} - planned)
    if outside:
        listed = ", ".join(f"{task_id} v{task_version}" for task_id, task_version in outside)
        raise ValueError(f"{len(outside)} task(s) have runs but aren't in the plan: {listed}")
    if threshold is not None:
        options = dataclasses.replace(options, min_passing_score=float(threshold))
    return _build(runs, plan, options)


def is_current(record: Mapping[str, Any]) -> bool:
    """Whether a stored block was built by this agent-env's stats version; one that wasn't is rebuilt from its runs."""
    return record.get("stats_version") == STATS_VERSION


def _build(runs: Sequence[RunValue], plan: Sequence[TaskGrades], options: StatsOptions) -> StatsBlock:
    headline = resolve_headline(plan, options.grade)
    rows = grade_rows(runs, plan, headline, min_passing_score=options.min_passing_score)
    leading = rows[0] if headline.label is not None else None
    recorded = Counter(name for task in plan for name in task.grades)
    names = set(headline.grades.values())
    lead = (_grade_stats(leading, len(headline.grades), names.pop() if len(names) == 1 else None) if leading else
            GradeStats(None, len(headline.grades), 0, None, None, None, (), Counts()))
    states = Counter(RunState(run.state) for run in runs)
    graded_tasks = {(run.task_id, run.task_version) for run in runs if RunState(run.state) is RunState.GRADED}

    def groups(key: Callable[[RunValue], Optional[str]]) -> Tuple[Breakdown, ...]:
        return tuple(_breakdown(group) for group in
                     breakdown(runs, headline, key, min_passing_score=options.min_passing_score))

    return StatsBlock(
        stats_version=STATS_VERSION,
        options=options,
        headline=HeadlineStats(leading is not None, options.grade is not None, lead),
        grades=tuple(_grade_stats(row, recorded[row.name], row.name) for row in rows[1 if leading else 0:]),
        variance_split=Splits(variance_split(leading.values, SplitOf.MEAN),
                              variance_split(leading.values, SplitOf.PASS_RATE)) if leading else None,
        runs=RunCounts(len(runs), states[RunState.GRADED], _by_cause(runs, RunState.UNGRADED),
                       _by_cause(runs, RunState.NOT_RUN), states[RunState.PENDING]),
        coverage=Coverage(len(plan), len(graded_tasks), len(headline.grades),
                          tuple(sorted({task.key for task in plan} - graded_tasks)),
                          tuple(sorted(headline.undecided.items(), key=lambda item: item[0]))),
        per_task=tuple(TaskStats(task.task_id, task.task_version, headline.grades[(task.task_id, task.task_version)],
                                 task.mean, task.passed_runs, task.n)
                       for task in leading.values.tasks) if leading else (),
        by_agent=groups(by_agent),
        by_model={name: groups(by_model(role)) for name, role in ROLES.items()},
    )


def _grade_stats(row: GradeRow, recorded_by: int, grade: Optional[str]) -> GradeStats:
    thresholds = sorted({float(threshold) for threshold in row.thresholds})
    threshold = thresholds[0] if len(thresholds) == 1 else PER_TASK if thresholds else None
    return GradeStats(grade, recorded_by, len(row.values.tasks), threshold, row.mean, row.pass_rate,
                      pass_curve(row.values), row.values.counts)


def _breakdown(group: Group) -> Breakdown:
    return Breakdown(group.value, len(group.row.values.tasks), group.row.mean, group.row.pass_rate)


def _by_cause(runs: Sequence[RunValue], state: RunState) -> dict[str, int]:
    return dict(sorted(Counter(run.cause or UNCLASSIFIED for run in runs if RunState(run.state) is state).items()))


def _estimate_dict(estimate: Optional[Estimate]) -> Optional[dict[str, Any]]:
    if estimate is None:
        return None
    return {"value": _number(estimate.value), "lo": _number(estimate.lo), "hi": _number(estimate.hi),
            "method": str(estimate.method), "basis": str(estimate.basis), "n": estimate.n}


def _curve_dict(curve: Tuple[PassRow, ...], estimate: Callable[[PassRow], Optional[Estimate]]) -> dict[str, Any]:
    """Each k's estimate with the tasks it covers; every k in a curve has one, since some task has that many values."""
    return {str(row.k): {**_estimate_dict(estimate(row)), "tasks": row.covered, "left_out": row.left_out}
            for row in curve}


def _row_dict(row: GradeStats) -> dict[str, Any]:
    return {"grade": row.grade, "recorded_by": row.recorded_by, "tasks": row.tasks,
            "min_passing_score": row.min_passing_score, "mean": _estimate_dict(row.mean),
            "pass_rate": _estimate_dict(row.pass_rate),
            "pass_at_k": _curve_dict(row.pass_curve, lambda r: r.pass_at),
            "pass_hat_k": _curve_dict(row.pass_curve, lambda r: r.pass_hat),
            "counts": {name: getattr(row.counts, name) for name in ROW_COUNTS}}


def _split_dict(split: Split) -> dict[str, Any]:
    if isinstance(split, NoSplit):
        return {"of": str(split.of), "reason": str(split.reason), "tasks": split.tasks}
    return {"of": str(split.of), "task_share": _number(split.task_share), "run_share": _number(split.run_share),
            "clamped": split.clamped, "advice": str(split.advice), "more_tasks": _number(split.more_tasks),
            "more_runs": _number(split.more_runs)}


def _number(value: Any) -> Any:
    """A computed float rounded to `DECIMALS`; None as it is."""
    return round(value, DECIMALS) if isinstance(value, float) else value


def _key_dict(key: TaskKey) -> dict[str, Any]:
    return {"task_id": key[0], "version": key[1]}


def _breakdown_dict(group: Breakdown) -> dict[str, Any]:
    return {"value": group.value, "tasks": group.tasks, "mean": _estimate_dict(group.mean),
            "pass_rate": _estimate_dict(group.pass_rate)}
