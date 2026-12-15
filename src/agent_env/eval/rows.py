"""An eval's rows: its headline, or the grade `--grade` picked, then one row per named grade, each over the tasks that
carry it, and the leading row again per agent or per model. Standard library only."""

from __future__ import annotations

import dataclasses
from dataclasses import dataclass
from math import isfinite
from typing import Callable, Mapping, Optional, Sequence, Tuple

from agent_env.eval.headline import EvalHeadline, TaskGrades
from agent_env.eval.stats import (
    Estimate,
    GradeStatus,
    GradeValue,
    PassRow,
    PerTaskValues,
    RunState,
    RunValue,
    TaskKey,
    mean_over_tasks,
    pass_rate,
    pass_row,
    per_task_values,
)

SOLVER, USER_SIMULATOR, JUDGE = "solver", "user simulator", "judge"


@dataclass(frozen=True)
class GradeRow:
    """A grade's numbers over the tasks that carry it, by R1's and R2's rules; `pass_k` is the row at the k asked for.
    `thresholds` are the distinct minimum passing scores its passes were judged at: more than one is per-task
    thresholds."""

    name: str
    values: PerTaskValues
    mean: Optional[Estimate]
    pass_rate: Optional[Estimate]
    pass_k: Optional[PassRow]
    thresholds: Tuple[float, ...]


def leading_row(runs: Sequence[RunValue], headline: EvalHeadline, *, k: Optional[int] = None,
                min_passing_score: Optional[float] = None) -> Optional[GradeRow]:
    """The row an eval leads with and `--fail-under` compares: each task's headline grade, or the picked grade, over
    the tasks that have one; None when the eval has no headline. A headline's pass is the run's own result when it
    has one; `min_passing_score` re-derives it from the headline's score."""
    if headline.label is None:
        return None
    runs = [run for run in runs if (run.task_id, run.task_version) in headline.grades]
    if headline.picked is None:
        runs = [_run_passes(run, headline.grades[(run.task_id, run.task_version)]) for run in runs]
    override = {key: min_passing_score for key in headline.grades} if min_passing_score is not None else None
    return _row(headline.label, runs, dict(headline.grades), override, k)


def grade_rows(runs: Sequence[RunValue], tasks: Sequence[TaskGrades], headline: EvalHeadline, *,
               k: Optional[int] = None, min_passing_score: Optional[float] = None) -> Tuple[GradeRow, ...]:
    """The leading row, if the eval has one, then a row per grade any task records, by name, each over the tasks that
    record it, with their stored passes. `min_passing_score` re-derives the passes of the grade each task leads with,
    in every row that grade appears in, and no other's."""
    rows = [row] if (row := leading_row(runs, headline, k=k, min_passing_score=min_passing_score)) else []
    for name in sorted({name for task in tasks for name in task.grades}):
        carrying = {task.key for task in tasks if name in task.grades}
        targeted = {key for key in carrying if headline.grades.get(key) == name}
        override = {key: min_passing_score for key in targeted} if min_passing_score is not None else None
        rows.append(_row(name, [run for run in runs if (run.task_id, run.task_version) in carrying], name, override, k))
    return tuple(rows)


@dataclass(frozen=True)
class Group:
    """The leading row over the runs that share one value of a key: an agent, or one role's model. `value` is None for
    the runs that don't record it."""

    value: Optional[str]
    row: GradeRow


def breakdown(runs: Sequence[RunValue], headline: EvalHeadline, key: Callable[[RunValue], Optional[str]], *,
              k: Optional[int] = None, min_passing_score: Optional[float] = None) -> Tuple[Group, ...]:
    """The leading row for each value of `key` (`by_agent`, `by_model(role)`) among the runs of the tasks it covers, by
    R1's rules within each group, so a group of one task gets its interval over that task's runs. Empty when the eval
    has no headline."""
    if headline.label is None:
        return ()
    groups: dict[Optional[str], list[RunValue]] = {}
    for run in runs:
        if (run.task_id, run.task_version) in headline.grades:
            groups.setdefault(key(run), []).append(run)
    return tuple(Group(value, leading_row(groups[value], headline, k=k, min_passing_score=min_passing_score))
                 for value in sorted(groups, key=lambda v: (v is None, v or "")))


def by_agent(run: RunValue) -> Optional[str]:
    return run.agent


def by_model(role: str) -> Callable[[RunValue], Optional[str]]:
    """The model a role ran on, as the run's `models` names it: `SOLVER`, `USER_SIMULATOR` or `JUDGE`."""
    return lambda run: run.models.get(role)


def _row(name: str, runs: Sequence[RunValue], grade: str | Mapping[TaskKey, str],
         override: Optional[Mapping[TaskKey, float]], k: Optional[int]) -> GradeRow:
    values = per_task_values(runs, grade, min_passing_score=override)
    thresholds = set()
    for run in runs:
        key = (run.task_id, run.task_version)
        value = run.grades.get(grade if isinstance(grade, str) else grade.get(key, ""))
        if RunState(run.state) is RunState.GRADED and value is not None and _counted(value):
            thresholds.add(override[key] if override and key in override else value.min_passing_score)
    return GradeRow(name, values, mean_over_tasks(values), pass_rate(values),
                    pass_row(values, k) if k is not None else None, tuple(sorted(thresholds)))


def _counted(value: GradeValue) -> bool:
    """A grade whose pass enters the row: graded, with a score in [0, 1]."""
    return (GradeStatus(value.status) is GradeStatus.GRADED and value.score is not None and isfinite(value.score)
            and 0.0 <= value.score <= 1.0)


def _run_passes(run: RunValue, grade: str) -> RunValue:
    """`run` with its headline grade passing as the run did, when the run's own result says."""
    value = run.grades.get(grade)
    if run.passed is None or value is None:
        return run
    return dataclasses.replace(run, grades={**run.grades, grade: dataclasses.replace(value, passed=run.passed)})
