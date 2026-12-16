"""The statistics behind an eval's results: the task is the unit, Student's t over per-task means, Wilson for values
that are all 0 or 1, pass@k and pass^k from each task's runs, and how the uncertainty splits between tasks and runs.
Standard library only, so it runs in core and in any service that reads stored runs; a change to what any of these
functions returns is a new STATS_VERSION."""

from __future__ import annotations

import math
from collections import Counter
from dataclasses import dataclass, field
from enum import StrEnum
from math import comb, fsum, isfinite, lgamma, log, log1p, sqrt
from statistics import NormalDist
from typing import Mapping, Optional, Sequence, Tuple, Union

STATS_VERSION = 1

_Z975 = 1.959963984540054
_NO_SPREAD = 1e-12
_CORNISH_FISHER_DF = 10_000
_NEWTON_STEPS = 200
_NEWTON_TOLERANCE = 1e-13
_FRACTION_TERMS = 10_000
_FRACTION_TOLERANCE = 1e-16
_TINY = 1e-300
_HALF_LN_PI = 0.5 * log(math.pi)
_NO_VARIANCE = _NO_SPREAD * _NO_SPREAD
#: The fewest graded tasks a variance split is given for: below it a share's own spread is 0.10 to 0.25.
SPLIT_MIN_TASKS = 20
#: The share a side needs before the advice names it: at 20 to 30 tasks a share's own spread is about 0.15 to 0.19, so
#: a closer split would often name the wrong side.
SPLIT_SIDE_SHARE = 0.65
# How far apart, in percentage points, an interval's two sides may be and still read as ± one width.
_EVEN_POINTS = 0.05

TaskKey = Tuple[str, int]
# The cause a run left out is counted under when it names none, as a stored result does.
UNCLASSIFIED = "unclassified"


class RunState(StrEnum):
    """Where a run stands. Only a graded run gives values; the others are counted, by cause where they carry one.
    ``graded``: it reached grading, as a stored result of passed, below_threshold or graded does. ``ungraded``: it ran
    and ended without grading, as a failed step or an interrupted run leaves it. ``not_run``: it never ran, or was
    cancelled first; a stored ``cancelled`` result is not_run with cause "cancelled". ``pending``: not finished yet."""

    GRADED = "graded"
    UNGRADED = "ungraded"
    NOT_RUN = "not_run"
    PENDING = "pending"


class GradeStatus(StrEnum):
    GRADED = "graded"
    SKIPPED = "skipped"
    FAILED = "failed"


class Method(StrEnum):
    T = "t"
    WILSON = "wilson"
    NONE = "none"


class Basis(StrEnum):
    TASKS = "tasks"
    RUNS = "runs"


@dataclass(frozen=True)
class GradeValue:
    """One named grade of a run as its verifier stored it: score is None unless the status is graded."""

    status: GradeStatus
    score: Optional[float] = None
    passed: bool = False
    min_passing_score: float = 1.0


@dataclass(frozen=True)
class RunValue:
    """One run as Results reads it, built from an eval slot or a stored run. `cause` is opaque and only counted;
    `agent_failed` makes a skipped grade of a graded run count as 0; `passed` is the run's own result, which a pass
    rule over every grade reads."""

    task_id: str
    task_version: int
    state: RunState
    grades: Mapping[str, GradeValue] = field(default_factory=dict)
    cause: Optional[str] = None
    passed: Optional[bool] = None
    agent_failed: bool = False
    replica: Optional[int] = None
    run_id: Optional[str] = None
    agent: Optional[str] = None
    models: Mapping[str, str] = field(default_factory=dict)


@dataclass(frozen=True)
class TaskValues:
    """The values one task's runs give one grade, sorted, so the order runs arrive in changes nothing."""

    task_id: str
    task_version: int
    scores: Tuple[float, ...]
    passes: Tuple[bool, ...]

    @property
    def n(self) -> int:
        return len(self.scores)

    @property
    def mean(self) -> float:
        return fsum(self.scores) / len(self.scores)

    @property
    def passed_runs(self) -> int:
        return sum(self.passes)


@dataclass(frozen=True)
class Counts:
    """Why each run did or didn't give a grade a value, each run counted once. `values` counts the values, the zeros
    after an agent failure (`zero_after_agent_failure`) included; `invalid_score` counts graded grades whose score
    isn't a finite number in [0, 1]; `runs_without_grade` counts graded runs that don't have the grade."""

    values: int = 0
    zero_after_agent_failure: int = 0
    ungraded: Mapping[str, int] = field(default_factory=dict)
    not_run: Mapping[str, int] = field(default_factory=dict)
    pending: int = 0
    skipped: int = 0
    failed: int = 0
    invalid_score: int = 0
    runs_without_grade: int = 0


@dataclass(frozen=True)
class PerTaskValues:
    """A grade's values task by task (ordered by task id and version), with what was left out: `no_value`, the tasks
    whose runs gave the grade no value, and `tasks_without_grade`, those whose graded runs don't have it at all. Each
    task is in exactly one of `tasks`, `no_value` and `tasks_without_grade`."""

    tasks: Tuple[TaskValues, ...]
    counts: Counts
    no_value: Tuple[TaskKey, ...]
    tasks_without_grade: Tuple[TaskKey, ...]


@dataclass(frozen=True)
class Estimate:
    """A mean with its 95% interval. `basis` is tasks, or runs for one task's mean over its runs (run to run); `n`
    counts the values the interval is over. A single value has no interval."""

    value: float
    lo: Optional[float]
    hi: Optional[float]
    method: Method
    basis: Basis
    n: int


def per_task_values(
    runs: Sequence[RunValue],
    grade: Union[str, Mapping[TaskKey, str]],
    *,
    min_passing_score: Union[None, float, Mapping[TaskKey, float]] = None,
) -> PerTaskValues:
    """Each task's values of `grade`, a name or each task's own grade by (task id, version). Only graded runs give
    values; a skipped grade gives 0 after an agent failure, and `min_passing_score`, for every task or by task,
    re-derives `passed` from the score."""
    overrides = min_passing_score.values() if isinstance(min_passing_score, Mapping) else [min_passing_score]
    for threshold in overrides:
        if threshold is not None and not 0.0 < threshold <= 1.0:
            raise ValueError(f"min_passing_score must be above 0 and at most 1, got {threshold!r}")
    by_task: dict[TaskKey, list[RunValue]] = {}
    for run in runs:
        by_task.setdefault((run.task_id, run.task_version), []).append(run)
    tally: Counter[str] = Counter()
    ungraded: Counter[str] = Counter()
    not_run: Counter[str] = Counter()
    tasks: list[TaskValues] = []
    no_value: list[TaskKey] = []
    tasks_without_grade: list[TaskKey] = []
    for key in sorted(by_task):
        name = grade if isinstance(grade, str) else grade.get(key)
        threshold = min_passing_score.get(key) if isinstance(min_passing_score, Mapping) else min_passing_score
        pairs: list[Tuple[float, bool]] = []
        graded_runs = runs_with_grade = 0
        for run in by_task[key]:
            state = RunState(run.state)
            if state is RunState.UNGRADED:
                ungraded[run.cause or UNCLASSIFIED] += 1
                continue
            if state is RunState.NOT_RUN:
                not_run[run.cause or UNCLASSIFIED] += 1
                continue
            if state is RunState.PENDING:
                tally["pending"] += 1
                continue
            graded_runs += 1
            value = run.grades.get(name) if name is not None else None
            if value is None:
                tally["runs_without_grade"] += 1
                continue
            runs_with_grade += 1
            reason, pair = _read(value, run.agent_failed, threshold)
            if reason:
                tally[reason] += 1
            if pair:
                pairs.append(pair)
        if pairs:
            pairs.sort()
            tasks.append(TaskValues(key[0], key[1], tuple(s for s, _ in pairs), tuple(p for _, p in pairs)))
        elif graded_runs and not runs_with_grade:
            tasks_without_grade.append(key)
        else:
            no_value.append(key)
    counts = Counts(
        values=sum(task.n for task in tasks),
        zero_after_agent_failure=tally["zero_after_agent_failure"],
        ungraded=dict(sorted(ungraded.items())),
        not_run=dict(sorted(not_run.items())),
        pending=tally["pending"],
        skipped=tally["skipped"],
        failed=tally["failed"],
        invalid_score=tally["invalid_score"],
        runs_without_grade=tally["runs_without_grade"],
    )
    return PerTaskValues(tuple(tasks), counts, tuple(no_value), tuple(tasks_without_grade))


def _read(
    value: GradeValue, agent_failed: bool, min_passing_score: Optional[float]
) -> Tuple[Optional[str], Optional[Tuple[float, bool]]]:
    """The grade's (score, passed), or None, with the count it adds to."""
    status = GradeStatus(value.status)
    if status is GradeStatus.SKIPPED:
        return ("zero_after_agent_failure", (0.0, False)) if agent_failed else ("skipped", None)
    if status is GradeStatus.FAILED:
        return "failed", None
    score = value.score
    if score is None or not isfinite(score) or not 0.0 <= score <= 1.0:
        return "invalid_score", None
    passed = score >= min_passing_score if min_passing_score is not None else value.passed
    return None, (float(score), bool(passed))


def mean_over_tasks(values: PerTaskValues) -> Optional[Estimate]:
    """The grade's mean score with the task as the unit."""
    return estimate([task.scores for task in values.tasks])


def pass_rate(values: PerTaskValues) -> Optional[Estimate]:
    """The grade's pass rate, each task's own rate first, then the same estimate as the mean."""
    return estimate([[1.0 if passed else 0.0 for passed in task.passes] for task in values.tasks])


def estimate(samples: Sequence[Sequence[float]]) -> Optional[Estimate]:
    """The mean of per-task means with its interval, from each task's run values in [0, 1]. No values gives None;
    one task gives the interval over its runs."""
    tasks = [list(sample) for sample in samples if len(sample)]
    for sample in tasks:
        for x in sample:
            if not isfinite(x) or not 0.0 <= x <= 1.0:
                raise ValueError(f"values must be finite and in [0, 1], got {x!r}")
    if not tasks:
        return None
    if len(tasks) == 1:
        return _interval(tasks[0], Basis.RUNS)
    return _interval([fsum(sample) / len(sample) for sample in tasks], Basis.TASKS)


def _interval(values: list[float], basis: Basis) -> Estimate:
    n = len(values)
    mean = fsum(values) / n
    if n == 1:
        return Estimate(mean, None, None, Method.NONE, basis, 1)
    if all(x == 0.0 or x == 1.0 for x in values):
        lo, hi = wilson(fsum(values), n)
        return Estimate(mean, lo, hi, Method.WILSON, basis, n)
    if max(values) - min(values) <= _NO_SPREAD:
        lo, hi = wilson(mean * n, n)
        return Estimate(mean, lo, hi, Method.WILSON, basis, n)
    sd = sqrt(fsum((x - mean) ** 2 for x in values) / (n - 1))
    half = t_quantile(0.975, n - 1) * sd / sqrt(n)
    return Estimate(mean, max(mean - half, 0.0), min(mean + half, 1.0), Method.T, basis, n)


def pass_at_k(n: int, c: int, k: int) -> float:
    """Chen et al.'s unbiased pass@k for a task with `n` graded runs, `c` of them passing: the chance that at least one
    of `k` runs drawn from them without replacement passes, (C(n, k) - C(n - c, k)) / C(n, k). Computed in integers,
    so the division is the only rounding: pass@1 is exactly c / n, which Chen's floating-point product misses in most
    cases, often by many ulps."""
    draws = _draws(n, c, k)
    return (draws - comb(n - c, k)) / draws


def pass_hat_k(n: int, c: int, k: int) -> float:
    """pass^k for a task with `n` graded runs, `c` of them passing: the chance that all of `k` runs drawn from them
    without replacement pass, C(c, k) / C(n, k)."""
    draws = _draws(n, c, k)
    return comb(c, k) / draws


def _draws(n: int, c: int, k: int) -> int:
    if not 0 <= c <= n or not 1 <= k <= n:
        raise ValueError(f"need 0 <= c <= n and 1 <= k <= n, got n={n!r}, c={c!r}, k={k!r}")
    return comb(n, k)


@dataclass(frozen=True)
class PassRow:
    """pass@k and pass^k at one `k`, each over the tasks with at least k values (`covered`), by the mean's rules;
    `left_out` counts the tasks with values but fewer than k. A task in `no_value` or `tasks_without_grade` is in
    neither. Read the task count from `covered`: an estimate's `n` counts runs in the one row where it is over runs,
    k = 1 with a single task. Either estimate is None when no task has k values."""

    k: int
    pass_at: Optional[Estimate]
    pass_hat: Optional[Estimate]
    covered: int
    left_out: int


def pass_row(values: PerTaskValues, k: int) -> PassRow:
    """pass@k and pass^k at `k`, each task's own value first. At k = 1 both are the pass rate itself, with a single
    task's run-to-run interval; above it, a task gives one value, so one task gives a value with no interval."""
    if k < 1:
        raise ValueError(f"k must be at least 1, got {k!r}")
    covered = [task for task in values.tasks if task.n >= k]
    left_out = len(values.tasks) - len(covered)
    if k == 1:
        rate = pass_rate(values)
        return PassRow(1, rate, rate, len(covered), left_out)
    at = [pass_at_k(task.n, task.passed_runs, k) for task in covered]
    hat = [pass_hat_k(task.n, task.passed_runs, k) for task in covered]
    return PassRow(k, _over_tasks(at), _over_tasks(hat), len(covered), left_out)


def pass_curve(values: PerTaskValues) -> Tuple[PassRow, ...]:
    """A row for every k from 1 to the most values any task has. Rows over different tasks don't compare: as a task
    leaves the rows, they can move either way."""
    most = max((task.n for task in values.tasks), default=0)
    return tuple(pass_row(values, k) for k in range(1, most + 1))


def _over_tasks(values: list[float]) -> Optional[Estimate]:
    return _interval(values, Basis.TASKS) if values else None


class SplitOf(StrEnum):
    """What a variance split is of: the mean score or the pass rate, the two estimates that are means of runs."""

    MEAN = "mean"
    PASS_RATE = "pass_rate"


class SplitAdvice(StrEnum):
    """Which side most of a split's uncertainty is on, whether nearly all of it is, or that it splits about evenly:
    what a renderer words."""

    TASK_TO_TASK = "task_to_task"
    RUN_TO_RUN = "run_to_run"
    NEARLY_ALL_TASK_TO_TASK = "nearly_all_task_to_task"
    NEARLY_ALL_RUN_TO_RUN = "nearly_all_run_to_run"
    ABOUT_EVEN = "about_even"


class NoSplitReason(StrEnum):
    """Why a variance split wasn't given."""

    TOO_FEW_TASKS = "too_few_tasks"
    NO_REPEATED_RUNS = "no_repeated_runs"
    NO_VARIANCE = "no_variance"


_TASK_SIDE = frozenset({SplitAdvice.TASK_TO_TASK, SplitAdvice.NEARLY_ALL_TASK_TO_TASK})
_NEARLY_ALL = frozenset({SplitAdvice.NEARLY_ALL_TASK_TO_TASK, SplitAdvice.NEARLY_ALL_RUN_TO_RUN})


@dataclass(frozen=True)
class VarianceSplit:
    """How the uncertainty of an estimate, the mean or the pass rate (`of`), splits between task to task and run to run,
    the shares unrounded and summing to 1, `clamped` when the task-to-task part's estimate fell to its floor of 0.
    `more_tasks` and `more_runs` are how much doubling the tasks, or the runs per task, would narrow the interval;
    `advice` and `sentence` say it."""

    of: SplitOf
    task_share: float
    run_share: float
    clamped: bool
    advice: SplitAdvice
    more_tasks: float
    more_runs: float

    @property
    def sentence(self) -> str:
        """The advice in one wording: the larger side and its share to the nearest 5%, or that it splits about evenly,
        and both levers' narrowing."""
        return (f"{self._lead}. Doubling the tasks would narrow the 95% interval by {_nearest(self.more_tasks * 100, 1)}%, "
                f"doubling the runs per task by {_nearest(self.more_runs * 100, 1)}%.")

    def sentence_for(self, estimate: Estimate) -> str:
        """The advice for ``estimate``, the split's own mean or pass rate (``of``), with what its 95% interval would be
        with twice the tasks or twice the runs per task: as ``± points`` while the interval is even about the value,
        else as its bounds. A Student's t interval narrows its whole width, then is cut at 0 and 1 as it was; a Wilson
        interval, uneven of itself, narrows each side about the value. ``sentence`` for an estimate with no interval."""
        if estimate.lo is None or estimate.hi is None:
            return self.sentence
        value, below, above = estimate.value * 100, (estimate.value - estimate.lo) * 100, (estimate.hi - estimate.value) * 100
        even = abs(below - above) < _EVEN_POINTS
        if estimate.method is Method.T:
            below = above = max(below, above)

        def interval(keep: float) -> str:
            if even:
                return f"± {(below + above) / 2 * keep:.1f}"
            return f"{max(value - below * keep, 0.0):.1f}–{min(value + above * keep, 100.0):.1f}%"

        now = f"{estimate.value:.0%} {interval(1.0)} (95% interval)" if even else \
            f"{estimate.value:.0%} (95% interval {interval(1.0)})"
        return (f"{now}. {self._lead}: twice the tasks would make it about {interval(1 - self.more_tasks)}, twice the "
                f"runs per task about {interval(1 - self.more_runs)}.")

    @property
    def _lead(self) -> str:
        side = "task to task" if self.advice in _TASK_SIDE else "run to run"
        if self.advice is SplitAdvice.ABOUT_EVEN:
            return "The uncertainty splits about evenly between task to task and run to run"
        if self.advice in _NEARLY_ALL:
            return f"Nearly all of the uncertainty is {side}"
        return f"About {_nearest(max(self.task_share, self.run_share) * 100, 5)}% of the uncertainty is {side}"


@dataclass(frozen=True)
class NoSplit:
    """Why a variance split of the mean or the pass rate (`of`) wasn't given, over how many graded tasks, with what
    would give one."""

    of: SplitOf
    reason: NoSplitReason
    tasks: int

    @property
    def sentence(self) -> str:
        if self.reason is NoSplitReason.TOO_FEW_TASKS:
            return f"Too few tasks to split the uncertainty ({self.tasks}; it needs {SPLIT_MIN_TASKS})."
        if self.reason is NoSplitReason.NO_REPEATED_RUNS:
            return "Run each task at least twice to see how much of the uncertainty is run to run."
        return "Every run scored the same, so there's no uncertainty to split."


def variance_split(values: PerTaskValues, of: SplitOf = SplitOf.MEAN) -> Union[VarianceSplit, NoSplit]:
    """How the uncertainty of the mean or the pass rate over ``values``' tasks splits, by the one-way decomposition
    Var(m_i) ~ sigma_b^2 + sigma_w^2 / n_i (Miller, section 3) and its moment estimator. The run-to-run part W is the
    mean over tasks of s_i^2 / n_i, each task with its own run variance, and a task with one graded run takes the
    pooled within-task variance of those with two or more. The task-to-task part is max(s_m^2 - W, 0), s_m^2 being
    the variance of the task means. The advice names the larger side only from SPLIT_SIDE_SHARE. A NoSplit, with its
    reason, below SPLIT_MIN_TASKS graded tasks, when no task has two graded runs, and when there's no variance to
    split. pass@k and pass^k per task aren't means of runs, so they get none."""
    samples = [task.scores if of is SplitOf.MEAN else tuple(1.0 if passed else 0.0 for passed in task.passes)
               for task in values.tasks]
    for sample in samples:
        for x in sample:
            if not isfinite(x) or not 0.0 <= x <= 1.0:
                raise ValueError(f"values must be finite and in [0, 1], got {x!r}")
    repeated = [sample for sample in samples if len(sample) >= 2]
    if len(samples) < SPLIT_MIN_TASKS:
        return NoSplit(of, NoSplitReason.TOO_FEW_TASKS, len(samples))
    if not repeated:
        return NoSplit(of, NoSplitReason.NO_REPEATED_RUNS, len(samples))
    pooled = fsum((len(sample) - 1) * _variance(sample) for sample in repeated) / fsum(len(s) - 1 for s in repeated)
    within = fsum((_variance(sample) if len(sample) >= 2 else pooled) / len(sample) for sample in samples) / len(samples)
    between = _variance([fsum(sample) / len(sample) for sample in samples]) - within
    task_part = max(between, 0.0)
    if task_part + within <= _NO_VARIANCE:
        return NoSplit(of, NoSplitReason.NO_VARIANCE, len(samples))
    task_share = task_part / (task_part + within)
    run_share = 1.0 - task_share
    clamped = between <= 0.0
    return VarianceSplit(of, task_share, run_share, clamped, _advice(task_share, run_share, clamped),
                         1.0 - 1.0 / sqrt(2.0), 1.0 - sqrt(1.0 - run_share / 2.0))


def _advice(task_share: float, run_share: float, clamped: bool) -> SplitAdvice:
    """The side with SPLIT_SIDE_SHARE or more, nearly all of it when clamped or it rounds to 100%; else about even."""
    if clamped or _nearest(run_share * 100, 5) == 100:
        return SplitAdvice.NEARLY_ALL_RUN_TO_RUN
    if _nearest(task_share * 100, 5) == 100:
        return SplitAdvice.NEARLY_ALL_TASK_TO_TASK
    if task_share >= SPLIT_SIDE_SHARE:
        return SplitAdvice.TASK_TO_TASK
    if run_share >= SPLIT_SIDE_SHARE:
        return SplitAdvice.RUN_TO_RUN
    return SplitAdvice.ABOUT_EVEN


def _variance(sample: Sequence[float]) -> float:
    """The sample variance, over n - 1."""
    mean = fsum(sample) / len(sample)
    return fsum((x - mean) ** 2 for x in sample) / (len(sample) - 1)


def _nearest(percent: float, step: int) -> int:
    """``percent`` to the nearest ``step``, halves up."""
    return int(math.floor(percent / step + 0.5)) * step


def wilson(successes: float, n: int) -> Tuple[float, float]:
    """The 95% Wilson score interval for `successes` of `n`, without continuity correction, as scipy's
    binomtest().proportion_ci(method='wilson'); `successes` may be fractional (a mean times its count)."""
    if n < 1 or not 0.0 <= successes <= n:
        raise ValueError(f"need 0 <= successes <= n and n >= 1, got {successes!r} of {n!r}")
    z2 = _Z975 * _Z975
    center = (successes + z2 / 2.0) / (n + z2)
    half = _Z975 * sqrt(successes * (n - successes) / n + z2 / 4.0) / (n + z2)
    lo = 0.0 if successes == 0 else max(center - half, 0.0)
    hi = 1.0 if successes == n else min(center + half, 1.0)
    return lo, hi


def t_quantile(p: float, df: int) -> float:
    """Student's t quantile: exact at 1 and 2 degrees of freedom, the Cornish-Fisher expansion (Abramowitz and Stegun
    26.7.5) from 10,000 up, and Newton's method on the t tail otherwise. It works from the tail nearer `p`, which `p`
    or `1 - p` gives exactly. Checked against scipy for p in [1e-12, 1 - 1e-12]: within about 1e-13, relative, away
    from the median, and absolute near it, where the quantile is near 0. Any p in (0, 1) gives a finite value."""
    if not 0.0 < p < 1.0:
        raise ValueError(f"p must be in (0, 1), got {p!r}")
    if df < 1:
        raise ValueError(f"df must be at least 1, got {df!r}")
    if p == 0.5:
        return 0.0
    sign, tail = (1.0, 1.0 - p) if p > 0.5 else (-1.0, p)
    if df == 1:
        return sign / math.tan(math.pi * tail)
    if df == 2:
        return sign * (1.0 - 2.0 * tail) / sqrt(2.0 * tail * (1.0 - tail))
    start = _cornish_fisher(tail, df)
    if df >= _CORNISH_FISHER_DF:
        return sign * start
    return sign * _t_solve(start, tail, df)


def _t_solve(start: float, tail: float, df: int) -> float:
    """The t whose upper tail is `tail`: Newton's method kept inside a bracket of the root, halving the bracket when a
    step would leave it, so a poor start or an extreme tail still converges."""
    lo, hi = 0.0, 2.0 * max(start, 1.0)
    while _t_tail(hi, df) > tail:
        lo, hi = hi, 2.0 * hi
    t = start if lo < start < hi else (lo + hi) / 2.0
    for _ in range(_NEWTON_STEPS):
        excess = _t_tail(t, df) - tail
        if excess == 0.0:
            return t
        if excess > 0.0:
            lo = t
        else:
            hi = t
        density = _t_density(t, df)
        nxt = t + excess / density if density > 0.0 else (lo + hi) / 2.0
        if not lo < nxt < hi:
            nxt = (lo + hi) / 2.0
        if abs(nxt - t) <= _NEWTON_TOLERANCE * nxt:
            return nxt
        t = nxt
    raise ArithmeticError(f"t quantile did not converge at tail={tail!r}, df={df!r}")


def _cornish_fisher(tail: float, df: int) -> float:
    """The t whose upper tail is `tail`, from the normal quantile of that tail."""
    z = -NormalDist().inv_cdf(tail)
    z2 = z * z
    g1 = (z2 + 1.0) * z / 4.0
    g2 = ((5.0 * z2 + 16.0) * z2 + 3.0) * z / 96.0
    g3 = (((3.0 * z2 + 19.0) * z2 + 17.0) * z2 - 15.0) * z / 384.0
    g4 = ((((79.0 * z2 + 776.0) * z2 + 1482.0) * z2 - 1920.0) * z2 - 945.0) * z / 92160.0
    v = float(df)
    return z + g1 / v + g2 / v**2 + g3 / v**3 + g4 / v**4


def _t_tail(t: float, df: int) -> float:
    """P(T > t) for t > 0, as half the regularized incomplete beta I_x(df/2, 1/2) at x = df/(df + t^2). x and 1 - x
    are each formed directly, and ln x is taken from whichever keeps its precision."""
    a = df / 2.0
    x = df / (df + t * t)
    y = t * t / (df + t * t)
    ln_x = log1p(-y) if y < 0.5 else log(x)
    front = math.exp(_ln_gamma_ratio(a) - _HALF_LN_PI + a * ln_x + 0.5 * log(y))
    if x < (a + 1.0) / (a + 2.5):
        return 0.5 * front * _beta_fraction(a, 0.5, x) / a
    return 0.5 * (1.0 - front * _beta_fraction(0.5, a, y) / 0.5)


def _t_density(t: float, df: int) -> float:
    a = df / 2.0
    return math.exp(_ln_gamma_ratio(a) - 0.5 * log(df * math.pi) - (a + 0.5) * log1p(t * t / df))


def _ln_gamma_ratio(a: float) -> float:
    """ln Gamma(a + 1/2) - ln Gamma(a), by Stirling's series above 30, where two large lgammas would cancel."""
    if a < 30.0:
        return lgamma(a + 0.5) - lgamma(a)

    def correction(z: float) -> float:
        z2 = z * z
        return (1 / 12 - (1 / 360 - (1 / 1260 - (1 / 1680 - 1 / (1188 * z2)) / z2) / z2) / z2) / z

    return 0.5 * log(a) + (a * log1p(0.5 / a) - 0.5) + (correction(a + 0.5) - correction(a))


def _beta_fraction(a: float, b: float, x: float) -> float:
    """The continued fraction of the regularized incomplete beta, by the modified Lentz method."""

    def clamp(v: float) -> float:
        return v if abs(v) > _TINY else _TINY

    c = 1.0
    d = 1.0 / clamp(1.0 - (a + b) * x / (a + 1.0))
    h = d
    for m in range(1, _FRACTION_TERMS):
        for numerator in (
            m * (b - m) * x / ((a + 2 * m - 1.0) * (a + 2 * m)),
            -(a + m) * (a + b + m) * x / ((a + 2 * m) * (a + 2 * m + 1.0)),
        ):
            d = 1.0 / clamp(1.0 + numerator * d)
            c = clamp(1.0 + numerator / c)
            h *= d * c
        if abs(d * c - 1.0) < _FRACTION_TOLERANCE:
            return h
    raise ArithmeticError("incomplete beta continued fraction did not converge")
