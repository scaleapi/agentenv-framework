"""agent_env.eval.stats: the task as the unit, what enters a grade's numbers, and the interval each case gets."""
import math
import random
from fractions import Fraction

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from agent_env.eval import stats
from agent_env.eval.stats import Basis, GradeStatus, GradeValue, Method, RunState, RunValue

GRADED, SKIPPED, FAILED = GradeStatus.GRADED, GradeStatus.SKIPPED, GradeStatus.FAILED


def graded(task, score, passed=None, *, grade="check", version=1, threshold=1.0, **run):
    passed = score >= threshold if passed is None else passed
    return RunValue(task, version, RunState.GRADED, {grade: GradeValue(GRADED, score, passed, threshold)}, **run)


def with_grade(task, value, *, grade="check", **run):
    return RunValue(task, 1, RunState.GRADED, {grade: value}, **run)


def test_a_task_with_ten_runs_weighs_the_same_as_a_task_with_one():
    values = stats.per_task_values([graded("a", 1.0) for _ in range(10)] + [graded("b", 0.0)], "check")
    mean = stats.mean_over_tasks(values)
    assert mean.value == 0.5 and mean.basis is Basis.TASKS and mean.n == 2


def test_runs_that_give_no_value_are_counted_by_cause_never_averaged_as_zero():
    runs = [
        graded("a", 0.8),
        RunValue("a", 1, RunState.UNGRADED, cause="infra_environment"),
        RunValue("a", 1, RunState.UNGRADED, cause="infra_environment"),
        RunValue("a", 1, RunState.UNGRADED),
        RunValue("a", 1, RunState.NOT_RUN, cause="not_run_budget"),
        RunValue("a", 1, RunState.PENDING),
        graded("b", 0.4),
    ]
    values = stats.per_task_values(runs, "check")
    assert stats.mean_over_tasks(values).value == pytest.approx(0.6)
    assert values.counts.values == 2
    assert values.counts.ungraded == {"infra_environment": 2, "unclassified": 1}
    assert values.counts.not_run == {"not_run_budget": 1}
    assert values.counts.pending == 1


def test_a_skipped_grade_counts_as_zero_only_after_an_agent_failure():
    runs = [
        graded("a", 1.0),
        with_grade("a", GradeValue(SKIPPED), agent_failed=True, cause="agent_timeout"),
        with_grade("a", GradeValue(SKIPPED)),
    ]
    values = stats.per_task_values(runs, "check")
    (task,) = values.tasks
    assert task.scores == (0.0, 1.0) and task.passes == (False, True)
    assert values.counts.zero_after_agent_failure == 1 and values.counts.skipped == 1 and values.counts.values == 2


@pytest.mark.parametrize("score", [None, 1.7, -0.2, math.nan, math.inf])
def test_a_score_outside_zero_to_one_is_left_out_and_counted(score):
    values = stats.per_task_values([graded("a", 0.5), with_grade("a", GradeValue(GRADED, score, True))], "check")
    assert values.tasks[0].scores == (0.5,) and values.counts.invalid_score == 1


def test_a_failed_grade_is_left_out_of_its_row_and_counted():
    values = stats.per_task_values([graded("a", 0.5), with_grade("a", GradeValue(FAILED))], "check")
    assert values.tasks[0].scores == (0.5,) and values.counts.failed == 1


def test_the_stored_pass_is_trusted_and_an_override_re_derives_it_from_the_score():
    runs = [graded("a", 0.85, threshold=0.8), graded("a", 0.85, threshold=0.9), graded("b", 0.7, threshold=0.6)]
    assert [t.passes for t in stats.per_task_values(runs, "check").tasks] == [(False, True), (True,)]
    overridden = stats.per_task_values(runs, "check", min_passing_score=0.75)
    assert [t.passes for t in overridden.tasks] == [(True, True), (False,)]


@pytest.mark.parametrize("threshold", [0.0, -0.1, 1.01])
def test_an_override_outside_the_pass_rule_range_is_refused(threshold):
    with pytest.raises(ValueError, match="min_passing_score"):
        stats.per_task_values([graded("a", 1.0)], "check", min_passing_score=threshold)


def test_a_partial_credit_pass_rate_is_each_tasks_rate_first():
    runs = [graded("a", s, threshold=0.8) for s in (0.9, 0.85, 0.5, 0.2)] + [graded("b", 0.95, threshold=0.8)]
    rate = stats.pass_rate(stats.per_task_values(runs, "check"))
    assert rate.value == pytest.approx((0.5 + 1.0) / 2) and rate.basis is Basis.TASKS


def test_each_task_can_name_its_own_grade():
    runs = [graded("a", 1.0, grade="verify"), graded("b", 0.0, grade="judge"), graded("c", 0.5, grade="judge")]
    values = stats.per_task_values(runs, {("a", 1): "verify", ("b", 1): "judge"})
    assert [(t.task_id, t.scores) for t in values.tasks] == [("a", (1.0,)), ("b", (0.0,))]
    assert values.tasks_without_grade == (("c", 1),)


def test_coverage_says_which_tasks_gave_no_value_and_which_lack_the_grade():
    runs = [
        graded("a", 1.0),
        RunValue("b", 1, RunState.UNGRADED, cause="verifier_failed"),
        graded("c", 1.0, grade="other"),
        with_grade("d", GradeValue(FAILED)),
    ]
    values = stats.per_task_values(runs, "check")
    assert [t.task_id for t in values.tasks] == ["a"]
    assert values.no_value == (("b", 1), ("d", 1))
    assert values.tasks_without_grade == (("c", 1),)
    assert values.counts.runs_without_grade == 1


def test_each_task_keeps_its_runs_mean_and_passes():
    runs = [graded("a", s, threshold=0.8) for s in (0.9, 0.5, 0.85)]
    (task,) = stats.per_task_values(runs, "check").tasks
    assert (task.n, task.mean, task.passed_runs) == (3, pytest.approx(0.75), 2)


grade_values = st.builds(GradeValue, st.sampled_from(list(GradeStatus)),
                         st.one_of(st.none(), st.floats(allow_nan=True, allow_infinity=True), unit_floats := st.floats(0.0, 1.0)),
                         st.booleans())
run_values = st.builds(RunValue, st.sampled_from(["a", "b", "c", "d"]), st.integers(1, 2), st.sampled_from(list(RunState)),
                       st.dictionaries(st.sampled_from(["check", "other"]), grade_values, max_size=2),
                       st.sampled_from([None, "x", "y"]), agent_failed=st.booleans())


@settings(max_examples=300, deadline=None)
@given(st.lists(run_values, max_size=40))
def test_every_run_is_counted_once_and_every_task_lands_in_one_place(runs):
    values = stats.per_task_values(runs, "check")
    c = values.counts
    left_out = c.skipped + c.failed + c.invalid_score + c.runs_without_grade + c.pending
    assert c.values + left_out + sum(c.ungraded.values()) + sum(c.not_run.values()) == len(runs)
    places = [(t.task_id, t.task_version) for t in values.tasks] + list(values.no_value) + list(values.tasks_without_grade)
    assert sorted(places) == sorted({(r.task_id, r.task_version) for r in runs})


def test_two_versions_of_a_task_are_two_tasks():
    values = stats.per_task_values([graded("a", 1.0, version=1), graded("a", 0.0, version=2)], "check")
    assert [(t.task_version, t.scores) for t in values.tasks] == [(1, (1.0,)), (2, (0.0,))]


def test_an_unknown_run_state_or_grade_status_is_refused():
    with pytest.raises(ValueError):
        stats.per_task_values([RunValue("a", 1, "finished")], "check")
    with pytest.raises(ValueError):
        stats.per_task_values([with_grade("a", GradeValue("passed"))], "check")


def test_no_graded_task_gives_none_not_zero():
    values = stats.per_task_values([RunValue("a", 1, RunState.UNGRADED, cause="cancelled")], "check")
    assert stats.mean_over_tasks(values) is None and stats.pass_rate(values) is None
    assert stats.estimate([]) is None and stats.estimate([[], []]) is None


@pytest.mark.parametrize("tasks,expected", [(20, (0.8389, 1.0)), (8, (0.6756, 1.0))])
def test_every_task_at_one_gets_wilson_over_the_task_count(tasks, expected):
    estimate = stats.estimate([[1.0]] * tasks)
    assert estimate.method is Method.WILSON and estimate.value == 1.0
    assert (estimate.lo, estimate.hi) == pytest.approx(expected, abs=5e-5)


def test_every_task_at_zero_gets_wilson_over_the_task_count():
    estimate = stats.estimate([[0.0]] * 20)
    assert estimate.method is Method.WILSON and (estimate.lo, estimate.hi) == pytest.approx((0.0, 0.1611), abs=5e-5)


def test_values_that_are_all_zero_or_one_get_wilson_so_failing_a_task_never_raises_the_lower_bound():
    nineteen = stats.estimate([[1.0]] * 19 + [[0.0]])
    twenty = stats.estimate([[1.0]] * 20)
    assert nineteen.method is Method.WILSON
    assert (nineteen.lo, nineteen.hi) == pytest.approx((0.7639, 0.9911), abs=5e-5)
    assert nineteen.lo < twenty.lo


def test_fractional_task_means_get_students_t():
    estimate = stats.estimate([[1.0, 0.0, 1.0]] + [[1.0]] * 9)
    assert estimate.method is Method.T and estimate.n == 10


def test_values_with_no_spread_get_wilson_at_their_mean():
    estimate = stats.estimate([[0.5]] * 20)
    assert estimate.method is Method.WILSON and estimate.value == 0.5
    assert (estimate.lo, estimate.hi) == pytest.approx(stats.wilson(10, 20), abs=1e-15)


def test_float_noise_is_no_spread():
    estimate = stats.estimate([[0.30000000000000004], [0.3], [0.29999999999999993]])
    assert estimate.method is Method.WILSON and estimate.hi - estimate.lo > 0.5


def test_one_task_gets_its_interval_over_its_runs():
    binary = stats.estimate([[1.0, 1.0, 1.0, 0.0, 0.0]])
    assert binary.basis is Basis.RUNS and binary.method is Method.WILSON and binary.n == 5
    assert (binary.lo, binary.hi) == pytest.approx((0.2307, 0.8824), abs=5e-5)
    fractional = stats.estimate([[0.5, 0.6, 0.7, 0.8, 0.9]])
    assert fractional.method is Method.T and (fractional.lo, fractional.hi) == pytest.approx((0.5037, 0.8963), abs=5e-5)


def test_one_task_with_three_of_five_runs_passing_reads_the_same_as_its_pass_rate():
    values = stats.per_task_values([graded("a", s) for s in (1.0, 1.0, 1.0, 0.0, 0.0)], "check")
    assert stats.mean_over_tasks(values) == stats.pass_rate(values)


@pytest.mark.parametrize("successes,n,expected", [(3, 8, (0.1368, 0.6943)), (8, 8, (0.6756, 1.0))])
def test_a_single_tasks_pass_rate_over_its_runs(successes, n, expected):
    runs = [graded("a", 1.0)] * successes + [graded("a", 0.0)] * (n - successes)
    rate = stats.pass_rate(stats.per_task_values(runs, "check"))
    assert rate.basis is Basis.RUNS and (rate.lo, rate.hi) == pytest.approx(expected, abs=5e-5)


def test_a_single_value_has_no_interval():
    estimate = stats.estimate([[0.7]])
    assert (estimate.value, estimate.lo, estimate.hi, estimate.method, estimate.n) == (0.7, None, None, Method.NONE, 1)


def test_a_t_interval_that_would_leave_zero_to_one_is_clipped():
    estimate = stats.estimate([[0.95], [0.99], [0.4]])
    assert estimate.method is Method.T and estimate.lo == 0.0 and estimate.hi == 1.0


@pytest.mark.parametrize("bad", [1.5, -0.1, math.nan])
def test_estimate_refuses_values_outside_zero_to_one(bad):
    with pytest.raises(ValueError, match="in \\[0, 1\\]"):
        stats.estimate([[0.5], [bad]])


def test_the_order_runs_arrive_in_changes_nothing():
    rng = random.Random(7)
    runs = [graded(f"t{i % 37}", round(rng.random(), 3), replica=i) for i in range(500)]
    expected = stats.per_task_values(runs, "check")
    for _ in range(5):
        rng.shuffle(runs)
        values = stats.per_task_values(runs, "check")
        assert values == expected
        assert stats.mean_over_tasks(values) == stats.mean_over_tasks(expected)


unit = st.one_of(st.sampled_from([0.0, 1.0, 0.5]), st.floats(0.0, 1.0))


@settings(max_examples=400, deadline=None)
@given(st.lists(st.lists(unit, min_size=1, max_size=6), min_size=1, max_size=25))
def test_no_bound_ever_leaves_zero_to_one_or_misses_the_value(samples):
    estimate = stats.estimate(samples)
    assert 0.0 <= estimate.value <= 1.0
    if estimate.lo is not None:
        assert 0.0 <= estimate.lo <= estimate.value + 1e-12
        assert estimate.value - 1e-12 <= estimate.hi <= 1.0


@settings(max_examples=200, deadline=None)
@given(st.lists(st.lists(st.booleans(), min_size=1, max_size=6), min_size=1, max_size=25))
def test_pass_rates_follow_the_same_bounds(passes):
    runs = [graded(f"t{i}", 1.0 if p else 0.0) for i, task in enumerate(passes) for p in task]
    rate = stats.pass_rate(stats.per_task_values(runs, "check"))
    assert 0.0 <= rate.value <= 1.0 and (rate.lo is None or 0.0 <= rate.lo <= rate.value <= rate.hi <= 1.0)


def test_t_quantile_is_exact_at_one_and_two_degrees_of_freedom():
    assert stats.t_quantile(0.975, 1) == pytest.approx(math.tan(0.475 * math.pi), rel=1e-14)
    assert stats.t_quantile(0.975, 2) == pytest.approx(0.95 / math.sqrt(2 * 0.975 * 0.025), rel=1e-14)


def test_t_quantile_is_symmetric_and_tends_to_the_normal():
    assert stats.t_quantile(0.025, 7) == pytest.approx(-stats.t_quantile(0.975, 7), rel=1e-14)
    assert stats.t_quantile(0.5, 7) == 0.0
    assert stats.t_quantile(0.975, 10**8) == pytest.approx(1.959963984540054, rel=1e-7)


@pytest.mark.parametrize("df", [3, 10, 499, 500, 9_999, 10_000])
def test_t_quantile_converges_at_extreme_probabilities(df):
    assert stats.t_quantile(1 - 1e-12, df) > stats.t_quantile(0.9999999, df) > stats.t_quantile(0.999, df) > 0


@pytest.mark.parametrize("p,df", [(1e-250, 3), (1e-210, 1_000), (1e-152, 9_999), (1e-300, 50_000)])
def test_t_quantile_gives_a_finite_value_where_the_density_underflows(p, df):
    """Far past the range it's checked over, Newton's step would divide by a density of 0; it bisects instead."""
    assert -math.inf < stats.t_quantile(p, df) < stats.t_quantile(1e-12, df) < 0


@pytest.mark.parametrize("p,df", [(0.0, 5), (1.0, 5), (0.975, 0)])
def test_t_quantile_refuses_arguments_outside_its_domain(p, df):
    with pytest.raises(ValueError):
        stats.t_quantile(p, df)


@pytest.mark.parametrize("successes,n", [(-1, 5), (6, 5), (0, 0)])
def test_wilson_refuses_impossible_counts(successes, n):
    with pytest.raises(ValueError):
        stats.wilson(successes, n)


def passes(task, *outcomes, **run):
    return [graded(task, 1.0 if passed else 0.0, **run) for passed in outcomes]


@pytest.mark.parametrize("n,c,k", [(4, 2, 2), (6, 1, 2), (7, 1, 3), (193, 6, 1)])
def test_pass_at_k_is_the_exact_fraction_rounded_once_where_chens_product_is_not(n, c, k):
    exact = float(1 - Fraction(math.comb(n - c, k), math.comb(n, k)))
    chen = 1.0 - math.prod(1.0 - k / i for i in range(n - c + 1, n + 1))
    assert stats.pass_at_k(n, c, k) == exact != chen


@pytest.mark.parametrize("n,c,k", [(5, 3, 3), (5, 4, 2), (6, 4, 3)])
def test_pass_hat_k_is_the_exact_fraction_rounded_once_where_a_float_product_is_not(n, c, k):
    exact = float(Fraction(math.comb(c, k), math.comb(n, k)))
    assert stats.pass_hat_k(n, c, k) == exact != math.prod((c - i) / (n - i) for i in range(k))


@pytest.mark.parametrize("n,c,k,at,hat", [(5, 0, 3, 0.0, 0.0), (5, 5, 3, 1.0, 1.0), (3, 1, 2, 2 / 3, 0.0),
                                          (200, 3, 100, 0.8768844221105527, 0.0)])
def test_pass_at_k_and_pass_hat_k_at_the_edges_and_at_large_n(n, c, k, at, hat):
    assert (stats.pass_at_k(n, c, k), stats.pass_hat_k(n, c, k)) == (at, hat)


def test_pass_at_one_and_pass_hat_one_are_exactly_the_pass_rate():
    for n in range(1, 60):
        for c in range(n + 1):
            assert stats.pass_at_k(n, c, 1) == stats.pass_hat_k(n, c, 1) == c / n


@pytest.mark.parametrize("n,c,k", [(2, 1, 3), (2, 3, 1), (2, -1, 1), (2, 1, 0), (0, 0, 1)])
def test_pass_at_k_refuses_counts_no_task_has(n, c, k):
    with pytest.raises(ValueError):
        stats.pass_at_k(n, c, k)
    with pytest.raises(ValueError):
        stats.pass_hat_k(n, c, k)


@settings(max_examples=300, deadline=None)
@given(st.integers(1, 60).flatmap(lambda n: st.tuples(st.just(n), st.integers(0, n))))
def test_for_one_task_pass_at_k_rises_and_pass_hat_k_falls_with_k_around_its_pass_rate(counts):
    n, c = counts
    at = [stats.pass_at_k(n, c, k) for k in range(1, n + 1)]
    hat = [stats.pass_hat_k(n, c, k) for k in range(1, n + 1)]
    assert at == sorted(at) and hat == sorted(hat, reverse=True)
    assert all(a >= c / n >= h for a, h in zip(at, hat))


@settings(max_examples=200, deadline=None)
@given(st.lists(st.lists(st.booleans(), min_size=4, max_size=8), min_size=1, max_size=12), st.integers(1, 4))
def test_over_tasks_that_all_have_k_runs_pass_at_k_and_pass_hat_k_bracket_the_pass_rate(outcomes, k):
    values = stats.per_task_values([run for i, task in enumerate(outcomes) for run in passes(f"t{i}", *task)], "check")
    row, rate = stats.pass_row(values, k), stats.pass_rate(values)
    assert row.covered == len(outcomes) and row.left_out == 0
    assert row.pass_at.value >= rate.value >= row.pass_hat.value
    for estimate in (row.pass_at, row.pass_hat):
        assert estimate.lo is None or 0.0 <= estimate.lo <= estimate.value <= estimate.hi <= 1.0


def test_pass_at_one_is_the_pass_rate_even_for_one_task():
    for runs in (passes("a", True, False, False), passes("a", True, False) + passes("b", True, True, False)):
        values = stats.per_task_values(runs, "check")
        row = stats.pass_row(values, 1)
        assert row.pass_at == row.pass_hat == stats.pass_rate(values)
    one = stats.pass_row(stats.per_task_values(passes("a", True, False, False), "check"), 1)
    assert one.pass_at.basis is Basis.RUNS and one.pass_at.n == 3 and one.covered == 1


def test_a_task_with_fewer_runs_than_k_is_left_out_of_that_k_and_counted():
    runs = passes("a", True, False, False) + passes("b", False, False) + passes("c", True, True, True)
    runs += [RunValue("d", 1, RunState.UNGRADED, cause="infra_environment")] + passes("e", True, grade="other")
    values = stats.per_task_values(runs, "check")
    assert values.no_value == (("d", 1),) and values.tasks_without_grade == (("e", 1),)
    row = stats.pass_row(values, 3)
    assert (row.k, row.covered, row.left_out) == (3, 2, 1)
    assert row.pass_at.value == (1.0 + 1.0) / 2 and row.pass_hat.value == (0.0 + 1.0) / 2
    assert stats.pass_row(values, 2).left_out == 0


def test_a_k_no_task_reaches_gives_no_estimate():
    values = stats.per_task_values(passes("a", True, False), "check")
    row = stats.pass_row(values, 3)
    assert (row.pass_at, row.pass_hat, row.covered, row.left_out) == (None, None, 0, 1)
    with pytest.raises(ValueError, match="k must be at least 1"):
        stats.pass_row(values, 0)


def test_one_task_gives_one_value_above_k_of_one():
    row = stats.pass_row(stats.per_task_values(passes("a", True, False, False, True), "check"), 2)
    assert row.pass_at.value == 5 / 6 and row.pass_at.method is Method.NONE and row.pass_at.lo is None
    assert row.pass_at.basis is Basis.TASKS and row.pass_at.n == 1 and row.covered == 1


def test_every_task_at_a_pass_at_k_of_one_gets_wilson_over_the_task_count():
    values = stats.per_task_values([run for i in range(20) for run in passes(f"t{i}", True, False, False)], "check")
    row = stats.pass_row(values, 3)
    assert row.pass_at.value == 1.0 and row.pass_at.method is Method.WILSON and row.pass_at.basis is Basis.TASKS
    assert (row.pass_at.lo, row.pass_at.hi) == pytest.approx((0.8389, 1.0), abs=5e-5)
    assert row.pass_hat.value == 0.0 and (row.pass_hat.lo, row.pass_hat.hi) == pytest.approx((0.0, 0.1611), abs=5e-5)


def test_the_pass_curve_has_a_row_for_every_k_up_to_the_most_runs_a_task_has():
    values = stats.per_task_values(passes("a", True, False, False, False) + passes("b", True, True), "check")
    curve = stats.pass_curve(values)
    assert [row.k for row in curve] == [1, 2, 3, 4]
    assert [(row.covered, row.left_out) for row in curve] == [(2, 0), (2, 0), (1, 1), (1, 1)]
    assert [row.pass_at.value for row in curve] == [(0.25 + 1.0) / 2, (0.5 + 1.0) / 2, 0.75, 1.0]
    assert stats.pass_curve(stats.per_task_values([], "check")) == ()


def test_pass_at_k_follows_a_min_passing_score_override():
    runs = [graded("a", s, threshold=1.0) for s in (0.85, 0.85, 0.5)]
    stored = stats.pass_row(stats.per_task_values(runs, "check"), 2)
    overridden = stats.pass_row(stats.per_task_values(runs, "check", min_passing_score=0.8), 2)
    assert (stored.pass_at.value, stored.pass_hat.value) == (0.0, 0.0)
    assert (overridden.pass_at.value, overridden.pass_hat.value) == (1.0, 1 / 3)
