"""How an eval's uncertainty splits between task to task and run to run (stats.variance_split)."""
import json
import math
import random
from pathlib import Path

import pytest

from agent_env.eval import stats
from agent_env.eval.stats import (Basis, Counts, Estimate, Method, NoSplit, NoSplitReason, PerTaskValues, SplitAdvice,
                                  SplitOf, TaskValues, VarianceSplit, variance_split)

REPLICATES, TASKS = 200, 200
# Values are drawn at this scale around 0.5 so they stay in [0, 1]; a split doesn't change when every value is scaled.
SCALE = 0.2
VECTORS = json.loads((Path(__file__).parent / "vectors" / "variance_split_v1.json").read_text())["cases"]


def values(samples, passes=None):
    tasks = tuple(TaskValues(f"t{i:03d}", 1, tuple(sorted(sample)),
                             tuple(passes[i]) if passes else tuple(x >= 0.5 for x in sample))
                  for i, sample in enumerate(samples))
    return PerTaskValues(tasks, Counts(), (), ())


def paired(tasks, spread, offset):
    """``tasks`` tasks whose means alternate ``spread`` either side of 0.5, each with two runs ``offset`` either side of
    its mean: the run-to-run part is offset^2 and the task-to-task part tasks * spread^2 / (tasks - 1) - offset^2."""
    return values([(0.5 + sign * spread - offset, 0.5 + sign * spread + offset)
                   for sign in (1 if i % 2 else -1 for i in range(tasks))])


def offset_for(task_share, tasks=20, spread=0.1):
    return spread * math.sqrt((1 - task_share) * tasks / (tasks - 1))


@pytest.mark.parametrize("scenario", ["equal runs", "mixed runs", "runs tracking each task's variance"])
def test_seeded_slots_recover_the_run_share_within_two_points(scenario):
    """At T = 200 the mean estimate over 200 seeded replicates sits within 0.02 of the true run share, sigma_b clearly
    above 0, whether every task has 3 runs, 1 to 6 runs, or more runs where its runs vary more."""
    sigma_b, estimates, truths = 0.1, [], []
    for seed in range(REPLICATES):
        rng = random.Random(f"{scenario}-{seed}")
        samples, within = [], []
        for _ in range(TASKS):
            sigma_w = 0.15 if scenario == "equal runs" else rng.uniform(0.05, 0.25)
            n = {"equal runs": 3, "mixed runs": rng.randint(1, 6)}.get(scenario, 2 + int(sigma_w * 20))
            mean = rng.gauss(0.5, sigma_b * SCALE)
            samples.append([rng.gauss(mean, sigma_w * SCALE) for _ in range(n)])
            within.append(sigma_w ** 2 / n)
        true_within = math.fsum(within) / TASKS
        truths.append(true_within / (true_within + sigma_b ** 2))
        estimates.append(variance_split(values(samples)).run_share)
    assert abs(math.fsum(estimates) / REPLICATES - math.fsum(truths) / REPLICATES) < 0.02


def test_shares_sum_to_one_and_the_sentence_rounds_the_larger_to_the_nearest_five():
    split = variance_split(paired(20, 0.1, offset_for(0.776)))
    assert math.isclose(split.task_share, 0.776) and split.task_share + split.run_share == 1.0
    assert not split.clamped and split.advice is SplitAdvice.TASK_TO_TASK
    assert split.sentence == ("About 80% of the uncertainty is task to task. Doubling the tasks would narrow the "
                              "95% interval by 29%, doubling the runs per task by 6%.")
    assert math.isclose(split.more_tasks, 1 - 1 / math.sqrt(2))
    assert math.isclose(split.more_runs, 1 - math.sqrt(1 - split.run_share / 2))


def test_a_side_is_named_only_from_65_percent_and_a_closer_split_reads_about_even():
    tasks, runs, even_task, even_run = (variance_split(paired(20, 0.1, offset_for(share)))
                                        for share in (0.66, 0.34, 0.64, 0.36))
    assert tasks.advice is SplitAdvice.TASK_TO_TASK and tasks.sentence.startswith("About 65% of the uncertainty is task to task.")
    assert runs.advice is SplitAdvice.RUN_TO_RUN and runs.sentence.startswith("About 65% of the uncertainty is run to run.")
    for split in (even_task, even_run):
        assert split.advice is SplitAdvice.ABOUT_EVEN
        assert split.sentence == ("The uncertainty splits about evenly between task to task and run to run. Doubling the "
                                  f"tasks would narrow the 95% interval by 29%, doubling the runs per task by "
                                  f"{stats._nearest(split.more_runs * 100, 1)}%.")
    assert stats.SPLIT_SIDE_SHARE == 0.65


def test_values_that_arent_finite_or_in_unit_range_are_refused():
    for bad in (float("nan"), float("inf"), -0.1, 1.5):
        with pytest.raises(ValueError, match="finite and in \\[0, 1\\]"):
            variance_split(values([[0.5, bad]] + [[0.5, 0.6]] * 20))


def test_a_clamped_split_reads_nearly_all_run_to_run_never_one_hundred_percent():
    split = variance_split(paired(20, 0.1, 0.2))
    assert split.clamped and (split.task_share, split.run_share) == (0.0, 1.0)
    assert split.advice is SplitAdvice.NEARLY_ALL_RUN_TO_RUN
    assert split.sentence.startswith("Nearly all of the uncertainty is run to run.") and "100%" not in split.sentence
    nearly = variance_split(paired(20, 0.1, offset_for(0.99)))
    assert not nearly.clamped and nearly.advice is SplitAdvice.NEARLY_ALL_TASK_TO_TASK
    assert nearly.sentence.startswith("Nearly all of the uncertainty is task to task.")


def test_no_split_says_why_and_what_would_give_one():
    assert variance_split(paired(19, 0.1, 0.05)) == NoSplit(SplitOf.MEAN, NoSplitReason.TOO_FEW_TASKS, 19)
    assert isinstance(variance_split(paired(20, 0.1, 0.05)), VarianceSplit)
    assert variance_split(values([[0.1, 0.5, 0.9] * 10])) == NoSplit(SplitOf.MEAN, NoSplitReason.TOO_FEW_TASKS, 1)
    assert variance_split(values([[0.1 * (i % 10)] for i in range(40)])) == NoSplit(SplitOf.MEAN, NoSplitReason.NO_REPEATED_RUNS, 40)
    assert variance_split(values([[1.0, 1.0]] * 30)) == NoSplit(SplitOf.MEAN, NoSplitReason.NO_VARIANCE, 30)
    assert [NoSplit(SplitOf.MEAN, reason, 12).sentence for reason in NoSplitReason] == [
        "Too few tasks to split the uncertainty (12; it needs 20).",
        "Run each task at least twice to see how much of the uncertainty is run to run.",
        "Every run scored the same, so there's no uncertainty to split."]


def test_for_its_estimate_the_advice_says_how_wide_the_interval_would_be_with_twice_the_tasks_or_runs():
    split = VarianceSplit(SplitOf.MEAN, 0.26, 0.74, False, SplitAdvice.RUN_TO_RUN, 1 - 1 / math.sqrt(2), 1 - math.sqrt(1 - 0.74 / 2))
    estimate = Estimate(0.62, 0.539, 0.701, Method.T, Basis.TASKS, 40)
    assert split.sentence_for(estimate) == (
        "62% ± 8.1 (95% interval). About 75% of the uncertainty is run to run: twice the tasks would make it about "
        "± 5.7, twice the runs per task about ± 6.4.")
    even = VarianceSplit(SplitOf.MEAN, 0.5, 0.5, False, SplitAdvice.ABOUT_EVEN, split.more_tasks, 1 - math.sqrt(0.75))
    assert even.sentence_for(estimate).startswith(
        "62% ± 8.1 (95% interval). The uncertainty splits about evenly between task to task and run to run: twice")
    assert split.sentence_for(Estimate(0.62, None, None, Method.NONE, Basis.TASKS, 1)) == split.sentence


def test_a_t_interval_cut_at_one_narrows_its_whole_width_then_is_cut_again():
    """95% with a t interval of 88-100% (its uncut side 7 points): twice the tasks gives 95 ± 4.95, cut to 90.1-99.9%."""
    split = VarianceSplit(SplitOf.MEAN, 0.8, 0.2, False, SplitAdvice.TASK_TO_TASK, 1 - 1 / math.sqrt(2),
                          1 - math.sqrt(0.9))
    assert split.sentence_for(Estimate(0.95, 0.88, 1.0, Method.T, Basis.TASKS, 25)) == (
        "95% (95% interval 88.0–100.0%). About 80% of the uncertainty is task to task: twice the tasks would make it "
        "about 90.1–99.9%, twice the runs per task about 88.4–100.0%.")


def test_an_interval_uneven_about_its_value_reads_as_its_bounds_each_side_narrowed_on_its_own():
    """19 tasks failing both runs and one passing both: a 5% mean with Wilson's 0.9-23.6%, never ± a width below 0."""
    tasks = [[0.0, 0.0]] * 19 + [[1.0, 1.0]]
    split = variance_split(values(tasks))
    estimate = stats.mean_over_tasks(values(tasks))
    assert estimate.method is Method.WILSON and split.advice is SplitAdvice.NEARLY_ALL_TASK_TO_TASK
    assert split.sentence_for(estimate) == (
        "5% (95% interval 0.9–23.6%). Nearly all of the uncertainty is task to task: twice the tasks would make it "
        "about 2.1–18.2%, twice the runs per task about 0.9–23.6%.")


def test_the_pass_rate_splits_its_own_passes_and_a_single_run_task_takes_the_pooled_variance():
    passes = [(True, False)] * 10 + [(True, True)] * 10 + [(False, False)] * 10 + [(False,)] * 5
    scores = [[1.0, 1.0]] * 30 + [[1.0]] * 5
    split = variance_split(values(scores, passes=passes), SplitOf.PASS_RATE)
    pooled = 10 * 0.5 / 30
    within = (10 * 0.5 / 2 + 5 * pooled / 1) / 35
    between = stats._variance([0.5] * 10 + [1.0] * 10 + [0.0] * 15) - within
    assert between > 0 and not split.clamped
    assert math.isclose(split.task_share, between / (between + within))
    assert variance_split(values(scores, passes=passes)) == NoSplit(SplitOf.MEAN, NoSplitReason.NO_VARIANCE, 35)
    assert split.of is SplitOf.PASS_RATE


def test_each_split_matches_its_exact_reference():
    """vectors/variance_split_v1.json: each case computed again in exact fractions from the definition, and checked there
    against ANOVA's moment estimator where every task has the same number of runs."""
    assert len(VECTORS) >= 30 and any(c["split"].get("clamped") for c in VECTORS)
    for case in VECTORS:
        samples = [[x / case["denominator"] for x in sample] for sample in case["samples"]]
        of = SplitOf(case["of"])
        got = variance_split(values(samples, passes=[[x == 1 for x in s] for s in samples]), of)
        want = case["split"]
        if "no_split" in want:
            assert got == NoSplit(of, NoSplitReason(want["no_split"]), want["tasks"]), case["samples"][:2]
            assert got.sentence == want["sentence"]
            continue
        assert math.isclose(got.task_share, want["task_share"], abs_tol=1e-12), (got, want)
        assert (got.clamped, str(got.advice), got.sentence) == (want["clamped"], want["advice"], want["sentence"])

