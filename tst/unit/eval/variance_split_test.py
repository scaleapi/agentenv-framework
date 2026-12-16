"""How an eval's uncertainty splits between task to task and run to run (stats.variance_split)."""
import json
import math
import random
from pathlib import Path

import pytest

from agent_env.eval import stats
from agent_env.eval.stats import Counts, PerTaskValues, SplitAdvice, SplitOf, TaskValues, variance_split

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
                              "interval by 29%, doubling the runs per task by 6%.")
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
                                  f"tasks would narrow the interval by 29%, doubling the runs per task by "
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


def test_no_split_below_twenty_graded_tasks_for_one_task_without_repeated_runs_or_without_variance():
    assert variance_split(paired(19, 0.1, 0.05)) is None and variance_split(paired(20, 0.1, 0.05)) is not None
    assert variance_split(values([[0.1, 0.5, 0.9] * 10])) is None
    assert variance_split(values([[0.1 * (i % 10)] for i in range(40)])) is None
    assert variance_split(values([[1.0, 1.0]] * 30)) is None


def test_the_pass_rate_splits_its_own_passes_and_a_single_run_task_takes_the_pooled_variance():
    passes = [(True, False)] * 10 + [(True, True)] * 10 + [(False, False)] * 10 + [(False,)] * 5
    scores = [[1.0, 1.0]] * 30 + [[1.0]] * 5
    split = variance_split(values(scores, passes=passes), SplitOf.PASS_RATE)
    pooled = 10 * 0.5 / 30
    within = (10 * 0.5 / 2 + 5 * pooled / 1) / 35
    between = stats._variance([0.5] * 10 + [1.0] * 10 + [0.0] * 15) - within
    assert between > 0 and not split.clamped
    assert math.isclose(split.task_share, between / (between + within))
    assert variance_split(values(scores, passes=passes)) is None


def test_each_split_matches_its_exact_reference():
    """vectors/variance_split_v1.json: each case computed again in exact fractions from the definition, and checked there
    against ANOVA's moment estimator where every task has the same number of runs."""
    assert len(VECTORS) >= 30 and any(c["split"] and c["split"]["clamped"] for c in VECTORS)
    for case in VECTORS:
        samples = [[x / case["denominator"] for x in sample] for sample in case["samples"]]
        of = SplitOf(case["of"])
        got = variance_split(values(samples, passes=[[x == 1 for x in s] for s in samples]), of)
        want = case["split"]
        if want is None:
            assert got is None, case["samples"][:2]
            continue
        assert math.isclose(got.task_share, want["task_share"], abs_tol=1e-12), (got, want)
        assert (got.clamped, str(got.advice), got.sentence) == (want["clamped"], want["advice"], want["sentence"])

