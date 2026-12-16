"""Writes variance_split_v1.json, the reference splits agent_env.eval.stats.variance_split is checked against: each
computed again here in exact fractions from the decomposition's definition, and, where every task has the same number
of runs, checked against the one-way ANOVA moment estimator (MS_between - MS_within) / n. Standard library only; run
this only to change the vectors, from the repository root:

    python tst/unit/eval/vectors/generate_variance_split.py
"""

import json
import math
import random
from fractions import Fraction
from pathlib import Path

OUT = Path(__file__).with_name("variance_split_v1.json")
DENOMINATOR = 20  # every value is a whole number of twentieths, so the fractions stay exact
MIN_TASKS = 20
SIDE_SHARE = Fraction(65, 100)


def variance(sample):
    mean = sum(sample, Fraction(0)) / len(sample)
    return sum(((x - mean) ** 2 for x in sample), Fraction(0)) / (len(sample) - 1)


def nearest(percent, step):
    """To the nearest step, halves up, exactly."""
    return math.floor(Fraction(percent) / step + Fraction(1, 2)) * step


def no_split(reason, tasks):
    sentences = {"too_few_tasks": f"Too few tasks to split the uncertainty ({tasks}; it needs {MIN_TASKS}).",
                 "no_repeated_runs": "Run each task at least twice to see how much of the uncertainty is run to run.",
                 "no_variance": "Every run scored the same, so there's no uncertainty to split."}
    return {"no_split": reason, "tasks": tasks, "sentence": sentences[reason]}


def split(samples):
    """The split by its definition, or why the rule gives none."""
    repeated = [s for s in samples if len(s) >= 2]
    if len(samples) < MIN_TASKS:
        return no_split("too_few_tasks", len(samples))
    if not repeated:
        return no_split("no_repeated_runs", len(samples))
    pooled = sum(((len(s) - 1) * variance(s) for s in repeated), Fraction(0)) / sum(len(s) - 1 for s in repeated)
    within = sum(((variance(s) if len(s) >= 2 else pooled) / len(s) for s in samples), Fraction(0)) / len(samples)
    means = [sum(s, Fraction(0)) / len(s) for s in samples]
    between = variance(means) - within
    if len({len(s) for s in samples}) == 1:
        n = len(samples[0])
        ms_within = sum((variance(s) for s in samples), Fraction(0)) / len(samples)
        ms_between = n * variance(means)
        assert between == (ms_between - ms_within) / n, "the definition and ANOVA's moment estimator disagree"
    task_part = max(between, Fraction(0))
    if task_part + within == 0:
        return no_split("no_variance", len(samples))
    task_share = task_part / (task_part + within)
    run_share = 1 - task_share
    clamped = between <= 0
    if clamped or nearest(run_share * 100, 5) == 100:
        advice, lead = "nearly_all_run_to_run", "Nearly all of the uncertainty is run to run."
    elif nearest(task_share * 100, 5) == 100:
        advice, lead = "nearly_all_task_to_task", "Nearly all of the uncertainty is task to task."
    elif task_share >= SIDE_SHARE:
        advice, lead = "task_to_task", f"About {nearest(task_share * 100, 5)}% of the uncertainty is task to task."
    elif run_share >= SIDE_SHARE:
        advice, lead = "run_to_run", f"About {nearest(run_share * 100, 5)}% of the uncertainty is run to run."
    else:
        advice, lead = "about_even", "The uncertainty splits about evenly between task to task and run to run."
    more_runs = 1 - math.sqrt(1 - float(run_share) / 2)
    sentence = (f"{lead} Doubling the tasks would narrow the 95% interval by {nearest((1 - 1 / math.sqrt(2)) * 100, 1)}%, "
                f"doubling the runs per task by {nearest(more_runs * 100, 1)}%.")
    return {"task_share": float(task_share), "clamped": clamped, "advice": advice, "sentence": sentence}


def case(rng, tasks, runs, spread, of="mean", centre=None):
    samples = []
    for _ in range(tasks):
        centre_here = centre if centre is not None else rng.randint(spread, DENOMINATOR - spread)
        n = runs() if callable(runs) else runs
        if of == "pass_rate":
            p = centre_here / DENOMINATOR
            samples.append([1 if rng.random() < p else 0 for _ in range(n)])
        else:
            samples.append([min(DENOMINATOR, max(0, centre_here + rng.randint(-spread, spread))) for _ in range(n)])
    scale = 1 if of == "pass_rate" else DENOMINATOR
    exact = [[Fraction(x, scale) for x in s] for s in samples]
    return {"of": of, "denominator": scale, "samples": samples, "split": split(exact)}


def main():
    rng = random.Random(6002)
    cases = []
    for tasks in (20, 25, 40, 60):
        for spread in (1, 3, 6):
            cases.append(case(rng, tasks, 3, spread))
            cases.append(case(rng, tasks, lambda: rng.randint(1, 5), spread))
    cases += [case(rng, tasks, lambda: rng.randint(1, 6), 4, of="pass_rate") for tasks in (20, 30, 50)]
    cases += [case(rng, tasks, 4, 8, centre=10) for tasks in (20, 25, 30, 35, 40, 45, 50, 55)]
    cases += [case(rng, 19, 3, 3), case(rng, 30, 1, 3), {"of": "mean", "denominator": DENOMINATOR,
                                                         "samples": [[20, 20]] * 25,
                                                         "split": no_split("no_variance", 25)}]
    kinds = {c["split"].get("advice") or c["split"]["no_split"] for c in cases}
    assert {"too_few_tasks", "no_repeated_runs", "no_variance", "task_to_task", "run_to_run", "nearly_all_run_to_run",
            "about_even"} <= kinds, kinds
    assert any(c["split"].get("clamped") for c in cases)
    OUT.write_text(json.dumps({"cases": cases}, separators=(",", ":")) + "\n")
    print(f"wrote {len(cases)} cases to {OUT}: {sorted(map(str, kinds))}")


if __name__ == "__main__":
    main()
