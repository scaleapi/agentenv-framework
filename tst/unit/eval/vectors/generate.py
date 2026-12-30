"""Writes stats_v1.json, the reference values agent_env.eval.stats is checked against, from scipy and Inspect. CI runs
the checks without either; run this only to change the vectors, from the repository root:

    uv run --no-project --python 3.12 --with scipy==1.18.1 --with inspect-ai==0.3.288 \\
        python tst/unit/eval/vectors/generate.py
"""

import json
import math
import random
from fractions import Fraction
from importlib.metadata import version
from itertools import combinations
from pathlib import Path

from inspect_ai.scorer import SampleScore, Score, ci, ci_wilson, mean_score, pass_at, pass_k
from scipy import stats

OUT = Path(__file__).with_name("stats_v1.json")

T_PS = (0.8, 0.9, 0.95, 0.975, 0.99, 0.995, 0.999, 0.9999, 0.999999, 0.9999999)
T_PS_LOWER = (1e-12, 1e-9, 1e-6, 1e-4, 0.025, 0.2, 0.49)
T_DFS = [*range(1, 301), 400, 499, 500, 501, 750, 1000, 2000, 5000, 9999, 10_000, 100_000, 1_000_000, 100_000_000]
T_DFS_SPARSE = [*range(1, 31), 50, 100, 200, 499, 500, 1000, 5000, 9999, 10_000, 100_000, 100_000_000]


def t_quantiles():
    rows = []
    for p in T_PS:
        dfs = T_DFS if p in (0.8, 0.975) else T_DFS_SPARSE
        rows += [[p, df, float(stats.t.ppf(p, df))] for df in dfs]
    rows += [[p, df, float(stats.t.ppf(p, df))] for p in T_PS_LOWER for df in T_DFS_SPARSE]
    return rows


def wilson_intervals():
    cases = [(k, n) for n in range(1, 41) for k in range(n + 1)] + [(k, n) for n in (100, 200, 500) for k in (0, 1, n // 2, n - 1, n)]
    rows = []
    for k, n in cases:
        interval = stats.binomtest(k, n).proportion_ci(0.95, method="wilson")
        inspect = ci_wilson()([_sample(1.0, i) for i in range(k)] + [_sample(0.0, k + i) for i in range(n - k)])
        assert abs(inspect["lower"] - interval.low) < 1e-12 and abs(inspect["upper"] - interval.high) < 1e-12, (k, n)
        rows.append([k, n, float(interval.low), float(interval.high)])
    return rows


def task_intervals():
    """Per-task means that are fractional and spread out, so the t interval applies unclipped, against scipy's and
    Inspect's t interval over one value per task."""
    rng = random.Random(5998)
    rows = []
    for tasks in (2, 3, 5, 10, 20, 50, 200):
        for _ in range(4):
            values, interval = _unclipped(lambda: [round(rng.uniform(0.3, 0.7), 6) for _ in range(tasks)])
            samples = [_sample(v, i) for i, v in enumerate(values)]
            inspect = ci()(samples)
            assert abs(inspect["lower"] - interval.low) < 1e-12 and abs(inspect["upper"] - interval.high) < 1e-12
            rows.append({"values": values, "lo": float(interval.low), "hi": float(interval.high)})
    return rows


def run_level_intervals():
    """Runs per task from 1 to 10, reduced per task by Inspect's epoch mean before its t interval, so a task's run
    count never weighs in the mean."""
    rng = random.Random(15998)
    rows = []
    for tasks in (3, 8, 30):
        for _ in range(3):
            runs, interval = _unclipped(
                lambda: [[round(rng.uniform(0.1, 0.9), 6) for _ in range(rng.choice((1, 2, 3, 10)))] for _ in range(tasks)],
                lambda runs: [sum(task) / len(task) for task in runs],
            )
            inspect = ci()([_reduced(task, i) for i, task in enumerate(runs)])
            assert abs(inspect["lower"] - interval.low) < 1e-12 and abs(inspect["upper"] - interval.high) < 1e-12
            rows.append({"runs": runs, "lo": float(inspect["lower"]), "hi": float(inspect["upper"])})
    return rows


def pass_estimates():
    """pass@k and pass^k as exact fractions rounded once, for every count up to 12 runs and a spread of larger ones,
    each checked against Inspect's `pass_at` and `pass_k` reducers over the task's epochs, against Chen et al.'s
    floating-point product, and up to 10 runs against every draw of k runs. Inspect gives NaN for more draws than
    epochs, where agentenv leaves the task out of that k's row; checked so the two stay counterparts."""
    cases = [(n, c, k) for n in range(1, 13) for c in range(n + 1) for k in range(1, n + 1)]
    for n in (20, 50, 100, 200, 1000):
        cases += sorted({(n, c, k) for c in (0, 1, n // 4, n // 2, n - 1, n) for k in (1, 2, 5, 10, n // 2, n)})
    cases.append((200, 3, 100))
    rows = []
    for n, c, k in cases:
        at = 1 - Fraction(math.comb(n - c, k), math.comb(n, k))
        hat = Fraction(math.comb(c, k), math.comb(n, k))
        epochs = [Score(value=1.0)] * c + [Score(value=0.0)] * (n - c)
        assert abs(pass_at(k)(epochs).value - float(at)) < 1e-12, (n, c, k)
        assert pass_k(k)(epochs).value == float(hat), (n, c, k)
        assert abs(_chen(n, c, k) - float(at)) < 1e-12, (n, c, k)
        if n <= 10:
            draws = list(combinations([True] * c + [False] * (n - c), k))
            assert at == Fraction(sum(any(d) for d in draws), len(draws)), (n, c, k)
            assert hat == Fraction(sum(all(d) for d in draws), len(draws)), (n, c, k)
        assert math.isnan(pass_at(n + 1)(epochs).value) and math.isnan(pass_k(n + 1)(epochs).value)
        rows.append([n, c, k, float(at), float(hat)])
    return rows


def _chen(n, c, k):
    """Chen et al.'s numerically stable pass@k, as their paper and Inspect compute it."""
    return 1.0 if n - c < k else 1.0 - math.prod(1.0 - k / i for i in range(n - c + 1, n + 1))


def _unclipped(draw, means=lambda values: values):
    """Draws until scipy's t interval over the means lies inside (0, 1), where agentenv clips nothing."""
    while True:
        drawn = draw()
        interval = stats.ttest_1samp(means(drawn), 0.0).confidence_interval(0.95)
        if 0.0 < interval.low and interval.high < 1.0:
            return drawn, interval


def _sample(value, sample_id):
    return SampleScore(score=Score(value=value), sample_id=sample_id)


def _reduced(values, sample_id):
    return SampleScore(score=mean_score()([Score(value=v) for v in values]), sample_id=sample_id)


def main():
    vectors = {
        "generated_with": {"scipy": version("scipy"), "inspect-ai": version("inspect-ai")},
        "t_quantile": t_quantiles(),
        "wilson": wilson_intervals(),
        "task_interval": task_intervals(),
        "run_level_interval": run_level_intervals(),
        "pass": pass_estimates(),
    }
    _write(vectors)


def _write(vectors):
    """One row per line, so a regeneration diffs row by row."""
    parts = []
    for key, value in vectors.items():
        if isinstance(value, list):
            body = "[\n" + ",\n".join(f"  {json.dumps(row)}" for row in value) + "\n ]"
        else:
            body = json.dumps(value)
        parts.append(f" {json.dumps(key)}: {body}")
    OUT.write_text("{\n" + ",\n".join(parts) + "\n}\n")


if __name__ == "__main__":
    main()
