"""A cell's latency: its p50, p95 and p99, each with a 95% bootstrap confidence interval."""
from __future__ import annotations

import random
import statistics

PERCENTILES = (50, 95, 99)


def summary(samples: list[float], *, resamples: int = 1000, seed: int = 0) -> dict:
    """``samples``' count and percentiles, each ``{"value", "ci"}``; the interval is the middle 95% of the percentile
    over ``resamples`` resamples with replacement, seeded so a summary of the same samples is the same."""
    if len(samples) < 2:
        raise ValueError(f"a summary needs at least two samples, got {len(samples)}")
    rng = random.Random(seed)
    resampled = [_percentiles(rng.choices(samples, k=len(samples))) for _ in range(resamples)]
    summary: dict = {"n": len(samples)}
    for i, (p, value) in enumerate(zip(PERCENTILES, _percentiles(samples))):
        bounds = statistics.quantiles([row[i] for row in resampled], n=40, method="inclusive")
        summary[f"p{p}"] = {"value": value, "ci": [bounds[0], bounds[-1]]}
    return summary


def _percentiles(samples: list[float]) -> list[float]:
    cuts = statistics.quantiles(samples, n=100, method="inclusive")
    return [cuts[p - 1] for p in PERCENTILES]
