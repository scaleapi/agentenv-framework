"""A cell's summary: its percentiles as statistics computes them, each inside a bootstrap interval that is the same for
the same samples and narrows to the value when every sample agrees."""
from __future__ import annotations

import pytest

from agentenv_protocol.computer.bench.stats import summary


def test_the_percentiles_are_the_samples_inclusive_quantiles():
    cell = summary([float(ms) for ms in range(1, 101)])
    assert cell["n"] == 100
    assert (cell["p50"]["value"], cell["p95"]["value"], cell["p99"]["value"]) == pytest.approx((50.5, 95.05, 99.01))


def test_each_interval_holds_its_value_and_is_the_same_for_the_same_samples():
    samples = [10.0 + (i * 7919 % 97) / 10 for i in range(200)]
    cell = summary(samples)
    for p in ("p50", "p95", "p99"):
        low, high = cell[p]["ci"]
        assert low <= cell[p]["value"] <= high
    assert summary(samples) == cell


def test_samples_that_all_agree_have_no_spread():
    assert summary([42.0] * 10)["p99"] == {"value": 42.0, "ci": [42.0, 42.0]}


def test_a_single_sample_is_refused():
    with pytest.raises(ValueError, match="at least two samples, got 1"):
        summary([1.0])
