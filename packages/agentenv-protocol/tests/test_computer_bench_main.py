"""The command: each cell's percentiles printed with their confidence intervals, beside its error counts."""
from __future__ import annotations

import pytest

pytest.importorskip("mcp")

from agentenv_protocol.computer.bench import __main__ as bench  # noqa: E402


def test_each_percentile_is_printed_with_its_interval(monkeypatch, capsys):
    rows = [{"cell": "path", "trial": i, "ms": float(i + 1)} for i in range(10)]

    async def fake_bench(*args):
        return rows

    monkeypatch.setattr(bench, "_bench", fake_bench)
    assert bench.main(["http://driver"]) == 0
    line = capsys.readouterr().out.strip()
    assert line.startswith("path: n=10  p50 5.5 ms [")
    assert line.count("ms [") == 3 and "driver errors 0, harness errors 0" in line
