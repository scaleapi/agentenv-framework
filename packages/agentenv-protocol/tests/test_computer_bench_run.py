"""The trials: every cell timed the asked number of times after its warm-up, the screenshot's payload bytes kept, a
driver's error counted as the driver's and an exception as the harness's, and the summaries over the rest."""
from __future__ import annotations

import asyncio

import pytest

pytest.importorskip("mcp.server.fastmcp")
pytest.importorskip("PIL")

from computer_fake import FakeDriver, FakeScreen, mcp_session  # noqa: E402

from agentenv_protocol.computer import TOOL_PREFIX_ENV, capture  # noqa: E402
from agentenv_protocol.computer.bench import run  # noqa: E402
from agentenv_protocol.computer.errors import Unsupported  # noqa: E402


@pytest.mark.asyncio
async def test_each_cell_is_timed_after_its_warmup_and_a_screenshot_keeps_its_bytes():
    async with mcp_session(FakeDriver(FakeScreen(64, 40))) as session:
        rows = await run.trials(session, 3, warmup=2)
    assert [(row["cell"], row["trial"]) for row in rows] == [
        (cell, trial) for trial in range(3) for cell in ("path", "screenshot")]
    assert all(row["ms"] > 0 and "error" not in row for row in rows)
    assert all(row["bytes"] > 0 for row in rows if row["cell"] == "screenshot")
    cells = run.summaries(rows)
    assert cells["screenshot"]["n"] == 3 and cells["screenshot"]["p50"]["value"] > 0


@pytest.mark.asyncio
async def test_a_prefix_holding_computer_still_finds_the_screenshot(monkeypatch):
    monkeypatch.setenv(TOOL_PREFIX_ENV, "computer_")
    async with mcp_session(FakeDriver(FakeScreen(64, 40))) as session:
        assert "computer_computer_screenshot" in {tool.name for tool in (await session.list_tools()).tools}
        rows = await run.trials(session, 2, warmup=0)
    assert all("error" not in row for row in rows)


@pytest.mark.asyncio
async def test_a_drivers_error_is_the_drivers_and_an_exception_the_harnesss(monkeypatch):
    class Failing(FakeDriver):
        @capture
        async def grab(self):
            raise Unsupported("no screen")

    async def broken(session, tools):
        raise ConnectionError("lost it")

    monkeypatch.setitem(run.CELLS, "path", broken)
    async with mcp_session(Failing()) as session:
        rows = await run.trials(session, 2, warmup=0)
    cells = run.summaries(rows)
    assert (cells["screenshot"]["driver_errors"], cells["screenshot"]["harness_errors"]) == (2, 0)
    assert (cells["path"]["driver_errors"], cells["path"]["harness_errors"]) == (0, 2)
    assert cells["path"]["n"] == 0 and "ConnectionError: lost it" in rows[0]["detail"]


@pytest.mark.asyncio
async def test_a_call_past_the_timeout_is_abandoned_as_the_harnesss_error(monkeypatch):
    async def stalled(session, tools):
        await asyncio.sleep(60)
        return {}

    monkeypatch.setitem(run.CELLS, "path", stalled)
    async with mcp_session(FakeDriver(FakeScreen(64, 40))) as session:
        rows = await asyncio.wait_for(run.trials(session, 2, warmup=1, timeout_s=0.05), 10)
    stalled_rows = [row for row in rows if row["cell"] == "path"]
    assert [row["error"] for row in stalled_rows] == ["harness", "harness"]
    assert all(row["ms"] < 1000 and "TimeoutError" in row["detail"] for row in stalled_rows)
    assert all("error" not in row for row in rows if row["cell"] == "screenshot")
