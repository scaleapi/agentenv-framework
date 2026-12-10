"""The trials: each cell timed on the host's monotonic clock, the cells interleaved so drift hits them alike, the
warm-up trials dropped. A tool that answers an error is the driver's; an exception is the harness's own, kept apart
so it never counts against the driver."""
from __future__ import annotations

import asyncio
import time
from collections.abc import Awaitable, Callable

from mcp import ClientSession

from ..results import IMAGE_BYTES_META
from ..tools import COMPUTER_TOOLS
from .stats import summary

Cell = Callable[[ClientSession, dict], Awaitable[dict]]


async def _path(session: ClientSession, tools: dict) -> dict:
    await session.send_ping()
    return {}


async def _screenshot(session: ClientSession, tools: dict) -> dict:
    result = await session.call_tool(tools["computer_screenshot"], {})
    if result.isError:
        return {"error": "driver"}
    return {"bytes": (result.meta or {}).get(IMAGE_BYTES_META)}


#: The cells by name: ``path`` a no-op round trip, the cost of reaching the driver at all.
CELLS: dict[str, Cell] = {"path": _path, "screenshot": _screenshot}


async def trials(session: ClientSession, count: int, warmup: int = 10, timeout_s: float | None = None) -> list[dict]:
    """``count`` timed rows per cell, after ``warmup`` untimed rounds of every cell. A call that outlasts
    ``timeout_s`` is abandoned and counted as the harness's error."""
    # Matched on the name's end: a tool prefix may itself hold ``computer_``, as in ``computer_computer_screenshot``.
    tools = {own: tool.name for tool in (await session.list_tools()).tools
             for own in COMPUTER_TOOLS if tool.name.endswith(own)}
    rows = []
    for trial in range(-warmup, count):
        for name, cell in CELLS.items():
            start = time.perf_counter()
            try:
                row = await asyncio.wait_for(cell(session, tools), timeout_s)
            except asyncio.TimeoutError:  # the builtin only from 3.11; this package still supports 3.10
                row = {"error": "harness", "detail": f"TimeoutError: no answer within {timeout_s} s"}
            except Exception as e:
                row = {"error": "harness", "detail": f"{type(e).__name__}: {e}"}
            if trial >= 0:
                rows.append({"cell": name, "trial": trial, "ms": (time.perf_counter() - start) * 1000, **row})
    return rows


def summaries(rows: list[dict]) -> dict[str, dict]:
    """Each cell's summary over its rows that didn't fail, and how many failed, the driver's and the harness's."""
    cells: dict[str, dict] = {}
    for name in dict.fromkeys(row["cell"] for row in rows):
        mine = [row for row in rows if row["cell"] == name]
        timed = [row["ms"] for row in mine if "error" not in row]
        cells[name] = {**(summary(timed) if len(timed) >= 2 else {"n": len(timed)}),
                       "driver_errors": sum(row.get("error") == "driver" for row in mine),
                       "harness_errors": sum(row.get("error") == "harness" for row in mine)}
    return cells
