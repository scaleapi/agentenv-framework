"""``python -m agentenv_protocol.computer.bench <driver url>``: time a running driver's cells, write each trial as a
JSON line to ``--out`` and print each cell's percentiles. ``--token`` is its control token, by default
``CONTROL_TOKEN_ENV``'s."""
from __future__ import annotations

import argparse
import asyncio
import json
import os
import sys
from pathlib import Path

from ...types import CONTROL_TOKEN_ENV
from ..conformance.client import Driver
from .run import summaries, trials


async def _bench(url: str, count: int, warmup: int, timeout_s: float, token: str | None) -> list[dict]:
    driver = await Driver.connect(url, timeout_s, token)
    async with driver.session() as session:
        return await trials(session, count, warmup, timeout_s)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m agentenv_protocol.computer.bench",
                                     description="Time a running computer driver's actions.")
    parser.add_argument("url", help="where the driver serves its card, such as http://localhost:18765")
    parser.add_argument("--trials", type=int, default=200, help="timed trials per cell")
    parser.add_argument("--warmup", type=int, default=10, help="untimed rounds before them")
    parser.add_argument("--out", type=Path, help="write each trial here as a JSON line")
    parser.add_argument("--timeout", type=float, default=60, help="seconds for each call")
    parser.add_argument("--token", default=os.environ.get(CONTROL_TOKEN_ENV),
                        help=f"the driver's control token, if it was given one (default: ${CONTROL_TOKEN_ENV})")
    args = parser.parse_args(argv)
    try:
        rows = asyncio.run(_bench(args.url, args.trials, args.warmup, args.timeout, args.token))
    except Exception as e:
        print(f"couldn't bench {args.url}: {type(e).__name__}: {e}", file=sys.stderr)
        return 2
    if args.out:
        args.out.write_text("".join(json.dumps(row) + "\n" for row in rows))
    for name, cell in summaries(rows).items():
        percentiles = "  ".join(f"{p} {cell[p]['value']:.1f} ms [{cell[p]['ci'][0]:.1f}–{cell[p]['ci'][1]:.1f}]"
                                for p in ("p50", "p95", "p99") if p in cell)
        print(f"{name}: n={cell['n']}  {percentiles}  driver errors {cell['driver_errors']}, "
              f"harness errors {cell['harness_errors']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
