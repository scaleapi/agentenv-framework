"""Whether code keeps the event loop free while it writes: ``LoopTurns.hold`` makes each write wait until a coroutine
on the loop (``turning``) has turned since, so a write made on the loop itself waits out ``patience`` and counts as
stalled, and every write after it goes through at once."""

from __future__ import annotations

import asyncio
import threading
from collections.abc import Callable
from typing import Any


class LoopTurns:
    def __init__(self, patience: float = 5.0) -> None:
        self.patience = patience
        self.turns = self.writes = self.stalled = 0
        self.writing = threading.Event()
        self._turned = threading.Condition()

    def hold(self, write: Callable[..., Any]) -> Callable[..., Any]:
        def held(*args: Any, **kwargs: Any) -> Any:
            self.writing.set()
            with self._turned:
                seen = self.turns
                if not self.stalled and not self._turned.wait_for(lambda: self.turns > seen, self.patience):
                    self.stalled += 1
            self.writes += 1
            return write(*args, **kwargs)
        return held

    async def turning(self, until: asyncio.Future) -> None:
        while not until.done():
            with self._turned:
                self.turns += 1
                self._turned.notify_all()
            await asyncio.sleep(0.001)

    async def watch(self, work: Any) -> Any:
        """Await ``work`` while the loop turns beside it."""
        task = asyncio.ensure_future(work)
        await asyncio.gather(task, self.turning(task))
        return task.result()
