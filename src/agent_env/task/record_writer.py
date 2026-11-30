"""The threads that write a run's records (``agent_env.task.run_lock``), so no run waits for them.

They are a few daemon threads of their own, apart from the event loop's default pool, which a run's result write and
its steps' blocking work share, so a store that hangs ties up only these. They aren't a ``ThreadPoolExecutor``: its
workers are joined when the process exits, with no timeout, so a store that hangs would hang the exit. Instead the exit
waits ``EXIT_WAIT_SECONDS`` at most for what's pending, then logs how many records it drops; ``flush_run_records``
waits for them sooner, as a caller that reads a record right after its run does.
"""

from __future__ import annotations

import atexit
import logging
import queue
import threading
from typing import Any, Callable, Optional

logger = logging.getLogger(__name__)

WRITER_THREADS = 4
EXIT_WAIT_SECONDS = 10.0


class _Writer:
    """Runs each write it's given on one of ``threads`` daemon threads, started as writes come, and counts those
    pending. A thread that can't start raises from ``submit``, which queues nothing, and the next submit starts it."""

    def __init__(self, threads: int) -> None:
        self._threads, self._queue = threads, queue.SimpleQueue()
        self._pending, self._running = 0, 0
        self._done = threading.Condition()

    def submit(self, write: Callable[[], Any]) -> None:
        with self._done:
            while self._running < self._threads:
                threading.Thread(target=self._work, name=f"agentenv-run-record-{self._running}", daemon=True).start()
                self._running += 1
            self._pending += 1
        self._queue.put(write)

    def flush(self, timeout: Optional[float] = None) -> bool:
        with self._done:
            return self._done.wait_for(lambda: self._pending == 0, timeout)

    def pending(self) -> int:
        with self._done:
            return self._pending

    def _work(self) -> None:
        while True:
            write = self._queue.get()
            try:
                write()
            except Exception:
                logger.warning("A run record couldn't be written", exc_info=True)
            finally:
                with self._done:
                    self._pending -= 1
                    self._done.notify_all()


_WRITER = _Writer(WRITER_THREADS)


def write_record(write: Callable[[], Any]) -> None:
    """Run ``write`` on the record writers; one that raises is logged."""
    _WRITER.submit(write)


def flush_run_records(timeout: Optional[float] = None) -> bool:
    """Wait for the run records still being written, ``timeout`` seconds at most; whether none is left."""
    return _WRITER.flush(timeout)


@atexit.register
def _flush_at_exit() -> None:
    if not _WRITER.flush(EXIT_WAIT_SECONDS):
        logger.warning("%s run record(s) not written before exit, %ss after it began", _WRITER.pending(),
                       EXIT_WAIT_SECONDS)
