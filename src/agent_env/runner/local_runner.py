"""In-process runner: runs ``Task.run()`` in the hub's own event loop, bounded by a worker
semaphore. ``submit()`` fires the run in the background and returns immediately; there is no
persisted queue or lease, so the run's asyncio task lives only in this process.

Consequence: a run does not survive its process. Each run records the process that owns it, and that process marks
the run seen while it runs. An episode records and marks its run the same way. ``start()``, and a started runner
from then on, fails a run whose owner is gone, since nothing can still be executing it, and ends its instance failed
too. ``stop()`` cancels the runs in flight. A durable, lease-based runner that resurrects a run across a restart, and
supports multiple worker processes, is a follow-up; configure an external durable ``[runner]`` where that matters.
"""

from __future__ import annotations

import asyncio
import contextlib
import functools
import logging
import os
import socket
import uuid
from datetime import datetime, timedelta, timezone
from typing import Collection, Optional

from agent_env.runner import store as run_store
from agent_env.runner.execution import execute_run, teardown_and_log
from agent_env.runner.runner import RunHandle, RunRecord, Runner, RunStatus
from agent_env.task.store import get_task_instance_store, new_instance_id
from agent_env.task.teardown import TERMINATE_TIMEOUT_SECONDS

logger = logging.getLogger(__name__)
ORPHANED_ERROR = "the process running it is gone, as after a restart"


class LocalRunner(Runner):
    """In-process runner. The DocumentStore holds run records for status/listing only."""

    type = run_store.LOCAL_RUNNER
    runs_outlive_submitter = False
    retries_infra = False
    # How long a run's teardown may take, from when it starts: each sandbox gets TERMINATE_TIMEOUT_SECONDS,
    # and the folder of a local one is removed after that, outside it.
    TEARDOWN_WAIT_SECONDS = 2 * TERMINATE_TIMEOUT_SECONDS
    # How long stop() gives a cancelled run to unwind its steps and reach its teardown.
    STOP_WAIT_SECONDS = 60
    # After those waits, how long stop() gives a run it cancels again before shutting down without it.
    ABANDON_WAIT_SECONDS = 1
    # How often a runner marks its runs seen, and a started one reconciles orphans.
    OWNER_SEEN_SECONDS = run_store.OWNER_SEEN_SECONDS
    # How long after it last marked a run seen an owner still counts as alive, whatever its pid looks like.
    OWNER_LEASE_SECONDS = run_store.OWNER_LEASE_SECONDS

    # How many runs it runs at once when its configuration sets no workers, unless a caller admits more.
    DEFAULT_WORKERS = 2

    def __init__(self, workers: Optional[int] = None) -> None:
        if workers is not None and workers < 1:
            raise ValueError(f"workers must be >= 1, got {workers}")
        self._configured = None if workers is None else int(workers)
        self.workers = self._configured or self.DEFAULT_WORKERS
        self._sem = asyncio.Semaphore(self.workers)
        self._inflight: dict[str, asyncio.Task] = {}
        self._tearing_down: set[str] = set()  # runs past their task, removing what it deployed
        self._contexts: dict = {}  # each run's context, so stop() can still tear down a run it gives up on
        self._abandoned: set[str] = set()  # runs stop() gave up on and tore down itself
        self._stopping = False
        self._reconciles = False
        self._watch: Optional[asyncio.Task] = None

    # --- lifecycle ---------------------------------------------------------

    async def start(self) -> None:
        """Reconcile orphans now and every ``OWNER_SEEN_SECONDS`` after. A run left QUEUED/RUNNING by an owner that is
        gone, and past its lease, has no live task anywhere, so fail it and its instance rather than leave them
        hanging. One a live process owns, such as a CLI following its runs, is left to it, and so is an instance a
        live run resumed. There is no queue to resume."""
        run_store.ensure_indexes()
        self._reconciles = True
        self._reconcile()
        self._watching()

    def _watching(self) -> None:
        if self._watch is None:
            self._watch = asyncio.create_task(self._watch_runs(), name="agent-env-local-runner-watch")

    async def _watch_runs(self) -> None:
        while True:
            await asyncio.sleep(self.OWNER_SEEN_SECONDS)
            try:
                for run_id in list(self._inflight):
                    run_store.see(run_id)
                if self._reconciles:
                    self._reconcile()
            except Exception:
                logger.warning("Couldn't mark runs seen or reconcile orphans; trying again in %ss",
                               self.OWNER_SEEN_SECONDS, exc_info=True)

    def _reconcile(self) -> None:
        from agent_env.task import Task

        orphaned, owned = 0, (self.type, run_store.EPISODE_RUNNER)
        for record in (record for runner in owned for record in run_store.active_runs(runner)):
            if not _reaped(record, owned) or _owner_alive(record.owner):
                continue
            ended = get_task_instance_store().fail_unless_held_sync(
                record.instance_id, ORPHANED_ERROR, Task._utc_now_str(),
                held=functools.partial(_may_still_run, record, owned))
            if not ended:
                continue  # its owner came back, or a live run resumed its instance; a later pass looks again
            if run_store.fail_orphaned(record.run_id, ORPHANED_ERROR):
                orphaned += 1
        if orphaned:
            logger.info("Failed %d run(s) left non-terminal by a previous process", orphaned)

    async def stop(self) -> None:
        """Cancel the runs still working and wait for every run, letting a teardown under way finish: each bounds
        its own teardown by TEARDOWN_WAIT_SECONDS. A run still going after a run's whole allowance, a step that
        ignored its cancel or a teardown that never ended, is cancelled again and left behind. Once it returns the
        runner runs again as new, so a process that runs one eval after another can stop it after each."""
        self._stopping = True
        if self._watch is not None:
            self._watch.cancel()
            self._watch = None
        for run_id, task in list(self._inflight.items()):
            if run_id not in self._tearing_down:
                task.cancel()
        if self._inflight:
            _, stuck = await asyncio.wait(
                list(self._inflight.values()), timeout=self.STOP_WAIT_SECONDS + self.TEARDOWN_WAIT_SECONDS)
            if stuck:
                for task in stuck:
                    task.cancel()
                await asyncio.wait(stuck, timeout=self.ABANDON_WAIT_SECONDS)
                # A run still going never reached its own teardown: remove what it has recorded so far.
                left = [run_id for run_id, task in self._inflight.items()
                        if not task.done() and run_id not in self._tearing_down and run_id in self._contexts]
                if left:
                    logger.warning("Shutting down without %d run(s) that didn't stop; tearing down what they recorded",
                                   len(left))
                    self._abandoned.update(left)  # their own teardown waits while this one runs
                    try:
                        await self._tear_down_abandoned(left)
                    finally:  # a run that ends later tears down whatever this one didn't
                        self._abandoned.difference_update(left)
        self._inflight.clear()
        self._stopping = False

    async def _tear_down_abandoned(self, run_ids: list[str]) -> None:
        try:
            async with asyncio.timeout(self.TEARDOWN_WAIT_SECONDS):
                results = await asyncio.gather(
                    *(teardown_and_log(run_id, self._contexts[run_id]) for run_id in run_ids), return_exceptions=True)
        except TimeoutError:
            logger.warning("Gave up tearing down %s after %ss; what they deployed may still be up",
                           ", ".join(run_ids), self.TEARDOWN_WAIT_SECONDS)
            return
        for run_id, result in zip(run_ids, results):
            if isinstance(result, BaseException):
                logger.warning("Run %s: tearing it down failed (%s: %s); what it deployed may still be up",
                               run_id, type(result).__name__, result)

    # --- Runner API --------------------------------------------------------

    async def settle(self, run_ids: Collection[str]) -> None:
        """Wait for each run's task, which ends with its teardown: a run is marked ended before its teardown runs."""
        tasks = [task for run_id in run_ids if (task := self._inflight.get(run_id)) is not None]
        if tasks:
            await asyncio.wait(tasks)

    @property
    def workers_limit(self) -> Optional[int]:
        return self._configured

    def admit(self, concurrency: int) -> None:
        """Refused above configured workers; with none configured, its default grows to ``concurrency``."""
        super().admit(concurrency)
        for _ in range(concurrency - self.workers):
            self._sem.release()
        self.workers = max(self.workers, concurrency)

    async def submit(
        self,
        task_id: str,
        task_version: Optional[int] = None,
        *,
        agent_model: Optional[str] = None,
        agent_artifact_id: Optional[str] = None,
        metadata: Optional[dict] = None,
        instance_id: Optional[str] = None,
    ) -> RunHandle:
        run_id = f"local-{uuid.uuid4().hex}"
        instance_id = instance_id or new_instance_id(task_id)        # minted here so callers can link immediately
        record = RunRecord(
            run_id=run_id, runner=self.type, task_id=task_id, task_version=task_version,
            instance_id=instance_id, status=RunStatus.QUEUED,
            owner=run_store.current_owner(),
            overrides={
                "agent_model": agent_model,
                "agent_artifact_id": agent_artifact_id,
                "metadata": metadata or {},
            },
        )
        run_store.insert_run(record)
        self._inflight[run_id] = asyncio.create_task(self._run(record), name=f"agent-env-run-{run_id}")
        self._watching()
        logger.info("Submitted run %s for task %s v%s", run_id, task_id, task_version)
        return RunHandle(run_id=run_id, instance_id=instance_id)

    async def status(self, run_id: str) -> Optional[RunRecord]:
        record = run_store.get_run(run_id)
        if record is not None and record.runner != self.type:
            # Submitted under a different [runner]; report rather than pretend to own it.
            logger.warning("Run %s was submitted by runner %r, not %r", run_id, record.runner, self.type)
        return record

    async def cancel(self, run_id: str) -> bool:
        """Cancel a run this runner is running; False for any other, whose record it leaves to the process running it."""
        record = run_store.get_run(run_id)
        task = self._inflight.get(run_id)
        if record is None or record.status.is_terminal or task is None:
            return False
        # Signal only. execute_run honors an outcome that raced this cancel.
        task.cancel()
        return True

    # --- execution ---------------------------------------------------------

    async def _run(self, record: RunRecord) -> None:
        run_id = record.run_id

        def remember_context(context):
            self._contexts[run_id] = context

        def start_teardown():
            slot.close()  # A run cleaning up no longer occupies a worker.
            self._tearing_down.add(run_id)

        try:
            try:
                await self._sem.acquire()
            except asyncio.CancelledError:
                if self._stopping:
                    logger.info("Run %s interrupted by shutdown", run_id)
                else:
                    run_store.mark_terminal(run_id, RunStatus.CANCELED)
                    logger.info("Run %s canceled", run_id)
                return

            with contextlib.ExitStack() as slot:
                slot.callback(self._sem.release)
                await execute_run(
                    record, runner_type=self.type, teardown_timeout=self.TEARDOWN_WAIT_SECONDS,
                    on_context=remember_context,
                    on_teardown_start=start_teardown,
                    on_teardown_end=lambda: self._tearing_down.discard(run_id),
                    skip_teardown=lambda: run_id in self._abandoned,
                    is_stopping=lambda: self._stopping,
                    renew_owner=False,
                )
        finally:
            self._abandoned.discard(run_id)
            self._contexts.pop(run_id, None)
            self._inflight.pop(run_id, None)


def _may_still_run(record: RunRecord, owned: tuple[str, ...]) -> bool:
    """Whether, by a fresh read of the run index, ``record``'s instance may still be played: ``record`` has ended or its
    owner is alive after all, or another run in flight on the instance may still be running. The reconciler listed
    ``record`` earlier, and its owner may have marked it seen since."""
    in_flight = run_store.in_flight_runs(record.instance_id)
    if all(run.run_id != record.run_id for run in in_flight):
        return True
    for run in in_flight:
        if not _reaped(run, owned):
            logger.debug("Leaving run %s in flight: run %s (%s, runner %r), which the reconciler does not reap, is in "
                         "flight on its instance", record.run_id, run.run_id, run.status, run.runner)
            return True
        if _owner_alive(run.owner):
            return True
    return False


def _reaped(record: RunRecord, owned: tuple[str, ...]) -> bool:
    """Whether the reconciler may fail ``record`` once its owner looks gone. A waiting run has no owner process by
    design, and an episode qualifies only when its owner says it renews ``seen``: an episode recorded by an earlier
    version never renews it, so its lease lapses while it still plays, and it is left to its owner."""
    if record.status is RunStatus.WAITING:
        return False
    if record.runner == run_store.EPISODE_RUNNER:
        return run_store.owner_renews(record.owner)
    return record.runner in owned


def _owner_alive(owner: Optional[dict]) -> bool:
    """Whether the process that submitted a run may still be running it: whether it marked the run seen within
    ``OWNER_LEASE_SECONDS``, or, on this host, whether its pid is alive. A host name can be shared across pid
    namespaces, as by containers on the host's network, so a pid that looks gone counts only once the lease has
    lapsed too. A run naming no owner predates owners."""
    if not owner:
        return False
    seen = owner.get("seen")
    lease = timedelta(seconds=LocalRunner.OWNER_LEASE_SECONDS)
    if seen is not None and datetime.now(timezone.utc) - datetime.fromisoformat(seen) < lease:
        return True
    if owner["host"] != socket.gethostname():
        return False
    try:
        os.kill(owner["pid"], 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True
