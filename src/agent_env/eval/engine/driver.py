"""An eval instance's runs driven to their end through the Runner seam, by the instance's one driver.

The driver records the instance, planning, before the first submit, takes its lease and marks it running. It then
submits each slot's attempt in the plan's order, replica i of every task before replica i+1 of any, with at most
``max_concurrency`` in flight. Each attempt is a run of its own, on a task instance of its own, naming its slot in its
metadata (``EVAL_SLOT_KEY``), from which a runner that honours idempotency keys derives ``attempt_key``. When the
runner says a run ended, its slot takes the result the run's task instance recorded (``agent_env.task.result``), never
a score from its metadata. A grader failure leaves the slot ungraded, flagged for the task's author, and nothing is run
again here, an infrastructure failure included. The summary is written after every poll in which a slot got a result,
and the final one as the lease is released, finished, once the runner says the runs have written what they write after
they end (``Runner.settle``), their teardowns' usage among it.

How a driver ends, and what it writes:

- every attempt ended: once the runs have settled, the instance is released ``finished`` with the final summary;
- cancelled, as a first Ctrl-C or SIGTERM under ``drive`` cancels it: it cancels the runs in flight and follows each to
  its end, its attempt ending as its run did (cancelled, or as it finished first), and releases the instance
  ``interrupted``; slots never submitted stay ``planned``;
- cancelled again, or twice at once: it stops waiting, ends the attempts still in flight ``cancelled`` with no result,
  and releases the instance ``interrupted``; their runs may still be up;
- failed, as on a store write or a runner call that raised: as when cancelled, recording what stopped it as the
  instance's ``error``, then it raises; the attempts of runs the runner can't say the end of end ``interrupted``;
- its lease moved on: it raises at once and writes nothing more, since the instance is its new driver's.
"""

from __future__ import annotations

import asyncio
import copy
import dataclasses
import logging
import time
from collections import deque
from dataclasses import dataclass
from enum import StrEnum
from typing import Any, Callable, Mapping, Optional

from agent_env.config import get_runner
from agent_env.eval.engine.plan import EvalPlan, EvalRequest, plan_eval
from agent_env.eval.instance import Attempt, EvalInstanceStatus, Slot, SlotState
from agent_env.eval.instance_store import (DRIVER_LEASE_SECONDS, DriverLease, LeaseLostError, StaleAttemptError,
                                           create_eval_instance, new_driver_holder, take_driver)
from agent_env.eval.summary.load import read_summary_inputs
from agent_env.eval.summary.record import EvalSummary, summarize
from agent_env.runner.runner import RunHandle, Runner, RunRecord, RunStatus
from agent_env.task.interrupts import Interrupts, tearing_down
from agent_env.task.teardown import TERMINATE_TIMEOUT_SECONDS
from agent_env.task.result import UNCLASSIFIED, Cause, RunResult
from agent_env.task.store import EVAL_SLOT_KEY, find_task_instance

logger = logging.getLogger(__name__)

# What ``decided_by`` names on a result the engine wrote in place of a run's own.
ENGINE = "eval_engine"
_STATES = {RunResult.PASSED: SlotState.GRADED, RunResult.BELOW_THRESHOLD: SlotState.GRADED,
           RunResult.GRADED: SlotState.GRADED, RunResult.UNGRADED: SlotState.UNGRADED,
           RunResult.CANCELLED: SlotState.CANCELLED}


class EventKind(StrEnum):
    CREATED = "created"
    SUBMITTED = "submitted"
    ENDED = "ended"
    CANCELLING = "cancelling"
    STOPPED_WAITING = "stopped_waiting"
    RELEASED = "released"


@dataclass(frozen=True)
class EvalEvent:
    """What a driver did, for its caller to show: ``slot`` as it stands after it, the attempt's ``run_id``, and, for
    an attempt that ended in a grader failure, ``task_bug``."""

    kind: EventKind
    instance_id: str
    slot: Optional[Slot] = None
    run_id: Optional[str] = None
    task_bug: bool = False


@dataclass(frozen=True)
class EvalRun:
    """How a driven instance ended: its status, its final summary and, under ``drive``, the signal that stopped it, the
    first to come before the instance was released; one after, as the runner stops, stopped nothing."""

    instance_id: str
    status: EvalInstanceStatus
    summary: EvalSummary
    signum: Optional[int] = None


@dataclass
class _InFlight:
    slot_id: str
    handle: RunHandle


def slot_state(result: Optional[Mapping[str, Any]], record: RunRecord) -> SlotState:
    """The state an attempt ends in, from the result its task instance recorded: graded, ungraded (interrupted when
    that is the cause), or cancelled. A run that recorded none ended before its steps did: cancelled when its runner
    cancelled it, else ungraded."""
    if result is None:
        return SlotState.CANCELLED if record.status is RunStatus.CANCELED else SlotState.UNGRADED
    state = _STATES.get(result.get("result"), SlotState.UNGRADED)
    if state is SlotState.UNGRADED and result.get("cause") == Cause.INTERRUPTED:
        return SlotState.INTERRUPTED
    return state


def engine_result(record: RunRecord) -> dict[str, Any]:
    """The result an attempt ends with when its run recorded none and its runner didn't cancel it: ungraded,
    unclassified, with the runner's error, and ``decided_by`` the engine, so a reader tells it from a run's own."""
    return {"result": str(RunResult.UNGRADED), "cause": UNCLASSIFIED, "error": record.error, "decided_by": ENGINE}


class EvalDriver:
    """Drives one planned instance through ``runner``: ``start`` records it and takes its lease, ``run`` submits and
    follows its attempts to the end and releases it. ``result`` is how it ended, once it has, and ``failure`` what
    stopped it, when something other than a cancel did; ``cancelled`` says a cancel did."""

    POLL_SECONDS = 2.0
    RENEW_SECONDS = DRIVER_LEASE_SECONDS / 4
    # The longest the final summary waits for the runs to settle: the shared teardown's whole allowance, and a minute.
    SETTLE_SECONDS = 2 * TERMINATE_TIMEOUT_SECONDS + 60

    def __init__(self, plan: EvalPlan, runner: Runner, on_event: Optional[Callable[[EvalEvent], None]] = None):
        self.plan, self.runner = plan, runner
        self.on_event = on_event or _log
        self.slots = {slot.id: slot for slot in plan.slots}
        self.result: Optional[EvalRun] = None
        self.failure: Optional[BaseException] = None
        self.cancelled = False
        self._ledgers: dict[str, list[Mapping[str, Any]]] = {}
        self._in_flight: dict[str, _InFlight] = {}
        self._submitted: list[str] = []
        self._lease: Optional[DriverLease] = None
        self._renewed = time.monotonic()

    @property
    def instance_id(self) -> str:
        return self.plan.instance.id

    def start(self) -> None:
        """Record the instance and its slots, planning, take its lease and mark it running. Should marking it fail,
        but for a lease that moved on, it releases the instance interrupted, nothing having run, and raises."""
        create_eval_instance(self.plan.instance, self.plan.slots)
        self._event(EventKind.CREATED)
        self._lease = take_driver(self.instance_id, new_driver_holder())
        self._renewed = time.monotonic()
        try:
            self._lease.update(status=EvalInstanceStatus.RUNNING)
        except LeaseLostError as e:
            self.failure = e
            raise
        except Exception as e:
            self.failure = e
            self._release(EvalInstanceStatus.INTERRUPTED)
            raise

    async def run(self) -> EvalRun:
        """Every slot's attempt to its end, then the instance released finished. Cancelled, or failed but for a lease
        that moved on, it cancels the runs in flight and releases the instance interrupted before it raises."""
        if self._lease is None:
            self.start()
        try:
            await self._submit_and_follow()
            await self._settle()
            return self._release(EvalInstanceStatus.FINISHED)
        except LeaseLostError as e:
            self.failure = e
            raise
        except (asyncio.CancelledError, Exception) as e:
            if isinstance(e, asyncio.CancelledError):
                self.cancelled = True
            else:
                self.failure = e
            await self._interrupt()
            raise

    async def _submit_and_follow(self) -> None:
        queue, limit = deque(self.plan.slots), self.plan.instance.settings.max_concurrency
        while True:
            if await self._poll():
                self._lease.update(summary=self._summary(EvalInstanceStatus.RUNNING).stored())
            while queue and len(self._in_flight) < limit:
                await self._submit(queue.popleft())
            if not queue and not self._in_flight:
                return
            await self._wait()

    async def _wait(self) -> None:
        """One poll interval, the lease renewed first when it's due."""
        self._renew_if_due()
        await asyncio.sleep(self.POLL_SECONDS)

    def _renew_if_due(self) -> None:
        if time.monotonic() - self._renewed >= self.RENEW_SECONDS:
            self._lease.renew()
            self._renewed = time.monotonic()

    async def _settle(self) -> None:
        """Wait, renewing the lease, until the runs this driver submitted have written what they write after they end,
        their teardowns' usage among it, so the final summary sums all of it; past ``SETTLE_SECONDS`` the summary is
        written without what is still to come, with a warning."""
        settling = asyncio.ensure_future(self.runner.settle(list(self._submitted)))
        deadline = time.monotonic() + self.SETTLE_SECONDS
        try:
            while not settling.done():
                if time.monotonic() >= deadline:
                    logger.warning("Eval instance %s: the runs hadn't settled within %ss, so the final summary may lack "
                                   "what they write after they end", self.instance_id, self.SETTLE_SECONDS)
                    return
                await asyncio.wait({settling}, timeout=self.POLL_SECONDS)
                self._renew_if_due()
            settling.result()
        finally:
            settling.cancel()

    async def _submit(self, slot: Slot) -> None:
        self._renew_if_due()
        request, task, n = self.plan.request, self.plan.task(slot), len(slot.attempts) + 1
        metadata = {**copy.deepcopy(dict(request.metadata)),
                    "user_overrides": self.plan.resolution.run_overrides(task, request.user_overrides),
                    EVAL_SLOT_KEY: {"eval_instance_id": self.instance_id, "slot": slot.id, "attempt": n}}
        submitting = asyncio.ensure_future(self.runner.submit(
            task.id, task.version, agent_model=request.agent_model, agent_artifact_id=request.agent_artifact_id,
            metadata=metadata))
        try:
            handle = await asyncio.shield(submitting)
        except asyncio.CancelledError:
            # A run submitted as the cancel came is recorded, so the interrupt cancels it; a second cancel stops that.
            self._record(slot, n, await asyncio.shield(submitting))
            raise
        self._record(slot, n, handle)

    def _record(self, slot: Slot, n: int, handle: RunHandle) -> None:
        """Follow the run, then add it to its slot: a run whose slot write fails is still cancelled and followed."""
        self._in_flight[handle.run_id] = _InFlight(slot.id, handle)
        self._submitted.append(handle.run_id)
        self.slots[slot.id] = self._lease.append_attempt(slot.id, Attempt(handle.run_id, handle.instance_id), n=n)
        self._event(EventKind.SUBMITTED, slot.id, handle.run_id)

    async def _poll(self) -> bool:
        """End the attempt of every run in flight the runner says ended, asking about them all at once; whether any
        did. The lease is renewed when due before each read and each write, since a runner whose reads don't await
        answers them one after another."""
        flights = list(self._in_flight.items())
        records = await asyncio.gather(*(self._status(run_id) for run_id, _ in flights))
        ended = False
        for (run_id, flight), record in zip(flights, records):
            if record is not None and record.status.is_terminal:
                self._renew_if_due()
                self._end(run_id, flight, record)
                ended = True
        return ended

    async def _status(self, run_id: str) -> Optional[RunRecord]:
        self._renew_if_due()
        return await self.runner.status(run_id)

    def _end(self, run_id: str, flight: _InFlight, record: RunRecord) -> None:
        run = find_task_instance(flight.handle.instance_id)
        result = run.result[-1] if run is not None and run.result else None
        if run is not None:
            self._ledgers[run.instance_id] = list(run.usage)
        state = slot_state(result, record)
        if result is None and state is SlotState.UNGRADED:
            result = engine_result(record)
        if self._end_attempt(run_id, flight, state, result):
            self._event(EventKind.ENDED, flight.slot_id, run_id,
                        task_bug=state is SlotState.UNGRADED and result.get("cause") == Cause.VERIFIER_FAILED)

    def _end_attempt(self, run_id: str, flight: _InFlight, state: SlotState, result: Optional[dict] = None) -> bool:
        """End the run's attempt on its slot and stop following it; False for a run its slot never recorded, as when
        the write that adds it failed. A write that fails otherwise leaves the run followed, for the interrupt to end."""
        try:
            self.slots[flight.slot_id] = self._lease.end_attempt(flight.slot_id, run_id, state, result)
        except StaleAttemptError:
            logger.warning("Run %s ended %s, but slot %s never recorded it", run_id, state, flight.slot_id)
            del self._in_flight[run_id]
            return False
        del self._in_flight[run_id]
        return True

    async def _interrupt(self) -> None:
        """Cancel the runs in flight, follow each to its end and release the instance interrupted. A run whose cancel
        fails is followed all the same; if the runner can't say how they ended, their attempts end interrupted. A
        second cancel stops the wait, and the attempts still in flight end cancelled."""
        self._event(EventKind.CANCELLING)
        try:
            runs = list(self._in_flight)
            for run_id, cancelled in zip(runs, await asyncio.gather(*(self.runner.cancel(run_id) for run_id in runs),
                                                                    return_exceptions=True)):
                if isinstance(cancelled, Exception):
                    logger.warning("Couldn't cancel run %s: %s: %s", run_id, type(cancelled).__name__, cancelled)
            if asyncio.current_task().cancelling() > 1:
                raise asyncio.CancelledError  # two cancels came before the driver woke: the second stops the wait
            while self._in_flight:
                if not await self._poll():
                    await self._wait()
            await self._settle()
        except asyncio.CancelledError:
            self._event(EventKind.STOPPED_WAITING)
            self._abandon(SlotState.CANCELLED)
            self._release(EvalInstanceStatus.INTERRUPTED)
            raise
        except LeaseLostError:
            raise
        except Exception as e:
            logger.warning("Couldn't follow the runs to their end, so their attempts end interrupted: %s: %s",
                           type(e).__name__, e)
            self._abandon(SlotState.INTERRUPTED)
        self._release(EvalInstanceStatus.INTERRUPTED)

    def _abandon(self, state: SlotState) -> None:
        """End the attempts still in flight ``state``, with no result, their runs followed no further."""
        for run_id, flight in list(self._in_flight.items()):
            self._end_attempt(run_id, flight, state)

    def _summary(self, status: EvalInstanceStatus) -> EvalSummary:
        """A progress summary from the slots this driver holds and the usage of the attempts that have ended."""
        return summarize(dataclasses.replace(self.plan.instance, status=status), list(self.slots.values()),
                         self.plan.grades, agents=self.plan.agents, ledgers=self._ledgers)

    def _release(self, status: EvalInstanceStatus) -> EvalRun:
        """Release the lease with ``status`` and the final summary, every slot and ledger read again, the lease renewed
        between the reads, which over a slow store can outlast it."""
        summary = read_summary_inputs(self.instance_id, tasks=self.plan.grades, agents=self.plan.agents,
                                      ledgers=dict(self._ledgers), final=True,
                                      between_reads=self._renew_if_due).summarize(status=status)
        error = None if self.failure is None else {"type": type(self.failure).__name__, "message": str(self.failure)}
        self._lease.release(status=status, summary=summary.stored(), error=error)
        self.result = EvalRun(self.instance_id, status, summary)
        self._event(EventKind.RELEASED)
        return self.result

    def _event(self, kind: EventKind, slot_id: Optional[str] = None, run_id: Optional[str] = None, **fields) -> None:
        """Hand the caller an event; a caller that fails on it, as one writing to a closed pipe does, stops nothing."""
        try:
            self.on_event(EvalEvent(kind, self.instance_id, self.slots.get(slot_id) if slot_id else None, run_id,
                                    **fields))
        except Exception as e:
            logger.warning("Showing the eval's %s event failed: %s: %s", kind, type(e).__name__, e)


def drive(request: EvalRequest, runner: Optional[Runner] = None, *,
          on_event: Optional[Callable[[EvalEvent], None]] = None,
          on_plan: Optional[Callable[[EvalPlan], None]] = None) -> EvalRun:
    """Plan ``request`` and drive it to its end in this process, through ``runner`` (the configured one by default):
    the blocking entry point a command calls. It takes over Ctrl-C and SIGTERM while it runs, and stops the runner at
    the end, so a runner that runs in this process tears its runs down; a process that serves its runner to others
    awaits ``EvalDriver.run`` instead. A refusal while planning raises before anything is written; ``on_plan`` is
    handed the plan once it's made, before anything is written, as a command printing what resolution pinned takes
    it."""
    runner = runner or get_runner()
    plan = plan_eval(request, runner)
    if on_plan is not None:
        on_plan(plan)
    driver = EvalDriver(plan, runner, on_event)
    with Interrupts() as interrupts:
        driver.start()
        [outcome] = interrupts.run(interrupts.gather([_owning(driver)], lambda count: None))
    if driver.failure is not None:
        raise driver.failure
    if not outcome.cancelled() and outcome.exception() is not None:
        raise outcome.exception()
    return dataclasses.replace(driver.result, signum=interrupts.signum if driver.cancelled else None)


async def _owning(driver: EvalDriver) -> EvalRun:
    """``driver.run()``, then the runner stopped, spared from a first signal so its runs finish tearing down, short of
    a second. Never ``start()``: that is a serving process's."""
    try:
        return await driver.run()
    finally:
        if asyncio.current_task().cancelling() < 2:
            tearing_down()
            await driver.runner.stop()


def _log(event: EvalEvent) -> None:
    slot = event.slot
    logger.info("Eval instance %s: %s%s%s", event.instance_id, event.kind,
                f" {slot.id} ({slot.state})" if slot else "", f" run {event.run_id}" if event.run_id else "")
