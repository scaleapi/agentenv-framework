"""Eval instances and their slots in the configured document store: ``eval_instances`` holds one record per eval run,
``eval_slots`` one document per slot, keyed by its eval instance, so no document grows with the number of slots.

An eval instance's own document is what makes its slots count: creating one writes the slots first and the instance
last, so a creation stopped partway leaves only slots that nothing reads, and running it again finishes it.

After that one process at a time drives it, through the ``DriverLease`` that ``take_driver`` gives it, and every write
goes through that lease. The instance's ``driver_epoch`` moves on every take and release, and each write names the
lease's epoch, so a write under a lease the instance has moved past is refused with LeaseLostError. A slot write
checks the instance's epoch, then compare-and-swaps the slot against the slot as read, refusing it as well when the
slot carries a later epoch. Every take gets an epoch of its own, and taking over a lease someone held writes the new
epoch into every slot before the take returns, so a driver that missed losing its lease can't change a slot after
its successor took over.
``DriverLease.release`` sets the status and the final summary and lets the lease go in one write, once the lease's
slot writes have ended.

Every write can be sent again after its answer was lost: a take sent again takes the lease anew, a release that
already landed is recognised, a run already on a slot isn't added twice, an attempt ends once, and the other writes
set values. Records go through JSON before they are written, without the per-run secrets the run index strips
(``task_step.context.strip_redacted_keys``). An eval instance's slots must name tasks in its own namespace, so an
``@local`` or ``@hf`` eval's records all stay in this machine's local store and a registry eval's in the configured
one.
"""

from __future__ import annotations

import json
import os
import secrets
import socket
import threading
import time
from contextlib import contextmanager
from datetime import datetime, timedelta, timezone
from typing import Any, Callable, Iterable, Iterator, Optional

from agent_env.config import get_config
from agent_env.eval.instance import (
    ENDED_STATES,
    ENDED_STATUSES,
    Attempt,
    Driver,
    EvalInstance,
    EvalInstanceStatus,
    Slot,
    SlotState,
)
from agent_env.store import DuplicateKeyError, Filter, Sort, UpdateSpec, compare_and_swap
from agent_env.store.ids import local_namespace
from agent_env.task_step.context import strip_redacted_keys

EVAL_INSTANCES_COLLECTION = "eval_instances"
EVAL_SLOTS_COLLECTION = "eval_slots"
DRIVER_LEASE_SECONDS = 120  # as long as a run's owner lease; a driver renews well within it
HOLDER_SUFFIX_BYTES = 6  # random bytes in a holder name, so names on one host and pid differ across restarts
TAKE_ID_BYTES = 8  # random bytes naming one take of a lease

_TAKE_TRIES = 20
_indexed = None


class StaleAttemptError(RuntimeError):
    """A write for an attempt the slot isn't at: a result for one a later attempt replaced, or an attempt numbered
    other than next."""


class AttemptEndedError(RuntimeError):
    """An attempt that has ended, ended again another way."""


class AttemptRunningError(RuntimeError):
    """A new attempt for a slot whose last attempt hasn't ended: end it first, so a slot never has two runs live."""


class LeaseHeldError(RuntimeError):
    """Another process holds the eval instance's lease and renewed it recently."""


class LeaseLostError(RuntimeError):
    """A write under a lease the eval instance has moved past: another process took it, or it was released."""


class WritesInFlightError(RuntimeError):
    """A release while slot writes under the lease haven't ended, which could land after the final summary."""


def _docs():
    """The configured document store, with the indexes behind each read made once per store."""
    global _indexed
    docs = get_config().get_document_store()
    if _indexed is not docs:
        docs.ensure_index(EVAL_INSTANCES_COLLECTION, ["id"], unique=True)
        docs.ensure_index(EVAL_INSTANCES_COLLECTION, ["eval_id", "created_at"])
        docs.ensure_index(EVAL_SLOTS_COLLECTION, ["eval_instance_id", "id"], unique=True)
        _indexed = docs
    return docs


def ensure_indexes() -> None:
    """Make the indexes now rather than on first use."""
    _docs()


def create_eval_instance(instance: EvalInstance, slots: Iterable[Slot]) -> None:
    """Record ``instance`` and its planned ``slots``: the slots first, then the instance, whose write is what makes
    them its. Running it again with the same record finishes a creation that stopped partway, or whose last write
    landed unanswered. Once the instance is recorded nothing is written again: a call whose instance or slots differ
    from what is stored, as after a slot moved on, is refused with DuplicateKeyError."""
    slots = list(slots)
    instance.validate()
    for slot in slots:
        if slot.eval_instance_id != instance.id:
            raise ValueError(f"slot {slot.id} is eval instance {slot.eval_instance_id}'s, not {instance.id}'s")
        if local_namespace(slot.task_id) != local_namespace(instance.id):
            raise ValueError(f"slot {slot.id} names a task outside eval instance {instance.id}'s namespace")
    docs = _docs()
    record = _as_stored(instance.to_dict())
    planned = {slot.id: _as_stored(slot.to_dict()) for slot in slots}
    if (stored := docs.find_one(EVAL_INSTANCES_COLLECTION, Filter.of(id=instance.id))) is not None:
        _refuse_unless_recorded_as(docs, stored, record, planned)
        return
    for slot_id, doc in planned.items():
        try:
            docs.insert(EVAL_SLOTS_COLLECTION, doc)
        except DuplicateKeyError:
            if docs.find_one(EVAL_SLOTS_COLLECTION, Filter.of(eval_instance_id=instance.id, id=slot_id)) != doc:
                raise
    try:
        docs.insert(EVAL_INSTANCES_COLLECTION, record)
    except DuplicateKeyError:
        _refuse_unless_recorded_as(
            docs, docs.find_one(EVAL_INSTANCES_COLLECTION, Filter.of(id=instance.id)), record, planned)


def _as_stored(doc: Optional[dict]) -> Optional[dict]:
    """``doc`` as every backend stores it: through JSON, tuples as lists and keys as text, with no per-run secret. A
    value JSON can't hold, NaN included, is refused before anything is written."""
    return strip_redacted_keys(json.loads(json.dumps(doc, allow_nan=False)))


def _refuse_unless_recorded_as(docs, stored: dict, record: dict, planned: dict[str, dict]) -> None:
    """Accept a creation already done as asked; refuse one whose instance or slots are stored otherwise."""
    if stored != record:
        raise DuplicateKeyError(f"eval instance {record['id']} is recorded with other contents")
    slots = docs.query(EVAL_SLOTS_COLLECTION, Filter.of(eval_instance_id=record["id"]))
    if {doc["id"]: doc for doc in slots} != planned:
        raise DuplicateKeyError(f"eval instance {record['id']} is recorded with other slots")


def get_eval_instance(eval_instance_id: str) -> Optional[EvalInstance]:
    doc = _docs().find_one(EVAL_INSTANCES_COLLECTION, Filter.of(id=eval_instance_id))
    return EvalInstance.from_dict(doc) if doc else None


def list_eval_instances(eval_id: Optional[str] = None, limit: int = 50, offset: int = 0) -> list[EvalInstance]:
    """Eval instances newest first, those of ``eval_id`` alone when it's given."""
    docs = _docs().query(
        EVAL_INSTANCES_COLLECTION, Filter.of(eval_id=eval_id) if eval_id else Filter(),
        sort=Sort.by("created_at", descending=True), limit=limit, offset=offset,
    )
    return [EvalInstance.from_dict(doc) for doc in docs]


def get_slots(eval_instance_id: str) -> list[Slot]:
    """Every slot of the eval instance, replica 1 of each task first."""
    _recorded(eval_instance_id)
    docs = _docs().query(EVAL_SLOTS_COLLECTION, Filter.of(eval_instance_id=eval_instance_id))
    return sorted((Slot.from_dict(doc) for doc in docs),
                  key=lambda slot: (slot.replica, slot.task_id, slot.task_version))


def get_slot(eval_instance_id: str, slot_id: str) -> Optional[Slot]:
    _recorded(eval_instance_id)
    doc = _docs().find_one(EVAL_SLOTS_COLLECTION, Filter.of(eval_instance_id=eval_instance_id, id=slot_id))
    return Slot.from_dict(doc) if doc else None


def _recorded(eval_instance_id: str) -> dict:
    """The eval instance's document, refused when it isn't recorded, so no reader takes up the slots a stopped
    creation left behind."""
    doc = _docs().find_one(EVAL_INSTANCES_COLLECTION, Filter.of(id=eval_instance_id))
    if doc is None:
        raise LookupError(f"no eval instance {eval_instance_id}")
    return doc


def new_driver_holder() -> str:
    """A name for one process's hold on a lease, unique across hosts, containers and restarts. Make it once and pass
    the same name when a take is sent again, so the take goes through at once rather than waiting for the lease the
    first send may have taken to lapse."""
    return f"{socket.gethostname()}:{os.getpid()}:{secrets.token_hex(HOLDER_SUFFIX_BYTES)}"


class DriverLease:
    """This process's lease on one eval instance, which ``take_driver`` gives: every write to the instance after its
    creation goes through it, under its ``epoch``, which no other lease has.

    The instance's own writes are conditional on the epoch in that same document, so none lands once the lease has
    moved on. A slot write checks the epoch in another document before it writes the slot, so the lease counts its
    slot writes until they end, and ``release`` refuses with WritesInFlightError while any hasn't: one could otherwise
    land after the final summary. Once ``release`` is called the lease takes no further write."""

    def __init__(self, eval_instance_id: str, holder: str, epoch: int, take_id: Optional[str] = None):
        self.eval_instance_id, self.holder, self.epoch, self.take_id = eval_instance_id, holder, epoch, take_id
        self._lock = threading.Lock()
        self._slot_writes = 0
        self._released = False

    def append_attempt(self, slot_id: str, attempt: Attempt, *, n: int) -> Slot:
        """Add ``attempt`` as the slot's attempt ``n``, after its earlier ones, which it never replaces. A run already
        on the slot, as when a write that landed is sent again, isn't added twice. Otherwise the slot's last attempt
        must have ended (AttemptRunningError) and ``n`` must be its next (StaleAttemptError). An attempt may be added
        running or as it ended, as a run another eval instance made is."""
        if attempt.state is not None and attempt.state not in ENDED_STATES:
            raise ValueError(f"an attempt is added running or as it ended, not {attempt.state!r}")
        added = _as_stored(attempt.to_dict())

        def add(doc: dict) -> Optional[UpdateSpec]:
            attempts = doc.get("attempts") or []
            if any(a.get("run_id") == attempt.run_id for a in attempts):
                return None
            if attempts and attempts[-1].get("state") is None:
                raise AttemptRunningError(f"slot {slot_id}'s attempt {attempts[-1].get('run_id')} hasn't ended, "
                                          f"so {attempt.run_id} can't follow it")
            if len(attempts) != n - 1:
                raise StaleAttemptError(
                    f"slot {slot_id} has {len(attempts)} attempts, so {attempt.run_id} isn't attempt {n}")
            return UpdateSpec(push={"attempts": [added]})

        return self._write_slot(slot_id, add)

    def end_attempt(self, slot_id: str, run_id: str, state: SlotState, result: Optional[dict] = None) -> Slot:
        """Record how the run ``run_id`` ended and its result, refused with StaleAttemptError unless it is still the
        slot's last attempt, so a late result from an attempt a retry replaced never lands. An attempt ends once:
        ending it again the same way changes nothing, and another way is refused with AttemptEndedError."""
        state = SlotState(state)
        if state not in ENDED_STATES:
            raise ValueError(f"an attempt ends {', '.join(ENDED_STATES)}, not {state}")
        result = _as_stored(result)

        def end(doc: dict) -> Optional[UpdateSpec]:
            attempts = doc.get("attempts") or []
            last = attempts[-1] if attempts else {}
            if last.get("run_id") != run_id:
                raise StaleAttemptError(f"slot {slot_id}'s last attempt is {last.get('run_id')}, not {run_id}")
            if last.get("state") is not None:
                if (last.get("state"), last.get("result")) == (str(state), result):
                    return None
                raise AttemptEndedError(f"attempt {run_id} of slot {slot_id} already ended {last.get('state')}")
            return UpdateSpec(set={"attempts": [*attempts[:-1], {**last, "state": str(state), "result": result}]})

        return self._write_slot(slot_id, end)

    def update(self, *, status: Optional[EvalInstanceStatus] = None, summary: Optional[dict[str, Any]] = None) -> None:
        """Set the eval instance's status, its summary of progress, or both."""
        self._refuse_if_released()
        _write_instance(self.eval_instance_id, self.epoch, _instance_changes(status, summary))

    def renew(self, *, now: Optional[datetime] = None) -> None:
        """Mark the lease seen now, so no other process takes it; due well within ``DRIVER_LEASE_SECONDS``."""
        self._refuse_if_released()
        now = now or datetime.now(timezone.utc)
        _write_instance(self.eval_instance_id, self.epoch,
                        {"driver": Driver(self.holder, now.isoformat(), self.take_id).to_dict()})

    def release(self, *, status: EvalInstanceStatus, summary: Optional[dict[str, Any]],
                error: Optional[dict[str, Any]] = None) -> None:
        """Set the status, which must be one an eval instance ends in, the final summary and, for a driver that failed,
        what stopped it (``error``), and let the lease go, in one write. The summary and the error are always written,
        None clearing them, so a progress summary never outlives the lease to read as final. Sent again after its
        answer was lost, it recognises its own release."""
        status = EvalInstanceStatus(status)
        if status not in ENDED_STATUSES:
            raise ValueError(f"a lease is released with the status an eval instance ends in, not {status}")
        changes = {"status": str(status), "summary": _as_stored(summary), "error": _as_stored(error), "driver": None,
                   "driver_epoch": self.epoch + 1}
        with self._lock:
            if self._slot_writes:
                raise WritesInFlightError(f"{self._slot_writes} slot writes under eval instance "
                                          f"{self.eval_instance_id}'s lease haven't ended")
            self._released = True
        if _docs().update(EVAL_INSTANCES_COLLECTION, Filter.of(id=self.eval_instance_id, driver_epoch=self.epoch),
                          UpdateSpec(set=changes)):
            return
        doc = _recorded(self.eval_instance_id)
        if doc.get("driver") is None and doc.get("driver_epoch") == self.epoch + 1:
            return  # only the holder at an epoch releases it to the next: this release landed, its answer lost
        raise LeaseLostError(
            f"eval instance {self.eval_instance_id} is at driver epoch {doc.get('driver_epoch')}, not {self.epoch}")

    def _refuse_if_released(self) -> None:
        if self._released:
            raise LeaseLostError(f"eval instance {self.eval_instance_id}'s lease at epoch {self.epoch} was released")

    @contextmanager
    def _counted(self) -> Iterator[None]:
        with self._lock:
            self._refuse_if_released()
            self._slot_writes += 1
        try:
            yield
        finally:
            with self._lock:
                self._slot_writes -= 1

    def _write_slot(self, slot_id: str, change: Callable[[dict], Optional[UpdateSpec]]) -> Slot:
        with self._counted():
            return _write_slot(self.eval_instance_id, slot_id, self.epoch, change)


def take_driver(eval_instance_id: str, holder: str, *, now: Optional[datetime] = None) -> DriverLease:
    """Take the eval instance's lease for ``holder``, from ``new_driver_holder``, at an epoch no other take has had.
    Refused with LeaseHeldError while another holder renews it. ``holder`` may take a lease it holds again, as when a
    take whose answer was lost is sent again: it gets the lease anew at the next epoch, so no two leases, in one
    process or two, ever write under one epoch.

    The take lands only on the lease as read, so a renewal that comes first wins. Taking over a lease someone held,
    rather than one released, then writes the new epoch into every slot before returning, so the earlier lease's
    holder, should it wake mid-write, can't change even a slot its successor only reads. The lease is renewed while
    the slots are written and once after, so a take that lost its lease meanwhile raises LeaseLostError rather than
    returning a lease already moved past.

    A store may answer a take that landed as one that missed, as when a resend of it finds the condition no longer
    holds; the next read then shows the lease this call wrote, by its ``take_id``, which it takes as its own rather
    than taking again. A lease another take by the same holder wrote has another ``take_id``, so it is taken anew."""
    renew_at, now = now, now or datetime.now(timezone.utc)
    take_id = secrets.token_hex(TAKE_ID_BYTES)
    ours = Driver(holder, now.isoformat(), take_id).to_dict()
    sent: Optional[tuple[int, bool]] = None  # the epoch this call last tried to take, and whether it took over
    for _ in range(_TAKE_TRIES):
        doc = _recorded(eval_instance_id)
        epoch, driver = doc.get("driver_epoch", 0), doc.get("driver")
        if sent is not None and sent[0] == epoch and driver == ours:
            return _taken(DriverLease(eval_instance_id, holder, epoch, take_id), took_over=sent[1], renew_at=renew_at)
        as_read = {"id": eval_instance_id, "driver_epoch": epoch}
        if driver:
            if driver.get("holder") != holder and not _lapsed(driver, now):
                raise LeaseHeldError(f"eval instance {eval_instance_id} is driven by {driver.get('holder')}, "
                                     f"seen at {driver.get('seen_at')}")
            as_read.update({"driver.holder": driver.get("holder"), "driver.seen_at": driver.get("seen_at")})
        if _docs().update(EVAL_INSTANCES_COLLECTION, Filter.of(**as_read),
                          UpdateSpec(set={"driver": ours, "driver_epoch": epoch + 1})):
            return _taken(DriverLease(eval_instance_id, holder, epoch + 1, take_id), took_over=bool(driver),
                          renew_at=renew_at)
        sent = (epoch + 1, bool(driver))
    raise LeaseHeldError(f"eval instance {eval_instance_id}'s lease changed hands on each of {_TAKE_TRIES} tries")


def _taken(lease: DriverLease, *, took_over: bool, renew_at: Optional[datetime]) -> DriverLease:
    if took_over:
        _fence_slots(lease, renew_at)
    return lease


def _fence_slots(lease: DriverLease, renew_at: Optional[datetime]) -> None:
    """Write the lease's epoch into every slot last written under an earlier one, renewing the lease every quarter
    lease while it goes and once at the end."""
    docs, epoch = _docs(), lease.epoch

    def fence(doc: dict) -> Optional[UpdateSpec]:
        return UpdateSpec(set={"driver_epoch": epoch}) if doc.get("driver_epoch", 0) < epoch else None

    renewed = time.monotonic()
    for doc in docs.query(EVAL_SLOTS_COLLECTION, Filter.of(eval_instance_id=lease.eval_instance_id)):
        if time.monotonic() - renewed > DRIVER_LEASE_SECONDS / 4:
            lease.renew(now=renew_at)
            renewed = time.monotonic()
        if doc.get("driver_epoch", 0) < epoch:
            compare_and_swap(docs, EVAL_SLOTS_COLLECTION,
                             Filter.of(eval_instance_id=lease.eval_instance_id, id=doc["id"]), fence,
                             counter_field="rev")
    lease.renew(now=renew_at)


def _lapsed(driver: dict, now: datetime) -> bool:
    try:
        seen = datetime.fromisoformat(driver["seen_at"])
    except (KeyError, TypeError, ValueError):
        return True
    return seen.tzinfo is None or now - seen > timedelta(seconds=DRIVER_LEASE_SECONDS)


def _instance_changes(status: Optional[EvalInstanceStatus], summary: Optional[dict[str, Any]]) -> dict:
    changes: dict[str, Any] = {}
    if status is not None:
        changes["status"] = str(EvalInstanceStatus(status))
    if summary is not None:
        changes["summary"] = _as_stored(summary)
    return changes


def _write_instance(eval_instance_id: str, epoch: int, changes: dict) -> None:
    if not _docs().update(EVAL_INSTANCES_COLLECTION, Filter.of(id=eval_instance_id, driver_epoch=epoch),
                          UpdateSpec(set=changes)):
        doc = _recorded(eval_instance_id)
        raise LeaseLostError(
            f"eval instance {eval_instance_id} is at driver epoch {doc.get('driver_epoch')}, not {epoch}")


def _write_slot(eval_instance_id: str, slot_id: str, epoch: int,
                change: Callable[[dict], Optional[UpdateSpec]]) -> Slot:
    """Apply ``change`` to the slot as read, under a compare-and-swap on its ``rev``, once the instance and the slot
    show no driver epoch later than ``epoch``. ``change`` returns None when the slot already holds what it asks."""
    docs = _docs()
    current = _recorded(eval_instance_id).get("driver_epoch", 0)
    if current != epoch:
        raise LeaseLostError(f"eval instance {eval_instance_id} is at driver epoch {current}, not {epoch}")

    def fenced(doc: dict) -> Optional[UpdateSpec]:
        if doc.get("driver_epoch", 0) > epoch:
            raise LeaseLostError(f"slot {slot_id} was written under driver epoch {doc['driver_epoch']}, after {epoch}")
        spec = change(doc)
        if spec is not None:
            spec.set = {**spec.set, "driver_epoch": epoch}
        return spec

    key = Filter.of(eval_instance_id=eval_instance_id, id=slot_id)
    written = compare_and_swap(docs, EVAL_SLOTS_COLLECTION, key, fenced, counter_field="rev")
    if written is None and (written := docs.find_one(EVAL_SLOTS_COLLECTION, key)) is None:
        raise LookupError(f"eval instance {eval_instance_id} has no slot {slot_id}")
    return Slot.from_dict(written)
