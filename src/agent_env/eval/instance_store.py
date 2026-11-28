"""Eval instances and their slots in the configured document store: ``eval_instances`` holds one record per eval run,
``eval_slots`` one document per slot, keyed by its eval instance, so no document grows with the number of slots.

An eval instance's own document is what makes its slots count: creating one writes the slots first and the instance
last, so a creation stopped partway leaves only slots that nothing reads, and running it again finishes it.

After that one process at a time drives it, holding its lease. ``take_driver`` takes the lease when no process holds it
or its holder hasn't renewed it for ``DRIVER_LEASE_SECONDS``, and returns the instance's new ``driver_epoch``; every
later write names that epoch and is refused with LeaseLostError once the lease has moved on. A slot write checks the
instance's epoch, then compare-and-swaps the slot against the slot as read, refusing it as well when the slot carries
a later epoch. Taking over from a holder that stopped renewing writes the new epoch into every slot before the take
returns, so a driver that missed losing its lease can't change a slot after its successor took over. ``release_driver`` sets the status
and the final summary and lets the lease go in one write.

Every write can be sent again after its answer was lost: a take or release that already landed is recognised, an
attempt already on the slot isn't added twice, and the other writes set values. Records go through JSON before they
are written, without the per-run secrets the run index strips (``task_step.context._REDACTED_KEYS``). An eval
instance's slots must name tasks in its own namespace, so an ``@local`` or ``@hf`` eval's records all stay in this
machine's local store and a registry eval's in the configured one.
"""

from __future__ import annotations

import json
import time
from datetime import datetime, timedelta, timezone
from typing import Any, Callable, Iterable, Optional

from agent_env.config import get_config
from agent_env.eval.instance import (
    ENDED_STATES,
    Attempt,
    Driver,
    EvalInstance,
    EvalInstanceStatus,
    Slot,
    SlotState,
)
from agent_env.store import DuplicateKeyError, Filter, Sort, UpdateSpec, compare_and_swap
from agent_env.store.ids import local_namespace
from agent_env.task_step.context import _strip_redacted_keys

EVAL_INSTANCES_COLLECTION = "eval_instances"
EVAL_SLOTS_COLLECTION = "eval_slots"
DRIVER_LEASE_SECONDS = 120  # as long as a run's owner lease; a driver renews well within it

_TAKE_TRIES = 20
_indexed = None


class StaleAttemptError(RuntimeError):
    """A write for an attempt the slot isn't at: a result for one a later attempt replaced, or an attempt numbered
    other than next."""


class LeaseHeldError(RuntimeError):
    """Another process holds the eval instance's lease and renewed it recently."""


class LeaseLostError(RuntimeError):
    """A write under a lease the eval instance has moved past: another process took it, or it was released."""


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
    return _strip_redacted_keys(json.loads(json.dumps(doc, allow_nan=False)))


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
    return sorted((Slot.from_dict(doc) for doc in docs), key=lambda slot: (slot.replica, slot.task_id, slot.task_version))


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


def take_driver(eval_instance_id: str, holder: str, *, now: Optional[datetime] = None) -> int:
    """Take the eval instance's lease for ``holder``, a name no other process uses, and return the epoch to write
    under. Refused with LeaseHeldError while another holder renews it; a lease ``holder`` holds already, as when a
    take that landed is sent again, keeps its epoch.

    The take lands only on the lease as read, so a renewal that comes first wins. Taking over from a holder that
    stopped renewing, rather than one that released the lease, then writes the new epoch into every slot before
    returning, so that holder, should it wake mid-write, can't change even a slot its successor only reads; a take
    sent again finishes that. The lease is renewed while the slots are written and once after, so a take that lost
    its lease meanwhile raises LeaseLostError rather than returning an epoch already moved past."""
    renew_at, now = now, now or datetime.now(timezone.utc)
    for _ in range(_TAKE_TRIES):
        doc = _recorded(eval_instance_id)
        epoch, driver = doc.get("driver_epoch", 0), doc.get("driver")
        if driver and driver.get("holder") == holder:
            _fence_slots(eval_instance_id, epoch, holder, renew_at)
            return epoch
        as_read = {"id": eval_instance_id, "driver_epoch": epoch}
        if driver:
            if not _lapsed(driver, now):
                raise LeaseHeldError(f"eval instance {eval_instance_id} is driven by {driver.get('holder')}, "
                                     f"seen at {driver.get('seen_at')}")
            as_read.update({"driver.holder": driver.get("holder"), "driver.seen_at": driver.get("seen_at")})
        taken = UpdateSpec(set={"driver": Driver(holder, now.isoformat()).to_dict(), "driver_epoch": epoch + 1})
        if _docs().update(EVAL_INSTANCES_COLLECTION, Filter.of(**as_read), taken):
            if driver:
                _fence_slots(eval_instance_id, epoch + 1, holder, renew_at)
            return epoch + 1
    raise LeaseHeldError(f"eval instance {eval_instance_id}'s lease changed hands on each of {_TAKE_TRIES} tries")


def _fence_slots(eval_instance_id: str, epoch: int, holder: str, renew_at: Optional[datetime]) -> None:
    """Write ``epoch`` into every slot last written under an earlier one, renewing the lease taken at ``epoch`` every
    quarter lease while it goes and once at the end."""
    docs = _docs()

    def fence(doc: dict) -> Optional[UpdateSpec]:
        return UpdateSpec(set={"epoch": epoch}) if doc.get("epoch", 0) < epoch else None

    renewed = time.monotonic()
    for doc in docs.query(EVAL_SLOTS_COLLECTION, Filter.of(eval_instance_id=eval_instance_id)):
        if time.monotonic() - renewed > DRIVER_LEASE_SECONDS / 4:
            renew_driver(eval_instance_id, epoch, holder, now=renew_at)
            renewed = time.monotonic()
        if doc.get("epoch", 0) < epoch:
            compare_and_swap(docs, EVAL_SLOTS_COLLECTION, Filter.of(eval_instance_id=eval_instance_id, id=doc["id"]),
                             fence, counter_field="rev")
    renew_driver(eval_instance_id, epoch, holder, now=renew_at)


def _lapsed(driver: dict, now: datetime) -> bool:
    try:
        seen = datetime.fromisoformat(driver["seen_at"])
    except (KeyError, TypeError, ValueError):
        return True
    return seen.tzinfo is None or now - seen > timedelta(seconds=DRIVER_LEASE_SECONDS)


def renew_driver(eval_instance_id: str, epoch: int, holder: str, *, now: Optional[datetime] = None) -> None:
    """Mark the lease taken at ``epoch`` seen now, so no other process takes it."""
    now = now or datetime.now(timezone.utc)
    _write_instance(eval_instance_id, epoch, {"driver": Driver(holder, now.isoformat()).to_dict()})


def update_eval_instance(eval_instance_id: str, epoch: int, *, status: Optional[EvalInstanceStatus] = None,
                         summary: Optional[dict[str, Any]] = None) -> None:
    """Set the eval instance's status, its summary of progress, or both, under the lease taken at ``epoch``."""
    _write_instance(eval_instance_id, epoch, _instance_changes(status, summary))


def release_driver(eval_instance_id: str, epoch: int, *, status: Optional[EvalInstanceStatus] = None,
                   summary: Optional[dict[str, Any]] = None) -> None:
    """Set the status and the final summary, and let the lease taken at ``epoch`` go, in one write."""
    changes = {**_instance_changes(status, summary), "driver": None, "driver_epoch": epoch + 1}
    if _docs().update(EVAL_INSTANCES_COLLECTION, Filter.of(id=eval_instance_id, driver_epoch=epoch),
                      UpdateSpec(set=changes)):
        return
    doc = _recorded(eval_instance_id)
    if doc.get("driver") is None and doc.get("driver_epoch") == epoch + 1:
        return  # only the holder at epoch releases it to epoch + 1: this release landed, its answer lost
    raise LeaseLostError(f"eval instance {eval_instance_id} is at driver epoch {doc.get('driver_epoch')}, not {epoch}")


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


def append_attempt(eval_instance_id: str, slot_id: str, attempt: Attempt, *, n: int, epoch: int) -> Slot:
    """Add ``attempt`` as the slot's attempt ``n``, after its earlier ones, which it never replaces. A run already on
    the slot, as when a write that landed is sent again, isn't added twice; otherwise ``n`` must be the slot's next
    attempt, or the write is refused with StaleAttemptError."""
    if attempt.state is not None and attempt.state not in ENDED_STATES:
        raise ValueError(f"an attempt is added running or as it ended, not {attempt.state!r}")
    added = _as_stored(attempt.to_dict())

    def add(doc: dict) -> Optional[UpdateSpec]:
        attempts = doc.get("attempts") or []
        if any(a.get("run_id") == attempt.run_id for a in attempts):
            return None
        if len(attempts) != n - 1:
            raise StaleAttemptError(f"slot {slot_id} has {len(attempts)} attempts, so {attempt.run_id} isn't attempt {n}")
        return UpdateSpec(push={"attempts": [added]})

    return _write_slot(eval_instance_id, slot_id, epoch, add)


def end_attempt(eval_instance_id: str, slot_id: str, run_id: str, state: SlotState, result: Optional[dict] = None,
                *, epoch: int) -> Slot:
    """Record how the run ``run_id`` ended and its result, refused with StaleAttemptError unless it is still the
    slot's last attempt, so a late result from an attempt a retry replaced never lands."""
    state = SlotState(state)
    if state not in ENDED_STATES:
        raise ValueError(f"an attempt ends {', '.join(ENDED_STATES)}, not {state}")
    result = _as_stored(result)

    def end(doc: dict) -> UpdateSpec:
        attempts = doc.get("attempts") or []
        last = attempts[-1] if attempts else {}
        if last.get("run_id") != run_id:
            raise StaleAttemptError(f"slot {slot_id}'s last attempt is {last.get('run_id')}, not {run_id}")
        return UpdateSpec(set={"attempts": [*attempts[:-1], {**last, "state": str(state), "result": result}]})

    return _write_slot(eval_instance_id, slot_id, epoch, end)


def _write_slot(eval_instance_id: str, slot_id: str, epoch: int,
                change: Callable[[dict], Optional[UpdateSpec]]) -> Slot:
    """Apply ``change`` to the slot as read, under a compare-and-swap on its ``rev``, once the instance and the slot
    show no driver epoch later than ``epoch``. ``change`` returns None when the slot already holds what it asks."""
    docs = _docs()
    current = _recorded(eval_instance_id).get("driver_epoch", 0)
    if current != epoch:
        raise LeaseLostError(f"eval instance {eval_instance_id} is at driver epoch {current}, not {epoch}")

    def fenced(doc: dict) -> Optional[UpdateSpec]:
        if doc.get("epoch", 0) > epoch:
            raise LeaseLostError(f"slot {slot_id} was written under driver epoch {doc['epoch']}, after {epoch}")
        spec = change(doc)
        if spec is not None:
            spec.set = {**spec.set, "epoch": epoch}
        return spec

    key = Filter.of(eval_instance_id=eval_instance_id, id=slot_id)
    written = compare_and_swap(docs, EVAL_SLOTS_COLLECTION, key, fenced, counter_field="rev")
    if written is None and (written := docs.find_one(EVAL_SLOTS_COLLECTION, key)) is None:
        raise LookupError(f"eval instance {eval_instance_id} has no slot {slot_id}")
    return Slot.from_dict(written)
