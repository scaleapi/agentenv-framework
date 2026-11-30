"""Eval instance conformance: the ``eval_instances`` and ``eval_slots`` records on any configured document store.

Each case is ``case(root)``, run with the store under test installed as the configured document store: ``root`` is
the eval id its records are rooted in, bare or in a local namespace, so the cases also hold through namespace routing.
No record in the store may use ``root`` yet: give each case its own, as this machine's local store outlives a test.
Every document store must pass every case in ``CASES``.
"""

import uuid
from datetime import datetime, timedelta, timezone

import pytest

from agent_env.config import get_config
from agent_env.eval import instance_store
from agent_env.eval.instance import (
    Attempt,
    EvalInstance,
    EvalInstanceStatus,
    EvalSettings,
    EvalSource,
    RunnerDeclarations,
    SlotState,
    SourceKind,
    attempt_key,
    new_eval_instance_id,
    planned_slots,
    slot_id,
)
from agent_env.eval.instance_store import (
    AttemptEndedError,
    AttemptRunningError,
    DriverLease,
    LeaseHeldError,
    LeaseLostError,
    StaleAttemptError,
    new_driver_holder,
)
from agent_env.store import DuplicateKeyError, Filter, UpdateSpec

T0 = datetime(2026, 11, 28, 12, tzinfo=timezone.utc)
LEASE = timedelta(seconds=instance_store.DRIVER_LEASE_SECONDS)


def an_eval_instance_and_its_slots_round_trip(root):
    instance = _instance(root, status=EvalInstanceStatus.RUNNING, settings=EvalSettings(k=2))
    slots = planned_slots(instance.id, [(f"{root}/tasks/a", 2), (f"{root}/tasks/b", 5)], k=2)
    instance_store.create_eval_instance(instance, slots)

    assert instance_store.get_eval_instance(instance.id) == instance
    assert instance_store.get_slots(instance.id) == slots
    assert [slot.id for slot in slots] == [
        f"{root}/tasks/a@2#1", f"{root}/tasks/b@5#1", f"{root}/tasks/a@2#2", f"{root}/tasks/b@5#2"]
    assert instance_store.get_eval_instance(f"{root}-missing0") is None


def slot_and_attempt_ids_count_from_one(root):
    instance = created_instance(root, k=3)
    slot = f"{root}/tasks/a@2#1"
    assert [s.id for s in instance_store.get_slots(instance.id)] == [slot, f"{root}/tasks/a@2#2", f"{root}/tasks/a@2#3"]
    assert attempt_key(instance.id, slot, 1) == f"{instance.id}:{slot}:1" != attempt_key(instance.id, slot, 2)
    for refused in (lambda: slot_id(f"{root}/tasks/a", 2, 0), lambda: attempt_key(instance.id, slot, 0),
                    lambda: planned_slots(instance.id, [(f"{root}/tasks/a", 2)], k=0),
                    lambda: planned_slots(instance.id, [(f"{root}/tasks/a", 2), (f"{root}/tasks/a", 2)], k=1)):
        with pytest.raises(ValueError):
            refused()
    assert len(planned_slots(instance.id, [(f"{root}/tasks/a", 2), (f"{root}/tasks/a", 3)], k=2)) == 4


def one_process_drives_an_eval_instance_at_a_time(root):
    """Another process takes the lease only once its holder stops renewing it, and then writes its epoch into every
    slot; every write under the lease it lost is refused, and releasing the lease moves the epoch on too. A holder
    taking its lease again, as a resent take does, takes it anew at the next epoch, so its earlier lease writes no
    more."""
    instance = created_instance(root, k=2)
    slot = f"{root}/tasks/a@2#1"
    superseded = instance_store.take_driver(instance.id, "first", now=T0)
    first = instance_store.take_driver(instance.id, "first", now=T0)
    assert (superseded.epoch, first.epoch) == (1, 2)
    assert {s.driver_epoch for s in instance_store.get_slots(instance.id)} == {2}
    with pytest.raises(LeaseLostError):
        superseded.append_attempt(slot, _attempt("superseded"), n=1)
    with pytest.raises(LeaseHeldError):
        instance_store.take_driver(instance.id, "second", now=T0 + LEASE)
    first.renew(now=T0 + LEASE / 2)
    with pytest.raises(LeaseHeldError):
        instance_store.take_driver(instance.id, "second", now=T0 + LEASE * 1.2)
    second = instance_store.take_driver(instance.id, "second", now=T0 + LEASE * 1.6)
    assert second.epoch == 3
    assert {s.driver_epoch for s in instance_store.get_slots(instance.id)} == {3}

    for stale_write in (
        lambda: first.renew(),
        lambda: first.update(status=EvalInstanceStatus.RUNNING),
        lambda: first.append_attempt(slot, _attempt("late"), n=1),
        lambda: first.release(status=EvalInstanceStatus.FINISHED, summary=None),
    ):
        with pytest.raises(LeaseLostError):
            stale_write()
    held = instance_store.get_eval_instance(instance.id)
    assert (held.driver.holder, held.driver_epoch, held.status) == ("second", 3, EvalInstanceStatus.PLANNING)
    assert instance_store.get_slot(instance.id, slot).attempts == []

    second.release(status=EvalInstanceStatus.FINISHED, summary=None)
    second.release(status=EvalInstanceStatus.FINISHED, summary=None)
    released = instance_store.get_eval_instance(instance.id)
    assert (released.driver, released.driver_epoch, released.status) == (None, 4, EvalInstanceStatus.FINISHED)
    third = instance_store.take_driver(instance.id, "third", now=T0 + LEASE * 1.7)
    assert third.epoch == 5
    # a released lease leaves no one to fence
    assert {s.driver_epoch for s in instance_store.get_slots(instance.id)} == {3}
    with pytest.raises(LookupError):
        instance_store.take_driver(f"{root}-missing0", "first")


def a_released_lease_takes_no_further_write(root):
    instance, lease = driven_instance(root)
    slot = f"{root}/tasks/a@2#1"
    lease.release(status=EvalInstanceStatus.FINISHED, summary={"graded": 0})
    for after in (lambda: lease.append_attempt(slot, _attempt("late"), n=1), lambda: lease.renew(),
                  lambda: lease.update(summary={"graded": 1})):
        with pytest.raises(LeaseLostError):
            after()
    assert instance_store.get_eval_instance(instance.id).final_summary == {"graded": 0}
    assert instance_store.get_slot(instance.id, slot).attempts == []


def a_slot_written_under_a_later_epoch_refuses_an_earlier_one(root):
    """As when a driver read the instance's epoch just before another took the lease over, and writes the slot after
    its successor did."""
    instance, lease = driven_instance(root)
    slot = f"{root}/tasks/a@2#1"
    get_config().get_document_store().update(
        instance_store.EVAL_SLOTS_COLLECTION, Filter.of(eval_instance_id=instance.id, id=slot),
        UpdateSpec(set={"driver_epoch": lease.epoch + 2}))
    with pytest.raises(LeaseLostError):
        lease.append_attempt(slot, _attempt("late"), n=1)
    assert instance_store.get_slot(instance.id, slot).attempts == []


def attempts_are_numbered_and_never_replace_earlier_ones(root):
    instance, lease = driven_instance(root, k=2)
    slot, other = f"{root}/tasks/a@2#1", f"{root}/tasks/a@2#2"
    first, second = _attempt("first"), _attempt("second")

    assert lease.append_attempt(slot, first, n=1).attempts == [first]
    for sent_again in (1, 2):  # as a retry that read the slot again after its first send landed would number it
        assert lease.append_attempt(slot, first, n=sent_again).attempts == [first]
    assert instance_store.get_slot(instance.id, slot).state is SlotState.RUNNING
    interrupted = {"cause": "interrupted"}
    lease.end_attempt(slot, first.run_id, SlotState.INTERRUPTED, interrupted)
    for taken_or_skipped in (1, 3, 0):
        with pytest.raises(StaleAttemptError):
            lease.append_attempt(slot, second, n=taken_or_skipped)
    lease.append_attempt(slot, second, n=2)
    graded = lease.end_attempt(slot, second.run_id, SlotState.GRADED, {"result": "passed"})

    assert [(a.run_id, a.state, a.result) for a in graded.attempts] == [
        (first.run_id, SlotState.INTERRUPTED, interrupted), (second.run_id, SlotState.GRADED, {"result": "passed"})]
    assert (graded.state, graded.result, graded.driver_epoch) == (SlotState.GRADED, {"result": "passed"}, lease.epoch)
    assert instance_store.get_slot(instance.id, slot) == graded

    reused = Attempt(run_id="run-reused", instance_id="task-reused", state=SlotState.GRADED,
                     result={"result": "passed"})
    assert lease.append_attempt(other, reused, n=1).state is SlotState.GRADED
    with pytest.raises(ValueError):
        lease.append_attempt(other, Attempt("run-x", "task-x", state=SlotState.RUNNING), n=2)


def an_attempt_ends_once(root):
    """Ending it again the same way, as a write sent again after its answer was lost does, changes nothing; ending it
    another way is refused, so nothing rewrites how a run ended."""
    instance, lease = driven_instance(root)
    slot = f"{root}/tasks/a@2#1"
    run = _attempt("first")
    lease.append_attempt(slot, run, n=1)
    graded = lease.end_attempt(slot, run.run_id, SlotState.GRADED, {"result": "passed"})
    assert lease.end_attempt(slot, run.run_id, SlotState.GRADED, {"result": "passed"}) == graded
    for another_way in ((SlotState.INTERRUPTED, {"result": "passed"}), (SlotState.GRADED, {"result": "failed"}),
                        (SlotState.GRADED, None)):
        with pytest.raises(AttemptEndedError):
            lease.end_attempt(slot, run.run_id, *another_way)
    assert instance_store.get_slot(instance.id, slot) == graded


def a_result_lands_only_for_the_slots_last_attempt(root):
    """So a late result from an attempt a retry replaced never overwrites the slot."""
    instance, lease = driven_instance(root, k=2)
    slot, untouched = f"{root}/tasks/a@2#1", f"{root}/tasks/a@2#2"
    first, second = _attempt("first"), _attempt("second")
    lease.append_attempt(slot, first, n=1)
    lease.end_attempt(slot, first.run_id, SlotState.INTERRUPTED, {"cause": "interrupted"})
    lease.append_attempt(slot, second, n=2)

    for stale in (first.run_id, "run-never"):
        with pytest.raises(StaleAttemptError):
            lease.end_attempt(slot, stale, SlotState.GRADED)
    with pytest.raises(StaleAttemptError):
        lease.end_attempt(untouched, first.run_id, SlotState.GRADED)
    for not_an_end in (SlotState.RUNNING, SlotState.PLANNED):
        with pytest.raises(ValueError):
            lease.end_attempt(slot, second.run_id, not_an_end)
    assert instance_store.get_slot(instance.id, slot).state is SlotState.RUNNING
    assert instance_store.get_slot(instance.id, untouched).state is SlotState.PLANNED
    with pytest.raises(LookupError):
        lease.end_attempt(f"{root}/tasks/never@1#1", "run-never", SlotState.GRADED)


def a_slot_takes_a_new_attempt_only_once_its_last_has_ended(root):
    """So a slot never has two runs live: the earlier one's result could never land, and its sandbox would run on."""
    instance, lease = driven_instance(root)
    slot = f"{root}/tasks/a@2#1"
    first, second = _attempt("first"), _attempt("second")
    lease.append_attempt(slot, first, n=1)
    with pytest.raises(AttemptRunningError):
        lease.append_attempt(slot, second, n=2)
    assert [a.run_id for a in instance_store.get_slot(instance.id, slot).attempts] == [first.run_id]
    lease.end_attempt(slot, first.run_id, SlotState.CANCELLED)
    assert [a.run_id for a in lease.append_attempt(slot, second, n=2).attempts] == [first.run_id, second.run_id]


def a_lease_is_released_with_an_ending_status_and_its_final_summary(root):
    """The release writes the summary it is given, None clearing it, so a progress summary never reads as final; and it
    takes only a status an eval instance ends in, so no released instance reads as running."""
    instance, lease = driven_instance(root)
    lease.update(status=EvalInstanceStatus.RUNNING, summary={"graded": 3})
    for not_an_end in (EvalInstanceStatus.RUNNING, EvalInstanceStatus.PLANNING):
        with pytest.raises(ValueError):
            lease.release(status=not_an_end, summary=None)
    still = instance_store.get_eval_instance(instance.id)
    assert (still.status, still.driver_epoch, still.summary) == (EvalInstanceStatus.RUNNING, lease.epoch, {"graded": 3})

    lease.release(status=EvalInstanceStatus.INTERRUPTED, summary=None)
    released = instance_store.get_eval_instance(instance.id)
    assert (released.status, released.driver, released.summary, released.final_summary) == (
        EvalInstanceStatus.INTERRUPTED, None, None, None)


def a_summary_is_final_once_no_driver_holds_the_eval_instance(root):
    """While a driver holds the lease its summary is progress; the one it releases the lease with is final."""
    instance, lease = driven_instance(root)
    lease.update(status=EvalInstanceStatus.RUNNING, summary={"graded": 0})
    running = instance_store.get_eval_instance(instance.id)
    assert (running.status, running.summary, running.final_summary) == (EvalInstanceStatus.RUNNING, {"graded": 0}, None)

    lease.release(status=EvalInstanceStatus.FINISHED, summary={"graded": 1})
    finished = instance_store.get_eval_instance(instance.id)
    assert (finished.status, finished.final_summary) == (EvalInstanceStatus.FINISHED, {"graded": 1})

    instance_store.take_driver(instance.id, new_driver_holder())
    assert instance_store.get_eval_instance(instance.id).final_summary is None


def each_eval_instance_keeps_its_own_slots_and_lease(root):
    first, lease = driven_instance(root)
    second = created_instance(root)
    slot = f"{root}/tasks/a@2#1"
    lease.append_attempt(slot, _attempt("first"), n=1)

    assert instance_store.get_slot(first.id, slot).state is SlotState.RUNNING
    assert instance_store.get_slot(second.id, slot).state is SlotState.PLANNED
    assert {s.eval_instance_id for s in instance_store.get_slots(second.id)} == {second.id}
    with pytest.raises(LeaseLostError):
        DriverLease(second.id, lease.holder, lease.epoch).append_attempt(slot, _attempt("first"), n=1)


def a_creation_stopped_partway_is_not_seen_and_running_it_again_finishes_it(root):
    """The slots are written before the instance, so slots left without one are read by nobody."""
    instance = _instance(root, settings=EvalSettings(k=2))
    slots = planned_slots(instance.id, [(f"{root}/tasks/a", 2), (f"{root}/tasks/b", 2)], k=2)
    instance_store.ensure_indexes()
    for slot in slots[:3]:
        get_config().get_document_store().insert(instance_store.EVAL_SLOTS_COLLECTION, slot.to_dict())

    assert instance_store.get_eval_instance(instance.id) is None
    assert instance.id not in [i.id for i in instance_store.list_eval_instances(eval_id=root)]
    for unrecorded in (lambda: instance_store.get_slots(instance.id),
                       lambda: instance_store.get_slot(instance.id, slots[0].id),
                       lambda: instance_store.take_driver(instance.id, "early"),
                       lambda: DriverLease(instance.id, "early", 0).append_attempt(slots[0].id, _attempt("x"), n=1)):
        with pytest.raises(LookupError):
            unrecorded()

    instance_store.create_eval_instance(instance, slots)
    instance_store.create_eval_instance(instance, slots)
    assert instance_store.get_eval_instance(instance.id) == instance
    assert instance_store.get_slots(instance.id) == slots


def a_different_record_under_a_recorded_id_is_refused_and_writes_nothing(root):
    instance = created_instance(root)
    planned = planned_slots(instance.id, [(f"{root}/tasks/a", 2)], k=1)
    more = planned_slots(instance.id, [(f"{root}/tasks/a", 2), (f"{root}/tasks/b", 2)], k=2)
    for differing in ((_instance(root, id=instance.id, settings=EvalSettings(k=9)), more), (instance, more),
                      (instance, [])):
        with pytest.raises(DuplicateKeyError):
            instance_store.create_eval_instance(*differing)
    assert instance_store.get_slots(instance.id) == planned
    assert instance_store.get_eval_instance(instance.id) == instance

    lease = instance_store.take_driver(instance.id, new_driver_holder())
    lease.append_attempt(planned[0].id, _attempt("first"), n=1)
    with pytest.raises(DuplicateKeyError):
        instance_store.create_eval_instance(instance, planned)
    assert len(instance_store.get_slot(instance.id, planned[0].id).attempts) == 1


def results_and_summaries_are_stored_as_json_without_per_run_secrets(root):
    """Tuples become lists and keys text on every backend alike, and what JSON can't hold is refused before any
    write. Per-run secrets are stripped as the run index strips them; a bare env: or secret: reference names one and is
    kept."""
    instance, lease = driven_instance(root)
    slot = f"{root}/tasks/a@2#1"
    run, unstored = _attempt("first"), _attempt("second")
    lease.append_attempt(slot, run, n=1)
    result = {"pins": ("a", 1), 7: "seven",
              "overrides": {"litellm_api_key": "sk-not-stored", "judge_litellm_api_key": "env:JUDGE_KEY"}}
    ended = lease.end_attempt(slot, run.run_id, SlotState.GRADED, result)
    assert ended.result == {"pins": ["a", 1], "7": "seven", "overrides": {"judge_litellm_api_key": "env:JUDGE_KEY"}}
    lease.update(summary={"keys": ({"usersim_api_key": "sk-not-stored"},)})
    assert instance_store.get_eval_instance(instance.id).summary == {"keys": [{}]}

    lease.append_attempt(slot, unstored, n=2)
    for unstorable in ({"seen": {"a"}}, {"score": float("nan")}):
        with pytest.raises((TypeError, ValueError)):
            lease.end_attempt(slot, unstored.run_id, SlotState.GRADED, unstorable)
        with pytest.raises((TypeError, ValueError)):
            lease.release(status=EvalInstanceStatus.FINISHED, summary=unstorable)
    assert instance_store.get_slot(instance.id, slot).state is SlotState.RUNNING
    assert instance_store.get_eval_instance(instance.id).driver_epoch == lease.epoch


def a_slot_must_name_a_task_in_its_eval_instances_namespace(root):
    """So an eval's records all live in one store, the local one for an @local or @hf eval."""
    elsewhere = "tasks/a" if root.startswith("@") else "@local/~/elsewhere/tasks/a"
    instance = _instance(root)
    with pytest.raises(ValueError):
        instance_store.create_eval_instance(instance, planned_slots(instance.id, [(elsewhere, 1)], k=1))
    assert instance_store.get_eval_instance(instance.id) is None


def eval_instances_list_newest_first_and_by_eval(root):
    other_root = f"{root}-other"
    times = ["2026-11-27T10:00:00+00:00", "2026-11-27T05:01:00.5-05:00", "2026-11-27T10:02:00Z"]
    made = [created_instance(root, created_at=when) for when in times]
    other = created_instance(other_root, created_at="2026-11-27T10:05:00+00:00")

    ours = instance_store.list_eval_instances(eval_id=root)
    assert [i.id for i in ours] == [i.id for i in reversed(made)]
    assert made[1].created_at == "2026-11-27T10:01:00.500000+00:00"
    assert [i.id for i in instance_store.list_eval_instances(eval_id=root, limit=1, offset=1)] == [made[1].id]
    mine = {i.id for i in (*made, other)}
    every = [i.id for i in instance_store.list_eval_instances(limit=0) if i.id in mine]
    assert every == [other.id, *(i.id for i in reversed(made))]


def an_unknown_status_state_kind_or_time_is_refused_when_written(root):
    for instance in (_instance(root, status="done"), _instance(root, source=EvalSource(kind="folder", eval_id=root)),
                     _instance(root, created_at="2026-11-27T10:00:00"), _instance(root, created_at="yesterday")):
        with pytest.raises(ValueError):
            instance_store.create_eval_instance(instance, [])
        assert instance_store.get_eval_instance(instance.id) is None

    instance, lease = driven_instance(root)
    slot = f"{root}/tasks/a@2#1"
    run = _attempt("first")
    lease.append_attempt(slot, run, n=1)
    for unknown in (lambda: lease.end_attempt(slot, run.run_id, "passed"),
                    lambda: lease.update(status="done"),
                    lambda: lease.release(status="done", summary=None)):
        with pytest.raises(ValueError):
            unknown()
    stored = instance_store.get_eval_instance(instance.id)
    assert (stored.status, stored.driver_epoch) == (EvalInstanceStatus.PLANNING, lease.epoch)
    assert instance_store.get_slot(instance.id, slot).state is SlotState.RUNNING


def a_record_a_newer_version_wrote_loads_and_keeps_what_this_one_doesnt_know(root):
    """Several versions share a store, so values this one doesn't know load as stored rather than failing a listing,
    and a write by this version leaves the fields it doesn't know in place."""
    instance = created_instance(root)
    docs = get_config().get_document_store()
    newer_id = f"{instance.id}n"
    docs.insert(instance_store.EVAL_INSTANCES_COLLECTION, {
        **instance.to_dict(), "id": newer_id, "status": "paused", "created_at": "2026-11-27 10:00:00",
        "source": {**instance.source.to_dict(), "kind": "workspace"}, "labels": ["nightly"]})
    docs.insert(instance_store.EVAL_SLOTS_COLLECTION, {
        **planned_slots(newer_id, [(f"{root}/tasks/a", 2)], k=1)[0].to_dict(), "id": "a newer scheme's id",
        "attempts": [{"run_id": "run-1", "instance_id": "task-1", "state": None, "cost": 1.5}], "flags": ["x"]})

    loaded = instance_store.get_eval_instance(newer_id)
    assert (loaded.status, loaded.source.kind, loaded.created_at) == ("paused", "workspace", "2026-11-27 10:00:00")
    assert newer_id in [i.id for i in instance_store.list_eval_instances(eval_id=root)]
    [slot] = instance_store.get_slots(newer_id)
    assert (slot.id, slot.state) == ("a newer scheme's id", SlotState.RUNNING)

    lease = instance_store.take_driver(newer_id, new_driver_holder())
    lease.end_attempt(slot.id, "run-1", SlotState.GRADED, {"result": "passed"})
    lease.update(summary={"graded": 1})
    kept = docs.find_one(instance_store.EVAL_SLOTS_COLLECTION, Filter.of(eval_instance_id=newer_id, id=slot.id))
    assert (kept["flags"], kept["attempts"][0]["cost"], kept["attempts"][0]["state"]) == (["x"], 1.5, "graded")
    assert docs.find_one(instance_store.EVAL_INSTANCES_COLLECTION, Filter.of(id=newer_id))["labels"] == ["nightly"]

    docs.insert(instance_store.EVAL_SLOTS_COLLECTION, {
        **planned_slots(newer_id, [(f"{root}/tasks/b", 2)], k=1)[0].to_dict(),
        "attempts": [{"run_id": "run-2", "instance_id": "task-2", "state": "queued"}]})
    assert instance_store.get_slot(newer_id, f"{root}/tasks/b@2#1").state == "queued"


CASES = [
    an_eval_instance_and_its_slots_round_trip,
    slot_and_attempt_ids_count_from_one,
    one_process_drives_an_eval_instance_at_a_time,
    a_released_lease_takes_no_further_write,
    a_slot_written_under_a_later_epoch_refuses_an_earlier_one,
    attempts_are_numbered_and_never_replace_earlier_ones,
    an_attempt_ends_once,
    a_result_lands_only_for_the_slots_last_attempt,
    a_slot_takes_a_new_attempt_only_once_its_last_has_ended,
    a_lease_is_released_with_an_ending_status_and_its_final_summary,
    a_summary_is_final_once_no_driver_holds_the_eval_instance,
    each_eval_instance_keeps_its_own_slots_and_lease,
    a_creation_stopped_partway_is_not_seen_and_running_it_again_finishes_it,
    a_different_record_under_a_recorded_id_is_refused_and_writes_nothing,
    results_and_summaries_are_stored_as_json_without_per_run_secrets,
    a_slot_must_name_a_task_in_its_eval_instances_namespace,
    eval_instances_list_newest_first_and_by_eval,
    an_unknown_status_state_kind_or_time_is_refused_when_written,
    a_record_a_newer_version_wrote_loads_and_keeps_what_this_one_doesnt_know,
]


def _instance(root, **fields) -> EvalInstance:
    return EvalInstance(**{
        "id": new_eval_instance_id(root),
        "source": EvalSource(kind=SourceKind.EVAL, eval_id=root, eval_version=3),
        "settings": EvalSettings(k=1),
        "runner": RunnerDeclarations(type="local"),
        "created_at": "2026-11-27T10:00:00+00:00",
        **fields,
    })


def created_instance(root, k=1, **fields) -> EvalInstance:
    instance = _instance(root, settings=EvalSettings(k=k), **fields)
    instance_store.create_eval_instance(instance, planned_slots(instance.id, [(f"{root}/tasks/a", 2)], k=k))
    return instance


def driven_instance(root, k=1) -> tuple[EvalInstance, DriverLease]:
    """A created eval instance and a lease taken on it."""
    instance = created_instance(root, k=k)
    return instance, instance_store.take_driver(instance.id, new_driver_holder())


def _attempt(name) -> Attempt:
    return Attempt(run_id=f"run-{name}-{uuid.uuid4().hex[:8]}", instance_id=f"task-{name}")
