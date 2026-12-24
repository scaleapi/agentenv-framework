"""Eval instances and their slots: the conformance kit on SQLite and through namespace routing, where an ``@local`` or
``@hf`` eval's records land in this machine's local store and a registry eval's in the configured one."""

import dataclasses
import os
import socket
from types import SimpleNamespace

import pytest

from agent_env.config import configure, get_config, reset_config
from agent_env.eval import instance_store
from agent_env.eval.instance import (
    ID_SUFFIX_CHARS,
    Attempt,
    Driver,
    EvalInstance,
    EvalInstanceStatus,
    EvalSettings,
    EvalSource,
    RunnerDeclarations,
    Slot,
    SlotState,
    SourceKind,
    new_eval_instance_id,
    planned_slots,
)
from agent_env.eval.instance_store import LeaseHeldError, LeaseLostError, WritesInFlightError, new_driver_holder
from agent_env.eval.lock import IntentLock, LockedRead, RoleModel, TaskLock, UnreadRef
from agent_env.runner.local_runner import LocalRunner
from agent_env.store import Filter, LocalSqliteDocumentStore
from agent_env.store.routing import RoutingDocumentStore
from tst.store import eval_instance_conformance
from tst.store.eval_instance_conformance import LEASE, T0

REGISTRY_EVAL = "evals/smoke"
LOCAL_EVAL = "@local/~/bundle/evals/smoke"
HUB_EVAL = "@hf/acme/ds/hello/evals/smoke"


@pytest.fixture
def sqlite(tmp_path):
    configure(document_store=LocalSqliteDocumentStore(str(tmp_path / "documents.db")))
    yield
    reset_config()


@pytest.fixture
def routed(tmp_path, cli_routing):
    """A configured store standing in for a shared one, routed beside this machine's local stores."""
    configured = LocalSqliteDocumentStore(str(tmp_path / "configured.db"))
    configure(document_store=configured)
    router = get_config().get_document_store()
    assert isinstance(router, RoutingDocumentStore)
    yield router, configured
    reset_config()


@pytest.mark.parametrize("case", eval_instance_conformance.CASES, ids=lambda case: case.__name__)
def test_sqlite_passes_the_eval_instance_conformance_kit(case, sqlite):
    case(REGISTRY_EVAL)


@pytest.mark.parametrize("root", [REGISTRY_EVAL, LOCAL_EVAL, HUB_EVAL], ids=["registry", "local", "hf"])
@pytest.mark.parametrize("case", eval_instance_conformance.CASES, ids=lambda case: case.__name__)
def test_routing_passes_the_eval_instance_conformance_kit(case, root, routed):
    case(root)


@pytest.mark.parametrize("root, namespace", [(LOCAL_EVAL, "local"), (HUB_EVAL, "hf")])
def test_a_local_evals_records_stay_in_its_namespaces_store(root, namespace, routed):
    router, configured = routed
    instance = _instance(root)
    instance_store.create_eval_instance(instance, planned_slots(instance.id, [(f"{root}/tasks/a", 1)], k=2))
    lease = instance_store.take_driver(instance.id, new_driver_holder())
    lease.append_attempt(f"{root}/tasks/a@1#2", Attempt("run-1", "task-1"), n=1)
    lease.release(status=EvalInstanceStatus.FINISHED, summary={"graded": 0})

    local = router.namespaces[namespace]
    assert instance.id.startswith(root)
    [stored] = local.query(instance_store.EVAL_INSTANCES_COLLECTION, Filter())
    assert (stored["id"], stored["status"], stored["driver_epoch"]) == (instance.id, "finished", 2)
    assert {doc["id"]: len(doc["attempts"]) for doc in local.query(instance_store.EVAL_SLOTS_COLLECTION, Filter())} == {
        f"{root}/tasks/a@1#1": 0, f"{root}/tasks/a@1#2": 1}
    for collection in (instance_store.EVAL_INSTANCES_COLLECTION, instance_store.EVAL_SLOTS_COLLECTION):
        assert configured.query(collection, Filter()) == []


def test_a_slot_naming_a_task_in_another_local_namespace_is_refused_and_nothing_is_written(routed):
    router, configured = routed
    instance = _instance(LOCAL_EVAL)
    with pytest.raises(ValueError):
        instance_store.create_eval_instance(instance, planned_slots(instance.id, [(f"{HUB_EVAL}/tasks/a", 1)], k=1))
    stores = [configured, *(store for store in router.namespaces.values() if store.path.exists())]
    for collection in (instance_store.EVAL_INSTANCES_COLLECTION, instance_store.EVAL_SLOTS_COLLECTION):
        assert all(store.query(collection, Filter()) == [] for store in stores)


def test_a_release_waits_for_the_leases_slot_writes_to_end(sqlite, monkeypatch):
    """A slot write that checked the epoch before the release would land after the final summary, so the release is
    refused while one runs; once it has ended, the release goes through and no later write is taken."""
    instance = _instance(REGISTRY_EVAL)
    instance_store.create_eval_instance(instance, planned_slots(instance.id, [("tasks/a", 1)], k=1))
    lease = instance_store.take_driver(instance.id, new_driver_holder())
    write = instance_store.compare_and_swap
    refused = []

    def a_release_meanwhile(*args, **kwargs):
        with pytest.raises(WritesInFlightError):
            lease.release(status=EvalInstanceStatus.FINISHED, summary={"attempts": 0})
        refused.append(True)
        return write(*args, **kwargs)

    monkeypatch.setattr(instance_store, "compare_and_swap", a_release_meanwhile)
    lease.append_attempt("tasks/a@1#1", Attempt("run-1", "task-1"), n=1)
    monkeypatch.setattr(instance_store, "compare_and_swap", write)
    lease.release(status=EvalInstanceStatus.FINISHED, summary={"attempts": 1})

    assert refused == [True]
    assert instance_store.get_eval_instance(instance.id).final_summary == {"attempts": 1}
    with pytest.raises(LeaseLostError):
        lease.append_attempt("tasks/a@1#1", Attempt("run-2", "task-2"), n=2)


def test_a_lease_taken_again_by_its_holder_supersedes_the_earlier_one(sqlite, monkeypatch):
    """A slot write through the first lease checks the epoch and stalls; the holder takes the lease again, as a resent
    take or a restarted worker reusing its holder name does, and releases it with its final summary. The stalled
    write is refused, since the new take fenced the slots, so the final summary still matches them."""
    instance = _instance(REGISTRY_EVAL)
    instance_store.create_eval_instance(instance, planned_slots(instance.id, [("tasks/a", 1)], k=1))
    holder = new_driver_holder()
    first = instance_store.take_driver(instance.id, holder)
    write = instance_store.compare_and_swap
    stalled, again = [], []

    def taken_again_meanwhile(*args, **kwargs):
        if not stalled:
            stalled.append(True)
            again.append(instance_store.take_driver(instance.id, holder))
            again[0].release(status=EvalInstanceStatus.FINISHED, summary={"attempts": 0})
        return write(*args, **kwargs)

    monkeypatch.setattr(instance_store, "compare_and_swap", taken_again_meanwhile)
    with pytest.raises(LeaseLostError):
        first.append_attempt("tasks/a@1#1", Attempt("run-1", "task-1"), n=1)

    assert (first.epoch, again[0].epoch) == (1, 2)
    assert instance_store.get_slot(instance.id, "tasks/a@1#1").attempts == []
    assert instance_store.get_eval_instance(instance.id).final_summary == {"attempts": 0}


@pytest.mark.parametrize("takeover", [False, True], ids=["take", "takeover"])
def test_a_take_the_store_answers_as_missed_though_it_landed_is_taken_once(takeover, sqlite, monkeypatch):
    """As DynamoDB does when botocore resends a take whose answer was lost and the resend finds the condition no
    longer holds: the call takes the lease it wrote as its own, at one epoch, rather than taking it again."""
    instance = _instance(REGISTRY_EVAL)
    instance_store.create_eval_instance(instance, planned_slots(instance.id, [("tasks/a", 1)], k=2))
    if takeover:
        instance_store.take_driver(instance.id, "first", now=T0)
    docs = get_config().get_document_store()
    update = docs.update
    answered = []

    def landed_but_missed(collection, filter, spec, **kwargs):
        matched = update(collection, filter, spec, **kwargs)
        if "driver_epoch" in spec.set and not answered:
            answered.append(matched)
            return 0
        return matched

    monkeypatch.setattr(docs, "update", landed_but_missed)
    lease = instance_store.take_driver(instance.id, "second", now=T0 + LEASE * 2)

    expected = 2 if takeover else 1
    assert (answered, lease.epoch) == ([1], expected)
    assert instance_store.get_eval_instance(instance.id).driver_epoch == expected
    assert {s.driver_epoch for s in instance_store.get_slots(instance.id)} == ({2} if takeover else {0})


def test_two_takes_by_one_holder_at_one_instant_never_share_an_epoch(sqlite, monkeypatch):
    """The second take lands first; the first then misses, and reads a lease with its own holder and time but another
    take's id, which it takes anew at the next epoch rather than as its own."""
    instance = _instance(REGISTRY_EVAL)
    instance_store.create_eval_instance(instance, planned_slots(instance.id, [("tasks/a", 1)], k=1))
    docs = get_config().get_document_store()
    update = docs.update
    other = []

    def another_take_first(collection, filter, spec, **kwargs):
        if "driver_epoch" in spec.set and not other:
            other.append(None)
            other[0] = instance_store.take_driver(instance.id, "holder", now=T0)
        return update(collection, filter, spec, **kwargs)

    monkeypatch.setattr(docs, "update", another_take_first)
    first = instance_store.take_driver(instance.id, "holder", now=T0)

    assert (other[0].epoch, first.epoch) == (1, 2)
    assert other[0].take_id != first.take_id
    with pytest.raises(LeaseLostError):
        other[0].append_attempt("tasks/a@1#1", Attempt("run-1", "task-1"), n=1)


def test_a_driver_holder_is_unique_and_names_its_host_and_process():
    holders = {new_driver_holder() for _ in range(100)}
    assert len(holders) == 100
    host, pid, _ = next(iter(holders)).rsplit(":", 2)
    assert (host, pid) == (socket.gethostname(), str(os.getpid()))


@pytest.mark.parametrize("successor_writes", [False, True], ids=["successor-only-reads", "successor-writes"])
def test_a_driver_that_missed_a_takeover_cannot_change_a_slot_after_it(successor_writes, sqlite, monkeypatch):
    """The first driver checks the instance's epoch, then stalls; its successor takes the lease over, writes the slot
    or only reads it, and releases the instance with its final summary; the first driver's write, landing last, is
    refused, so the final summary still matches the slots."""
    instance = _instance(REGISTRY_EVAL)
    instance_store.create_eval_instance(instance, planned_slots(instance.id, [("tasks/a", 1)], k=1))
    first = instance_store.take_driver(instance.id, "first", now=T0)
    write = instance_store.compare_and_swap
    stalled, final = [], []

    def a_takeover_first(*args, **kwargs):
        if not stalled:
            stalled.append(True)
            second = instance_store.take_driver(instance.id, "second", now=T0 + LEASE * 2)
            if successor_writes:
                second.append_attempt("tasks/a@1#1", Attempt("run-second", "task-2"), n=1)
            final.append(instance_store.get_slot(instance.id, "tasks/a@1#1"))
            second.release(status=EvalInstanceStatus.FINISHED, summary={"attempts": len(final[0].attempts)})
        return write(*args, **kwargs)

    monkeypatch.setattr(instance_store, "compare_and_swap", a_takeover_first)
    with pytest.raises(LeaseLostError):
        first.append_attempt("tasks/a@1#1", Attempt("run-first", "task-1"), n=1)

    assert instance_store.get_slot(instance.id, "tasks/a@1#1") == final[0]
    assert instance_store.get_eval_instance(instance.id).final_summary == {"attempts": int(successor_writes)}


def test_a_renewal_that_lands_before_a_takeover_keeps_the_lease_and_its_slots(sqlite, monkeypatch):
    """The taker read a lapsed lease; its holder renews before the take lands; the take is refused, and nothing was
    fenced, so the holder writes on."""
    instance = _instance(REGISTRY_EVAL)
    instance_store.create_eval_instance(instance, planned_slots(instance.id, [("tasks/a", 1)], k=1))
    first = instance_store.take_driver(instance.id, "first", now=T0)
    docs = get_config().get_document_store()
    update = docs.update
    renewed = []

    def a_renewal_first(collection, filter, spec, **kwargs):
        if "driver_epoch" in spec.set and not renewed:
            renewed.append(True)
            first.renew(now=T0 + LEASE * 2)
        return update(collection, filter, spec, **kwargs)

    monkeypatch.setattr(docs, "update", a_renewal_first)
    with pytest.raises(LeaseHeldError):
        instance_store.take_driver(instance.id, "second", now=T0 + LEASE * 2)

    held = instance_store.get_eval_instance(instance.id)
    assert (held.driver.holder, held.driver_epoch) == ("first", first.epoch)
    written = first.append_attempt("tasks/a@1#1", Attempt("run-1", "task-1"), n=1)
    assert [a.run_id for a in written.attempts] == ["run-1"]


def test_a_long_takeover_renews_its_lease_while_it_fences_the_slots(sqlite, monkeypatch):
    instance = _instance(REGISTRY_EVAL)
    instance_store.create_eval_instance(instance, planned_slots(instance.id, [("tasks/a", 1)], k=3))
    instance_store.take_driver(instance.id, "first", now=T0)
    clock = iter(range(0, 10_000, instance_store.DRIVER_LEASE_SECONDS // 3))
    monkeypatch.setattr(instance_store, "time", SimpleNamespace(monotonic=lambda: next(clock)))
    renew = instance_store.DriverLease.renew
    renewals = []
    monkeypatch.setattr(instance_store.DriverLease, "renew",
                        lambda self, **kw: renewals.append(kw) or renew(self, **kw))

    assert instance_store.take_driver(instance.id, "second", now=T0 + LEASE * 2).epoch == 2
    assert len(renewals) == 4  # before each of the 3 slots, a third of a lease apart, and once at the end
    assert {s.driver_epoch for s in instance_store.get_slots(instance.id)} == {2}


def test_a_takeover_that_loses_its_lease_while_fencing_raises_instead_of_returning(sqlite, monkeypatch):
    """Its fence outlasts its lease and a third driver takes over: the take raises LeaseLostError, so its caller never
    writes under an epoch already moved past."""
    instance = _instance(REGISTRY_EVAL)
    instance_store.create_eval_instance(instance, planned_slots(instance.id, [("tasks/a", 1)], k=2))
    instance_store.take_driver(instance.id, "first", now=T0)
    write = instance_store.compare_and_swap
    started, overtaken = [], []

    def a_third_driver_first(*args, **kwargs):
        if not started:
            started.append(True)
            overtaken.append(instance_store.take_driver(instance.id, "third", now=T0 + LEASE * 4).epoch)
        return write(*args, **kwargs)

    monkeypatch.setattr(instance_store, "compare_and_swap", a_third_driver_first)
    with pytest.raises(LeaseLostError):
        instance_store.take_driver(instance.id, "second", now=T0 + LEASE * 2)

    held = instance_store.get_eval_instance(instance.id)
    assert (held.driver.holder, held.driver_epoch, overtaken) == ("third", 3, [3])
    assert {s.driver_epoch for s in instance_store.get_slots(instance.id)} == {3}


@pytest.mark.parametrize("lose", ["take", "takeover", "release"])
def test_a_take_or_release_that_landed_unanswered_is_recognised_when_sent_again(lose, sqlite, monkeypatch):
    """A take sent again takes the lease anew at the next epoch and fences the slots, which a takeover's first send
    didn't get to; a release sent again recognises its own."""
    instance = _instance(REGISTRY_EVAL)
    instance_store.create_eval_instance(instance, planned_slots(instance.id, [("tasks/a", 1)], k=2))
    docs = get_config().get_document_store()
    update = docs.update
    lost = []

    def lands_then_fails(*args, **kwargs):
        matched = update(*args, **kwargs)
        if not lost:
            lost.append(True)
            raise ConnectionError("the answer was lost")
        return matched

    if lose == "take":
        monkeypatch.setattr(docs, "update", lands_then_fails)
        with pytest.raises(ConnectionError):
            instance_store.take_driver(instance.id, "driver")
        assert instance_store.take_driver(instance.id, "driver").epoch == 2
        assert {s.driver_epoch for s in instance_store.get_slots(instance.id)} == {2}
    elif lose == "takeover":
        instance_store.take_driver(instance.id, "first", now=T0)
        monkeypatch.setattr(docs, "update", lands_then_fails)
        with pytest.raises(ConnectionError):
            instance_store.take_driver(instance.id, "second", now=T0 + LEASE * 2)
        assert {s.driver_epoch for s in instance_store.get_slots(instance.id)} == {0}
        assert instance_store.take_driver(instance.id, "second", now=T0 + LEASE * 2).epoch == 3
        assert {s.driver_epoch for s in instance_store.get_slots(instance.id)} == {3}
    else:
        lease = instance_store.take_driver(instance.id, "driver")
        monkeypatch.setattr(docs, "update", lands_then_fails)
        with pytest.raises(ConnectionError):
            lease.release(status=EvalInstanceStatus.FINISHED, summary=None)
        lease.release(status=EvalInstanceStatus.FINISHED, summary=None)
        released = instance_store.get_eval_instance(instance.id)
        assert (released.driver, released.driver_epoch, released.status) == (None, 2, EvalInstanceStatus.FINISHED)


def test_a_registry_evals_records_go_to_the_configured_store(routed):
    router, configured = routed
    instance = _instance(REGISTRY_EVAL)
    instance_store.create_eval_instance(instance, planned_slots(instance.id, [("tasks/a", 1)], k=1))

    assert [doc["id"] for doc in configured.query(instance_store.EVAL_INSTANCES_COLLECTION, Filter())] == [instance.id]
    assert len(configured.query(instance_store.EVAL_SLOTS_COLLECTION, Filter())) == 1
    assert all(store.query(instance_store.EVAL_INSTANCES_COLLECTION, Filter()) == []
               for store in router.namespaces.values() if store.path.exists())


def test_an_eval_instance_id_keeps_the_evals_namespace():
    for root in (REGISTRY_EVAL, LOCAL_EVAL, HUB_EVAL):
        made = new_eval_instance_id(root)
        assert made.startswith(f"{root}-") and len(made) == len(root) + 1 + ID_SUFFIX_CHARS
    assert new_eval_instance_id(LOCAL_EVAL) != new_eval_instance_id(LOCAL_EVAL)


def test_a_record_written_before_later_fields_still_loads():
    instance = EvalInstance.from_dict({
        "id": "evals/smoke-abcd1234", "source": {"kind": "eval", "eval_id": "evals/smoke"},
        "runner": {"type": "local"}, "created_at": "2026-11-27T10:00:00+00:00"})
    assert (instance.status, instance.settings, instance.driver, instance.driver_epoch, instance.summary) == (
        EvalInstanceStatus.PLANNING, EvalSettings(), None, 0, None)
    slot = Slot.from_dict({"eval_instance_id": instance.id, "task_id": "t", "task_version": 1, "replica": 1})
    assert (slot.id, slot.state, slot.attempts, slot.result, slot.driver_epoch) == (
        "t@1#1", SlotState.PLANNED, [], None, 0)
    assert Attempt.from_dict({"run_id": "run-1", "instance_id": "task-1"}) == Attempt("run-1", "task-1")


def test_every_field_of_every_record_survives_a_round_trip():
    """The records' to_dict and from_dict are written by hand, so each sample sets every field away from its default
    and must come back equal: a field either one leaves out fails here."""
    at = "2026-11-27T10:00:00.000000+00:00"
    attempt = Attempt(run_id="run-1", instance_id="tasks/a-abcd1234", state=SlotState.GRADED, result={"r": "passed"})
    source = EvalSource(kind=SourceKind.BUNDLE, eval_id=LOCAL_EVAL, eval_version=2)
    settings = EvalSettings(k=3, max_concurrency=8, grade="check", min_passing_score=0.5)
    runner = RunnerDeclarations(type="hub", runs_outlive_submitter=True, retries_infra=True)
    driver = Driver(holder="host:1:ab", seen_at=at, take_id="take-1")
    read, unread = LockedRead("env", "office", 2, pinned=True, alias=True), UnreadRef("artifact", "snap", "written")
    lock = TaskLock(task_id="tasks/a", task_version=4, content_hash="sha256:ab", floating=True, reads=[read],
                    unread=[unread], undeclared_steps=["custom"])
    role = RoleModel(model="m", source="run", endpoint_host="models.example")
    intent = IntentLock(roles={"solver": role}, overrides={"judge_model": "j"}, result_rules_version=1,
                        packages={"agentenv-framework": "1.0"}, lock_version=2,
                        scoring={"grade": "check", "min_passing_score": 0.5})
    samples = [
        source, settings, runner, driver, attempt, read, unread, lock, role, intent,
        Slot(eval_instance_id="evals/a-3", task_id="tasks/a", task_version=4, replica=2, attempts=[attempt],
             driver_epoch=3, rev=3, id="tasks/a@4#2 as stored", lock=lock),
        EvalInstance(id="evals/a-3", source=source, settings=settings, runner=runner, created_at=at,
                     status=EvalInstanceStatus.FINISHED, driver=driver, driver_epoch=3, summary={"graded": 5},
                     intent_lock=intent, error={"type": "ConnectionError", "message": "the store timed out"}),
    ]
    for sample in samples:
        for f in dataclasses.fields(sample):
            default = f.default_factory() if f.default_factory is not dataclasses.MISSING else f.default
            assert default is dataclasses.MISSING or getattr(sample, f.name) != default, (type(sample), f.name)
            assert f.name in sample.to_dict(), (type(sample), f.name)
        assert type(sample).from_dict(sample.to_dict()) == sample


def test_an_eval_instance_records_what_its_runner_declared():
    declared = RunnerDeclarations.of(LocalRunner())
    assert declared == RunnerDeclarations(type="local", runs_outlive_submitter=False, retries_infra=False)
    assert RunnerDeclarations.from_dict(declared.to_dict()) == declared


def test_each_source_kind_round_trips():
    for kind in SourceKind:
        source = EvalSource(kind=kind, eval_id="evals/smoke", eval_version=3)
        assert EvalSource.from_dict(source.to_dict()) == source
    assert EvalSource.from_dict({"kind": "bundle"}).kind is SourceKind.BUNDLE


def _instance(root) -> EvalInstance:
    return EvalInstance(id=new_eval_instance_id(root), source=EvalSource(kind=SourceKind.EVAL, eval_id=root),
                        settings=EvalSettings(k=2), runner=RunnerDeclarations(type="local"),
                        created_at="2026-11-27T10:00:00+00:00")
