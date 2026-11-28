"""Eval instances and their slots: the conformance kit on SQLite and through namespace routing, where an ``@local`` or
``@hf`` eval's records land in this machine's local store and a registry eval's in the configured one."""

import dataclasses

import pytest

from agent_env.config import configure, get_config, reset_config
from agent_env.eval import instance_store
from agent_env.eval.instance import (
    ID_SUFFIX_CHARS,
    Attempt,
    EvalInstance,
    EvalInstanceStatus,
    EvalSettings,
    EvalSource,
    Lineage,
    RunnerDeclarations,
    Slot,
    SlotState,
    SourceKind,
    new_eval_instance_id,
    planned_slots,
)
from agent_env.runner.local_runner import LocalRunner
from agent_env.store import Filter, LocalSqliteDocumentStore
from agent_env.store.routing import RoutingDocumentStore
from tst.store import eval_instance_conformance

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
    instance_store.record_slot(instance.id, f"{root}/tasks/a@1#2", SlotState.NOT_RUN_BUDGET, run_id=None)

    local = router.namespaces[namespace]
    assert instance.id.startswith(root)
    assert [doc["id"] for doc in local.query(instance_store.EVAL_INSTANCES_COLLECTION, Filter())] == [instance.id]
    assert {doc["id"] for doc in local.query(instance_store.EVAL_SLOTS_COLLECTION, Filter())} == {
        f"{root}/tasks/a@1#1", f"{root}/tasks/a@1#2"}
    for collection in (instance_store.EVAL_INSTANCES_COLLECTION, instance_store.EVAL_SLOTS_COLLECTION):
        assert configured.query(collection, Filter()) == []
    assert instance_store.get_eval_instance(instance.id).slots_rev == 1


def test_a_slot_naming_a_task_in_another_local_namespace_is_refused_and_nothing_is_written(routed):
    router, configured = routed
    instance = _instance(LOCAL_EVAL)
    with pytest.raises(ValueError):
        instance_store.create_eval_instance(instance, planned_slots(instance.id, [(f"{HUB_EVAL}/tasks/a", 1)], k=1))
    stores = [configured, *(store for store in router.namespaces.values() if store.path.exists())]
    for collection in (instance_store.EVAL_INSTANCES_COLLECTION, instance_store.EVAL_SLOTS_COLLECTION):
        assert all(store.query(collection, Filter()) == [] for store in stores)


def test_a_summary_read_during_a_slot_write_gets_no_stamp_and_none_is_current_if_the_writer_dies(sqlite, monkeypatch):
    """A reader between a write's start and its end sees the old slot and gets no stamp; a writer that dies after its
    slot landed leaves slots_writing above zero, so no summary reads as current afterwards."""
    instance = _instance(REGISTRY_EVAL)
    instance_store.create_eval_instance(instance, planned_slots(instance.id, [("tasks/a", 1)], k=1))
    taken = []
    write = instance_store.compare_and_swap

    def a_reader_first(*args, **kwargs):
        taken.append(instance_store.read_slots(instance.id))
        return write(*args, **kwargs)

    docs = get_config().get_document_store()
    update = docs.update

    def dies_before_it_ends(collection, filter, spec, **kwargs):
        if spec.inc.get("slots_writing") == -1:
            raise ConnectionError("the writer died before its write ended")
        return update(collection, filter, spec, **kwargs)

    monkeypatch.setattr(instance_store, "compare_and_swap", a_reader_first)
    monkeypatch.setattr(docs, "update", dies_before_it_ends)
    with pytest.raises(ConnectionError):
        instance_store.record_slot(instance.id, "tasks/a@1#1", SlotState.CANCELLED, run_id=None)

    [(stamp, slots)] = taken
    assert (stamp, slots[0].state) == (None, SlotState.PLANNED)
    assert instance_store.get_slot(instance.id, "tasks/a@1#1").state is SlotState.CANCELLED
    assert instance_store.read_slots(instance.id)[0] is None
    assert instance_store.get_eval_instance(instance.id).settled_rev() is None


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
    assert (instance.status, instance.settings, instance.lineage, instance.slots_rev) == (
        EvalInstanceStatus.PLANNING, EvalSettings(), Lineage(), 0)
    slot = Slot.from_dict({"eval_instance_id": instance.id, "task_id": "t", "task_version": 1, "replica": 1})
    assert (slot.id, slot.state, slot.attempts, slot.result) == ("t@1#1", SlotState.PLANNED, [], None)


def test_every_field_of_every_record_survives_a_round_trip():
    """The records' to_dict and from_dict are written by hand, so each sample sets every field away from its default
    and must come back equal: a field either one leaves out fails here."""
    at = "2026-11-27T10:00:00.000000+00:00"
    attempt = Attempt(run_id="run-1", instance_id="tasks/a-abcd1234", submitted_at=at)
    source = EvalSource(kind=SourceKind.BUNDLE, eval_id=LOCAL_EVAL, eval_version=2, ref="./bench",
                        content_hash="sha256:ab", tasks=[{"task_id": "tasks/a", "task_version": 1}])
    settings = EvalSettings(k=3, max_concurrency=8, max_cost_usd=2.5, min_passing_score=0.5, grade="judge",
                            fail_under=0.7, overrides={"judge_model": "m"})
    runner = RunnerDeclarations(type="hub", runs_outlive_submitter=True, retries_infra=True)
    lineage = Lineage(rerun_of="evals/a-1", regrade_of="evals/a-2", not_like_for_like=True)
    samples = [
        source, settings, runner, lineage, attempt,
        Slot(eval_instance_id="evals/a-3", task_id="tasks/a", task_version=4, replica=2, state=SlotState.GRADED,
             attempts=[attempt], result={"result": "passed"}, rev=3, id="tasks/a@4#2 as stored"),
        EvalInstance(id="evals/a-3", source=source, settings=settings, runner=runner, created_at=at,
                     status=EvalInstanceStatus.FINISHED, intent_lock={"task": "tasks/a"}, framework={"core": "1"},
                     summary={"stamp": 5}, driver={"pid": 1}, lineage=lineage, created_by="me", invocation_id="inv-1",
                     slots_rev=5, slots_writing=1, rev=2),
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
    for source in (
        EvalSource(kind=SourceKind.EVAL, eval_id="evals/smoke", eval_version=3),
        EvalSource(kind=SourceKind.BUNDLE, ref="./bench", content_hash="sha256:ab", eval_id=LOCAL_EVAL, eval_version=1),
        EvalSource(kind=SourceKind.TASKS, tasks=[{"task_id": "tasks/a", "task_version": 2}]),
    ):
        assert EvalSource.from_dict(source.to_dict()) == source
    assert EvalSource.from_dict({"kind": "bundle", "ref": "./bench"}).kind is SourceKind.BUNDLE


def _instance(root) -> EvalInstance:
    return EvalInstance(id=new_eval_instance_id(root), source=EvalSource(kind=SourceKind.EVAL, eval_id=root),
                        settings=EvalSettings(k=2), runner=RunnerDeclarations(type="local"),
                        created_at="2026-11-27T10:00:00+00:00")
