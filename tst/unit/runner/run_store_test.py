"""Run-index invariants: a terminal run is never overwritten,
and a waiting run can resume."""

import pytest

from agent_env.config import configure, reset_config, set_document_store
from agent_env.runner import store as run_store
from agent_env.runner.runner import RunRecord, RunStatus
from agent_env.store.document_store.sqlite_document_store import LocalSqliteDocumentStore


@pytest.fixture
def docs(tmp_path):
    configure()
    store = LocalSqliteDocumentStore(str(tmp_path / "documents.db"))
    set_document_store(store)
    run_store.ensure_indexes()
    yield store
    reset_config()


def _record(run_id: str, status: RunStatus) -> RunRecord:
    return RunRecord(run_id=run_id, runner="local", task_id="t", task_version=1,
                     instance_id="i", status=status)


def test_mark_terminal_does_not_overwrite_a_terminal_run(docs):
    # A cancel that already terminated the run must win over a completion that races it.
    run_store.insert_run(_record("r", RunStatus.CANCELED))
    run_store.mark_terminal("r", RunStatus.COMPLETED)
    assert run_store.get_run("r").status == RunStatus.CANCELED


def test_mark_terminal_advances_a_running_run(docs):
    run_store.insert_run(_record("r", RunStatus.RUNNING))
    run_store.mark_terminal("r", RunStatus.COMPLETED)
    got = run_store.get_run("r")
    assert got.status == RunStatus.COMPLETED
    assert got.finished_at_utc is not None


def test_set_running_advances_a_queued_run_but_preserves_cancellation(docs):
    run_store.insert_run(_record("q", RunStatus.QUEUED))
    run_store.set_running("q")
    assert run_store.get_run("q").status == RunStatus.RUNNING

    # a run canceled while it waited for a worker slot must not be revived by set_running
    run_store.insert_run(_record("c", RunStatus.CANCELED))
    run_store.set_running("c")
    assert run_store.get_run("c").status == RunStatus.CANCELED


def test_the_index_never_holds_a_per_run_key_but_keeps_a_reference(docs):
    record = _record("r", RunStatus.QUEUED)
    record.overrides = {"metadata": {"user_overrides": {
        "litellm_api_key": "sk-raw", "judge_litellm_api_key": "secret:judge", "agent_sandbox": "local"}}}
    run_store.insert_run(record)
    assert run_store.get_run("r").overrides["metadata"]["user_overrides"] == {
        "judge_litellm_api_key": "secret:judge", "agent_sandbox": "local"}
    assert record.overrides["metadata"]["user_overrides"]["litellm_api_key"] == "sk-raw"


def test_count_runs_counts_one_task_or_every_task(docs):
    run_store.insert_run(_record("a", RunStatus.QUEUED))
    run_store.insert_run(RunRecord(run_id="b", runner="other", task_id="u", task_version=1, instance_id="j"))
    assert run_store.count_runs("t") == 1
    assert run_store.count_runs("missing") == 0
    assert run_store.count_runs() == 2


@pytest.mark.parametrize("initial", [RunStatus.QUEUED, RunStatus.RUNNING])
def test_waiting_can_resume_or_be_canceled(docs, initial):
    run_store.insert_run(_record("r", initial))
    info = {"kind": "review", "step_id": "check"}
    assert run_store.set_waiting("r", info)
    waiting = run_store.get_run("r")
    assert waiting.status == RunStatus.WAITING
    assert not waiting.status.is_terminal
    assert waiting.wait_info == info
    assert waiting.finished_at_utc is None
    assert not run_store.set_waiting("r")

    run_store.set_running("r")
    assert run_store.get_run("r").status == RunStatus.RUNNING
    assert run_store.get_run("r").wait_info is None
    assert run_store.set_waiting("r", info)
    run_store.mark_terminal("r", RunStatus.CANCELED)
    assert not run_store.set_waiting("r")
    assert run_store.get_run("r").status == RunStatus.CANCELED
    assert run_store.get_run("r").wait_info is None


@pytest.mark.parametrize(("status", "expected"), [
    (RunStatus.QUEUED, True),
    (RunStatus.RUNNING, True),
    (RunStatus.WAITING, False),
    (RunStatus.COMPLETED, False),
    (RunStatus.FAILED, False),
    (RunStatus.CANCELED, False),
])
def test_fail_orphaned_ends_only_queued_or_running_runs(docs, status, expected):
    rec = _record(f"r-{status}", status)
    if status is RunStatus.WAITING:
        rec.waiting = {"kind": "review", "step_id": "gate"}
    run_store.insert_run(rec)

    assert run_store.fail_orphaned(rec.run_id, "process gone") is expected

    stored = run_store.get_run(rec.run_id)
    if expected:
        assert stored.status is RunStatus.FAILED
        assert stored.error == "process gone"
        assert stored.finished_at_utc is not None
    else:
        assert stored.status is status
        assert stored.waiting == rec.waiting


def test_resume_and_set_running_refresh_owner_atomically_when_given(docs):
    old_owner = {"host": "old-host", "pid": 111, "seen": "2020-01-01T00:00:00+00:00"}
    new_owner = {"host": "new-host", "pid": 222, "seen": "2026-12-26T00:00:00+00:00"}
    later_owner = {"host": "other-host", "pid": 333, "seen": "2026-12-26T00:01:00+00:00"}

    waiting = _record("r-wait", RunStatus.WAITING)
    waiting.owner = old_owner
    waiting.waiting = {"kind": "review", "step_id": "gate"}
    run_store.insert_run(waiting)

    assert run_store.resume("r-wait", owner=new_owner) is True
    resumed = run_store.get_run("r-wait")
    assert resumed.status is RunStatus.RUNNING
    assert resumed.waiting is None
    assert resumed.resumed_at_utc is not None
    assert resumed.owner == new_owner

    # A second competing resume fails and leaves the winning owner untouched.
    assert run_store.resume("r-wait", owner=later_owner) is False
    assert run_store.get_run("r-wait").owner == new_owner

    # Omitting owner leaves owner=None untouched for runners without process owners.
    ownerless = _record("r-ownerless", RunStatus.WAITING)
    run_store.insert_run(ownerless)
    assert run_store.resume("r-ownerless") is True
    assert run_store.get_run("r-ownerless").owner is None

    # set_running also stamps owner atomically on QUEUED -> RUNNING and WAITING -> RUNNING.
    queued = _record("r-queued", RunStatus.QUEUED)
    run_store.insert_run(queued)
    assert run_store.set_running("r-queued", owner=new_owner) is True
    started = run_store.get_run("r-queued")
    assert started.status is RunStatus.RUNNING
    assert started.owner == new_owner
