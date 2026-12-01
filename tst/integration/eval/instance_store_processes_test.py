"""The eval instance store with its writers in processes of their own, on the local default store (SQLite), for a
registry eval and for an ``@local`` one through namespace routing, as the CLI runs.

Every assertion is an invariant that holds however the processes interleave, and every wait is on progress (lines a
worker logged, slots a creator wrote) with a generous deadline, never on time: a slow machine makes these tests
slower, not flaky.
"""

import signal
import subprocess
import sys
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

from agent_env.config import configure, get_config, reset_config
from agent_env.eval import instance_store
from agent_env.eval.instance import EvalInstanceStatus, SlotState, new_eval_instance_id
from agent_env.store import Filter, LocalSqliteDocumentStore
from agent_env.store.routing import disable_namespace_routing, enable_namespace_routing
from tst.integration.eval.instance_store_workers import creation
from tst.runner.conformance import child_env

pytestmark = pytest.mark.integration

WORKERS = "tst.integration.eval.instance_store_workers"
DEADLINE_S = 120
LEASE = timedelta(seconds=instance_store.DRIVER_LEASE_SECONDS)


@pytest.fixture(params=["evals/integration", "@local/~/integration/evals/e"], ids=["registry", "local"])
def store(request, tmp_path, monkeypatch):
    """This test's SQLite store, which its worker processes open too; a local eval's records go to this test's own
    local store, under a state root of its own that the workers inherit."""
    root = request.param
    monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path / "state"))
    routed = root.startswith("@")
    if routed:
        enable_namespace_routing()
    db = str(tmp_path / "documents.db")
    configure(document_store=LocalSqliteDocumentStore(db))
    yield db, root
    if routed:
        disable_namespace_routing()
    reset_config()


def _worker(*args: str) -> subprocess.Popen:
    return subprocess.Popen([sys.executable, "-m", WORKERS, *args], env=child_env(), stdout=subprocess.PIPE,
                            stderr=subprocess.STDOUT, text=True)


def _until(done, what: str) -> None:
    deadline = time.monotonic() + DEADLINE_S
    while not done():
        assert time.monotonic() < deadline, f"no {what} within {DEADLINE_S} s"
        time.sleep(0.05)


def _logged(log: Path) -> list[tuple[str, str]]:
    text = log.read_text() if log.exists() else ""
    return [tuple(line.split("\t")) for line in text.splitlines()]


def _created(root: str, tasks: int = 4, k: int = 2) -> str:
    instance_id = new_eval_instance_id(root)
    instance_store.create_eval_instance(*creation(root, instance_id, tasks, k))
    return instance_id


def _check_attempts(instance_id: str) -> None:
    """No run on a slot twice, and every attempt ended with a result naming its own run."""
    for slot in instance_store.get_slots(instance_id):
        runs = [a.run_id for a in slot.attempts]
        assert len(runs) == len(set(runs)), slot.id
        for attempt in slot.attempts:
            assert attempt.state is not None and attempt.result == {"run_id": attempt.run_id}, (slot.id, attempt)


def test_writers_in_processes_of_their_own_add_each_attempt_once(store, tmp_path):
    db, root = store
    instance_id = _created(root)
    lease = instance_store.take_driver(instance_id, instance_store.new_driver_holder())
    log = tmp_path / "written.log"
    workers = [_worker("writers", db, root, instance_id, str(lease.epoch), "15", str(log)) for _ in range(4)]
    for worker in workers:
        out, _ = worker.communicate(timeout=DEADLINE_S)
        assert worker.returncode == 0, out

    written = _logged(log)
    stored = {slot.id: [a.run_id for a in slot.attempts] for slot in instance_store.get_slots(instance_id)}
    assert len(written) == 60
    assert sorted(run for _, run in written) == sorted(run for runs in stored.values() for run in runs)
    _check_attempts(instance_id)


def test_a_writer_killed_mid_write_loses_nothing_it_was_told_landed(store, tmp_path):
    """Each kill comes once the writer has logged more, wherever its next write is; the next writer ends the attempt
    a killed one left running, as a resume would."""
    db, root = store
    instance_id = _created(root)
    lease = instance_store.take_driver(instance_id, instance_store.new_driver_holder())
    log = tmp_path / "written.log"
    rounds = 3
    for round_ in range(1, rounds + 1):
        writer = _worker("writers", db, root, instance_id, str(lease.epoch), "-1", str(log))
        _until(lambda: len(_logged(log)) >= 10 * round_ or writer.poll() is not None, "progress from the writer")
        writer.send_signal(signal.SIGKILL)
        out, _ = writer.communicate(timeout=DEADLINE_S)
        assert writer.returncode == -signal.SIGKILL, out
    every_slot = str(len(instance_store.get_slots(instance_id)))  # so the last writer ends what a kill left running
    survivor = _worker("writers", db, root, instance_id, str(lease.epoch), every_slot, str(log))
    out, _ = survivor.communicate(timeout=DEADLINE_S)
    assert survivor.returncode == 0, out

    logged = {}
    for slot, run in _logged(log):
        logged.setdefault(slot, []).append(run)
    stored = {slot.id: [a.run_id for a in slot.attempts] for slot in instance_store.get_slots(instance_id)}
    unlogged = 0
    for slot, runs in stored.items():
        assert len(runs) == len(set(runs)), slot
        order = iter(runs)
        assert all(run in order for run in logged.get(slot, [])), f"{slot}: a logged attempt is missing or reordered"
        unlogged += len(runs) - len(logged.get(slot, []))
    assert unlogged <= rounds
    _check_attempts(instance_id)


def test_a_takeover_refuses_every_later_write_of_the_driver_it_replaced(store, tmp_path):
    """The replaced driver keeps writing, unpaused, while its successor takes the lease over; once the take returns,
    nothing that driver sends lands, and it stops on LeaseLostError."""
    db, root = store
    instance_id = _created(root)
    log = tmp_path / "driven.log"
    replaced = _worker("driver", db, root, instance_id, str(log))
    _until(lambda: len(_logged(log)) >= 10 or replaced.poll() is not None, "writes from the first driver")
    assert replaced.poll() is None, replaced.communicate()[0]

    successor = instance_store.take_driver(instance_id, instance_store.new_driver_holder(),
                                           now=datetime.now(timezone.utc) + LEASE * 2)
    taken_over = instance_store.get_slots(instance_id)
    out, _ = replaced.communicate(timeout=DEADLINE_S)
    assert replaced.returncode == 3, out
    assert instance_store.get_slots(instance_id) == taken_over
    assert {slot.driver_epoch for slot in taken_over} == {successor.epoch}

    for slot in taken_over:  # the successor ends what the replaced driver left running, then releases
        if slot.attempts and slot.attempts[-1].state is None:
            run = slot.attempts[-1].run_id
            successor.end_attempt(slot.id, run, SlotState.INTERRUPTED, {"run_id": run})
    successor.release(status=EvalInstanceStatus.FINISHED, summary={"slots": len(taken_over)})
    _check_attempts(instance_id)
    assert instance_store.get_eval_instance(instance_id).final_summary == {"slots": len(taken_over)}


def test_a_creation_killed_partway_is_absent_or_whole_and_running_it_again_finishes_it(store):
    db, root = store
    tasks, k = 250, 8
    for _ in range(3):
        instance_id = new_eval_instance_id(root)
        creator = _worker("creator", db, root, instance_id, str(tasks), str(k))
        _until(lambda: creator.poll() is not None or _slots_written(instance_id) >= 100, "slots from the creator")
        creator.send_signal(signal.SIGKILL)
        creator.communicate(timeout=DEADLINE_S)

        recorded = instance_store.get_eval_instance(instance_id)
        if recorded is None:
            with pytest.raises(LookupError):
                instance_store.get_slots(instance_id)
        else:
            assert len(instance_store.get_slots(instance_id)) == tasks * k
        instance_store.create_eval_instance(*creation(root, instance_id, tasks, k))
        assert len(instance_store.get_slots(instance_id)) == tasks * k


def _slots_written(instance_id: str) -> int:
    """Slots the creator has written so far, wherever they land: the test's store, or through routing its local one."""
    return get_config().get_document_store().count(instance_store.EVAL_SLOTS_COLLECTION,
                                                   Filter.of(eval_instance_id=instance_id))
