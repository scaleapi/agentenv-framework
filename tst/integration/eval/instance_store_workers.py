"""The processes ``instance_store_processes_test`` runs: ``python -m tst.integration.eval.instance_store_workers ROLE
DB ROOT ...``, each using the SQLite store at DB, through namespace routing when ROOT is a local id, as the CLI runs.

writers DB ROOT EVAL_INSTANCE EPOCH COUNT LOG  write COUNT attempts (forever when -1) under the lease at EPOCH
driver DB ROOT EVAL_INSTANCE LOG               take the lease, then write until a write is refused (exit 3)
creator DB ROOT EVAL_INSTANCE TASKS K          create the eval instance with TASKS tasks at k=K
"""

import os
import sys
import uuid

from agent_env.config import configure
from agent_env.eval import instance_store
from agent_env.eval.instance import (
    Attempt,
    EvalInstance,
    EvalSettings,
    EvalSource,
    RunnerDeclarations,
    SlotState,
    SourceKind,
    planned_slots,
)
from agent_env.eval.instance_store import (
    AttemptEndedError,
    AttemptRunningError,
    DriverLease,
    LeaseLostError,
    StaleAttemptError,
)
from agent_env.store import LocalSqliteDocumentStore
from agent_env.store.routing import enable_namespace_routing


def use(db: str, root: str) -> None:
    if root.startswith("@"):
        enable_namespace_routing()
    configure(document_store=LocalSqliteDocumentStore(db))


def creation(root: str, eval_instance_id: str, tasks: int, k: int):
    """The one record a creation of ``eval_instance_id`` writes, the same in every process."""
    instance = EvalInstance(id=eval_instance_id, source=EvalSource(kind=SourceKind.EVAL, eval_id=root),
                            settings=EvalSettings(k=k), runner=RunnerDeclarations(type="local"),
                            created_at="2026-11-29T12:00:00+00:00")
    return instance, planned_slots(eval_instance_id, [(f"{root}/tasks/t{i:04d}", 1) for i in range(tasks)], k)


def write_next(lease: DriverLease, slot: str, prefix: str) -> str:
    """Add a run as the slot's next attempt and end it with a result naming it, and return the run's id once it is
    on the slot. An attempt another writer left running, as a killed one does, is ended as interrupted first, as a
    resume would end it."""
    made = Attempt(run_id=f"{prefix}-{uuid.uuid4().hex}", instance_id=f"task-{uuid.uuid4().hex[:8]}")
    while True:
        attempts = instance_store.get_slot(lease.eval_instance_id, slot).attempts
        try:
            lease.append_attempt(slot, made, n=len(attempts) + 1)
            break
        except StaleAttemptError:
            continue
        except AttemptRunningError:
            running = instance_store.get_slot(lease.eval_instance_id, slot).attempts[-1].run_id
            try:
                lease.end_attempt(slot, running, SlotState.INTERRUPTED, {"run_id": running})
            except (StaleAttemptError, AttemptEndedError):
                pass
    try:
        lease.end_attempt(slot, made.run_id, SlotState.GRADED, {"run_id": made.run_id})
    except (StaleAttemptError, AttemptEndedError):
        pass  # another writer ended it as interrupted and moved on
    return made.run_id


def writers(db: str, root: str, eval_instance_id: str, epoch: str, count: str, log: str) -> None:
    use(db, root)
    lease = DriverLease(eval_instance_id, "the test's lease", int(epoch))  # a write under the parent's lease
    slots = [slot.id for slot in instance_store.get_slots(eval_instance_id)]
    written, fd = 0, os.open(log, os.O_WRONLY | os.O_APPEND | os.O_CREAT)
    while written != int(count):
        slot = slots[written % len(slots)]
        run_id = write_next(lease, slot, f"w{os.getpid()}")
        os.write(fd, f"{slot}\t{run_id}\n".encode())
        os.fsync(fd)
        written += 1


def driver(db: str, root: str, eval_instance_id: str, log: str) -> None:
    use(db, root)
    lease = instance_store.take_driver(eval_instance_id, instance_store.new_driver_holder())
    slots = [slot.id for slot in instance_store.get_slots(eval_instance_id)]
    fd = os.open(log, os.O_WRONLY | os.O_APPEND | os.O_CREAT)
    try:
        for i in range(10**9):
            slot = slots[i % len(slots)]
            run_id = write_next(lease, slot, "A")
            os.write(fd, f"{slot}\t{run_id}\n".encode())
            os.fsync(fd)
    except LeaseLostError:
        sys.exit(3)


def creator(db: str, root: str, eval_instance_id: str, tasks: str, k: str) -> None:
    use(db, root)
    instance_store.create_eval_instance(*creation(root, eval_instance_id, int(tasks), int(k)))


if __name__ == "__main__":
    {"writers": writers, "driver": driver, "creator": creator}[sys.argv[1]](*sys.argv[2:])
