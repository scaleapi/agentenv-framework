"""The run index every ``[runner]`` writes: ``insert_run`` at submit, ``set_running`` when the run
starts, ``mark_terminal`` when it ends. The explorer lists, counts and groups runs from here and never
asks the runner, so a run missing here is invisible and one never marked terminal stays in flight.

It is an index, not a work queue: there is no lease or claim here.
"""

from __future__ import annotations

import os
import socket
from datetime import datetime, timezone
from typing import Any, Optional

from agent_env.config import get_config
from agent_env.runner.runner import RunRecord, RunStatus
from agent_env.store import Eq, Filter, In, Sort, UpdateSpec
from agent_env.store.document_store import IndexedStores
from agent_env.task_step.context import strip_redacted_keys

RUNS_COLLECTION = "runs"
# The runner an in-process LocalRunner records its runs under.
LOCAL_RUNNER = "local"
# The runner an episode records its run under, naming the process that plays it as a LocalRunner names its own.
EPISODE_RUNNER = "episode"
# Set in an episode's owner by the versions that renew its ``seen``, the only episodes the reconciler fails.
OWNER_RENEWS = "renews"
# How often a process marks the runs it owns seen, and how long after its last mark it still counts as alive.
OWNER_SEEN_SECONDS = 30
OWNER_LEASE_SECONDS = 120

# Terminal states are never overwritten: mark_terminal/set_running only act on a run that
# is still QUEUED, RUNNING or WAITING, so a completion racing a cancel can't resurrect a CANCELED run.
_NON_TERMINAL = [In([str(RunStatus.QUEUED), str(RunStatus.RUNNING), str(RunStatus.WAITING)])]
# States owned by a live process; WAITING runs are intentionally suspended with no active owner process.
_OWNED = [In([str(RunStatus.QUEUED), str(RunStatus.RUNNING)])]


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def current_owner(*, renews: bool = False) -> dict[str, Any]:
    """Identify the process currently owning a run, with a fresh ``seen`` timestamp."""
    owner: dict[str, Any] = {"host": socket.gethostname(), "pid": os.getpid(), "seen": _now()}
    if renews:
        owner[OWNER_RENEWS] = True
    return owner


def owner_renews(owner: Optional[dict[str, Any]]) -> bool:
    """Whether ``owner`` declares that its process renews ``seen``."""
    return bool((owner or {}).get(OWNER_RENEWS))


_indexed = IndexedStores()


def _docs():
    """The configured document store, with the indexes backing its reads (status-by-run-id, the per-task listing and
    the runs of an instance) made once per store: a caller that never ``start()``s a runner still gets them."""
    docs = get_config().get_document_store()
    if docs not in _indexed:
        docs.ensure_index(RUNS_COLLECTION, ["run_id"], unique=True)
        docs.ensure_index(RUNS_COLLECTION, ["task_id", "created_at_utc"])
        docs.ensure_index(RUNS_COLLECTION, ["instance_id"])
        _indexed.add(docs)
    return docs


def ensure_indexes() -> None:
    """Make the run index's indexes now rather than on first use."""
    _docs()


def insert_run(record: RunRecord) -> RunRecord:
    record.created_at_utc = record.created_at_utc or _now()
    doc = record.to_dict()
    doc["overrides"] = strip_redacted_keys(doc["overrides"])
    _docs().insert(RUNS_COLLECTION, doc)
    return record


def get_run(run_id: str) -> Optional[RunRecord]:
    doc = _docs().find_one(RUNS_COLLECTION, Filter.of(run_id=run_id))
    return RunRecord.from_dict(doc) if doc else None


def list_runs(
    task_id: Optional[str] = None, limit: int = 50, offset: int = 0
) -> list[RunRecord]:
    filt = Filter.of(task_id=task_id) if task_id else Filter()
    docs = _docs().query(
        RUNS_COLLECTION, filt, sort=Sort.by("created_at_utc", descending=True),
        limit=limit, offset=offset,
    )
    return [RunRecord.from_dict(d) for d in docs]


def count_runs(task_id: Optional[str] = None) -> int:
    return _docs().count(RUNS_COLLECTION, Filter.of(task_id=task_id) if task_id else Filter())


def active_runs(runner: str, limit: int = 100_000) -> list[RunRecord]:
    """Every non-terminal (QUEUED/RUNNING/WAITING) run for ``runner`` — used at startup to reconcile
    orphans a dead process left behind, no matter how many terminal runs precede them."""
    docs = _docs().query(
        RUNS_COLLECTION,
        Filter(conditions={"runner": [Eq(runner)], "status": _NON_TERMINAL}),
        limit=limit,
    )
    return [RunRecord.from_dict(d) for d in docs]


def in_flight_runs(instance_id: str) -> list[RunRecord]:
    """Every QUEUED/RUNNING/WAITING run naming one instance: the run that made it, any that resumed it, and any submitted for
    it under another task, which fails only once it starts."""
    docs = _docs().query(
        RUNS_COLLECTION,
        Filter(conditions={"instance_id": [Eq(instance_id)], "status": _NON_TERMINAL}),
    )
    return [RunRecord.from_dict(d) for d in docs]


def set_running(run_id: str, *, owner: Optional[dict[str, Any]] = None) -> bool:
    """Start a queued run or claim a waiting one, preserving its original start time. When ``owner`` is given, record
    it atomically in the same status transition."""
    fields: dict[str, Any] = {"status": str(RunStatus.RUNNING), "started_at_utc": _now()}
    if owner is not None:
        fields["owner"] = owner
    return bool(_docs().update(
        RUNS_COLLECTION, Filter.of(run_id=run_id, status=str(RunStatus.QUEUED)),
        UpdateSpec(set=fields),
    )) or resume(run_id, owner=owner)


def see(run_id: str) -> bool:
    """Mark a QUEUED/RUNNING run as still seen by its owner: what keeps an owner on another host counting as alive.
    Whether the run was still process-owned to mark."""
    return bool(_docs().update(
        RUNS_COLLECTION,
        Filter(conditions={"run_id": [Eq(run_id)], "status": _OWNED}),
        UpdateSpec(set={"owner.seen": _now()}),
    ))


def mark_terminal(run_id: str, status: RunStatus, error: Optional[str] = None, *,
                  decisions: Optional[dict] = None) -> None:
    """Move a run to a terminal status, but only from QUEUED/RUNNING/WAITING — so a run that a
    concurrent cancel already terminated is left as-is (cancel wins, and it's idempotent). ``decisions``, the
    outside decisions the run recorded by step id, are kept with it when given."""
    _end(run_id, status, error, decisions, _NON_TERMINAL)


def fail_orphaned(run_id: str, error: str) -> bool:
    """QUEUED/RUNNING -> FAILED for a run whose owning process is gone: whether this call ended it. A run that moved
    to WAITING or already ended is left as it is."""
    return _end(run_id, RunStatus.FAILED, error, None, _OWNED)


def end_waiting(run_id: str, status: RunStatus = RunStatus.CANCELED, error: Optional[str] = None) -> bool:
    """WAITING -> ``status``, a terminal one, for a run no process plays: whether this call ended it. A run a pass took
    up again (``resume``) or that already ended is left as it is."""
    if not status.is_terminal:
        raise ValueError(f"{status} is not a terminal status")
    return _end(run_id, status, error, None, [Eq(str(RunStatus.WAITING))])


def _end(run_id: str, status: RunStatus, error: Optional[str], decisions: Optional[dict], states: list) -> bool:
    fields = {"status": str(status), "finished_at_utc": _now(), "error": error, "waiting": None}
    if decisions is not None:
        fields["decisions"] = decisions
    return bool(_docs().update(
        RUNS_COLLECTION, Filter(conditions={"run_id": [Eq(run_id)], "status": states}), UpdateSpec(set=fields)))


def set_waiting(run_id: str, waiting: Optional[dict] = None, decisions: Optional[dict] = None) -> bool:
    """QUEUED/RUNNING -> WAITING when a pass ends at a step that waits, with ``waiting``, what it waits for
    (``RunRecord.waiting``), and ``decisions``, the outside decisions it recorded so far. Whether it moved: a run a
    cancel ended meanwhile stays ended."""
    fields = {"status": str(RunStatus.WAITING), "waiting": waiting}
    if decisions is not None:
        fields["decisions"] = decisions
    return bool(_docs().update(
        RUNS_COLLECTION,
        Filter(conditions={"run_id": [Eq(run_id)], "status": _OWNED}),
        UpdateSpec(set=fields),
    ))


def resume(run_id: str, *, owner: Optional[dict[str, Any]] = None) -> bool:
    """WAITING -> RUNNING, the claim a pass that continues a waiting run makes before it plays it: whether this call
    took it. Exactly one of two calls racing on one run takes it, and none takes a run a cancel ended. When ``owner``
    is given, refresh the run's owner atomically in the same update."""
    fields: dict[str, Any] = {"status": str(RunStatus.RUNNING), "waiting": None, "resumed_at_utc": _now()}
    if owner is not None:
        fields["owner"] = owner
    return bool(_docs().update(
        RUNS_COLLECTION,
        Filter(conditions={"run_id": [Eq(run_id)], "status": [Eq(str(RunStatus.WAITING))]}),
        UpdateSpec(set=fields),
    ))


def waiting_runs(runner: Optional[str] = None, limit: int = 100_000) -> list[RunRecord]:
    """Every WAITING run, of ``runner`` when given: what a runner's sweep reads to continue the runs whose decision is
    in, or whose wait passed its deadline."""
    conditions = {"status": [Eq(str(RunStatus.WAITING))]}
    if runner is not None:
        conditions["runner"] = [Eq(runner)]
    docs = _docs().query(RUNS_COLLECTION, Filter(conditions=conditions), limit=limit)
    return [RunRecord.from_dict(d) for d in docs]
