"""An eval instance: one run of an eval, recorded before its first submit so that it can be shown, resumed, regraded
and compared. Its slots, one per task and replica, are documents of their own, each listing the attempts (task runs)
that filled it in order, each with its own result; a slot's result is its last attempt's.

After creation one process at a time drives an eval instance: it holds the instance's lease (``driver``), and the
lease's ``driver_epoch`` fences every write it makes, as ``agent_env.eval.instance_store`` describes.

Reading is lenient and writing strict: a status, state, source kind or time this version doesn't know loads as stored,
since a newer version may have written it to a store several versions share, and the store refuses one before it
writes it."""

from __future__ import annotations

import secrets
import string
from collections import Counter
from dataclasses import dataclass, field
from datetime import datetime, timezone
from enum import StrEnum
from typing import Any, Mapping, Optional

from agent_env.eval.lock import IntentLock, TaskLock


class EvalInstanceStatus(StrEnum):
    PLANNING = "planning"
    RUNNING = "running"
    FINISHED = "finished"
    STOPPED_BUDGET = "stopped_budget"
    INTERRUPTED = "interrupted"
    CANCELLED = "cancelled"


class SlotState(StrEnum):
    """Where a slot stands: ``planned`` before its first attempt, ``running`` while its last attempt runs, and then
    how that attempt ended. An ``ungraded`` attempt's result says why: a grader failure, never retried, or an
    infrastructure failure that outlasted its retries."""

    PLANNED = "planned"
    RUNNING = "running"
    GRADED = "graded"
    UNGRADED = "ungraded"
    CANCELLED = "cancelled"
    INTERRUPTED = "interrupted"


ENDED_STATES = (SlotState.GRADED, SlotState.UNGRADED, SlotState.CANCELLED, SlotState.INTERRUPTED)
ENDED_STATUSES = (EvalInstanceStatus.FINISHED, EvalInstanceStatus.STOPPED_BUDGET, EvalInstanceStatus.INTERRUPTED,
                  EvalInstanceStatus.CANCELLED)


class SourceKind(StrEnum):
    EVAL = "eval"
    BUNDLE = "bundle"
    TASKS = "tasks"


ID_SUFFIX_CHARS = 8  # as many random characters as a task run's id ends with


def new_eval_instance_id(root_id: str) -> str:
    """A fresh id for a run of the eval ``root_id``, derived from it, as a task run's is, so the record keeps the eval's
    namespace."""
    suffix = "".join(secrets.choice(string.ascii_lowercase + string.digits) for _ in range(ID_SUFFIX_CHARS))
    return f"{root_id}-{suffix}"


def utc_timestamp(value: str) -> str:
    """``value``, an ISO 8601 time with its offset, in UTC to the microsecond, so that sorting the text sorts the
    times whoever wrote them."""
    when = datetime.fromisoformat(value)
    if when.tzinfo is None:
        raise ValueError(f"a time needs its UTC offset, got {value!r}")
    return when.astimezone(timezone.utc).isoformat(timespec="microseconds")


def _known(enum: type[StrEnum], value: Any) -> Any:
    """``value`` as a member of ``enum``, or as given when this version doesn't know it."""
    try:
        return enum(value)
    except ValueError:
        return value


def _read_time(value: Any) -> Any:
    try:
        return utc_timestamp(value)
    except (TypeError, ValueError):
        return value


def refuse_unknown(enum: type[StrEnum], value: Any, what: str) -> None:
    if not isinstance(value, enum):
        raise ValueError(f"unknown {what} {value!r}; known: {', '.join(enum)}")


def slot_id(task_id: str, task_version: int, replica: int) -> str:
    """``task_id@version#replica``, the replica counted from 1."""
    if replica < 1:
        raise ValueError(f"a slot's replica counts from 1, got {replica}")
    return f"{task_id}@{task_version}#{replica}"


def attempt_key(eval_instance_id: str, slot_id: str, n: int) -> str:
    """The idempotency key attempt ``n`` (counted from 1) of a slot is submitted under, so a resubmit after a crash, or
    by an overlapping driver, gets the same run back from a runner that honours keys."""
    if n < 1:
        raise ValueError(f"a slot's attempts count from 1, got {n}")
    return f"{eval_instance_id}:{slot_id}:{n}"


@dataclass
class EvalSource:
    """What the eval instance runs: a stored eval, a bundle's eval, or tasks named on their own, which its slots
    list."""

    kind: SourceKind | str
    eval_id: Optional[str] = None
    eval_version: Optional[int] = None

    def __post_init__(self) -> None:
        self.kind = _known(SourceKind, self.kind)

    def to_dict(self) -> dict:
        return {"kind": str(self.kind), "eval_id": self.eval_id, "eval_version": self.eval_version}

    @classmethod
    def from_dict(cls, data: dict) -> EvalSource:
        return cls(kind=data["kind"], eval_id=data.get("eval_id"), eval_version=data.get("eval_version"))


DEFAULT_MAX_CONCURRENCY = 4


@dataclass
class EvalSettings:
    """What the eval instance was asked to do, kept so a resume does it again: ``k`` runs of each task, at most
    ``max_concurrency`` at once (None until planning fills in its default); and how its summary scores them: by
    ``grade`` in place of each task's headline, and with ``min_passing_score`` re-deriving each pass, when set."""

    k: int = 1
    max_concurrency: Optional[int] = None
    grade: Optional[str] = None
    min_passing_score: Optional[float] = None

    def validate(self) -> None:
        if self.k < 1:
            raise ValueError(f"k counts the runs of each task and must be at least 1, got {self.k}")
        if self.max_concurrency is not None and self.max_concurrency < 1:
            raise ValueError(f"max_concurrency must be at least 1, got {self.max_concurrency}")
        if self.min_passing_score is not None and not 0.0 < self.min_passing_score <= 1.0:
            raise ValueError(f"min_passing_score must be above 0 and at most 1, got {self.min_passing_score!r}")

    def to_dict(self) -> dict:
        return {"k": self.k, "max_concurrency": self.max_concurrency, "grade": self.grade,
                "min_passing_score": self.min_passing_score}

    @classmethod
    def from_dict(cls, data: dict) -> EvalSettings:
        return cls(k=data.get("k", 1), max_concurrency=data.get("max_concurrency"),
                   grade=data.get("grade"), min_passing_score=data.get("min_passing_score"))


@dataclass
class RunnerDeclarations:
    """The runner an eval instance submits through, with what it declared when the instance started."""

    type: str
    runs_outlive_submitter: bool = False
    retries_infra: bool = False

    @classmethod
    def of(cls, runner) -> RunnerDeclarations:
        return cls(type=runner.type, runs_outlive_submitter=runner.runs_outlive_submitter,
                   retries_infra=runner.retries_infra)

    def to_dict(self) -> dict:
        return {"type": self.type, "runs_outlive_submitter": self.runs_outlive_submitter,
                "retries_infra": self.retries_infra}

    @classmethod
    def from_dict(cls, data: dict) -> RunnerDeclarations:
        return cls(type=data["type"], runs_outlive_submitter=bool(data.get("runs_outlive_submitter")),
                   retries_infra=bool(data.get("retries_infra")))


@dataclass
class Driver:
    """The process holding an eval instance's lease: ``holder`` names it uniquely, ``seen_at`` is when it last
    renewed the lease, and ``take_id`` names the take that gave it the lease, so a take knows its own write from
    another take's by the same holder."""

    holder: str
    seen_at: str
    take_id: Optional[str] = None

    def __post_init__(self) -> None:
        self.seen_at = _read_time(self.seen_at)

    def to_dict(self) -> dict:
        return {"holder": self.holder, "seen_at": self.seen_at, "take_id": self.take_id}

    @classmethod
    def from_dict(cls, data: dict) -> Driver:
        return cls(holder=data["holder"], seen_at=data["seen_at"], take_id=data.get("take_id"))


@dataclass
class EvalInstance:
    """The record of one eval run, without its slots, which ``agent_env.eval.instance_store`` keeps beside it.

    ``driver`` is the process holding its lease, None when no process does, and ``driver_epoch`` moves on every take and
    release of the lease, so a write made under an earlier one is refused. ``summary`` is the driver's rollup of the
    slots; it is final once no driver holds the instance, since a driver writes it last as it releases the lease.
    ``intent_lock`` is what every run of it was planned with, written with it before its first run
    (``agent_env.eval.resolve``); each slot carries its own task's part. ``status`` keeps a value this version doesn't know as the string stored, as ``Attempt.state`` and
    ``EvalSource.kind`` do. ``error`` is what stopped a driver that failed, its ``type`` and ``message``, written as it
    released the instance; None for an instance that ended any other way."""

    id: str
    source: EvalSource
    settings: EvalSettings
    runner: RunnerDeclarations
    created_at: str
    status: EvalInstanceStatus | str = EvalInstanceStatus.PLANNING
    driver: Optional[Driver] = None
    driver_epoch: int = 0
    summary: Optional[dict[str, Any]] = None
    intent_lock: Optional[IntentLock] = None
    error: Optional[dict[str, Any]] = None

    def __post_init__(self) -> None:
        self.status = _known(EvalInstanceStatus, self.status)
        self.created_at = _read_time(self.created_at)

    def validate(self) -> None:
        """Refuse a status or source kind this version doesn't know, a ``created_at`` that isn't ISO 8601 with its
        offset, or settings out of range, before the record is written."""
        refuse_unknown(EvalInstanceStatus, self.status, "eval instance status")
        refuse_unknown(SourceKind, self.source.kind, "eval source kind")
        utc_timestamp(self.created_at)
        self.settings.validate()

    @property
    def eval_id(self) -> Optional[str]:
        return self.source.eval_id

    @property
    def final_summary(self) -> Optional[dict[str, Any]]:
        """The summary, when no driver holds the instance; while one does, or after one stopped without releasing it,
        the summary is only its progress."""
        return self.summary if self.driver is None else None

    def to_dict(self) -> dict:
        return {
            "id": self.id,
            "eval_id": self.eval_id,
            "source": self.source.to_dict(),
            "settings": self.settings.to_dict(),
            "runner": self.runner.to_dict(),
            "created_at": self.created_at,
            "status": str(self.status),
            "driver": self.driver.to_dict() if self.driver else None,
            "driver_epoch": self.driver_epoch,
            "summary": self.summary,
            "intent_lock": self.intent_lock.to_dict() if self.intent_lock else None,
            "error": self.error,
        }

    @classmethod
    def from_dict(cls, data: dict) -> EvalInstance:
        return cls(
            id=data["id"],
            source=EvalSource.from_dict(data["source"]),
            settings=EvalSettings.from_dict(data.get("settings") or {}),
            runner=RunnerDeclarations.from_dict(data["runner"]),
            created_at=data["created_at"],
            status=data.get("status", EvalInstanceStatus.PLANNING),
            driver=Driver.from_dict(data["driver"]) if data.get("driver") else None,
            driver_epoch=data.get("driver_epoch", 0),
            summary=data.get("summary"),
            intent_lock=IntentLock.from_dict(data["intent_lock"]) if data.get("intent_lock") else None,
            error=data.get("error"),
        )


@dataclass
class Attempt:
    """One run that filled a slot, with its own task instance: ``state`` is how it ended, None while it runs, and
    ``result`` what its task instance recorded."""

    run_id: str
    instance_id: str
    state: SlotState | str | None = None
    result: Optional[dict[str, Any]] = None

    def __post_init__(self) -> None:
        if self.state is not None:
            self.state = _known(SlotState, self.state)

    def to_dict(self) -> dict:
        return {"run_id": self.run_id, "instance_id": self.instance_id,
                "state": None if self.state is None else str(self.state), "result": self.result}

    @classmethod
    def from_dict(cls, data: dict) -> Attempt:
        return cls(run_id=data["run_id"], instance_id=data["instance_id"], state=data.get("state"),
                   result=data.get("result"))


@dataclass
class Slot:
    """One planned run of an eval instance: a task at its pinned version and a replica. ``attempts`` are the runs that
    filled it, oldest first; attempt n is ``attempts[n - 1]``. ``driver_epoch`` is the epoch of the lease that wrote
    it last. ``lock`` is its task's part of the instance's intent, which every attempt runs with.
    ``id`` is ``task_id@version#replica`` when planned, and as stored when read."""

    eval_instance_id: str
    task_id: str
    task_version: int
    replica: int
    attempts: list[Attempt] = field(default_factory=list)
    driver_epoch: int = 0
    rev: int = 0
    id: Optional[str] = None
    lock: Optional[TaskLock] = None

    def __post_init__(self) -> None:
        if self.id is None:
            self.id = slot_id(self.task_id, self.task_version, self.replica)

    @property
    def state(self) -> SlotState | str:
        if not self.attempts:
            return SlotState.PLANNED
        last = self.attempts[-1].state
        return SlotState.RUNNING if last is None else last

    @property
    def result(self) -> Optional[dict[str, Any]]:
        return self.attempts[-1].result if self.attempts else None

    def to_dict(self) -> dict:
        return {
            "eval_instance_id": self.eval_instance_id,
            "id": self.id,
            "task_id": self.task_id,
            "task_version": self.task_version,
            "replica": self.replica,
            "attempts": [attempt.to_dict() for attempt in self.attempts],
            "driver_epoch": self.driver_epoch,
            "rev": self.rev,
            "lock": self.lock.to_dict() if self.lock else None,
        }

    @classmethod
    def from_dict(cls, data: dict) -> Slot:
        return cls(
            eval_instance_id=data["eval_instance_id"],
            task_id=data["task_id"],
            task_version=data["task_version"],
            replica=data["replica"],
            attempts=[Attempt.from_dict(attempt) for attempt in data.get("attempts") or []],
            driver_epoch=data.get("driver_epoch", 0),
            rev=data.get("rev", 0),
            id=data.get("id"),
            lock=TaskLock.from_dict(data["lock"]) if data.get("lock") else None,
        )


def planned_slots(eval_instance_id: str, tasks: list[tuple[str, int]], k: int,
                  locks: Optional[Mapping[tuple[str, int], TaskLock]] = None) -> list[Slot]:
    """The slots of running each ``(task_id, task_version)`` ``k`` times: replicas 1 to ``k`` of every task, each
    carrying its task's lock from ``locks`` when given."""
    if k < 1:
        raise ValueError(f"k counts the runs of each task and must be at least 1, got {k}")
    if twice := sorted(f"{task_id}@{version}" for (task_id, version), n in Counter(tasks).items() if n > 1):
        raise ValueError(f"each task is planned once at a version, so its slots don't collide: {', '.join(twice)}")
    if locks is not None and (unlocked := [f"{task_id}@{version}" for task_id, version in tasks
                                           if (task_id, version) not in locks]):
        raise ValueError(f"no lock was resolved for {', '.join(unlocked)}")
    return [Slot(eval_instance_id, task_id, task_version, replica,
                 lock=locks[(task_id, task_version)] if locks is not None else None)
            for replica in range(1, k + 1) for task_id, task_version in tasks]
