"""The ``Runner`` seam: dispatch a task run and return a handle to poll. Selected via
``[runner]`` in ``.agentenv/config.toml`` like a store.

``RunStatus`` and ``submit``'s ``(run_id, instance_id)`` return are the contract every
backend maps onto, so callers work against any configured runner unchanged.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from enum import StrEnum
from typing import Any, ClassVar, Collection, Optional

KEEP_KEY = "keep"


class RunStatus(StrEnum):
    """Run lifecycle, engine-neutral: a backend maps its own states onto these. ``QUEUED``
    is the pre-start state and is non-terminal."""

    QUEUED = "QUEUED"
    RUNNING = "RUNNING"
    WAITING = "WAITING"
    COMPLETED = "COMPLETED"
    FAILED = "FAILED"
    CANCELED = "CANCELED"

    @property
    def is_terminal(self) -> bool:
        return self in (RunStatus.COMPLETED, RunStatus.FAILED, RunStatus.CANCELED)


@dataclass(frozen=True)
class RunHandle:
    """Returned by ``submit`` before the run starts. ``run_id`` is the hub's
    ``workflow_id`` (a minted id under the local runner); ``instance_id`` is minted at
    submit time so a caller can link to the run immediately."""

    run_id: str
    instance_id: str


@dataclass
class RunRecord:
    """The persisted state of one run."""

    run_id: str
    runner: str
    task_id: str
    task_version: Optional[int]
    instance_id: str
    status: RunStatus = RunStatus.QUEUED
    created_at_utc: Optional[str] = None
    started_at_utc: Optional[str] = None
    finished_at_utc: Optional[str] = None
    error: Optional[str] = None
    overrides: dict[str, Any] = field(default_factory=dict)
    owner: Optional[dict[str, Any]] = None
    waiting: Optional[dict[str, Any]] = None
    decisions: dict[str, Any] = field(default_factory=dict)
    resumed_at_utc: Optional[str] = None

    @property
    def wait_info(self) -> Optional[dict[str, Any]]:
        return self.waiting

    def to_dict(self) -> dict:
        return {
            "run_id": self.run_id,
            "runner": self.runner,
            "task_id": self.task_id,
            "task_version": self.task_version,
            "instance_id": self.instance_id,
            "status": str(self.status),
            "created_at_utc": self.created_at_utc,
            "started_at_utc": self.started_at_utc,
            "finished_at_utc": self.finished_at_utc,
            "error": self.error,
            "overrides": self.overrides,
            "owner": self.owner,
            "waiting": self.waiting,
            "decisions": self.decisions,
            "resumed_at_utc": self.resumed_at_utc,
        }

    @classmethod
    def from_dict(cls, data: dict) -> "RunRecord":
        return cls(
            run_id=data["run_id"],
            runner=data.get("runner", ""),
            task_id=data["task_id"],
            task_version=data.get("task_version"),
            instance_id=data["instance_id"],
            status=RunStatus(data.get("status", RunStatus.QUEUED)),
            created_at_utc=data.get("created_at_utc"),
            started_at_utc=data.get("started_at_utc"),
            finished_at_utc=data.get("finished_at_utc"),
            error=data.get("error"),
            overrides=data.get("overrides") or {},
            owner=data.get("owner"),
            waiting=data.get("waiting", data.get("wait_info")),
            decisions=data.get("decisions") or {},
            resumed_at_utc=data.get("resumed_at_utc"),
        )


class Runner(ABC):
    """Dispatches task runs and reports on them, recording each run in ``agent_env.runner.store``.

    ``type`` is persisted on every run record: a hub restarted under a different
    ``[runner]`` reports on a run it does not own rather than misreporting it.

    Two declarations say what an eval can rely on, and the conformance kit holds a runner to each:
    ``runs_outlive_submitter``, that a run keeps going after the process that submitted it stops, so a resume
    reattaches to it through ``status`` rather than submitting it again; and ``retries_infra``, that the runner runs
    a run again itself after an infrastructure failure, so the eval engine adds no attempts of its own.
    """

    type: str = "runner"
    runs_outlive_submitter: ClassVar[bool] = False
    retries_infra: ClassVar[bool] = False
    saves_waiting_runs: ClassVar[bool] = False

    async def continue_run(self, run_id: str) -> bool:
        """Start another pass of a saved run. A runner that polls in process has nothing to start."""
        return False

    @classmethod
    def from_config(cls, **config) -> Runner:
        """Construct from the resolved ``[runner.config]`` table."""
        return cls(**config)

    @abstractmethod
    async def submit(
        self,
        task_id: str,
        task_version: Optional[int] = None,
        *,
        agent_model: Optional[str] = None,
        agent_artifact_id: Optional[str] = None,
        metadata: Optional[dict] = None,
        instance_id: Optional[str] = None,
    ) -> RunHandle:
        """Enqueue a run and return its handle immediately, without waiting for it.

        With ``instance_id`` the run continues that instance from its stored context, at ``metadata["start_step"]``.
        A run whose ``metadata[KEEP_KEY]`` is set and that ends on its own, passed or failed, is left up: whoever
        submitted it tears it down. A cancelled run is torn down either way."""

    @abstractmethod
    async def status(self, run_id: str) -> Optional[RunRecord]:
        """The current record for ``run_id``, or None if this runner has no such run."""

    @abstractmethod
    async def cancel(self, run_id: str) -> bool:
        """Request cancellation; True if the run was queued/running and is now canceled."""

    async def settle(self, run_ids: Collection[str]) -> None:
        """Return once each of ``run_ids`` that has ended has also written what it writes after it ends, such as its
        teardown's usage, so a caller summing its runs reads all of it. This default returns at once, for a runner that
        marks a run ended only after that."""

    @property
    def workers_limit(self) -> Optional[int]:
        """The most runs this runner runs at once when its configuration sets that; None when nothing configured it,
        though it may apply a default of its own."""
        return None

    def admit(self, concurrency: int) -> None:
        """Get ready for a caller that keeps up to ``concurrency`` runs in flight, before its first submit: refused with
        ValueError above the configured ``workers_limit``. A runner with only a default of its own raises it."""
        if (limit := self.workers_limit) is not None and concurrency > limit:
            raise ValueError(f"the configured [runner] runs at most {limit} runs at once (its workers), so "
                             f"{concurrency} can't be in flight: ask for at most {limit}, or configure more workers")

    async def start(self) -> None:
        """Begin processing work. No-op for runners backed by an external service."""

    async def stop(self) -> None:
        """Stop processing and release resources."""


def run_outcome(context: Any, exc: Optional[BaseException] = None) -> tuple[RunStatus, Optional[str]]:
    """How a finished ``Task.run()`` ended, with its error: FAILED if it raised ``exc``, else FAILED if a failed step
    on the context was not retried (one with ``fail_task_on_error`` off fails without raising; a malformed entry
    counts), else COMPLETED. Every runner records a run's end by this rule."""
    if exc is not None:
        return RunStatus.FAILED, f"{type(exc).__name__}: {exc}"
    failed = [
        f for f in (context.metadata or {}).get("failed_steps") or []
        if not (isinstance(f, dict) and f.get("retried"))
    ]
    return (RunStatus.FAILED, str(failed)) if failed else (RunStatus.COMPLETED, None)
