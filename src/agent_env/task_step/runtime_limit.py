"""A prompt's wall-clock budget survives task rollback and checkpoint resume."""

from __future__ import annotations

import hashlib
import math
import time
from contextvars import ContextVar
from dataclasses import dataclass

from agent_env.config import get_config
from agent_env.store.document_store import Eq, Exists, Filter, UpdateSpec


MAX_RUNTIME_LIMIT_SECONDS = 86400


class RuntimeLimitExceeded(TimeoutError):
    """A solver spent its full runtime budget; retrying cannot extend it."""


def validate_runtime_limit(value: int | None) -> None:
    if value is not None and (type(value) is not int or not 1 <= value <= MAX_RUNTIME_LIMIT_SECONDS):
        raise ValueError(f"runtime_limit_seconds must be an integer between 1 and {MAX_RUNTIME_LIMIT_SECONDS}")


def _valid_deadline(value: float) -> float:
    if type(value) not in (int, float) or not math.isfinite(value):
        raise ValueError("Stored prompt runtime deadline must be a finite timestamp")
    return value


def start_step_runtime(instance_id: str, step_id: str, limit_seconds: int, *, saved_deadline: float | None = None) -> float:
    """Persist the earliest deadline outside the journal; even deliberate same-instance reruns retain it."""
    validate_runtime_limit(limit_seconds)
    proposed = time.time() + limit_seconds
    if saved_deadline is not None:
        proposed = min(proposed, _valid_deadline(saved_deadline))
    key = hashlib.sha256(step_id.encode()).hexdigest()
    path = f"step_runtime_deadlines.{key}"
    store = get_config().get_document_store()
    found = store.update_one_and_get(
        "task_instances",
        Filter.of(instance_id=instance_id).where(path, Exists(present=False)),
        UpdateSpec(set={path: proposed}),
        return_after=True,
    )
    if found is None:
        found = store.find_one("task_instances", Filter.of(instance_id=instance_id))
    if found is None:
        raise ValueError(f"Runtime limit needs an existing task instance: {instance_id!r}")
    current = _valid_deadline(found["step_runtime_deadlines"][key])
    while proposed < current:
        found = store.update_one_and_get(
            "task_instances", Filter.of(instance_id=instance_id).where(path, Eq(current)),
            UpdateSpec(set={path: proposed}), return_after=True,
        )
        if found is None:
            found = store.find_one("task_instances", Filter.of(instance_id=instance_id))
        if found is None:
            raise ValueError(f"Runtime limit needs an existing task instance: {instance_id!r}")
        current = _valid_deadline(found["step_runtime_deadlines"][key])
    return current


@dataclass(frozen=True)
class PromptRuntime:
    deadline: float
    monotonic_deadline: float

    @classmethod
    def start(cls, instance_id: str | None, step_id: str, limit: int, *, saved_deadline: float | None = None) -> PromptRuntime:
        validate_runtime_limit(limit)
        if instance_id is None:
            raise ValueError("runtime_limit_seconds needs a recorded task instance")
        deadline = start_step_runtime(instance_id, step_id, limit, saved_deadline=saved_deadline)
        remaining = deadline - time.time()
        if remaining <= 0:
            raise RuntimeLimitExceeded("Solver runtime limit exhausted before resume")
        return cls(deadline, time.monotonic() + remaining)

    def remaining(self) -> float:
        remaining = min(self.deadline - time.time(), self.monotonic_deadline - time.monotonic())
        if remaining <= 0:
            raise RuntimeLimitExceeded("Solver runtime limit exhausted")
        return remaining

    def timeout_seconds(self) -> int:
        return math.ceil(self.remaining())


ACTIVE_PROMPT_RUNTIME: ContextVar[PromptRuntime | None] = ContextVar("prompt_runtime", default=None)
