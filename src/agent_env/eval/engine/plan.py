"""An eval instance planned before anything is written or submitted: a picked grade is checked against every task,
each task's refs are resolved into the intent lock and its slots' locks (``agent_env.eval.resolve``), the slots are laid
out replica by replica, and last the runner admits the concurrency. A refusal here leaves no record and the runner as
it was."""

from __future__ import annotations

import dataclasses
import functools
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Mapping, Optional, Sequence

from agent_env.eval.headline import TaskGrades, resolve_headline
from agent_env.eval.instance import (DEFAULT_MAX_CONCURRENCY, EvalInstance, EvalSettings, EvalSource,
                                     RunnerDeclarations, Slot, new_eval_instance_id, planned_slots)
from agent_env.eval.resolve import Resolution, resolve
from agent_env.eval.stats import TaskKey
from agent_env.eval.summary.load import solver_agent
from agent_env.runner.runner import Runner
from agent_env.task.task import Task


@dataclass(frozen=True)
class EvalRequest:
    """What to run: the ``source`` the instance records; each task at its version, with whether the eval named no
    version for it (``tasks``), in the eval's order; the ``settings``; and what every run is handed: the
    ``user_overrides``, ``agent_model``, ``agent_artifact_id`` and ``metadata``."""

    source: EvalSource
    tasks: Sequence[tuple[Task, bool]]
    settings: EvalSettings = field(default_factory=EvalSettings)
    user_overrides: Mapping[str, Any] = field(default_factory=dict)
    agent_model: Optional[str] = None
    agent_artifact_id: Optional[str] = None
    metadata: Mapping[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class EvalPlan:
    """A request planned: the instance to record, its slots in the order they're submitted, what resolution pinned,
    each task's grades and the agent each task runs as its solver."""

    request: EvalRequest
    instance: EvalInstance
    slots: list[Slot]
    resolution: Resolution
    grades: list[TaskGrades]
    agents: Mapping[TaskKey, Optional[str]]

    def task(self, slot: Slot) -> Task:
        return self._tasks[(slot.task_id, slot.task_version)]

    @functools.cached_property
    def _tasks(self) -> dict[TaskKey, Task]:
        return {(task.id, task.version): task for task, _ in self.request.tasks}


def plan_eval(request: EvalRequest, runner: Runner, *, now: Optional[datetime] = None) -> EvalPlan:
    """Plan ``request`` to run through ``runner``, writing nothing. Refused with ValueError for settings out of range,
    a picked ``grade`` some task lacks, naming them, or a ``max_concurrency`` above the runner's configured workers;
    left unset, it is ``DEFAULT_MAX_CONCURRENCY``, or the configured workers when fewer. The runner admits it last."""
    settings = request.settings
    if settings.max_concurrency is None:
        limit = runner.workers_limit
        settings = dataclasses.replace(settings, max_concurrency=min(DEFAULT_MAX_CONCURRENCY, limit or
                                                                     DEFAULT_MAX_CONCURRENCY))
    settings.validate()
    grades = [TaskGrades.of(task) for task, _ in request.tasks]
    if settings.grade is not None:
        resolve_headline(grades, settings.grade, strict=True)
    scoring = {name: value for name, value in (("grade", settings.grade),
                                               ("min_passing_score", settings.min_passing_score)) if value is not None}
    resolution = resolve(request.tasks, request.user_overrides, agent_model=request.agent_model,
                         agent_artifact_id=request.agent_artifact_id, scoring=scoring)
    instance = EvalInstance(
        id=new_eval_instance_id(request.source.eval_id or request.tasks[0][0].id), source=request.source,
        settings=settings, runner=RunnerDeclarations.of(runner),
        created_at=(now or datetime.now(timezone.utc)).isoformat(), intent_lock=resolution.intent_lock)
    keys = [(task.id, task.version) for task, _ in request.tasks]
    slots = planned_slots(instance.id, keys, settings.k, locks=resolution.task_locks)
    agents = {(task.id, task.version): solver_agent(task.steps, resolution.intent_lock.overrides,
                                                    resolution.task_locks[(task.id, task.version)])
              for task, _ in request.tasks}
    runner.admit(settings.max_concurrency)
    return EvalPlan(request, instance, slots, resolution, grades, agents)
