"""An eval instance planned before anything is written or submitted: the runner admits the concurrency asked for, a
picked grade is checked against every task, each task's refs are resolved into the intent lock and its slots' locks
(``agent_env.eval.resolve``), and the slots are laid out replica by replica. A refusal here leaves no record."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Mapping, Optional, Sequence

from agent_env.eval.headline import TaskGrades, resolve_headline
from agent_env.eval.instance import (EvalInstance, EvalSettings, EvalSource, RunnerDeclarations, Slot,
                                     new_eval_instance_id, planned_slots)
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
        return next(task for task, _ in self.request.tasks if (task.id, task.version) == (slot.task_id,
                                                                                          slot.task_version))


def plan_eval(request: EvalRequest, runner: Runner, *, now: Optional[datetime] = None) -> EvalPlan:
    """Plan ``request`` to run through ``runner``, writing nothing. Refused with ValueError for settings out of range,
    a ``max_concurrency`` above the runner's configured workers, or a picked ``grade`` some task lacks, naming them."""
    settings = request.settings
    settings.validate()
    runner.admit(settings.max_concurrency)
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
    return EvalPlan(request, instance, slots, resolution, grades, agents)
