"""Base TaskStep model for AgentEnv."""

from __future__ import annotations

import copy
import dataclasses
import os
from abc import ABC, abstractmethod
from collections.abc import Mapping
from dataclasses import dataclass
from enum import StrEnum
from typing import TYPE_CHECKING, Any, ClassVar, Optional, Self

from agent_env.task_step.context import TaskStepContext
from agent_env.task_step.templates import TemplateKind, check_declarations, resolve_fields
from agent_env.entity.refs import EntityRef
from agent_env.entity.scopes import FieldScope

if TYPE_CHECKING:
    from agent_env.task_step.store import TaskStepQuery


@dataclass
class TaskStepDependency:
    task_step_id: str

    @classmethod
    def from_dict(cls, data: str | dict[str, Any]) -> "TaskStepDependency":
        """One ``depends_on`` entry: a step id, or ``{"task_step_id": <step id>}``."""
        if isinstance(data, str):
            return cls(task_step_id=data)
        if isinstance(data, dict) and "task_step_id" in data:
            return cls(task_step_id=data["task_step_id"])
        raise ValueError(f'a depends_on entry is a step id or {{"task_step_id": "<step id>"}}, not {data!r}')


def dependencies(raw: Any) -> list[TaskStepDependency] | None:
    """``depends_on`` as written, read into dependencies. None, which runs a step after every earlier one,
    stays None; a lone step id is refused rather than read as a list of its characters."""
    if raw is None:
        return None
    if not isinstance(raw, (list, tuple)):
        raise ValueError(f"depends_on is a list of step ids, not {raw!r}")
    return [dep if isinstance(dep, TaskStepDependency) else TaskStepDependency.from_dict(dep) for dep in raw]


class StepRole(StrEnum):
    """What a step contributes to a run, so a tolerated failure says what the run lost."""

    GRADER = "grader"
    EVIDENCE = "evidence"
    AGENT = "agent"
    ENVIRONMENT = "environment"  # deploys what the agent acts in
    AGENT_SETUP = "agent_setup"  # deploys or installs an agent, or the user it talks to
    OTHER = "other"


def attach_base_fields(step: "TaskStep", data: dict[str, Any]) -> "TaskStep":
    """Hydrate the base fields most step ``__init__``s don't accept (``retry_config``, ``step_role``) after
    ``step_cls.from_dict`` at the generic parse sites, so they survive round-trips on every step type."""
    raw = data.get("retry_config")
    if raw is not None and getattr(step, "retry_config", None) is None:
        step.retry_config = RetryConfig.from_dict(raw)
    if data.get("step_role") is not None:
        step.step_role = StepRole(data["step_role"])
    return step


@dataclass
class RetryConfig:
    """Where a step resumes from on a retry, and how many retries to allow.

    ``retry_from_step_id`` is required. Set to the step itself it re-runs only
    this step. Point it at an earlier dependency ancestor to roll the world back
    to there and re-dispatch the span (``retry_from_step_id`` .. failed step) as
    ordinary steps on a freshly redeployed world (see ``Task._drive_dag``). The
    task author owns the resume point; the platform does not decide which steps
    are safe to re-run.

    ``max_retries`` (default 1) bounds how many times a step may trigger this
    rollback-and-re-dispatch before the failure is treated as terminal."""

    retry_from_step_id: str
    max_retries: int = 1
    # A step type's own default (``TaskStep.default_retry_config``), never written into the stored task.
    implied: bool = dataclasses.field(default=False, compare=False)

    def to_dict(self) -> dict[str, Any]:
        return {"retry_from_step_id": self.retry_from_step_id, "max_retries": self.max_retries}

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "RetryConfig":
        # go_to_step_id = wire alias; retry_from_step_id canonical (only spelling emitted).
        step_id = data.get("retry_from_step_id", data.get("go_to_step_id"))
        if step_id is None:
            raise ValueError("retry_config requires 'retry_from_step_id' (or 'go_to_step_id')")
        max_retries = data.get("max_retries", 1)
        # bool is an int subclass; reject it and non-ints so a bad value fails at
        # parse time, not mid-run inside the scheduler's retry-budget comparison.
        if isinstance(max_retries, bool) or not isinstance(max_retries, int):
            raise ValueError(f"retry_config.max_retries must be an int, got {max_retries!r}")
        if max_retries < 0:
            raise ValueError(f"retry_config.max_retries must be >= 0, got {max_retries}")
        return cls(retry_from_step_id=step_id, max_retries=max_retries)


class TaskStep(ABC):
    """Base class for all task steps. Immutable - each modification creates a new version."""

    type: ClassVar[str] = "task_step"
    DEFAULT_TTL_SECONDS: ClassVar[int] = 7200
    DEFAULT_AGENT_NAME: ClassVar[str] = "default-agent"
    # Fields holding env, A2A agent or artifact ids; None means undeclared.
    entity_refs: ClassVar[tuple[EntityRef, ...] | None] = None
    # Fields holding paths into a run's context (``context_path_segments``), as dotted keys with ``[]`` / ``{}`` for each
    # element or value; a bundle rewrites the ids in them as it does entity_refs'.
    context_paths: ClassVar[tuple[str, ...]] = ()
    # The fields whose templates resolve when the step runs (``resolve_templates``), by the path grammar context_paths
    # uses, each with what its value becomes; everywhere else ``${`` is literal. Never inherited, as entity_refs isn't.
    template_fields: ClassVar[Mapping[str, TemplateKind]] = {}
    # Each field of a scope other than the task's, by its path in the stored step; any other field is task-scoped. A
    # subclass merges its parent's. Such a field is optional, so a step written out without it still builds and runs.
    field_scopes: ClassVar[Mapping[str, FieldScope]] = {"metadata.attribution": FieldScope.USER}
    # A step type declares its role; one step overrides it in config, e.g. a run_code step that grades. Not
    # ``role``: deploy_agent and modify_env_tool_access already use that name for their own config.
    step_role: StepRole = StepRole.OTHER

    def __init_subclass__(cls, **kwargs: Any) -> None:
        super().__init_subclass__(**kwargs)
        # Never inherited: a subclass may add id fields its parent's declaration misses.
        if "entity_refs" not in vars(cls):
            cls.entity_refs = None
        if "context_paths" not in vars(cls):
            cls.context_paths = ()
        if "template_fields" not in vars(cls):
            cls.template_fields = {}
        check_declarations(cls)

    def __init__(
        self,
        id: str,
        version: Optional[int],
        depends_on: Optional[list] = None,
        fail_task_on_error: bool = True,
        retry_config: Optional["RetryConfig | dict"] = None,
    ):
        self.id = id
        self.version = version
        self.depends_on = dependencies(depends_on)
        self.fail_task_on_error = fail_task_on_error
        if retry_config is not None and not isinstance(retry_config, RetryConfig):
            retry_config = RetryConfig.from_dict(retry_config)
        self.retry_config = retry_config

    @abstractmethod
    async def execute(self, context: TaskStepContext) -> TaskStepContext | None:
        """Execute this task step."""
        pass

    def deploys_env(self) -> Optional[tuple[str, Optional[int]]]:
        """The env id this step deploys and the version it pins, None for its latest, which the preflights of the
        steps after it read that env at; None for a step that deploys no env."""
        return None

    def preflight(self) -> list[str]:
        """Config problems detectable before a run, one message each; empty when fine.

        Overrides must not need a sandbox or a deployed env.
        """
        return []

    def config_problems(self) -> list[str]:
        """Problems in this step's own fields, found without reading a store; empty when fine. Checked wherever
        ``preflight`` is, and also for a step whose preflight a dry run skips."""
        return []

    def config_warnings(self) -> list[str]:
        """Doubts about this step's own fields that don't stop it running, found without reading a store; empty when
        fine. Task lint reports them as warnings, as it reports ``config_problems`` as errors."""
        return []

    def skip_refusal(self, instance_id: Optional[str]) -> Optional[str]:
        """Why a run of ``instance_id`` (None for a new one) must not start past this step (``Task.run``'s
        ``start_step``), as a review whose decision no record outside the run holds; None when it may, as by
        default. Read from stores, never from a context a caller supplies."""
        return None

    def default_retry_config(self, ancestors: list["TaskStep"]) -> Optional["RetryConfig"]:
        """The retry a step of this type takes when its task gives it none (``ancestors``: the steps it depends on,
        directly or not, in task order); None for no retry. A task's own ``retry_config`` always wins."""
        return None

    def task_problems(self, steps: list["TaskStep"]) -> list[str]:
        """Problems this step has with the task's other steps (``steps``: all of them, this one included, in order),
        found without reading a store; empty when fine. A task with any is refused when it loads."""
        return []

    def step_param_overrides(self, context: TaskStepContext) -> dict[str, Any]:
        """Per-run overrides for this step's params, from a run's ``step_overrides``.

        Generic seam: a step opts in by reading the params it supports; an
        override wins over the stored value. Empty dict when none set.
        """
        return (context.metadata.get("user_overrides") or {}).get("step_params", {}).get(self.id) or {}

    def run_fields(self, context: TaskStepContext) -> dict[str, Any]:
        """This step's fields as a run with ``context`` reads its ``entity_refs``: its stored fields with the run's
        ``step_params`` over them. A step whose overrides follow other rules, as an agent id overridden without a
        version reads its latest, applies them here with the method its run uses, so a plan resolves the refs its runs
        read."""
        return {**self.to_dict(), **self.step_param_overrides(context)}

    async def resolve_templates(self, context: TaskStepContext) -> dict[str, Any]:
        """This run's fields (``run_fields``) with every template in a declared field resolved, for the step to use
        before its first side effect: a copy, never kept on the step, in the context or in ``to_dict``.
        Records what each reference read, never its value, under ``metadata["templates"][<step id>]``. Raises one
        ``TemplateError`` naming every reference that can't resolve."""
        resolved = copy.deepcopy(self.run_fields(context))
        if read := resolve_fields(self, resolved, os.environ):
            context.metadata.setdefault("templates", {})[self.id] = read
        return resolved

    def to_dict(self) -> dict[str, Any]:
        base: dict[str, Any] = {"id": self.id, "type": self.type, "version": self.version, "fail_task_on_error": self.fail_task_on_error}
        if self.depends_on is not None:
            base["depends_on"] = [dataclasses.asdict(d) for d in self.depends_on]
        if self.retry_config is not None and not self.retry_config.implied:
            base["retry_config"] = self.retry_config.to_dict()
        if self.step_role != type(self).step_role:
            base["step_role"] = self.step_role.value
        return base

    @classmethod
    def _base_from_dict(cls, data: dict) -> dict:
        return {
            "id": data["id"], "version": data.get("version"),
            "depends_on": dependencies(data.get("depends_on")),
            "fail_task_on_error": data.get("fail_task_on_error", True),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "TaskStep":
        raise NotImplementedError(f"{cls.__name__} must implement from_dict")

    @classmethod
    def get(cls, id: str, version: Optional[int] = None) -> "TaskStep":
        from .store import get_task_step_store

        return get_task_step_store().get(id, version)

    @classmethod
    def put(cls, **kwargs: Any) -> Self:
        from .store import get_task_step_store

        kwargs.setdefault("version", None)
        # Most step __init__s don't accept the base-only fields; construct without
        # them, then hydrate so they round-trip through the step store on any type.
        base_fields = {k: kwargs.pop(k) for k in ("retry_config", "step_role") if k in kwargs}
        instance = cls(**kwargs)
        attach_base_fields(instance, base_fields)
        return get_task_step_store().put_document(instance)

    @classmethod
    def query(cls) -> "TaskStepQuery":
        from .store import TaskStepQuery, get_task_step_store

        return TaskStepQuery(get_task_step_store())
