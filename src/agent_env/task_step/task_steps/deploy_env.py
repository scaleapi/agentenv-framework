"""Deploy environment task step."""

from __future__ import annotations

import copy
import inspect
import logging
from collections.abc import Mapping
from typing import TYPE_CHECKING, Any, ClassVar, Optional

from agent_env.config import get_config
from agent_env.env.gateway import GatewayMode
from agent_env.env.store import update_env_instance_metadata
from agent_env.task_step.context import StepContextError, TaskStepContext
from agent_env.entity.refs import EntityRef
from agent_env.entity.scopes import FieldScope
from agent_env.task_step.task_step import StepRole, TaskStep, TaskStepDependency
from agent_env.attribution import deploy_attribution

if TYPE_CHECKING:
    from agent_env.env.env import Env
    from agent_env.providers.env_providers.shared_box_slot import SharedBoxSlot

logger = logging.getLogger(__name__)


class DeployEnvTaskStep(TaskStep):
    type: ClassVar[str] = "deploy_env"
    step_role = StepRole.ENVIRONMENT
    entity_refs = (
        EntityRef.env("env_id", version_field="env_version"),
        EntityRef.artifact("artifact_id", version_field="artifact_version"),
    )
    field_scopes = {**TaskStep.field_scopes, "sandbox_type": FieldScope.USER, "env_state_type": FieldScope.USER,
                    "env_state_instance_id": FieldScope.USER, "child_envs{}.sandbox_type": FieldScope.USER}

    def __init__(
        self,
        id: str,
        version: Optional[int],
        env_id: str,
        env_version: Optional[int] = None,
        ttl_seconds: int = TaskStep.DEFAULT_TTL_SECONDS,
        disk_size_gb: float = 10,
        gateway_mode: str = GatewayMode.PERFORMANCE.value,
        cpu: Optional[float] = None,
        memory_mb: Optional[int] = None,
        sandbox_type: Optional[str] = None,
        env_state_type: Optional[str] = None,
        env_state_instance_id: Optional[str] = None,
        depends_on: Optional[list[TaskStepDependency]] = None,
        fail_task_on_error: bool = True,
        metadata: Optional[dict] = None,
        artifact_id: Optional[str] = None,
        artifact_version: Optional[int] = None,
        env_params: Optional[dict] = None,
        child_envs: Optional[dict[str, dict]] = None,
        require_role_tokens: bool = False,
    ):
        super().__init__(id, version, depends_on=depends_on, fail_task_on_error=fail_task_on_error)
        self.env_id = env_id
        self.env_version = env_version
        self.artifact_id = artifact_id
        self.artifact_version = artifact_version
        self.ttl_seconds = ttl_seconds
        self.disk_size_gb = disk_size_gb
        self.gateway_mode = gateway_mode
        self.cpu = cpu
        self.memory_mb = memory_mb
        self.sandbox_type = sandbox_type
        self.env_state_type = env_state_type
        # Existing env state instance to attach to; the provider interprets it.
        self.env_state_instance_id = env_state_instance_id
        self.metadata = metadata or {}
        # The env type's own deploy options, which this step passes to its deploy() without reading them.
        self.env_params = env_params
        # Each child env's deploy options by its name, as a step deploying that env alone would give them.
        self.child_envs = child_envs
        # Whether the env's gateway serves a role other than the default one only to a request that presents the role's
        # token, which deploy_agent gives each agent with its role, or the env's control token.
        self.require_role_tokens = require_role_tokens

    def run_state(self, user_overrides: Mapping[str, Any]) -> tuple[str | None, str | None]:
        """The env state type and attached state instance a run with ``user_overrides`` deploys on: each the run's,
        over this step's own."""
        return (user_overrides.get("env_state_type") or self.env_state_type,
                user_overrides.get("env_state_instance_id") or self.env_state_instance_id)

    def run_fields(self, context: TaskStepContext) -> dict[str, Any]:
        return {**super().run_fields(context), "env_version": self.run_env_version(context)}

    def run_env_version(self, context: TaskStepContext) -> Optional[int]:
        """The env version a run with ``context`` deploys: this step's ``step_params`` ``env_version`` over its own,
        None for the latest."""
        overrides = self.step_param_overrides(context)
        if "env_version" not in overrides:
            return self.env_version
        version = overrides["env_version"]
        if version is not None and (isinstance(version, bool) or not isinstance(version, int) or version < 1):
            raise ValueError(f"deploy_env '{self.id}': step_overrides 'env_version' must be a positive integer or null, "
                             f"got {version!r}")
        return version

    def to_dict(self) -> dict:
        base = super().to_dict()
        base["env_id"] = self.env_id
        base["env_version"] = self.env_version
        base["artifact_id"] = self.artifact_id
        base["artifact_version"] = self.artifact_version
        base["ttl_seconds"] = self.ttl_seconds
        base["disk_size_gb"] = self.disk_size_gb
        base["gateway_mode"] = self.gateway_mode
        base["cpu"] = self.cpu
        base["memory_mb"] = self.memory_mb
        base["sandbox_type"] = self.sandbox_type
        base["env_state_type"] = self.env_state_type
        base["env_state_instance_id"] = self.env_state_instance_id
        base["metadata"] = self.metadata
        base["env_params"] = self.env_params
        if self.child_envs:
            base["child_envs"] = copy.deepcopy(self.child_envs)  # a bundle export prunes the dict in place
        if self.require_role_tokens:
            base["require_role_tokens"] = True
        return base

    @classmethod
    def from_dict(cls, data: dict) -> DeployEnvTaskStep:
        return cls(
            **cls._base_from_dict(data),
            env_id=data["env_id"],
            env_version=data.get("env_version"),
            artifact_id=data.get("artifact_id"),
            artifact_version=data.get("artifact_version"),
            ttl_seconds=data.get("ttl_seconds", TaskStep.DEFAULT_TTL_SECONDS),
            disk_size_gb=data.get("disk_size_gb", 10),
            gateway_mode=data.get("gateway_mode", GatewayMode.PERFORMANCE.value),
            cpu=data.get("cpu"),
            memory_mb=data.get("memory_mb"),
            sandbox_type=data.get("sandbox_type"),
            env_state_type=data.get("env_state_type"),
            env_state_instance_id=data.get("env_state_instance_id"),
            metadata=dict(data.get("metadata") or {}),
            env_params=data.get("env_params"),
            child_envs=data.get("child_envs"),
            require_role_tokens=bool(data.get("require_role_tokens")),
        )

    def deploys_env(self) -> Optional[tuple[str, Optional[int]]]:
        return (self.env_id, self.env_version) if isinstance(self.env_id, str) and self.env_id else None

    def preflight(self) -> list[str]:
        """An invalid gateway_mode, an env this step can't load, or an option it would refuse at deploy, reported at save instead."""
        from agent_env.env.env import Env
        from agent_env.store.base import NotFoundError

        try:
            GatewayMode(self.gateway_mode)
        except ValueError as e:
            return [f"deploy_env '{self.id}': {e}"]  # the words execute() would raise
        try:
            env = Env.get(self.env_id, self.env_version)
            # The words execute() raises, whatever the env's provider would take.
            if self.env_params and not _takes(env.deploy, "env_params"):
                return [f"deploy_env '{self.id}': {env.type} envs take no env_params"]
            if self.child_envs and not _takes(env.deploy, "child_envs"):
                return [f"deploy_env '{self.id}': {env.type} envs have no child envs"]
            if self.require_role_tokens and not _takes(env.deploy, "require_role_tokens"):
                return [f"deploy_env '{self.id}': {env.type} envs take no require_role_tokens"]
            # As stored: run-time overrides aren't known at save. Every run passes an attribution, so the check does too, whatever it
            # will hold.
            refusal = env.deploy_refusal(ttl_seconds=self.ttl_seconds, disk_size_gb=self.disk_size_gb, gateway_mode=self.gateway_mode, cpu=self.cpu,
                                         memory_mb=self.memory_mb, env_state_type=self.env_state_type,
                                         env_state_instance_id=self.env_state_instance_id, attribution={},
                                         sandbox_type=self.sandbox_type, **self._env_options())
        except (NotFoundError, ValueError) as e:  # missing, or a type or env_provider_type this process can't load
            return [f"deploy_env '{self.id}': env '{self.env_id}' can't be loaded: {e}"]
        return [f"deploy_env '{self.id}': {refusal}"] if refusal else []

    def _env_options(self) -> dict:
        return {name: value for name, value in (("env_params", self.env_params), ("child_envs", self.child_envs),
                                                ("require_role_tokens", self.require_role_tokens)) if value}

    def takes_slot(self, context: TaskStepContext) -> bool:
        """Whether a run with ``context`` can deploy this step into a slot of a shared box (``execute``'s ``slot``). It
        reads the env and builds and books nothing."""
        from agent_env.env.env import Env
        from agent_env.store.base import NotFoundError

        if any(d.env_id == self.env_id for d in context.deployed_envs):
            return False
        try:
            env = Env.get(self.env_id, self.run_env_version(context))
        except (NotFoundError, ValueError):
            return False
        return self._slot_refusal(env, context) is None

    def run_sandbox_type(self, user_overrides: Mapping[str, Any]) -> Optional[str]:
        """The sandbox type a run with ``user_overrides`` deploys on: its ``env_sandbox`` over this step's own."""
        return user_overrides.get("env_sandbox") or self.sandbox_type

    def _slot_refusal(self, env: Env, context: TaskStepContext) -> Optional[str]:
        from agent_env.env.envs.multi_env import MultiEnv

        if not isinstance(env, MultiEnv):
            return f"{env.type} envs can't deploy into a slot of a shared box"
        user_overrides = context.metadata.get("user_overrides", {})
        if self.run_state(user_overrides)[1] is not None:
            return "it attaches to an existing env state instance, and a slot's stack starts a store of its own"
        return env.slot_refusal(sandbox_type=self.run_sandbox_type(user_overrides), disk_size_gb=self.disk_size_gb)

    async def execute(self, context: TaskStepContext, *, slot: SharedBoxSlot | None = None) -> TaskStepContext:
        """Deploy the env, into ``slot`` of a shared box when given one, which ``takes_slot`` says a run can. What a
        caller does when a deploy into a slot fails depends on its error's type (``shared_box_slot``)."""
        from agent_env.env.env import Env
        from agent_env.providers.env_providers.shared_box_slot import SlotRefused

        existing = next((d for d in context.deployed_envs if d.env_id == self.env_id), None)
        if existing is not None:
            raise StepContextError(f"Env '{self.env_id}' is already deployed")

        env = Env.get(self.env_id, self.run_env_version(context))
        if slot is not None and (refusal := self._slot_refusal(env, context)):
            raise SlotRefused(f"deploy_env '{self.id}': {refusal}")
        user_overrides = context.metadata.get("user_overrides", {})
        resolved_sandbox_type = self.run_sandbox_type(user_overrides)
        resolved_env_state_type, resolved_env_state_instance_id = self.run_state(user_overrides)
        _ttl_override = user_overrides.get("ttl_seconds")
        resolved_ttl = _ttl_override if _ttl_override is not None else self.ttl_seconds
        attribution = deploy_attribution(self, context)
        logger.info(
            f"Deploying env '{self.env_id}' (ttl={resolved_ttl}s, "
            f"disk_size_gb={self.disk_size_gb}, gateway_mode={self.gateway_mode}, "
            f"cpu={self.cpu}, memory_mb={self.memory_mb}, "
            f"sandbox_type={resolved_sandbox_type}, env_state_type={resolved_env_state_type}, "
            f"env_state_instance_id={resolved_env_state_instance_id}, "
            f"attribution={attribution})"
        )
        deploy_kwargs = {
            "ttl_seconds": resolved_ttl,
            "disk_size_gb": self.disk_size_gb,
            "gateway_mode": GatewayMode(self.gateway_mode),
            "cpu": self.cpu,
            "memory_mb": self.memory_mb,
            "attribution": attribution,
        }
        if resolved_sandbox_type is not None:
            deploy_kwargs["sandbox_type"] = resolved_sandbox_type
        if resolved_env_state_type is not None:
            deploy_kwargs["env_state_type"] = resolved_env_state_type
        if resolved_env_state_instance_id is not None:
            deploy_kwargs["env_state_instance_id"] = resolved_env_state_instance_id
        # Forward the per-run LiteLLM key so envs that spin up their own LLM-calling
        # sidecars attribute spend to the same key as the agent. Guard on the
        # signature — most envs' deploy() takes a fixed param list and would
        # TypeError on an unexpected kwarg.
        model_api_key = user_overrides.get("litellm_api_key")
        if model_api_key and _takes(env.deploy, "litellm_api_key"):
            deploy_kwargs["litellm_api_key"] = get_config().resolve_reference(model_api_key)
            get_config().refuse_kept_model_key([deploy_kwargs["litellm_api_key"]], f"deploy_env '{self.id}'")
        if self.artifact_id is not None and _takes(env.deploy, "artifact_id"):
            deploy_kwargs["artifact_id"] = self.artifact_id
        if self.artifact_version is not None and _takes(env.deploy, "artifact_version"):
            deploy_kwargs["artifact_version"] = self.artifact_version
        if self.env_params:
            if not _takes(env.deploy, "env_params"):
                raise ValueError(f"deploy_env '{self.id}': {env.type} envs take no env_params")
            deploy_kwargs["env_params"] = await env.run_env_params(self.env_params, context.deployed_envs)
        if self.child_envs:
            if not _takes(env.deploy, "child_envs"):
                raise ValueError(f"deploy_env '{self.id}': {env.type} envs have no child envs")
            deploy_kwargs["child_envs"] = self.child_envs
        if slot is not None:
            deploy_kwargs["slot"] = slot
        if self.require_role_tokens:
            if not _takes(env.deploy, "require_role_tokens"):
                raise ValueError(f"deploy_env '{self.id}': {env.type} envs take no require_role_tokens")
            deploy_kwargs["require_role_tokens"] = True
        deployed_env = await env.deploy(**deploy_kwargs)
        # create_instance runs inside env.deploy(), so an annotation set after it
        # returns has to be persisted explicitly to reach the instance record.
        annotations = {"deploy_step_id": self.id}
        # A live website's real site may change between runs, so a run that reaches one can't be repeated exactly.
        if live := env.live_websites():
            annotations["live"] = True
            context.metadata.setdefault("live_websites", {})[self.env_id] = live
            context.metadata["reproducible"] = False
        deployed_env.metadata = {**(deployed_env.metadata or {}), **annotations}
        if deployed_env.instance_id:
            update_env_instance_metadata(deployed_env.instance_id, annotations)
        context.deployed_envs.append(deployed_env)

        # Some envs (e.g. harbor coding tasks) build + run the agent as part of
        # deploy() and have no separate DeployAgent step. They advertise the
        # running agent via DeployedEnv.metadata["deployed_agent"]; register it
        # so PromptAgent can resolve it by name from context.deployed_agents.
        agent_info = (deployed_env.metadata or {}).get("deployed_agent")
        if agent_info:
            from agent_env.task_step.context import DeployedAgent

            if any(a.agent_name == agent_info["agent_name"] for a in context.deployed_agents):
                raise RuntimeError(
                    f"Agent '{agent_info['agent_name']}' already in context.deployed_agents"
                )
            context.deployed_agents.append(DeployedAgent(
                agent_name=agent_info["agent_name"],
                api_url=agent_info["api_url"],
                sandbox_id=agent_info.get("sandbox_id"),
                sandbox_type=agent_info.get("sandbox_type"),
                a2a_url=agent_info.get("a2a_url"),
                a2a_card=agent_info.get("a2a_card"),
                instance_id=agent_info.get("instance_id") or deployed_env.instance_id,
                control_token=agent_info.get("control_token"),
            ))
        return context


def _takes(deploy, name: str) -> bool:
    """Whether ``deploy`` takes the keyword ``name``: it names it, or takes ``**kwargs``."""
    params = inspect.signature(deploy).parameters
    return name in params or any(p.kind is inspect.Parameter.VAR_KEYWORD for p in params.values())
