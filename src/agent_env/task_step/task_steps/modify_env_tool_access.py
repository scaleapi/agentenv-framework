"""Task step that toggles role-based tool access on a deployed env's gateway."""

from __future__ import annotations

import logging
from typing import ClassVar, Optional

from agentenv_protocol import client as protocol_v1

from agent_env.env.gateway import TOOL_DISABLE_ACTION, TOOL_ENABLE_ACTION
from agent_env.env.gateway.constants import EXT_DISABLE_TOOL_URI, EXT_ENABLE_TOOL_URI
from agent_env.task_step.context import StepContextError, TaskStepContext
from agent_env.entity.refs import EntityRef
from agent_env.task_step.task_step import TaskStep, TaskStepDependency
from agent_env.task_step.task_steps.deploy_agent import bound_deployment

logger = logging.getLogger(__name__)


class ModifyEnvToolAccessStep(TaskStep):
    type: ClassVar[str] = "modify_env_tool_access"
    entity_refs = (EntityRef.env("env_id"),)

    def __init__(
        self,
        id: str,
        version: Optional[int],
        env_id: str,
        action: str,
        role: str,
        tools: list[str],
        env_step_id: Optional[str] = None,
        depends_on: Optional[list[TaskStepDependency]] = None,
        fail_task_on_error: bool = True,
    ):
        super().__init__(id, version, depends_on=depends_on, fail_task_on_error=fail_task_on_error)
        if action not in (TOOL_DISABLE_ACTION, TOOL_ENABLE_ACTION):
            raise ValueError(f"action must be {TOOL_DISABLE_ACTION!r} or {TOOL_ENABLE_ACTION!r}, got {action!r}")
        if not isinstance(role, str) or not role:
            raise ValueError("role must be a non-empty string")
        if not isinstance(tools, list) or not all(isinstance(t, str) for t in tools):
            raise ValueError("tools must be a list of strings")
        self.env_id = env_id
        self.env_step_id = env_step_id
        self.action = action
        self.role = role
        self.tools = tools

    def to_dict(self) -> dict:
        base = super().to_dict()
        base["env_id"] = self.env_id
        base["env_step_id"] = self.env_step_id
        base["action"] = self.action
        base["role"] = self.role
        base["tools"] = self.tools
        return base

    @classmethod
    def from_dict(cls, data: dict) -> ModifyEnvToolAccessStep:
        return cls(
            **cls._base_from_dict(data),
            env_id=data["env_id"],
            env_step_id=data.get("env_step_id"),
            action=data["action"],
            role=data["role"],
            tools=data["tools"],
        )

    async def execute(self, context: TaskStepContext) -> TaskStepContext:
        deployed = bound_deployment(context, self.env_id, env_step_id=self.env_step_id, step_id=self.id)
        if deployed is None:
            raise StepContextError(f"Env '{self.env_id}' not found in context.deployed_envs")
        with protocol_v1.retry_extension_connections():
            body = await deployed.invoke(_TOOL_ACCESS_URIS[self.action], self.action, {"role": self.role, "tools": self.tools})
        logger.info(f"{self.action} role={self.role!r} tools={self.tools} on env={self.env_id}: {body}")
        record_tool_access_change(context, self.id, self.env_id, self.action, self.role, self.tools, body)
        return context


def record_tool_access_change(context: TaskStepContext, step_id: str, env_id: str, action: str, role: str,
                              tools: list[str], body: dict) -> None:
    context.metadata.setdefault("tool_access_changes", []).append({
        "step_id": step_id,
        "env_id": env_id,
        "action": action,
        "role": role,
        "tools_requested": tools,
        "role_state_after": {"disabled": body.get("disabled", []), "allowed": body.get("allowed", [])},
    })


# The gateway extension each action is advertised under on the env card.
_TOOL_ACCESS_URIS = {TOOL_DISABLE_ACTION: EXT_DISABLE_TOOL_URI, TOOL_ENABLE_ACTION: EXT_ENABLE_TOOL_URI}
