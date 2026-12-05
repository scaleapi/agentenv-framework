"""Change an armed env gateway clock's rate in place (clock/v1 set_rate), keeping its time and its time triggers' marks.

A rate of 0 stops the clock, and with it every time trigger and virtual wait. Arm the clock at rate 0 during setup and
set the task's rate right before prompt_agent, so the agent starts at the armed time; set 0 after the agent's last
prompt_agent, so verifiers read a world that no longer moves on its clock. ``env_step_id`` names the deploy_env step
whose deployment's clock to change when the env is deployed more than once.

With clock_mode "fixed" (``clock_mode.py``) as the step that starts the clock before prompt_agent, the rate is 0, its
default in that mode (any other is an error), and the gateway's fixed mode is turned on, so each tool call the agent
makes inside its work window (prompt_agent's, always_on's) moves task time on by a charge: 60 s by default, or the
step's ``fixed_time_increment_on_tool_call_seconds`` (above 0, at most a day; only with clock_mode). Without it, the
rate set leaves fixed mode, ending any window open, so a rate of 0 after the agent's last prompt_agent stops the clock
for verifiers in either mode.
"""

from __future__ import annotations

import logging
from typing import ClassVar, Optional

import httpx

from agent_env.entity.refs import EntityRef
from agent_env.env.gateway.constants import EXT_CLOCK_URI
from agent_env.task_step.context import StepContextError, TaskStepContext
from agent_env.task_step.task_step import TaskStep, TaskStepDependency
from agent_env.task_step.task_steps.clock_mode import (
    clock_mode_rate,
    fixed_increment,
    require_fixed,
    seconds_per_call,
    start_fixed,
)
from agent_env.task_step.task_steps.deploy_agent import _deploy_step_of, bound_deployment

logger = logging.getLogger(__name__)

_MAX_ERROR_CHARS = 300


def _gateway_error(response: httpx.Response) -> str:
    """The error a refused clock write names: the gateway's ``error`` field, else its body, cut to _MAX_ERROR_CHARS."""
    try:
        error = response.json().get("error")
    except (ValueError, AttributeError):
        error = None
    return str(error if error is not None else response.text)[:_MAX_ERROR_CHARS]


class SetEnvClockRateTaskStep(TaskStep):
    type: ClassVar[str] = "set_env_clock_rate"
    entity_refs = (EntityRef.env("env_id"),)

    def __init__(
        self,
        id: str,
        version: Optional[int],
        env_id: str,
        virtual_seconds_per_real_second: Optional[float] = None,
        env_step_id: Optional[str] = None,
        depends_on: Optional[list[TaskStepDependency]] = None,
        fail_task_on_error: bool = True,
        timeout_seconds: int = 30,
        clock_mode: Optional[str] = None,
        fixed_time_increment_on_tool_call_seconds: Optional[float] = None,
    ):
        super().__init__(id, version, depends_on=depends_on, fail_task_on_error=fail_task_on_error)
        rate = clock_mode_rate(self.type, clock_mode, virtual_seconds_per_real_second, None)
        if isinstance(rate, bool) or not isinstance(rate, (int, float)) or rate < 0:
            raise ValueError(f"virtual_seconds_per_real_second must be a non-negative number, got {rate!r}")
        self.env_id = env_id
        self.virtual_seconds_per_real_second = rate
        self.clock_mode = clock_mode
        self.fixed_time_increment_on_tool_call_seconds = fixed_increment(
            self.type, clock_mode, fixed_time_increment_on_tool_call_seconds)
        self.env_step_id = env_step_id
        self.timeout_seconds = timeout_seconds

    def to_dict(self) -> dict:
        base = super().to_dict()
        base["env_id"] = self.env_id
        base["virtual_seconds_per_real_second"] = self.virtual_seconds_per_real_second
        base["env_step_id"] = self.env_step_id
        base["timeout_seconds"] = self.timeout_seconds
        if self.clock_mode is not None:
            base["clock_mode"] = self.clock_mode
        if self.fixed_time_increment_on_tool_call_seconds is not None:
            base["fixed_time_increment_on_tool_call_seconds"] = self.fixed_time_increment_on_tool_call_seconds
        return base

    @classmethod
    def from_dict(cls, data: dict) -> SetEnvClockRateTaskStep:
        return cls(
            **cls._base_from_dict(data),
            env_id=data["env_id"],
            virtual_seconds_per_real_second=data.get("virtual_seconds_per_real_second"),
            env_step_id=data.get("env_step_id"),
            timeout_seconds=data.get("timeout_seconds", 30),
            clock_mode=data.get("clock_mode"),
            fixed_time_increment_on_tool_call_seconds=data.get("fixed_time_increment_on_tool_call_seconds"),
        )

    async def execute(self, context: TaskStepContext) -> TaskStepContext:
        deployed = bound_deployment(context, self.env_id, env_step_id=self.env_step_id, step_id=self.id)
        if deployed is None:
            raise StepContextError(f"Env '{self.env_id}' not found in context.deployed_envs")
        if self.clock_mode is not None:
            require_fixed(deployed, self.env_id)
        try:
            state = await deployed.invoke(EXT_CLOCK_URI, "set_rate",
                                          {"virtual_seconds_per_real_second": self.virtual_seconds_per_real_second},
                                          timeout=self.timeout_seconds)
        except httpx.HTTPStatusError as e:
            raise RuntimeError(f"clock rate change failed (HTTP {e.response.status_code}): {_gateway_error(e.response)}") from e
        configuration = {
            "step_id": self.id, "env_id": self.env_id,
            "virtual_seconds_per_real_second": self.virtual_seconds_per_real_second,
            "virtual_time": state.get("virtual_time"),
        }
        if self.clock_mode is not None or self.env_step_id:  # the deployment it names, for fixed_mode_envs
            configuration["deploy_step_id"] = _deploy_step_of(deployed)
        if self.clock_mode is not None:
            increment = seconds_per_call(self.fixed_time_increment_on_tool_call_seconds)
            configuration.update(clock_mode=self.clock_mode, fixed_time_increment_on_tool_call_seconds=increment,
                                 fixed=await start_fixed(deployed, self.env_id, self.timeout_seconds, increment))
        context.metadata.setdefault("clock_configurations", []).append(configuration)
        mode = f" in {self.clock_mode} mode" if self.clock_mode else ""
        logger.info(f"set_env_clock_rate env={self.env_id}: rate={self.virtual_seconds_per_real_second}{mode} "
                    f"at {state.get('virtual_time')}")
        return context
