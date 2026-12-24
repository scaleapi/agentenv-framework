"""Prompt a deployed agent task step."""
from __future__ import annotations

import asyncio
import copy
import functools
import json
import logging
import time
import uuid
from contextlib import nullcontext
from datetime import datetime, timezone
from collections.abc import Mapping
from typing import Any, ClassVar, NamedTuple, Optional
import httpx
from a2a.types import TaskState
from agentenv_protocol.a2a_agent import card_request_accepts
from agentenv_protocol.atif import FORMAT as ATIF_FORMAT

from agent_env.a2a_agent import A2AAgent, conversation_store
from agent_env.a2a_agent import protocol
from agent_env.a2a_agent.object_transfer import (
    TrajectoryFormats,
    TrajectoryUpload,
    fetch_trajectory,
    send_and_wait,
    trajectory_mode,
)
from agent_env.a2a_agent.staging import draining, staged_changelogs, transfer_store
from agent_env.a2a_agent.trajectory_follower import live_reads_take_cursors, live_trajectory_endpoint
from agent_env.config.model import MODEL_PARAMS_RESERVED, ModelRole, resolve_model, run_model
from agent_env.env.gateway.constants import (
    DEFAULT_ROLE,
    DEFERRED_CALL_PENDING,
    EXT_CLOCK_URI,
    EXT_NOTIFICATIONS_URI,
    EXT_TRIGGERS_URI,
    TRIGGER_IN_FLIGHT_STATUSES,
    due_deferred_calls,
)
from agent_env.store import DuplicateKeyError, get_config
from agent_env.store.object_store import ObjectStore
from agent_env.task_step.context import (
    DeployedAgent,
    PromptResponse,
    StepContextError,
    TaskStepContext,
    TurnTrajectory,
)
from agent_env.task_step.usage import StepUsage
from agent_env.task_step import unended_agent_tasks
from agent_env.entity.refs import EntityRef
from agent_env.entity.scopes import FieldScope
from agent_env.task_step.task_step import RetryConfig, StepRole, TaskStep, TaskStepDependency
from agent_env.task_step.task_steps import conversation_checkpoint as checkpoints
from agent_env.task_step.task_steps.notification_delivery import delivered_parts, labels_zone, next_message, take_due
from agent_env.task_step.task_steps.register_env_triggers import record_executor_usage
from agent_env.task_step.task_steps.post_turn_hooks import PostTurnHooks, run_post_turn_hooks, validate_hook_specs
from agent_env.task_step.task_steps.server_fault_logs import capture_server_fault_logs
from agent_env.task_step.task_steps.user_sim_gate import UserSimGate, judge_call_config, run_gate
from agent_env.task_step.task_steps.agent import user_sim_versions
from agent_env.task_step.task_steps.agent.user_sim_common import USER_SIM_RESUME_PROMPT, iso, person_of, task_zone, utc
from agent_env.task_step.task_steps.agent.user_sim_common import attached, for_agent, opening_text, recorded_opening
from agent_env.task_step.task_steps.sandbox_utils.sandbox_utils import (
    agent_error_text,
    ended_turn_error,
    fetch_container_logs,
)
from agent_env.task_step.snapshot_utils.agent_state_capture import (
    store_trajectory,
    trajectory_object_url,
    trajectory_prefix_key,
)
from agent_env.task_step.snapshot_utils.atif_copies import AtifCopies
from agent_env.task_step.snapshot_utils.live_trajectory import LiveAtif, LiveTurns
from agent_env.task_step.snapshot_utils.snapshot_series import SnapshotConfig, SnapshotSeries

logger = logging.getLogger(__name__)


def _parse_structured_output(text: str) -> Optional[dict]:
    """Best-effort parse of the response text as a StructuredOutput JSON object (last embedded
    object, or None for free text). Fallback for harnesses that don't surface the typed
    ``structured_output`` on the A2A DataPart."""
    if not text:
        return None
    s = text.strip()
    if s.startswith("```"):  # tolerate a ```json … ``` fence
        s = s[3:]
        if s[:4].lower() == "json":
            s = s[4:]
        if s.endswith("```"):
            s = s[:-3]
        s = s.strip()
    # Fast path: the whole response is the JSON object.
    if s.startswith("{"):
        try:
            parsed = json.loads(s)
            if isinstance(parsed, dict):
                return parsed
        except ValueError:
            pass
    # Embedded in prose: scan top-level {...} objects and return the LAST — so an earlier
    # JSON-looking snippet can't win over the real output (which agents emit last).
    decoder = json.JSONDecoder()
    last: Optional[dict] = None
    i = s.find("{")
    while i != -1:
        try:
            obj, end = decoder.raw_decode(s, i)
        except ValueError:
            i = s.find("{", i + 1)
            continue
        if isinstance(obj, dict):
            last = obj
        i = s.find("{", end)
    return last


class _ConversationClosed(Exception):
    """The store refused the turn because someone closed the conversation, so the message is not sent."""


def _duplicates_prompt_text(parts: list[dict], prompt_text: Optional[str]) -> bool:
    """True when ``parts`` is exactly the single text part already persisted as
    ``PromptResponse.prompt_text`` — i.e. the first conversation turn of a
    prompt-mode step. That text can be huge (a prompt can inline base64 images), so
    storing it a second time in ``source_agent_per_turn_prompt_parts`` roughly
    doubles the task-run context doc. Readers treat a ``None`` per-turn entry as "same as
    ``prompt_text``"."""
    if prompt_text is None:
        return False
    return parts == [{"kind": "text", "text": prompt_text}]


def apply_seed(parts: list[dict], seed: dict) -> list[dict]:
    """Return a deep-copied parts list with seed substitutions applied.
    `<key>` placeholders are replaced inside text parts' `text` and inside
    file parts' `uri`/`name` (so tasks-as-templates with an object URL
    ending `seeds/<seed_id>/x.png` resolve per-run)."""
    if not seed:
        return parts
    out = copy.deepcopy(parts)
    for p in out:
        kind = p.get("kind")
        if kind == "text":
            for k, v in seed.items():
                p["text"] = p["text"].replace(f"<{k}>", str(v))
        elif kind == "file":
            f = p.get("file") or {}
            for field in ("uri", "name"):
                if field in f and isinstance(f[field], str):
                    for k, v in seed.items():
                        f[field] = f[field].replace(f"<{k}>", str(v))
    return out


def _file_uris(parts: list[dict]) -> list[str]:
    files = (part.get("file") for part in parts if part.get("kind") == "file")
    return [file["uri"] for file in files if isinstance(file, dict) and isinstance(file.get("uri"), str)]


# The decide body that asks a user agent to record nothing when no agent trigger fires.
_QUIET_DECIDE = ("turn", "solver_message", "context_id", "env_triggers", "record_unfired")

_DEFAULT_USER_SIM_OUTPUT_FORMAT: dict[str, Any] = {
    "type": "json_schema",
    "schema": {
        "type": "object",
        "properties": {
            "message": {"type": "string", "description": "Your next reply"},
            "done": {"type": "boolean", "description": "Set true when you're satisfied and the conversation should end."},
        },
        "required": ["message", "done"],
    },
}


class PromptAgentTaskStep(TaskStep):
    type: ClassVar[str] = "prompt_agent"
    step_role = StepRole.AGENT
    DEFAULT_USER_AGENT_NAME: ClassVar[str] = "human_agent"
    entity_refs = (
        EntityRef.env("snapshot_config.env_id"),
        EntityRef.artifact("post_turn_hooks[].file_artifact_id", version_field="file_artifact_version",
                           artifact_type="file"),
    )
    # user_a2a_url stays the task's: setting it is also what tells a human counterpart from a simulator.
    field_scopes = {**TaskStep.field_scopes, **dict.fromkeys(
        ("model", "model_params", "effort", "max_thinking_tokens", "max_output_tokens", "harness", "user_model",
         "trajectory_output_prefix"),
        FieldScope.USER)}
    DEFAULT_PROMPT_TIMEOUT_SECONDS: ClassVar[int] = 600
    DEFAULT_POLL_INTERVAL_SECONDS: ClassVar[int] = 2
    # Whether this step type applies user_sim_gate. None: it does when it keeps prompt_agent's conversation; a
    # subclass that runs its own loop sets True once that loop calls user_sim_gate.run_gate.
    USER_SIM_GATE_SUPPORTED: ClassVar[Optional[bool]] = None
    _CONVERSATION_METHODS: ClassVar[tuple[str, ...]] = ("_execute", "_execute_conversation", "_converse")

    @classmethod
    def applies_user_sim_gate(cls) -> bool:
        if cls.USER_SIM_GATE_SUPPORTED is not None:
            return cls.USER_SIM_GATE_SUPPORTED
        return all(getattr(cls, m) is getattr(PromptAgentTaskStep, m) for m in cls._CONVERSATION_METHODS)

    def __init__(
        self,
        id: str,
        version: Optional[int],
        prompt: Optional[str] = None,
        parts: Optional[list[dict]] = None,
        prompt_id: Optional[str] = None,
        agent_name: Optional[str] = None,
        timeout_seconds: Optional[int] = DEFAULT_PROMPT_TIMEOUT_SECONDS,
        trajectory_output_prefix: Optional[str] = None,
        model: Optional[str] = None,
        model_params: Optional[dict] = None,
        system_prompt: Optional[str] = None,
        max_turns: Optional[int] = None,
        output_format: Optional[dict[str, Any]] = None,
        max_thinking_tokens: Optional[int] = None,
        max_output_tokens: Optional[int] = None,
        context_window: Optional[int] = None,
        effort: Optional[str] = None,
        harness: Optional[str] = None,
        agentenv_tools: Optional[list[str]] = None,
        poll_interval_seconds: int = DEFAULT_POLL_INTERVAL_SECONDS,
        context_id: Optional[str] = None,
        max_conversation_turns: int = 1,
        user_agent_name: str = DEFAULT_USER_AGENT_NAME,
        user_a2a_url: Optional[str] = None,
        user_agent_timeout_seconds: int = 600,
        user_output_format: Optional[dict[str, Any]] = None,
        user_model: Optional[str] = None,
        depends_on: Optional[list[TaskStepDependency]] = None,
        fail_task_on_error: bool = True,
        retry_config: Optional[RetryConfig | dict] = None,
        *,
        snapshot_config: Optional[SnapshotConfig] = None,
        live_trajectory: bool = False,
        post_turn_hooks: Optional[list[dict]] = None,
        user_sim_gate: Optional[UserSimGate | dict] = None,
        checkpoint_turns: Optional[bool] = None,
    ):
        # `prompt` is the legacy text-only field; `parts` is the multimodal
        # form that's the authoritative A2A wire shape. Exactly one must be set:
        # callers pre-parts pass `prompt="..."`; multimodal callers pass
        # `parts=[{"kind":"text",...}, {"kind":"file","file":{...}}, ...]`.
        if prompt is None and parts is None:
            raise ValueError("PromptAgentTaskStep requires either `prompt` or `parts`")
        if prompt is not None and parts is not None:
            raise ValueError("PromptAgentTaskStep accepts `prompt` OR `parts`, not both")
        if parts is not None:
            self._validate_parts(parts)
        if max_conversation_turns < 1:
            raise ValueError("max_conversation_turns must be >= 1")
        if context_window is not None and (isinstance(context_window, bool) or not isinstance(context_window, int)
                                           or context_window <= 0):
            raise ValueError(f"context_window must be a positive number of tokens, not {context_window!r}")
        if post_turn_hooks is not None:
            validate_hook_specs(post_turn_hooks)
        if model_params:
            reserved = set(model_params) & MODEL_PARAMS_RESERVED
            if reserved:
                raise ValueError(f"model_params may not set reserved keys {sorted(reserved)} (agent-env/the harness set these)")
        super().__init__(id, version, depends_on=depends_on, fail_task_on_error=fail_task_on_error, retry_config=retry_config)
        self.prompt_id = prompt_id or uuid.uuid4().hex
        self.prompt = prompt
        self.parts = parts
        self.agent_name = agent_name or TaskStep.DEFAULT_AGENT_NAME
        self.timeout_seconds = timeout_seconds
        self.trajectory_output_prefix = trajectory_output_prefix
        self.model = model
        self.model_params = model_params
        self.system_prompt = system_prompt
        self.max_turns = max_turns
        self.output_format = output_format
        self.max_thinking_tokens = max_thinking_tokens
        self.max_output_tokens = max_output_tokens
        self.context_window = context_window
        self.effort = effort
        self.harness = harness
        self.agentenv_tools = agentenv_tools
        self.poll_interval_seconds = poll_interval_seconds
        self.context_id = context_id
        self.max_conversation_turns = max_conversation_turns
        self.user_agent_name = user_agent_name
        self.user_a2a_url = user_a2a_url
        self.user_agent_timeout_seconds = user_agent_timeout_seconds
        self.user_output_format = user_output_format
        self.user_model = user_model
        self.snapshot_config = snapshot_config
        self.live_trajectory = live_trajectory
        self.post_turn_hooks = post_turn_hooks
        # Write a checkpoint at every turn boundary, which `task run --resume-from` goes on from
        # (conversation_checkpoint.py); the run's user_overrides.checkpoint_turns wins over it.
        self.checkpoint_turns = checkpoint_turns
        # Checks each user-sim message before the agent gets it (user_sim_gate.py). A dict is accepted
        # too, as JSON task files and the kwargs form of put() carry it.
        self.user_sim_gate = (UserSimGate.from_dict(user_sim_gate) if isinstance(user_sim_gate, dict)
                              else user_sim_gate)
        if self.user_sim_gate is not None and not type(self).applies_user_sim_gate():
            raise ValueError(
                f"{type(self).__name__} '{id}': user_sim_gate is applied by prompt_agent's own conversation, which "
                f"this step type replaces; it would be ignored. Call user_sim_gate.run_gate from its loop and set "
                f"USER_SIM_GATE_SUPPORTED = True, or leave user_sim_gate out")

    @staticmethod
    def _validate_parts(parts: list[dict]) -> None:
        """Reject malformed parts at construction. Each entry must conform to
        the A2A `Part` discriminated union (text/file/data) per a2a-sdk 0.3.26."""
        from a2a.types import Part
        if not isinstance(parts, list):
            raise ValueError(f"`parts` must be a list, got {type(parts).__name__}")
        for i, p in enumerate(parts):
            if not isinstance(p, dict):
                raise ValueError(f"parts[{i}] must be a dict, got {type(p).__name__}")
            try:
                Part.model_validate(p)
            except Exception as e:
                raise ValueError(f"parts[{i}] is not a valid A2A Part: {e}") from e

    def _effective_parts(self) -> list[dict]:
        """Return the A2A wire-form parts list. If `parts` was set explicitly,
        return it; otherwise materialize a singleton text part from the legacy
        `prompt` field. Callers should treat the result as read-only and use
        `_apply_seed` to get a substituted copy before sending."""
        if self.parts is not None:
            return self.parts
        return [{"kind": "text", "text": self.prompt}]

    def _apply_seed(self, parts: list[dict], seed: dict) -> list[dict]:
        return apply_seed(parts, seed)

    def to_dict(self) -> dict:
        base = super().to_dict()
        base["prompt_id"] = self.prompt_id
        base["prompt"] = self.prompt
        base["parts"] = self.parts
        base["agent_name"] = self.agent_name
        base["timeout_seconds"] = self.timeout_seconds
        base["trajectory_output_prefix"] = self.trajectory_output_prefix
        base["model"] = self.model
        base["model_params"] = self.model_params
        base["system_prompt"] = self.system_prompt
        base["max_turns"] = self.max_turns
        base["output_format"] = self.output_format
        base["max_thinking_tokens"] = self.max_thinking_tokens
        base["max_output_tokens"] = self.max_output_tokens
        base["context_window"] = self.context_window
        base["effort"] = self.effort
        base["harness"] = self.harness
        base["agentenv_tools"] = self.agentenv_tools
        base["poll_interval_seconds"] = self.poll_interval_seconds
        base["context_id"] = self.context_id
        base["max_conversation_turns"] = self.max_conversation_turns
        base["user_agent_name"] = self.user_agent_name
        base["user_a2a_url"] = self.user_a2a_url
        base["user_agent_timeout_seconds"] = self.user_agent_timeout_seconds
        base["user_output_format"] = self.user_output_format
        base["user_model"] = self.user_model
        if self.snapshot_config:
            base["snapshot_config"] = self.snapshot_config.to_dict()
        if self.live_trajectory:
            base["live_trajectory"] = True
        if self.post_turn_hooks is not None:
            base["post_turn_hooks"] = self.post_turn_hooks
        if self.user_sim_gate is not None:
            base["user_sim_gate"] = self.user_sim_gate.to_dict()
        if self.checkpoint_turns is not None:
            base["checkpoint_turns"] = self.checkpoint_turns
        return base

    @classmethod
    def from_dict(cls, data: dict) -> PromptAgentTaskStep:
        return cls(
            **cls._base_from_dict(data),
            retry_config=data.get("retry_config"),
            prompt=data.get("prompt"),
            parts=data.get("parts"),
            prompt_id=data.get("prompt_id"),
            agent_name=data.get("agent_name"),
            timeout_seconds=data.get("timeout_seconds", cls.DEFAULT_PROMPT_TIMEOUT_SECONDS),
            trajectory_output_prefix=data.get("trajectory_output_prefix"),
            model=data.get("model"),
            model_params=data.get("model_params"),
            system_prompt=data.get("system_prompt"),
            max_turns=data.get("max_turns"),
            output_format=data.get("output_format"),
            max_thinking_tokens=data.get("max_thinking_tokens"),
            max_output_tokens=data.get("max_output_tokens"),
            context_window=data.get("context_window"),
            effort=data.get("effort"),
            harness=data.get("harness"),
            agentenv_tools=data.get("agentenv_tools"),
            poll_interval_seconds=data.get("poll_interval_seconds", cls.DEFAULT_POLL_INTERVAL_SECONDS),
            context_id=data.get("context_id"),
            max_conversation_turns=data.get("max_conversation_turns", 1),
            user_agent_name=data.get("user_agent_name", cls.DEFAULT_USER_AGENT_NAME),
            user_a2a_url=data.get("user_a2a_url"),
            user_agent_timeout_seconds=data.get("user_agent_timeout_seconds", 600),
            user_output_format=data.get("user_output_format"),
            user_model=data.get("user_model"),
            snapshot_config=(
                SnapshotConfig.from_dict(data["snapshot_config"])
                if data.get("snapshot_config")
                else None
            ),
            live_trajectory=data.get("live_trajectory", False),
            post_turn_hooks=data.get("post_turn_hooks"),
            user_sim_gate=data.get("user_sim_gate"),
            checkpoint_turns=data.get("checkpoint_turns"),
        )

    def _trajectory_prefix(self) -> str:
        if self.trajectory_output_prefix:
            return self.trajectory_output_prefix
        config = get_config()
        return config.get_object_store().object_url(
            f"{config.get_artifact_key_prefix()}prompt_agent_trajectories/prompt_id={self.prompt_id}/"
        )

    def _warn_on_snapshot_budget(self) -> None:
        """Flag snapshot settings that will not capture what the caller asked for.

        Both cadences spend one shared budget, so a conversation longer than
        ``max_snapshots`` silently stops being captured partway through — the run
        still succeeds, and only the tail of the curve is missing. Warned at startup
        because by the time the rows are graded the run is over.
        """
        cfg = self.snapshot_config
        if not cfg or not cfg.per_turn:
            return
        if self.max_conversation_turns < 2:
            logger.warning(
                f"{self.id}: per_turn snapshotting is enabled but "
                f"max_conversation_turns={self.max_conversation_turns} (<2); there is "
                "no turn boundary to capture at, so only the final capture runs"
            )
            return
        # One boundary per turn except the last, which teardown's final capture covers.
        boundaries = self.max_conversation_turns - 1
        if cfg.ticks:
            logger.info(
                f"{self.id}: per_turn and interval_seconds={cfg.interval_seconds} share "
                f"the {cfg.max_snapshots}-capture budget, so ticks can consume slots "
                f"the {boundaries} turn boundaries would have used"
            )
        if boundaries > cfg.max_snapshots:
            logger.warning(
                f"{self.id}: max_snapshots={cfg.max_snapshots} is below the "
                f"{boundaries} turn boundaries in this conversation; captures stop "
                f"after turn {cfg.max_snapshots} and the rest are recorded as skipped"
            )

    def _resolve_model_and_effort(self, context: TaskStepContext) -> tuple[Optional[str], Optional[str]]:
        """Model and effort for this run: this step's ``step_overrides`` win over the run-wide ``agent_model`` / ``agent_effort`` and the stored values."""
        step_overrides = self.step_param_overrides(context)
        overrides = context.metadata.get("user_overrides", {})
        model = resolve_model(ModelRole.SOLVER, step_params=step_overrides.get("model"), run=context.agent_model,
                              step=self.model, agent=context.default_agent_model).model
        effort = step_overrides.get("effort") or overrides.get("agent_effort") or self.effort
        return model, effort

    def _resolve_user_model(self, context: TaskStepContext) -> Optional[str]:
        """The user simulator's model for this run: this step's ``step_overrides``, then the run's ``user_model``, the
        stored value, and the config's ``user`` role when it names one."""
        return get_config().resolve_model(
            ModelRole.USER_SIMULATOR, step_params=self.step_param_overrides(context).get("user_model"),
            run=run_model(ModelRole.USER_SIMULATOR, context.metadata.get("user_overrides", {})),
            step=self.user_model).model

    def _built_in_user_sim(self, context: TaskStepContext) -> Optional[tuple[dict, str]]:
        """The user deploy_user_sim_agent deployed, when it is this step's user, and their time zone; None for any other
        user. Refuses one this step can't run as deployed, before anything starts."""
        from agent_env.task_step.task_steps.agent.deploy_user_sim_agent import USER_SIMS_KEY
        if self.user_a2a_url is not None or not any(a.agent_name == self.user_agent_name
                                                    for a in context.deployed_agents):
            return None
        record = (context.metadata.get(USER_SIMS_KEY) or {}).get(self.user_agent_name)
        if record is None:
            return None
        where = f"prompt_agent '{self.id}': its user '{self.user_agent_name}' was deployed by deploy_user_sim_agent"
        if record.get("multi_day") is not False:
            raise ValueError(f"{where} with multi_day {record.get('multi_day')!r}, so its prompt says the week goes "
                             "on after done; prompt_agent is one sitting, so set multi_day false on that step")
        if self.user_output_format is not None:
            raise ValueError(f"{where}, which set its answer format; drop user_output_format from this step")
        if self.user_model is not None:
            raise ValueError(f"{where}, which set its model; drop user_model from this step and set model there")
        if self.step_param_overrides(context).get("user_model"):
            raise ValueError(f"{where}, which set its model; drop user_model from this step's step_params and set "
                             "model there")
        if any(r.get("agent_name") == self.user_agent_name for r in context.metadata.get("agent_trigger_registrations", [])):
            # TODO(FD-5702): a trigger's line would reach the agent as the user's, and the user sim would never see it.
            raise ValueError(f"{where}, and agent triggers are registered for it; scripted user lines with the "
                             "built-in user sim aren't supported yet (FD-5702), so drop that register_agent_triggers step")
        timed = [k for k in ("schedule", "response_times") if record.get(k)]
        if timed:
            raise ValueError(f"{where} with persona {' and '.join(timed)}, which one sitting ignores (the user reads "
                             "each reply at once); drop them from that step's persona")
        seed = context.metadata.get("seed", {})
        parts = self._apply_seed(self._effective_parts(), seed)
        deployed_with = self._apply_seed(recorded_opening(record), seed)
        # TODO(FD-5495): the first message is written twice, here and as the user sim's opening_prompt; write it once.
        if (_joined_text(parts) or "").strip() != opening_text(deployed_with).strip():
            # Its prompt quotes the opening it was deployed with as what the user sent; another one would contradict it.
            raise ValueError(f"prompt_agent '{self.id}': its prompt isn't the opening_prompt its user "
                             f"'{self.user_agent_name}' was deployed with; give both the same text")
        mine, theirs = _files(parts), _files(deployed_with)
        if mine != theirs:
            # The user's prompt says what they attached; the agent must be sent those files, in that order.
            raise ValueError(f"prompt_agent '{self.id}': its prompt's files ({_described(mine)}) aren't the files of "
                             f"the opening_prompt its user '{self.user_agent_name}' was deployed with "
                             f"({_described(theirs)}); give both the same files in the same order")
        clocks = context.metadata.get("clock_configurations") or []
        return record, task_zone(record, clocks, f"prompt_agent '{self.id}'")

    async def execute(self, context: TaskStepContext) -> TaskStepContext:
        # A changelog staged on the agent moves into the store while it works, and the rest when it is done.
        async with draining(staged_changelogs(context.metadata, agent_name=self.agent_name)):
            return await self._execute(context)

    async def _execute(self, context: TaskStepContext) -> TaskStepContext:
        # Refused here (always_on has its own), so a bad setting leaves no conversation, capture or model call.
        self._built_in_user_sim(context)
        # Minted here, not in `_execute_conversation`, so the series can address the
        # same session before the first turn.
        resumed = await self._resume_record(context)
        a2a_context_id = (resumed["state"]["a2a_context_id"] if resumed is not None
                          else self.context_id or uuid.uuid4().hex)
        # Only a resume passes it, so a subclass or test that replaces _execute_conversation needn't take it.
        resuming = {"resumed": resumed} if resumed is not None else {}
        if not self.snapshot_config:
            return await self._execute_conversation(context, a2a_context_id=a2a_context_id, **resuming)
        series = SnapshotSeries(
            step_id=self.id,
            agent_name=self.agent_name,
            prompt_id=self.prompt_id,
            a2a_context_id=a2a_context_id,
            config=self.snapshot_config,
            trajectory_output_prefix=self._trajectory_prefix(),
            instance_id=context.instance_id,
        )
        self._warn_on_snapshot_budget()
        series.start(context)
        try:
            result = await self._execute_conversation(
                context, a2a_context_id=a2a_context_id, series=series, **resuming
            )
        finally:
            # On failure too: a run that died is still a point worth grading.
            await series.finish(context)
        # After the finally, so it cannot replace the agent's own exception.
        series.raise_if_final_capture_missing()
        return result

    def _turn_timeout_seconds(self, context: TaskStepContext) -> int:
        """Each turn's time limit: ``timeout_seconds``, or, when it is null, the run's ``ttl_seconds`` override, else
        ``DEFAULT_TTL_SECONDS``. A deploy step's own ``ttl_seconds`` isn't read, so a turn may outlast or undercut an
        agent's sandbox deployed with a TTL of its own."""
        if self.timeout_seconds is not None:
            return self.timeout_seconds
        ttl = context.metadata.get("user_overrides", {}).get("ttl_seconds")
        return ttl if ttl is not None else TaskStep.DEFAULT_TTL_SECONDS

    async def _execute_conversation(
        self,
        context: TaskStepContext,
        *,
        a2a_context_id: str,
        series: Optional[SnapshotSeries] = None,
        resumed: Optional[dict] = None,
    ) -> TaskStepContext:
        hooks = await PostTurnHooks.load(self.post_turn_hooks, self.id) if self.post_turn_hooks else None
        try:
            return await self._converse(context, a2a_context_id=a2a_context_id, series=series, hooks=hooks,
                                        **({"resumed": resumed} if resumed is not None else {}))
        finally:
            if hooks is not None:
                hooks.close()

    async def _converse(
        self,
        context: TaskStepContext,
        *,
        a2a_context_id: str,
        series: Optional[SnapshotSeries],
        hooks: Optional[PostTurnHooks],
        resumed: Optional[dict] = None,
    ) -> TaskStepContext:
        agent = next((a for a in context.deployed_agents if a.agent_name == self.agent_name), None)
        if agent is None:
            raise StepContextError(f"Agent with name '{self.agent_name}' not found in context.deployed_agents")
        target_url = agent.a2a_url or agent.api_url
        await unended_agent_tasks.end(context.instance_id, self.id, self.agent_name, target_url, agent.sandbox_id)
        user_sim = next((a for a in context.deployed_agents if a.agent_name == self.user_agent_name), None)
        # A user deployed by deploy_user_sim_agent answers always_on's reads, so the user side reads it that way.
        built_in = self._built_in_user_sim(context)
        user_url = self.user_a2a_url or (
            (user_sim.a2a_url or user_sim.api_url) if user_sim else None
        )
        # With hooks, a human peer is looked up only once one is asked.
        if user_url is None and user_sim is None and self.max_conversation_turns > 1 and hooks is None:
            user_url = get_config().get_default_human_a2a_url()

        trajectory_output_prefix = self._trajectory_prefix()

        system_prompt = self.system_prompt
        seed = context.metadata.get("seed", {})
        if seed and system_prompt:
            for key, value in seed.items():
                system_prompt = system_prompt.replace(f"<{key}>", str(value))
        initial_parts = self._apply_seed(self._effective_parts(), seed)
        if built_in is not None:  # a file part's description, copied from the opening_prompt, is for the user sim
            initial_parts = [for_agent(p) for p in initial_parts]
        prompt_text = initial_parts[0]["text"] if self.prompt is not None else None

        model, effort = self._resolve_model_and_effort(context)
        harness = context.agent_harness or self.harness
        overrides = context.metadata.get("user_overrides", {})
        turn_timeout = self._turn_timeout_seconds(context)
        max_thinking_tokens = overrides.get("agent_max_thinking_tokens") or self.max_thinking_tokens
        max_output_tokens = overrides.get("agent_max_output_tokens") or self.max_output_tokens
        context_window = overrides.get("agent_context_window") or self.context_window
        max_turns = overrides.get("agent_max_turns") or self.max_turns

        card = agent.a2a_card or {}
        desired_config = {
            "model": model, "system_prompt": system_prompt, "effort": effort,
            "harness": harness, "max_turns": max_turns,
            "max_thinking_tokens": max_thinking_tokens, "max_output_tokens": max_output_tokens,
            "context_window": context_window,
            "output_format": self.output_format, "timeout_seconds": turn_timeout,
            "task_id": context.metadata.get("task_id"),
            "agentenv_tools": self.agentenv_tools,
            # Again, so an agent that restarted since deploy_agent sent them doesn't get its tools back.
            **A2AAgent.tool_settings(card),
        }
        desired_config = {k: v for k, v in desired_config.items() if v is not None}
        if context_window is None and "context_window" in A2AAgent.nullable_config_fields(card):
            desired_config["context_window"] = None
        model_params = get_config().get_model_params(self.model_params)
        if model_params:
            desired_config["model_params"] = model_params
        negotiated = A2AAgent.negotiate_agent_config(card, desired_config)
        if negotiated:
            await protocol.post_agent_config(target_url + negotiated.endpoint, negotiated.fields,
                                             headers=agent.control_headers)
        await prescribe_formats(context, self.id, agent, target_url)
        # A model the agent's card doesn't accept is never sent, and the agent runs its own.
        solver_model = negotiated.fields.get("model") if negotiated else None
        context.record_model(ModelRole.SOLVER.record_key, self.id, solver_model)
        # What the agent runs as, which a resume of this conversation must run as too (conversation_checkpoint.py).
        conversation_models = {"solver": {"agent": self.agent_name, **checkpoints.run_settings(
            negotiated.fields if negotiated else {})}}
        # A resumed conversation's usage before its checkpoint stays in its record, before this run's own.
        prior_usage = (((resumed or {}).get("context") or {}).get("metadata") or {}).get("step_usage", {}).get(self.id)
        usage = StepUsage(context, self.id, prior=prior_usage)
        usage.start(ModelRole.SOLVER, solver_model, agent)

        is_user_sim = user_sim is not None and self.user_a2a_url is None
        if built_in is not None:  # deploy_user_sim_agent set its model and answer format
            await resend_tool_settings(user_sim, user_url)
            await prescribe_formats(context, user_sim_key(self.id), user_sim, user_url)
            context.record_model(ModelRole.USER_SIMULATOR.record_key, self.id, built_in[0].get("model"))
            conversation_models["user_sim"] = {"agent": self.user_agent_name, "model": built_in[0].get("model")}
            usage.start(ModelRole.USER_SIMULATOR, built_in[0].get("model"), user_sim)
        elif is_user_sim:
            user_output_format = self.user_output_format or _DEFAULT_USER_SIM_OUTPUT_FORMAT
            user_model = self._resolve_user_model(context)
            user_card = user_sim.a2a_card or {}
            # Its own tools and peer tools as deploy_agent set them, again, as for the agent above.
            user_config = {k: v for k, v in {"output_format": user_output_format, "model": user_model,
                                             "resume_prompt": USER_SIM_RESUME_PROMPT}.items()
                           if v is not None} | A2AAgent.tool_settings(user_card)
            negotiated = A2AAgent.negotiate_agent_config(user_card, user_config)
            if negotiated:
                await protocol.post_agent_config(user_url + negotiated.endpoint, negotiated.fields,
                                                 headers=user_sim.control_headers)
                logger.info(f"Configured user-sim '{self.user_agent_name}' with structured output_format for done-signal")
            user_model = negotiated.fields.get("model") if negotiated else None
            context.record_model(ModelRole.USER_SIMULATOR.record_key, self.id, user_model)
            conversation_models["user_sim"] = {"agent": self.user_agent_name, **checkpoints.run_settings(
                negotiated.fields if negotiated else {})}
            usage.start(ModelRole.USER_SIMULATOR, user_model, user_sim)

        triggers_registered = is_user_sim and any(
            r.get("agent_name") == self.user_agent_name
            for r in context.metadata.get("agent_trigger_registrations", [])
        )
        trig_ext = A2AAgent.find_extension(user_sim.a2a_card or {}, A2AAgent.EXT_TRIGGERS) if is_user_sim else None
        decide_url = state_url = None
        decide_method: dict = {}
        if trig_ext and triggers_registered:
            decide_method = A2AAgent.extension_method(user_sim.a2a_card, A2AAgent.EXT_TRIGGERS, "decide") or {}
            decide_url = user_url + decide_method.get("endpoint", "/ext/triggers/decide")
            state_url = user_url + (trig_ext.get("params") or {}).get("endpoint", "/ext/triggers")
            if self.max_conversation_turns < 2:
                logger.warning(
                    f"user agent '{self.user_agent_name}' advertises {A2AAgent.EXT_TRIGGERS} but "
                    f"max_conversation_turns={self.max_conversation_turns} (<2); the trigger engine is never invoked")

        solver_context_id = a2a_context_id
        if resumed is not None:
            # A record of its own, which starts as the dead run's stood at the checkpoint; the user sim's session is
            # loaded under its id, as the record's id is the user side's session.
            conversation_id = f"{resumed['state']['conversation_id']}-resumed-{uuid.uuid4().hex[:12]}"
        elif self.context_id:
            run_component = context.instance_id or uuid.uuid4().hex
            conversation_id = f"{self.context_id}-{run_component}-{len(run_component)}"
        else:
            conversation_id = solver_context_id
        current_user_parts = initial_parts
        clock_envs = [d for d in context.deployed_envs if d.supports(EXT_CLOCK_URI, "state")]
        # What comes due for the agent's role on these envs (notifications/v1) opens its next message.
        notification_envs = [d for d in context.deployed_envs if d.supports(EXT_NOTIFICATIONS_URI, "take")]
        recipient = agent.role or DEFAULT_ROLE
        zone = built_in[1] if built_in else labels_zone(context.metadata.get("clock_configurations") or [])
        final_terminal = protocol.TerminalResponse(response_text="")
        # Each turn's terminal reports only that turn's tool calls, so the conversation's count is
        # their sum. None until a turn reports one, so agents that don't report it stay None.
        conversation_tool_call_count: Optional[int] = None
        final_task_id = ""
        per_turn_trajectory_urls: list[str | None] = []
        hook_trajectory_urls: list[str | None] = []  # what post-turn hooks read: native while the run's copies wait
        per_turn_trajectories: list[TurnTrajectory] = []
        source_agent_per_turn_prompt_parts: list[list[dict] | None] = []
        traj_ext_cached = A2AAgent.find_extension(card, A2AAgent.EXT_TRAJECTORY)
        formats = TrajectoryFormats.of(traj_ext_cached)
        atif_copies = AtifCopies(context, agent, target_url, traj_ext_cached,
                                 prescribed=ATIF_FORMAT in prescribed_formats(context))
        live = self._live_trajectory_target(context, card, target_url, trajectory_output_prefix)
        live_atif = LiveAtif(atif_copies.pull_live_media, atif_copies.folder, cursors=live_reads_take_cursors(card)) \
            if atif_copies.replaces_native else None
        live_turns = (
            LiveTurns(*live, poll_interval_seconds=self.poll_interval_seconds, headers=agent.control_headers,
                      format=formats.native, atif=live_atif)
            if live is not None else None
        )
        final_state: str = TaskState.completed.value
        trajectory_url: Optional[str] = None
        # What the target has been sent: of the files its replies name, the only ones a user-sim is made able
        # to read, so a reply naming any other object a store owns can't read it out through the user-sim.
        sent_to_target: set[str] = set()
        sim = await _BuiltInUserSim.start(
            self, context, *built_in, initial_parts, clock_envs,
            UserSimTrajectories(context, user_sim, user_url, trajectory_output_prefix),
        ) if built_in else None
        user_side = _UserSide(
            self, context, url=user_url, user_sim=user_sim, is_user_sim=is_user_sim, conversation_id=conversation_id,
            decide_url=decide_url, shareable=sent_to_target,
            decides_quietly=card_request_accepts(decide_method.get("request") or {}, _QUIET_DECIDE),
            opening_text="\n".join(p.get("text", "") for p in initial_parts if p.get("kind") == "text"),
            built_in=sim, usage=usage,
        )
        if self.user_sim_gate is not None and not is_user_sim:
            logger.warning(f"prompt_agent '{self.id}': user_sim_gate is set but the user side isn't a user-sim "
                           "agent-env deployed; no message is checked")
        # Set by a user's done with a message: the agent answers it, then the conversation ends for this reason.
        end_after: Optional[str] = None
        # The agents whose sessions a checkpoint saves: the agent's, and the user sim's when agent-env deployed one.
        session_agents = [(agent, target_url, solver_context_id)]
        if is_user_sim and user_sim is not None:
            session_agents.append((user_sim, user_url, conversation_id))
        checkpointer = None
        if checkpoints.enabled(context, self.checkpoint_turns):
            unsaveable = [a.agent_name for a, _, _ in session_agents if not checkpoints.can_snapshot(a)]
            triggers = checkpoints.registered_triggers(context)
            copied = atif_copies.replaces_native or (sim is not None and sim.trajectories.replaces_native)
            if unsaveable or triggers or copied:
                why = (f"no snapshot/v1 on {unsaveable}" if unsaveable else
                       f"the run registers triggers ({triggers}), whose state a checkpoint can't keep" if triggers else
                       "the run's atif/1 copies replace native trajectories (the agent's or its user sim's), and a "
                       "copy is read only once the conversation ends, so a checkpoint has no trajectory of the turns "
                       "before it")
                logger.warning(f"prompt_agent '{self.id}': checkpoints are off: {why}")
                context.metadata.setdefault(checkpoints.CHECKPOINTS_KEY, {})[self.id] = {"disabled": why}
            else:
                checkpointer = checkpoints.Checkpointer(self.id, self.prompt_id, context, session_agents,
                                                        conversation_models, resumed=resumed)
        start_turn = 0
        if resumed is not None:
            state = resumed["state"]
            start_turn = int(resumed["turn"])
            await self._restore_from_checkpoint(context, resumed, session_agents, conversation_models, checkpointer)
            current_user_parts = state["next_parts"]
            end_after = state.get("end_after")
            conversation_tool_call_count = state.get("tool_call_count")
            final_task_id = state.get("final_task_id") or ""
            final_state = state.get("final_state") or final_state
            final_terminal = protocol.TerminalResponse(**state.get("final_terminal") or {"response_text": ""})
            per_turn_trajectory_urls[:] = state.get("per_turn_trajectory_urls") or []
            hook_trajectory_urls[:] = state.get("hook_trajectory_urls") or []
            per_turn_trajectories[:] = [TurnTrajectory(**t) for t in state.get("per_turn_trajectories") or []]
            source_agent_per_turn_prompt_parts[:] = state.get("source_agent_per_turn_prompt_parts") or []
            sent_to_target.update(state.get("sent_to_target") or [])
            user_side.restore(state.get("user_side") or {})
            if sim is not None:
                sim.restore(state.get("built_in_user_sim") or {})

        def checkpoint_state(turn: int) -> dict:
            """What the step holds after ``turn`` completed turns, for a resume to go on from."""
            stored = conversation_store.get_conversation(conversation_id) or {}
            return {
                "a2a_context_id": solver_context_id, "conversation_id": conversation_id,
                "next_parts": current_user_parts, "end_after": end_after,
                "tool_call_count": conversation_tool_call_count, "final_task_id": final_task_id,
                "final_state": str(getattr(final_state, "value", final_state)),
                "final_terminal": {k: getattr(final_terminal, k) for k in (
                    "response_text", "tool_call_count", "error_type", "error_code", "error_class", "error_message",
                    "structured_output")},
                "per_turn_trajectory_urls": list(per_turn_trajectory_urls),
                "hook_trajectory_urls": list(hook_trajectory_urls),
                "per_turn_trajectories": [dict(t) for t in per_turn_trajectories],
                "source_agent_per_turn_prompt_parts": list(source_agent_per_turn_prompt_parts),
                "sent_to_target": sorted(sent_to_target),
                "user_side": user_side.state(), "built_in_user_sim": sim.state() if sim is not None else None,
                "conversation_record": {key: len(stored.get(key) or []) for key in ("messages", "a2a_tasks")},
            }

        if resumed is not None:
            kept = resumed["state"]["conversation_record"]
            if conversation_store.fork(resumed["state"]["conversation_id"], conversation_id, kept["messages"],
                                       kept["a2a_tasks"], context.instance_id or "") is None:
                raise StepContextError(f"prompt_agent '{self.id}': conversation {resumed['state']['conversation_id']} "
                                       "the checkpoint goes on with isn't in the store")
        # A re-run under the same instance id (a retry) takes back the conversation its earlier run closed.
        elif conversation_store.reopen(conversation_id) is not None:
            logger.info(f"Reusing existing conversation {conversation_id} on re-run")
        else:
            try:
                conversation_store.create_conversation(
                    conversation_id=conversation_id,
                    task_instance_id=context.instance_id or "",
                    source_agent_name=self.user_agent_name,
                    target_agent_name=self.agent_name,
                )
            except DuplicateKeyError:  # another run created it after our reopen found none
                conversation_store.reopen(conversation_id)
        context.metadata.setdefault("a2a_conversations", {})[self.id] = conversation_id
        logger.info(
            f"Started multi-turn conversation {conversation_id} (max {self.max_conversation_turns} turns) "
            f"between {self.user_agent_name} and {self.agent_name}"
        )

        if resumed is not None:
            # What the step holds now must be what it held at the checkpoint, field for field; then the clocks go.
            expected = {**resumed["state"], "conversation_id": conversation_id}
            if differing := checkpoints.state_differences(expected, checkpoint_state(start_turn)):
                raise StepContextError(f"prompt_agent '{self.id}': the resumed step's state differs from the "
                                       f"checkpoint's at {differing}")
            resumed_entry = context.metadata[checkpoints.RESUMED_KEY][self.id][-1]
            for restored, saved in zip(resumed_entry["envs"], (resumed.get("envs") or {}).values()):
                await checkpoints.start_clock(context, saved, restored.get("clock"))

        def stop_copies() -> None:
            atif_copies.cancel()
            if sim is not None:
                sim.trajectories.cancel()

        try:
            for turn in range(start_turn, self.max_conversation_turns):
                if checkpointer is not None and turn > start_turn and checkpointer.due():
                    # A turn boundary: the agent answered, the user side and the hooks have spoken, and the next
                    # message is ready; a resume goes on from here with that message.
                    await checkpointer.save(turn, checkpoint_state(turn))
                # `target_a2a_task_id` is the client A2A message id sent to the target
                # agent and recorded on the conversation as `a2a_task_id`.
                # This id is also used as part of the key name for the trajectory S3 object.
                target_a2a_task_id = uuid.uuid4().hex
                sent_clock = await self._env_clock(clock_envs)

                # The turn records the objects' own URLs, and only once the parts are ready to send, so an
                # object the agent can't be sent leaves no turn waiting.
                def record_turn() -> None:
                    recorded = conversation_store.add_a2a_task(
                        conversation_id=conversation_id,
                        parts=current_user_parts,
                        a2a_task_id=target_a2a_task_id,
                        role="user",
                        **sent_clock,
                    )
                    if recorded is None:
                        raise _ConversationClosed()
                    sent_to_target.update(_file_uris(current_user_parts))
                    # Turn 0 of a prompt-mode step re-sends exactly the text already
                    # persisted as PromptResponse.prompt_text; store a None placeholder
                    # instead of a second copy so the doc doesn't carry the prompt twice.
                    # The list stays index-aligned with the per-turn trajectory URIs.
                    source_agent_per_turn_prompt_parts.append(
                        None
                        if turn == 0 and _duplicates_prompt_text(current_user_parts, prompt_text)
                        else list(current_user_parts)
                    )

                following = live_turns.following(target_a2a_task_id) if live_turns is not None else nullcontext(None)
                async with following as live_turn:
                    try:
                        agent_turn = await send_and_wait(
                            target_url, current_user_parts, agent=agent, message_id=target_a2a_task_id,
                            context_id=solver_context_id, timeout_seconds=turn_timeout,
                            poll_interval_seconds=self.poll_interval_seconds, before_send=record_turn,
                            on_sent=live_turn.follow if live_turn else None,
                        )
                    except _ConversationClosed:
                        if turn == 0:
                            raise RuntimeError(
                                f"conversation {conversation_id} was closed before the first turn; "
                                "nothing was sent to the agent") from None
                        logger.info(f"Conversation {conversation_id} was closed before turn {turn+1}; ending multi-turn")
                        break
                    except (TimeoutError, asyncio.CancelledError) as e:
                        usage.cut_off(ModelRole.SOLVER)
                        if isinstance(e, protocol.AgentUnreachableError):
                            await unended_agent_tasks.remember(context.instance_id, self.id, self.agent_name,
                                                               target_url, e)
                        raise
                    usage.turn(ModelRole.SOLVER, agent_turn.reply)
                    sent_task_id, status_msg, final_terminal = agent_turn.task_id, agent_turn.message, agent_turn.reply
                    target_state = agent_turn.state
                    if live_turn:
                        live_turn.ended(target_state)
                if final_terminal.tool_call_count is not None:
                    conversation_tool_call_count = (conversation_tool_call_count or 0) + final_terminal.tool_call_count
                agent_response_parts = status_msg.get("parts") or [{"kind": "text", "text": final_terminal.response_text}]

                conversation_store.complete_a2a_task(
                    conversation_id=conversation_id,
                    parts=agent_response_parts,
                    role="agent",
                    state=target_state,
                    **(await self._env_clock(clock_envs)),
                )

                if traj_ext_cached:
                    read_native = functools.partial(
                        fetch_native_trajectory, target_url, traj_ext_cached, sent_task_id, trajectory_output_prefix,
                        target_a2a_task_id, card=card, sandbox_type=agent.sandbox_type, headers=agent.control_headers,
                    )
                    stored = StoredTrajectory()
                    hook_url = None
                    if not atif_copies.replaces_native:  # the run's copy, read off the turn's path, replaces native
                        try:
                            stored = await read_native()
                        except Exception as e:
                            logger.warning(f"Turn {turn+1} trajectory fetch failed (continuing): {e}")
                        hook_url = stored.url
                    elif hooks is not None:
                        # The run's copies arrive after the conversation; hooks judge this turn's work now, so they get
                        # its native trajectory. The step's record keeps the copies.
                        try:
                            hook_url = (await read_native()).url
                        except Exception as e:
                            logger.warning(f"Turn {turn+1} trajectory fetch for post-turn hooks failed (continuing): {e}")
                    per_turn_trajectory_urls.append(stored.url)
                    hook_trajectory_urls.append(hook_url)
                    turn_record = TurnTrajectory(format=stored.format, atif=None)
                    per_turn_trajectories.append(turn_record)
                    atif_copies.turn(len(per_turn_trajectory_urls) - 1, sent_task_id, target_a2a_task_id, turn_record,
                                     native=read_native)

                final_task_id = sent_task_id
                final_state = target_state
                logger.info(f"Turn {turn+1}/{self.max_conversation_turns} agent response ({target_state}): {final_terminal.response_text[:120]}...")

                if target_state == TaskState.failed:
                    conversation_store.mark_closed(conversation_id)
                    break
                if end_after is not None:
                    # The hooks still see this turn, as the last one; the user isn't asked again.
                    logger.info(f"Turn {turn+1}: the agent answered the user's last message; ending multi-turn ({end_after})")
                last = turn == self.max_conversation_turns - 1 or end_after is not None
                if last and hooks is None:
                    break

                conv_doc = conversation_store.get_conversation(conversation_id)
                if conv_doc and conv_doc.get("status") != "active":
                    logger.info(f"Conversation {conversation_id} no longer active (status={conv_doc.get('status')}); ending multi-turn")
                    break

                # After every `break` above: a turn that ends the conversation is covered
                # by teardown's final capture instead of being captured twice.
                if series is not None and not last:
                    await series.capture_turn(context, turn + 1)

                answer = None
                if hooks is not None:
                    reply = final_terminal.response_text
                    answer = await run_post_turn_hooks(
                        hooks, context=context, step_id=self.id, number=turn + 1, last=last, agent_reply=reply,
                        agent_parts=agent_response_parts,
                        ask_user=functools.partial(user_side.ask, turn + 1, reply, agent_response_parts),
                        user_triggers=functools.partial(user_side.triggers, turn + 1, reply),
                        trajectory_urls=hook_trajectory_urls,
                    )
                if answer is None and not last:
                    answer = await user_side.ask(turn + 1, final_terminal.response_text, agent_response_parts)
                if answer is not None and "end" in answer:
                    if "message" in answer:
                        conversation_store.add_a2a_task(conversation_id, parts=answer["message"],
                                                        a2a_task_id=uuid.uuid4().hex, role="user",
                                                        **(await self._env_clock(clock_envs)))
                    conversation_store.mark_closed(conversation_id)
                    break
                if last:
                    break
                # The conversation goes on: what came due for the agent goes first, the user side's reply after it.
                # An answer that ended it, or the last turn, takes nothing, so what is due stays queued on the env.
                due = await take_due(notification_envs, recipient) if notification_envs else []
                current_user_parts = next_message(delivered_parts(due, zone), answer["message"])
                end_after = answer.get("end_after")
                if not current_user_parts:  # a hook said nothing ([]) and nothing came due
                    logger.info(f"Turn {turn+1}: nothing to send the agent; ending multi-turn (nothing_to_send)")
                    conversation_store.mark_closed(conversation_id)
                    break
        except BaseException:
            stop_copies()
            raise
        finally:
            # Before any await, so a cancellation landing in this cleanup can't skip it.
            try:
                final_conv = conversation_store.get_conversation(conversation_id)
                if final_conv and final_conv.get("status") == "active":
                    conversation_store.mark_closed(conversation_id)
            except Exception:
                logger.warning(f"Could not close conversation {conversation_id}", exc_info=True)
            # On failure too, so a reader of the last turn knows no other follows.
            if live_turns is not None:
                try:
                    await live_turns.end()
                except BaseException:
                    stop_copies()
                    raise
        try:
            urls, *_ = await asyncio.gather(atif_copies.join(), *([sim.settle()] if sim is not None else []))
            for index, url in urls.items():
                per_turn_trajectory_urls[index] = url
        finally:
            stop_copies()

        await self._persist_env_trigger_state(context)
        await capture_server_fault_logs(context, self.id)

        if trig_ext and triggers_registered:  # best-effort firing-log readback (provenance only; never fails the run)
            try:
                async with httpx.AsyncClient() as client:
                    r = await client.get(state_url, headers=user_sim.control_headers, timeout=15)
                    r.raise_for_status()
                    context.metadata.setdefault("agent_trigger_state", {})[self.id] = r.json().get("firing_log", [])
            except Exception as e:
                logger.warning(f"agent-trigger state readback failed (continuing): {e}")

        trajectory_url = next(
            (uri for uri in reversed(per_turn_trajectory_urls) if uri is not None),
            None,
        )

        container_logs: Optional[str] = None
        if final_state == TaskState.failed:
            logger.error(
                "A2A task %s failed (agent=%s sandbox=%s error_type=%s exception=%s). "
                "Raw A2A status message: %s",
                final_task_id, self.agent_name, getattr(agent, "sandbox_id", None),
                final_terminal.error_type, final_terminal.error_class, json.dumps(status_msg, default=str)[:4000],
            )
            container_logs = await fetch_container_logs(agent)
            if container_logs:
                logger.error(
                    "Agent container logs for failed A2A task %s (agent=%s):\n%s",
                    final_task_id, self.agent_name, container_logs,
                )

        final_error_for_response: Optional[str] = None
        if final_state == TaskState.failed:
            final_error_for_response = (
                agent_error_text(final_terminal.error_message, final_terminal.response_text)
                or container_logs
                or None
            )

        # Prefer the agent's typed structured output; fall back to parsing the response text.
        structured_output = (
            final_terminal.structured_output
            if final_terminal.structured_output is not None
            else _parse_structured_output(final_terminal.response_text)
        )

        error_type = final_terminal.error_type
        if not error_type and sim is not None and sim.error:
            # As always_on marks it: verifiers skip the run instead of grading the agent's latest draft as its answer.
            error_type = "user_sim_error"
            final_error_for_response = final_error_for_response or f"The user simulator failed: {sim.error}"
        if not error_type and user_side.gate_failure is not None:
            # The gate cut the conversation off: a failed user sim, as above, so the run is redone.
            error_type = "user_sim_error"
            final_error_for_response = (final_error_for_response
                                        or f"The user simulator failed: user_sim_gate: {user_side.gate_failure}")
        context.prompt_responses.append(PromptResponse(
            prompt_id=self.prompt_id,
            response=final_terminal.response_text,
            prompt_text=prompt_text,
            agent_trajectory_object_url=trajectory_url,
            agent_trajectory_object_prefix=trajectory_output_prefix,
            target_agent_per_turn_trajectory_object_urls=per_turn_trajectory_urls or None,
            target_agent_per_turn_trajectories=per_turn_trajectories or None,
            source_agent_per_turn_prompt_parts=source_agent_per_turn_prompt_parts or None,
            tool_call_count=conversation_tool_call_count,
            model=model,
            error_type=error_type,
            error_code=final_terminal.error_code,
            error_message=final_error_for_response,
            agent_session_id=final_task_id,
            a2a_context_id=solver_context_id,
            agent_name=self.agent_name,
            step_id=self.id,
            structured_output=structured_output,
            usage=usage.entries(),
        ))

        if user_side.gate_failure is not None:
            # Recorded above as a failed user sim; raising lets retry_config redo the run and fail_task_on_error apply.
            raise RuntimeError(f"user_sim_gate: {user_side.gate_failure}")

        if final_state == TaskState.failed:
            detail_parts = []
            if final_terminal.error_type:
                detail_parts.append(f"error_type={final_terminal.error_type}")
            if final_terminal.error_code:
                detail_parts.append(f"error_code={final_terminal.error_code}")
            if final_terminal.error_class:
                detail_parts.append(f"exception={final_terminal.error_class}")
            detail_parts.append(f"task_id={final_task_id}")
            sandbox_id = getattr(agent, "sandbox_id", None)
            if sandbox_id:
                detail_parts.append(f"agent_sandbox={sandbox_id}")
            detail = ", ".join(detail_parts)
            body = agent_error_text(final_terminal.error_message, final_terminal.response_text)
            if container_logs:
                body = f"{body}\n{container_logs}" if body else container_logs
            if not body:
                body = (
                    "agent returned no error detail and no container logs were "
                    f"retrievable — inspect the agent sandbox directly (sandbox={sandbox_id})"
                )
            raise RuntimeError(f"A2A task failed ({detail}): {body}")

        return context

    async def _resume_record(self, context: TaskStepContext) -> Optional[dict]:
        """The checkpoint this step goes on from when the run resumes it (``metadata["conversation_resume"]``, which
        ``task run --resume-from`` sets), checked against this step; None when the run resumes no step, or another."""
        resume = context.metadata.get(checkpoints.RESUME_KEY)
        if not resume or resume.get("step_id") != self.id:
            return None
        record = await asyncio.to_thread(checkpoints.read_json, resume["checkpoint_url"])
        if record.get("format") != checkpoints.FORMAT:
            raise StepContextError(f"prompt_agent '{self.id}': {resume['checkpoint_url']} is not a conversation "
                                   f"checkpoint ({record.get('format')!r})")
        if record.get("step_id") != self.id or record.get("prompt_id") != self.prompt_id:
            raise StepContextError(f"prompt_agent '{self.id}': the checkpoint is of step {record.get('step_id')!r} "
                                   f"(prompt {record.get('prompt_id')!r}), not this one")
        if not 1 <= int(record["turn"]) < self.max_conversation_turns:
            raise StepContextError(f"prompt_agent '{self.id}': the checkpoint is after turn {record['turn']}, and the "
                                   f"step has {self.max_conversation_turns} turns")
        return record

    async def _restore_from_checkpoint(self, context: TaskStepContext, record: dict,
                                       session_agents: list[tuple[DeployedAgent, str, str]], models: dict,
                                       checkpointer: Optional[checkpoints.Checkpointer]) -> None:
        """Before the resumed conversation's first message: each env back to its state at the checkpoint, checked by
        exporting it again, and its clock to the checkpoint's time, each agent's session back under its context id,
        and the step's records back in the run's metadata. Raises when any of it can't be, or the conversation would
        run on other models: a conversation half restored would grade a different run."""
        mismatches = checkpoints.model_mismatches(record.get("models") or {}, models)
        if mismatches:
            raise StepContextError(f"prompt_agent '{self.id}': the resumed conversation would run differently: "
                                   + "; ".join(mismatches))
        if checkpointer is None:
            raise StepContextError(f"prompt_agent '{self.id}': {context.metadata[checkpoints.CHECKPOINTS_KEY][self.id]['disabled']}"
                                   ", so the conversation can't be resumed")
        if triggers := checkpoints.registered_triggers(context):
            raise StepContextError(f"prompt_agent '{self.id}': the run registers triggers ({triggers}), whose state "
                                   "a checkpoint can't keep: resumed, they would start over and fire again")
        names = {a.agent_name: (a, url) for a, url, _ in session_agents}
        contexts = {a.agent_name: context_id for a, _, context_id in session_agents}
        if set(names) != set(record.get("agents") or {}):
            raise StepContextError(f"prompt_agent '{self.id}': the checkpoint saved the sessions of "
                                   f"{sorted(record.get('agents') or {})}, and this run talks to {sorted(names)}")
        saved_envs = record.get("envs") or {}
        unsaved = sorted(checkpoints.env_key(d) for d in context.deployed_envs
                         if checkpoints.env_key(d) not in saved_envs)
        if unsaved:
            raise StepContextError(f"prompt_agent '{self.id}': the checkpoint holds no state of env(s) {unsaved}, "
                                   "which this run deployed")
        resume = context.metadata[checkpoints.RESUME_KEY]
        entry = {"from_instance_id": record.get("instance_id"), "checkpoint_url": resume["checkpoint_url"],
                 "turn": record["turn"], "segment": checkpoints.segment_of(context.metadata),
                 "checkpoint_created_at_utc": record.get("created_at_utc"), "resumed_at_utc": checkpoints.now_utc(),
                 "envs": [], "agents": sorted(names)}
        context.metadata.setdefault(checkpoints.RESUMED_KEY, {})[self.id] = [*(record.get("resumes") or []), entry]
        for saved in saved_envs.values():
            restored = await checkpoints.restore_env(context, self.id, saved)
            entry["envs"].append(restored)
            if checkpoints.verifies(context):
                restored["check"] = check = await checkpoints.verify_env(context, self.id, saved)
                if not check.get("equal"):
                    raise StepContextError(
                        f"prompt_agent '{self.id}': the restored env '{saved['env_id']}' "
                        + (f"differs from its checkpoint: {check['differences']}" if check.get("checked") else
                           f"couldn't be checked against its checkpoint ({check.get('error')})")
                        + "; conversation_resume.verify_env false goes on without the check")
        for name, saved in record["agents"].items():
            agent, url = names[name]
            await checkpoints.load_agent(agent, url, saved, contexts[name])
            if checkpoints.verifies(context):
                # The session saved again from the agent it was loaded into must be the one the checkpoint saved.
                prefix = checkpointer.restore_check_prefix(record["turn"]) + f"agent-{name}/"
                again = await checkpoints.save_agent(agent, url, contexts[name], prefix)
                differences = await asyncio.to_thread(checkpoints.compare_agent_sessions, saved, again)
                entry.setdefault("agent_checks", {})[name] = {"equal": not differences, "differences": differences,
                                                             "restored_export": again["prefix_url"]}
                if differences:
                    raise StepContextError(f"prompt_agent '{self.id}': agent '{name}''s restored session differs "
                                           f"from its checkpoint: {differences}; conversation_resume.verify_env "
                                           "false goes on without the check")
        # Last, held still at the checkpoint's time until the first message, so no restore time passes on it.
        for restored, saved in zip(entry["envs"], saved_envs.values()):
            restored["clock"] = await checkpoints.restore_clock(context, self.id, saved)
        saved_metadata = (record.get("context") or {}).get("metadata") or {}
        entry["metadata_carried"] = checkpoints.carry_metadata(saved_metadata, context.metadata, self.id)
        if differing := checkpoints.record_differences(saved_metadata, context.metadata, self.id):
            raise StepContextError(f"prompt_agent '{self.id}': records {differing} differ from the checkpoint's")
        if checkpointer is not None:
            await asyncio.to_thread(checkpointer.carry_forward, record, resume["checkpoint_url"])
        logger.info(f"prompt_agent '{self.id}': resumed after turn {record['turn']} from {resume['checkpoint_url']}")

    def _live_trajectory_target(
        self, context: TaskStepContext, card: dict, target_url: str, trajectory_output_prefix: str
    ) -> Optional[tuple[str, ObjectStore, str]]:
        """Where this run follows each turn's trajectory live and stores it: the agent's live read,
        the store and the prefix's key. None when the run did not ask for it, the agent does not
        offer it, or the prefix is not in the configured store."""
        enabled = self.step_param_overrides(context).get("live_trajectory", self.live_trajectory)
        if not bool(enabled):
            return None
        endpoint = live_trajectory_endpoint(card, target_url)
        if endpoint is None:
            logger.info(f"{self.id}: agent '{self.agent_name}' offers no live trajectory; not following it")
            return None
        store = get_config().get_object_store()
        try:
            prefix_key = trajectory_prefix_key(store, trajectory_output_prefix)
        except ValueError as e:
            logger.warning(f"{self.id}: not following the live trajectory: {e}")
            return None
        return endpoint, store, prefix_key

    async def _env_clock(self, envs: list) -> dict:
        """``{"env_clock": [...]}``, each armed env clock for a conversation message, or {} when no clock is armed."""
        if not envs:
            return {}
        states = await asyncio.gather(*(self._get_clock_state(d) for d in envs))
        clocks = [{"env_id": d.env_id, "env_step_id": (d.metadata or {}).get("deploy_step_id"),
                   "virtual_time": state["virtual_time"]}
                  for d, state in zip(envs, states) if state and state.get("armed")]
        return {"env_clock": clocks} if clocks else {}

    async def _read_env_triggers(self, context: TaskStepContext) -> dict:
        """Snapshot each deployed env's triggers state as {env_id: {trigger_id: status}}; {} when its card offers none; fail-closed on a read error."""
        env_triggers: dict = {}
        for d in context.deployed_envs:
            if not d.supports(EXT_TRIGGERS_URI, "state"):
                env_triggers[d.env_id] = {}
                continue
            last_exc: Optional[Exception] = None
            for attempt in range(3):
                try:
                    state = await d.invoke(EXT_TRIGGERS_URI, "state", timeout=15)
                    env_triggers[d.env_id] = {t["id"]: t.get("status") for t in state.get("triggers", [])}
                    last_exc = None
                    break
                except Exception as e:
                    last_exc = e
                    await asyncio.sleep(0.5 * (attempt + 1))
            if last_exc is not None:
                raise RuntimeError(f"fail-closed: could not read /triggers/state for env '{d.env_id}': {last_exc}")
        return env_triggers

    async def _decide(self, decide_url: str, turn: int, solver_message: str, context_id: str, env_triggers: dict,
                      *, headers: Mapping[str, str], **quiet: bool) -> dict:
        """Call the usersim's /decide for the triggers that should fire this turn."""
        payload = {"turn": turn, "solver_message": solver_message, "context_id": context_id,
                   "env_triggers": env_triggers, **quiet}
        async with httpx.AsyncClient() as client:
            resp = await client.post(decide_url, json=payload, headers=headers, timeout=self.user_agent_timeout_seconds)
            if resp.status_code >= 400:
                raise RuntimeError(f"agent-trigger /decide failed (HTTP {resp.status_code}): {resp.text}")
            return resp.json()

    _CAPTURE_BUDGET_SECONDS: ClassVar[float] = 90

    async def _persist_env_trigger_state(self, context: TaskStepContext) -> None:
        """Snapshot each trigger-registered env's /triggers/state to the configured object store, plus a
        metadata summary, bounded by _CAPTURE_BUDGET_SECONDS, then record what its executors have spent so far
        (``record_executor_usage``). Never raises."""
        try:
            await asyncio.wait_for(
                self._capture_env_trigger_state(context), timeout=self._CAPTURE_BUDGET_SECONDS)
        except Exception as e:
            detail = (f"capture budget of {self._CAPTURE_BUDGET_SECONDS}s exceeded"
                      if isinstance(e, TimeoutError) else f"{type(e).__name__}: {str(e)[:200]}")
            logger.warning(f"env trigger state capture aborted (continuing): {detail}")
            registered_env_ids = self._registered_env_ids(context)
            for deployed in context.deployed_envs:
                if deployed.env_id not in registered_env_ids:
                    continue
                entries = context.metadata.setdefault("env_trigger_state", {})
                if deployed.env_id not in entries:
                    entries[deployed.env_id] = {
                        "error": detail,
                        "captured_at_utc": datetime.now(timezone.utc).isoformat(),
                        "capture_step_id": self.id,
                    }
        await record_executor_usage(context, context.deployed_envs)

    @staticmethod
    def _registered_env_ids(context: TaskStepContext) -> set[str]:
        registrations = context.metadata.get("env_trigger_registrations") or []
        return {r["env_id"] for r in registrations if isinstance(r, dict) and r.get("env_id")}

    async def _capture_env_trigger_state(self, context: TaskStepContext) -> None:
        from agent_env.env.env import gateway_url_of

        registered_env_ids = self._registered_env_ids(context)
        if not registered_env_ids:
            return
        store = get_config().get_object_store()
        for deployed in context.deployed_envs:
            if deployed.env_id not in registered_env_ids:
                continue
            entry: dict[str, Any] = {
                "captured_at_utc": datetime.now(timezone.utc).isoformat(),
                "capture_step_id": self.id,
            }
            try:
                state = await self._fetch_settled_trigger_state(deployed)
                clock = await self._get_clock_state(deployed)
                # Stamped at the read: the settle poll above can take a minute, which at a high
                # rate is many virtual days of anchor error.
                clock_read_at_utc = datetime.now(timezone.utc).isoformat()
                entry["statuses"] = {t["id"]: t.get("status") for t in state.get("triggers", [])}
                # A recurrence returns to "armed" after every arrival, so only fire_count shows it ran.
                entry["triggers"] = {
                    t["id"]: {k: t.get(k) for k in (
                        "type", "status", "fire_count", "next_mark", "failure_count", "last_failure_at",
                    )}
                    for t in state.get("triggers", [])
                }
                # len(events) alone plateaus at the gateway's log cap.
                dropped = state.get("events_dropped") or 0
                entry["event_count"] = len(state.get("events", [])) + dropped
                entry["events_dropped"] = dropped
                entry["capture_is_final"] = self._capture_is_final(state)
                payload = {
                    "instance_id": context.instance_id,
                    "env_id": deployed.env_id,
                    "gateway_url": gateway_url_of(deployed),
                    "capture_source": "prompt_agent",
                    "captured_at_utc": entry["captured_at_utc"],
                    "clock": clock,
                    "clock_read_at_utc": clock_read_at_utc,
                    "capture_is_final": entry["capture_is_final"],
                    "state": state,
                }
                instance_key = context.instance_id or f"adhoc-{uuid.uuid4().hex[:12]}"
                key = (
                    f"{get_config().get_artifact_key_prefix()}env_trigger_state/"
                    f"instance_id={instance_key}/{deployed.env_id}-{uuid.uuid4().hex[:8]}.json"
                )
                entry["object_url"] = await asyncio.to_thread(
                    store.put, key, json.dumps(payload, indent=2, default=str).encode(),
                    content_type="application/json",
                )
            except Exception as e:
                logger.warning(f"env trigger state capture failed for env '{deployed.env_id}' (continuing): {e}")
                entry["error"] = f"{type(e).__name__}: {str(e)[:200]}"
            context.metadata.setdefault("env_trigger_state", {})[deployed.env_id] = entry

    @staticmethod
    def _is_settling(state: dict) -> bool:
        """Whether a trigger still has fire work outstanding, or a deferred call the gateway clock has reached is still
        to make (it and the triggers it provokes are under way); one not yet due is not waited for.

        An unbounded recurrence is excluded: it re-enters ``firing`` every arrival and never settles."""
        if due_deferred_calls(state):
            return True
        for t in state.get("triggers", []):
            # `pending` too: the queue itself, not a label, so it outlives a status we do not know.
            if t.get("status") not in TRIGGER_IN_FLIGHT_STATUSES and not t.get("pending"):
                continue
            if t.get("waiting"):  # waiting out a delay or its executor's hours, which can outlast the poll
                continue
            when = t.get("when")
            if when is None:
                # Older gateway with no ``when``: a scheduled next arrival is the only tell
                # it's a recurrence.
                if t.get("next_mark"):
                    continue
                return True
            if when.get("type") == "time" and "every" in when and not ("count" in when or "until" in when):
                continue
            return True
        return False

    @staticmethod
    def _capture_is_final(state: dict) -> Optional[bool]:
        """Whether the record can still change after this capture; None when not determinable.

        An older gateway has no ``type``, so an unresolved event-anchored trigger is
        indistinguishable from an action trigger — claiming completeness there would be a false signal.
        A deferred call still to make will change it too, though settling never waits for one."""
        rows = state.get("triggers", [])
        if any("type" not in t for t in rows):
            return None
        if any(c.get("status") == DEFERRED_CALL_PENDING for c in state.get("deferred_calls", [])):
            return False
        return not any(t.get("status") in TRIGGER_IN_FLIGHT_STATUSES or t.get("pending")
                       or (t["type"] == "time" and t.get("status") == "armed") for t in rows)

    async def _fetch_settled_trigger_state(self, deployed, settle_timeout_seconds: float = 60) -> dict:
        """Full /triggers/state, re-polled briefly while a one-shot trigger is mid-``firing``."""
        state = await self._get_trigger_state(deployed)
        deadline = time.monotonic() + settle_timeout_seconds
        while self._is_settling(state) and time.monotonic() < deadline:
            await asyncio.sleep(5)
            state = await self._get_trigger_state(deployed)
        return state

    async def _get_clock_state(self, deployed) -> Optional[dict]:
        """The gateway clock at capture time; None when its card offers no clock state, or it is unreachable."""
        try:
            # Tight: runs inside the shared capture budget, after the settle poll.
            return await deployed.invoke(EXT_CLOCK_URI, "state", timeout=5)
        except Exception as e:
            logger.warning(f"clock state capture failed for env '{deployed.env_id}' (continuing): {e}")
            return None

    async def _get_trigger_state(self, deployed) -> dict:
        last_exc: Optional[Exception] = None
        for attempt in range(3):
            try:
                return await deployed.invoke(EXT_TRIGGERS_URI, "state", timeout=15)
            except Exception as e:
                last_exc = e
                await asyncio.sleep(0.5 * (attempt + 1))
        raise RuntimeError(f"could not read /triggers/state for env '{deployed.env_id}': {last_exc}")


# How a post-turn hook's note reaches a peer user sim: one more text part after the agent's reply.
PEER_NOTE = ("[Only you see this; the assistant doesn't. What you found when you checked its work yourself: {note}]")


class _UserSide:
    """Who answers the agent between turns: agent triggers first, then the LLM user simulator or a human peer."""

    def __init__(self, step: PromptAgentTaskStep, context: TaskStepContext, *, url: Optional[str],
                 user_sim: Optional[DeployedAgent], is_user_sim: bool, conversation_id: str,
                 decide_url: Optional[str], decides_quietly: bool, shareable: set[str],
                 opening_text: str = "", built_in: Optional[_BuiltInUserSim] = None,
                 usage: Optional[StepUsage] = None) -> None:
        self._step = step
        self._built_in = built_in
        self._usage = usage
        self._context = context
        self._url = url
        self._user_sim = user_sim
        self._is_user_sim = is_user_sim
        self._conversation_id = conversation_id
        self._decide_url = decide_url
        self._decides_quietly = decides_quietly
        self._shareable = shareable
        # The conversation as the user-sim gate reads it: (role, text), role "user" or "assistant".
        self._history: list[tuple[str, str]] = [("user", opening_text)] if opening_text else []
        self._gate = step.user_sim_gate if is_user_sim else None
        self._gate_call_config = None
        # Set once a user-sim message fails the gate after its rewrites, with on_fail "fail".
        self.gate_failure: Optional[str] = None
        self._end_after: Optional[str] = None

    def state(self) -> dict:
        """What a checkpoint keeps of the user side between turns."""
        return {"history": [list(entry) for entry in self._history], "end_after": self._end_after,
                "gate_failure": self.gate_failure}

    def restore(self, state: dict) -> None:
        """Back to what ``state`` kept, in a resumed conversation."""
        self._history = [(role, text) for role, text in state.get("history") or []]
        self._end_after = state.get("end_after")
        self.gate_failure = state.get("gate_failure")

    async def ask(self, number: int, solver_message: str, agent_parts: list[dict], note: Optional[str] = None) -> dict:
        """The user side's answer: ``{"message": parts}``, or ``{"end": reason}`` with any closing message to record. A
        user deployed by deploy_user_sim_agent may add ``end_after``: the agent answers the message, then the
        conversation ends for that reason, and every later ask gets that end without asking anyone. ``note`` (from a
        post-turn hook) is shown to an LLM user sim with the reply, as something only it sees, and recorded in
        ``metadata["user_side_notes"]``; a human peer gets none. Nobody sees it either when an agent trigger answers
        the turn, or once ``end_after`` has ended the conversation. It goes with the first message only, never with a
        user-sim gate's rewrite request, and the gate's judge is shown it."""
        self._history.append(("assistant", solver_message or ""))
        answer = await self._answer(number, agent_parts, solver_message, note)
        if "message" in answer and "end" not in answer:
            self._history.append(("user", "\n".join(p.get("text", "") for p in answer["message"]
                                                     if p.get("kind") == "text")))
        return answer

    async def _answer(self, number: int, agent_parts: list[dict], solver_message: str,
                      note: Optional[str] = None) -> dict:
        if self._end_after is not None:
            return {"end": self._end_after}
        if self._decide_url is not None:
            env_triggers = await self._step._read_env_triggers(self._context)
            self._record("env_trigger_snapshots", {"turn": number, "envs": env_triggers})
            resp = await self._step._decide(self._decide_url, number, solver_message, self._conversation_id,
                                            env_triggers, headers=self._user_sim.control_headers)
            self._record("agent_trigger_firings", {"turn": number, "fired": resp.get("fired", [])})
            logger.info(f"Turn {number} agent-trigger decide: fired={resp.get('fired', [])} done={resp.get('done')}")
            answer = _trigger_answer(resp)
            if answer is not None:
                return answer
            # no trigger fired -> fall through to the LLM user-sim for this turn (hybrid)
        if self._built_in is not None:
            if note is not None:  # where the peer path records it too: one place for what the user sim was told
                self._record("user_side_notes", {"turn": number, "note": note})
            answer = await self._built_in.ask(number, _agent_text(solver_message, agent_parts), self._ask_built_in,
                                              note=note)
            keep = note is not None and self._built_in.person.get("preset") == "milestone"
            if keep:
                answer = await self._keep_replying(number, answer)
            if self._gate is not None and "message" in answer:
                async def rewrite_built_in(why: str) -> dict:  # the gate's request alone: the hook's note went once
                    got = await self._built_in.rewrite(number, why, self._ask_built_in)
                    # A rewrite is still a turn with the note in play: a milestone user doesn't leave by no_reply here.
                    return await self._keep_replying(number, got) if keep else got

                answer = await self._gated(number, answer, rewrite_built_in, hook_note=note)
            self._end_after = answer.get("end_after")
            return answer
        return await self._ask_peer(number, agent_parts, note)

    async def _keep_replying(self, number: int, answer: dict) -> dict:
        """A milestone user sim stays in the conversation while a hook's note is in play: a no_reply to a turn that
        carried a note is asked again, up to ``NOTE_REPLY_TRIES`` times, in the same session (each try is listed under
        the read's ``gate_rewrites``). A user sim that still won't reply ends the run as a user-sim error, so verifiers
        skip it and it is redone, rather than grading the agent on a conversation the user abandoned mid-milestone."""
        for _ in range(NOTE_REPLY_TRIES):
            if answer.get("end") != "user_no_reply":
                return answer
            self._record("user_sim_note_retries", {"turn": number})
            answer = await self._built_in.rewrite(number, NOTE_NO_REPLY, self._ask_built_in)
        if answer.get("end") == "user_no_reply":
            self._built_in.error = ("the milestone user sim answered no_reply to a turn that carried a hook's note, "
                                    f"{NOTE_REPLY_TRIES + 1} times")
            return {"end": "user_sim_error"}
        return answer

    async def _ask_built_in(self, text: str) -> dict:
        """One turn of the user sim deploy_user_sim_agent deployed, in this conversation's session: ``{"text",
        "structured"}`` with its trajectory (``UserSimTrajectories.read``), or ``{"text": None, "error"}``."""
        step = self._step
        message_id = uuid.uuid4().hex
        try:
            turn = await send_and_wait(
                self._url, [{"kind": "text", "text": text}],
                agent=self._user_sim if self._user_sim.sandbox_id else None,
                message_id=message_id, context_id=self._conversation_id,
                timeout_seconds=step.user_agent_timeout_seconds, poll_interval_seconds=step.poll_interval_seconds,
            )
        except asyncio.CancelledError:
            self._cut_off()
            raise
        except TimeoutError as e:
            self._cut_off()
            return {"text": None, "error": f"timeout: {e}"}
        self._record_usage(turn.reply)
        if turn.state != TaskState.completed:
            return {"text": None, "error": ended_turn_error(turn.state, turn.reply)}
        term = turn.reply
        raw = next((p["text"] for p in turn.message.get("parts") or [] if p.get("kind") == "text"), term.response_text)
        return {"text": raw, "structured": term.structured_output if isinstance(term.structured_output, dict) else None,
                **await self._built_in.trajectories.read(turn.task_id, message_id, TRAJECTORY_FETCH_SECONDS)}

    async def triggers(self, number: int, solver_message: str) -> Optional[dict]:
        """Agent triggers alone: their answer, recorded as ``ask`` records it, or None, recording nothing."""
        if self._decide_url is None:
            return None
        if not self._decides_quietly:
            raise RuntimeError(f"user agent '{self._step.user_agent_name}' records every agent-trigger decide, so one "
                               "where none fires would reset its once-only triggers; rebuild it on an "
                               "agentenv-framework-protocol whose triggers/v1 decide takes record_unfired")
        env_triggers = await self._step._read_env_triggers(self._context)
        resp = await self._step._decide(self._decide_url, number, solver_message, self._conversation_id, env_triggers,
                                        headers=self._user_sim.control_headers, record_unfired=False)
        logger.info(f"Turn {number} agent-trigger decide: fired={resp.get('fired', [])} done={resp.get('done')}")
        answer = _trigger_answer(resp)
        if answer is not None:
            self._record("env_trigger_snapshots", {"turn": number, "envs": env_triggers})
            self._record("agent_trigger_firings", {"turn": number, "fired": resp.get("fired", [])})
        return answer

    async def _ask_peer(self, number: int, agent_parts: list[dict], note: Optional[str] = None) -> dict:
        answer = await self._send_to_peer(number, agent_parts, note)
        if self._gate is None or "end" in answer:
            return answer

        async def rewrite_peer(why: str) -> dict:  # the gate's request alone: the hook's note went with the first send
            return await self._send_to_peer(number, [{"kind": "text", "text": why}])

        return await self._gated(number, answer, rewrite_peer, hook_note=note)

    async def _gated(self, number: int, answer: dict, ask_rewrite, hook_note: Optional[str] = None) -> dict:
        """Check the user-sim's message; while it fails, ask for a rewrite with ``ask_rewrite(note)``, which returns an
        answer shaped as ``ask``'s, up to the gate's limit (``run_gate``). The judge is shown ``hook_note``, what a
        post-turn hook told the user sim it found, so a message reporting that check reads as the user's."""
        gate = self._gate
        if self._gate_call_config is None and gate.judge_model:  # a judge that can't be set up fails the step
            self._gate_call_config = judge_call_config(gate, self._context.metadata.get("user_overrides", {}))
        latest = {"answer": answer}

        async def rewrite(note: str) -> Optional[str]:
            reply = await ask_rewrite(note)
            latest["answer"] = reply
            return None if "end" in reply else _text_of(reply["message"])

        def on_verdict(attempt: int, text: str, verdict) -> None:
            self._record("user_sim_gate", {"turn": number, "attempt": attempt, "chars": len(text), **verdict.to_dict()})
            if not verdict.passed:
                logger.warning(f"Turn {number}: user-sim message failed the gate (attempt {attempt + 1}/"
                               f"{gate.max_rewrites + 1}): {'; '.join(verdict.reasons())[:300]}")

        outcome = await run_gate(gate, _text_of(answer["message"]), self._history, rewrite,
                                 call_config=self._gate_call_config, on_verdict=on_verdict, user_note=hook_note,
                                 instructions=self._built_in.instructions if self._built_in is not None else None,
                                 on_call=self._judge_call if self._usage is not None else None)
        if not outcome.invalid:
            return latest["answer"]
        self._context.metadata.setdefault("user_sim_invalid", {})[self._step.id] = {
            "turn": number, "reasons": outcome.reasons()}
        if self._built_in is not None:
            self._built_in.withhold()
        if gate.on_fail == "fail":
            self.gate_failure = (f"user-sim message at turn {number} still reads as the assistant's after "
                                 f"{gate.max_rewrites} rewrite(s): {'; '.join(outcome.reasons())[:500]}")
        return {"end": "user_sim_invalid"}

    def _judge_call(self, reply) -> None:
        self._usage.reply(ModelRole.JUDGE, reply)

    async def _send_to_peer(self, number: int, agent_parts: list[dict], note: Optional[str] = None) -> dict:
        step = self._step
        if note is not None and self._is_user_sim:
            # after the reply, so the sim reads it as its own check of the work; the agent never sees this message
            agent_parts = [*agent_parts, {"kind": "text", "text": PEER_NOTE.format(note=note.strip())}]
            self._record("user_side_notes", {"turn": number, "note": note})
        if self._url is None:
            self._url = get_config().get_default_human_a2a_url()
        user_a2a_task_id = uuid.uuid4().hex
        try:
            # A user-sim runs in a sandbox agent-env deployed; a human peer, registered or named by
            # user_a2a_url, has none and reads the store itself.
            user_turn = await send_and_wait(
                self._url, agent_parts,
                agent=self._user_sim if self._is_user_sim and self._user_sim.sandbox_id else None,
                shareable=self._shareable, message_id=user_a2a_task_id, context_id=self._conversation_id,
                timeout_seconds=step.user_agent_timeout_seconds,
                poll_interval_seconds=step.poll_interval_seconds,
            )
        except asyncio.CancelledError:
            self._cut_off()
            raise
        except TimeoutError as e:
            logger.warning(f"user_a2a_url timeout for conversation {self._conversation_id} ({e}); marking abandoned")
            self._cut_off()
            return {"end": "user_timeout"}

        # Counted before the trajectory fetch, so a run cancelled while it waits keeps the turn's spend.
        self._record_usage(user_turn.reply)
        if self._is_user_sim:
            await self._save_user_sim_trajectory(number, user_turn.task_id, user_a2a_task_id)

        if user_turn.state != TaskState.completed:
            logger.info(f"user_a2a_url returned state={user_turn.state}; ending multi-turn")
            return {"end": "user_not_completed"}

        parts = user_turn.message.get("parts") or []
        if not parts:
            logger.warning("user_a2a_url returned no parts; ending multi-turn")
            return {"end": "user_no_parts"}

        if not self._is_user_sim:
            return {"message": parts}
        raw_text = next((p["text"] for p in parts if p.get("kind") == "text"), "")
        try:
            parsed = json.loads(raw_text)
            message_text = parsed["message"]
            done = bool(parsed["done"])
        except (json.JSONDecodeError, KeyError) as e:
            logger.warning(f"user-sim returned malformed output despite output_format ({e}); using raw text as next prompt; raw={raw_text[:200]!r}")
            return {"message": [{"kind": "text", "text": raw_text}]}
        extras = {k: v for k, v in parsed.items() if k not in ("message", "done")}
        if extras:
            self._record("usersim_turn_outputs", {"turn": number, "fields": extras})
        if done:
            logger.info(f"user-sim signaled done=true at turn {number}; ending multi-turn")
            return {"end": "user_done"}
        return {"message": [{"kind": "text", "text": message_text}]}

    async def _save_user_sim_trajectory(self, number: int, user_task_id: str, user_a2a_task_id: str) -> None:
        """Store the user-sim's own trajectory for this answer, when its card serves one, and record where it went.
        Best-effort: a failed fetch is logged and the conversation goes on."""
        card = self._user_sim.a2a_card or {}
        traj_ext = A2AAgent.find_extension(card, A2AAgent.EXT_TRAJECTORY)
        if not traj_ext:
            return
        prefix = self._step._trajectory_prefix().rstrip("/") + "/usersim/"
        try:
            # Bounded like _user_sim_trajectory: the next turn waits on this, and the trace is optional.
            stored = await asyncio.wait_for(
                fetch_native_trajectory(
                    self._url, traj_ext, user_task_id, prefix, user_a2a_task_id,
                    card=card, sandbox_type=self._user_sim.sandbox_type, headers=self._user_sim.control_headers,
                ),
                _USER_SIM_TRAJECTORY_FETCH_SECONDS,
            )
        except Exception as e:
            logger.warning(f"user-sim trajectory fetch at turn {number} failed (continuing): {e}")
            return
        if stored.url is None:
            logger.warning(f"user-sim trajectory fetch at turn {number} returned no trajectory; nothing stored")
            return
        self._record("usersim_trajectories", {"turn": number, "a2a_task_id": user_a2a_task_id, "url": stored.url})

    def _record(self, key: str, entry: dict) -> None:
        self._context.metadata.setdefault(key, {}).setdefault(self._step.id, []).append(entry)

    def _record_usage(self, reply: protocol.TerminalResponse) -> None:
        """A user sim's turn, recorded as it ends; a human peer's has no usage to record."""
        if self._usage is not None:
            self._usage.turn(ModelRole.USER_SIMULATOR, reply)

    def _cut_off(self) -> None:
        """A user sim's turn sent but never answered, its usage unknown; a human peer's has none to record."""
        if self._usage is not None:
            self._usage.cut_off(ModelRole.USER_SIMULATOR)


def _text_of(parts: list[dict]) -> str:
    return "\n".join(p.get("text", "") for p in parts if p.get("kind") == "text")


# A milestone user sim that answers no_reply while a hook's note is in play is asked again this many times.
NOTE_REPLY_TRIES = 2
NOTE_NO_REPLY = ("[Conversation system note, not from the assistant.] The chat isn't over: what you found checking its "
                 "work still needs answering. Reply to the assistant about it, in your own words and no more "
                 "specifically than your note. Answer in JSON: " + user_sim_versions.ANSWER_LINE)


class _BuiltInUserSim:
    """The user deployed by deploy_user_sim_agent, read as always_on reads it, in one sitting: each agent reply is one
    read, done ends the conversation, and there is no phone."""

    def __init__(self, step: PromptAgentTaskStep, context: TaskStepContext, person: dict, opening: Optional[dict],
                 clock_envs: list, trajectories: UserSimTrajectories) -> None:
        self._step = step
        self._context = context
        self.person = person
        self.trajectories = trajectories
        self._you_sent = [opening] if opening else []
        self._clock_envs = clock_envs
        self.history: list[dict] = []
        self._max_replies = person.get("max_replies")
        self.replies = 0
        self.error: Optional[str] = None  # the user sim's error, once a read ended on one
        self.instructions: Optional[str] = None  # its system prompt, as the user-sim gate's judge reads it
        # The last read stored whole: its object key and what was stored, so a rewrite can store what replaced it.
        self._stored: Optional[tuple[str, dict]] = None
        # Each read's summary and what was stored of it, stored again once its user sim calls' copies are.
        self._reads: list[tuple[dict, dict]] = []

    @classmethod
    async def start(cls, step: PromptAgentTaskStep, context: TaskStepContext, record: dict, zone: str,
                    initial_parts: list[dict], clock_envs: list,
                    trajectories: UserSimTrajectories) -> _BuiltInUserSim:
        """The user ``record`` describes, already checked by ``_built_in_user_sim``, in time zone ``zone``."""
        text = _joined_text(initial_parts)
        # What the user attached, as their prompt says: the opening's files, with their descriptions, which
        # _built_in_user_sim checked are the ones this step sends.
        files = attached(step._apply_seed(recorded_opening(record), context.metadata.get("seed", {})))
        opening = ({"at": await _clock_now(step, clock_envs), "text": text, **({"files": files} if files else {})}
                   if text else None)
        person = {**person_of(record), "max_replies": record.get("max_replies"), "time_zone": zone,
                  "opening": opening, "done_ends_run": True}
        sim = cls(step, context, person, opening, clock_envs, trajectories)
        if step.user_sim_gate is not None and step.user_sim_gate.judge_model:
            from agent_env.task_step.task_steps.agent.deploy_user_sim_agent import recorded_instructions
            sim.instructions = recorded_instructions(record, context.metadata.get("seed") or {})
        return sim

    async def ask(self, number: int, reply: str, ask_user_sim, note: Optional[str] = None) -> dict:
        """The user's answer to the agent's ``reply``: ``{"message": parts}``, with ``end_after`` when the agent's answer
        to it ends the conversation, or ``{"end": reason}``. ``note`` goes in the read as ``user_note``: what the user
        found checking the work themselves."""
        now = await _clock_now(self._step, self._clock_envs)
        read = {"time": now, "assistant_messages": [{"at": now, "text": reply}], "phone": [],
                "you_sent": self._you_sent, "done_ends_run": True, **({"user_note": note.strip()} if note else {})}
        self._you_sent = []
        calls: list[dict] = []

        async def ask(text: str) -> dict:
            got = await ask_user_sim(text)
            calls.append(got)
            return got

        ans = await user_sim_versions.answer(user_sim_versions.VERSION, self.person, self.history, read, ask)
        self.history.append({"read": read, "answer": ans})
        error = calls[-1].get("error") if calls else None
        await self._record(number, read, ans, calls, error)
        outcome, said = ans.get("outcome"), (ans.get("message") or "").strip()
        logger.info(f"Turn {number} user sim: outcome={outcome} error={error}")
        if error:
            self.error = error
            return {"end": "user_sim_error"}
        if outcome == "reply" and said:
            self.replies += 1
            if self._max_replies and self.replies >= int(self._max_replies):
                # As in always_on: this last reply is delivered, then the user stops reading.
                logger.info(f"Turn {number} user sim: reply {self.replies} of max_replies {self._max_replies}")
                return {"message": [{"kind": "text", "text": ans["message"]}], "end_after": "user_gave_up"}
            return {"message": [{"kind": "text", "text": ans["message"]}]}
        if outcome == "done" and said:
            return {"message": [{"kind": "text", "text": ans["message"]}], "end_after": "user_done"}
        return {"end": "user_done" if outcome == "done" else "user_no_reply"}

    def state(self) -> dict:
        """What a checkpoint keeps of the user between turns: who they are (with the opening as first sent), what they
        were shown and answered, and their reply count."""
        return {"person": self.person, "history": self.history, "replies": self.replies, "you_sent": self._you_sent,
                "error": self.error}

    def restore(self, state: dict) -> None:
        """Back to what ``state`` kept, in a resumed conversation; the instructions stay those the run recorded."""
        if not state:
            return
        self.person = state.get("person") or self.person
        self._max_replies = self.person.get("max_replies")
        self.history = list(state.get("history") or [])
        self.replies = int(state.get("replies") or 0)
        self._you_sent = list(state.get("you_sent") or [])
        self.error = state.get("error")

    def withhold(self) -> None:
        """The gate held the read's answer back for good (its rewrites failed too): as in always_on, the read's record
        becomes a no_reply with no message, keeping ``first_message`` and ``gate_rewrites``."""
        reads = self._context.metadata.get("user_sim_reads", {}).get(self._step.id) or []
        if reads:
            reads[-1].setdefault("first_message", reads[-1].get("message"))
            reads[-1].update(outcome="no_reply", message="", used=None)

    async def rewrite(self, number: int, note: str, ask_user_sim) -> dict:
        """The user's answer again, after the user-sim gate held its message back with ``note``, in the same session;
        shaped as ``ask``'s. It replaces the held answer in the reply count, so ``max_replies`` holds whichever answer is
        sent. As always_on's does, the read's record holds the answer delivered (``outcome``, ``message``, ``used``,
        ``schema_errors`` are the latest rewrite's), keeps what the user sim first answered as ``first_message``, and
        lists each rewrite under ``gate_rewrites``."""
        got = await ask_user_sim(note)
        ans = user_sim_versions.allowed(self.person, user_sim_versions.parse(
            got["structured"] if isinstance(got.get("structured"), dict) else got.get("text")))
        if ans["schema_errors"] and not got.get("error"):  # as an ordinary answer: one retry in the answer's format
            got = await ask_user_sim(user_sim_versions.retry_line(self.person))
            ans = user_sim_versions.allowed(self.person, user_sim_versions.parse(
                got["structured"] if isinstance(got.get("structured"), dict) else got.get("text")))
        error = got.get("error")
        rewrite = {k: ans.get(k) for k in ("outcome", "message", "used", "schema_errors")}
        rewrite.update(user_sim_error=error, user_sim_trajectory_url=self.trajectories.url(
            got, rewrite, "user_sim_trajectory_url"), user_sim_trajectory=got.get("trajectory"))
        reads = self._context.metadata.get("user_sim_reads", {}).get(self._step.id) or []
        if reads:
            reads[-1].setdefault("first_message", reads[-1].get("message"))
            reads[-1].setdefault("gate_rewrites", []).append(rewrite)
            reads[-1].update({k: v for k, v in rewrite.items() if k in ("outcome", "message", "used", "schema_errors")})
            await self._restore(reads[-1])
        outcome, said = ans.get("outcome"), (ans.get("message") or "").strip()
        if self.history:
            held = self.history[-1]["answer"]
            # ask counted the held answer if it was a reply; count this one in its place.
            held_counted = held.get("outcome") == "reply" and bool((held.get("message") or "").strip())
            self.replies += int(outcome == "reply" and bool(said) and not error) - int(held_counted)
            # What the user is shown later counts this answer as hers: the one that reached the agent.
            self.history[-1]["answer"] = {**held, **ans}
        logger.info(f"Turn {number} user sim rewrite: outcome={outcome} error={error}")
        if error:
            self.error = error
            return {"end": "user_sim_error"}
        if outcome == "reply" and said:
            if self._max_replies and self.replies >= int(self._max_replies):
                logger.info(f"Turn {number} user sim: reply {self.replies} of max_replies {self._max_replies}")
                return {"message": [{"kind": "text", "text": ans["message"]}], "end_after": "user_gave_up"}
            return {"message": [{"kind": "text", "text": ans["message"]}]}
        if outcome == "done" and said:
            return {"message": [{"kind": "text", "text": ans["message"]}], "end_after": "user_done"}
        return {"end": "user_done" if outcome == "done" else "user_no_reply"}

    async def _restore(self, summary: dict) -> None:
        """Store the read again with the answer a rewrite put in its summary, and point the summary's ``object_url`` at
        it, so the stored read, which the user-sim judge reads over the summary, holds the message that reached the
        agent, as always_on's does. The store is write-once: the read as first stored stays at its own key."""
        if self._stored is None or self._stored[1].get("turn") != summary.get("turn"):
            return
        full = self._stored[1]
        full.update({k: summary[k] for k in ("outcome", "message", "used", "schema_errors", "first_message",
                                              "gate_rewrites") if k in summary})
        try:
            key = self._read_key(full["turn"])
            summary["object_url"] = await asyncio.to_thread(
                get_config().get_object_store().put, key, json.dumps(full, indent=1, default=str).encode(),
                content_type="application/json")
            self._stored = (key, full)
        except Exception as e:
            logger.warning(f"prompt_agent '{self._step.id}': could not store user sim read {full['turn']} again: {e}")
            summary["store_error"] = f"{type(e).__name__}: {str(e)[:300]}"

    def _read_key(self, number: int) -> str:
        """A fresh object key for read ``number`` of this step."""
        return (f"{get_config().get_artifact_key_prefix()}prompt_agent_user_sim_reads/"
                f"instance_id={self._context.instance_id or 'adhoc'}/{self._step.id}-{number}-{uuid.uuid4().hex[:8]}.json")

    async def _record(self, number: int, read: dict, ans: dict, calls: list[dict], error: Optional[str]) -> None:
        """Record the read as always_on does: a summary in ``metadata["user_sim_reads"][step_id]``, the whole read (what
        the user sim was shown, and its raw answers) in the object store at the summary's ``object_url``."""
        full = {"turn": number, "read": read, "user_sim_error": error,
                **{k: ans.get(k) for k in ("outcome", "message", "used", "score", "schema_errors", "raw", "input",
                                           "retried", "first_answer")},
                "user_sim_turns": ans.get("turns", len(calls)),
                "user_sim_trajectory_urls": self.trajectories.urls(calls),
                "user_sim_trajectories": [c.get("trajectory") for c in calls]}
        summary = {k: v for k, v in full.items() if k not in ("read", "raw", "input", "first_answer")}
        if ans.get("first_answer"):  # its raw answer is in the stored read
            summary["first_answer"] = {"schema_errors": ans["first_answer"].get("schema_errors")}
        try:
            key = self._read_key(number)
            summary["object_url"] = await asyncio.to_thread(
                get_config().get_object_store().put, key, json.dumps(full, indent=1, default=str).encode(),
                content_type="application/json")
            self._stored = (key, full)
        except Exception as e:
            logger.warning(f"prompt_agent '{self._step.id}': could not store user sim read {number}: {e}")
            summary["store_error"] = f"{type(e).__name__}: {str(e)[:300]}"
        self._reads.append((summary, full))
        self._context.metadata.setdefault("user_sim_reads", {}).setdefault(self._step.id, []).append(summary)

    async def settle(self) -> None:
        """Once the user sim calls' copies are stored, each read stored again with their urls and records, which its
        summary has now; the store is write-once, so the read as first stored stays at its own key."""
        if not await self.trajectories.settle(TRAJECTORY_FETCH_SECONDS):
            return
        for summary, full in self._reads:
            if "object_url" not in summary:
                continue
            try:
                summary["object_url"] = await asyncio.to_thread(
                    get_config().get_object_store().put, self._read_key(full["turn"]),
                    json.dumps(full, indent=1, default=str).encode(), content_type="application/json")
            except Exception as e:
                logger.warning(f"prompt_agent '{self._step.id}': could not store user sim read {full['turn']} with its "
                               f"trajectories: {e}")
                summary["store_error"] = f"{type(e).__name__}: {str(e)[:300]}"


#: How long a trajectory read may take: a native fetch, or the wait at a step's end for the atif/1 copies still going.
TRAJECTORY_FETCH_SECONDS = 120.0
#: How long an agent may take to answer a trajectory prescription, and how often one that can't be reached is tried,
#: the wait growing by this many seconds each time.
_PRESCRIBE_TIMEOUT_SECONDS = 30.0
_PRESCRIBE_ATTEMPTS = 3
_PRESCRIBE_RETRY_SECONDS = 1.0
#: Where each step records the trajectory formats it prescribed and what its agent said it builds.
TRAJECTORY_FORMATS_KEY = "trajectory_formats"


def user_sim_key(step_id: str) -> str:
    """The key, in ``metadata["trajectory_formats"]``, of what step ``step_id`` prescribed to its user sim, beside its
    agent's under ``step_id``."""
    return f"{step_id}/user_sim"


def prescribed_formats(context: TaskStepContext) -> tuple[str, ...]:
    """The trajectory formats beside native the run prescribes to each agent whose trajectory it reads: its
    ``user_overrides.trajectory_formats``, else ``[trajectories] formats``; none means native only."""
    formats = context.metadata.get("user_overrides", {}).get("trajectory_formats")
    if formats is None:
        return get_config().get_trajectory_formats()
    if not isinstance(formats, list) or not all(isinstance(format, str) for format in formats):
        raise StepContextError(f"user_overrides.trajectory_formats must be a list of format names, got {formats!r}")
    return tuple(formats)


async def prescribe_formats(context: TaskStepContext, step_id: str, agent: DeployedAgent, a2a_url: str, *,
                            formats: tuple[str, ...] | None = None) -> None:
    """Have the agent build ``formats``, by default the run's (``prescribed_formats``), beside native for the
    conversations it starts from now on, when its card offers the trajectory extension's ``prescribe``; an agent whose
    SDK predates it builds what it always has. What was prescribed and what the agent builds go into
    ``metadata["trajectory_formats"][step_id]``, and a prescribed format the agent can't build is warned of.

    A connection error is retried; after a failure the agent builds what it was last prescribed, native only unless an
    earlier step prescribed more, and the run goes on: a turn whose prescribed copy the agent didn't build has its
    native trajectory read in its place."""
    formats = prescribed_formats(context) if formats is None else formats
    extension = A2AAgent.find_extension(agent.a2a_card or {}, A2AAgent.EXT_TRAJECTORY)
    method, path = A2AAgent.operation(extension, "prescribe")
    offered = TrajectoryFormats.of(extension).formats
    record: dict[str, Any] = {"agent": agent.agent_name, "prescribed": list(formats), "built": None}
    context.metadata.setdefault(TRAJECTORY_FORMATS_KEY, {})[step_id] = record
    unbuildable = [format for format in formats if format not in offered]
    if unbuildable:
        logger.warning(f"agent '{agent.agent_name}' can't build {unbuildable}, which the run prescribes: it builds "
                       f"{list(offered) if offered else 'only its native trajectory'}")
    if method is None or path is None:
        return
    wanted = [format for format in formats if format in offered]
    for attempt in range(1, _PRESCRIBE_ATTEMPTS + 1):
        try:
            async with httpx.AsyncClient() as client:
                response = await client.post(a2a_url + path, json={"formats": wanted}, headers=agent.control_headers,
                                             timeout=_PRESCRIBE_TIMEOUT_SECONDS)
            protocol.raise_for_extension_status(response, operation="trajectory prescribe")
            record["built"] = response.json()["formats"]
            return
        except httpx.TransportError as e:
            if attempt < _PRESCRIBE_ATTEMPTS:
                await asyncio.sleep(_PRESCRIBE_RETRY_SECONDS * attempt)
                continue
            failure: Exception = e
        except (httpx.HTTPError, ValueError, KeyError) as e:
            failure = e
        record["error"] = f"{type(failure).__name__}: {failure}"
        logger.warning(f"agent '{agent.agent_name}': prescribing trajectory formats {wanted} failed, so it builds what "
                       f"it was last prescribed (continuing): {failure}")
        return


async def resend_tool_settings(agent: DeployedAgent, url: str) -> None:
    """Send ``agent`` its own-tool and peer-tools settings again, as deploy_agent stamped them on its card, for a user
    sim whose model and prompt deploy_user_sim_agent already set; nothing when it has none, or its card takes neither."""
    card = agent.a2a_card or {}
    negotiated = A2AAgent.negotiate_agent_config(card, A2AAgent.tool_settings(card))
    if negotiated:
        await protocol.post_agent_config(url + negotiated.endpoint, negotiated.fields, headers=agent.control_headers)


class StoredTrajectory(NamedTuple):
    """Where a turn's native trajectory was stored, None when the agent returned none, and the format its answer
    named, None when it named none."""

    url: str | None = None
    format: str | None = None


async def fetch_native_trajectory(
    a2a_url: str, traj_ext: dict, a2a_server_task_id: str, trajectory_output_prefix: str, target_a2a_task_id: str,
    *, sandbox_type: str | None, headers: Mapping[str, str], card: dict | None = None,
) -> StoredTrajectory:
    """A turn's native trajectory, read by ``a2a_server_task_id`` and stored under ``target_a2a_task_id``. A card that
    offers formats is asked for its native one by name, so a run that prescribes none reads native whatever the card's
    default; one that offers none gets the read it always has."""
    get_method, get_path = A2AAgent.operation(traj_ext, "get")
    store = transfer_store(get_config().get_object_store(), a2a_url, card, sandbox_type=sandbox_type)
    mode = trajectory_mode(get_method, store, by="task_id", sandbox_type=sandbox_type)
    if mode is None:
        raise RuntimeError(
            "Agent advertises no trajectory get form this object store can serve"
        )
    # Fetched by a2a_server_task_id, the id the A2A server produced; stored under
    # target_a2a_task_id, the client message id persisted on the conversation as
    # a2a_task_id, so the FE can resolve it.
    upload = None
    if mode == "objects":
        upload = await asyncio.to_thread(
            TrajectoryUpload.to,
            store, trajectory_object_url(trajectory_output_prefix, name=target_a2a_task_id, store=store),
        )
    fetched = await fetch_trajectory(a2a_url + get_path, {"task_id": a2a_server_task_id}, upload=upload, store=store,
                                     headers=headers, format=TrajectoryFormats.of(traj_ext).native)
    url = await asyncio.to_thread(store_trajectory, fetched, trajectory_output_prefix, name=target_a2a_task_id)
    return StoredTrajectory(url, fetched.format)


class UserSimTrajectories:
    """A step's user sim trajectories, one per call to the user sim, each with its record (``TurnTrajectory``). When the
    run prescribes atif/1 to a user sim that offers it, a call's trajectory is its conversation's atif/1 copy, read off
    the path to the agent's next message into the run's folder for the user sim (``AtifCopies``), its url put where
    the step recorded it by ``settle``; otherwise its native one is read once the call ends, into ``user_sim/`` under
    the step's ``prefix``, which a local store's url gives without its trailing slash."""

    def __init__(self, context: TaskStepContext, agent: DeployedAgent, a2a_url: str, prefix: Optional[str]) -> None:
        self._agent, self._a2a_url = agent, a2a_url
        self._prefix = f"{prefix.rstrip('/')}/user_sim/" if prefix else None
        self._extension = A2AAgent.find_extension(agent.a2a_card or {}, A2AAgent.EXT_TRAJECTORY)
        self._copies = AtifCopies(context, agent, a2a_url, self._extension,
                                  prescribed=ATIF_FORMAT in prescribed_formats(context))
        self._calls = 0
        self._fills: list[tuple[int, Any, Any]] = []

    async def read(self, task_id: str, message_id: str, fetch_seconds: float) -> dict:
        """The trajectory of a call, its ended A2A task ``task_id``, stored under ``message_id``: the call's
        ``trajectory_url`` and ``trajectory`` record, and for a copied call, whose url ``settle`` fills in, its
        ``trajectory_call``. A native read gets ``fetch_seconds``."""
        index, self._calls = self._calls, self._calls + 1
        record = TurnTrajectory(format=None, atif=None)
        self._copies.turn(index, task_id, message_id, record, native=functools.partial(self._native, task_id,
                                                                                       message_id))
        if self._copies.replaces_native:
            return {"trajectory_url": None, "trajectory": record, "trajectory_call": index}
        url = None
        try:
            url, record["format"] = await asyncio.wait_for(self._native(task_id, message_id), max(0.0, fetch_seconds))
        except Exception as e:
            logger.warning(f"user sim '{self._agent.agent_name}': trajectory fetch failed (continuing): {e}")
        return {"trajectory_url": url, "trajectory": record}

    def url(self, call: dict, into: Any, at: Any) -> Optional[str]:
        """``call``'s url, for ``into[at]``, where ``settle`` puts a copied call's."""
        if "trajectory_call" in call:
            self._fills.append((call["trajectory_call"], into, at))
        return call.get("trajectory_url")

    def urls(self, calls: list[dict]) -> list[Optional[str]]:
        """The calls' urls, in a list ``settle`` fills in for the copied ones."""
        urls: list[Optional[str]] = [None] * len(calls)
        for at, call in enumerate(calls):
            urls[at] = self.url(call, urls, at)
        return urls

    async def settle(self, timeout: float) -> bool:
        """Put each copied call's url where its step recorded it, once its copy is stored: the copies still going get
        ``timeout`` more, and one still going then has none. Whether any url was put."""
        urls = await self._copies.join(timeout=max(0.0, timeout))
        for index, into, at in self._fills:
            into[at] = urls.get(index)
        return bool(self._fills)

    @property
    def replaces_native(self) -> bool:
        """Whether each call's trajectory is its atif/1 copy, read once the call ends but stored only by ``settle``."""
        return self._copies.replaces_native

    def cancel(self) -> None:
        self._copies.cancel()

    async def _native(self, task_id: str, message_id: str) -> StoredTrajectory:
        if not self._extension or not self._prefix:
            return StoredTrajectory()
        return await fetch_native_trajectory(
            self._a2a_url, self._extension, task_id, self._prefix, message_id, card=self._agent.a2a_card or {},
            sandbox_type=self._agent.sandbox_type, headers=self._agent.control_headers)


def _agent_text(solver_message: str, agent_parts: Optional[list[dict]]) -> str:
    """Every text part the agent sent, joined, not only the last one solver_message keeps."""
    return _joined_text(agent_parts or []) or solver_message


def _files(parts: list[dict]) -> list[dict]:
    """The file parts' files, in order, as the match check on the user's opening compares them."""
    return [p.get("file") or {} for p in parts if p.get("kind") == "file"]


def _described(files: list[dict]) -> str:
    """Files named for an error: each one's name, address and type, or its size when it is sent inline."""
    def one(f: dict) -> str:
        where = f.get("uri") or (f"{len(f['bytes'])} bytes inline" if isinstance(f.get("bytes"), str) else "?")
        return " ".join(x for x in (f.get("name"), f"<{where}>", f.get("mimeType") or f.get("mime_type")) if x)
    return "; ".join(map(one, files)) or "none"


def _joined_text(parts: list[dict]) -> Optional[str]:
    """The prompt's text parts joined, as always_on reads them; None when there are none."""
    return "\n".join(p.get("text", "") for p in parts if p.get("kind") == "text") or None


async def _clock_now(step: PromptAgentTaskStep, clock_envs: list) -> str:
    """The task clock's time when one is armed (the earliest, as always_on reads it), else now; RFC 3339 UTC."""
    clocks = (await step._env_clock(clock_envs)).get("env_clock") or []
    return iso(min((utc(c["virtual_time"]) for c in clocks), default=datetime.now(timezone.utc)))


def _trigger_answer(resp: dict) -> Optional[dict]:
    """An agent-trigger decide's answer: it ended the conversation, it speaks for the user, or None when none fired."""
    if bool(resp.get("done")):
        return {"end": "agent_trigger_done", "message": resp.get("parts") or []}
    if resp.get("fired"):
        return {"message": resp.get("parts") or []}
    return None


def is_prompt_step(step: Any) -> bool:
    """Whether ``step`` prompts an agent: a prompt_agent step or a subclass of one, such as always_on. A step dict, or
    anything else with a ``type``, is looked up by that type in the step registry."""
    if isinstance(step, PromptAgentTaskStep):
        return True
    from agent_env.task_step.registry import get_task_step_registry  # its built-ins import this module

    kind = step.get("type") if isinstance(step, dict) else getattr(step, "type", None)
    cls = get_task_step_registry().get(kind) if isinstance(kind, str) else None
    return isinstance(cls, type) and issubclass(cls, PromptAgentTaskStep)


def user_sim_agents(steps: Any) -> set[str]:
    """The agents a task's prompting steps talk to as their user: an always_on step's ``user_sim``, a prompt_agent
    step's ``user_agent_name`` (its default when unset). ``steps`` are steps or step dicts; a name that isn't a string
    names no agent."""
    return {name for step in steps if is_prompt_step(step)
            if isinstance(name := _field(step, "user_sim") or _field(step, "user_agent_name")
                          or PromptAgentTaskStep.DEFAULT_USER_AGENT_NAME, str)}


def solver_agents(steps: Any) -> set[str]:
    """The agents a task's prompting steps talk to as the agent under test, not as its user (``user_sim_agents``): the
    solver's. ``steps`` are steps or step dicts; a name that isn't a string names no agent."""
    prompted = {name for step in steps if is_prompt_step(step) if isinstance(name := agent_name_of(step), str)}
    return prompted - user_sim_agents(steps)


def agent_name_of(step: Any) -> Any:
    """The agent ``step``, a step or a step dict, names: its ``agent_name``, else the default agent's name."""
    return _field(step, "agent_name") or PromptAgentTaskStep.DEFAULT_AGENT_NAME


def _field(step: Any, name: str) -> Any:
    return step.get(name) if isinstance(step, dict) else getattr(step, name, None)
