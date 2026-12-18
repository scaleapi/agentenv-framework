"""Context dataclass for task step execution."""

from __future__ import annotations

import contextlib
import dataclasses
import re
from collections.abc import Callable
from contextvars import ContextVar
from dataclasses import dataclass, field
from typing import Any, Literal, NamedTuple, NotRequired, Optional, TypedDict, TypeVar

from agentenv_protocol import client as protocol_v1

from agent_env.config.loader import ENV_REF_PREFIX, SECRET_REF_PREFIX
from agent_env.env.env import DeployedEnv
from agent_env.providers.sandbox_providers.local_docker.provider import LocalSandbox, host_url_for
from agent_env.providers.sandbox_providers.sandbox_provider import reachable_url
from agent_env.task_step.scrub import ScrubRegistry

_T = TypeVar("_T")
HEARTBEAT_KEY = "_heartbeat_fn"
# The attempt epoch the step running in this task was dispatched under, which ``Task.run`` sets for it; None for a
# step run outside it.
ATTEMPT_EPOCH: ContextVar[int | None] = ContextVar("agentenv_attempt_epoch", default=None)
# Which try of the step running in this task this is, for a runner that runs a step again under the same attempt epoch,
# as a durable-execution retry of the step does; None under ``Task.run``, whose retries each take an epoch of their own.
STEP_TRY: ContextVar[int | None] = ContextVar("agentenv_step_try", default=None)
# context.metadata[ENTITY_IDS_KEY]: the run's task's Task.entity_ids, set by Task.run.
ENTITY_IDS_KEY = "entity_ids"
# The context.metadata keys whose entries name a deployed env by its id, each with the index of the path segment that
# names it: env_skills is keyed by agent name, then env id.
ENV_KEYED_METADATA = {"env_trigger_state": 1, "env_changes": 1, "env_trajectory": 1, "live_websites": 1,
                      "server_fault_logs": 1, "env_skills": 2}


def run_entity_id(metadata: dict, entity_id: str) -> str:
    """The id the run's task gave the entity it names as ``entity_id`` (``Task.entity_ids``), else ``entity_id``."""
    return (metadata.get(ENTITY_IDS_KEY) or {}).get(entity_id, entity_id)


def context_path_segments(path: Any) -> list[str] | None:
    """The keys and list indexes a path into a run's context walks, or None when ``path`` isn't one. A segment is
    letters, digits, ``_`` and ``-`` after a ``.``, or any id in brackets: ``env_trigger_state[@local/x/crm].statuses``."""
    if not isinstance(path, str) or not _CONTEXT_PATH.fullmatch(path):
        return None
    return [plain or bracketed for plain, bracketed in _CONTEXT_PATH_SEGMENT.findall(path)]


def context_path(segments: list[str]) -> str:
    """The path into a run's context that walks ``segments``: each that a dotted path can't hold in brackets."""
    return "".join(_path_segment(segment, first=i == 0) for i, segment in enumerate(segments))


def renamed_context_path(path: str, rename: Callable[[str], str | None]) -> str:
    """``path`` with each segment ``rename`` gives another id for naming that id; ``path`` itself when it isn't a path
    into a run's context or ``rename`` renames none of its segments."""
    segments = context_path_segments(path) or []
    renamed = [rename(segment) or segment for segment in segments]
    return path if renamed == segments else context_path(renamed)


class StepContextError(RuntimeError):
    """The run's context can't satisfy a step: something the step needs from an earlier step is missing, or
    something it would create is already there. Running the step again on the same context fails the same
    way, so a runner should not retry it."""


class VerifierNotPassingError(RuntimeError):
    """A verifier set to fail its task when its verdict isn't passing recorded one that isn't. Grading the same run
    again could pass it, so a runner should not retry it."""


# The A2A error_type of a turn that couldn't happen for a reason that isn't the agent's, which agent-env may retry.
INFRA_ERROR = "infra_error"


class AgentTurnInfraError(RuntimeError):
    """An agent turn failed for an infrastructure reason (its agent said ``infra_error``, or stopped answering), so the
    run says nothing about the agent: its step fails once the run is recorded, and a ``retry_config`` can redo it."""

_REDACTED_KEYS = {
    "litellm_api_key", "judge_litellm_api_key", "usersim_api_key", "remote_tokens", "cf_access_client_secret",
    "model_headers", HEARTBEAT_KEY,
}


# The redacted keys, the per-deploy control tokens, and the capability URLs that reach past an env's front door: a
# sandbox port, a VNC session or a staged store.
_CREDENTIAL_KEYS = frozenset(_REDACTED_KEYS | {
    "control_token", "vnc_url", "tunnel_urls", "staging_url", "db_web_url", "db_mcp_url", "egress_proxy"})


def credential_key(key: str) -> bool:
    """Whether ``key`` names a credential agent-env handed out in the run, wherever it appears. Unlike storage, which
    keeps a bare reference to a redacted secret, what shows a run's values to a model withholds it whatever it holds."""
    return key in _CREDENTIAL_KEYS


def redacted_key(key: str) -> bool:
    """Whether ``key`` names a secret kept out of storage, as a run's API key: a bare reference to one is kept, naming
    which secret a run used rather than what it ran."""
    return key in _REDACTED_KEYS


def _is_redacted(key: str, value: Any) -> bool:
    """Whether ``key`` holds a secret kept out of storage. A bare ``env:`` / ``secret:`` reference names one rather
    than holding it, so it is kept; one with a ``?default`` may carry the secret itself, so it is not."""
    return key in _REDACTED_KEYS and not (
        isinstance(value, str) and value.startswith((ENV_REF_PREFIX, SECRET_REF_PREFIX)) and "?" not in value
    )


def _holds_redacted_key(value: Any) -> bool:
    """Whether ``value`` carries a ``_REDACTED_KEYS`` entry at any depth."""
    return isinstance(value, dict) and any(
        k in _REDACTED_KEYS or _holds_redacted_key(v) for k, v in value.items()
    )


def regraft_redacted_keys(source: dict, target: dict) -> None:
    """Copy every ``_REDACTED_KEYS`` value in ``source`` into ``target`` in place; the inverse
    of ``strip_redacted_keys`` for a context rebuilt from a stored document."""
    for k, v in source.items():
        if k in _REDACTED_KEYS:
            target[k] = v
        elif isinstance(v, dict):
            child = target.get(k)
            if not isinstance(child, dict):
                # A secrets-only parent leaves nothing to rebuild from, so recreate it —
                # but never over a value the rebuild did write.
                if target.get(k) is not None or not _holds_redacted_key(v):
                    continue
                child = target[k] = {}
            regraft_redacted_keys(v, child)


def strip_redacted_keys(value: Any) -> Any:
    """Recursively strip `_REDACTED_KEYS` from any nested dicts in `value`.

    The single source of truth for every record that keeps a run's values: `to_safe_dict` (full-blob writes via
    `record_task_failure`), the path-level diff in `context_ops`, the run index and the eval instance store, so
    secrets never reach a store whichever code path persists them.
    """
    if isinstance(value, dict):
        return {k: strip_redacted_keys(v) for k, v in value.items() if not _is_redacted(k, v)}
    if isinstance(value, list):
        return [strip_redacted_keys(v) for v in value]
    return value


@dataclass
class DeployedAgent:
    agent_name: str
    api_url: str
    sandbox_id: str | None = None
    sandbox_type: str | None = None
    a2a_url: str | None = None
    a2a_card: dict | None = None
    instance_id: str | None = None
    role: str | None = None
    network_policy: dict | None = None
    # Installed straight onto the sandbox host (install_agent host mode), not into a container.
    on_host: bool = False
    # The container install_agent put it in, as the sandbox's host names it; none for a host install or a deploy.
    installed_container: str | None = None
    # The envs deploy_agent registered with it, by id.
    env_ids: list[str] = field(default_factory=list)
    # Per env id, the deploy_env step whose deployment deploy_agent bound it to; an env it isn't in binds it to none.
    env_bindings: dict[str, str | None] = field(default_factory=dict)
    # The token its extension routes take, from the deploy that started it; None for an agent agent-env didn't start.
    control_token: str | None = None
    # The host (and port) of the model endpoint it was given, as configured, before a sandbox's rewrite to reach it
    # (localhost to host.docker.internal), so one endpoint has one name; never a key or a URL's userinfo. None when
    # unknown.
    model_endpoint_host: str | None = None
    # deploy_agent's egress_proxy: the proxy's host and the SHA-256 of the CA the agent was given, if any.
    egress_proxy: dict | None = None

    @classmethod
    def from_dict(cls, data: dict) -> DeployedAgent:
        return cls(
            agent_name=data["agent_name"],
            api_url=data["api_url"],
            sandbox_id=data.get("sandbox_id"),
            sandbox_type=data.get("sandbox_type"),
            a2a_url=data.get("a2a_url"),
            a2a_card=data.get("a2a_card"),
            instance_id=data.get("instance_id"),
            role=data.get("role"),
            network_policy=data.get("network_policy"),
            on_host=bool(data.get("on_host", False)),
            installed_container=data.get("installed_container"),
            env_ids=list(data.get("env_ids") or []),
            env_bindings=dict(data.get("env_bindings") or {}),
            control_token=data.get("control_token"),
            model_endpoint_host=data.get("model_endpoint_host"),
            egress_proxy=data.get("egress_proxy"),
        )

    @property
    def control_headers(self) -> dict[str, str]:
        return protocol_v1.control_token_headers(self.control_token)

    def url_for(self, sandbox_type: str | None, *, on_host: bool = False) -> str:
        """This agent's A2A URL as an agent on ``sandbox_type`` reaches it, in a container there or, ``on_host``, on
        the sandbox's host. A local sandbox's host is this machine, which reaches the URL as it is. An agent outside
        our sandboxes, a human say, is at a URL this machine reaches."""
        url = self.a2a_url or self.api_url
        if on_host and sandbox_type == LocalSandbox.type:
            return url
        if not self.sandbox_id:
            return host_url_for(url, sandbox_type)
        return reachable_url(url, from_sandbox_type=self.sandbox_type, to_sandbox_type=sandbox_type)


@dataclass
class DeployedSandbox:
    sandbox_name: str
    sandbox_id: str
    sandbox_mode: str
    sandbox_type: str | None = None
    tunnel_urls: dict[str, str] | None = None
    vnc_url: str | None = None
    instance_id: str | None = None
    created_at_utc: str | None = None
    expires_at_utc: str | None = None
    network_policy: dict | None = None

    @classmethod
    def from_dict(cls, data: dict) -> DeployedSandbox:
        return cls(
            sandbox_name=data["sandbox_name"],
            sandbox_id=data["sandbox_id"],
            sandbox_mode=data["sandbox_mode"],
            sandbox_type=data.get("sandbox_type"),
            tunnel_urls=data.get("tunnel_urls"),
            vnc_url=data.get("vnc_url"),
            instance_id=data.get("instance_id"),
            created_at_utc=data.get("created_at_utc"),
            expires_at_utc=data.get("expires_at_utc"),
            network_policy=data.get("network_policy"),
        )


def dual_keyed(legacy: str, neutral: str, value: Any) -> dict[str, Any]:
    """A renamed run-context key under both its names: readers on older versions read the legacy one."""
    return {legacy: value, neutral: value}


def read_dual_keyed(data: dict[str, Any], legacy: str, neutral: str) -> Any:
    """A renamed run-context key, legacy name first while both are written: a raw-doc writer that knows only the
    legacy name leaves the neutral one stale. A legacy key holding None falls through to the neutral one."""
    value = data.get(legacy)
    return value if value is not None else data.get(neutral)


# The ``user_overrides`` that say which sandbox provider a run's envs, agents and sandboxes run on.
SANDBOX_OVERRIDE_KEYS = ("env_sandbox", "agent_sandbox", "sandbox")


def sandbox_overrides(sandbox: str) -> dict[str, str]:
    """The ``user_overrides`` that deploy a run's envs, agents, sandboxes and judge on ``sandbox``, as
    ``agent-env run --sandbox`` sets them."""
    return {key: sandbox for key in SANDBOX_OVERRIDE_KEYS}


# (legacy, neutral) keys of the PromptResponse fields that were renamed. Stored documents and raw-doc readers use the
# legacy keys, so to_dict writes each beside its neutral one and from_dict reads either.
_PROMPT_RESPONSE_LEGACY_KEYS = (
    ("agent_trajectory_s3_uri", "agent_trajectory_object_url"),
    ("agent_trajectory_s3_prefix", "agent_trajectory_object_prefix"),
    ("target_agent_per_turn_trajectory_s3_uris", "target_agent_per_turn_trajectory_object_urls"),
)


AtifStatus = Literal["valid", "invalid", "newer", "unavailable"]


class AtifRecord(TypedDict):
    """A turn's atif/1 copy: the stored document, the turn's A2A task in it and the step it reached at that turn (each
    turn's copy is a prefix of the next), how it checked (``valid``, ``invalid`` with the rules it broke, ``newer`` than
    this worker reads as a producer's, or ``unavailable`` with why in ``reason``), the versions that made and checked
    it, and the turn's aux log and turn context."""

    url: Optional[str]
    task_id: Optional[str]
    through_step: Optional[int]
    status: AtifStatus
    rules: list[str]
    reason: Optional[str]
    validator_version: Optional[str]
    adapter_version: Optional[str]
    aux_url: Optional[str]
    turn_context_url: Optional[str]


class AtifAgentCopies(TypedDict):
    """One agent's atif/1 copies in a run: the folder they're stored in, and the trajectory id of each session's (A2A
    context's) latest document, which a restart's next document is linked from."""

    folder: str
    sessions: dict[str, str]


class AtifCopiesMetadata(TypedDict):
    """``metadata["atif_copies"]``: the id a run's atif/1 folders are named by (its instance id, else one made for
    it), and each agent's copies."""

    run: str
    agents: dict[str, AtifAgentCopies]


class TurnTrajectory(TypedDict):
    """What a turn's trajectory reads left, beside its url in the per-turn list: the format of the trajectory stored at
    that url, as its answer named it (None from an agent that names none), and its atif/1 copy, None when the run
    doesn't prescribe atif/1. In a run that prescribes atif/1 to an agent that offers it, the url is the copy's
    document and the format ``atif/1``; a turn whose copy couldn't be had, or whose copy's media didn't all arrive, has
    its native trajectory there instead. An always_on step's turn also says which it is, since its per-turn lists hold
    a wake's nudge turn beside the wakes and turn k need not be wake k: ``wake``, the wake it is part of, and ``nudge``,
    True for the short turn the step gives a wake that ended on closing text alone. Other steps' turns have neither."""

    format: Optional[str]
    atif: Optional[AtifRecord]
    wake: NotRequired[int]
    nudge: NotRequired[bool]


def turn_trajectories(records: Optional[list[dict[str, Any]]]) -> Optional[list[TurnTrajectory]]:
    """Stored per-turn records as TurnTrajectory, an older record's ``native_format`` read as its format, and an
    always_on turn's ``wake`` and ``nudge`` kept when it has them."""
    if records is None:
        return None
    return [TurnTrajectory(format=record.get("format", record.get("native_format")), atif=record.get("atif"),
                           **{key: record[key] for key in ("wake", "nudge") if key in record})
            for record in records]


class TurnTrajectoryUrl(NamedTuple):
    """One of a response's distinct trajectories: the 1-based turn of its per-turn list it is the trajectory of, and
    its url. A url several turns stored is the last such turn's, since an atif/1 document is rewritten each turn and so
    holds that turn's copy. ``turn`` is None for a response url the list lacks."""

    turn: Optional[int]
    url: str


@dataclass
class PromptResponse:
    prompt_id: str
    response: str
    prompt_text: str | None = None
    agent_trajectory_file_path: str | None = None
    # A None entry means "identical to prompt_text" — the first turn of a
    # prompt-mode step is not stored twice.
    source_agent_per_turn_prompt_parts: list[list[dict] | None] | None = None
    tool_call_count: int | None = None
    model: str | None = None
    error_type: str | None = None
    error_code: str | None = None
    error_message: str | None = None
    agent_session_id: str = ""
    a2a_context_id: str | None = None
    agent_name: str | None = None
    step_id: str | None = None
    structured_output: Any = None
    # The last AVAILABLE trajectory only: the last turn's unless its upload failed, then the latest earlier turn's that
    # stored one. On a step of several turns (a multi-turn prompt_agent step, an always_on step) that is one turn's
    # alone: each turn's is in ``target_agent_per_turn_trajectory_object_urls``, and
    # ``distinct_trajectory_object_urls()`` reads the whole run.
    agent_trajectory_object_url: str | None = None
    agent_trajectory_object_prefix: str | None = None
    # One trajectory per turn, in turn order, None for a turn that stored none: a prompt_agent step's turns, or an
    # always_on step's wakes with their nudges.
    target_agent_per_turn_trajectory_object_urls: list[str | None] | None = None
    # The step's usage, one entry per role that ran turns in it (``task_step.usage``); None before it was recorded.
    usage: list[dict] | None = None
    # Each turn's ``TurnTrajectory``, beside ``target_agent_per_turn_trajectory_object_urls``.
    target_agent_per_turn_trajectories: list[TurnTrajectory] | None = None

    def distinct_trajectory_object_urls(self) -> list[TurnTrajectoryUrl]:
        """The whole run's distinct trajectories in turn order, each with its turn: turns that stored none are skipped,
        a url several turns stored (an atif/1 run's turns share one document) is listed once, at the last such turn,
        then ``agent_trajectory_object_url`` (the last available trajectory alone), with no turn, when the list lacks
        it. A response with no per-turn list has just that one. The explorer's ``runTrajectoryUrls`` reads the same."""
        last_turn = {url: turn for turn, url in enumerate(self.target_agent_per_turn_trajectory_object_urls or [], 1)
                     if url}
        urls = [TurnTrajectoryUrl(turn, url) for url, turn in sorted(last_turn.items(), key=lambda item: item[1])]
        if self.agent_trajectory_object_url and self.agent_trajectory_object_url not in last_turn:
            urls.append(TurnTrajectoryUrl(None, self.agent_trajectory_object_url))
        return urls

    def to_dict(self) -> dict[str, Any]:
        """The stored form: every field, plus the legacy key of each renamed one."""
        data = dataclasses.asdict(self)
        for legacy, neutral in _PROMPT_RESPONSE_LEGACY_KEYS:
            value = data[neutral]
            data[legacy] = list(value) if isinstance(value, list) else value
        return data

    @classmethod
    def from_dict(cls, data: dict) -> PromptResponse:
        return cls(
            prompt_id=data["prompt_id"],
            response=data["response"],
            prompt_text=data.get("prompt_text"),
            agent_trajectory_object_url=read_dual_keyed(data, "agent_trajectory_s3_uri", "agent_trajectory_object_url"),
            agent_trajectory_object_prefix=read_dual_keyed(
                data, "agent_trajectory_s3_prefix", "agent_trajectory_object_prefix"
            ),
            agent_trajectory_file_path=data.get("agent_trajectory_file_path"),
            target_agent_per_turn_trajectory_object_urls=read_dual_keyed(
                data, "target_agent_per_turn_trajectory_s3_uris", "target_agent_per_turn_trajectory_object_urls"
            ),
            source_agent_per_turn_prompt_parts=data.get("source_agent_per_turn_prompt_parts"),
            tool_call_count=data.get("tool_call_count"),
            model=data.get("model"),
            error_type=data.get("error_type"),
            error_code=data.get("error_code"),
            error_message=data.get("error_message"),
            agent_session_id=data.get("agent_session_id", ""),
            a2a_context_id=data.get("a2a_context_id"),
            agent_name=data.get("agent_name"),
            step_id=data.get("step_id"),
            structured_output=data.get("structured_output"),
            usage=data.get("usage"),
            target_agent_per_turn_trajectories=turn_trajectories(data.get("target_agent_per_turn_trajectories")),
        )


@dataclass
class TaskStepContext:
    deployed_envs: list[DeployedEnv] = field(default_factory=list)
    deployed_agents: list[DeployedAgent] = field(default_factory=list)
    deployed_sandboxes: list[DeployedSandbox] = field(default_factory=list)
    prompt_responses: list[PromptResponse] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)
    agent_model: str | None = None
    default_agent_model: str | None = None
    agent_artifact_id: str | None = None
    agent_harness: str | None = None
    instance_id: str | None = None

    def __post_init__(self) -> None:
        self._scrub_registry = ScrubRegistry()

    @property
    def scrub_registry(self) -> ScrubRegistry:
        """The values this run keeps out of what it records, which no field holds, so nothing stores them."""
        return self._scrub_registry

    def scrub(self, value: _T) -> _T:
        """``value`` with the run's scrubbed values redacted (``ScrubRegistry``)."""
        return self._scrub_registry.scrub(value)

    def to_dict(self) -> dict[str, Any]:
        """The stored form: ``asdict``, with each prompt response's legacy keys (``PromptResponse.to_dict``)."""
        d = dataclasses.asdict(dataclasses.replace(self, prompt_responses=[]))
        d["prompt_responses"] = [response.to_dict() for response in self.prompt_responses]
        return d

    def heartbeat(self) -> None:
        """Tell the runner this step is still alive, through the callable it put at ``metadata[HEARTBEAT_KEY]``.
        A no-op without one; a beat that raises is dropped, never failing the step."""
        beat = self.metadata.get(HEARTBEAT_KEY)
        if callable(beat):
            with contextlib.suppress(Exception):
                beat()

    def record_model(self, role: str, step_id: str, model: str | None) -> None:
        """Record the model ``step_id`` ran ``role`` on, None when the agent chose its own, for the run's summary."""
        self.metadata.setdefault("models", {}).setdefault(role, {})[step_id] = model

    def record_model_endpoint(self, role: str, step_id: str, model: str | None, endpoint_host: str | None) -> None:
        """Record the model ``step_id`` ran ``role`` on and the host of the endpoint it called (``endpoint_host``,
        never a key or a URL's userinfo), beside ``models`` under the role's own name."""
        self.metadata.setdefault("model_endpoints", {}).setdefault(role, {})[step_id] = {
            "model": model, "endpoint_host": endpoint_host}

    def to_safe_dict(self) -> dict[str, Any]:
        """Return a dict representation with sensitive keys recursively removed, and the run's scrubbed values redacted
        from its metadata and prompt responses. Deployed envs, agents and sandboxes, which teardown and resume read
        back, are kept as they are."""
        d = self.to_dict()
        if "metadata" in d:
            d["metadata"] = self.scrub(strip_redacted_keys(d["metadata"]))
        d["prompt_responses"] = self.scrub(d["prompt_responses"])
        return d

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> TaskStepContext:
        return cls(
            deployed_envs=[DeployedEnv.from_dict(e) for e in data.get("deployed_envs", [])],
            deployed_agents=[DeployedAgent.from_dict(a) for a in data.get("deployed_agents", [])],
            deployed_sandboxes=[DeployedSandbox.from_dict(s) for s in data.get("deployed_sandboxes", [])],
            prompt_responses=[PromptResponse.from_dict(p) for p in data.get("prompt_responses", [])],
            metadata=data.get("metadata", {}),
            agent_model=data.get("agent_model"),
            default_agent_model=data.get("default_agent_model"),
            agent_artifact_id=data.get("agent_artifact_id"),
            agent_harness=data.get("agent_harness"),
            instance_id=data.get("instance_id"),
        )


_PLAIN_SEGMENT = re.compile(r"[\w-]+")
_CONTEXT_PATH = re.compile(r"(?:[\w-]+|\[[^\[\]]+\])(?:\.[\w-]+|\[[^\[\]]+\])*")
_CONTEXT_PATH_SEGMENT = re.compile(r"\.?([\w-]+)|\[([^\[\]]+)\]")


def _path_segment(segment: str, *, first: bool) -> str:
    if not _PLAIN_SEGMENT.fullmatch(segment):
        return f"[{segment}]"
    return segment if first else f".{segment}"
