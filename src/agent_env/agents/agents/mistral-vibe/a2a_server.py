"""Mistral Vibe (https://github.com/mistralai/mistral-vibe), Mistral's own coding-agent CLI, as an AgentEnv A2A agent.

Each task runs ``vibe -p --output streaming`` once in the workspace. Vibe reads its settings from ``$VIBE_HOME``, and
each context has a home of its own, written before each of its tasks: ``config.toml`` with the model, the registered
MCP servers and the installed skills, and ``AGENTS.md`` with the task's system prompt, which Vibe adds to its own
system prompt as the user's instructions. A context's first task starts a Vibe session under an id this agent picks,
and each later task resumes it.

Vibe calls the model with its own Mistral client (``backend = "mistral"``), as it calls Mistral's API, through a model
relay of the task's own on loopback (``model_relay.py``, shared with other agents), which sends each call on to
``$LITELLM_BASE_URL`` with the endpoint's key and the run's LiteLLM attribution, so neither reaches the CLI's config,
asks the endpoint for the usage of each streamed answer, and counts every call. The relay also records the messages
each call carries, which with Vibe's own events are the task's trajectory.
"""

from __future__ import annotations

import asyncio
import base64
import hashlib
import json
import logging
import mimetypes
import os
import re
import shutil
import signal
import uuid
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit
from weakref import WeakValueDictionary

import httpx
from agentenv_protocol.a2a_agent import (
    ATTRIBUTION_PROBE_V1,
    MCP_CONFIG_V1,
    PEER_AGENTS_V1,
    SKILL_CONFIG_V1,
    TRAJECTORY_V1,
    AgentConfig,
    AgentEnvAgent,
    AgentIdentity,
    AttributionProbeResponse,
    BundleSkillRequest,
    DataPart,
    FilePart,
    InlineSkillRequest,
    TaskRequest,
    TaskResult,
    TextPart,
    a2a_agent,
    download,
    enable,
    extension,
)
from pydantic import Field

from model_relay import Calls, model_relay

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

VIBE_VERSION = "3.2.10"
TRAJECTORY_FORMAT = "mistral-vibe-events/1"
DATA_DIR = Path(os.environ.get("VIBE_AGENT_DATA", "/data/vibe-a2a"))
SKILLS_DIR = DATA_DIR / "skills"
WORKSPACE_DIR = Path(os.environ.get("VIBE_WORKSPACE_DIR", "/app"))
# The model when agent-config sets none, as for a peer that other agents message directly.
DEFAULT_MODEL_ENV = "VIBE_A2A_MODEL"
# A JSON object of headers every model call carries, set per registration (``put --env-var``).
MODEL_HEADERS_ENV = "LITELLM_EXTRA_HEADERS"
# The key Vibe sends the relay, which puts the endpoint's own in its place.
_RELAY_KEY_ENV = "VIBE_A2A_RELAY_KEY"
_PROVIDER = "agentenv"
_MODEL_ALIAS = "agentenv"
STREAM_LIMIT_BYTES = 64 * 1024 * 1024
STDERR_TAIL_BYTES = 16 * 1024
#: How much of the CLI's stderr a failed turn's error message carries.
ERROR_TEXT_CHARS = 2000
FETCH_TIMEOUT_SECONDS = 120
MAX_ATTACHMENT_BYTES = 256 * 1024 * 1024
# What the task's deadline leaves the CLI to write its export after ``--time-limit`` stops it.
_DEADLINE_HEADROOM_S = 60
# How long an MCP tool call may take: an env's tools can be slow, and Vibe's default is 60s.
MCP_TOOL_TIMEOUT_S = 600
MCP_STARTUP_TIMEOUT_S = 60
# Vibe's own tools that reach the web: ``web_tools: false`` turns them off.
WEB_TOOLS = ("web_fetch", "web_search")
_NAME_UNSAFE = re.compile(r"[^A-Za-z0-9_]")
# Vibe's exit codes in headless mode (docs/programmatic-mode.md).
_EXIT_LIMIT = 3


class VibeConfig(AgentConfig):
    model: str | None = None
    # Vibe's thinking level: off, low, medium, high, xhigh, max, or a level the model takes, sent as the request's
    # ``reasoning_effort``.
    effort: str | None = None
    system_prompt: str | None = None
    # The output tokens, reasoning included, one model request may produce; None sends no limit, as Vibe does.
    max_output_tokens: int | None = Field(default=None, gt=0)
    # The window Vibe compacts a session against; None leaves it to Vibe.
    context_window: int | None = Field(default=None, gt=0)
    max_turns: int | None = Field(default=None, gt=0)
    project_id: str | None = None
    task_id: str | None = None
    # False: Vibe's own web tools, web_fetch and web_search, are off; its MCP tools stay.
    web_tools: bool = True
    timeout_seconds: int = Field(default=1800, gt=0)


def _toml_string(value: str) -> str:
    return json.dumps(value, ensure_ascii=False)


def _toml_value(value: Any) -> str:
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, (int, float)):
        return str(value)
    if isinstance(value, str):
        return _toml_string(value)
    if isinstance(value, (list, tuple)):
        return "[" + ", ".join(_toml_value(item) for item in value) + "]"
    if isinstance(value, Mapping):
        return "{ " + ", ".join(f"{_toml_string(str(key))} = {_toml_value(item)}" for key, item in value.items()) + " }"
    raise TypeError(f"no TOML value for {type(value).__name__}")


def _mcp_name(name: str, taken: set[str]) -> str:
    """A server name Vibe takes as the prefix of its tools' group (``mcp_<name>``): letters, digits and ``_``."""
    base = _NAME_UNSAFE.sub("_", name).strip("_") or "server"
    candidate, index = base, 2
    while candidate in taken:
        candidate, index = f"{base}_{index}", index + 1
    taken.add(candidate)
    return candidate


def vibe_config(config: VibeConfig, *, relay: str, mcp_servers: Mapping[str, Any], skills_dir: Path) -> str:
    """The context's ``config.toml`` for one task."""
    model: dict[str, Any] = {"name": config.model, "provider": _PROVIDER, "alias": _MODEL_ALIAS,
                             "supports_images": False}
    # Vibe refuses an output cap that doesn't fit in the window; such a cap, as a task that gives both the model's
    # whole window asks, is left out, so the request sends no max_tokens, as Vibe does by default.
    if config.max_output_tokens and (not config.context_window or config.max_output_tokens < config.context_window):
        model["max_output_tokens"] = config.max_output_tokens
    if config.context_window:
        model["max_context_length"] = config.context_window
    lines = [
        f"active_model = {_toml_string(_MODEL_ALIAS)}",
        "enable_telemetry = false",
        "enable_update_checks = false",
        "enable_connectors = false",
        "enable_auto_approve = true",
        f"skill_paths = {_toml_value([str(skills_dir)])}",
    ]
    if not config.web_tools:
        lines.append(f"disabled_tools = {_toml_value(list(WEB_TOOLS))}")
    lines += [
        "",
        "[[providers]]",
        f"name = {_toml_string(_PROVIDER)}",
        f"api_base = {_toml_string(relay.rstrip('/') + '/v1')}",
        f"api_key_env_var = {_toml_string(_RELAY_KEY_ENV)}",
        'backend = "mistral"',
        "",
        "[[models]]",
        *(f"{key} = {_toml_value(value)}" for key, value in model.items()),
    ]
    taken: set[str] = set()
    for name, registration in mcp_servers.items():
        lines += [
            "",
            "[[mcp_servers]]",
            f"name = {_toml_string(_mcp_name(str(name), taken))}",
            'transport = "streamable-http"',
            f"url = {_toml_string(registration['url'])}",
            f"startup_timeout_sec = {MCP_STARTUP_TIMEOUT_S}",
            f"tool_timeout_sec = {MCP_TOOL_TIMEOUT_S}",
        ]
        if headers := registration.get("headers") or {}:
            lines += ["[mcp_servers.auth]", 'type = "static"', f"headers = {_toml_value(dict(headers))}"]
    return "\n".join(lines) + "\n"


def attribution_headers(project_id: str | None, task_id: str | None) -> dict[str, str]:
    """LiteLLM cost-attribution headers, x-litellm-customer-id and x-litellm-tags; {} when nothing to attribute."""
    headers: dict[str, str] = {}
    tags = []
    if project_id:
        headers["x-litellm-customer-id"] = project_id
        tags.append(f"projectId:{project_id}")
    if task_id:
        tags.append(f"taskId:{task_id}")
    if tags:
        headers["x-litellm-tags"] = ",".join(tags)
    return headers


def model_headers(raw: str | None) -> dict[str, str]:
    """``LITELLM_EXTRA_HEADERS``: a JSON object of headers; anything else is ignored."""
    try:
        headers = json.loads(raw) if raw else {}
    except json.JSONDecodeError:
        logger.warning(f"ignoring {MODEL_HEADERS_ENV}, which isn't JSON")
        return {}
    if not isinstance(headers, dict):
        logger.warning(f"ignoring {MODEL_HEADERS_ENV}, which isn't a JSON object")
        return {}
    return {str(key): str(value) for key, value in headers.items()}


def relay_headers(api_key: str | None, project_id: str | None, task_id: str | None,
                  extra: Mapping[str, str]) -> dict[str, str]:
    """The headers the relay puts on each model call: the endpoint's key, the registration's own headers, and the
    run's attribution, whose tags join an ``x-litellm-tags`` the registration names."""
    headers = {name: value for name, value in extra.items() if name.lower() != "x-litellm-tags"}
    configured = ",".join(value for name, value in extra.items() if name.lower() == "x-litellm-tags")
    attribution = attribution_headers(project_id, task_id)
    tags = _join_tags(configured, attribution.pop("x-litellm-tags", ""))
    headers.update(attribution)
    if tags:
        headers["x-litellm-tags"] = tags
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    return headers


def _join_tags(configured: str, run: str) -> str:
    """x-litellm-tags as configured, then each of the run's tags whose key (the part before ``:``) they don't name."""
    tags = [tag.strip() for tag in configured.split(",") if tag.strip()]
    keys = {tag.partition(":")[0] for tag in tags}
    return ",".join([*tags, *(tag for tag in run.split(",") if tag and tag.partition(":")[0] not in keys)])


@dataclass
class Recorder:
    """What a task's model calls carried, by Vibe session (the root's and each subagent's): each call's messages
    beyond those of the session's call before it, as trajectory events, and the tool calls the model asked for."""

    append: Any
    seen: dict[str, list[Any]] = field(default_factory=dict)
    tool_call_ids: set[str] = field(default_factory=set)

    def call(self, body: Mapping[str, Any]) -> None:
        messages = body.get("messages")
        if not isinstance(messages, list):
            return
        metadata = body.get("metadata") if isinstance(body.get("metadata"), dict) else {}
        session = str(metadata.get("session_id") or "")
        before = self.seen.get(session)
        start = len(before) if before is not None and messages[:len(before)] == before else 0
        event: dict[str, Any] = {
            "type": "model_request",
            "session_id": session or None,
            "call_type": metadata.get("call_type"),
            "model": body.get("model"),
            "reasoning_effort": body.get("reasoning_effort"),
            "at": datetime.now(timezone.utc).isoformat(timespec="milliseconds").replace("+00:00", "Z"),
            "from_message": start,
            "messages": messages[start:],
        }
        if start == 0 and isinstance(body.get("tools"), list):
            event["tools"] = [(tool.get("function") or {}).get("name") for tool in body["tools"]
                              if isinstance(tool, dict)]
        self.seen[session] = messages
        for message in messages[start:]:
            if isinstance(message, dict) and message.get("role") == "assistant":
                for tool_call in message.get("tool_calls") or ():
                    if isinstance(tool_call, dict) and tool_call.get("id"):
                        self.tool_call_ids.add(str(tool_call["id"]))
        self.append(event)


def prepared(body: bytes) -> bytes:
    """A model call's body as the relay sends it on: a streamed call asks the endpoint for the answer's usage, which
    Mistral's client doesn't ask a proxy for, and an assistant message's ``prefix: false``, Mistral's default, which
    an endpoint with a strict schema refuses, is left out. Any other body goes as it was."""
    try:
        request = json.loads(body)
    except (json.JSONDecodeError, UnicodeDecodeError):
        return body
    if not isinstance(request, dict):
        return body
    changed = False
    for message in request.get("messages") or ():
        if isinstance(message, dict) and message.get("prefix") is False:
            del message["prefix"]
            changed = True
    options = request.get("stream_options") if isinstance(request.get("stream_options"), dict) else {}
    if request.get("stream") and not options.get("include_usage"):
        request["stream_options"] = {**options, "include_usage": True}
        changed = True
    return json.dumps(request).encode() if changed else body


def without_refused_fields(status: int, body: bytes, refusal: bytes) -> tuple[bytes, list[str]] | None:
    """The body without each message field a 422 says is not allowed (pydantic's ``extra_forbidden`` at
    ``body.messages.<i>....<field>``), and the fields it left out; None when the refusal names none."""
    if status != 422:
        return None
    try:
        detail = json.loads(refusal).get("detail")
        request = json.loads(body)
    except (json.JSONDecodeError, UnicodeDecodeError, AttributeError):
        return None
    if not isinstance(detail, list) or not isinstance(request, dict) or not isinstance(request.get("messages"), list):
        return None
    dropped = []
    for error in detail:
        loc = error.get("loc") if isinstance(error, dict) else None
        if (error.get("type") != "extra_forbidden" or not isinstance(loc, list) or len(loc) < 4
                or loc[:2] != ["body", "messages"] or not isinstance(loc[2], int)):
            continue
        index, name = loc[2], loc[-1]
        message = request["messages"][index] if 0 <= index < len(request["messages"]) else None
        if isinstance(message, dict) and name in message:
            del message[name]
            dropped.append(f"messages[{index}].{name}")
    return (json.dumps(request).encode(), dropped) if dropped else None


def session_uuid(context_id: str) -> str:
    """The Vibe session id of a context's conversation: a UUID, one-to-one with the context."""
    return str(uuid.uuid5(uuid.NAMESPACE_URL, f"agentenv-context:{context_id}"))


def context_home(context_id: str) -> Path:
    return DATA_DIR / "contexts" / hashlib.sha256(context_id.encode()).hexdigest()[:32]


def _assistant_text(event: Mapping[str, Any]) -> str | None:
    if event.get("type") != "message" or event.get("role") != "assistant":
        return None
    content = event.get("content")
    if isinstance(content, str):
        return content
    return "".join(part.get("text", "") for part in content or () if isinstance(part, dict)
                   and part.get("type") == "text")


def _prompt_text(parts: Sequence[Any], saved: Sequence[tuple[Path, str]]) -> str:
    chunks = []
    for part in parts:
        if isinstance(part, TextPart) and part.text:
            chunks.append(part.text)
        elif isinstance(part, DataPart):
            chunks.append(json.dumps(part.data, indent=2, default=str))
    chunks += [f"[Attached file ({media_type}) saved at {path}]" for path, media_type in saved]
    return "\n\n".join(chunks)


async def _materialize(part: FilePart, index: int, directory: Path) -> tuple[Path, str]:
    """Write a file part to disk, from inline bytes or an http(s) URL, and say its media type."""
    name = Path(part.name).name if part.name else ""
    media_type = part.mime_type or mimetypes.guess_type(name)[0] or "application/octet-stream"
    destination = directory / f"{index}-{name or 'file'}"
    directory.mkdir(parents=True, exist_ok=True)
    if part.bytes is not None:
        destination.write_bytes(base64.b64decode(part.bytes))
        return destination, media_type
    if urlsplit(part.uri).scheme not in {"http", "https"}:
        raise ValueError(f"unsupported file URI scheme for {name or 'file'}")
    received = 0
    async with (
        httpx.AsyncClient(timeout=FETCH_TIMEOUT_SECONDS, follow_redirects=True) as client,
        client.stream("GET", part.uri) as response,
    ):
        response.raise_for_status()
        with destination.open("wb") as handle:
            async for chunk in response.aiter_bytes():
                received += len(chunk)
                if received > MAX_ATTACHMENT_BYTES:
                    raise ValueError(f"{name or 'file'} is larger than {MAX_ATTACHMENT_BYTES} bytes")
                handle.write(chunk)
    return destination, media_type


async def _tail(stream: asyncio.StreamReader, limit: int) -> bytes:
    kept = bytearray()
    while chunk := await stream.read(64 * 1024):
        kept += chunk
        del kept[:-limit]
    return bytes(kept)


def _kill(process: asyncio.subprocess.Process) -> None:
    if process.returncode is None:
        try:
            os.killpg(process.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass


def _read_export(path: Path) -> dict[str, Any]:
    try:
        export = json.loads(path.read_text())
    except (OSError, json.JSONDecodeError):
        return {}
    return export if isinstance(export, dict) else {}


def _skill_name(name: str) -> str:
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]*", name):
        raise ValueError(f"invalid skill name {name!r}")
    return name


@a2a_agent(
    identity=AgentIdentity(
        name="Mistral Vibe",
        description="Mistral's Vibe coding agent: reads, edits and runs code in its workspace, with MCP tools.",
        version=VIBE_VERSION,
        input_modes=("text",),
        output_modes=("text",),
    ),
    config=VibeConfig,
    config_description="Configure Mistral Vibe: model, thinking effort, system prompt, limits and web tools.",
    extensions=(
        MCP_CONFIG_V1,
        enable(
            TRAJECTORY_V1,
            live=True,
            native=TRAJECTORY_FORMAT,
            description=(
                "The task's Vibe events (`vibe -p --output streaming`) and, for each model call, the messages it "
                "carried beyond the call before it in the same Vibe session, also while the task runs."
            ),
        ),
        enable(ATTRIBUTION_PROBE_V1),
        # SDK default: Vibe reaches the task's other agents through the SDK's peer_agents MCP tools.
        PEER_AGENTS_V1,
    ),
    workspace=str(WORKSPACE_DIR),
)
class VibeAgent(AgentEnvAgent):
    """Bridges A2A tasks onto ``vibe -p``."""

    def __init__(self, *, vibe_command: Sequence[str] = ("vibe",)) -> None:
        self.vibe_command = tuple(vibe_command)
        self._turn_locks: WeakValueDictionary[str, asyncio.Lock] = WeakValueDictionary()
        self._last_attribution: dict[str, str] = {}
        self._last_attribution_at: str | None = None

    def _turn_lock(self, context_id: str) -> asyncio.Lock:
        return self._turn_locks.setdefault(context_id, asyncio.Lock())

    async def run(self, request: TaskRequest[VibeConfig]) -> TaskResult:
        config = request.config
        if not config.model and (fallback := os.environ.get(DEFAULT_MODEL_ENV)):
            config = config.model_copy(update={"model": fallback})
        if not config.model:
            return TaskResult.failure("vibe.no_model", "no model is configured; set 'model' through agent-config")
        base_url = os.environ.get("LITELLM_BASE_URL")
        if not base_url:
            return TaskResult.failure("vibe.no_endpoint", "LITELLM_BASE_URL is not set", error_type="infra_error")
        async with self._turn_lock(request.context_id):
            return await self._run(request, config, base_url.rstrip("/").removesuffix("/v1"))

    async def _run(self, request: TaskRequest[VibeConfig], config: VibeConfig, upstream: str) -> TaskResult:
        home = context_home(request.context_id)
        turn_dir = home / "turns" / request.task_id
        turn_dir.mkdir(parents=True, exist_ok=True)
        SKILLS_DIR.mkdir(parents=True, exist_ok=True)
        cwd = request.workspace or WORKSPACE_DIR
        cwd.mkdir(parents=True, exist_ok=True)

        saved: list[tuple[Path, str]] = []
        try:
            for index, part in enumerate(request.parts):
                if isinstance(part, FilePart):
                    saved.append(await _materialize(part, index, cwd / "inputs" / request.task_id))
        except (ValueError, httpx.HTTPError) as exc:
            return TaskResult.failure("vibe.attachment", f"could not read a file part: {exc}")
        prompt = _prompt_text(request.parts, saved)
        if not prompt.strip():
            return TaskResult.failure("vibe.empty_prompt", "the task has no text to prompt Vibe with")

        request.trajectory.set_format(TRAJECTORY_FORMAT)
        recorder = Recorder(append=request.trajectory.append)

        async def observe(body: bytes) -> bytes:
            try:
                recorder.call(json.loads(body))
            except Exception:  # the record is best effort; the call goes on as Vibe sent it
                logger.warning("could not record a model call", exc_info=True)
            return prepared(body)

        def resend(status: int, body: bytes, refusal: bytes) -> bytes | None:
            again = without_refused_fields(status, body, refusal)
            if again is None:
                return None
            logger.warning(f"the endpoint refused {again[1]}; sending the call again without them")
            request.trajectory.append({"type": "relay_resend", "status": status, "dropped": again[1]})
            return again[0]

        headers = relay_headers(os.environ.get("LITELLM_API_KEY"), config.project_id, config.task_id,
                                model_headers(os.environ.get(MODEL_HEADERS_ENV)))
        attribution = attribution_headers(config.project_id, config.task_id)
        self._last_attribution = {key: value for key, value in
                                  (("project_id", config.project_id), ("task_id", config.task_id)) if value}
        self._last_attribution_at = datetime.now(timezone.utc).isoformat()
        calls = Calls()
        session_id = request.session_ref or session_uuid(request.context_id)
        resumed = request.session_ref is not None or (home / "session-started").exists()
        async with model_relay(upstream, calls, headers=headers, rewrite=observe, resend=resend) as relay:
            (home / "config.toml").write_text(
                vibe_config(config, relay=relay, mcp_servers=request.mcp_servers, skills_dir=SKILLS_DIR))
            os.chmod(home / "config.toml", 0o600)
            instructions = home / "AGENTS.md"
            if config.system_prompt:
                instructions.write_text(config.system_prompt)
            else:
                instructions.unlink(missing_ok=True)
            argv = [
                *self.vibe_command,
                "-p",
                "--output", "streaming",
                "--auto-approve",
                "--trust",
                "--output-dir", str(turn_dir),
                "--time-limit", str(config.timeout_seconds),
            ]
            argv += ["--resume", session_id] if resumed else ["--session-id", session_id]
            if config.effort and not resumed:
                argv += ["--thinking", config.effort]
            if config.max_turns:
                argv += ["--max-turns", str(config.max_turns)]
            env = {**os.environ, "VIBE_HOME": str(home), _RELAY_KEY_ENV: "relay", "VIBE_HEADLESS_KEEP_PROCESSES": "false"}
            env.pop("LITELLM_API_KEY", None)
            env.pop("MISTRAL_API_KEY", None)
            result = await self._exec(request, argv, env, cwd, prompt, turn_dir, session_id)
        if (turn_dir / "export.json").exists():
            # Vibe saved the session, so the context's next task resumes it.
            (home / "session-started").touch()
        usage = calls.usage(len(recorder.tool_call_ids), config.model)
        logger.info(f"task {request.task_id}: {usage.provider_details.get('model_calls', 0)} model calls, "
                    f"{len(recorder.tool_call_ids)} tool calls, attribution={sorted(attribution)}")
        return result.usage(usage).session_ref(session_id).build()

    async def _exec(self, request: TaskRequest[VibeConfig], argv: list[str], env: dict[str, str], cwd: Path,
                    prompt: str, turn_dir: Path, session_id: str):
        config = request.config
        process = await asyncio.create_subprocess_exec(
            *argv, cwd=cwd, env=env, stdin=asyncio.subprocess.PIPE, stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE, start_new_session=True, limit=STREAM_LIMIT_BYTES,
        )
        stderr_task = asyncio.create_task(_tail(process.stderr, STDERR_TAIL_BYTES))
        answer: str | None = None
        builder = TaskResult.builder()
        try:
            async with asyncio.timeout(config.timeout_seconds + _DEADLINE_HEADROOM_S):
                process.stdin.write(prompt.encode())
                await process.stdin.drain()
                process.stdin.close()
                async for line in process.stdout:
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        event = json.loads(line)
                    except json.JSONDecodeError:
                        continue
                    if not isinstance(event, dict):
                        continue
                    request.trajectory.append({"type": "vibe_event", "event": event})
                    text = _assistant_text(event)
                    if text is not None and event.get("sessionId") in (None, session_id):
                        answer = text
                returncode = await process.wait()
                stderr = (await stderr_task).decode(errors="replace").strip()
        except TimeoutError:
            _kill(process)
            stderr_task.cancel()
            await process.wait()
            message = f"vibe did not finish within {config.timeout_seconds}s"
            return builder.failed("vibe.timeout", message).add_text(message)
        except BaseException:
            _kill(process)
            stderr_task.cancel()
            raise
        export = _read_export(turn_dir / "export.json")
        if export:
            request.trajectory.append({"type": "vibe_export", "export": {
                key: export.get(key) for key in ("outcome", "stop_reason", "error", "usage", "cost_usd", "steps",
                                                 "session_id", "vibe_version", "started_at", "ended_at", "exit_code")}})
        if returncode == 0 and answer is not None:
            return builder.succeeded().add_text(answer)
        detail = (export.get("error") or export.get("stop_reason") or stderr[-ERROR_TEXT_CHARS:]
                  or f"exit status {returncode}")
        if returncode == _EXIT_LIMIT:
            message = f"vibe stopped at a limit: {detail}"
            return builder.failed("vibe.limit", message).add_text(answer or message)
        if returncode == 0:
            message = "vibe finished without an answer"
            return builder.failed("vibe.no_answer", message).add_text(stderr[-ERROR_TEXT_CHARS:] or message)
        message = f"vibe exited with status {returncode}: {detail}"
        return builder.failed("vibe.exited", message, error_type="infra_error").add_text(message)

    @extension(ATTRIBUTION_PROBE_V1.probe)
    async def probe_attribution(self) -> AttributionProbeResponse:
        """The LiteLLM attribution the last task sent with its model calls."""
        return AttributionProbeResponse(last_seen_attribution=dict(self._last_attribution),
                                        last_seen_at_utc=self._last_attribution_at)

    @extension(SKILL_CONFIG_V1.add.inline)
    async def add_inline_skill(self, request: InlineSkillRequest) -> dict[str, Any]:
        skill_dir = SKILLS_DIR / _skill_name(request.name)
        skill_dir.mkdir(parents=True, exist_ok=True)
        (skill_dir / "SKILL.md").write_text(request.skill_md)
        return {"name": request.name}

    @extension(SKILL_CONFIG_V1.add.bundle)
    async def add_bundle_skill(self, request: BundleSkillRequest) -> dict[str, Any]:
        name = _skill_name(request.name)
        SKILLS_DIR.mkdir(parents=True, exist_ok=True)
        staging = SKILLS_DIR / f".{name}.{uuid.uuid4().hex}"
        try:
            for item in request.skill_bundle.files:
                destination = (staging / item.path).resolve()
                if not destination.is_relative_to(staging.resolve()):
                    raise ValueError(f"skill file {item.path} escapes the skill directory")
                await download(item.object, destination)
            target = SKILLS_DIR / name
            if target.exists():
                shutil.rmtree(target)
            staging.rename(target)
        finally:
            shutil.rmtree(staging, ignore_errors=True)
        return {"name": request.name}


agent = VibeAgent()
app = agent.create_app()
AGENT_CARD = app.state.agentenv_a2a.card

if __name__ == "__main__":
    agent.serve()
