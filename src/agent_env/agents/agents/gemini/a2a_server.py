"""A2A agent wrapping the Google Gemini CLI.

Built on agentenv-protocol's `AgentEnvAgent`: the framework serves the Agent Card,
the A2A task lifecycle and the SDK-owned extensions (agent-config, mcp-config,
skill listing, task trajectories, peer agents, triggers). Maps each A2A `context_id`
to a Gemini session UUID captured from the first turn's `init` event; subsequent
turns use `gemini -r <uuid>` to resume.
"""
from __future__ import annotations

import asyncio
import base64
import json
import logging
import os
import uuid
from collections.abc import AsyncIterator, Callable
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit, urlunsplit

import httpx
from a2a.types import AgentSkill
from agentenv_protocol.a2a_agent import (
    ATTRIBUTION_PROBE_V1,
    INSTALL_V1,
    MCP_CONFIG_V1,
    PEER_AGENTS_V1,
    SKILL_CONFIG_V1,
    SNAPSHOT_V1,
    TRAJECTORY_V1,
    TRIGGERS_V1,
    AgentConfig,
    AgentEnvAgent,
    AgentIdentity,
    AttributionProbeResponse,
    BundleSkillRequest,
    FilePart,
    InlineSkillRequest,
    McpAddRequest,
    NamespaceChangelogEnableRequest,
    NamespaceChangelogEnableResponse,
    ObjectChangelogApplyRequest,
    ObjectChangelogApplyResponse,
    ObjectSnapshotLoadRequest,
    ObjectSnapshotLoadResponse,
    ObjectSnapshotSaveRequest,
    ObjectSnapshotSaveResponse,
    SkillAddResponse,
    TaskRequest,
    TaskResult,
    TextPart,
    ModelUsage,
    SERVICE_LEVEL_FIELDS,
    Usage,
    a2a_agent,
    agreed_service_level,
    enable,
    extension,
)
from agentenv_protocol.transfers import Uploaded, upload
from gemini_atif import GeminiAtif
from gemini_bridge import (
    GEMINI_HOME,
    GEMINI_PROJECTS_JSON,
    GEMINI_TMP,
    MODEL_HEADERS_ENV,
    build_attribution_headers,
    call_model,
    chats_dir_for_cwd,
    cli_env,
    cli_model,
    detect_format,
    find_session_file,
    gemini_request_to_openai,
    get_last_attribution_snapshot,
    get_project_slug,
    is_generate_path,
    kill_running_clis,
    model_headers,
    native_call_usage,
    needs_openai_route,
    openai_response_to_gemini,
    record_attribution,
    rewrite_session_id,
    run_gemini,
    transcript_session_id,
    wants_sse,
)
from gemini_changelog import (
    HOOK_TIMEOUT_S,
    Changelog,
    changelog_dir,
    gnu_tar,
    is_missing_capture_command,
    merge_settings_hook,
    outermost,
    remove_settings_hooks,
)
from gemini_config import gemini_home, run_settings, user_settings_path
from gemini_kit import (
    DurableSessionRefs,
    FilePartMaterializeError,
    install_skill,
    json_error_bodies,
    materialize_file_part,
    read_object_bytes,
)
from starlette.applications import Starlette
from starlette.exceptions import HTTPException
from starlette.requests import Request
from starlette.responses import Response, StreamingResponse

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# The versioned format of the stream-json events this agent appends to its trajectory.
TRAJECTORY_FORMAT = "gemini-stream-json/1"

# The wrapper's cwd doubles as the gemini CLI's workspace (its file tools
# refuse paths outside it). /workspace in the image and an install.
GEMINI_CWD = os.environ.get("GEMINI_CWD", "/workspace")

# Gemini auto-loads Agent Skills from ~/.gemini/skills/<name>/SKILL.md.
SKILLS_DIR = gemini_home() / "skills"

# Where FilePart payloads get materialized before being passed to the CLI as
# `@<absolute_path>` references, one directory per task. They must live inside
# the CLI's workspace, since its `read_file` tool refuses paths outside it.
INPUTS_DIR = Path(GEMINI_CWD) / "inputs"

_DEFAULT_TIMEOUT_S = 600
_KEEPALIVE_S = 60
_STALL_S = 240
# What agent-env keeps of a failed task's error_message.
_ERROR_MESSAGE_LIMIT = 1000
# A snapshot save waits this long for the context's turn to finish before refusing.
_SNAPSHOT_LOCK_TIMEOUT_S = 0.05

# gemini-cli / @google/genai has no custom-header hook, so each run's
# GOOGLE_GEMINI_BASE_URL names this route and the run. It injects
# x-litellm-customer-id/-tags from the run's own config and forwards to LiteLLM's
# /gemini passthrough. A successful answer streams back as it arrives: the CLI gives
# up on a call that sends nothing for 300 s. The CLI still prints each model call's
# events once that call returns, so the live trajectory advances per call.
_LITELLM_PROXY_PATH = "/litellm-gemini"
_UPSTREAM_ERROR_BODY_LOG_LIMIT = 500
_LITELLM_PROXY_METHODS = ["GET", "POST", "PUT", "DELETE", "PATCH"]
_PROXY_DROP_REQ_HEADERS = {"host", "content-length", "transfer-encoding", "connection", "keep-alive", "accept-encoding"}
_PROXY_DROP_RESP_HEADERS = {"content-length", "transfer-encoding", "content-encoding", "connection", "keep-alive"}
_LITELLM_ROUTE_HEADERS = ("x-litellm-model-id", "x-litellm-model-api-base", "x-litellm-model-group")


def _api_root(url: str) -> str:
    """``LITELLM_BASE_URL`` without a trailing ``/`` and one trailing ``/v1``: it may be configured either way, and
    the proxy appends LiteLLM's ``/gemini/...`` and ``/v1/chat/completions`` routes to it. Core's ``api_root``,
    copied since this image can't import core; a unit test keeps the copies equal."""
    parts = urlsplit(url.strip())
    return urlunsplit(parts._replace(path=parts.path.rstrip("/").removesuffix("/v1").rstrip("/")))


def _describe_transport_error(exc: Exception) -> str:
    """Name the exception class: many httpx errors (ReadTimeout, RemoteProtocolError) stringify to ''."""
    text = str(exc)
    return f"{type(exc).__name__}: {text}" if text else repr(exc)


def _litellm_route_headers(headers: httpx.Headers) -> dict[str, str]:
    """The headers by which LiteLLM names the deployment that served (or failed) a call, when it sent them."""
    return {name: headers[name] for name in _LITELLM_ROUTE_HEADERS if name in headers}


def _log_upstream_error(proxy: str, upstream: httpx.Response) -> None:
    route = _litellm_route_headers(upstream.headers)
    route_text = "".join(f" {name}={value}" for name, value in route.items())
    logger.warning(
        "%s upstream %s: %s event=litellm_upstream_error_response%s",
        proxy, upstream.status_code, upstream.text[:_UPSTREAM_ERROR_BODY_LOG_LIMIT], route_text,
        extra={"event": "litellm_upstream_error_response", "proxy": proxy,
               "upstream_status": upstream.status_code, **route},
    )


def _log_transport_error(proxy: str, exc: Exception) -> str:
    detail = _describe_transport_error(exc)
    logger.warning("%s upstream request failed: %s event=litellm_upstream_transport_error", proxy, detail,
                   extra={"event": "litellm_upstream_transport_error", "proxy": proxy,
                          "error_type": type(exc).__name__})
    return detail


class GeminiConfig(AgentConfig):
    timeout_seconds: int = _DEFAULT_TIMEOUT_S
    model: str | None = None
    # Accepted and read back, but gemini-cli has no per-run tool allowlist, so no turn applies it.
    allowed_tools: list[str] | None = None
    system_prompt: str | None = None
    # LiteLLM cost attribution — the /litellm-gemini proxy converts these into
    # x-litellm-customer-id / x-litellm-tags on every forwarded model call.
    project_id: str | None = None
    task_id: str | None = None
    # False: the CLI's own web tools, google_web_search and web_fetch, are left out of its tool registry.
    web_tools: bool = True


def _builds_atif(request: TaskRequest[GeminiConfig]) -> bool:
    """Whether the task feeds an atif/1 copy; a protocol from before ``builds_atif`` is taken to, and its copy is built
    only when the run prescribed it."""
    return getattr(request.trajectory, "builds_atif", True)


@dataclass
class _Calls:
    """The generate calls one run's route forwarded, each recorded as it ended (and handed to ``sink``, the turn's
    trajectory, so a turn cancelled midway keeps them), and how many are still running."""

    records: list[dict[str, Any]] = field(default_factory=list)
    running: int = 0
    sink: Callable[[dict[str, Any]], None] | None = None

    def record(self, *, via: str, model: str | None, status: int | None, counts: dict[str, int] | None) -> None:
        """An answer the endpoint refused (an error status, or no status at all) counts nothing; one it gave without
        counts we could read counts as a call whose usage is unknown."""
        outcome = "refused" if status is None or status >= 400 else "answered" if counts is not None else "unreported"
        record = {"type": "agentenv.model_call", "via": via, "model": model, "status": status, "outcome": outcome,
                  **({"usage": counts} if outcome == "answered" else {}),
                  "timestamp": datetime.now(timezone.utc).isoformat(timespec="milliseconds").replace("+00:00", "Z")}
        self.records.append(record)
        if self.sink is not None:
            self.sink(record)


@dataclass(frozen=True)
class _Route:
    """What the proxy forwards one run's model calls with, and the calls it forwarded."""

    model: str | None
    project_id: str | None
    task_id: str | None
    calls: _Calls = field(default_factory=_Calls, compare=False)


# How long a turn waits, once its CLI is done, for the model calls its proxy is still forwarding, checking this often.
_IN_FLIGHT_GRACE_S = 5.0
_IN_FLIGHT_POLL_S = 0.05
_COUNTS = ("input_tokens", "output_tokens", "cache_read_tokens", "cache_write_tokens", "reasoning_tokens")


async def _settled(calls: _Calls) -> None:
    """Waits a while for the calls the proxy is still forwarding: a CLI that was stopped leaves its call running."""
    loop = asyncio.get_running_loop()
    deadline = loop.time() + _IN_FLIGHT_GRACE_S
    while calls.running and loop.time() < deadline:
        await asyncio.sleep(_IN_FLIGHT_POLL_S)


def _by_model(calls: _Calls, model: str | None) -> tuple[ModelUsage, ...]:
    """The answered calls' counts by the model each named, one that named none counted as ``model``'s; none when a
    call named none and no model is configured."""
    by_model: dict[str, list[Usage]] = {}
    for record in calls.records:
        if record["outcome"] != "answered":
            continue
        if not (name := record["model"] or model):
            return ()
        by_model.setdefault(name, []).append(Usage(**{count: record["usage"].get(count) for count in _COUNTS[:4]},
                                                   input_includes_cache=True))
    return tuple(ModelUsage.of(name, of) for name, of in by_model.items())


def _turn_usage(calls: _Calls, tool_calls: int, trajectory: list[dict], model: str | None = None) -> Usage:
    """The turn's usage from the model calls its proxy forwarded, which are every call the CLI made through its base
    URL: the main loop's, its subagents', routing, loop and next-speaker checks, compression, web tools and answered
    retries, by the model each call named (``models``, a call that named none counted as ``model``'s, the one the turn
    was configured with). A call answered without counts, or still running when the turn ended, is counted in
    ``unreported_calls``. When the proxy saw no call but the CLI's own stats name tokens, the CLI went around the
    proxy, and those stats, short of the thoughts, are the turn's, marked a lower bound. The service tier and speed
    are the ones the answered calls agree on (``agreed_service_level``)."""
    answered = [record["usage"] for record in calls.records if record["outcome"] == "answered"]
    unreported = sum(record["outcome"] == "unreported" for record in calls.records) + calls.running
    if not answered and not unreported:
        stats = next((event.get("stats") for event in reversed(trajectory) if event.get("type") == "result"), None)
        if isinstance(stats, dict) and isinstance(stats.get("input_tokens"), int) and stats["input_tokens"] > 0:
            inputs, output = stats["input_tokens"], stats.get("output_tokens") or 0
            return Usage(tool_call_count=tool_calls, input_tokens=inputs, output_tokens=output,
                         total_tokens=inputs + output, cache_read_tokens=stats.get("cached") or 0,
                         input_includes_cache=True, provider_details={"source": "cli_stats", "unreported": True})
    details: dict[str, Any] = {"model_calls": len(answered) + unreported} if answered or unreported else {}
    if unreported:
        details["unreported_calls"] = unreported
    if not answered:
        return Usage(tool_call_count=tool_calls, provider_details=details)

    def total(name: str) -> int | None:
        values = [counts[name] for counts in answered if counts.get(name) is not None]
        return sum(values) if values else None

    if total("reasoning_tokens"):
        details["reasoning_tokens"] = total("reasoning_tokens")
    models = _by_model(calls, model)
    inputs, output = total("input_tokens"), total("output_tokens")
    return Usage(tool_call_count=tool_calls, input_tokens=inputs, output_tokens=output,
                 total_tokens=(inputs or 0) + (output or 0), cache_read_tokens=total("cache_read_tokens"),
                 cache_write_tokens=total("cache_write_tokens"), input_includes_cache=True, models=models,
                 **{name: agreed_service_level(counts.get(name) for counts in answered) for name in SERVICE_LEVEL_FIELDS},
                 provider_details=details)


# install.sh, from the build context install_agent unpacks, brings Node, the Gemini CLI and a Python of the agent's
# own; the endpoint reaches it as environment, never as arguments.
_UNPACK = "mkdir -p {work_dir}/agent && tar -xzf {agent_ctx_tar} -C {work_dir}/agent"
_ENDPOINT = ("LITELLM_API_KEY={litellm_api_key} LITELLM_BASE_URL={litellm_base_url} "
             "LITELLM_EXTRA_HEADERS={litellm_extra_headers} AGENT_TRUST_ENV={trust_env} ")
_ENDPOINT_PARAMS = ["litellm_api_key", "litellm_base_url", "litellm_extra_headers", "trust_env"]
_INSTALL_COMMANDS = [_UNPACK, _ENDPOINT + "bash {work_dir}/agent/install.sh container {container} {a2a_port}"]
# /app, as every shipped agent: a local sandbox maps it to a folder of its own, since its host install runs as this
# machine's user, who can't make a folder at the root.
_HOST_WORKDIR = "/app"
_INSTALL_COMMANDS_HOST = [_UNPACK, _ENDPOINT + f"bash {{work_dir}}/agent/install.sh host {{agent_name}} {{a2a_port}} {_HOST_WORKDIR}"]


def _generate_mcp_name() -> str:
    # Gemini's policy engine splits tool names on the first `_`, so avoid
    # underscores in server aliases — use a hex name instead.
    return f"mcp{uuid.uuid4().hex[:8]}"


def _bootstrap_gemini_project_slug() -> None:
    """Pre-allocate the project-identifier slug for the CLI's cwd so /ext/snapshot
    load can find the chats dir before any gemini turn has run.

    Gemini normally allocates the slug on its first invocation, populating
    `~/.gemini/projects.json` with `{"projects": {"<cwd>": "<slug>"}}`. For a
    fresh target agent receiving a load request (the validator's path), we
    need that allocation in place before any prompt has been processed:
      ~/.gemini/projects.json  → {"projects": {"/workspace": "workspace"}}
      ~/.gemini/tmp/workspace/.project_root  → empty marker file
      ~/.gemini/tmp/workspace/chats/         → empty directory

    All three pieces are written idempotently — if gemini has already run
    and populated them, we leave the existing state alone.
    """
    slug = Path(GEMINI_CWD).name  # gemini uses basename(cwd) as the slug
    try:
        GEMINI_HOME.mkdir(parents=True, exist_ok=True)
        if not GEMINI_PROJECTS_JSON.exists():
            GEMINI_PROJECTS_JSON.write_text(json.dumps({"projects": {GEMINI_CWD: slug}}))
            logger.info(f"Bootstrapped {GEMINI_PROJECTS_JSON} with slug '{slug}' for {GEMINI_CWD!r}")
        slug_dir = GEMINI_TMP / slug
        (slug_dir / "chats").mkdir(parents=True, exist_ok=True)
        marker = slug_dir / ".project_root"
        if not marker.exists():
            marker.touch()
        logger.info(f"Bootstrapped slug dir {slug_dir} (chats/ + .project_root marker)")
    except OSError as e:
        logger.warning(f"Failed to bootstrap gemini project slug: {e}")


@asynccontextmanager
async def lifespan(app: Starlette) -> AsyncIterator[None]:
    """Bootstrap the CLI's project slug as the server starts, so a snapshot load works on a fresh agent before any
    turn; as it stops, kill the CLIs of turns still running, which would otherwise go on in the workspace after it."""
    _bootstrap_gemini_project_slug()
    try:
        yield
    finally:
        if stopped := kill_running_clis():
            logger.info(f"Killed {stopped} gemini CLI(s) still running a turn as the agent shut down")


def _changelog_roots() -> list[str]:
    """The changelog's default capture roots: the writable layer a fresh agent of the image reconstructs, the CLI's
    state (and its transcripts) included."""
    return outermost([str(Path.home()), str(gemini_home()), GEMINI_CWD, "/app", "/tmp/data", "/usr/local", "/etc"])


def _install_changelog_hook(command: str) -> None:
    """The capture as an AfterTool hook in the CLI's user settings: matcher ".*" matches every tool, and the CLI's hook
    timeouts are in milliseconds."""
    merge_settings_hook(user_settings_path(), event="AfterTool", matcher=".*", command=command,
                        timeout=HOOK_TIMEOUT_S * 1000)


def _remove_restored_capture_hooks() -> None:
    """Drop capture hooks restored with the CLI's settings, whose scripts stayed on the agent that captured: the CLI
    runs AfterTool hooks synchronously, so a missing script would break every tool call."""
    remove_settings_hooks(user_settings_path(), event="AfterTool", matches=is_missing_capture_command)


_DIAGNOSTIC_LISTING_LIMIT = 20


def _session_diagnostics(session_id: str) -> dict[str, Any]:
    """What the snapshot save saw when it found no transcript, so the failure is
    debuggable without re-deploying the agent: the chats dir contents, the gemini
    home contents and projects.json."""
    slug = get_project_slug(GEMINI_CWD)
    chats = chats_dir_for_cwd(GEMINI_CWD)
    diag: dict[str, Any] = {
        "session_id": session_id,
        "cwd": GEMINI_CWD,
        "slug": slug,
        "gemini_home": str(GEMINI_HOME),
        "gemini_home_exists": GEMINI_HOME.exists(),
        "projects_json_exists": GEMINI_PROJECTS_JSON.exists(),
        "chats_dir": str(chats) if chats else None,
        "chats_dir_exists": chats.exists() if chats else False,
    }
    if GEMINI_PROJECTS_JSON.exists():
        try:
            diag["projects_json_content"] = json.loads(GEMINI_PROJECTS_JSON.read_text())
        except Exception as e:
            diag["projects_json_error"] = str(e)
    if chats and chats.exists():
        try:
            diag["chats_listing"] = sorted(p.name for p in chats.iterdir())[:_DIAGNOSTIC_LISTING_LIMIT]
        except OSError as e:
            diag["chats_listing_error"] = str(e)
    if GEMINI_TMP.exists():
        try:
            diag["gemini_tmp_listing"] = sorted(p.name for p in GEMINI_TMP.iterdir())[:_DIAGNOSTIC_LISTING_LIMIT]
        except OSError as e:
            diag["gemini_tmp_listing_error"] = str(e)
    # If we resolved a slug, list its dir to see where sessions live
    if slug:
        slug_dir = GEMINI_TMP / slug
        if slug_dir.exists():
            try:
                diag["slug_dir_listing"] = sorted(p.name for p in slug_dir.iterdir())[:_DIAGNOSTIC_LISTING_LIMIT]
            except OSError as e:
                diag["slug_dir_listing_error"] = str(e)
    return diag


def _plant_transcript(chats: Path, session_id: str, source_format: str, data: bytes) -> Path:
    """Write a transcript under this agent's chats dir as the session `session_id`."""
    chats.mkdir(parents=True, exist_ok=True)
    # Match gemini's filename format exactly so resume's filename-based
    # short-circuit (sessionExists) can hit it: session-YYYY-MM-DDTHH-MM-<sid[:8]>.<ext>
    filename_ts = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H-%M")
    ext = "json" if source_format == "json" else "jsonl"
    target_path = chats / f"session-{filename_ts}-{session_id[:8]}.{ext}"
    target_path.write_bytes(data)
    return target_path


def _restored_transcripts() -> list[Path]:
    return [*GEMINI_TMP.glob("*/chats/session-*.json"), *GEMINI_TMP.glob("*/chats/session-*.jsonl")]


def _upstream_headers(headers: dict[str, str], project_id: str | None, task_id: str | None) -> dict[str, str]:
    """``headers``, then the endpoint's [model.headers], then the run's attribution, each replacing a header of the
    same name in any case, except that the run's x-litellm-tags join the ones [model.headers] name."""
    attribution = build_attribution_headers(project_id, task_id)
    if attribution:
        record_attribution(project_id, task_id)
    configured = {name.lower(): value for name, value in model_headers(os.environ.get(MODEL_HEADERS_ENV)).items()}
    if configured.get(_TAGS_HEADER) and _TAGS_HEADER in attribution:
        attribution = {**attribution, _TAGS_HEADER: _join_tags(configured[_TAGS_HEADER], attribution[_TAGS_HEADER])}
    return {name.lower(): value for layer in (headers, configured, attribution) for name, value in layer.items()}


def _chat_call_usage(response: Any) -> dict[str, Any] | None:
    """A chat completion's counts, read as ``Usage.from_model_response`` reads one, with its reasoning and the
    service tier the completion names beside its usage; None without any counts."""
    usage = response.get("usage") if isinstance(response, dict) else None
    if not isinstance(usage, dict) or not usage:
        return None
    read = Usage.from_model_response(usage, service_tier=response.get("service_tier"))
    if read.input_tokens is None and read.output_tokens is None:
        return None
    reasoning = (usage.get("completion_tokens_details") or {}).get("reasoning_tokens")
    return {"input_tokens": read.input_tokens, "output_tokens": read.output_tokens,
            "cache_read_tokens": read.cache_read_tokens, "cache_write_tokens": read.cache_write_tokens,
            "reasoning_tokens": reasoning if isinstance(reasoning, int) else None,
            **{name: value for name in SERVICE_LEVEL_FIELDS if (value := getattr(read, name)) is not None}}


def _answer(uploaded: Uploaded) -> dict[str, Any]:
    """An upload, as agent-env reads it back."""
    return uploaded.model_dump(mode="json")


class _RelayedAnswer:
    """One answer relayed from LiteLLM: ``chunks()`` yields its bytes as they arrive, and ``close()`` records the call
    in ``calls`` (counted from the whole answer, or refused when it broke off or never finished), stops counting it
    running and closes the connection, once, whether or not the answer was ever read.

    An answer that breaks off ends the stream rather than raising: the CLI retries a stream that stops without a
    finish reason, but not a connection the server tears down. The CLI also tears down, without retrying, a body
    silent for 300 s, which a model writing one long tool call can be. So while LiteLLM is silent between events the
    CLI gets a bare newline every ``_KEEPALIVE_S``, which its parser skips; a model that never speaks again is cut
    by LiteLLM's read timeout, and one silent for ``_STALL_S`` inside a half-sent event, where a newline would
    corrupt it, is ended short."""

    def __init__(self, client: httpx.AsyncClient, upstream: httpx.Response, calls: _Calls | None,
                 model: str | None) -> None:
        self._client, self._upstream, self._calls, self._model = client, upstream, calls, model
        self._received = bytearray()
        self._ended = False
        self._closed = False

    async def chunks(self) -> AsyncIterator[bytes]:
        pieces = self._upstream.aiter_bytes()
        pending: asyncio.Future[bytes] | None = None
        silent_s = 0.0
        try:
            while True:
                pending = pending or asyncio.ensure_future(anext(pieces))
                done, _ = await asyncio.wait({pending}, timeout=_KEEPALIVE_S)
                if not done:
                    silent_s += _KEEPALIVE_S
                    if self._between_events():
                        yield b"\n"
                    elif silent_s >= _STALL_S:
                        logger.warning("gemini: upstream went silent mid-event for %ds, ending the answer short so "
                                       "the CLI retries it event=litellm_upstream_stall", _STALL_S,
                                       extra={"event": "litellm_upstream_stall", "proxy": "gemini",
                                              "model": self._model})
                        return
                    continue
                try:
                    chunk = pending.result()
                except StopAsyncIteration:
                    break
                pending, silent_s = None, 0.0
                self._received += chunk
                yield chunk
            self._ended = True
        except httpx.HTTPError as e:
            _log_transport_error("gemini", e)
        finally:
            if pending is not None and not pending.done():
                pending.cancel()
                await asyncio.gather(pending, return_exceptions=True)
            await self.close()

    def _between_events(self) -> bool:
        return not self._received or self._received.endswith((b"\n\n", b"\r\n\r\n"))

    async def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        try:
            if self._calls is not None:
                self._calls.running -= 1
                self._calls.record(via="passthrough", model=self._model,
                                   status=self._upstream.status_code if self._ended else None,
                                   counts=native_call_usage(bytes(self._received)) if self._ended else None)
        finally:
            try:
                await self._upstream.aclose()
            finally:
                await self._client.aclose()


class _RelayedAnswerResponse(StreamingResponse):
    """A relayed answer streamed to the CLI, closed when the response ends however it ends: before its first chunk
    (closing a generator that never started skips its ``finally``), or when a CLI that hangs up cancels a blocked
    send rather than the iterator."""

    def __init__(self, answer: _RelayedAnswer, *, status_code: int, headers: dict[str, str]) -> None:
        super().__init__(answer.chunks(), status_code=status_code, headers=headers)
        self._answer = answer

    async def __call__(self, scope: Any, receive: Any, send: Any) -> None:
        try:
            await super().__call__(scope, receive, send)
        finally:
            try:
                await self.body_iterator.aclose()
            finally:
                await self._answer.close()


async def _vertex_openai_bridge(
    rest: str, request: Request, base: str, route_model: str, project_id: str | None, task_id: str | None,
    calls: _Calls,
) -> Response:
    """Translate the CLI's native-Gemini generate call into an OpenAI
    /v1/chat/completions call whose `model` is the provider-prefixed route
    string (e.g. vertex_ai/global/gemini-3.1-pro-preview) — the only endpoint
    that reaches Vertex — then translate the response back to a single native
    Gemini GenerateContentResponse (SSE-framed when the CLI asked for
    streamGenerateContent). Attribution headers are injected identically to the
    passthrough path so cost tagging is preserved. The call is recorded in ``calls``, with the counts its chat
    completion carried, read before the translation drops the cache and the reasoning."""
    body = await request.body()
    try:
        greq = json.loads(body) if body else {}
    except json.JSONDecodeError:
        greq = {}
    oai_req = gemini_request_to_openai(greq, route_model)
    headers = _upstream_headers({
        "Authorization": f"Bearer {os.environ.get('LITELLM_API_KEY', '')}",
        "Content-Type": "application/json",
    }, project_id, task_id)
    status = None
    try:
        async with httpx.AsyncClient(timeout=_DEFAULT_TIMEOUT_S) as client:
            async with client.stream("POST", f"{base}/v1/chat/completions",
                                     headers=headers, content=json.dumps(oai_req).encode()) as upstream:
                status = upstream.status_code
                await upstream.aread()
    except httpx.HTTPError as e:
        calls.record(via="bridge", model=route_model, status=status, counts=None)
        raise HTTPException(status_code=502, detail=f"vertex bridge upstream failed: {_log_transport_error('vertex bridge', e)}")
    if upstream.status_code >= 400:
        calls.record(via="bridge", model=route_model, status=status, counts=None)
        _log_upstream_error("vertex bridge", upstream)
        return Response(
            content=upstream.content, status_code=upstream.status_code,
            media_type=upstream.headers.get("content-type", "application/json"),
        )
    try:
        oai_resp = upstream.json()
    except json.JSONDecodeError:
        calls.record(via="bridge", model=route_model, status=status, counts=None)
        raise HTTPException(status_code=502, detail="vertex bridge: non-JSON upstream response")
    calls.record(via="bridge", model=route_model, status=status, counts=_chat_call_usage(oai_resp))
    gresp = openai_response_to_gemini(oai_resp)
    if wants_sse(rest, request.query_params.get("alt")):
        payload = f"data: {json.dumps(gresp)}\n\n".encode()
        return Response(content=payload, media_type="text/event-stream")
    return Response(content=json.dumps(gresp).encode(), media_type="application/json")


@a2a_agent(
    identity=AgentIdentity(
        name="Gemini",
        description="A2A-compliant wrapper around the Google Gemini CLI.",
        version="1.0.0",
        # The wrapper materializes any FilePart to disk and injects `@<path>` into
        # the prompt; gemini-cli auto-attaches the bytes as inline data to the
        # Gemini API call. Modes below are functionally validated end-to-end by
        # the A2A modality probe (see `verify_a2a_modalities.py`).
        input_modes=(
            "text",
            "image/png", "image/jpeg", "image/gif", "image/webp",
            "audio/wav", "audio/mpeg", "audio/mp4", "audio/ogg",
            "application/pdf",
            "video/mp4",
        ),
        output_modes=("text",),
        skills=(
            AgentSkill(
                id="gemini",
                name="gemini",
                description="Runs the Google Gemini CLI with full tool access (shell, file edits, web).",
                tags=["coding", "agent"],
            ),
        ),
    ),
    config=GeminiConfig,
    config_description="Set or read agent configuration such as model, role, and allowed tools.",
    extensions=(
        enable(
            INSTALL_V1,
            description=(
                "Commands to install this agent into a running task container, "
                "or directly onto a task VM (host mode)."
            ),
            install_commands=_INSTALL_COMMANDS,
            optional_params=["control_token"],
            required_params=["container", "work_dir", "agent_ctx_tar", "a2a_port", *_ENDPOINT_PARAMS],
            install_commands_host=_INSTALL_COMMANDS_HOST,
            a2a_port=8000,
            optional_params_host=["control_token"],
            required_params_host=["work_dir", "agent_ctx_tar", "a2a_port", "agent_name", *_ENDPOINT_PARAMS],
            workdir_host=_HOST_WORKDIR,
            user_host="root",
        ),
        enable(
            ATTRIBUTION_PROBE_V1,
            description=(
                "Read back the LiteLLM attribution headers the agent most recently emitted on an "
                "outbound LLM call. Used by the agent-env runtime attribution validator."
            ),
        ),
        enable(
            TRAJECTORY_V1,
            live=True,
            native=TRAJECTORY_FORMAT,
            atif=GeminiAtif,
            description=(
                "Retrieve a task's Gemini stream-json trajectory, also while it runs; atif/1 when the run prescribes it."
            ),
        ),
        enable(MCP_CONFIG_V1, description="Register MCP servers the Gemini CLI should connect to."),
        enable(SKILL_CONFIG_V1, description="Register a skill loaded by the Gemini CLI from ~/.gemini/skills/."),
        enable(
            PEER_AGENTS_V1,
            description="Delegate to the task's other agents: the CLI reaches them through the SDK's peer_agents MCP tools.",
        ),
        enable(
            SNAPSHOT_V1,
            description=(
                "Capture and restore Gemini CLI session transcripts, and, where the host has GNU tar, "
                "each tool call's writes as a changelog to replay onto a fresh agent, via agent-env's "
                "object-transfer grants."
            ),
        ),
        enable(
            TRIGGERS_V1,
            description=(
                "Register a typed trigger script and decide the stakeholder reply per turn "
                "(step / env_trigger / conversational / all / any conditions -> say / end actions)."
            ),
        ),
    ),
    lifespan=lifespan,
)
class GeminiAgent(DurableSessionRefs, AgentEnvAgent):
    """Bridges A2A tasks onto the `gemini` CLI."""

    def __init__(self) -> None:
        # Per-context_id locks so a snapshot save sees an at-rest session transcript
        # while a turn is mid-flight. Held around the run_gemini call; save tries to
        # acquire with a 50ms timeout -> 409 if a turn is running.
        self._context_locks: dict[str, asyncio.Lock] = {}
        self._context_locks_guard = asyncio.Lock()
        self._active_contexts: set[str] = set()
        # Each running turn's route, by the token its CLI's model calls name.
        self._routes: dict[str, _Route] = {}
        # Every session a turn's init event named, bound or not: a first turn that saw no init of its own never takes
        # one of these for its session.
        self._claimed_sessions: set[str] = set()

    async def _context_lock(self, context_id: str) -> asyncio.Lock:
        async with self._context_locks_guard:
            lock = self._context_locks.get(context_id)
            if lock is None:
                lock = asyncio.Lock()
                self._context_locks[context_id] = lock
            return lock

    async def run(self, request: TaskRequest[GeminiConfig]) -> TaskResult:
        # The CLI's stream-json events, appended as it prints them, are the turn's
        # trajectory: readable while it runs, and its final record once it ends.
        request.trajectory.set_format(TRAJECTORY_FORMAT)
        # TextPart -> prompt text; FilePart -> materialized path that the bridge
        # will reference via `@<path>` in the prompt. A caller's DataPart is ignored.
        text_chunks: list[str] = []
        attachment_paths: list[str] = []
        try:
            for part in request.parts:
                if isinstance(part, TextPart):
                    text_chunks.append(part.text or "")
                elif isinstance(part, FilePart):
                    attachment_paths.append(await materialize_file_part(part, INPUTS_DIR / request.task_id))
        except FilePartMaterializeError as e:
            logger.error(f"FilePart materialization failed: {e}", exc_info=True)
            return (
                TaskResult.builder()
                .failed("filepart_error", str(e)[:_ERROR_MESSAGE_LIMIT])
                .add_text(str(e))
                .build()
            )

        user_text = "\n".join(c for c in text_chunks if c)
        cfg = request.config
        context_id = request.context_id
        ctx_lock = await self._context_lock(context_id)
        async with ctx_lock:
            # Under the guard a changelog apply holds throughout, so no turn starts on a workspace being restored.
            async with self._context_locks_guard:
                self._active_contexts.add(context_id)
            token = uuid.uuid4().hex
            route = self._routes[token] = _Route(cfg.model, cfg.project_id, cfg.task_id,
                                                 _Calls(sink=request.trajectory.append))
            own = self.session_ref_for_context(context_id)
            try:
                with run_settings(request.mcp_servers, cfg.role, cfg.system_prompt,
                                  web_tools=cfg.web_tools) as settings:
                    base_url = None
                    if os.environ.get("LITELLM_BASE_URL"):
                        port = os.environ.get("A2A_PORT") or "8000"
                        base_url = f"http://127.0.0.1:{port}{_LITELLM_PROXY_PATH}/{token}"
                    # The prompt travels on argv, so one past Linux's 128 KiB per-argument
                    # limit fails the spawn with E2BIG, answered as an infra_error.
                    result = await run_gemini(
                        prompt=user_text,
                        session_id=own,
                        # gemini-cli embeds --model in the native Gemini API URL path;
                        # a provider-prefixed route model (vertex_ai/...) crashes the
                        # @google/genai client on the slashes. Hand the CLI a bare id
                        # and let the /litellm-gemini proxy route the real model via the
                        # OpenAI-compat endpoint (the only path that reaches Vertex).
                        model=cli_model(cfg.model),
                        attachment_paths=attachment_paths or None,
                        timeout_s=cfg.timeout_seconds,
                        event_callback=lambda event: self._on_event(event, request),
                        env=cli_env(os.environ, system_settings=settings, base_url=base_url),
                        cwd=GEMINI_CWD,
                        other_sessions=lambda: {*self.bound_session_refs(), *self._claimed_sessions} - {own},
                        aux_callback=request.trajectory.aux if _builds_atif(request) else None,
                    )
            except Exception as e:
                logger.error(f"gemini CLI invocation raised: {e}", exc_info=True)
                self._routes.pop(token, None)
                failed = (TaskResult.builder()
                          .failed("infra_error", str(e)[:_ERROR_MESSAGE_LIMIT], error_type="infra_error")
                          .add_text(str(e)))
                if route.calls.records or route.calls.running:
                    failed.usage(await self._calls_usage(route.calls, 0, [], route.model))
                return failed.build()
            finally:
                self._routes.pop(token, None)
                self._active_contexts.discard(context_id)

        usage = await self._calls_usage(route.calls, result.tool_call_count, result.trajectory, route.model)

        if result.session_id:
            self.set_session_ref_for_context(context_id, result.session_id)
        builder = TaskResult.builder()
        if result.error:
            builder.failed("cli_error", result.error[:_ERROR_MESSAGE_LIMIT])
        else:
            builder.succeeded()
        return (
            builder
            # A turn that fails before any assistant text has an empty response;
            # fall back to the error so the TextPart is not blank.
            .add_text(result.response or (result.error or ""))
            .add_data({"tool_call_count": result.tool_call_count})
            .session_ref(result.session_id or None)
            .usage(usage)
            .build()
        )

    @staticmethod
    async def _calls_usage(calls: _Calls, tool_calls: int, trajectory: list[dict], model: str | None) -> Usage:
        """The turn's usage, once its calls have settled."""
        await _settled(calls)
        return _turn_usage(calls, tool_calls, trajectory, model)

    def _on_event(self, event: dict, request: TaskRequest[GeminiConfig]) -> None:
        if event.get("type") == "init" and event.get("session_id"):
            self._claimed_sessions.add(event["session_id"])
        request.trajectory.append(event)

    @extension(MCP_CONFIG_V1.add)
    async def add_mcp_server(self, request: McpAddRequest) -> dict[str, Any]:
        # Gemini splits mcp_<server>_<tool> on the first "_", so an alias keeps none.
        name = (request.name or "").replace("_", "") or _generate_mcp_name()
        return await self.default_handlers.call(MCP_CONFIG_V1.add, request.model_copy(update={"name": name}))

    @extension(MCP_CONFIG_V1.list)
    async def list_mcp_servers(self) -> dict[str, Any]:
        return await self.default_handlers.call(MCP_CONFIG_V1.list)

    @extension(ATTRIBUTION_PROBE_V1.probe)
    async def probe_attribution(self) -> AttributionProbeResponse:
        """The most recent LiteLLM attribution headers the proxy emitted.

        Used by agent-env's runtime attribution validator to confirm that
        project_id/task_id from /ext/agent-config actually reached an outbound model
        call."""
        snapshot = get_last_attribution_snapshot()
        return AttributionProbeResponse(
            last_seen_attribution={
                key: value for key, value in snapshot.items() if key != "last_seen_at_utc" and isinstance(value, str)
            },
            last_seen_at_utc=snapshot.get("last_seen_at_utc"),
        )

    @extension(SKILL_CONFIG_V1.add.inline)
    async def add_inline_skill(self, request: InlineSkillRequest) -> SkillAddResponse:
        return await install_skill(request, SKILLS_DIR)

    @extension(SKILL_CONFIG_V1.add.bundle)
    async def add_bundle_skill(self, request: BundleSkillRequest) -> SkillAddResponse:
        return await install_skill(request, SKILLS_DIR)

    @extension(SNAPSHOT_V1.save)
    async def save_snapshot(self, request: ObjectSnapshotSaveRequest) -> ObjectSnapshotSaveResponse:
        """Capture the Gemini session transcript for `context_id` through agent-env's
        write grants.

        Gemini writes one transcript per session at
        <GEMINI_HOME>/tmp/<projectIdentifier>/chats/session-<ISO-ts>-<sid[:8]>.json{,l}.
        The projectIdentifier slug is per-cwd. We find the file by matching
        `session-*-<sid[:8]>.*` and verifying its `sessionId`. The bytes go to the
        "trajectory" object as-is. A gemini snapshot is the transcript alone, so
        "workspace" is written empty: agent-env requires both objects to exist after
        the answer.
        """
        context_id = request.context_id
        if not context_id:
            raise HTTPException(status_code=400, detail="context_id is required")
        session_id = self.session_ref_for_context(context_id)
        if session_id is None:
            raise HTTPException(status_code=404, detail=f"No active session for context_id '{context_id}'")

        ctx_lock = await self._context_lock(context_id)
        try:
            await asyncio.wait_for(ctx_lock.acquire(), timeout=_SNAPSHOT_LOCK_TIMEOUT_S)
        except asyncio.TimeoutError:
            raise HTTPException(status_code=409, detail="session is mid-turn; retry after current turn completes")
        try:
            jsonl_path = find_session_file(session_id, cwd=GEMINI_CWD)
            if jsonl_path is None:
                raise HTTPException(
                    status_code=500,
                    detail=(
                        f"no session JSONL found for session_id={session_id} — "
                        f"diag: {json.dumps(_session_diagnostics(session_id))}"
                    ),
                )
            # Byte-faithful capture — gemini's JSONL contains fields (e.g.
            # `directories`) we can't always reconstruct from a `.json -> .jsonl`
            # conversion, so we upload the source bytes as-is and let load
            # preserve the same on-disk format when planting on the target.
            jsonl_bytes = jsonl_path.read_bytes()
        finally:
            ctx_lock.release()

        uploaded = {"trajectory": _answer(await upload(request.objects.trajectory, jsonl_bytes))}
        if request.objects.workspace is not None:
            uploaded["workspace"] = _answer(await upload(request.objects.workspace, b""))
        logger.info(f"Snapshot saved: context_id={context_id} session_id={session_id} -> object-transfer grants")
        return ObjectSnapshotSaveResponse.model_validate({"context_id": context_id, "objects": uploaded})

    @extension(SNAPSHOT_V1.load)
    async def load_snapshot(self, request: ObjectSnapshotLoadRequest) -> ObjectSnapshotLoadResponse:
        """Restore a Gemini session transcript under a (possibly caller-specified) context_id.

        Reads the "trajectory" object, mints a fresh session_id, rewrites the
        transcript's `sessionId`, writes it under
        <GEMINI_HOME>/tmp/<slug>/chats/session-<now-ts>-<new_sid[:8]>.<ext>, and binds
        target_context_id -> new_session_id. Next message/send for that context will pass
        `-r <new_session_id>` and gemini finds it by scanning the chats dir for a
        matching sessionId. The "workspace" object a gemini save writes is always
        empty, so it is not fetched.

        Requires a project slug for the CLI's cwd (the lifespan bootstraps one, and
        gemini allocates one on its first invocation; if missing here we 503 and the
        caller can retry after a warm-up prompt).
        """
        target_context_id = request.target_context_id
        if target_context_id is not None:
            if not target_context_id:
                raise HTTPException(status_code=400, detail="target_context_id must be a non-empty string")
            new_context_id = target_context_id
        else:
            new_context_id = uuid.uuid4().hex
        new_session_id = str(uuid.uuid4())

        chats = chats_dir_for_cwd(GEMINI_CWD)
        if chats is None:
            raise HTTPException(
                status_code=503,
                detail=(
                    f"gemini project slug not yet allocated for cwd={GEMINI_CWD!r}; "
                    "send any message to this agent first to bootstrap projects.json"
                ),
            )

        raw_bytes = await read_object_bytes(request.objects.trajectory)
        # Detect source format ('.json' single object or '.jsonl' multi-line) and
        # rewrite sessionId in-place. The source may be either depending on
        # whether the original session had been resumed before snapshotting —
        # gemini writes `.json` on first turn and auto-migrates to `.jsonl` on
        # resume.
        try:
            source_format = detect_format(raw_bytes)
            rewritten_bytes = rewrite_session_id(raw_bytes, new_session_id)
        except (UnicodeDecodeError, json.JSONDecodeError, ValueError) as e:
            raise HTTPException(status_code=400, detail=f"failed to rewrite sessionId: {e}")

        target_path = _plant_transcript(chats, new_session_id, source_format, rewritten_bytes)
        async with self._context_locks_guard:
            if self.session_ref_for_context(new_context_id) is not None:
                target_path.unlink(missing_ok=True)
                raise HTTPException(
                    status_code=409,
                    detail=f"context_id '{new_context_id}' is already bound — retry with a different target_context_id",
                )
            self.set_session_ref_for_context(new_context_id, new_session_id)

        logger.info(
            f"Snapshot loaded: object-transfer grants -> context_id={new_context_id} "
            f"session_id={new_session_id} (file={target_path})"
        )
        return ObjectSnapshotLoadResponse(context_id=new_context_id)

    async def litellm_gemini_proxy(self, request: Request) -> Response:
        """Forward one run's model call to LiteLLM with that run's attribution headers."""
        route = self._routes.get(request.path_params["token"])
        if route is None:
            raise HTTPException(status_code=404, detail="no running turn has this proxy route")
        rest = request.path_params["rest"]
        base = _api_root(os.environ.get("LITELLM_BASE_URL") or "")
        if not base:
            raise HTTPException(status_code=503, detail="LITELLM_BASE_URL not set; cannot forward gemini model calls")
        # Provider-prefixed route models (vertex_ai/...) can't traverse the /gemini
        # passthrough (AI-Studio-bound) — bridge their generate calls to the
        # OpenAI-compat endpoint instead. Everything else (countTokens, the native
        # AI-Studio models) keeps the verbatim passthrough below.
        route_model = (route.model or "").strip()
        if not is_generate_path(rest):
            return await self._passthrough(request, rest, base, route, None)
        if not needs_openai_route(route_model):
            return await self._passthrough(request, rest, base, route, route.calls)
        route.calls.running += 1
        try:
            return await _vertex_openai_bridge(rest, request, base, route_model, route.project_id,
                                               route.task_id, route.calls)
        finally:
            route.calls.running -= 1

    @staticmethod
    async def _passthrough(request: Request, rest: str, base: str, route: _Route, calls: _Calls | None) -> Response:
        """Forward a call verbatim to LiteLLM's /gemini route, a successful answer streamed back as its bytes arrive;
        a generate call is recorded in ``calls`` once its answer has ended, and counted running until then.

        The CLI gives up on a call that sends nothing for 300 s (gemini-cli's fetch dispatcher), so an answer held
        here until it was whole failed every call the model took longer than that to finish, and with it the turn."""
        fwd_headers = _upstream_headers(
            {k: v for k, v in request.headers.items() if k.lower() not in _PROXY_DROP_REQ_HEADERS},
            route.project_id, route.task_id,
        )
        body, textualized = _textualize_mislabeled_media(await request.body())
        if textualized:
            logger.info("gemini: sent %d tool files whose bytes aren't their declared type as text", textualized)
        model = call_model(rest)
        client: httpx.AsyncClient | None = None
        streaming = False
        if calls is not None:
            calls.running += 1
        try:
            client = httpx.AsyncClient(timeout=_DEFAULT_TIMEOUT_S)
            try:
                upstream = await client.send(
                    client.build_request(request.method, f"{base}/gemini/{rest}", params=request.query_params,
                                         headers=fwd_headers, content=body),
                    stream=True,
                )
            except httpx.HTTPError as e:
                if calls is not None:
                    calls.record(via="passthrough", model=model, status=None, counts=None)
                raise HTTPException(status_code=502,
                                    detail=f"gemini upstream request failed: {_log_transport_error('gemini', e)}")
            if upstream.status_code >= 400:
                try:
                    await upstream.aread()
                except httpx.HTTPError as e:
                    if calls is not None:
                        calls.record(via="passthrough", model=model, status=None, counts=None)
                    raise HTTPException(status_code=502,
                                        detail=f"gemini upstream request failed: {_log_transport_error('gemini', e)}")
                finally:
                    await upstream.aclose()
                _log_upstream_error("gemini", upstream)
                unsigned = _rejected_signature(upstream) and _skip_thought_signatures(body)
                if unsigned:
                    logger.warning("gemini: Google rejected a thought signature; resending with %d signatures "
                                   "replaced by %s", unsigned[1], _SKIP_THOUGHT_SIGNATURE)
                    try:
                        upstream = await client.send(
                            client.build_request(request.method, f"{base}/gemini/{rest}",
                                                 params=request.query_params, headers=fwd_headers,
                                                 content=unsigned[0]),
                            stream=True,
                        )
                    except httpx.HTTPError as e:
                        if calls is not None:
                            calls.record(via="passthrough", model=model, status=None, counts=None)
                        raise HTTPException(status_code=502,
                                            detail=f"gemini upstream request failed: {_log_transport_error('gemini', e)}")
            resp_headers = {k: v for k, v in upstream.headers.items() if k.lower() not in _PROXY_DROP_RESP_HEADERS}
            if upstream.status_code >= 400:
                if not upstream.is_closed:
                    try:
                        await upstream.aread()
                    except httpx.HTTPError as e:
                        if calls is not None:
                            calls.record(via="passthrough", model=model, status=None, counts=None)
                        raise HTTPException(status_code=502,
                                            detail=f"gemini upstream request failed: {_log_transport_error('gemini', e)}")
                    finally:
                        await upstream.aclose()
                    _log_upstream_error("gemini", upstream)
                if calls is not None:
                    calls.record(via="passthrough", model=model, status=upstream.status_code, counts=None)
                return Response(content=upstream.content, status_code=upstream.status_code, headers=resp_headers)
            streaming = True
            return _RelayedAnswerResponse(_RelayedAnswer(client, upstream, calls, model),
                                          status_code=upstream.status_code, headers=resp_headers)
        finally:
            if not streaming:
                if calls is not None:
                    calls.running -= 1
                if client is not None:
                    await client.aclose()


class GeminiChangelogAgent(GeminiAgent):
    """With snapshot/v1's changelog, which needs GNU tar's incremental archives."""

    def __init__(self) -> None:
        super().__init__()
        self._changelog = Changelog(default_roots=_changelog_roots(), install_hook=_install_changelog_hook,
                                    resume=self._resume_conversation, directory=changelog_dir(os.environ),
                                    after_apply=_remove_restored_capture_hooks)
        # A changelog is one sequence of tool calls, so while one is captured, turns take turns. A turn reads whether
        # it's captured, and an uncaptured one is counted, under the admission lock an enable holds throughout.
        self._admission = asyncio.Lock()
        self._capture_turn = asyncio.Lock()
        self._capturing = False
        self._uncaptured = 0

    async def run(self, request: TaskRequest[GeminiConfig]) -> TaskResult:
        async with self._admission:
            captured = self._capturing
            if not captured:
                self._uncaptured += 1
        if not captured:
            try:
                return await super().run(request)
            finally:
                self._uncaptured -= 1
        async with self._capture_turn:
            return await super().run(request)

    @extension(SNAPSHOT_V1.changelog.enable)
    async def enable_changelog(self, request: NamespaceChangelogEnableRequest) -> NamespaceChangelogEnableResponse:
        """Capture each tool call's writes, uploaded as <root_path>/<position:06d>.tgz under the grant's limits."""
        async with self._admission:
            if self._uncaptured or self._active_contexts:
                raise HTTPException(status_code=409, detail="cannot enable a changelog while an agent turn is running")
            answer = await self._changelog.enable(request)
            self._capturing = True
        return answer

    @extension(SNAPSHOT_V1.changelog.apply)
    async def apply_changelog(self, request: ObjectChangelogApplyRequest) -> ObjectChangelogApplyResponse:
        """Reconstruct the writable layer from the granted increments, and with `resume_conversation` make the
        restored transcript resumable."""
        if request.target_context_id is not None and not request.target_context_id:
            raise HTTPException(status_code=400, detail="target_context_id must be a non-empty string")
        # Held across the restore, as a snapshot load is: no turn runs on a workspace being rewritten.
        async with self._context_locks_guard:
            if self._active_contexts:
                raise HTTPException(status_code=409, detail="cannot apply a changelog while an agent turn is running")
            return await self._changelog.apply(request)

    async def _resume_conversation(self, target_context_id: str | None, session: str | None) -> str | None:
        """Bind a context to the restored transcript of ``session``, the last applied tool call's, under a fresh
        session id, so the next turn there resumes the rewound conversation; None when no transcript was restored, or
        when it can't be resumed, which leaves the restore itself standing."""
        try:
            return self._bind_restored_transcript(target_context_id, session)
        except Exception as e:
            logger.warning(f"agent-changelog resume failed, the workspace stays restored: {e}")
            return None

    def _bind_restored_transcript(self, target_context_id: str | None, session: str | None) -> str | None:
        candidates = _restored_transcripts()
        # Increments that recorded no session, or whose transcript wasn't restored: the newest is the likeliest.
        source = next((path for path in candidates if session and transcript_session_id(path) == session),
                      max(candidates, key=lambda p: p.stat().st_mtime, default=None))
        if source is None:
            logger.info("agent-changelog resume: no restored transcript")
            return None
        chats = chats_dir_for_cwd(GEMINI_CWD)
        if chats is None:
            logger.info(f"agent-changelog resume: no chats dir for cwd={GEMINI_CWD!r}")
            return None
        raw = source.read_bytes()
        new_session_id = str(uuid.uuid4())
        _plant_transcript(chats, new_session_id, detect_format(raw), rewrite_session_id(raw, new_session_id))
        new_context_id = target_context_id or uuid.uuid4().hex
        self.set_session_ref_for_context(new_context_id, new_session_id)
        logger.info(f"agent-changelog resume: bound context {new_context_id} -> session {new_session_id} "
                    f"(from {source.name})")
        return new_context_id


_TAGS_HEADER = "x-litellm-tags"


def _join_tags(configured: str, run: str) -> str:
    """x-litellm-tags as configured, then each of the run's tags whose key (the part before ``:``) they don't name."""
    tags = [tag.strip() for tag in configured.split(",") if tag.strip()]
    keys = {tag.partition(":")[0] for tag in tags}
    return ",".join([*tags, *(tag for tag in run.split(",") if tag and tag.partition(":")[0] not in keys)])


def agent_for_this_host() -> GeminiAgent:
    """The agent, with the changelog where this host's tar can make its archives."""
    return GeminiChangelogAgent() if gnu_tar() else GeminiAgent()


def build_app(agent: GeminiAgent) -> Starlette:
    """The agent's Starlette app, answering errors with FastAPI's `{"detail": ...}` bodies,
    plus the LiteLLM attribution proxy."""
    app = json_error_bodies(agent.create_app())
    app.add_route(f"{_LITELLM_PROXY_PATH}/{{token}}/{{rest:path}}", agent.litellm_gemini_proxy,
                  methods=_LITELLM_PROXY_METHODS)
    return app


app = build_app(agent_for_this_host())
# agent-env's install/v1 deploys find the install parameters by importing this name from the image.
AGENT_CARD = app.state.agentenv_a2a.card


# How the file types Google parses begin; a file declaring one of these types that doesn't begin so is refused.
_MEDIA_MAGIC = {
    "application/pdf": lambda raw: raw.startswith(b"%PDF"),
    "image/png": lambda raw: raw.startswith(b"\x89PNG"),
    "image/jpeg": lambda raw: raw.startswith(b"\xff\xd8\xff"),
    "image/gif": lambda raw: raw.startswith((b"GIF87a", b"GIF89a")),
    "image/webp": lambda raw: raw.startswith(b"RIFF") and raw[8:12] == b"WEBP",
}


# Google's documented stand-in for a thought signature, which its validator accepts in place of one.
_SKIP_THOUGHT_SIGNATURE = "skip_thought_signature_validator"
_SIGNATURE_KEYS = ("thoughtSignature", "thought_signature")


def _rejected_signature(upstream: httpx.Response) -> bool:
    """Whether Google refused the call over a thought signature it could not validate: Gemini answers
    400 INVALID_THOUGHT_SIGNATURE ("Corrupted thought signature") and the CLI ends the turn on it."""
    return upstream.status_code == 400 and b"INVALID_THOUGHT_SIGNATURE" in upstream.content


def _skip_thought_signatures(body: bytes) -> tuple[bytes, int] | None:
    """The request body with every thought signature in its history replaced by Google's stand-in, and how many
    were; None when it has none or isn't a JSON object. The model loses its earlier reasoning, not the turn."""
    try:
        request = json.loads(body)
    except ValueError:
        return None
    if not isinstance(request, dict):
        return None
    replaced = 0
    for content in request.get("contents") or []:
        parts = content.get("parts") if isinstance(content, dict) else None
        for part in parts if isinstance(parts, list) else []:
            for key in _SIGNATURE_KEYS:
                if isinstance(part, dict) and part.get(key) and part[key] != _SKIP_THOUGHT_SIGNATURE:
                    part[key] = _SKIP_THOUGHT_SIGNATURE
                    replaced += 1
    return (json.dumps(request).encode(), replaced) if replaced else None


def _textualize_mislabeled_media(body: bytes) -> tuple[bytes, int]:
    """The request body with each inlineData part whose bytes don't start as its declared type does turned into text,
    and how many were. A top-level part becomes a text part; one inside a functionResponse's parts (which take only
    data parts) moves into that response as ``attachments_as_text``. A body that isn't a JSON object comes back as it was."""
    try:
        request = json.loads(body)
    except ValueError:
        return body, 0
    if not isinstance(request, dict):
        return body, 0
    changed = 0
    for content in request.get("contents") or []:
        parts = content.get("parts") if isinstance(content, dict) else None
        if not isinstance(parts, list):
            continue
        for i, part in enumerate(parts):
            if not isinstance(part, dict):
                continue
            text = _mislabeled_media_text(part)
            if text is not None:
                parts[i] = {"text": text}
                changed += 1
                continue
            response = part.get("functionResponse")
            nested = response.get("parts") if isinstance(response, dict) else None
            if not isinstance(nested, list):
                continue
            kept, texts = [], []
            for inner in nested:
                inner_text = _mislabeled_media_text(inner) if isinstance(inner, dict) else None
                (texts if inner_text is not None else kept).append(inner_text if inner_text is not None else inner)
            if texts:
                response["parts"] = kept
                if isinstance(response.get("response"), dict):
                    response["response"]["attachments_as_text"] = texts
                else:
                    response["response"] = {"output": response.get("response"), "attachments_as_text": texts}
                changed += len(texts)
    return (json.dumps(request).encode() if changed else body), changed


def _mislabeled_media_text(part: dict) -> str | None:
    """The text to send in place of ``part``'s inlineData when its bytes aren't its declared type, else None."""
    data = part.get("inlineData") or part.get("inline_data")
    if not isinstance(data, dict):
        return None
    mime = str(data.get("mimeType") or data.get("mime_type") or "").lower()
    magic = _MEDIA_MAGIC.get(mime)
    if not magic:
        return None
    try:
        raw = base64.b64decode(data.get("data") or "", validate=False)
    except (ValueError, TypeError):
        raw = b""
    if magic(raw):
        return None
    return f"[The file declared as {mime} is not a valid {mime}; its {len(raw)} bytes, read as text:]\n" + raw.decode(
        "utf-8", errors="replace")
