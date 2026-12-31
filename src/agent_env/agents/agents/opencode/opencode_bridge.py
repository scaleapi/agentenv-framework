"""Subprocess wrapper around the OpenCode CLI (`opencode run`).

Runs one `opencode run --format json` invocation, parses its JSONL event
stream, and returns a structured result.

  - Headless `opencode run` per turn.
  - Per-context isolation via a per-context XDG_DATA_HOME, so a session id
    resumes only *that* conversation.
  - Config is passed per-invocation via OPENCODE_CONFIG_CONTENT (inline JSON
    env var), no config file on disk, so concurrent turns never race, and the
    endpoint's headers, LiteLLM attribution and the current MCP server set are
    baked in per call. OpenCode talks to the LiteLLM endpoint through a provider
    it bundles: a Claude model's Anthropic Messages API and an OpenAI GPT
    model's Responses API, as Claude Code and Codex call them, and any other
    model's chat completions (``model_api``).
"""
from __future__ import annotations

import asyncio
import base64
import contextlib
import csv
import hashlib
import io
import itertools
import json
import logging
import os
import posixpath
import re
import secrets
import signal
import sqlite3
import subprocess
import tempfile
import threading
import time
import xml.etree.ElementTree as ET
import zipfile
import zlib
from collections.abc import Awaitable, Callable, Iterator, Mapping
from dataclasses import dataclass, field, replace
from datetime import datetime, timedelta, timezone
from datetime import time as time_of_day
from pathlib import Path
from typing import IO, Literal

from aiohttp import ClientSession, ClientTimeout, web
from jsonschema import Draft202012Validator, SchemaError, ValidationError
from pydantic import BaseModel, ConfigDict, model_validator
from yarl import URL

from agent_egress import clock_armed, egress_env
from agentenv_protocol.a2a_agent import Usage
from agentenv_protocol.a2a_agent.clock import follows
from model_relay import Calls, model_relay
from opencode_api import (ANTHROPIC_BETAS, CLAUDE_OUTPUT_TOKENS, LEARNED, PROVIDER_PACKAGES, adapt, adapted, model_api, model_options,
                          resend, sent)
from opencode_date import env_date_rewrite

logger = logging.getLogger(__name__)

# The model a run uses when neither the task nor the agent-config names one; the
# provider forwards it verbatim as the model.
DEFAULT_MODEL = os.environ.get("OPENCODE_MODEL", "anthropic/claude-sonnet-5-5")
ERROR_MESSAGE_LIMIT = 4000
ROLE_HEADER = "AgentEnv-Role"
# What agent-env gives an agent for [model.headers]: a JSON object of header names to values.
MODEL_HEADERS_ENV = "LITELLM_EXTRA_HEADERS"
# OpenCode's experimental flag for its output-token cap (32,000 by default), which alone caps a model whose
# limit.output is 0 or absent; the config declares limit.output 0 (_compaction_limit). opencode_output_cap_test.py checks
# the name against the pinned CLI, which ignores unknown ones.
OUTPUT_TOKEN_MAX_ENV = "OPENCODE_EXPERIMENTAL_OUTPUT_TOKEN_MAX"

# The input a model declares to the CLI: OPENCODE_INPUT_MODALITIES, comma-separated (e.g. "text"), else text alone for a
# model TEXT_ONLY_MODELS names, else text and images. The CLI sends an image (an attachment, a tool result's image) only
# to a model that declares image input, and gives a text-only model "ERROR: Cannot read image" in its place instead, so
# an endpoint that refuses image parts (400) never gets one (opencode-ai 1.17.18).
INPUT_MODALITIES_ENV = "OPENCODE_INPUT_MODALITIES"
_MODALITIES = ("text", "audio", "image", "video", "pdf")
DEFAULT_INPUT_MODALITIES = ("text", "image")
# Models known to refuse image input, matched anywhere in the model name so any gateway prefix or region matches.
TEXT_ONLY_MODELS = ("amazon.ergo-",)

# Root under which each A2A context_id gets its own OpenCode data dir; lives
# under $HOME so host-mode instances don't share session state.
SESSIONS_ROOT = os.environ.get("OPENCODE_SESSIONS_ROOT") or os.path.join(os.environ.get("HOME", "/data"), "sessions")
_CLI_TIMEOUT_S = 120
# Where the CLI keeps a context's sessions under its data dir, a sub-agent's with the rest (opencode-ai 1.17.18).
SESSION_STORE = Path("share") / "opencode" / "opencode.db"
# The event the CLI prints for each kind of part it prints.
_PART_EVENTS = {"step-start": "step_start", "reasoning": "reasoning", "text": "text", "tool": "tool_use",
                "step-finish": "step_finish"}

# The CLI version OpenCodeTool names the tools of; a test holds it to package.json's opencode-ai.
TOOLS_CLI_VERSION = "1.17.18"
# The CLI's own tools, by the permission names that remove them from the model's tool list. `edit` covers `write` and
# `apply_patch` too, which the CLI offers in its place for some models, so neither can be selected alone. `question`
# is left out: it is denied on every turn, so a headless run never waits for a human. Which tools the CLI offers by
# default depends on the model and its flags (`lsp`, `websearch` and `plan_exit` are off by default), and its MCP
# resource tools come only with MCP servers, under `read`.
OpenCodeTool = Literal["bash", "edit", "glob", "grep", "lsp", "plan_exit", "read", "skill", "task", "todowrite",
                       "webfetch", "websearch"]


class OpenCodeTools(BaseModel):
    """The protocol's ``BuiltinTools[OpenCodeTool]``, which the image's protocol floor doesn't have yet: the same
    fields and checks, so the card's schema is the same."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    disable: Literal["*"] | list[OpenCodeTool] | None = None
    only: list[OpenCodeTool] | None = None

    @model_validator(mode="after")
    def _one_of(self) -> OpenCodeTools:
        if (self.disable is None) == (self.only is None):
            raise ValueError("builtin_tools takes exactly one of disable and only")
        return self


def _base_url(environ: Mapping[str, str]) -> str:
    """The endpoint's chat-completions root: LITELLM_BASE_URL may end in /v1 or not."""
    base = (environ.get("LITELLM_BASE_URL") or "").rstrip("/")
    return base if base.endswith("/v1") else f"{base}/v1"


def context_data_dir(context_id: str) -> Path:
    """Per-context OpenCode data dir. A stable short hash keeps the path clean
    and filesystem-safe regardless of the context_id's charset."""
    ctx_hash = hashlib.sha1(context_id.encode()).hexdigest()[:16]
    return Path(SESSIONS_ROOT) / ctx_hash


def _context_xdg(context_id: str) -> dict[str, str]:
    """Per-context XDG data/state dirs so each conversation's session store is
    isolated. cache/config (binary + skills) stay global (inherited from env)."""
    data_dir = context_data_dir(context_id)
    (data_dir / "share").mkdir(parents=True, exist_ok=True)
    (data_dir / "state").mkdir(parents=True, exist_ok=True)
    return {"XDG_DATA_HOME": str(data_dir / "share"), "XDG_STATE_HOME": str(data_dir / "state")}


def cli_env(context_id: str, environ: Mapping[str, str] = os.environ, *, mcp_servers: dict[str, dict] | None = None,
            clock_armed: bool = False) -> dict[str, str]:
    """The CLI's environment for ``context_id``: this process's, with the context's own data and state dirs, and on an
    armed clock the egress proxy (``egress_env``) for the model endpoint and the env's MCP servers, which the CLI
    connects to itself. Where the image follows the env's clock, the CLI starts on real time, since it orders a
    session's messages by when they were written and takes no time before 1970; what it starts still reads the env's
    time, and the turn's relay tells the model the env's date (``opencode_date``)."""
    urls = [environ.get("LITELLM_BASE_URL", ""), *(info["url"] for info in (mcp_servers or {}).values())]
    return {**environ, **_context_xdg(context_id), **egress_env(environ, urls, armed=clock_armed),
            **({"AGENTENV_REAL_TIME": "1"} if follows() else {})}


async def _communicate(*cmd: str, env: Mapping[str, str], timeout_s: int, stdout_file: IO[bytes] | None = None
                      ) -> tuple[int, bytes, bytes]:
    """Run a short CLI command to its end; one that outlives ``timeout_s`` is killed. Its stdout goes through
    ``stdout_file`` when one is given, and is read back from it."""
    proc = await asyncio.create_subprocess_exec(
        *cmd, stdout=stdout_file or asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE, env=dict(env),
    )
    try:
        out, err = await asyncio.wait_for(proc.communicate(), timeout=timeout_s)
    except BaseException:
        with contextlib.suppress(ProcessLookupError):
            proc.kill()
        await proc.wait()
        raise
    if stdout_file is not None:
        stdout_file.seek(0)
        out = await asyncio.to_thread(stdout_file.read)
    return proc.returncode, out, err


async def export_session(context_id: str, session_id: str, timeout_s: int = _CLI_TIMEOUT_S) -> bytes:
    """`opencode export <session_id>` for the given context: the transcript JSON bytes.

    Its stdout is a file, not a pipe: the CLI exits without waiting for a pipe to drain, so a piped export stops at
    the pipe's buffer size."""
    env = cli_env(context_id, clock_armed=clock_armed())
    with tempfile.TemporaryFile() as stdout_file:
        code, out, err = await _communicate(
            "opencode", "export", session_id, env=env, timeout_s=timeout_s, stdout_file=stdout_file,
        )
    if code != 0:
        raise RuntimeError(f"opencode export failed: {err.decode(errors='replace')[:300]}")
    return out


async def import_session(context_id: str, json_path: str, timeout_s: int = _CLI_TIMEOUT_S) -> str | None:
    """`opencode import <json_path>` into the given context's data dir: the imported session id, from
    'Imported session: <id>'."""
    env = cli_env(context_id, clock_armed=clock_armed())
    code, out, err = await _communicate("opencode", "import", json_path, env=env, timeout_s=timeout_s)
    if code != 0:
        raise RuntimeError(f"opencode import failed: {err.decode(errors='replace')[:300]}")
    # Match the session-id token directly: the "Imported session: <id>" line is
    # ANSI-colorized, so a greedy \S+ would capture escape codes with the id.
    match = re.search(r"ses_[A-Za-z0-9]+", out.decode(errors="replace"))
    return match.group(0) if match else None


@dataclass
class OpencodeResult:
    response: str
    tool_call_count: int
    session_id: str | None
    trajectory: list[dict] = field(default_factory=list)
    error: str | None = None
    error_code: str | None = None
    structured_output: object | None = None
    # What the turn's model calls used, as its model relay counted them.
    usage: Usage | None = None
    # The CLI runs the turn took: more than one when it was resumed after the endpoint broke a stream.
    attempts: int = 1
    # The steps, OpenCode's model requests, the turn's runs finished.
    steps: int = 0
    # The reason the run's last step ended with, and whether the CLI printed an error event: what tells a stream the
    # endpoint broke from another failure (``_resumable_failure``).
    last_step_reason: object = None
    error_event: bool = False


def validate_output_format(output_format: dict) -> dict:
    if output_format.get("type") != "json_schema" or not isinstance(output_format.get("schema"), dict):
        raise ValueError("output_format must contain type=json_schema and a schema object")
    try:
        Draft202012Validator.check_schema(output_format["schema"])
    except SchemaError as exc:
        raise ValueError("output_format contains an invalid JSON schema") from exc
    return output_format["schema"]


# The attribution the last run sent, which /ext/attribution-probe reads back so the
# validator can confirm project_id/task_id were wired through.
_last_attribution: dict[str, str | None] = {
    "project_id": None,
    "task_id": None,
    "last_seen_at_utc": None,
}
_attribution_lock = threading.Lock()


def _record_attribution(project_id: str | None, task_id: str | None) -> None:
    if not project_id and not task_id:
        return
    with _attribution_lock:
        _last_attribution["project_id"] = project_id or None
        _last_attribution["task_id"] = task_id or None
        _last_attribution["last_seen_at_utc"] = datetime.now(timezone.utc).isoformat()


def get_last_attribution_snapshot() -> dict[str, str | None]:
    with _attribution_lock:
        return dict(_last_attribution)


def _attribution_headers(project_id: str | None, task_id: str | None) -> dict[str, str]:
    """LiteLLM cost-attribution headers, x-litellm-customer-id + x-litellm-tags; {} when nothing to attribute."""
    headers: dict[str, str] = {}
    if project_id:
        headers["x-litellm-customer-id"] = project_id
        tags = [f"projectId:{project_id}"]
        if task_id:
            tags.append(f"taskId:{task_id}")
        headers["x-litellm-tags"] = ",".join(tags)
    elif task_id:
        headers["x-litellm-tags"] = f"taskId:{task_id}"
    return headers


def model_headers(raw: str | None) -> dict[str, str]:
    if not raw:
        return {}
    try:
        headers = json.loads(raw)
    except json.JSONDecodeError:
        logger.warning(f"ignoring {MODEL_HEADERS_ENV}, which isn't JSON")
        return {}
    if not isinstance(headers, dict):
        logger.warning(f"ignoring {MODEL_HEADERS_ENV}, which isn't a JSON object")
        return {}
    return {str(name): str(value) for name, value in headers.items()}


def provider_headers(environ: Mapping[str, str], attribution: Mapping[str, str]) -> dict[str, str]:
    """The endpoint's [model.headers], then the run's attribution, each replacing a header of the same name in any
    case, except that the run's x-litellm-tags join the ones [model.headers] name."""
    configured = {name.lower(): value for name, value in model_headers(environ.get(MODEL_HEADERS_ENV)).items()}
    if configured.get(_TAGS_HEADER) and _TAGS_HEADER in attribution:
        attribution = {**attribution, _TAGS_HEADER: _join_tags(configured[_TAGS_HEADER], attribution[_TAGS_HEADER])}
    return {name.lower(): value for layer in (configured, attribution) for name, value in layer.items()}


def _mcp_headers(headers: Mapping[str, str] | None, role: str | None) -> dict[str, str]:
    """A server's registered headers; the run's role, when it has one, replaces a role header they name."""
    merged = dict(headers or {})
    if role:
        merged = {name: value for name, value in merged.items() if name.lower() != ROLE_HEADER.lower()}
        merged[ROLE_HEADER] = role
    return merged


def _mcp_tool_prefix(server: str) -> str:
    """The prefix of the names the CLI gives a server's tools: ``<server>_<tool>``, each part with every character
    but letters, digits, ``_`` and ``-`` replaced by ``_``, as opencode-ai 1.17.18 names them."""
    return re.sub(r"[^a-zA-Z0-9_-]", "_", server) + "_"


# The permissions opencode-ai 1.17.18 asks that aren't the name of a tool, and that its own defaults set.
_NON_TOOL_PERMISSIONS = ("external_directory", "doom_loop")


def _permission(builtin_tools: OpenCodeTools | None, mcp_servers: dict[str, dict] | None, *,
                web_tools: bool) -> dict[str, str]:
    """The config's ``permission``: which tools the CLI offers the model. A denied tool is left out of the model's
    tool list, not only refused when called. Without a selection every tool is allowed; ``{"disable": "*"}`` and
    ``{"only": [...]}`` deny every tool but those named and the tools of ``mcp_servers``, which a ``"*"`` deny would
    remove too; ``{"disable": [...]}`` denies those alone. ``question`` is denied in every case, and last, since the
    CLI applies the last rule that matches a tool.

    A ``"*"`` deny would also deny the CLI's checks that aren't tools: ``external_directory``, which every file tool
    asks before it touches a path outside the run directory, and ``doom_loop``, which it asks when the model repeats
    a call. Those stay allowed, as ``"*": "allow"`` leaves them, so a kept tool works as it does without a
    selection. ``web_tools`` False denies the CLI's web tools whatever the selection keeps."""
    if builtin_tools is None:
        rules = {"*": "allow"}
    elif isinstance(builtin_tools.disable, list):
        rules = {"*": "allow", **{tool: "deny" for tool in builtin_tools.disable}}
    else:
        rules = {
            "*": "deny",
            **{check: "allow" for check in _NON_TOOL_PERMISSIONS},
            **{tool: "allow" for tool in builtin_tools.only or []},
            **{f"{_mcp_tool_prefix(name)}*": "allow" for name in mcp_servers or {}},
        }
    if not web_tools:
        # After the selection's rules, since the CLI applies the last rule that matches a tool.
        rules = {tool: rule for tool, rule in rules.items() if tool not in _WEB_TOOLS}
        rules.update({tool: "deny" for tool in _WEB_TOOLS})
    rules.pop("question", None)
    return {**rules, "question": "deny"}


def input_modalities(model: str, environ: Mapping[str, str] = os.environ) -> list[str]:
    """The input modalities ``model`` declares: INPUT_MODALITIES_ENV's (text always among them), else text alone for a
    TEXT_ONLY_MODELS model, else DEFAULT_INPUT_MODALITIES. A name the CLI doesn't know is left out with a warning."""
    named = [m.strip().lower() for m in (environ.get(INPUT_MODALITIES_ENV) or "").split(",") if m.strip()]
    if named:
        if unknown := [m for m in named if m not in _MODALITIES]:
            logger.warning(f"ignoring unknown {INPUT_MODALITIES_ENV} entries {unknown!r}; known: {list(_MODALITIES)}")
        return [m for m in _MODALITIES if m == "text" or m in named]
    if any(marker in model for marker in TEXT_ONLY_MODELS):
        return ["text"]
    return list(DEFAULT_INPUT_MODALITIES)


def _build_config(
    model: str,
    mcp_servers: dict[str, dict] | None,
    headers: dict[str, str],
    role: str | None,
    effort: str | None = None,
    environ: Mapping[str, str] = os.environ,
    instructions: list[str] | None = None,
    builtin_tools: OpenCodeTools | None = None,
    armed: bool = False,
    *,
    web_tools: bool,
    api: str | None = None,
    context_window: int | None = None,
) -> dict:
    """Assemble the inline OpenCode config passed via OPENCODE_CONFIG_CONTENT.

    Everything dynamic (model, MCP servers, headers) is rebuilt per turn so there
    is no on-disk config to race on. On an armed clock only the endpoint is enabled, whose calls the relay dates, so a
    provider a project's config adds can't send the model the machine's date."""
    options: dict = {"baseURL": _base_url(environ), "apiKey": "{env:LITELLM_API_KEY}"}
    api = api or model_api(model)
    if api == "messages":
        headers = {"anthropic-beta": ANTHROPIC_BETAS, **headers}
    if headers:
        options["headers"] = dict(headers)

    config: dict = {
        "$schema": "https://opencode.ai/config.json",
        "provider": {
            "litellm": {
                "npm": PROVIDER_PACKAGES[api],
                "name": "LiteLLM",
                "options": options,
                # Declaring image input is required for OpenCode to forward
                # image content to a custom openai-compatible provider: without
                # it OpenCode treats the model as text-only and strips
                # attachments (the model then falsely claims no image support).
                # A text-only model must not declare it (input_modalities), or
                # an MCP tool's image result reaches it and its endpoint 400s.
                # Model-entry `options` are provider options. Two mapping rules
                # (both verified against opencode-ai 1.17.18):
                #   * reasoningEffort (camelCase) is a KNOWN option the provider
                #     maps to the wire `reasoning_effort` param; the snake_case
                #     spelling is not recognized as that option.
                #   * UNKNOWN keys pass through into the request body verbatim,
                #     which is how additional_drop_params (below) reaches LiteLLM.
                #
                # additional_drop_params: LiteLLM adapters for some upstreams
                # hard-reject standard OpenAI params instead of dropping them:
                # fireworks_ai 400s on `tool_choice` (litellm.UnsupportedParamsError),
                # which fails every call on such models since opencode always sends
                # its tool set. Dropping `tool_choice` is semantics-free: opencode
                # only ever sends the default ("auto"), and providers that do
                # support it behave identically without it.
                "models": {model: {
                    "name": model,
                    "modalities": {"input": input_modalities(model, environ), "output": ["text"]},
                    "options": model_options(api, effort),
                    **({"limit": _compaction_limit(context_window)} if context_window else {}),
                }},
            }
        },
        "model": f"litellm/{model}",
        # Headless: hard-deny the "ask the human" tool so a run can never block
        # waiting for input; every other tool is allowed unless builtin_tools
        # selects otherwise.
        "permission": _permission(builtin_tools, mcp_servers, web_tools=web_tools),
        "autoupdate": False,
    }
    if instructions:
        config["instructions"] = list(instructions)
    if armed:
        config["enabled_providers"] = ["litellm"]

    if mcp_servers:
        mcp: dict[str, dict] = {}
        for name, info in mcp_servers.items():
            entry: dict = {"type": "remote", "url": info["url"], "enabled": True}
            if hdrs := _mcp_headers(info.get("headers"), role):
                entry["headers"] = hdrs
            mcp[name] = entry
        config["mcp"] = mcp

    return config


_COMPACTION_RESERVE = 20_000
_CLI_OUTPUT_TOKEN_MAX = 32_000


def _compaction_threshold(context_window: int | None, max_output_tokens: int | None) -> int | None:
    """The tokens at which the CLI compacts a session under ``_compaction_limit(context_window)``, a turn's output cap
    being ``max_output_tokens``, else OUTPUT_TOKEN_MAX_ENV's, else the CLI's own."""
    if not context_window:
        return None
    cap = max_output_tokens or int(os.environ.get(OUTPUT_TOKEN_MAX_ENV) or _CLI_OUTPUT_TOKEN_MAX)
    return context_window - min(_COMPACTION_RESERVE, cap)


def _compaction_limit(context_window: int) -> dict[str, int]:
    """The model ``limit`` that has the CLI auto-compact a session as it nears ``context_window`` tokens. opencode-ai
    1.17.18 compacts at ``limit.input`` less 20,000 tokens (the turn's output cap when lower), and takes a limit only
    whole: ``limit.context`` turns compaction on, and ``limit.output`` 0 is the no limit it gives an undeclared model,
    so the turn's output cap stays OUTPUT_TOKEN_MAX_ENV's."""
    return {"context": context_window, "input": context_window, "output": 0}


def _call_rewrite(api: str, *, uncapped: bool) -> Callable[[bytes], Awaitable[bytes]]:
    """The turn's relay's rewrite of each model call on ``api``: the env's date (``env_date_rewrite``); on the
    Responses API with the turn ``uncapped``, the call without the output cap the CLI always sends, as Codex sends
    none, so the model may produce all it can; and asking only what its model's refusals said it takes (``adapt``)."""
    async def rewrite(body: bytes) -> bytes:
        body = await env_date_rewrite(body)
        if not ((api == "responses" and uncapped) or (api != "chat" and LEARNED)):
            return body
        try:
            call = json.loads(body)
        except ValueError:
            return body
        if not isinstance(call, dict):
            return body
        uncap = api == "responses" and uncapped and call.pop("max_output_tokens", None) is not None
        if not (adapt(api, call) or uncap):
            return body
        return json.dumps(call, separators=(",", ":")).encode()

    return rewrite


def _system_prompt_file(context_id: str, system_prompt: str) -> Path:
    """The conversation's system prompt as the file its config's ``instructions`` name, written for this turn."""
    path = context_data_dir(context_id) / "system-prompt.md"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(system_prompt)
    return path


_PROCESS_CLEANUP_TIMEOUT_S = 5
_RUNNING: set = set()


def kill_running_clis() -> int:
    """Kill every CLI still running a turn, and what each started; how many. The agent's shutdown does: the CLIs, in
    sessions of their own, would outlive its server, as when a reinstall stops it mid-turn."""
    running = [proc for proc in _RUNNING if proc.returncode is None]
    for proc in running:
        _kill_cli(proc)
    return len(running)


def _kill_cli(proc) -> None:
    """Kill the CLI and everything under it: its process group, and, found by parent, the tools a CLI starts in a
    session of their own, which no group or session kill reaches."""
    pid = getattr(proc, "pid", None)
    if pid is None:
        with contextlib.suppress(ProcessLookupError):
            proc.kill()
        return
    if proc.returncode is not None:
        return  # the CLI is gone, and its pid may be another process's by now
    tree = [pid, *_descendants(pid)]
    with contextlib.suppress(ProcessLookupError, PermissionError):
        os.killpg(pid, signal.SIGKILL)
    for member in tree:
        with contextlib.suppress(ProcessLookupError, PermissionError):
            os.kill(member, signal.SIGKILL)


async def _started(spawn):
    """The CLI ``spawn`` starts. A turn cancelled while it starts lets it finish starting, then kills it and what it
    started: asyncio would kill the CLI alone, and leave its tools running."""
    start = asyncio.ensure_future(spawn)
    try:
        return await asyncio.shield(start)
    except asyncio.CancelledError:
        with contextlib.suppress(Exception):
            proc = await start
            _kill_cli(proc)
            await _reap(proc)
        raise


async def _reap(proc) -> None:
    """Wait for the killed CLI, but not for a process that left its tree and still holds its pipes open."""
    with contextlib.suppress(asyncio.TimeoutError):
        await asyncio.wait_for(proc.wait(), _PROCESS_CLEANUP_TIMEOUT_S)


def _descendants(pid: int) -> list[int]:
    """The processes under ``pid``, by parent, read from /proc; none where there is no /proc."""
    children: dict[int, list[int]] = {}
    for entry in os.listdir("/proc") if os.path.isdir("/proc") else ():
        if not entry.isdigit():
            continue
        try:
            with open(f"/proc/{entry}/stat") as stat:
                parent = int(stat.read().rsplit(")", 1)[1].split()[1])
        except (OSError, ValueError, IndexError):
            continue
        children.setdefault(parent, []).append(int(entry))
    found, pending = [], [pid]
    while pending:
        for child in children.get(pending.pop(), ()):
            found.append(child)
            pending.append(child)
    return found


_DEFAULT_API_ERROR_RETRIES = 2
_MIN_RETRY_BUDGET_S = 120
# agent-env polls with the timeout it posts, so a resume that spent the budget to zero would leave it no answer.
_DEADLINE_HEADROOM_S = 30
_RETRY_BACKOFF_S = (5, 15)
# The CLI retries a failed request itself, but not a stream the endpoint breaks after it started: an error chunk then
# reaches the turn as an UnknownError holding the endpoint's words.
_RESUMABLE_ERROR_MARKERS = ("response stream started", "internal server error", "bad gateway", "service unavailable",
                            "overloaded", "timed out", "socket connection was closed")
# The 4xx a resume may clear: LiteLLM answers its own timeout with 408.
_RETRYABLE_CLIENT_ERRORS = (408, 425)
# How much of the first attempt's failure a resumed turn's error keeps.
_FIRST_FAILURE_LIMIT = 300
# A real user turn, kept in the session; the CLI's events never show it.
_RESUME_PROMPT = (
    "Your previous turn was interrupted by a transient API error before it finished. "
    "The conversation above is intact. Continue the original request from where you "
    "stopped, without redoing work that is already complete, and finish it."
)


def _configured_api_error_retries() -> int:
    raw = os.environ.get("OPENCODE_API_ERROR_RETRIES", "").strip()
    if not raw:
        return _DEFAULT_API_ERROR_RETRIES
    try:
        return max(0, int(raw))
    except ValueError:
        logger.warning(f"ignoring non-integer OPENCODE_API_ERROR_RETRIES={raw!r}")
        return _DEFAULT_API_ERROR_RETRIES


def _resumable_failure(result: OpencodeResult) -> str | None:
    """What cut the turn short when the endpoint broke a stream the CLI had started reading, which a resume of its
    session may get past, else None: an error event that is no client error and reads as the endpoint's failure, or,
    with none, a last step that ended without a reason, as one does when the connection drops mid-stream."""
    if result.error is None or not result.session_id:
        return None
    if not result.error_event:
        return "the model's response stream ended before it finished" if result.last_step_reason == "unknown" else None
    try:
        status = int(result.error_code) if result.error_code is not None else None
    except ValueError:
        status = None
    if status is not None:
        return result.error if status >= 500 or status in _RETRYABLE_CLIENT_ERRORS else None
    return result.error if any(marker in result.error.lower() for marker in _RESUMABLE_ERROR_MARKERS) else None


async def run_opencode(prompt: str, context_id: str, *, aux_callback: Callable[[str, dict], None] | None = None,
                       event_callback: Callable[[dict], None] | None = None, **kwargs) -> OpencodeResult:
    """Run one turn, ``_run_opencode``'s, with OpenCode's provider pointed at a model relay of the turn's own, which
    counts every model call the CLI makes: its steps', its subagents' sessions', its compaction's, its title's and its
    answered retries'. The turn's usage is theirs, a call answered without usage counted as unreported. The relay
    tells the model the env's date on an armed clock (``opencode_date``).

    A turn the endpoint cut short by breaking a stream (``_resumable_failure``) is resumed in its session, up to
    ``OPENCODE_API_ERROR_RETRIES`` times (2 by default) while what is left of ``timeout_s`` and of ``max_turns`` allows;
    its result holds every attempt's events, tool calls and steps.

    ``aux_callback``, given when the task builds an atif/1 copy, gets the ATIF adapter's aux records: the turn's model
    and effort (``turn``), then each call the relay forwards as it ends (``calls``), on the real time the CLI's events
    are on, each sub-agent session a task call ran, before that call's event (``subagents``), and each resume, before
    its attempt starts (``attempt``); and the CLI prints the model's reasoning too."""
    timeout_s = kwargs.pop("timeout_s", 600)
    max_turns = kwargs.pop("max_turns", None)
    deadline = time.monotonic() + timeout_s
    retries_left = _configured_api_error_retries()
    calls = Calls() if aux_callback is None else Calls(sink=lambda record: aux_callback("calls", record))
    if aux_callback is not None:
        aux_callback("turn", {"type": "agentenv.turn", "model": kwargs.get("model") or DEFAULT_MODEL,
                              "effort": kwargs.get("effort")})
        event_callback = _feeding_subagents(context_data_dir(context_id) / SESSION_STORE, aux_callback, event_callback)
    feeding = {"event_callback": event_callback, "thinking": aux_callback is not None}
    api = kwargs["api"] = kwargs.get("api") or model_api(kwargs.get("model") or DEFAULT_MODEL)
    capped = bool(kwargs.get("max_output_tokens"))
    if api == "messages" and not capped:
        learned = LEARNED.get(kwargs.get("model") or DEFAULT_MODEL)
        kwargs["max_output_tokens"] = (learned and learned.output_limit) or CLAUDE_OUTPUT_TOKENS
    trajectory: list[dict] = []
    tool_calls = steps = 0
    attempts = 1
    first_failure: str | None = None
    async with (model_relay(_base_url(os.environ).removesuffix("/v1"), calls,
                            rewrite=_call_rewrite(api, uncapped=not capped),
                            resend=resend(api) if api != "chat" else None, sent=sent(api),
                            flatten=api == "chat") as relay,
                _tool_files_relay(kwargs.get("mcp_servers")) as mcp_servers):
        kwargs["mcp_servers"] = mcp_servers
        result = await _run_opencode(prompt, context_id, base_url=relay, timeout_s=timeout_s, max_turns=max_turns,
                                     **feeding, **kwargs)
        while True:
            trajectory += result.trajectory
            tool_calls += result.tool_call_count
            steps += result.steps
            # A run stopped at its step limit has none left, so it is never resumed.
            turns_left = None if max_turns is None else max_turns - steps
            failure = _resumable_failure(result)
            budget_left = deadline - time.monotonic()
            if (failure is None or retries_left <= 0 or budget_left < _MIN_RETRY_BUDGET_S
                    or (turns_left is not None and turns_left <= 0)):
                if failure is not None:
                    logger.warning(f"opencode turn cut short ({failure[:200]!r}) and not resumed "
                                   f"(retries_left={retries_left}, budget_left={int(budget_left)}s, "
                                   f"turns_left={turns_left})")
                break
            retries_left -= 1
            first_failure = first_failure or failure
            backoff = _RETRY_BACKOFF_S[min(attempts - 1, len(_RETRY_BACKOFF_S) - 1)]
            logger.warning(f"opencode turn cut short ({failure[:200]!r}); resuming session {result.session_id} in "
                           f"{backoff}s with {int(budget_left)}s of the original {timeout_s}s left")
            await asyncio.sleep(backoff)
            attempts += 1
            if aux_callback is not None:
                aux_callback("attempt", {"type": "agentenv.attempt", "attempt": attempts})
            # The attachments are in the session already.
            result = await _run_opencode(
                _RESUME_PROMPT, context_id, base_url=relay, **feeding,
                **{**kwargs, "session_id": result.session_id, "attachment_paths": None, "max_turns": max_turns,
                   "steps_done": steps,
                   "timeout_s": max(int(deadline - time.monotonic()) - _DEADLINE_HEADROOM_S, 1)})
    error = result.error
    if error and first_failure:
        error = f"{error} on attempt {attempts} (attempt 1: {first_failure[:_FIRST_FAILURE_LIMIT]})"
    result = replace(result, trajectory=trajectory, tool_call_count=tool_calls, attempts=attempts, steps=steps,
                     error=error[:ERROR_MESSAGE_LIMIT] if error else None)
    result.usage = calls.usage(tool_calls, kwargs.get("model"))
    if taught := adapted(kwargs.get("model") or DEFAULT_MODEL):
        # What the model's calls were asked instead of what the task asked, which its refusals taught.
        result.usage.provider_details["adapted"] = taught
    return result


def spawned_session(event: dict) -> tuple[str, int, int] | None:
    """The sub-agent session an ended task call's event names, and when the call started and ended."""
    part = event.get("part") if isinstance(event.get("part"), dict) else {}
    state = part.get("state") if isinstance(part.get("state"), dict) else {}
    metadata = state.get("metadata") if isinstance(state.get("metadata"), dict) else {}
    times = state.get("time") or {}
    session, start, end = metadata.get("sessionId"), times.get("start"), times.get("end")
    ended = state.get("status") in ("completed", "error")
    if event.get("type") == "tool_use" and part.get("tool") == "task" and ended and isinstance(session, str) \
            and isinstance(start, int) and isinstance(end, int):
        return session, start, end
    return None


def subagent_events(store: Path, session: str, since: int, until: int) -> list[dict]:
    """The events the CLI would print for a sub-agent session's steps from ``since`` to ``until``, the run of the task
    call that ended, as it prints its root session's: their parts, read from the session store, where that run left
    them final. A later run of the session, which a bridge reading behind the CLI finds there too, isn't the call's."""
    query = ("SELECT message.data, part.id, part.message_id, part.time_updated, part.data FROM part"
             " JOIN message ON message.id = part.message_id"
             " WHERE part.session_id = ? AND message.time_created BETWEEN ? AND ?"
             " ORDER BY message.time_created, message.id, part.id")
    with contextlib.closing(sqlite3.connect(f"{store.absolute().as_uri()}?mode=ro", uri=True, timeout=5)) as db:
        rows = db.execute(query, (session, since, until)).fetchall()
    events = []
    for message, part_id, message_id, at, data in rows:
        part = json.loads(data)
        kind = _PART_EVENTS.get(part.get("type"))
        if kind is not None and json.loads(message).get("role") == "assistant":
            events.append({"type": kind, "timestamp": at, "sessionID": session,
                           "part": {**part, "id": part_id, "messageID": message_id, "sessionID": session}})
    return events


def _feeding_subagents(store: Path, aux_callback: Callable[[str, dict], None],
                       event_callback: Callable[[dict], None] | None) -> Callable[[dict], None]:
    """``event_callback``, the aux records of the sub-agent session an ended task call ran handed over first. A store
    that can't be read leaves the copy that session's calls alone, never the turn."""
    def on_event(event: dict) -> None:
        if (spawned := spawned_session(event)) is not None:
            try:
                events = subagent_events(store, *spawned)
            except (sqlite3.Error, ValueError):
                logger.warning("could not read sub-agent session %s from %s; the atif/1 copy has only its calls",
                               spawned[0], store, exc_info=True)
            else:
                aux_callback("subagents", {"type": "agentenv.opencode_session", "session": spawned[0],
                                           "events": events})
        if event_callback is not None:
            event_callback(event)
    return on_event


async def _run_opencode(
    prompt: str,
    context_id: str,
    session_id: str | None = None,
    model: str | None = None,
    mcp_servers: dict[str, dict] | None = None,
    system_prompt: str | None = None,
    output_format: dict | None = None,
    timeout_s: int = 600,
    project_id: str | None = None,
    task_id: str | None = None,
    role: str | None = None,
    attachment_paths: list[str] | None = None,
    effort: str | None = None,
    builtin_tools: OpenCodeTools | None = None,
    *,
    web_tools: bool,
    event_callback: Callable[[dict], None] | None = None,
    workspace: str = "/app",
    max_turns: int | None = None,
    steps_done: int = 0,
    base_url: str | None = None,
    max_output_tokens: int | None = None,
    context_window: int | None = None,
    thinking: bool = False,
    api: str | None = None,
) -> OpencodeResult:
    """Run one `opencode run` turn in ``workspace``, its provider calling ``base_url``, the endpoint's when None. ``event_callback`` gets each JSON event as the CLI prints it:
    exactly the events of the returned trajectory, in order. ``builtin_tools`` selects the CLI's own tools, and
    ``web_tools`` False turns its web tools off, as ``_permission`` describes; the tools of ``mcp_servers`` stay
    offered with any selection.

    ``max_turns`` bounds the turn's steps, OpenCode's model requests, as ``--max-turns`` bounds Claude Code's: once
    the last step it allows asks for another, the CLI is killed and the turn fails. OpenCode v1's own ``steps`` limit
    only asks the model to stop, and still offers it every tool (anomalyco/opencode#55921). A resumed run counts the
    ``steps_done`` before it against the limit.

    ``max_output_tokens`` raises or lowers the output tokens, reasoning included, one model request may produce; None
    keeps OpenCode's default of 32,000 (``run_opencode`` gives a Claude model its limit and a GPT model none).
    ``context_window`` turns on the CLI's auto-compaction as the session nears that many tokens (``_compaction_limit``);
    None leaves it off. ``thinking`` has the CLI print the model's reasoning too, as ``reasoning`` events."""
    model = model or DEFAULT_MODEL
    attribution = _attribution_headers(project_id, task_id)
    if attribution:
        _record_attribution(project_id, task_id)

    # OpenCode's `run` has no system-prompt flag, and its config `instructions` takes files, which reach the model as
    # system instructions. Prepended to the message instead, a system prompt reads as the user's own words, and a
    # model can take an instruction there for a prompt injection and refuse it.
    instructions = [str(_system_prompt_file(context_id, system_prompt))] if system_prompt else None
    if output_format is not None:
        schema = validate_output_format(output_format)
        prompt += (
            "\n\nReturn only a JSON object matching this schema, with no Markdown or surrounding text: "
            + json.dumps(schema, separators=(",", ":"))
        )

    armed = clock_armed()
    config = _build_config(model, mcp_servers, provider_headers(os.environ, attribution), role, effort,
                           environ={**os.environ, "LITELLM_BASE_URL": base_url} if base_url else os.environ,
                           instructions=instructions, builtin_tools=builtin_tools, armed=armed,
                           web_tools=web_tools, api=api, context_window=context_window)

    # Resume a specific session by id (multi-turn continuity). `--continue`
    # does NOT replay history to the model; `-s <session_id>` does. First turn
    # has no session_id, so OpenCode mints one, which the caller captures from the
    # result and passes back on the next turn.
    #
    # The prompt goes on stdin, not argv: Linux caps one argument at 128 KiB (MAX_ARG_STRLEN), and a longer prompt
    # fails exec with E2BIG before the CLI starts. `opencode run` reads stdin when it isn't a TTY and sends it
    # unchanged. A positional message it would put before stdin ("<message>\n<stdin>"), quoted if it has a space, so
    # there is none.
    #
    # Were a positional message added, it must come before --file: the message is a variadic positional and --file
    # is an array flag, so yargs would swallow a message after --file into the file array ("File not found: <prompt>").
    cmd = ["opencode", "run", "--format", "json", "--model", f"litellm/{model}", "--dir", workspace]
    if thinking:
        cmd.append("--thinking")
    if session_id:
        cmd += ["-s", session_id]
    for path in (attachment_paths or []):
        cmd += ["--file", path]

    env = {
        **cli_env(context_id, mcp_servers=mcp_servers, clock_armed=armed),
        "OPENCODE_CONFIG_CONTENT": json.dumps(config),
        **({OUTPUT_TOKEN_MAX_ENV: str(max_output_tokens)} if max_output_tokens else {}),
    }

    logger.info(f"Running opencode (session={session_id}, model={model}, effort={effort}, ctx={context_id[:12]}, mcp={list((mcp_servers or {}).keys())})")
    if attribution:
        logger.info(f"opencode attribution headers: {attribution}")

    proc = await _started(asyncio.create_subprocess_exec(
        *cmd,
        stdin=asyncio.subprocess.PIPE,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
        env=env,
        start_new_session=True,
    ))
    _RUNNING.add(proc)
    parser = _EventParser(event_callback, compaction_threshold=_compaction_threshold(context_window, max_output_tokens))

    def at_turn_limit() -> bool:
        return max_turns is not None and parser.needs_step_past(max_turns - steps_done)

    try:
        stderr = await asyncio.wait_for(
            _stream_cli(proc, prompt.encode(), parser.on_line, lambda: at_turn_limit() or parser.compaction_stuck),
            timeout=timeout_s)
    except asyncio.CancelledError:
        _kill_cli(proc)
        await _reap(proc)
        raise
    except asyncio.TimeoutError:
        _kill_cli(proc)
        await _reap(proc)
        return OpencodeResult(
            response="", tool_call_count=0, session_id=parser.session_id,
            error=f"opencode timed out after {timeout_s}s",
        )
    except Exception:
        # A failure while reading, such as an event_callback that raises, must
        # not leave the CLI running.
        _kill_cli(proc)
        await _reap(proc)
        raise
    finally:
        _RUNNING.discard(proc)

    result = parser.result(stderr, proc.returncode)
    if at_turn_limit():
        # Claude Code's words, which callers already read as the turn limit.
        result.error = f"Reached maximum number of turns ({max_turns})"
        result.error_code = None
    elif parser.compaction_stuck:
        result.error = (f"context_window {context_window} is too small: a compaction left {parser.compaction_stuck} "
                        f"tokens of context, at or past the {parser.compaction_threshold} at which the CLI compacts, so "
                        "it would compact again on every step; raise context_window")
        result.error_code = "context_window_too_small"
    if output_format is not None and result.error is None:
        try:
            structured_output = json.loads(result.response)
            Draft202012Validator(schema).validate(structured_output)
        except (json.JSONDecodeError, ValidationError) as exc:
            result.error = f"OpenCode returned a response that does not match output_format: {exc}"
            result.error_code = "invalid_output_format"
        else:
            result.structured_output = structured_output
    return result


# How much of the CLI's stdout one read takes; a line may span several reads.
_STDOUT_READ_BYTES = 64 * 1024


async def _stream_cli(proc, stdin_data: bytes, on_line: Callable[[str], None],
                      stop: Callable[[], bool] = lambda: False) -> bytes:
    """``proc.communicate(stdin_data)``, handing ``on_line`` each stdout line as it arrives.

    Lines are split as ``stdout.decode(errors="replace").splitlines()`` splits
    the whole output, so they are the same lines; a line has no length limit,
    as with ``communicate``. Returns stderr once the CLI has exited, or, once
    ``stop`` holds after a read, kills the CLI and returns no stderr."""

    async def feed_stdin() -> None:
        try:
            proc.stdin.write(stdin_data)
            await proc.stdin.drain()
        except (BrokenPipeError, ConnectionResetError):
            # A CLI that exits before reading its input, as on a config it rejects, closes stdin; its stderr says why.
            pass
        finally:
            proc.stdin.close()

    # Fed while stdout is read, so a CLI that prints before it has read its whole input never deadlocks the turn.
    stdin_task = asyncio.create_task(feed_stdin())
    stderr_task = asyncio.create_task(proc.stderr.read())
    try:
        # A line's pieces, joined once when its newline arrives: re-joining them on every read
        # would cost a long line the square of its length.
        pieces: list[bytes] = []
        while chunk := await proc.stdout.read(_STDOUT_READ_BYTES):
            *ends, rest = chunk.split(b"\n")
            for end in ends:
                pieces.append(end)
                for line in b"".join(pieces).decode(errors="replace").splitlines():
                    on_line(line)
                pieces = []
            pieces.append(rest)
            if stop():
                _kill_cli(proc)
                await _reap(proc)
                return b""
        for line in b"".join(pieces).decode(errors="replace").splitlines():
            on_line(line)
        await stdin_task
        stderr = await stderr_task
        await proc.wait()
        return stderr
    finally:
        stdin_task.cancel()
        stderr_task.cancel()


def event_session_id(event: dict) -> str | None:
    """The session an event names, on the event or its part."""
    part = event.get("part") if isinstance(event.get("part"), dict) else {}
    return event.get("sessionID") or event.get("session_id") or part.get("sessionID") or part.get("session_id")


def _prompt_tokens(tokens: dict | None) -> int | None:
    """A step-finish's prompt, its cache included."""
    if not tokens or not isinstance(tokens.get("input"), int):
        return None
    cache = tokens.get("cache") if isinstance(tokens.get("cache"), dict) else {}
    return tokens["input"] + (cache.get("read") or 0) + (cache.get("write") or 0)


def _parse_events(stdout: bytes, stderr: bytes, returncode: int | None) -> OpencodeResult:
    """Parse a whole `--format json` JSONL event stream."""
    parser = _EventParser()
    for line in stdout.decode(errors="replace").splitlines():
        parser.on_line(line)
    return parser.result(stderr, returncode)


# The step-finish reasons after which OpenCode's loop makes another model request; any other reason ends the turn.
_CONTINUING_STEP_REASONS = frozenset({"tool-calls", "unknown"})


class _EventParser:
    """Parse the `--format json` JSONL event stream one line at a time.

    Events carry a `type` and (for content) a `part`. We accumulate assistant
    `text` parts as the response, count `tool` parts as tool calls and
    `step-finish` parts as steps, and note the session id wherever it
    appears. The whole event list is the trajectory,
    and each event is handed to ``event_callback`` as it is parsed.
    """

    def __init__(self, event_callback: Callable[[dict], None] | None = None, *,
                 compaction_threshold: int | None = None) -> None:
        self._event_callback = event_callback
        self.compaction_threshold = compaction_threshold
        self.trajectory: list[dict] = []
        self.text_chunks: list[tuple[str | None, str]] = []
        self._answer_before_compaction: list[tuple[str | None, str]] = []
        self._last_step_message: str | None = None
        self._compacted = False
        # The context a compaction left, once it is no smaller than compaction_threshold: the CLI would compact again
        # on every step.
        self.compaction_stuck = 0
        self.tool_calls: set[str] = set()
        self.steps: set[str] = set()
        self.last_step_continues = False
        self.last_step_reason: object = None
        self.last_step_tokens: dict | None = None
        self.session_id: str | None = None
        self.completed = False
        self.event_errors: list[str] = []
        self.error_code: str | None = None
        self.error_event = False

    def on_line(self, line: str) -> None:
        line = line.strip()
        if not line:
            return
        try:
            event = json.loads(line)
        except json.JSONDecodeError:
            logger.debug(f"opencode emitted non-JSON line: {line[:200]}")
            return
        if not isinstance(event, dict):
            logger.debug(f"opencode emitted a non-object JSON line: {line[:200]}")
            return
        self.trajectory.append(event)

        self.session_id = event_session_id(event) or self.session_id
        part = event.get("part") if isinstance(event.get("part"), dict) else None

        etype = event.get("type")
        ptype = part.get("type") if part else None

        if etype == "error":
            self.error_event = True
            # JSON mode emits provider/session failures on stdout and commonly
            # leaves stderr empty. Extract only useful bounded fields; the full
            # payload can contain response headers and remains in trajectory.
            payload = event.get("error")
            message: str | None = None
            name: str | None = None
            code: object = None
            if isinstance(payload, dict):
                name_value = payload.get("name")
                if isinstance(name_value, str) and name_value:
                    name = name_value
                data = payload.get("data")
                if isinstance(data, dict):
                    message_value = data.get("message")
                    if isinstance(message_value, str) and message_value:
                        message = message_value
                    code = (
                        data.get("statusCode")
                        or data.get("status_code")
                        or data.get("code")
                    )
                if message is None:
                    message_value = payload.get("message")
                    if isinstance(message_value, str) and message_value:
                        message = message_value
                if code is None:
                    code = (
                        payload.get("statusCode")
                        or payload.get("status_code")
                        or payload.get("code")
                    )
            elif isinstance(payload, str) and payload:
                message = payload

            if message:
                rendered = (
                    f"{name}: {message}"
                    if name and not message.startswith(f"{name}:")
                    else message
                )
                if rendered not in self.event_errors:
                    self.event_errors.append(rendered)
            elif name and name not in self.event_errors:
                self.event_errors.append(name)
            if code is not None:
                self.error_code = str(code)
        elif etype == "text" or ptype == "text":
            source = part or event
            if (source.get("metadata") or {}).get("compaction_continue"):
                self._on_compaction()
            elif not source.get("synthetic"):
                text = source.get("text")
                if isinstance(text, str) and text.strip():
                    self.text_chunks.append((source.get("messageID"), text))
        elif etype in ("tool", "tool_use") or ptype in ("tool", "tool_use"):
            # Dedupe by the tool call's id so a tool part seen in multiple
            # states (pending -> running -> completed) counts once.
            call_id = (part or event).get("callID") or (part or event).get("id") or f"tool-{len(self.tool_calls)}"
            self.tool_calls.add(str(call_id))
        elif etype == "step_finish" or ptype == "step-finish":
            reason = (part or event).get("reason")
            self.steps.add(str((part or event).get("id") or f"step-{len(self.steps)}"))
            self.last_step_continues = reason in _CONTINUING_STEP_REASONS
            self.last_step_reason = reason
            tokens = (part or event).get("tokens")
            self.last_step_tokens = tokens if isinstance(tokens, dict) else None
            self._last_step_message = (part or event).get("messageID")
            if self._compacted:
                self._compacted = False
                context = _prompt_tokens(self.last_step_tokens)
                if self.compaction_threshold is not None and context is not None and context >= self.compaction_threshold:
                    self.compaction_stuck = context
            if reason == "stop":
                self.completed = True

        if self._event_callback is not None:
            self._event_callback(event)

    def _on_compaction(self) -> None:
        """The CLI compacted the session and goes on with the turn, telling the model to continue: the step before was
        its summary, which is the model's context from here on and not the turn's answer, and a step that stopped
        before it no longer ends the turn. The answer is the text after the compaction, else the model's own before
        it."""
        kept = [chunk for chunk in self.text_chunks if chunk[0] != self._last_step_message]
        self._answer_before_compaction = kept or self._answer_before_compaction
        self.text_chunks = []
        self.completed = False
        self._compacted = True

    def needs_step_past(self, max_steps: int) -> bool:
        """Whether the turn has needed a model request past ``max_steps``: more steps finished, or the last step it
        allows asked for another. Decided at a step's end, so how the CLI's output is split into reads can't change
        it."""
        return len(self.steps) > max_steps or (len(self.steps) == max_steps and self.last_step_continues)

    def result(self, stderr: bytes, returncode: int | None) -> OpencodeResult:
        # A turn is successful once OpenCode emits a terminal step_finish{reason:stop}.
        # OpenCode can exit non-zero *after* a completed turn (e.g. when an attached
        # file's modality is unsupported but the model still answered), so we only
        # surface an error when no terminal stop was emitted.
        err: str | None = None
        error_code = self.error_code
        if not self.completed:
            stderr_text = stderr.decode(errors="replace").strip()
            details = "\n".join(self.event_errors)
            # Ahead of stderr: a step cut off at the cap exits 0 with no error event, and any stderr is incidental.
            length = self._output_limit_error() if not details else None
            if length:
                error_code = "output_token_limit"
            err = (
                details
                or length
                or stderr_text
                or f"opencode exited with code {returncode} without completing"
            )[:ERROR_MESSAGE_LIMIT]
            logger.error(f"opencode failed (no terminal stop): {err}")

        return OpencodeResult(
            response=(_answer(self.text_chunks) or _answer(self._answer_before_compaction)).strip(),
            tool_call_count=len(self.tool_calls),
            session_id=self.session_id,
            trajectory=self.trajectory,
            error=err,
            error_code=error_code if err else None,
            steps=len(self.steps),
            last_step_reason=self.last_step_reason,
            error_event=self.error_event,
        )

    def _output_limit_error(self) -> str | None:
        """The error for a turn whose last step stopped at the output-token cap, with the step's token counts when its
        event has them: opencode-ai 1.17.18's step-finish ``tokens`` counts ``reasoning`` apart from ``output``."""
        if self.last_step_reason != "length":
            return None
        tokens = self.last_step_tokens or {}
        reasoning, text = tokens.get("reasoning"), tokens.get("output")
        counts = (f" ({reasoning + text} tokens: {reasoning} reasoning + {text} text)"
                  if isinstance(reasoning, int) and isinstance(text, int) else "")
        return (f"model hit the output token cap{counts} before finishing; "
                "raise max_output_tokens on the prompt_agent step")


def _answer(chunks: list[tuple[str | None, str]]) -> str:
    """A turn's answer: the text of the last message that wrote any, its parts joined, as Codex and Claude Code answer
    with their last message; what the steps before it said along the way isn't the answer."""
    last = chunks[-1][0] if chunks else None
    return "\n".join(text for message, text in chunks if message == last)


_TAGS_HEADER = "x-litellm-tags"


def _join_tags(configured: str, run: str) -> str:
    """x-litellm-tags as configured, then each of the run's tags whose key (the part before ``:``) they don't name."""
    tags = [tag.strip() for tag in configured.split(",") if tag.strip()]
    keys = {tag.partition(":")[0] for tag in tags}
    return ",".join([*tags, *(tag for tag in run.split(",") if tag and tag.partition(":")[0] not in keys)])


# The CLI's own web tools: what a deploy_agent web_tools False denies.
_WEB_TOOLS = ("websearch", "webfetch")


@contextlib.asynccontextmanager
async def _tool_files_relay(mcp_servers: dict[str, dict] | None):
    """The turn's MCP servers, reached through a loopback relay that passes every request and answer on as it is but
    for a tool result's embedded file that has text, which goes as a text resource (``_text_files``). opencode-ai
    1.17.18 drops a file of any type but an image or a PDF ("Binary MCP resource omitted"), and gives a PDF only to a
    model that declares pdf input, so a tool's file (a .txt, a .csv, a PDF) never reached the model; a text resource's
    text goes into the tool result. A legacy HTTP+SSE server's messages go to the endpoint its stream names, which
    the relay names at itself (``_sse_endpoint``). Yields the servers, their urls at the relay."""
    if not mcp_servers:
        yield mcp_servers
        return
    token = secrets.token_hex(16)
    names = list(mcp_servers)
    async with ClientSession(timeout=ClientTimeout(total=None)) as client:
        async def forward(request: web.Request) -> web.StreamResponse:
            index = request.match_info["index"]
            if request.match_info["token"] != token or not index.isdigit() or int(index) >= len(names):
                raise web.HTTPNotFound()
            server = URL(mcp_servers[names[int(index)]]["url"])
            tail = request.match_info.get("tail")
            target = server if tail is None else server.with_path("/" + tail)
            prefix = f"/{token}/{index}"
            headers = {k: v for k, v in request.headers.items() if k.lower() not in _RELAY_REQUEST_DROP}
            headers["Accept-Encoding"] = "identity"
            async with client.request(request.method, target, params=request.query, data=await request.read(),
                                      headers=headers) as answer:
                response = web.StreamResponse(status=answer.status, headers={
                    k: v for k, v in answer.headers.items() if k.lower() not in _RELAY_ANSWER_DROP})
                await response.prepare(request)
                try:
                    if answer.content_type == "text/event-stream":
                        pending = b""
                        async for chunk in answer.content.iter_any():
                            pending += chunk
                            events, pending = _sse_events(pending)
                            for event in events:
                                await response.write(
                                    await _off_loop(_sse_with_text_files, _sse_endpoint(event, target, prefix)))
                        if pending:
                            await response.write(
                                await _off_loop(_sse_with_text_files, _sse_endpoint(pending, target, prefix)))
                    elif answer.content_type == "application/json":
                        await response.write(await _off_loop(_json_with_text_files, await answer.read()))
                    else:
                        async for chunk in answer.content.iter_any():
                            await response.write(chunk)
                    await response.write_eof()
                except ConnectionResetError:  # the CLI closed the stream, as it closes its servers' at its end
                    pass
                return response

        app = web.Application(client_max_size=_RELAY_MAX_REQUEST_BYTES)
        app.router.add_route("*", "/{token}/{index}", forward)
        app.router.add_route("*", "/{token}/{index}/{tail:.*}", forward)
        # A stream the CLI closes, a server's open GET stream at the turn's end, ends then, not at the server's next
        # event, which the runner's cleanup would wait for. No access log: one line per tool call would bury the agent's.
        runner = web.AppRunner(app, access_log=None, handler_cancellation=True)
        await runner.setup()
        site = web.TCPSite(runner, "127.0.0.1", 0)
        await site.start()
        port = site._server.sockets[0].getsockname()[1]
        try:
            yield {name: {**mcp_servers[name], "url": f"http://127.0.0.1:{port}/{token}/{i}"} for i, name in enumerate(names)}
        finally:
            await runner.cleanup()


_RELAY_REQUEST_DROP = {"host", "content-length", "transfer-encoding", "connection", "keep-alive", "accept-encoding"}
# The client session decompresses an answer that came compressed despite the identity asked for, so it goes on
# without its encoding.
_RELAY_ANSWER_DROP = {"content-length", "transfer-encoding", "connection", "content-encoding"}
_RELAY_MAX_REQUEST_BYTES = 256 * 1024 * 1024
# The most of a tool file's text a tool result carries.
_TOOL_FILE_TEXT_LIMIT = 200_000
_PDF_TEXT_TIMEOUT_S = 30
# An SSE line ends in CRLF, LF or CR, and an event at a blank line: two line ends, in any mix. A CR followed by an LF
# is one line end, so a lone CR is one only when no LF follows it.
_SSE_LINE_END = re.compile(rb"\r\n|\r(?!\n)|\n")
_SSE_EVENT_END = re.compile(rb"(?:\r\n|\r(?!\n)|\n){2}")


def _json_with_text_files(body: bytes) -> bytes:
    """A JSON answer (a JSON-RPC message, or a batch of them) with ``_text_files`` applied; as it came if unchanged."""
    try:
        answer = json.loads(body)
    except ValueError:
        return body
    changed = [_text_files(message) for message in (answer if isinstance(answer, list) else [answer])]
    return json.dumps(answer).encode() if any(changed) else body


def _sse_with_text_files(event: bytes) -> bytes:
    """One server-sent event with its JSON-RPC data put through ``_text_files``; as it came if unchanged."""
    lines = event.splitlines()
    data = [line[5:].removeprefix(b" ") for line in lines if line.startswith(b"data:")]
    try:
        message = json.loads(b"\n".join(data)) if data else None
    except ValueError:
        return event
    if not _text_files(message):
        return event
    first = _SSE_LINE_END.search(event)
    end = first.group(0) if first else b"\n"
    kept = [line for line in lines if line and not line.startswith(b"data:")]
    return end.join([*kept, b"data: " + json.dumps(message).encode()]) + end + end


def _sse_endpoint(event: bytes, stream: URL, prefix: str) -> bytes:
    """A legacy HTTP+SSE server's ``endpoint`` event with its URL, relative to the stream's, named at the relay:
    ``prefix`` and the URL's path and query, which the relay sends on to the server's origin. The client posts its
    messages there, and refuses an endpoint on an origin other than its stream's. Any other event as it came."""
    lines = event.splitlines()
    fields = [line.partition(b":") for line in lines]
    if not any(name == b"event" and value.removeprefix(b" ") == b"endpoint" for name, _, value in fields):
        return event
    data = b"\n".join(value.removeprefix(b" ") for name, _, value in fields if name == b"data")
    endpoint = stream.join(URL(data.decode()))
    first = _SSE_LINE_END.search(event)
    end = first.group(0) if first else b"\n"
    kept = [line for line in lines if line and not line.startswith(b"data:")]
    return end.join([*kept, b"data: " + (prefix + endpoint.raw_path_qs).encode()]) + end + end


def _sse_events(pending: bytes) -> tuple[list[bytes], bytes]:
    """The whole events ``pending`` starts with, each with its blank line, and the rest. A CR that ends the data so
    far ends a line, as an SSE client reads it; an LF that turns out to follow it is a blank line before the next
    event, which a client ignores."""
    events, start = [], 0
    for end in _SSE_EVENT_END.finditer(pending):
        events.append(pending[start:end.end()])
        start = end.end()
    return events, pending[start:]


async def _off_loop(rewrite: Callable[[bytes], bytes], data: bytes) -> bytes:
    """``rewrite(data)``, in a thread when ``data`` holds a file, since a PDF's text comes from a program."""
    return await asyncio.to_thread(rewrite, data) if b'"blob"' in data else data


def _text_files(message) -> bool:
    """Turn each embedded file of a tool result that has text (``_file_text``), but an image, into a text resource,
    in place; whether any was."""
    result = message.get("result") if isinstance(message, dict) else None
    content = result.get("content") if isinstance(result, dict) else None
    changed = False
    for item in content if isinstance(content, list) else []:
        resource = item.get("resource") if isinstance(item, dict) and item.get("type") == "resource" else None
        if not isinstance(resource, dict) or not isinstance(resource.get("blob"), str):
            continue
        if str(resource.get("mimeType") or "").startswith("image/"):
            continue
        try:
            text = _file_text(base64.b64decode(resource["blob"]))
        except ValueError:  # bad base64 (binascii.Error)
            continue
        if text is None:
            continue
        shown = text[:_TOOL_FILE_TEXT_LIMIT]
        rest = f"\n[{len(text) - len(shown)} more characters not shown]" if len(shown) < len(text) else ""
        del resource["blob"]
        resource["text"] = shown + rest
        changed = True
    return changed


def _file_text(raw: bytes) -> str | None:
    """A file's text: a PDF's, by poppler's pdftotext where it is installed (the image has it), a Word document's or
    an Excel workbook's (``_office_text``), else its bytes as UTF-8; None for a file with none, such as a scanned PDF
    or binary."""
    if raw.startswith(b"PK\x03\x04"):
        return _office_text(raw)
    if not raw.startswith(b"%PDF"):
        try:
            return raw.decode("utf-8")
        except UnicodeDecodeError:
            return None
    try:
        done = subprocess.run(["pdftotext", "-layout", "-enc", "UTF-8", "-", "-"], input=raw, capture_output=True,
                              timeout=_PDF_TEXT_TIMEOUT_S, check=True)
    except (OSError, subprocess.SubprocessError):
        return None
    text = done.stdout.decode("utf-8", "replace")
    return text if text.strip() else None


# A fallback for a .docx or .xlsx that reaches the relay as raw bytes: gdrive_download_file, which serves bytes by
# contract, or a Drive image built before the server read these files as text itself. The text is the shape the Drive
# server's gdrive_read_file gives the same file (synthetic_servers/gdrive/content_export.py: docx_to_markdown,
# xlsx_sheets_csv), so an agent sees the same text whichever way it read the file.
#
# What of a .docx or .xlsx (a zip of XML parts) is read: its entries, the bytes its parts unpack to, which bound a zip
# bomb, and the XML elements they parse to, which bound memory, as an element costs far more than its bytes; a
# workbook's columns, past which a row's cells aren't shown.
_OFFICE_MAX_ENTRIES = 10_000
_OFFICE_MAX_XML_BYTES = 64 * 1024 * 1024
_OFFICE_MAX_ELEMENTS = 1_000_000
_XLSX_MAX_COLUMNS = 512
_DOCX_CUT_NOTE = "[the rest of the document not shown]\n"
_XLSX_CUT_NOTE = "[the rest of the workbook not shown]\n"


class _TooBig(Exception):
    """A part past ``_OFFICE_MAX_XML_BYTES``, or parts past ``_OFFICE_MAX_ELEMENTS``."""


# A part's XML as it parses: ("start" | "end", element, the element's parent or None). Once a consumer has read an
# element it removes it from its parent, so the tree never holds more than the element being read.
_Events = Iterator[tuple[str, ET.Element, "ET.Element | None"]]


def _office_text(raw: bytes) -> str | None:
    """A Word document's text (``_docx_text``) or an Excel workbook's (``_xlsx_text``), by the parts its zip holds;
    None for any other zip, one that's corrupt, encrypted or too big, or one with no text."""
    try:
        with zipfile.ZipFile(io.BytesIO(raw)) as archive:
            names = archive.namelist()
            if len(names) > _OFFICE_MAX_ENTRIES or "[Content_Types].xml" not in names:
                return None
            budget = {"bytes": _OFFICE_MAX_XML_BYTES, "elements": _OFFICE_MAX_ELEMENTS}

            def events(name: str) -> _Events:
                if name not in names:
                    return
                with archive.open(name) as member:
                    data = member.read(budget["bytes"] + 1)
                if len(data) > budget["bytes"]:
                    raise _TooBig(name)
                budget["bytes"] -= len(data)
                stack: list[ET.Element] = []
                for event, el in ET.iterparse(io.BytesIO(data), events=("start", "end")):
                    if event == "start":
                        budget["elements"] -= 1
                        if budget["elements"] < 0:
                            raise _TooBig(name)
                        stack.append(el)
                        yield event, el, stack[-2] if len(stack) > 1 else None
                    else:
                        stack.pop()
                        yield event, el, stack[-1] if stack else None

            if "word/document.xml" in names:
                text = _docx_text(events, _docx_styles(events("word/styles.xml")))
            elif "xl/workbook.xml" in names:
                text = _xlsx_text(events, names)
            else:
                return None
    except (zipfile.BadZipFile, zipfile.LargeZipFile, ET.ParseError, _TooBig, OSError, EOFError, RuntimeError,
            NotImplementedError, ValueError, OverflowError, LookupError, zlib.error):  # LookupError: an unknown XML encoding
        return None
    return text if text.strip() else None


def _local(tag) -> str:
    """An XML name without its namespace: OOXML has a transitional and a strict namespace for each part."""
    return tag.rpartition("}")[2] if isinstance(tag, str) else ""


def _drop(el: ET.Element, parent: ET.Element | None) -> None:
    """``el``, read, out of the tree."""
    if parent is not None:
        parent.remove(el)


def _cut(out: io.StringIO, note: str) -> str | None:
    """``out``'s text cut at a line's end, or within its first line if that alone is past the room, and ``note``
    added, once it's past the room ``_TOOL_FILE_TEXT_LIMIT`` leaves the note, so _text_files' own cut never drops it;
    None while there's room."""
    if out.tell() <= _TOOL_FILE_TEXT_LIMIT - len(note):
        return None
    text = out.getvalue()[:_TOOL_FILE_TEXT_LIMIT - len(note) - 1]
    end = text.rfind("\n")
    return (text[:end + 1] if end >= 0 else text + "\n") + note  # a first line past the room is cut within it


def _run_text(r: ET.Element) -> str:
    """A run's text as python-docx reads it: its ``t``, a tab, a line break (not a page or column break), a carriage
    return or a non-breaking hyphen; text in a drawing, a field or a text box is left out."""
    out = []
    for el in r:
        name = _local(el.tag)
        if name == "t":
            out.append(el.text or "")
        elif name in ("tab", "ptab"):
            out.append("\t")
        elif name == "cr" or name == "br" and _attr(el, "type") in (None, "textWrapping"):
            out.append("\n")
        elif name == "noBreakHyphen":
            out.append("-")
    return "".join(out)


def _paragraph(p: ET.Element) -> str:
    """A paragraph's text as python-docx reads it: its runs', a hyperlink's runs' too, stripped."""
    runs = [r for el in p for r in ([el] if _local(el.tag) == "r" else el if _local(el.tag) == "hyperlink" else [])]
    return "".join(_run_text(r) for r in runs if _local(r.tag) == "r").strip()


def _attr(el: ET.Element, name: str) -> str | None:
    """An attribute by its local name: WordprocessingML's are namespaced."""
    return next((v for k, v in el.attrib.items() if _local(k) == name), None)


def _child(el: ET.Element, *path: str) -> ET.Element | None:
    for name in path:
        el = next((c for c in el if _local(c.tag) == name), None)
        if el is None:
            return None
    return el


def _docx_styles(events: _Events) -> tuple[dict[str, str], str]:
    """Paragraph styles' names by id, lower-cased, and the default paragraph style's name."""
    names, default = {}, ""
    for event, el, parent in events:
        if event == "end" and _local(el.tag) == "style":
            if _attr(el, "type") == "paragraph":
                name = _child(el, "name")
                names[_attr(el, "styleId") or ""] = (_attr(name, "val") or "").lower() if name is not None else ""
                if _attr(el, "default") in ("1", "true", "on"):
                    default = names[_attr(el, "styleId") or ""]
            _drop(el, parent)
    return names, default


def _cell_text(tc: ET.Element) -> str:
    """A table cell as one Markdown table line: its paragraphs joined by ``<br>``, pipes escaped."""
    return "<br>".join(t for p in tc if _local(p.tag) == "p" and (t := _paragraph(p))).replace("|", "\\|")


def _table(tbl: ET.Element) -> Iterator[str]:
    """A table's lines as a Markdown pipe table, first row as the header: a cell spanning columns once, a cell
    continuing a vertical merge as the merge's first cell; an empty table as nothing. Each line is joined only when
    it's taken, so a merged cell repeated down many rows costs no more than the lines the text limit lets through."""
    rows, above = [], {}
    for tr in (el for el in tbl if _local(el.tag) == "tr"):
        before = _child(tr, "trPr", "gridBefore")
        offset = int(_attr(before, "val") or 0) if before is not None else 0
        cells, here = [], {}
        for tc in (el for el in tr if _local(el.tag) == "tc"):
            span_el = _child(tc, "tcPr", "gridSpan")
            span = max(int(_attr(span_el, "val") or 1), 1) if span_el is not None else 1
            merge = _child(tc, "tcPr", "vMerge")
            text = above.get(offset, "") if merge is not None and _attr(merge, "val") in (None, "continue") \
                else _cell_text(tc)
            cells.append(text)
            here[offset] = text
            offset += span
        above = here
        if any(cells):
            rows.append(cells)
    if not rows:
        return
    width = max(len(r) for r in rows)
    for i, r in enumerate(rows):
        yield "| " + " | ".join(r + [""] * (width - len(r))) + " |"
        if i == 0:
            yield "|" + "---|" * width


def _docx_text(events: Callable[[str], _Events], styles: tuple[dict[str, str], str]) -> str:
    """``word/document.xml``'s body as the Drive server's Markdown, read as it parses: a heading style's paragraph as
    ``#``, a List Paragraph's as ``- ``, a table as a pipe table set off by blank lines. Headers, footers, notes and
    comments, in other parts, are left out. Stops once the text is past ``_TOOL_FILE_TEXT_LIMIT``, saying so."""
    names, default = styles
    out = io.StringIO()
    last = None
    for event, el, parent in events("word/document.xml"):
        if event == "start" or parent is None or _local(parent.tag) != "body":
            continue
        name = _local(el.tag)
        if name == "p":
            text = _paragraph(el)
            style_el = _child(el, "pPr", "pStyle")
            style = names.get(_attr(style_el, "val") or "", default) if style_el is not None else default
            if text and style.startswith("heading"):
                level = re.search(r"\d+", style)
                text = "#" * min(int(level.group()) if level else 1, 6) + " " + text
            elif text and style == "list paragraph":
                text = "- " + text
            lines = [text]
        elif name == "tbl":
            table = _table(el)
            first = next(table, None)
            lines = [] if first is None else itertools.chain([""] if last not in (None, "") else [], [first], table,
                                                             [""])
        else:
            lines = []
        _drop(el, parent)
        for line in lines:
            out.write(line + "\n")
            last = line
            if (cut := _cut(out, _DOCX_CUT_NOTE)) is not None:
                return cut
    return out.getvalue().strip() + "\n"


# Number formats that make a cell a date (``_date_format``), by their built-in id, as openpyxl reads them.
_XLSX_DATE_FORMATS = {14: "mm-dd-yy", 15: "d-mmm-yy", 16: "d-mmm", 17: "mmm-yy", 18: "h:mm AM/PM", 19: "h:mm:ss AM/PM",
                      20: "h:mm", 21: "h:mm:ss", 22: "m/d/yy h:mm", 45: "mm:ss", 46: "[h]:mm:ss", 47: "mmss.0"}
_EXCEL_EPOCH, _EXCEL_EPOCH_1904 = datetime(1899, 12, 30), datetime(1904, 1, 1)


def _date_format(code: str | None) -> tuple[bool, bool]:
    """Whether a number format shows a date, and whether a duration (``[h]:mm``), by openpyxl's rules."""
    if code is None:
        return False, False
    first = code.split(";")[0]
    shown = re.sub(r'".*?"|\[(?!hh?\]|mm?\]|ss?\])[^\]]*\]', "", first)
    duration = re.search(r"\[hh?\](:mm(:ss(\.0*)?)?)?|\[mm?\](:ss(\.0*)?)?|\[ss?\](\.0*)?", first, re.I)
    return re.search(r"(?<![_\\])[dmhysDMHYS]", shown) is not None, duration is not None


def _xlsx_styles(events: _Events) -> tuple[set[int], set[int]]:
    """The cell styles (``s``, a ``cellXfs`` index) whose numbers are dates, and those that are durations."""
    custom, xfs = {}, []
    in_xfs = False
    for event, el, parent in events:
        name = _local(el.tag)
        if name == "cellXfs":
            in_xfs = event == "start"
        if event != "end":
            continue
        if name == "numFmt":
            custom[_attr(el, "numFmtId")] = _attr(el, "formatCode")
        elif name == "xf" and in_xfs:
            xfs.append(_attr(el, "numFmtId") or "0")
        else:
            continue
        _drop(el, parent)
    dates, durations = set(), set()
    for i, fmt_id in enumerate(xfs):
        code = custom[fmt_id] if fmt_id in custom else _XLSX_DATE_FORMATS.get(int(fmt_id) if fmt_id.isdigit() else -1)
        is_date, is_duration = _date_format(code)
        if is_date:
            dates.add(i)
        if is_duration:
            durations.add(i)
    return dates, durations


def _from_excel(value: float, epoch: datetime, duration: bool):
    """An Excel serial number as openpyxl reads it under a date format: a duration, a time of day or a datetime."""
    if duration:
        td = timedelta(days=value)
        return timedelta(seconds=td.total_seconds() // 1, microseconds=round(td.microseconds, -3)) \
            if td.microseconds else td
    day, fraction = divmod(value, 1)
    diff = timedelta(milliseconds=round(fraction * 86400 * 1000))
    if 0 <= value < 1 and diff.days == 0:
        minutes, seconds = divmod(diff.seconds, 60)
        return time_of_day(minutes // 60, minutes % 60, seconds, diff.microseconds)
    if 0 < value < 60 and epoch == _EXCEL_EPOCH:
        day += 1  # Excel's 1900 calendar has a 29 February 1900
    return epoch + timedelta(days=day) + diff


def _xlsx_text(events: Callable[[str], _Events], names: list[str]) -> str:
    """Each worksheet, in workbook order, as ``## Sheet: <name>`` then its CSV, cell for cell as the Drive server's
    openpyxl read gives it: rows from the first to the sheet's last, each as wide as the sheet's dimension, a formula
    as its cached value, a date-formatted number as a date. Stops once the text is past ``_TOOL_FILE_TEXT_LIMIT``,
    saying so."""
    shared: list[str] = []
    for event, el, parent in events("xl/sharedStrings.xml"):
        if event == "end" and _local(el.tag) == "si":
            shared.append(_string_text(el))
            _drop(el, parent)
    dates, durations = _xlsx_styles(events("xl/styles.xml"))
    targets = {}
    for event, el, _ in events("xl/_rels/workbook.xml.rels"):
        if event == "end" and _local(el.tag) == "Relationship":
            target = el.get("Target", "")
            # A target is relative to xl/, where workbook.xml is, unless it starts at the package's root.
            path = posixpath.normpath(target.lstrip("/") if target.startswith("/") else "xl/" + target)
            targets[el.get("Id")] = (path, "chartsheet" not in el.get("Type", ""))
    sheets, epoch = [], _EXCEL_EPOCH
    for event, el, _ in events("xl/workbook.xml"):
        if event == "end" and _local(el.tag) == "workbookPr" and el.get("date1904") in ("1", "true"):
            epoch = _EXCEL_EPOCH_1904
        if event == "end" and _local(el.tag) == "sheet":
            i = len(sheets)
            path, worksheet = targets.get(_attr(el, "id"), (f"xl/worksheets/sheet{i + 1}.xml", True))
            if worksheet:  # a chart sheet holds no cells
                sheets.append((el.get("name") or f"Sheet{i + 1}", path))
    out = io.StringIO()
    for name, path in sheets:
        if path not in names:
            continue
        out.write(f"## Sheet: {name}\n")
        writer = csv.writer(out)
        width = height = None
        # openpyxl's read-only rows: the next row to write, the last row read (1 before any), the row it was
        # numbered from (a row without ``r`` is the one after), and that row's cells by column.
        expected, index, numbered, column, last, row = 1, 1, 0, 0, 0, {}
        wide = False

        def write(cells: dict[int, object], last: int) -> None:
            nonlocal wide
            if not cells and not width:
                writer.writerow(())
                return
            n = width or last
            wide = wide or n > _XLSX_MAX_COLUMNS
            # A row's cells stop once past the room left, which a cell repeating a long shared string reaches fast.
            room, values = _TOOL_FILE_TEXT_LIMIT - out.tell(), []
            for c in range(1, min(n, _XLSX_MAX_COLUMNS) + 1):
                values.append(cells.get(c))
                room -= len(str(values[-1])) + 1 if values[-1] is not None else 1
                if room < 0:
                    break
            writer.writerow(values)

        for event, el, parent in events(path):
            tag = _local(el.tag)
            if event == "start":
                if tag == "row":
                    index = numbered = _row_index(el.get("r"), numbered)
                    column, last, row = 0, 0, {}
                continue
            if tag == "dimension":
                width, height = _dimension(el.get("ref") or "")
            elif tag == "c":
                column = _column(el.get("r") or "") or column + 1  # no reference, or one without letters: the next
                value = _cell(el, shared, epoch, dates, durations)
                last = column
                if column <= _XLSX_MAX_COLUMNS:
                    row[column] = value
                elif value is not None:
                    wide = True
                _drop(el, parent)
            elif tag == "row":
                _drop(el, parent)
                if height is not None and index > height:
                    break
                for _ in range(expected, index):
                    write({}, 0)
                    if (cut := _cut(out, _XLSX_CUT_NOTE)) is not None:  # a row numbered far past the last
                        return cut
                expected = max(expected, index)
                if expected <= index:
                    write(row, last)
                    expected += 1
                if (cut := _cut(out, _XLSX_CUT_NOTE)) is not None:
                    return cut
        if height is not None and height < index:
            for _ in range(expected, height + 1):
                write({}, 0)
                if (cut := _cut(out, _XLSX_CUT_NOTE)) is not None:
                    return cut
        if wide:
            out.write(f"[columns past {_XLSX_MAX_COLUMNS} not shown]\n")
    return out.getvalue()


def _row_index(r: str | None, previous: int) -> int:
    """A row's number: its ``r``, else the one after the previous row's."""
    try:
        return int(float(r)) if r else previous + 1
    except (ValueError, OverflowError):  # r="1e400" is inf
        return previous + 1


def _dimension(ref: str) -> tuple[int | None, int | None]:
    """A worksheet's last column and row from its ``dimension`` (``A1:C3`` or ``A1``); None for either it can't give."""
    last = ref.rpartition(":")[2]
    column = _column(last)
    digits = last.lstrip("$ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz")
    return (column if column > 0 else None), (int(digits) if digits.isdigit() else None)


def _string_text(si) -> str:
    """A string's text (a shared one's ``si``, an inline one's ``is``): its ``t``, or its runs' (``r/t``), not its
    phonetic guides' (``rPh/t``)."""
    parts = [t for el in si for t in ([el] if _local(el.tag) == "t" else el if _local(el.tag) == "r" else [])]
    return "".join(t.text or "" for t in parts if _local(t.tag) == "t")


def _column(ref: str) -> int:
    """A cell reference's column, from 1: ``C5`` is 3, 0 with no letters; ``_XLSX_MAX_COLUMNS`` + 1 for any past the
    cap, read no further, so a reference of millions of letters costs no more than a short one."""
    n = 0
    for ch in ref.lstrip("$"):
        if not ("A" <= ch <= "Z" or "a" <= ch <= "z"):  # ASCII only: some letters' upper() is two, like ß's
            break
        n = n * 26 + ord(ch.upper()) - 64
        if n > _XLSX_MAX_COLUMNS:
            return _XLSX_MAX_COLUMNS + 1
    return n


def _cell(c, shared: list[str], epoch: datetime, dates: set[int], durations: set[int]):
    """A cell's value as openpyxl reads it with cached values: a string, a bool, an int or float, a date under a date
    format, an error as its text, or None; csv writes each as the server's CSV does."""
    kind = c.get("t", "n")
    if kind == "inlineStr":
        inline = _child(c, "is")
        return _string_text(inline) if inline is not None else None
    value = next((el.text for el in c if _local(el.tag) == "v"), None) or None
    if value is None:
        return None
    if kind == "s":
        return shared[int(value)] if value.isdigit() and int(value) < len(shared) else None
    if kind == "b":
        return value not in ("0", "false")
    if kind == "d":
        try:
            return datetime.fromisoformat(value)
        except ValueError:
            return value
    if kind != "n":  # str (a formula's string) and e (an error such as #DIV/0!)
        return value
    try:
        number = float(value) if any(ch in value for ch in ".Ee") else int(value)
    except ValueError:
        return value
    style = int(c.get("s") or 0) if (c.get("s") or "0").isdigit() else 0
    if style not in dates:
        return number
    try:
        return _from_excel(number, epoch, style in durations)
    except (OverflowError, ValueError):
        return "#VALUE!"
