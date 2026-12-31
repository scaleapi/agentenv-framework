"""Subprocess wrapper around xAI's Grok Build CLI (`grok`): one headless run per turn, whose ``streaming-json`` events
are parsed into a result. Each A2A context has a GROK_HOME of its own, holding its sessions and the config.toml each
turn writes, and every model call the CLI makes goes through a relay of the turn's own, which counts it, tells the
model the env's date on an armed clock (``grok_date``) and hands the atif/1 copy each call as it ends."""

from __future__ import annotations

import asyncio
import base64
import contextlib
import hashlib
import json
import logging
import mimetypes
import os
import re
import shutil
import signal
import threading
import time
import uuid
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field, replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Literal

import tomli_w
from jsonschema import Draft202012Validator, SchemaError, ValidationError

from agent_egress import clock_armed, egress_env
from agentenv_protocol.a2a_agent import BuiltinTools, Usage
from grok_date import env_date_rewrite
from model_relay import Calls, model_relay

logger = logging.getLogger(__name__)

# The model a run uses when neither the task nor the agent-config names one, as the endpoint names it.
DEFAULT_MODEL = os.environ.get("GROK_BUILD_MODEL", "xai/grok-4.6")
ERROR_MESSAGE_LIMIT = 4000
ROLE_HEADER = "AgentEnv-Role"
# What agent-env gives an agent for [model.headers]: a JSON object of header names to values.
MODEL_HEADERS_ENV = "LITELLM_EXTRA_HEADERS"
WORKSPACE_DIR = os.environ.get("GROK_WORKSPACE_DIR", "/app")
# Each A2A context's GROK_HOME lives under here, so a session id resumes only that conversation; under $HOME so
# agents installed on one host don't share state.
CONTEXTS_ROOT = os.environ.get("GROK_CONTEXTS_ROOT") or os.path.join(os.environ.get("HOME", "/data"), "contexts")
# The CLI version the catalog keys, tool ids and date pattern are checked against; a test holds it to the image's pin.
TOOLS_CLI_VERSION = "1.0.92"
# The pinned CLI's built-in catalog: a model it knows runs under its own key, with only its routing overridden, so it
# keeps the label, effort menu, context window and compaction xAI tuned it with.
BUILTIN_MODELS = ("grok-4.6", "grok-4.5")
# What the pinned CLI's built-in grok-4.6, its default, is configured with: a Grok model it doesn't know runs with
# these, under a label of its own, rather than as an unknown model's fallback (200k context, no effort menu, the
# label "Grok", no compaction headers).
_GROK_DEFAULTS: dict[str, Any] = {
    "api_backend": "responses",
    "context_window": 500_000,
    "model_family": "xai",
    "auto_compact_threshold_percent": 80,
    "compaction_at_tokens": True,
    "compactions_remaining": 1,
    "reasoning_efforts": [{"value": "xhigh"}, {"value": "high", "default": True}, {"value": "medium"},
                          {"value": "low"}],
}
_GROK_VERSION = re.compile(r"grok-(?P<version>\d+(?:\.\d+)*)(?![\d.])")
# How much of an MCP tool's result the CLI hands the model inline, its default 20,000 bytes raised to what Claude Code
# allows (25,000 tokens); a longer one is cut and the whole written under the session.
MCP_MAX_OUTPUT_BYTES = 100_000
# Where the pinned CLI keeps its global memory scope's curated notes, under GROK_HOME (its built-in docs, 13-memory.md:
# `memory-v2/global/` and `memory-v2/workspaces/<project>-<hash>/`, each with `topics/`, `observations/_inbox/` and a
# generated `MEMORY.md`). Topic files sit directly under `topics/`; the CLI regenerates each scope's MEMORY.md and
# injects it, up to 8 KiB, at a session's start. The global scope needs no workspace hash, which xAI doesn't document.
MEMORY_TOPICS = Path("memory-v2") / "global" / "topics"
# A task folder's own index, which may not go in as MEMORY.md (the CLI's generated file), kept as a topic of this name.
_MEMORY_INDEX_TOPIC = "memory-index.md"
_MEMORY_SEEDED = ".agentenv-memory-seeded"
# What a context's memory is on disk, under its GROK_HOME: the CLI's memory folder and the seed marker.
MEMORY_STATE = ("memory-v2", _MEMORY_SEEDED)

# The pinned CLI's own tools, by the internal ids `--tools` and `--disallowed-tools` take. `search_tool` and `use_tool`,
# through which the model reaches every MCP tool, stay with any selection, and `ask_user_question` is off on every
# turn, so a headless run never waits for a human.
GrokTool = Literal["run_terminal_cmd", "read_file", "search_replace", "write", "list_dir", "grep", "todo_write", "task",
                   "get_task_output", "wait_tasks", "kill_task", "scheduler_create", "scheduler_delete",
                   "scheduler_list", "monitor", "workflow", "enter_plan_mode", "exit_plan_mode", "image_gen",
                   "image_edit", "image_to_video", "reference_to_video", "web_search", "x_search"]
_KEPT_TOOLS = ("search_tool", "use_tool")


# The protocol's selection of an agent's own tools, over the CLI's tool ids.
GrokTools = BuiltinTools[GrokTool]


def tool_flags(builtin_tools: GrokTools | None, *, web_tools: bool, mcp: bool = True) -> list[str]:
    """The CLI flags that select its tools: ``--tools`` for an allowlist (``disable: "*"`` keeps only the MCP tools),
    ``--disallowed-tools`` for a denylist, and ``--disable-web-search`` when ``web_tools`` is False, which removes the
    web tools whatever the selection keeps. With no MCP servers (``mcp`` False), an allowlist also drops ``search_tool``
    and ``use_tool``, which would reach none and are the only tools ``--tools`` can't leave out."""
    flags: list[str] = []
    if builtin_tools is not None and isinstance(builtin_tools.disable, list):
        if builtin_tools.disable:
            flags += ["--disallowed-tools", ",".join(builtin_tools.disable)]
    elif builtin_tools is not None:
        kept = [tool for tool in builtin_tools.only or [] if web_tools or tool not in _WEB_TOOLS]
        flags += ["--tools", ",".join(dict.fromkeys([*kept, *_KEPT_TOOLS]))]
        if not mcp:
            flags += ["--disallowed-tools", ",".join(_KEPT_TOOLS)]
    if not web_tools:
        flags.append("--disable-web-search")
    return flags


def context_home(context_id: str) -> Path:
    """The context's GROK_HOME. A stable short hash keeps the path filesystem-safe whatever the context id holds."""
    return Path(CONTEXTS_ROOT) / hashlib.sha1(context_id.encode()).hexdigest()[:16] / "grok"


def session_dir(context_id: str, session_id: str, workspace: str = WORKSPACE_DIR) -> Path:
    """Where the CLI keeps a session of the context run in ``workspace``: under its GROK_HOME's sessions, by the
    workspace's path percent-encoded, as the pinned CLI names them."""
    return context_home(context_id) / "sessions" / _encoded_cwd(workspace) / session_id


def _encoded_cwd(path: str) -> str:
    return "".join(char if char.isalnum() or char in "-_." else f"%{ord(char):02X}" for char in path)


def endpoint_root(environ: Mapping[str, str]) -> str:
    """The endpoint's API root, before /v1: LITELLM_BASE_URL may end in /v1 or not."""
    return (environ.get("LITELLM_BASE_URL") or "").rstrip("/").removesuffix("/v1")


def catalog_entry(model: str) -> tuple[str, dict[str, Any]]:
    """The CLI's catalog key for ``model``, as the endpoint names it, and what its ``[model."<key>"]`` table sets
    beside routing. A model the CLI has built in (``xai/grok-4.6``, or ``grok-4.6``) runs under its own key with
    nothing else set; another Grok model gets its default's settings and its own label (``Grok 4.7``, or ``Grok``
    when its name has no version); any other model runs as the CLI configures a model it doesn't know."""
    bare = model.rsplit("/", 1)[-1]
    if bare in BUILTIN_MODELS:
        return bare, {}
    if bare.startswith("grok") and re.fullmatch(r"[A-Za-z0-9._-]+", bare):
        version = _GROK_VERSION.match(bare)
        return bare, {**_GROK_DEFAULTS, "system_prompt_label": f"Grok {version['version']}" if version else "Grok"}
    return re.sub(r"[^A-Za-z0-9._-]", "-", model), {}


# The effort menus of the pinned CLI's built-in models, highest first. The CLI refuses a level its model's menu lacks,
# `max` and `none` among them, so a run asked for one gets the nearest it has.
_EFFORT_MENUS = {"grok-4.6": ("xhigh", "high", "medium", "low"), "grok-4.5": ("high", "medium", "low")}
_LOWEST_EFFORTS = ("none", "minimal")


def effort_for(key: str, settings: Mapping[str, Any], effort: str | None) -> str | None:
    """The level to ask the CLI for when a run asks for ``effort`` on the catalog key ``key``: the level itself when the
    model's menu has it, its highest for one above the menu (``max``, or ``xhigh`` on a model without it), its lowest
    for ``none`` or ``minimal``. A model with no menu takes the level as asked, which the CLI then ignores."""
    # A menu the task's model_settings spell out wins over the pinned CLI's built-in one.
    menu = tuple(entry["value"] for entry in settings.get("reasoning_efforts") or ()) or _EFFORT_MENUS.get(key, ())
    if effort is None or not menu or effort in menu:
        return effort
    if effort in _LOWEST_EFFORTS:
        return menu[-1]
    if effort in ("max", "xhigh"):
        return menu[0]
    return effort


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


def _mcp_headers(headers: Mapping[str, str] | None, role: str | None) -> dict[str, str]:
    """A server's registered headers; the run's role, when it has one, replaces a role header they name. One without
    an Authorization header gets a placeholder: the CLI probes such a server for OAuth first, which the first prompt,
    waiting two seconds for its MCP servers, doesn't wait out."""
    merged = dict(headers or {})
    if role:
        merged = {name: value for name, value in merged.items() if name.lower() != ROLE_HEADER.lower()}
        merged[ROLE_HEADER] = role
    if not any(name.lower() == "authorization" for name in merged):
        merged["Authorization"] = "Bearer agentenv"
    return merged


def build_config(model: str, relay: str, mcp_servers: Mapping[str, Mapping[str, Any]] | None,
                 model_header_values: Mapping[str, str], role: str | None, *, temperature: float | None = None,
                 top_p: float | None = None, model_settings: Mapping[str, Any] | None = None,
                 memory: bool = False) -> tuple[dict[str, Any], dict[str, str]]:
    """The turn's config.toml and the environment its values name. Header values reach the CLI as environment that
    the file names (``env_http_headers``, and ``${VAR}`` in an MCP server's headers), so no credential is written to
    disk. Only the turn's model is routed to the relay; the other built-in keys are disabled, so nothing the model or
    a subagent picks can reach xAI's own endpoints without the relay's dating and counting."""
    key, settings = catalog_entry(model)
    secrets: dict[str, str] = {}

    def by_env(prefix: str, headers: Mapping[str, str]) -> dict[str, str]:
        named = {}
        for index, (name, value) in enumerate(headers.items()):
            variable = f"{prefix}_{index}"
            secrets[variable] = value
            named[name] = variable
        return named

    # ``model_settings`` is the task's own word on the model's ``[model."<key>"]`` table (``context_window``,
    # ``reasoning_efforts``, ``system_prompt_label``, ``auto_compact_threshold_percent``...), laid over the catalog's, so
    # a model the CLI doesn't know, Claude say, needn't run on its fallback (200k context, no effort menu, the label
    # "Grok"). Routing (model, base_url, key) stays the agent's.
    entry: dict[str, Any] = {**settings, **(model_settings or {}), "model": model, "base_url": f"{relay}/v1",
                             "env_key": "LITELLM_API_KEY"}
    if temperature is not None:
        entry["temperature"] = temperature
    if top_p is not None:
        entry["top_p"] = top_p
    if model_header_values:
        entry["env_http_headers"] = by_env("AGENTENV_MODEL_HEADER", model_header_values)
    config: dict[str, Any] = {
        "features": {"remote_fetch": False, "telemetry": False, "ask_user_question": False},
        "cli": {"auto_update": False},
        "models": {"default": key, "disabled_models": [name for name in BUILTIN_MODELS if name != key]},
        "model": {key: entry},
        "mcp": {"max_output_bytes": MCP_MAX_OUTPUT_BYTES},
        # A workspace's .mcp.json, and Claude's or Cursor's hooks and MCP servers in the same home, would start what
        # the task didn't give the agent.
        "claude_compat": {"imported": True},
        "compat": {"claude": {"hooks": False, "mcps": False}, "cursor": {"hooks": False, "mcps": False}},
    }
    if memory:
        config["memory"] = {"enabled": True}
    servers: dict[str, Any] = {}
    for index, (name, info) in enumerate((mcp_servers or {}).items()):
        headers = _mcp_headers(info.get("headers"), role)
        servers[name] = {"url": info["url"], "headers": {
            header: "${" + variable + "}" for header, variable in by_env(f"AGENTENV_MCP_{index}_HEADER",
                                                                         headers).items()}}
    if servers:
        config["mcp_servers"] = servers
    return config, secrets


# What a task can't reach per turn: the runner sends the agent only the fields its card advertises, so a deploy's
# environment carries the memory folder and the per-model CLI settings, and the step's model_params carry sampling.
MEMORY_DIR_ENV = "GROK_BUILD_MEMORY_DIR"
MODEL_SETTINGS_ENV = "GROK_BUILD_MODEL_SETTINGS"
# The routing keys no model_settings may set.
RESERVED_MODEL_KEYS = frozenset({"model", "base_url", "env_key", "env_http_headers"})
# The model_params the CLI's model table takes, by name.
SAMPLING_PARAMS = ("temperature", "top_p", "max_completion_tokens")


def env_memory_dir(environ: Mapping[str, str] = os.environ) -> str | None:
    return (environ.get(MEMORY_DIR_ENV) or "").strip() or None


def env_model_settings(model: str | None, environ: Mapping[str, str] = os.environ) -> dict[str, Any]:
    """The CLI table settings the deploy's GROK_BUILD_MODEL_SETTINGS (a JSON object keyed by model name, as the task
    names it or without its provider prefix) gives ``model``; {} for a model it doesn't name."""
    raw = (environ.get(MODEL_SETTINGS_ENV) or "").strip()
    if not raw:
        return {}
    try:
        by_model = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise ValueError(f"{MODEL_SETTINGS_ENV} isn't JSON: {exc}") from exc
    if not isinstance(by_model, dict) or not all(isinstance(v, dict) for v in by_model.values()):
        raise ValueError(f"{MODEL_SETTINGS_ENV} must be a JSON object of model name to settings object")
    name = model or DEFAULT_MODEL
    settings = by_model.get(name) or by_model.get(name.rsplit("/", 1)[-1]) or {}
    if reserved := sorted(RESERVED_MODEL_KEYS & settings.keys()):
        raise ValueError(f"{MODEL_SETTINGS_ENV} can't set {reserved}: the agent routes the model")
    return settings


def sampling_from_params(model_params: Mapping[str, Any] | None) -> dict[str, Any]:
    """The step's model_params the CLI's model table takes (temperature, top_p, max_completion_tokens); any other
    key is logged and left out."""
    params = dict(model_params or {})
    taken = {k: params.pop(k) for k in SAMPLING_PARAMS if params.get(k) is not None}
    params = {k: v for k, v in params.items() if v is not None}
    if params:
        logger.warning(f"Ignoring model_params the Grok Build CLI has no setting for: {sorted(params)}")
    return taken


def seed_memory(home: Path, source: str) -> Path:
    """Put the memory folder ``source`` (a folder on this machine, as an artifact loaded to a path is) where the CLI
    reads its memory: each Markdown file as a topic of the context's global scope, ``topics/<name>.md``, a nested one
    named by its path (``a/b.md`` as ``a-b.md``) since topics sit directly under ``topics/``, and the folder's own
    ``MEMORY.md`` as ``memory-index.md``, since the CLI writes the scope's MEMORY.md itself. Done once per context: the
    CLI edits its topics as it runs, which a later turn's copy would undo."""
    src = Path(source)
    if not src.is_dir():
        raise FileNotFoundError(f"memory_dir {source!r} is not a folder")
    topics = home / MEMORY_TOPICS
    marker = home / _MEMORY_SEEDED
    if marker.exists():
        return topics
    planned: dict[str, Path] = {}
    for path in sorted(src.rglob("*.md")):
        if not path.is_file():
            continue
        relative = path.relative_to(src)
        name = _MEMORY_INDEX_TOPIC if relative == Path("MEMORY.md") else "-".join(relative.parts)
        name = re.sub(r"[^a-z0-9._-]+", "-", name.lower())
        if name in planned:
            raise ValueError(f"memory_dir {source!r}: {planned[name].relative_to(src)} and {relative} would both "
                             f"become the topic {name}")
        planned[name] = path
    if not planned:
        raise FileNotFoundError(f"memory_dir {source!r} holds no Markdown files")
    topics.mkdir(parents=True, exist_ok=True)
    for name, path in planned.items():
        shutil.copyfile(path, topics / name)
    copied = len(planned)
    marker.write_text(str(src))
    logger.info(f"Seeded {copied} memory topic(s) from {src} into {topics}")
    return topics


def write_config(home: Path, config: Mapping[str, Any]) -> None:
    """config.toml in ``home``, replaced whole, so a CLI starting while it's written reads the old or the new."""
    home.mkdir(parents=True, exist_ok=True)
    staged = home / f".config.toml.{uuid.uuid4().hex}"
    staged.write_bytes(tomli_w.dumps(dict(config)).encode())
    staged.chmod(0o600)
    staged.replace(home / "config.toml")


# The environment every run of the CLI gets: no updates, telemetry, trace uploads (whose drain holds the CLI for up to
# 150 s at exit), error reports, managed or remote config, sandbox or memory, and a trusted workspace, so its
# AGENTS.md and project skills apply as they do for an interactive user.
_CLI_ENV = {
    "GROK_DISABLE_AUTOUPDATER": "1",
    "DISABLE_TELEMETRY": "1",
    "GROK_TELEMETRY_ENABLED": "false",
    "GROK_TELEMETRY_TRACE_UPLOAD": "false",
    "GROK_TELEMETRY_MIXPANEL_ENABLED": "false",
    "DISABLE_ERROR_REPORTING": "1",
    "GROK_FEEDBACK_ENABLED": "false",
    "GROK_MANAGED_CONFIG": "0",
    "GROK_STORAGE_MODE": "local",
    "GROK_SANDBOX": "off",
    "GROK_SANDBOX_MODE": "off",
    "GROK_FOLDER_TRUST": "0",
    "GROK_MEMORY": "0",
}
# Names the CLI would read a key or another endpoint from, which the run's config must not be second to.
_DROPPED_ENV = ("XAI_API_KEY", "GROK_API_KEY", "GROK_XAI_API_BASE_URL", "GROK_CONFIG", "GROK_CONFIG_PATH",
                "GROK_MODEL", "GROK_AGENT")


def cli_env(context_id: str, environ: Mapping[str, str] = os.environ, *, secrets: Mapping[str, str] | None = None,
            urls: list[str] | None = None, armed: bool = False, web_tools: bool = True,
            memory: bool = False) -> dict[str, str]:
    """The CLI's environment for ``context_id``: this process's, with the context's GROK_HOME, ``_CLI_ENV``, the
    config's header values (``secrets``), and on an armed clock the egress proxy (``egress_env``) for what the CLI's
    commands and MCP clients reach, the env's MCP servers (``urls``) among them; its model calls go to the turn's relay
    on loopback, which stays direct. The CLI stays on real time: libfaketime can't reach a static binary, and what it
    starts reads the env's clock."""
    env = {name: value for name, value in environ.items() if name not in _DROPPED_ENV}
    env.update(_CLI_ENV, GROK_HOME=str(context_home(context_id)), **(secrets or {}))
    if memory:
        # Applied after _CLI_ENV, whose default is memory off: a task that asks for memory gets it.
        env["GROK_MEMORY"] = "1"
    if not web_tools:
        env["GROK_BACKEND_SEARCH"] = "0"
    no_proxy = ",".join(dict.fromkeys(filter(None, ["127.0.0.1", "localhost", *(env.get("NO_PROXY") or "").split(",")])))
    env.update(NO_PROXY=no_proxy, no_proxy=no_proxy)
    return {**env, **egress_env(environ, urls or [], armed=armed)}


def describe_call(headers: Mapping[str, str], body: bytes) -> dict[str, Any]:
    """What a model call's headers say of where it came from, for the atif/1 copy: the CLI session it belongs to (a
    subagent's own), its conversation (empty for a session-title call) and its agent."""
    lowered = {name.lower(): value for name, value in headers.items()}
    return {"grok": {"session": lowered.get("x-grok-session-id") or None, "conv": lowered.get("x-grok-conv-id") or None,
                     "agent": lowered.get("x-grok-agent-id") or None}}


@dataclass
class GrokResult:
    response: str
    tool_call_count: int
    session_id: str | None
    trajectory: list[dict] = field(default_factory=list)
    error: str | None = None
    error_code: str | None = None
    structured_output: object | None = None
    # What the turn's model calls used, as its model relay counted them.
    usage: Usage | None = None
    # The CLI runs the turn took: more than one when it was resumed after the endpoint failed it.
    attempts: int = 1
    # The root loop's model responses the turn's runs printed, each closed by its usage event.
    responses: int = 0
    # The error event the run ended on, which tells a failure the endpoint caused from another (``resumable_failure``).
    error_event: str | None = None
    stop_reason: str | None = None


def validate_output_format(output_format: dict) -> dict:
    if output_format.get("type") != "json_schema" or not isinstance(output_format.get("schema"), dict):
        raise ValueError("output_format must contain type=json_schema and a schema object")
    try:
        Draft202012Validator.check_schema(output_format["schema"])
    except SchemaError as exc:
        raise ValueError("output_format contains an invalid JSON schema") from exc
    return output_format["schema"]


# The attribution the last run sent, which /ext/attribution-probe reads back so the validator can confirm
# project_id/task_id were wired through.
_last_attribution: dict[str, str | None] = {"project_id": None, "task_id": None, "last_seen_at_utc": None}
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


def prompt_blocks(prompt: str, attachment_paths: list[str] | None = None) -> list[dict[str, Any]]:
    """The turn's prompt as the ACP content blocks a ``.json`` prompt file holds: its text, each image attachment as
    an image block, and each other attachment named by its path, which the model reads with its own tools."""
    images, others = [], []
    for path in attachment_paths or []:
        kind = mimetypes.guess_type(path)[0] or ""
        (images if kind in _IMAGE_TYPES else others).append((path, kind))
    text = prompt
    if others:
        text += "\n\nAttached files:\n" + "\n".join(f"- {path}" for path, _ in others)
    blocks: list[dict[str, Any]] = [{"type": "text", "text": text}]
    for path, kind in images:
        blocks.append({"type": "image", "mimeType": kind, "data": base64.b64encode(Path(path).read_bytes()).decode()})
    return blocks


_IMAGE_TYPES = ("image/png", "image/jpeg", "image/gif", "image/webp")


_RUNNING: set = set()
_PROCESS_CLEANUP_TIMEOUT_S = 5


def kill_running_clis() -> int:
    """Kill every CLI still running a turn, and what each started; how many. The agent's shutdown does: the CLIs, in
    sessions of their own, would outlive its server, as when a reinstall stops it mid-turn."""
    running = [proc for proc in _RUNNING if proc.returncode is None]
    for proc in running:
        _kill_cli(proc)
    return len(running)


def _kill_cli(proc) -> None:
    """Kill the CLI and everything under it: its process group, and, found by parent, the commands it starts in a
    session of their own, which no group kill reaches."""
    pid = getattr(proc, "pid", None)
    if pid is None:
        with contextlib.suppress(ProcessLookupError):
            proc.kill()
        return
    if proc.returncode is not None:
        return
    tree = [pid, *_descendants(pid)]
    with contextlib.suppress(ProcessLookupError, PermissionError):
        os.killpg(pid, signal.SIGKILL)
    for member in tree:
        with contextlib.suppress(ProcessLookupError, PermissionError):
            os.kill(member, signal.SIGKILL)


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


async def _started(spawn):
    """The CLI ``spawn`` starts. A turn cancelled while it starts lets it finish starting, then kills it and what it
    started."""
    start = asyncio.ensure_future(spawn)
    try:
        return await asyncio.shield(start)
    except asyncio.CancelledError:
        with contextlib.suppress(Exception):
            proc = await start
            _kill_cli(proc)
            await _reap(proc)
        raise


_DEFAULT_API_ERROR_RETRIES = 2
_MIN_RETRY_BUDGET_S = 120
# agent-env polls with the timeout it posts, so a resume that spent the budget to zero would leave it no answer.
_DEADLINE_HEADROOM_S = 30
_RETRY_BACKOFF_S = (5, 15)
# The CLI retries a failed model request itself, up to 15 times, and the turn's request up to 10; what still ends a
# run with one of these is an endpoint outage a later resume of its session may get past.
_RESUMABLE_ERROR_MARKERS = ("internal server error", "bad gateway", "service unavailable", "gateway timeout",
                            "overloaded", "stopped responding", "timed out", "connection closed", "connection reset",
                            "error decoding response body", "stream")
_NON_RESUMABLE_ERROR_MARKERS = ("auth", "api key", "quota", "budget", "context length", "context window",
                                "too long", "not found", "invalid", "unsupported", "rate limit")
_HTTP_STATUS = re.compile(r'"?http_status"?\s*:\s*(\d{3})')
_FIRST_FAILURE_LIMIT = 300
_RESUME_PROMPT = (
    "Your previous turn was interrupted by a transient API error before it finished. "
    "The conversation above is intact. Continue the original request from where you "
    "stopped, without redoing work that is already complete, and finish it."
)
# Seconds the CLI may print nothing, while no tool call is running, before the turn is declared stalled. Its own idle
# limit on one model request is 300 s, after which it retries.
_INACTIVITY_TIMEOUT_S = int(os.environ.get("AGENT_CLI_INACTIVITY_TIMEOUT_S", "600"))
_MAX_STDERR_BYTES = 1024 * 1024
# How long the CLI may take to exit once it has ended its turn.
_EXIT_WAIT_S = 30
_STDOUT_READ_BYTES = 64 * 1024
# A misconfigured key can surface in the CLI's error text.
_SECRET_PATTERN = re.compile(r"\bsk-[A-Za-z0-9_-]{8,}|\bxai-[A-Za-z0-9_-]{8,}|Bearer\s+[A-Za-z0-9._~+/=-]+")


def _configured_api_error_retries() -> int:
    raw = os.environ.get("GROK_API_ERROR_RETRIES", "").strip()
    try:
        return max(0, int(raw)) if raw else _DEFAULT_API_ERROR_RETRIES
    except ValueError:
        logger.warning(f"ignoring non-integer GROK_API_ERROR_RETRIES={raw!r}")
        return _DEFAULT_API_ERROR_RETRIES


def resumable_failure(result: GrokResult) -> str | None:
    """What cut the turn short when the endpoint failed it after the CLI's own retries, which a resume of its session
    may get past, else None: an error event naming a 5xx, 408 or 425, or reading as an outage."""
    if result.error is None or not result.session_id or not result.error_event:
        return None
    message = result.error_event
    lowered = message.lower()
    if (match := _HTTP_STATUS.search(message)) is not None:
        status = int(match.group(1))
        return message if status >= 500 or status in (408, 425) else None
    if any(marker in lowered for marker in _NON_RESUMABLE_ERROR_MARKERS):
        return None
    return message if any(marker in lowered for marker in _RESUMABLE_ERROR_MARKERS) else None


def _redact(text: str) -> str:
    return _SECRET_PATTERN.sub("[redacted]", text)


async def run_grok(prompt: str, context_id: str, *, aux_callback: Callable[[str, dict], None] | None = None,
                   **kwargs) -> GrokResult:
    """Run one turn, ``_run_grok``'s, with the turn's model routed to a model relay of the turn's own, which counts
    every model call the CLI makes: its main loop's, its subagents', its compaction's, its title's and its retries'.
    The turn's usage is theirs, a call answered without usage counted as unreported.

    A turn the endpoint cut short after the CLI's own retries (``resumable_failure``) is resumed in its session, up to
    ``GROK_API_ERROR_RETRIES`` times (2 by default) while what is left of ``timeout_s`` and ``max_turns`` allows; its
    result holds every attempt's events and tool calls.

    ``aux_callback``, given when the task builds an atif/1 copy, gets the adapter's aux records: the turn's model and
    effort and the CLI session the turn runs in (``turn``), each call the relay forwards as it ends (``calls``), with
    the CLI session it came from, and each resume, before its attempt starts (``attempt``)."""
    timeout_s = kwargs.pop("timeout_s", 600)
    max_turns = kwargs.pop("max_turns", None)
    model = kwargs.pop("model", None) or DEFAULT_MODEL
    # Chosen here, so the atif/1 copy knows which calls are the session's root loop from the turn's first record.
    session_id = kwargs.pop("session_id", None) or str(uuid.uuid4())
    deadline = time.monotonic() + timeout_s
    retries_left = _configured_api_error_retries()
    calls = Calls() if aux_callback is None else Calls(sink=lambda record: aux_callback("calls", record))
    if aux_callback is not None:
        aux_callback("turn", {"type": "agentenv.turn", "session_id": session_id, "model": model,
                              "effort": kwargs.get("effort")})
    trajectory: list[dict] = []
    tool_calls = responses = 0
    attempts = 1
    first_failure: str | None = None
    async with model_relay(endpoint_root(os.environ), calls, rewrite=env_date_rewrite, describe=describe_call) as relay:
        result = await _run_grok(prompt, context_id, model=model, relay=relay, session_id=session_id,
                                 timeout_s=timeout_s, max_turns=max_turns, **kwargs)
        while True:
            trajectory += result.trajectory
            tool_calls += result.tool_call_count
            responses += result.responses
            turns_left = None if max_turns is None else max_turns - responses
            failure = resumable_failure(result)
            budget_left = deadline - time.monotonic()
            if (failure is None or retries_left <= 0 or budget_left < _MIN_RETRY_BUDGET_S
                    or (turns_left is not None and turns_left <= 0)):
                if failure is not None:
                    logger.warning(f"grok turn cut short ({failure[:200]!r}) and not resumed "
                                   f"(retries_left={retries_left}, budget_left={int(budget_left)}s, "
                                   f"turns_left={turns_left})")
                break
            retries_left -= 1
            first_failure = first_failure or failure
            backoff = _RETRY_BACKOFF_S[min(attempts - 1, len(_RETRY_BACKOFF_S) - 1)]
            logger.warning(f"grok turn cut short ({failure[:200]!r}); resuming session {result.session_id} in "
                           f"{backoff}s with {int(budget_left)}s of the original {timeout_s}s left")
            await asyncio.sleep(backoff)
            attempts += 1
            if aux_callback is not None:
                aux_callback("attempt", {"type": "agentenv.attempt", "attempt": attempts})
            # The attachments are in the session already.
            result = await _run_grok(
                _RESUME_PROMPT, context_id, model=model, relay=relay,
                **{**kwargs, "session_id": result.session_id, "attachment_paths": None, "max_turns": turns_left,
                   "timeout_s": max(int(deadline - time.monotonic()) - _DEADLINE_HEADROOM_S, 1)})
    error = result.error
    if error and first_failure:
        error = f"{error} on attempt {attempts} (attempt 1: {first_failure[:_FIRST_FAILURE_LIMIT]})"
    if error and max_turns is not None and result.stop_reason == "max_turns":
        error = f"Reached maximum number of turns ({max_turns})"
    result = replace(result, trajectory=trajectory, tool_call_count=tool_calls, attempts=attempts, responses=responses,
                     error=_redact(error)[:ERROR_MESSAGE_LIMIT] if error else None)
    result.usage = calls.usage(tool_calls, model)
    return result


async def _run_grok(
    prompt: str,
    context_id: str,
    *,
    model: str,
    relay: str,
    session_id: str | None = None,
    mcp_servers: dict[str, dict] | None = None,
    system_prompt: str | None = None,
    output_format: dict | None = None,
    timeout_s: int = 600,
    project_id: str | None = None,
    task_id: str | None = None,
    role: str | None = None,
    attachment_paths: list[str] | None = None,
    effort: str | None = None,
    builtin_tools: GrokTools | None = None,
    web_tools: bool = True,
    event_callback: Callable[[dict], None] | None = None,
    workspace: str = WORKSPACE_DIR,
    max_turns: int | None = None,
    temperature: float | None = None,
    top_p: float | None = None,
    model_settings: Mapping[str, Any] | None = None,
    memory: bool = False,
    memory_dir: str | None = None,
) -> GrokResult:
    """Run one ``grok`` headless run in ``workspace``: ``session_id``'s session, resumed (``-r``) once it exists and
    created under that id (``-s``) until then, or a new one. ``event_callback`` gets each event as the CLI
    prints it: exactly the events of the returned trajectory, in order. ``max_turns`` bounds the run's tool rounds, as
    ``--max-turns`` does; the CLI ends a run that reaches it as cancelled."""
    attribution = _attribution_headers(project_id, task_id)
    if attribution:
        _record_attribution(project_id, task_id)
    schema = validate_output_format(output_format) if output_format is not None else None
    home = context_home(context_id)
    memory = memory or memory_dir is not None
    config, secrets = build_config(model, relay, mcp_servers, provider_headers(os.environ, attribution), role,
                                   temperature=temperature, top_p=top_p, model_settings=model_settings, memory=memory)
    write_config(home, config)
    if memory_dir is not None:
        seed_memory(home, memory_dir)
    key = config["models"]["default"]
    turn_dir = home / "turns"
    turn_dir.mkdir(parents=True, exist_ok=True)
    prompt_file = turn_dir / f"{uuid.uuid4().hex}.json"
    prompt_file.write_text(json.dumps(prompt_blocks(prompt, attachment_paths)))
    session = session_id or str(uuid.uuid4())
    # A session the caller named before its first run started it, as one bound before a cancelled or failed first
    # turn, is created under that id.
    resume = session_id is not None and session_dir(context_id, session_id, workspace).is_dir()
    cmd = ["grok", "--prompt-file", str(prompt_file), "--output-format", "streaming-json", "--always-approve",
           *(["-r", session] if resume else ["-s", session]), "-m", key, "--cwd", workspace,
           *tool_flags(builtin_tools, web_tools=web_tools, mcp=bool(mcp_servers))]
    if asked := effort_for(key, {**catalog_entry(model)[1], **(model_settings or {})}, effort):
        if asked != effort:
            logger.info(f"effort {effort!r} isn't on {key}'s menu; asking for {asked!r}")
        cmd += ["--reasoning-effort", asked]
    if system_prompt:
        cmd += ["--append-system-prompt", system_prompt]
    if max_turns is not None:
        cmd += ["--max-turns", str(max(max_turns, 1))]
    if schema is not None:
        cmd += ["--json-schema", json.dumps(schema, separators=(",", ":"))]
    armed = clock_armed()
    env = cli_env(context_id, secrets=secrets, urls=[info["url"] for info in (mcp_servers or {}).values()],
                  armed=armed, web_tools=web_tools, memory=memory)
    logger.info(f"Running grok (session={session}, resume={resume}, model={model}, key={key}, "
                f"effort={effort}, temperature={temperature}, memory={memory}, ctx={context_id[:12]}, mcp={list((mcp_servers or {}).keys())})")
    parser = EventParser(event_callback, session)
    proc = await _started(asyncio.create_subprocess_exec(
        *cmd, stdin=asyncio.subprocess.DEVNULL, stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE,
        env=env, start_new_session=True))
    _RUNNING.add(proc)
    try:
        stderr, stopped = await _drain(proc, parser, timeout_s)
    except BaseException:
        _kill_cli(proc)
        await _reap(proc)
        raise
    finally:
        _RUNNING.discard(proc)
        prompt_file.unlink(missing_ok=True)
    result = parser.result(stderr, proc.returncode, stopped, timeout_s)
    if schema is not None and result.error is None:
        _check_structured_output(result, parser.structured_output, schema)
    return result


async def _drain(proc, parser: EventParser, timeout_s: float) -> tuple[bytes, str | None]:
    """Read the CLI's events until it ends its turn or exits, handing each to ``parser``; its stderr, and what stopped
    it early, if anything: the turn's ``timeout`` or a ``stall``, no output for ``parser.quiet_s()`` while no tool
    call runs. Reading stops at the turn's end or error, since a process the CLI started may hold its output open, and
    a CLI that hasn't exited within ``_EXIT_WAIT_S`` of it is killed."""
    async def read_stderr() -> bytes:
        kept = bytearray()
        while chunk := await proc.stderr.read(65536):
            kept.extend(chunk[:max(0, _MAX_STDERR_BYTES - len(kept))])
        return bytes(kept)

    stderr_task = asyncio.create_task(read_stderr())
    loop = asyncio.get_running_loop()
    deadline = loop.time() + timeout_s
    pieces: list[bytes] = []
    stopped: str | None = None
    try:
        while not parser.finished():
            remaining = deadline - loop.time()
            if remaining <= 0:
                stopped = "timeout"
                break
            wait = remaining if parser.tools_running() else min(remaining, parser.quiet_s())
            try:
                chunk = await asyncio.wait_for(proc.stdout.read(_STDOUT_READ_BYTES), timeout=wait)
            except asyncio.TimeoutError:
                stopped = "timeout" if loop.time() >= deadline else "stall"
                break
            if not chunk:
                break
            *ends, rest = chunk.split(b"\n")
            for end in ends:
                pieces.append(end)
                parser.on_line(b"".join(pieces).decode(errors="replace"))
                pieces = []
            pieces.append(rest)
        if pieces and not parser.finished():
            parser.on_line(b"".join(pieces).decode(errors="replace"))
        if stopped is not None:
            _kill_cli(proc)
            await _reap(proc)
            return b"", stopped
        try:
            await asyncio.wait_for(proc.wait(), min(max(deadline - loop.time(), 1), _EXIT_WAIT_S))
        except asyncio.TimeoutError:
            _kill_cli(proc)
            await _reap(proc)
        with contextlib.suppress(asyncio.TimeoutError):
            return await asyncio.wait_for(asyncio.shield(stderr_task), _PROCESS_CLEANUP_TIMEOUT_S), None
        return b"", None
    finally:
        stderr_task.cancel()


def _check_structured_output(result: GrokResult, structured: object, schema: dict) -> None:
    """Holds the run's structured output to the schema; the CLI's own check gives the model three tries."""
    if structured is None:
        try:
            structured = json.loads(result.response)
        except json.JSONDecodeError as exc:
            result.error = f"Grok Build returned a response that does not match output_format: {exc}"
            result.error_code = "invalid_output_format"
            return
    try:
        Draft202012Validator(schema).validate(structured)
    except ValidationError as exc:
        result.error = f"Grok Build returned a response that does not match output_format: {exc.message}"
        result.error_code = "invalid_output_format"
    else:
        result.structured_output = structured


def event_session_id(event: dict) -> str | None:
    """The session an ``end`` event names."""
    session = event.get("sessionId") if event.get("type") == "end" else None
    return session if isinstance(session, str) and session else None


class EventParser:
    """Parses the ``streaming-json`` events one line at a time. The answer is the text of the run's last model
    response: a response's text chunks come before its ``usage`` event, and a tool call ends the response that asked
    for it. While a spawn_subagent call runs, the events the CLI prints are its sub-agent's, run in the foreground:
    their tool calls count, but not as the root's responses or answer. Every event is kept, stamped with when it arrived (the CLI's carry no time), as the trajectory, and handed
    to ``event_callback`` as it is parsed."""

    def __init__(self, event_callback: Callable[[dict], None] | None = None, session_id: str | None = None) -> None:
        self._event_callback = event_callback
        self.trajectory: list[dict] = []
        self.session_id = session_id
        self._text: list[str] = []
        self._response_closed = False
        self.tool_calls: set[str] = set()
        self._running: set[str] = set()
        # When each background monitor the model started times out: the CLI prints nothing while it waits for one.
        self._monitors: list[float] = []
        # The spawn_subagent calls running in the foreground, whose sub-agent's events the CLI prints in the stream.
        self._subagents: set[str] = set()
        self.responses = 0
        self.ended = False
        self.stop_reason: str | None = None
        self.max_turns_reached = False
        self.error_event: str | None = None
        self.structured_output: object | None = None
        self.structured_output_error: str | None = None

    def tools_running(self) -> bool:
        return bool(self._running)

    def quiet_s(self) -> float:
        """How long the CLI may print nothing, while no tool call runs, before the turn counts as stalled:
        ``_INACTIVITY_TIMEOUT_S``, after the last background monitor that may still fire times out."""
        left = max((end - time.monotonic() for end in self._monitors), default=0.0)
        return max(0.0, left) + _INACTIVITY_TIMEOUT_S

    def finished(self) -> bool:
        """Whether the CLI has ended its turn or reported the error it ends on."""
        return self.ended or self.error_event is not None

    def on_line(self, line: str) -> None:
        line = line.strip()
        if not line:
            return
        try:
            event = json.loads(line)
        except json.JSONDecodeError:
            logger.debug(f"grok printed a non-JSON line: {line[:200]}")
            return
        if not isinstance(event, dict):
            return
        event.setdefault("timestamp", datetime.now(timezone.utc).isoformat(timespec="milliseconds"))
        self.trajectory.append(event)
        kind = event.get("type")
        sub_agent = bool(self._subagents)
        if kind == "text" and isinstance(event.get("data"), str) and not sub_agent:
            if self._response_closed:
                self._text, self._response_closed = [], False
            self._text.append(event["data"])
        elif kind == "thought" and self._response_closed and not sub_agent:
            self._text, self._response_closed = [], False
        elif kind == "usage" and not sub_agent:
            self.responses += 1
            if self._response_closed:
                # A response that printed nothing since the last one ended.
                self._text = []
            self._response_closed = True
        elif kind in ("tool_call", "tool_call_update"):
            call = str(event.get("toolCallId") or f"tool-{len(self.tool_calls)}")
            self.tool_calls.add(call)
            if not sub_agent:
                self._response_closed = True
            if event.get("status") in ("completed", "failed"):
                self._running.discard(call)
                self._subagents.discard(call)
                # A monitor completes as soon as it starts; the command it watches runs on, up to its timeout.
                output = event.get("rawOutput")
                if isinstance(output, dict) and output.get("type") == "Monitor" and isinstance(output.get("timeoutMs"), int):
                    self._monitors.append(time.monotonic() + output["timeoutMs"] / 1000)
            elif kind == "tool_call" or event.get("status") in ("pending", "in_progress"):
                self._running.add(call)
                if kind == "tool_call" and event.get("toolName") == "spawn_subagent" and not sub_agent:
                    self._subagents.add(call)
        elif kind == "max_turns_reached":
            self.max_turns_reached = True
        elif kind == "error":
            message = event.get("message")
            self.error_event = message if isinstance(message, str) and message else "the CLI reported an error"
        elif kind == "end":
            self.ended = True
            self.session_id = event_session_id(event) or self.session_id
            self.stop_reason = event.get("stopReason") if isinstance(event.get("stopReason"), str) else None
            self.structured_output = event.get("structuredOutput")
            error = event.get("structuredOutputError")
            self.structured_output_error = str(error) if error else None
        if self._event_callback is not None:
            self._event_callback(event)

    def result(self, stderr: bytes, returncode: int | None, stopped: str | None = None,
               timeout_s: float = 0) -> GrokResult:
        error: str | None = None
        error_code: str | None = None
        stop_reason = self.stop_reason
        if self.max_turns_reached:
            stop_reason = "max_turns"
            error = "Reached maximum number of turns"
        elif stopped == "timeout":
            error = f"grok timed out after {timeout_s:.0f}s"
        elif stopped == "stall":
            error = (f"grok printed nothing for {_INACTIVITY_TIMEOUT_S}s with no tool call running (stalled, likely a "
                     "hung model call)")
        elif self.error_event is not None:
            error = self.error_event
        elif not self.ended:
            # Once the CLI has printed its end, its answer is whole, whatever it exits with.
            tail = " | ".join(line.strip() for line in stderr.decode(errors="replace").splitlines() if line.strip())
            error = tail[-600:] or f"grok exited with code {returncode} without ending its turn"
        elif self.stop_reason == "max_tokens":
            error, error_code = "the model hit its output token cap before finishing", "output_token_limit"
        elif self.stop_reason == "refusal":
            error, error_code = "the model refused the request", "refusal"
        elif self.structured_output_error is not None:
            error, error_code = (f"Grok Build returned a response that does not match output_format: "
                                 f"{self.structured_output_error}"), "invalid_output_format"
        if error:
            logger.error(f"grok failed: {_redact(error)[:500]}")
        return GrokResult(
            response="".join(self._text).strip(),
            tool_call_count=len(self.tool_calls),
            session_id=self.session_id,
            trajectory=self.trajectory,
            error=error,
            error_code=error_code,
            responses=self.responses,
            error_event=self.error_event,
            stop_reason=stop_reason,
        )


_TAGS_HEADER = "x-litellm-tags"


def _join_tags(configured: str, run: str) -> str:
    """x-litellm-tags as configured, then each of the run's tags whose key (the part before ``:``) they don't name."""
    tags = [tag.strip() for tag in configured.split(",") if tag.strip()]
    keys = {tag.partition(":")[0] for tag in tags}
    return ",".join([*tags, *(tag for tag in run.split(",") if tag and tag.partition(":")[0] not in keys)])


# The CLI's own web tools: what a deploy_agent web_tools False turns off.
_WEB_TOOLS = ("web_search", "x_search")
