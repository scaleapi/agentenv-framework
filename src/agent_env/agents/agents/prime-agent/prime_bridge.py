"""Subprocess wrapper around Prime Intellect's Prime Agent CLI (``prime-agent``): one headless, daemonless
``prime-agent --mode json`` run per turn, whose events are parsed into a result. Each A2A context has an agent dir of
its own (``PRIME_AGENT_CODING_AGENT_DIR``) holding the models.json and settings.json each turn writes, its sessions and,
under ``session-artifacts``, every subagent's session and the harness state. Every model call the CLI makes, a
subagent's included, goes through a relay of the turn's own, which carries the endpoint's key and headers, so neither
reaches the CLI, whose Python kernel inherits its whole environment and runs whatever the model writes; the relay counts
each call and hands the atif/1 copy its record."""

from __future__ import annotations

import asyncio
import contextlib
import hashlib
import json
import logging
import os
import re
import signal
import threading
import time
import uuid
from collections.abc import Awaitable, Callable, Mapping
from dataclasses import dataclass, field, replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Literal

from jsonschema import Draft202012Validator, SchemaError, ValidationError

from agent_egress import clock_armed, egress_env
from agentenv_protocol.a2a_agent import BuiltinTools, Usage
from agentenv_protocol.a2a_agent.clock import follows
from agentenv_protocol.computer.clock import session_time
from model_relay import Calls, model_relay, utc_now
from tail_follow import following

logger = logging.getLogger(__name__)

# The model a run uses when neither the task nor the agent-config names one, as the endpoint names it.
DEFAULT_MODEL = os.environ.get("PRIME_AGENT_MODEL", "PrimeIntellect/INTELLECT-4")
ERROR_MESSAGE_LIMIT = 4000
ROLE_HEADER = "AgentEnv-Role"
# What agent-env gives an agent for [model.headers]: a JSON object of header names to values.
MODEL_HEADERS_ENV = "LITELLM_EXTRA_HEADERS"
WORKSPACE_DIR = os.environ.get("PRIME_AGENT_WORKSPACE_DIR", "/app")
# Each A2A context's agent dir lives under here, so a session resumes only that conversation; under $HOME so agents
# installed on one host don't share state.
CONTEXTS_ROOT = os.environ.get("PRIME_AGENT_CONTEXTS_ROOT") or os.path.join(os.environ.get("HOME", "/data"), "contexts")
# The CLI version the skill names, catalog values and event vocabulary are checked against; a test holds it to the pin.
TOOLS_CLI_VERSION = "0.10.10"
# The models.json provider the run's model is declared under. Not one Prime knows (``prime-inference`` would turn on its
# own compat detection), so every value the CLI runs the model with is the entry's.
PROVIDER = "agentenv"
# The environment variable models.json names as the provider's key: a placeholder, since the relay replaces the CLI's
# headers with the endpoint's own.
RELAY_KEY_ENV = "AGENTENV_RELAY_KEY"
RELAY_KEY = "relay"

# The skills the pinned CLI bundles, by directory name, which are what it has for tools beside its one native tool,
# ``python_repl``: each is a Python package pre-imported into the kernel (edit, apply-patch, websearch, ...) or a
# document the model reads (mcp, factory, ...). ``python_repl`` and the kernel's ``bash()`` have no switch: they are
# how the model runs anything at all.
PrimeTool = Literal["agent-message", "agent-observe", "apply-patch", "artifact", "attach-image", "attach-video",
                    "compact", "edit", "factory", "goal", "mcp", "prime-intellect", "refine", "rlm-heartbeat",
                    "rlm-review-evidence", "skill-creator", "websearch"]
PRIME_TOOLS: tuple[str, ...] = PrimeTool.__args__
# The protocol's selection of an agent's own tools, over the bundled skills' names.
PrimeTools = BuiltinTools[PrimeTool]
_WEB_SKILL = "websearch"

# INTELLECT-4 exactly as the pinned CLI's compiled catalog runs it (crates/pa-ai/src/models_generated.rs), output cap
# included: maxTokens is declared, so the CLI sends the whole 131,072 rather than capping a catalog value at 32,000.
INTELLECT_4: dict[str, Any] = {
    "reasoning": True,
    "thinkingLevelMap": {"off": "none", "minimal": None, "low": "low", "medium": None, "high": "high", "xhigh": None,
                         "max": "max"},
    "input": ["text"],
    "cost": {"input": 0.1, "output": 0.4, "cacheRead": 0.01, "cacheWrite": 0.1},
    "contextWindow": 1_048_576,
    "maxTokens": 131_072,
    "compat": {"supportsStore": False, "supportsDeveloperRole": False, "supportsReasoningEffort": True,
               "maxTokensField": "max_tokens", "supportsStrictMode": False},
}
# Another model's window and output cap when the run names none: the CLI's own default window for a models.json
# model, and the most its catalog lets one request ask for.
DEFAULT_CONTEXT_WINDOW = 128_000
DEFAULT_MAX_TOKENS = 32_000
# The CLI's reasoning ladder, weakest to strongest (crates/pa-types/src/ai/thinking_levels.rs), and what a run's effort
# asks of it; ``none`` is the protocol's word for ``off``.
LEVELS = ("off", "minimal", "low", "medium", "high", "xhigh", "max")
Effort = Literal["none", "off", "minimal", "low", "medium", "high", "xhigh", "max"]
# The level the CLI runs at when a run sets no effort (``defaultThinkingLevel`` is never written).
DEFAULT_LEVEL = "medium"
# What INTELLECT-4's reasoning_effort takes on the endpoints that serve it: its vLLM renderer refuses any other value,
# ``none`` among them, which the catalog sends for ``off``.
_INTELLECT_4_EFFORTS = ("low", "high", "max")

# How long the kernel's MCP client may take to reach a server (the CLI's default is 20s): an env's servers may be slow
# to answer the first call while their sandbox warms. A call may take as long as the turn: the CLI's own 60s would cut
# off a long-running env tool, and a cell over the CLI's budget moves to the background on its own.
MCP_STARTUP_TIMEOUT_MS = 120_000
# An MCP server's name as the CLI lists it to the model (crates/pa-core/src/mcp/mod.rs is_generic_server_name); a
# server named otherwise is never listed.
_SERVER_NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9_-]{0,63}")
# The names the CLI keeps for its own catalog's legacy servers: a user server under one of them is never listed.
_RESERVED_SERVERS = ("linear", "notion")
# The bearer a server without one gets: the CLI lists and calls an http server only when its bearerTokenEnvVar holds a
# token (or it has an OAuth grant, which a headless run never gets).
_PLACEHOLDER_BEARER = "agentenv"


def bare_model(model: str) -> str:
    return model.rsplit("/", 1)[-1]


def is_intellect_4(model: str) -> bool:
    """Whether the endpoint's ``model`` is INTELLECT-4, by its bare id, as each endpoint names it (``hosted_vllm/intellect-4``,
    ``PrimeIntellect/INTELLECT-4``, ``prime-intellect/intellect-4``)."""
    return bare_model(model).lower() == "intellect-4"


def thinking_for(model: str, effort: str | None) -> str | None:
    """The ``--thinking`` level to ask the CLI for: the run's effort, ``none`` as ``off``; for INTELLECT-4, ``off`` as
    ``low``, the lowest it serves, since the catalog would send ``none``. None leaves the CLI's default."""
    if effort is None:
        return None
    level = "off" if effort == "none" else effort
    return "low" if level == "off" and is_intellect_4(model) else level


def model_entry(model: str, *, effort: str | None = None, context_window: int | None = None,
                max_output_tokens: int | None = None) -> dict[str, Any]:
    """The run's model as models.json declares it. INTELLECT-4 takes its catalog entry, the window and output cap it
    was trained to run with, unless the run sets its own: a ``context_window`` (an endpoint serving less than 1M
    tokens) also keeps the output cap within half of it, and a ``max_output_tokens`` sets the cap. Another model
    reasons when the run sets an effort other than off, reads images, runs in the run's ``context_window`` (128,000
    tokens else) and may write ``max_output_tokens`` a request (32,000 else), and takes the CLI's defaults for an
    OpenAI-compatible endpoint."""
    entry: dict[str, Any] = {"id": model, "name": bare_model(model)}
    if is_intellect_4(model):
        entry = {**entry, **json.loads(json.dumps(INTELLECT_4))}
        if context_window:
            entry["contextWindow"] = context_window
            entry["maxTokens"] = min(entry["maxTokens"], context_window // 2)
        if max_output_tokens:
            entry["maxTokens"] = max_output_tokens
        return entry
    return {**entry, "reasoning": effort not in (None, "none", "off"), "input": ["text", "image"],
            "contextWindow": context_window or DEFAULT_CONTEXT_WINDOW, "maxTokens": max_output_tokens or DEFAULT_MAX_TOKENS}


def running_level(entry: Mapping[str, Any], asked: str | None) -> str:
    """The level the CLI runs a model at when asked for ``asked`` (its default when None): the nearest level the model
    supports, higher first, as ``clamp_thinking_level`` does. A model without reasoning runs off; one with it supports
    each level its map doesn't map to null, ``xhigh`` and ``max`` only where mapped."""
    mapping = entry.get("thinkingLevelMap") or {}
    if entry.get("reasoning") or any(value is not None for value in mapping.values()):
        supported = [level for level in LEVELS
                     if (mapping[level] is not None if level in mapping else level not in ("xhigh", "max"))]
    else:
        supported = ["off"]
    level = asked or DEFAULT_LEVEL
    index = LEVELS.index(level)
    return next((candidate for candidate in (*LEVELS[index:], *reversed(LEVELS[:index])) if candidate in supported),
                supported[0])


def wire_effort(entry: Mapping[str, Any], level: str) -> str | None:
    """The ``reasoning_effort`` the CLI sends at ``level``: the map's value, else the level's own name; ``none`` for
    off on a model whose map names none, nothing for off otherwise."""
    mapping = entry.get("thinkingLevelMap") or {}
    if level == "off":
        return mapping.get("off") if entry.get("reasoning") else None
    return mapping.get(level) or level


def build_models(relay: str, entry: Mapping[str, Any]) -> dict[str, Any]:
    """The turn's models.json: one provider, the turn's relay, holding the run's model alone. Its key names an
    environment variable, as the CLI reads a key in print mode only from there; the relay sends the endpoint's own."""
    return {"providers": {PROVIDER: {"baseUrl": f"{relay}/v1", "api": "openai-completions", "apiKey": RELAY_KEY_ENV,
                                     "models": [dict(entry)]}}}


def disabled_skills(builtin_tools: PrimeTools | None) -> list[str]:
    """The bundled skills a selection leaves out, as the settings' ``skills`` force-excludes them
    (``-<dir>/SKILL.md``): out of the model's prompt and the kernel's pre-imports."""
    if builtin_tools is None:
        return []
    if isinstance(builtin_tools.disable, list):
        off = [tool for tool in PRIME_TOOLS if tool in builtin_tools.disable]
    elif builtin_tools.disable == "*":
        off = list(PRIME_TOOLS)
    else:
        off = [tool for tool in PRIME_TOOLS if tool not in (builtin_tools.only or [])]
    return [f"-{tool}/SKILL.md" for tool in off]


def context_root(context_id: str) -> Path:
    """The context's own folder. A stable short hash keeps the path filesystem-safe whatever the context id holds."""
    return Path(CONTEXTS_ROOT) / hashlib.sha1(context_id.encode()).hexdigest()[:16]


def agent_dir(context_id: str) -> Path:
    """The context's agent dir (``PRIME_AGENT_CODING_AGENT_DIR``): models.json, settings.json, ``sessions/``, which
    the CLI is pointed at with ``--session-dir``, and ``session-artifacts/``, where it files a session's subagents and
    harness state beside its sessions folder."""
    return context_root(context_id) / "agent"


def session_file(context_id: str, session_id: str) -> Path:
    """A session's log: ``<session_dir>/<id>.jsonl`` (crates/pa-core/src/session/manager/ids.rs)."""
    return agent_dir(context_id) / "sessions" / f"{session_id}.jsonl"


def endpoint_root(environ: Mapping[str, str]) -> str:
    """The endpoint's API root, before /v1: LITELLM_BASE_URL may end in /v1 or not."""
    return (environ.get("LITELLM_BASE_URL") or "").rstrip("/").removesuffix("/v1")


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


_TAGS_HEADER = "x-litellm-tags"


def provider_headers(environ: Mapping[str, str], attribution: Mapping[str, str]) -> dict[str, str]:
    """The endpoint's [model.headers], then the run's attribution, each replacing a header of the same name in any
    case, except that the run's x-litellm-tags join the ones [model.headers] name. Authorization is the relay's own."""
    configured = {name.lower(): value for name, value in model_headers(environ.get(MODEL_HEADERS_ENV)).items()}
    if configured.get(_TAGS_HEADER) and _TAGS_HEADER in attribution:
        attribution = {**attribution, _TAGS_HEADER: _join_tags(configured[_TAGS_HEADER], attribution[_TAGS_HEADER])}
    return {name.lower(): value for layer in (configured, attribution) for name, value in layer.items()
            if name.lower() != "authorization"}


def _join_tags(configured: str, run: str) -> str:
    """x-litellm-tags as configured, then each of the run's tags whose key (the part before ``:``) they don't name."""
    tags = [tag.strip() for tag in configured.split(",") if tag.strip()]
    keys = {tag.partition(":")[0] for tag in tags}
    return ",".join([*tags, *(tag for tag in run.split(",") if tag and tag.partition(":")[0] not in keys)])


def _attribution_headers(project_id: str | None, task_id: str | None) -> dict[str, str]:
    """LiteLLM cost-attribution headers, x-litellm-customer-id + x-litellm-tags; {} when nothing to attribute."""
    headers: dict[str, str] = {}
    if project_id:
        headers["x-litellm-customer-id"] = project_id
        tags = [f"projectId:{project_id}"]
        if task_id:
            tags.append(f"taskId:{task_id}")
        headers[_TAGS_HEADER] = ",".join(tags)
    elif task_id:
        headers[_TAGS_HEADER] = f"taskId:{task_id}"
    return headers


def relay_headers(environ: Mapping[str, str], attribution: Mapping[str, str]) -> dict[str, str]:
    """What the relay sends the endpoint on every call in place of the CLI's headers: the endpoint's key, its
    [model.headers] and the run's attribution."""
    key = environ.get("LITELLM_API_KEY")
    return {**({"authorization": f"Bearer {key}"} if key else {}), **provider_headers(environ, attribution)}


def server_names(servers: Mapping[str, Any]) -> dict[str, str]:
    """Each MCP server's name as the CLI lists it: its own where the CLI takes it, else with each character the CLI
    doesn't take as ``_``, a leading ``s`` where it starts with neither letter nor digit, cut to 64 characters, and
    ``-env`` after a name the CLI keeps for its own catalog; numbered where two would collide."""
    names: dict[str, str] = {}
    taken: set[str] = set()
    for server in servers:
        name = re.sub(r"[^A-Za-z0-9_-]", "_", server)
        if not name or not name[0].isalnum():
            name = f"s{name}"
        name = name[:64]
        if name.lower() in _RESERVED_SERVERS:
            name = f"{name}-env"
        unique, n = name, 1
        while unique.lower() in taken:
            n += 1
            unique = f"{name[:60]}-{n}"
        taken.add(unique.lower())
        names[server] = unique
    return names


def _mcp_headers(headers: Mapping[str, str] | None, role: str | None) -> tuple[dict[str, str], str]:
    """A server's registered headers, the run's role, when it has one, replacing a role header they name, and its
    bearer: the token its Authorization carries, which the CLI sets from bearerTokenEnvVar and only from there, else the
    placeholder."""
    merged = {name: value for name, value in (headers or {}).items() if name.lower() != "authorization"}
    authorization = next((value for name, value in (headers or {}).items() if name.lower() == "authorization"), "")
    scheme, _, token = authorization.partition(" ")
    bearer = token.strip() if scheme.lower() == "bearer" and token.strip() else _PLACEHOLDER_BEARER
    if role:
        merged = {name: value for name, value in merged.items() if name.lower() != ROLE_HEADER.lower()}
        merged[ROLE_HEADER] = role
    return merged, bearer


def build_settings(mcp_servers: Mapping[str, Mapping[str, Any]] | None, role: str | None, *,
                   builtin_tools: PrimeTools | None = None, web_tools: bool = True,
                   timeout_s: int = 1800) -> tuple[dict[str, Any], dict[str, str]]:
    """The turn's settings.json and the environment its bearer tokens are read from (``bearerTokenEnvVar``). Every
    MCP server is an http server the model reaches through the kernel's ``mcp`` object, never a native tool. No
    telemetry, local mirror or agent traces; web search only with ``web_tools``, and then only where a search
    provider's key is set, which agent-env never sets, as the CLI keeps it off without one."""
    secrets: dict[str, str] = {}
    settings: dict[str, Any] = {"telemetry": {"enabled": False, "noticeShown": True, "localMirror": False},
                                "agentTraces": {"enabled": False}}
    if not web_tools:
        settings["bundledSkills"] = {_WEB_SKILL: False}
    if skills := disabled_skills(builtin_tools):
        settings["skills"] = skills
    servers: dict[str, Any] = {}
    names = server_names(mcp_servers or {})
    for index, (server, info) in enumerate((mcp_servers or {}).items()):
        headers, bearer = _mcp_headers(info.get("headers"), role)
        variable = f"AGENTENV_MCP_{index}_TOKEN"
        secrets[variable] = bearer
        servers[names[server]] = {"type": "http", "url": info["url"], "headers": headers, "bearerTokenEnvVar": variable,
                                  "startupTimeoutMs": MCP_STARTUP_TIMEOUT_MS, "callTimeoutMs": timeout_s * 1000}
    if servers:
        settings["mcpServers"] = servers
    return settings, secrets


def write_json(path: Path, value: Mapping[str, Any]) -> None:
    """``path`` replaced whole, its owner's alone, so a CLI starting while it's written reads the old or the new."""
    path.parent.mkdir(parents=True, exist_ok=True)
    staged = path.with_name(f".{path.name}.{uuid.uuid4().hex}")
    staged.write_text(json.dumps(value, indent=1))
    staged.chmod(0o600)
    staged.replace(path)


# Every run's environment beside the context's dirs: no telemetry, version check or catalog fetch (PI_OFFLINE gates
# the CLI's model and MCP-plugin catalogs, its release check and its package network operations); a daemon socket that
# never exists, so the run is the CLI's own process and never a daemon's; and a prompt read from a file to its end.
_CLI_ENV = {
    "PI_OFFLINE": "1",
    "DO_NOT_TRACK": "1",
    "PRIME_AGENT_TELEMETRY": "0",
    "PI_SKIP_VERSION_CHECK": "1",
    "PI_STDIN_TIMEOUT_MS": "30000",
    RELAY_KEY_ENV: RELAY_KEY,
}
# What the CLI, and the kernel that inherits its environment, must never hold: the endpoint's credentials, which the
# relay carries, Prime's own platform and trace keys, and a search provider's key, which would turn web search on.
_DROPPED_ENV = ("LITELLM_API_KEY", MODEL_HEADERS_ENV, "PRIME_API_KEY", "PRIME_AGENT_TRACES_API_KEY", "SERPER_API_KEY",
                "YOU_API_KEY", "PRIME_AGENT_SESSION_DIR", "PRIME_AGENT_KERNEL_PYTHON")


def cli_env(context_id: str, environ: Mapping[str, str] = os.environ, *, secrets: Mapping[str, str] | None = None,
            urls: list[str] | None = None, armed: bool = False) -> dict[str, str]:
    """The CLI's environment for ``context_id``: this process's, less ``_DROPPED_ENV``, with the context's agent dir,
    ``_CLI_ENV``, the MCP servers' bearers (``secrets``), and on an armed clock the egress proxy (``egress_env``) for
    what the kernel's commands and MCP client reach, the env's MCP servers (``urls``) among them; its model calls go to
    the turn's relay on loopback, which stays direct. The CLI and its kernel read the env's time, libfaketime reaching
    both through the preload."""
    folder = agent_dir(context_id)
    env = {name: value for name, value in environ.items() if name not in _DROPPED_ENV}
    env.update(_CLI_ENV, PRIME_AGENT_CODING_AGENT_DIR=str(folder),
               PRIME_AGENT_DAEMON_SOCKET=str(context_root(context_id) / "no-daemon.sock"), **(secrets or {}))
    env = {**env, **egress_env(environ, urls or [], armed=armed)}
    loopback = ["127.0.0.1", "localhost"]
    no_proxy = ",".join(dict.fromkeys([*loopback, *filter(None, (env.get("NO_PROXY") or "").split(","))]))
    return {**env, "NO_PROXY": no_proxy, "no_proxy": no_proxy}


def describe_call(headers: Mapping[str, str], body: bytes) -> dict[str, Any]:
    """What a model call's body says for the atif/1 copy: the reasoning_effort the CLI sent, the session's thinking
    level as the endpoint got it."""
    try:
        request = json.loads(body)
    except ValueError:
        request = None
    effort = request.get("reasoning_effort") if isinstance(request, dict) else None
    return {"prime": {"reasoning_effort": effort if isinstance(effort, str) else None}}


def relay_rewrite(model: str) -> Callable[[bytes], Awaitable[bytes]] | None:
    """For INTELLECT-4, each call with a reasoning_effort its endpoints refuse (``none``, which the catalog sends for a
    subagent the model starts with thinking off) asking for the lowest they serve; nothing to rewrite for another
    model."""
    if not is_intellect_4(model):
        return None

    async def rewrite(body: bytes) -> bytes:
        try:
            request = json.loads(body)
        except ValueError:
            return body
        if not isinstance(request, dict) or request.get("reasoning_effort") in (None, *_INTELLECT_4_EFFORTS):
            return body
        request["reasoning_effort"] = _INTELLECT_4_EFFORTS[0]
        return json.dumps(request, separators=(",", ":")).encode()
    return rewrite


_PER_MILLION = 1_000_000


def list_cost(model: str, counts: Mapping[str, Any]) -> float | None:
    """What ``counts`` (``input_tokens``, ``output_tokens``, ``cache_read_tokens``, ``input_includes_cache``) of calls
    to ``model`` cost at INTELLECT-4's list prices, its catalog entry's, which charge a cache write as input; None for
    another model or a missing count. The endpoints name INTELLECT-4 as LiteLLM's price map doesn't, so the turn prices
    it itself; another model's cost is agent-env's to work out from the turn's counts."""
    inputs, output = counts.get("input_tokens"), counts.get("output_tokens")
    if not is_intellect_4(model) or not isinstance(inputs, int) or not isinstance(output, int):
        return None
    rate = INTELLECT_4["cost"]
    cached = counts.get("cache_read_tokens") or 0
    fresh = inputs - cached if counts.get("input_includes_cache") is not False else inputs
    return (fresh * rate["input"] + cached * rate["cacheRead"] + output * rate["output"]) / _PER_MILLION


def priced(usage: Usage) -> Usage:
    """``usage`` with each model's cost at its list prices (``list_cost``), and the turn's, their sum, when every
    model's is known and every call reported usage."""
    rows = []
    for row in usage.models:
        cost = list_cost(row.model, {"input_tokens": row.input_tokens, "output_tokens": row.output_tokens,
                                     "cache_read_tokens": row.cache_read_tokens,
                                     "input_includes_cache": row.input_includes_cache})
        rows.append(row if cost is None else replace(row, cost_usd=cost))
    costs = [row.cost_usd for row in rows]
    whole = rows and None not in costs and not usage.provider_details.get("unreported_calls")
    return replace(usage, models=tuple(rows), cost_usd=sum(costs) if whole else usage.cost_usd)


def priced_calls(sink: Callable[[str, dict], None]) -> Callable[[dict], None]:
    """The relay's call sink for the atif/1 copy: each answered call's record with its cost at its list prices
    (``cost_usd``), for the step the adapter writes for a call no session log holds."""
    def sink_call(record: dict) -> None:
        usage, model = record.get("usage"), record.get("model")
        if record.get("outcome") == "answered" and isinstance(usage, dict) and isinstance(model, str):
            if (cost := list_cost(model, usage)) is not None:
                record = {**record, "cost_usd": cost}
        sink("calls", record)
    return sink_call


@dataclass
class PrimeResult:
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
    # The root loop's model responses, which the turn limit counts.
    responses: int = 0
    # The error of the run's last response, when the endpoint or the CLI ended it with one, which tells a failure the
    # endpoint caused from another (``resumable_failure``).
    failure: str | None = None


def validate_output_format(output_format: dict) -> dict:
    if output_format.get("type") != "json_schema" or not isinstance(output_format.get("schema"), dict):
        raise ValueError("output_format must contain type=json_schema and a schema object")
    try:
        Draft202012Validator.check_schema(output_format["schema"])
    except SchemaError as exc:
        raise ValueError("output_format contains an invalid JSON schema") from exc
    return output_format["schema"]


def schema_instruction(schema: dict) -> str:
    """The system prompt's ask for an answer shaped by ``schema``: the CLI has no output schema of its own."""
    return ("When you finish, return only a JSON value matching this schema, with no Markdown or surrounding text: "
            + json.dumps(schema, separators=(",", ":")))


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


# The images ``@path`` attaches as images (crates/pa-cli/src/file_processor.rs): any other file it would paste whole
# into the prompt as text.
IMAGE_SUFFIXES = {".png": "image/png", ".jpg": "image/jpeg", ".jpeg": "image/jpeg", ".gif": "image/gif",
                  ".webp": "image/webp"}


def split_attachments(prompt: str, attachment_paths: list[str] | None = None, *,
                      images: bool = True) -> tuple[str, list[str]]:
    """The turn's prompt and the images it attaches as ``@path`` arguments: each image goes to the model as an image
    when it reads images, and every other attachment, or every one for a model that reads text alone, is named by its
    path, which the model opens from its kernel."""
    attached, named = [], []
    for path in attachment_paths or []:
        (attached if images and Path(path).suffix.lower() in IMAGE_SUFFIXES else named).append(path)
    if named:
        prompt += "\n\nAttached files:\n" + "\n".join(f"- {path}" for path in named)
    return prompt, attached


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
    """Kill the CLI and everything under it: its process group, the kernel and its subagents' among it, and, found by
    parent, the commands its kernel starts in a session of their own, which no group kill reaches."""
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


@dataclass
class _Log:
    """A session log the feed follows: its session, its parent's, how deep it runs and where its unread lines begin."""

    path: Path
    session: str | None
    parent: str | None
    depth: int
    offset: int


class SessionFeed:
    """The records a context's session logs gain during a turn, each as ``{"type": "prime.session", "session",
    "parent", "entry"}``: the root session's, from where its log ended when the turn began (the CLI writes it once the
    first response is in), and each subagent's, which the CLI files under ``session-artifacts/<parent's
    id>/<child's id>/<child session's id>.jsonl`` with its parent's log in its header (crates/pa-cli/src/print_rlm.rs).
    A whole line at a time; logs a poll reads are fed deepest first, so a subagent's header, written as it starts,
    comes before the result of the call that started it."""

    def __init__(self, context_id: str, session_id: str | None = None) -> None:
        self._folder = agent_dir(context_id)
        self._lock = threading.Lock()
        self._root: _Log | None = None
        self._logs: dict[Path, _Log] = {}
        # Every log the context held when the turn began, from its end: an earlier turn's subagents feed nothing new.
        self._seen = {path: path.stat().st_size for path in self._candidates()}
        if session_id is not None:
            self.root(session_id)

    def root(self, session_id: str) -> None:
        """Follow ``session_id``'s log, once the CLI names it."""
        with self._lock:
            if self._root is None:
                path = self._folder / "sessions" / f"{session_id}.jsonl"
                self._root = _Log(path, session_id, None, 0, self._seen.get(path, 0))
                self._logs[path] = self._root

    def read(self, final: bool = False) -> list[tuple[str, dict]]:
        with self._lock:
            if self._root is None:
                return []
            batches: list[tuple[int, list[dict]]] = []
            for log in sorted(self._logs.values(), key=lambda log: log.depth):
                batches.append((log.depth, self._lines(log, final)))
            for log in self._discover():
                batches.append((log.depth, self._lines(log, final)))
            batches.sort(key=lambda batch: -batch[0])
            return [("session", record) for _, records in batches for record in records]

    def _candidates(self) -> list[Path]:
        return [*self._folder.glob("sessions/*.jsonl"), *self._folder.glob("session-artifacts/*/*/*.jsonl")]

    def _discover(self) -> list[_Log]:
        """The subagent logs not followed yet whose parent's log is: the folder a subagent's log is in names its
        parent's session (crates/pa-core/src/session_engine/rlm_host.rs ``rlm_child_session_dir``)."""
        found: list[_Log] = []
        sessions = {log.session: log for log in self._logs.values() if log.session}
        pending = sorted(path for path in self._folder.glob("session-artifacts/*/*/*.jsonl") if path not in self._logs)
        progress = True
        while pending and progress:
            progress = False
            for path in list(pending):
                parent = sessions.get(path.parent.parent.name)
                if parent is None:
                    continue
                pending.remove(path)
                if (header := _header(path)) is None:
                    continue
                log = _Log(path, header["id"], parent.session, parent.depth + 1, self._seen.get(path, 0))
                self._logs[path] = sessions[header["id"]] = log
                found.append(log)
                progress = True
        return found

    def _lines(self, log: _Log, final: bool) -> list[dict]:
        try:
            with log.path.open("rb") as handle:
                handle.seek(log.offset)
                data = handle.read()
        except OSError:
            return []
        end = len(data) if final else data.rfind(b"\n") + 1
        log.offset += end
        records = []
        for line in data[:end].decode(errors="replace").splitlines():
            with contextlib.suppress(json.JSONDecodeError):
                entry = json.loads(line)
                if not isinstance(entry, dict):
                    continue
                if entry.get("type") == "session" and isinstance(entry.get("id"), str):
                    log.session = entry["id"]
                records.append({"type": "prime.session", "session": log.session, "parent": log.parent, "entry": entry})
        return records


def _header(path: Path) -> dict | None:
    """A log's first line when it is a session header, else None: a log not written whole yet, or a file under
    session-artifacts that isn't a session log."""
    try:
        with path.open("rb") as handle:
            first = handle.readline()
        header = json.loads(first) if first.endswith(b"\n") else None
    except (OSError, ValueError):
        return None
    return (header if isinstance(header, dict) and header.get("type") == "session" and isinstance(header.get("id"), str)
            else None)


def last_activity(context_id: str) -> float:
    """When any of the context's session logs, a subagent's included, was last written, by the real clock: a turn
    whose root waits on its subagents prints nothing while they work."""
    folder = agent_dir(context_id)
    times = [path.stat().st_mtime for path in (*folder.glob("sessions/*.jsonl"),
                                               *folder.glob("session-artifacts/*/*/*.jsonl")) if path.exists()]
    return max(times, default=0.0)


_SESSION_POLL_S = 1.0
_DEFAULT_API_ERROR_RETRIES = 2
_MIN_RETRY_BUDGET_S = 120
# agent-env polls with the timeout it posts, so a resume that spent the budget to zero would leave it no answer.
_DEADLINE_HEADROOM_S = 30
_RETRY_BACKOFF_S = (5, 15)
# The CLI retries a failed model request itself; what still ends a run with one of these is an endpoint outage a later
# resume of its session may get past.
_RESUMABLE_ERROR_MARKERS = ("internal server error", "bad gateway", "service unavailable", "gateway timeout",
                            "overloaded", "timed out", "timeout", "connection", "stream", "temporarily unavailable")
_NON_RESUMABLE_ERROR_MARKERS = ("api key", "rejected", "auth", "quota", "budget", "context", "too long", "not found",
                                "invalid", "unsupported", "rate limit", "cancel", "abort")
# The CLI words an endpoint's refusal as the OpenAI SDK does, ``<status> <message>``
# (crates/pa-ai/src/providers/openai_completions/errors.rs).
_HTTP_STATUS = re.compile(r"^(\d{3}) |(?i:\b(?:HTTP|status)[\s:=]*(\d{3})\b)")
_FIRST_FAILURE_LIMIT = 300
_RESUME_PROMPT = (
    "Your previous turn was interrupted by a transient API error before it finished. "
    "The conversation above is intact. Continue the original request from where you "
    "stopped, without redoing work that is already complete, and finish it."
)
# Seconds the CLI may print nothing and write no session log, inside a run of its root loop while no tool call is
# running, before the turn is declared stalled.
_INACTIVITY_TIMEOUT_S = int(os.environ.get("AGENT_CLI_INACTIVITY_TIMEOUT_S", "600"))
_MAX_STDERR_BYTES = 1024 * 1024
_STDOUT_READ_BYTES = 64 * 1024
# How long, once the CLI has exited, what is left in its pipe may take to arrive: a process its kernel started may hold
# the pipe open after it.
_EXIT_DRAIN_S = 5
# A misconfigured key can surface in the CLI's error text.
_SECRET_PATTERN = re.compile(r"\bsk-[A-Za-z0-9_-]{8,}|Bearer\s+[A-Za-z0-9._~+/=-]+")


def _configured_api_error_retries() -> int:
    raw = os.environ.get("PRIME_AGENT_API_ERROR_RETRIES", "").strip()
    try:
        return max(0, int(raw)) if raw else _DEFAULT_API_ERROR_RETRIES
    except ValueError:
        logger.warning(f"ignoring non-integer PRIME_AGENT_API_ERROR_RETRIES={raw!r}")
        return _DEFAULT_API_ERROR_RETRIES


def resumable_failure(result: PrimeResult) -> str | None:
    """What cut the turn short when the endpoint failed it after the CLI's own retries, which a resume of its session
    may get past, else None: a failure naming a 5xx, 408 or 425, or reading as an outage."""
    if result.error is None or not result.session_id or not result.failure:
        return None
    message = result.failure
    lowered = message.lower()
    if (match := _HTTP_STATUS.search(message)) is not None:
        status = int(match.group(1) or match.group(2))
        return message if status >= 500 or status in (408, 425) else None
    if any(marker in lowered for marker in _NON_RESUMABLE_ERROR_MARKERS):
        return None
    return message if any(marker in lowered for marker in _RESUMABLE_ERROR_MARKERS) else None


def _redact(text: str) -> str:
    return _SECRET_PATTERN.sub("[redacted]", text)


async def run_prime(prompt: str, context_id: str, *, aux_callback: Callable[[str, dict], None] | None = None,
                    on_session: Callable[[str], None] | None = None, **kwargs) -> PrimeResult:
    """Run one turn, ``_run_prime``'s, with the CLI's endpoint a model relay of the turn's own, which carries the
    endpoint's key and headers and counts every model call the CLI makes: its root loop's, its subagents', its
    compactions' and its retries'. The turn's usage is theirs, a call answered without usage counted as unreported,
    priced at INTELLECT-4's list prices when the model is INTELLECT-4 (``priced``).

    A turn the endpoint cut short after the CLI's own retries (``resumable_failure``) is resumed in its session, up to
    ``PRIME_AGENT_API_ERROR_RETRIES`` times (2 by default) while what is left of ``timeout_s`` and ``max_turns``
    allows; its result holds every attempt's events and tool calls.

    ``on_session`` gets the session the turn runs in as soon as the CLI names it. ``aux_callback``, given when the task
    builds an atif/1 copy, gets the adapter's aux records: the turn's model and the level it reasons at (``turn``), each
    call the relay forwards as it ends (``calls``), each record a session log of the context gains (``session``,
    ``SessionFeed``), and each resume, before its attempt starts (``attempt``)."""
    timeout_s = kwargs.pop("timeout_s", 600)
    max_turns = kwargs.pop("max_turns", None)
    model = kwargs.pop("model", None) or DEFAULT_MODEL
    session_id = kwargs.pop("session_id", None)
    project_id, task_id = kwargs.pop("project_id", None), kwargs.pop("task_id", None)
    attribution = _attribution_headers(project_id, task_id)
    if attribution:
        _record_attribution(project_id, task_id)
    entry = model_entry(model, effort=kwargs.get("effort"), context_window=kwargs.pop("context_window", None),
                        max_output_tokens=kwargs.pop("max_output_tokens", None))
    deadline = time.monotonic() + timeout_s
    retries_left = _configured_api_error_retries()
    # The relay stamps its calls on the clock the CLI's session log keeps, the env's when the image follows one.
    calls = (Calls() if aux_callback is None
             else Calls(sink=priced_calls(aux_callback), clock=_session_now if follows() else utc_now))
    # A session the CLI named but never wrote (its first turn failed before a response) has no log to follow: the
    # turn starts a new one, which the feed roots at once the CLI names it.
    live = session_id if session_id is not None and session_file(context_id, session_id).is_file() else None
    feed = SessionFeed(context_id, live) if aux_callback is not None else None
    if aux_callback is not None:
        level = running_level(entry, thinking_for(model, kwargs.get("effort")))
        aux_callback("turn", {"type": "agentenv.turn", "model": model, "effort": level, "session_id": live})

    def named(session: str) -> None:
        if feed is not None:
            feed.root(session)
        if on_session is not None:
            on_session(session)

    trajectory: list[dict] = []
    tool_calls = responses = 0
    attempts = 1
    first_failure: str | None = None
    async with contextlib.AsyncExitStack() as stack:
        relay = await stack.enter_async_context(model_relay(
            endpoint_root(os.environ), calls, headers=relay_headers(os.environ, attribution), models=[model],
            rewrite=relay_rewrite(model), describe=describe_call))
        if feed is not None and aux_callback is not None:
            await stack.enter_async_context(following(feed.read, aux_callback, _SESSION_POLL_S, "session logs"))
        result = await _run_prime(prompt, context_id, model=model, entry=entry, relay=relay, session_id=session_id,
                                  on_session=named, timeout_s=max(int(deadline - time.monotonic()), 1),
                                  max_turns=max_turns, **kwargs)
        while True:
            trajectory += result.trajectory
            tool_calls += result.tool_call_count
            responses += result.responses
            session_id = result.session_id or session_id
            turns_left = None if max_turns is None else max_turns - responses
            failure = resumable_failure(result)
            budget_left = deadline - time.monotonic()
            if (failure is None or retries_left <= 0 or budget_left < _MIN_RETRY_BUDGET_S
                    or (turns_left is not None and turns_left <= 0)):
                if failure is not None:
                    logger.warning(f"prime-agent turn cut short ({failure[:200]!r}) and not resumed "
                                   f"(retries_left={retries_left}, budget_left={int(budget_left)}s, "
                                   f"turns_left={turns_left})")
                break
            retries_left -= 1
            first_failure = first_failure or failure
            backoff = _RETRY_BACKOFF_S[min(attempts - 1, len(_RETRY_BACKOFF_S) - 1)]
            logger.warning(f"prime-agent turn cut short ({failure[:200]!r}); resuming session {session_id} in "
                           f"{backoff}s with {int(budget_left)}s of the original {timeout_s}s left")
            await asyncio.sleep(backoff)
            attempts += 1
            if aux_callback is not None:
                aux_callback("attempt", {"type": "agentenv.attempt", "attempt": attempts})
            # The attachments are in the session already.
            result = await _run_prime(
                _RESUME_PROMPT, context_id, model=model, entry=entry, relay=relay, on_session=named,
                **{**kwargs, "session_id": session_id, "attachment_paths": None, "max_turns": turns_left,
                   "timeout_s": max(int(deadline - time.monotonic()) - _DEADLINE_HEADROOM_S, 1)})
    error = result.error
    if error and first_failure:
        error = f"{error} on attempt {attempts} (attempt 1: {first_failure[:_FIRST_FAILURE_LIMIT]})"
    result = replace(result, trajectory=trajectory, tool_call_count=tool_calls, attempts=attempts, responses=responses,
                     session_id=result.session_id or session_id,
                     error=_redact(error)[:ERROR_MESSAGE_LIMIT] if error else None)
    usage = calls.usage(tool_calls, model)
    result.usage = priced(usage) if usage.models else usage
    return result


async def _run_prime(
    prompt: str,
    context_id: str,
    *,
    model: str,
    entry: Mapping[str, Any],
    relay: str,
    session_id: str | None = None,
    on_session: Callable[[str], None] | None = None,
    mcp_servers: dict[str, dict] | None = None,
    system_prompt: str | None = None,
    output_format: dict | None = None,
    timeout_s: int = 600,
    role: str | None = None,
    attachment_paths: list[str] | None = None,
    effort: str | None = None,
    builtin_tools: PrimeTools | None = None,
    web_tools: bool = True,
    event_callback: Callable[[dict], None] | None = None,
    workspace: str = WORKSPACE_DIR,
    max_turns: int | None = None,
) -> PrimeResult:
    """Run one ``prime-agent --mode json`` in ``workspace``: a new session, or ``session_id``'s when its log is on disk
    (``--resume`` with the log's path, which the CLI opens as it is). ``event_callback`` gets each event as the CLI
    prints it: exactly the events of the returned trajectory, in order. ``max_turns`` bounds the root loop's model
    responses: the CLI has no flag for it, so the run is stopped at a response that would go on past it."""
    schema = validate_output_format(output_format) if output_format is not None else None
    folder = agent_dir(context_id)
    sessions = folder / "sessions"
    sessions.mkdir(parents=True, exist_ok=True)
    write_json(folder / "models.json", build_models(relay, entry))
    settings, secrets = build_settings(mcp_servers, role, builtin_tools=builtin_tools, web_tools=web_tools,
                                       timeout_s=timeout_s)
    write_json(folder / "settings.json", settings)
    turn_dir = context_root(context_id) / "turns"
    turn_dir.mkdir(parents=True, exist_ok=True)
    text, images = split_attachments(prompt, attachment_paths, images="image" in entry.get("input", ()))
    prompt_file = turn_dir / f"{uuid.uuid4().hex}.md"
    prompt_file.write_text(text)
    cmd = ["prime-agent", "--mode", "json", "--provider", PROVIDER, "--model", model, "--session-dir", str(sessions)]
    if session_id is not None and session_file(context_id, session_id).is_file():
        cmd += ["--resume", str(session_file(context_id, session_id))]
    if level := thinking_for(model, effort):
        cmd += ["--thinking", level]
    # Appended prompts go as files, which the CLI reads whole (crates/pa-core/src/resources/mod.rs
    # resolve_prompt_input): one argument may hold at most 128 KiB, and a text naming an existing path would be read.
    appended = [text for text in (system_prompt, schema_instruction(schema) if schema is not None else None) if text]
    appended_files = []
    for extra in appended:
        appended_files.append(turn_dir / f"{uuid.uuid4().hex}.append.md")
        appended_files[-1].write_text(extra)
        cmd += ["--append-system-prompt", str(appended_files[-1])]
    cmd += [f"@{image}" for image in images]
    env = cli_env(context_id, secrets=secrets, urls=[info["url"] for info in (mcp_servers or {}).values()],
                  armed=clock_armed())
    logger.info(f"Running prime-agent (session={session_id}, model={model}, effort={effort}, ctx={context_id[:12]}, "
                f"mcp={list((mcp_servers or {}).keys())})")
    parser = EventParser(event_callback, on_session=on_session, max_turns=max_turns)
    try:
        with prompt_file.open("rb") as stdin:
            proc = await _started(asyncio.create_subprocess_exec(
                *cmd, stdin=stdin, stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE, env=env,
                cwd=workspace if os.path.isdir(workspace) else None, start_new_session=True))
        _RUNNING.add(proc)
        try:
            stderr, stopped = await _drain(proc, parser, timeout_s, lambda: last_activity(context_id))
        except BaseException:
            _kill_cli(proc)
            await _reap(proc)
            raise
        finally:
            _RUNNING.discard(proc)
    finally:
        prompt_file.unlink(missing_ok=True)
        for path in appended_files:
            path.unlink(missing_ok=True)
    result = parser.result(stderr, proc.returncode, stopped, timeout_s)
    if schema is not None and result.error is None:
        _check_structured_output(result, schema)
    return result


async def _drain(proc, parser: EventParser, timeout_s: float,
                 activity: Callable[[], float] = lambda: 0.0) -> tuple[bytes, str | None]:
    """Read the CLI's events until it exits, handing each to ``parser``; its stderr, and what stopped it early, if
    anything: the turn's ``timeout``, a ``stall``, no event and no session log written for ``_INACTIVITY_TIMEOUT_S``
    while ``parser`` sees nothing the CLI waits on (``EventParser.waiting``; a subagent writes its log while the root
    waits on it, printing nothing), or the turn limit (``turns``). The CLI ends its run by exiting, once its subagents have settled; what is still in the pipe
    then is read for ``_EXIT_DRAIN_S`` at most, since a process its kernel started may hold the pipe open."""
    async def read_stderr() -> bytes:
        kept = bytearray()
        while chunk := await proc.stderr.read(65536):
            kept.extend(chunk[:max(0, _MAX_STDERR_BYTES - len(kept))])
        return bytes(kept)

    stderr_task = asyncio.create_task(read_stderr())
    exited = asyncio.ensure_future(proc.wait())
    loop = asyncio.get_running_loop()
    deadline = loop.time() + timeout_s
    pieces: list[bytes] = []
    stopped: str | None = None
    try:
        while stopped is None:
            remaining = deadline - loop.time()
            if remaining <= 0:
                stopped = "timeout"
                break
            wait = remaining if parser.waiting() else min(remaining, _INACTIVITY_TIMEOUT_S)
            if exited.done():
                wait = min(wait, _EXIT_DRAIN_S)
            try:
                chunk = await asyncio.wait_for(proc.stdout.read(_STDOUT_READ_BYTES), timeout=wait)
            except asyncio.TimeoutError:
                if exited.done():
                    break
                if loop.time() >= deadline:
                    stopped = "timeout"
                elif time.time() - activity() < _INACTIVITY_TIMEOUT_S:
                    continue
                else:
                    stopped = "stall"
                break
            if not chunk:
                break
            *ends, rest = chunk.split(b"\n")
            for end in ends:
                pieces.append(end)
                parser.on_line(b"".join(pieces).decode(errors="replace"))
                pieces = []
                if parser.limited():
                    stopped = "turns"
                    break
            else:
                pieces.append(rest)
        if pieces and stopped is None:
            parser.on_line(b"".join(pieces).decode(errors="replace"))
        if stopped is not None:
            _kill_cli(proc)
            await _reap(proc)
            return b"", stopped
        try:
            await asyncio.wait_for(asyncio.shield(exited), max(deadline - loop.time(), 1))
        except asyncio.TimeoutError:
            _kill_cli(proc)
            await _reap(proc)
            return b"", "timeout"
        with contextlib.suppress(asyncio.TimeoutError):
            return await asyncio.wait_for(asyncio.shield(stderr_task), _PROCESS_CLEANUP_TIMEOUT_S), None
        return b"", None
    finally:
        stderr_task.cancel()
        exited.cancel()


def _check_structured_output(result: PrimeResult, schema: dict) -> None:
    """Holds the run's answer, which the system prompt asked for shaped by the schema, to it."""
    try:
        structured = json.loads(result.response)
    except json.JSONDecodeError as exc:
        result.error = f"Prime Agent returned a response that does not match output_format: {exc}"
        result.error_code = "invalid_output_format"
        return
    try:
        Draft202012Validator(schema).validate(structured)
    except ValidationError as exc:
        result.error = f"Prime Agent returned a response that does not match output_format: {exc.message}"
        result.error_code = "invalid_output_format"
    else:
        result.structured_output = structured


def _text(message: Mapping[str, Any]) -> str:
    return "".join(block.get("text") or "" for block in message.get("content") or ()
                   if isinstance(block, dict) and block.get("type") == "text")


def _calls_tools(message: Mapping[str, Any]) -> bool:
    return any(isinstance(block, dict) and block.get("type") == "toolCall" for block in message.get("content") or ())


# The --mode json events that stream a message or a tool's output as it grows; the _end event after each holds it whole.
_STREAMING_EVENTS = frozenset({"message_update", "tool_execution_update"})


class EventParser:
    """Parses the ``--mode json`` events one line at a time (crates/pa-core/src/session_events.rs): the session header
    first, then the root loop's agent events; a subagent's never reach stdout. The answer is the run's last assistant
    message with text, or without tool calls, as the CLI's headless runs choose it
    (crates/pa-core/src/session_engine/headless.rs), which is an error when it ended in one. Tool calls are the root
    loop's ``tool_execution_*`` events, each start counted (vLLM numbers each response's calls from zero, so an id
    recurs across responses) and running from its start to its end, and model
    responses its assistant ``message_end`` events. Every event but the streaming ones is kept as the trajectory and
    handed to ``event_callback`` as it is parsed: a ``message_update`` repeats the whole partial message at each delta
    and a ``tool_execution_update`` the partial output, both kept whole by the ``_end`` event that follows, so keeping
    them would grow a long turn's trajectory with the square of its output. A compaction counts as running, as a tool
    call does, from its ``compaction_start`` to its ``compaction_end``: it prints nothing while its summary is written.
    So does the time between the root loop's runs, from an ``agent_end`` to the next ``agent_start``: the CLI then
    holds the turn open, printing nothing, for work the model started, a Python cell it auto-backgrounded past its
    call's wait budget or a subagent, until that work's notice wakes a continuation run or nothing is left and it
    exits (crates/pa-cli/src/print_rlm.rs ``has_unsettled_rlm_work``). No model call of the root's is in flight then,
    so only the turn's timeout bounds the wait, and a timeout that comes then leaves the run's answer standing: the
    model has answered, and only work it left running, which the headless CLI would wait on without end, is cut."""

    # A failed run's error is the end of its stderr, up to this many characters; the log line carries a shorter cut.
    STDERR_ERROR_CHARS = 600
    LOGGED_ERROR_CHARS = 500

    def __init__(self, event_callback: Callable[[dict], None] | None = None, *,
                 on_session: Callable[[str], None] | None = None, max_turns: int | None = None) -> None:
        self._event_callback = event_callback
        self._on_session = on_session
        self._max_turns = max_turns
        self.trajectory: list[dict] = []
        self.session_id: str | None = None
        self.assistant: list[dict] = []
        self._running: set[str] = set()
        self._compacting = False
        self._between_runs = False
        self.tool_calls = 0

    def tools_running(self) -> bool:
        return bool(self._running) or self._compacting

    def waiting(self) -> bool:
        """Whether the CLI may rightly print nothing for now: a tool call or a compaction runs, or the root loop is
        between runs."""
        return self.tools_running() or self._between_runs

    def answered(self) -> bool:
        """Whether the root loop is between runs and its last run ended in an answer, not an error."""
        answer = self._answer()
        return self._between_runs and answer is not None and answer.get("stopReason") not in ("error", "aborted")

    def limited(self) -> bool:
        """Whether the root loop has made its last allowed response and that response asked for tools, so the next
        would go past the turn limit."""
        return (self._max_turns is not None and len(self.assistant) >= max(self._max_turns, 1)
                and _calls_tools(self.assistant[-1]) and self.assistant[-1].get("stopReason") == "toolUse")

    def on_line(self, line: str) -> None:
        line = line.strip()
        if not line:
            return
        try:
            record = json.loads(line)
        except json.JSONDecodeError:
            logger.debug(f"prime-agent printed a non-JSON line: {line[:200]}")
            return
        if not isinstance(record, dict):
            return
        kind = record.get("type")
        if kind in _STREAMING_EVENTS:
            return
        self.trajectory.append(record)
        message = record.get("message") if isinstance(record.get("message"), dict) else {}
        if kind == "session" and isinstance(record.get("id"), str) and self.session_id is None:
            self.session_id = record["id"]
            if self._on_session is not None:
                self._on_session(self.session_id)
        elif kind == "message_end" and message.get("role") == "assistant":
            self.assistant.append(message)
        elif kind == "tool_execution_start" and isinstance(record.get("toolCallId"), str):
            self.tool_calls += 1
            self._running.add(record["toolCallId"])
        elif kind == "tool_execution_end":
            self._running.discard(record.get("toolCallId"))
        elif kind == "compaction_start":
            self._compacting = True
        elif kind == "compaction_end":
            self._compacting = False
        elif kind == "agent_start":
            self._between_runs = False
        elif kind == "agent_end":
            self._between_runs = True
        if self._event_callback is not None:
            self._event_callback(record)

    def _answer(self) -> dict | None:
        """The response the run answers with: the last one with text or without tool calls."""
        return next((message for message in reversed(self.assistant)
                     if _text(message).strip() or not _calls_tools(message)), None)

    def result(self, stderr: bytes, returncode: int | None, stopped: str | None = None,
               timeout_s: float = 0) -> PrimeResult:
        error: str | None = None
        failure: str | None = None
        answer = self._answer()
        if stopped == "timeout" and not self.answered():
            error = f"prime-agent timed out after {timeout_s:.0f}s"
        elif stopped == "timeout":
            logger.warning(f"prime-agent's turn reached its {timeout_s:.0f}s timeout between runs of its root loop, "
                           "held open for work the model left running; the run's answer stands")
        elif stopped == "stall":
            error = (f"prime-agent printed nothing and wrote no session log for {_INACTIVITY_TIMEOUT_S}s in a run "
                     "with no tool call running (stalled, likely a hung model call)")
        elif stopped == "turns":
            # Claude Code's words, which callers already read as the turn limit.
            error = f"Reached maximum number of turns ({self._max_turns})"
        elif answer is not None and answer.get("stopReason") in ("error", "aborted"):
            failure = answer.get("errorMessage") or "Request error"
            error = failure
        elif answer is None or returncode not in (0, None):
            tail = " | ".join(line.strip() for line in stderr.decode(errors="replace").splitlines() if line.strip())
            error = tail[-self.STDERR_ERROR_CHARS:] or f"prime-agent exited with code {returncode} without an answer"
        if error:
            logger.error(f"prime-agent failed: {_redact(error)[:self.LOGGED_ERROR_CHARS]}")
        return PrimeResult(
            response=_text(answer).strip() if answer is not None else "",
            tool_call_count=self.tool_calls,
            session_id=self.session_id,
            trajectory=self.trajectory,
            error=error,
            responses=len(self.assistant),
            failure=failure,
        )


def _session_now() -> datetime:
    """Now on the env's clock, which the CLI and its kernel keep through libfaketime."""
    return datetime.fromtimestamp(session_time(), timezone.utc)
