"""Subprocess wrapper around Meta's Muse Code CLI (`muse`): one `muse exec --json` run per turn, whose records are parsed
into a result. Each A2A context has config and data homes of its own, holding its sessions and the settings each turn
writes, and every model call the CLI makes goes through a relay of the turn's own, which counts it, gives the endpoint
its name for the model, tells the model the env's date on an armed clock (``muse_date``) and hands the atif/1 copy each
call as it ends."""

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

from aiohttp import ClientError, ClientSession, ClientTimeout
from jsonschema import Draft202012Validator, SchemaError, ValidationError

from agent_egress import clock_armed, egress_env
from agentenv_protocol.a2a_agent import BuiltinTools, Usage
from model_relay import Calls, model_relay
from muse_date import env_date_rewrite
from tail_follow import following

logger = logging.getLogger(__name__)

# The model a run uses when neither the task nor the agent-config names one, as the endpoint names it.
DEFAULT_MODEL = os.environ.get("MUSE_CODE_MODEL", "meta_ai/muse-spark-1.3")
ERROR_MESSAGE_LIMIT = 4000
ROLE_HEADER = "AgentEnv-Role"
# What agent-env gives an agent for [model.headers]: a JSON object of header names to values.
MODEL_HEADERS_ENV = "LITELLM_EXTRA_HEADERS"
WORKSPACE_DIR = os.environ.get("MUSE_WORKSPACE_DIR", "/app")
# Each A2A context's config and data homes live under here, so a session id resumes only that conversation; under $HOME
# so agents installed on one host don't share state.
CONTEXTS_ROOT = os.environ.get("MUSE_CONTEXTS_ROOT") or os.path.join(os.environ.get("HOME", "/data"), "contexts")
# The CLI version the tool names, record vocabulary and date pattern are checked against; a test holds it to the pin.
TOOLS_CLI_VERSION = "1.4.25"
# The product paths the CLI calls root-relative rather than under /v1, which the relay serves at its root: Meta's model
# catalog, whose limits and options the CLI runs each model with.
PRODUCT_PATHS = ("muse-code/",)
CATALOG_PATH = "muse-code/models"

# The pinned CLI's own tools, by the names `run.toolset` takes. `request_user_input` is off on every turn, so a
# headless run never waits for a human.
MuseTool = Literal["workflow", "read_file", "search", "write_file", "edit_file", "read_memory", "add_memory",
                   "edit_memory", "work_stop", "work_list", "web_fetch", "web_search", "bash", "bash_input", "monitor",
                   "cron_create", "cron_delete", "cron_list", "get_goal", "create_goal", "update_goal",
                   "report_progress", "image_generation", "subagent_spawn", "subagent_status",
                   "subagent_send_message", "subagent_wait", "subagent_read_result", "subagent_cancel", "read_skill",
                   "work_status", "snooze_reminder", "write_todos"]
MUSE_TOOLS: tuple[str, ...] = MuseTool.__args__
# The protocol's selection of an agent's own tools, over the CLI's tool names.
MuseTools = BuiltinTools[MuseTool]
_WEB_TOOLS = ("web_search", "web_fetch")


def toolset(builtin_tools: MuseTools | None, *, web_tools: bool, servers: list[str] | tuple[str, ...] = ()) -> list[str] | None:
    """The run's ``run.toolset``, an allowlist of the CLI's tools, or None to keep its own set. A selection keeps the
    tools of the env's MCP servers, each by its selector (``mcp_selector``), and leaves out the web tools when
    ``web_tools`` is False. A selection of none of the CLI's own tools is an empty list, which the run takes as
    ``--preset empty``: the MCP servers' tools alone, since an empty ``run.toolset`` would leave out theirs too."""
    if builtin_tools is None:
        return None
    if isinstance(builtin_tools.disable, list):
        kept = [tool for tool in MUSE_TOOLS if tool not in builtin_tools.disable]
    else:
        kept = list(builtin_tools.only or [])
    kept = [tool for tool in dict.fromkeys(kept) if web_tools or tool not in _WEB_TOOLS]
    return [*kept, *(mcp_selector(server) for server in servers)] if kept else []


def mcp_selector(server: str) -> str:
    """The ``run.toolset`` selector of every tool of the MCP server named ``server``: the CLI names a server's tools
    ``mcp__<server>__<tool>``, each character of the server's name that isn't an ASCII letter, digit or ``_`` as ``_``."""
    return f"mcp__{re.sub(r'[^A-Za-z0-9_]', '_', server)}__*"


def context_homes(context_id: str) -> tuple[Path, Path]:
    """The context's config and data homes (XDG_CONFIG_HOME, XDG_DATA_HOME). A stable short hash keeps the path
    filesystem-safe whatever the context id holds."""
    root = Path(CONTEXTS_ROOT) / hashlib.sha1(context_id.encode()).hexdigest()[:16]
    return root / "config", root / "data"


def session_log(context_id: str, session_id: str) -> Path | None:
    """The session's log, which the CLI files under the day it began (``muse/sessions/YYYY/MM/DD/<id>/``)."""
    sessions = context_homes(context_id)[1] / "muse" / "sessions"
    if not sessions.is_dir():
        return None
    return next(iter(sorted(sessions.glob(f"*/*/*/{session_id}/session.jsonl"))), None)


def endpoint_root(environ: Mapping[str, str]) -> str:
    """The endpoint's API root, before /v1: LITELLM_BASE_URL may end in /v1 or not."""
    return (environ.get("LITELLM_BASE_URL") or "").rstrip("/").removesuffix("/v1")


def cli_model(model: str) -> str:
    """The id the CLI runs ``model`` as: its bare id, the part after the last ``/``. The CLI keys its prompts,
    reminders and effort defaults on the exact Meta id and finds the model in Meta's catalog by it, so a gateway's name
    for it (``meta_ai/muse-spark-1.3``) would run it on an unknown model's defaults."""
    return model.rsplit("/", 1)[-1]


def endpoint_model(model: str, configured: str) -> str:
    """The endpoint's name for a model the CLI asks for by its bare id: under the prefix of the configured model's name
    (``meta_ai/``), as the endpoint names every Muse model alike."""
    prefix = configured.rpartition("/")[0]
    return f"{prefix}/{model}" if prefix and "/" not in model else model


def relay_rewrite(configured: str) -> Callable[[bytes], Awaitable[bytes]]:
    """Each model call as the endpoint takes it: the env's date on an armed clock (``env_date_rewrite``), and the model
    under the endpoint's name."""
    async def rewrite(body: bytes) -> bytes:
        body = await env_date_rewrite(body)
        try:
            request = json.loads(body)
        except ValueError:
            return body
        if not isinstance(request, dict) or not isinstance(request.get("model"), str):
            return body
        named = endpoint_model(request["model"], configured)
        if named == request["model"]:
            return body
        request["model"] = named
        return json.dumps(request, separators=(",", ":")).encode()
    return rewrite


_CATALOG_TIMEOUT_S = 15
_CATALOG_ATTEMPTS = 3
_CATALOG_RETRY_S = 1.0
# The most of a turn's time, and the share of it, that reading the catalog may take before the CLI starts.
_CATALOG_BUDGET_S = 30
_CATALOG_SHARE = 0.1
_PER_MILLION = 1_000_000
# The catalog the endpoint served, once read; never a failed read, so a later turn tries again.
_catalog: bytes | None = None


async def read_catalog(environ: Mapping[str, str] = os.environ) -> bytes | None:
    """Meta's model catalog as the endpoint serves the CLI (``muse-code/models``), read once for this process and
    kept: each turn's relay answers the CLI's read of it with this copy (``pages``), as an endpoint can be slow to serve
    it again, and the CLI fails a run whose catalog read fails. None when it can't be read; the CLI then reads it
    through the relay itself."""
    global _catalog
    if _catalog is not None:
        return _catalog
    headers = {**provider_headers(environ, {}), "Authorization": f"Bearer {environ.get('LITELLM_API_KEY', '')}"}
    for attempt in range(1, _CATALOG_ATTEMPTS + 1):
        try:
            async with ClientSession(timeout=ClientTimeout(total=_CATALOG_TIMEOUT_S)) as client:
                async with client.get(f"{endpoint_root(environ)}/{CATALOG_PATH}", headers=headers) as answer:
                    answer.raise_for_status()
                    body = await answer.read()
            json.loads(body)
            _catalog = body
            return body
        except (ClientError, asyncio.TimeoutError, ValueError) as exc:
            if attempt == _CATALOG_ATTEMPTS:
                logger.warning(f"Muse's model catalog couldn't be read, so the CLI reads it itself and this turn's cost "
                               f"is left to agent-env: {exc!r}")
                return None
            await asyncio.sleep(_CATALOG_RETRY_S)
    return None


async def _catalog_within(deadline: float) -> bytes | None:
    """The catalog (``read_catalog``), within a share of the turn's time, which the CLI's run gets the rest of; None
    when the read takes longer, as when the CLI reads it itself."""
    budget = min(_CATALOG_BUDGET_S, (deadline - time.monotonic()) * _CATALOG_SHARE)
    try:
        return await asyncio.wait_for(read_catalog(), max(budget, 0.001))
    except asyncio.TimeoutError:
        logger.warning(f"Muse's model catalog took longer than {budget:.0f}s to read; the CLI reads it itself")
        return None


def catalog_prices(catalog: bytes | None) -> dict[str, dict[str, float]]:
    """Each model's list prices in the catalog, in USD per million tokens (``input``, ``output``, ``cached``), by bare
    id. The endpoint names Muse models as LiteLLM's price map doesn't, so these are what prices a turn (``priced``)."""
    try:
        parsed = json.loads(catalog) if catalog else None
    except ValueError:
        return {}
    entries = parsed.get("data") if isinstance(parsed, dict) else None
    prices: dict[str, dict[str, float]] = {}
    for entry in entries if isinstance(entries, list) else []:
        metadata = (entry.get("metadata") or {}).get("muse-code") if isinstance(entry, dict) else None
        cost = metadata.get("cost") if isinstance(metadata, dict) else None
        if not isinstance(cost, dict) or cost.get("currency", "USD") != "USD":
            continue
        with contextlib.suppress(KeyError, TypeError, ValueError):
            prices[str(entry["id"])] = {rate: float(cost[rate]) for rate in ("input", "output", "cached")}
    return prices


def list_cost(model: str, counts: Mapping[str, Any], prices: Mapping[str, Mapping[str, float]]) -> float | None:
    """What ``counts`` (``input_tokens``, ``output_tokens``, ``cache_read_tokens``, ``input_includes_cache``) of calls
    to ``model`` cost at its list prices (``catalog_prices``); None when the catalog doesn't price it or a count is
    missing."""
    rate = prices.get(cli_model(model))
    inputs, output = counts.get("input_tokens"), counts.get("output_tokens")
    if rate is None or not isinstance(inputs, int) or not isinstance(output, int):
        return None
    cached = counts.get("cache_read_tokens") or 0
    fresh = inputs - cached if counts.get("input_includes_cache") is not False else inputs
    return (fresh * rate["input"] + cached * rate["cached"] + output * rate["output"]) / _PER_MILLION


def priced(usage: Usage, prices: Mapping[str, Mapping[str, float]]) -> Usage:
    """``usage`` with each model's cost at its list prices (``list_cost``), and the turn's, their sum, when every
    model's is known and every call reported usage; a model the catalog doesn't price keeps no cost."""
    rows = []
    for row in usage.models:
        cost = list_cost(row.model, {"input_tokens": row.input_tokens, "output_tokens": row.output_tokens,
                                     "cache_read_tokens": row.cache_read_tokens,
                                     "input_includes_cache": row.input_includes_cache}, prices)
        rows.append(row if cost is None else replace(row, cost_usd=cost))
    costs = [row.cost_usd for row in rows]
    whole = rows and None not in costs and not usage.provider_details.get("unreported_calls")
    return replace(usage, models=tuple(rows), cost_usd=sum(costs) if whole else usage.cost_usd)


def priced_calls(sink: Callable[[str, dict], None], prices: Mapping[str, Mapping[str, float]]) -> Callable[[dict], None]:
    """The relay's call sink for the atif/1 copy: each answered call's record with its cost at its list prices
    (``cost_usd``), so each step of the copy carries what the turn's usage sums."""
    def sink_call(record: dict) -> None:
        usage = record.get("usage")
        model = record.get("model")
        if record.get("outcome") == "answered" and isinstance(usage, dict) and isinstance(model, str):
            if (cost := list_cost(model, usage, prices)) is not None:
                record = {**record, "cost_usd": cost}
        sink("calls", record)
    return sink_call


def effort_for(effort: str | None) -> str | None:
    """The level to ask the CLI for: the run's, but ``minimal`` for ``none``, which the CLI doesn't take."""
    return "minimal" if effort == "none" else effort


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
    case, except that the run's x-litellm-tags join the ones [model.headers] name. Authorization is the CLI's own."""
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


def _mcp_headers(headers: Mapping[str, str] | None, role: str | None) -> dict[str, str]:
    """A server's registered headers; the run's role, when it has one, replaces a role header they name."""
    merged = dict(headers or {})
    if role:
        merged = {name: value for name, value in merged.items() if name.lower() != ROLE_HEADER.lower()}
        merged[ROLE_HEADER] = role
    return merged


def build_settings(relay: str, mcp_servers: Mapping[str, Mapping[str, Any]] | None,
                   model_header_values: Mapping[str, str], role: str | None, *, system_prompt: str | None = None,
                   tools: list[str] | None = None) -> tuple[dict[str, Any], dict[str, str]]:
    """The turn's settings.json and the environment its values name. Header values reach the CLI as environment the
    file names (``env_http_headers``, and whole-value ``${VAR}`` in an MCP server's headers), so no credential is
    written to disk. The endpoint is the turn's relay, pinned with ``auth = "bearer"``, without which the CLI keeps the
    key from any endpoint but Meta's."""
    secrets: dict[str, str] = {}

    def by_env(prefix: str, headers: Mapping[str, str]) -> dict[str, str]:
        named = {}
        for index, (name, value) in enumerate(headers.items()):
            variable = f"{prefix}_{index}"
            secrets[variable] = value
            named[name] = variable
        return named

    transport: dict[str, Any] = {"base_url": f"{relay}/v1", "auth": "bearer"}
    if model_header_values:
        transport["env_http_headers"] = by_env("AGENTENV_MODEL_HEADER", model_header_values)
    settings: dict[str, Any] = {"schema_version": 1, "endpoint_transport": transport, "telemetry": {"enabled": False},
                                "contributor_mode_enabled": False}
    servers: dict[str, Any] = {}
    for index, (name, info) in enumerate((mcp_servers or {}).items()):
        headers = by_env(f"AGENTENV_MCP_{index}_HEADER", _mcp_headers(info.get("headers"), role))
        servers[name] = {"transport": "streamable_http", "url": info["url"],
                         "headers": {header: "${" + variable + "}" for header, variable in headers.items()}}
    if servers:
        settings["mcp_servers"] = servers
    run: dict[str, Any] = {}
    if system_prompt:
        run["system_prompt_append"] = system_prompt
    if tools:
        run["toolset"] = tools
    if run:
        settings["run"] = run
    return settings, secrets


def write_settings(config_home: Path, settings: Mapping[str, Any]) -> None:
    """settings.json in ``config_home``'s muse folder, replaced whole, so a CLI starting while it's written reads the
    old or the new."""
    folder = config_home / "muse"
    folder.mkdir(parents=True, exist_ok=True)
    staged = folder / f".settings.json.{uuid.uuid4().hex}"
    staged.write_text(json.dumps(settings, indent=1))
    staged.chmod(0o600)
    staged.replace(folder / "settings.json")


# The environment every run of the CLI gets: no telemetry, contributor mode or self-update, and credentials kept in its
# config home rather than a keychain.
_CLI_ENV = {
    "TBH_CREDENTIAL_BACKEND": "file",
    "TBH_DISABLE_TELEMETRY": "1",
    "MUSE_NO_AUTO_UPDATE": "1",
    "MUSE_CONTRIBUTOR_MODE": "0",
}
# Names the CLI would read a model, headers or web mode from, which the run's settings must not be second to.
_DROPPED_ENV = ("MUSE_MODEL", "MUSE_CUSTOM_HEADERS", "MUSE_WEB_SEARCH_MODE", "MUSE_ENABLE_WEB_TOOLS")


def cli_env(context_id: str, environ: Mapping[str, str] = os.environ, *, secrets: Mapping[str, str] | None = None,
            urls: list[str] | None = None, armed: bool = False) -> dict[str, str]:
    """The CLI's environment for ``context_id``: this process's, with the context's config and data homes,
    ``_CLI_ENV``, the endpoint's key as ``META_API_KEY``, the settings' header values (``secrets``), and on an armed
    clock the egress proxy (``egress_env``) for what the CLI's commands and MCP clients reach, the env's MCP servers
    (``urls``) among them; its model calls go to the turn's relay on loopback, which stays direct. The CLI stays on real
    time: libfaketime can't reach a static binary, and what it starts reads the env's clock."""
    config_home, data_home = context_homes(context_id)
    env = {name: value for name, value in environ.items() if name not in _DROPPED_ENV}
    env.update(_CLI_ENV, XDG_CONFIG_HOME=str(config_home), XDG_DATA_HOME=str(data_home), **(secrets or {}))
    if environ.get("LITELLM_API_KEY"):
        env["META_API_KEY"] = environ["LITELLM_API_KEY"]
    env = {**env, **egress_env(environ, urls or [], armed=armed)}
    loopback = ["127.0.0.1", "localhost"]
    no_proxy = ",".join(dict.fromkeys([*loopback, *filter(None, (env.get("NO_PROXY") or "").split(","))]))
    return {**env, "NO_PROXY": no_proxy, "no_proxy": no_proxy}


def describe_call(headers: Mapping[str, str], body: bytes) -> dict[str, Any]:
    """What a model call says of where it came from, for the atif/1 copy: by its headers, the CLI session it belongs to
    (a reminder's or sub-agent's own), the root session, its parent and the agent's role (``main``, ``reminder:...``),
    and by its body, the reasoning effort the CLI asked for, its default for the model when the run sets none."""
    lowered = {name.lower(): value for name, value in headers.items()}
    try:
        reasoning = json.loads(body).get("reasoning")
    except (ValueError, AttributeError):
        reasoning = None
    effort = reasoning.get("effort") if isinstance(reasoning, dict) else None
    return {"muse": {"session": lowered.get("x-tbh-session-id") or None,
                     "root_session": lowered.get("x-tbh-root-session-id") or None,
                     "parent": lowered.get("x-tbh-parent-thread-id") or None,
                     "role": lowered.get("x-tbh-agent-role") or None,
                     "effort": effort if isinstance(effort, str) else None}}


@dataclass
class MuseResult:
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
    # The model calls the turn's runs made, which its step limit counts.
    responses: int = 0
    # The reason the run's terminal record gave, when it failed, which tells a failure the endpoint caused from another
    # (``resumable_failure``).
    failure: str | None = None
    # How the run ended: completed, failed or cancelled; None when it never said.
    terminal: str | None = None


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


# The images ``--image`` takes, by suffix: not mimetypes', which has no type for .webp before Python 3.13 and whose table
# any caller of ``mimetypes.init()`` rebuilds.
IMAGE_SUFFIXES = {".png": "image/png", ".jpg": "image/jpeg", ".jpeg": "image/jpeg", ".gif": "image/gif",
                  ".webp": "image/webp"}


def split_attachments(prompt: str, attachment_paths: list[str] | None = None) -> tuple[str, list[str]]:
    """The turn's prompt and the images it attaches with ``--image``: each image goes to the model as an image, and
    each other attachment is named by its path, which the model reads with its own tools."""
    images, others = [], []
    for path in attachment_paths or []:
        (images if Path(path).suffix.lower() in IMAGE_SUFFIXES else others).append(path)
    if others:
        prompt += "\n\nAttached files:\n" + "\n".join(f"- {path}" for path in others)
    return prompt, images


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


class SessionTail:
    """The records the root session's log gains during a turn, as the CLI writes them: read from where the log ended
    when the turn began, so a resumed session's earlier turns aren't fed again, a whole line at a time."""

    def __init__(self, context_id: str, session_id: str) -> None:
        self._context_id, self._session_id = context_id, session_id
        self._lock = threading.Lock()
        self._path = session_log(context_id, session_id)
        self._offset = self._path.stat().st_size if self._path is not None else 0

    def read(self, final: bool = False) -> list[tuple[str, dict]]:
        with self._lock:
            if self._path is None:
                self._path = session_log(self._context_id, self._session_id)
                if self._path is None:
                    return []
            try:
                with self._path.open("rb") as log:
                    log.seek(self._offset)
                    data = log.read()
            except OSError:
                return []
            end = len(data) if final else data.rfind(b"\n") + 1
            self._offset += end
            records = []
            for line in data[:end].decode(errors="replace").splitlines():
                with contextlib.suppress(json.JSONDecodeError):
                    record = json.loads(line)
                    if isinstance(record, dict):
                        records.append(("session", record))
            return records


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
                                "invalid", "unsupported", "rate limit", "step limit", "model steps", "cancel")
_HTTP_STATUS = re.compile(r"(?i)\b(?:HTTP|status)[\s:=]*(\d{3})\b")
_STEP_LIMIT = re.compile(r"(?i)step[ _-]?(limit|budget)|max(imum)?[ _-]model[ _-]steps")
_FIRST_FAILURE_LIMIT = 300
_RESUME_PROMPT = (
    "Your previous turn was interrupted by a transient API error before it finished. "
    "The conversation above is intact. Continue the original request from where you "
    "stopped, without redoing work that is already complete, and finish it."
)
# Seconds the CLI may print nothing, while no tool call is running, before the turn is declared stalled.
_INACTIVITY_TIMEOUT_S = int(os.environ.get("AGENT_CLI_INACTIVITY_TIMEOUT_S", "600"))
_MAX_STDERR_BYTES = 1024 * 1024
_STDOUT_READ_BYTES = 64 * 1024
# How long the CLI may take to exit once it has ended its run.
_EXIT_WAIT_S = 30
# A misconfigured key can surface in the CLI's error text.
_SECRET_PATTERN = re.compile(r"\bsk-[A-Za-z0-9_-]{8,}|Bearer\s+[A-Za-z0-9._~+/=-]+")


def _configured_api_error_retries() -> int:
    raw = os.environ.get("MUSE_API_ERROR_RETRIES", "").strip()
    try:
        return max(0, int(raw)) if raw else _DEFAULT_API_ERROR_RETRIES
    except ValueError:
        logger.warning(f"ignoring non-integer MUSE_API_ERROR_RETRIES={raw!r}")
        return _DEFAULT_API_ERROR_RETRIES


def resumable_failure(result: MuseResult) -> str | None:
    """What cut the turn short when the endpoint failed it after the CLI's own retries, which a resume of its session
    may get past, else None: a failure naming a 5xx, 408 or 425, or reading as an outage."""
    if result.error is None or not result.session_id or not result.failure:
        return None
    message = result.failure
    lowered = message.lower()
    if (match := _HTTP_STATUS.search(message)) is not None:
        status = int(match.group(1))
        return message if status >= 500 or status in (408, 425) else None
    if any(marker in lowered for marker in _NON_RESUMABLE_ERROR_MARKERS):
        return None
    return message if any(marker in lowered for marker in _RESUMABLE_ERROR_MARKERS) else None


def _redact(text: str) -> str:
    return _SECRET_PATTERN.sub("[redacted]", text)


async def run_muse(prompt: str, context_id: str, *, aux_callback: Callable[[str, dict], None] | None = None,
                   **kwargs) -> MuseResult:
    """Run one turn, ``_run_muse``'s, with the CLI's endpoint a model relay of the turn's own, which counts every model
    call the CLI makes: its main loop's, its reminders' and sub-agents', its compaction's and its retries'. The turn's
    usage is theirs, under the endpoint's names for the models, a call answered without usage counted as unreported.

    A turn the endpoint cut short after the CLI's own retries (``resumable_failure``) is resumed in its session, up to
    ``MUSE_API_ERROR_RETRIES`` times (2 by default) while what is left of ``timeout_s`` and ``max_turns`` allows; its
    result holds every attempt's records and tool calls.

    ``aux_callback``, given when the task builds an atif/1 copy, gets the adapter's aux records: the turn's model and
    effort and the CLI session the turn runs in (``turn``), each call the relay forwards as it ends (``calls``), with
    the CLI session it came from, each record the root session's log gains (``session``), and each resume, before its
    attempt starts (``attempt``)."""
    timeout_s = kwargs.pop("timeout_s", 600)
    max_turns = kwargs.pop("max_turns", None)
    model = kwargs.pop("model", None) or DEFAULT_MODEL
    # Chosen here, so the atif/1 copy knows which calls are the session's root loop from the turn's first record.
    session_id = kwargs.pop("session_id", None) or str(uuid.uuid4())
    deadline = time.monotonic() + timeout_s
    retries_left = _configured_api_error_retries()
    catalog = await _catalog_within(deadline)
    prices = catalog_prices(catalog)
    calls = Calls() if aux_callback is None else Calls(sink=priced_calls(aux_callback, prices))
    if aux_callback is not None:
        aux_callback("turn", {"type": "agentenv.turn", "session_id": session_id, "model": model,
                              "effort": kwargs.get("effort")})
    trajectory: list[dict] = []
    tool_calls = responses = 0
    attempts = 1
    first_failure: str | None = None
    async with contextlib.AsyncExitStack() as stack:
        relay = await stack.enter_async_context(model_relay(
            endpoint_root(os.environ), calls, rewrite=relay_rewrite(model), describe=describe_call,
            root_paths=PRODUCT_PATHS, pages={CATALOG_PATH: catalog} if catalog else None))
        if aux_callback is not None:
            tail = SessionTail(context_id, session_id)
            await stack.enter_async_context(following(tail.read, aux_callback, _SESSION_POLL_S, "session log"))
        result = await _run_muse(prompt, context_id, model=model, relay=relay, session_id=session_id,
                                 timeout_s=max(int(deadline - time.monotonic()), 1), max_turns=max_turns, **kwargs)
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
                    logger.warning(f"muse turn cut short ({failure[:200]!r}) and not resumed "
                                   f"(retries_left={retries_left}, budget_left={int(budget_left)}s, "
                                   f"turns_left={turns_left})")
                break
            retries_left -= 1
            first_failure = first_failure or failure
            backoff = _RETRY_BACKOFF_S[min(attempts - 1, len(_RETRY_BACKOFF_S) - 1)]
            logger.warning(f"muse turn cut short ({failure[:200]!r}); resuming session {session_id} in {backoff}s "
                           f"with {int(budget_left)}s of the original {timeout_s}s left")
            await asyncio.sleep(backoff)
            attempts += 1
            if aux_callback is not None:
                aux_callback("attempt", {"type": "agentenv.attempt", "attempt": attempts})
            # The attachments are in the session already.
            result = await _run_muse(
                _RESUME_PROMPT, context_id, model=model, relay=relay,
                **{**kwargs, "session_id": session_id, "attachment_paths": None, "max_turns": turns_left,
                   "timeout_s": max(int(deadline - time.monotonic()) - _DEADLINE_HEADROOM_S, 1)})
    error = result.error
    if error and first_failure:
        error = f"{error} on attempt {attempts} (attempt 1: {first_failure[:_FIRST_FAILURE_LIMIT]})"
    if error and max_turns is not None and result.failure and _STEP_LIMIT.search(result.failure):
        error = f"Reached maximum number of turns ({max_turns})"
    result = replace(result, trajectory=trajectory, tool_call_count=tool_calls, attempts=attempts, responses=responses,
                     error=_redact(error)[:ERROR_MESSAGE_LIMIT] if error else None)
    usage = calls.usage(tool_calls, model)
    result.usage = priced(usage, prices) if usage.models else usage
    return result


async def _run_muse(
    prompt: str,
    context_id: str,
    *,
    model: str,
    relay: str,
    session_id: str,
    mcp_servers: dict[str, dict] | None = None,
    system_prompt: str | None = None,
    output_format: dict | None = None,
    timeout_s: int = 600,
    project_id: str | None = None,
    task_id: str | None = None,
    role: str | None = None,
    attachment_paths: list[str] | None = None,
    effort: str | None = None,
    builtin_tools: MuseTools | None = None,
    web_tools: bool = True,
    event_callback: Callable[[dict], None] | None = None,
    workspace: str = WORKSPACE_DIR,
    max_turns: int | None = None,
) -> MuseResult:
    """Run one ``muse exec --json`` in ``workspace`` in ``session_id``'s session, which the CLI creates under that id
    on its first run and resumes after. ``event_callback`` gets each record as the CLI prints it: exactly the records of
    the returned trajectory, in order. ``max_turns`` bounds the run's model steps, as ``--max-model-steps`` does."""
    attribution = _attribution_headers(project_id, task_id)
    if attribution:
        _record_attribution(project_id, task_id)
    schema = validate_output_format(output_format) if output_format is not None else None
    config_home, data_home = context_homes(context_id)
    data_home.mkdir(parents=True, exist_ok=True)
    tools = toolset(builtin_tools, web_tools=web_tools, servers=list(mcp_servers or {}))
    settings, secrets = build_settings(relay, mcp_servers, provider_headers(os.environ, attribution), role,
                                       system_prompt=system_prompt, tools=tools)
    write_settings(config_home, settings)
    turn_dir = config_home.parent / "turns"
    turn_dir.mkdir(parents=True, exist_ok=True)
    text, images = split_attachments(prompt, attachment_paths)
    token = uuid.uuid4().hex
    prompt_file = turn_dir / f"{token}.md"
    prompt_file.write_text(text)
    schema_file = turn_dir / f"{token}.schema.json" if schema is not None else None
    if schema_file is not None:
        schema_file.write_text(json.dumps(schema))
    cmd = ["muse", "exec", "--json", "--yolo", "--disable-request-user-input", "--session-id", session_id,
           "--workspace", workspace, "--model", cli_model(model)]
    if tools == []:
        cmd += ["--preset", "empty"]
    if asked := effort_for(effort):
        cmd += ["--reasoning-effort", asked]
    if max_turns is not None:
        cmd += ["--max-model-steps", str(max(max_turns, 1))]
    if schema_file is not None:
        cmd += ["--output-schema", str(schema_file)]
    if not web_tools:
        cmd.append("--disable-web-tools")
    for image in images:
        cmd += ["--image", image]
    cmd += ["--prompt-file", str(prompt_file)]
    env = cli_env(context_id, secrets=secrets, urls=[info["url"] for info in (mcp_servers or {}).values()],
                  armed=clock_armed())
    logger.info(f"Running muse (session={session_id}, model={model}, cli_model={cli_model(model)}, effort={effort}, "
                f"ctx={context_id[:12]}, mcp={list((mcp_servers or {}).keys())})")
    parser = EventParser(event_callback, session_id)
    try:
        proc = await _started(asyncio.create_subprocess_exec(
            *cmd, stdin=asyncio.subprocess.DEVNULL, stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE,
            env=env, cwd=workspace if os.path.isdir(workspace) else None, start_new_session=True))
        _RUNNING.add(proc)
        try:
            stderr, stopped = await _drain(proc, parser, timeout_s)
        except BaseException:
            _kill_cli(proc)
            await _reap(proc)
            raise
        finally:
            _RUNNING.discard(proc)
    finally:
        prompt_file.unlink(missing_ok=True)
        if schema_file is not None:
            schema_file.unlink(missing_ok=True)
    result = parser.result(stderr, proc.returncode, stopped, timeout_s)
    if schema is not None and result.error is None:
        _check_structured_output(result, schema)
    return result


async def _drain(proc, parser: EventParser, timeout_s: float) -> tuple[bytes, str | None]:
    """Read the CLI's records until it ends its run or exits, handing each to ``parser``; its stderr, and what stopped
    it early, if anything: the turn's ``timeout`` or a ``stall``, no output for ``_INACTIVITY_TIMEOUT_S`` while no tool
    call runs. Reading stops at the run's terminal record, since a process the CLI started may hold its output open, and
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
            wait = remaining if parser.tools_running() else min(remaining, _INACTIVITY_TIMEOUT_S)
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
                if parser.finished():
                    break
            else:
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


def _check_structured_output(result: MuseResult, schema: dict) -> None:
    """Holds the run's answer, which ``--output-schema`` shapes, to the schema."""
    try:
        structured = json.loads(result.response)
    except json.JSONDecodeError as exc:
        result.error = f"Muse Code returned a response that does not match output_format: {exc}"
        result.error_code = "invalid_output_format"
        return
    try:
        Draft202012Validator(schema).validate(structured)
    except ValidationError as exc:
        result.error = f"Muse Code returned a response that does not match output_format: {exc.message}"
        result.error_code = "invalid_output_format"
    else:
        result.structured_output = structured


def _payload(record: dict) -> dict:
    payload = record.get("payload")
    return payload if isinstance(payload, dict) else {}


_TASK_ENDS = ("task.lifecycle.completed", "task.lifecycle.failed", "task.lifecycle.cancelled",
              "task.lifecycle.timed_out")


class EventParser:
    """Parses the ``exec --json`` records one line at a time. The answer is the text of the run's terminal record, else
    what its output deltas printed; tool calls are the run's ``tool.*`` tasks, counted once each and running from their
    start to their end, and model calls its ``model.*`` tasks. Every record is kept as the trajectory and handed to
    ``event_callback`` as it is parsed."""

    def __init__(self, event_callback: Callable[[dict], None] | None = None, session_id: str | None = None) -> None:
        self._event_callback = event_callback
        self.trajectory: list[dict] = []
        self.session_id = session_id
        self._deltas: list[str] = []
        self._kinds: dict[str, str] = {}
        self._running: set[str] = set()
        self.tool_calls: set[str] = set()
        self.model_calls: set[str] = set()
        self.terminal: str | None = None
        self.answer: str | None = None
        self.reason: str | None = None

    def tools_running(self) -> bool:
        return bool(self._running)

    def finished(self) -> bool:
        """Whether the CLI has printed its run's terminal record."""
        return self.terminal is not None

    def on_line(self, line: str) -> None:
        line = line.strip()
        if not line:
            return
        try:
            record = json.loads(line)
        except json.JSONDecodeError:
            logger.debug(f"muse printed a non-JSON line: {line[:200]}")
            return
        if not isinstance(record, dict):
            return
        self.trajectory.append(record)
        kind, payload = record.get("payload_type"), _payload(record)
        event = payload.get("event") if isinstance(payload.get("event"), dict) else payload
        task = event.get("task_id")
        if kind == "task.lifecycle.proposed" and isinstance(task, str):
            task_kind = str(event.get("task_kind") or "")
            self._kinds[task] = task_kind
            if task_kind.startswith("tool."):
                self.tool_calls.add(task)
            elif task_kind.startswith("model."):
                self.model_calls.add(task)
        elif kind == "task.lifecycle.started" and self._kinds.get(task, "").startswith("tool."):
            self._running.add(task)
        elif kind in _TASK_ENDS:
            self._running.discard(task)
        elif kind == "run.output.delta" and isinstance(payload.get("text"), str):
            self._deltas.append(payload["text"])
        elif isinstance(kind, str) and kind.startswith("run.terminal."):
            self.terminal = str(payload.get("terminal") or kind.rsplit(".", 1)[-1])
            self.answer = payload.get("text") if isinstance(payload.get("text"), str) else None
            self.reason = payload.get("reason") if isinstance(payload.get("reason"), str) else None
        if self._event_callback is not None:
            self._event_callback(record)

    def result(self, stderr: bytes, returncode: int | None, stopped: str | None = None,
               timeout_s: float = 0) -> MuseResult:
        error: str | None = None
        failure: str | None = None
        if stopped == "timeout":
            error = f"muse timed out after {timeout_s:.0f}s"
        elif stopped == "stall":
            error = (f"muse printed nothing for {_INACTIVITY_TIMEOUT_S}s with no tool call running (stalled, likely a "
                     "hung model call)")
        elif self.terminal is not None and self.terminal != "completed":
            failure = self.reason or f"the run {self.terminal}"
            error = failure
        elif self.terminal is None:
            tail = " | ".join(line.strip() for line in stderr.decode(errors="replace").splitlines() if line.strip())
            error = tail[-600:] or f"muse exited with code {returncode} without ending its run"
        if error:
            logger.error(f"muse failed: {_redact(error)[:500]}")
        response = self.answer if self.answer is not None else "".join(self._deltas)
        return MuseResult(
            response=response.strip(),
            tool_call_count=len(self.tool_calls),
            session_id=self.session_id,
            trajectory=self.trajectory,
            error=error,
            responses=len(self.model_calls),
            failure=failure,
            terminal=self.terminal,
        )
