"""Subprocess wrapper around Hermes Agent: one `hermes agentenv turn` per turn.

  - Each A2A context is a Hermes profile of its own, `<HERMES_ROOT>/profiles/ctx-<hash>`, with its own config,
    sessions and memory, so a session id resumes only that conversation and concurrent turns never share a file.
  - The profile's config.yaml is written before each turn: the model endpoint as a named custom provider with its
    headers and the run's attribution, the turn's MCP servers, the shared skills folder, and the agentenv plugin
    enabled. The system prompt is the profile's SOUL.md, Hermes' identity slot.
  - The turn runs in the plugin's process, not in a Hermes gateway, so killing that process stops the turn. The
    plugin writes each hook event as a JSON line to a pipe this module reads as it goes: the turn's trajectory.
  - On an armed env clock, Hermes itself stays on real time and everything it starts follows the env's clock
    (``cli_command``, ``cli_env``); the plugin shows the model the env's date.
  - Hermes' environment holds no credential (``withheld``), so neither do the commands it runs: the model key and
    headers reach it in the profile's config.
"""
from __future__ import annotations

import asyncio
import contextlib
import fnmatch
import hashlib
import json
import logging
import os
import shlex
import shutil
import signal
import tempfile
import threading
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Literal
from urllib.parse import urlparse

from jsonschema import Draft202012Validator, SchemaError, ValidationError
from agentenv_protocol.a2a_agent import BuiltinTools
from pydantic import model_validator

from agent_egress import clock_armed, egress_env
from file_times import FILE_TIMES_ENV
from hermes_kit import in_thread_to_its_end
from patch_hermes import (CLAUDE_BINDING_BETA, CLAUDE_BINDING_ENV, CLAUDE_PROXY_HOST_ENV, GEMINI_PROXY_BASE_ENV,
                          MCP_FILES_ENV)

logger = logging.getLogger(__name__)

# The model a run uses when neither the task nor the agent-config names one, sent to the endpoint as named.
DEFAULT_MODEL = os.environ.get("HERMES_MODEL", "anthropic/claude-sonnet-4-6")
ERROR_MESSAGE_LIMIT = 4000
ROLE_HEADER = "AgentEnv-Role"
# What agent-env gives an agent for [model.headers]: a JSON object of header names to values.
MODEL_HEADERS_ENV = "LITELLM_EXTRA_HEADERS"
# The custom provider each profile's config names for the endpoint.
PROVIDER = "litellm"
# The Hermes install's home; each context's profile is under its profiles/.
HERMES_ROOT = Path(os.environ.get("HERMES_ROOT") or Path(os.environ.get("HOME", "/data")) / ".hermes")
HERMES_BIN = os.environ.get("HERMES_BIN", "hermes")
PLUGIN_DIR = Path(__file__).resolve().parent / "agentenv_plugin"
_PLUGIN_NAME = "agentenv"
# Marks a SOUL.md this agent wrote, so a later turn with no system prompt gives Hermes its own back.
_SOUL_MARKER = ".agentenv-soul"
_EVENTS_FD_ENV = "AGENTENV_EVENTS_FD"
_RECORD_MEDIA_ENV = "AGENTENV_RECORD_MEDIA"
# Keeps the process it's given to on real time under the image's libfaketime, which takes it out of that process's
# environment, so everything the process starts follows the env's clock.
REAL_TIME_ENV = "AGENTENV_REAL_TIME"
# Where root.conf points the server's TLS trust: agent-env's bundles, which hold the egress proxy's CA.
_CA_ENV = ("SSL_CERT_FILE", "REQUESTS_CA_BUNDLE", "NODE_EXTRA_CA_CERTS")
# The credentials agent-env gives the agent that ``withheld``'s words don't name: the endpoint's [model.headers], which
# can carry one. The profile's config hands Hermes those and the key.
_WITHHELD_ENV = frozenset({MODEL_HEADERS_ENV})
# A variable named with any of these, in any case, is a credential: the patterns of Codex's default excludes
# (codex-rs/protocol/src/shell_environment.rs). They cover the model key (LITELLM_API_KEY), the agent's control token
# (AGENTENV_CONTROL_TOKEN), the object store's shared AWS credentials, and those a sandbox provider or a task adds.
_CREDENTIAL_WORDS = ("KEY", "SECRET", "TOKEN")
# How long the event pipe may stay open after the turn's process exits, held by something it left behind.
_EVENTS_DRAIN_S = 2


def _base_url(environ: Mapping[str, str]) -> str:
    """The endpoint's chat-completions root: LITELLM_BASE_URL may end in /v1 or not."""
    base = (environ.get("LITELLM_BASE_URL") or "").rstrip("/")
    return base if base.endswith("/v1") else f"{base}/v1"


def _proxy_root(environ: Mapping[str, str]) -> str:
    """The endpoint's root, the proxy's own passthroughs (/anthropic, /gemini) under it: LITELLM_BASE_URL without /v1."""
    return _base_url(environ).removesuffix("/v1")


def profile_dir(context_id: str) -> Path:
    """The context's Hermes profile home. A stable short hash keeps the path clean whatever the context id holds."""
    return HERMES_ROOT / "profiles" / f"ctx-{hashlib.sha1(context_id.encode()).hexdigest()[:16]}"


@dataclass
class CallCounts:
    """Model calls' counts as their post_api_request events give them, with ``input_tokens`` counting the cache, and the
    models they named; a call whose event carried no usage is counted in ``unreported``."""

    input_tokens: int = 0
    output_tokens: int = 0
    cache_read_tokens: int = 0
    cache_write_tokens: int = 0
    calls: int = 0
    unreported: int = 0
    models: set[str] = field(default_factory=set)

    def add(self, usage: object, model: object = None) -> None:
        self.calls += 1
        if isinstance(model, str) and model:
            self.models.add(model)
        if not isinstance(usage, dict) or not (usage.get("prompt_tokens") or usage.get("output_tokens")):
            self.unreported += 1
            return
        self.input_tokens += int(usage.get("prompt_tokens") or 0)
        self.output_tokens += int(usage.get("output_tokens") or 0)
        self.cache_read_tokens += int(usage.get("cache_read_tokens") or 0)
        self.cache_write_tokens += int(usage.get("cache_write_tokens") or 0)


@dataclass
class HermesResult:
    response: str
    tool_call_count: int
    session_id: str | None
    trajectory: list[dict] = field(default_factory=list)
    error: str | None = None
    error_code: str | None = None
    structured_output: object | None = None
    usage: dict = field(default_factory=dict)
    # The model calls of other turns in the process, a delegate_task child's, which the usage file leaves out.
    side_calls: CallCounts | None = None
    # A turn killed before it wrote its usage file: the calls it made, counted from their events.
    killed_calls: CallCounts | None = None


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


def withheld(name: str) -> bool:
    """Whether the variable ``name`` is a credential, which the turn's process doesn't get."""
    return name in _WITHHELD_ENV or any(word in name.upper() for word in _CREDENTIAL_WORDS)


def cli_env(environ: Mapping[str, str], home: Path, *, events_fd: int | None = None,
            mcp_servers: dict[str, dict] | None = None, record_media: bool = False,
            armed: bool = False, claude_proxy_host: str | None = None, claude_binding: bool = False,
            gemini_proxy_base: str | None = None, mcp_files: bool = False, file_times: bool = False) -> dict[str, str]:
    """The turn's process's environment: this process's without its credentials (``withheld``), with the context's
    profile as Hermes' home, the event pipe's descriptor for the plugin, and whether it keeps a result's image bytes. On
    an armed clock (``armed``) it adds the real-time marker for Hermes (``cli_command``) and the egress proxy
    (``egress_env``) for the model endpoint, the turn's MCP servers and what Hermes' commands reach. With
    ``claude_proxy_host``, Hermes takes that host as a Claude platform, with ``claude_binding`` binds Claude's thinking
    blocks to their conversation, with ``gemini_proxy_base`` takes that endpoint as Gemini's own API, and with
    ``mcp_files`` (Hermes tuned) names an MCP tool's file by its type and sends a PDF's pages (patch_hermes.py), and with
    ``file_times`` (Hermes tuned on an armed clock) its commands read and set file times on the env's clock
    (file_times.py); it does none of these otherwise.

    Every command Hermes runs gets its environment from this one, whichever of Hermes' own scrubs it goes through, and
    those go by name: none names LITELLM_API_KEY. A credential kept out of it reaches none of them."""
    env = {name: value for name, value in environ.items() if not withheld(name)}
    env["HERMES_HOME"] = str(home)
    for name, value in ((CLAUDE_PROXY_HOST_ENV, claude_proxy_host), (CLAUDE_BINDING_ENV, "1" if claude_binding else None),
                        (GEMINI_PROXY_BASE_ENV, gemini_proxy_base), (MCP_FILES_ENV, "1" if mcp_files else None),
                        (FILE_TIMES_ENV, "1" if file_times else None)):
        env.pop(name, None)
        if value:
            env[name] = value
    if events_fd is not None:
        env[_EVENTS_FD_ENV] = str(events_fd)
    if record_media:
        env[_RECORD_MEDIA_ENV] = "1"
    if armed:
        env[REAL_TIME_ENV] = "1"
    urls = [environ.get("LITELLM_BASE_URL", ""), *(str(info.get("url") or "") for info in (mcp_servers or {}).values())]
    env.update(egress_env(environ, urls, armed=armed))
    return env


def cli_command(args: list[str], *, armed: bool = False) -> list[str]:
    """``hermes`` with ``args``; on an armed clock, the command its launcher runs, without the shell that would take the
    marker, and ``--env-clock`` for the env's date. Hermes stays on real time: its session records, turn lease, stall
    check and the age cutoffs of its temp files, spills and checkpoints are set against real file and elapsed times."""
    if not armed:
        return [HERMES_BIN, *args]
    return [*launcher_command(), *args, "--env-clock"]


def launcher_command(launcher: str | None = None) -> list[str]:
    """The command Hermes' launcher runs: the launcher is ``#!/bin/sh`` and ``exec <Hermes' Python> -I -c <bootstrap>
    "$@"``, as Hermes' installer writes it (``shlex.join``). Any other ``exec``, such as Hermes' forwarder to another
    launcher or ``env``, would take the marker in Hermes' place."""
    name = launcher or HERMES_BIN
    path = Path(shutil.which(name) or name).resolve()
    words = shlex.split(path.read_text(), comments=True)
    if len(words) != 6 or words[0] != "exec" or words[2:4] != ["-I", "-c"] or words[5] != "$@":
        raise ValueError(f"{path} doesn't exec Hermes' interpreter as Hermes' launcher does")
    return words[1:5]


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


_TAGS_HEADER = "x-litellm-tags"


def _join_tags(configured: str, run: str) -> str:
    """x-litellm-tags as configured, then each of the run's tags whose key (the part before ``:``) they don't name."""
    tags = [tag.strip() for tag in configured.split(",") if tag.strip()]
    keys = {tag.partition(":")[0] for tag in tags}
    return ",".join([*tags, *(tag for tag in run.split(",") if tag and tag.partition(":")[0] not in keys)])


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


def _on_route(model: str, routes: tuple[str, ...]) -> bool:
    """Whether a model id is served on one of ``routes``, each the id's first part with its ``/`` ("": a bare id)."""
    name = model.strip().lower()
    return any(name.startswith(route) for route in routes if route) or ("" in routes and "/" not in name)


def _base_name(model: str) -> str:
    return model.strip().lower().rsplit("/", 1)[-1]


# Grok and Muse on their makers' own APIs (xai/, meta_ai/, or a bare id), as the neutral harness tells them apart
# (neutral_patch.py, _psi_family): a Grok or Muse id another host serves is another model to the proxy.
_GROK_ROUTES = ("xai/", "")
_MUSE_ROUTES = ("meta_ai/", "")
# Claude and Gemini on their makers' own APIs, which the proxy's passthroughs serve, as the neutral harness routes them
# (PSI_CLAUDE_MESSAGES_MODELS claude-*, anthropic/claude-*; PSI_GEMINI_NATIVE_MODELS gemini/*, gemini-*).
_CLAUDE_ROUTES = ("anthropic/", "")
_GEMINI_ROUTES = ("gemini/", "")


def transport(model: str, *, native: bool) -> str:
    """The provider transport a turn sends ``model`` through: ``chat_completions``, as Hermes does for a custom endpoint,
    unless ``native`` (Hermes tuned's ``native_transports``). Then a Claude model goes through Anthropic's Messages API,
    which carries its signed thinking from one call to the next, and GPT, Grok (xAI's) and Muse (Meta's) through
    OpenAI's Responses API, which carries their encrypted reasoning: chat completions returns none of it for these
    three, so nothing of it reached a later call. The proxy serves all of them. Hermes replays the reasoning items
    without their ids, with store false, and on a refusal of a replayed item (Muse's "not issued to this caller", when
    the proxy's router serves a later call from another gateway) drops it and calls again. gpt-oss, open weights other
    hosts serve, keeps the default."""
    if native:
        name = _base_name(model)
        if "claude" in name:
            return "anthropic_messages"
        if "gpt-" in name and "gpt-oss" not in name:
            return "codex_responses"
        if (name.startswith("grok") and _on_route(model, _GROK_ROUTES)) or (
                name.startswith("muse") and _on_route(model, _MUSE_ROUTES)):
            return "codex_responses"
    return "chat_completions"


def provider_api(model: str, transport_name: str, environ: Mapping[str, str], *, native: bool) -> str:
    """The endpoint a turn sends ``model`` to on ``transport_name``: the proxy's OpenAI-compatible root (``/v1``), as
    Hermes takes a custom endpoint, unless ``native`` (Hermes tuned). Then Claude on its maker's own API
    (``_CLAUDE_ROUTES``) goes to the proxy's Anthropic passthrough, ``<proxy>/anthropic``, under which Hermes'
    Anthropic client calls ``/v1/messages``: the proxy relays the request to Anthropic as it is, where its ``/v1/messages``
    reshapes it as LiteLLM's. Gemini on Google's own API (``_GEMINI_ROUTES``) goes to the proxy's Gemini passthrough,
    ``<proxy>/gemini/v1beta``, where Hermes' native Gemini client calls ``streamGenerateContent`` and carries Gemini's
    thought signatures, which chat completions drops (patch_hermes.py has the client serve it). Both are the endpoints
    the neutral harness sends these models to."""
    if native:
        name = _base_name(model)
        if transport_name == "anthropic_messages" and name.startswith("claude") and _on_route(model, _CLAUDE_ROUTES):
            return f"{_proxy_root(environ)}/anthropic"
        if name.startswith("gemini") and _on_route(model, _GEMINI_ROUTES):
            return f"{_proxy_root(environ)}/gemini/v1beta"
    return _base_url(environ)


_EFFORT_LADDER = ("minimal", "low", "medium", "high", "xhigh", "max")
_TO_XHIGH = ("low", "medium", "high", "xhigh")
_TO_MAX = ("low", "medium", "high", "xhigh", "max")
# Hermes tuned's reasoning effort, by model family (Hermes as shipped sends the run's effort as given): the levels each
# family takes, as the neutral harness v24 (psi-neutral-harness, neutral_patch.py, its FD-5372 and v24 sections), the
# comparison's baseline, sends them. A turn's effort goes as given when the family takes it, else as the nearest level
# below it that the family takes (its lowest when none is below), as Hermes clamps to a wire's levels
# (agent/reasoning_effort.py, clamp_effort). PSI runs ask for max: Claude, GPT-6 (on Responses, where tuned sends it),
# Muse and the open-weight models get max, Gemini 4 neon xhigh, other Gemini high, Grok xhigh. Hermes itself would send
# every one of them max: a custom endpoint gets the run's level as is (plugins/model-providers/custom,
# OPENAI_COMPAT_WIRE_EFFORTS). A model no row matches, an unset effort and none go as given. Rows by the base name of
# the model id (after its last "/"), first match first; routes as _on_route reads them, and transports the ones the row
# holds on, None for any.
#   (patterns, routes, transports, levels)
EFFORTS: tuple[tuple[tuple[str, ...], tuple[str, ...] | None, tuple[str, ...] | None, tuple[str, ...]], ...] = (
    # Claude 4.7 and later take low to max (output_config.effort, which LiteLLM sets from chat completions'
    # reasoning_effort too); none takes minimal.
    (("*claude*",), None, None, _TO_MAX),
    # GPT-6 takes max on Responses only, and refuses minimal: OpenAI's model pages for gpt-6.3-astra and gpt-6.1-terra
    # (low to max, no minimal); through the proxy max served and echoed on Responses and a 400 on chat completions
    # ("'reasoning_effort' does not support 'max' with this model"), for openai/gpt-6.3-astra and gpt-6.1-terra
    # (neutral v24's probes, Dec 15). LiteLLM's map says no max for gpt-6-cyber, nor for gpt-6-astra and gpt-6.2-astra
    # on Azure: xhigh there, as neutral v24 sends them.
    (("gpt-6-cyber*",), None, None, _TO_XHIGH),
    (("gpt-6-astra*", "gpt-6.2-astra*"), ("azure/", "azure_ai/"), None, _TO_XHIGH),
    (("gpt-6-*", "gpt-6.*"), None, ("codex_responses",), _TO_MAX),
    (("gpt-6-*", "gpt-6.*"), None, None, _TO_XHIGH),
    # Earlier GPT and gpt-oss: xhigh at most, as neutral sends every GPT but GPT-6.
    (("gpt-*",), None, None, ("minimal", "low", "medium", "high", "xhigh")),
    # Gemini: never max, which Gemini takes with a 200 and doesn't think more at. Google's thinking guide: Gemini 4
    # neon and hydrogen take low to xhigh, argon and carbon low to high, and Gemini 4 refuses minimal. Neutral v24 sends
    # neon and hydrogen xhigh only where its calls stream on Gemini's own API, and high on chat completions: its
    # unstreamed calls get 32,768 tokens of output, thoughts included, and every neon xhigh call it made unstreamed
    # stopped there with no answer. Hermes streams its chat-completions calls and sets no max_tokens, so tuned sends
    # xhigh there.
    (("gemini-4-neon*", "gemini-4-hydrogen*"), None, None, _TO_XHIGH),
    (("gemini-4-*",), None, None, ("low", "medium", "high")),
    (("gemini-*",), None, None, ("minimal", "low", "medium", "high")),
    # Grok on xAI: low, medium, high and xhigh (xAI's docs for grok-4.7).
    (("grok-*",), _GROK_ROUTES, None, _TO_XHIGH),
    # Muse on Meta's API and the open-weight models neutral sends an effort take every level, max included (neutral's
    # live checks through the proxy, Nov 24): as given.
    (("muse-*",), _MUSE_ROUTES, None, _EFFORT_LADDER),
    (("kimi-k3*", "deepseek-v4*", "inkling*"), None, None, _EFFORT_LADDER),
)


def effort_levels(model: str, transport_name: str) -> tuple[str, ...] | None:
    """The levels ``model`` is sent on ``transport_name`` (``EFFORTS``), None for a model no row matches."""
    name = _base_name(model)
    for patterns, routes, transports, levels in EFFORTS:
        if (any(fnmatch.fnmatchcase(name, pattern) for pattern in patterns)
                and (routes is None or _on_route(model, routes))
                and (transports is None or transport_name in transports)):
            return levels
    return None


def turn_effort(model: str, effort: str | None, transport_name: str) -> str | None:
    """The reasoning effort a turn gives Hermes for the run's ``effort``: the level ``EFFORTS`` sends ``model`` on
    ``transport_name``."""
    levels = effort_levels(model, transport_name)
    requested = (effort or "").strip().lower()
    if levels is None or requested not in _EFFORT_LADDER or requested in levels:
        return effort
    below = [level for level in levels if _EFFORT_LADDER.index(level) < _EFFORT_LADDER.index(requested)]
    return below[-1] if below else levels[0]


_SMIG_TAGS_HEADER = "x-smig-tags"
# Models whose API takes no image, as the neutral harness lists them (PSI_TEXT_ONLY_MODELS, v20: Amazon Ergo, whose every
# call carrying an image Bedrock refused), patterns on the lower-cased id; it takes every other model to read images.
TEXT_ONLY_MODELS = ("*amazon.ergo-*",)


def takes_images(model: str) -> bool:
    """Whether Hermes tuned treats ``model`` as reading images (``TEXT_ONLY_MODELS``)."""
    name = model.strip().lower()
    return not any(fnmatch.fnmatchcase(name, pattern) for pattern in TEXT_ONLY_MODELS)


def claude_passthrough(provider: Mapping[str, str]) -> bool:
    """Whether a turn's provider sends Claude to the proxy's Anthropic passthrough (``provider_api``): the one route the
    turn gets the thinking-binding beta on (``tuned_headers``), and so the one whose thinking blocks Hermes binds."""
    return provider.get("transport") == "anthropic_messages" and str(provider.get("api", "")).endswith("/anthropic")


def tuned_headers(headers: Mapping[str, str], *, claude_passthrough: bool) -> dict[str, str]:
    """A Hermes tuned turn's provider headers: ``headers``, with the run's tags (x-litellm-tags) in x-smig-tags too,
    which the model gateway behind the proxy reads, and on Claude's passthrough (``provider_api``) Anthropic's
    thinking-binding beta, the one beta the neutral harness sends Claude, in place of the two Hermes sends."""
    out = dict(headers)
    if out.get(_TAGS_HEADER) and _SMIG_TAGS_HEADER not in out:
        out[_SMIG_TAGS_HEADER] = out[_TAGS_HEADER]
    if claude_passthrough:
        out["anthropic-beta"] = CLAUDE_BINDING_BETA
    return out


def build_config(
    model: str,
    mcp_servers: dict[str, dict] | None,
    headers: dict[str, str],
    role: str | None,
    skills_dir: Path,
    environ: Mapping[str, str] = os.environ,
    *,
    web_tools: bool,
    armed: bool = False,
    builtin_tools: HermesTools | None = None,
    native_transports: bool = False,
    context_window: int | None = None,
    compaction_threshold: float | None = None,
) -> dict:
    """The profile's config.yaml for one turn, as JSON (which YAML reads). Everything dynamic is rebuilt each turn, and
    a context's turns run one at a time, so no turn reads another's.

    The endpoint's key goes in the provider's ``api_key``, not its ``key_env``, so it stays out of Hermes' environment
    (``cli_env``). Hermes tuned's settings, each unset for Hermes as shipped, add to it: ``native_transports`` picks the
    model's transport (``transport``) and its endpoint (``provider_api``) with the headers the neutral harness sends
    there (``tuned_headers``) and, for a model that reads images (``takes_images``), has Hermes hand it images in the
    conversation (``model.supports_vision``, ``agent.image_input_mode: native``): a tool result's, a PDF's pages
    (patch_hermes.py) and vision_analyze's; on an armed clock, it also names the file-times marker for execute_code's
    scripts, as the terminal's commands get it (file_times.py). Hermes as shipped takes a model on its custom provider
    as text-only unless its catalog knows the model: a tool result's images then stay file paths, and vision_analyze
    describes an image by a separate auxiliary call. ``context_window`` is ``model.context_length`` in place of the window Hermes guesses,
    and ``compaction_threshold`` is ``compression.threshold``, the share of the window Hermes compacts at."""
    transport_name = transport(model, native=native_transports)
    api = provider_api(model, transport_name, environ, native=native_transports)
    provider: dict = {"api": api, "transport": transport_name}
    if environ.get("LITELLM_API_KEY"):
        provider["api_key"] = environ["LITELLM_API_KEY"]
    if native_transports:
        headers = tuned_headers(headers, claude_passthrough=claude_passthrough(provider))
    if headers:
        provider["extra_headers"] = dict(headers)
    config: dict = {
        "model": {"provider": PROVIDER, "default": model},
        "providers": {PROVIDER: provider},
        "skills": {"external_dirs": [str(skills_dir)]},
        "plugins": {"enabled": [_PLUGIN_NAME]},
        # Hermes' review fork replays the turn on the main model in a thread the turn's exit kills before it reports
        # its calls, which the proxy bills anyway, as Hermes turns it off for its own one-shot turns.
        "auxiliary": {"background_review": {"enabled": False}},
    }
    if context_window is not None:
        config["model"]["context_length"] = context_window
    if armed:
        # Hermes' execute_code hands its scripts a fixed few variables and those this names: the egress proxy's, its
        # CA's and the task's zone, which the terminal's commands get anyway, so scripts on the env's clock reach TLS
        # hosts through it and read the time in the zone the terminal does.
        names = {*egress_env(environ, armed=True), *(name for name in (*_CA_ENV, "TZ") if name in environ)}
        if native_transports:   # Hermes tuned's file times on the env's clock, which cli_env gives Hermes
            names.add(FILE_TIMES_ENV)
        config["terminal"] = {"env_passthrough": sorted(names)}
    if mcp_servers:
        servers: dict[str, dict] = {}
        for name, info in mcp_servers.items():
            entry: dict = {"url": info["url"]}
            if hdrs := _mcp_headers(info.get("headers"), role):
                entry["headers"] = hdrs
            servers[name] = entry
        config["mcp_servers"] = servers
    agent: dict = {}
    if off := disabled_toolsets(builtin_tools, web_tools=web_tools):
        agent["disabled_toolsets"] = off
    if native_transports:
        vision = takes_images(model)
        config["model"]["supports_vision"] = vision
        agent["image_input_mode"] = "native" if vision else "text"
    if agent:
        config["agent"] = agent
    if compaction_threshold is not None:
        config["compression"] = {"threshold": compaction_threshold}
    return config


def prepare_profile(context_id: str, config: dict, system_prompt: str | None) -> Path:
    """Write the context's profile for a turn: its config, the plugin, and the system prompt as SOUL.md."""
    home = profile_dir(context_id)
    plugins = home / "plugins"
    plugins.mkdir(parents=True, exist_ok=True)
    _write_private(home / "config.yaml", json.dumps(config, indent=2))
    plugin = plugins / _PLUGIN_NAME
    if not plugin.is_symlink():
        shutil.rmtree(plugin, ignore_errors=True)
        plugin.symlink_to(PLUGIN_DIR, target_is_directory=True)
    soul, marker = home / "SOUL.md", home / _SOUL_MARKER
    if system_prompt:
        soul.write_text(system_prompt)
        marker.touch()
    elif marker.exists():
        # Hermes writes its default identity back when SOUL.md is missing.
        soul.unlink(missing_ok=True)
        marker.unlink()
    return home


def _write_private(path: Path, text: str) -> None:
    """Write ``text`` to ``path``, readable by its owner alone: the profile's config holds the endpoint's key."""
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    os.fchmod(fd, 0o600)
    with os.fdopen(fd, "w") as out:
        out.write(text)


_PROCESS_CLEANUP_TIMEOUT_S = 5
_RUNNING: set = set()


def kill_running_clis() -> int:
    """Kill every turn's process still running, and what each started; how many. The agent's shutdown does: the
    processes, in sessions of their own, would outlive its server."""
    running = [proc for proc in _RUNNING if proc.returncode is None]
    for proc in running:
        _kill_cli(proc)
    return len(running)


def _kill_cli(proc) -> None:
    """Kill the turn's process and everything under it: its process group, and, found by parent, the tools it starts
    in a session of their own, which no group or session kill reaches."""
    pid = getattr(proc, "pid", None)
    if pid is None:
        with contextlib.suppress(ProcessLookupError):
            proc.kill()
        return
    if proc.returncode is not None:
        return  # the process is gone, and its pid may be another process's by now
    tree = [pid, *_descendants(pid)]
    with contextlib.suppress(ProcessLookupError, PermissionError):
        os.killpg(pid, signal.SIGKILL)
    for member in tree:
        with contextlib.suppress(ProcessLookupError, PermissionError):
            os.kill(member, signal.SIGKILL)


async def _started(spawn):
    """The process ``spawn`` starts. A turn cancelled while it starts lets it finish starting, then kills it and what
    it started: asyncio would kill the process alone, and leave its tools running."""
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
    """Wait for the killed process, but not for one that left its tree and still holds its pipes open."""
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


async def run_hermes(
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
    effort: str | None = None,
    *,
    web_tools: bool,
    skills_dir: Path = HERMES_ROOT / "agentenv-skills",
    event_callback: Callable[[dict], None] | None = None,
    workspace: str = "/app",
    record_media: bool = False,
    builtin_tools: HermesTools | None = None,
    native_transports: bool = False,
    context_window: int | None = None,
    compaction_threshold: float | None = None,
) -> HermesResult:
    """Run one Hermes turn in ``workspace``. ``event_callback`` gets each event as the plugin writes it: exactly the
    events of the returned trajectory, in order. ``record_media``, for a task that builds an atif/1 copy, has the plugin
    keep the bytes of the images a tool's result names. Hermes tuned (``native_transports``) sends ``model`` its
    family's level of ``effort`` on its transport (``turn_effort``); Hermes as shipped sends ``effort`` as given."""
    model = model or DEFAULT_MODEL
    attribution = _attribution_headers(project_id, task_id)
    if attribution:
        _record_attribution(project_id, task_id)
    schema = None
    if output_format is not None:
        schema = validate_output_format(output_format)
        prompt += (
            "\n\nReturn only a JSON object matching this schema, with no Markdown or surrounding text: "
            + json.dumps(schema, separators=(",", ":"))
        )
    # Read once as the turn starts: its command, environment and config all follow the clock as it is now.
    armed = clock_armed()
    config = build_config(model, mcp_servers, provider_headers(os.environ, attribution), role, skills_dir, os.environ,
                          web_tools=web_tools, armed=armed, builtin_tools=builtin_tools,
                          native_transports=native_transports, context_window=context_window,
                          compaction_threshold=compaction_threshold)
    if native_transports:
        effort = turn_effort(model, effort, config["providers"][PROVIDER]["transport"])
    # Claude through Anthropic's Messages API keeps its signed thinking only on a host Hermes takes as a Claude platform;
    # Hermes' native Gemini client serves only an endpoint it takes as Gemini's own API.
    provider = config["providers"][PROVIDER]
    claude_proxy_host = urlparse(provider["api"]).hostname if provider["transport"] == "anthropic_messages" else None
    gemini_proxy_base = provider["api"] if provider["api"].endswith("/gemini/v1beta") else None
    # To its end even for a cancelled turn: a snapshot may archive the profile as soon as the turn lets go.
    home = await in_thread_to_its_end(prepare_profile, context_id, config, system_prompt)

    with tempfile.TemporaryDirectory(prefix="hermes-turn-") as scratch:
        prompt_file, usage_file = Path(scratch) / "prompt.txt", Path(scratch) / "usage.json"
        prompt_file.write_text(prompt)
        args = ["agentenv", "turn", "--prompt-file", str(prompt_file), "--provider", PROVIDER,
                "--model", model, "--usage-file", str(usage_file)]
        if session_id:
            args += ["--resume", session_id]
        if effort:
            args += ["--reasoning", effort]
        cmd = cli_command(args, armed=armed)
        logger.info(f"Running hermes (session={session_id}, model={model}, effort={effort}, ctx={context_id[:12]}, "
                    f"mcp={list((mcp_servers or {}).keys())}, env_clock={armed})")
        if attribution:
            logger.info(f"hermes attribution headers: {attribution}")

        read_end, write_end = os.pipe()
        try:
            proc = await _started(asyncio.create_subprocess_exec(
                *cmd,
                stdin=asyncio.subprocess.DEVNULL,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
                cwd=workspace,
                env=cli_env(os.environ, home, events_fd=write_end, mcp_servers=mcp_servers, record_media=record_media,
                            armed=armed, claude_proxy_host=claude_proxy_host,
                            claude_binding=claude_passthrough(provider),
                            gemini_proxy_base=gemini_proxy_base, mcp_files=native_transports,
                            file_times=armed and native_transports),
                pass_fds=(write_end,),
                start_new_session=True,
            ))
        except BaseException:
            os.close(read_end)
            raise
        finally:
            os.close(write_end)
        _RUNNING.add(proc)
        events = os.fdopen(read_end, "rb", buffering=0)
        parser = _EventParser(event_callback)
        try:
            stdout, stderr = await asyncio.wait_for(_run_turn(proc, events, parser.on_line), timeout=timeout_s)
        except asyncio.CancelledError:
            _kill_cli(proc)
            await _reap(proc)
            raise
        except asyncio.TimeoutError:
            _kill_cli(proc)
            await _reap(proc)
            return HermesResult(response="", tool_call_count=parser.tool_call_count, session_id=parser.session_id,
                                trajectory=parser.trajectory, error=f"hermes timed out after {timeout_s}s",
                                killed_calls=parser.all_calls)
        except Exception:
            # A failure while reading, such as an event_callback that raises, must not leave the turn running.
            _kill_cli(proc)
            await _reap(proc)
            raise
        finally:
            _RUNNING.discard(proc)
            events.close()
        usage = _read_usage(usage_file)

    result = parser.result(stdout, stderr, proc.returncode, usage)
    if schema is not None and result.error is None:
        try:
            structured_output = json.loads(result.response)
            Draft202012Validator(schema).validate(structured_output)
        except (json.JSONDecodeError, ValidationError) as exc:
            result.error = f"Hermes returned a response that does not match output_format: {exc}"
            result.error_code = "invalid_output_format"
        else:
            result.structured_output = structured_output
    return result


def _read_usage(path: Path) -> dict:
    try:
        usage = json.loads(path.read_text())
    except (OSError, ValueError):
        return {}
    return usage if isinstance(usage, dict) else {}


async def _run_turn(proc, events, on_line: Callable[[str], None]) -> tuple[bytes, bytes]:
    """Read the event pipe line by line as the turn writes it, and the process's stdout and stderr, until it exits.
    The pipe is read on past the exit only briefly: a process the turn left behind may still hold it open."""
    loop = asyncio.get_running_loop()
    reader = asyncio.StreamReader(limit=2**30)
    transport, _ = await loop.connect_read_pipe(lambda: asyncio.StreamReaderProtocol(reader), events)

    async def events() -> None:
        while line := await reader.readline():
            on_line(line.decode(errors="replace"))

    reading = asyncio.create_task(events())
    try:
        stdout, stderr = await proc.communicate()
        with contextlib.suppress(asyncio.TimeoutError):
            await asyncio.wait_for(asyncio.shield(reading), _EVENTS_DRAIN_S)
        if reading.done():
            reading.result()
        return stdout, stderr
    finally:
        reading.cancel()
        with contextlib.suppress(asyncio.CancelledError, Exception):
            await reading
        transport.close()


class _EventParser:
    """Parse the plugin's JSON event lines one at a time.

    Every event carries its hook's name as ``type``. ``pre_tool_call`` events are the turn's tool calls,
    ``post_llm_call`` carries the final answer, and the turn's events' ``session_id`` is the session: the turn is the
    one whose ``turn_id`` the first model call carries, as the turn calls the model before it can delegate, and another
    turn's events are a delegate_task child's, whose model calls are counted apart, and so are the auxiliary calls of
    a session not the turn's. The whole event list is the trajectory, and each event is handed to ``event_callback``
    as it is parsed.
    """

    def __init__(self, event_callback: Callable[[dict], None] | None = None) -> None:
        self._event_callback = event_callback
        self.trajectory: list[dict] = []
        self.tool_calls: set[str] = set()
        self.session_id: str | None = None
        self.final: str | None = None
        self.errors: list[str] = []
        self.error_code: str | None = None
        self.turn_id: str | None = None
        self.all_calls = CallCounts()
        self.side_calls = CallCounts()

    @property
    def tool_call_count(self) -> int:
        return len(self.tool_calls)

    def on_line(self, line: str) -> None:
        line = line.strip()
        if not line:
            return
        try:
            event = json.loads(line)
        except json.JSONDecodeError:
            logger.debug(f"hermes emitted a non-JSON event line: {line[:200]}")
            return
        if not isinstance(event, dict):
            return
        self.trajectory.append(event)
        kind = event.get("type")
        if self.turn_id is None and kind in ("post_api_request", "api_request_error") and event.get("turn_id"):
            self.turn_id = event["turn_id"]
        theirs = self.turn_id is not None and event.get("turn_id") != self.turn_id
        if isinstance(event.get("session_id"), str) and event["session_id"] and not theirs:
            self.session_id = event["session_id"]
        if kind == "post_api_request":
            self.all_calls.add(event.get("usage"), event.get("model"))
            if theirs:
                self.side_calls.add(event.get("usage"), event.get("model"))
        elif kind == "post_auxiliary_call" and not event.get("error"):
            self.all_calls.add(event.get("usage"), event.get("model"))
            # Hermes bills an auxiliary call to the session it ran in, so the usage file counts the turn's own.
            if self.turn_id is not None and event.get("session_id") not in (None, "", self.session_id):
                self.side_calls.add(event.get("usage"), event.get("model"))
        if kind == "pre_tool_call":
            self.tool_calls.add(str(event.get("tool_call_id") or f"tool-{len(self.tool_calls)}"))
        elif kind == "post_llm_call" and isinstance(event.get("assistant_response"), str):
            self.final = event["assistant_response"]
        elif kind == "api_request_error":
            message = str(event.get("error") or event.get("reason") or "model request failed")
            if message not in self.errors:
                self.errors.append(message)
            if event.get("status_code") is not None:
                self.error_code = str(event["status_code"])
        if self._event_callback is not None:
            self._event_callback(event)

    def result(self, stdout: bytes, stderr: bytes, returncode: int | None, usage: dict) -> HermesResult:
        session_id = usage.get("session_id") or self.session_id
        response = (self.final if self.final is not None else stdout.decode(errors="replace")).strip()
        failed = returncode != 0 or usage.get("failed") or (usage and usage.get("completed") is False)
        err: str | None = None
        if failed:
            stderr_text = stderr.decode(errors="replace").strip()
            err = ("\n".join(self.errors) or usage.get("failure") or stderr_text
                   or (f"hermes stopped without completing the turn ({usage['turn_exit_reason']})"
                       if usage.get("turn_exit_reason") else f"hermes exited with code {returncode}")
                   )[:ERROR_MESSAGE_LIMIT]
            logger.error(f"hermes turn failed: {err}")
        return HermesResult(
            response=response,
            tool_call_count=self.tool_call_count,
            session_id=session_id,
            trajectory=self.trajectory,
            error=err,
            error_code=self.error_code if err else None,
            usage=usage,
            side_calls=self.side_calls if self.side_calls.calls else None,
        )


# The Hermes commit checked to take a providers entry's ``api_key`` (build_config), which stands in for the ``key_env``
# that would put the key in Hermes' environment.
API_KEY_CONFIG_COMMIT = "bf0203a794a07aac3ff764972ab9087baa4e4f4e"


# The toolsets that reach the web, which agent.disabled_toolsets turns off.
_WEB_TOOLSETS = ("web", "search", "browser", "x_search")


# The Hermes commit whose one-shot runner was checked to drop _WEB_TOOLSETS' tools named in agent.disabled_toolsets.
WEB_TOOLSETS_COMMIT = "bf0203a794a07aac3ff764972ab9087baa4e4f4e"

# Hermes' own tools a task's builtin_tools can select: every tool a one-shot turn gets (the `hermes-cli` toolset's
# core tools) but the web's, which web_tools turns off, so another agent's web tool named in a selection still turns
# Hermes' off through deploy_agent. Each goes by the toolset agent.disabled_toolsets turns off, with that toolset's
# other tools: the shell's two, the file tools, the skills tools and the kanban tools only go together. The MCP tools
# agent-env gives the agent stay with any selection.
_TOOLSETS: dict[str, frozenset[str]] = {
    "terminal": frozenset({"terminal", "process_manage"}),
    "file": frozenset({"read_file", "write_file", "patch", "search_files"}),
    "code_execution": frozenset({"execute_code"}),
    "delegation": frozenset({"delegate_task"}),
    "cronjob": frozenset({"cronjob_manage"}),
    "memory": frozenset({"memory"}),
    "session_search": frozenset({"session_search"}),
    "skills": frozenset({"skills_list", "skill_view", "skill_manage"}),
    "todo": frozenset({"todo_list"}),
    "clarify": frozenset({"clarify"}),
    "vision": frozenset({"vision_analyze"}),
    "image_gen": frozenset({"image_generate"}),
    "tts": frozenset({"text_to_speech"}),
    "computer_use": frozenset({"computer_use"}),
    "connections": frozenset({"manage_connections"}),
    "kanban": frozenset({"kanban_show", "kanban_list", "kanban_complete", "kanban_block", "kanban_request_review",
                         "kanban_request_changes", "kanban_heartbeat", "kanban_comment", "kanban_create", "kanban_link",
                         "kanban_unblock", "kanban_attach", "kanban_attach_url", "kanban_attachments"}),
}
HermesTool = Literal[
    "clarify", "computer_use", "cronjob_manage", "delegate_task", "execute_code", "image_generate", "kanban_attach",
    "kanban_attach_url", "kanban_attachments", "kanban_block", "kanban_comment", "kanban_complete", "kanban_create",
    "kanban_heartbeat", "kanban_link", "kanban_list", "kanban_request_changes", "kanban_request_review", "kanban_show",
    "kanban_unblock", "manage_connections", "memory", "patch", "process_manage", "read_file", "search_files",
    "session_search", "skill_manage", "skill_view", "skills_list", "terminal", "text_to_speech", "todo_list",
    "vision_analyze", "write_file"]
# The Hermes commit whose toolsets (toolsets.py) _TOOLSETS and HermesTool were read from.
TOOLSETS_COMMIT = "bf0203a794a07aac3ff764972ab9087baa4e4f4e"


class HermesTools(BuiltinTools[HermesTool]):
    """The protocol's ``BuiltinTools[HermesTool]``, so the card's schema is the protocol's, with one more check: a list
    names all the tools of a toolset or none of them."""

    @model_validator(mode="after")
    def _whole_toolsets(self) -> HermesTools:
        named = set(self.only if self.only is not None else [] if self.disable == "*" else self.disable)
        for tools in _TOOLSETS.values():
            if named & tools and not tools <= named:
                raise ValueError(f"hermes turns {', '.join(sorted(tools))} on and off together: name all or none")
        return self


def disabled_toolsets(builtin_tools: HermesTools | None, *, web_tools: bool) -> list[str]:
    """The toolsets agent.disabled_toolsets names: those of the tools a selection doesn't keep, the web's too for
    ``"*"`` and ``only`` (which keep no web tool) or when ``web_tools`` is False; none without either."""
    off: list[str] = []
    if builtin_tools is None:
        pass
    elif builtin_tools.only is not None:
        off = [name for name, tools in _TOOLSETS.items() if not tools <= set(builtin_tools.only)]
    elif builtin_tools.disable == "*":
        off = list(_TOOLSETS)
    else:
        off = [name for name, tools in _TOOLSETS.items() if tools <= set(builtin_tools.disable)]
    if not web_tools or (builtin_tools is not None and (builtin_tools.only is not None or builtin_tools.disable == "*")):
        off += _WEB_TOOLSETS
    return off
