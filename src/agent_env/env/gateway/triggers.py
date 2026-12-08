"""Typed Action/State trigger engine (urn:agentenv:triggers/v1) hosted on the gateway:
post-call detection on watched-role traffic, async fail-open firing, additive fail-loud registration."""
from __future__ import annotations

import asyncio
import bisect
import contextlib
import copy
import hashlib
import itertools
import json
import logging
import math
import random
import re
import secrets
import uuid
from collections import deque
from datetime import datetime, time, timedelta, timezone, tzinfo
from time import monotonic as _monotonic
from typing import Any
from zoneinfo import ZoneInfo

import httpx
import regex
from mcp.types import CallToolResult, TextContent

from .clock import ClockError, _advance, _iso, _parse_duration, _parse_rfc3339, _zone
from .notifications import validate_channel, validate_recipient
from .caller import Caller
from .constants import DEFAULT_ROLE, TRIGGER_IN_FLIGHT_STATUSES, TRIGGER_STATUSES

logger = logging.getLogger(__name__)

_PREDICATE_KEYS = ("regex", "equals", "exists")
# A predicate's regex is matched against text the agent or an env server chose, on the event loop every caller shares,
# so each match is bounded: a pattern and the text it reads are capped, and a match that runs out of time matches nothing.
_MAX_REGEX_LENGTH = 4_096
_MAX_REGEX_SUBJECT = 1_000_000
_REGEX_TIMEOUT_S = 0.1
_WHEN_TYPES = ("action", "state", "time", "website")
# The provoking-call roots each when.type's templates and `where` read; a website response streams through unread.
_CTX_ROOTS = {"action": ("args", "result"), "website": ("args",)}
# RFC 9110's safe methods: a request using one asks for no change, so it prompts no state re-evaluation.
_SAFE_METHODS = frozenset({"GET", "HEAD", "OPTIONS", "TRACE"})
_ACTION_TYPES = ("nl", "tool", "permission", "notify", "server_config")
_TERMINAL_A2A_STATES = ("completed", "failed", "canceled", "rejected")
# Bounds the per-evaluation catch-up burst; the backlog drains on later evaluations.
_MAX_CATCHUP = 1000
# Head + tail of the firing log kept in memory; the driver fires for the gateway's whole life.
_EVENTS_HEAD = 1000
_EVENTS_TAIL = 9000
# Schedule keys state() echoes; excludes the unbounded `check`/`where`.
_WHEN_SUMMARY_KEYS = ("type", "tool", "app", "method", "path", "status", "roles", "repeat", "at", "after", "offset",
                      "every", "count", "until", "seed")
# Placeholder roots reading the provoking call; a bare name is a check-pipeline binding.
_CTX_PREFIXES = ("args", "result")
# Where a barrier waits; a further wait point is a new value here, not a new top-level field.
_BARRIER_AT = ("provoking_call",)
_BARRIER_KEYS = ("at", "timeout_seconds")
_DROP = object()  # an unresolved `${x?}` used as a whole value: drop the key / element
# Real seconds between re-reads of the clock while waiting out virtual time, so a change made other than through the
# gateway's clock routes (which wake the waits: clock_changed) is followed.
_VIRTUAL_RECHECK_S = 5.0
# The clock's resolution: virtual times are microseconds.
_VIRTUAL_RESOLUTION_S = 1e-6
# Real seconds between looks at the work a fixed-mode hold waits for (Gateway._settle_world), to see a fire start
# waiting on a later task time.
_SETTLE_POLL_S = 0.02
# Seconds an executor call waits to connect, and for a task poll's answer.
_EXECUTOR_HTTP_TIMEOUT_S = 30.0
# How much longer a call past its time limit is still read, for the usage its reply reports, in seconds.
_LATE_REPLY_S = 600.0
# An allowlist, not a size bound: identifier/metadata keys only, since bodies and addresses are PII.
_ECHO_KEYS = frozenset({
    "action", "createdTime", "fileName", "kind", "mimeType", "modifiedTime", "name", "role",
    "title", "type",
})
_ECHO_ID_RE = re.compile(r"(?:^id|Id|_id)$")  # id, fileId, documentId, email_id, …
_ECHO_VALUE_MAX = 200  # chars; an allowlisted scalar longer than this is a payload wearing an id's name
_ECHO_DIGEST_CHARS = 16
_ECHO_ARGS_MAX_CHARS = 4096  # JSON chars; a provoking call's echo past this is recorded as its args' shape alone
_ECHO_ARGS_MAX_VALUES = 256  # a provoking call's args holding more values are shaped without building their echo

# Firing-log event vocabulary (the GET /triggers/state contract); _emit rejects anything not here.
# `provoking` is {tool, role, args} for a tool call, {source: "website", app, method, path, status, role}
# for a website request, or {source: "clock"} for a time trigger.
_EVENT_KINDS = frozenset({
    "added", "removed",               # registration lifecycle
    "detected",                       # a trigger's condition matched
    "anchored",                       # an event-anchored time-trigger's mark was stamped
    "reanchored",                     # a clock re-arm dropped a time-trigger's old-axis mark/backlog
    "action_ok", "action_failed",     # one fire-action within a trigger
    "verify_ok", "verify_failed",     # typed acceptance of an action
    "fired", "failed", "eval_error",  # per trigger; `failed` re-arms an action/state trigger, retires a time one
    "delayed", "deferred",            # an action waited out its delay / its executor's working hours
    "cancelled",                      # a deadline's `unless` call came before it was due
})
# Trigger-level failures; the per-action kinds are details of one of these, so this counts once per failure.
_FAILURE_KINDS = ("failed", "eval_error")
_VAR_RE = re.compile(r"\$\{([\w.\[\]*]+\??)\}")
# The strict pattern is both finder and resolver, so a shape it cannot parse would be sent verbatim.
_VAR_LOOSE_RE = re.compile(r"\$\{[^{}]*\}?")


class TriggerError(ValueError):
    """Registration validation failure (surfaced as HTTP 400)."""


class TemplateError(LookupError):
    """A `${args.*}` / `${result.*}` placeholder had no value in the provoking call (fires as action_failed)."""


def _time_mark_spec(value: Any) -> tuple[str, Any]:
    """('abs', datetime) for an RFC3339 stamp, or ('rel', timedelta) for a t0-relative duration."""
    if isinstance(value, str) and value.startswith("P"):
        return ("rel", _parse_duration(value))
    return ("abs", _parse_rfc3339(value))


def _dur_or_400(value: Any, where: str) -> timedelta:
    try:
        return _parse_duration(value)
    except ClockError as e:
        raise TriggerError(f"{where}: {e}")


def _mark_or_400(value: Any, where: str) -> tuple[str, Any]:
    try:
        return _time_mark_spec(value)
    except ClockError as e:
        raise TriggerError(f"{where}: {e}")


def _make_rng(spec: dict) -> random.Random | None:
    """A per-trigger seeded RNG for a stochastic time-trigger, else None."""
    when = spec["when"]
    if when["type"] == "time" and isinstance(when.get("every"), dict):
        return random.Random(when["seed"])
    return None


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _as_text(value: Any) -> str:
    if isinstance(value, str):
        return value
    return json.dumps(value, default=str)


def _eval_predicate(pred: dict, value: Any) -> bool:
    if "regex" in pred:
        try:
            return regex.search(pred["regex"], _as_text(value)[:_MAX_REGEX_SUBJECT], timeout=_REGEX_TIMEOUT_S) is not None
        except TimeoutError:
            logger.warning(f"trigger regex {pred['regex'][:80]!r} ran past {_REGEX_TIMEOUT_S}s; it matches nothing")
            return False
    if "equals" in pred:
        return value == pred["equals"]
    non_empty = value is not None and value != "" and value != []
    return non_empty == pred["exists"]


def _apply_path(data: Any, path: str) -> Any:
    """Dot path with [n] indices and a trailing [*] meaning 'the list itself'."""
    current = data
    for segment in path.split("."):
        m = re.fullmatch(r"(\w+)((?:\[(?:\d+|\*)\])*)", segment)
        if m is None:
            raise TriggerError(f"invalid extract path segment {segment!r}")
        key, indices = m.group(1), m.group(2)
        if not isinstance(current, dict) or key not in current:
            return None
        current = current[key]
        for idx in re.findall(r"\[(\d+|\*)\]", indices):
            if idx == "*":
                continue
            if not isinstance(current, list) or int(idx) >= len(current):
                return None
            current = current[int(idx)]
    return current


def _apply_extract(extract: Any, data: Any, raw_text: str) -> Any:
    if extract is None:
        return raw_text
    if isinstance(extract, str):
        return _apply_path(data, extract)
    items = _apply_path(data, extract["path"])
    if not isinstance(items, list):
        return None
    for item in items:
        if not isinstance(item, dict):
            continue
        match = extract.get("match", {})
        if all(_eval_predicate(pred, item.get(field)) for field, pred in match.items()):
            return item.get(extract["take"]) if extract.get("take") else item
    return None


def _result_data(result: Any) -> Any:
    """A CallToolResult's text parsed as JSON (dict / list / scalar), the raw text when it is not JSON, or None."""
    content = getattr(result, "content", None)
    if not content:
        return None
    text = "\n".join(c.text for c in content if getattr(c, "type", None) == "text")
    if not text:
        return None
    try:
        return json.loads(text)
    except (ValueError, TypeError):
        return text


def _ctx_path(name: str) -> tuple[str | None, str]:
    """The `args`/`result` root a placeholder or `where` key addresses and the path beneath it;
    `(None, "")` for a check-pipeline binding name. Pass a name with any trailing `?` removed —
    the optional marker belongs to placeholders, not to `where` keys."""
    head, _, path = name.partition(".")
    return (head, path) if head in _CTX_PREFIXES else (None, "")


def _ctx_lookup(name: str, bindings: dict, ctx: dict | None) -> tuple[bool, Any]:
    """(found, value) for a placeholder name: check-pipeline bindings win; `args` / `result` roots (with an
    optional dotted path) read the provoking call's arguments / parsed result."""
    name = name.rstrip("?")
    if name in bindings:
        return True, bindings[name]
    root_name, path = _ctx_path(name)
    if root_name is None or ctx is None:
        return False, None
    root = ctx.get(root_name)
    if not path:
        return root is not None, root
    value = _apply_path(root, path) if isinstance(root, dict) else None
    return value is not None, value


def _resolve(name: str, literal: str, bindings: dict, ctx: dict | None) -> tuple[bool, Any]:
    """(found, value) for one placeholder. An unresolved required `args.*` / `result.*` is fail-loud —
    the target tool must never receive the literal `${...}` text."""
    found, value = _ctx_lookup(name, bindings, ctx)
    if not found and not name.endswith("?") and _ctx_path(name.rstrip("?"))[0] is not None:
        raise TemplateError(f"unresolved placeholder {literal}")
    return found, value


def _is_ctx_attempt(token: str) -> bool:
    """Whether placeholder-shaped text is reaching for the provoking call, whitespace aside.

    For nl instructions, which are never templated: `${result.x}` there can only be an author
    expecting substitution, while `${HOME}` is ordinary prose. All whitespace is removed before the
    root is read, so `${result .x}` is recognised as the attempt it is rather than mistaken for a
    shell variable -- the strict pattern would not resolve it either, so it must not register."""
    compact = re.sub(r"\s+", "", token)
    return any(compact.startswith(f"${{{root}.") for root in _CTX_PREFIXES)


def _template(args: Any, bindings: dict, ctx: dict | None = None) -> Any:
    """Substitute `${...}` placeholders recursively through dicts and lists. A string that is exactly one
    placeholder resolves to the raw value; an embedded one stringifies. Unresolved: a required
    `args.*` / `result.*` raises, a bare name stays literal, an optional whole value is dropped."""
    def sub(value: Any) -> Any:
        # Dropping the key rather than sending null is what lets the target tool apply its own default.
        if isinstance(value, dict):
            return {k: r for k, v in value.items() if (r := sub(v)) is not _DROP}
        if isinstance(value, list):
            return [r for v in value if (r := sub(v)) is not _DROP]
        if not isinstance(value, str):
            return value
        whole = _VAR_RE.fullmatch(value)
        if whole is not None:
            name = whole.group(1)
            found, resolved = _resolve(name, value, bindings, ctx)
            if not found:
                return _DROP if name.endswith("?") else value
            return resolved if _ctx_path(name.rstrip("?"))[0] else str(resolved)

        def repl(m: re.Match) -> str:
            found, resolved = _resolve(m.group(1), m.group(0), bindings, ctx)
            if not found:
                return "" if m.group(1).endswith("?") else m.group(0)
            return resolved if isinstance(resolved, str) else json.dumps(resolved, default=str)
        return _VAR_RE.sub(repl, value)

    out = sub(args)
    return args if out is _DROP else out  # a whole-value drop has nowhere to go at the top level


def _where_value(ctx: dict, field: str) -> Any:
    """The value a `where` key names: `result.<path>` / `args.<path>` via _apply_path, a bare key is a
    top-level argument (the v1 behaviour)."""
    root_name, path = _ctx_path(field)
    if root_name is not None and path:
        root = ctx.get(root_name)
        return _apply_path(root, path) if isinstance(root, dict) else None
    args = ctx.get("args")
    return args.get(field) if isinstance(args, dict) else None


def _echoable(key: str) -> bool:
    return key in _ECHO_KEYS or _ECHO_ID_RE.search(key) is not None


def _shape(value: Any) -> dict:
    """What a redacted value was, without any of what it said."""
    shape: dict[str, Any] = {"type": type(value).__name__}
    if isinstance(value, (str, bytes, list, dict)):
        shape["len"] = len(value)
    return {"redacted": shape}


def _echo_args(value: Any, key: str | None = None) -> Any:
    """Trajectory-safe projection of a mirror's resolved args.

    Allowlisted identifier/metadata scalars pass through so a grader can see *which* object the
    mirror wrote; every other value becomes a `{"redacted": {...}}` shape descriptor. Structure is
    preserved either way, so the arg *names* a mirror sent stay reviewable — it is only the values
    that are withheld. Keys are matched at every depth, so a nested `{"file": {"content": ...}}`
    is redacted just like a top-level one.
    """
    if isinstance(value, dict):
        return {k: _echo_args(v, k) for k, v in value.items()}
    if isinstance(value, list):
        return [_echo_args(v, key) for v in value]
    if key is not None and _echoable(key) and isinstance(value, (str, int, float, bool, type(None))):
        # A bool is an int subclass; both are unconditionally safe. Only a str can hide a payload.
        if isinstance(value, str) and len(value) > _ECHO_VALUE_MAX:
            return _shape(value)
        return value
    return _shape(value)


def _echo_call_args(arguments: dict) -> Any:
    """A provoking call's args as its events carry them: `_echo_args`, or only their shape when that echo is too large."""
    if _holds_more_than(arguments, _ECHO_ARGS_MAX_VALUES):
        return _shape(arguments)
    echo = _echo_args(arguments)
    return echo if len(json.dumps(echo)) <= _ECHO_ARGS_MAX_CHARS else _shape(arguments)


def _holds_more_than(value: Any, limit: int) -> bool:
    """Whether ``value`` nests more than ``limit`` values, counting no further than ``limit``."""
    pending, count = [value], 1
    while pending:
        node = pending.pop()
        children = node.values() if isinstance(node, dict) else node if isinstance(node, list) else ()
        count += len(children)
        if count > limit:
            return True
        pending.extend(children)
    return False


def _strings(value: Any) -> list[str]:
    """Every string anywhere in an args structure, so the two placeholder scans share one walk."""
    if isinstance(value, dict):
        return [t for v in value.values() for t in _strings(v)]
    if isinstance(value, list):
        return [t for v in value for t in _strings(v)]
    return [value] if isinstance(value, str) else []


def _placeholders(value: Any) -> list[str]:
    return [n for text in _strings(value) for n in _VAR_RE.findall(text)]


def _inert_placeholders(value: Any) -> list[str]:
    """Placeholder-shaped text the templater will not act on, so the tool would receive it verbatim."""
    return [m for text in _strings(value) for m in _VAR_LOOSE_RE.findall(text)
            if _VAR_RE.fullmatch(m) is None]


def _validate_path(path: str, where: str) -> None:
    for segment in path.split("."):
        if re.fullmatch(r"\w+((?:\[(?:\d+|\*)\])*)", segment) is None:
            raise TriggerError(f"{where}: invalid path segment {segment!r} in {path!r}")


def _validate_placeholders(value: Any, where: str, roots: tuple[str, ...]) -> None:
    """Fail-loud at registration: `${args.*}` / `${result.*}` only on triggers that carry a provoking call
    (`roots`), any other placeholder must be a bare check-binding name. A shape the templater
    cannot parse is rejected first, or it would reach the tool as literal text."""
    inert = _inert_placeholders(value)
    if inert:
        raise TriggerError(f"{where}: {inert[0]!r} is not a placeholder the engine can resolve; "
                           f"expected ${{args.<path>}}, ${{result.<path>}} or ${{<check binding>}}")
    for name in _placeholders(value):
        name = name.rstrip("?")
        root_name, path = _ctx_path(name)
        if root_name is None:
            if re.fullmatch(r"\w+", name) is None:
                raise TriggerError(f"{where}: placeholder ${{{name}}} must be a check binding name or an args./result. path")
        elif not roots:
            raise TriggerError(f"{where}: ${{{name}}} needs a provoking tool call; only action triggers carry args/result "
                               "(website triggers carry args)")
        elif root_name not in roots:
            raise TriggerError(f"{where}: ${{{name}}} reads a result; a website request carries args, not a result")
        elif path:
            _validate_path(path, where)
        elif "." in name:
            raise TriggerError(f"{where}: placeholder ${{{name}}} has an empty path")


def _check_tools(check: dict) -> list[str]:
    return [step["tool"] for step in check["steps"]]


def _validate_predicate(pred: Any, where: str) -> None:
    if not isinstance(pred, dict) or sum(k in pred for k in _PREDICATE_KEYS) != 1:
        raise TriggerError(f"{where}: predicate must have exactly one of {_PREDICATE_KEYS}")
    if "regex" in pred:
        if not isinstance(pred["regex"], str) or len(pred["regex"]) > _MAX_REGEX_LENGTH:
            raise TriggerError(f"{where}: regex must be a string of at most {_MAX_REGEX_LENGTH} characters")
        try:
            regex.compile(pred["regex"])
        except regex.error as e:
            raise TriggerError(f"{where}: invalid regex: {e}")
    if "exists" in pred and not isinstance(pred["exists"], bool):
        raise TriggerError(f"{where}: exists must be a boolean")


def _validate_check(check: Any, where: str) -> dict:
    if not isinstance(check, dict):
        raise TriggerError(f"{where}: check must be an object")
    steps = check.get("steps", [check] if "tool" in check else None)
    if not isinstance(steps, list) or not steps:
        raise TriggerError(f"{where}: check needs 'steps' or a single-step tool/predicate form")
    for i, step in enumerate(steps):
        w = f"{where}.steps[{i}]"
        if not isinstance(step.get("tool"), str) or not step["tool"]:
            raise TriggerError(f"{w}: tool must be a non-empty string")
        if not isinstance(step.get("args", {}), dict):
            raise TriggerError(f"{w}: args must be an object")
        extract = step.get("extract")
        if extract is not None and not isinstance(extract, str):
            if not isinstance(extract, dict) or "path" not in extract:
                raise TriggerError(f"{w}: extract must be a dot-path string or {{path, match, take}}")
            for field, pred in extract.get("match", {}).items():
                _validate_predicate(pred, f"{w}.extract.match.{field}")
        if "predicate" in step:
            _validate_predicate(step["predicate"], f"{w}.predicate")
    if "predicate" not in steps[-1]:
        raise TriggerError(f"{where}: the last check step must carry a predicate")
    return {"steps": steps}



async def _task_status(client: httpx.AsyncClient, url: str, task_id: str) -> dict:
    """An executor's A2A task's status, polled with ``tasks/get``."""
    poll = await client.post(url, json={"jsonrpc": "2.0", "id": str(uuid.uuid4()), "method": "tasks/get",
                                        "params": {"id": task_id}})
    poll.raise_for_status()
    return (poll.json().get("result") or {}).get("status") or {}


class TriggerEngine:
    def __init__(self, gateway):
        self._gw = gateway
        self._executors: dict[str | None, dict] = {}  # `executor` under None, `executors` by name
        self._in_flight: dict[str, list[dict]] = {}  # executor role -> the fires it is realizing: cause and calls made
        self._watch_roles: set[str] = set()
        self._config_set = False
        self._triggers: dict[str, dict] = {}
        self._events: list[dict] = []                                  # head of the firing log
        self._events_tail: deque[dict] = deque(maxlen=_EVENTS_TAIL)    # most-recent window
        self._seq = 0
        self._tasks: set[asyncio.Task] = set()
        self._readonly_tools: set[str] | None = None
        self._has_time_triggers = False
        self._driver_task: asyncio.Task | None = None
        self._driver_interval = 1.0  # real seconds between autonomous time-trigger polls
        self._time_trigger_gate = asyncio.Event()  # parks the driver while no time-trigger is armed
        self._clock_moved = asyncio.Event()  # set, and replaced, when the clock changes under waiting actions
        # Opt-in settings (`config`), off by default so a registration behaves as it always has.
        self._concurrent_fires = False  # a contact-reply trigger's repeat fires run side by side instead of queueing
        # One turn at a time per executor conversation (its URL and context id): fires of one trigger running side by
        # side would otherwise resume the same session at once.
        self._executor_locks: dict[tuple[str, str], asyncio.Lock] = {}
        # Every call made to an executor, with the usage it reported (`usage`), under this engine's own id and a
        # version every change to the list raises.
        self._executor_usage: list[dict] = []
        self._usage_boot = secrets.token_hex(6)
        self._usage_version = 0
        # Each call's exchange with its executor still being read, past its time limit included, which a `clear` leaves
        # to finish.
        self._exchanges: set[asyncio.Task] = set()

    def register(self, body: Any) -> dict:
        """Additively add each trigger by id (idempotent upsert; conflicting id or bad shape -> 400); watch_roles and
        executor are set once, and each named executor once per name."""
        if not isinstance(body, dict):
            raise TriggerError("body must be a JSON object")
        watch_roles = self._resolve_watch_roles(body)
        executors = self._resolve_executors(body, watch_roles)
        triggers = body.get("triggers")
        if not isinstance(triggers, list):
            raise TriggerError("triggers must be a list")
        known = self._known_tools()
        batch_order: list[str] = []
        to_add: list[tuple[str, dict]] = []
        for raw in triggers:
            if not isinstance(raw, dict):
                raise TriggerError("every trigger needs a non-empty string id")
            spec = copy.deepcopy(raw)  # validation normalizes in place; never mutate the caller's dict
            tid = spec.get("id")
            if tid is None:
                tid = f"trg_{uuid.uuid4().hex[:12]}"
                spec["id"] = tid
            if not isinstance(tid, str) or not tid:
                raise TriggerError("every trigger needs a non-empty string id")
            if tid in batch_order:
                raise TriggerError(f"trigger '{tid}': duplicate id")
            batch_order.append(tid)
            spec = self._normalize_trigger(spec, executors)
            if known is not None:
                self._check_tools_known(spec, known)
            existing = self._triggers.get(tid)
            if existing is not None:
                if existing["spec"] != spec:
                    raise TriggerError(f"trigger '{tid}': already registered with a different spec — remove it first or use a new id")
                continue  # identical re-add: no-op (a fired trigger stays fired)
            to_add.append((tid, spec))
        self._readonly_tools = None
        self._watch_roles = watch_roles
        self._executors = executors
        self._config_set = True
        for tid, spec in to_add:
            # `running` counts its fires in flight, `alongside` holds those run beside the first (concurrent_fires),
            # `waits` each fire waiting out a delay or its executor's hours, `calls` each executor call in progress,
            # `eval_task` the state check under way (`evaluating`), `recheck` the write that asked it to run again.
            self._triggers[tid] = {"spec": spec, "status": "armed", "detected_at": None,
                                   "fired_at": None, "evaluating": False, "eval_task": None, "recheck": None,
                                   "next_mark": None, "resolved": False, "fire_count": 0,
                                   "failure_count": 0, "last_failure_at": None,
                                   "rng": _make_rng(spec), "mark_gen": None,
                                   "pending": deque(), "task": None, "delay_rngs": _delay_rngs(spec),
                                   "attempts": 0, "waiting": False, "running": 0, "alongside": set(),
                                   "waits": {}, "calls": []}
            self._emit("added", tid)
        self._recompute_time_flag()
        return {"ok": True, "added": batch_order, "all": list(self._triggers)}

    def _known_tools(self) -> set[str] | None:
        """Every tool name the gateway can route to, or None before discovery (then unknown tools surface at fire time)."""
        server_tools = getattr(self._gw, "_server_tools", None)
        if not server_tools or not getattr(self._gw, "_tools_discovered", True):
            return None
        known = {tool.name for tools in server_tools.values() for tool in tools}
        mcp = getattr(self._gw, "_mcp", None)
        if mcp is not None:
            known.update(mcp._tool_manager._tools)
        return known

    @staticmethod
    def _check_tools_known(spec: dict, known: set[str]) -> None:
        tid = spec["id"]
        when = spec["when"]
        named: list[tuple[str, str]] = []
        if when["type"] == "action":
            named.append((when["tool"], "when.tool"))
        elif when["type"] == "state":
            named.extend((t, "when.check") for t in _check_tools(when["check"]))
        elif "unless" in when:
            named.append((when["unless"]["tool"], "when.unless.tool"))
        for i, action in enumerate(spec["actions"]):
            if action["type"] == "tool":
                named.append((action["tool"], f"actions[{i}].tool"))
            if "verify" in action:
                named.extend((t, f"actions[{i}].verify") for t in _check_tools(action["verify"]))
        for tool, where in named:
            if tool not in known:
                raise TriggerError(f"trigger '{tid}': {where} names unknown tool {tool!r}")

    def remove(self, body: Any) -> dict:
        """Disarm + delete triggers by id (idempotent: unknown ids are ignored). Removed ids may be re-added."""
        if not isinstance(body, dict):
            raise TriggerError("body must be a JSON object")
        ids = body.get("ids")
        if not isinstance(ids, list) or not all(isinstance(i, str) and i for i in ids):
            raise TriggerError("ids must be a list of non-empty strings")
        removed = []
        for tid in ids:
            trig = self._triggers.pop(tid, None)
            if trig is not None:
                for task in [trig["task"], *trig["alongside"]]:
                    if task is not None:
                        task.cancel()  # a fire waiting out a delay or hours would otherwise still act
                removed.append(tid)
                self._emit("removed", tid)
        self._recompute_time_flag()
        return {"ok": True, "removed": removed}

    def clear(self) -> dict:
        """Full reset — triggers, config, and the event log (setup/testing only; never mid-task). The executor calls
        made so far stay in ``usage``: they were spent."""
        for task in list(self._tasks):
            task.cancel()
        self._tasks.clear()
        self._triggers = {}
        self._events = []
        self._events_tail.clear()
        self._seq = 0
        self._watch_roles = set()
        self._executors = {}
        self._in_flight = {}
        self._config_set = False
        self._readonly_tools = None
        self._concurrent_fires = False
        self._executor_locks = {}
        self._recompute_time_flag()
        return {"ok": True}

    def config(self, body: Any) -> dict:
        """Set the engine's opt-in settings, each off unless the body sets it (an omitted one resets): with
        ``concurrent_fires``, each further call that provokes a repeat trigger already firing starts its own fire at
        once, side by side, instead of queueing behind the one running, when every action of the trigger is a contact's
        reply (``nl``) or a notification (``notify``); any other trigger still queues, since its tool actions may read
        and then write the same rows. A queued fire draws its delay only when its turn comes, and state shows no due
        time for it, so a quick reply queued behind a slow one would wait out the slow one's delay too.
        Fires of one trigger side by side still take turns on its executor conversation (``_executor_turn``).
        ``clear`` resets it."""
        if not isinstance(body, dict):
            raise TriggerError("body must be a JSON object")
        unknown = sorted(set(body) - {"concurrent_fires"})
        if unknown:
            raise TriggerError(f"unknown setting(s) {unknown}; expected concurrent_fires")
        concurrent = body.get("concurrent_fires", False)
        if not isinstance(concurrent, bool):
            raise TriggerError(f"concurrent_fires must be true or false (got {concurrent!r})")
        self._concurrent_fires = concurrent
        return {"ok": True, **self._settings()}

    def _settings(self) -> dict:
        return {"concurrent_fires": self._concurrent_fires}

    def _recompute_time_flag(self) -> None:
        # "firing" counts: a recurrence mid-fire returns to "armed" and still needs the driver.
        self._has_time_triggers = any(
            t["spec"]["when"]["type"] == "time" and t["status"] in ("armed", "firing")
            for t in self._triggers.values())
        if self._has_time_triggers:
            self._time_trigger_gate.set()
        else:
            self._time_trigger_gate.clear()

    def start_driver(self) -> None:
        """Start the background poller (idempotent; requires a running loop). The gateway's process lifespan starts
        it once at startup."""
        if self._driver_task is None or self._driver_task.done():
            self._driver_task = asyncio.get_running_loop().create_task(self._drive_time())

    async def _drive_time(self) -> None:
        """Poll armed time-triggers every _driver_interval real seconds; parks while none are armed."""
        while True:
            try:
                await self._time_trigger_gate.wait()  # park until a time-trigger is armed
                await asyncio.sleep(self._driver_interval)
                if self._has_time_triggers and self._gw._clock.armed:
                    self._eval_time_triggers()
            except asyncio.CancelledError:
                raise
            except Exception:
                logger.exception("clock time-driver tick failed")

    async def stop_driver(self) -> None:
        """Cancel the background poller at process shutdown (idempotent)."""
        task, self._driver_task = self._driver_task, None
        if task is not None:
            task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await task

    async def cancel_scheduled(self) -> None:
        """Cancel the scheduled trigger actions and wait for them to exit. The gateway's process lifespan calls it at
        shutdown, before the child sessions close, so no action outlives them."""
        tasks = list(self._tasks)
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
        self._tasks.clear()

    def _resolve_watch_roles(self, body: dict) -> set[str]:
        raw = body.get("watch_roles")
        if raw is None:
            return self._watch_roles if self._config_set else {"default"}
        if not isinstance(raw, list) or not all(isinstance(r, str) and r for r in raw):
            raise TriggerError("watch_roles must be a list of non-empty strings")
        new = set(raw)
        if self._config_set and new != self._watch_roles:
            raise TriggerError(f"watch_roles {sorted(new)} conflicts with the already-registered {sorted(self._watch_roles)} — clear to change it")
        return new

    def _resolve_executors(self, body: dict, watch_roles: set[str]) -> dict[str | None, dict]:
        """The executors once this register lands: those before, plus the body's `executor` (under None) and
        `executors`, each set once."""
        named = body.get("executors")
        if named is not None and (not isinstance(named, dict) or not all(isinstance(n, str) and n for n in named)):
            raise TriggerError("executors must be an object keyed by non-empty executor names")
        incoming = ({None: body["executor"]} if body.get("executor") is not None else {}) | (named or {})
        merged = dict(self._executors)
        for name, raw in incoming.items():
            normalized = self._normalize_executor(raw, "executor" if name is None else f"executors[{name!r}]",
                                                  watch_roles)
            if merged.get(name, normalized) != normalized:
                raise TriggerError("executor conflicts with the already-registered executor — clear to change it"
                                   if name is None else
                                   f"executor {name!r} conflicts with the already-registered executor of that name — "
                                   "clear to change it")
            merged[name] = normalized
        return merged

    @staticmethod
    def _normalize_executor(raw: Any, where: str, watch_roles: set[str]) -> dict:
        if not isinstance(raw, dict) or not isinstance(raw.get("a2a_url"), str) or not raw["a2a_url"]:
            raise TriggerError(f"{where}.a2a_url must be a non-empty string")
        role = raw.get("role")
        if not isinstance(role, str) or not role:
            raise TriggerError(f"{where}.role must be a non-empty string (the deployed executor's AgentEnv-Role, kept out of watch_roles so its own tool calls never fire triggers)")
        if role in watch_roles:
            raise TriggerError(f"{where}.role {role!r} must not be in watch_roles {sorted(watch_roles)} — the executor's own tool calls would fire triggers (cascade)")
        executor = {"a2a_url": raw["a2a_url"].rstrip("/"),
                    "timeout_seconds": float(raw.get("timeout_seconds", 120)),
                    "role": role}
        if raw.get("hours") is not None:
            executor["hours"] = _normalize_hours(raw["hours"], where)
        return executor

    @staticmethod
    def _normalize_barrier(spec: dict, tid: str, has_ctx: bool) -> None:
        """Validate `barrier` in place. Absent stays absent and the timeout is resolved at wait time,
        so an idempotent re-add still matches even after the gateway default moves."""
        barrier = spec.get("barrier")
        if barrier is None:
            spec.pop("barrier", None)
            return
        w = f"trigger '{tid}': barrier"
        if not isinstance(barrier, dict):
            raise TriggerError(f"{w} must be an object, e.g. {{\"at\": \"provoking_call\"}}")
        unknown = sorted(set(barrier) - set(_BARRIER_KEYS))
        if unknown:
            raise TriggerError(f"{w} has unknown key(s) {unknown}; expected {list(_BARRIER_KEYS)}")
        at = barrier.get("at")
        if at not in _BARRIER_AT:
            raise TriggerError(f"{w}.at must be one of {list(_BARRIER_AT)} (got {at!r})")
        if at == "provoking_call" and not has_ctx:
            raise TriggerError(f"{w}.at 'provoking_call' is only valid on action triggers and website triggers — they "
                               "alone have a provoking call to hold")
        timeout = barrier.get("timeout_seconds")
        if timeout is not None and (isinstance(timeout, bool) or not isinstance(timeout, (int, float))
                                    or not math.isfinite(timeout) or timeout <= 0):
            raise TriggerError(f"{w}.timeout_seconds must be a positive, finite number (got {timeout!r})")

    def _normalize_trigger(self, spec: dict, executors: dict[str | None, dict]) -> dict:
        """Validate + normalize a trigger spec in place (fail-loud); returns it, so pass a copy."""
        tid = spec["id"]
        when = spec.get("when")
        if not isinstance(when, dict) or when.get("type") not in _WHEN_TYPES:
            raise TriggerError(f"trigger '{tid}': when.type must be 'action', 'state', 'time', or 'website'")
        self._normalize_roles(when, tid)
        if when.get("unless") is None:
            when.pop("unless", None)
        if "unless" in when and when["type"] != "time":
            raise TriggerError(f"trigger '{tid}': when.unless is only valid on time triggers")
        roots = _CTX_ROOTS.get(when["type"], ())
        if when["type"] == "action":
            self._normalize_action_when(when, tid)
        elif when["type"] == "website":
            self._normalize_website_when(when, tid)
        elif when["type"] == "state":
            if "repeat" in when:
                raise TriggerError(f"trigger '{tid}': when.repeat is only valid on action triggers and website triggers")
            when["check"] = _validate_check(when.get("check"), f"trigger '{tid}': when.check")
            for j, step in enumerate(when["check"]["steps"]):
                _validate_placeholders(step.get("args", {}), f"trigger '{tid}': when.check.steps[{j}].args", roots)
        else:
            if "repeat" in when:
                raise TriggerError(f"trigger '{tid}': when.repeat is only valid on action triggers and website triggers "
                                   "(time triggers recur via 'every')")
            self._normalize_time_when(when, tid)
        self._normalize_barrier(spec, tid, bool(roots))
        actions = spec.get("actions")
        if not isinstance(actions, list):
            raise TriggerError(f"trigger '{tid}': actions must be a list")
        for i, action in enumerate(actions):
            self._normalize_action(action, f"trigger '{tid}': actions[{i}]", roots, executors)
            target = executors.get(action.get("executor"))
            if action["type"] == "nl" and target is not None and target["role"] in when.get("roles", ()):
                raise TriggerError(f"trigger '{tid}': when.roles includes {target['role']!r}, the role of the executor "
                                   f"actions[{i}] goes to, so each of its replies would provoke it again")
        if spec.get("barrier") and any("delay" in action or (action["type"] == "nl" and "hours" in (
                executors.get(action.get("executor")) or {})) for action in actions):
            raise TriggerError(f"trigger '{tid}': a delayed action, or an nl action whose executor keeps working hours, "
                               f"can't run under a barrier, which holds the provoking call until the actions finish")
        return spec

    @staticmethod
    def _normalize_roles(when: dict, tid: str) -> None:
        if when.get("roles") is None:
            when.pop("roles", None)
            return
        if when["type"] == "time":
            raise TriggerError(f"trigger '{tid}': when.roles is only valid on action and state triggers, and website triggers")
        roles = when["roles"]
        if not isinstance(roles, list) or not roles or not all(isinstance(r, str) and r for r in roles):
            raise TriggerError(f"trigger '{tid}': when.roles must be a non-empty list of non-empty AgentEnv-Roles")

    @staticmethod
    def _normalize_action_when(when: dict, tid: str) -> None:
        """Validate a when.type=='action' spec: the provoking tool, its `where` predicates, `repeat`."""
        if not isinstance(when.get("tool"), str) or not when["tool"]:
            raise TriggerError(f"trigger '{tid}': when.tool must be a non-empty string")
        _normalize_provoked_when(when, tid)

    def _normalize_website_when(self, when: dict, tid: str) -> None:
        """Validate a website `when`: a known app, upper-cased method, the `op` (a route the site's card names),
        `path`/`status` predicates, `where`, `repeat`."""
        w = f"trigger '{tid}'"
        app = when.get("app")
        if not isinstance(app, str) or not app:
            raise TriggerError(f"{w}: when.app must be a non-empty string naming one of the env's websites")
        if app not in self._gw.website_urls:
            raise TriggerError(f"{w}: when.app names unknown website {app!r} (websites: {sorted(self._gw.website_urls)})")
        if when.get("method") is None:
            when.pop("method", None)
        elif not isinstance(when["method"], str) or not when["method"].strip():
            raise TriggerError(f"{w}: when.method must be a non-empty HTTP method, e.g. 'POST'")
        else:
            when["method"] = when["method"].strip().upper()
        if when.get("op") is None:
            when.pop("op", None)
        elif not isinstance(when["op"], str) or not when["op"]:
            raise TriggerError(f"{w}: when.op must be a non-empty string naming one of the website's routes")
        else:
            names = self._gw.website_route_names(app)
            if names is None:
                raise TriggerError(f"{w}: when.op names a route of website {app!r}, whose card the gateway could not "
                                   "read; match its path instead")
            if when["op"] not in names:
                raise TriggerError(f"{w}: when.op names no route of website {app!r} (routes: {sorted(names)})")
        for key in ("path", "status"):
            if when.get(key) is None:
                when.pop(key, None)
            else:
                _validate_predicate(when[key], f"{w}: when.{key}")
        _normalize_provoked_when(when, tid)

    @staticmethod
    def _normalize_action(action: Any, w: str, roots: tuple[str, ...], executors: dict[str | None, dict]) -> None:
        """Validate one fire-action in place, plus its optional `verify` check, `as` role and nl `executor` name."""
        atype = action.get("type") if isinstance(action, dict) else None
        if atype not in _ACTION_TYPES:
            raise TriggerError(f"{w}: type must be one of {_ACTION_TYPES}")
        if "as" in action and atype != "tool":
            raise TriggerError(f"{w}: 'as' is only valid on tool actions")
        if "executor" in action and atype != "nl":
            raise TriggerError(f"{w}: 'executor' is only valid on nl actions")
        if "verify" in action and atype in ("notify", "server_config"):
            raise TriggerError(f"{w}: a {atype} action has nothing to verify")
        if "to" in action and atype != "notify":
            raise TriggerError(f"{w}: 'to' is only valid on notify actions")
        if "tolerate_unadvertised" in action and atype != "server_config":
            raise TriggerError(f"{w}: 'tolerate_unadvertised' is only valid on server_config actions")
        if action.get("delay") is None:
            action.pop("delay", None)
        else:
            _normalize_delay(action["delay"], w)
        if atype == "nl":
            if not isinstance(action.get("instruction"), str) or not action["instruction"]:
                raise TriggerError(f"{w}: instruction must be a non-empty string")
            # nl is never templated; only context-rooted shapes reject, since prose carries `${HOME}`.
            for token in _VAR_LOOSE_RE.findall(action["instruction"]):
                if _is_ctx_attempt(token):
                    raise TriggerError(f"{w}: instruction contains {token!r}, but nl instructions are "
                                       f"not templated; read the provoking call from a tool action's args")
            named = action.get("executor")
            if named is None:
                if None not in executors:
                    raise TriggerError(f"{w}: nl actions require an executor")
            elif not isinstance(named, str) or named not in executors:
                raise TriggerError(f"{w}: executor {named!r} is not a registered executor name "
                                   f"(registered: {sorted(n for n in executors if n is not None)})")
        elif atype == "notify":
            try:
                validate_channel(action.get("channel"), w)
                if "to" in action:  # the recipient role; the solver's (default) when absent
                    validate_recipient(action["to"], w)
            except ValueError as e:
                raise TriggerError(str(e))
            if not isinstance(action.get("text"), str) or not action["text"].strip():
                raise TriggerError(f"{w}: text must be the notification's non-empty text")
            _validate_placeholders(action["text"], f"{w}.text", roots)
        elif atype == "tool":
            if not isinstance(action.get("tool"), str) or not action["tool"]:
                raise TriggerError(f"{w}: tool must be a non-empty string")
            if not isinstance(action.get("args", {}), dict):
                raise TriggerError(f"{w}: args must be an object")
            _validate_placeholders(action.get("args", {}), f"{w}.args", roots)
            if action.get("as") is not None:
                if not isinstance(action["as"], str):
                    raise TriggerError(f"{w}: 'as' must be a non-empty AgentEnv-Role other than {DEFAULT_ROLE!r}")
                acting = action["as"].strip()
                # the default role means "not forwarded" to the child, so naming it can only be a mistake
                if not acting or acting == DEFAULT_ROLE:
                    raise TriggerError(f"{w}: 'as' must be a non-empty AgentEnv-Role other than {DEFAULT_ROLE!r}")
                if _VAR_LOOSE_RE.search(acting):  # never run through _template, so a placeholder would be sent verbatim
                    raise TriggerError(f"{w}: 'as' is not templated; name the role literally")
                action["as"] = acting  # forwarded as-is by _run_action, so stripped here like the header path strips
        elif atype == "server_config":
            for key in ("service", "uri"):
                if not isinstance(action.get(key), str) or not action[key]:
                    raise TriggerError(f"{w}: {key} must be a non-empty string")
                if _VAR_LOOSE_RE.search(action[key]):
                    raise TriggerError(f"{w}: {key} is not templated; name it literally")
            if not isinstance(action.get("args", {}), dict):
                raise TriggerError(f"{w}: args must be an object")
            _validate_placeholders(action.get("args", {}), f"{w}.args", roots)
            if not isinstance(action.get("tolerate_unadvertised", False), bool):
                raise TriggerError(f"{w}: tolerate_unadvertised must be true or false")
        else:
            if action.get("action") not in ("enable", "disable"):
                raise TriggerError(f"{w}: action must be 'enable' or 'disable'")
            if not isinstance(action.get("role"), str) or not action["role"]:
                raise TriggerError(f"{w}: role must be a non-empty string")
            tools = action.get("tools")
            if tools != "*" and (not isinstance(tools, list) or not all(isinstance(t, str) for t in tools)):
                raise TriggerError(f"{w}: tools must be a list of strings or '*'")
        if "verify" in action:
            action["verify"] = _validate_check(action["verify"], f"{w}.verify")
            for j, step in enumerate(action["verify"]["steps"]):
                _validate_placeholders(step.get("args", {}), f"{w}.verify.steps[{j}].args", roots)

    def _normalize_time_when(self, when: dict, tid: str) -> None:
        """Validate a when.type=='time' spec fail-loud, leaving it JSON-clean."""
        w = f"trigger '{tid}'"
        has_at, has_after, has_every = "at" in when, "after" in when, "every" in when
        if not (has_at or has_after or has_every):
            raise TriggerError(f"{w}: when.type=='time' needs at least one of 'at', 'after', or 'every'")
        if has_at and has_after:
            raise TriggerError(f"{w}: when may have at most one of 'at' / 'after'")
        if "unless" in when:
            if has_every:
                raise TriggerError(f"{w}: when.unless is only valid on a one-shot time trigger ('at' or 'after')")
            _normalize_unless(when["unless"], w)
        if has_after:
            if not isinstance(when["after"], str) or not when["after"]:
                raise TriggerError(f"{w}: when.after must be a non-empty trigger id")
            if not isinstance(when.get("offset"), str) or not when["offset"]:
                raise TriggerError(f"{w}: when.after requires a non-empty 'offset' duration")
            _dur_or_400(when["offset"], f"{w}: offset")
        elif "offset" in when:
            raise TriggerError(f"{w}: 'offset' is only valid with 'after'")
        if has_at:
            _mark_or_400(when["at"], f"{w}: at")
        is_stochastic = has_every and isinstance(when["every"], dict)
        if has_every:
            every = when["every"]
            if isinstance(every, str):
                if _dur_or_400(every, f"{w}: every") <= timedelta(0):
                    raise TriggerError(f"{w}: every must be a positive duration")
            elif isinstance(every, dict):
                if every.get("dist") != "exp":
                    raise TriggerError(f"{w}: every.dist must be 'exp'")
                if not isinstance(every.get("mean"), str) or _dur_or_400(every["mean"], f"{w}: every.mean") <= timedelta(0):
                    raise TriggerError(f"{w}: every.mean must be a positive ISO-8601 duration")
                if not isinstance(when.get("seed"), int) or isinstance(when.get("seed"), bool):
                    raise TriggerError(f"{w}: a stochastic 'every' requires an integer 'seed'")
            else:
                raise TriggerError(f"{w}: every must be a duration string or {{dist, mean}}")
        if "seed" in when and not is_stochastic:
            raise TriggerError(f"{w}: 'seed' is only valid with a stochastic 'every'")
        for term in ("until", "count"):
            if term in when and not has_every:
                raise TriggerError(f"{w}: '{term}' requires a recurring 'every'")
        if "count" in when and (not isinstance(when["count"], int) or isinstance(when["count"], bool) or when["count"] <= 0):
            raise TriggerError(f"{w}: count must be a positive integer")
        if "until" in when:
            _mark_or_400(when["until"], f"{w}: until")

    def state(self) -> dict:
        events = self._events + list(self._events_tail)
        for t in self._triggers.values():
            assert t["status"] in TRIGGER_STATUSES, f"unknown trigger status {t['status']!r}"
        resumes = {tid: self._resumes_at(t) for tid, t in self._triggers.items()}
        upcoming = [self._upcoming_mark(t) for t in self._triggers.values()] + list(resumes.values())
        next_event = min((at for at in upcoming if at is not None), default=None)
        now = _monotonic()
        return {
            "config": {"watch_roles": sorted(self._watch_roles),
                       "executor_configured": None in self._executors,
                       "executors": sorted(n for n in self._executors if n is not None),
                       # Each executor's time limit (``name`` null for the unnamed one), for a harness that waits on
                       # its calls.
                       "executor_timeouts": [{"name": n, "timeout_seconds": e["timeout_seconds"]}
                                             for n, e in sorted(self._executors.items(), key=lambda i: i[0] or "")]},
            "settings": self._settings(),  # what `config` set
            # `running` counts a trigger's fires in flight, `waits` says when each of them waiting out a delay or its
            # executor's hours goes on, and `executor_calls` lists each call to an executor in progress, with the
            # seconds left of its time limit; `waiting` and `resumes_at` sum `waits` up.
            "triggers": [
                {"id": tid, "type": t["spec"]["when"]["type"],
                 "when": {k: t["spec"]["when"][k] for k in _WHEN_SUMMARY_KEYS if k in t["spec"]["when"]},
                 "status": t["status"], "detected_at": t["detected_at"],
                 "fired_at": t["fired_at"], "fire_count": t["fire_count"],
                 "failure_count": t["failure_count"], "last_failure_at": t["last_failure_at"],
                 "barrier": t["spec"].get("barrier"),
                 "pending": len(t["pending"]), "waiting": bool(t["waits"]), "evaluating": t["evaluating"],
                 "resumes_at": _iso(resumes[tid]) if resumes[tid] else None,
                 "next_mark": _iso(t["next_mark"]) if t["next_mark"] else None,
                 "running": t["running"],
                 "waits": sorted(({"resumes_at": _iso(at) if (at := self._wait_resumes(w)) else None}
                                  for w in t["waits"].values()), key=lambda w: w["resumes_at"] or ""),
                 "executor_calls": [{"executor": c["executor"], "action_index": c["action_index"],
                                     "seconds_left": round(max(0.0, c["deadline"] - now), 1)} for c in t["calls"]]}
                for tid, t in self._triggers.items()
            ],
            "next_event_at": _iso(next_event) if next_event else None,
            "events": events,
            "events_dropped": max(0, self._seq - len(events)),
        }

    def usage(self) -> dict:
        """Every call made to an executor so far (GET /triggers/usage), a call still waiting for its reply included:
        each one's ``role``, the executor's, and the ``usage`` its final message reported, as it sent it, None while it
        runs and when it reported none or no reply was read. ``boot`` is this engine's own id, so a reader that keeps
        the calls by it tells a restarted gateway's apart, and ``version`` rises with every change to the list, so a
        reader holding two copies keeps the later. ``reading`` is how many calls are still being read, a late one's
        included, which a reader about to close the env can wait out."""
        return {"boot": self._usage_boot, "version": self._usage_version,
                "reading": sum(not exchange.done() for exchange in self._exchanges),
                "calls": [dict(call) for call in self._executor_usage]}

    def on_tool_call(self, role: str, name: str, arguments: dict,
                     result: Any) -> tuple[list[asyncio.Task], float | None]:
        """Synchronous post-call detection hook (invoked from the gateway's role-filter wrapper).

        Returns the fire tasks of triggers whose barrier waits at `provoking_call`, and how long to
        hold the call for: the widest of their timeouts, counting an omitted one as the gateway
        default so a neighbour's tighter ask cannot cut it short.
        """
        for fire in self._in_flight.get(role, ()):  # an executor's call counts toward the fires it is realizing
            counts = fire["failed_calls" if getattr(result, "isError", False) else "calls"]
            counts[name] = counts.get(name, 0) + 1
        provokable = [(tid, trig) for tid, trig in self._triggers.items() if self._provoked_by(trig, role)]
        if not provokable:
            return [], None
        # Before the isError guard: an errored call is still a clock tick.
        if self._has_time_triggers:
            self._eval_time_triggers()
        # Handled refusals arrive flagged too: BaseService.flag_handled_errors sets isError at the wire.
        if getattr(result, "isError", False):
            return [], None
        data = _result_data(result)
        ctx = {"args": arguments, "result": data}
        provoking = {"tool": name, "role": role, "args": _echo_call_args(arguments)}
        # Before detection, so the call that sets off a deadline's anchor can't also be the call that cancels it.
        for tid, trig in provokable:
            when = trig["spec"]["when"]
            unless = when.get("unless")
            if unless is None or unless["tool"] != name or trig["status"] != "armed":
                continue
            # An `after` deadline's window opens when its anchor starts firing, so a reply to the anchor's own action counts.
            if ("after" in when and not trig["resolved"]
                    and self._triggers.get(when["after"], {}).get("status") not in TRIGGER_IN_FLIGHT_STATUSES):
                continue
            if all(_eval_predicate(pred, _where_value(ctx, field)) for field, pred in unless.get("where", {}).items()):
                self._cancel(tid, trig, provoking=provoking)
                self._recompute_time_flag()
        matched = [(tid, trig) for tid, trig in provokable
                   if trig["spec"]["when"]["type"] == "action" and trig["spec"]["when"]["tool"] == name]
        pending, timeout_s = self._detect(matched, provoking, ctx)
        if not self._is_readonly(name):
            self._reevaluate_states(provokable, provoking)
        return pending, timeout_s

    def on_website_request(self, role: str, app: str, method: str, path: str, status: int,
                           args: dict, op: str | None = None) -> tuple[list[asyncio.Task], float | None]:
        """Detection hook for an answered website request, before its response goes out, `op` naming the route of
        the site's card it reached; returns what on_tool_call does."""
        provokable = [(tid, trig) for tid, trig in self._triggers.items() if self._provoked_by(trig, role)]
        if not provokable:
            return [], None
        if self._has_time_triggers:
            self._eval_time_triggers()
        request = {"app": app, "method": method, "path": path, "status": status, **({"op": op} if op else {})}
        provoking = {"source": "website", **request, "role": role}
        matched = [(tid, trig) for tid, trig in provokable
                   if _website_matches(trig["spec"]["when"], app, method, path, status, op)]
        pending, timeout_s = self._detect(matched, provoking, {"args": args, "request": request})
        if method not in _SAFE_METHODS and status < 400:
            self._reevaluate_states(provokable, provoking)
        return pending, timeout_s

    def _detect(self, matched: list[tuple[str, dict]], provoking: dict,
                ctx: dict) -> tuple[list[asyncio.Task], float | None]:
        """Detect the matched triggers whose `where` holds and that can take the call; returns what on_tool_call does."""
        pending: list[asyncio.Task] = []
        timeout_s: float | None = None
        for tid, trig in matched:
            when = trig["spec"]["when"]
            if trig["status"] != "armed" and not (when.get("repeat") and trig["status"] in TRIGGER_IN_FLIGHT_STATUSES):
                continue
            if not all(_eval_predicate(pred, _where_value(ctx, field))
                       for field, pred in when.get("where", {}).items()):
                continue
            task = self._mark_detected(tid, trig, provoking, ctx)
            barrier = trig["spec"].get("barrier") or {}
            if task is not None and barrier.get("at") == "provoking_call":
                pending.append(task)
                asked = barrier.get("timeout_seconds") or self._gw.TRIGGER_BARRIER_TIMEOUT_S
                timeout_s = asked if timeout_s is None else max(timeout_s, asked)
        return pending, timeout_s

    def _reevaluate_states(self, provokable: list[tuple[str, dict]], provoking: dict) -> None:
        """Each armed state trigger ``provoking`` can provoke checked: once more after the check under way, which may
        have read the state from before this write, when one is."""
        for tid, trig in provokable:
            if trig["status"] != "armed" or trig["spec"]["when"]["type"] != "state":
                continue
            if trig["evaluating"]:
                trig["recheck"] = provoking
                continue
            trig["evaluating"] = True
            trig["eval_task"] = self._schedule(self._eval_state(tid, trig, provoking))

    def may_hold_website_request(self, role: str, app: str, method: str, path: str, status: int,
                                 op: str | None = None) -> bool:
        """Whether a `provoking_call` barrier could hold this website request: a matcher check, `where` and status aside."""
        return any((trig["spec"].get("barrier") or {}).get("at") == "provoking_call" and self._provoked_by(trig, role)
                   and _website_matches(trig["spec"]["when"], app, method, path, status, op)
                   for trig in self._triggers.values())

    @property
    def has_website_triggers(self) -> bool:
        return any(t["spec"]["when"]["type"] == "website" for t in self._triggers.values())

    @property
    def has_state_triggers(self) -> bool:
        return any(t["spec"]["when"]["type"] == "state" for t in self._triggers.values())

    def _provoked_by(self, trig: dict, role: str) -> bool:
        """Whether a call by ``role`` can provoke ``trig``: the roles its `when` (or a deadline's `unless`) lists, else the
        watched ones. Unlisted, an executor's own calls never provoke anything, so it cannot set off a cascade unasked."""
        when = trig["spec"]["when"]
        roles = when.get("roles", (when.get("unless") or {}).get("roles"))
        if roles is not None:
            return role in roles
        return role in self._watch_roles and role not in self._executor_roles

    @property
    def _executor_roles(self) -> set[str]:
        return {e["role"] for e in self._executors.values()}

    def _mark_detected(self, tid: str, trig: dict, provoking: dict, ctx: dict | None = None) -> asyncio.Task | None:
        ctx = ctx if ctx is not None else {}
        since = self._gw._clock.elapsed()  # a delay runs from the provoking call, not from when its turn comes
        if trig["status"] in TRIGGER_IN_FLIGHT_STATUSES and self._concurrent_fires and _replies_only(trig["spec"]):
            # Mid-fire, side by side: this call's fire starts now, so a quick reply doesn't wait behind a slow one.
            self._emit("detected", tid, provoking=provoking, alongside=trig["running"])
            task = self._start_fire(trig, lambda ticket: self._fire_alongside(tid, trig, ctx, since, ticket))
            task.set_name(tid)
            trig["alongside"].add(task)
            task.add_done_callback(trig["alongside"].discard)
            return task
        if trig["status"] in TRIGGER_IN_FLIGHT_STATUSES:
            # Mid-fire: queue it; the running fire drains the queue before it settles, or, when only fires run side by
            # side are left (concurrent_fires turned off meanwhile), the last of them to end starts one that does.
            trig["pending"].append((ctx, since))
            trig["status"] = "queued"
            self._emit("detected", tid, provoking=provoking, queued=len(trig["pending"]))
            return trig["task"]
        trig["status"] = "firing"
        trig["detected_at"] = _now()
        self._emit("detected", tid, provoking=provoking)
        trig["task"] = self._start_fire(trig, lambda ticket: self._fire(tid, trig, ctx, since, ticket))
        trig["task"].set_name(tid)
        return trig["task"]

    def _eval_time_triggers(self) -> list[str]:
        """Poll armed time-triggers against the virtual clock and schedule the due ones; returns their ids."""
        clock = self._gw._clock
        now = clock.now()
        detected: list[str] = []
        if now is None:  # clock unarmed -> nothing can be due yet
            return detected
        gen = clock.generation
        for tid, trig in list(self._triggers.items()):
            when = trig["spec"]["when"]
            if when["type"] != "time" or trig["status"] != "armed":
                continue
            # Re-anchor to the new t0 across a clock re-arm, per-trigger so a mid-fire one isn't skipped.
            # An event-anchored mark is an absolute instant its fire-once anchor can't re-derive -> kept.
            if "after" not in when and trig["resolved"] and trig["mark_gen"] != gen:
                # The old mark (and any backlog behind it) is on a timeline the new clock never reached.
                self._emit("reanchored", tid, generation=gen,
                           dropped_mark=_iso(trig["next_mark"]) if trig["next_mark"] else None)
                trig["resolved"] = False
                trig["next_mark"] = None
                trig["rng"] = _make_rng(trig["spec"])
            if not trig["resolved"]:
                self._resolve_first_mark(trig, now)
                if trig["resolved"]:
                    trig["mark_gen"] = gen
            mark = trig["next_mark"]
            if mark is None or now < mark:
                continue
            marks, capped, terminated = self._advance_marks(trig, now)
            if marks:
                # The cause is time passing, not whichever path observed it.
                self._mark_time_detected(tid, trig, marks, capped, terminated, {"source": "clock"})
                detected.append(tid)
            elif terminated:  # retired without firing (e.g. `until` already passed)
                trig["status"] = "fired"
                trig["next_mark"] = None
                self._recompute_time_flag()
        return detected

    def clock_advanced(self) -> list[str]:
        """The triggers an advance made due, fired now or with their wait ended, and their waiting actions woken."""
        due = self._eval_time_triggers()
        now = self._gw._clock.now()
        ended = [tid for tid, t in self._triggers.items()
                 if now is not None and any((at := self._wait_resumes(w)) is not None and at <= now
                                            and (w["hours"] is None or _next_opening(now, w["hours"]) is None)
                                            for w in t["waits"].values())]
        self.clock_changed()
        return list(dict.fromkeys(due + ended))

    def clock_changed(self) -> None:
        """Wake the actions waiting out virtual time to read the clock again, after it jumps, is re-armed, changes rate
        or is cleared: one napping on a frozen clock would otherwise see it run again only at its next recheck, up to
        _VIRTUAL_RECHECK_S real seconds (minutes of virtual time) late."""
        self._clock_moved.set()
        self._clock_moved = asyncio.Event()

    def at_work(self) -> dict[str, list[asyncio.Task]]:
        """Each trigger at work now, with the tasks doing it: one checking its state after a write (``evaluating``), or
        with a fire at work (``_at_work``: running, and not only waiting on a task time still ahead). What fixed mode
        holds a charged call's answer on (Gateway._settle_world): a check that matches starts its fire before its task
        ends, so the hold waits for that fire in turn, however long the check took."""
        return {tid: self._work_tasks(trig) for tid, trig in self._triggers.items()
                if trig["evaluating"] or self._at_work(tid)}

    def _at_work(self, tid: str) -> bool:
        """Whether a fire of trigger ``tid`` is at work: more fires running than waiting on a task time ahead."""
        trig = self._triggers.get(tid)
        if trig is None or not trig["running"]:
            return False
        now = self._gw._clock.now()
        ahead = sum(1 for w in trig["waits"].values()
                    if now is not None and (at := self._wait_resumes(w)) is not None
                    and (at - now).total_seconds() >= _VIRTUAL_RESOLUTION_S)
        return trig["running"] > ahead

    @staticmethod
    def _work_tasks(trig: dict) -> list[asyncio.Task]:
        """``trig``'s fire tasks, and its state check's while one is under way."""
        check = trig["eval_task"] if trig["evaluating"] else None
        return [t for t in [trig["task"], *trig["alongside"], check] if t is not None]

    def _resolve_first_mark(self, trig: dict, now: datetime) -> None:
        """Stamp the first mark for a non-anchored time-trigger; event-anchored ones wait for _resolve_dependents."""
        when = trig["spec"]["when"]
        if "after" in when:
            return
        trig["next_mark"] = self._first_mark(when, trig["rng"])
        trig["resolved"] = True

    def _first_mark(self, when: dict, rng: random.Random | None) -> datetime:
        """A non-anchored time trigger's first mark on the current arm, a stochastic interval drawn from `rng`."""
        t0 = self._gw._clock.t0()
        if "at" in when:
            kind, val = _time_mark_spec(when["at"])
            return val if kind == "abs" else _advance(t0, val.total_seconds())
        # recurring with no explicit start: first fire is one interval after t0
        return _advance(t0, _interval_seconds(when, rng))

    def _upcoming_mark(self, trig: dict) -> datetime | None:
        """The mark the engine fires `trig` at next, stamped as its next evaluation would stamp it, without stamping."""
        when = trig["spec"]["when"]
        clock = self._gw._clock
        # A trigger mid-fire can't fire again until that fire ends; a waiting one's resumes_at stands in for it.
        if when["type"] != "time" or trig["status"] != "armed" or not clock.armed:
            return None
        if "after" in when or (trig["resolved"] and trig["mark_gen"] == clock.generation):
            mark = trig["next_mark"]
        else:  # unresolved, or resolved on an earlier arm, which re-anchors it with a fresh draw
            source = trig["rng"] if not trig["resolved"] else _make_rng(trig["spec"])
            rng = None
            if source is not None:
                rng = random.Random()
                rng.setstate(source.getstate())
            mark = self._first_mark(when, rng)
        until = self._until_dt(trig)
        return None if mark is None or (until is not None and mark > until) else mark

    def _resumes_at(self, trig: dict) -> datetime | None:
        """When the first of its fires waiting out a delay or its executor's hours goes on, in virtual time; None when
        none waits."""
        return min((at for w in trig["waits"].values() if (at := self._wait_resumes(w)) is not None), default=None)

    def _wait_resumes(self, wait: dict) -> datetime | None:
        """When one waiting fire goes on, in virtual time: its delay's end (a Clock.elapsed() reading) or its
        executor's next opening."""
        resumes = wait["resumes"]
        if resumes is None or isinstance(resumes, datetime):
            return resumes
        return self._gw._clock.at_elapsed(resumes)

    def _resolve_dependents(self, anchor_tid: str) -> None:
        """Stamp the concrete mark (virtual_now + offset) of every time-trigger anchored on `anchor_tid`."""
        # Safe despite _fire_time recomputing the flag first: an unresolved `after` dependent is itself
        # an armed time trigger, so the flag stays set for exactly as long as one can be stranded.
        if not self._has_time_triggers:
            return
        now = self._gw._clock.now()
        if now is None:
            return
        for tid, trig in self._triggers.items():
            when = trig["spec"]["when"]
            if when["type"] != "time" or when.get("after") != anchor_tid or trig["resolved"] or trig["status"] != "armed":
                continue
            trig["next_mark"] = _advance(now, _parse_duration(when["offset"]).total_seconds())
            trig["resolved"] = True
            self._emit("anchored", tid, anchor=anchor_tid, mark=_iso(trig["next_mark"]))

    def _until_dt(self, trig: dict) -> datetime | None:
        when = trig["spec"]["when"]
        if "until" not in when:
            return None
        kind, val = _time_mark_spec(when["until"])
        return val if kind == "abs" else _advance(self._gw._clock.t0(), val.total_seconds())

    def _next_interval_seconds(self, trig: dict) -> float:
        """Virtual seconds to the next mark; drawn on the sync path so the sequence depends only on the seed."""
        return _interval_seconds(trig["spec"]["when"], trig["rng"])

    def _advance_marks(self, trig: dict, now: datetime) -> tuple[list[datetime], bool, bool]:
        """SYNC: the marks due at `now` (<= _MAX_CATCHUP), advancing next_mark past them.

        Returns (due_marks, capped, terminated). A capped backlog drains on later evaluations of the
        same clock generation; a re-arm drops it. Marks are returned so each arrival can record the
        virtual instant it was due at."""
        when = trig["spec"]["when"]
        recurring = "every" in when
        count = when.get("count")
        until = self._until_dt(trig)
        marks: list[datetime] = []
        capped = False
        terminated = False
        while trig["next_mark"] is not None and now >= trig["next_mark"]:
            if until is not None and trig["next_mark"] > until:
                trig["next_mark"] = None
                terminated = True
                break
            marks.append(trig["next_mark"])
            if not recurring:
                trig["next_mark"] = None
                terminated = True
                break
            if count is not None and trig["fire_count"] + len(marks) >= count:
                trig["next_mark"] = None
                terminated = True
                break
            prev_mark = trig["next_mark"]
            trig["next_mark"] = _advance(prev_mark, self._next_interval_seconds(trig))
            if trig["next_mark"] <= prev_mark:  # saturated at the datetime ceiling: can't advance -> retire
                trig["next_mark"] = None       # (else now==next_mark==max would re-burst _MAX_CATCHUP every call)
                terminated = True
                break
            if len(marks) >= _MAX_CATCHUP:
                capped = True
                break
        return marks, capped, terminated

    def _mark_time_detected(self, tid: str, trig: dict, marks: list[datetime], capped: bool,
                            terminated: bool, provoking: dict) -> None:
        trig["status"] = "firing"
        trig["detected_at"] = _now()
        # first/last only: a burst can carry _MAX_CATCHUP marks, each with its own `fired` event.
        self._emit("detected", tid, provoking=provoking, due=len(marks), capped=capped,
                   first_mark=_iso(marks[0]), last_mark=_iso(marks[-1]))
        trig["task"] = self._start_fire(trig, lambda ticket: self._fire_time(tid, trig, marks, capped, terminated,
                                                                             ticket))

    async def _fire_time(self, tid: str, trig: dict, marks: list[datetime], capped: bool, terminated: bool,
                         ticket: dict) -> None:
        """Run the actions once per due mark, then re-arm (recurring) or retire (one-shot / terminated)."""
        try:
            await self._gw._log_event({"event_type": "trigger_fired", "source": "trigger_engine", "trigger_id": tid})
            clock = self._gw._clock
            now, elapsed = clock.now(), clock.elapsed()
            # A mark's delay runs from the mark, so a backlog doesn't push each reply back further; reckoned before any
            # wait, so a re-arm during one doesn't shorten the rest.
            sinces = [elapsed - (max(0.0, (now - mark).total_seconds()) if now is not None else 0.0) for mark in marks]
            for mark, since in zip(marks, sinces):
                trig["attempts"] += 1
                fire = trig["attempts"]
                for index, action in enumerate(trig["spec"]["actions"]):
                    if not await self._run_action(tid, trig, index, action, {}, since, fire=fire):
                        trig["status"] = "failed"
                        trig["next_mark"] = None
                        self._emit("failed", tid, action_index=index)
                        return
                trig["fire_count"] += 1
                trig["fired_at"] = _now()
                self._emit("fired", tid, fire_count=trig["fire_count"], mark=_iso(mark), capped=capped)
            trig["status"] = "fired" if terminated else "armed"
        except Exception as e:
            logger.exception(f"time trigger '{tid}' firing failed")
            trig["status"] = "failed"
            trig["next_mark"] = None
            self._emit("failed", tid, detail=str(e)[:300])
            return
        finally:
            _uncount(trig, ticket)
            self._recompute_time_flag()  # a terminated trigger lets the driver park again
        self._resolve_dependents(tid)  # success-only, outside the try (see _fire)

    def invalidate_readonly_cache(self) -> None:
        """Drop the memoized readOnlyHint set; a stale memo classes a read-only tool as writable."""
        self._readonly_tools = None

    def _is_readonly(self, name: str) -> bool:
        if self._readonly_tools is None:
            readonly: set[str] = set()
            for tools in self._gw._server_tools.values():
                for tool in tools:
                    annotations = getattr(tool, "annotations", None)
                    if annotations is not None and getattr(annotations, "readOnlyHint", None) is True:
                        readonly.add(tool.name)
            if not self._gw._server_tools:
                return False
            self._readonly_tools = readonly
        return name in self._readonly_tools

    def _start_fire(self, trig: dict, run) -> asyncio.Task:
        """Schedule ``run(ticket)``, one fire of ``trig``, counted in its ``running`` from now, so state shows it at work
        before its task first runs. The fire's ``finally`` uncounts it (``_uncount``); one cancelled before it began
        is uncounted when its task ends."""
        ticket = {"counted": False}
        task = self._schedule(run(ticket))  # counted only once it exists, so a schedule that raises leaves no count
        trig["running"] += 1
        ticket["counted"] = True
        task.add_done_callback(lambda _: _uncount(trig, ticket))
        return task

    def _schedule(self, coro) -> asyncio.Task:
        try:
            task = asyncio.get_running_loop().create_task(coro)
        except BaseException:
            coro.close()  # never awaited: closed, so it doesn't warn
            raise
        self._tasks.add(task)
        task.add_done_callback(self._tasks.discard)
        return task

    def _emit(self, kind: str, trigger_id: str | None, **payload) -> dict:
        assert kind in _EVENT_KINDS, f"unknown trigger event kind {kind!r}"
        self._seq += 1
        # `ts` is real; a catch-up burst collapses into a few ms of it, hence `virtual_time` too
        # (omitted when unarmed, so a clock-less deployment sees unchanged events).
        virtual = self._gw._clock.now()
        event = {"seq": self._seq, "ts": _now(),
                 **({"virtual_time": _iso(virtual)} if virtual is not None else {}),
                 "kind": kind, **({"trigger_id": trigger_id} if trigger_id else {}),
                 **payload}
        (self._events if len(self._events) < _EVENTS_HEAD else self._events_tail).append(event)
        if kind in _FAILURE_KINDS and trigger_id:
            # A failure no longer parks the status and the event log is capped, so this is the lasting record.
            trig = self._triggers.get(trigger_id)
            if trig is not None:
                trig["failure_count"] += 1
                trig["last_failure_at"] = event["ts"]
        logger.info(f"trigger event: {event}")
        return event

    async def _eval_state(self, tid: str, trig: dict, provoking: dict) -> None:
        """``trig``'s check, run again while a write asked for it as it ran and it hasn't matched; a match is
        detected as the write that asked for that check's. A trigger removed meanwhile, or replaced by one of its id,
        is neither checked again nor detected."""
        try:
            while True:
                provoking, trig["recheck"] = trig["recheck"] or provoking, None
                try:
                    matched = await self._run_check(trig["spec"]["when"]["check"])
                except Exception as e:
                    self._emit("eval_error", tid, detail=str(e)[:300])
                    matched = False
                if matched or trig["recheck"] is None or not self._armed(tid, trig):
                    break
        finally:
            trig["evaluating"], trig["recheck"] = False, None
        if matched and self._armed(tid, trig):
            self._mark_detected(tid, trig, provoking)

    def _armed(self, tid: str, trig: dict) -> bool:
        """Whether ``trig`` is still the engine's trigger ``tid``, and armed."""
        return self._triggers.get(tid) is trig and trig["status"] == "armed"

    async def _run_check(self, check: dict, ctx: dict | None = None, role: str | None = None) -> bool:
        bindings: dict[str, Any] = {}
        for step in check["steps"]:
            result = await self._internal_call(step["tool"], _template(step.get("args", {}), bindings, ctx), role=role)
            if getattr(result, "isError", False):
                return False
            raw_text = "\n".join(c.text for c in result.content if getattr(c, "type", None) == "text")
            try:
                data = json.loads(raw_text)
            except (ValueError, TypeError):
                data = None
            value = _apply_extract(step.get("extract"), data, raw_text)
            bind = step.get("bind")
            if bind is not None:
                if value in (None, "", []):
                    return False
                bindings[bind] = value
            if "predicate" in step and not _eval_predicate(step["predicate"], value):
                return False
        return True

    async def _internal_call(self, tool_name: str, arguments: dict, role: str | None = None) -> CallToolResult:
        """A child call stamped as `role` when one is given (a tool action's `as`); the pin otherwise. Gateway-native
        tools have no child and no identity, so the role is ignored there. A call its result defers is made but, as this
        call itself, reported to no trigger."""
        gw = self._gw
        await gw._ensure_tools_discovered()
        server_url = gw._tool_server_urls.get(tool_name)
        if server_url is None:
            tool = gw._mcp._tool_manager._tools.get(tool_name)
            if tool is None:
                raise RuntimeError(f"unknown tool {tool_name!r}")
            result = await tool.run(arguments)
            if isinstance(result, CallToolResult):
                return result
            text = result if isinstance(result, str) else json.dumps(result, default=str)
            return CallToolResult(content=[TextContent(type="text", text=text)], isError=False)
        caller = Caller(role=role) if role is not None else None
        return await gw._call_child_tool(server_url, tool_name, arguments, caller=caller, report=False)

    async def _fire(self, tid: str, trig: dict, ctx: dict, since: float, ticket: dict) -> None:
        """Run the actions for one provoking call, then drain any calls queued while firing (repeat
        triggers). A failure always re-arms: a mirror states a standing invariant, so one transient
        error must not silence it for the rest of the run. Ends armed or fired (one-shot success)."""
        repeat = bool(trig["spec"]["when"].get("repeat"))
        outcome: str | None = None  # the status a normal end leaves
        try:
            while True:
                ok = await self._fire_once(tid, trig, ctx, since)
                if trig["pending"]:
                    ctx, since = trig["pending"].popleft()
                    trig["status"] = "firing"
                    trig["detected_at"] = _now()
                    continue
                outcome = "armed" if (repeat or not ok) else "fired"
                return
        finally:
            _uncount(trig, ticket)
            trig["task"] = None
            self._settle_status(tid, trig, outcome)

    async def _fire_alongside(self, tid: str, trig: dict, ctx: dict, since: float, ticket: dict) -> None:
        """One fire of a repeat trigger run beside its others (``concurrent_fires``); the last of them to end re-arms
        it, as a repeat trigger always ends armed."""
        try:
            await self._fire_once(tid, trig, ctx, since)
        finally:
            _uncount(trig, ticket)
            self._settle_status(tid, trig, "armed")

    def _settle_status(self, tid: str, trig: dict, outcome: str | None) -> None:
        """A fire of ``tid`` ended, normally (leaving ``outcome``) or not (None); the last of its fires to end sets its
        status. An abnormal exit must not wedge the trigger in firing/queued, nor drop its queue silently; a trigger
        removed or cleared meanwhile is gone, and has nothing left to report."""
        if trig["running"] or trig["status"] not in TRIGGER_IN_FLIGHT_STATUSES:
            return
        if outcome is not None and trig["pending"] and trig["task"] is None and self._triggers.get(tid) is trig:
            # Calls queued while only fires side by side ran (concurrent_fires turned off meanwhile): none of those
            # drains a queue, so a fire that does starts now rather than leave them stranded.
            ctx, since = trig["pending"].popleft()
            trig["status"] = "firing"
            trig["detected_at"] = _now()
            trig["task"] = self._start_fire(trig, lambda ticket: self._fire(tid, trig, ctx, since, ticket))
            trig["task"].set_name(tid)
            return
        if outcome is not None:
            trig["status"] = outcome
        elif self._triggers.get(tid) is trig:
            self._emit("failed", tid, detail="firing did not settle", dropped=len(trig["pending"]))
            trig["status"] = "armed"
            trig["pending"].clear()

    async def _fire_once(self, tid: str, trig: dict, ctx: dict, since: float) -> bool:
        """Run the actions once for one provoking call; whether they all went through."""
        spec = trig["spec"]
        ok = True
        trig["attempts"] += 1
        fire = trig["attempts"]  # this fire's number, read now: fires side by side move `attempts` on meanwhile
        try:
            await self._gw._log_event({"event_type": "trigger_fired", "source": "trigger_engine", "trigger_id": tid,
                                       "provoking_tool": (ctx.get("args") is not None and spec["when"].get("tool")) or None,
                                       **({"provoking_request": ctx["request"]} if "request" in ctx else {})})
            for index, action in enumerate(spec["actions"]):
                if not await self._run_action(tid, trig, index, action, ctx, since, fire=fire):
                    ok = False
                    self._emit("failed", tid, action_index=index)
                    break
            if ok:
                trig["fire_count"] += 1
                trig["fired_at"] = _now()
                self._emit("fired", tid, fire_count=trig["fire_count"])
        except Exception as e:
            logger.exception(f"trigger '{tid}' firing failed")
            ok = False
            self._emit("failed", tid, detail=str(e)[:300])
        if ok:
            self._resolve_dependents(tid)  # success-only, outside the try so it can't flip a fired trigger to failed
        return ok

    async def _run_action(self, tid: str, trig: dict, index: int, action: dict, ctx: dict, since: float,
                          fire: int | None = None) -> bool:
        """Run one action of ``tid``'s fire number ``fire`` (its ``attempts`` when not given); whether it went
        through."""
        if "delay" in action:
            await self._delay(tid, trig, index, action, since)
        changelog_before = self._gw._query_changelog_id()
        try:
            if action["type"] == "permission":
                tools = action["tools"] if isinstance(action["tools"], list) else [action["tools"]]
                async with self._gw._role_rules_lock:
                    for tool in tools:
                        self._gw._apply_rule(action["role"], tool, action["action"] == "disable")
                detail = {"role": action["role"], "action": action["action"], "tools": tools}
            elif action["type"] == "tool":
                role = action.get("as")
                acting = {"as": role} if role else {}
                try:
                    args = _template(action.get("args", {}), {}, ctx)
                except TemplateError as e:
                    self._emit("action_failed", tid, action_index=index, detail=str(e)[:300], tool=action["tool"])
                    return False
                result = await self._internal_call(action["tool"], args, role=role)
                text = _result_text(result)
                failed = bool(getattr(result, "isError", False))
                # The write itself, not just the trigger_fired marker: a Harbor grader has no timeline.
                await self._gw._log_event({
                    "event_type": "internal_tool_call", "source": "trigger_engine", "trigger_id": tid,
                    "action_index": index, "tool": action["tool"], "arguments": _echo_args(args), "as": role,
                    "ok": not failed, "result_len": len(text),
                    "result_sha256": hashlib.sha256(text.encode("utf-8", "replace")).hexdigest()[:_ECHO_DIGEST_CHARS],
                    "changelog_id_before": changelog_before, "changelog_id_after": self._gw._query_changelog_id()})
                if failed:
                    # The refusal text is the only account of why a mirror broke; counters cannot replace it.
                    self._emit("action_failed", tid, action_index=index, detail=text[:300],
                               tool=action["tool"], args=_echo_args(args), **acting)
                    return False
                detail = {"tool": action["tool"], "args": _echo_args(args), **acting}
            elif action["type"] == "notify":
                try:
                    # inside an object so a missing `${x?}` drops the text instead of sending the placeholder
                    text = str(_template({"text": action["text"]}, {}, ctx).get("text", ""))
                except TemplateError as e:
                    self._emit("action_failed", tid, action_index=index, detail=str(e)[:300])
                    return False
                if not text.strip():
                    detail = {"notify": action["channel"], "skipped": "text resolved to nothing"}
                else:
                    note = self._gw._notifications.notify(action["channel"], text, trigger_id=tid,
                                                          to=action.get("to", DEFAULT_ROLE).strip())
                    # the text may carry what a person wrote, so the log keeps its size, not its words
                    detail = {"notify": action["channel"], "to": note["to"], "notification_id": note["id"],
                              "text_len": len(text)}
            elif action["type"] == "server_config":
                configured = await self._run_server_config(tid, index, action, ctx)
                if configured is None:
                    return False
                detail = configured
            else:
                done = await self._run_nl(tid, trig, index, action, ctx, fire=fire)
                if done is None:
                    return False
                detail = {"nl": action["instruction"][:120], **_named_executor(action), "calls": done["calls"],
                          **({"failed_calls": done["failed_calls"]} if done["failed_calls"] else {}),
                          **({"calls_shared_with": sorted(done["shared_with"])} if done["shared_with"] else {})}
            if "verify" in action and action["type"] != "nl":
                # only an action's own verify inherits its `as`; when.check state probes read as the pin
                if not await self._run_verify(tid, index, action["verify"], ctx, role=action.get("as")):
                    return False
            self._emit("action_ok", tid, action_index=index, detail=detail,
                       changelog_id_before=changelog_before, changelog_id_after=self._gw._query_changelog_id())
            return True
        except Exception as e:
            # A connect timeout stringifies to nothing, which would leave the log no account of the failure.
            self._emit("action_failed", tid, action_index=index, detail=(str(e) or type(e).__name__)[:300],
                       **_named_executor(action))
            return False

    async def _run_server_config(self, tid: str, index: int, action: dict, ctx: dict) -> dict | None:
        """Apply a server_config action through the gateway (``_configure_servers``) and record each server's outcome
        in the env trajectory; its action_ok detail, or None when it failed on any server."""
        target = {"service": action["service"], "uri": action["uri"]}
        try:
            args = _template(action.get("args", {}), {}, ctx)
        except TemplateError as e:
            args, servers, detail = None, [], str(e)[:300]
        else:
            servers = await self._gw._configure_servers(action["service"], action["uri"], args,
                                                        tolerate=action.get("tolerate_unadvertised", False))
            detail = "; ".join(f"{s['service']}: {s['detail']}" for s in servers if s["outcome"] == "failed")[:300]
        await self._gw._log_event({"event_type": "server_config", "source": "trigger_engine", "trigger_id": tid,
                                   "action_index": index, **target, "arguments": args and _echo_args(args),
                                   "servers": servers, "ok": not detail, **({"detail": detail} if detail else {})})
        if detail:
            self._emit("action_failed", tid, action_index=index, servers=servers, **target, detail=detail)
            return None
        return {"server_config": action["uri"], "service": action["service"], "servers": servers}

    async def _run_verify(self, tid: str, index: int, verify: dict, ctx: dict | None = None,
                          role: str | None = None) -> bool:
        if await self._run_check(verify, ctx, role=role):
            self._emit("verify_ok", tid, action_index=index)
            return True
        self._emit("verify_failed", tid, action_index=index)
        return False

    async def _run_nl(self, tid: str, trig: dict, index: int, action: dict, ctx: dict | None = None,
                      fire: int | None = None) -> dict | None:
        """Fire number ``fire`` (``attempts`` when not given) with the calls its executor made for it, by tool, or None
        when the action failed."""
        instruction = action["instruction"]
        named = _named_executor(action)
        executor = self._executors.get(action.get("executor"))
        if executor is not None and "hours" in executor:
            await self._await_hours(tid, trig, index, executor["hours"], named)
        done = _in_flight_fire({"trigger_id": tid, "action_index": index,
                                "fire": trig["attempts"] if fire is None else fire})
        for attempt in (1, 2):
            reply = await self._executor_turn(tid, trig, index, action.get("executor"), executor, instruction, done)
            if reply is None:
                self._emit("action_failed", tid, action_index=index,
                           detail=f"executor attempt {attempt} did not complete", **named)
                return None
            if "verify" not in action:
                return done
            if await self._run_verify(tid, index, action["verify"], ctx):
                return done
            if attempt == 1:
                instruction = (f"{action['instruction']}\n\nYour previous attempt did not pass verification — "
                               f"the expected change is not observable in the environment. Do it again exactly as described.")
        self._emit("action_failed", tid, action_index=index, detail="verification failed after retry", **named)
        return None

    async def _executor_turn(self, tid: str, trig: dict, index: int, name: str | None, executor: dict | None,
                             instruction: str, fire: dict) -> str | None:
        """One call to the executor, listed in the trigger's ``calls`` with the end of its time limit while it runs.

        Calls in one conversation (the executor's URL and the trigger's context id) take turns: fires of one trigger
        running side by side (``concurrent_fires``) wait for each other here, by design, so two turns never resume the
        executor's session (a Claude Code conversation, say) at once; only their delays and hours run side by side.
        ``fire`` (``_in_flight_fire``) is counted as being realized only while its call runs, so the calls the executor
        makes for another fire while this one waits for its turn are never credited to this one."""
        context_id = f"trigger-{tid}"
        if executor is None:
            return await self._call_executor(executor, instruction, context_id=context_id)
        timeout = executor["timeout_seconds"]
        lock = self._executor_locks.setdefault((executor["a2a_url"], context_id), asyncio.Lock())
        async with lock:
            fires = self._in_flight.setdefault(executor["role"], [])
            for other in fires:  # an executor's calls carry only its role, so fires it realizes at once share counts
                other["shared_with"].add(tid)
                fire["shared_with"].add(other["cause"]["trigger_id"])
            fires.append(fire)
            call = {"executor": name, "action_index": index, "deadline": _monotonic() + timeout}
            trig["calls"].append(call)
            try:
                return await self._call_executor(executor, instruction, context_id=context_id)
            finally:
                trig["calls"].remove(call)
                fires.remove(fire)

    def caused_by(self, role: str) -> list[dict]:
        """The fires in flight for the executor with ``role``, all of them when several overlap; its tool calls are
        attributed to them. A fire is the trigger's n-th, failed ones counted."""
        return [fire["cause"] for fire in self._in_flight.get(role, ())]

    async def _delay(self, tid: str, trig: dict, index: int, action: dict, since: float) -> None:
        """Wait until the action's delay has run since ``since``, the Clock.elapsed() reading of its cause."""
        delay = action["delay"]
        if isinstance(delay, str):
            seconds = _parse_duration(delay).total_seconds()
        else:
            mean = _parse_duration(delay["mean"]).total_seconds()
            seconds = trig["delay_rngs"][index].expovariate(1.0 / mean)
        self._emit("delayed", tid, action_index=index, virtual_seconds=round(seconds, 3), **_named_executor(action))
        until = since + seconds
        token = _begin_wait(trig, until)
        try:
            await self._sleep_virtual(until)
        finally:
            _end_wait(trig, token)

    async def _await_hours(self, tid: str, trig: dict, index: int, hours: dict, named: dict) -> None:
        """Wait until the executor's working hours are open now, reckoned each pass; not while the clock is unarmed."""
        clock = self._gw._clock
        gen = opens = None
        token = _begin_wait(trig, None, hours)
        try:
            while True:
                current = clock.generation  # read before now(), so a re-arm in between is caught on the next pass
                if (now := clock.now()) is None:
                    return
                if (opening := _next_opening(now, hours)) is None:
                    return
                if current != gen or opening != opens:
                    gen, opens = current, opening
                    trig["waits"][token]["resumes"] = opens
                    self._emit("deferred", tid, action_index=index, until=_iso(opens), **named)
                await self._sleep_virtual(opens, generation=gen)
        finally:
            _end_wait(trig, token)

    async def _sleep_virtual(self, until: float | datetime, generation: int | None = None) -> None:
        """Wait until the clock gets to ``until``, a Clock.elapsed() reading or a virtual time on the current arm, as it
        runs (real time at its rate, 1 while unarmed, none while frozen) or jumps ahead. ``until`` is the very mark the
        waiting fire's resumes_at shows: a mark worked out here from a later reading of a running clock would lie past
        it, and a clock frozen at resumes_at would hold the fire forever. Given the clock's ``generation``, stop early
        once a re-arm or clear moves it on."""
        clock = self._gw._clock
        while generation is None or clock.generation == generation:
            if isinstance(until, datetime):
                if (now := clock.now()) is None:
                    return
                left = (until - now).total_seconds()
            else:
                left = until - clock.elapsed()
            # A delay's resumes_at is its end to the microsecond, so an advance to it can fall a hair short; under a
            # microsecond left is reached.
            if left < _VIRTUAL_RESOLUTION_S:
                return
            rate = clock.rate
            await self._nap(min(left / rate, _VIRTUAL_RECHECK_S) if rate else _VIRTUAL_RECHECK_S)

    async def _nap(self, seconds: float) -> None:
        """Sleep `seconds` of real time, cut short when an advance moves the clock."""
        nap = asyncio.ensure_future(asyncio.sleep(seconds))
        moved = asyncio.ensure_future(self._clock_moved.wait())
        try:
            await asyncio.wait({nap, moved}, return_when=asyncio.FIRST_COMPLETED)
        finally:
            nap.cancel()
            moved.cancel()

    async def _call_executor(self, executor: dict | None, instruction: str, context_id: str) -> str | None:
        """The executor's reply to ``instruction``, None when it gave none in time. The call goes into ``usage`` as it
        starts, with no usage while it runs, and takes the usage its final message reported when it ends, however it
        ends: its exchange (``_exchange``) runs in a task of its own, which reads on past the time limit, or past a fire
        that gave up on it, for up to ``_LATE_REPLY_S`` more, since a late reply is spent too."""
        if executor is None:
            return None
        call: dict[str, Any] = {"role": executor["role"], "usage": None}
        self._executor_usage.append(call)
        self._usage_version += 1
        answer: asyncio.Future = asyncio.get_running_loop().create_future()
        exchange = asyncio.ensure_future(self._exchange(executor, instruction, context_id, call, answer))
        self._exchanges.add(exchange)
        exchange.add_done_callback(self._exchanges.discard)
        return await answer

    async def _exchange(self, executor: dict, instruction: str, context_id: str, call: dict,
                        answer: asyncio.Future) -> None:
        """Send ``instruction`` and read the executor's reply to its end for the usage its final message reports,
        settling ``answer`` as the fire sees it: the reply; None for a task still working at the time limit;
        ``ReadTimeout`` for a reply still held past it; or the error it failed with. Once ``answer`` is settled the read
        goes on for the usage alone, until ``_LATE_REPLY_S`` past the fire's wait; a read that fails then leaves the
        call's usage unknown."""
        def settle(reply: str | None = None, error: Exception | None = None) -> None:
            if answer.done():
                return
            if error is not None:
                answer.set_exception(error)
            else:
                answer.set_result(reply)

        loop = asyncio.get_running_loop()
        url = f"{executor['a2a_url']}/a2a"
        deadline = loop.time() + executor["timeout_seconds"]
        # An executor holds message/send open until its task ends, so the fire waits as long as the executor may take,
        # and a little longer, so a reply that completes just past the time limit is still its reply.
        read_s = max(_EXECUTOR_HTTP_TIMEOUT_S, executor["timeout_seconds"]) + _EXECUTOR_HTTP_TIMEOUT_S
        until = loop.time() + read_s + _LATE_REPLY_S
        try:
            async with httpx.AsyncClient(timeout=_EXECUTOR_HTTP_TIMEOUT_S) as client:
                held = loop.call_later(read_s, settle, None, httpx.ReadTimeout(""))
                try:
                    response = await client.post(
                        url, timeout=httpx.Timeout(_EXECUTOR_HTTP_TIMEOUT_S, read=read_s + _LATE_REPLY_S), json={
                            "jsonrpc": "2.0", "id": str(uuid.uuid4()), "method": "message/send",
                            "params": {"message": {"role": "user", "messageId": uuid.uuid4().hex,
                                                   "contextId": context_id,
                                                   "parts": [{"kind": "text", "text": instruction}]}},
                        })
                finally:
                    held.cancel()
                response.raise_for_status()
                result = response.json().get("result") or {}
                task_id, status = result.get("id"), result.get("status") or {}
                if not task_id:
                    settle(None)
                    return
                # Polled until the time limit, then once more at once, so a reply that completed in the last poll's
                # gap is the fire's; after that, for the usage alone.
                while status.get("state") not in _TERMINAL_A2A_STATES:
                    if loop.time() >= until:
                        return
                    last = not answer.done() and loop.time() >= deadline
                    if not last:
                        await asyncio.sleep(2)
                    status = await _task_status(client, url, task_id)
                    if last and status.get("state") not in _TERMINAL_A2A_STATES:
                        settle(None)
                settle(self._replied(status, call))
        except Exception as e:  # noqa: BLE001 - the fire's error; once it has its answer, the usage stays unknown
            settle(error=e)
        finally:
            if not answer.done():
                answer.cancel()

    def _replied(self, status: dict, call: dict) -> str | None:
        """The text of an ended executor task's final message when it completed; the usage that message reported goes
        on ``call``."""
        parts = (status.get("message") or {}).get("parts") or []
        reported = [p["data"]["usage"] for p in parts if p.get("kind") == "data"
                    and isinstance(p.get("data"), dict) and p["data"].get("usage") is not None]
        if reported:
            call["usage"] = reported[-1]
            self._usage_version += 1
        if status.get("state") != "completed":
            return None
        return "\n".join(p.get("text", "") for p in parts if p.get("kind") == "text")

    def _cancel(self, tid: str, trig: dict, **cause) -> None:
        """Retire a deadline its `unless` call answered, and the time triggers anchored on it, which can no longer fire."""
        trig["status"] = "cancelled"
        trig["next_mark"] = None
        self._emit("cancelled", tid, **cause)
        for dep_id, dep in self._triggers.items():
            if dep["spec"]["when"].get("after") == tid and dep["status"] == "armed":
                self._cancel(dep_id, dep, anchor=tid)


def _uncount(trig: dict, ticket: dict) -> None:
    """Take one fire out of ``trig``'s ``running``, once."""
    if ticket["counted"]:
        ticket["counted"] = False
        trig["running"] -= 1


def _begin_wait(trig: dict, resumes: Any, hours: dict | None = None) -> object:
    """Mark one fire of ``trig`` as waiting until ``resumes`` (a Clock.elapsed() reading, a datetime, or None until
    known), for ``hours`` when it waits on its executor's working hours; returns the token ``_end_wait`` takes."""
    token = object()
    trig.setdefault("waits", {})[token] = {"resumes": resumes, "hours": hours}
    trig["waiting"] = True
    return token


def _end_wait(trig: dict, token: object) -> None:
    trig["waits"].pop(token, None)
    trig["waiting"] = bool(trig["waits"])


def _interval_seconds(when: dict, rng: random.Random | None) -> float:
    """Virtual seconds from one mark of a recurring time trigger to the next, a stochastic one drawn from `rng`."""
    every = when["every"]
    if isinstance(every, dict):
        return rng.expovariate(1.0 / _parse_duration(every["mean"]).total_seconds())
    return _parse_duration(every).total_seconds()


def _result_text(result: CallToolResult) -> str:
    return "\n".join(c.text for c in result.content if getattr(c, "type", None) == "text")


def _named_executor(action: dict) -> dict:
    """``{"executor": name}`` for an nl action that names its executor, for its firing-log events; else empty."""
    return {"executor": action["executor"]} if action.get("executor") is not None else {}


def _replies_only(spec: dict) -> bool:
    """Whether every action of a trigger is a contact's reply (``nl``) or a notification (``notify``, an app telling
    the agent of the reply), the only kinds ``concurrent_fires`` runs side by side: neither reads and writes rows."""
    return all(action.get("type") in ("nl", "notify") for action in spec["actions"])


def _in_flight_fire(cause: dict) -> dict:
    """An nl fire as `_in_flight` holds it: its cause, its executor's calls by tool, and the triggers it overlapped."""
    return {"cause": cause, "calls": {}, "failed_calls": {}, "shared_with": set()}


_DAYS = ("mon", "tue", "wed", "thu", "fri", "sat", "sun")
_HHMM_RE = re.compile(r"([01]\d|2[0-3]):([0-5]\d)")
_UTC_OFFSET_RE = re.compile(r"([+-])([01]\d|2[0-3]):([0-5]\d)")


def _normalize_delay(delay: Any, w: str) -> None:
    """Validate an action's `delay`: a positive ISO-8601 duration, or a seeded exponential like `every`'s."""
    if isinstance(delay, str):
        if _dur_or_400(delay, f"{w}: delay") <= timedelta(0):
            raise TriggerError(f"{w}: delay must be a positive duration")
        return
    if not isinstance(delay, dict) or delay.get("dist") != "exp":
        raise TriggerError(f"{w}: delay must be an ISO-8601 duration or {{dist: 'exp', mean, seed}}")
    if not isinstance(delay.get("mean"), str) or _dur_or_400(delay["mean"], f"{w}: delay.mean") <= timedelta(0):
        raise TriggerError(f"{w}: delay.mean must be a positive ISO-8601 duration")
    if not isinstance(delay.get("seed"), int) or isinstance(delay.get("seed"), bool):
        raise TriggerError(f"{w}: a stochastic delay requires an integer 'seed'")


def _delay_rngs(spec: dict) -> dict[int, random.Random]:
    """A seeded RNG per stochastic delay, so its draws repeat run to run like a stochastic `every`'s."""
    return {i: random.Random(action["delay"]["seed"]) for i, action in enumerate(spec["actions"])
            if isinstance(action.get("delay"), dict)}


def _normalize_provoked_when(when: dict, tid: str) -> None:
    """Validate what action and website triggers share: `where` over their provoking call's roots, and `repeat`."""
    roots = _CTX_ROOTS[when["type"]]
    where = when.get("where", {})
    if not isinstance(where, dict):
        raise TriggerError(f"trigger '{tid}': when.where must be an object")
    for field, pred in where.items():
        _validate_predicate(pred, f"trigger '{tid}': where.{field}")
        root_name, path = _ctx_path(field)
        if path and root_name not in roots:
            raise TriggerError(f"trigger '{tid}': where.{field} reads a result; a website request carries args, "
                               "not a result")
        if path:
            _validate_path(path, f"trigger '{tid}': where.{field}")
    if "repeat" in when and not isinstance(when["repeat"], bool):
        raise TriggerError(f"trigger '{tid}': when.repeat must be a boolean")


def _website_matches(when: dict, app: str, method: str, path: str, status: int, op: str | None = None) -> bool:
    """Whether a request matches a website `when` (`where` aside); with `op`, only one reaching that route does, and
    without `status`, only a response below 400 does."""
    if when["type"] != "website" or when["app"] != app or when.get("method", method) != method:
        return False
    if "op" in when and when["op"] != op:
        return False
    if "path" in when and not _eval_predicate(when["path"], path):
        return False
    return _eval_predicate(when["status"], status) if "status" in when else status < 400


def _normalize_unless(unless: Any, w: str) -> None:
    """Validate a deadline's `unless`: the call that cancels it, matched like an action trigger's."""
    if not isinstance(unless, dict) or not isinstance(unless.get("tool"), str) or not unless["tool"]:
        raise TriggerError(f"{w}: when.unless must be an object with a non-empty 'tool'")
    where = unless.get("where", {})
    if not isinstance(where, dict):
        raise TriggerError(f"{w}: when.unless.where must be an object")
    for field, pred in where.items():
        _validate_predicate(pred, f"{w}: unless.where.{field}")
        _, path = _ctx_path(field)
        if path:
            _validate_path(path, f"{w}: unless.where.{field}")
    roles = unless.get("roles")
    if roles is not None and (not isinstance(roles, list) or not roles
                              or not all(isinstance(r, str) and r for r in roles)):
        raise TriggerError(f"{w}: when.unless.roles must be a non-empty list of non-empty AgentEnv-Roles")


def _normalize_hours(raw: Any, where: str) -> dict:
    """Validate an executor's working hours, returning them with `days`, and `utc_offset` unless they name an IANA
    `time_zone`, filled in."""
    if not isinstance(raw, dict):
        raise TriggerError(f"{where}.hours must be an object {{start, end, utc_offset? or time_zone?, days?}}")
    for key in ("start", "end"):
        if not isinstance(raw.get(key), str) or not _HHMM_RE.fullmatch(raw[key]):
            raise TriggerError(f"{where}.hours.{key} must be a 24-hour 'HH:MM'")
    if raw["start"] == raw["end"]:
        raise TriggerError(f"{where}.hours: start equals end, so the executor would never be available")
    if "time_zone" in raw:
        if "utc_offset" in raw:
            raise TriggerError(f"{where}.hours take utc_offset or time_zone, not both")
        if _zone(raw["time_zone"]) is None:
            raise TriggerError(f"{where}.hours.time_zone must be an IANA time zone name such as 'America/New_York', "
                               f"got {raw['time_zone']!r}")
        zone = {"time_zone": raw["time_zone"]}
    else:
        offset = raw.get("utc_offset", "+00:00")
        if not isinstance(offset, str) or not _UTC_OFFSET_RE.fullmatch(offset):
            raise TriggerError(f"{where}.hours.utc_offset must look like '-07:00' or '+05:30'")
        zone = {"utc_offset": offset}
    days = raw.get("days", list(_DAYS))
    if not isinstance(days, list) or not days or not all(day in _DAYS for day in days):
        raise TriggerError(f"{where}.hours.days must be a non-empty list of {list(_DAYS)}")
    return {"start": raw["start"], "end": raw["end"], **zone, "days": [d for d in _DAYS if d in days]}


def _next_opening(now: datetime, hours: dict) -> datetime | None:
    """None if ``now`` is within the working hours, else when they next open. A window starts on each listed day and
    runs to `end`, past midnight when `end` is earlier than `start`. Its local bounds are compared with the UTC ``now``
    as instants, so it keeps its local hours across a daylight-saving change; a day whose skipped hour leaves its window
    no time has none, and a bound in the skipped hour falls at the moment the clocks jump."""
    zone = _hours_zone(hours)
    start_h, start_m = map(int, hours["start"].split(":"))
    end_h, end_m = map(int, hours["end"].split(":"))
    length = (timedelta(hours=end_h, minutes=end_m) - timedelta(hours=start_h, minutes=start_m)) % timedelta(days=1)
    today = now.astimezone(zone).date()
    for days_ahead in itertools.count(-1):
        day = today + timedelta(days=days_ahead)
        if _DAYS[day.weekday()] not in hours["days"]:
            continue
        local_opens = datetime.combine(day, time(start_h, start_m), zone)
        opens, closes = _instant(local_opens), _instant(local_opens + length)
        if closes <= opens:
            continue
        if opens <= now < closes:
            return None
        if opens > now:
            return opens


def _instant(local: datetime) -> datetime:
    """The UTC instant of an aware ``local`` time, the first if its hour repeats, and the moment the clocks jump past it
    if they skip it."""
    utc = local.astimezone(timezone.utc)
    wall = local.replace(tzinfo=None)
    if utc.astimezone(local.tzinfo).replace(tzinfo=None) == wall:
        return utc
    before = local.replace(fold=1).astimezone(timezone.utc)
    jump = bisect.bisect_left(range(int((utc - before).total_seconds())), True,
                              key=lambda s: (before + timedelta(seconds=s)).astimezone(local.tzinfo).replace(tzinfo=None)
                              >= wall)
    return before + timedelta(seconds=jump)


def _hours_zone(hours: dict) -> tzinfo:
    if "time_zone" in hours:
        return ZoneInfo(hours["time_zone"])
    sign, hh, mm = _UTC_OFFSET_RE.fullmatch(hours["utc_offset"]).groups()
    return timezone((1 if sign == "+" else -1) * timedelta(hours=int(hh), minutes=int(mm)))
