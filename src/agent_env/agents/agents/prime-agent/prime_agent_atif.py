"""Prime Agent's ATIF adapter. The ``--mode json`` events the CLI prints are the native copy, but they hold its root
loop alone, so the steps come from its session logs, which the bridge tails as aux records (``session``): the root
session's and each subagent's, a log of its own under ``session-artifacts`` naming its parent's session. Each model
call is one assistant message holding the whole response (thinking, text, tool calls), the model, the request's start
and its usage, whose input the CLI counts without the prompt cache, so ``counted`` adds it back as the turn's usage
does; a call's results are the ``toolResult`` messages after it, by call id.

A subagent is the model's ``rlm.spawn`` in a ``python_repl`` cell: its trajectory hangs off the cell that started it,
the latest of its parent's calls (a ``python_repl`` one first) still waiting on its result that started before the
subagent did, each call starting one at most. A subagent no such call is left for, as when its cell moved to the
background and answered before the subagent was read, has its steps in its parent's trajectory.

What only the bridge knows comes as aux records too: the turn's model and the level the CLI runs it at (``turn``),
each resume of a turn the endpoint cut short (``attempt``), and each model call the turn's relay forwarded
(``calls``), from whose usage and price a model call no session log holds gets a step of its own at the task's end.
A call the CLI ended with an error, no usage and no content is one the endpoint refused: a step with no model call,
holding the error."""
from __future__ import annotations

import base64
import binascii
from collections import Counter
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Mapping

from agentenv_protocol.atif import Adapter, Native, atif_adapter, aux, finish, is_token_count, native

NATIVE_FORMAT = "prime-agent-json/1"
#: The CLI versions the adapter reads; a unit test holds the Dockerfile's pin to this list.
TESTED_WITH = ("0.10.10",)
#: The aux files the bridge feeds: each session log record, each relay call, the turn's settings and each resume.
SESSION, CALLS, TURN, ATTEMPT = "session", "calls", "turn", "attempt"
_USAGE = ("input", "output", "cacheRead", "cacheWrite", "totalTokens")
#: What the CLI's Chat Completions client writes as a thinking block's signature when the text came in one of these
#: fields: the field's name, for replay, not a provider's signature.
_REASONING_FIELDS = frozenset({"reasoning", "reasoning_content", "reasoning_text"})
_ENDED = ("error", "aborted")
#: The CLI's one native tool, which runs the model's code, ``rlm.spawn`` among it.
_PYTHON = ("python_repl", "python", "ipython")
#: The custom messages the CLI keeps out of the model's context, its own bookkeeping
#: (crates/pa-core/src/session_engine/messages.rs ``convert_to_llm``); every other one reaches the model as a user
#: message, the harness digest it writes before each prompt among them.
_UNSEEN = frozenset({"session_slash_command", "session_slash_command_result", "compaction_outcome",
                     "mcp_connection_outcome", "refinement_outcome", "provider_retry_outcome", "model_prompt_error",
                     "skill_problems", "model_resolution_warning"})


def counted(usage: Mapping[str, Any]) -> tuple[int, int, int, int] | None:
    """A usage's input counting its cache, output, cache reads and cache writes; None when all are zero, as the CLI
    records a call whose endpoint reported none. Its input is the prompt less the cache
    (crates/pa-ai/src/providers/openai_completions/convert.rs ``parse_chunk_usage``), so the cache is added back."""
    input, output, read, write, _ = (int(usage.get(key) or 0) for key in _USAGE)
    if not any((input, output, read, write)):
        return None
    return input + read + write, output, read, write


def _is_mapping(value: Any) -> bool:
    return isinstance(value, dict)


def _string(value: Any) -> str | None:
    return value if isinstance(value, str) and value else None


def _iso(millis: Any) -> str | None:
    """A message's time, milliseconds since the epoch, as the builder writes times."""
    if not isinstance(millis, int) or isinstance(millis, bool):
        return None
    seconds, rest = divmod(millis, 1000)
    return datetime.fromtimestamp(seconds, tz=timezone.utc).strftime("%Y-%m-%dT%H:%M:%S") + f".{rest:03d}Z"


def _millis(value: Any) -> int | None:
    """An entry's ISO-8601 time as milliseconds since the epoch."""
    try:
        instant = datetime.fromisoformat(value.replace("Z", "+00:00")) if isinstance(value, str) else None
    except ValueError:
        return None
    return None if instant is None else round(instant.timestamp() * 1000)


def _counts(usage: Any) -> dict[str, Any]:
    """A usage's counts and cost as a step takes them: none when the CLI recorded none, its cost only when the CLI
    priced it, from models.json's rates or the endpoint's own figure."""
    tokens = counted(usage) if _is_mapping(usage) else None
    if tokens is None:
        return {}
    counts: dict[str, Any] = dict(zip(("input_tokens", "output_tokens", "cache_read_tokens", "cache_write_tokens"),
                                      tokens))
    cost = (usage.get("cost") or {}).get("total")
    if isinstance(cost, (int, float)) and not isinstance(cost, bool) and cost > 0:
        counts.update(cost_usd=cost, cost_source="harness")
    return counts


@dataclass
class _Session:
    """A session log the context's tasks read: whose trajectory its steps go to (None, the root's), what it runs at,
    and its calls still waiting on a result, with when each one's response started."""

    id: str
    parent: str | None
    agent: str | None = None
    held: bool = False
    name: str | None = None
    model: str | None = None
    level: str | None = None
    waiting: dict[str, tuple[str, int]] = field(default_factory=dict)
    open: dict[str, list[str]] = field(default_factory=dict)
    buffer: list[dict[str, Any]] = field(default_factory=list)


@atif_adapter(native_format=NATIVE_FORMAT, version="0.1.0", input_includes_cache=True, tested_with=TESTED_WITH)
class PrimeAgentAtif(Adapter):
    """One A2A context's Prime Agent sessions as ATIF: a step per model call, from the session logs the bridge tails."""

    def __init__(self, turn: Any) -> None:
        self._seq = 0
        self._ids: set[str] = set()
        self._sessions: dict[str, _Session] = {}
        self._new_task()

    def _new_task(self) -> None:
        self._effort: str | None = None
        self._prompted = False
        self._pending: set[str] = set()
        self._spawned: set[str] = set()
        self._relayed: list[dict[str, Any]] = []
        self._stepped: Counter[tuple[int, int] | None] = Counter()

    @native()
    def event(self, record: dict[str, Any], turn: Any) -> None:
        """A ``--mode json`` event: the root loop's messages, which its session log holds as well, and its
        lifecycle, nothing ATIF holds beyond them."""

    @aux(TURN, type="agentenv.turn")
    def settings(self, record: dict[str, Any], turn: Any) -> None:
        self._effort = _string(record.get("effort"))

    @aux(ATTEMPT, type="agentenv.attempt")
    def attempt(self, record: dict[str, Any], turn: Any) -> None:
        if is_token_count(record.get("attempt")):
            turn.attempt(record["attempt"])

    @aux(CALLS, type="agentenv.model_call")
    def relayed(self, record: dict[str, Any], turn: Any) -> None:
        if record.get("outcome") in ("answered", "unreported"):
            self._relayed.append(record)

    @aux(SESSION, type="prime.session")
    def session(self, record: dict[str, Any], turn: Any) -> None:
        entry, session_id = record.get("entry"), _string(record.get("session"))
        if not _is_mapping(entry) or session_id is None:
            return
        state = self._sessions.get(session_id)
        if state is None:
            parent = _string(record.get("parent"))
            state = self._sessions[session_id] = _Session(session_id, parent, held=parent is not None)
        if state.held:
            state.buffer.append(entry)
            self._place(state, turn)
            return
        self._entry(state, entry, turn)

    @finish
    def end(self, turn: Any) -> None:
        """Write what the task holds: the subagents never placed under a call, in their parents' trajectories, and a
        step for each relayed model call no session's step accounts for."""
        while held := [state for state in self._sessions.values() if state.held and not self._parent_held(state)]:
            for state in held:
                self._unplaced(state, turn)
        unaccounted = self._stepped
        for record in self._relayed:
            usage = record.get("usage") if _is_mapping(record.get("usage")) else None
            key = _relayed_key(usage)
            if unaccounted[key] > 0:
                unaccounted[key] -= 1
                continue
            step = self._key("call")
            counts = {}
            if usage is not None:
                counts = {"input_tokens": usage.get("input_tokens"), "output_tokens": usage.get("output_tokens"),
                          "cache_read_tokens": usage.get("cache_read_tokens"),
                          "cache_write_tokens": usage.get("cache_write_tokens")}
                if usage.get("input_includes_cache") is False:
                    counts["input_tokens"] = key[0] if key is not None else None
            counts = {name: value for name, value in counts.items() if is_token_count(value)}
            cost = record.get("cost_usd")
            if isinstance(cost, (int, float)) and not isinstance(cost, bool) and cost > 0:
                counts.update(cost_usd=float(cost), cost_source="harness")
            turn.step(key=step, model_name=_string(record.get("model")), time=_string(record.get("timestamp")),
                      **counts)
        self._new_task()

    # A session log's entries (crates/pa-types/src/session.rs ``FileEntry``)

    def _entry(self, state: _Session, entry: dict[str, Any], turn: Any) -> None:
        kind = entry.get("type")
        if kind == "session_info":
            state.name = _string(entry.get("name")) or state.name
        elif kind == "model_change":
            state.model = _string(entry.get("modelId")) or state.model
        elif kind == "thinking_level_change":
            state.level = _string(entry.get("thinkingLevel")) or state.level
        elif kind == "compaction":
            self._compaction(state, entry, turn)
        elif kind == "custom_message" and entry.get("customType") not in _UNSEEN:
            self._harness_message(state, entry.get("content"), entry.get("timestamp"), turn)
        elif kind == "message" and _is_mapping(entry.get("message")):
            message = entry["message"]
            role = message.get("role")
            if role == "assistant":
                self._assistant(state, entry, message, turn)
            elif role == "toolResult":
                self._result(state, message, turn)
            elif role == "user":
                self._user(state, message, turn)
            elif role == "custom" and message.get("customType") not in _UNSEEN:
                self._harness_message(state, message.get("content"), _iso(message.get("timestamp")), turn)

    def _assistant(self, state: _Session, entry: dict[str, Any], message: dict[str, Any], turn: Any) -> None:
        """A model call's step, named by the model as called, which a refused call has too. A response that ended in
        an error or was aborted has its calls left out: the CLI runs none of them. One cut off before its usage came
        is still a model call, holding what it streamed: only a call with nothing streamed was refused."""
        when_ms = message.get("timestamp") if isinstance(message.get("timestamp"), int) else None
        for child in self._children(state):
            if (started := _started(child)) is not None and when_ms is not None and started < when_ms:
                self._unplaced(child, turn)
        key = self._step_key(state, entry)
        agent, model = state.agent, _string(message.get("model")) or state.model
        when, stop, usage = _iso(when_ms), message.get("stopReason"), message.get("usage")
        error = message.get("errorMessage") or ("Prime Agent aborted the run" if stop == "aborted" else
                                                "Prime Agent reported a model error")
        kind = "infra_error" if stop == "error" else "agent_error"
        blocks = [block for block in message.get("content") or () if _is_mapping(block)]
        tokens = counted(usage) if _is_mapping(usage) else None
        if stop == "error" and tokens is None and not any(_visible(block) for block in blocks):
            turn.step(key=key, llm_call_count=0, model_name=model, time=when, agent=agent)
            turn.error(message=error, kind=kind, step=key, agent=agent)
            return
        level = (self._effort or state.level) if state.parent is None else state.level
        turn.step(key=key, model_name=model, reasoning_effort=None if level in (None, "off") else level, time=when,
                  agent=agent, **_counts(usage))
        self._stepped[tokens[:2] if tokens is not None else None] += 1
        for block in blocks:
            if block.get("type") == "thinking":
                _reasoning(block, key, agent, turn)
        if text := "".join(block.get("text") or "" for block in blocks if block.get("type") == "text"):
            turn.message(step=key, text=text, agent=agent)
        if stop in _ENDED:
            turn.error(message=error, kind=kind, step=key, agent=agent)
            return
        for block in blocks:
            if block.get("type") == "toolCall" and _string(block.get("id")) and _string(block.get("name")):
                call_id = self._call_id(state, block["id"])
                turn.tool_call(step=key, tool_call_id=call_id, function_name=block["name"],
                               arguments=block.get("arguments"), agent=agent)
                self._pending.add(call_id)
                state.waiting[call_id] = (block["name"], when_ms or 0)
        for child in self._children(state):
            self._place(child, turn)

    def _result(self, state: _Session, message: dict[str, Any], turn: Any) -> None:
        """A call's result, after the subagent it started, if any, is declared under it: the spawning call is the
        latest still waiting that started before the subagent did."""
        call_id = self._answered(state, message.get("toolCallId"))
        if call_id is None:
            return
        for child in self._children(state):
            self._place(child, turn, only=call_id)
        state.waiting.pop(call_id, None)
        self._pending.discard(call_id)
        turn.tool_result(source_call_id=call_id, content=_content(message.get("content"), turn),
                         status="error" if message.get("isError") else "ok", time=_iso(message.get("timestamp")))

    def _user(self, state: _Session, message: dict[str, Any], turn: Any) -> None:
        """The root's first prompt of a task is the task's message, which the SDK writes; a later one is the prompt
        the bridge resumes a turn the endpoint cut short with. A subagent's prompt is in the call that spawned it."""
        if state.parent is not None:
            return
        if not self._prompted:
            self._prompted = True
            return
        self._harness_message(state, message.get("content"), _iso(message.get("timestamp")), turn)

    def _harness_message(self, state: _Session, content: Any, when: Any, turn: Any) -> None:
        """A message the CLI or the bridge put in the root's conversation: a notice, a resume prompt. A subagent's
        trajectory has no system steps, so one in a subagent's is left to its log."""
        if state.parent is None and (text := _text(content)):
            turn.system_message(text=text, time=_string(when))

    def _compaction(self, state: _Session, entry: dict[str, Any], turn: Any) -> None:
        """A compaction's summary call: its summary, its usage, and the model the session runs, which writes it."""
        key = self._step_key(state, entry)
        agent, when = state.agent, _string(entry.get("timestamp"))
        usage = entry.get("usage")
        tokens = counted(usage) if _is_mapping(usage) else None
        if _string(entry.get("summary")):
            turn.message(step=key, text=entry["summary"], time=when, agent=agent)
        turn.compaction(step=key, written_by="assistant",
                        trigger="manual" if _string(entry.get("customInstructions")) else "auto",
                        tokens_before=_count(entry.get("tokensBefore")), agent=agent)
        turn.step(key=key, model_name=state.model or turn.context.agent_model, time=when, agent=agent,
                  llm_call_count=0 if tokens is None and entry.get("fromHook") else 1, **_counts(usage))
        if tokens is not None or not entry.get("fromHook"):
            self._stepped[tokens[:2] if tokens is not None else None] += 1

    # Subagents

    def _children(self, state: _Session) -> list[_Session]:
        return [child for child in self._sessions.values() if child.held and child.parent == state.id]

    def _parent_held(self, state: _Session) -> bool:
        parent = self._sessions.get(state.parent or "")
        return parent is not None and parent.held

    def _place(self, child: _Session, turn: Any, only: str | None = None) -> None:
        """Declare ``child`` under the call that started it (``only``, when a result is about to end that call) and
        write what it holds, once a call is there to take it and the entry after its header is read: the name the CLI
        gives it, which it writes right after the header (crates/pa-cli/src/print_rlm.rs ``append_session_info``)."""
        parent, started = self._sessions.get(child.parent or ""), _started(child)
        if parent is None or parent.held or started is None or (len(child.buffer) < 2 and only is None):
            return
        candidates = [(name in _PYTHON, at, call_id) for call_id, (name, at) in parent.waiting.items()
                      if call_id in self._pending and call_id not in self._spawned and at <= started
                      and (only is None or call_id == only)]
        if not candidates:
            return
        call_id = max(candidates)[2]
        name = next((_string(entry.get("name")) for entry in child.buffer if entry.get("type") == "session_info"
                     and _string(entry.get("name"))), None)
        model = next((_string(entry["message"].get("model")) for entry in child.buffer
                      if entry.get("type") == "message" and _is_mapping(entry.get("message"))
                      and entry["message"].get("role") == "assistant"), None)
        turn.subagent(child.id, spawned_by=call_id, name=name, model_name=model)
        self._spawned.add(call_id)
        child.agent = child.id
        self._release(child, turn)

    def _unplaced(self, child: _Session, turn: Any) -> None:
        """A subagent whose spawning call answered before it was read: its steps in its parent's trajectory."""
        parent = self._sessions.get(child.parent or "")
        child.agent = parent.agent if parent is not None else None
        self._release(child, turn)

    def _release(self, child: _Session, turn: Any) -> None:
        child.held = False
        held, child.buffer = child.buffer, []
        for entry in held:
            self._entry(child, entry, turn)
        for grandchild in self._children(child):
            self._place(grandchild, turn)

    # Keys and ids

    def _key(self, kind: str) -> str:
        self._seq += 1
        return f"{kind}:{self._seq}"

    def _step_key(self, state: _Session, entry: dict[str, Any]) -> str:
        return f"{state.id}:{entry['id']}" if _string(entry.get("id")) else self._key(state.id)

    def _call_id(self, state: _Session, native_id: str) -> str:
        """A call's id in the document: the CLI's, or, for an id the document already holds, that id numbered. An
        endpoint may give ids again, in a later response, in another session's, or in the same one, as vLLM numbers
        each response's calls from zero (``functions.<name>:<index>``)."""
        call_id, n = native_id, 1
        while call_id in self._ids:
            n += 1
            call_id = f"{native_id}#{n}"
        self._ids.add(call_id)
        state.open.setdefault(native_id, []).append(call_id)
        return call_id

    def _answered(self, state: _Session, native_id: Any) -> str | None:
        """The call a result answers: the first of the session's calls under its id still open, as the CLI reports a
        response's results in call order; None for a call this task didn't make, such as one an earlier run left
        unanswered."""
        open_calls = state.open.get(native_id) if isinstance(native_id, str) else None
        call_id = open_calls.pop(0) if open_calls else None
        return call_id if call_id in self._pending else None

    @classmethod
    def from_atif(cls, document: dict[str, Any]) -> Native:
        """Each task as the CLI's ``--mode json`` events: the user's message, a message_end per agent step with its
        reasoning, text, calls and usage (the CLI's input, the prompt less its cache), one per result, and agent_end;
        best effort, no session file."""
        log: list[dict[str, Any]] = []
        for step in document.get("steps") or ():
            when = _millis(step.get("timestamp"))
            if step.get("source") == "user":
                if log:
                    log.append({"type": "agent_end", "messages": []})
                log += [{"type": "agent_start"}, {"type": "message_end", "message": {
                    "role": "user", "content": _text(step.get("message")), "timestamp": when}}]
                continue
            if step.get("source") != "agent":
                continue
            calls = [call for call in step.get("tool_calls") or () if _is_mapping(call)]
            content: list[dict[str, Any]] = []
            if _string(step.get("reasoning_content")):
                content.append({"type": "thinking", "thinking": step["reasoning_content"]})
            if text := _text(step.get("message")):
                content.append({"type": "text", "text": text})
            content += [{"type": "toolCall", "id": call.get("tool_call_id"), "name": call.get("function_name"),
                         "arguments": call.get("arguments") or {}} for call in calls]
            log.append({"type": "message_end", "message": {
                "role": "assistant", "content": content, "model": step.get("model_name"),
                "usage": _native_usage(step.get("metrics")), "stopReason": "toolUse" if calls else "stop",
                "timestamp": when}})
            for result in (step.get("observation") or {}).get("results") or ():
                log.append({"type": "message_end", "message": {
                    "role": "toolResult", "toolCallId": result.get("source_call_id"),
                    "content": [{"type": "text", "text": _text(result.get("content"))}], "isError": False,
                    "timestamp": when}})
        if log:
            log.append({"type": "agent_end", "messages": []})
        return Native(log=log)


def _started(child: _Session) -> int | None:
    """When a held subagent started, by the header its log begins with."""
    header = next((entry for entry in child.buffer if entry.get("type") == "session"), None)
    return _millis(header.get("timestamp")) if header is not None else None


def _relayed_key(usage: Mapping[str, Any] | None) -> tuple[int, int] | None:
    """A relayed call's input counting its cache and its output, as a step's counts give them; None without usage."""
    if usage is None or not is_token_count(usage.get("input_tokens")) or not is_token_count(usage.get("output_tokens")):
        return None
    inputs = usage["input_tokens"]
    if usage.get("input_includes_cache") is False:
        inputs += (usage.get("cache_read_tokens") or 0) + (usage.get("cache_write_tokens") or 0)
    return inputs, usage["output_tokens"]


def _visible(block: Mapping[str, Any]) -> bool:
    return bool(block.get("text") or block.get("thinking") or block.get("type") == "toolCall")


def _reasoning(block: dict[str, Any], key: str, agent: str | None, turn: Any) -> None:
    signature = _string(block.get("thinkingSignature"))
    if block.get("redacted"):
        turn.reasoning(step=key, visibility="redacted", data=signature, agent=agent)
        return
    text = _string(block.get("thinking"))
    turn.reasoning(step=key, text=text, visibility="raw" if text else "omitted",
                   signature=None if signature in _REASONING_FIELDS else signature, agent=agent)


def _content(blocks: Any, turn: Any) -> list[Any]:
    """A tool result's content as the model reads it: its text blocks joined by lines, then each image as a media
    file."""
    blocks = [block for block in blocks or () if _is_mapping(block)]
    parts: list[Any] = []
    if text := "\n".join(block["text"] for block in blocks if block.get("type") == "text"
                         and isinstance(block.get("text"), str)):
        parts.append(text)
    for block in blocks:
        if block.get("type") == "image" and (media := _media(block, turn)) is not None:
            parts.append(media)
    return parts or [""]


def _media(block: dict[str, Any], turn: Any) -> Any:
    media_type, data = _string(block.get("mimeType")), _string(block.get("data"))
    if media_type is None or data is None or "/" not in media_type:
        return None
    try:
        return turn.media(base64.b64decode(data, validate=True), media_type)
    except (binascii.Error, ValueError):
        return None


def _count(value: Any) -> int | None:
    return value if is_token_count(value) else None


def _native_usage(metrics: Any) -> dict[str, Any]:
    metrics = metrics if _is_mapping(metrics) else {}
    prompt, read, output = (metrics.get(key) if is_token_count(metrics.get(key)) else 0
                            for key in ("prompt_tokens", "cached_tokens", "completion_tokens"))
    cost = metrics.get("cost_usd") if isinstance(metrics.get("cost_usd"), (int, float)) else 0
    return {"input": max(0, prompt - read), "output": output, "cacheRead": read, "cacheWrite": 0,
            "totalTokens": prompt + output, "cost": {"total": cost}}


def _text(content: Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "".join(part.get("text", "") for part in content if _is_mapping(part) and part.get("type") == "text")
    return ""
