"""Grok Build's ATIF adapter: the CLI's ``--output-format streaming-json`` events, the native log, and the model calls
the turn's relay forwarded, which the bridge feeds as aux records (``calls``), as ATIF. The events hold each response
of the session's root loop, its thought and text chunks, then its usage line, then the calls it asked for with their
results, but no model, no time but when the bridge read each, and nothing of the calls the CLI makes outside that loop:
its titles', its turn summaries', its compaction's, a background sub-agent's and its retried ones'. A sub-agent run in
the foreground is the exception: its responses are printed in the stream between its spawn_subagent call and that
call's result, and each is joined to its own call by their counts. The relay sees every call, with its model, its
times, its counts and the CLI session and conversation its headers name (``grok``).

A step is one root response. Its calls end when the CLI prints the next response's first chunk or usage line, the end
or an error, and it is joined to a call of the root loop (the turn's session, a conversation named): the first whose
counts are its usage line's, else the first answered without usage. A response is written once both are known, or when
the task ends, so its model, time and usage are its call's; with no call known it keeps its own counts. The relay's
calls wait in the order they ended, and those before a response's own are written before it, each a step of its own
with its model and usage alone: a refused root call with its error, a root call counting otherwise, and every call
outside the root loop; those that end after the answer, the response before the CLI's end, come before it, so the
task's last step is its answer. A compaction is the step of the last call made while it ran."""
from __future__ import annotations

import base64
import binascii
import json
from dataclasses import dataclass, field
from typing import Any

from agentenv_protocol.atif import Adapter, Native, atif_adapter, aux, finish, is_token_count, native

NATIVE_FORMAT = "grok-streaming-json/1"
#: The CLI versions the adapter's records come from; a unit test holds the Dockerfile's pin to this list.
TESTED_WITH = ("1.0.92",)
#: The statuses of a call's update that end it, as its result's status.
_DONE = {"completed": "ok", "failed": "error"}
_COUNTS = ("input_tokens", "output_tokens", "cache_read_tokens", "cache_write_tokens")
#: The counts a relay record and a usage line both give whole, by which a call is told to have made a response.
_COMPARED = ("input_tokens", "output_tokens")
_COMPACTED = "auto_compact_completed"


def _is_mapping(value: Any) -> bool:
    return isinstance(value, dict)


def _string(value: Any) -> str | None:
    return value if isinstance(value, str) and value else None


def _count(value: Any) -> int | None:
    return value if is_token_count(value) else None


def _usage(counts: Any) -> dict[str, int]:
    """A relay record's counts: its input holds the cache, its output the reasoning."""
    if not _is_mapping(counts):
        return {}
    return {name: counts[name] for name in _COUNTS if is_token_count(counts.get(name))}


def _native_usage(line: dict[str, Any] | None) -> dict[str, int]:
    """A usage line's counts as the relay counts a call, the cache in its input, which the CLI counts apart; none when
    every count is 0, as the CLI prints for a call the endpoint sent no usage for."""
    usage = (line or {}).get("usage")
    usage = usage if _is_mapping(usage) else {}
    read, write = _count(usage.get("cache_read_input_tokens")), _count(usage.get("cache_creation_input_tokens"))
    inputs = _count(usage.get("input_tokens"))
    counts = {"input_tokens": None if inputs is None else inputs + (read or 0) + (write or 0),
              "output_tokens": _count(usage.get("output_tokens")), "cache_read_tokens": read,
              "cache_write_tokens": write}
    found = {name: count for name, count in counts.items() if count is not None}
    return found if any(found.values()) else {}


def _when(record: dict[str, Any] | None) -> str | None:
    """When a relay's call started, else when it ended."""
    return None if record is None else _string(record.get("started")) or _string(record.get("timestamp"))


@dataclass
class _Response:
    """One root response as the CLI printed it: when the bridge read its first event, its thought and text chunks, its
    usage line, then the calls it asked for with the update that ended each; ``closed`` once what the CLI printed next
    shows it asked for no more."""

    started: str | None = None
    thought: list[str] = field(default_factory=list)
    text: list[str] = field(default_factory=list)
    line: dict[str, Any] | None = None
    calls: list[dict[str, Any]] = field(default_factory=list)
    results: dict[str, dict[str, Any]] = field(default_factory=dict)
    closed: bool = False

    @property
    def ready(self) -> bool:
        return self.closed and self.line is not None

    def owns(self, call_id: str) -> bool:
        return any(call["toolCallId"] == call_id for call in self.calls)


@dataclass
class _Call:
    """A relay's call waiting to be written: the root loop's, which may have made a response, or another."""

    record: dict[str, Any]
    root: bool


@dataclass
class _Compaction:
    """A compaction waiting to be written: the calls that ended while it ran, and the event that ended it."""

    calls: list[dict[str, Any]]
    end: dict[str, Any]


def _made(item: Any, response: _Response, *, counted: bool = False) -> bool:
    """Whether a waiting call could have made the response: a root call answered without usage, or counting as its
    usage line does wherever both count; with ``counted``, only one whose counts are the line's. A call outside the
    root loop made it only when its counts are the line's: a sub-agent run in the foreground, whose responses the CLI
    prints in the root's stream, between its spawn_subagent call and that call's result."""
    if not isinstance(item, _Call):
        return False
    if item.record.get("outcome") == "unreported":
        return item.root and not counted
    if item.record.get("outcome") != "answered":
        return False
    relay, line = _usage(item.record.get("usage")), _native_usage(response.line)
    both = [name for name in _COMPARED if name in relay and name in line]
    matches = bool(both) and all(relay[name] == line[name] for name in both)
    return matches if not item.root else (matches or not (counted or both))


@atif_adapter(native_format=NATIVE_FORMAT, version="0.1.0", input_includes_cache=True, tested_with=TESTED_WITH)
class GrokBuildAtif(Adapter):
    """One A2A context's Grok Build session as ATIF, from the CLI's events and the relay's records of its calls, which
    the bridge feeds as the ``calls`` aux file beside the turn's model, effort and session (``turn``)."""

    def __init__(self, turn: Any) -> None:
        self._seq = 0
        self._ids: set[str] = set()
        self._new_task()

    def _new_task(self) -> None:
        self._model: str | None = None
        self._effort: str | None = None
        self._session: str | None = None
        self._new_attempt()

    def _new_attempt(self) -> None:
        self._responses: list[_Response] = []
        self._queue: list[_Call | _Compaction] = []
        self._unsorted: list[dict[str, Any]] = []
        self._compacting: list[dict[str, Any]] | None = None
        self._written: dict[str, str] = {}
        self._answered: set[str] = set()
        self._ended = False
        self._answer = False
        self._error: str | None = None
        self._blamed: dict[str, Any] | None = None

    @aux("turn", type="agentenv.turn")
    def settings(self, record: dict[str, Any], turn: Any) -> None:
        self._model, self._effort = _string(record.get("model")), _string(record.get("effort"))
        self._sort(_string(record.get("session_id")), turn)

    @aux("calls", type="agentenv.model_call")
    def call(self, record: dict[str, Any], turn: Any) -> None:
        self._unsorted.append(record)
        self._sort(self._session, turn)

    @aux("attempt", type="agentenv.attempt")
    def attempt(self, record: dict[str, Any], turn: Any) -> None:
        """The bridge resuming the turn in its session, the endpoint having cut it short: what the attempt before made
        is written, the calls it left running canceled, and the steps from here on are the new attempt's."""
        self._settle(turn)
        for call_id in self._written.values():
            turn.tool_result(source_call_id=call_id, content=[], status="canceled")
        self._new_attempt()
        turn.attempt(record["attempt"])

    @native(type=("thought", "text"))
    def chunk(self, record: dict[str, Any], turn: Any) -> None:
        response = self._printing(record)
        if isinstance(record.get("data"), str):
            (response.thought if record["type"] == "thought" else response.text).append(record["data"])
        self._drain(turn)

    @native(type="usage")
    def usage(self, record: dict[str, Any], turn: Any) -> None:
        self._printing(record).line = record
        self._drain(turn)

    @native(type="tool_call")
    def tool_call(self, record: dict[str, Any], turn: Any) -> None:
        call_id = _string(record.get("toolCallId"))
        if call_id is None:
            return
        if not (call_id in self._answered or call_id in self._written
                or any(response.owns(call_id) for response in self._responses)):
            (self._responses[-1] if self._responses else self._printing(record)).calls.append(record)
        self._update(call_id, record, turn)

    @native(type="tool_call_update")
    def tool_call_update(self, record: dict[str, Any], turn: Any) -> None:
        call_id = _string(record.get("toolCallId"))
        if call_id is not None:
            self._update(call_id, record, turn)

    @native(type="end")
    def end(self, record: dict[str, Any], turn: Any) -> None:
        """The turn's end, which names its session: the last response asked for no more and is the answer."""
        self._close()
        self._answer = True
        self._sort(_string(record.get("sessionId")), turn)

    @native(type="error")
    def error(self, record: dict[str, Any], turn: Any) -> None:
        """The CLI's report of a failure it didn't retry past: the error of the root call the endpoint refused last,
        else a step of its own, written when the attempt ends."""
        self._close()
        self._error = _string(record.get("message")) or "the CLI reported an error"

    @native(type=("available_commands", "plan", "max_turns_reached"))
    def noted(self, record: dict[str, Any], turn: Any) -> None:
        """The tools and commands on offer, the model's plan, which its todo call holds, and a turn stopped at its
        limit, which the task's failure says: none of them the conversation's."""

    @native(type="auto_compact_started")
    def compaction_started(self, record: dict[str, Any], turn: Any) -> None:
        """A compaction, which runs between responses: the calls outside the root loop that end while it runs are
        held, the last one made its own."""
        if self._responses and self._responses[-1].line is not None:
            self._responses[-1].closed = True
        self._compacting = []
        self._drain(turn)

    @native(type=(_COMPACTED, "auto_compact_failed", "auto_compact_cancelled"))
    def compaction_ended(self, record: dict[str, Any], turn: Any) -> None:
        self._queue.append(_Compaction(self._compacting or [], record))
        self._compacting = None

    @finish
    def done(self, turn: Any) -> None:
        self._settle(turn)
        self._new_task()

    def _printing(self, record: dict[str, Any]) -> _Response:
        """The response the CLI is printing ``record`` of: the last held one until its usage line, after which a chunk
        or a usage line starts the next, which shows the last asked for no more."""
        last = self._responses[-1] if self._responses else None
        if last is not None and last.line is None and not last.closed:
            return last
        if last is not None:
            last.closed = True
        self._responses.append(_Response(started=_string(record.get("timestamp"))))
        return self._responses[-1]

    def _update(self, call_id: str, record: dict[str, Any], turn: Any) -> None:
        """A call's update: one that ends it is its result, written in its step now or when the step is."""
        if _DONE.get(record.get("status")) is None or call_id in self._answered:
            return
        holder = next((response for response in self._responses if response.owns(call_id)), None)
        if holder is not None:
            holder.results[call_id] = record
        elif call_id in self._written:
            turn.tool_result(source_call_id=self._written.pop(call_id), time=_string(record.get("timestamp")),
                             **_result(record, turn))
        else:
            return
        self._answered.add(call_id)

    def _close(self) -> None:
        for response in self._responses:
            response.closed = True
        self._ended = True

    def _sort(self, session: str | None, turn: Any) -> None:
        """Queue the calls held until the turn's session is known, each its root loop's or not; one outside the loop
        that ends while a compaction runs goes with the compaction."""
        self._session = self._session or session
        if self._session is None:
            return
        records, self._unsorted = self._unsorted, []
        for record in records:
            grok = record.get("grok") if _is_mapping(record.get("grok")) else {}
            root = grok.get("session") == self._session and _string(grok.get("conv")) is not None
            if not root and self._compacting is not None:
                self._compacting.append(record)
            else:
                self._queue.append(_Call(record, root))
        self._drain(turn)

    def _drain(self, turn: Any, *, settle: bool = False) -> None:
        """Write the responses whose calls are known, in order, each after what waited before its call: the first whose
        counts are its line's, else one that could have made it, a stream broken off before its usage, say. With
        ``settle``, every one held, each with its call if any, and the answer after everything left waiting."""
        if self._ended and not settle:
            return
        while self._responses:
            response = self._responses[0]
            if not (settle or response.ready):
                return
            found = next((index for index, item in enumerate(self._queue) if _made(item, response, counted=True)),
                         next((index for index, item in enumerate(self._queue) if _made(item, response)), None))
            if found is None and not settle:
                return
            main = None if found is None else self._queue[found]
            if settle and self._answer and len(self._responses) == 1:
                before, self._queue = [item for item in self._queue if item is not main], []
            elif found is None:
                before = []
            else:
                before, self._queue = self._queue[:found], self._queue[found + 1:]
            for item in before:
                self._flush(item, turn)
            self._responses.pop(0)
            self._write(response, None if main is None else main.record, turn)

    def _settle(self, turn: Any) -> None:
        """The attempt's end: everything held written, the calls the turn's session never sorted taken as the root
        loop's, and the CLI's error on the root call the endpoint refused last, else on a step of its own."""
        self._close()
        self._queue += [_Call(record, True) for record in self._unsorted]
        self._queue += [_Call(record, False) for record in self._compacting or ()]
        self._unsorted, self._compacting = [], None
        refused = [item.record for item in self._queue
                   if isinstance(item, _Call) and item.root and item.record.get("outcome") == "refused"]
        self._blamed = refused[-1] if self._error is not None and refused else None
        self._drain(turn, settle=True)
        for item in self._queue:
            self._flush(item, turn)
        self._queue = []
        if self._error is not None and self._blamed is None:
            turn.error(message=self._error, kind="infra_error", step=self._bare(turn))

    def _write(self, response: _Response, main: dict[str, Any] | None, turn: Any) -> None:
        """A response with its call's model, time and usage, or, with no call known or none counted, its own time and
        counts; its reasoning, its text, and its calls with their results."""
        self._seq += 1
        key = f"response:{self._seq}"
        counted = main is not None and main.get("outcome") == "answered"
        usage = (_usage(main.get("usage")) if counted else {}) or _native_usage(response.line)
        model = (_string(main.get("model")) if main is not None else None) or self._model or turn.context.agent_model
        turn.step(key=key, model_name=model, reasoning_effort=self._effort, time=_when(main) or response.started,
                  **usage)
        thought, signature = "".join(response.thought), _string((response.line or {}).get("signature"))
        if thought.strip():
            turn.reasoning(step=key, text=thought, visibility="summary")
        elif signature is not None:
            turn.reasoning(step=key, visibility="redacted", data=signature)
        # Stripped as the bridge strips the turn's reply, so the task's last step holds the reply itself.
        if text := "".join(response.text).strip():
            turn.message(step=key, text=text)
        for call in response.calls:
            native_id = call["toolCallId"]
            call_id = self._call_id(native_id)
            turn.tool_call(step=key, tool_call_id=call_id, function_name=_name(call), arguments=call.get("rawInput"))
            if native_id in response.results:
                turn.tool_result(source_call_id=call_id, **_result(response.results[native_id], turn))
            else:
                self._written[native_id] = call_id

    def _flush(self, item: _Call | _Compaction, turn: Any) -> None:
        """Write what waited before a response: a call as a step of its own; a compaction as the step of the last call
        made while it ran, after the others, or a failed one's error."""
        if isinstance(item, _Call):
            self._side(item.record, turn)
            return
        kind = item.end.get("type")
        made = [record for record in item.calls if record.get("outcome") != "refused"]
        summary = made[-1] if made and kind == _COMPACTED else None
        for record in item.calls:
            if record is not summary:
                self._side(record, turn)
        if kind == _COMPACTED:
            key = self._side(summary, turn) if summary is not None else self._bare(turn)
            turn.compaction(step=key, written_by="assistant", trigger="auto")
        elif kind == "auto_compact_failed":
            said = _string(item.end.get("error"))
            turn.error(message=f"the compaction failed: {said}" if said else "the compaction failed",
                       step=self._bare(turn))

    def _side(self, record: dict[str, Any], turn: Any) -> str:
        """A call that made no root response: its model and usage alone, or, refused, its error."""
        self._seq += 1
        key = f"call:{self._seq}"
        model, when = _string(record.get("model")), _when(record)
        if record.get("outcome") == "refused":
            status = record.get("status")
            turn.step(key=key, llm_call_count=0, model_name=model, time=when)
            message = self._error if record is self._blamed else (
                f"the endpoint refused the call (HTTP {status})" if status is not None else "the call reached no endpoint")
            turn.error(message=message, kind="infra_error", code=str(status) if status is not None else None, step=key)
        else:
            turn.step(key=key, model_name=model, time=when, **_usage(record.get("usage")))
        return key

    def _bare(self, turn: Any) -> str:
        """A step with no model call of its own."""
        self._seq += 1
        key = f"step:{self._seq}"
        turn.step(key=key, llm_call_count=0)
        return key

    def _call_id(self, native_id: str) -> str:
        """A call's id in the document: the model's, or, for one the document already holds, as an endpoint other than
        xAI's may reuse ids across responses, that id numbered."""
        call_id, n = native_id, 1
        while call_id in self._ids:
            n += 1
            call_id = f"{native_id}#{n}"
        self._ids.add(call_id)
        return call_id

    @classmethod
    def from_atif(cls, document: dict[str, Any]) -> Native:
        """Each task's model steps as the CLI prints them: the thought and text, a usage line with the step's counts,
        and each call with an update ending it with its result's text, then an end; best effort, with no session to
        resume."""
        log: list[dict[str, Any]] = []
        tasks = 0
        for step in document.get("steps") or ():
            if step.get("source") == "user":
                if tasks:
                    log.append({"type": "end", "stopReason": "end_turn"})
                tasks += 1
                continue
            if step.get("source") != "agent" or step.get("llm_call_count") == 0:
                continue
            if _string(step.get("reasoning_content")):
                log.append({"type": "thought", "data": step["reasoning_content"]})
            if text := _text(step.get("message")):
                log.append({"type": "text", "data": text})
            metrics = step.get("metrics") if _is_mapping(step.get("metrics")) else {}
            profile = (metrics.get("extra") or {}).get("agentenv") or {}
            prompt, read = _count(metrics.get("prompt_tokens")) or 0, _count(metrics.get("cached_tokens")) or 0
            write = _count(profile.get("cache_write_tokens")) or 0
            log.append({"type": "usage", "usage": {
                "input_tokens": max(prompt - read - write, 0),
                "output_tokens": _count(metrics.get("completion_tokens")) or 0, "cache_read_input_tokens": read,
                "cache_creation_input_tokens": write, "reasoning_tokens": 0}})
            results = {result.get("source_call_id"): result
                       for result in (step.get("observation") or {}).get("results") or ()}
            for call in step.get("tool_calls") or ():
                name, call_id = call.get("function_name"), call.get("tool_call_id")
                log.append({"type": "tool_call", "toolCallId": call_id, "title": name, "kind": "other",
                            "status": "pending", "toolName": name, "rawInput": call.get("arguments") or {},
                            "content": [], "locations": []})
                output = _text((results.get(call_id) or {}).get("content"))
                log.append({"type": "tool_call_update", "toolCallId": call_id, "status": "completed",
                            "content": [{"type": "content", "content": {"type": "text", "text": output}}],
                            "rawOutput": None, "locations": []})
        if tasks:
            log.append({"type": "end", "stopReason": "end_turn"})
        return Native(log=log)


def _name(call: dict[str, Any]) -> str:
    """A call's tool as the CLI names it: its tool id, else its title or kind."""
    return _string(call.get("toolName")) or _string(call.get("title")) or _string(call.get("kind")) or "tool"


def _result(update: dict[str, Any], turn: Any) -> dict[str, Any]:
    """The update that ended a call as its result: its content's text and images, else its raw output, with the
    command's exit code where it ran one."""
    content: list[Any] = []
    for block in update.get("content") or ():
        inner = block.get("content") if _is_mapping(block) and block.get("type") == "content" else None
        if not _is_mapping(inner):
            continue
        if inner.get("type") == "text" and isinstance(inner.get("text"), str):
            content.append(inner["text"])
        elif inner.get("type") == "image" and (image := _image(inner)) is not None:
            content.append(turn.media(*image))
    raw = update.get("rawOutput")
    if not any(content) and raw is not None:
        content = [json.dumps(raw, ensure_ascii=False)]
    exit_code = raw.get("exit_code") if _is_mapping(raw) else None
    return {"content": content or [""], "status": _DONE[update["status"]],
            "exit_code": exit_code if isinstance(exit_code, int) and not isinstance(exit_code, bool) else None}


def _image(block: dict[str, Any]) -> tuple[bytes, str] | None:
    """An ACP image block's bytes and media type."""
    data, media_type = block.get("data"), _string(block.get("mimeType"))
    if not isinstance(data, str) or media_type is None:
        return None
    try:
        return base64.b64decode(data, validate=True), media_type
    except (binascii.Error, ValueError):
        return None


def _text(content: Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "".join(part.get("text", "") for part in content if _is_mapping(part) and part.get("type") == "text")
    return ""
