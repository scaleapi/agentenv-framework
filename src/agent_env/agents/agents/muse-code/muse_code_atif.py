"""Muse Code's ATIF adapter: the CLI's ``exec --json`` records, the native log; the records its root session's log
gains during the turn, which the bridge tails and feeds as aux records (``session``); and the model calls the turn's
relay forwarded (``calls``), as ATIF. The exec records hold each tool call's result with its outcome and the run's end
with its answer, but no tool arguments, no reasoning and no usage call by call. The session log holds each response of
the root loop: its reasoning (encrypted), its messages, its model and usage (``model_completed``), then the calls it
asked for with their arguments; but no time on the env's clock, since the CLI, a static binary, runs on real time, and
nothing of the calls its background reminders make, each in a session of its own. The relay sees every call, with its
time, the endpoint's name for its model, its counts and the CLI session and role its headers name (``muse``).

A step is one root response, joined to a relay call of the root loop (the turn's session, role ``main``): the first
whose counts are its ``model_completed``'s, else the first answered without usage. A response is written once that call
is known and the response is whole: its calls committed and each call's result in, or, asking for none, the log gone on
to the next response or the run's end; so its model, time and usage are its call's, and its results go in with it. One
no call joins keeps its own counts, at the task's end. The relay's calls wait in the order they ended, and those before
a response's own are written before it, each a step of its own with its model and usage alone: a refused root call with
its error, a root call counting otherwise, and every call outside the root loop, a reminder's; those that end after the
answer come before it, so the task's last step is its answer. A run that didn't complete ends on its reason: the error
of the root call the endpoint refused last, else a step of its own. The log's batch of results stands in for a result
the exec records never gave."""
from __future__ import annotations

import base64
import binascii
import json
from dataclasses import dataclass, field
from typing import Any

from agentenv_protocol.atif import Adapter, Native, atif_adapter, aux, finish, is_token_count, native

NATIVE_FORMAT = "muse-exec-json/1"
#: The CLI versions the adapter's records come from; a unit test holds the Dockerfile's pin to this list.
TESTED_WITH = ("1.4.25",)
_COUNTS = ("input_tokens", "output_tokens", "cache_read_tokens", "cache_write_tokens")
#: The counts a relay record and a ``model_completed`` both give whole, by which a call is told to have made a response.
_COMPARED = ("input_tokens", "output_tokens")
_ROOT_ROLE = "main"
#: A run event of the session log, as its records hold them.
_LOGGED = {"payload_type": "runtime.session", "payload.kind": "run"}
#: The exec records the copy needs nothing of, by their payload's kind.
_NOTED = ("command_accepted", "session_run_linked", "run_model_configured", "turn_input_user", "run_started",
          "task_stream_linked", "task_lifecycle", "run_output_delta", "run_usage")
#: The tools whose result is a JSON object naming the command's exit code.
_SHELLS = ("bash",)


def _is_mapping(value: Any) -> bool:
    return isinstance(value, dict)


def _string(value: Any) -> str | None:
    return value if isinstance(value, str) and value else None


def _count(value: Any) -> int | None:
    return value if is_token_count(value) else None


def _cost(call: dict[str, Any]) -> float | None:
    """A relay call's cost at its model's list prices, as the bridge priced it."""
    cost = call.get("cost_usd")
    return float(cost) if isinstance(cost, (int, float)) and not isinstance(cost, bool) else None


def _image(part: dict[str, Any]) -> tuple[bytes, str] | None:
    """An image a call's result handed the model: its bytes and media type."""
    data, media_type = part.get("base64_data"), _string(part.get("media_type"))
    if not isinstance(data, str) or media_type is None:
        return None
    try:
        return base64.b64decode(data, validate=True), media_type
    except (binascii.Error, ValueError):
        return None


def _effort(call: dict[str, Any] | None) -> str | None:
    """The reasoning effort a relay call's request asked for, as the bridge's ``describe_call`` read it."""
    described = call.get("muse") if call is not None else None
    return _string(described.get("effort")) if _is_mapping(described) else None


def _payload(record: dict[str, Any]) -> dict[str, Any]:
    payload = record.get("payload")
    return payload if _is_mapping(payload) else {}


def _event(record: dict[str, Any]) -> dict[str, Any]:
    event = _payload(record).get("event")
    return event if _is_mapping(event) else {}


def _usage(counts: Any) -> dict[str, int]:
    """A relay record's counts: its input holds the cache, its output the reasoning."""
    if not _is_mapping(counts):
        return {}
    return {name: counts[name] for name in _COUNTS if is_token_count(counts.get(name))}


def _logged_usage(completed: dict[str, Any] | None) -> dict[str, int]:
    """A ``model_completed``'s counts as the relay counts a call, the cache in its input, as the CLI counts it too;
    none when every count is 0."""
    usage = (completed or {}).get("usage")
    usage = usage if _is_mapping(usage) else {}
    read = _count(usage.get("cache_read_tokens"))
    counts = {"input_tokens": _count(usage.get("input_tokens")), "output_tokens": _count(usage.get("output_tokens")),
              "cache_read_tokens": read if read is not None else _count(usage.get("cached_tokens")),
              "cache_write_tokens": _count(usage.get("cache_write_tokens"))}
    found = {name: count for name, count in counts.items() if count is not None}
    return found if any(found.values()) else {}


def _when(record: dict[str, Any] | None) -> str | None:
    """When a relay's call started, else when it ended."""
    return None if record is None else _string(record.get("started")) or _string(record.get("timestamp"))


@dataclass
class _Response:
    """One root response as the session log holds it: its reasoning and messages, its ``model_completed``, then the
    calls it asked for; ``closed`` once the log has gone on past it."""

    response_id: str | None = None
    reasoning: list[dict[str, Any]] = field(default_factory=list)
    texts: list[str] = field(default_factory=list)
    completed: dict[str, Any] | None = None
    calls: list[dict[str, Any]] = field(default_factory=list)
    committed: bool = False
    closed: bool = False


@dataclass
class _Call:
    """A relay's call waiting to be written: the root loop's, which may have made a response, or another."""

    record: dict[str, Any]
    root: bool


def _made(item: _Call, response: _Response, *, counted: bool = False) -> bool:
    """Whether a waiting call could have made the response: a root call answered without usage, or counting as its
    ``model_completed`` does wherever both count; with ``counted``, only one whose counts are the response's."""
    if not item.root:
        return False
    if item.record.get("outcome") == "unreported":
        return not counted
    if item.record.get("outcome") != "answered":
        return False
    relay, logged = _usage(item.record.get("usage")), _logged_usage(response.completed)
    both = [name for name in _COMPARED if name in relay and name in logged]
    if both and all(relay[name] == logged[name] for name in both):
        return True
    return not (counted or both)


@atif_adapter(native_format=NATIVE_FORMAT, version="0.1.0", input_includes_cache=True, tested_with=TESTED_WITH)
class MuseCodeAtif(Adapter):
    """One A2A context's Muse Code session as ATIF, from the CLI's exec records, the root session's log records the
    bridge feeds as the ``session`` aux file and the relay's records of its calls (``calls``), beside the turn's model,
    effort and session (``turn``)."""

    def __init__(self, turn: Any) -> None:
        self._seq = 0
        self._new_task()

    def _new_task(self) -> None:
        self._model: str | None = None
        self._effort: str | None = None
        self._session: str | None = None
        self._new_attempt()

    def _new_attempt(self) -> None:
        self._responses: list[_Response] = []
        self._queue: list[_Call] = []
        self._unsorted: list[dict[str, Any]] = []
        self._written: set[str] = set()
        self._results: dict[str, dict[str, Any]] = {}
        self._logged: dict[str, str] = {}
        self._visible: dict[str, list[dict[str, Any]]] = {}
        self._ended = False
        self._terminal: str | None = None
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
        self._new_attempt()
        turn.attempt(record["attempt"])

    @aux("session", where={**_LOGGED, "payload.event.kind": "model_response_created"})
    def response_created(self, record: dict[str, Any], turn: Any) -> None:
        if self._responses:
            self._responses[-1].closed = True
        self._responses.append(_Response(response_id=_string(_event(record).get("response_id"))))
        self._drain(turn)

    @aux("session", where={**_LOGGED, "payload.event.kind": "reasoning_committed"})
    def reasoning(self, record: dict[str, Any], turn: Any) -> None:
        event = _event(record)
        self._responding(event).reasoning.append(event)

    @aux("session", where={**_LOGGED, "payload.event.kind": "assistant_message_committed"})
    def message(self, record: dict[str, Any], turn: Any) -> None:
        event = _event(record)
        if isinstance(event.get("text"), str):
            self._responding(event).texts.append(event["text"])

    @aux("session", where={**_LOGGED, "payload.event.kind": "model_completed"})
    def completed(self, record: dict[str, Any], turn: Any) -> None:
        """A response's model, usage and end, which name no response: the one being logged, else one of its own."""
        last = self._responses[-1] if self._responses else None
        if last is None or last.closed or last.completed is not None:
            self._responses.append(_Response())
        self._responses[-1].completed = _event(record)
        self._drain(turn)

    @aux("session", where={**_LOGGED, "payload.event.kind": "assistant_tool_calls_committed"})
    def tool_calls(self, record: dict[str, Any], turn: Any) -> None:
        event = _event(record)
        response = self._responding(event)
        response.calls += [call for call in event.get("tool_calls") or ()
                           if _is_mapping(call) and _string(call.get("call_id")) and _string(call.get("name"))]
        response.committed = True
        self._drain(turn)

    @aux("session", where={**_LOGGED, "payload.event.kind": "tool_result_batch_committed"})
    def results_logged(self, record: dict[str, Any], turn: Any) -> None:
        """The results the CLI handed the model, kept for a call the exec records give none for."""
        for result in _event(record).get("results") or ():
            if not _is_mapping(result):
                continue
            call_id = _string(result.get("tool_call_id")) or _string(result.get("call_id"))
            text = result.get("text") if isinstance(result.get("text"), str) else result.get("output")
            if call_id is not None and isinstance(text, str):
                self._logged[call_id] = text

    @aux("session", where={**_LOGGED, "payload.event.kind": "tool_result_model_visible_content"})
    def visible(self, record: dict[str, Any], turn: Any) -> None:
        """The images a call's result handed the model, a screenshot an MCP tool returned, say, which the log alone
        holds, right after the call's batch of results."""
        event = _event(record)
        call_id = _string(event.get("call_id"))
        if call_id is not None:
            self._visible.setdefault(call_id, []).extend(
                part for part in event.get("content") or () if _is_mapping(part) and part.get("kind") == "image")

    @aux("session", where={**_LOGGED, "payload.event.kind": "terminal"})
    def logged_end(self, record: dict[str, Any], turn: Any) -> None:
        event = _event(record)
        self._end(_string(event.get("terminal")), event.get("reason"))

    @native(where={"payload.kind": "tool_result"})
    def tool_result(self, record: dict[str, Any], turn: Any) -> None:
        payload = _payload(record)
        call_id = _string(payload.get("call_id"))
        if call_id is None or call_id in self._written:
            return
        self._results[call_id] = payload
        self._drain(turn)

    @native(where={"payload.kind": "run_terminal"})
    def terminal(self, record: dict[str, Any], turn: Any) -> None:
        """The run's end, with its answer, which the bridge replies with, and, failed or cancelled, its reason."""
        payload = _payload(record)
        self._end(_string(payload.get("terminal")), payload.get("reason"))

    @native(where={"payload.kind": _NOTED})
    def noted(self, record: dict[str, Any], turn: Any) -> None:
        """The run's bookkeeping: its command, model and prompt, its tasks' progress (each model call, tool call and
        reminder), its answer as streamed, which its terminal record holds whole, and its usage, which the relay
        counts call by call."""

    @finish
    def done(self, turn: Any) -> None:
        self._settle(turn)
        self._new_task()

    def _responding(self, event: dict[str, Any]) -> _Response:
        """The response a log record of ``event``'s belongs to: the last one, unless it names another, or the log has
        gone on past it."""
        named = _string(event.get("response_id"))
        last = self._responses[-1] if self._responses else None
        if last is not None and not last.closed and (named is None or last.response_id in (None, named)):
            last.response_id = last.response_id or named
            return last
        if last is not None:
            last.closed = True
        self._responses.append(_Response(response_id=named))
        return self._responses[-1]

    def _ready(self, response: _Response) -> bool:
        """Whether a response is whole: the log gone on past it, and, asking for calls, its calls committed, its model's
        end logged and each call's result in. The log goes on past a response with calls only after its results' batch
        and the images they handed the model."""
        if response.calls:
            return response.closed and response.completed is not None and response.committed and all(
                call["call_id"] in self._results for call in response.calls)
        return response.closed

    def _end(self, terminal: str | None, reason: Any) -> None:
        """The run's end, from its exec record or its log, whichever comes first: what's held is written at the
        attempt's end, and a run that didn't complete carries its reason, as the bridge's error does. The response
        being logged stays open, as the log, read apart from the exec records, may still hold the rest of it."""
        if self._ended:
            return
        self._ended, self._terminal = True, terminal
        if terminal != "completed":
            self._error = _string(reason) or f"the run {terminal or 'ended'}"

    def _sort(self, session: str | None, turn: Any) -> None:
        """Queue the calls held until the turn's session is known, each its root loop's or not."""
        self._session = self._session or session
        if self._session is None:
            return
        records, self._unsorted = self._unsorted, []
        for record in records:
            muse = record.get("muse") if _is_mapping(record.get("muse")) else {}
            self._queue.append(_Call(record, muse.get("session") == self._session and muse.get("role") == _ROOT_ROLE))
        self._drain(turn)

    def _drain(self, turn: Any, *, settle: bool = False) -> None:
        """Write the whole responses whose calls are known, in order, each after what waited before its call: the first
        whose counts are its own, else one that could have made it, a stream cut before its usage, say. With
        ``settle``, every one held, each with its call if any, and the answer after everything left waiting."""
        if self._ended and not settle:
            return
        while self._responses:
            response = self._responses[0]
            if not (settle or self._ready(response)):
                return
            found = next((index for index, item in enumerate(self._queue) if _made(item, response, counted=True)),
                         next((index for index, item in enumerate(self._queue) if _made(item, response)), None))
            if found is None and not settle:
                return
            main = None if found is None else self._queue[found]
            if settle and self._terminal == "completed" and len(self._responses) == 1:
                before, self._queue = [item for item in self._queue if item is not main], []
            elif found is None:
                before = []
            else:
                before, self._queue = self._queue[:found], self._queue[found + 1:]
            for item in before:
                self._side(item.record, turn)
            self._responses.pop(0)
            self._write(response, None if main is None else main.record, turn)

    def _settle(self, turn: Any) -> None:
        """The attempt's end: everything held written, the calls the turn's session never sorted taken as the root
        loop's, and a run that didn't complete its error, on the root call the endpoint refused last, else on a step of
        its own."""
        for response in self._responses:
            response.closed = True
        self._queue += [_Call(record, True) for record in self._unsorted]
        self._unsorted = []
        refused = [item.record for item in self._queue if item.root and item.record.get("outcome") == "refused"]
        self._blamed = refused[-1] if self._error is not None and refused else None
        self._drain(turn, settle=True)
        for item in self._queue:
            self._side(item.record, turn)
        self._queue = []
        if self._error is not None and self._blamed is None:
            turn.error(message=self._error, kind="agent_error", step=self._bare(turn))

    def _write(self, response: _Response, main: dict[str, Any] | None, turn: Any) -> None:
        """A response with its call's model, time and usage, or, with no call known or none counted, its own counts;
        its reasoning, its messages, and its calls, each with the result the exec records gave, else the log's, else,
        the attempt over without one, canceled."""
        self._seq += 1
        key = f"response:{self._seq}"
        counted = main is not None and main.get("outcome") == "answered"
        usage = (_usage(main.get("usage")) if counted else {}) or _logged_usage(response.completed)
        if counted and (cost := _cost(main)) is not None:
            usage.update(cost_usd=cost, cost_source="harness")
        model = ((_string(main.get("model")) if main is not None else None) or self._model
                 or _string((response.completed or {}).get("model")) or turn.context.agent_model)
        turn.step(key=key, model_name=model, reasoning_effort=_effort(main) or self._effort, time=_when(main), **usage)
        for block in response.reasoning:
            text, ciphertext = _string(block.get("text")), _string(block.get("encrypted_content"))
            visibility = "summary" if text else "redacted" if ciphertext else "omitted"
            turn.reasoning(step=key, text=text, visibility=visibility,
                           data=ciphertext if visibility == "redacted" else None)
        # Stripped as the bridge strips the turn's reply, so the task's last step holds the reply itself.
        if text := "\n\n".join(part.strip() for part in response.texts if part.strip()):
            turn.message(step=key, text=text)
        for call in response.calls:
            call_id = call["call_id"]
            turn.tool_call(step=key, tool_call_id=call_id, function_name=call["name"],
                           arguments=_arguments(call.get("args")))
            self._written.add(call_id)
            if call_id in self._results:
                self._result(call, self._results.pop(call_id), turn)
            elif call_id in self._logged:
                self._result(call, {"text": self._logged[call_id]}, turn)
            else:
                turn.tool_result(source_call_id=call_id, content=[], status="canceled")

    def _result(self, call: dict[str, Any], payload: dict[str, Any], turn: Any) -> None:
        """A call's result as the CLI gave the model its text, an error unless its outcome was a success, with the
        command's exit code where it ran one."""
        text = payload.get("text") if isinstance(payload.get("text"), str) else ""
        facts = payload.get("correlation_facts") if _is_mapping(payload.get("correlation_facts")) else {}
        images = [turn.media(*image) for part in self._visible.pop(call["call_id"], ()) if (image := _image(part))]
        turn.tool_result(source_call_id=call["call_id"], content=[text, *images],
                         status="ok" if facts.get("outcome") in (None, "success") else "error",
                         exit_code=_exit_code(call["name"], text))

    def _side(self, record: dict[str, Any], turn: Any) -> str:
        """A call that made no root response: its model and usage alone, or, refused, its error."""
        self._seq += 1
        key = f"call:{self._seq}"
        model, when = _string(record.get("model")), _when(record)
        if record.get("outcome") == "refused":
            status = record.get("status")
            turn.step(key=key, llm_call_count=0, model_name=model, time=when)
            refusal = ("the call reached no endpoint" if status is None
                       else f"the endpoint refused the call (HTTP {status})")
            message = self._error if record is self._blamed else refusal
            turn.error(message=message, kind="infra_error", code=str(status) if status is not None else None, step=key)
        else:
            usage = _usage(record.get("usage"))
            if (cost := _cost(record)) is not None:
                usage.update(cost_usd=cost, cost_source="harness")
            turn.step(key=key, model_name=model, reasoning_effort=_effort(record), time=when, **usage)
        return key

    def _bare(self, turn: Any) -> str:
        """A step with no model call of its own."""
        self._seq += 1
        key = f"step:{self._seq}"
        turn.step(key=key, llm_call_count=0)
        return key

    @classmethod
    def from_atif(cls, document: dict[str, Any]) -> Native:
        """Each task as the exec records the copy reads: its prompt, each call's result with its outcome, and the run's
        end with its answer, the last message of its steps; best effort, with no session log to resume from."""
        session = _string(document.get("session_id")) or "session"
        log: list[dict[str, Any]] = []

        def record(payload_type: str, payload: dict[str, Any], record_type: str = "event") -> None:
            log.append({"schema_version": 1, "stream": {"kind": "session", "id": session}, "sequence": len(log) + 1,
                        "record_type": record_type, "durability": "durable", "payload_type": payload_type,
                        "payload_schema_version": 1, "payload": payload})

        def end(answer: str) -> None:
            record("run.terminal.completed", {"kind": "run_terminal", "terminal": "completed", "reason": None,
                                              "text": answer})

        answer, tasks = "", 0
        for step in document.get("steps") or ():
            if step.get("source") == "user":
                if tasks:
                    end(answer)
                tasks, answer = tasks + 1, ""
                record("turn.input.user", {"kind": "turn_input_user", "prompt": _text(step.get("message"))}, "status")
                continue
            if step.get("source") != "agent" or step.get("llm_call_count") == 0:
                continue
            results = {result.get("source_call_id"): result
                       for result in (step.get("observation") or {}).get("results") or ()}
            for call in step.get("tool_calls") or ():
                result = results.get(call.get("tool_call_id")) or {}
                status = (((result.get("extra") or {}).get("agentenv") or {}).get("status")) or "ok"
                record("tool.result", {"kind": "tool_result", "call_id": call.get("tool_call_id"),
                                       "text": _text(result.get("content")),
                                       "correlation_facts": {"outcome": "success" if status == "ok" else "error",
                                                             "tool_name": call.get("function_name")}})
            answer = _text(step.get("message")) or answer
        if tasks:
            end(answer)
        return Native(log=log)


def _arguments(args: Any) -> Any:
    """A call's arguments as the model wrote them, a JSON string the CLI keeps verbatim: the object it holds, else the
    string itself."""
    if not isinstance(args, str):
        return args
    try:
        return json.loads(args)
    except ValueError:
        return args


def _exit_code(name: str | None, text: str) -> int | None:
    """The exit code a shell call's result names, a JSON object the CLI gives the model."""
    if name not in _SHELLS:
        return None
    try:
        result = json.loads(text)
    except ValueError:
        return None
    code = result.get("exit_code") if _is_mapping(result) else None
    return code if isinstance(code, int) and not isinstance(code, bool) else None


def _text(content: Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "".join(part.get("text", "") for part in content if _is_mapping(part) and part.get("type") == "text")
    return ""
