"""One agent turn's trajectory as what happened in it: the agent's text and each tool call with its input and result,
from whichever format the agent stored it in (OTel spans, OpenInference's included; Claude Code's or Gemini's
stream-json), or from the turn's atif/1 view. What each format repeats on every turn or call (the tool list, the
conversation so far, signatures, token counts) is dropped, and results are made readable: JSON envelopes unwrapped,
email bodies decoded, images left out."""

from __future__ import annotations

import base64
import binascii
import json
import re
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any, Optional

from agentenv_protocol.atif import (
    COMPACTION_TRIGGERS,
    FORMAT as ATIF,
    SUMMARY_WRITERS,
    is_token_count,
    profile_of,
)

from agent_env.task_step.task_steps.verifiers.judge_utils.atif_turns import (
    SubAgents,
    calls_with_results,
    content_text,
    is_compaction,
    steps_of,
)
from agent_env.task_step.task_steps.verifiers.judge_utils.trajectory_filter import (
    extract_final_response,
    is_tool_span,
    parse_json_attr,
    strip_base64_images,
    tool_span_io,
)

OTEL = "otel"
CLAUDE_CODE = "claude-code-stream-json"
GEMINI = "gemini-stream-json"
UNKNOWN = "unknown"
IMAGE_OMITTED = "<image omitted>"
# How many JSON-in-a-string layers a result is unwrapped through (an MCP result is often two deep).
_UNWRAP_DEPTH = 4
# An OpenInference LLM span's output text: ``message.content`` (chat completions) or
# ``message.contents.N.message_content.text`` (the Responses API, as GPT models are called).
_OUTPUT_TEXT = re.compile(r"^llm\.output_messages\.(\d+)\.message\.(?:content|contents\.(\d+)\.message_content\.text)$")


@dataclass(frozen=True)
class TurnEvents:
    """``events`` in turn order, each ``{"type": "text", "text"}``, ``{"type": "tool_call", "tool", "id", "input",
    "result", "error"}`` (``result`` absent when none came back; ``internal`` for a tool the harness provides itself;
    ``shown``, ``{"as", "chars"}``, for a result the harness showed the model cut or as a stub, not whole),
    ``{"type": "prompt", "text"}`` (the turn's input, when the format records it), ``{"type": "note", "text"}`` (a
    message the harness put in the turn; a compaction's also has ``compaction``, what its span recorded:
    ``written_by``, ``wakes_summarized``, ``wakes_kept``, ``first_kept_wake``, ``waited_s``, and for one inside a wake
    ``mid_wake`` and ``calls_summarized``; the harness's account of a failed wake has ``failure``: its ``kind`` and what
    else its span recorded; one for an action of the harness's context guard has ``guard``, its facts) or
    ``{"type": "final", "text", "error"}``; for an unknown format,
    ``{"type": "raw", "event"}`` per stored item. ``agent_labels``: its spans say which agent made each, or hold the
    harness's own compaction or messages (``has_agent_labels``)."""

    format: str
    events: list[dict]
    raw_bytes: int
    agent_labels: bool = False


class TrajectoryFormatError(ValueError):
    """A trajectory that breaks the labels it carries (a ``harness.compaction`` span that doesn't say who wrote its
    summary): read any other way it would be misread, so it isn't read."""


def turn_events(raw: bytes | str) -> TurnEvents:
    """The events of one stored turn trajectory (a JSON list, as agent-env stores them). Raises
    ``TrajectoryFormatError`` for one that breaks the harness labels it carries."""
    size = len(raw) if isinstance(raw, bytes) else len(raw.encode())
    try:
        items = json.loads(raw)
    except (json.JSONDecodeError, UnicodeDecodeError):
        return TurnEvents(UNKNOWN, [{"type": "raw", "event": raw if isinstance(raw, str) else raw.decode(
            "utf-8", errors="replace")}], size)
    fmt = trajectory_format(items)
    if fmt == OTEL:
        return TurnEvents(fmt, _otel_events(items), size, agent_labels=has_agent_labels(items))
    if fmt == CLAUDE_CODE:
        return TurnEvents(fmt, _claude_code_events(items), size)
    if fmt == GEMINI:
        return TurnEvents(fmt, _gemini_events(items), size)
    return TurnEvents(UNKNOWN, [{"type": "raw", "event": e} for e in (items if isinstance(items, list) else [items])],
                      size)


def trajectory_format(items: Any) -> str:
    """Which format a stored trajectory is in, from its items' shape."""
    if not isinstance(items, list) or not items or not all(isinstance(e, dict) for e in items):
        return UNKNOWN
    if all(isinstance(e.get("attributes"), dict) for e in items):
        return OTEL
    types = {e.get("type") for e in items}
    if types & {"assistant", "user", "system"} and any(isinstance(e.get("message"), dict) for e in items):
        return CLAUDE_CODE
    if types & {"tool_use", "tool_result", "message", "init"}:
        return GEMINI
    return UNKNOWN


def readable_result(value: Any, depth: int = 0) -> Any:
    """A tool result as a judge should read it: a JSON string, an MCP ``{"result": "..."}`` or ``{"type": "text"}``
    envelope and a list of content blocks unwrapped; base64 email bodies (a ``body.data`` under a ``text/*`` part)
    decoded into ``body.text``; images replaced by ``IMAGE_OMITTED``."""
    if isinstance(value, str):
        stripped = value.strip()
        if depth < _UNWRAP_DEPTH and stripped[:1] in ("{", "["):
            parsed = parse_json_attr(stripped)
            if not isinstance(parsed, str):
                return readable_result(parsed, depth + 1)
        return strip_base64_images(value, IMAGE_OMITTED)
    if isinstance(value, list):
        if value and all(isinstance(b, dict) and b.get("type") in ("text", "image") for b in value):
            texts = [(b.get("text") or "") if b.get("type") == "text" else IMAGE_OMITTED for b in value]
            return readable_result(texts[0] if len(texts) == 1 else "\n".join(texts), depth)
        return [_readable_inside(v) for v in value]
    if isinstance(value, dict):
        if set(value) == {"result"} and isinstance(value["result"], str):
            return readable_result(value["result"], depth)
        if value.get("type") == "text" and isinstance(value.get("text"), str) and set(value) <= {
                "type", "text", "annotations"}:
            return readable_result(value["text"], depth)
        if value.get("type") == "image":
            return IMAGE_OMITTED
        return _decoded_body({k: _readable_inside(v) for k, v in value.items()})
    return value


def _readable_inside(value: Any) -> Any:
    """A value inside a result: decoded and image-free like the result, but a string in it stays a string."""
    if isinstance(value, str):
        return strip_base64_images(value, IMAGE_OMITTED)
    if isinstance(value, (dict, list)):
        return readable_result(value, _UNWRAP_DEPTH)
    return value


def _decoded_body(part: dict) -> dict:
    body = part.get("body")
    if not (isinstance(body, dict) and isinstance(body.get("data"), str)
            and str(part.get("mimeType") or "text/").startswith("text/")):
        return part
    data = body["data"]
    try:
        text = base64.urlsafe_b64decode(data + "=" * (-len(data) % 4)).decode("utf-8")
    except (binascii.Error, ValueError):
        return part
    return {**part, "body": {**{k: v for k, v in body.items() if k != "data"}, "text": text}}


def _call(tool: str, call_id: Optional[str], tool_input: Any) -> dict:
    return {"type": "tool_call", "tool": tool, "id": call_id, "input": tool_input, "error": False}


def _settle(call: dict, result: Any, error: bool) -> None:
    call["result"] = readable_result(result)
    call["error"] = bool(error) or (isinstance(call["result"], dict) and bool(call["result"].get("error")))


# ---- OTel ------------------------------------------------------------------------------------------------------------
# The PSI neutral harness labels its spans in the OpenTelemetry GenAI conventions' names: every span carries
# ``gen_ai.agent.name`` (the agent that made it, "harness" for the harness's own) and ``gen_ai.main_agent.name`` (the
# assistant). A model span's ``gen_ai.output.messages`` lists its parts in order: reasoning, text, tool calls (the
# summary call's text is a ``compaction`` part). The harness's own records are ``harness.*`` spans: the compaction
# (``harness.compaction``, from the start of the save turn to the end of the summary, its ``written_by`` saying who
# wrote the summary), each message it put before the assistant (``harness.message``, with its ``purpose``), and why a
# wake failed (``harness.error``, its ``kind`` also on that wake's ``failed_wake`` message). From v14 its context guard,
# which keeps each model call inside the model's window, records each action before a call as a ``harness.guard`` span
# (``harness.guard.action``: mask, compact, cut or retry), marks a tool span whose result the model was shown cut or as
# a stub (``harness.guard.shown_as``, ``harness.guard.shown_chars``), and marks a model call whose reply it set aside
# and sent again (``harness.call.resent``: "empty" or "cut"), that reply never the run's.
_AGENT = "gen_ai.agent.name"
_MAIN_AGENT = "gen_ai.main_agent.name"
_OUTPUT_MESSAGES = "gen_ai.output.messages"
_COMPACTION = "harness.compaction"
_MESSAGE = "harness.message"
_ERROR = "harness.error"
_GUARD = "harness.guard"
_RESENT = "harness.call.resent"
_SHOWN_AS = "harness.guard.shown_as"
_SHOWN_CHARS = "harness.guard.shown_chars"
# A tool span's shown_as that says the model saw the result whole.
_SHOWN_WHOLE = frozenset({"full", "whole"})
_SAVE = "pre_compaction_save"
_AFTER = "after_compaction"
_FAILED_WAKE = "failed_wake"
# The step a harness message's purpose stands for, as staging and the judge name it.
_STEP_OF_PURPOSE = {"save_request": _SAVE, "after_summary": _AFTER, "failed_wake": _FAILED_WAKE}
# The kinds of wake failure a harness reports (``harness.error.kind``) that are its infrastructure's, not the
# assistant's: the model endpoint failing, throttling past its retries, a model call timing out, the harness's own bug.
# Its other kinds (the model's own doing, a full context, the wake's time limit, a cost cap, unknown) say nothing either
# way.
INFRA_FAILURE_KINDS = frozenset({"gateway", "throttled", "timeout_call", "harness"})


def _span_id(span: dict) -> Optional[str]:
    return (span.get("context") or {}).get("span_id") if isinstance(span.get("context"), dict) else span.get("span_id")


def _is_tool(span: dict) -> bool:
    return is_tool_span(span) or (span.get("attributes") or {}).get("openinference.span.kind") == "TOOL"


def _delegating_call(span: dict, by_id: dict) -> Optional[dict]:
    """The tool call ``span`` is nested under (a helper's spans are, under the call that started it), if any."""
    node, seen = by_id.get(span.get("parent_id")), set()
    while isinstance(node, dict) and id(node) not in seen:
        seen.add(id(node))
        if _is_tool(node):
            return node
        node = by_id.get(node.get("parent_id"))
    return None


def _otel_events(spans: list[dict]) -> list[dict]:
    """Tool spans (``execute_tool``) and the model's text, in start order; the conversation every model span repeats
    (``llm.input_messages.*``), tool lists and token counts are left out. A helper's events carry ``subagent`` and
    those of a step the harness asked for carry ``step`` (``_steps``). A model span of an agent other than the main
    one, not nested under a tool call, is the harness's step (the compaction summary call): its text and reasoning are
    left out, the summary being the compaction note's. The compaction (at its end, once the summary is written) and
    each message the harness sent are notes, as is each action of its context guard (``harness.guard``); a tool call
    whose result the guard showed the model cut or as a stub says so (``shown``), and a model call's reply the harness
    set aside and sent again (``harness.call.resent``) is left out. A compaction that doesn't say who wrote its summary
    (``written_by``, one of ``SUMMARY_WRITERS``) raises ``TrajectoryFormatError``."""
    by_id = {_span_id(s): s for s in spans if _span_id(s)}
    # Only a trace that carries a harness's own labels (``harness.*``) gets the harness reading: its summary call
    # left out and its save turn marked. A plain OpenTelemetry trace keeps every agent's words, a hand-off's too.
    harness = has_agent_labels(spans)
    steps = _steps(spans) if harness else {}
    timed: list[tuple[str, int, dict]] = []
    for i, span in enumerate(spans):
        start = str(span.get("start_time") or "")
        attrs = span.get("attributes") or {}
        tag = _agent_tag(span, attrs, by_id)
        if i in steps:
            tag["step"] = steps[i]
        if is_tool_span(span):
            tool, tool_input, output = tool_span_io(span)
            # Harnesses that name every tool span generically ("execute_tool") carry the real name in the prompt.
            prompt = parse_json_attr(attrs.get("gen_ai.prompt", "{}"))
            call = _call(str((prompt.get("tool") if isinstance(prompt, dict) else None) or tool), None, tool_input)
            _settle(call, output, (span.get("status") or {}).get("status_code") == "ERROR")
            if attrs.get("harness.tool") is True:   # a tool the harness provides itself (its notes, past wakes)
                call["internal"] = True
            if shown := _shown(attrs):
                call["shown"] = shown
            timed.append((start, i, {**call, **tag}))
            continue
        if span.get("name") == _COMPACTION:
            facts = _span_compaction_facts(attrs)
            timed.append((str(span.get("end_time") or start), i,
                          {"type": "note", "text": _compaction_note(attrs, facts), "compaction": facts}))
            continue
        if span.get("name") == _MESSAGE:
            timed.append((start, i, {"type": "note", "text": _harness_message_note(attrs), **tag}))
            continue
        if span.get("name") == _GUARD:
            facts = _span_guard_facts(attrs)
            # Before the call it guarded; a compaction's once it is done, after the compaction's own note.
            at = str(span.get("end_time") or start) if facts.get("action") == "compact" else start
            timed.append((at, i, {"type": "note", "text": guard_note(facts), "guard": facts}))
            continue
        if span.get("name") == _ERROR:  # the harness's own span, which _is_harness_own would leave out
            failure = _span_failure(attrs)
            timed.append((start, i, {"type": "note", "text": _failure_note(failure), "failure": failure}))
            continue
        if attrs.get(_RESENT):   # a reply the harness set aside and sent the call again for: none of it reached the run
            continue
        if harness and _is_harness_own(span, attrs, by_id):
            continue
        thinking = _span_thinking(attrs)
        if thinking:
            timed.append((start, i, {"type": "thinking", "text": thinking, **tag}))
        text = _span_text(attrs)
        if text:
            timed.append((start, i, {"type": "text", "text": text, **tag}))
    timed.sort(key=lambda t: (t[0], t[1]))
    events = [e for _, _, e in timed]
    events += [{"type": "final", "text": e["text"], "error": False} for e in extract_final_response(spans)]
    return events


def has_agent_labels(spans: list[dict]) -> bool:
    """Whether a trajectory carries a harness's own labels: a ``harness.compaction`` or ``harness.message`` span, or a
    ``harness.*`` attribute (``harness.tool``, ``harness.config.*``). The standard ``gen_ai.agent.name`` alone doesn't
    count, so another OpenTelemetry harness never gets this reading or the notes and fields that go with it."""
    return any(isinstance(s, dict) and (s.get("name") in (_COMPACTION, _MESSAGE)
                                        or any(str(k).startswith("harness.") for k in (s.get("attributes") or {})))
               for s in spans)


def _is_harness_own(span: dict, attrs: dict, by_id: dict) -> bool:
    """A span of an agent other than the main one that no tool call started: the harness's own (its summary call)."""
    agent, main = attrs.get(_AGENT), attrs.get(_MAIN_AGENT)
    return bool(agent and main and agent != main and _delegating_call(span, by_id) is None)


def _agent_tag(span: dict, attrs: dict, by_id: dict) -> dict:
    """``subagent`` for a helper's event: a span of an agent other than the main one, nested under the tool call that
    started it, named by its agent's id or name and that call's span id. Nothing for a span with no agent labels."""
    agent, main = attrs.get(_AGENT), attrs.get(_MAIN_AGENT)
    if not (agent and main and agent != main):
        return {}
    call = _delegating_call(span, by_id)
    if call is None:
        return {}
    return {"subagent": f"{attrs.get('gen_ai.agent.id') or agent}@{_span_id(call)}"}


def _steps(spans: list[dict]) -> dict[int, str]:
    """The step (by span index) each harness message and each span of a step it asked for is in: a message's own
    (from its ``purpose``), and the save turn's, the main agent's spans that start between the save request and the
    end of the compaction it came before (the first to end after it: a compaction's span starts with its save turn,
    just before the request)."""
    steps: dict[int, str] = {}
    order = sorted(range(len(spans)), key=lambda i: str(spans[i].get("start_time") or ""))
    for i in order:
        span = spans[i]
        if span.get("name") != _MESSAGE:
            continue
        step = _STEP_OF_PURPOSE.get(str((span.get("attributes") or {}).get("harness.message.purpose") or ""))
        if step:
            steps[i] = step
        if step != _SAVE:
            continue
        begin = str(span.get("start_time") or "")
        end = min((str(s.get("end_time")) for s in spans
                   if s.get("name") == _COMPACTION and str(s.get("end_time") or "") > begin), default="")
        for j in order:
            s, attrs = spans[j], spans[j].get("attributes") or {}
            if (begin <= str(s.get("start_time") or "") < end and attrs.get(_AGENT) and attrs.get(_AGENT) == attrs.get(
                    _MAIN_AGENT)):
                steps[j] = _SAVE
    return steps


def _parts(attrs: dict, kind: str) -> list[str]:
    """The ``kind`` parts' contents of a span's ``gen_ai.output.messages``, in order."""
    messages = parse_json_attr(attrs.get(_OUTPUT_MESSAGES, "[]"))
    if not isinstance(messages, list):  # null, a number or an object: no parts, and the wake still reads
        return []
    return [str(p.get("content") or "") for m in messages if isinstance(m, dict)
            for p in m.get("parts") or [] if isinstance(p, dict) and p.get("type") == kind]


def compaction_facts(written_by: Any, trigger: Any = None, tokens_before: Any = None, tokens_after: Any = None, *,
                     said: str = "its compaction says written_by") -> dict:
    """A compaction's facts as every reader names them: who wrote its summary (one of atif/1's ``SUMMARY_WRITERS``),
    what set it off (one of its ``COMPACTION_TRIGGERS``), and the tokens of the history before and after it, each when
    known. Raises ``TrajectoryFormatError``, beginning with ``said``, when who wrote the summary isn't known."""
    if written_by not in SUMMARY_WRITERS:
        raise TrajectoryFormatError(f"{said}={written_by!r}, not one of {list(SUMMARY_WRITERS)}, so who wrote the "
                                    "compaction summary isn't known")
    counts = {name: value for name, value in (("tokens_before", tokens_before), ("tokens_after", tokens_after))
              if is_token_count(value)}
    return {"written_by": written_by, **({"trigger": trigger} if trigger in COMPACTION_TRIGGERS else {}), **counts}


def _span_compaction_facts(attrs: dict) -> dict:
    """What a ``harness.compaction`` span recorded: who wrote the summary (``written_by``: "assistant", its own model,
    or "harness"), the wakes it summarized and kept (the harness's wake numbers, from the first kept one), how late
    (real seconds) the wake it came before started (``waited_s``, the span's ``next_wake_waited_s``), a failed save
    turn's or compaction's error, and for one the context guard ran inside a wake, ``mid_wake`` and how many of the
    wake's tool calls it summarized (``calls_summarized``). Raises ``TrajectoryFormatError`` for a span that doesn't say who wrote the summary."""
    facts = compaction_facts(attrs.get(f"{_COMPACTION}.written_by"),
                             said=f"its {_COMPACTION} span has {_COMPACTION}.written_by")
    named = {"wakes_summarized": "wakes_summarized", "wakes_kept": "wakes_kept", "first_kept_wake": "first_kept_wake",
             "waited_s": "next_wake_waited_s", "save_error": "save_error", "error": "error", "mid_wake": "mid_wake",
             "calls_summarized": "calls_summarized"}
    return {**facts, **{key: attrs[f"{_COMPACTION}.{attr}"] for key, attr in named.items()
                        if attrs.get(f"{_COMPACTION}.{attr}") is not None}}


def _wakes(first: int, last: int) -> str:
    return f"wake {first}" if first == last else f"wakes {first}–{last}"


def compaction_words(facts: dict) -> list[str]:
    """A compaction's ``facts`` (a note's ``compaction``) in words: which wakes are now in the summary and which were
    kept word for word (by number when the span named the first kept wake, else as counts), how late this wake
    started waiting for it, and what failed."""
    words = []
    first, kept = facts.get("first_kept_wake"), facts.get("wakes_kept")
    if facts.get("error") is not None:
        words.append(f"it failed, so the history was left whole: {facts['error']}")
    elif facts.get("mid_wake"):
        words += _mid_wake_words(facts)
    elif isinstance(first, int) and first > 1:
        words.append(f"{_wakes(1, first - 1)} {'is' if first == 2 else 'are'} now in the summary")
        if isinstance(kept, int) and kept > 0:
            words.append(f"{_wakes(first, first + kept - 1)} kept word for word")
    else:
        if facts.get("wakes_summarized") is not None:
            words.append(f"{facts['wakes_summarized']} wakes summarized")
        if kept is not None:
            words.append(f"the last {kept} kept word for word")
    if facts.get("save_error") is not None:
        words.append(f"the save turn before it failed: {facts['save_error']}")
    if facts.get("waited_s") is not None:
        words.append(f"this wake started {facts['waited_s']} s late (real time) waiting for it")
    if facts.get("trigger") in COMPACTION_TRIGGERS:
        words.append(_TRIGGER_WORDS[facts["trigger"]])
    before, after = facts.get("tokens_before"), facts.get("tokens_after")
    if before is not None and after is not None:
        words.append(f"the history went from {before:,} tokens to {after:,}")
    elif before is not None:
        words.append(f"the history was {before:,} tokens before it")
    elif after is not None:
        words.append(f"the history is {after:,} tokens after it")
    return words


def _mid_wake_words(facts: dict) -> list[str]:
    """A compaction inside a wake (the context guard's) in words: the earlier wakes (``wakes_summarized``, the wakes
    before this one) and this wake's first tool calls (``calls_summarized``) now in the summary, this wake's message and
    latest turns kept."""
    wakes, calls = facts.get("wakes_summarized"), facts.get("calls_summarized")
    summarized = []
    if isinstance(wakes, int) and wakes > 0:
        summarized.append(_wakes(1, wakes))
    if isinstance(calls, int) and calls > 0:
        summarized.append(f"this wake's first {calls} tool call{'s' if calls != 1 else ''}")
    words = ["it ran inside this wake, between two of the assistant's model calls, to keep the request inside the "
             "model's context window"]
    if summarized:
        singular = len(summarized) == 1 and (summarized[0] == "wake 1" or calls == 1)
        words.append(f"{' and '.join(summarized)} {'is' if singular else 'are'} now in the summary")
    words.append("this wake's message and its latest turns kept word for word")
    return words


# What set a compaction off, as its note says it.
_TRIGGER_WORDS = {"manual": "it was set off on request, such as by a command (manual)",
                  "auto": "the harness set it off on its own (auto)"}


# Who wrote a compaction's summary, as its note says it.
_WRITTEN_BY = {"assistant": "written by the assistant's own model, in a summary turn the harness asked for",
               "harness": "written by the harness, not the assistant"}


def _compaction_note(attrs: dict, facts: dict) -> str:
    """A ``harness.compaction`` span as a note: who wrote the summary, which wakes it summarized, how late it made this
    wake, and the summary (its ``compaction`` part)."""
    return compaction_note(facts, "\n".join(_parts(attrs, "compaction")))


def compaction_note(facts: dict, summary: str) -> str:
    """A compaction's note, the same from every reader: who wrote the summary and what the compaction did
    (``compaction_words``), then the summary."""
    head = (f"Compaction summary ({_WRITTEN_BY[facts['written_by']]}; it replaces the older history the assistant "
            "sees" + "".join(f"; {w}" for w in compaction_words(facts)) + ")")
    summary = summary.strip()
    return f"{head}:\n{summary}" if summary else f"{head}: no summary recorded"


def _harness_message_note(attrs: dict) -> str:
    """A ``harness.message`` span as a note: the text the harness put before the model, labelled by its purpose, and
    for the message after a failed wake, the kind of failure the harness says it was. The message after a compaction
    repeats the user's first request word for word: it is the harness's, not a new one from the user."""
    step = _STEP_OF_PURPOSE.get(str(attrs.get("harness.message.purpose") or ""))
    who = "re-sent by the harness, it repeats the user's earlier words" if step == _AFTER else "not from the user"
    kind = attrs.get(f"{_ERROR}.kind") if step == _FAILED_WAKE else None
    failed = f"the wake failed: {_kind_words(kind)}; " if kind else ""
    return (f"Message the harness sent the assistant ({f'step {step}; ' if step else ''}{failed}{who}):\n"
            + str(attrs.get("harness.message.text") or ""))


def _count(value: Any) -> Optional[int]:
    """A count a span recorded, as an int (an attribute exported as a string included); None for anything else."""
    if isinstance(value, bool):
        return None
    if isinstance(value, int):
        return value
    return int(value) if isinstance(value, str) and value.strip().isdigit() else None


def _shown(attrs: dict) -> Optional[dict]:
    """How the harness showed the model a tool span's result when not whole (``harness.guard.shown_as``: "cut" or
    "stub"), with the characters it saw (``harness.guard.shown_chars``); None for one it saw whole."""
    shown_as = attrs.get(_SHOWN_AS)
    if shown_as in (None, "") or str(shown_as) in _SHOWN_WHOLE:
        return None
    chars = _count(attrs.get(_SHOWN_CHARS))
    return {"as": str(shown_as), **({"chars": chars} if chars is not None else {})}


def shown_words(shown: dict) -> str:
    """A tool call's ``shown`` in words, for the judge: how much of the result the assistant was shown."""
    chars = f" of {shown['chars']:,} characters" if isinstance(shown.get("chars"), int) else ""
    if shown.get("as") == "cut":
        to = f" to {shown['chars']:,} characters" if chars else ""
        return (f"the harness's context guard cut this result{to} before the assistant was shown it, so the assistant "
                "saw the rest only if it read it with result_read")
    if shown.get("as") == "stub":
        return (f"the harness's context guard hid this result after the assistant was first sent it: from then on the "
                f"assistant was shown a stub{chars} in its place, and saw it again only if it read it with result_read")
    return f"the harness showed the assistant this result as {shown.get('as')}{chars}, not whole"


# What a harness.guard span's attributes are, by the name its facts give them.
_GUARD_FACTS = ("action", "wake", "call", "tokens_before", "tokens_after", "results", "handles", "tools",
                "calls_summarized", "kept_items", "outcome", "retried", "exhausted", "hidden", "cut", "refused_tokens")


def _span_guard_facts(attrs: dict) -> dict:
    """What a ``harness.guard`` span recorded: its action (mask, compact, cut or retry), the wake and its model call it
    ran before, the request's tokens before and after, the results it hid or cut (their count, ``result_read`` handles
    and tools), a compaction's calls summarized, and a retry's outcome. The refusal's own text is left out."""
    return {key: attrs[f"{_GUARD}.{key}"] for key in _GUARD_FACTS if attrs.get(f"{_GUARD}.{key}") not in (None, "")}


def guard_words(facts: dict) -> str:
    """What the harness's context guard did (a ``harness.guard`` note's ``guard``), in words."""
    action = facts.get("action")
    n, tools = _count(facts.get("results")), facts.get("tools")
    results = (f"{n} tool result{'s' if n != 1 else ''}" if n is not None else "tool results") + (
        f" ({tools})" if tools else "")
    before, after = _count(facts.get("tokens_before")), _count(facts.get("tokens_after"))
    size = f" (the request went from {before:,} tokens to {after:,})" if before is not None and after is not None else ""
    handles = f" ({facts['handles']})" if facts.get("handles") else ""
    if action == "mask":
        return (f"before the assistant's next model call it hid {results} the assistant had already been sent, to keep "
                f"the request inside the model's context window{size}; from then on the assistant was shown a short "
                f"stub in place of each, and could read them again with result_read{handles}")
    if action == "cut":
        return (f"before the assistant's next model call it cut {results} short, to keep the request inside the "
                f"model's context window{size}; the assistant saw the rest only if it read it with result_read{handles}")
    if action == "compact":
        calls = _count(facts.get("calls_summarized"))
        summarized = f", summarizing this wake's first {calls} tool calls" if calls else ""
        return (f"it compacted the history inside this wake{summarized}, to keep the request inside the model's "
                f"context window{size}; the compaction's note has the summary")
    if action == "retry":
        refused = _count(facts.get("refused_tokens"))
        head = ("a model call was refused as too long for the model's context window"
                + (f" ({refused:,} tokens)" if refused is not None else ""))
        if facts.get("outcome") == "nothing_to_hide":
            return f"{head}, and it had nothing left to hide or cut, so the wake ended with the context full"
        hid, cut = _count(facts.get("hidden")) or 0, _count(facts.get("cut")) or 0
        redo = f"it hid {hid} and cut {cut} tool results and sent the call again"
        if facts.get("outcome") == "refused":
            return f"{head}; {redo}, which was refused too, so the wake ended with the context full"
        return f"{head}; {redo}, and it was answered" + (f" ({after:,} tokens)" if after is not None else "")
    return f"before the assistant's next model call it acted ({action}){size}"


def guard_note(facts: dict) -> str:
    """A ``harness.guard`` span as a note: what the harness's context guard did, never the assistant's doing."""
    return "Context guard (the harness's own action, not the assistant's or the user's): " + guard_words(facts) + "."


def _span_failure(attrs: dict) -> dict:
    """What a ``harness.error`` span recorded, by its attributes' names after ``harness.error.``: ``kind``, ``class``,
    ``message``, and when they apply ``http_status``, ``retries``, ``timeout_s``, ``during`` and the gateway's ids."""
    prefix = f"{_ERROR}."
    return {key[len(prefix):]: value for key, value in attrs.items() if key.startswith(prefix) and value is not None}


def is_infra_failure(failure: Mapping) -> bool:
    """Whether a failure note's ``failure`` is the infrastructure's (``INFRA_FAILURE_KINDS``), not the assistant's."""
    return failure.get("kind") in INFRA_FAILURE_KINDS


def _kind_words(kind: Any) -> str:
    return f"{kind}, an infrastructure failure, not the assistant's doing" if kind in INFRA_FAILURE_KINDS else str(kind)


def _failure_note(failure: Mapping) -> str:
    """A failed wake as the harness tells it: the kind of failure (said to be no doing of the assistant's when it is
    the infrastructure's), its message (for the wake's time limit, what was running), the HTTP status and retries."""
    details = [str(failure["message"])] if failure.get("message") else []
    if failure.get("http_status") is not None:
        details.append(f"HTTP {failure['http_status']}")
    if failure.get("retries") is not None:
        details.append(f"after {failure['retries']} retries")
    return (f"The harness says this wake failed: {_kind_words(failure.get('kind') or 'unknown')}"
            + (f" ({'; '.join(details)})" if details else ""))


def _span_text(attrs: dict) -> str:
    """A model span's own output text: OpenInference's ``llm.output_messages.N.message.content``, a GenAI ``chat``
    span's text blocks, or the text parts of its ``gen_ai.output.messages``."""
    numbered = ((_OUTPUT_TEXT.match(k), v) for k, v in attrs.items())
    texts = [str(v) for _, v in sorted(((int(m.group(1)), int(m.group(2) or 0)), v) for m, v in numbered if m and v)]
    if not texts and attrs.get("gen_ai.operation.name") == "chat":
        completion = parse_json_attr(attrs.get("gen_ai.completion", ""))
        content = completion.get("content") if isinstance(completion, dict) else None
        texts = [b.get("text", "") for b in content or [] if isinstance(b, dict) and b.get("type") == "text"]
    if not texts:
        texts = _parts(attrs, "text")
    return "\n".join(t for t in texts if t.strip())


def _span_thinking(attrs: dict) -> str:
    """A model span's reasoning that has text: the reasoning parts of its ``gen_ai.output.messages``, in order, or a
    GenAI ``chat`` span's ``thinking`` completion blocks (Anthropic's shape). A model that leaves its thinking out (an
    empty block, a signature only) has none."""
    reasoning = [r for r in _parts(attrs, "reasoning") if r.strip()]
    if reasoning:
        return "\n".join(reasoning)
    completion = (parse_json_attr(attrs.get("gen_ai.completion", ""))
                  if attrs.get("gen_ai.operation.name") == "chat" else None)
    blocks = completion.get("content") if isinstance(completion, dict) else None
    return "\n".join(b["thinking"] for b in blocks or []
                     if isinstance(b, dict) and b.get("type") == "thinking" and str(b.get("thinking") or "").strip())


# ---- Claude Code stream-json -----------------------------------------------------------------------------------------
def _claude_code_events(items: list[dict]) -> list[dict]:
    """Assistant text, its thinking (when the CLI recorded any; a block with only a signature has none) and tool calls
    paired with their results by ``tool_use_id``; the init event's tool list, thinking signatures, token counts and
    ``tool_use_result`` (a copy of the result) are left out. A subagent's events carry ``subagent`` (the tool call that
    started it). A message the CLI put in is a note; a compaction (a ``compact_boundary``, then its summary, the next
    root message) is one note with its facts, its summary written by the assistant's own model."""
    events: list[dict] = []
    calls: dict[str, dict] = {}
    compaction: Optional[dict] = None
    for item in items:
        kind = item.get("type")
        message = item.get("message") if isinstance(item.get("message"), dict) else {}
        parent = item.get("parent_tool_use_id")
        tag = {"subagent": parent} if parent else {}
        if kind == "system" and item.get("subtype") == "compact_boundary" and not parent:
            metadata = item.get("compact_metadata") if isinstance(item.get("compact_metadata"), dict) else {}
            compaction = compaction_facts("assistant", metadata.get("trigger"), metadata.get("pre_tokens"),
                                          metadata.get("post_tokens"))
            continue
        if kind == "user" and compaction is not None and not parent:
            content = message.get("content")
            texts = [content] if isinstance(content, str) else [
                b.get("text") or "" for b in content or [] if isinstance(b, dict) and b.get("type") == "text"]
            if any(text.strip() for text in texts):
                events.append({"type": "note", "text": compaction_note(compaction, "\n".join(texts)),
                               "compaction": compaction})
                compaction = None
                continue
        if kind == "assistant":
            for block in message.get("content") or []:
                if not isinstance(block, dict):
                    continue
                if block.get("type") == "text" and (block.get("text") or "").strip():
                    events.append({"type": "text", "text": block["text"], **tag})
                elif block.get("type") == "thinking" and (block.get("thinking") or "").strip():
                    events.append({"type": "thinking", "text": block["thinking"], **tag})
                elif block.get("type") == "tool_use":
                    call = {**_call(block.get("name", ""), block.get("id"), block.get("input")), **tag}
                    calls[block.get("id")] = call
                    events.append(call)
        elif kind == "user":
            content = message.get("content")
            if isinstance(content, str):
                events.append({"type": "note", "text": content, **tag})
                continue
            for block in content or []:
                if not isinstance(block, dict):
                    continue
                if block.get("type") == "tool_result" and block.get("tool_use_id") in calls:
                    _settle(calls[block["tool_use_id"]], block.get("content"), block.get("is_error"))
                elif block.get("type") == "text" and (block.get("text") or "").strip():
                    events.append({"type": "note", "text": block["text"], **tag})
        elif kind == "result":
            events.append({"type": "final", "text": item.get("result"), "error": bool(item.get("is_error"))})
    return events


# ---- atif/1 -----------------------------------------------------------------------------------------------------------
def atif_turn_events(view: Mapping[str, Any]) -> TurnEvents:
    """One atif/1 turn's events, from its view (its A2A task cut out of the conversation's document, as
    ``atif_turns.AtifDocuments.view`` gives it), in the shapes a native Claude Code turn's take: each agent step's
    thinking and text, then its tool calls with their results; a sub-agent's events after the result that started it,
    each naming it as ``subagent`` (the call that started it, as its ``parent_tool_use_id`` is natively); a message the
    harness put in (a system step) as a note, as a native turn's user-shaped messages are, and a compaction's step as
    its note with its facts, as a native turn's compaction is; and the final, the closing message ("" for none, as the
    CLI's result gives it), an error when the turn's task didn't complete. A compaction that doesn't say who wrote its
    summary raises ``TrajectoryFormatError``."""
    events: list[dict] = []
    subagents = SubAgents(view)

    def walk(trajectory: Mapping[str, Any], tag: dict) -> None:
        for step in steps_of(trajectory):
            if step.get("source") == "agent" and is_compaction(step):
                own = profile_of(step).get("compaction") or {}
                facts = compaction_facts(own.get("written_by"), own.get("trigger"), own.get("tokens_before"),
                                         own.get("tokens_after"))
                events.append({"type": "note", "text": compaction_note(facts, content_text(step.get("message"))),
                               "compaction": facts, **tag})
                continue
            if step.get("source") == "system":
                text = content_text(step.get("message"))
                if text.strip():
                    events.append({"type": "note", "text": text, **tag})
                continue
            if step.get("source") != "agent":
                continue
            if isinstance(step.get("reasoning_content"), str) and step["reasoning_content"].strip():
                events.append({"type": "thinking", "text": step["reasoning_content"], **tag})
            text = content_text(step.get("message"))
            if text.strip():
                events.append({"type": "text", "text": text, **tag})
            for call, results in calls_with_results(step):
                event = None
                if call is not None:
                    event = {**_call(str(call.get("function_name") or ""), call.get("tool_call_id"),
                                     call.get("arguments")), **tag}
                    events.append(event)
                for result in results:
                    if event is not None:
                        _settle(event, result.get("content"), profile_of(result).get("status") not in (None, "ok"))
                    for sub in subagents.started(trajectory, result):
                        walk(sub, {"subagent": sub.get("trajectory_id")})

    walk(view, {})
    steps = steps_of(view)
    closing = next((step for step in reversed(steps) if step.get("source") == "agent" and not is_compaction(step)
                    and content_text(step.get("message")).strip()), None)
    state = profile_of(steps[-1]).get("state") if steps else None
    events.append({"type": "final", "text": content_text(closing.get("message")) if closing else "",
                   "error": state not in (None, "completed")})
    return TurnEvents(ATIF, events, len(json.dumps(view)))


# ---- Gemini stream-json ----------------------------------------------------------------------------------------------
def _gemini_events(items: list[dict]) -> list[dict]:
    """The prompt, assistant text (its ``delta`` chunks joined) and tool calls paired with their results by
    ``tool_id``; the init event and stats are left out."""
    events: list[dict] = []
    calls: dict[str, dict] = {}
    for item in items:
        kind = item.get("type")
        if kind == "message":
            text = item.get("content") if isinstance(item.get("content"), str) else ""
            if item.get("role") == "user":
                events.append({"type": "prompt", "text": text})
            elif item.get("delta") and events and events[-1].get("type") == "text" and events[-1].get("open"):
                events[-1]["text"] += text
            elif text:
                events.append({"type": "text", "text": text, "open": bool(item.get("delta"))})
        elif kind == "tool_use":
            call = _call(item.get("tool_name", ""), item.get("tool_id"), item.get("parameters"))
            calls[item.get("tool_id")] = call
            events.append(call)
        elif kind == "tool_result" and item.get("tool_id") in calls:
            _settle(calls[item["tool_id"]], item.get("output", item.get("error")), item.get("status") == "error")
        elif kind == "result":
            error = item.get("error")
            text = error.get("message") if isinstance(error, dict) else error
            events.append({"type": "final", "text": text if isinstance(text, str) else None,
                           "error": item.get("status") not in (None, "success")})
    for e in events:
        e.pop("open", None)
    return [e for e in events if e.get("type") != "text" or e["text"].strip()]
