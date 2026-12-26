"""A context's ATIF documents as one OpenTelemetry trace, written as OTLP JSON with OpenInference's attributes. The span
shape and attribute names follow harbor-atif2otel 0.1.1 (Apache-2.0, ``packages/harbor-atif2otel`` in Harbor's
repository): an AGENT span for the trajectory and one per turn when it has several, an LLM span per model step, a TOOL
span per call with its result, and each embedded sub-agent's spans under the call that spawned it.

What differs, in this implementation of agent-env's own: a span lasts only as long as the run recorded, so an LLM span
is an instant at its step's time, a TOOL span lasts until its result's recorded arrival when it came late (the
profile's ``arrived.at``) and is an instant otherwise, and an AGENT span runs from its first span's time to its last; a
context's continuation documents are one trace; a compaction is a CHAIN span; a failed step or result has an error
status; and OTLP JSON's integer enums and hex ids are written directly, with no protobuf."""
from __future__ import annotations

import hashlib
import importlib.metadata
import json
from collections.abc import Iterable, Mapping
from datetime import datetime, timezone
from typing import Any

from agentenv_protocol.atif import profile_of

#: OTLP's span kind and status codes, as OTLP JSON writes them, and its id widths in hex digits.
SPAN_KIND_INTERNAL = 1
TRACE_ID_HEX, SPAN_ID_HEX = 32, 16
STATUS_OK, STATUS_ERROR = 1, 2
#: How much of a value an attribute holds, as harbor-atif2otel cuts them: a message, and a call's arguments or result.
MAX_ATTRIBUTE_BYTES = 10240
MAX_TOOL_BYTES = 2048
#: A result's profile status that fails its call.
FAILED_RESULTS = frozenset({"error", "timeout", "canceled"})
_SCOPE = "agent_env.trajectory.otel"
_VERSION = importlib.metadata.version("agentenv-framework")
_CUT = "...[truncated]"


def trace(documents: list[Mapping[str, Any]], *, seed: str | None = None,
          service_name: str = "agentenv") -> dict[str, Any]:
    """The OTLP JSON ``TracesData`` of one context's documents, in order: a continuation's steps follow the document
    before it's, under one AGENT span. ``seed`` names the record (an export gives its run, agent and context) and so
    its trace and span ids, the same for every export of it; without it, the documents' own ids do."""
    first = documents[0]
    seed = seed or first.get("session_id") or first.get("trajectory_id") or _digest(json.dumps(first, sort_keys=True))
    builder = _Trace(_digest(str(seed))[:TRACE_ID_HEX])
    builder.trajectory(documents, parent=None, key="root")
    return {"resourceSpans": [{
        "resource": {"attributes": _attributes([
            ("service.name", service_name), ("telemetry.sdk.name", "agentenv-framework"),
            ("telemetry.sdk.language", "python"), ("telemetry.sdk.version", _VERSION)])},
        "scopeSpans": [{"scope": {"name": _SCOPE, "version": _VERSION}, "spans": builder.spans}],
    }]}


class _Trace:
    def __init__(self, trace_id: str) -> None:
        self.trace_id = trace_id
        self.spans: list[dict[str, Any]] = []

    def trajectory(self, documents: list[Mapping[str, Any]], *, parent: str | None, key: str, at: int = 0,
                   visible: Mapping[str, Mapping[str, Any]] | None = None,
                   expanding: frozenset[int] = frozenset()) -> dict[str, Any]:
        """An AGENT span for ``documents`` (one trajectory, or a context's chain of them), its turns, steps and
        sub-agents under it, the span itself spanning them. ``at`` is the time of steps the run gave none, as a
        sub-agent's call's; ``visible`` the sub-agents a sub-agent's calls can name, its parent's, as the builder
        keeps them all at the top; ``expanding`` the sub-agents already being traced above, by the trajectory object
        itself, since an id is unique only among its siblings: a loop of references reaches one of them again."""
        first = documents[0]
        agents = [_map(document.get("agent")) for document in documents]
        agent = agents[0]
        steps = [(index, step) for index, document in enumerate(documents) for step in _list(document.get("steps"))
                 if isinstance(step, Mapping) and not step.get("is_copied_context")]
        times = _times([step for _, step in steps], at)
        metrics = _totals([_map(document.get("final_metrics")) for document in documents])
        root = self._span(f"{key}", parent, agent.get("name") or "agent", [
            ("openinference.span.kind", "AGENT"), ("agent.name", agent.get("name")),
            ("agent.version", agent.get("version")), ("session.id", first.get("session_id")),
            ("trajectory.id", first.get("trajectory_id")), ("atif.schema_version", first.get("schema_version")),
            ("llm.model_name", agent.get("model_name")),
            ("input.value", _cut(next((_text(step.get("message")) for _, step in steps
                                       if step.get("source") == "user"), ""))),
            ("output.value", _cut(next((_text(step.get("message")) for _, step in reversed(steps)
                                        if step.get("source") == "agent"), ""))),
            ("llm.token_count.prompt", metrics.get("total_prompt_tokens")),
            ("llm.token_count.completion", metrics.get("total_completion_tokens")),
            ("llm.token_count.total", _sum(metrics.get("total_prompt_tokens"), metrics.get("total_completion_tokens"))),
            ("llm.cost.total", metrics.get("total_cost_usd")),
            *((f"llm.tools.{n}.tool.json_schema", _cut(json.dumps(tool), MAX_TOOL_BYTES))
              for n, tool in enumerate(agent.get("tool_definitions") or ())),
        ])
        # Ids are unique within a document, so a restart may reuse them: each document's own are looked up.
        subagents = [{**(visible or {}), **{sub.get("trajectory_id"): sub
                                            for sub in _list(document.get("subagent_trajectories"))
                                            if isinstance(sub, Mapping)}} for document in documents]
        results: list[dict[Any, Mapping[str, Any]]] = [{} for _ in documents]
        for document, step in steps:
            for result in _list(_map(step.get("observation")).get("results")):
                if isinstance(result, Mapping) and result.get("source_call_id"):
                    results[document][result["source_call_id"]] = result
        turns = _turns(steps)
        children: list[dict[str, Any]] = []
        for number, turn in enumerate(turns):
            turn_span = None if len(turns) < 2 else self._span(
                f"{key}:turn:{number}", root["spanId"], f"turn-{number}", [("openinference.span.kind", "AGENT")])
            within = turn_span or root
            spans = []
            for position in turn:
                document, step = steps[position]
                spans += self._step(f"{key}:{document}:{position}", within["spanId"], step, times[position], agents[document],
                                    [steps[earlier][1] for earlier in turn if earlier < position],
                                    results[document], subagents[document], expanding)
                error = _error(step)
                if error and step.get("source") == "agent" and step.get("llm_call_count") == 0:
                    within["status"] = {"code": STATUS_ERROR, "message": error}  # no LLM span to hold it
            if turn_span is not None:
                _envelop(turn_span, [span for span in spans if span.get("parentSpanId") == turn_span["spanId"]],
                         times[turn[0]])
                children.append(turn_span)
            children += spans
        _envelop(root, [child for child in children if child.get("parentSpanId") == root["spanId"]],
                 times[0] if times else at)
        return root

    def _step(self, key: str, parent: str, step: Mapping[str, Any], time: int, agent: Mapping[str, Any],
              before: list[Mapping[str, Any]], results: Mapping[str, Mapping[str, Any]],
              subagents: Mapping[str, Mapping[str, Any]], expanding: frozenset[int]) -> list[dict[str, Any]]:
        """The spans of one step, its sub-agents' included."""
        profile = profile_of(step)
        spans = []
        compaction = profile.get("compaction")
        managed = _map(step.get("extra")).get("context_management")
        if compaction or (step.get("source") == "system" and managed):
            compaction = compaction if isinstance(compaction, Mapping) else {}
            spans.append(self._span(f"{key}:chain", parent, "context-management", [
                ("openinference.span.kind", "CHAIN"),
                ("context_management.action", json.dumps(managed) if managed else None),
                *((f"compaction.{name}", compaction.get(name))
                  for name in ("written_by", "trigger", "tokens_before", "tokens_after"))], time))
        if step.get("source") != "agent":
            return spans
        if step.get("llm_call_count") != 0:
            metrics = _map(step.get("metrics"))
            model = step.get("model_name") or agent.get("model_name")
            calls = step.get("llm_call_count")
            spans.append(self._span(f"{key}:llm", parent, model or "llm", [
                ("openinference.span.kind", "LLM"), ("llm.model_name", model),
                ("llm.token_count.prompt", metrics.get("prompt_tokens")),
                ("llm.token_count.completion", metrics.get("completion_tokens")),
                ("llm.token_count.prompt_details.cache_read", metrics.get("cached_tokens")),
                ("llm.cost.total", metrics.get("cost_usd")),
                ("input.value", _cut(json.dumps([{"role": earlier["source"], "content": _text(earlier.get("message"))}
                                                 for earlier in before
                                                 if earlier.get("source") in ("user", "system")]))),
                ("output.value", _cut(_text(step.get("message")))),
                ("metadata.reasoning_content", _cut(step.get("reasoning_content") or "") or None),
                ("metadata.aggregated_llm_calls", calls if isinstance(calls, int) and calls > 1 else None),
            ], time, error=_error(step)))
        for number, call in enumerate(_list(step.get("tool_calls"))):
            if not isinstance(call, Mapping):
                continue
            result = results.get(call.get("tool_call_id")) or {}
            result_profile = profile_of(result)
            arrived = _nanos((result_profile.get("arrived") or {}).get("at")) if isinstance(
                result_profile.get("arrived"), Mapping) else None
            status = result_profile.get("status")
            arguments = call.get("arguments")
            tool = self._span(f"{key}:tool:{number}", parent, call.get("function_name") or "tool", [
                ("openinference.span.kind", "TOOL"), ("tool.name", call.get("function_name")),
                ("input.value", _cut(json.dumps(arguments) if isinstance(arguments, (dict, list))
                                     else str(arguments or ""), MAX_TOOL_BYTES)),
                ("output.value", _cut(_text(result.get("content")), MAX_TOOL_BYTES)),
                ("tool.exit_code", result_profile.get("exit_code")),
            ], time, end=arrived if arrived is not None and arrived >= time else time,
                error=f"result {status}" if status in FAILED_RESULTS else None)
            spans.append(tool)
            refs = result.get("subagent_trajectory_ref")
            for ref_number, ref in enumerate(refs if isinstance(refs, list) else [refs] if refs else []):
                named = ref.get("trajectory_id") if isinstance(ref, Mapping) else None
                sub = subagents.get(named)
                if sub is not None and id(sub) not in expanding:
                    sub_root = self.trajectory([sub], parent=tool["spanId"], key=f"{key}:tool:{number}:sub:{ref_number}",
                                               at=time, visible=subagents, expanding=expanding | {id(sub)})
                    spans.append(sub_root)
        return spans

    def _span(self, key: str, parent: str | None, name: str, attributes: Iterable[tuple[str, Any]], time: int = 0, *,
              end: int | None = None, error: str | None = None) -> dict[str, Any]:
        span = {"traceId": self.trace_id, "spanId": _digest(f"{self.trace_id}:{key}")[:SPAN_ID_HEX], "name": str(name),
                "kind": SPAN_KIND_INTERNAL, "startTimeUnixNano": str(time),
                "endTimeUnixNano": str(time if end is None else end), "attributes": _attributes(attributes),
                "status": {"code": STATUS_ERROR, "message": error} if error else {"code": STATUS_OK}}
        if parent is not None:
            span["parentSpanId"] = parent
        self.spans.append(span)
        return span


def _list(value: Any) -> list[Any]:
    """``value`` when it's a list, else none: a copy shaped as no ATIF is still traced as far as it goes, its checking
    reporting the rest."""
    return value if isinstance(value, list) else []


def _map(value: Any) -> Mapping[str, Any]:
    return value if isinstance(value, Mapping) else {}


def _error(step: Mapping[str, Any]) -> str | None:
    """A step's profile error, as a span status's message."""
    error = profile_of(step).get("error")
    return (error.get("message") or error.get("kind") or "error") if isinstance(error, Mapping) else None


def _envelop(span: dict[str, Any], children: list[dict[str, Any]], default: int) -> None:
    """``span`` runs from its children's first start to their last end: times the run recorded, so no duration is
    made up; with no children, an instant at ``default``."""
    starts = [int(child["startTimeUnixNano"]) for child in children]
    ends = [int(child["endTimeUnixNano"]) for child in children]
    span["startTimeUnixNano"] = str(min(starts, default=default))
    span["endTimeUnixNano"] = str(max(ends, default=default))


def _turns(steps: list[tuple[int, Mapping[str, Any]]]) -> list[list[int]]:
    """The steps' positions by turn: a turn starts at each user step after the first."""
    turns: list[list[int]] = [[]]
    asked = False
    for position, (_, step) in enumerate(steps):
        if step.get("source") == "user":
            if asked and turns[-1]:
                turns.append([])
            asked = True
        turns[-1].append(position)
    return turns if turns[0] else []


def _times(steps: list[Mapping[str, Any]], default: int) -> list[int]:
    """Each step's time in nanoseconds. A step with none takes the time of the step before it, else of the one after,
    else ``default``, so its spans sit where it happened in order and still last no time."""
    times = [_nanos(step.get("timestamp")) for step in steps]
    for index in range(len(times)):
        if times[index] is None:
            times[index] = times[index - 1] if index else None
    for index in range(len(times) - 1, -1, -1):
        if times[index] is None:
            times[index] = times[index + 1] if index + 1 < len(times) else default
    return [default if time is None else time for time in times]


def _nanos(timestamp: Any) -> int | None:
    if not isinstance(timestamp, str) or not timestamp:
        return None
    try:
        moment = datetime.fromisoformat(timestamp.replace("Z", "+00:00"))
    except ValueError:
        return None
    moment = moment if moment.tzinfo else moment.replace(tzinfo=timezone.utc)
    return int(moment.timestamp()) * 1_000_000_000 + moment.microsecond * 1_000


def _text(content: Any) -> str:
    """A message or result as text, a media part named by its path."""
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for part in content:
            if isinstance(part, Mapping) and part.get("type") in ("image", "audio"):
                source = _map(part.get("source"))
                parts.append(f"[{part['type']}: {source.get('path') or source.get('url') or 'unknown'}]")
            elif isinstance(part, Mapping):
                parts.append(str(part.get("text") or ""))
            elif isinstance(part, str):
                parts.append(part)
        return "".join(parts)
    return str(content)


def _cut(text: str, limit: int = MAX_ATTRIBUTE_BYTES) -> str:
    encoded = text.encode()
    if len(encoded) <= limit:
        return text
    return encoded[:limit - len(_CUT)].decode(errors="ignore") + _CUT


def _totals(each: list[Mapping[str, Any]]) -> dict[str, Any]:
    """A context's final metrics: each document's own, which cover only its steps, summed."""
    totals = {}
    for name in ("total_prompt_tokens", "total_completion_tokens", "total_cost_usd"):
        values = [metrics[name] for metrics in each
                  if isinstance(metrics.get(name), (int, float)) and not isinstance(metrics.get(name), bool)]
        totals[name] = sum(values) if values else None
    return totals


def _sum(left: int | None, right: int | None) -> int | None:
    return None if left is None and right is None else (left or 0) + (right or 0)


def _attributes(pairs: Iterable[tuple[str, Any]]) -> list[dict[str, Any]]:
    """OTLP JSON attributes: an int as a string, a mapping or list as its JSON, None left out."""
    found = []
    for key, value in pairs:
        if value is None:
            continue
        if isinstance(value, bool):
            encoded = {"boolValue": value}
        elif isinstance(value, int):
            encoded = {"intValue": str(value)}
        elif isinstance(value, float):
            encoded = {"doubleValue": value}
        else:
            encoded = {"stringValue": value if isinstance(value, str) else json.dumps(value)}
        found.append({"key": key, "value": encoded})
    return found


def _digest(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()
