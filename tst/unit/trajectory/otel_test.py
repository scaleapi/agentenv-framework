"""A context's ATIF documents as one OpenTelemetry trace in OTLP JSON: OpenInference's span shape and attributes, as
harbor-atif2otel maps them, with no span lasting longer than the run recorded, a context's continuations in one trace,
compactions as CHAIN spans and failures as error statuses."""
from __future__ import annotations

import copy
import functools
import json
import re
from datetime import datetime
from pathlib import Path
from typing import Any

import pytest
from agentenv_protocol.atif import profile_of

from agent_env.trajectory import trace
from agent_env.trajectory.otel import MAX_ATTRIBUTE_BYTES, MAX_TOOL_BYTES, STATUS_ERROR, STATUS_OK
from tst.util.atif_recorded import Replayed, replayed

REPO = Path(__file__).resolve().parents[3]
FIXTURES = REPO / "packages/agentenv-protocol/src/agentenv_protocol/atif/fixtures"
PROTOCOL_FIXTURES = sorted(path.stem for path in FIXTURES.glob("*.json"))
CLAUDE_CODE_SCENARIOS = sorted(path.stem for path in (REPO / "tst/data/claude_code_atif").glob("*.json")
                               if not path.name.endswith(".expected.json"))
_HEX = re.compile(r"[0-9a-f]+")
_VALUE_KINDS = {"stringValue", "intValue", "doubleValue", "boolValue"}


@functools.cache
def _claude_code() -> dict[str, Replayed]:
    return {run.scenario: run for run in replayed("claude-code")}


def _fixture(name: str) -> dict[str, Any]:
    return json.loads((FIXTURES / f"{name}.json").read_text())


def _spans(traced: dict[str, Any]) -> list[dict[str, Any]]:
    [resource] = traced["resourceSpans"]
    [scope] = resource["scopeSpans"]
    return scope["spans"]


def _attributes(span: dict[str, Any]) -> dict[str, Any]:
    found = {}
    for attribute in span["attributes"]:
        [(kind, value)] = attribute["value"].items()
        found[attribute["key"]] = int(value) if kind == "intValue" else value
    return found


def _kind(span: dict[str, Any]) -> str:
    return _attributes(span)["openinference.span.kind"]


def _nanos(timestamp: str) -> int:
    moment = datetime.fromisoformat(timestamp.replace("Z", "+00:00"))
    return int(moment.timestamp()) * 1_000_000_000 + moment.microsecond * 1_000


def assert_otlp_json(traced: dict[str, Any]) -> None:
    """OTLP JSON's shape: hex ids of the right length, one trace id, integer enums, times as decimal strings with the
    start no later than the end, typed attribute values (an int as a string), every parent a span of the trace."""
    [resource] = traced["resourceSpans"]
    assert {"service.name", "telemetry.sdk.name"} <= {a["key"] for a in resource["resource"]["attributes"]}
    [scope] = resource["scopeSpans"]
    assert scope["scope"]["name"] and scope["scope"]["version"]
    spans = scope["spans"]
    ids = [span["spanId"] for span in spans]
    assert len(set(ids)) == len(ids)
    assert len({span["traceId"] for span in spans}) == 1
    assert sum("parentSpanId" not in span for span in spans) == 1
    for span in spans:
        assert len(span["traceId"]) == 32 and _HEX.fullmatch(span["traceId"])
        assert len(span["spanId"]) == 16 and _HEX.fullmatch(span["spanId"])
        assert span.get("parentSpanId", ids[0]) in ids
        assert span["kind"] == 1 and isinstance(span["name"], str)
        assert span["startTimeUnixNano"].isdigit() and span["endTimeUnixNano"].isdigit()
        assert int(span["startTimeUnixNano"]) <= int(span["endTimeUnixNano"])
        assert span["status"]["code"] in (STATUS_OK, STATUS_ERROR)
        for attribute in span["attributes"]:
            [(kind, value)] = attribute["value"].items()
            assert kind in _VALUE_KINDS
            assert not kind == "intValue" or (isinstance(value, str) and value.lstrip("-").isdigit())


def assert_no_made_up_duration(documents: list[dict[str, Any]], traced: dict[str, Any]) -> None:
    """Every span lasts only as long as the run recorded: an LLM or CHAIN span is an instant; a TOOL span lasts until
    its result's recorded arrival, when it has one, else is an instant; an AGENT span runs from its children's first
    start to their last end."""
    arrivals = {result.get("source_call_id"): _nanos(arrived["at"])
                for document in documents for trajectory in [document, *(document.get("subagent_trajectories") or ())]
                for step in trajectory.get("steps") or () for result in (step.get("observation") or {}).get("results") or ()
                if isinstance(arrived := profile_of(result).get("arrived"), dict) and arrived.get("at")}
    spans = _spans(traced)
    children: dict[str, list[dict[str, Any]]] = {}
    for span in spans:
        children.setdefault(span.get("parentSpanId", ""), []).append(span)
    calls = {call["function_name"] for document in documents for trajectory in
             [document, *(document.get("subagent_trajectories") or ())] for step in trajectory.get("steps") or ()
             for call in step.get("tool_calls") or ()}
    for span in spans:
        start, end = int(span["startTimeUnixNano"]), int(span["endTimeUnixNano"])
        kind = _kind(span)
        if kind in ("LLM", "CHAIN"):
            assert start == end, span["name"]
        elif kind == "TOOL":
            assert span["name"] in calls
            assert end == start or end in arrivals.values(), span["name"]
        else:
            below = children.get(span["spanId"], [])
            if below:
                assert start == min(int(child["startTimeUnixNano"]) for child in below)
                assert end == max(int(child["endTimeUnixNano"]) for child in below)
            else:
                assert start == end


@pytest.mark.parametrize("name", PROTOCOL_FIXTURES)
def test_each_protocol_fixture_traces_as_otlp_json_with_no_made_up_duration(name):
    document = _fixture(name)
    traced = trace([document])
    assert_otlp_json(traced)
    assert_no_made_up_duration([document], traced)


@pytest.mark.parametrize("scenario", CLAUDE_CODE_SCENARIOS)
def test_each_claude_code_recording_traces_as_otlp_json_with_no_made_up_duration(scenario):
    document = _claude_code()[scenario].document
    traced = trace([document])
    assert_otlp_json(traced)
    assert_no_made_up_duration([document], traced)


def test_the_spans_follow_harbor_atif2otels_shape_and_openinference_names():
    document = _fixture("coding")
    spans = _spans(trace([document]))
    root = next(span for span in spans if "parentSpanId" not in span)
    attributes = _attributes(root)
    assert attributes["openinference.span.kind"] == "AGENT" and attributes["agent.name"] == document["agent"]["name"]
    assert attributes["session.id"] == document.get("session_id")
    agent_steps = [step for step in document["steps"] if step["source"] == "agent" and step.get("llm_call_count") != 0]
    llms = [span for span in spans if _kind(span) == "LLM"]
    assert len(llms) == len(agent_steps)
    assert all(span["parentSpanId"] == root["spanId"] for span in llms)
    first_llm = _attributes(llms[0])
    assert {"llm.model_name", "input.value", "output.value"} <= first_llm.keys()
    tools = [span for span in spans if _kind(span) == "TOOL"]
    calls = [call for step in document["steps"] for call in step.get("tool_calls") or ()]
    assert [span["name"] for span in tools] == [call["function_name"] for call in calls]
    assert all(span["parentSpanId"] == root["spanId"] for span in tools)


def test_a_late_result_s_call_lasts_until_its_recorded_arrival():
    document = _fixture("late_result")
    spans = _spans(trace([document]))
    late = [span for span in spans if _kind(span) == "TOOL" and span["startTimeUnixNano"] != span["endTimeUnixNano"]]
    assert late
    arrived = [profile_of(result)["arrived"]["at"] for step in document["steps"]
               for result in (step.get("observation") or {}).get("results") or () if profile_of(result).get("arrived")]
    assert {int(span["endTimeUnixNano"]) for span in late} == {_nanos(at) for at in arrived}


def test_several_turns_get_a_turn_span_each_and_one_turn_none():
    two = _spans(trace([_fixture("two_turns")]))
    turns = [span for span in two if span["name"].startswith("turn-")]
    assert [span["name"] for span in turns] == ["turn-0", "turn-1"]
    assert all(_kind(span) == "AGENT" for span in turns)
    assert not [span for span in _spans(trace([_fixture("coding")])) if span["name"].startswith("turn-")]


def test_a_sub_agents_spans_hang_under_the_call_that_spawned_it():
    spans = _spans(trace([_fixture("subagent")]))
    agents = [span for span in spans if _kind(span) == "AGENT"]
    sub = next(span for span in agents if "parentSpanId" in span)
    parent = next(span for span in spans if span["spanId"] == sub["parentSpanId"])
    assert _kind(parent) == "TOOL"
    assert any(span.get("parentSpanId") == sub["spanId"] for span in spans)


def test_a_compaction_is_a_chain_span_with_who_wrote_it():
    document = _claude_code()["compacted"].document
    [chain] = [span for span in _spans(trace([document])) if _kind(span) == "CHAIN"]
    compaction = next(profile_of(step)["compaction"] for step in document["steps"] if profile_of(step).get("compaction"))
    attributes = _attributes(chain)
    assert chain["name"] == "context-management"
    assert attributes["compaction.written_by"] == compaction["written_by"]


def test_failed_results_steps_and_no_model_steps_have_an_error_status():
    document = copy.deepcopy(_fixture("coding"))
    result = next(result for step in document["steps"] for result in (step.get("observation") or {}).get("results") or ())
    result.setdefault("extra", {}).setdefault("agentenv", {})["status"] = "timeout"
    spans = _spans(trace([document]))
    failed_tool = next(span for span in spans if _kind(span) == "TOOL" and span["status"]["code"] == STATUS_ERROR)
    assert failed_tool["status"]["message"] == "result timeout"
    errored = _claude_code()["api-error"].document
    [root] = _spans(trace([errored]))
    assert root["status"] == {"code": STATUS_ERROR, "message": "API Error: 400 refused by the recording proxy"}


def test_a_contexts_continuations_are_one_trace_under_one_agent_span_with_summed_metrics():
    first, second = copy.deepcopy(_fixture("coding")), copy.deepcopy(_fixture("two_turns"))
    first.update(trajectory_id="a", session_id="ctx", continued_trajectory_ref="trajectory.cont-1.json",
                 final_metrics={"total_prompt_tokens": 10, "total_completion_tokens": 1, "total_cost_usd": 0.5})
    second.update(trajectory_id="b", session_id="ctx",
                  final_metrics={"total_prompt_tokens": 20, "total_completion_tokens": 2, "total_cost_usd": 0.25})
    traced = trace([first, second])
    assert_otlp_json(traced)
    assert_no_made_up_duration([first, second], traced)
    spans = _spans(traced)
    root = next(span for span in spans if "parentSpanId" not in span)
    attributes = _attributes(root)
    assert (attributes["llm.token_count.prompt"], attributes["llm.token_count.total"]) == (30, 33)
    assert attributes["llm.cost.total"] == 0.75
    expected = sum(1 for document in (first, second) for step in document["steps"]
                   if step["source"] == "agent" and step.get("llm_call_count") != 0)
    assert len([span for span in spans if _kind(span) == "LLM"]) == expected
    assert trace([first, second]) == traced


def test_long_values_are_cut_as_harbor_atif2otel_cuts_them():
    document = copy.deepcopy(_fixture("coding"))
    agent_step = next(step for step in document["steps"] if step["source"] == "agent" and step.get("tool_calls"))
    agent_step["message"] = "é" * MAX_ATTRIBUTE_BYTES
    agent_step["tool_calls"][0]["arguments"] = {"text": "x" * (MAX_TOOL_BYTES * 2)}
    spans = _spans(trace([document]))
    output = next(_attributes(span)["output.value"] for span in spans
                  if _kind(span) == "LLM" and _attributes(span)["output.value"].startswith("é"))
    assert len(output.encode()) <= MAX_ATTRIBUTE_BYTES and output.endswith("...[truncated]")
    tool_input = next(_attributes(span)["input.value"] for span in spans if _kind(span) == "TOOL")
    assert len(tool_input.encode()) <= MAX_TOOL_BYTES and tool_input.endswith("...[truncated]")


def test_a_step_with_no_time_sits_at_its_neighbours_time_and_lasts_none():
    document = copy.deepcopy(_fixture("coding"))
    for minute, step in enumerate(document["steps"]):
        step["timestamp"] = f"2026-05-01T10:{minute:02d}:00Z"
    untimed = document["steps"][2]
    del untimed["timestamp"]
    traced = trace([document])
    assert_otlp_json(traced)
    assert_no_made_up_duration([document], traced)
    before = _nanos(document["steps"][1]["timestamp"])
    spans = _spans(traced)
    assert all(int(span["startTimeUnixNano"]) >= _nanos(document["steps"][0]["timestamp"]) for span in spans)
    if untimed["source"] == "agent":
        assert before in {int(span["startTimeUnixNano"]) for span in spans if _kind(span) == "LLM"}


def test_a_sub_agent_with_no_times_sits_at_its_calls_time():
    spans = _spans(trace([_fixture("subagent")]))
    assert all(int(span["startTimeUnixNano"]) > 0 for span in spans)


@pytest.mark.parametrize("steps", [[None], "not steps", 7, [{"step_id": 1, "source": "agent", "tool_calls": 5,
                                                            "observation": [1], "metrics": "x", "extra": 3}],
                                   [{"step_id": 1, "source": "user", "message": [{"type": "image", "source": "bad"}]}]])
def test_a_copy_shaped_as_no_atif_traces_as_far_as_it_goes(steps):
    traced = trace([{"schema_version": "ATIF-v1.8", "session_id": "s", "agent": {"name": "a"}, "steps": steps}])
    assert_otlp_json(traced)


def _agent_step(step_id: int, call_id: str, function: str, output: str, *, ref: str | None = None) -> dict[str, Any]:
    result: dict[str, Any] = {"source_call_id": call_id, "content": output}
    if ref:
        result["subagent_trajectory_ref"] = [{"trajectory_id": ref}]
    return {"step_id": step_id, "source": "agent", "timestamp": f"2026-05-01T10:00:0{step_id}Z", "message": "",
            "llm_call_count": 1, "tool_calls": [{"tool_call_id": call_id, "function_name": function, "arguments": {}}],
            "observation": {"results": [result]}}


def _trajectory(trajectory_id: str, steps: list[dict[str, Any]], subagents=None) -> dict[str, Any]:
    document = {"schema_version": "ATIF-v1.8", "session_id": "ctx", "trajectory_id": trajectory_id,
                "agent": {"name": trajectory_id, "version": "1"},
                "steps": [{"step_id": 0, "source": "user", "timestamp": "2026-05-01T10:00:00Z", "message": "go"},
                          *steps]}
    if subagents:
        document["subagent_trajectories"] = subagents
    return document


def test_a_restart_that_reuses_a_call_id_keeps_each_calls_own_result():
    first = _trajectory("a", [_agent_step(1, "call-1", "read", "from the first document")])
    second = _trajectory("b", [_agent_step(1, "call-1", "read", "from the second document")])
    outputs = [_attributes(span)["output.value"] for span in _spans(trace([first, second])) if _kind(span) == "TOOL"]
    assert outputs == ["from the first document", "from the second document"]


def test_each_restart_supplies_its_own_default_model_for_llm_spans():
    first = _trajectory("a", [_agent_step(1, "c1", "read", "one")])
    first["agent"]["model_name"] = "first"
    second = _trajectory("b", [_agent_step(1, "c2", "read", "two"),
                                _agent_step(2, "c3", "read", "three")])
    second["agent"]["model_name"] = "second"
    second["steps"][-1]["model_name"] = "override"
    third = _trajectory("c", [_agent_step(1, "c4", "read", "four")])

    spans = _spans(trace([first, second, third]))
    assert [(span["name"], _attributes(span).get("llm.model_name")) for span in spans if _kind(span) == "LLM"] == [
        ("first", "first"), ("second", "second"), ("override", "override"), ("llm", None)]


def test_a_sub_agent_a_sub_agent_spawns_hangs_under_its_call_and_a_loop_of_references_ends():
    deeper = _trajectory("deeper", [_agent_step(1, "d1", "grep", "found", ref="sub")])
    sub = _trajectory("sub", [_agent_step(1, "s1", "Task", "delegated", ref="deeper")])
    root = _trajectory("root", [_agent_step(1, "r1", "Task", "delegated", ref="sub")], subagents=[sub, deeper])
    spans = _spans(trace([root]))
    assert_otlp_json({"resourceSpans": [{"resource": {"attributes": [
        {"key": "service.name", "value": {"stringValue": "x"}},
        {"key": "telemetry.sdk.name", "value": {"stringValue": "x"}}]},
        "scopeSpans": [{"scope": {"name": "x", "version": "1"}, "spans": spans}]}]})
    by_id = {span["spanId"]: span for span in spans}
    agents = {span["name"]: span for span in spans if _kind(span) == "AGENT"}
    assert set(agents) == {"root", "sub", "deeper"}
    assert by_id[agents["deeper"]["parentSpanId"]]["name"] == "Task"
    assert by_id[by_id[agents["deeper"]["parentSpanId"]]["parentSpanId"]]["name"] == "sub"
    assert sum(span["name"] == "sub" for span in spans) == 1


def test_a_sub_agent_named_as_its_parent_is_traced_and_only_a_reference_back_to_the_same_one_stops():
    child = _trajectory("worker", [_agent_step(1, "c1", "grep", "the child's work")])
    worker = _trajectory("worker", [_agent_step(1, "w1", "Task", "delegated", ref="worker")], subagents=[child])
    root = _trajectory("root", [_agent_step(1, "r1", "Task", "delegated", ref="worker")], subagents=[worker])
    spans = _spans(trace([root]))
    assert [span["name"] for span in spans if _kind(span) == "AGENT"] == ["root", "worker", "worker"]
    assert "the child's work" in {_attributes(span)["output.value"] for span in spans if _kind(span) == "TOOL"}
