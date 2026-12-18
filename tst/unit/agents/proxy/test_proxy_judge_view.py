"""What a judge reads of a proxy run now that the proxy keeps each call's id, each recorded call's whole usage, an env
tool's result whole and its thinking's signatures and redacted data. ``spans_before_call_ids.json`` holds the spans the
proxy recorded for ``proxy_turns``' two turns before it kept them: the default compaction of today's spans is that of
those, a raw view gains only those fields, and the atif/1 copy gives a judge the turn's calls, results, answer and
screenshot."""
from __future__ import annotations

import base64
import copy
import json
from pathlib import Path
from typing import Any

import pytest

from agentenv_protocol.a2a_agent.proxy_atif import CALL_ID, TOOL_CONTENT, USAGE, ProxyAtif
from agentenv_protocol.atif import Fed, RecordedTask, TurnContext, check_adapter, task_document

from agent_env.task_step.task_steps.verifiers.judge_utils.atif_turns import (
    compact_atif_trajectory,
    transcript_from_atif,
)
from agent_env.task_step.task_steps.verifiers.judge_utils.trajectory_filter import (
    ImageFrame,
    TrajectoryFilter,
    compact_otel_trajectory,
    strip_trajectory_images,
)
from tst.unit.agents.proxy.proxy_turns import DATA, GIVEN_IDS, LITELLM, SHOT, SIGNATURE, record

BEFORE = json.loads((Path(__file__).resolve().parents[3] / "data" / "proxy_judge_view" / "spans_before_call_ids.json")
                    .read_text())


@pytest.fixture(scope="module")
def turns() -> list[list[dict[str, Any]]]:
    return record()


@pytest.mark.parametrize("trajectory_filter", [
    TrajectoryFilter(), TrajectoryFilter(include_tool_call_results=False), TrajectoryFilter(include_response=False)])
def test_the_default_compaction_of_a_proxy_run_is_what_it_was_before(turns, trajectory_filter):
    for spans, before in zip(turns, BEFORE, strict=True):
        assert compact_otel_trajectory(spans, trajectory_filter) == compact_otel_trajectory(before, trajectory_filter)


def test_a_model_call_with_several_thinking_blocks_is_now_a_thinking_event_for_each(turns):
    """LiteLLM gives each block beside their text joined, which the proxy kept before; each block keeps its own
    signature now, which a replay sends back."""
    with_thinking = TrajectoryFilter(include_thinking=True)
    now, _ = compact_otel_trajectory(turns[0], with_thinking)
    before, _ = compact_otel_trajectory(BEFORE[0], with_thinking)

    def thinking(events: list[dict]) -> list[str]:
        return [event["text"] for event in events if event["type"] == "thinking"]

    assert thinking(before) == ["Check the list first.", LITELLM["reasoning_content"]]
    assert thinking(now) == ["Check the list first.", "First.", "Second."]
    assert [event for event in now if event["type"] != "thinking"] == [
        event for event in before if event["type"] != "thinking"]


def test_a_raw_view_of_a_proxy_run_gains_only_the_call_ids_usage_tool_content_and_thinking_it_kept(turns):
    """What a judge given the raw spans, or a screenshot judge given their text, now reads besides what it did."""
    first, second = turns
    tools = [span for span in first if span["attributes"]["gen_ai.operation.name"] == "execute_tool"]
    [minted] = {span["attributes"][CALL_ID] for span in tools} - GIVEN_IDS

    assert [span["attributes"][CALL_ID] for span in tools] == ["toolu_1", "toolu_2", "toolu_3", minted, "c1", "c2"]
    assert second[0]["attributes"][CALL_ID] == "a7"
    assert [_parsed(span)["attributes"].get(USAGE, {}).get("cache_read_tokens") for span in first
            if span["attributes"]["gen_ai.operation.name"] == "chat"] == [100, None, None]
    assert [span["name"] for span in first if TOOL_CONTENT in span["attributes"]] == ["shot"]
    assert [_without_gains(spans, minted) for spans in turns] == [[_parsed(span) for span in spans] for spans in BEFORE]
    text = strip_trajectory_images(json.dumps(first))
    assert SIGNATURE in text and DATA in text and "<image omitted>" in text
    assert base64.b64encode(SHOT).decode() not in text


def test_a_judge_reading_the_proxys_atif_copy_gets_its_calls_results_answer_and_screenshot(turns):
    run = check_adapter(ProxyAtif, [
        RecordedTask(context=TurnContext(index=index, context_id="ctx", task_id=f"t{index}", inbound=[prompt],
                                         started_at=spans[0]["start_time"]),
                     records=[Fed(span) for span in spans], final=[answer], ended_at=spans[-1]["end_time"])
        for index, (spans, prompt, answer) in enumerate(zip(
            turns, ["Add a crate, look at the page and check the shell.", "Once more."], ["Done.", "Again."]))])
    run.raise_for_errors()
    view = task_document(run.document, ["t0"])

    events, files = compact_atif_trajectory(view, TrajectoryFilter())
    native, _ = compact_otel_trajectory(turns[0], TrajectoryFilter())

    def calls(found: list[dict]) -> list[tuple[str, Any]]:
        return [(event["tool"], event["input"]) for event in found if event["type"] == "tool_call"]

    assert calls(events) == calls(native) == [
        ("add_item", {"item": "crate"}), ("shot", {}), ("bash", {"command": "echo hi"}),
        ("bash", {"command": "exit 3"}), ("add_item", {"item": "box"}), ("add_item", {"item": "box"})]
    results = [event for event in events if event["type"] == "tool_result"]
    assert [event.get("output") for event in results] == [
        json.dumps({"added": "crate"}), None, "hi\n", "", json.dumps({"added": "box"}), json.dumps({"added": "box"})]
    [(path, shot)] = files
    assert results[1]["output_file"] == path and json.loads(shot)[0] == {"type": "text", "text": "The page."}
    assert events[-1]["type"] == "final_response" and events[-1]["text"] == "Done."
    transcript, frames = transcript_from_atif(view, lambda name: run.media.get(name))
    assert frames == [ImageFrame(media_type="image/png", data=base64.b64encode(SHOT).decode())]
    assert [action.tool for action in transcript.actions if action.screenshot] == ["shot"]


def _parsed(span: dict[str, Any]) -> dict[str, Any]:
    """A span with its JSON attributes read, as two recordings compare."""
    attributes = {key: json.loads(value) if key in ("gen_ai.prompt", "gen_ai.completion", USAGE, TOOL_CONTENT)
                  else value for key, value in span["attributes"].items()}
    return {**span, "attributes": attributes}


def _without_gains(spans: list[dict[str, Any]], minted: str) -> list[dict[str, Any]]:
    """The spans as the proxy recorded them before: without a call's id, a call's whole usage or a tool's whole
    result, a thinking block without its signature and a redacted one without its data, a call the model gave no id
    without the one the proxy gave it, and LiteLLM's thinking as the text it gives beside the blocks."""
    out = []
    for span in copy.deepcopy(spans):
        span = _parsed(span)
        for key in (CALL_ID, USAGE, TOOL_CONTENT):
            span["attributes"].pop(key, None)
        if span["attributes"]["gen_ai.operation.name"] == "chat":
            blocks = span["attributes"]["gen_ai.completion"]["content"]
            for block in blocks:
                block.pop("signature", None)
                block.pop("data", None)
                if block["type"] == "tool_use" and block["id"] == minted:
                    block["id"] = None
            if [block.get("thinking") for block in blocks if block["type"] == "thinking"] == ["First.", "Second."]:
                blocks[:2] = [{"type": "thinking", "thinking": LITELLM["reasoning_content"]}]
        out.append(span)
    return out
