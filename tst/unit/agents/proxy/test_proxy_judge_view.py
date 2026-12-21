"""What a judge reads of a proxy run. Its default view is pinned in ``default_compaction.json``, what it was before
the proxy kept each call's id and place, each recorded call's whole usage, an env tool's result whole and its thinking's
signatures and redacted data; a raw view holds those; and the atif/1 copy gives a judge the turn's calls, results,
answer and screenshot."""
from __future__ import annotations

import base64
import json
from pathlib import Path
from typing import Any

import pytest

from agentenv_protocol.a2a_agent.proxy_atif import CALL_ID, CALL_INDEX, TOOL_CONTENT, USAGE, ProxyAtif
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
from tst.unit.agents.proxy.proxy_turns import DATA, GIVEN_IDS, SHOT, SIGNATURE, record

PINNED = json.loads((Path(__file__).resolve().parents[3] / "data" / "proxy_judge_view" / "default_compaction.json")
                    .read_text())
FILTERS = {"default": TrajectoryFilter(), "no_tool_results": TrajectoryFilter(include_tool_call_results=False),
           "no_response": TrajectoryFilter(include_response=False)}


@pytest.fixture(scope="module")
def turns() -> list[list[dict[str, Any]]]:
    return record()


@pytest.mark.parametrize("name", FILTERS)
def test_a_judges_default_view_of_a_proxy_run_is_pinned(turns, name):
    assert [json.loads(json.dumps(compact_otel_trajectory(spans, FILTERS[name]))) for spans in turns] == PINNED[name]


def test_a_model_call_with_several_thinking_blocks_is_a_thinking_event_for_each(turns):
    """LiteLLM gives each block beside their text joined; each block keeps its own signature, which a replay sends
    back."""
    events, _ = compact_otel_trajectory(turns[0], TrajectoryFilter(include_thinking=True))

    assert [event["text"] for event in events if event["type"] == "thinking"] == [
        "Check the list first.", "First.", "Second."]


def test_a_raw_view_of_a_proxy_run_holds_each_calls_id_and_place_its_usage_tool_content_and_thinking(turns):
    """What a judge given the raw spans, or a screenshot judge given their text, reads besides the default view."""
    first, second = turns
    tools = [span for span in first if span["attributes"]["gen_ai.operation.name"] == "execute_tool"]
    [minted] = {span["attributes"][CALL_ID] for span in tools} - GIVEN_IDS

    assert [span["attributes"][CALL_ID] for span in tools] == ["toolu_1", "toolu_2", "toolu_3", minted, "c1", "c2"]
    assert [span["attributes"][CALL_INDEX] for span in tools] == [0, 1, 2, 3, 4, 5]
    assert second[0]["attributes"][CALL_ID] == "a7" and CALL_INDEX not in second[0]["attributes"]
    assert [json.loads(span["attributes"].get(USAGE, "{}")).get("cache_read_tokens") for span in first
            if span["attributes"]["gen_ai.operation.name"] == "chat"] == [100, None, None]
    assert [span["name"] for span in first if TOOL_CONTENT in span["attributes"]] == ["shot"]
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
