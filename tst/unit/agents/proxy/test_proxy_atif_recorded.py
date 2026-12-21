"""The proxy's ATIF adapter on real runs (``tst/data/proxy_atif``), recorded by ``tst/manual/proxy_atif/record.py``: a
driver playing each scenario's turns through the proxy with atif/1 prescribed, its model calls made through LiteLLM and
recorded with their messages and usage, as a trainer's driver records them. Each scenario's turns as the proxy served
them, its spans and the usage each turn reported, replayed through the adapter kit as the SDK ran it live.

The scenarios: ``messages`` (two coding turns of one conversation through Anthropic's Messages API, with signed
thinking), ``chat`` (a coding turn through the OpenAI chat API, its thinking the blocks LiteLLM gives), ``browser``
(Playwright MCP's screenshot returned to the model) and ``unrecorded`` (a turn whose driver records no model call).
Regenerate the expected documents after an intended change with: python
tst/unit/agents/proxy/test_proxy_atif_recorded.py. Record the runs again with ``tst/manual/proxy_atif/record.py``, whose
docstring has the steps."""
from __future__ import annotations

import base64
import json
import sys
from pathlib import Path
from typing import Any

import pytest

REPO = Path(__file__).resolve().parents[4]
if __name__ == "__main__":
    sys.path.insert(0, str(REPO))

from agentenv_protocol.a2a_agent.proxy_atif import CALL_ID, CALL_INDEX, TOOL_CONTENT, ProxyAtif  # noqa: E402
from agentenv_protocol.atif import check_media, tasks  # noqa: E402

from tst.util.atif_recorded import (  # noqa: E402
    Recordings,
    agent_steps,
    assert_every_call_has_its_result,
    assert_every_model_call_has_its_time_and_usage,
    assert_steps_sum_to_reported_usage,
    images,
)

RECORDINGS = Recordings(REPO / "tst" / "data" / "proxy_atif", ProxyAtif)
MODEL_DRIVEN = [scenario for scenario in RECORDINGS.scenarios if scenario != "unrecorded"]


def spans(scenario: str, operation: str) -> list[dict[str, Any]]:
    return [span for turn in RECORDINGS.data(scenario)["turns"] for span in turn["native"]
            if span["attributes"]["gen_ai.operation.name"] == operation]


def blocks(span: dict[str, Any]) -> list[dict[str, Any]]:
    return json.loads(span["attributes"]["gen_ai.completion"])["content"]


@pytest.mark.parametrize("scenario", RECORDINGS.scenarios)
def test_a_recorded_run_replays_to_its_document_under_the_live_rule(scenario):
    RECORDINGS.check(scenario)


@pytest.mark.parametrize("scenario", RECORDINGS.scenarios)
def test_a_recorded_runs_steps_sum_to_the_usage_each_turn_reported(scenario):
    assert_steps_sum_to_reported_usage(RECORDINGS.replay(scenario).document, RECORDINGS.recorded(scenario)[1])


@pytest.mark.parametrize("scenario", RECORDINGS.scenarios)
def test_every_model_call_of_a_recorded_run_is_a_step_with_its_time_model_and_usage(scenario):
    document = RECORDINGS.replay(scenario).document
    assert_every_model_call_has_its_time_and_usage(document)
    assert_every_call_has_its_result(document)


@pytest.mark.parametrize("scenario", MODEL_DRIVEN)
def test_each_recorded_thinking_blocks_signature_and_redacted_data_are_kept_byte_for_byte(scenario):
    recorded = [(block.get("signature"), block.get("data")) for span in spans(scenario, "chat")
                for block in blocks(span) if block["type"] in ("thinking", "redacted_thinking")]
    kept = [(block.get("signature"), block.get("data")) for step in agent_steps(RECORDINGS.replay(scenario).document)
            for block in step.get("extra", {}).get("agentenv", {}).get("reasoning") or ()]

    assert any(signature for signature, _ in recorded) and kept == recorded


@pytest.mark.parametrize("scenario", RECORDINGS.scenarios)
def test_each_action_is_the_result_of_the_call_it_places_among_its_turns_calls(scenario):
    """An unrecorded turn's actions place no call."""
    document = RECORDINGS.replay(scenario).document
    for turn, task in zip(RECORDINGS.data(scenario)["turns"], tasks(document), strict=True):
        made = [call["tool_call_id"] for step in task.steps if step["source"] == "agent" and step["llm_call_count"]
                for call in step.get("tool_calls") or ()]
        answered = {result["source_call_id"] for step in task.steps
                    for result in (step.get("observation") or {}).get("results") or ()}
        actions = [span["attributes"] for span in turn["native"]
                   if span["attributes"]["gen_ai.operation.name"] == "execute_tool"]

        assert all((CALL_INDEX in action) == (scenario in MODEL_DRIVEN) for action in actions)
        assert all(made[action[CALL_INDEX]] == action[CALL_ID] and action[CALL_ID] in answered
                   for action in actions if CALL_INDEX in action)


def test_the_screenshot_the_browser_returned_is_a_media_file_of_the_copy():
    run = RECORDINGS.replay("browser")
    returned = [block["data"] for span in spans("browser", "execute_tool") if TOOL_CONTENT in span["attributes"]
                for block in json.loads(span["attributes"][TOOL_CONTENT]) if block["type"] == "image"]

    [shot, *_] = images(run.document)
    check_media(shot["source"]["path"], run.media[shot["source"]["path"]])
    written = json.dumps(run.document)
    assert returned and all(base64.b64decode(data) in run.media.values() and data not in written for data in returned)


def test_an_unrecorded_turns_actions_are_steps_with_no_model_call():
    *actions, answer = agent_steps(RECORDINGS.replay("unrecorded").document)

    assert actions and all(step["llm_call_count"] == 0 and step["tool_calls"] for step in actions)
    assert answer["llm_call_count"] == 0 and answer["message"]


@pytest.mark.parametrize("scenario", MODEL_DRIVEN)
def test_from_atif_gives_back_each_recorded_model_calls_blocks(scenario):
    """What a replay of the run sends the provider: each call's thinking with its signature, its text and its calls
    under their ids, as the model gave them."""
    replayed = [blocks(span) for span in ProxyAtif.from_atif(RECORDINGS.replay(scenario).document).log
                if span["attributes"]["gen_ai.operation.name"] == "chat"]

    assert replayed == [[block for block in blocks(span) if block["type"] != "text" or block["text"]]
                        for span in spans(scenario, "chat")]


if __name__ == "__main__":
    RECORDINGS.regenerate()
