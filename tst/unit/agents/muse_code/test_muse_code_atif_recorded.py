"""Muse Code's ATIF adapter on real runs, recorded through the agent's image, built from its folder, on the pinned CLI
with atif/1 prescribed (``tst/data/muse_code_atif``): each scenario's turns as the agent served them, the CLI's
``exec --json`` records, its aux log of the turn's settings, the root session's log records the bridge tailed and the
relay's record of each model call, with the CLI session and role its headers named, and its turn context, replayed
through the adapter kit as the SDK ran it live.

The scenarios: ``coding`` (two turns of one conversation, each with its background reminder's calls), ``browser`` (a
screenshot a browser's MCP tool returned to the model), ``reasoning`` (the model's highest effort), ``refused`` (the
endpoint refusing every call), ``retried`` (failed attempts the CLI retried itself) and ``subagent`` (a subagent_spawn
call's sub-agent, whose calls the relay saw under its own session).
Regenerate the expected documents after an intended change with: python
tst/unit/agents/muse_code/test_muse_code_atif_recorded.py. Record the runs again, as a bump of the pinned CLI asks,
with ``tst/manual/agents_atif/record.py`` and ``make_fixtures.py``, whose docstrings have the steps."""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[4]
if __name__ == "__main__":
    sys.path.insert(0, str(REPO))

from agentenv_protocol.atif import check_media, profile_of  # noqa: E402

from tst.unit.agents.muse_code.agent import muse_code_atif  # noqa: E402
from tst.util.atif_recorded import (  # noqa: E402
    Recordings,
    agent_steps,
    assert_every_call_has_its_result,
    assert_every_model_call_has_its_time_and_usage,
    assert_steps_sum_to_reported_usage,
    images,
    trajectories,
)

RECORDINGS = Recordings(REPO / "tst" / "data" / "muse_code_atif", muse_code_atif.MuseCodeAtif)


@pytest.mark.parametrize("scenario", RECORDINGS.scenarios)
def test_a_recorded_run_replays_to_its_document_under_the_live_rule(scenario):
    RECORDINGS.check(scenario)


@pytest.mark.parametrize("scenario", RECORDINGS.scenarios)
def test_a_recorded_runs_steps_sum_to_the_usage_each_turn_reported(scenario):
    """Each call's own usage, the reminders', the retries' and the sub-agent's included, adds up to what the relay
    counted for the turn."""
    assert_steps_sum_to_reported_usage(RECORDINGS.replay(scenario).document, RECORDINGS.recorded(scenario)[1])


@pytest.mark.parametrize("scenario", RECORDINGS.scenarios)
def test_every_model_call_of_a_recorded_run_is_a_step_with_its_time_model_and_usage(scenario):
    document = RECORDINGS.replay(scenario).document
    assert_every_model_call_has_its_time_and_usage(document)
    model_steps = [step for trajectory in trajectories(document) for step in agent_steps(trajectory)
                   if step.get("llm_call_count") != 0]
    turns = RECORDINGS.data(scenario)["turns"]
    answered = [entry for turn in turns for entry in turn["aux"]
                if entry["name"] == "calls" and entry["record"]["outcome"] in ("answered", "unreported")]
    assert len(model_steps) == len(answered) == sum(
        ((turn["usage"] or {}).get("provider_details") or {}).get("model_calls", 0) for turn in turns)


@pytest.mark.parametrize("scenario", RECORDINGS.scenarios)
def test_every_call_of_a_recorded_run_has_its_result(scenario):
    assert_every_call_has_its_result(RECORDINGS.replay(scenario).document)


def test_the_recordings_cover_what_the_adapter_maps():
    documents = {scenario: RECORDINGS.replay(scenario) for scenario in RECORDINGS.scenarios}
    browser = documents["browser"]
    assert images(browser.document)
    for image in images(browser.document):
        check_media(image["source"]["path"], browser.media[image["source"]["path"]])
    assert any(call["function_name"].startswith("mcp__") for step in agent_steps(browser.document)
               for call in step.get("tool_calls") or ())

    *refused, closing = agent_steps(documents["refused"].document)
    assert refused and all(step["llm_call_count"] == 0 and "error" in profile_of(step) for step in refused)
    assert profile_of(closing)["state"] == "failed"

    retried = agent_steps(documents["retried"].document)
    errors = [index for index, step in enumerate(retried) if "error" in profile_of(step)]
    assert errors and any(step.get("tool_calls") for step in retried[errors[-1]:])

    subagent = agent_steps(documents["subagent"].document)
    assert any(call["function_name"] == "subagent_spawn" for step in subagent for call in step.get("tool_calls") or ())

    reasoning = [step for step in agent_steps(documents["reasoning"].document) if step.get("llm_call_count") != 0]
    assert reasoning and any(step.get("reasoning_effort") == "max" for step in reasoning)


if __name__ == "__main__":
    RECORDINGS.regenerate()
