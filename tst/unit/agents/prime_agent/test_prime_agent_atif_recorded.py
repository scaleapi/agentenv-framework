"""Prime Agent's ATIF adapter on its scenarios (``tst/data/prime_agent_atif``): each scenario's turns as the agent
served them, the CLI's ``--mode json`` events, its aux log of the turn's settings, the session log records the bridge
tailed, a subagent's included, and the relay's record of each model call, with its turn context, replayed through the
adapter kit as the SDK runs it live.

The ``synthetic-*`` scenarios are written by ``synthetic.py`` from records shaped as the pinned CLI's serde structs
write them (see ``records.py``): ``synthetic-coding`` (two turns of one conversation), ``synthetic-subagent`` (an
``rlm.spawn`` subagent under the cell that started it), ``synthetic-reasoning`` (INTELLECT-4 at max),
``synthetic-refused`` (the endpoint refusing every call, the turn resumed once), ``synthetic-retried`` (a refusal the
CLI retried itself), ``synthetic-compaction`` (an automatic compaction's summary call) and ``synthetic-image`` (a
picture a cell attached, on a model with no catalog price). Runs recorded through the image land beside them under
their own names, with ``tst/manual/agents_atif/record.py`` and ``make_fixtures.py``, whose docstrings have the steps.
Regenerate the expected documents after an intended change with: python
tst/unit/agents/prime_agent/test_prime_agent_atif_recorded.py."""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[4]
if __name__ == "__main__":
    sys.path.insert(0, str(REPO))

from agentenv_protocol.atif import check_media, profile_of  # noqa: E402

from tst.unit.agents.prime_agent.agent import prime_agent_atif  # noqa: E402
from tst.util.atif_recorded import (  # noqa: E402
    Recordings,
    agent_steps,
    assert_every_call_has_its_result,
    assert_every_model_call_has_its_time_and_usage,
    assert_steps_sum_to_reported_usage,
    images,
    trajectories,
)

RECORDINGS = Recordings(REPO / "tst" / "data" / "prime_agent_atif", prime_agent_atif.PrimeAgentAtif)


@pytest.mark.parametrize("scenario", RECORDINGS.scenarios)
def test_a_recorded_run_replays_to_its_document_under_the_live_rule(scenario):
    RECORDINGS.check(scenario)


@pytest.mark.parametrize("scenario", RECORDINGS.scenarios)
def test_a_recorded_runs_steps_sum_to_the_usage_each_turn_reported(scenario):
    """Each call's own usage, a subagent's and a compaction's included, adds up to what the relay counted for the
    turn, and its cost to the turn's when the turn was priced."""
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


def test_the_synthetic_scenarios_cover_what_the_adapter_maps():
    documents = {scenario: RECORDINGS.replay(scenario) for scenario in RECORDINGS.scenarios
                 if scenario.startswith("synthetic-")}

    image = documents["synthetic-image"]
    assert images(image.document)
    for part in images(image.document):
        check_media(part["source"]["path"], image.media[part["source"]["path"]])

    *refused, closing = agent_steps(documents["synthetic-refused"].document)
    assert len(refused) == 2 and all(step["llm_call_count"] == 0 and "error" in profile_of(step) for step in refused)
    assert profile_of(closing)["state"] == "failed"
    assert any(step["source"] == "system" for step in documents["synthetic-refused"].document["steps"])

    retried = agent_steps(documents["synthetic-retried"].document)
    errors = [index for index, step in enumerate(retried) if "error" in profile_of(step)]
    assert errors and any(step.get("tool_calls") for step in retried[errors[-1]:])

    subagent = documents["synthetic-subagent"].document
    (child,) = subagent["subagent_trajectories"]
    spawning = [call for step in agent_steps(subagent) for call in step.get("tool_calls") or ()
                if "rlm.spawn" in call["arguments"]["code"]]
    assert len(spawning) == 1 and len(agent_steps(child)) == 2

    reasoning = [step for step in agent_steps(documents["synthetic-reasoning"].document)
                 if step.get("llm_call_count") != 0]
    assert reasoning and all(step.get("reasoning_effort") == "max" for step in reasoning)

    compacted = agent_steps(documents["synthetic-compaction"].document)
    assert any("compaction" in profile_of(step) for step in compacted)

    coding = documents["synthetic-coding"].document
    assert coding["final_metrics"]["total_cost_usd"] > 0
    assert any(step.get("reasoning_content") for step in agent_steps(coding))


if __name__ == "__main__":
    RECORDINGS.regenerate()
