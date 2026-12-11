"""`task run` shows an always_on step its response as it shows a prompt_agent step's."""

from __future__ import annotations

from types import SimpleNamespace

from agent_env.cli.task.run import _step_output_lines
from agent_env.task_step.context import PromptResponse, TaskStepContext, TurnTrajectory


def test_an_always_on_steps_response_is_shown():
    context = TaskStepContext(prompt_responses=[PromptResponse(prompt_id="loop", response="Recap sent.", step_id="loop")])

    [lines] = _step_output_lines(SimpleNamespace(type="always_on", id="loop"), context)

    assert "prompt_id: loop" in lines and "Recap sent." in lines


def test_an_always_on_step_without_a_response_shows_nothing():
    assert _step_output_lines(SimpleNamespace(type="always_on", id="loop"), TaskStepContext()) == []


def test_an_always_on_step_shows_its_own_response_when_a_parallel_step_added_a_later_one():
    context = TaskStepContext(prompt_responses=[
        PromptResponse(prompt_id="loop", response="Recap sent.", step_id="loop"),
        PromptResponse(prompt_id="side", response="Side answer.", step_id="side")])

    [lines] = _step_output_lines(SimpleNamespace(type="always_on", id="loop"), context)

    assert "Recap sent." in lines and "Side answer." not in lines


def test_an_always_on_steps_output_lists_every_wakes_trajectory_not_only_the_last():
    wakes = [f"s3://b/wake-{n}.json" for n in range(1, 4)]
    context = TaskStepContext(prompt_responses=[PromptResponse(
        prompt_id="loop", response="Recap sent.", step_id="loop", agent_trajectory_object_url=wakes[-1],
        target_agent_per_turn_trajectory_object_urls=[wakes[0], None, *wakes[1:]])])

    [lines] = _step_output_lines(SimpleNamespace(type="always_on", id="loop"), context)

    assert f"agent_trajectory_object_url: {wakes[-1]}" in lines
    assert ("trajectory_object_urls (3, in turn order):\n"
            f"    - turn 1 of 4: {wakes[0]}\n    - turn 3 of 4: {wakes[1]}\n    - turn 4 of 4: {wakes[2]}") in lines


def test_each_listed_trajectory_names_its_turn_since_a_turn_that_stored_none_is_skipped():
    """Turn 2 stored no trajectory, so the second url listed is turn 3's: the line says so rather than leave a reader to
    count it as turn 2."""
    context = TaskStepContext(prompt_responses=[PromptResponse(
        prompt_id="chat", response="Booked.", step_id="chat", agent_trajectory_object_url="s3://b/3.json",
        target_agent_per_turn_trajectory_object_urls=["s3://b/1.json", None, "s3://b/3.json"])])

    [lines] = _step_output_lines(SimpleNamespace(type="prompt_agent", id="chat"), context)

    assert "    - turn 1 of 3: s3://b/1.json\n    - turn 3 of 3: s3://b/3.json" in lines


def test_an_always_on_steps_listed_trajectories_name_their_wake_and_a_nudge():
    """The per-turn list holds wake 1's nudge beside the wakes, so turn 2 is that nudge and turn 3 is wake 2."""
    urls = ["s3://b/wake-1.json", "s3://b/nudge-1.json", "s3://b/wake-2.json"]
    context = TaskStepContext(prompt_responses=[PromptResponse(
        prompt_id="loop", response="Recap sent.", step_id="loop", agent_trajectory_object_url=urls[-1],
        target_agent_per_turn_trajectory_object_urls=urls,
        target_agent_per_turn_trajectories=[TurnTrajectory(format=None, atif=None, wake=1, nudge=False),
                                            TurnTrajectory(format=None, atif=None, wake=1, nudge=True),
                                            TurnTrajectory(format=None, atif=None, wake=2, nudge=False)])])

    [lines] = _step_output_lines(SimpleNamespace(type="always_on", id="loop"), context)

    assert (f"    - turn 1 of 3 (wake 1): {urls[0]}\n    - turn 2 of 3 (nudge after wake 1): {urls[1]}\n"
            f"    - turn 3 of 3 (wake 2): {urls[2]}") in lines


def test_a_single_turn_response_lists_no_trajectories_beside_its_one():
    context = TaskStepContext(prompt_responses=[PromptResponse(
        prompt_id="loop", response="Recap sent.", step_id="loop", agent_trajectory_object_url="s3://b/only.json",
        target_agent_per_turn_trajectory_object_urls=["s3://b/only.json"])])

    [lines] = _step_output_lines(SimpleNamespace(type="always_on", id="loop"), context)

    assert "agent_trajectory_object_url: s3://b/only.json" in lines and "trajectory_object_urls" not in lines


def test_a_multi_turn_prompt_agent_steps_output_lists_every_turns_trajectory():
    turns = [f"s3://b/turn-{n}.json" for n in range(1, 4)]
    context = TaskStepContext(prompt_responses=[PromptResponse(
        prompt_id="chat", response="Booked.", step_id="chat", agent_trajectory_object_url=turns[-1],
        target_agent_per_turn_trajectory_object_urls=turns)])

    [lines] = _step_output_lines(SimpleNamespace(type="prompt_agent", id="chat"), context)

    assert f"agent_trajectory_object_url: {turns[-1]}" in lines
    assert "trajectory_object_urls (3, in turn order):\n" + "\n".join(
        f"    - turn {n} of 3: {u}" for n, u in enumerate(turns, 1)) in lines


def test_turns_sharing_one_atif_document_list_it_once():
    context = TaskStepContext(prompt_responses=[PromptResponse(
        prompt_id="chat", response="Booked.", step_id="chat", agent_trajectory_object_url="s3://b/atif.json",
        target_agent_per_turn_trajectory_object_urls=["s3://b/atif.json"] * 3)])

    [lines] = _step_output_lines(SimpleNamespace(type="prompt_agent", id="chat"), context)

    assert "agent_trajectory_object_url: s3://b/atif.json" in lines and "trajectory_object_urls" not in lines


def test_a_document_several_turns_stored_is_listed_at_the_last_of_them():
    """An atif/1 run whose second turn's copy failed stores [A, B, A]: A is rewritten each turn, so it is turn 3's."""
    context = TaskStepContext(prompt_responses=[PromptResponse(
        prompt_id="chat", response="Booked.", step_id="chat", agent_trajectory_object_url="s3://b/atif.json",
        target_agent_per_turn_trajectory_object_urls=["s3://b/atif.json", "s3://b/native-2.json", "s3://b/atif.json"])])

    [lines] = _step_output_lines(SimpleNamespace(type="prompt_agent", id="chat"), context)

    assert ("trajectory_object_urls (2, in turn order):\n"
            "    - turn 2 of 3: s3://b/native-2.json\n    - turn 3 of 3: s3://b/atif.json") in lines
