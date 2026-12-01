"""`task run` shows an always_on step its response as it shows a prompt_agent step's."""

from __future__ import annotations

from types import SimpleNamespace

from agent_env.cli.task.run import _step_output_lines
from agent_env.task_step.context import PromptResponse, TaskStepContext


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
    assert "trajectory_object_urls (3, in turn order):\n" + "\n".join(f"    - {u}" for u in wakes) in lines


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
    assert "trajectory_object_urls (3, in turn order):\n" + "\n".join(f"    - {u}" for u in turns) in lines


def test_turns_sharing_one_atif_document_list_it_once():
    context = TaskStepContext(prompt_responses=[PromptResponse(
        prompt_id="chat", response="Booked.", step_id="chat", agent_trajectory_object_url="s3://b/atif.json",
        target_agent_per_turn_trajectory_object_urls=["s3://b/atif.json"] * 3)])

    [lines] = _step_output_lines(SimpleNamespace(type="prompt_agent", id="chat"), context)

    assert "agent_trajectory_object_url: s3://b/atif.json" in lines and "trajectory_object_urls" not in lines
