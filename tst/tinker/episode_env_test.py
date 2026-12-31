"""The Tinker helper's episodes on the Episode API's fake steps, as tinker-cookbook's rollouts step them: a rollout's
tool calls run on its turn and its reply ends it with the task's reward, filed in its run group; on Qwen3's renderer,
its tools declared and a sampled call parsed, run and answered; a later turn's new system prompt comes before its
prompt; a turn with skills is refused; the turn bound ends a turn; a step's logs are clipped; a rollout whose first
prompt can't be written is abandoned and frees its slot; a rollout the cookbook cuts is scored as it is cut, freeing its
slot for the rest of its group; the dataset builder's renderer, the model's default unless given; a bundle's splits as
prepared for a trainer to play; the tasks a dataset plays; and its batches, each pass playing every task once."""

import asyncio
import json
import logging
from types import SimpleNamespace

import pytest

from agent_env.openenv.reward import _score_at
from agent_env.runner import store as run_store
from agent_env.task import EpisodeError, Task
from tst.unit.bundle._support import layout
from tst.unit.task.episode.run_test import ALICE, ITEMS, REPLIES, TURN, _spec
from tst.util.capabilities import TINKER, missing_capability_reason

tinker = pytest.importorskip("agent_env.training.tinker", reason=missing_capability_reason(TINKER),
                             exc_type=ImportError)
messages = pytest.importorskip("tinker_cookbook.messages", reason=missing_capability_reason(TINKER))
chat = pytest.importorskip("tml_renderers.chat", reason=missing_capability_reason(TINKER))

GROUP = "dock-run/train/step-0003"
QWEN3_TOOL_CALL = 151657, 151658
ADD_ANOTHER = {**TURN, "id": "again", "prompt_id": "again", "prompt": "Add another.", "depends_on": ["turn"]}


class _Renderer:
    """Stands in for a tml-renderers renderer: a conversation as a token per message, its end token 0."""

    def stop(self):
        return [0]

    def render_for_completion(self, conversation):
        return [chat.TokenSpan(chat.EncodedTextTokenSpan(list(range(1, len(conversation) + 1))))], None


class _UnwritableRenderer(_Renderer):
    """Stands in for a renderer that can't write the conversation, as one without tool calling can't declare tools."""

    def render_for_completion(self, conversation):
        raise NotImplementedError("this renderer does not support tool calling")


def _env(*steps, max_turns=8):
    return tinker.EpisodeEnv("dock", _spec(*steps), reward=_score_at("replies"), model_name="policy", sandbox=None,
                             max_turns=max_turns, tool_timeout=5, max_concurrent_episodes=4, run_group_id=GROUP)


def _call(name, **arguments):
    return messages.ToolCall(function=messages.ToolCall.FunctionBody(name=name, arguments=json.dumps(arguments)),
                             id=f"call-{name}")


@pytest.mark.asyncio
async def test_a_rollouts_calls_run_on_its_turn_and_its_reply_ends_it_with_the_tasks_reward_in_its_group(
        teardowns, tools):
    env = _env(ITEMS, ALICE, TURN, REPLIES)

    declared, system, user = await env.initial_observation()
    assert declared["role"] == "tool_declare"
    assert [tool["function"]["name"] for tool in json.loads(declared["content"])] == ["add_item"]
    assert (system, user) == ({"role": "system", "content": "You keep the items."},
                              {"role": "user", "content": "Add a crate."})
    called = await env.step({"role": "assistant", "content": "", "tool_calls": [_call("add_item", item="crate")]})
    assert not called.episode_done
    assert called.next_messages[-1] == {"role": "tool", "content": "add_item {'item': 'crate'}",
                                        "tool_call_id": "call-add_item", "name": "add_item"}
    ended = await env.step({"role": "assistant", "content": "Added a crate."})

    assert (ended.episode_done, ended.reward) == (True, 1.0)
    assert {key: ended.metrics[key] for key in ("score/replies", "messages", "tool_calls", "tool_errors")} == {
        "score/replies": 1.0, "messages": 2, "tool_calls": 1, "tool_errors": 0}
    run = run_store.get_run(f"episode-{ended.logs['episode']}")
    assert (run.status, run.overrides["metadata"]["run_group_id"]) == ("COMPLETED", GROUP)
    assert await env.score_cut() == (0.0, {"cut": 0.0})


@pytest.mark.asyncio
async def test_a_later_turns_new_system_prompt_comes_before_its_prompt_as_every_trainer_writes_it(teardowns, tools):
    env = _env(ITEMS, ALICE, TURN, {**ADD_ANOTHER, "system_prompt": "You count the items."}, REPLIES)
    await env.initial_observation()

    second = await env.step({"role": "assistant", "content": "Added a crate."})
    assert (second.episode_done, second.next_messages[-1]) == (
        False, {"role": "user", "content": "You count the items.\n\nAdd another."})
    ended = await env.step({"role": "assistant", "content": "Added another."})

    assert ended.episode_done


@pytest.mark.asyncio
async def test_a_turn_that_gives_the_agent_skills_is_refused_whichever_turn_it_is(teardowns, tools):
    env = _env(ITEMS, ALICE, TURN, REPLIES)
    await env.initial_observation()
    later = SimpleNamespace(step_id="again", skills=[SimpleNamespace(name="refunds")])

    with pytest.raises(EpisodeError, match=r"turn 'again' gives the agent skills \['refunds'\]"):
        await env._open(later)
    await env.close()


@pytest.mark.asyncio
async def test_a_turn_ends_at_the_bound_on_the_models_messages_with_no_reply(teardowns, tools):
    env = _env(ITEMS, ALICE, TURN, REPLIES, max_turns=1)
    await env.initial_observation()

    ended = await env.step({"role": "assistant", "content": "", "tool_calls": [_call("add_item", item="crate")]})

    assert (ended.episode_done, ended.reward, ended.metrics["tool_calls"]) == (True, 0.0, 1)


@pytest.mark.asyncio
async def test_a_steps_logs_clip_the_models_message_and_each_call(teardowns, tools, monkeypatch):
    monkeypatch.setattr(tinker.EpisodeEnv, "LOGGED_CHARS", 8)
    env = _env(ITEMS, ALICE, TURN, REPLIES)
    await env.initial_observation()

    called = await env.step({"role": "assistant", "content": "Adding a crate now.",
                             "tool_calls": [_call("add_item", item="crate")]})
    await env.close()

    assert called.logs["assistant"] == "Adding a… (11 more characters)"
    assert called.logs["tool_call_0"] == ('add_item({"item":… (9 more characters)) -> '
                                          'add_item… (18 more characters)')


@pytest.mark.asyncio
async def test_a_rollout_the_cookbook_cut_has_its_open_turn_ended_and_is_scored_once(teardowns, tools):
    env = _env(ITEMS, ALICE, TURN, REPLIES)
    await env.initial_observation()

    reward, metrics = await env.score_cut()

    assert (reward, metrics["score/replies"], metrics["cut"]) == (0.0, 0.0, 1.0)
    assert await env.score_cut() == (0.0, {"cut": 0.0})


def _group(group_size, max_concurrent_episodes, max_trajectory_tokens=None, renderer=None):
    settings = tinker._Settings(model_name="policy", renderer=renderer or _Renderer(), sandbox=None, max_turns=8,
                                tool_timeout=5, max_concurrent_episodes=max_concurrent_episodes,
                                max_trajectory_tokens=max_trajectory_tokens, failed_reward=-0.5, tag="dock")
    steps = tinker.TrainingSteps()
    return tinker.EpisodeGroupBuilder("dock", _spec(ITEMS, ALICE, TURN, REPLIES), _score_at("replies"), settings,
                                      group_size, tinker.RunGroup("dock-run", steps, steps.trained(3)))


@pytest.mark.asyncio
async def test_a_rollout_whose_first_prompt_cant_be_written_is_abandoned_and_frees_its_slot(teardowns, tools):
    [env] = await _group(group_size=1, max_concurrent_episodes=1, renderer=_UnwritableRenderer()).make_envs()

    with pytest.raises(NotImplementedError, match="does not support tool calling"):
        await env.initial_observation()

    assert not tinker._slots(1).locked()
    assert run_store.get_run(f"episode-{env.message_env._episode.id}").status == "CANCELED"


@pytest.mark.asyncio
async def test_rollouts_the_cookbook_cuts_free_their_slots_so_a_group_larger_than_the_slots_finishes(
        teardowns, tools):
    group = _group(group_size=3, max_concurrent_episodes=1)
    envs = await group.make_envs()

    async def cut_at_the_token_limit(env):
        await env.initial_observation()
        return await env.step([], extra={"stop_reason": "length"})

    try:
        # Each rollout holds the one slot until it is scored: unscored when cut, the next rollout would never start.
        cut = await asyncio.wait_for(asyncio.gather(*(cut_at_the_token_limit(env) for env in envs)), timeout=60)
    finally:
        await group.cleanup()

    assert [(step.episode_done, step.reward, step.metrics["cut"], step.metrics["score/replies"]) for step in cut] == [
        (True, -0.5, 1.0, 0.0)] * 3
    assert {run_store.get_run(f"episode-{env.message_env._episode.id}").status for env in envs} == {"COMPLETED"}


@pytest.mark.asyncio
async def test_a_rollout_whose_prompt_is_over_the_token_budget_is_scored_and_frees_its_slot(teardowns, tools):
    group = _group(group_size=2, max_concurrent_episodes=1, max_trajectory_tokens=1)
    envs = await group.make_envs()

    try:
        overflows = await asyncio.wait_for(asyncio.gather(*(env.initial_observation() for env in envs)), timeout=60)
    finally:
        await group.cleanup()

    assert [(type(o).__name__, o.reward, o.metrics["cut"]) for o in overflows] == [
        ("InitialObservationOverflow", -0.5, 1.0)] * 2


@pytest.mark.asyncio
async def test_on_qwen3s_renderer_the_tools_are_declared_and_a_sampled_call_is_parsed_run_and_answered(
        teardowns, tools):
    renderer = tinker.get_default_renderer("Qwen/Qwen3-8B")
    tokenizer, [end] = renderer.tokenizer, renderer.stop()
    opening, closing = QWEN3_TOOL_CALL
    call = [opening, *tokenizer.encode_ordinary('\n{"name": "add_item", "arguments": {"item": "crate"}}\n'), closing]
    group = _group(group_size=1, max_concurrent_episodes=1, renderer=renderer)
    [env] = await group.make_envs()
    try:
        observation, _ = await env.initial_observation()
        called = await env.step([*call, end])
        ended = await env.step([*tokenizer.encode_ordinary("Added a crate."), end])
    finally:
        await group.cleanup()

    prompt = tokenizer.decode(observation.to_ints())
    assert all(text in prompt for text in ('"name": "add_item"', "You keep the items.", "Add a crate."))
    answered = tokenizer.decode(called.next_observation.to_ints())
    assert "<tool_response>\nadd_item {'item': 'crate'}\n</tool_response>" in answered
    assert (called.episode_done, ended.episode_done, ended.reward, ended.metrics["tool_calls"]) == (False, True, 1.0, 1)


def test_the_dataset_builders_renderer_is_the_models_default_unless_its_given():
    builder = dict(bundle="dock", run_name="dock-run", model_name="Qwen/Qwen3-8B", group_size=2, groups_per_batch=1)
    given = tinker.get_default_renderer("Qwen/Qwen3-4B-Instruct-2507")

    assert tinker.AgentEnvDatasetBuilder(**builder).get_renderer().to_config() == (
        tinker.get_default_renderer("Qwen/Qwen3-8B").to_config())
    assert tinker.AgentEnvDatasetBuilder(**builder, renderer=given).get_renderer() is given


def test_a_split_is_an_evals_tasks_prepared_without_the_agent_the_trainer_plays(teardowns, tmp_path, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path))
    played = json.dumps([ITEMS, {**ALICE, "a2a_agent_id": "nobody", "env_ids": []}, TURN, REPLIES])
    root = layout(tmp_path / "dock", {"tasks/crate.json": played, "tasks/again.json": played,
                                      "evals/train.toml": 'tasks = ["crate"]\n'})

    splits = tinker._splits(root, ["all", "train"], None)

    assert {split: sorted(name for name, _ in tasks) for split, tasks in splits.items()} == {
        "all": ["again", "crate"], "train": ["crate"]}


ENV = {"id": "env", "type": "deploy_env", "env_id": "retail"}
AGENT = {"id": "agent", "type": "deploy_agent", "agent_name": "policy", "env_ids": ["retail"],
         "role": "agent@retail.example", "system_prompt": "You run the store."}
PLAY = {"id": "play", "type": "prompt_agent", "agent_name": "policy", "prompt_id": "play", "prompt": "Help."}
AGAIN = {**PLAY, "id": "again", "prompt_id": "again", "prompt": "Anything else?"}
REFUNDS = {"name": "refunds", "description": "How the store refunds.", "body": "Refund within 30 days."}
BOB = {"id": "bob", "type": "deploy_agent", "agent_name": "bob", "a2a_agent_id": "echo"}
ASK_BOB = {"id": "ask-bob", "type": "prompt_agent", "agent_name": "bob", "prompt": "Check."}


def _verifier(name):
    return {"id": name, "type": "env_outcome_verifier", "env_id": "retail", "file_artifact_id": "check",
            "verifier_id": name}


def _task(id, *steps):
    return id, Task.from_dict({"id": id, "version": 1, "steps": [dict(step) for step in steps]})


def test_tasks_that_cant_run_as_an_episode_are_left_out_and_the_rest_rewarded(caplog):
    played = _task("played", ENV, AGENT, PLAY, _verifier("records"), _verifier("db_match"))
    new_instructions = _task("new-instructions", ENV, AGENT, PLAY, {**AGAIN, "system_prompt": "You audit the store."},
                             _verifier("records"))
    two_agents = _task("two-agents", ENV, AGENT, PLAY, BOB, ASK_BOB, _verifier("records"))
    skilled = _task("skilled", ENV, AGENT, PLAY, {"id": "learn", "type": "add_skills", "agent_name": "policy",
                                                  "skills": [REFUNDS]}, AGAIN, _verifier("records"))
    skilled_at_deploy = _task("skilled-at-deploy", ENV, {**AGENT, "skills": [REFUNDS]}, PLAY, _verifier("records"))
    with caplog.at_level(logging.WARNING):
        kept = tinker.playable([played, new_instructions, two_agents, skilled, skilled_at_deploy], "records", None)
    assert [(name, spec.trainer_agents) for name, spec, _ in kept] == [("played", ("policy",)),
                                                                       ("new-instructions", ("policy",))]
    assert kept[0][2]({"records": 0.25, "db_match": 0.0}) == 0.25
    assert "two-agents" in caplog.text
    assert "'skilled' gives the agent it plays skills (['learn'])" in caplog.text
    assert "'skilled-at-deploy' gives the agent it plays skills (['agent'])" in caplog.text


@pytest.mark.parametrize(("tasks", "reward", "refusal"), [
    ([_task("unscored", ENV, AGENT, PLAY)], None, "records no score"),
    ([_task("two", ENV, AGENT, PLAY, _verifier("records"), _verifier("db_match"))], None, "name its headline"),
    ([_task("two-agents", ENV, AGENT, PLAY, BOB, ASK_BOB, _verifier("records"))], "records", "no task can be played"),
])
def test_a_dataset_whose_tasks_make_no_reward_or_no_episode_is_refused(tasks, reward, refusal):
    with pytest.raises(ValueError, match=refusal):
        tinker.playable(tasks, reward, None)


def test_each_pass_plays_every_task_once_its_last_batch_the_tasks_left_over():
    tasks = tinker.playable([_task(f"task-{n}", ENV, AGENT, PLAY, _verifier("records")) for n in range(10)],
                            "records", None)
    settings = tinker._Settings(model_name="policy", renderer=_Renderer(), sandbox=None, max_turns=8,
                                tool_timeout=5, max_concurrent_episodes=4, max_trajectory_tokens=None,
                                failed_reward=0.0, tag="dock")
    dataset = tinker.EpisodeDataset(tasks, settings, group_size=2, groups_per_batch=3, epochs=2, seed=0, shuffle=True,
                                    run_name="dock-run", steps=tinker.TrainingSteps(), trains=True)

    batches = [[group.name for group in dataset.get_batch(index)] for index in range(len(dataset))]

    assert [len(batch) for batch in batches] == [3, 3, 3, 1] * 2
    for one_pass in (batches[:4], batches[4:]):
        assert sorted(name for batch in one_pass for name in batch) == sorted(name for name, _, _ in tasks)
