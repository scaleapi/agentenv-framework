"""include_prior_prompts: an agent judge of one prompt in a run of several (a longitudinal task's events, one agent in
one A2A context) is also given the trajectories of the earlier prompts that agent answered, staged as files beside its
own, so it can tell a fact the agent learned at an earlier prompt from one it invented. A later prompt's, another
agent's and another context's are left out."""

from __future__ import annotations

import pytest

from agent_env.task_step.context import DeployedAgent, PromptResponse, TaskStepContext
from agent_env.providers.sandbox_providers import sandbox_provider
from agent_env.task_step.task_steps.verifiers.judge_utils.atif_turns import AtifDocuments, TurnSource
from agent_env.task_step.task_steps.verifiers.judge_utils.trajectory_filter import TrajectoryFilter
from agent_env.task_step.task_steps.verifiers.rubrics_verifier import RubricsVerifierTaskStep, prior_prompt_responses
from tst.unit.task_step.verifiers import test_judge_inputs as J
from tst.unit.task_step.verifiers import test_rubrics_verifier_golden as G
from tst.util import atif_runs

pytestmark = pytest.mark.usefixtures("local_stores")

PRIOR = RubricsVerifierTaskStep.PRIOR_TRAJECTORIES_DIR


def _response(prompt_id: str, *, agent: str = "doctor", context_id: str | None = "doctor-longitudinal",
              text: str = J.TURNS[0], stored: bool = True) -> PromptResponse:
    url = J._stored(f"prior-{prompt_id}-{agent}.json", text) if stored else None
    return PromptResponse(prompt_id=prompt_id, response=f"{prompt_id} done.", prompt_text=f"Point {prompt_id}.",
                          agent_name=agent, a2a_context_id=context_id, agent_trajectory_object_url=url,
                          target_agent_per_turn_trajectory_object_urls=[url] if stored else None)


def _run() -> TaskStepContext:
    """event-1 and event-2 by the doctor, a pharmacist's prompt between them, a doctor prompt in another context, and
    event-3 after the graded one (event-2 is renamed p1, the prompt the golden step grades)."""
    return TaskStepContext(instance_id="inst-1", prompt_responses=[
        _response("event-1"),
        _response("pharmacy", agent="pharmacist", context_id="rx"),
        _response("other-context", context_id="elsewhere"),
        _response("no-trajectory", stored=False),
        _response("p1", text=J.TURNS[1]),
        _response("event-3"),
    ])


def test_only_the_same_agent_s_earlier_prompts_with_a_trajectory_are_prior():
    context = _run()
    graded = context.prompt_responses[4]

    assert [pr.prompt_id for pr in prior_prompt_responses(context, graded)] == ["event-1"]


def test_a_prompt_without_a_context_id_matches_on_the_agent_alone():
    context = _run()
    for response in context.prompt_responses:
        response.a2a_context_id = None

    assert [pr.prompt_id for pr in prior_prompt_responses(context, context.prompt_responses[4])] == [
        "event-1", "other-context"]


def test_the_graded_prompt_is_found_by_its_id_in_a_copy_of_the_run():
    context = _run()
    copy = TaskStepContext.from_dict(context.to_dict())

    assert [pr.prompt_id for pr in prior_prompt_responses(copy, context.prompt_responses[4])] == ["event-1"]


async def _judged(monkeypatch, run, step_kw=None, overrides=None) -> J._Judge:
    """An agent judge grading the run's prompt p1 with include_prior_prompts: what it was given."""
    judge = J._Judge()

    class Provider:
        async def get_sandbox(self, sandbox_id):
            return judge

    monkeypatch.setattr(sandbox_provider, "get_agent_sandbox_provider", lambda: Provider())
    step = G._step(use_agent_judge=True, use_trajectory=True, agent_name="judge", include_prior_prompts=True,
                   **(step_kw or {}))
    step._invoke_judge_a2a = judge.agent

    async def configured(**kwargs):
        return None

    step._configure_judge_a2a = configured
    context = run()
    if overrides:
        context.metadata["user_overrides"] = overrides
    context.deployed_agents.append(DeployedAgent(agent_name="judge", api_url="http://judge.test",
                                                 a2a_url="http://judge.test", sandbox_id="sb-judge"))
    await step.execute(context)
    return judge


@pytest.mark.parametrize("filter_kw", [{}, {"trajectory_filter": TrajectoryFilter()}])
@pytest.mark.asyncio
async def test_an_agent_judge_is_given_the_earlier_prompts_trajectories_and_told_what_they_are_for(
        monkeypatch, filter_kw):
    judge = await _judged(monkeypatch, _run, filter_kw)

    prior_files = sorted(path for path in judge.files if path.startswith(PRIOR + "/"))
    assert [path.rsplit("/", 2)[1:] for path in prior_files] == [
        ["01_event-1", RubricsVerifierTaskStep.PRIOR_PROMPT_MESSAGES_FILE], ["01_event-1", "turn_01.json"]]
    assert "Point event-1." in judge.files[prior_files[0]]["text"]
    assert RubricsVerifierTaskStep.TRAJECTORY_CONTAINER_PATH in judge.files  # this prompt's own, as before
    prompt = judge.calls[0]["prompt"]
    folder = prior_files[1].rsplit("/", 1)[0]
    assert "## Earlier prompts in this run" in prompt and f"`{folder}/`: prompt `event-1`" in prompt
    assert "Grade only the work of the prompt above" in prompt


def _atif_response(prompt_id: str, url: str, task_id: str, through: int) -> PromptResponse:
    return PromptResponse(prompt_id=prompt_id, response="Done.", prompt_text=f"Point {prompt_id}.", agent_name="doctor",
                          a2a_context_id="doctor-longitudinal", agent_trajectory_object_url=url,
                          target_agent_per_turn_trajectory_object_urls=[url],
                          target_agent_per_turn_trajectories=[atif_runs.record(url, task_id, through)])


@pytest.mark.asyncio
async def test_an_earlier_atif_prompt_is_its_own_task_cut_from_the_shared_document_not_the_later_ones(monkeypatch):
    """The conversation's turns share one document that later prompts go on writing: the earlier prompt's file is its
    own task's view, without the graded prompt's (or any later) steps."""
    url = atif_runs.stored("two_turns")
    through = atif_runs.through_steps("two_turns")

    def run() -> TaskStepContext:
        return TaskStepContext(instance_id="inst-1", prompt_responses=[
            _atif_response("event-1", url, "task-91c2", through["task-91c2"]),
            _atif_response("p1", url, "task-91c3", through["task-91c3"])])

    judge = await _judged(monkeypatch, run)

    [staged] = [path for path in judge.files if path.startswith(PRIOR + "/") and path.endswith(".json")]
    own = AtifDocuments().text(TurnSource(url, "task-91c2", through["task-91c2"]))
    whole = AtifDocuments().text(TurnSource(url, "task-91c3", through["task-91c3"]))
    assert judge.files[staged]["text"] == own and own != whole


@pytest.mark.asyncio
async def test_an_earlier_atif_prompt_compacted_by_the_default_filter_keeps_what_it_was_sent(monkeypatch):
    """The DEFAULT compaction of an atif/1 turn drops its user messages: the folder keeps them in a file of their own."""
    url = atif_runs.stored("two_turns")
    through = atif_runs.through_steps("two_turns")

    def run() -> TaskStepContext:
        earlier = _atif_response("event-1", url, "task-91c2", through["task-91c2"])
        earlier.prompt_text = "Point 1: the ECG was read today: NSR 72, no peaked T waves."
        return TaskStepContext(instance_id="inst-1", prompt_responses=[
            earlier, _atif_response("p1", url, "task-91c3", through["task-91c3"])])

    judge = await _judged(monkeypatch, run, {"trajectory_filter": TrajectoryFilter()})

    [turn] = [path for path in judge.files if path.startswith(PRIOR + "/") and path.endswith("/turn_01.json")]
    sent = turn.rsplit("/", 1)[0] + "/" + RubricsVerifierTaskStep.PRIOR_PROMPT_MESSAGES_FILE
    assert "NSR 72, no peaked T waves" in judge.files[sent]["text"]
    assert "NSR 72" not in judge.files[turn]["text"]  # the compacted turn keeps the agent's steps, not what it was sent
    assert RubricsVerifierTaskStep.PRIOR_PROMPT_MESSAGES_FILE in judge.calls[0]["prompt"]


@pytest.mark.asyncio
async def test_an_earlier_atif_prompt_s_media_are_staged_beside_it_and_the_judge_told_where_they_resolve(monkeypatch):
    url = atif_runs.stored("computer_use")
    through = atif_runs.through_steps("computer_use")

    def run() -> TaskStepContext:
        return TaskStepContext(instance_id="inst-1", prompt_responses=[
            _atif_response("event-1", url, "task-c1", through["task-c1"]),
            _response("p1", text=J.TURNS[1])])

    judge = await _judged(monkeypatch, run)

    folder = next(path for path in judge.files if path.startswith(PRIOR + "/")).rsplit("/", 1)[0]
    assert [path for path in judge.files if path.startswith(f"{folder}/media/")]
    assert "Media paths in its files (media/<sha256>.<ext>) are relative to this folder." in judge.calls[0]["prompt"]


@pytest.mark.asyncio
async def test_a_run_that_turns_the_agent_judge_off_is_refused_rather_than_judged_without_the_earlier_prompts(
        monkeypatch):
    with pytest.raises(RuntimeError, match="include_prior_prompts .* user_overrides set use_agent_judge=False"):
        await _judged(monkeypatch, _run, overrides={"use_agent_judge": False})


@pytest.mark.asyncio
async def test_without_the_option_nothing_earlier_is_staged(monkeypatch):
    given = await J._agent_judged(monkeypatch, {"use_trajectory": True}, _run)(lambda context: context)

    assert not [path for path in given["files"] if path.startswith(PRIOR)]
    assert "Earlier prompts in this run" not in given["calls"][0]["prompt"]


def test_the_option_round_trips_and_is_left_out_unset():
    assert "include_prior_prompts" not in G._step(use_agent_judge=True, use_trajectory=True).to_dict()
    restored = RubricsVerifierTaskStep.from_dict(
        G._step(use_agent_judge=True, use_trajectory=True, include_prior_prompts=True).to_dict())
    assert restored.include_prior_prompts is True


@pytest.mark.parametrize("kw", [{"use_agent_judge": False, "use_trajectory": True},
                                {"use_agent_judge": True, "use_trajectory": False}])
def test_the_option_needs_an_agent_judge_reading_the_trajectory(kw):
    with pytest.raises(ValueError, match="include_prior_prompts .* needs use_agent_judge=True and use_trajectory=True"):
        G._step(include_prior_prompts=True, **kw)


def test_the_option_is_a_boolean():
    with pytest.raises(ValueError, match="include_prior_prompts must be true or false"):
        G._step(use_agent_judge=True, use_trajectory=True, include_prior_prompts="yes")
