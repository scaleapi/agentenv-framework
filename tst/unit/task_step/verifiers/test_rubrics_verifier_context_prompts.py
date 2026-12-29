"""context_prompt_ids: an agent judge of one prompt in a run of several (a longitudinal task's events) is also given the
trajectories of the earlier prompts the step lists, any agent's, staged as files beside its own in the order listed, so
it can tell a fact the agent learned at an earlier prompt from one it invented. A listed id that is missing, ran at or
after the graded prompt, or stored no trajectory fails the step by name; none is skipped."""

from __future__ import annotations

import re

import pytest

from agent_env.task_step.context import DeployedAgent, PromptResponse, TaskStepContext
from agent_env.providers.sandbox_providers import sandbox_provider
from agent_env.task_step.task_steps.verifiers.judge_utils.atif_turns import AtifDocuments, TurnSource
from agent_env.task_step.task_steps.verifiers.judge_utils.trajectory_filter import TrajectoryFilter
from agent_env.task_step.task_steps.verifiers.rubrics_verifier import RubricsVerifierTaskStep, context_prompt_responses
from tst.unit.task_step.verifiers import test_judge_inputs as J
from tst.unit.task_step.verifiers import test_rubrics_verifier_golden as G
from tst.util import atif_runs

pytestmark = pytest.mark.usefixtures("local_stores")

PRIOR = RubricsVerifierTaskStep.CONTEXT_PROMPTS_DIR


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


def _ids(responses: list[PromptResponse]) -> list[str]:
    return [pr.prompt_id for pr in responses]


def test_the_listed_prompts_are_given_in_the_order_listed_whichever_agent_answered_them():
    context = _run()
    graded = context.prompt_responses[4]

    assert _ids(context_prompt_responses(context, graded, ["pharmacy", "event-1", "other-context"])) == [
        "pharmacy", "event-1", "other-context"]


def test_the_graded_prompt_is_found_by_its_id_in_a_copy_of_the_run():
    context = _run()
    copy = TaskStepContext.from_dict(context.to_dict())

    assert _ids(context_prompt_responses(copy, context.prompt_responses[4], ["event-1"])) == ["event-1"]


@pytest.mark.parametrize("ids,named", [
    (["event-1", "nowhere"], "not in this run: ['nowhere']"),
    (["event-3"], "not run before 'p1': ['event-3']"),
    (["no-trajectory"], "stored no trajectory: ['no-trajectory']"),
])
def test_a_listed_prompt_that_is_missing_later_or_without_a_trajectory_is_named_never_skipped(ids, named):
    context = _run()

    with pytest.raises(RuntimeError, match=re.escape(named)):
        context_prompt_responses(context, context.prompt_responses[4], ids)


async def _judged(monkeypatch, run, step_kw=None, overrides=None) -> J._Judge:
    """An agent judge grading the run's prompt p1 with context_prompt_ids (["event-1"] unless ``step_kw`` names
    others): what it was given."""
    judge = J._Judge()

    class Provider:
        async def get_sandbox(self, sandbox_id):
            return judge

    monkeypatch.setattr(sandbox_provider, "get_agent_sandbox_provider", lambda: Provider())
    step = G._step(**{"use_agent_judge": True, "use_trajectory": True, "agent_name": "judge",
                      "context_prompt_ids": ["event-1"], **(step_kw or {})})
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
        ["01_event-1", RubricsVerifierTaskStep.CONTEXT_PROMPT_MESSAGES_FILE], ["01_event-1", "turn_01.json"]]
    assert "Point event-1." in judge.files[prior_files[0]]["text"]
    assert RubricsVerifierTaskStep.TRAJECTORY_CONTAINER_PATH in judge.files  # this prompt's own, as before
    prompt = judge.calls[0]["prompt"]
    folder = prior_files[1].rsplit("/", 1)[0]
    assert "## Context prompts" in prompt and f"`{folder}/`: prompt `event-1`" in prompt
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
    sent = turn.rsplit("/", 1)[0] + "/" + RubricsVerifierTaskStep.CONTEXT_PROMPT_MESSAGES_FILE
    assert "NSR 72, no peaked T waves" in judge.files[sent]["text"]
    assert "NSR 72" not in judge.files[turn]["text"]  # the compacted turn keeps the agent's steps, not what it was sent
    assert RubricsVerifierTaskStep.CONTEXT_PROMPT_MESSAGES_FILE in judge.calls[0]["prompt"]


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
    with pytest.raises(RuntimeError, match="context_prompt_ids .* user_overrides set use_agent_judge=False"):
        await _judged(monkeypatch, _run, overrides={"use_agent_judge": False})


@pytest.mark.asyncio
async def test_each_listed_prompt_gets_a_folder_in_the_order_listed(monkeypatch):
    judge = await _judged(monkeypatch, _run, {"context_prompt_ids": ["pharmacy", "event-1"]})

    folders = sorted({path[len(PRIOR) + 1:].split("/")[1] for path in judge.files if path.startswith(PRIOR + "/")})
    assert folders == ["01_pharmacy", "02_event-1"]
    prompt = judge.calls[0]["prompt"]
    assert prompt.index("prompt `pharmacy`") < prompt.index("prompt `event-1`")


@pytest.mark.asyncio
async def test_a_listed_prompt_the_run_lacks_fails_the_step_by_name(monkeypatch):
    with pytest.raises(RuntimeError, match=re.escape("Verifier 'vid': context_prompt_ids can't be staged for the "
                                                     "judge, not run before 'p1': ['event-3']")):
        await _judged(monkeypatch, _run, {"context_prompt_ids": ["event-1", "event-3"]})


@pytest.mark.asyncio
async def test_without_the_option_nothing_earlier_is_staged(monkeypatch):
    given = await J._agent_judged(monkeypatch, {"use_trajectory": True}, _run)(lambda context: context)

    assert not [path for path in given["files"] if path.startswith(PRIOR)]
    assert "## Context prompts" not in given["calls"][0]["prompt"]


def test_the_list_round_trips_and_is_left_out_unset():
    assert "context_prompt_ids" not in G._step(use_agent_judge=True, use_trajectory=True).to_dict()
    restored = RubricsVerifierTaskStep.from_dict(
        G._step(use_agent_judge=True, use_trajectory=True, context_prompt_ids=["event-1", "event-2"]).to_dict())
    assert restored.context_prompt_ids == ["event-1", "event-2"]


@pytest.mark.parametrize("kw", [{"use_agent_judge": False, "use_trajectory": True},
                                {"use_agent_judge": True, "use_trajectory": False}])
def test_the_list_needs_an_agent_judge_reading_the_trajectory(kw):
    with pytest.raises(ValueError, match="context_prompt_ids .* needs use_agent_judge=True and use_trajectory=True"):
        G._step(context_prompt_ids=["event-1"], **kw)


@pytest.mark.parametrize("value,message", [
    ("event-1", "must be a non-empty list of non-empty prompt ids"),
    ([], "must be a non-empty list of non-empty prompt ids"),
    (["event-1", ""], "must be a non-empty list of non-empty prompt ids"),
    (["event-1", 2], "must be a non-empty list of non-empty prompt ids"),
    (["event-1", "event-1"], "lists ['event-1'] more than once"),
    (["event-1", "p1"], "lists the graded prompt 'p1'"),
])
def test_a_malformed_list_is_refused(value, message):
    with pytest.raises(ValueError, match=re.escape(message)):
        G._step(use_agent_judge=True, use_trajectory=True, context_prompt_ids=value)
