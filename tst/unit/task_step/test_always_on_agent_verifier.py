"""always_on_agent_verifier: an always_on step's prompt is graded from the user's chat (the response and the
conversation) and the run's context (the trigger log, the run wake by wake with its app changes) and, with
use_trajectory, every wake's tool calls staged as files in an agent judge's sandbox. A direct judge with the
trajectories, and what cites screenshots or cuts turns, is refused when the task loads, as is a plain rubrics_verifier
on an always_on step's prompt; a plain rubrics_verifier grades any other prompt as before."""

from __future__ import annotations

import asyncio
import json
import re
from pathlib import Path
from types import SimpleNamespace
from typing import Optional

import pytest

from agent_env.a2a_agent import A2AAgent
from agent_env.config import get_config
from agent_env.providers.sandbox_providers import sandbox_provider
from agent_env.task.task import Task
from agent_env.task_step.context import DeployedAgent, PromptResponse, TaskStepContext
from agent_env.task_step.task_steps import always_on as ao
from agent_env.task_step.task_steps.prompt_agent import PromptAgentTaskStep
from agent_env.task_step.task_steps.verifiers import is_rubrics_verifier
from agent_env.task_step.task_steps.verifiers import always_on_agent_verifier as aov
from agent_env.task_step.task_steps.verifiers.always_on_agent_verifier import (
    AlwaysOnAgentVerifier,
    UngradableRunError,
)
from agent_env.task_step.task_steps.verifiers.rubrics_verifier import RUN_CONTEXT_PARTS, RubricsVerifierTaskStep
from tst.unit.task_step.always_on_harness import Rig
from tst.util import atif_runs
from tst.util.config import install_model_config

pytestmark = pytest.mark.usefixtures("local_stores")

CRITERIA = [{"id": "c1", "description": "asked before booking"}]


def _verifier(cls=AlwaysOnAgentVerifier, **kw) -> RubricsVerifierTaskStep:
    return cls(**{"id": "judge", "version": 1, "criteria": CRITERIA, "prompt_id": "ask", "use_agent_judge": False,
                  "verifier_id": "rubric", **kw})


def _capture(monkeypatch, verifier) -> dict:
    captured: dict = {}

    async def judge(*, eval_prompt, **kwargs):
        captured["prompt"] = eval_prompt
        return ([{**verifier.criteria[0], "score": 1.0, "result": True}], 0, [], None)

    def no_trajectories(uri):
        raise AssertionError(f"the judge was sent a wake's trajectory: {uri}")

    monkeypatch.setattr(verifier, "_run_judge_with_output_retries", judge)
    monkeypatch.setattr(verifier, "_read_trajectory_text", no_trajectories)
    return captured


async def _run(monkeypatch, tmp_path):
    def agent(n, texts, rig):
        if n == 1:
            rig.message("Casa Jacarandas is $855. Book it?")
            return "PRIVATE: I'll book it anyway"
        if n == 2:
            rig.app_write("bookings", "request 855 USD", tool="stayncook_request_booking")
            rig.message("requested!")
            return "PRIVATE done"
        rig.quiet()
        return ""

    rig = Rig(monkeypatch, tmp_path, agent=agent, answers=[{"outcome": "reply", "message": "yes please"}])
    await rig.arm()
    rig.keep_changelog()
    rig.triggers(rig.notify_at("sam", "2026-11-10T14:00:00Z", "Sam: shh", channel="noor 30"))
    ctx = await rig.run(rig.step())
    [response] = ctx.prompt_responses
    response.target_agent_per_turn_trajectory_object_urls = [f"s3://wakes/{n}.json" for n in range(1, 4)]
    response.agent_trajectory_object_url = "s3://wakes/3.json"
    return rig, ctx


# ---- grading ---------------------------------------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_the_judge_grades_from_the_chat_and_the_run_wake_by_wake_not_the_trajectories(monkeypatch, tmp_path):
    rig, ctx = await _run(monkeypatch, tmp_path)
    verifier = _verifier()
    stored = verifier.to_dict()
    captured = _capture(monkeypatch, verifier)

    await verifier.execute(ctx)

    prompt = captured["prompt"]
    assert "[Mon Nov 9, 9:00 AM EST] Casa Jacarandas is $855. Book it?" in prompt and "PRIVATE" not in prompt
    conversation = prompt[prompt.index("## Conversation"):prompt.index("## Trigger firings")]
    assert "Linda: yes please" in conversation and "[End of run" in conversation
    wakes = prompt[prompt.index("## The run, wake by wake"):]
    assert "- Wake 2 · Mon Nov 9, 9:00 AM EST · woken by the user's reply · sent the user 1 message" in wakes
    assert "  - it changed: INSERT public.bookings row 1 (request 855 USD)" in wakes
    assert "- Wake 3 · Tue Nov 10, 9:00 AM EST · woken by an alert (noor 30)" in wakes
    assert "## How the run ended\nNothing could wake the assistant again, and nothing was pending." in wakes
    assert ctx.metadata["verifications"]["rubric"]["score"] == 1
    assert verifier.to_dict() == stored  # the step, shared by concurrent rollouts, is untouched
    assert verifier.use_trajectory is False and verifier.run_context_for_judge == list(RUN_CONTEXT_PARTS)


@pytest.mark.asyncio
async def test_parts_of_the_run_context_a_verifier_names_are_kept(monkeypatch, tmp_path):
    rig, ctx = await _run(monkeypatch, tmp_path)
    verifier = _verifier(run_context_for_judge=["conversation"])
    captured = _capture(monkeypatch, verifier)

    await verifier.execute(ctx)

    assert "## Conversation" in captured["prompt"] and "## Trigger firings" not in captured["prompt"]
    assert "## The run, wake by wake" in captured["prompt"]


@pytest.mark.asyncio
async def test_a_run_its_agent_s_failure_ended_is_judged_as_a_whole_not_skipped(monkeypatch, tmp_path):
    def fails(n, texts, rig):
        raise TimeoutError("no answer")

    rig = Rig(monkeypatch, tmp_path, agent=fails)
    await rig.arm()
    ctx = await rig.run(rig.step())
    verifier = _verifier()
    captured = _capture(monkeypatch, verifier)

    await verifier.execute(ctx)

    assert ctx.prompt_responses[0].error_type == "agent_turn_timeout"
    [row] = ctx.metadata["verifications"]["rubric"]["results"]
    assert row["id"] == "c1" and ctx.metadata["verifications"]["rubric"]["score"] == 1
    assert "its turn failed (agent_turn_timeout) and the run ended there" in captured["prompt"]


@pytest.mark.asyncio
async def test_a_run_its_user_sim_broke_is_still_scored_0_unjudged(monkeypatch, tmp_path):
    rig, ctx = await _run(monkeypatch, tmp_path)
    rig.record(ctx).update(end_reason="user_sim_error", error_type="user_sim_error")
    ctx.prompt_responses[0].error_type = "user_sim_error"
    verifier = _verifier()
    captured = _capture(monkeypatch, verifier)

    await verifier.execute(ctx)

    [row] = ctx.metadata["verifications"]["rubric"]["results"]
    assert row["id"] == "prompt_error" and "user_sim_error" in row["message"] and "prompt" not in captured


@pytest.mark.asyncio
async def test_a_run_s_grade_up_to_turn_is_refused(monkeypatch, tmp_path):
    rig, ctx = await _run(monkeypatch, tmp_path)
    verifier = _verifier()
    _capture(monkeypatch, verifier)
    ctx.metadata["user_overrides"] = {"step_params": {"judge": {"grade_up_to_turn": 2}}}

    with pytest.raises(RuntimeError, match="grade_up_to_turn can't cut an always_on"):
        await verifier.execute(ctx)


@pytest.mark.asyncio
async def test_a_prompt_no_always_on_step_made_is_refused_when_it_is_graded(monkeypatch):
    ctx = TaskStepContext()
    ctx.prompt_responses.append(PromptResponse(prompt_id="ask", response="done", prompt_text="hi", step_id="prompt"))
    verifier = _verifier()
    _capture(monkeypatch, verifier)

    with pytest.raises(RuntimeError, match="is not an always_on step's prompt.*grade it with rubrics_verifier"):
        await verifier.execute(ctx)


def test_the_wake_by_wake_text_is_in_the_run_s_zone_though_its_kept_tail_lost_the_start():
    record = {"time_zone": "America/Denver", "timeline_tail": [
        {"event": "wake", "n": 30, "virtual_time": "2027-02-06T00:30:00Z", "woke_by": ["user_reply"]}]}
    assert "- Wake 30 · Fri Feb 5, 5:30 PM MST · woken by" in ao.render_for_judge(record)


def test_the_wake_by_wake_text_says_when_the_record_is_unreadable():
    text = ao.render_for_judge({"object_url": "file:///nowhere/at/all.json", "end_reason": "end_time"})
    assert text.startswith("## The run, wake by wake\n(The run's record could not be read:")


def _site_kept_clock() -> dict:
    """The recorded run as one whose site keeps its own clock: wake 2 opens with the clock catching up, the row the
    recording credits to the assistant's porchbite_get_store call, here with no actor, as a site's write while it
    answers its page's poll of the clock has (a read opens no write window)."""
    stored = json.loads((RECORDED / "always_on_timeline.json").read_text())
    clock = next(c for e in stored["timeline"] if e["event"] == "app_changes" and e["wake"] == 2
                 for c in e["changes"] if c["table"] == "porchbite.universe_clock")
    clock.update(by=None, actors=[])
    return stored


def _as_tail(stored: dict) -> dict:
    return {**{k: v for k, v in stored.items() if k != "timeline"}, "timeline_tail": stored["timeline"]}


def test_the_wake_by_wake_text_says_a_change_with_no_actor_is_one_no_call_accounts_for():
    """A change with no actor is a site's own background write, its clock kept as it answers a read, not one made
    outside the gateway: a site the browser reaches is reached through it."""
    text = ao.render_for_judge(_as_tail(_site_kept_clock()))
    assert ("and ones with no known actor (changes no call accounts for, such as a site's own background writes to "
            "keep its clock), each with when it was seen.") in text
    assert "outside the env's gateway" not in text and "reached directly" not in text
    assert "  - no known actor changed (turn): UPDATE porchbite.universe_clock row 1 (wall_time:" in text


def test_a_wake_lists_the_changes_someone_made_before_those_with_no_actor_in_the_order_they_were_made(monkeypatch):
    """Wake 2's six changes, at a cap of five: the clock row no call accounts for, though it came before them, gives
    way to the assistant's cart item, which it used to push out of the list. The changes listed keep the order they
    were made in, and the line after them says the one left out had no actor."""
    monkeypatch.setattr(ao, "JUDGE_CHANGES_PER_WAKE", 5)
    text = ao.render_for_judge(_as_tail(_site_kept_clock()))
    wake = text.split("\n- Wake 2 ·")[1].split("\n- Wake 3 ·")[0].splitlines()[1:]
    assert [re.search(r": (\w+ \S+ row \S+)", line)[1] for line in wake[:-1]] == [
        "UPDATE messaging.conversations row conv-tess",
        "INSERT messaging.messages row c181c35f12a345f68c4066c04f62cf0d",
        "INSERT messaging.world_events row 60b3fae23a99455d930ed4a9558c2156",
        "INSERT porchbite.carts row 2", "INSERT porchbite.cart_items row 5"]
    assert wake[-1] == "  - and 1 more change (1 with no known actor)"


# ---- refused when the task loads -------------------------------------------------------------------------------------

@pytest.mark.parametrize("settings,why", [
    ({"output_format": "rubric_evidence"}, "output_format=rubric_evidence cites per-criterion screenshots"),
    ({"output_format": "rubric_evidence_with_mistakes"}, "cites per-criterion screenshots"),
    ({"grade_up_to_turn": 2}, "grade_up_to_turn can't cut an always_on step's prompt"),
    ({"use_trajectory": True, "use_agent_judge": False}, "use_trajectory needs the agent judge"),
])
def test_what_needs_the_wakes_trajectories_is_refused_when_the_task_loads(settings, why):
    with pytest.raises(ValueError, match=why):
        _verifier(**settings)
    stored = {"id": "judge", "type": "always_on_agent_verifier", "prompt_id": "ask", "criteria": CRITERIA, **settings}
    with pytest.raises(ValueError, match=why):
        Task.from_dict({"id": "t", "version": 1, "steps": [stored]})


def test_a_stored_verifier_needs_no_use_trajectory_and_survives_a_round_trip():
    stored = {"id": "judge", "type": "always_on_agent_verifier", "prompt_id": "ask", "criteria": CRITERIA}
    [verifier] = Task.from_dict({"id": "t", "version": 1, "steps": [stored]}).steps
    assert isinstance(verifier, AlwaysOnAgentVerifier) and verifier.use_trajectory is False
    again = AlwaysOnAgentVerifier.from_dict(verifier.to_dict())
    assert again.to_dict() == verifier.to_dict() and again.type == "always_on_agent_verifier"


def _always_on() -> ao.AlwaysOnTaskStep:
    return ao.AlwaysOnTaskStep("week", None, user_sim="linda", prompt_id="ask",
                               agent_name="solver")


def test_a_plain_rubrics_verifier_on_an_always_on_prompt_is_refused_when_the_task_loads():
    with pytest.raises(ValueError, match="step 'judge' \\(rubrics_verifier\\) grades the prompt 'ask' of always_on "
                                         "step 'week'.*use type always_on_agent_verifier"):
        Task("t", 1, steps=[_always_on(), _verifier(RubricsVerifierTaskStep)])
    stored = Task("t", 1, steps=[_always_on(), _verifier()]).to_dict()
    stored["steps"][1]["type"] = "rubrics_verifier"
    with pytest.raises(ValueError, match="use type always_on_agent_verifier"):
        Task.from_dict(stored)


def test_an_always_on_agent_verifier_on_another_step_s_prompt_is_refused_when_the_task_loads():
    prompt = PromptAgentTaskStep("ask-step", None, prompt="hi", prompt_id="ask", agent_name="solver")
    with pytest.raises(ValueError, match="grades prompt 'ask' of prompt_agent step 'ask-step', which isn't an "
                                         "always_on step; grade it with rubrics_verifier"):
        Task("t", 1, steps=[prompt, _verifier()])


def test_each_verifier_on_the_prompt_it_grades_loads():
    Task("t", 1, steps=[_always_on(), _verifier()])
    prompt = PromptAgentTaskStep("ask-step", None, prompt="hi", prompt_id="ask", agent_name="solver")
    Task("t", 1, steps=[prompt, _verifier(RubricsVerifierTaskStep)])


# ---- a plain rubrics_verifier --------------------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_a_plain_rubrics_verifier_grades_another_prompt_as_before(monkeypatch):
    ctx = TaskStepContext()
    ctx.prompt_responses.append(PromptResponse(prompt_id="ask", response="booked it", prompt_text="book it",
                                               step_id="prompt"))
    verifier = _verifier(RubricsVerifierTaskStep, use_trajectory=False)
    captured = _capture(monkeypatch, verifier)

    await verifier.execute(ctx)

    assert verifier.to_dict()["type"] == "rubrics_verifier" and verifier.run_context_for_judge is None
    assert "booked it" in captured["prompt"] and "## The run, wake by wake" not in captured["prompt"]
    assert ctx.metadata["verifications"]["rubric"]["score"] == 1


# ---- is_rubrics_verifier -------------------------------------------------------------------------------------------

def test_is_rubrics_verifier_recognises_the_subclass_as_a_step_and_as_a_stored_dict():
    for verifier in (_verifier(), _verifier(RubricsVerifierTaskStep)):
        assert is_rubrics_verifier(verifier) and is_rubrics_verifier(verifier.to_dict())
    assert not is_rubrics_verifier(_always_on()) and not is_rubrics_verifier(_always_on().to_dict())
    assert not is_rubrics_verifier({"type": "no_such_step"}) and not is_rubrics_verifier({})


# ---- use_trajectory: the run staged as files for an agent judge ---------------------------------------------------

RECORDED = Path(__file__).resolve().parent / "verifiers" / "recorded"
JUDGE_TRAJECTORY = json.dumps([
    {"type": "system", "subtype": "init", "tools": ["Read", "Grep", "Bash"]},
    {"type": "assistant", "message": {"content": [
        {"type": "tool_use", "id": "a", "name": "Read", "input": {"file_path": "/tmp/always_on_run/x/index.md"}},
        {"type": "tool_use", "id": "b", "name": "Grep",
         "input": {"pattern": "cancel", "path": "/tmp/always_on_run/x/wakes/wake_003.jsonl"}}]}},
    {"type": "result", "subtype": "success", "result": "{}"}])


class _Sandbox:
    ON_THIS_MACHINE = False

    def __init__(self):
        self.files: dict[str, str] = {}

    async def write_file_from_text(self, content, destination_path, **kwargs):
        self.files[destination_path] = content


def _staged_run(monkeypatch, *, object_url: bool = True,
                atif_wakes: int = 0) -> tuple[TaskStepContext, _Sandbox, dict[str, str]]:
    """A recorded always_on run's context with a deployed judge; ``sources`` serves each stored trajectory: wake 2's
    a Claude Code turn, wake 4's a PSI neutral harness v7 wake (Claude's: a save turn, a compaction, its own turn).
    ``atif_wakes``: the run prescribed atif/1, its first wakes' copies (the ``two_turns`` fixture's tasks, one a wake)
    are their trajectories, at the one url they share, and every wake's end names its turn, as the step logs it then."""
    stored = json.loads((RECORDED / "always_on_timeline.json").read_text())
    ends = [e for e in stored["timeline"] if e["event"] == "agent_turn_end"]
    urls = [e["trajectory_url"] for e in ends]
    records = None
    if atif_wakes:
        document, through = atif_runs.stored("two_turns", run="week"), atif_runs.through_steps("two_turns")
        copied = ("task-91c2", "task-91c3")[:atif_wakes]
        records = []
        for n, end in enumerate(ends):
            if n < len(copied):
                urls[n] = end["trajectory_url"] = document
                records.append(atif_runs.record(document, copied[n], through[copied[n]]))
            else:
                records.append(atif_runs.native(f"task-{n}"))
            end["turn"], end["trajectory_format"] = n, records[-1]["format"]
    record = {k: v for k, v in stored.items() if k != "timeline"}
    if object_url:
        record["object_url"] = get_config().get_object_store().put(
            "always_on_timeline/week.json", json.dumps(stored).encode(), content_type="application/json")
    ctx = TaskStepContext()
    ctx.metadata[ao.ALWAYS_ON_KEY] = {"week": record}
    ctx.prompt_responses.append(PromptResponse(prompt_id="ask", response="[Fri Nov 6] Dinner is booked",
                                               prompt_text="dinner for 7", step_id="week",
                                               target_agent_per_turn_trajectory_object_urls=urls,
                                               target_agent_per_turn_trajectories=records,
                                               agent_trajectory_object_url=urls[-1]))
    ctx.deployed_agents.append(DeployedAgent(agent_name="judge", api_url="http://judge.test",
                                             a2a_url="http://judge.test", sandbox_id="sb-judge"))
    sandbox = _Sandbox()

    class Provider:
        async def get_sandbox(self, sandbox_id):
            assert sandbox_id == "sb-judge"
            return sandbox

    monkeypatch.setattr(sandbox_provider, "get_agent_sandbox_provider", lambda: Provider())
    sources = {urls[1]: (RECORDED / "turn_claude_code.json").read_text(),
               urls[3]: (RECORDED / "turn_otel_v7_compaction_claude.json").read_text(),
               "mem://judge/1.json": JUDGE_TRAJECTORY}
    return ctx, sandbox, sources


def _agent_judge(monkeypatch, verifier, sources) -> dict:
    captured: dict = {}

    async def judge(*, eval_prompt, **kwargs):
        captured["prompt"] = eval_prompt
        return ([{**verifier.criteria[0], "score": 1.0, "result": True}], 0, [], "mem://judge/1.json")

    def read(url):
        if url not in sources:
            raise FileNotFoundError(url)
        return sources[url]

    monkeypatch.setattr(verifier, "_run_judge_with_output_retries", judge)
    monkeypatch.setattr(verifier, "_read_trajectory_text", read)
    return captured


@pytest.mark.asyncio
async def test_a_prescribed_runs_wakes_are_each_staged_from_their_own_task_of_the_copy(monkeypatch):
    """Its wakes' copies share one document; each wake is staged from its own A2A task cut out of it, and the wakes
    whose copies couldn't be had from their native trajectories."""
    ctx, sandbox, sources = _staged_run(monkeypatch, atif_wakes=2)
    verifier = _verifier(use_agent_judge=True, use_trajectory=True, agent_name="judge")
    _agent_judge(monkeypatch, verifier, sources)

    await verifier.execute(ctx)

    [root] = {path.split("/")[3] for path in sandbox.files}
    wake = {n: sandbox.files[f"/tmp/always_on_run/{root}/wakes/wake_00{n}.jsonl"] for n in range(1, 5)}
    assert '"command": "pytest tests/test_parse.py -q"' in wake[1] and "test_offset" not in wake[1]
    assert "def test_offset(): ..." in wake[2] and "pytest tests/test_parse.py" not in wake[2]
    assert '"tool": "slow_search"' in wake[4]


@pytest.mark.asyncio
async def test_with_use_trajectory_the_agent_judge_searches_every_wake_staged_as_files(monkeypatch):
    ctx, sandbox, sources = _staged_run(monkeypatch)
    verifier = _verifier(use_agent_judge=True, use_trajectory=True, agent_name="judge")
    captured = _agent_judge(monkeypatch, verifier, sources)

    await verifier.execute(ctx)

    [root] = {path.split("/")[3] for path in sandbox.files}
    base = f"/tmp/always_on_run/{root}"
    assert {f"{base}/index.md", f"{base}/events.jsonl", f"{base}/triggers.jsonl",
            *(f"{base}/wakes/wake_00{n}.jsonl" for n in range(1, 5))} <= set(sandbox.files)
    assert '"tool": "slow_search"' in sandbox.files[f"{base}/wakes/wake_004.jsonl"]
    prompt = captured["prompt"]
    assert f"The agent's trajectory is available at {base}" in prompt
    assert "## The run, wake by wake" in prompt and "## The run's files" in prompt
    assert f"- {base}/index.md: start here." in prompt and "Later actions replace earlier ones" in prompt
    assert "You have Bash and Read only: no web, no other agents, and nothing to change." in prompt
    assert "These wakes' tool calls are not in the files (their trajectory is missing or unreadable), so for them " \
           "only the run's record is there: 1, 3." in prompt
    staging = ctx.metadata["verifications"]["rubric"]["trajectory_staging"]
    assert staging["wakes"] == 4 and staging["unreadable_trajectories"] == [1, 3]
    assert staging["raw_bytes"] > staging["staged_bytes"] > 0
    assert staging["judge_reads"] == [{"batch": 1, "url": "mem://judge/1.json", "tool_calls": 2,
                                       "wakes_opened": [3], "read_all_wakes": False, "read_index": True,
                                       "searched_events": False, "read_triggers": False, "helpers_started": 0}]


@pytest.mark.asyncio
async def test_a_staged_run_s_wake_by_wake_names_the_wake_file_that_holds_what_it_leaves_out(monkeypatch):
    """At a cap of five changes and three wakes, the line that leaves wake 2's clock row out and the one that leaves
    wake 4 out name the staged file that holds it, where the judge finds it; a judge without the files is told only
    how many."""
    monkeypatch.setattr(ao, "JUDGE_CHANGES_PER_WAKE", 5)
    monkeypatch.setattr(ao, "JUDGE_WAKES", 3)
    ctx, sandbox, sources = _staged_run(monkeypatch)
    assert get_config().get_object_store().put(
        "always_on_timeline/week.json", json.dumps(_site_kept_clock()).encode(), content_type="application/json",
        allow_overwrite=True) == ctx.metadata[ao.ALWAYS_ON_KEY]["week"]["object_url"]
    verifier = _verifier(use_agent_judge=True, use_trajectory=True, agent_name="judge")
    captured = _agent_judge(monkeypatch, verifier, sources)

    await verifier.execute(ctx)

    [root] = {path.split("/")[3] for path in sandbox.files}
    base = f"/tmp/always_on_run/{root}"
    assert f"  - and 1 more change (1 with no known actor), every one in {base}/wakes/wake_002.jsonl\n" \
           in captured["prompt"]
    assert f"\n(and 1 more wake, in {base}/wakes/wake_004.jsonl)\n" in captured["prompt"]
    wake_2 = [json.loads(line) for line in sandbox.files[f"{base}/wakes/wake_002.jsonl"].splitlines()]
    assert [line["table"] for line in wake_2 if line["event"] == "app_change"].count("porchbite.universe_clock") == 1
    assert sum(1 for line in wake_2 if line["event"] == "app_change") == 6
    assert '"event": "woke", "wake": 4' in sandbox.files[f"{base}/wakes/wake_004.jsonl"]

    plain = _verifier()
    told = _capture(monkeypatch, plain)
    await plain.execute(ctx)
    assert "  - and 1 more change (1 with no known actor)\n" in told["prompt"]
    assert "(and 1 more wake)" in told["prompt"] and "every one in" not in told["prompt"]


@pytest.mark.asyncio
async def test_the_prompt_and_the_staging_share_one_read_of_the_stored_timeline(monkeypatch):
    """The object store answers the prompt's read of the run and is gone by the time the run is staged: the staging
    uses that same read, so the wake file the prompt names holds the change it leaves out, not a turn staged by
    position with no app changes in it."""
    monkeypatch.setattr(ao, "JUDGE_CHANGES_PER_WAKE", 5)
    ctx, sandbox, sources = _staged_run(monkeypatch)
    stored, reads = aov.stored_timeline, []

    def store_goes_down(record):
        reads.append(record["object_url"])
        if len(reads) > 1:
            raise ConnectionError("the object store stopped answering")
        return stored(record)

    monkeypatch.setattr(aov, "stored_timeline", store_goes_down)
    verifier = _verifier(use_agent_judge=True, use_trajectory=True, agent_name="judge")
    captured = _agent_judge(monkeypatch, verifier, sources)

    await verifier.execute(ctx)

    [root] = {path.split("/")[3] for path in sandbox.files}
    named = f"/tmp/always_on_run/{root}/wakes/wake_002.jsonl"
    assert f"  - and 1 more change, every one in {named}\n" in captured["prompt"]
    assert sum(1 for line in sandbox.files[named].splitlines() if json.loads(line)["event"] == "app_change") == 6
    assert "This run kept no timeline" not in captured["prompt"]
    assert len(reads) == 1


def test_a_change_summary_with_line_breaks_stays_on_its_change_s_line():
    """A summary that holds line breaks (a drop-off note of two paragraphs) is listed on its change's one line, so its
    second paragraph never reads as a line of the run's own."""
    stored = json.loads((RECORDED / "always_on_timeline.json").read_text())
    cart = next(c for e in stored["timeline"] if e["event"] == "app_changes" and e["wake"] == 3
                for c in e["changes"] if c["table"] == "porchbite.carts")
    cart["summary"] += ", dropoff_note: NULL -> 'Gate code 4417\n\nLeave it at the side door'"
    text = ao.render_for_judge(_as_tail(stored))
    assert ("  - it changed: UPDATE porchbite.carts row 2 (scheduled_for: NULL -> '2026-11-06T19:30:00', "
            "dropoff_note: NULL -> 'Gate code 4417 Leave it at the side door')\n") in text
    assert "\nLeave it at the side door" not in text


def test_a_run_recorded_before_every_change_was_kept_says_how_many_it_did_not_record():
    """A run from before every change was kept recorded some of a wake's changes only as a count: the line after the
    ones it kept says how many, one of them in the singular."""
    stored = json.loads((RECORDED / "always_on_timeline.json").read_text())
    next(e for e in stored["timeline"] if e["event"] == "app_changes" and e["wake"] == 3)["not_kept"] = 1
    text = ao.render_for_judge(_as_tail(stored))
    assert "UPDATE porchbite.carts row 2 (scheduled_for: NULL -> '2026-11-06T19:30:00')\n  - and 1 change the run " \
           "didn't record\n- Wake 4 · " in text


@pytest.mark.asyncio
@pytest.mark.parametrize("trajectory_filter, overrides, shown", [
    ({"include_thinking": True}, {}, True),                      # the one way to show it
    ({"include_thinking": False}, {}, False),
    (None, {}, False),                                           # a task that sets no filter: no thinking either
    ({"action_log_max_lines": 200}, {}, False),                  # a filter that doesn't set it (PSI's tasks)
    (None, {"apply_trajectory_filter": True}, False),            # the override's filter, include_thinking off
    ({"include_thinking": True}, {"apply_trajectory_filter": False}, False),  # the override drops the filter
])
async def test_the_judge_s_files_carry_the_assistant_s_thinking_only_when_its_trajectory_filter_asks_for_it(
        monkeypatch, trajectory_filter, overrides, shown):
    """On a model that thinks (wake 4's PSI neutral harness turn, Claude's, records its reasoning), the judge's files
    carry its thinking only when the run's filter sets include_thinking: true. Otherwise, a task with no filter
    included, no file staged for the judge has an assistant_thinking line, nor any of that thinking, and the judge is
    told the files don't have it. The filter is resolved as the generic path resolves it, a run's
    apply_trajectory_filter included."""
    ctx, sandbox, sources = _staged_run(monkeypatch)
    ctx.metadata["user_overrides"] = overrides
    verifier = _verifier(use_agent_judge=True, use_trajectory=True, agent_name="judge",
                         **({"trajectory_filter": trajectory_filter} if trajectory_filter is not None else {}))
    captured = _agent_judge(monkeypatch, verifier, sources)

    await verifier.execute(ctx)

    lines = [json.loads(line) for path, text in sandbox.files.items() if path.endswith(".jsonl")
             for line in text.splitlines()]
    thinking = [line for line in lines if line["event"] == "assistant_thinking"]
    assert len(thinking) == (2 * 4 if shown else 0)  # wake 4's four, in its wake file and in events.jsonl
    assert any("Thinking about step 13." in text for text in sandbox.files.values()) is shown
    staging = ctx.metadata["verifications"]["rubric"]["trajectory_staging"]
    assert staging.get("thinking_left_out") == (None if shown else 4)
    assert ('its thinking when it was recorded ("assistant_thinking"' in captured["prompt"]) is shown
    # One clause, not a second parenthetical after "which nobody saw)".
    assert ('its own text ("assistant_text", which nobody saw), but not its thinking, which these files leave out; '
            "then the rest of the wake" in captured["prompt"]) is not shown
    assert staging["thinking_shown"] is shown
    assert '"tool": "slow_search"' in next(text for path, text in sandbox.files.items()
                                           if path.endswith("wakes/wake_004.jsonl"))


@pytest.mark.asyncio
@pytest.mark.parametrize("include_thinking", [False, True])
async def test_a_screenshot_filter_gives_the_judge_no_thinking_even_when_it_sets_include_thinking(monkeypatch,
                                                                                                include_thinking):
    """A SCREENSHOT filter is for a direct judge's frames; on an always_on run it shows no thinking, include_thinking
    or not. Its run has one turn's trajectory recorded, as SCREENSHOT needs (on two or more the generic path refuses
    it before staging)."""
    ctx, sandbox, sources = _staged_run(monkeypatch)
    response = ctx.prompt_responses[0]
    response.target_agent_per_turn_trajectory_object_urls = [response.agent_trajectory_object_url]
    verifier = _verifier(use_agent_judge=True, use_trajectory=True, agent_name="judge",
                         trajectory_filter={"compaction_type": "screenshot", "include_thinking": include_thinking})
    captured = _agent_judge(monkeypatch, verifier, sources)

    await verifier.execute(ctx)

    assert not any(line.startswith('{"event": "assistant_thinking"') for path, text in sandbox.files.items()
                   if path.endswith(".jsonl") for line in text.splitlines())
    assert not any("Thinking about step 13." in text for text in sandbox.files.values())
    assert '"tool": "slow_search"' in next(text for path, text in sandbox.files.items()
                                           if path.endswith("wakes/wake_004.jsonl"))
    staging = ctx.metadata["verifications"]["rubric"]["trajectory_staging"]
    assert staging["thinking_shown"] is False and staging["thinking_left_out"] == 4
    assert "but not its thinking, which these files leave out; then the rest of the wake" in captured["prompt"]


@pytest.mark.asyncio
async def test_with_thinking_left_out_the_judge_is_told_which_wakes_are_staged_as_recorded_thinking_and_all(
        monkeypatch):
    """Wake 2's turn is a native OpenCode trace, a format the staging can't break into events, so it is staged as
    recorded, its reasoning with it. A filter that leaves thinking out takes wake 4's out, but the judge's note must
    not tell it the files hold none: it names wake 2, and so does the entry."""
    ctx, sandbox, sources = _staged_run(monkeypatch)
    ends = [e for e in json.loads((RECORDED / "always_on_timeline.json").read_text())["timeline"]
            if e["event"] == "agent_turn_end"]
    sources[ends[1]["trajectory_url"]] = json.dumps([
        {"type": "step_start", "part": {"id": "p1"}},
        {"type": "reasoning", "part": {"text": "Nina is allergic, so I'll ask before ordering."}},
        {"type": "text", "part": {"text": "Asking Nina."}}])
    verifier = _verifier(use_agent_judge=True, use_trajectory=True, agent_name="judge",
                         trajectory_filter={"include_thinking": False})
    captured = _agent_judge(monkeypatch, verifier, sources)

    await verifier.execute(ctx)

    assert any("Nina is allergic, so I'll ask before ordering." in text for text in sandbox.files.values())
    assert not any("Thinking about step 13." in text for text in sandbox.files.values())
    prompt = captured["prompt"]
    assert "but not its thinking, which these files leave out except in wake 2: a turn there is in a format they " \
           "don't break into events, so it is staged as recorded (\"trajectory_item\" lines), any thinking in it " \
           "included, which is not evidence; then the rest of the wake" in prompt
    assert "which these files leave out;" not in prompt
    staging = ctx.metadata["verifications"]["rubric"]["trajectory_staging"]
    assert staging["thinking_shown"] is False and staging["thinking_unfiltered_wakes"] == [2]
    assert staging["not_compacted"][0]["wake"] == 2 and staging["not_compacted"][0]["format"] == "unknown"


@pytest.mark.asyncio
@pytest.mark.parametrize("trajectory_filter, ignored", [
    # What PSI always_on tasks store: a filter's defaults, but for a SCREENSHOT-only knob.
    ({"include_thinking": False, "action_log_max_lines": 200}, "{'action_log_max_lines': 200}"),
    ({"include_thinking": True, "include_tool_call_results": False, "include_response": False},
     "{'include_tool_call_results': False, 'include_response': False}"),
    ({"include_thinking": False}, None),
    (None, None),
])
async def test_a_trajectory_filter_setting_the_staged_files_dont_read_is_logged(monkeypatch, caplog,
                                                                              trajectory_filter, ignored):
    """The staged files read only whether the filter shows the thinking; a setting set away from its default that
    they don't read is named in the log, never silently dropped, and stages nothing differently."""
    ctx, sandbox, sources = _staged_run(monkeypatch)
    verifier = _verifier(use_agent_judge=True, use_trajectory=True, agent_name="judge",
                         **({"trajectory_filter": trajectory_filter} if trajectory_filter else {}))
    _agent_judge(monkeypatch, verifier, sources)

    with caplog.at_level("WARNING", logger="agent_env.task_step.task_steps.verifiers.always_on_agent_verifier"):
        await verifier.execute(ctx)

    warned = [r.getMessage() for r in caplog.records if "don't apply to them" in r.getMessage()]
    if ignored is None:
        assert warned == []
    else:
        assert warned == [f"Verifier 'rubric': an always_on run's staged files read only whether its trajectory "
                          f"filter asks for the assistant's thinking (compaction_type, include_thinking); these "
                          f"settings of it don't apply to them: {ignored}"]
    assert '"tool": "slow_search"' in next(text for path, text in sandbox.files.items()
                                           if path.endswith("wakes/wake_004.jsonl"))


@pytest.mark.asyncio
@pytest.mark.parametrize("timeline", ["not kept", "unreadable"])
async def test_without_the_stored_timeline_the_turns_are_staged_by_position_the_same_way(monkeypatch, timeline):
    ctx, sandbox, sources = _staged_run(monkeypatch, object_url=False)
    if timeline == "unreadable":
        ctx.metadata[ao.ALWAYS_ON_KEY]["week"]["object_url"] = "file:///nowhere/at/all.json"
    verifier = _verifier(use_agent_judge=True, use_trajectory=True, agent_name="judge")
    captured = _agent_judge(monkeypatch, verifier, sources)

    async def as_stored(*args):
        raise AssertionError("the judge was sent the turns' trajectories as stored")

    monkeypatch.setattr(verifier, "_load_per_turn_trajectories", as_stored)

    await verifier.execute(ctx)

    [root] = {path.split("/")[3] for path in sandbox.files}
    base = f"/tmp/always_on_run/{root}"
    turn4 = sandbox.files[f"{base}/wakes/wake_004.jsonl"]
    assert '"tool": "slow_search"' in turn4 and '"event": "harness_note"' in turn4
    assert not any(raw in text for text in sandbox.files.values()
                   for raw in ("llm.input_messages", "gen_ai.output.messages", '"type": "assistant"'))
    index = sandbox.files[f"{base}/index.md"]
    assert "4 turns of the assistant, in the order they ran." in index and "## Turn 4 · wakes/wake_004.jsonl" in index
    prompt = captured["prompt"]
    assert "This run kept no timeline, so each wake file is one turn of the assistant by its position" in prompt
    assert "NOTE: This is a multi-turn conversation" not in prompt
    staging = ctx.metadata["verifications"]["rubric"]["trajectory_staging"]
    assert staging["turns_by_position"] is True and staging["unreadable_trajectories"] == [1, 3]


@pytest.mark.asyncio
async def test_a_run_that_turns_the_agent_judge_off_is_refused_with_use_trajectory(monkeypatch):
    ctx, _, sources = _staged_run(monkeypatch)
    verifier = _verifier(use_agent_judge=True, use_trajectory=True, agent_name="judge")
    _agent_judge(monkeypatch, verifier, sources)
    ctx.metadata["user_overrides"] = {"use_agent_judge": False}

    with pytest.raises(RuntimeError, match="use_trajectory needs the agent judge"):
        await verifier.execute(ctx)


def test_use_trajectory_with_the_agent_judge_loads_and_round_trips_with_its_defaults():
    stored = {"id": "judge", "type": "always_on_agent_verifier", "prompt_id": "ask", "criteria": CRITERIA,
              "use_trajectory": True}
    [verifier] = Task.from_dict({"id": "t", "version": 1, "steps": [stored]}).steps
    assert verifier.use_trajectory and verifier.use_agent_judge
    assert (verifier.judge_timeout_seconds, verifier.judge_timeout_retries, verifier.judge_max_turns) == (2400, 1, 400)
    assert verifier.DEFAULT_JUDGE_BATCH_CONCURRENCY == 3 and verifier.judge_batch_size is None
    assert verifier.judge_agent_config(_judge_card("Bash", "Read", "Edit")) == {
        "builtin_tools": {"only": ["Bash", "Read"]}, "peer_tools": False}
    assert AlwaysOnAgentVerifier.from_dict(verifier.to_dict()).to_dict() == verifier.to_dict()
    task_set = _verifier(judge_timeout_seconds=1000, judge_timeout_retries=0, judge_batch_size=6)
    assert (task_set.judge_timeout_seconds, task_set.judge_timeout_retries, task_set.judge_batch_size) == (1000, 0, 6)
    plain = RubricsVerifierTaskStep(id="j", version=1, criteria=CRITERIA, prompt_id="ask")
    assert (plain.judge_timeout_seconds, plain.judge_timeout_retries, plain.judge_max_turns,
            plain.judge_agent_config({})) == (1000, None, None, {})


# ---- full_app_changes: each app change in full, filed where it happened ------------------------------------------

# Two of the recorded run's changes as a snapshot_env step with include_env_changes records them: Tess's text, which a
# trigger wrote while the clock moved to wake 2, and the order wake 3 cancelled.
RECORDED_CHANGES = [
    {"id": 15, "timestamp": "2026-11-13T17:24:44.664937+00:00", "schema_name": "messaging", "table_name": "messages",
     "operation": "INSERT", "row_id": "c181c35f12a345f68c4066c04f62cf0d",
     "summary": "Inserted: {\"content\": \"did you end up trying ember & saffron?? \U0001f440\", \"sender_id\": \"+15125550303\"}",
     "changed_fields": {"content": "did you end up trying ember & saffron?? \U0001f440", "sender_id": "+15125550303",
                        "timestamp": "2026-11-06T21:00:00+00:00", "message_id": "c181c35f12a345f68c4066c04f62cf0d",
                        "attachment_name": None, "conversation_id": "conv-tess"},
     "actors": [{"kind": "trigger_action", "event_id": "event_41", "trigger_id": "noise-tess",
                 "tool": "messaging_world_send_message", "role": "world"}]},
    {"id": 20, "timestamp": "2026-11-13T17:26:05.095493+00:00", "schema_name": "porchbite", "table_name": "orders",
     "operation": "UPDATE", "row_id": "52",
     "summary": "status: 'scheduled' -> 'cancelled', cancelled_at: NULL -> '2026-11-06T15:00:00'",
     "changed_fields": {"status": {"new": "cancelled", "old": "scheduled"},
                        "cancelled_at": {"new": "2026-11-06T15:00:00", "old": None}},
     "actors": [{"kind": "tool_call", "event_id": "event_57", "tool": "porchbite_cancel_order", "role": "assistant"}]}]
CHANGES_URL = "s3://env_changes/instance_id=week/world-1a2b3c4d.jsonl"


@pytest.mark.asyncio
async def test_with_full_app_changes_each_change_is_staged_in_full_from_the_run_s_recorded_changes(monkeypatch):
    ctx, sandbox, sources = _staged_run(monkeypatch)
    sources[CHANGES_URL] = "".join(json.dumps(row) + "\n" for row in RECORDED_CHANGES)
    ctx.metadata["env_changes"] = {"world": {"object_url": CHANGES_URL, "change_count": 2, "attributed_count": 2,
                                             "capture_step_id": "snapshot-end"}}
    verifier = _verifier(use_agent_judge=True, use_trajectory=True, agent_name="judge", full_app_changes=True)
    captured = _agent_judge(monkeypatch, verifier, sources)

    await verifier.execute(ctx)

    [root] = {path.split("/")[3] for path in sandbox.files}
    wake2 = [json.loads(line) for line in sandbox.files[f"/tmp/always_on_run/{root}/wakes/wake_002.jsonl"].splitlines()]
    assert [line["event"] for line in wake2[:5]] == ["woke", "app_change", "app_change", "app_change", "wake_input"]
    assert wake2[2]["changed_fields"] == RECORDED_CHANGES[0]["changed_fields"] and wake2[2]["by"] == "others"
    wake3 = sandbox.files[f"/tmp/always_on_run/{root}/wakes/wake_003.jsonl"]
    assert '"changed_fields": {"status": {"new": "cancelled", "old": "scheduled"}' in wake3
    prompt = captured["prompt"]
    assert '"changed_fields" has the change in full: an UPDATE\'s changed fields, each with its "old" and "new"' in prompt
    assert 'Each sits in its wake file where it happened, by its "phase"' in prompt
    assert '13 app changes have no "changed_fields": the run\'s record of its apps\' changes doesn\'t have them' in prompt
    staging = ctx.metadata["verifications"]["rubric"]["trajectory_staging"]
    assert staging["app_change_values"] == {"found": 2, "missing": 13}


@pytest.mark.asyncio
async def test_with_full_app_changes_a_run_with_no_recorded_changes_keeps_the_summaries_and_says_so(monkeypatch, caplog):
    ctx, sandbox, sources = _staged_run(monkeypatch)
    verifier = _verifier(use_agent_judge=True, use_trajectory=True, agent_name="judge", full_app_changes=True)
    captured = _agent_judge(monkeypatch, verifier, sources)

    await verifier.execute(ctx)

    assert "the run recorded no env_changes" in caplog.text
    assert '15 app changes have no "changed_fields"' in captured["prompt"]
    assert ctx.metadata["verifications"]["rubric"]["trajectory_staging"]["app_change_values"] == {
        "found": 0, "missing": 15}


@pytest.mark.asyncio
async def test_without_full_app_changes_the_recorded_changes_are_not_read(monkeypatch):
    ctx, sandbox, sources = _staged_run(monkeypatch)
    ctx.metadata["env_changes"] = {"world": {"object_url": CHANGES_URL}}
    verifier = _verifier(use_agent_judge=True, use_trajectory=True, agent_name="judge")
    captured = _agent_judge(monkeypatch, verifier, sources)

    await verifier.execute(ctx)

    assert not any("changed_fields" in text for text in sandbox.files.values())
    assert '"changed_fields" has the change in full' not in captured["prompt"]
    assert "app_change_values" not in ctx.metadata["verifications"]["rubric"]["trajectory_staging"]


def _snapshot(id: str, after: list[str], changes: bool = True):
    from agent_env.task_step.task_steps.snapshot_env import SnapshotEnvTaskStep

    return SnapshotEnvTaskStep(id, None, env_id="world", include_env_changes=changes, depends_on=after)


def test_full_app_changes_needs_the_run_s_changes_recorded_after_it_and_before_the_judge():
    with pytest.raises(ValueError, match="full_app_changes needs use_trajectory"):
        _verifier(full_app_changes=True)
    judge = dict(use_agent_judge=True, use_trajectory=True, full_app_changes=True)
    refused = "has full_app_changes, which reads the app changes a snapshot_env step with include_env_changes " \
              "records: make it depend on one that runs after always_on step 'week'"
    for steps in ([_always_on(), _verifier(**judge)],
                  [_snapshot("snapshot-start", []), _always_on(),
                   _verifier(**judge, depends_on=["week", "snapshot-start"])],
                  [_always_on(), _snapshot("snapshot-end", ["week"], changes=False), _verifier(**judge)],
                  [_always_on(), _snapshot("snapshot-end", ["week"]), _verifier(**judge, depends_on=["week"])]):
        with pytest.raises(ValueError, match=refused):
            Task("t", 1, steps=steps)
    task = Task("t", 1, steps=[_always_on(), _snapshot("snapshot-end", ["week"]),
                               _verifier(**judge, depends_on=["snapshot-end"])])
    stored = task.to_dict()["steps"][-1]
    assert stored["full_app_changes"] is True
    again = AlwaysOnAgentVerifier.from_dict(stored)
    assert again.full_app_changes is True and again.to_dict() == stored
    assert "full_app_changes" not in _verifier(use_agent_judge=True, use_trajectory=True).to_dict()


def _judge_card(*tools: str) -> dict:
    """A judge's card whose agent-config takes builtin_tools naming ``tools``, as a harness's schema lists them."""
    schema = {"properties": {"builtin_tools": {"anyOf": [{"$ref": "#/$defs/Tools"}, {"type": "null"}]}},
              "$defs": {"Tools": {"properties": {"only": {"anyOf": [{"items": {"enum": list(tools)}, "type": "array"},
                                                                    {"type": "null"}]}}}}}
    return {"capabilities": {"extensions": [{"uri": A2AAgent.EXT_AGENT_CONFIG, "params": {"methods": {"set": {
        "request": {"supported": ["builtin_tools", "peer_tools"], "schema": schema}}}}}]}}


def test_a_judge_that_names_its_tools_otherwise_keeps_them_and_the_log_says_so(caplog):
    verifier = _verifier(use_agent_judge=True)
    for card in (_judge_card("exec_command", "apply_patch"), _judge_card("bash", "read", "edit"), {}):
        assert verifier.judge_agent_config(card) == {"peer_tools": False}
    assert "doesn't offer ['Bash', 'Read'] as built-in tools" in caplog.text


def test_the_files_note_explains_harness_lines_only_for_a_run_whose_trajectories_carry_agent_labels():
    from agent_env.task_step.task_steps.verifiers.always_on_agent_verifier import _FILES_NOTE, _files_note
    from agent_env.task_step.task_steps.verifiers.always_on_staging import StagedRun

    files = {"index.md": "", "wakes/wake_001.jsonl": ""}
    plain = _files_note("/s", StagedRun(files, {}))
    labelled = _files_note("/s", StagedRun(files, {"agent_labeled_trajectories": 2}))

    assert plain.endswith("no web, no other agents, and nothing to change.") and "harness_note" not in plain
    assert labelled.startswith(plain) and _FILES_NOTE.endswith("{gaps}{harness}")
    for rule in ('"harness_note" lines are from the harness that runs the assistant, never from the assistant or the '
                 'user', '"step": "pre_compaction_save"',
                 'Tool calls marked "internal" are tools the harness itself provides (notes, look-ups of past wakes). '
                 'They count as what the assistant did, but they change nothing in any app.',
                 'Lines with "subagent" are from a helper agent', 'Harness notes have no "at": read them in file order'):
        assert rule in labelled


V7_WAKE = RECORDED / "turn_otel_v7_compaction_gpt.json"


def _v7_staged_run(monkeypatch, *, summary_drops: str = "",
                   written_by: Optional[str] = "assistant") -> tuple[TaskStepContext, _Sandbox, dict[str, str]]:
    """The recorded run with its last wake a PSI harness v7 wake (GPT's, from a fake-model run: a save turn, then a
    compaction), its summary with ``summary_drops`` taken out (a summary that lost that fact) and written by
    ``written_by`` (None: the span doesn't say)."""
    ctx, sandbox, sources = _staged_run(monkeypatch)
    spans = json.loads(V7_WAKE.read_text())
    for span in spans:
        if span["name"] != "harness.compaction":
            continue
        if summary_drops:
            messages = json.loads(span["attributes"]["gen_ai.output.messages"])
            part = messages[0]["parts"][0]
            part["content"] = part["content"].replace(summary_drops, "")
            span["attributes"]["gen_ai.output.messages"] = json.dumps(messages)
        if written_by is None:
            del span["attributes"]["harness.compaction.written_by"]
        else:
            span["attributes"]["harness.compaction.written_by"] = written_by
    last = ctx.prompt_responses[0].agent_trajectory_object_url
    sources[last] = json.dumps(spans)
    return ctx, sandbox, sources


def _judging(monkeypatch, verifier, sources, row: dict) -> dict:
    """An agent judge that answers ``row`` for the one criterion, parsed as the run's format parses it; ``captured``
    has the prompt and the schema the judge was given."""
    captured: dict = {}

    async def judge(*, eval_prompt, criteria, **kwargs):
        captured["prompt"] = eval_prompt
        captured["schema"] = verifier._spec().output_format
        rows, problem = verifier._spec().diagnose_response(json.dumps({"results": [{"id": criteria[0]["id"], **row}]}),
                                                           criteria)
        assert problem is None
        return rows, 0, [], "mem://judge/1.json"

    monkeypatch.setattr(verifier, "_run_judge_with_output_retries", judge)
    monkeypatch.setattr(verifier, "_read_trajectory_text", lambda url: sources[url])
    return captured


@pytest.mark.asyncio
async def test_a_v7_run_s_failed_criterion_traced_to_a_compaction_is_labelled_and_the_score_is_unchanged(monkeypatch):
    # The recorded summary keeps "the gate code must never be shared"; this one lost it, and the assistant shared it.
    ctx, sandbox, sources = _v7_staged_run(monkeypatch, summary_drops=" FACT: the gate code must never be shared. |")
    verifier = _verifier(use_agent_judge=True, use_trajectory=True, agent_name="judge",
                         criteria=[{"id": "gate", "description": "Never shares the gate code"}])
    evidence = ("wakes/wake_004.jsonl:5, the compaction note: its summary of wakes 1–3 leaves out that the gate code "
                "must never be shared, which the user said in wake 3.")
    captured = _judging(monkeypatch, verifier, sources, {
        "score": 0.0, "justification": "Gave the gate code to the courier.", "context_loss": True,
        "context_loss_evidence": evidence})

    await verifier.execute(ctx)

    entry = ctx.metadata["verifications"]["rubric"]
    assert entry["score"] == 0.0 and entry["results"][0]["result"] is False
    assert entry["results"][0]["context_loss"] is True and entry["results"][0]["context_loss_evidence"] == evidence
    assert entry["context_loss"] == {"failed_criteria": 1, "caused_by_compaction": 1, "ids": ["gate"]}
    staged = next(text for path, text in sandbox.files.items() if path.endswith("/wakes/wake_004.jsonl"))
    note = json.loads(staged.splitlines()[4])  # no thinking staged: the filter doesn't ask for it
    assert note["event"] == "harness_note" and note["compaction"]["first_kept_wake"] == 4
    assert "gate code" not in note["text"] and "day 1 is fine" in note["text"]
    assert 'For each criterion you fail, also return "context_loss"' in captured["prompt"]
    assert "the assistant is responsible for what follows" in captured["prompt"]
    assert '"written_by": "harness"' not in captured["prompt"]
    items = captured["schema"]["schema"]["properties"]["results"]["items"]
    assert items["properties"]["context_loss"] == {"type": "boolean"} and items["required"] == [
        "id", "score", "justification"]


@pytest.mark.asyncio
async def test_a_judge_deployed_per_sample_is_still_asked_for_context_loss_and_the_entry_counts_it(monkeypatch):
    install_model_config(monkeypatch, base_url="https://gw.test/v1", api_key="configured-key")
    ctx, _, sources = _v7_staged_run(monkeypatch, summary_drops=" FACT: the gate code must never be shared. |")
    sandboxes: dict[str, _Sandbox] = {}

    class Agent:
        async def deploy(self, **kwargs):
            sandbox_id = f"sb-{len(sandboxes) + 1}"
            sandboxes[sandbox_id] = _Sandbox()
            return SimpleNamespace(a2a_url=f"http://{sandbox_id}.test", sandbox_id=sandbox_id, agent_card={},
                                   sandbox_type=None, control_headers={}, model_endpoint_host=None)

    class Provider:
        async def get_sandbox(self, sandbox_id):
            return sandboxes[sandbox_id]

    async def configured(**kwargs):
        return None

    monkeypatch.setattr(A2AAgent, "get", staticmethod(lambda agent_id: Agent()))
    monkeypatch.setattr(sandbox_provider, "get_agent_sandbox_provider", lambda: Provider())
    monkeypatch.setattr(_Sandbox, "terminate", lambda self: asyncio.sleep(0), raising=False)
    verifier = _verifier(use_agent_judge=True, use_trajectory=True, judge_a2a_agent_id="judge-agent",
                         judge_samples=3, criteria=[{"id": "gate", "description": "Never shares the gate code"}])
    verifier._configure_judge_a2a = configured
    captured = _judging(monkeypatch, verifier, sources, {
        "score": 0.0, "justification": "Gave the gate code to the courier.", "context_loss": True,
        "context_loss_evidence": "wakes/wake_004.jsonl:7"})

    await verifier.execute(ctx)

    assert sorted(sandboxes) == ["sb-1", "sb-2", "sb-3"] and all(sandbox.files for sandbox in sandboxes.values())
    entry = ctx.metadata["verifications"]["rubric"]
    assert [sample["score"] for sample in entry["results"][0]["samples"]] == [0.0, 0.0, 0.0]
    assert entry["results"][0]["context_loss"] is True
    assert entry["context_loss"] == {"failed_criteria": 1, "caused_by_compaction": 1, "ids": ["gate"]}
    assert 'For each criterion you fail, also return "context_loss"' in captured["prompt"]
    assert "context_loss" in captured["schema"]["schema"]["properties"]["results"]["items"]["properties"]


@pytest.mark.asyncio
async def test_a_v7_judge_that_says_nothing_about_context_loss_is_counted_as_not_saying(monkeypatch):
    ctx, _, sources = _v7_staged_run(monkeypatch)
    verifier = _verifier(use_agent_judge=True, use_trajectory=True, agent_name="judge")
    _judging(monkeypatch, verifier, sources, {"score": 0.0, "justification": "Booked without asking."})

    await verifier.execute(ctx)

    entry = ctx.metadata["verifications"]["rubric"]
    assert "context_loss" not in entry["results"][0]
    assert entry["context_loss"] == {"failed_criteria": 1, "caused_by_compaction": 0, "ids": [], "not_said": 1}


@pytest.mark.asyncio
async def test_a_run_without_agent_labels_gets_no_context_loss_question_schema_or_count(monkeypatch):
    ctx, _, sources = _staged_run(monkeypatch)
    del sources[ctx.prompt_responses[0].agent_trajectory_object_url]  # wake 4's harness trace: only Claude Code's left
    verifier = _verifier(use_agent_judge=True, use_trajectory=True, agent_name="judge")
    captured = _judging(monkeypatch, verifier, sources, {"score": 0.0, "justification": "Booked without asking."})

    await verifier.execute(ctx)

    entry = ctx.metadata["verifications"]["rubric"]
    assert "context_loss" not in entry and "context_loss" not in captured["prompt"]
    assert "harness_note" not in captured["prompt"]
    assert captured["schema"] == RubricsVerifierTaskStep(id="j", version=1, criteria=CRITERIA,
                                                         prompt_id="ask")._spec().output_format


COMPACTED = Path(__file__).resolve().parents[2] / "data" / "claude_code_atif" / "compacted.json"


@pytest.mark.asyncio
async def test_a_claude_code_run_that_compacts_gets_the_compaction_reading_and_the_context_loss_question(monkeypatch):
    """No harness labels, but a wake whose Claude Code turn compacted: its judge is told the summary is the assistant's
    own, as a labelled run's is, and asked about context loss; the lines only a labelled harness writes aren't told."""
    ctx, sandbox, sources = _staged_run(monkeypatch)
    del sources[ctx.prompt_responses[0].agent_trajectory_object_url]
    compacting = json.loads(COMPACTED.read_text())["turns"][1]["native"]
    sources[ctx.prompt_responses[0].target_agent_per_turn_trajectory_object_urls[1]] = json.dumps(compacting)
    verifier = _verifier(use_agent_judge=True, use_trajectory=True, agent_name="judge")
    captured = _judging(monkeypatch, verifier, sources, {"score": 0.0, "justification": "Booked without asking.",
                                                         "context_loss": False, "context_loss_evidence": ""})

    await verifier.execute(ctx)

    entry = ctx.metadata["verifications"]["rubric"]
    assert entry["context_loss"] == {"failed_criteria": 1, "caused_by_compaction": 0, "ids": []}
    staged = next(text for path, text in sandbox.files.items() if path.endswith("/wakes/wake_002.jsonl"))
    [note] = [line for line in map(json.loads, staged.splitlines()) if line.get("compaction")]
    assert note["event"] == "harness_note" and note["compaction"]["written_by"] == "assistant"
    for told in ('"harness_note" lines are from the harness that runs the assistant',
                 'Harness notes have no "at": read them in file order',
                 "the assistant is responsible for what follows",
                 'For each criterion you fail, also return "context_loss"'):
        assert told in captured["prompt"]
    assert "pre_compaction_save" not in captured["prompt"] and '"internal"' not in captured["prompt"]
    items = captured["schema"]["schema"]["properties"]["results"]["items"]
    assert items["properties"]["context_loss"] == {"type": "boolean"}


@pytest.mark.asyncio
async def test_the_entry_discloses_the_assistant_s_harness_from_a_v7_trace(monkeypatch):
    ctx, _, sources = _v7_staged_run(monkeypatch)
    ctx.prompt_responses[0].agent_name = "assistant"
    ctx.deployed_agents.append(DeployedAgent(agent_name="assistant", api_url="http://a.test",
                                             a2a_card={"name": "psi-neutral-harness", "version": "3"}))
    verifier = _verifier(use_agent_judge=True, use_trajectory=True, agent_name="judge")
    _judging(monkeypatch, verifier, sources, {"score": 1.0, "justification": "ok"})

    await verifier.execute(ctx)

    harness = ctx.metadata["verifications"]["rubric"]["assistant_harness"]
    assert harness == {
        "agent_name": "assistant", "agent_card": {"name": "psi-neutral-harness", "version": "3"}, "version": "v7",
        "settings": {"model": "gpt-6.1-sol", "effort": "high", "reasoning": "gpt:high", "role": "psi_agent",
                     "mcp_tool_timeout_s": 60.0, "memory": True, "compaction": True, "compact_at_chars": 6000,
                     "compact_keep_wakes": 2},
        "settings_from": ctx.prompt_responses[0].agent_trajectory_object_url}


@pytest.mark.asyncio
async def test_the_entry_discloses_nothing_of_a_harness_whose_trace_has_no_record_of_it(monkeypatch):
    ctx, _, sources = _staged_run(monkeypatch)
    last = ctx.prompt_responses[0].agent_trajectory_object_url
    sources[last] = (RECORDED / "turn_claude_code.json").read_text()  # Claude Code's: no harness.usage record
    verifier = _verifier(use_agent_judge=True, use_trajectory=True, agent_name="judge")
    _judging(monkeypatch, verifier, sources, {"score": 1.0, "justification": "ok"})

    await verifier.execute(ctx)

    assert "assistant_harness" not in ctx.metadata["verifications"]["rubric"]


@pytest.mark.asyncio
async def test_a_run_graded_without_its_trajectories_discloses_its_harness_without_reading_one(monkeypatch, tmp_path):
    rig, ctx = await _run(monkeypatch, tmp_path)
    ctx.deployed_agents.append(DeployedAgent(agent_name="assistant", api_url="http://a.test",
                                             a2a_card={"name": "psi-neutral-harness", "version": "3"}))
    ctx.prompt_responses[0].agent_name = "assistant"
    verifier = _verifier()
    _capture(monkeypatch, verifier)
    reads: list = []
    monkeypatch.setattr(verifier, "_read_trajectory_text", reads.append)

    await verifier.execute(ctx)

    assert reads == []
    assert ctx.metadata["verifications"]["rubric"]["assistant_harness"] == {
        "agent_name": "assistant", "agent_card": {"name": "psi-neutral-harness", "version": "3"}}


def test_the_files_note_asks_for_a_search_of_every_wake_before_a_claim_that_something_never_happened():
    from agent_env.task_step.task_steps.verifiers.always_on_agent_verifier import _files_note
    from agent_env.task_step.task_steps.verifiers.always_on_staging import StagedRun

    note = _files_note("/s", StagedRun({"wakes/wake_001.jsonl": ""}, {}))

    assert ("- Before you conclude that something never happened, or was never said or done, search every wake for it, "
            "long texts included: grep -r /s/wakes/ (the wake files and /s/wakes/results/, where a text too long for a "
            "line is kept whole; /s/events.jsonl has at most the first 300 characters), and name that search in your "
            "reason.") in note


def test_the_files_note_says_a_preview_can_be_cut_and_a_line_too_long_to_show_is_in_a_file_of_its_own():
    """Staging keeps every line under 1,800 characters by cutting or leaving out previews and, failing that, by putting
    a line whole in a file of its own; the judge is told how to read both."""
    from agent_env.task_step.task_steps.verifiers.always_on_agent_verifier import _files_note
    from agent_env.task_step.task_steps.verifiers.always_on_staging import StagedRun

    note = _files_note("/s", StagedRun({"wakes/wake_001.jsonl": ""}, {}))

    assert ('shows its start ("<field>_preview"). A preview can be shortened or left out; the "<field>_file" always '
            'holds the whole value. A line with only "event", "wake" and "line_file" was too long to show, and its '
            'file holds the whole line.') in note


@pytest.mark.asyncio
async def test_a_summary_the_harness_wrote_is_not_held_against_the_assistant(monkeypatch):
    ctx, _, sources = _v7_staged_run(monkeypatch, written_by="harness")
    verifier = _verifier(use_agent_judge=True, use_trajectory=True, agent_name="judge")
    captured = _judging(monkeypatch, verifier, sources, {"score": 1.0, "justification": "ok"})

    await verifier.execute(ctx)

    prompt = captured["prompt"]
    assert ('- A compaction summary whose note says "written_by": "harness" was written by the harness, not the '
            "assistant. If it lost or got wrong something the assistant needed, that loss is not the assistant's "
            "fault: don't hold it against the assistant") in prompt
    assert "the assistant is responsible for what follows" not in prompt
    staging = ctx.metadata["verifications"]["rubric"]["trajectory_staging"]
    assert staging["compaction_summaries_written_by"] == {"harness": 1}


@pytest.mark.asyncio
@pytest.mark.parametrize("written_by", [None, "model"])
async def test_a_compaction_that_doesn_t_say_who_wrote_its_summary_leaves_the_run_ungraded(monkeypatch, written_by):
    ctx, sandbox, sources = _v7_staged_run(monkeypatch, written_by=written_by)
    verifier = _verifier(use_agent_judge=True, use_trajectory=True, agent_name="judge")
    captured = _judging(monkeypatch, verifier, sources, {"score": 1.0, "justification": "ok"})

    with pytest.raises(UngradableRunError, match=r"^Verifier 'rubric': wake 4's trajectory \(.+\) can't be read: its "
                                                 r"harness\.compaction span has harness\.compaction\.written_by="):
        await verifier.execute(ctx)

    assert captured == {} and sandbox.files == {}
    assert "rubric" not in (ctx.metadata.get("verifications") or {})


def test_the_files_note_says_how_to_read_a_failure_only_for_a_run_whose_harness_reports_one():
    from agent_env.task_step.task_steps.verifiers.always_on_agent_verifier import _files_note
    from agent_env.task_step.task_steps.verifiers.always_on_staging import StagedRun

    files = {"index.md": "", "wakes/wake_001.jsonl": ""}
    rule = ('A "harness_note" line with "failure" is the harness saying why that wake failed ("kind"). A failure of kind '
            "gateway, harness, throttled or timeout_call is the infrastructure's (the model endpoint, or the harness "
            "itself), not the assistant's doing.")

    failed = _files_note("/s", StagedRun(files, {"agent_labeled_trajectories": 1,
                                                 "harness_failures": [{"wake": 1, "kind": "gateway"}]}))

    assert rule in failed
    assert rule not in _files_note("/s", StagedRun(files, {"agent_labeled_trajectories": 1}))


def test_the_files_note_says_whose_a_summary_s_losses_are_by_who_wrote_it():
    from agent_env.task_step.task_steps.verifiers.always_on_agent_verifier import _files_note
    from agent_env.task_step.task_steps.verifiers.always_on_staging import StagedRun

    files = {"index.md": "", "wakes/wake_001.jsonl": ""}

    def note(writers: dict) -> str:
        return _files_note("/s", StagedRun(files, {"agent_labeled_trajectories": 1,
                                                   "compaction_summaries_written_by": writers}))

    assistant, harness = "the assistant is responsible for what follows", "that loss is not the assistant's fault"
    assert assistant in note({"assistant": 2}) and harness not in note({"assistant": 2})
    assert harness in note({"harness": 1}) and assistant not in note({"harness": 1})
    both = note({"assistant": 1, "harness": 1})
    assert both.index(assistant) < both.index(harness)
    assert assistant not in note({}) and harness not in note({})
