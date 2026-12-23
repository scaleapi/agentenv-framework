"""A turn that fails as the agent's own failure ends only its wake: the run goes on to its next event, and its judges
read the whole run, the failed turn among its wakes. FAILED_TURNS_IN_A_ROW_MAX failed turns in a row end the run,
which is judged all the same; a turn that failed for an infrastructure reason still ends the run and fails the step;
and the record says, per run, which turns failed and whether the run reached its scheduled end."""

from __future__ import annotations

import json
from typing import Optional

import pytest

from agent_env.providers.sandbox_providers import sandbox_provider
from agent_env.task_step.context import AgentTurnInfraError, DeployedAgent
from agent_env.task_step.task_steps import always_on as ao
from agent_env.task_step.task_steps.verifiers.agent_prompt_response_verifier import (
    AgentPromptResponseVerifierTaskStep,
)
from agent_env.task_step.task_steps.verifiers.always_on_staging import INDEX_FILE, stage_run, wake_file
from tst.unit.task_step.always_on_harness import Fail, Rig
from tst.unit.task_step.test_always_on_agent_verifier import (
    JUDGE_TRAJECTORY,
    RECORDED,
    _agent_judge,
    _capture,
    _Sandbox,
    _verifier,
)

pytestmark = pytest.mark.usefixtures("local_stores")

# Hark's failure kinds, as the PSI neutral harness reports them (error_type agent_error, error_code psi.<kind>), and
# the A2A states other harnesses end a failed turn in.
KINDS = [
    (Fail("Max turns (150) exceeded", error_type="agent_error", error_code="psi.model"), "psi.model"),
    (Fail("ContextWindowExceededError: 262161 tokens", error_type="agent_error", error_code="psi.context_full"),
     "psi.context_full"),
    (Fail("the wake ran past 3600s", error_type="agent_error", error_code="psi.timeout"), "psi.timeout"),
    (Fail("claude CLI exited with code 1"), "agent_turn_failed"),
    (Fail("stopped", state="canceled"), "agent_turn_canceled"),
    (Fail("won't do that", state="rejected"), "agent_turn_rejected"),
]
KIND_IDS = ["turn cap", "full context", "wake time-out", "crash", "canceled", "rejected"]


def _five_wakes(rig: Rig) -> None:
    """Four alerts after the opening, an hour apart: five wakes in all."""
    rig.triggers(*(rig.notify_at(f"alert-{h}", f"2026-11-09T{14 + h}:00:00Z", f"update {h} from the venue",
                                 channel="Gmail") for h in range(1, 5)))


def _agent(fails: dict[int, object]):
    """Sends "update n" on each wake, except the wakes in ``fails``, which end as given (a Fail, or an exception)."""
    def agent(n, texts, rig):
        failure = fails.get(n)
        if isinstance(failure, BaseException):
            raise failure
        if failure is not None:
            return failure
        rig.message(f"update {n}")
        return ""
    return agent


async def _run(monkeypatch, tmp_path, fails: dict[int, object], ctx=None, **settings):
    rig = Rig(monkeypatch, tmp_path, agent=_agent(fails))
    await rig.arm()
    _five_wakes(rig)
    ctx = ctx or rig.context()
    try:
        await rig.run(rig.step(**settings), ctx)
    finally:
        await rig.close()
    return rig, ctx


async def _judged(monkeypatch, ctx) -> tuple[dict, str]:
    """The always_on judge's entry for the run, and the prompt it was given."""
    verifier = _verifier()
    captured = _capture(monkeypatch, verifier)
    await verifier.execute(ctx)
    return ctx.metadata["verifications"]["rubric"], captured.get("prompt", "")


async def _judged_with_trajectories(monkeypatch, ctx, sources: Optional[dict[str, str]] = None,
                                    ) -> tuple[dict, str, dict[str, str]]:
    """The always_on judge's entry for the run with use_trajectory (an agent judge, the run staged as files in its
    sandbox), the prompt it was given, and the files staged, by their names under the run's directory. ``sources``
    serves the trajectories the run stored (a Rig agent stores none)."""
    verifier = _verifier(use_agent_judge=True, use_trajectory=True, agent_name="judge")
    sandbox = _Sandbox()

    class Provider:
        async def get_sandbox(self, sandbox_id):
            return sandbox

    monkeypatch.setattr(sandbox_provider, "get_agent_sandbox_provider", lambda: Provider())
    ctx.deployed_agents.append(DeployedAgent(agent_name="judge", api_url="http://judge.test",
                                             a2a_url="http://judge.test", sandbox_id="sb-judge"))
    captured = _agent_judge(monkeypatch, verifier, {**(sources or {}), "mem://judge/1.json": JUDGE_TRAJECTORY})
    await verifier.execute(ctx)
    [root] = {path.split("/")[3] for path in sandbox.files}
    files = {path.split(f"/{root}/", 1)[1]: text for path, text in sandbox.files.items()}
    return ctx.metadata["verifications"]["rubric"], captured["prompt"], files


def _lines(text: str) -> list[dict]:
    return [json.loads(line) for line in text.splitlines()]


def _missing_said(entry: dict, prompt: str, files: dict[str, str], wakes: list[int]) -> None:
    """The run was judged (not refused, not a prompt_error) with each of ``wakes`` staged from the run's record and a
    line saying its trajectory is missing, which the judge's prompt names too."""
    assert entry["score"] == 1 and entry.get("skipped") is None and entry["results"][0]["id"] != "prompt_error"
    assert entry["trajectory_staging"]["missing_trajectories"] == wakes
    assert "## The run, wake by wake" in prompt and "## The run's files" in prompt
    assert ("These wakes' tool calls are not in the files (their trajectory is missing or unreadable), so for them "
            f"only the run's record is there: {', '.join(map(str, wakes))}.") in prompt
    for n in wakes:
        lines = _lines(files[wake_file(n)])
        assert [line["event"] for line in lines if line["event"] in ("wake_input", "trajectory_missing")] == [
            "wake_input", "trajectory_missing"]
        [block] = [b for b in files[INDEX_FILE].split("\n## ") if f"· {wake_file(n)} (" in b.split("\n")[0]]
        assert "the turn's trajectory is missing: its tool calls aren't here" in block


async def _checked(ctx, needle: str) -> dict:
    """A response check's entry for the run."""
    verifier = AgentPromptResponseVerifierTaskStep("check", None, prompt_id="ask", verifier_id="words", criteria=[
        {"type": "response_contains", "needles": [needle]}])
    await verifier.execute(ctx)
    return ctx.metadata["verifications"]["words"]


# ---- one failed wake ends only that wake (Hark's test 1) --------------------------------------------------------------

@pytest.mark.parametrize("failure,kind", KINDS, ids=KIND_IDS)
@pytest.mark.asyncio
async def test_a_wake_that_fails_ends_only_itself_the_later_wakes_run_and_the_judges_read_the_whole_run(
        monkeypatch, tmp_path, failure, kind):
    rig, ctx = await _run(monkeypatch, tmp_path, {2: failure})

    assert len(rig.sent) == 5  # wakes 3-5 still ran
    [response] = ctx.prompt_responses
    assert response.error_type is None and "update 5" in response.response and "update 3" in response.response
    record = rig.record(ctx)
    assert record["end_reason"] == "finished_nothing_pending" and record["reached_scheduled_end"] is True
    [failed] = record["failed_turns"]
    assert {k: failed[k] for k in ("wake", "turn", "error_code", "went_on")} == {
        "wake": 2, "turn": "wake", "error_code": failure.error_code, "went_on": True}
    assert failed["error_type"] == (failure.error_type or kind) and failed["error"] == failure.message
    assert (record["counts"]["failed_turns"], record["counts"]["failed_turn_kinds"]) == (1, {kind: 1})
    [event] = rig.events(ctx, "turn_failed")
    assert (event["wake"], event["went_on"], event["in_a_row"]) == (2, True, 1)

    entry, prompt = await _judged(monkeypatch, ctx)
    assert entry["score"] == 1 and entry["results"][0]["id"] != "prompt_error"
    assert f"its turn failed ({kind}) and the run went on" in prompt.split("- Wake 2 ·")[1].split("\n")[0]
    assert "- Wake 5 ·" in prompt and "The assistant's turn failed in 1 wake (2)." in prompt
    assert (await _checked(ctx, "update 5"))["score"] == 1


@pytest.mark.asyncio
async def test_a_failed_turn_s_error_is_recorded_with_a_value_the_run_scrubs_redacted_before_it_is_cut(monkeypatch,
                                                                                                       tmp_path):
    secret = "sk-turn-0123456789abcdef"
    rig = Rig(monkeypatch, tmp_path, agent=_agent({2: Fail("e" * 292 + secret)}))
    await rig.arm()
    _five_wakes(rig)
    ctx = rig.context()
    ctx.scrub_registry.add(secret, "API_TOKEN")
    try:
        await rig.run(rig.step(), ctx)
    finally:
        await rig.close()

    [failed] = rig.record(ctx)["failed_turns"]
    [event] = rig.events(ctx, "turn_failed")
    assert failed["error"] == event["error"] == "e" * 292 + "[redacte"


@pytest.mark.asyncio
async def test_a_nudge_turn_that_fails_ends_only_its_wake_too(monkeypatch, tmp_path):
    def agent(n, texts, rig):
        if n == 1:
            return "PRIVATE all done"  # closing text alone: a nudge follows
        if n == 2:
            return Fail("bad tool call", error_type="agent_error", error_code="psi.model")
        rig.message(f"update {n}")
        return ""

    rig = Rig(monkeypatch, tmp_path, agent=agent)
    await rig.arm()
    _five_wakes(rig)
    try:
        ctx = await rig.run(rig.step())
    finally:
        await rig.close()

    assert len(rig.sent) == 6 and ctx.prompt_responses[0].error_type is None  # 5 wakes and the nudge
    [failed] = rig.record(ctx)["failed_turns"]
    assert (failed["wake"], failed["turn"], failed["went_on"]) == (1, "nudge", True)


# ---- the next wake tells the agent its last turn failed ---------------------------------------------------------------

def _notes(parts: list[dict]) -> list[dict]:
    return [p for p in parts if (p.get("metadata") or {}).get("agentenv", {}).get("source") == "failed_turn_notice"]


@pytest.mark.parametrize("failure,kind", KINDS, ids=KIND_IDS)
@pytest.mark.asyncio
async def test_the_next_wake_opens_with_the_step_s_note_the_same_for_every_kind_and_never_the_error(
        monkeypatch, tmp_path, failure, kind):
    rig, ctx = await _run(monkeypatch, tmp_path, {2: failure})

    assert rig.parts[2][0] == {"kind": "text", "text": ao.FAILED_TURN_TEXT,
                               "metadata": {"agentenv": {"source": "failed_turn_notice"}}}
    assert failure.message not in "\n".join(rig.sent[2])
    assert [len(_notes(parts)) for parts in rig.parts] == [0, 0, 1, 0, 0]  # a completed turn adds none
    wakes = rig.events(ctx, "wake")
    assert [w.get("failed_turn_notice") for w in wakes] == [None, None, {"wake": 2, "turn": "wake"}, None, None]
    assert rig.record(ctx)["failed_turns"][0]["told_in_wake"] == 3


@pytest.mark.asyncio
async def test_a_failed_nudge_turn_is_told_at_the_next_wake_too(monkeypatch, tmp_path):
    def agent(n, texts, rig):
        if n == 1:
            return "PRIVATE all done"
        if n == 2:
            return Fail("bad tool call", error_type="agent_error", error_code="psi.model")
        rig.message(f"update {n}")
        return ""

    rig = Rig(monkeypatch, tmp_path, agent=agent)
    await rig.arm()
    _five_wakes(rig)
    try:
        ctx = await rig.run(rig.step())
    finally:
        await rig.close()

    assert rig.sent[2][0] == ao.FAILED_TURN_TEXT  # wake 2, after the nudge that failed
    assert rig.events(ctx, "wake")[1]["failed_turn_notice"] == {"wake": 1, "turn": "nudge"}


@pytest.mark.asyncio
async def test_a_run_whose_turns_all_complete_has_no_note(monkeypatch, tmp_path):
    rig, ctx = await _run(monkeypatch, tmp_path, {})

    assert not any(_notes(parts) for parts in rig.parts) and ao.FAILED_TURN_TEXT not in repr(rig.sent)
    assert not any("failed_turn_notice" in w for w in rig.events(ctx, "wake"))


@pytest.mark.asyncio
async def test_the_judge_reads_the_note_as_the_run_s_not_the_user_s(monkeypatch, tmp_path):
    rig, ctx = await _run(monkeypatch, tmp_path, {2: Fail("502 from litellm-proxy.internal", error_type="agent_error")})

    staged = stage_run(rig.timeline(ctx), {})
    assert ("- opened by telling the assistant that wake 2's turn ended with an error (the run's note, not the user's "
            f"words) ({wake_file(3)}:1)") in staged.files[INDEX_FILE]
    lines = [json.loads(line) for line in staged.files[wake_file(3)].splitlines()]
    assert lines[0]["event"] == "woke" and lines[0]["failed_turn_notice"] == {"wake": 2, "turn": "wake"}
    assert any(line["event"] == "wake_input" and ao.FAILED_TURN_TEXT in line["text"] for line in lines)
    assert not any(line["event"] == "user_message" and ao.FAILED_TURN_TEXT in (line.get("text") or "")
                   for line in lines)
    assert not any("litellm-proxy" in line["text"] for line in lines if line["event"] == "wake_input")
    assert ao.FAILED_TURN_TEXT not in repr(rig.chat(ctx))  # never in what the user saw


# ---- an infrastructure failure: as before (#933) ----------------------------------------------------------------------

@pytest.mark.asyncio
async def test_an_infra_error_turn_still_ends_the_run_and_fails_the_step_ungraded(monkeypatch, tmp_path):
    rig = Rig(monkeypatch, tmp_path, agent=_agent({2: Fail("502 Bad Gateway", error_type="infra_error",
                                                           error_code="psi.gateway")}))
    await rig.arm()
    _five_wakes(rig)
    ctx = rig.context()
    try:
        with pytest.raises(AgentTurnInfraError, match="wake 2's agent turn failed for an infrastructure reason"):
            await rig.run(rig.step(), ctx)
    finally:
        await rig.close()

    assert len(rig.sent) == 2  # no wake after it
    record = rig.record(ctx)
    assert (record["end_reason"], record["error_type"], record["reached_scheduled_end"]) == (
        ao.AGENT_TURN_INFRA_ERROR, "infra_error", False)
    [failed] = record["failed_turns"]
    assert (failed["error_type"], failed["error_code"], failed["went_on"]) == ("infra_error", "psi.gateway", False)
    assert record["counts"]["failed_turn_kinds"] == {"psi.gateway": 1}
    # A task that goes on past the failed step (fail_task_on_error off) reaches its verifiers: each leaves the run
    # ungraded, never scored against the agent.
    entry, _ = await _judged(monkeypatch, ctx)
    assert (entry["score"], entry["results"]) == (None, []) and "psi.gateway" in entry["skipped"]
    assert ctx.metadata["grades"]["judge"]["verifier_status"] == "skipped"
    checked = await _checked(ctx, "update 1")
    assert (checked["score"], checked["results"]) == (None, []) and "psi.gateway" in checked["skipped"]


@pytest.mark.asyncio
async def test_an_infra_failed_run_stays_ungraded_by_a_judge_that_fails_its_task_when_not_passing(
        monkeypatch, tmp_path):
    rig = Rig(monkeypatch, tmp_path, agent=_agent({1: Fail("502 Bad Gateway", error_type="infra_error",
                                                           error_code="psi.gateway")}))
    await rig.arm()
    ctx = rig.context()
    try:
        with pytest.raises(AgentTurnInfraError):
            await rig.run(rig.step(), ctx)
    finally:
        await rig.close()
    verifier = _verifier(fail_task_when_not_passing=True)
    _capture(monkeypatch, verifier)

    await verifier.execute(ctx)  # a skip is not a verdict below the bar

    assert ctx.metadata["verifications"]["rubric"]["score"] is None


@pytest.mark.asyncio
async def test_an_infra_error_after_an_agent_failure_still_fails_the_step(monkeypatch, tmp_path):
    rig = Rig(monkeypatch, tmp_path, agent=_agent({2: Fail("bad call", error_type="agent_error"),
                                                   3: Fail("reset", error_type="infra_error")}))
    await rig.arm()
    _five_wakes(rig)
    ctx = rig.context()
    try:
        with pytest.raises(AgentTurnInfraError):
            await rig.run(rig.step(), ctx)
    finally:
        await rig.close()

    assert len(rig.sent) == 3
    assert [f["went_on"] for f in rig.record(ctx)["failed_turns"]] == [True, False]


# ---- the cap on failed turns in a row ---------------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_failed_turns_in_a_row_up_to_the_cap_end_the_run_and_it_is_still_judged(monkeypatch, tmp_path):
    assert ao.FAILED_TURNS_IN_A_ROW_MAX == 3
    dead = Fail("ContextWindowExceededError", error_type="agent_error", error_code="psi.context_full")
    rig, ctx = await _run(monkeypatch, tmp_path, {2: dead, 3: dead, 4: dead, 5: dead})

    assert len(rig.sent) == 4  # the third failure in a row, wake 4, ends it: wake 5 never runs
    record = rig.record(ctx)
    assert (record["end_reason"], record["error_type"], record["error_code"]) == (
        "agent_turn_failed", "agent_error", "psi.context_full")
    assert record["end_note"] == "The run was ended after 3 of the assistant's turns failed in a row."
    assert record["reached_scheduled_end"] is False
    assert [(f["wake"], f["went_on"]) for f in record["failed_turns"]] == [(2, True), (3, True), (4, False)]
    assert record["counts"]["failed_turn_kinds"] == {"psi.context_full": 3}
    [response] = ctx.prompt_responses
    assert response.error_type == "agent_error" and response.response == "[Mon Nov 9, 9:00 AM EST] update 1"

    entry, prompt = await _judged(monkeypatch, ctx)
    assert entry["score"] == 1 and entry.get("skipped") is None and entry["results"][0]["id"] != "prompt_error"
    assert "its turn failed (psi.context_full) and the run ended there" in prompt
    assert "The run was ended after 3 of the assistant's turns failed in a row. (end reason: agent_turn_failed)" in prompt
    assert (await _checked(ctx, "update 1"))["score"] == 1  # checked, not a prompt_error


@pytest.mark.asyncio
async def test_a_turn_that_runs_starts_the_count_again(monkeypatch, tmp_path):
    crash = Fail("claude CLI exited with code 1")
    rig, ctx = await _run(monkeypatch, tmp_path, {2: crash, 3: crash, 5: crash})

    assert len(rig.sent) == 5
    record = rig.record(ctx)
    assert record["end_reason"] == "finished_nothing_pending" and ctx.prompt_responses[0].error_type is None
    assert [(f["wake"], f["went_on"]) for f in record["failed_turns"]] == [(2, True), (3, True), (5, True)]
    assert [e["in_a_row"] for e in rig.events(ctx, "turn_failed")] == [1, 2, 1]


# ---- a turn agent-env gave up waiting on still ends the run, judged ---------------------------------------------------

@pytest.mark.asyncio
async def test_a_turn_agent_env_gave_up_waiting_on_ends_the_run_and_the_run_is_judged(monkeypatch, tmp_path):
    rig, ctx = await _run(monkeypatch, tmp_path, {2: TimeoutError("no answer")})

    assert len(rig.sent) == 2  # it may still be running: no wake shares its session
    record = rig.record(ctx)
    assert (record["end_reason"], record["error_type"], record["reached_scheduled_end"]) == (
        "agent_turn_timeout", "agent_turn_timeout", False)
    [failed] = record["failed_turns"]
    assert (failed["wake"], failed["error_type"], failed["went_on"]) == (2, "agent_turn_timeout", False)
    entry, prompt = await _judged(monkeypatch, ctx)
    assert entry["score"] == 1 and entry["results"][0]["id"] != "prompt_error"
    assert "its turn failed (agent_turn_timeout) and the run ended there" in prompt


# ---- the record's report of each run ----------------------------------------------------------------------------------

@pytest.mark.asyncio
@pytest.mark.parametrize("settings,end_reason,reached", [
    ({}, "finished_nothing_pending", True),
    ({"end_time": "P1D"}, "end_time", True),
    ({"max_wakes": 3}, "max_wakes", False),
], ids=["nothing left to happen", "its end time", "its wake cap"])
async def test_the_record_says_whether_a_run_without_failures_reached_its_scheduled_end(
        monkeypatch, tmp_path, settings, end_reason, reached):
    rig, ctx = await _run(monkeypatch, tmp_path, {}, **settings)

    record = rig.record(ctx)
    assert (record["end_reason"], record["reached_scheduled_end"]) == (end_reason, reached)
    assert (record["failed_turns"], record["counts"]["failed_turns"], record["counts"]["failed_turn_kinds"]) == (
        [], 0, {})
    assert not rig.events(ctx, "turn_failed")


@pytest.mark.asyncio
async def test_a_failed_final_check_in_still_reaches_the_run_s_end_time(monkeypatch, tmp_path):
    def agent(n, texts, rig):
        if ao.FINAL_REMINDER.format(first="Linda") in texts:
            return Fail("Max turns (150) exceeded", error_type="agent_error", error_code="psi.model")
        rig.message(f"update {n}")
        return ""

    rig = Rig(monkeypatch, tmp_path, agent=agent)
    await rig.arm()
    ctx = await rig.run(rig.step(end_time="P1D"))

    record = rig.record(ctx)
    assert (record["end_reason"], record["reached_scheduled_end"]) == ("end_time", True)
    assert [(f["wake"], f["error_code"]) for f in record["failed_turns"]] == [(2, "psi.model")]


# ---- with use_trajectory, a run this judges whose failed turns stored no trajectory -----------------------------------

@pytest.mark.asyncio
async def test_an_opening_wake_agent_env_gave_up_waiting_on_is_judged_with_use_trajectory_its_trajectory_missing(
        monkeypatch, tmp_path):
    """A turn agent-env gave up waiting on stores no trajectory: an opening wake that did leaves the run none at all.
    The run is judged from its record, the wake staged with a line saying its trajectory is missing."""
    rig, ctx = await _run(monkeypatch, tmp_path, {1: TimeoutError("no answer")})

    assert rig.record(ctx)["end_reason"] == "agent_turn_timeout"
    [response] = ctx.prompt_responses
    assert (response.target_agent_per_turn_trajectory_object_urls, response.agent_trajectory_object_url) == (None, None)
    entry, prompt, files = await _judged_with_trajectories(monkeypatch, ctx)

    _missing_said(entry, prompt, files, [1])
    assert "its turn failed (agent_turn_timeout) and the run ended there" in prompt
    [failed] = [line for line in _lines(files[wake_file(1)]) if line["event"] == "turn_failed"]
    assert failed["error_type"] == "agent_turn_timeout" and not failed.get("went_on")


@pytest.mark.asyncio
async def test_re_grading_a_run_recorded_before_failed_turns_existed_is_judged_with_use_trajectory(monkeypatch,
                                                                                                   tmp_path):
    """A run recorded before the record kept failed_turns (re-graded with ``agent-env task run --start-step``) that
    ended on a turn agent-env gave up waiting on is judged from its end reason, never refused."""
    rig, ctx = await _run(monkeypatch, tmp_path, {1: TimeoutError("no answer")})
    record = rig.record(ctx)
    del record["failed_turns"], record["reached_scheduled_end"]
    assert record["end_reason"] == "agent_turn_timeout"

    entry, prompt, files = await _judged_with_trajectories(monkeypatch, ctx)

    _missing_said(entry, prompt, files, [1])


@pytest.mark.asyncio
async def test_a_run_its_failed_turns_in_a_row_ended_with_no_trajectory_stored_is_judged_with_use_trajectory(
        monkeypatch, tmp_path):
    dead = Fail("ContextWindowExceededError", error_type="agent_error", error_code="psi.context_full")
    rig, ctx = await _run(monkeypatch, tmp_path, {1: dead, 2: dead, 3: dead})

    assert rig.record(ctx)["end_reason"] == "agent_turn_failed"
    assert not any(ctx.prompt_responses[0].target_agent_per_turn_trajectory_object_urls or [])
    entry, prompt, files = await _judged_with_trajectories(monkeypatch, ctx)

    _missing_said(entry, prompt, files, [1, 2, 3])
    assert "The run was ended after 3 of the assistant's turns failed in a row." in prompt


@pytest.mark.asyncio
async def test_a_run_that_went_on_after_its_failed_turns_with_no_trajectory_stored_is_judged_too(
        monkeypatch, tmp_path):
    """Its failed turns ended only their wakes, so the run ended at its wake cap, no error on its response: judged as
    any run with failed turns is, though it stored no trajectory."""
    crash = Fail("claude CLI exited with code 1")
    rig, ctx = await _run(monkeypatch, tmp_path, {1: crash, 2: crash}, max_wakes=2)

    assert rig.record(ctx)["end_reason"] == "max_wakes" and ctx.prompt_responses[0].error_type is None
    entry, prompt, files = await _judged_with_trajectories(monkeypatch, ctx)

    _missing_said(entry, prompt, files, [1, 2])


@pytest.mark.asyncio
async def test_a_run_that_failed_no_turn_and_stored_no_trajectory_is_still_refused(monkeypatch, tmp_path):
    """No failure explains the missing trajectories (an agent that keeps none, with use_trajectory set): refused, as
    rubrics_verifier refuses it, never judged without them."""
    _, ctx = await _run(monkeypatch, tmp_path, {})

    with pytest.raises(RuntimeError, match="No trajectory available for prompt_id='ask'"):
        await _judged_with_trajectories(monkeypatch, ctx)


@pytest.mark.parametrize("fails,recorded_before_failed_turns", [
    ({3: Fail("claude CLI exited with code 1")}, False),
    ({2: TimeoutError("no answer")}, False),
    ({2: TimeoutError("no answer")}, True),
], ids=["a failed turn the run went on from", "a turn agent-env gave up waiting on",
        "re-graded, recorded before failed_turns existed"])
@pytest.mark.asyncio
async def test_a_run_with_a_turn_that_ran_and_no_trajectory_stored_is_refused_though_another_turn_failed(
        monkeypatch, tmp_path, fails, recorded_before_failed_turns):
    """A turn that ran stores its trajectory: one with none lost it to something no failed turn explains (the agent's
    config, its trajectory extension), so the run is refused, to be redone, never judged with its every wake's tool
    calls missing."""
    rig, ctx = await _run(monkeypatch, tmp_path, fails)
    if recorded_before_failed_turns:
        record = rig.record(ctx)
        del record["failed_turns"], record["reached_scheduled_end"]
    assert not any(ctx.prompt_responses[0].target_agent_per_turn_trajectory_object_urls or [])

    with pytest.raises(RuntimeError, match="No trajectory available for prompt_id='ask'"):
        await _judged_with_trajectories(monkeypatch, ctx)


@pytest.mark.parametrize("failure,said", [
    (Fail("bad tool call", error_type="agent_error", error_code="psi.model"),
     "- error: its turn failed (psi.model); the wake ended there and the run went on"),
    (TimeoutError("no answer"), "- error: its turn failed (agent_turn_timeout); the run ended there"),
], ids=["the run went on", "agent-env gave up waiting"])
@pytest.mark.asyncio
async def test_the_index_says_once_that_a_wake_s_turn_failed(monkeypatch, tmp_path, failure, said):
    rig, ctx = await _run(monkeypatch, tmp_path, {2: failure})

    staged = stage_run(rig.timeline(ctx), {})

    [block] = [b for b in staged.files[INDEX_FILE].split("\n## ") if f"· {wake_file(2)} (" in b.split("\n")[0]]
    errors = [line for line in block.split("\n") if line.startswith("- error: its ")]
    assert len(errors) == 1 and errors[0].startswith(said), errors


@pytest.mark.asyncio
async def test_by_position_a_last_turn_agent_env_gave_up_waiting_on_is_a_turn_whose_trajectory_is_missing(
        monkeypatch, tmp_path):
    """A run that kept no timeline is staged one turn a wake from its prompt response, whose per-turn trajectories
    have none for a turn agent-env gave up waiting on: that turn, sent but never answered, is still staged, with the
    text it was sent and a line saying its trajectory is missing."""
    rig, ctx = await _run(monkeypatch, tmp_path, {2: TimeoutError("no answer")})
    del rig.record(ctx)["object_url"]
    [response] = ctx.prompt_responses
    response.target_agent_per_turn_trajectory_object_urls = ["s3://wakes/1.json"]
    response.agent_trajectory_object_url = "s3://wakes/1.json"
    assert len(response.source_agent_per_turn_prompt_parts) == 2

    entry, prompt, files = await _judged_with_trajectories(
        monkeypatch, ctx, {"s3://wakes/1.json": (RECORDED / "turn_claude_code.json").read_text()})

    assert entry["trajectory_staging"]["turns_by_position"] is True
    assert entry["trajectory_staging"]["wakes"] == 2 and entry["trajectory_staging"]["trajectories"] == 1
    _missing_said(entry, prompt, files, [2])
    [sent] = [line for line in _lines(files[wake_file(2)]) if line["event"] == "wake_input"]
    assert "update 1 from the venue" in sent["text"]  # wake 2, woken by the first alert
