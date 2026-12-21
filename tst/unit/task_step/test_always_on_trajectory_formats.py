"""always_on prescribes the run's formats to the agent it prompts, once, before its first wake, and reads each turn's
trajectory as prompt_agent does: a run that prescribes atif/1 to an agent that offers it has each wake's and nudge's
atif/1 copy as its trajectory, read off the turn's path and filled in when the run ends, and every turn records what its
url holds."""

import asyncio

import pytest
from agentenv_protocol.a2a_agent import TRAJECTORY_V1

from agent_env.task_step.context import AtifRecord, PromptResponse
from agent_env.task_step.snapshot_utils import atif_copies
from agent_env.task_step.task_steps import always_on as ao
from agent_env.task_step.task_steps import prompt_agent as pa
from agent_env.task_step.task_steps.prompt_agent import StoredTrajectory
from tst.unit.task_step.always_on_harness import SOLVER, Rig
from tst.unit.task_step.test_prompt_agent_built_in_user_sim import _opened_once_both_wait

pytestmark = pytest.mark.usefixtures("local_stores")

DOCUMENT = "file:///store/atif/instance_id=ti-1/solver/conversation.json"
SIM_DOCUMENT = "file:///store/atif/instance_id=ti-1/user-sim/conversation.json"
TRAJECTORY = {"uri": TRAJECTORY_V1.uri, "params": {
    "formats": ["shots/1", "atif/1"], "native": "shots/1", "default": "shots/1",
    "methods": {"get": {"endpoint": "/ext/trajectory"}}}}
NATIVE_ONLY = {"uri": TRAJECTORY_V1.uri, "params": {
    "formats": ["shots/1"], "native": "shots/1", "default": "shots/1", "methods": {"get": {"endpoint": "/ext/trajectory"}}}}


def _quiet(n, texts, rig):
    rig.quiet()
    return ""


def _nudged(n, texts, rig):
    """The wake closes with text and neither messages nor stays quiet, so a nudge turn follows, in which it is quiet."""
    if n == 1:
        return "All set."
    rig.quiet()
    return ""


def _offering(rig: Rig, prescribed: bool, extension: dict = TRAJECTORY, *, user_sim: dict | None = None):
    """A run whose solver's card offers ``extension``'s formats (atif/1 beside its native one, by default), and whose
    user sim's offers ``user_sim``'s when given, prescribing atif/1 or not."""
    context = rig.context()
    solver = next(agent for agent in context.deployed_agents if agent.agent_name == "solver")
    solver.a2a_card = {"capabilities": {"extensions": [extension]}}
    if user_sim is not None:
        sim = next(agent for agent in context.deployed_agents if agent.agent_name == "user-sim")
        sim.a2a_card = {"capabilities": {"extensions": [user_sim]}}
    if prescribed:
        context.metadata["user_overrides"] = {"trajectory_formats": ["atif/1"]}
    return context


def _reads(monkeypatch, *, copy_seconds: float = 0.0, gate: asyncio.Event | None = None) -> dict[str, list]:
    """Native reads, by task and with their folders, and atif/1 copies, by task: each native read stored under its task,
    each copy a valid record of its agent's one conversation document, taking ``copy_seconds`` once ``gate`` is set."""
    seen: dict[str, list] = {"native": [], "folders": [], "copies": [], "cancelled": []}

    async def native(a2a_url, extension, task_id, prefix, name, **kwargs):
        seen["native"].append(task_id)
        seen["folders"].append((task_id, prefix))
        return StoredTrajectory(f"file:///store/native-{task_id}.json", "shots/1")

    async def stored(self, task_id, name):
        try:
            if gate is not None:
                await gate.wait()
            await asyncio.sleep(copy_seconds)
        except asyncio.CancelledError:
            seen["cancelled"].append(task_id)
            raise
        seen["copies"].append(task_id)
        url = f"file:///store/atif/instance_id=ti-1/{self._agent.agent_name}/conversation.json"
        return AtifRecord(url=url, task_id=task_id, through_step=len(seen["copies"]) * 3, status="valid", rules=[],
                          reason=None, validator_version="v", adapter_version="a", aux_url=None, turn_context_url=None)

    monkeypatch.setattr(ao, "fetch_native_trajectory", native)
    monkeypatch.setattr(pa, "fetch_native_trajectory", native)
    monkeypatch.setattr(atif_copies.AtifCopies, "_stored", stored)
    return seen


@pytest.mark.asyncio
@pytest.mark.parametrize("formats", [["atif/1"], None])
async def test_always_on_prescribes_the_runs_formats_to_its_agent_and_its_user_sim_before_its_first_wake(monkeypatch,
                                                                                                        tmp_path,
                                                                                                        formats):
    happened: list[tuple] = []

    async def prescribe(context, step_id, agent, a2a_url, *, formats=None):
        happened.append(("prescribe", step_id, agent.agent_name, a2a_url, formats))

    def agent(n, texts, rig):
        happened.append(("wake", n))
        rig.quiet()
        return ""

    monkeypatch.setattr(ao, "prescribe_formats", prescribe)
    rig = Rig(monkeypatch, tmp_path, agent=agent)
    await rig.arm()
    context = rig.context()
    if formats is not None:
        context.metadata["user_overrides"] = {"trajectory_formats": formats}

    await rig.run(rig.step(), context)

    assert happened[:2] == [("prescribe", "week", "solver", SOLVER, None),
                            ("prescribe", "week/user_sim", "user-sim", "http://user-sim.test", None)]
    assert [event for event in happened if event[0] == "prescribe"] == happened[:2]
    assert happened[2][0] == "wake"


@pytest.mark.asyncio
async def test_a_prescribed_runs_turns_are_their_atif_copies_each_named_in_the_timeline(monkeypatch, tmp_path):
    seen = _reads(monkeypatch)
    rig = Rig(monkeypatch, tmp_path, agent=_nudged)
    await rig.arm()
    context = await rig.run(rig.step(max_wakes=2), _offering(rig, prescribed=True))

    [response] = context.prompt_responses
    records = response.target_agent_per_turn_trajectories
    assert seen["native"] == [] and len(seen["copies"]) == len(records) >= 2
    assert response.target_agent_per_turn_trajectory_object_urls == [DOCUMENT] * len(records)
    assert [(r["format"], r["atif"]["status"], r["atif"]["task_id"]) for r in records] == [
        ("atif/1", "valid", task_id) for task_id in seen["copies"]]
    ends = [e for e in rig.stored(context)["timeline"] if e["event"] in ("agent_turn_end", "nudge") and "state" in e]
    assert [e["event"] for e in ends] == ["agent_turn_end", "nudge"]
    assert [(e["turn"], e["trajectory_format"], e["trajectory_url"]) for e in ends] == [
        (n, "atif/1", DOCUMENT) for n in range(len(records))]


@pytest.mark.asyncio
async def test_a_wake_goes_on_while_its_copy_is_read_and_each_copy_fills_its_turn_when_the_run_ends(monkeypatch,
                                                                                                    tmp_path):
    gate = asyncio.Event()
    seen = _reads(monkeypatch, gate=gate)
    monkeypatch.setattr(ao, "TRAJECTORY_FETCH_SECONDS", 5)

    def agent(n, texts, rig):
        """The wake closes with text, so a nudge follows; the wake's copy is held until the nudge runs."""
        if n == 1:
            return "All set."
        gate.set()
        rig.quiet()
        return ""

    rig = Rig(monkeypatch, tmp_path, agent=agent)
    await rig.arm()
    context = await rig.run(rig.step(max_wakes=2), _offering(rig, prescribed=True))

    [response] = context.prompt_responses
    records = response.target_agent_per_turn_trajectories
    assert len(seen["copies"]) == len(records) == 2
    assert [r["atif"]["status"] for r in records] == ["valid", "valid"]
    assert response.target_agent_per_turn_trajectory_object_urls == [DOCUMENT, DOCUMENT]
    ends = [e for e in rig.stored(context)["timeline"] if e["event"] in ("agent_turn_end", "nudge") and "state" in e]
    assert [(e["turn"], e["trajectory_format"], e["trajectory_url"]) for e in ends] == [
        (0, "atif/1", DOCUMENT), (1, "atif/1", DOCUMENT)]


@pytest.mark.asyncio
async def test_a_step_whose_end_fails_before_it_joins_its_copies_cancels_them(monkeypatch, tmp_path):
    seen = _reads(monkeypatch, gate=asyncio.Event())
    finish = ao._Run.finish

    async def failing(run):
        """The run's end, once its copy is held reading, failing at its first clock read."""
        async def clock_read_fails():
            raise RuntimeError("the clock read failed")
        await asyncio.sleep(0.05)
        run.now = clock_read_fails
        await finish(run)

    monkeypatch.setattr(ao._Run, "finish", failing)
    rig = Rig(monkeypatch, tmp_path, agent=_quiet)
    await rig.arm()
    with pytest.raises(RuntimeError, match="clock read failed"):
        await rig.run(rig.step(max_wakes=1), _offering(rig, prescribed=True))
    await asyncio.sleep(0)
    assert len(seen["cancelled"]) == 1 and seen["copies"] == []


@pytest.mark.asyncio
async def test_a_copy_still_going_a_fetch_cap_after_the_run_ends_is_unavailable_with_no_url(monkeypatch, tmp_path):
    _reads(monkeypatch, copy_seconds=5)
    monkeypatch.setattr(ao, "TRAJECTORY_FETCH_SECONDS", 0.05)
    rig = Rig(monkeypatch, tmp_path, agent=_quiet)
    await rig.arm()
    context = await rig.run(rig.step(max_wakes=1), _offering(rig, prescribed=True))

    [response] = context.prompt_responses
    assert response.target_agent_per_turn_trajectory_object_urls == [None]
    [record] = response.target_agent_per_turn_trajectories
    assert (record["format"], record["atif"]["status"], record["atif"]["reason"]) == (None, "unavailable", "timeout")


@pytest.mark.asyncio
async def test_a_run_prescribing_atif_to_an_agent_offering_only_native_reads_native_and_names_no_turn(monkeypatch,
                                                                                                      tmp_path):
    seen = _reads(monkeypatch)
    rig = Rig(monkeypatch, tmp_path, agent=_nudged)
    await rig.arm()
    context = await rig.run(rig.step(max_wakes=2), _offering(rig, prescribed=True, extension=NATIVE_ONLY))

    [response] = context.prompt_responses
    assert response.error_type is None
    assert seen["copies"] == [] and len(seen["native"]) == 2
    assert response.target_agent_per_turn_trajectory_object_urls == [
        f"file:///store/native-{task_id}.json" for task_id in seen["native"]]
    assert [(r["format"], r["atif"]["status"], r["atif"]["reason"])
            for r in response.target_agent_per_turn_trajectories] == [
        ("shots/1", "unavailable", "format_not_offered")] * 2
    ends = [e for e in rig.stored(context)["timeline"] if e["event"] in ("agent_turn_end", "nudge")]
    assert ends and all("turn" not in e and "trajectory_format" not in e for e in ends)


@pytest.mark.asyncio
async def test_a_run_that_prescribes_nothing_reads_native_and_names_no_turn_in_the_timeline(monkeypatch, tmp_path):
    seen = _reads(monkeypatch)
    rig = Rig(monkeypatch, tmp_path, agent=_nudged)
    await rig.arm()
    context = await rig.run(rig.step(max_wakes=2), _offering(rig, prescribed=False))

    [response] = context.prompt_responses
    assert seen["copies"] == [] and seen["native"]
    assert response.target_agent_per_turn_trajectory_object_urls == [
        f"file:///store/native-{task_id}.json" for task_id in seen["native"]]
    assert [{k: r[k] for k in ("format", "atif")} for r in response.target_agent_per_turn_trajectories] == [
        {"format": "shots/1", "atif": None}] * len(seen["native"])
    ends = [e for e in rig.stored(context)["timeline"] if e["event"] in ("agent_turn_end", "nudge")]
    assert ends and all("turn" not in e and "trajectory_format" not in e for e in ends)


@pytest.mark.asyncio
async def test_the_prompt_response_holds_every_wakes_trajectory_in_wake_order_not_only_the_last(monkeypatch, tmp_path):
    """agent_trajectory_object_url is the last wake's alone; every wake's is on the prompt response too, in wake order,
    under both stored keys, so a reader of the stored run reads them all without the timeline."""
    seen = _reads(monkeypatch)
    rig = Rig(monkeypatch, tmp_path, agent=_quiet)
    await rig.arm()
    for day in (10, 11):
        rig.triggers(rig.notify_at(f"alert-{day}", f"2026-11-{day}T14:00:00Z", "Sam: any news?"))
    context = await rig.run(rig.step(max_wakes=3), _offering(rig, prescribed=False, extension=NATIVE_ONLY))

    [response] = context.prompt_responses
    wakes = [f"file:///store/native-{task_id}.json" for task_id in seen["native"]]
    assert len(wakes) == len(set(wakes)) == 3
    assert response.target_agent_per_turn_trajectory_object_urls == wakes
    assert response.agent_trajectory_object_url == wakes[-1]
    assert [url for _, url in response.distinct_trajectory_object_urls()] == wakes
    ends = [e["trajectory_url"] for e in rig.stored(context)["timeline"] if e["event"] == "agent_turn_end"]
    assert ends == wakes
    stored = response.to_dict()
    assert stored["target_agent_per_turn_trajectory_s3_uris"] == stored[
        "target_agent_per_turn_trajectory_object_urls"] == wakes
    assert stored["agent_trajectory_s3_uri"] == wakes[-1]
    legacy_only = {k: v for k, v in stored.items() if not k.endswith(("_object_url", "_object_urls"))}
    assert [url for _, url in PromptResponse.from_dict(legacy_only).distinct_trajectory_object_urls()] == wakes


@pytest.mark.asyncio
async def test_each_turn_says_which_wake_it_is_and_a_nudge_is_marked_so_turn_k_is_not_read_as_wake_k(monkeypatch,
                                                                                                       tmp_path):
    """The per-turn lists hold a wake's nudge turn beside the wakes, so the second turn here is wake 1's nudge, not
    wake 2: each turn's record names its wake, and marks a nudge, through a stored round trip."""
    _reads(monkeypatch)
    rig = Rig(monkeypatch, tmp_path, agent=_nudged)
    await rig.arm()
    rig.triggers(rig.notify_at("alert-10", "2026-11-10T14:00:00Z", "Sam: any news?"))
    context = await rig.run(rig.step(max_wakes=2), _offering(rig, prescribed=False))

    [response] = context.prompt_responses
    turns = [(r["wake"], r["nudge"]) for r in response.target_agent_per_turn_trajectories]
    assert turns == [(1, False), (1, True), (2, False)]
    assert len(response.target_agent_per_turn_trajectory_object_urls) == 3
    stored = PromptResponse.from_dict(response.to_dict()).target_agent_per_turn_trajectories
    assert [(r["wake"], r["nudge"]) for r in stored] == turns


class _AskingPlugin:
    """A user sim that asks its agent once per read and answers what it says."""

    @staticmethod
    def setup(version, person):
        return {"system_prompt": "you are Linda", "output_format": None}

    @staticmethod
    async def answer(version, person, history, read, ask):
        got = await ask(f"read at {read['time']}")
        return {**(got["structured"] or {}), "raw": got["text"]}


def _asks_then_quiet(n, texts, rig):
    rig.message("blue or green?") if n == 1 else rig.quiet()
    return ""


def _asking_rig(monkeypatch, tmp_path, agent=_asks_then_quiet) -> Rig:
    return Rig(monkeypatch, tmp_path, agent=agent, plugin=_AskingPlugin,
               user_texts=['{"outcome": "reply", "message": "blue"}'])


def _sim_reads(rig: Rig, context) -> list[dict]:
    return [e for e in rig.timeline(context) if e["event"] == "user_sim_read"]


@pytest.mark.asyncio
async def test_a_prescribed_runs_user_sim_calls_are_their_atif_copies_each_named_in_its_read(monkeypatch, tmp_path):
    seen = _reads(monkeypatch)
    rig = _asking_rig(monkeypatch, tmp_path)
    await rig.arm()
    context = await rig.run(rig.step(), _offering(rig, prescribed=True, user_sim=TRAJECTORY))

    [read] = _sim_reads(rig, context)
    [record] = read["user_sim_trajectories"]
    assert read["user_sim_trajectory_urls"] == [SIM_DOCUMENT]
    assert (record["format"], record["atif"]["status"], record["atif"]["task_id"]) == ("atif/1", "valid", "user-1")
    assert "user-1" in seen["copies"] and not any(task_id.startswith("user-") for task_id in seen["native"])
    assert context.metadata["trajectory_formats"]["week/user_sim"]["agent"] == "user-sim"


@pytest.mark.asyncio
@pytest.mark.parametrize(("user_sim", "prescribed", "atif"), [
    (NATIVE_ONLY, True, ("unavailable", "format_not_offered")), (TRAJECTORY, False, None), (None, False, None)],
    ids=["not_offered", "not_prescribed", "no_extension"])
async def test_a_user_sim_call_whose_copy_isn_t_had_keeps_its_native_trajectory(monkeypatch, tmp_path, user_sim,
                                                                                prescribed, atif):
    seen = _reads(monkeypatch)
    rig = _asking_rig(monkeypatch, tmp_path)
    await rig.arm()
    context = await rig.run(rig.step(), _offering(rig, prescribed=prescribed, user_sim=user_sim))

    [read] = _sim_reads(rig, context)
    [record] = read["user_sim_trajectories"]
    assert not any(task_id.startswith("user-") for task_id in seen["copies"])
    if user_sim is None:  # an agent that serves no trajectory has none to read
        assert read["user_sim_trajectory_urls"] == [None] and "user-1" not in seen["native"]
    else:
        assert read["user_sim_trajectory_urls"] == ["file:///store/native-user-1.json"]
        assert dict(seen["folders"])["user-1"].endswith("/prompt_agent_trajectories/prompt_id=ask/user_sim/")
    assert record["format"] == (None if user_sim is None else "shots/1")
    assert (record["atif"] and (record["atif"]["status"], record["atif"]["reason"])) == atif


@pytest.mark.asyncio
@pytest.mark.parametrize("given", ["s3://bucket/runs/week", "s3://bucket/runs/week/"], ids=["no_slash", "slash"])
async def test_a_given_trajectory_prefix_keeps_the_user_sim_s_trajectories_in_its_user_sim_folder(monkeypatch, tmp_path,
                                                                                                  given):
    seen = _reads(monkeypatch)
    rig = _asking_rig(monkeypatch, tmp_path)
    await rig.arm()
    await rig.run(rig.step(trajectory_output_prefix=given), _offering(rig, prescribed=False, user_sim=NATIVE_ONLY))

    assert dict(seen["folders"])["user-1"] == "s3://bucket/runs/week/user_sim/"


@pytest.mark.asyncio
async def test_the_agent_s_next_wake_doesn_t_wait_for_the_user_sim_s_copy(monkeypatch, tmp_path):
    gate = asyncio.Event()
    seen = _reads(monkeypatch, gate=gate)
    monkeypatch.setattr(ao, "TRAJECTORY_FETCH_SECONDS", 5)

    def agent(n, texts, rig):
        """The user sim's copy of its read is held until the agent's next wake, which brings her answer."""
        if n == 1:
            rig.message("blue or green?")
        else:
            gate.set()
            rig.quiet()
        return ""

    rig = _asking_rig(monkeypatch, tmp_path, agent=agent)
    await rig.arm()
    context = await asyncio.wait_for(
        rig.run(rig.step(), _offering(rig, prescribed=True, user_sim=TRAJECTORY)), 20)

    assert rig.sent[1] and any("blue" in text for text in rig.sent[1])
    [read] = _sim_reads(rig, context)
    assert read["user_sim_trajectory_urls"] == [SIM_DOCUMENT] and "user-1" in seen["copies"]


@pytest.mark.asyncio
async def test_a_user_sim_copy_still_going_when_the_run_is_stopped_before_it_settles_is_cancelled(monkeypatch,
                                                                                                   tmp_path):
    seen = _reads(monkeypatch, gate=asyncio.Event())  # never set: every copy is still going

    async def stopped(self):  # a second stop, landing in the run's end before its copies are settled
        raise asyncio.CancelledError

    monkeypatch.setattr(ao._Run, "_pending_at_end", stopped)
    rig = _asking_rig(monkeypatch, tmp_path)
    await rig.arm()

    with pytest.raises(asyncio.CancelledError):
        await rig.run(rig.step(), _offering(rig, prescribed=True, user_sim=TRAJECTORY))
    for _ in range(3):
        await asyncio.sleep(0)

    assert "user-1" in seen["cancelled"] and "user-1" not in seen["copies"]


@pytest.mark.asyncio
async def test_the_agent_s_and_the_user_sim_s_copies_still_going_when_the_run_ends_are_waited_on_side_by_side(
        monkeypatch, tmp_path):
    gate = asyncio.Event()
    seen = _reads(monkeypatch, gate=gate)
    monkeypatch.setattr(ao, "TRAJECTORY_FETCH_SECONDS", 5)
    joining, waiting = atif_copies.AtifCopies.join, set()

    async def join(self, timeout=None):
        waiting.add(self._agent.agent_name)
        return await joining(self, timeout)

    monkeypatch.setattr(atif_copies.AtifCopies, "join", join)
    rig = _asking_rig(monkeypatch, tmp_path)
    await rig.arm()
    opener = asyncio.create_task(_opened_once_both_wait(gate, waiting, {"solver", "user-sim"}))

    context = await asyncio.wait_for(rig.run(rig.step(), _offering(rig, prescribed=True, user_sim=TRAJECTORY)), 20)

    assert await opener == {"solver", "user-sim"}
    [read] = _sim_reads(rig, context)
    assert read["user_sim_trajectory_urls"] == [SIM_DOCUMENT] and "user-1" in seen["copies"]
