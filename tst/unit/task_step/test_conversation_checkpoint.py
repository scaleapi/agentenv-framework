"""prompt_agent's turn checkpoints and the resume of a conversation from one (conversation_checkpoint.py): a run that
dies mid-conversation goes on from its last turn boundary with the same message, the agents' sessions, the user sim's
reads, the hooks' records and the usage so far, and its PromptResponse is the whole conversation."""

from __future__ import annotations

import importlib
import json
import textwrap

import pytest

from agent_env.artifact import FileArtifact
from agent_env.store import get_config
from agent_env.task_step.context import TaskStepContext
from agent_env.task_step.task_steps import conversation_checkpoint as cp
from agent_env.task_step.task_steps.prompt_agent import PromptAgentTaskStep
from tst.unit.task_step.test_prompt_agent_built_in_user_sim import PROMPT, _context, said
from tst.unit.task_step.test_prompt_agent_user_side import AGENT, USER, Peers, pattern_judge, text  # noqa: F401

pytestmark = pytest.mark.usefixtures("local_stores", "pattern_judge")

# A hook that keeps its state in its own records, as the milestone gates do: it counts the turns it saw, and its
# summary says how many; on its third turn it would say "gate passed" again only if it had lost its records.
_COUNTING_HOOK = """
async def post_turn(turn, params):
    seen = len(turn.records())
    turn.record({"seen_before": seen})
    turn.summarize({"turns_seen": seen + 1})
    return None
"""

# A2A failure the way a provider's rate limit ends an agent's turn.
_RATE_LIMITED = ("failed", [{"kind": "data", "data": {"error_type": "rate_limit", "error_message": "429 Too Many"}}])


_PEERS: Peers


class Sessions:
    """Stand-in for the agents' snapshot/v1: what was saved, and what was loaded where."""

    def __init__(self, monkeypatch) -> None:
        self.saved: list[tuple[str, str, str]] = []
        self.loaded: list[tuple[str, str]] = []
        monkeypatch.setattr(cp, "can_snapshot", lambda agent: agent is not None)

        async def save(agent, url, context_id, prefix_url):
            self.saved.append((agent.agent_name, context_id, prefix_url))
            return {"agent_name": agent.agent_name, "context_id": context_id, "prefix_url": prefix_url,
                    "files": ["trajectory", "workspace"]}

        async def load(agent, url, saved):
            self.loaded.append((agent.agent_name, saved["context_id"]))
            return saved["context_id"]

        monkeypatch.setattr(cp, "save_agent", save)
        monkeypatch.setattr(cp, "load_agent", load)


def _hooked_step(turns: int = 6) -> PromptAgentTaskStep:
    FileArtifact.put_bytes("counting-hook", description="counting", filename="hook.py",
                           content=textwrap.dedent(_COUNTING_HOOK).encode())
    return PromptAgentTaskStep(id="talk", version=None, prompt=PROMPT, prompt_id="talk-prompt", agent_name="solver",
                               user_agent_name="hannah",
                               poll_interval_seconds=0, max_conversation_turns=turns,
                               post_turn_hooks=[{"file_artifact_id": "counting-hook"}])


def _checkpoint(ctx: TaskStepContext) -> dict:
    return cp.read_json(ctx.metadata[cp.CHECKPOINTS_KEY]["talk"]["object_url"])


async def _dead_run(monkeypatch) -> tuple[TaskStepContext, Sessions]:
    """A run whose agent answers twice, then is rate limited on its third turn."""
    global _PEERS
    _PEERS = Peers(monkeypatch, {AGENT: [text("draft one"), text("draft two"), _RATE_LIMITED],
                        USER: [said("reply", "make it shorter", "D1"), said("reply", "add the dates")]})
    sessions = Sessions(monkeypatch)
    ctx = await _context(monkeypatch)
    ctx.metadata["user_overrides"] = {cp.CHECKPOINT_OVERRIDE: True, cp.INTERVAL_OVERRIDE: 0}
    with pytest.raises(RuntimeError, match="A2A task failed"):
        await _hooked_step().execute(ctx)
    return ctx, sessions


@pytest.mark.asyncio
async def test_a_checkpoint_is_written_at_each_turn_boundary_with_what_a_resume_needs(monkeypatch):
    ctx, sessions = await _dead_run(monkeypatch)

    conversation = ctx.metadata["a2a_conversations"]["talk"]
    # After turns 1 and 2: the agent's and the user sim's sessions, each under its context id in this conversation.
    assert [(name, cid) for name, cid, _ in sessions.saved] == [("solver", conversation), ("hannah", conversation)] * 2
    record = _checkpoint(ctx)
    assert record["format"] == cp.FORMAT and record["turn"] == 2 and record["step_id"] == "talk"
    assert record["state"]["next_parts"] == text("add the dates")
    assert record["state"]["source_agent_per_turn_prompt_parts"] == [None, text("make it shorter")]
    assert [h["answer"]["message"] for h in record["state"]["built_in_user_sim"]["history"]] == [
        "make it shorter", "add the dates"]
    saved_md = record["context"]["metadata"]
    assert [r["seen_before"] for r in saved_md["post_turn_hooks"]["talk"]] == [0, 1]
    assert [r["turn"] for r in saved_md["user_sim_reads"]["talk"]] == [1, 2]
    assert "litellm_api_key" not in json.dumps(saved_md.get("user_overrides"))


@pytest.mark.asyncio
async def test_a_resume_goes_on_at_the_next_turn_with_sessions_reads_hook_records_and_usage_kept(monkeypatch):
    dead, _ = await _dead_run(monkeypatch)
    record = _checkpoint(dead)
    conversation = dead.metadata["a2a_conversations"]["talk"]

    peers = _PEERS   # the same scripted agents now answer the fresh run's
    peers.replies = {AGENT: [text("draft three"), text("glad to help")], USER: [said("done", "perfect, thanks!")]}
    peers.raw.clear()
    sessions = Sessions(monkeypatch)
    ctx = await _context(monkeypatch)   # the fresh run's own deploys
    ctx.instance_id = "ti-2"
    ctx.metadata["user_overrides"] = {cp.INTERVAL_OVERRIDE: 0}
    ctx.metadata[cp.RESUME_KEY] = {"checkpoint_url": dead.metadata[cp.CHECKPOINTS_KEY]["talk"]["object_url"],
                                   "step_id": "talk", "turn": 2, "segment": 1, "env_changes": {}}

    result = await _hooked_step().execute(ctx)

    # Both sessions come back under the conversation's own context id before anything is sent.
    assert sessions.loaded == [("solver", conversation), ("hannah", conversation)]
    sent = [(url, body["params"]["message"]) for _, url, body, _ in peers.raw
            if body and body.get("method") == "message/send"]
    # The first message is the one the dead run was about to send, in the same session: no opening is sent again.
    assert sent[0] == (f"{AGENT}/a2a", {**sent[0][1], "parts": text("add the dates"), "contextId": conversation})
    assert [m["parts"] for url, m in sent if url == f"{AGENT}/a2a"] == [text("add the dates"), text("perfect, thanks!")]
    response = result.prompt_responses[-1]
    assert response.response == "glad to help" and response.error_type is None
    # The record is the whole conversation, in order.
    assert response.source_agent_per_turn_prompt_parts == [
        None, text("make it shorter"), text("add the dates"), text("perfect, thanks!")]
    assert response.a2a_context_id == conversation
    # The user sim's reads and the hook's records go on from the checkpoint's: the hook saw 0, 1, then 2 turns.
    assert [r["turn"] for r in ctx.metadata["user_sim_reads"]["talk"]] == [1, 2, 3]
    assert [r["seen_before"] for r in ctx.metadata["post_turn_hooks"]["talk"]] == [0, 1, 2, 3]
    assert ctx.metadata["post_turn_hook_summaries"]["talk"]["counting-hook"] == {"turns_seen": 4}
    # The usage before the checkpoint stays first in the step's record.
    prior = record["context"]["metadata"]["step_usage"]["talk"]
    assert prior and ctx.metadata["step_usage"]["talk"][:len(prior)] == [
        {**entry, "carried_from_checkpoint": True} for entry in prior]
    assert not any(e.get("carried_from_checkpoint") for e in ctx.metadata["step_usage"]["talk"][len(prior):])
    # The checkpoint it went on from is under its own instance too, so it can be resumed by its id before its first.
    assert cp.read_json(cp.latest_in("ti-2", "talk"))["turn"] in (2, 3)
    carried = get_config().get_object_store().object_url(f"{cp.run_prefix_key('ti-2', 'talk')}turn-0002/{cp.CHECKPOINT_FILE}")
    assert cp.read_json(carried)["carried_from"] == ctx.metadata[cp.RESUME_KEY]["checkpoint_url"]
    resumed = ctx.metadata[cp.RESUMED_KEY]["talk"]
    assert [(r["turn"], r["from_instance_id"], r["segment"]) for r in resumed] == [(2, "ti-1", 1)]
    # The resumed run checkpoints too, after turn 3, carrying its resume.
    again = _checkpoint(ctx)
    assert again["turn"] == 3 and again["segment"] == 1 and len(again["resumes"]) == 1


@pytest.mark.asyncio
async def test_without_snapshot_support_checkpoints_are_off_and_say_why(monkeypatch):
    Peers(monkeypatch, {AGENT: [text("draft one"), text("ok")], USER: [said("done", "thanks")]})
    monkeypatch.setattr(cp, "can_snapshot", lambda agent: agent is not None and agent.agent_name != "solver")
    ctx = await _context(monkeypatch)
    ctx.metadata["user_overrides"] = {cp.CHECKPOINT_OVERRIDE: True, cp.INTERVAL_OVERRIDE: 0}

    await _hooked_step().execute(ctx)

    assert ctx.metadata[cp.CHECKPOINTS_KEY]["talk"] == {"disabled": "no snapshot/v1 on ['solver']"}


@pytest.mark.asyncio
async def test_a_failed_checkpoint_never_fails_the_conversation(monkeypatch):
    Peers(monkeypatch, {AGENT: [text("draft one"), text("ok")], USER: [said("done", "thanks")]})
    Sessions(monkeypatch)

    async def broken(*args, **kwargs):
        raise RuntimeError("sandbox gone")

    monkeypatch.setattr(cp, "save_agent", broken)
    ctx = await _context(monkeypatch)
    ctx.metadata["user_overrides"] = {cp.CHECKPOINT_OVERRIDE: True, cp.INTERVAL_OVERRIDE: 0}

    result = await _hooked_step().execute(ctx)

    assert result.prompt_responses[-1].response == "ok"
    assert ctx.metadata[cp.CHECKPOINTS_KEY]["talk"]["last_error"]["turn"] == 1


@pytest.mark.asyncio
async def test_a_resume_of_another_step_or_past_the_last_turn_is_refused(monkeypatch):
    dead, _ = await _dead_run(monkeypatch)
    url = dead.metadata[cp.CHECKPOINTS_KEY]["talk"]["object_url"]
    ctx = await _context(monkeypatch)
    ctx.metadata[cp.RESUME_KEY] = {"checkpoint_url": url, "step_id": "talk"}
    with pytest.raises(Exception, match="has 2 turns"):
        await _hooked_step(turns=2).execute(ctx)


def test_checkpoints_are_on_by_override_then_step_and_always_in_a_resumed_run():
    ctx = TaskStepContext()
    assert not cp.enabled(ctx, None) and cp.enabled(ctx, True)
    ctx.metadata["user_overrides"] = {cp.CHECKPOINT_OVERRIDE: False}
    assert not cp.enabled(ctx, True)
    ctx.metadata[cp.RESUME_KEY] = {"step_id": "talk"}
    assert cp.enabled(ctx, False)


def test_only_the_steps_own_records_are_carried():
    saved = {"post_turn_hooks": {"talk": [1], "other": [2]}, "user_sim_reads": {"talk": [3]},
             "models": {"talk": "x"}, "step_usage": {"talk": []}, "clock_configurations": [{"env_id": "e"}],
             "user_side_notes": {"other": []}}
    fresh = {"post_turn_hooks": {"other": ["mine"]}, "models": {"talk": "fresh"}}

    carried = cp.carry_metadata(saved, fresh, "talk")

    assert sorted(carried) == ["post_turn_hooks", "user_sim_reads"]
    assert fresh == {"post_turn_hooks": {"other": ["mine"], "talk": [1]}, "user_sim_reads": {"talk": [3]},
                     "models": {"talk": "fresh"}}


def test_the_latest_checkpoint_is_found_from_a_context_json_a_folder_an_instance_id_or_a_url(tmp_path):
    store = get_config().get_object_store()
    urls = {turn: store.put(f"{cp.run_prefix_key('ti-9', 'talk')}turn-{turn:04d}/{cp.CHECKPOINT_FILE}", b"{}")
            for turn in (1, 2, 10)}
    assert cp.resolve("ti-9") == urls[10] == cp.latest_in("ti-9", "talk")
    assert cp.resolve(urls[2]) == urls[2]
    assert cp.resolve(store.object_url(cp.run_prefix_key("ti-9", "talk"))) == urls[10]
    context = {"instance_id": "ti-9", "metadata": {cp.CHECKPOINTS_KEY: {"talk": {"turn": 2, "object_url": urls[2]}}},
               "prompt_responses": []}
    (tmp_path / "task_1.json").write_text(json.dumps(context))
    assert cp.resolve(str(tmp_path / "task_1.json")) == urls[2]
    assert cp.resolve(str(tmp_path)) == urls[2]
    del context["metadata"][cp.CHECKPOINTS_KEY]
    (tmp_path / "task_1.json").write_text(json.dumps(context))
    assert cp.resolve(str(tmp_path)) == urls[10]
    (tmp_path / "empty").mkdir()
    with pytest.raises(cp.CheckpointNotFound, match="instance id"):
        cp.resolve(str(tmp_path / "empty"))
    with pytest.raises(cp.CheckpointNotFound):
        cp.resolve("ti-none")


def test_a_resumed_runs_env_changes_start_with_the_changes_before_its_checkpoint():
    metadata = {cp.RESUME_KEY: {"segment": 2, "env_changes": {
        "py9@deploy": [{"object_url": "a", "segment": 0}, {"object_url": "b", "segment": 1}],
        "other@deploy": [{"object_url": "c", "segment": 0}]}}}
    assert [f["object_url"] for f in cp.joined_changes(metadata, "py9")] == ["a", "b"]
    assert cp.joined_changes({}, "py9") == [] and cp.segment_of(metadata) == 2 and cp.segment_of({}) == 0


def test_the_clock_rate_comes_from_the_clock_state_else_the_runs_sync():
    class Deployed:
        env_id = "py9"
        metadata = {"deploy_step_id": "deploy"}

    ctx = TaskStepContext()
    assert cp.clock_rate(ctx, Deployed(), {"virtual_seconds_per_real_second": 60}) == 60
    ctx.metadata["clock_configurations"] = [{"env_id": "py9", "deploy_step_id": "deploy",
                                             "virtual_seconds_per_real_second": 2}]
    assert cp.clock_rate(ctx, Deployed(), {"virtual_time": "2023-04-12T15:00:00Z"}) == 2
    assert cp.clock_rate(TaskStepContext(), Deployed(), {}) == 1.0


def test_exports_compare_equal_whatever_order_their_rows_and_zip_members_are_in():
    import io
    import zipfile

    def zipped(members: dict) -> bytes:
        buffer = io.BytesIO()
        with zipfile.ZipFile(buffer, "w") as z:
            for name, data in members.items():
                z.writestr(name, data)
        return buffer.getvalue()

    rows = [{"id": 1, "title": "alpha"}, {"id": 2, "title": "beta"}]
    same = zipped({"docs.json": json.dumps({"docs": rows}), "meta.json": "{}"})
    reordered = zipped({"meta.json": "{}", "docs.json": json.dumps({"docs": rows[::-1]})})
    assert cp._data_difference("gdocs.zip", same, reordered) is None
    changed = zipped({"docs.json": json.dumps({"docs": [rows[0], {"id": 2, "title": "gamma"}]}), "meta.json": "{}"})
    assert "beta" in cp._data_difference("gdocs.zip", same, changed)
    assert cp._data_difference("x.json", b'{"a": [1]}', b'{"a": [1, 2]}') == "/a: 1 vs 2 rows"


def _stored_checkpoint(**record) -> str:
    body = {"format": cp.FORMAT, "task_id": "t", "task_version": 3, "step_id": "talk", "turn": 2, "segment": 0,
            "instance_id": "ti-1", "agent_model": "claude-haiku-4-5", "env_changes_segments": {"py9": []},
            "context": {"metadata": {"user_overrides": {"user_model": "sim-a", "judge_model": "j"},
                                     "seed": {"name": "s"}}}, **record}
    return get_config().get_object_store().put("cp/turn-0002/checkpoint.json", json.dumps(body).encode(),
                                               allow_overwrite=True)


def test_task_run_resumes_with_the_checkpoints_version_model_overrides_and_seed_and_refuses_others():
    import click

    run_cli = importlib.import_module("agent_env.cli.task.run")

    url = _stored_checkpoint()
    got = run_cli._checkpoint_to_resume(url, "t", None, None)
    assert (got["task_version"], got["agent_model"], got["seed"]) == (3, "claude-haiku-4-5", {"name": "s"})
    assert got["user_overrides"] == {"user_model": "sim-a", "judge_model": "j"}
    assert got["resume"] == {"checkpoint_url": url, "step_id": "talk", "turn": 2, "from_instance_id": "ti-1",
                             "segment": 1, "env_changes": {"py9": []}}
    for args, why in ((("other", None, None), "task 't'"), (("t", 4, None), "version 3"),
                      (("t", None, "claude-opus-5-5"), "solver ran")):
        with pytest.raises(click.ClickException, match=why):
            run_cli._checkpoint_to_resume(url, *args)
    with pytest.raises(click.ClickException, match="user sim ran"):
        run_cli._check_resumed_models(got, {"user_model": "sim-b"})
    run_cli._check_resumed_models(got, {"user_model": "sim-a"})


def test_task_run_refuses_to_resume_a_conversation_after_another_one():
    import click

    run_cli = importlib.import_module("agent_env.cli.task.run")

    class Step:
        def __init__(self, id, type):
            self.id, self.type = id, type

    class Task:
        id, version = "t", 1
        steps = [Step("env", "deploy_env"), Step("first", "prompt_agent"), Step("talk", "prompt_agent")]

    with pytest.raises(click.ClickException, match="follows prompting step"):
        run_cli._check_resumable(Task(), "talk")
    with pytest.raises(click.ClickException, match="no step"):
        run_cli._check_resumable(Task(), "gone")
    run_cli._check_resumable(Task(), "first")


@pytest.mark.asyncio
async def test_a_checkpoint_interval_skips_boundaries_too_soon_after_the_last_checkpoint(monkeypatch):
    Peers(monkeypatch, {AGENT: [text("one"), text("two"), text("three")],
                        USER: [said("reply", "again"), said("done", "thanks")]})
    sessions = Sessions(monkeypatch)
    ctx = await _context(monkeypatch)
    ctx.metadata["user_overrides"] = {cp.CHECKPOINT_OVERRIDE: True, cp.INTERVAL_OVERRIDE: 3600}

    await _hooked_step().execute(ctx)

    assert sessions.saved == []   # every boundary came within the hour since the conversation started
    assert cp.CHECKPOINTS_KEY not in ctx.metadata


def test_exports_compare_equal_without_folder_entries_or_keys_that_hold_nothing():
    import io
    import zipfile

    def zipped(members: dict) -> bytes:
        buffer = io.BytesIO()
        with zipfile.ZipFile(buffer, "w") as z:
            for name, data in members.items():
                z.writestr(name, data)
        return buffer.getvalue()

    plain = zipped({"root/a.txt": "x", "data.json": json.dumps({"rows": [1], "groups": []})})
    foldered = zipped({"root/": "", "root/a.txt": "x", "data.json": json.dumps({"rows": [1]})})
    assert cp._data_difference("svc.zip", plain, foldered) is None
    assert cp._data_difference("svc.zip", plain, zipped({"root/a.txt": "y", "data.json": "{}"})) is not None
