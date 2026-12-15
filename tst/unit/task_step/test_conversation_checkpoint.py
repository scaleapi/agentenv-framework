"""prompt_agent's turn checkpoints and the resume of a conversation from one (conversation_checkpoint.py): a run that
dies mid-conversation goes on from its last turn boundary with the same message, the agents' sessions, the user sim's
reads, the hooks' records and the usage so far, and its PromptResponse is the whole conversation; whatever a resume
can't put back as it was, it refuses."""

from __future__ import annotations

import copy
import importlib
import io
import json
import tarfile
import textwrap
import zipfile
from types import SimpleNamespace

import click
import httpx
import pytest

from agent_env.a2a_agent import conversation_store
from agent_env.artifact import EnvironmentArtifact, EnvironmentUniverseArtifact, FileArtifact
from agent_env.entity.pins import Read, recording
from agent_env.entity.refs import EntityKind
from agent_env.env import legacy_protocol
from agent_env.env.env import Env
from agent_env.env.legacy_protocol import BackingServer
from agent_env.store import get_config
from agent_env.task_step.context import DeployedAgent, StepContextError, TaskStepContext
from agent_env.task_step.task_steps import conversation_checkpoint as cp
from agent_env.task_step.task_steps.agent.deploy_user_sim_agent import USER_SIMS_KEY
from agent_env.task_step.task_steps import prompt_agent as prompt_agent_module
from agent_env.task_step.task_steps.prompt_agent import PromptAgentTaskStep
from agent_env.task_step.snapshot_utils.atif_copies import AtifCopies
from agent_env.task_step.task_steps.snapshot_env import EnvSnapshotResult, SnapshotEnvTaskStep
from tst.unit.task_step.test_prompt_agent_built_in_user_sim import _CONFIG_CARD, PROMPT, _context, said
from tst.unit.task_step.test_prompt_agent_user_side import AGENT, USER, Peers, pattern_judge, text  # noqa: F401

run_cli = importlib.import_module("agent_env.cli.task.run")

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
    """Stand-in for the agents' snapshot/v1, keeping each agent's session as a wrapper does: a transcript naming its
    session id and a workspace, which a save writes to the store and a load restores under a session id of its own,
    moving the files named by the old one (``renames``, as the claude-code wrapper does). ``after_load`` changes a
    restored session, as a restore that went wrong would."""

    def __init__(self, monkeypatch, renames: bool = True, after_load=None) -> None:
        self.saved: list[tuple[str, str, str]] = []
        self.loaded: list[tuple[str, str]] = []
        self.sessions: dict[str, dict] = {}
        self.renames, self.after_load = renames, after_load
        monkeypatch.setattr(cp, "can_snapshot", lambda agent: agent is not None)

        async def save(agent, url, context_id, prefix_url):
            self.saved.append((agent.agent_name, context_id, prefix_url))
            session = self.sessions.setdefault(agent.agent_name, self._new(agent.agent_name))
            session["lines"].append({"sessionId": session["sid"], "type": "assistant", "n": len(session["lines"])})
            store = get_config().get_object_store_at(prefix_url)
            base = store.get_object_key(prefix_url.rstrip("/")) + "/"
            store.put(base + "trajectory", "".join(json.dumps(line) + "\n" for line in session["lines"]).encode(),
                      allow_overwrite=True)
            store.put(base + "workspace", _tarred(session["files"]), allow_overwrite=True)
            return {"agent_name": agent.agent_name, "context_id": context_id, "prefix_url": prefix_url,
                    "files": ["trajectory", "workspace"]}

        async def load(agent, url, saved, context_id=None):
            self.loaded.append((agent.agent_name, context_id or saved["context_id"]))
            store = get_config().get_object_store_at(saved["prefix_url"])
            base = saved["prefix_url"].rstrip("/") + "/"
            lines = [json.loads(line) for line in store.get(base + "trajectory").splitlines()]
            old, new = lines[0]["sessionId"], f"sid-{agent.agent_name}-restored-{len(self.loaded)}"
            files = _untarred(store.get(base + "workspace"))
            if self.renames:
                files = {path.replace(old, new): data for path, data in files.items()}
            # The last record is the save's own; a save appends one, as a turn's records are the transcript's.
            self.sessions[agent.agent_name] = {"sid": new, "files": files,
                                               "lines": [{**line, "sessionId": new} for line in lines[:-1]]}
            if self.after_load is not None:
                self.after_load(self.sessions[agent.agent_name])
            return context_id or saved["context_id"]

        monkeypatch.setattr(cp, "save_agent", save)
        monkeypatch.setattr(cp, "load_agent", load)

    @staticmethod
    def _new(name: str) -> dict:
        sid = f"sid-{name}"
        return {"sid": sid, "lines": [], "files": {"notes/plan.txt": b"alpha\n", f".claude/tasks/{sid}/1.json": b'{"todo": 1}'}}


def _tarred(files: dict) -> bytes:
    buffer = io.BytesIO()
    with tarfile.open(fileobj=buffer, mode="w:gz") as tar:
        for path, data in sorted(files.items()):
            info = tarfile.TarInfo(path)
            info.size, info.mode = len(data), 0o644
            tar.addfile(info, io.BytesIO(data))
    return buffer.getvalue()


def _untarred(data: bytes) -> dict:
    with tarfile.open(fileobj=io.BytesIO(data), mode="r:gz") as tar:
        return {info.name: tar.extractfile(info).read() for info in tar if info.isfile()}


def _hooked_step(turns: int = 6, model: str | None = None) -> PromptAgentTaskStep:
    FileArtifact.put_bytes("counting-hook", description="counting", filename="hook.py",
                           content=textwrap.dedent(_COUNTING_HOOK).encode())
    return PromptAgentTaskStep(id="talk", version=None, prompt=PROMPT, prompt_id="talk-prompt", agent_name="solver",
                               user_agent_name="hannah", model=model,
                               poll_interval_seconds=0, max_conversation_turns=turns,
                               post_turn_hooks=[{"file_artifact_id": "counting-hook"}])


def _checkpoint(ctx: TaskStepContext) -> dict:
    return cp.read_json(ctx.metadata[cp.CHECKPOINTS_KEY]["talk"]["object_url"])


async def _configurable_context(monkeypatch) -> TaskStepContext:
    """The run of ``_context`` with a solver whose card takes a model, so the step sends it the one it runs."""
    ctx = await _context(monkeypatch)
    ctx.deployed_agents[0] = DeployedAgent(agent_name="solver", api_url=AGENT, a2a_url=AGENT, a2a_card=_CONFIG_CARD)
    return ctx


async def _dead_run(monkeypatch, model: str = "model-a") -> tuple[TaskStepContext, Sessions]:
    """A run whose agent answers twice, then is rate limited on its third turn."""
    global _PEERS
    _PEERS = Peers(monkeypatch, {AGENT: [text("draft one"), text("draft two"), _RATE_LIMITED],
                                 USER: [said("reply", "make it shorter", "D1"), said("reply", "add the dates")]})
    sessions = Sessions(monkeypatch)
    ctx = await _configurable_context(monkeypatch)
    ctx.metadata["user_overrides"] = {cp.CHECKPOINT_OVERRIDE: True, cp.INTERVAL_OVERRIDE: 0,
                                      "litellm_api_key": "sk-secret", "litellm_base_url": "https://u:pw@llm.test/v1"}
    ctx.deployed_agents[0].control_token = "agent-control-token"
    with pytest.raises(RuntimeError, match="A2A task failed"):
        await _hooked_step(model=model).execute(ctx)
    return ctx, sessions


async def _resumed_context(monkeypatch, dead: TaskStepContext, replies: dict, instance: str = "ti-2",
                           **resume) -> tuple[TaskStepContext, Sessions]:
    """The fresh run of a resume of ``dead``'s latest checkpoint, its agents scripted with ``replies``."""
    _PEERS.replies = replies
    _PEERS.raw.clear()
    sessions = Sessions(monkeypatch)
    ctx = await _configurable_context(monkeypatch)
    ctx.instance_id = instance
    ctx.metadata["user_overrides"] = {cp.INTERVAL_OVERRIDE: 0}
    record = _checkpoint(dead)
    ctx.metadata[cp.RESUME_KEY] = {"checkpoint_url": dead.metadata[cp.CHECKPOINTS_KEY]["talk"]["object_url"],
                                   "step_id": "talk", "turn": record["turn"], "segment": record["segment"] + 1,
                                   "env_changes": {}, **resume}
    return ctx, sessions


@pytest.mark.asyncio
async def test_a_checkpoint_is_written_at_each_turn_boundary_with_what_a_resume_needs_and_no_secret(monkeypatch):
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
    # The models the conversation ran: the solver's as sent to it, the built-in user sim's as deployed.
    assert record["models"] == {"solver": {"agent": "solver", "model": "model-a"},
                                "user_sim": {"agent": "hannah", "model": "sim-model"}}
    saved_md = record["context"]["metadata"]
    assert [r["seen_before"] for r in saved_md["post_turn_hooks"]["talk"]] == [0, 1]
    assert [r["turn"] for r in saved_md["user_sim_reads"]["talk"]] == [1, 2]
    # No key, no URL's credentials, no agent's control token: only the metadata, the endpoint as its host.
    raw = json.dumps(record)
    assert "sk-secret" not in raw and "pw@" not in raw and "agent-control-token" not in raw
    assert set(record["context"]) == {"instance_id", "metadata"}
    assert saved_md["user_overrides"]["litellm_base_url"] == "llm.test"
    # Each agent's session is saved below the checkpoint's own folder, an attempt's own.
    assert all(f"/{record['attempt']}/turn-0002/agent-" in prefix for *_, prefix in sessions.saved[2:])


@pytest.mark.asyncio
async def test_a_resume_goes_on_at_the_next_turn_with_sessions_reads_hook_records_and_usage_kept(monkeypatch):
    dead, _ = await _dead_run(monkeypatch)
    record = _checkpoint(dead)
    conversation = dead.metadata["a2a_conversations"]["talk"]
    ctx, sessions = await _resumed_context(monkeypatch, dead, {AGENT: [text("draft three"), text("glad to help")],
                                                               USER: [said("done", "perfect, thanks!")]})

    result = await _hooked_step(model="model-a").execute(ctx)

    # Both sessions come back before anything is sent: the agent's under the conversation's own context id, the user
    # sim's under the id of the resumed run's own conversation record, which starts as the dead run's stood.
    resumed_conversation = ctx.metadata["a2a_conversations"]["talk"]
    assert resumed_conversation.startswith(f"{conversation}-resumed-")
    assert sessions.loaded == [("solver", conversation), ("hannah", resumed_conversation)]
    sent = [(url, body["params"]["message"]) for _, url, body, _ in _PEERS.raw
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
    # The stored conversation judges read is the same: the turn the dead run had after the checkpoint (its message and
    # the rate limited reply) is gone, and the resumed turns follow the checkpoint's.
    stored = conversation_store.get_conversation(resumed_conversation)
    assert [(m["role"], m["parts"]) for m in stored["messages"]] == [
        ("user", text(PROMPT)), ("agent", text("draft one")), ("user", text("make it shorter")),
        ("agent", text("draft two")), ("user", text("add the dates")), ("agent", text("draft three")),
        ("user", text("perfect, thanks!")), ("agent", text("glad to help"))]
    assert stored["task_instance_id"] == "ti-2" and len(stored["a2a_tasks"]) == 4
    # The dead run's own record is left as it was.
    assert len(conversation_store.get_conversation(conversation)["messages"]) == 6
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
    carried = [key for key in get_config().get_object_store().list(cp.run_prefix_key("ti-2", "talk"))
               if key.endswith("turn-0002/" + cp.CHECKPOINT_FILE)]
    assert len(carried) == 1
    assert cp.read_json(get_config().get_object_store().object_url(carried[0]))["carried_from"] == \
        ctx.metadata[cp.RESUME_KEY]["checkpoint_url"]
    resumed = ctx.metadata[cp.RESUMED_KEY]["talk"]
    assert [(r["turn"], r["from_instance_id"], r["segment"]) for r in resumed] == [(2, "ti-1", 1)]
    # The resumed run checkpoints too, after turn 3, carrying its resume, and that is the latest of its instance.
    again = _checkpoint(ctx)
    assert again["turn"] == 3 and again["segment"] == 1 and len(again["resumes"]) == 1
    assert cp.read_json(cp.latest_in("ti-2", "talk"))["turn"] == 3


@pytest.mark.asyncio
async def test_a_resumed_run_resumes_again_from_its_own_checkpoint(monkeypatch):
    dead, _ = await _dead_run(monkeypatch)
    first, _ = await _resumed_context(monkeypatch, dead, {AGENT: [text("draft three"), _RATE_LIMITED],
                                                          USER: [said("reply", "and the hotel")]})
    with pytest.raises(RuntimeError, match="A2A task failed"):
        await _hooked_step(model="model-a").execute(first)
    second, sessions = await _resumed_context(monkeypatch, first, {AGENT: [text("booked")],
                                                                   USER: [said("done", "")]}, instance="ti-3")

    result = await _hooked_step(model="model-a").execute(second)

    assert result.prompt_responses[-1].source_agent_per_turn_prompt_parts == [
        None, text("make it shorter"), text("add the dates"), text("and the hotel")]
    assert [(r["turn"], r["from_instance_id"], r["segment"]) for r in second.metadata[cp.RESUMED_KEY]["talk"]] == [
        (2, "ti-1", 1), (3, "ti-2", 2)]
    assert [r["seen_before"] for r in second.metadata["post_turn_hooks"]["talk"]] == [0, 1, 2, 3]


@pytest.mark.asyncio
@pytest.mark.parametrize("planted, why", [
    # The claude-code-cli image before this change: the task list stays under the old session's id, unread.
    ("no_rename", "isn't there under the restored session as .claude/tasks/sid-solver-restored-1/1.json"),
    ("file_changed", r"\['notes/plan.txt'\] changed or missing"),
    ("file_added", r"\['scratch.txt'\] only in the restored agent"),
    ("transcript_cut", "transcript: 2 vs 1 records"),
])
async def test_a_restored_agent_session_that_differs_from_the_checkpoints_in_any_way_stops_the_resume(
        monkeypatch, planted, why):
    dead, _ = await _dead_run(monkeypatch)

    def plant(session):
        if planted == "file_changed":
            session["files"]["notes/plan.txt"] = b"alpha\nplanted\n"
        elif planted == "file_added":
            session["files"]["scratch.txt"] = b"x"
        elif planted == "transcript_cut":
            session["lines"] = session["lines"][1:]

    ctx, sessions = await _resumed_context(monkeypatch, dead, {AGENT: [text("draft three")], USER: []})
    sessions.renames, sessions.after_load = planted != "no_rename", plant
    with pytest.raises(StepContextError, match="agent 'solver''s restored session differs from its checkpoint: .*" + why):
        await _hooked_step(model="model-a").execute(ctx)
    assert not any(b and b.get("method") == "message/send" for _, _, b, _ in _PEERS.raw)
    assert ctx.metadata[cp.RESUMED_KEY]["talk"][-1]["agent_checks"]["solver"]["equal"] is False


def test_a_session_an_agent_saves_as_an_archive_is_compared_member_by_member():
    store = get_config().get_object_store()

    def saved(name: str, files: dict) -> dict:
        store.put(f"arch/{name}/trajectory", _tarred(files), allow_overwrite=True)
        return {"prefix_url": store.object_url(f"arch/{name}"), "files": ["trajectory"]}

    session = {"session/history.json": b'[{"turn": 1}]', "session/state.db": b"\x00\x01"}
    assert cp.compare_agent_sessions(saved("a", session), saved("b", dict(session))) == []
    assert cp.compare_agent_sessions(saved("a", session), saved("c", {**session, "session/state.db": b"\x00"})) == [
        "transcript archive: workspace: ['session/state.db'] changed or missing"]


@pytest.mark.asyncio
async def test_a_resumed_step_whose_state_differs_from_the_checkpoints_never_sends(monkeypatch):
    dead, _ = await _dead_run(monkeypatch)
    ctx, sessions = await _resumed_context(monkeypatch, dead, {AGENT: [text("draft three")], USER: []})
    real = prompt_agent_module._BuiltInUserSim.restore

    def forgetful(self, state):
        real(self, state)
        self.replies -= 1   # a counter put back wrong

    monkeypatch.setattr(prompt_agent_module._BuiltInUserSim, "restore", forgetful)
    with pytest.raises(StepContextError, match=r"state differs from the checkpoint's at \['/built_in_user_sim/replies'\]"):
        await _hooked_step(model="model-a").execute(ctx)
    assert not any(b and b.get("method") == "message/send" for _, _, b, _ in _PEERS.raw)


def test_records_and_state_that_differ_from_the_checkpoints_are_named():
    saved = {"post_turn_hooks": {"talk": [{"gate": "M1", "passed": True}]}, "models": {"talk": "x"}}
    assert cp.record_differences(saved, {"post_turn_hooks": {"talk": [{"gate": "M1", "passed": True}]}}, "talk") == []
    assert cp.record_differences(saved, {"post_turn_hooks": {"talk": [{"gate": "M1", "passed": False}]}}, "talk") == [
        "post_turn_hooks"]
    assert cp.state_differences({"a": [1, {"b": 2}], "c": None}, {"a": [1, {"b": 3}], "c": None}) == ["/a[1]/b"]


@pytest.mark.asyncio
async def test_a_resume_refuses_to_run_the_conversation_on_another_model(monkeypatch):
    dead, _ = await _dead_run(monkeypatch, model="model-a")
    ctx, sessions = await _resumed_context(monkeypatch, dead, {AGENT: [text("draft three")], USER: []})

    with pytest.raises(StepContextError, match="solver model: 'model-a' in the conversation, 'model-b' now"):
        await _hooked_step(model="model-b").execute(ctx)
    assert sessions.loaded == []

    ctx, sessions = await _resumed_context(monkeypatch, dead, {AGENT: [text("draft three")], USER: []})
    ctx.metadata[USER_SIMS_KEY]["hannah"]["model"] = "sim-model-2"
    with pytest.raises(StepContextError, match="user_sim model: 'sim-model' in the conversation, 'sim-model-2' now"):
        await _hooked_step(model="model-a").execute(ctx)


@pytest.mark.asyncio
async def test_a_resume_refuses_a_run_that_registers_triggers_and_such_a_run_writes_no_checkpoint(monkeypatch):
    dead, _ = await _dead_run(monkeypatch)
    ctx, sessions = await _resumed_context(monkeypatch, dead, {AGENT: [text("draft three")], USER: []})
    ctx.metadata["env_trigger_registrations"] = [{"env_id": "py9", "triggers": ["t"]}]
    with pytest.raises(StepContextError, match="registers triggers"):
        await _hooked_step(model="model-a").execute(ctx)
    assert sessions.loaded == []

    _PEERS.replies = {AGENT: [text("draft one"), text("ok")], USER: [said("done", "thanks")]}
    sessions = Sessions(monkeypatch)
    ctx = await _context(monkeypatch)
    ctx.metadata["user_overrides"] = {cp.CHECKPOINT_OVERRIDE: True, cp.INTERVAL_OVERRIDE: 0}
    ctx.metadata["env_trigger_registrations"] = [{"env_id": "py9", "triggers": ["t"]}]
    await _hooked_step().execute(ctx)
    assert sessions.saved == [] and "registers triggers" in ctx.metadata[cp.CHECKPOINTS_KEY]["talk"]["disabled"]


@pytest.mark.asyncio
async def test_atif_copies_in_place_of_native_trajectories_turn_checkpoints_off_and_a_resume_down(monkeypatch):
    dead, _ = await _dead_run(monkeypatch)
    real_init = AtifCopies.__init__

    def replacing(self, *args, **kwargs):
        real_init(self, *args, **kwargs)
        self.replaces_native = True

    monkeypatch.setattr(AtifCopies, "__init__", replacing)
    ctx, sessions = await _resumed_context(monkeypatch, dead, {AGENT: [text("draft three")], USER: []})
    with pytest.raises(StepContextError, match="atif/1 copies replace native trajectories"):
        await _hooked_step(model="model-a").execute(ctx)
    assert sessions.loaded == []


@pytest.mark.asyncio
async def test_a_resume_refuses_an_env_the_checkpoint_holds_no_state_of(monkeypatch):
    dead, _ = await _dead_run(monkeypatch)
    ctx, sessions = await _resumed_context(monkeypatch, dead, {AGENT: [text("draft three")], USER: []})
    ctx.deployed_envs.append(Clocked(ops=(), env_id="extra", step="deploy-extra"))
    with pytest.raises(StepContextError, match=r"no state of env\(s\) \['extra@deploy-extra'\]"):
        await _hooked_step(model="model-a").execute(ctx)


@pytest.mark.asyncio
async def test_a_restored_env_that_differs_from_its_checkpoint_or_cant_be_checked_stops_the_resume(monkeypatch):
    dead, _ = await _dead_run(monkeypatch)
    store = get_config().get_object_store()
    key = store.get_object_key(dead.metadata[cp.CHECKPOINTS_KEY]["talk"]["object_url"])
    record = cp.read_json(store.object_url(key))
    record["envs"] = {"py9@deploy": {"env_id": "py9", "deploy_step_id": "deploy", "clock": None,
                                     "universe": {"id": "u", "version": 1}, "exported_services": ["gdocs"]}}
    store.put(key, json.dumps(record).encode(), allow_overwrite=True)
    loads = []

    async def restore(context, step_id, saved):
        loads.append(saved["universe"])
        return {"env_id": saved["env_id"], "universe": saved["universe"], "clock": None}

    monkeypatch.setattr(cp, "restore_env", restore)
    for check, why in (({"checked": True, "equal": False, "differences": {"gdocs": "/docs: 2 vs 3 rows"}},
                        "differs from its checkpoint"),
                       ({"checked": False, "error": "ReadTimeout"}, "couldn't be checked")):
        ctx, sessions = await _resumed_context(monkeypatch, dead, {AGENT: [text("draft three")], USER: []})
        ctx.deployed_envs.append(Clocked(ops=()))

        async def verify(context, step_id, saved, check=check):
            return check

        monkeypatch.setattr(cp, "verify_env", verify)
        with pytest.raises(StepContextError, match=why):
            await _hooked_step(model="model-a").execute(ctx)
        # Nothing was sent, no session loaded; the record says what the check found.
        assert sessions.loaded == [] and not any(b and b.get("method") == "message/send" for _, _, b, _ in _PEERS.raw)
        assert ctx.metadata[cp.RESUMED_KEY]["talk"][-1]["envs"][0]["check"] == check
    assert loads == [{"id": "u", "version": 1}] * 2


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


def test_a_resumed_conversation_is_a_record_of_its_own_holding_what_the_dead_one_held_at_the_checkpoint():
    conversation_store.create_conversation("conv-1", "ti-1", "hannah", "solver")
    for n in range(3):
        conversation_store.add_a2a_task("conv-1", text(f"ask {n}"), f"task-{n}", "user")
        conversation_store.complete_a2a_task("conv-1", text(f"answer {n}"), "agent")

    doc = conversation_store.fork("conv-1", "conv-1-resumed-a", 4, 2, "ti-2")
    other = conversation_store.fork("conv-1", "conv-1-resumed-b", 2, 1, "ti-3")

    assert [m["parts"] for m in doc["messages"]] == [text("ask 0"), text("answer 0"), text("ask 1"), text("answer 1")]
    assert [t["a2a_task_id"] for t in doc["a2a_tasks"]] == ["task-0", "task-1"]
    assert (doc["status"], doc["task_instance_id"], doc["source_agent_name"]) == ("active", "ti-2", "hannah")
    conversation_store.add_a2a_task("conv-1-resumed-a", text("ask 2 again"), "task-x", "user")
    assert len(conversation_store.get_conversation("conv-1-resumed-b")["messages"]) == 2 == len(other["messages"])
    assert len(conversation_store.get_conversation("conv-1")["messages"]) == 6
    with pytest.raises(ValueError, match="fewer than"):
        conversation_store.fork("conv-1", "conv-1-resumed-c", 8, 3, "ti-4")
    assert conversation_store.fork("conv-gone", "x", 0, 0, "ti-4") is None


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


def test_the_latest_checkpoint_is_the_latest_attempts_and_is_found_from_a_context_json_a_folder_an_id_or_a_url(
        tmp_path):
    store = get_config().get_object_store()
    first, retry = "attempt-20261211T190000000000Z-aaaaaa", "attempt-20261211T193000000000Z-bbbbbb"

    def put(attempt, turn):
        return store.put(cp.checkpoint_key("ti-9", "talk", attempt, turn) + cp.CHECKPOINT_FILE, b"{}")

    urls = {(first, turn): put(first, turn) for turn in (1, 2, 10)} | {(retry, 1): put(retry, 1)}
    store.put(cp.checkpoint_key("ti-9", "talk", retry, 3) + "agent-solver/trajectory", b"")  # a checkpoint cut off
    # A retry of the step under the same instance started over: its checkpoints are the run's latest state.
    assert cp.resolve("ti-9") == urls[(retry, 1)] == cp.latest_in("ti-9", "talk")
    assert cp.resolve(urls[(first, 2)]) == urls[(first, 2)]
    assert cp.resolve(store.object_url(cp.run_prefix_key("ti-9", "talk") + first + "/")) == urls[(first, 10)]
    context = {"instance_id": "ti-9", "metadata": {cp.CHECKPOINTS_KEY: {"talk": {"turn": 2, "object_url": urls[(first, 2)]}}},
               "prompt_responses": []}
    (tmp_path / "task_1.json").write_text(json.dumps(context))
    assert cp.resolve(str(tmp_path / "task_1.json")) == urls[(first, 2)]
    assert cp.resolve(str(tmp_path)) == urls[(first, 2)]
    del context["metadata"][cp.CHECKPOINTS_KEY]
    (tmp_path / "task_1.json").write_text(json.dumps(context))
    assert cp.resolve(str(tmp_path)) == urls[(retry, 1)]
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


# ---- clocks --------------------------------------------------------------------------------------------------------
class Clocked:
    """A deployed env with a gateway clock: its state, and each clock call made."""

    def __init__(self, armed=True, rate=60.0, ops=("state", "set_rate", "set_time"), fail=(), env_id="py9",
                 step="deploy"):
        self.env_id, self.metadata, self.calls = env_id, {"deploy_step_id": step}, []
        self.armed, self.rate, self.ops, self.fail = armed, rate, ops, set(fail)

    def supports(self, uri, method):
        return method in self.ops

    async def invoke(self, uri, method, params=None, **kw):
        self.calls.append((method, params))
        if method in self.fail:
            raise RuntimeError(f"{method} refused")
        if method == "set_rate":
            self.rate = params["virtual_seconds_per_real_second"]
        if not self.armed:
            return {"armed": False, "version": "b.1"}
        return {"armed": True, "virtual_time": "2023-04-12T15:00:00Z", "virtual_seconds_per_real_second": self.rate,
                "t0": "2023-04-12T09:00:00Z", "followers": {"x": 1}, "env_get_time_url": "http://gw/get_time"}


def _checkpointer(ctx: TaskStepContext) -> cp.Checkpointer:
    return cp.Checkpointer("talk", "talk-prompt", ctx, [], {"solver": {"agent": "solver"}})


@pytest.mark.asyncio
async def test_a_checkpoint_holds_each_clock_still_while_it_is_written_and_records_the_rate_it_ran_at(monkeypatch):
    env = Clocked()
    seen = []

    async def save_env(context, deployed, *args, clock=None, **kw):
        seen.append((env.rate, clock))
        return {"universe": {"id": "u", "version": 1}, "changes": {"last_id": 0}, "clock": clock}

    monkeypatch.setattr(cp, "save_env", save_env)
    ctx = TaskStepContext(instance_id="ti-1", deployed_envs=[env])

    assert await _checkpointer(ctx).save(1, {}) is not None

    # Still while the env was exported, its time as it stood, its rate the one it ran at, then going again.
    assert seen == [(0, {"armed": True, "virtual_time": "2023-04-12T15:00:00Z", "t0": "2023-04-12T09:00:00Z",
                         "virtual_seconds_per_real_second": 60.0})]
    assert [c for c in env.calls if c[0] == "set_rate"] == [("set_rate", {"virtual_seconds_per_real_second": 0}),
                                                            ("set_rate", {"virtual_seconds_per_real_second": 60.0})]
    assert env.rate == 60.0


@pytest.mark.asyncio
async def test_a_clock_that_cant_be_read_fails_the_checkpoint_and_one_that_cant_be_set_going_fails_the_run(monkeypatch):
    async def save_env(*args, **kw):
        return {"universe": {"id": "u", "version": 1}, "changes": {"last_id": 0}}

    monkeypatch.setattr(cp, "save_env", save_env)
    monkeypatch.setattr(cp.asyncio, "sleep", lambda s: _noop())
    unreadable = Clocked(ops=("state",), fail=("state",))
    ctx = TaskStepContext(instance_id="ti-1", deployed_envs=[unreadable])
    assert await _checkpointer(ctx).save(1, {}) is None
    assert "state refused" in ctx.metadata[cp.CHECKPOINTS_KEY]["talk"]["last_error"]["error"]

    stuck = Clocked()
    original = stuck.invoke

    async def invoke(uri, method, params=None, **kw):
        if method == "set_rate" and params["virtual_seconds_per_real_second"]:
            raise RuntimeError("gateway gone")
        return await original(uri, method, params, **kw)

    stuck.invoke = invoke
    with pytest.raises(cp.ClockThawError, match="couldn't be set going"):
        await _checkpointer(TaskStepContext(instance_id="ti-1", deployed_envs=[stuck])).save(1, {})


@pytest.mark.asyncio
async def test_a_clock_whose_hold_answer_was_lost_is_still_set_going_again(monkeypatch):
    async def save_env(*args, **kw):
        return {"universe": {"id": "u", "version": 1}, "changes": {"last_id": 0}}

    monkeypatch.setattr(cp, "save_env", save_env)
    env = Clocked()
    original = env.invoke

    async def lost(uri, method, params=None, **kw):
        state = await original(uri, method, params, **kw)
        if method == "set_rate" and params["virtual_seconds_per_real_second"] == 0:
            raise httpx.ReadTimeout("the answer was lost")   # the gateway held the clock still all the same
        return state

    env.invoke = lost
    ctx = TaskStepContext(instance_id="ti-1", deployed_envs=[env])
    assert await _checkpointer(ctx).save(1, {}) is None
    assert env.rate == 60.0 and env.calls[-1] == ("set_rate", {"virtual_seconds_per_real_second": 60.0})


async def _noop():
    return None


@pytest.mark.asyncio
async def test_a_resume_refuses_a_clock_it_cant_put_where_the_checkpoint_had_it(monkeypatch):
    saved = {"env_id": "py9", "deploy_step_id": "deploy", "clock": {"armed": True, "virtual_time": "2023-04-12T15:00:00Z"}}
    no_set_time = Clocked(ops=("state",))
    with pytest.raises(StepContextError, match="can't set it there"):
        await cp.restore_clock(TaskStepContext(deployed_envs=[no_set_time]), "talk", saved)
    armed_now = Clocked()
    with pytest.raises(StepContextError, match="wasn't armed at the checkpoint"):
        await cp.restore_clock(TaskStepContext(deployed_envs=[armed_now]), "talk", {**saved, "clock": {"armed": False}})
    assert await cp.restore_clock(TaskStepContext(deployed_envs=[Clocked(armed=False)]), "talk",
                                  {**saved, "clock": {"armed": False}}) is None
    assert await cp.restore_clock(TaskStepContext(deployed_envs=[Clocked(ops=())]), "talk", {**saved, "clock": None}) is None


@pytest.mark.asyncio
async def test_a_resume_holds_the_clock_at_the_checkpoints_exact_time_and_refuses_any_other(monkeypatch):
    saved = {"env_id": "py9", "deploy_step_id": "deploy",
             "clock": {"armed": True, "virtual_time": "2023-04-12T15:01:02.974563Z",
                       "virtual_seconds_per_real_second": 60.0}}
    synced = []

    async def resync(context, step_id, deployed, clock):
        synced.append(clock)
        return {"virtual_time": clock["virtual_time"]}

    monkeypatch.setattr(cp, "resync_clock", resync)
    env = Clocked(rate=0)
    original = env.invoke

    async def reads(uri, method, params=None, **kw):
        state = await original(uri, method, params, **kw)
        return {**state, "virtual_time": "2023-04-12T15:01:02.974563Z"} if method == "state" else state

    env.invoke = reads
    ctx = TaskStepContext(deployed_envs=[env])
    restored = await cp.restore_clock(ctx, "talk", saved)
    # Armed at the checkpoint's time held still, read back exactly, then set going at its rate.
    assert synced[0]["virtual_seconds_per_real_second"] == 0 and restored["virtual_seconds_per_real_second"] == 60.0
    await cp.start_clock(ctx, saved, restored)
    assert env.calls[-1] == ("set_rate", {"virtual_seconds_per_real_second": 60.0})

    off = Clocked(rate=0)   # reads 15:00:00, a minute early
    with pytest.raises(StepContextError, match="reads '2023-04-12T15:00:00Z'.*not the checkpoint's"):
        await cp.restore_clock(TaskStepContext(deployed_envs=[off]), "talk", saved)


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


# ---- which services a checkpoint exports ---------------------------------------------------------------------------
class _Universe:
    def __init__(self, names):
        self._artifacts = [SimpleNamespace(environment_name=name, id=f"art-{name}") for name in names]

    def get_environment_artifacts(self):
        return self._artifacts


def _multi_env_world(monkeypatch, changed_rows):
    """A multi env of two MCP servers on its database (gdocs, gdrive), one it never loaded (fresh), the website browser,
    and a computer on a sandbox of its own (desktop); whose changelog shows ``changed_rows``. What snapshot_env_state
    was asked to export, and which artifacts it was given to reuse."""
    calls = []
    env = SimpleNamespace(id="py9", version=1, mcp_server_envs=[SimpleNamespace(environment_name=n)
                                                                for n in ("gdocs", "gdrive", "fresh")],
                          website_envs=[])
    servers = [BackingServer("gdocs"), BackingServer("gdrive"), BackingServer("fresh"), BackingServer("playwright"),
               BackingServer("desktop", record=SimpleNamespace())]

    async def backing_servers(deployed, gateway, e, timeout=10):
        return servers

    async def read_changes(deployed, after_id):
        return [{"id": i + 1, "schema_name": name} for i, name in enumerate(changed_rows)], after_id + len(changed_rows)

    async def snapshot_env_state(**kw):
        calls.append((set(kw["only"]), sorted(a.environment_name for a in kw["reuse"])))
        return EnvSnapshotResult(environment_universe_artifact_id="cp-u", environment_universe_artifact_version=2,
                                 environments_snapshotted=sorted(kw["only"] | {a.environment_name for a in kw["reuse"]}),
                                 total=5)

    monkeypatch.setattr(legacy_protocol, "backing_servers", backing_servers)
    monkeypatch.setattr(cp, "read_changes", read_changes)
    monkeypatch.setattr(cp, "clock_state", lambda deployed: _noop())
    monkeypatch.setattr(Env, "get", staticmethod(lambda env_id, version=None: env))
    monkeypatch.setattr(SnapshotEnvTaskStep, "snapshot_env_state", staticmethod(snapshot_env_state))
    monkeypatch.setattr(SnapshotEnvTaskStep, "_resolve_loaded_universe_ref", staticmethod(lambda d: ("py9-s2", 5)))
    monkeypatch.setattr(EnvironmentUniverseArtifact, "get", staticmethod(
        lambda id, version=None: _Universe(["gdocs", "gdrive", "playwright", "desktop"])))
    return SimpleNamespace(env_id="py9", env_version=1, metadata={"deploy_step_id": "deploy"}), calls


@pytest.mark.asyncio
async def test_a_checkpoint_exports_every_service_whose_changes_the_changelog_doesnt_show(monkeypatch):
    deployed, calls = _multi_env_world(monkeypatch, ["gdocs"])
    ctx = TaskStepContext(instance_id="ti-1")

    entry = await cp.save_env(ctx, deployed, "talk", "cp/", 0)

    # gdrive's changes all show in the changelog, which shows none since the universe loaded, so its artifact is taken
    # from there; the computer, the website browser and a server the env never loaded (no changelog triggers) are
    # exported whatever the changelog says, and gdocs, which it shows changed.
    assert calls == [({"gdocs", "fresh", "playwright", "desktop"}, ["gdrive"])]
    assert entry["reused"] == ["gdrive"] and entry["exported"] == ["desktop", "fresh", "gdocs", "playwright"]
    assert entry["exported_services"] == ["desktop", "fresh", "gdocs", "playwright"]


@pytest.mark.asyncio
async def test_a_checkpoint_exports_everything_when_the_changelog_names_a_service_it_doesnt_know(monkeypatch):
    deployed, calls = _multi_env_world(monkeypatch, ["gdocs", "unknown_schema"])
    await cp.save_env(TaskStepContext(instance_id="ti-1"), deployed, "talk", "cp/", 0)
    assert calls == [({"gdocs", "gdrive", "fresh", "playwright", "desktop"}, [])]


# ---- comparing exports ---------------------------------------------------------------------------------------------
def _zipped(members: dict) -> bytes:
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as z:
        for name, data in members.items():
            z.writestr(name, data)
    return buffer.getvalue()


def _universe(uid: str, services: dict) -> tuple[str, int]:
    """A universe ``uid`` of ``services``: each a {path: bytes} file tree, or (filename, bytes) for one exported file."""
    environments = []
    for name, files in services.items():
        if isinstance(files, tuple):
            filename, data = files
            file = FileArtifact.put_bytes(f"{uid}-{name}-file", description=name, filename=filename, content=data)
            environments.append(EnvironmentArtifact.put(id=f"{uid}-{name}", environment_name=name, file_artifact=file))
        else:
            refs = {path: FileArtifact.put_bytes(f"{uid}-{name}-{i}", description=path, filename=path.rsplit("/")[-1],
                                                 content=data) for i, (path, data) in enumerate(files.items())}
            environments.append(EnvironmentArtifact.put(id=f"{uid}-{name}", environment_name=name,
                                                        file_artifacts=refs))
    universe = EnvironmentUniverseArtifact.put(id=uid, environment_artifacts=environments)
    return universe.id, universe.version


def test_exports_compare_by_path_so_a_file_at_another_path_is_a_difference():
    before = _universe("cmp-a", {"desktop": {"Downloads/a.txt": b"same bytes"}})
    after = _universe("cmp-b", {"desktop": {"Downloads/b.txt": b"same bytes"}})
    assert cp.compare_universes(before, after) == {
        "desktop": "files ['Downloads/a.txt'] only in the checkpoint, ['Downloads/b.txt'] only in the restored env"}
    same = _universe("cmp-c", {"desktop": {"Downloads/a.txt": b"same bytes"}})
    assert cp.compare_universes(before, same) == {}


def test_exports_compare_equal_across_a_generated_file_name_zip_timestamps_and_row_order_and_nothing_else():
    rows = [{"id": 1, "name": "general"}, {"id": 2, "name": "random"}]
    zip_a = _zipped({"channels.json": json.dumps(rows), "data.json": "{}"})
    zip_b = _zipped({"channels.json": json.dumps(rows[::-1]), "data.json": "{}"})
    before = _universe("cmp-d", {"gdrive": ("gdrive-ay7fi20m.zip", zip_a), "contacts": ("contacts-6186gkne.json", b"[1]")})
    after = _universe("cmp-e", {"gdrive": ("gdrive-jcrga_7o.zip", zip_b), "contacts": ("contacts-ietvposg.json", b"[1]")})
    assert cp.compare_universes(before, after) == {}
    # A key that held nothing and is now gone, a folder entry, or a value changed, is a difference.
    emptied = _universe("cmp-f", {"gdrive": ("gdrive-aaaaaaaa.zip", _zipped({"channels.json": json.dumps(rows),
                                                                              "data.json": '{"groups": []}'})),
                                  "contacts": ("contacts-bbbbbbbb.json", b"[1]")})
    assert cp.compare_universes(before, emptied) == {"gdrive": "gdrive.zip: data.json: /groups only in the restored env"}
    foldered = _universe("cmp-g", {"gdrive": ("gdrive.zip", _zipped({"root/": "", "channels.json": json.dumps(rows),
                                                                      "data.json": "{}"})),
                                   "contacts": ("contacts.json", b"[1]")})
    assert cp.compare_universes(before, foldered) == {"gdrive": "gdrive.zip: members ['root/'] in one export only"}
    changed = _universe("cmp-h", {"gdrive": ("gdrive.zip", zip_a), "contacts": ("contacts.json", b"[2]")})
    assert cp.compare_universes(before, changed, {"contacts"}) == {"contacts": "contacts.json: [0]: '1' vs '2'"}


def test_exports_are_compared_from_files_on_disk_member_by_member_never_whole_in_memory(monkeypatch):
    big = {f"root/file-{i}.bin": bytes([i % 251]) * 4096 for i in range(64)}
    before = _universe("cmp-i", {"gdrive": ("gdrive-aaaaaaaa.zip", _zipped({**big, "data.json": "[1, 2]"}))})
    after = _universe("cmp-j", {"gdrive": ("gdrive-bbbbbbbb.zip", _zipped({**big, "data.json": "[2, 1]"}))})
    read = []
    real_read = zipfile.ZipFile.read

    def tracked_read(self, name, pwd=None):
        read.append(name)
        return real_read(self, name, pwd)

    def whole_file(self):
        raise AssertionError("a file was read whole into memory")

    monkeypatch.setattr(FileArtifact, "load", whole_file)
    monkeypatch.setattr(zipfile.ZipFile, "read", tracked_read)

    assert cp.compare_universes(before, after) == {}
    assert read == ["data.json", "data.json"]   # only the member whose bytes differ, once from each export


@pytest.mark.asyncio
async def test_a_resume_check_exports_the_conversations_services_again_and_tries_a_failed_export_once_more(monkeypatch):
    checkpoint = _universe("chk-a", {"gdocs": ("gdocs.zip", _zipped({"data.json": "[1]"})), "slack": {"a.json": b"[]"}})
    restored = _universe("chk-b", {"gdocs": ("gdocs.zip", _zipped({"data.json": "[1]"}))})
    asked = []

    async def snapshot_env_state(**kw):
        asked.append((kw["only"], kw["reuse"]))
        if len(asked) == 1:
            raise RuntimeError("1/1 services were not exported: export-state request failed (ReadTimeout)")
        return EnvSnapshotResult(environment_universe_artifact_id=restored[0],
                                 environment_universe_artifact_version=restored[1],
                                 environments_snapshotted=["gdocs"], total=1)

    monkeypatch.setattr(SnapshotEnvTaskStep, "snapshot_env_state", staticmethod(snapshot_env_state))
    monkeypatch.setattr(Env, "get", staticmethod(lambda env_id, version=None: SimpleNamespace(id=env_id)))
    deployed = Clocked(ops=())
    deployed.env_version = 1
    saved = {"env_id": "py9", "deploy_step_id": "deploy", "exported_services": ["gdocs"],
             "universe": {"id": checkpoint[0], "version": checkpoint[1]}}

    check = await cp.verify_env(TaskStepContext(instance_id="ti-2", deployed_envs=[deployed]), "talk", saved)

    # Only what the conversation exported is exported and compared; slack came unchanged from the loaded universe.
    assert asked == [({"gdocs"}, [])] * 2
    assert check["checked"] and check["equal"] and check["compared"] == ["gdocs"]


# ---- the CLI -------------------------------------------------------------------------------------------------------
def _stored_checkpoint(**record) -> str:
    body = {"format": cp.FORMAT, "task_id": "t", "task_version": 3, "step_id": "talk", "turn": 2, "segment": 0,
            "instance_id": "ti-1", "agent_model": None, "env_changes_segments": {"py9": []},
            "models": {"solver": {"agent": "solver", "model": "claude-haiku-4-5"},
                       "user_sim": {"agent": "hannah", "model": "sim-a"}},
            "pins": {"agent": {"claude-code-cli": 61}, "env": {"py9": 9}},
            "context": {"metadata": {"user_overrides": {"user_model": "sim-a", "judge_model": "j",
                                                        "litellm_base_url": "llm.test",
                                                        "pins": {"env": {"py9": 8}}},
                                     "seed": {"name": "s"}}}, **record}
    return get_config().get_object_store().put("cp/turn-0002/checkpoint.json", json.dumps(body).encode(),
                                               allow_overwrite=True)


def test_task_run_resumes_with_the_checkpoints_version_overrides_pins_and_seed_and_refuses_other_models():
    url = _stored_checkpoint()
    got = run_cli._checkpoint_to_resume(url, "t", None, None)
    assert (got["task_version"], got["agent_model"], got["seed"]) == (3, None, {"name": "s"})
    # The dead run's overrides but its endpoint, which a checkpoint keeps as its host; what it read, pinned, its own
    # pins first.
    assert got["user_overrides"] == {"user_model": "sim-a", "judge_model": "j",
                                     "pins": {"env": {"py9": 8}, "agent": {"claude-code-cli": 61}}}
    assert got["resume"] == {"checkpoint_url": url, "step_id": "talk", "turn": 2, "from_instance_id": "ti-1",
                             "segment": 1, "env_changes": {"py9": []}}
    assert run_cli._checkpoint_to_resume(url, "t", None, "claude-haiku-4-5")["agent_model"] == "claude-haiku-4-5"
    for args, why in ((("other", None, None), "task 't'"), (("t", 4, None), "version 3"),
                      (("t", None, "claude-opus-5-5"), "solver ran 'claude-haiku-4-5'")):
        with pytest.raises(click.ClickException, match=why):
            run_cli._checkpoint_to_resume(url, *args)
    with pytest.raises(click.ClickException, match="user sim ran"):
        run_cli._check_resumed_models(got, {"user_model": "sim-b"})
    run_cli._check_resumed_models(got, {"user_model": "sim-a"})
    with pytest.raises(click.ClickException, match="not a conversation checkpoint this agent-env reads"):
        run_cli._checkpoint_to_resume(_stored_checkpoint(format="agentenv-conversation-checkpoint/1"), "t", None, None)


def test_task_run_refuses_to_resume_a_conversation_after_another_one_or_a_task_that_registers_triggers():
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
    Task.steps = [Step("env", "deploy_env"), Step("triggers", "register_env_triggers"), Step("first", "prompt_agent")]
    with pytest.raises(click.ClickException, match=r"registers triggers \(\['triggers'\]\)"):
        run_cli._check_resumable(Task(), "first")


def test_a_checkpoint_pins_the_env_and_agent_versions_the_run_read_at_their_latest():
    with recording() as reads:
        reads.add(Read(EntityKind.AGENT, "claude-code-cli", None, 61))
        reads.add(Read(EntityKind.ENV, "py9", 9, 9))                   # asked by version: nothing to pin
        reads.add(Read(EntityKind.ENV, "default-db", None, 4))
        reads.add(Read(EntityKind.ARTIFACT, "ti-1__snapshot", None, 2))  # an artifact: a run writes its own
        reads.add(Read(EntityKind.AGENT, "bundled", None, 1, alias=True))
        assert cp.run_pins() == {"agent": {"claude-code-cli": 61}, "env": {"default-db": 4}}
    assert cp.run_pins() == {}


# ---- a resume onto another version of the task ---------------------------------------------------------------------
# A hook that gives the user sim a scripted line after each agent turn, as the milestone gates do: the line of the
# next milestone, in a note only the sim reads, and records what it gave.
_LINES_HOOK = """
async def post_turn(turn, params):
    given = len(turn.records())
    lines = params["milestones"]
    if given >= len(lines):
        return None
    note = "Send this line word for word: " + lines[given]["line"]
    answer = await turn.ask_user(note=note)
    turn.record({"gave": given, "note": note})
    return answer
"""
_V1_LINES = [{"id": "m1", "line": "Now book the hotel near the station"},
             {"id": "m2", "line": "Cancel every booking my mother made under her old card"},
             {"id": "m3", "line": "Send me the itinerary"}]
_V2_LINES = [_V1_LINES[0], {**_V1_LINES[1], "line": "Please move my mother's bookings onto her new card"},
             _V1_LINES[2]]
# What a solver's provider answers when its safety filter refuses a message.
_REFUSED = ("failed", [{"kind": "data", "data": {"error_type": "api_error", "error_message": "refused by policy"}}])


def _lines_step(lines: list[dict], turns: int = 6) -> PromptAgentTaskStep:
    FileArtifact.put_bytes("lines-hook", description="scripted lines", filename="hook.py",
                           content=textwrap.dedent(_LINES_HOOK).encode())
    return PromptAgentTaskStep(id="talk", version=None, prompt=PROMPT, prompt_id="talk-prompt", agent_name="solver",
                               user_agent_name="hannah", model="model-a", poll_interval_seconds=0,
                               max_conversation_turns=turns,
                               post_turn_hooks=[{"file_artifact_id": "lines-hook",
                                                 "params": {"milestones": copy.deepcopy(lines)}}])


async def _refused_run(monkeypatch) -> TaskStepContext:
    """Version 1's run: the agent answers twice; the hook gives the sim the first line, then the second, which the
    agent's provider refuses on turn 3. A checkpoint is written after turns 1 and 2."""
    global _PEERS
    _PEERS = Peers(monkeypatch, {AGENT: [text("draft one"), text("draft two"), _REFUSED],
                                 USER: [said("reply", _V1_LINES[0]["line"]), said("reply", _V1_LINES[1]["line"])]})
    Sessions(monkeypatch)
    ctx = await _configurable_context(monkeypatch)
    ctx.metadata["task_version"] = 1
    ctx.metadata["user_overrides"] = {cp.CHECKPOINT_OVERRIDE: True, cp.INTERVAL_OVERRIDE: 0}
    with pytest.raises(RuntimeError, match="A2A task failed"):
        await _lines_step(_V1_LINES).execute(ctx)
    return ctx


def _line_changes() -> list[dict]:
    lines, grading, refused = cp.task_changes(_task_dict(_V1_LINES, 1), _task_dict(_V2_LINES, 2), "talk", {"rubric"})
    assert (grading, refused) == ([], [])
    return lines


def _task_dict(lines: list[dict], version: int, **talk) -> dict:
    return {"id": "t", "type": "task", "version": version, "steps": [
        {"id": "env", "type": "deploy_env", "version": None, "env_id": "py9"},
        {"id": "talk", "type": "prompt_agent", "version": None, "prompt": PROMPT, "agent_name": "solver",
         "post_turn_hooks": [{"file_artifact_id": "lines-hook", "file_artifact_version": 1,
                              "params": {"role": "admin", "milestones": copy.deepcopy(lines)}}], **talk},
        {"id": "rubric", "type": "rubrics_verifier", "version": None, "rubric": [{"criterion": "booked", "weight": 1}]}]}


def test_a_new_version_that_rewords_only_hook_lines_and_the_grading_after_the_conversation_is_resumable():
    lines, grading, refused = cp.task_changes(_task_dict(_V1_LINES, 1), _task_dict(_V2_LINES, 2), "talk", {"rubric"})
    assert refused == [] and grading == []
    assert lines == [{"step_id": "talk", "path": "post_turn_hooks[0].params.milestones[1].line",
                      "old": _V1_LINES[1]["line"], "new": _V2_LINES[1]["line"]}]
    new = _task_dict(_V2_LINES, 2)
    new["steps"][2]["rubric"][0]["weight"] = 3
    assert cp.task_changes(_task_dict(_V1_LINES, 1), new, "talk", {"rubric"})[1:] == (
        [{"step_id": "rubric", "paths": ["rubric[0].weight"]}], [])


@pytest.mark.parametrize("change, refused", [
    (lambda t: t["steps"][1].update(prompt="another opening"), "step 'talk' prompt"),
    (lambda t: t["steps"][1].update(system_prompt="be terse"), "step 'talk' system_prompt"),
    (lambda t: t["steps"][1]["post_turn_hooks"][0]["params"].update(role="viewer"),
     "step 'talk' post_turn_hooks[0].params.role"),
    (lambda t: t["steps"][1]["post_turn_hooks"][0].update(file_artifact_version=2),
     "step 'talk' post_turn_hooks[0].file_artifact_version"),
    (lambda t: t["steps"][1]["post_turn_hooks"][0]["params"]["milestones"].append({"id": "m4", "line": "and"}),
     "step 'talk' post_turn_hooks[0].params.milestones"),
    (lambda t: t["steps"][0].update(env_id="py10"), "step 'env' env_id"),
    (lambda t: t["steps"].insert(1, {"id": "seed", "type": "load_artifact"}), "its steps"),
    (lambda t: t.update(headline_verifiers=["rubric"]), "the task's headline_verifiers"),
])
def test_a_new_version_that_changes_anything_else_is_refused(change, refused):
    new = _task_dict(_V1_LINES, 2)
    change(new)
    assert any(refused in r for r in cp.task_changes(_task_dict(_V1_LINES, 1), new, "talk", {"rubric"})[2])


def test_a_verifier_before_the_conversation_or_a_step_after_it_that_isnt_one_is_refused():
    old, new = _task_dict(_V1_LINES, 1), _task_dict(_V1_LINES, 2)
    new["steps"][2]["rubric"][0]["weight"] = 3
    assert cp.task_changes(old, new, "talk", set())[2] == ["step 'rubric' rubric[0].weight"]


@pytest.mark.asyncio
async def test_a_line_already_given_or_said_is_found_in_the_checkpoint_and_one_not_given_yet_is_not(monkeypatch):
    dead = await _refused_run(monkeypatch)
    after_two = _checkpoint(dead)
    after_one = cp.read_json(cp.earlier_in_run(after_two)[0])
    assert (after_two["turn"], after_one["turn"]) == (2, 1)
    lines = _line_changes()
    # After turn 2 the hook gave the second line and the sim answered with it: it waits as the next message.
    assert cp.said_lines(after_two, lines) == lines
    assert after_two["state"]["next_parts"] == text(_V1_LINES[1]["line"])
    # After turn 1 nothing held it yet: the first line went out, the second wasn't given.
    assert cp.said_lines(after_one, lines) == []
    # The match is the milestone gates': case, punctuation and spacing aside.
    assert cp.said_lines(after_two, [{**lines[0], "old": "CANCEL every booking, my mother made"}])


@pytest.mark.asyncio
async def test_a_resume_under_a_version_rewording_a_line_not_given_yet_gives_the_sim_the_new_line_with_its_context(
        monkeypatch):
    dead = await _refused_run(monkeypatch)
    earlier = cp.earlier_in_run(_checkpoint(dead))[0]
    record = cp.read_json(earlier)
    conversation = dead.metadata["a2a_conversations"]["talk"]
    _PEERS.replies = {AGENT: [text("draft two again"), text("moved them"), text("here it is")],
                      USER: [said("reply", _V2_LINES[1]["line"]), said("done", "thanks")]}
    _PEERS.raw.clear()
    sessions = Sessions(monkeypatch)
    ctx = await _configurable_context(monkeypatch)
    ctx.instance_id = "ti-2"
    ctx.metadata["task_version"] = 2
    ctx.metadata["user_overrides"] = {cp.INTERVAL_OVERRIDE: 0}
    ctx.metadata[cp.RESUME_KEY] = {"checkpoint_url": earlier, "step_id": "talk", "turn": 1, "segment": 1,
                                   "env_changes": {}, "task_changes": {"from_version": 1, "to_version": 2,
                                                                       "lines": _line_changes(), "grading": []}}

    result = await _lines_step(_V2_LINES).execute(ctx)

    # The user sim's session comes back as it stood after turn 1, and its next read is asked in that session.
    resumed_conversation = ctx.metadata["a2a_conversations"]["talk"]
    assert ("hannah", resumed_conversation) in sessions.loaded
    to_sim = [body["params"]["message"] for _, url, body, _ in _PEERS.raw
              if body and body.get("method") == "message/send" and url == f"{USER}/a2a"]
    assert to_sim[0]["contextId"] == resumed_conversation
    # It is shown the agent's new answer with the note giving version 2's line, and never version 1's.
    shown = to_sim[0]["parts"][0]["text"]
    assert "draft two again" in shown and _V2_LINES[1]["line"] in shown and _V1_LINES[1]["line"] not in shown
    # Its reads go on from the checkpoint's: the first (answered with the first line), then this one.
    reads = ctx.metadata["user_sim_reads"]["talk"]
    assert [r["turn"] for r in reads][:2] == [1, 2] and reads[0]["message"] == _V1_LINES[0]["line"]
    assert record["state"]["built_in_user_sim"]["history"][0]["answer"]["message"] == _V1_LINES[0]["line"]
    # The agent gets the message the checkpoint was about to send, then the new line; the old one never reaches it.
    to_agent = [body["params"]["message"]["parts"] for _, url, body, _ in _PEERS.raw
                if body and body.get("method") == "message/send" and url == f"{AGENT}/a2a"]
    assert to_agent[:2] == [text(_V1_LINES[0]["line"]), text(_V2_LINES[1]["line"])]
    response = result.prompt_responses[-1]
    assert response.source_agent_per_turn_prompt_parts[:3] == [
        None, text(_V1_LINES[0]["line"]), text(_V2_LINES[1]["line"])]
    stored = conversation_store.get_conversation(resumed_conversation)
    assert not any(_V1_LINES[1]["line"] in json.dumps(m["parts"]) for m in stored["messages"])
    assert conversation_store.get_conversation(conversation) is not None
    # The hook goes on from its records: it gave line 0 before the checkpoint, then line 1 in version 2's words.
    assert [(r["gave"], r["turn"]) for r in ctx.metadata["post_turn_hooks"]["talk"]][:2] == [(0, 1), (1, 2)]
    assert _V2_LINES[1]["line"] in ctx.metadata["post_turn_hooks"]["talk"][1]["note"]
    assert ctx.metadata[cp.RESUMED_KEY]["talk"][-1]["task_changes"]["lines"] == _line_changes()


@pytest.mark.asyncio
async def test_the_step_refuses_another_version_unchecked_or_one_rewording_a_line_the_checkpoint_gave(monkeypatch):
    dead = await _refused_run(monkeypatch)
    latest = dead.metadata[cp.CHECKPOINTS_KEY]["talk"]["object_url"]
    changes = {"from_version": 1, "to_version": 2, "lines": _line_changes(), "grading": []}
    for url, task_changes, why in (
            (latest, None, "which no resume checked the changes of"),
            (latest, {**changes, "from_version": 7}, "which no resume checked the changes of"),
            (latest, changes, r"already gave the user sim the line\(s\) version 2 rewords "
                              r"\(post_turn_hooks\[0\].params.milestones\[1\].line\)"),
            (cp.earlier_in_run(_checkpoint(dead))[0], {**changes, "lines": [{**changes["lines"][0], "new": "x"}]},
             "isn't the text version 2 was checked with")):
        Sessions(monkeypatch)
        ctx = await _configurable_context(monkeypatch)
        ctx.metadata["task_version"] = 2
        ctx.metadata[cp.RESUME_KEY] = {"checkpoint_url": url, "step_id": "talk", "turn": 1, "segment": 1,
                                       "env_changes": {}, **({"task_changes": task_changes} if task_changes else {})}
        _PEERS.raw.clear()
        with pytest.raises(StepContextError, match=why):
            await _lines_step(_V2_LINES).execute(ctx)
        assert not [b for _, _, b, _ in _PEERS.raw if b and b.get("method") == "message/send"]


@pytest.mark.asyncio
async def test_task_run_resumes_under_a_version_rewording_an_ungiven_line_from_the_latest_checkpoint_before_it(
        monkeypatch):
    from agent_env.task.task import Task

    dead = await _refused_run(monkeypatch)
    latest = dead.metadata[cp.CHECKPOINTS_KEY]["talk"]["object_url"]
    stored = {(task.get("version")): task for task in (_task_dict(_V1_LINES, 1), _task_dict(_V2_LINES, 2))}
    rubric_changed = _task_dict(_V2_LINES, 3)
    rubric_changed["steps"][2]["rubric"][0]["weight"] = 5
    stored[3] = rubric_changed
    prompt_changed = _task_dict(_V2_LINES, 4, prompt="another opening")
    stored[4] = prompt_changed
    first_line_changed = _task_dict([{**_V1_LINES[0], "line": "Book a hotel by the station"}, *_V1_LINES[1:]], 5)
    stored[5] = first_line_changed

    class _Step(SimpleNamespace):
        pass

    def get(task_id, version=None):
        data = stored[version]
        steps = [_Step(id=s["id"], type=s["type"]) for s in data["steps"]]
        return SimpleNamespace(id=task_id, version=version, steps=steps, to_dict=lambda: copy.deepcopy(data))

    monkeypatch.setattr(Task, "get", staticmethod(get))
    monkeypatch.setattr("agent_env.task.lint.is_verifier", lambda step: step.type == "rubrics_verifier")
    # The record names the task as the run had it.
    for url in (latest, *cp.earlier_in_run(_checkpoint(dead))):
        record = cp.read_json(url)
        record["task_id"] = "t"
        get_config().get_object_store_at(url).put(get_config().get_object_store_at(url).get_object_key(url),
                                                  json.dumps(record).encode(), allow_overwrite=True)
    reference = dead.instance_id   # the run's instance id: its latest checkpoint, after turn 2, gave the line

    got = run_cli._checkpoint_to_resume(reference, "t", 2, None)
    assert got["task_version"] == 2 and got["resume"]["turn"] == 1
    assert got["resume"]["checkpoint_url"] == cp.earlier_in_run(cp.read_json(latest))[0]
    assert got["resume"]["task_changes"] == {"from_version": 1, "to_version": 2, "lines": _line_changes(),
                                             "grading": []}
    # A rubric change rides along: it grades the whole conversation once it ends.
    assert run_cli._checkpoint_to_resume(reference, "t", 3, None)["resume"]["task_changes"]["grading"] == [
        {"step_id": "rubric", "paths": ["rubric[0].weight"]}]
    # Named by its own url, the checkpoint that gave the line is refused, not swapped for another.
    with pytest.raises(click.ClickException, match=r"after turn 2 already gave the user sim the line\(s\)"):
        run_cli._checkpoint_to_resume(latest, "t", 2, None)
    with pytest.raises(click.ClickException, match="also changes: step 'talk' prompt"):
        run_cli._checkpoint_to_resume(reference, "t", 4, None)
    # A line every checkpoint already gave (the first, given after turn 1) can't be reworded from any of them.
    with pytest.raises(click.ClickException, match="the run wrote none that didn't give them"):
        run_cli._checkpoint_to_resume(reference, "t", 5, None)
    # Without --task-version a resume still runs the checkpoint's version, unchanged.
    assert "task_changes" not in run_cli._checkpoint_to_resume(reference, "t", None, None)["resume"]
