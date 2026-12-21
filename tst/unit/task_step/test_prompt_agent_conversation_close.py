"""A prompt step's A2A conversation record: however the step ends, it is closed and off the pending worklist; a closed
conversation takes no new turn; and each turn records how the agent's reply ended."""

import asyncio
import logging
from contextlib import nullcontext
from unittest.mock import MagicMock

import pytest
from a2a.types import TaskState

from agent_env.a2a_agent import conversation_store
from agent_env.task_step.context import DeployedAgent, TaskStepContext
from agent_env.task_step.task_steps import prompt_agent as pa_mod
from agent_env.task_step.task_steps.prompt_agent import PromptAgentTaskStep

HUMAN_URL = "http://human-peer"
SECRET = "sk-conversation-0123"
REDACTED = f"[redacted:{len(SECRET)}]"


def _reply(state, text):
    return {"status": {"state": state, "message": {"parts": [{"kind": "text", "text": text}]}}}


@pytest.fixture
def sent(monkeypatch, local_stores):
    """Every message the step sends, as (url, text); the store is the real local one."""
    cfg = MagicMock()
    cfg.get_model_params.return_value = {}
    cfg.get_default_human_a2a_url.return_value = HUMAN_URL
    monkeypatch.setattr(pa_mod, "get_config", lambda: cfg)
    messages = []

    async def send(url, parts, message_id, context_id, timeout):
        messages.append((url, parts[0].get("text")))
        return f"{url}#{len(messages)}", None

    monkeypatch.setattr(pa_mod.protocol, "send_a2a_message", send)
    return messages


def _poll(monkeypatch, poll):
    monkeypatch.setattr(pa_mod.protocol, "poll_a2a_task", poll)


def _context():
    ctx = TaskStepContext(instance_id="ti-1")
    ctx.deployed_agents.append(
        DeployedAgent(agent_name="solver", api_url="http://solver", a2a_url="http://solver", a2a_card={})
    )
    return ctx


def _conversation(ctx):
    return conversation_store.get_conversation(ctx.metadata["a2a_conversations"]["solve"])


@pytest.mark.asyncio
@pytest.mark.parametrize("error", [TimeoutError, pytest.param(RuntimeError, id="any-exception")])
async def test_a_step_that_raises_mid_turn_leaves_its_conversation_closed_and_off_the_worklist(
        monkeypatch, sent, error):
    async def poll(url, task_id, timeout, interval, **_):
        raise error("the agent's turn did not end")

    _poll(monkeypatch, poll)
    ctx = _context()

    with pytest.raises(error):
        await PromptAgentTaskStep(id="solve", version=None, prompt="hi", agent_name="solver").execute(ctx)

    conversation = _conversation(ctx)
    assert (conversation["status"], conversation["pending"]) == ("closed", False)
    assert [t["state"] for t in conversation["a2a_tasks"]] == [TaskState.canceled.value]
    assert conversation_store.list_pending() == []


@pytest.mark.asyncio
async def test_a_failed_agent_turn_is_recorded_failed_not_completed(monkeypatch, sent):
    async def poll(url, task_id, timeout, interval, **_):
        return _reply(TaskState.failed, "it broke")

    _poll(monkeypatch, poll)
    ctx = _context()

    try:
        await PromptAgentTaskStep(id="solve", version=None, prompt="hi", agent_name="solver").execute(ctx)
    except Exception:
        pass  # whether a failed turn fails the step is not this test's concern

    assert [t["state"] for t in _conversation(ctx)["a2a_tasks"]] == [TaskState.failed.value]



@pytest.mark.asyncio
async def test_a_failed_agent_turn_is_logged_and_raised_with_the_runs_scrubbed_values_redacted(monkeypatch, sent,
                                                                                              caplog):
    async def poll(url, task_id, timeout, interval, **_):
        return _reply(TaskState.failed, f"it broke on {SECRET}")

    async def logs(agent, secrets):
        return secrets.scrub(f"Traceback: token {SECRET} refused")

    _poll(monkeypatch, poll)
    monkeypatch.setattr(pa_mod, "fetch_container_logs", logs)
    ctx = _context()
    ctx.scrub_registry.add(SECRET, "API_TOKEN")
    caplog.set_level(logging.ERROR)

    with pytest.raises(RuntimeError) as failed:
        await PromptAgentTaskStep(id="solve", version=None, prompt="hi", agent_name="solver").execute(ctx)

    assert SECRET not in caplog.text and caplog.text.count(REDACTED) == 2
    assert str(failed.value).endswith(f"it broke on {REDACTED}\nTraceback: token {REDACTED} refused")

@pytest.mark.asyncio
async def test_a_conversation_the_human_closes_while_answering_takes_no_further_turn(monkeypatch, sent):
    ctx = _context()

    async def poll(url, task_id, timeout, interval, **_):
        if url == HUMAN_URL:
            conversation_store.mark_closed(ctx.metadata["a2a_conversations"]["solve"])
            return _reply(TaskState.completed, "one more thing")
        return _reply(TaskState.completed, "answer")

    _poll(monkeypatch, poll)

    await PromptAgentTaskStep(id="solve", version=None, prompt="hi", agent_name="solver",
                              max_conversation_turns=2).execute(ctx)

    conversation = _conversation(ctx)
    assert [t["state"] for t in conversation["a2a_tasks"]] == [TaskState.completed.value]
    assert conversation["pending"] is False
    assert sent == [("http://solver", "hi"), (HUMAN_URL, "answer")]


@pytest.mark.asyncio
async def test_each_turn_is_sent_as_it_is_and_recorded_with_the_runs_scrubbed_values_redacted(monkeypatch, sent,
                                                                                               caplog):
    caplog.set_level(logging.INFO)

    async def poll(url, task_id, timeout, interval, **_):
        return _reply(TaskState.completed, f"{'human' if url == HUMAN_URL else 'agent'} has {SECRET}")

    _poll(monkeypatch, poll)
    ctx = _context()
    ctx.scrub_registry.add(SECRET, "API_TOKEN")

    await PromptAgentTaskStep(id="solve", version=None, prompt=f"use {SECRET}", agent_name="solver",
                              max_conversation_turns=2).execute(ctx)

    assert [m["parts"][0]["text"] for m in _conversation(ctx)["messages"]] == [
        f"use {REDACTED}", f"agent has {REDACTED}", f"human has {REDACTED}", f"agent has {REDACTED}"]
    assert sent == [("http://solver", f"use {SECRET}"), (HUMAN_URL, f"agent has {SECRET}"),
                    ("http://solver", f"human has {SECRET}")]
    assert SECRET not in caplog.text and f"agent has {REDACTED}" in caplog.text


@pytest.mark.asyncio
async def test_a_closing_message_is_recorded_with_the_runs_scrubbed_values_redacted(monkeypatch, sent):
    async def poll(url, task_id, timeout, interval, **_):
        return _reply(TaskState.completed, "answer")

    async def ask(self, number, solver_message, agent_parts, note=None):
        return {"end": "user_done", "message": [{"kind": "text", "text": f"bye {SECRET}"}]}

    _poll(monkeypatch, poll)
    monkeypatch.setattr(pa_mod._UserSide, "ask", ask)
    ctx = _context()
    ctx.scrub_registry.add(SECRET, "API_TOKEN")

    await PromptAgentTaskStep(id="solve", version=None, prompt="hi", agent_name="solver",
                              max_conversation_turns=2).execute(ctx)

    assert [m["parts"][0]["text"] for m in _conversation(ctx)["messages"]] == ["hi", "answer", f"bye {REDACTED}"]


def test_a_closed_conversation_refuses_a_new_a2a_task(local_stores):
    conversation_store.create_conversation("conv-1", "ti-1", "human_agent", "solver")
    conversation_store.mark_closed("conv-1")

    refused = conversation_store.add_a2a_task("conv-1", [{"kind": "text", "text": "late"}], "late-task", "agent")

    conversation = conversation_store.get_conversation("conv-1")
    assert refused is None
    assert (conversation["a2a_tasks"], conversation["messages"], conversation["pending"]) == ([], [], False)


@pytest.mark.asyncio
async def test_a_retried_step_gets_its_own_replies_on_its_own_turns(monkeypatch, sent):
    attempts = iter(["times out", "answers"])
    attempt = None

    async def poll(url, task_id, timeout, interval, **_):
        if attempt == "times out":
            raise TimeoutError("the agent's turn did not end")
        if url == HUMAN_URL:
            return _reply(TaskState.completed, "and then?")
        return _reply(TaskState.completed, "answer")

    _poll(monkeypatch, poll)
    ctx = _context()
    step = PromptAgentTaskStep(id="solve", version=None, prompt="hi", agent_name="solver", context_id="session",
                               max_conversation_turns=2)

    attempt = next(attempts)
    with pytest.raises(TimeoutError):
        await step.execute(ctx)
    attempt = next(attempts)
    await step.execute(ctx)

    conversation = _conversation(ctx)
    assert [t["state"] for t in conversation["a2a_tasks"]] == [
        TaskState.canceled.value, TaskState.completed.value, TaskState.completed.value,
    ]
    assert conversation["status"] == "closed"
    assert [url for url, _ in sent] == ["http://solver", "http://solver", HUMAN_URL, "http://solver"]


@pytest.mark.asyncio
async def test_a_conversation_closed_before_the_first_turn_fails_the_step_and_sends_nothing(monkeypatch, sent):
    async def poll(url, task_id, timeout, interval, **_):
        return _reply(TaskState.completed, "answer")

    _poll(monkeypatch, poll)
    create = conversation_store.create_conversation

    def created_then_closed_by_the_peer(conversation_id, **fields):
        doc = create(conversation_id=conversation_id, **fields)
        conversation_store.mark_closed(conversation_id)
        return doc

    monkeypatch.setattr(conversation_store, "create_conversation", created_then_closed_by_the_peer)
    ctx = _context()

    with pytest.raises(RuntimeError, match="closed before the first turn"):
        await PromptAgentTaskStep(id="solve", version=None, prompt="hi", agent_name="solver").execute(ctx)

    assert sent == []
    assert _conversation(ctx)["a2a_tasks"] == []


@pytest.mark.asyncio
async def test_a_retry_after_a_killed_run_cancels_the_task_it_left_and_completes_its_own(monkeypatch, sent):
    attempt = "killed"

    async def poll(url, task_id, timeout, interval, **_):
        if attempt == "killed":
            raise TimeoutError("the process died mid-turn")
        return _reply(TaskState.completed, "answer")

    _poll(monkeypatch, poll)
    ctx = _context()
    step = PromptAgentTaskStep(id="solve", version=None, prompt="hi", agent_name="solver", context_id="session")

    with monkeypatch.context() as killed_before_its_close:
        killed_before_its_close.setattr(conversation_store, "mark_closed", lambda conversation_id: None)
        with pytest.raises(TimeoutError):
            await step.execute(ctx)
    assert [t["state"] for t in _conversation(ctx)["a2a_tasks"]] == [TaskState.working.value]
    attempt = "retried"
    await step.execute(ctx)

    conversation = _conversation(ctx)
    left, own = conversation["a2a_tasks"]
    assert (left["state"], left.get("response_message_idx")) == (TaskState.canceled.value, None)
    assert own["state"] == TaskState.completed.value
    assert conversation["messages"][own["response_message_idx"]]["parts"] == [{"kind": "text", "text": "answer"}]
    assert conversation["status"] == "closed"


@pytest.mark.asyncio
async def test_two_runs_racing_to_create_the_conversation_share_one_record(monkeypatch, sent):
    async def poll(url, task_id, timeout, interval, **_):
        return _reply(TaskState.completed, "answer")

    _poll(monkeypatch, poll)
    conversation_store.ensure_indexes()
    create = conversation_store.create_conversation

    def the_other_run_creates_it_first(**fields):
        create(**fields)
        return create(**fields)

    monkeypatch.setattr(conversation_store, "create_conversation", the_other_run_creates_it_first)
    ctx = _context()

    await PromptAgentTaskStep(id="solve", version=None, prompt="hi", agent_name="solver").execute(ctx)

    conversation = _conversation(ctx)
    assert [t["state"] for t in conversation["a2a_tasks"]] == [TaskState.completed.value]
    assert conversation["status"] == "closed"


@pytest.mark.asyncio
async def test_a_close_that_fails_does_not_hide_why_the_step_failed(monkeypatch, sent):
    async def poll(url, task_id, timeout, interval, **_):
        raise TimeoutError("the agent's turn did not end")

    def store_unreachable(conversation_id):
        raise ConnectionError("the store is down")

    _poll(monkeypatch, poll)
    monkeypatch.setattr(conversation_store, "mark_closed", store_unreachable)

    with pytest.raises(TimeoutError):
        await PromptAgentTaskStep(id="solve", version=None, prompt="hi", agent_name="solver").execute(_context())


@pytest.mark.asyncio
async def test_a_step_cancelled_while_ending_its_live_trajectory_leaves_its_conversation_closed(monkeypatch, sent):
    async def poll(url, task_id, timeout, interval, **_):
        return _reply(TaskState.completed, "answer")

    ending = asyncio.Event()

    class SlowToEndLiveTurns:
        def __init__(self, *args, **kwargs):
            pass

        def following(self, turn_id):
            return nullcontext(None)

        async def end(self):
            ending.set()
            await asyncio.Event().wait()

    _poll(monkeypatch, poll)
    monkeypatch.setattr(PromptAgentTaskStep, "_live_trajectory_target", lambda self, *args: ("live", None, "prefix/"))
    monkeypatch.setattr(pa_mod, "LiveTurns", SlowToEndLiveTurns)
    ctx = _context()

    step = asyncio.create_task(
        PromptAgentTaskStep(id="solve", version=None, prompt="hi", agent_name="solver").execute(ctx))
    await asyncio.wait_for(ending.wait(), timeout=5)
    step.cancel()
    with pytest.raises(asyncio.CancelledError):
        await step

    conversation = _conversation(ctx)
    assert (conversation["status"], conversation["pending"]) == ("closed", False)
    assert conversation_store.list_pending() == []
