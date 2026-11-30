"""A re-run of a prompt step closes the conversations an earlier run of it left active, as one whose worker died does,
unless the step shares its conversation through `context_id`."""

import pytest
from a2a.types import TaskState

from agent_env.a2a_agent import conversation_store as cs
from agent_env.store import Filter, get_config
from agent_env.task_step.context import DeployedAgent, TaskStepContext
from agent_env.task_step.task_steps import prompt_agent as pa
from agent_env.task_step.task_steps.prompt_agent import PromptAgentTaskStep

INSTANCE = "ti-1"


@pytest.fixture(autouse=True)
def conversation_indexes(local_stores):
    """As deployed: the unique conversation id is what makes a shared conversation's re-run reuse it."""
    cs.ensure_indexes()


def _wire(monkeypatch, replies: list) -> None:
    """The solver's n-th poll returns a completed reply, or raises when ``replies[n]`` is an exception."""
    turns = iter(replies)

    async def send(url, parts, message_id, context_id, timeout):
        return f"task-{message_id}", None

    async def poll(url, task_id, timeout, interval, **_):
        reply = next(turns)
        if isinstance(reply, BaseException):
            raise reply
        return {"status": {"state": TaskState.completed, "message": {"parts": [{"kind": "text", "text": reply}]}}}

    monkeypatch.setattr(pa.protocol, "send_a2a_message", send)
    monkeypatch.setattr(pa.protocol, "poll_a2a_task", poll)


def _context() -> TaskStepContext:
    ctx = TaskStepContext(instance_id=INSTANCE)
    ctx.deployed_agents.append(DeployedAgent(agent_name="solver", api_url="http://solver", a2a_url="http://solver",
                                             a2a_card={}))
    return ctx


def _step(**kwargs) -> PromptAgentTaskStep:
    return PromptAgentTaskStep(id="solve", version=None, prompt="hi", agent_name="solver", **kwargs)


def _conversations() -> list[dict]:
    docs = get_config().get_document_store().query(cs._COLLECTION_NAME, Filter.of(task_instance_id=INSTANCE))
    return sorted(docs, key=lambda d: d["created_at_utc"])


async def _dies(monkeypatch, step: PromptAgentTaskStep) -> None:
    """A run whose worker dies mid-step: nothing it would run on the way out closes its conversation."""
    with monkeypatch.context() as dying:
        dying.setattr(pa.conversation_store, "mark_closed", lambda conversation_id: None)
        with pytest.raises(RuntimeError):
            await step.execute(_context())


@pytest.mark.asyncio
async def test_a_rerun_closes_the_conversation_a_dead_run_left_active(local_stores, monkeypatch):
    _wire(monkeypatch, [RuntimeError("worker died"), "done"])
    await _dies(monkeypatch, _step())
    [left] = _conversations()
    assert left["status"] == "active"
    assert left["step_id"] == "solve"

    ctx = await _step().execute(_context())

    earlier, rerun = _conversations()
    assert earlier["conversation_id"] == left["conversation_id"]
    assert earlier["status"] == "closed"
    assert earlier["a2a_tasks"][0]["state"] == TaskState.canceled.value
    assert rerun["conversation_id"] == ctx.metadata["a2a_conversations"]["solve"] != earlier["conversation_id"]
    assert rerun["status"] == "closed"
    assert ctx.prompt_responses[-1].response == "done"


@pytest.mark.asyncio
async def test_a_rerun_that_fails_before_its_own_conversation_still_closes_the_one_left_active(local_stores,
                                                                                              monkeypatch):
    _wire(monkeypatch, [RuntimeError("worker died")])
    await _dies(monkeypatch, _step())

    async def agent_unreachable(*args, **kwargs):
        raise ConnectionError("agent unreachable")

    monkeypatch.setattr(pa, "prescribe_formats", agent_unreachable)
    with pytest.raises(ConnectionError):
        await _step().execute(_context())

    [left] = _conversations()
    assert left["status"] == "closed"


@pytest.mark.asyncio
async def test_a_shared_conversation_is_not_swept_but_taken_back(local_stores, monkeypatch):
    _wire(monkeypatch, [RuntimeError("worker died"), "done"])
    await _dies(monkeypatch, _step(context_id="shared"))
    [shared] = _conversations()
    assert shared["status"] == "active"
    assert "step_id" not in shared

    ctx = await _step(context_id="shared").execute(_context())

    [reused] = _conversations()
    assert reused["conversation_id"] == shared["conversation_id"] == ctx.metadata["a2a_conversations"]["solve"]
    assert reused["status"] == "closed"
