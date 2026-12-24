"""prompt_agent gives up on an agent once its sandbox stops answering, naming the sandbox, but waits on a human, and its
next try ends the task it gave up on before sending."""

from unittest.mock import MagicMock

import pytest
from a2a.types import TaskState

from agent_env.a2a_agent.protocol import AgentUnreachableError
from agent_env.config import set_document_store
from agent_env.store import LocalSqliteDocumentStore
from agent_env.task.store import TaskInstanceStore
from agent_env.task_step.context import DeployedAgent, TaskStepContext
from agent_env.task_step.task_steps import prompt_agent as pa_mod
from agent_env.task_step.task_steps.prompt_agent import PromptAgentTaskStep

_USER_SIM = DeployedAgent(
    agent_name="human_agent", api_url="http://user-sim", a2a_url="http://user-sim", a2a_card={}, sandbox_id="sb-user",
)


def _completed(text):
    return {"status": {"state": TaskState.completed, "message": {"parts": [{"kind": "text", "text": text}]}}}


def _wire(monkeypatch, poll):
    cfg = MagicMock()
    cfg.get_model_params.return_value = {}
    cfg.get_default_human_a2a_url.return_value = "http://hub/a2a/human"
    monkeypatch.setattr(pa_mod, "get_config", lambda: cfg)
    for fn in ("reopen", "create_conversation", "add_a2a_task", "complete_a2a_task", "mark_closed", "get_conversation"):
        monkeypatch.setattr(pa_mod.conversation_store, fn, lambda *a, **kw: {})

    async def send(url, parts, message_id, context_id, timeout):
        return f"{url}#task", None

    monkeypatch.setattr(pa_mod.protocol, "send_a2a_message", send)
    monkeypatch.setattr(pa_mod.protocol, "poll_a2a_task", poll)


def _context(*agents, instance_id="ti-1"):
    ctx = TaskStepContext(instance_id=instance_id)
    ctx.deployed_agents.append(DeployedAgent(
        agent_name="solver", api_url="http://solver", a2a_url="http://solver", a2a_card={},
        sandbox_id="sb-solver", sandbox_type="modal",
    ))
    ctx.deployed_agents.extend(agents)
    return ctx


@pytest.mark.asyncio
async def test_a_solver_that_stops_answering_fails_the_step_naming_its_sandbox(monkeypatch):
    async def poll(url, task_id, timeout, interval, *, sandbox_id=None):
        raise AgentUnreachableError(f"The agent on sandbox {sandbox_id} stopped answering")

    _wire(monkeypatch, poll)
    step = PromptAgentTaskStep(id="solve", version=None, prompt="hi", agent_name="solver")

    with pytest.raises(AgentUnreachableError, match="sandbox sb-solver"):
        await step.execute(_context())


@pytest.mark.asyncio
@pytest.mark.parametrize("user_sim, user_url, watched", [
    (_USER_SIM, "http://user-sim", "sb-user"),
    (None, "http://hub/a2a/human", None),
], ids=["deployed-user-sim", "human"])
async def test_a_user_sim_on_a_sandbox_is_watched_but_a_human_is_not(monkeypatch, user_sim, user_url, watched):
    polls = []

    async def poll(url, task_id, timeout, interval, *, sandbox_id=None):
        polls.append((url, sandbox_id))
        return _completed("and then?")

    _wire(monkeypatch, poll)
    step = PromptAgentTaskStep(id="solve", version=None, prompt="hi", agent_name="solver", max_conversation_turns=2)

    await step.execute(_context(*([user_sim] if user_sim else [])))

    assert polls == [("http://solver", "sb-solver"), (user_url, watched), ("http://solver", "sb-solver")]


@pytest.mark.asyncio
async def test_a_user_sim_that_stops_answering_ends_the_conversation_not_the_run(monkeypatch):
    async def poll(url, task_id, timeout, interval, *, sandbox_id=None):
        if url == "http://user-sim":
            raise AgentUnreachableError(f"The agent on sandbox {sandbox_id} stopped answering")
        return _completed("solver answer")

    _wire(monkeypatch, poll)
    step = PromptAgentTaskStep(id="solve", version=None, prompt="hi", agent_name="solver", max_conversation_turns=3)

    result = await step.execute(_context(_USER_SIM))

    assert result.prompt_responses[-1].response == "solver answer"


@pytest.fixture
def retried(tmp_path, monkeypatch):
    """A run's instance, and what its solver is sent in order: ``("send", url)`` and ``("cancel", url, task id)``.
    The first poll gives up without its cancel landing, raising ``give_up(sandbox_id, task_id)``; ``cancel_lands`` says
    whether a later cancel does."""
    set_document_store(LocalSqliteDocumentStore(str(tmp_path / "instances.db")))
    run = type("Run", (), {"instance_id": TaskInstanceStore().create_instance("task", 1, 1).instance_id,
                           "sent": [], "cancel_lands": True,
                           "give_up": staticmethod(lambda sandbox_id, task_id: AgentUnreachableError(
                               f"The agent on sandbox {sandbox_id} stopped answering", task_id=task_id))})
    polls = []

    async def poll(url, task_id, timeout, interval, *, sandbox_id=None):
        polls.append(task_id)
        if len(polls) == 1:
            raise run.give_up(sandbox_id, task_id)
        return _completed("done")

    async def cancel(url, task_id):
        run.sent.append(("cancel", url, task_id))
        return run.cancel_lands

    _wire(monkeypatch, poll)
    sent = pa_mod.protocol.send_a2a_message

    async def send(url, parts, message_id, context_id, timeout):
        run.sent.append(("send", url))
        return await sent(url, parts, message_id, context_id, timeout)

    monkeypatch.setattr(pa_mod.protocol, "send_a2a_message", send)
    monkeypatch.setattr(pa_mod.protocol, "cancel_a2a_task", cancel)
    return run


@pytest.mark.asyncio
async def test_a_retry_ends_the_task_its_earlier_try_gave_up_on_before_it_sends(retried):
    step = PromptAgentTaskStep(id="solve", version=None, prompt="hi", agent_name="solver")
    with pytest.raises(AgentUnreachableError):
        await step.execute(_context(instance_id=retried.instance_id))

    result = await step.execute(_context(instance_id=retried.instance_id))

    assert result.prompt_responses[-1].response == "done"
    assert retried.sent == [("send", "http://solver"), ("cancel", "http://solver", "http://solver#task"),
                            ("send", "http://solver")]


@pytest.mark.asyncio
async def test_a_retry_ends_the_task_an_earlier_try_ran_out_of_time_on_before_it_sends(retried):
    def timed_out(sandbox_id, task_id):
        error = TimeoutError(f"A2A task {task_id} did not complete within 60s")
        error.task_id, error.canceled = task_id, False
        return error

    retried.give_up = timed_out
    step = PromptAgentTaskStep(id="solve", version=None, prompt="hi", agent_name="solver")
    with pytest.raises(TimeoutError, match="did not complete"):
        await step.execute(_context(instance_id=retried.instance_id))

    result = await step.execute(_context(instance_id=retried.instance_id))

    assert result.prompt_responses[-1].response == "done"
    assert retried.sent == [("send", "http://solver"), ("cancel", "http://solver", "http://solver#task"),
                            ("send", "http://solver")]


@pytest.mark.asyncio
async def test_a_retry_sends_nothing_while_its_agent_still_cant_be_reached_to_cancel(retried):
    step = PromptAgentTaskStep(id="solve", version=None, prompt="hi", agent_name="solver")
    with pytest.raises(AgentUnreachableError):
        await step.execute(_context(instance_id=retried.instance_id))
    retried.cancel_lands = False

    with pytest.raises(AgentUnreachableError, match="sandbox sb-solver still can't be reached to cancel"):
        await step.execute(_context(instance_id=retried.instance_id))

    assert retried.sent == [("send", "http://solver"), ("cancel", "http://solver", "http://solver#task")]
