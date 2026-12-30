"""prompt_agent's timeout_seconds may be null, for no limit of the step's own: each turn then runs until the run's TTL,
its ttl_seconds override or the default, which the agent is told as its own time limit too."""

from unittest.mock import MagicMock

import pytest
from a2a.types import TaskState

from agent_env.a2a_agent import A2AAgent
from agent_env.task_step.context import DeployedAgent, TaskStepContext
from agent_env.task_step.task_step import TaskStep
from agent_env.task_step.task_steps import prompt_agent as pa_mod
from agent_env.task_step.task_steps.prompt_agent import PromptAgentTaskStep


@pytest.fixture
def turns(monkeypatch):
    """Mocks the turn's HTTP and store boundary; each turn's poll timeout and the timeout sent in the agent's config."""
    cfg = MagicMock()
    cfg.get_model_params.return_value = {}
    cfg.get_model_for_role.return_value = None
    monkeypatch.setattr(pa_mod, "get_config", lambda: cfg)
    for fn in ("reopen", "create_conversation", "add_a2a_task", "complete_a2a_task", "mark_closed", "get_conversation"):
        monkeypatch.setattr(pa_mod.conversation_store, fn, lambda *a, **kw: {})
    seen = {"polled": [], "configured": []}

    async def post_agent_config(url, fields, headers=None):
        seen["configured"].append(fields.get("timeout_seconds"))

    async def send(url, parts, message_id, context_id, timeout):
        return f"task-{message_id}", None

    async def poll(url, task_id, timeout, interval, **_):
        seen["polled"].append(timeout)
        return {"status": {"state": TaskState.completed, "message": {"parts": [{"kind": "text", "text": "done"}]}}}

    monkeypatch.setattr(pa_mod.protocol, "post_agent_config", post_agent_config)
    monkeypatch.setattr(pa_mod.protocol, "send_a2a_message", send)
    monkeypatch.setattr(pa_mod.protocol, "poll_a2a_task", poll)
    return seen


def _context(**user_overrides) -> TaskStepContext:
    card = {"capabilities": {"extensions": [{"uri": A2AAgent.EXT_AGENT_CONFIG, "params": {
        "endpoint": "/ext/agent-config", "methods": {"set": {"request": {"supported": ["timeout_seconds"]}}}}}]}}
    context = TaskStepContext(instance_id="ti-1", metadata={"user_overrides": user_overrides})
    context.deployed_agents.append(DeployedAgent(agent_name="solver", api_url="http://solver", a2a_url="http://solver",
                                                 a2a_card=card))
    return context


@pytest.mark.asyncio
@pytest.mark.parametrize(("timeout_seconds", "user_overrides", "limit"), [
    (None, {}, TaskStep.DEFAULT_TTL_SECONDS),
    (None, {"ttl_seconds": 900}, 900),
    (45, {"ttl_seconds": 900}, 45),
    (PromptAgentTaskStep.DEFAULT_PROMPT_TIMEOUT_SECONDS, {}, 600),
], ids=["null-default-ttl", "null-run-ttl", "number", "default"])
async def test_a_turns_limit_is_its_timeout_or_with_none_the_runs_ttl(turns, timeout_seconds, user_overrides, limit):
    step = PromptAgentTaskStep(id="solve", version=None, prompt="go", agent_name="solver",
                               timeout_seconds=timeout_seconds)

    await step.execute(_context(**user_overrides))

    assert turns == {"polled": [limit], "configured": [limit]}


def test_a_null_timeout_is_stored_as_null_and_a_missing_one_is_the_default():
    step = PromptAgentTaskStep(id="solve", version=None, prompt="go", timeout_seconds=None)

    assert step.to_dict()["timeout_seconds"] is None
    assert PromptAgentTaskStep.from_dict(step.to_dict()).timeout_seconds is None
    assert PromptAgentTaskStep.from_dict({**step.to_dict(), "timeout_seconds": 30}).timeout_seconds == 30
    without = {k: v for k, v in step.to_dict().items() if k != "timeout_seconds"}
    assert PromptAgentTaskStep.from_dict(without).timeout_seconds == PromptAgentTaskStep.DEFAULT_PROMPT_TIMEOUT_SECONDS
