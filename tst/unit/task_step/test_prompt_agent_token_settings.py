"""prompt_agent's harness-neutral token settings, max_output_tokens and context_window: each stored with the step,
replaced by a run's agent_<field>, and sent in the agent config only to an agent whose card takes it."""

from unittest.mock import MagicMock

import pytest
from a2a.types import TaskState

from agent_env.a2a_agent import A2AAgent
from agent_env.task_step.context import DeployedAgent, TaskStepContext
from agent_env.task_step.task_steps import prompt_agent as pa_mod
from agent_env.task_step.task_steps.prompt_agent import PromptAgentTaskStep


@pytest.fixture
def posted(monkeypatch):
    """Mocks the turn's HTTP and store boundary, and collects each agent config posted."""
    cfg = MagicMock()
    cfg.get_model_params.return_value = {}
    cfg.get_model_for_role.return_value = None
    monkeypatch.setattr(pa_mod, "get_config", lambda: cfg)
    for fn in ("reopen", "create_conversation", "add_a2a_task", "complete_a2a_task", "mark_closed", "get_conversation"):
        monkeypatch.setattr(pa_mod.conversation_store, fn, lambda *a, **kw: {})
    configs = []

    async def post_agent_config(url, fields, headers=None):
        configs.append(fields)

    async def send(url, parts, message_id, context_id, timeout):
        return f"task-{message_id}", None

    async def poll(url, task_id, timeout, interval, **_):
        return {"status": {"state": TaskState.completed, "message": {"parts": [{"kind": "text", "text": "done"}]}}}

    monkeypatch.setattr(pa_mod.protocol, "post_agent_config", post_agent_config)
    monkeypatch.setattr(pa_mod.protocol, "send_a2a_message", send)
    monkeypatch.setattr(pa_mod.protocol, "poll_a2a_task", poll)
    return configs


def _context(supported: list[str], overrides: dict | None = None, schema: dict | None = None) -> TaskStepContext:
    request = {"supported": supported, **({"schema": schema} if schema else {})}
    card = {"capabilities": {"extensions": [{"uri": A2AAgent.EXT_AGENT_CONFIG, "params": {
        "endpoint": "/ext/agent-config", "methods": {"set": {"request": request}}}}]}}
    context = TaskStepContext(instance_id="ti-1", metadata={"user_overrides": overrides} if overrides else {})
    context.deployed_agents.append(DeployedAgent(agent_name="solver", api_url="http://solver", a2a_url="http://solver",
                                                 a2a_card=card))
    return context


def _step(**fields) -> PromptAgentTaskStep:
    return PromptAgentTaskStep.from_dict({"id": "p", "version": 1, "prompt": "go", "agent_name": "solver", **fields})


SETTINGS = pytest.mark.parametrize(("field", "step_value", "run_value"),
                                   [("max_output_tokens", 64000, 96000), ("context_window", 50000, 200000)])


@SETTINGS
def test_the_setting_round_trips(field, step_value, run_value):
    assert getattr(PromptAgentTaskStep.from_dict(_step(**{field: step_value}).to_dict()), field) == step_value
    assert getattr(_step(), field) is None


@SETTINGS
@pytest.mark.asyncio
async def test_the_steps_setting_reaches_an_agent_that_takes_it(posted, field, step_value, run_value):
    await _step(**{field: step_value}).execute(_context(["model", field]))

    assert [fields.get(field) for fields in posted] == [step_value]


@SETTINGS
@pytest.mark.asyncio
async def test_a_runs_override_replaces_the_steps_setting(posted, field, step_value, run_value):
    await _step(**{field: step_value}).execute(_context(["model", field], {f"agent_{field}": run_value}))

    assert [fields.get(field) for fields in posted] == [run_value]


@SETTINGS
@pytest.mark.asyncio
async def test_an_agent_whose_card_does_not_take_it_is_not_sent_the_setting(posted, field, step_value, run_value):
    await _step(**{field: step_value}, model="m").execute(_context(["model"]))

    assert posted and all(field not in fields for fields in posted)


@SETTINGS
@pytest.mark.asyncio
async def test_an_unset_setting_is_not_sent(posted, field, step_value, run_value):
    await _step(model="m").execute(_context(["model", field]))

    assert posted and all(field not in fields for fields in posted)


@pytest.mark.parametrize("value", [0, -1, "200000", 1.5, True])
def test_a_context_window_that_is_not_a_positive_token_count_is_refused(value):
    with pytest.raises(ValueError, match="context_window"):
        _step(context_window=value)


@pytest.mark.parametrize(("window_schema", "sent"), [
    ({"anyOf": [{"type": "integer"}, {"type": "null"}]}, [50000, None]), ({"type": "integer"}, [50000, "unsent"])])
@pytest.mark.asyncio
async def test_a_later_step_that_leaves_the_window_unset_clears_it_where_the_card_takes_null(posted, window_schema,
                                                                                             sent):
    context = _context(["model", "context_window"], schema={"properties": {"context_window": window_schema}})
    await _step(context_window=50000).execute(context)
    await _step(id="q", model="m").execute(context)

    assert [fields.get("context_window", "unsent") for fields in posted] == sent
