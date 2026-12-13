import asyncio
from unittest.mock import AsyncMock

import pytest

from agent_env.a2a_agent import protocol
from agent_env.task import Task
from agent_env.task.store import register_task_instance
from agent_env.task_step.context import TaskStepContext
from agent_env.task_step.runtime_limit import PromptRuntime, RuntimeLimitExceeded, start_step_runtime
from agent_env.task_step.task_step import RetryConfig
from agent_env.task_step.task_steps.prompt_agent import PromptAgentTaskStep


def test_deadline_survives_reregister_and_does_not_grow(local_stores, monkeypatch):
    register_task_instance("task", 1, 1, instance_id="run")
    monkeypatch.setattr("agent_env.task.store.time.time", lambda: 1000)
    first = start_step_runtime("run", "ask.with.dots", 21600)
    register_task_instance("task", 1, 1, instance_id="run")
    monkeypatch.setattr("agent_env.task.store.time.time", lambda: 2000)
    assert start_step_runtime("run", "ask.with.dots", 86400) == first == 22600
    assert start_step_runtime("run", "another", 21600) == 23600


def test_expired_runtime_refuses_resume(local_stores, monkeypatch):
    register_task_instance("task", 1, 1, instance_id="run")
    monkeypatch.setattr("agent_env.task.store.time.time", lambda: 1000)
    start_step_runtime("run", "ask", 1)
    monkeypatch.setattr("agent_env.task_step.runtime_limit.time.time", lambda: 1002)
    with pytest.raises(RuntimeLimitExceeded):
        PromptRuntime.start("run", "ask", 21600)


@pytest.mark.parametrize("limit", [0, -1, True, 1.5, 86401])
def test_invalid_limit_refused(limit):
    with pytest.raises(ValueError, match="runtime_limit_seconds"):
        PromptAgentTaskStep(id="ask", version=None, prompt="hi", runtime_limit_seconds=limit)


def test_unset_limit_does_not_change_serialization():
    step = PromptAgentTaskStep(id="ask", version=None, prompt="hi")
    assert "runtime_limit_seconds" not in step.to_dict()
    opted = {**step.to_dict(), "runtime_limit_seconds": 21600}
    assert PromptAgentTaskStep.from_dict(opted).to_dict() == opted


@pytest.mark.asyncio
async def test_budget_cancels_user_wait_and_does_not_retry(local_stores, monkeypatch):
    ended = asyncio.Event()

    async def waiting(*args, **kwargs):
        try:
            await asyncio.Future()
        finally:
            ended.set()

    execute = AsyncMock(side_effect=waiting)
    monkeypatch.setattr(PromptAgentTaskStep, "_execute", execute)
    monkeypatch.setattr(PromptRuntime, "remaining", lambda self: 0.01)
    task = Task(id="runtime", version=1, steps=[PromptAgentTaskStep(
        id="ask", version=None, prompt="hi", runtime_limit_seconds=21600,
        retry_config=RetryConfig(retry_from_step_id="ask", max_retries=3),
    )])
    with pytest.raises(RuntimeLimitExceeded):
        await task.run(context=TaskStepContext())
    assert ended.is_set()
    assert execute.await_count == 1


@pytest.mark.parametrize("saved", [float("inf"), float("nan"), True, "21600"])
def test_invalid_saved_deadline_is_refused(local_stores, saved):
    register_task_instance("task", 1, 1, instance_id="run")
    with pytest.raises(ValueError, match="finite timestamp"):
        PromptRuntime.start("run", "ask", 21600, saved_deadline=saved)


def test_checkpoint_copy_and_lower_limit_cannot_extend_deadline(local_stores, monkeypatch):
    register_task_instance("task", 1, 1, instance_id="resumed")
    monkeypatch.setattr("agent_env.task_step.runtime_limit.time.time", lambda: 2000)
    runtime = PromptRuntime.start("resumed", "ask", 21600, saved_deadline=22600)
    assert runtime.deadline == 22600
    assert start_step_runtime("resumed", "ask", 100) == 2100
    assert PromptRuntime.start("resumed", "ask", 21600).deadline <= 22600


@pytest.mark.asyncio
@pytest.mark.parametrize("opted_in", [False, True])
async def test_poll_cancellation_is_opt_in(monkeypatch, opted_in):
    poll = AsyncMock(side_effect=asyncio.CancelledError)
    cancel = AsyncMock()
    monkeypatch.setattr(protocol, "_poll", poll)
    monkeypatch.setattr(protocol, "cancel_a2a_task", cancel)
    with pytest.raises(asyncio.CancelledError):
        await protocol.poll_a2a_task("offline", "task", 21600, cancel_on_cancel=opted_in)
    assert cancel.await_count == int(opted_in)
