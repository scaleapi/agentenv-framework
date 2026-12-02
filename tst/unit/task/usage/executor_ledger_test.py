"""A run's executors' usage in its ledger through ``Task.run`` and its teardown: the context's executor entry joins
the ledger as each step completes, each executor call counts once whichever step or attempt wrote it, and the
teardown writes the calls that came after the last step. Real LocalSqliteDocumentStore."""

from __future__ import annotations

import pytest

from agent_env.config import set_document_store
from agent_env.store import LocalSqliteDocumentStore
from agent_env.task.store import TaskInstanceStore, set_task_instance_store
from agent_env.task import teardown
from agent_env.task.task import Task
from agent_env.task.teardown import tear_down
from agent_env.task.usage.ledger import merged
from agent_env.env import env as env_module
from agent_env.task_step.task_steps.register_env_triggers import record_executor_usage
from agent_env.task_step.context import TaskStepContext
from agent_env.task_step.task_step import RetryConfig, TaskStep
from tst.unit.env.gateway_executor_calls_test import _call, _Gateway


@pytest.fixture
def store(tmp_path):
    set_document_store(LocalSqliteDocumentStore(str(tmp_path / "instances.db")))
    s = TaskInstanceStore()
    set_task_instance_store(s)
    try:
        yield s
    finally:
        set_task_instance_store(None)


class _Registers(TaskStep):
    """Sets the executors of ``env`` up, as register_env_triggers records it."""

    type = "registers"

    async def execute(self, context):
        context.metadata.setdefault("env_trigger_registrations", []).append(
            {"step_id": self.id, "env_id": "office", "added": [], "executor_agent_name": "elias",
             "executor_agent_names": []})
        return context


class _Asks(TaskStep):
    """A step whose agent an executor answers once, recording the executors' usage as it ends; it fails on the attempts
    ``fail_on`` names."""

    type = "asks"

    def __init__(self, id, env, *, fail_on=(), **kwargs):
        super().__init__(id, 1, **kwargs)
        self.env, self.fail_on, self.attempts = env, set(fail_on), 0

    async def execute(self, context):
        self.attempts += 1
        self.env.calls.append(_call())
        await record_executor_usage(context, [self.env])
        if self.attempts in self.fail_on:
            raise RuntimeError(f"{self.id} fails on attempt {self.attempts}")
        return context


class _Reads(TaskStep):
    type = "reads"

    def __init__(self, id, store, **kwargs):
        super().__init__(id, 1, **kwargs)
        self.store, self.seen = store, None

    async def execute(self, context):
        self.seen = _executors(self.store, context.instance_id)
        return context


def _executors(store, instance_id):
    return [(e["attempt"], e["step_id"], e["turns"]) for e in store.get(instance_id).usage if e["role"] == "executor"]


@pytest.mark.asyncio
async def test_the_executor_entry_joins_the_ledger_as_each_step_completes_and_counts_each_call_once(store):
    env = _Gateway()
    reads = _Reads("reads", store)
    steps = [_Registers("triggers", 1), _Asks("ask", env), reads, _Asks("follow-up", env)]

    context = await Task(id="t", version=1, steps=steps).run(context=TaskStepContext())

    assert reads.seen == [(None, "triggers", 1)]
    assert _executors(store, context.instance_id) == [(None, "triggers", 2)]
    assert store.get(context.instance_id).usage_total["input_tokens"] == 2000


@pytest.mark.asyncio
async def test_a_retried_span_counts_each_executor_call_once(store):
    env = _Gateway()
    steps = [_Registers("triggers", 1), _Asks("ask", env),
             _Asks("follow-up", env, fail_on={1}, retry_config=RetryConfig(retry_from_step_id="ask"))]

    context = await Task(id="t", version=1, steps=steps).run(context=TaskStepContext())

    assert len(env.calls) == 4
    assert _executors(store, context.instance_id) == [(None, "triggers", 4)]


@pytest.mark.asyncio
async def test_the_teardown_waits_for_a_reply_still_being_read(store, monkeypatch):
    monkeypatch.setattr(env_module, "EXECUTOR_CALLS_POLL_S", 0)
    env = _Gateway()
    context = await Task(id="t", version=1, steps=[_Registers("triggers", 1), _Asks("ask", env)]).run(
        context=TaskStepContext())
    env.reads, env.reading, env.arriving = 0, 2, [_call()]

    await tear_down(context, (), [env], timeout=5)

    assert _executors(store, context.instance_id) == [(None, "triggers", 2)]


@pytest.mark.asyncio
async def test_the_teardown_ends_the_recordings_while_it_waits_for_a_reply(store, monkeypatch):
    monkeypatch.setattr(env_module, "EXECUTOR_CALLS_POLL_S", 0)
    monkeypatch.setattr(teardown, "TEARDOWN_WAIT_SECONDS", 5)
    env = _Gateway()
    context = await Task(id="t", version=1, steps=[_Registers("triggers", 1), _Asks("ask", env)]).run(
        context=TaskStepContext())
    env.reads, env.reading, env.arriving = 0, 10**9, [_call()]

    async def end_open_recordings(context, env_ids):  # the reply lands only once the recordings have ended
        env.reading = 1

    monkeypatch.setattr(teardown, "end_open_recordings", end_open_recordings)
    await tear_down(context, (), [env], timeout=5)

    assert _executors(store, context.instance_id) == [(None, "triggers", 2)]


@pytest.mark.asyncio
async def test_the_teardown_writes_the_calls_that_came_after_the_last_step(store):
    env = _Gateway()
    context = await Task(id="t", version=1, steps=[_Registers("triggers", 1), _Asks("ask", env)]).run(
        context=TaskStepContext())
    env.calls.append(_call())

    await tear_down(context, (), [env], timeout=5)

    assert _executors(store, context.instance_id) == [(None, "triggers", 2)]


def test_a_gateways_executor_entry_replaces_its_last_one_and_another_gateways_is_kept():
    first = {"attempt": None, "step_id": "triggers", "role": "executor", "gateway_boot": "b1", "turns": 1}

    ledger = merged([first], [{**first, "turns": 2}, {**first, "gateway_boot": "b2", "turns": 1}])

    assert [(entry["gateway_boot"], entry["turns"]) for entry in ledger] == [("b1", 2), ("b2", 1)]


def test_a_write_of_an_earlier_list_never_takes_calls_back():
    later = {"attempt": None, "step_id": "triggers", "role": "executor", "gateway_boot": "b1", "gateway_version": 4,
             "turns": 2}

    ledger = merged([later], [{**later, "gateway_version": 2, "turns": 1}])

    assert [(entry["gateway_version"], entry["turns"]) for entry in ledger] == [(4, 2)]

