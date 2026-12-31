"""The agent task a prompt step gave up on without its cancel landing is kept on the run's instance, and the step's next
try ends it before sending, failing while the agent it was sent to still can't be reached. Real LocalSqliteDocumentStore."""

import logging

import pytest

from agent_env.a2a_agent.protocol import AgentUnreachableError
from agent_env.config import get_config, set_document_store
from agent_env.store import LocalSqliteDocumentStore
from agent_env.store.document_store import Filter
from agent_env.task import store as task_store
from agent_env.task.store import TaskInstanceStore, register_task_instance
from agent_env.task_step import unended_agent_tasks as unended


@pytest.fixture
def instance_id(tmp_path):
    set_document_store(LocalSqliteDocumentStore(str(tmp_path / "instances.db")))
    return TaskInstanceStore().create_instance("task", 1, 1).instance_id


@pytest.fixture
def agent(monkeypatch):
    """Cancels sent, as (url, task id); ``unreachable`` holds the URLs whose cancel doesn't land."""
    class Agent:
        cancels: list = []
        unreachable: set = set()

    async def cancel(url, task_id):
        Agent.cancels.append((url, task_id))
        return url not in Agent.unreachable

    Agent.cancels, Agent.unreachable = [], set()
    monkeypatch.setattr(unended.protocol, "cancel_a2a_task", cancel)
    return Agent


def _gave_up(task_id="t-1", canceled=False):
    return AgentUnreachableError("stopped answering", task_id=task_id, canceled=canceled)


def _kept(instance_id):
    doc = get_config().get_document_store().find_one(task_store.TASK_INSTANCES_COLLECTION, Filter.of(instance_id=instance_id))
    return doc.get(unended.UNENDED_AGENT_TASKS_KEY) or []


def test_it_writes_the_task_stores_collection_under_its_counter():
    assert (unended.TASK_INSTANCES_COLLECTION, unended.REV) == (task_store.TASK_INSTANCES_COLLECTION, task_store._REV)


@pytest.mark.asyncio
async def test_a_task_whose_cancel_never_landed_is_ended_by_the_next_try(instance_id, agent):
    await unended.remember(instance_id, "solve", "solver", "http://solver", _gave_up())

    assert _kept(instance_id) == [{"step_id": "solve", "agent_name": "solver", "a2a_url": "http://solver", "task_id": "t-1"}]

    await unended.end(instance_id, "solve", "solver", "http://solver", "sb-1")

    assert agent.cancels == [("http://solver", "t-1")]
    assert _kept(instance_id) == []


@pytest.mark.asyncio
async def test_a_task_whose_cancel_landed_is_not_kept(instance_id, agent):
    await unended.remember(instance_id, "solve", "solver", "http://solver", _gave_up(canceled=True))
    await unended.end(instance_id, "solve", "solver", "http://solver", "sb-1")

    assert _kept(instance_id) == []
    assert agent.cancels == []


@pytest.mark.asyncio
async def test_a_poll_that_ran_out_of_time_without_its_cancel_landing_is_kept(instance_id, agent):
    timed_out = TimeoutError("A2A task t-1 did not complete within 60s")
    timed_out.task_id, timed_out.canceled = "t-1", False
    await unended.remember(instance_id, "solve", "solver", "http://solver", timed_out)

    assert _kept(instance_id) == [{"step_id": "solve", "agent_name": "solver", "a2a_url": "http://solver", "task_id": "t-1"}]


@pytest.mark.asyncio
async def test_a_timeout_that_names_no_task_is_not_kept(instance_id, agent):
    await unended.remember(instance_id, "solve", "solver", "http://solver", TimeoutError("timed out"))

    assert _kept(instance_id) == []


@pytest.mark.asyncio
async def test_while_its_agent_still_cant_be_reached_the_next_try_fails_and_keeps_it(instance_id, agent):
    await unended.remember(instance_id, "solve", "solver", "http://solver", _gave_up())
    agent.unreachable.add("http://solver")

    with pytest.raises(AgentUnreachableError, match="sandbox sb-1 still can't be reached to cancel task t-1") as raised:
        await unended.end(instance_id, "solve", "solver", "http://solver", "sb-1")

    assert (raised.value.task_id, raised.value.canceled) == ("t-1", False)
    assert [e["task_id"] for e in _kept(instance_id)] == ["t-1"]

    agent.unreachable.clear()
    await unended.end(instance_id, "solve", "solver", "http://solver", "sb-1")

    assert agent.cancels == [("http://solver", "t-1")] * 2
    assert _kept(instance_id) == []


@pytest.mark.asyncio
async def test_one_kept_for_another_deployment_is_asked_to_cancel_but_never_fails_the_try(instance_id, agent):
    await unended.remember(instance_id, "solve", "solver", "http://old-solver", _gave_up())
    agent.unreachable.add("http://old-solver")

    await unended.end(instance_id, "solve", "solver", "http://new-solver", "sb-2")

    assert agent.cancels == [("http://old-solver", "t-1")]
    assert _kept(instance_id) == []


@pytest.mark.asyncio
async def test_each_step_and_agent_keeps_its_own_and_a_later_give_up_replaces_it(instance_id, agent):
    await unended.remember(instance_id, "solve", "solver", "http://solver", _gave_up("t-1"))
    await unended.remember(instance_id, "check", "solver", "http://solver", _gave_up("t-2"))
    await unended.remember(instance_id, "solve", "critic", "http://critic", _gave_up("t-3"))
    await unended.remember(instance_id, "solve", "solver", "http://solver", _gave_up("t-4"))

    await unended.end(instance_id, "solve", "solver", "http://solver", "sb-1")

    assert agent.cancels == [("http://solver", "t-4")]
    assert sorted(e["task_id"] for e in _kept(instance_id)) == ["t-2", "t-3"]


@pytest.mark.asyncio
async def test_a_re_registered_run_keeps_it(instance_id, agent):
    await unended.remember(instance_id, "solve", "solver", "http://solver", _gave_up())

    register_task_instance("task", 1, 1, instance_id=instance_id)

    assert [e["task_id"] for e in _kept(instance_id)] == ["t-1"]


@pytest.mark.asyncio
async def test_without_an_instance_nothing_is_kept_or_ended(tmp_path, agent):
    set_document_store(LocalSqliteDocumentStore(str(tmp_path / "instances.db")))

    await unended.remember(None, "solve", "solver", "http://solver", _gave_up())
    await unended.end(None, "solve", "solver", "http://solver", "sb-1")
    await unended.remember("ti-missing", "solve", "solver", "http://solver", _gave_up())
    await unended.end("ti-missing", "solve", "solver", "http://solver", "sb-1")

    assert agent.cancels == []


@pytest.mark.asyncio
async def test_a_store_that_fails_is_logged_and_the_try_sends_as_it_would_have(instance_id, agent, monkeypatch, caplog):
    class Broken:
        def get_document_store(self):
            raise ConnectionError("store down")

    monkeypatch.setattr(unended, "get_config", Broken)

    with caplog.at_level(logging.WARNING, logger=unended.__name__):
        await unended.remember(instance_id, "solve", "solver", "http://solver", _gave_up())
        await unended.end(instance_id, "solve", "solver", "http://solver", "sb-1")

    assert "Couldn't keep task t-1 of step 'solve'" in caplog.text
    assert "Couldn't read the task an earlier try of step 'solve' left unended" in caplog.text
    assert agent.cancels == []
