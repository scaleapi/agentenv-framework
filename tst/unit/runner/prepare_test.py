"""prepare_run: what every runner hands Task.run() for a run record, a new run or one that continues a stored
instance, and the refusal of an instance of another task or version."""

import pytest

from agent_env.runner.prepare import prepare_run
from agent_env.runner.runner import RunRecord
from agent_env.task import Task
from agent_env.task.store import register_task_instance, seed_task_instance_context
from agent_env.task_step.context import TaskStepContext


@pytest.fixture
def gets(local_stores, monkeypatch):
    """The (task id, version) of each Task.get, which returns a stand-in task."""
    calls = []
    monkeypatch.setattr(Task, "get", classmethod(lambda cls, tid, ver=None: calls.append((tid, ver)) or "task"))
    return calls


def _record(task_id="t1", task_version=None, metadata=None):
    return RunRecord(run_id="run-1", runner="remote", task_id=task_id, task_version=task_version,
                     instance_id="inst-1", overrides={"metadata": metadata or {}})


def test_a_new_run_gets_a_fresh_context_carrying_its_metadata_and_identity(gets):
    task, context, start_step = prepare_run(_record(task_version=2, metadata={"tag": "x"}))

    assert (task, start_step, gets) == ("task", 0, [("t1", 2)])
    assert context.metadata == {"tag": "x", "workflow_id": "run-1", "instance_id": "inst-1", "runner": "remote"}


def test_a_run_given_a_stored_instance_continues_it_at_its_start_step(gets):
    register_task_instance("t1", 3, 2, 1, instance_id="inst-1")
    seed_task_instance_context("inst-1", TaskStepContext(metadata={"done": "s0"}))

    _, context, start_step = prepare_run(_record(metadata={"start_step": 1}))

    assert (start_step, context.metadata["done"], context.metadata["workflow_id"], gets) == (1, "s0", "run-1",
                                                                                            [("t1", 3)])


@pytest.mark.parametrize("task_id, task_version", [("t2", None), ("t1", 4)])
def test_an_instance_of_another_task_or_version_is_refused(gets, task_id, task_version):
    register_task_instance("t1", 3, 2, instance_id="inst-1")

    with pytest.raises(ValueError, match="is a run of t1 v3, not of "):
        prepare_run(_record(task_id=task_id, task_version=task_version))
    assert gets == []
