"""An eval instance's summary through the stores: read from them (eval.summary.load), written through the driver's
lease as progress and then as final, read back as stored, and printed (cli.eval.summary_output)."""

from datetime import datetime, timezone
from types import SimpleNamespace

import pytest

from agent_env.cli.eval.summary_output import render_summary
from agent_env.config import configure, reset_config
from agent_env.eval import instance_store
from agent_env.eval.instance import Attempt, EvalInstanceStatus, SlotState, planned_slots
from agent_env.eval.lock import IntentLock, RoleModel
from agent_env.eval.summary import load
from agent_env.eval.summary.load import read_summary_inputs, solver_agent
from agent_env.store import LocalSqliteDocumentStore
from agent_env.store.base import NotFoundError
from tst.unit.eval.summary.helpers import graded, instance, result

NOW = datetime(2026, 12, 16, 11, 0, tzinfo=timezone.utc)


@pytest.fixture
def sqlite(tmp_path):
    configure(document_store=LocalSqliteDocumentStore(str(tmp_path / "documents.db")))
    yield
    reset_config()


def _step(type_, **fields):
    return SimpleNamespace(type=type_, agent_name=fields.pop("agent_name", None), **fields)


def _task(task_id, version, agent=None):
    steps = [_step("deploy_agent", agent_name="solver", a2a_agent_id=agent),
             _step("prompt_agent", agent_name="solver"),
             _step("rubrics_verifier", id="check", verifier_id="check", can_be_reward=True)]
    return SimpleNamespace(id=task_id, version=version, steps=steps, headline_verifiers=None)


@pytest.fixture
def stored_eval(sqlite, monkeypatch):
    """An eval instance of two tasks × two runs in a SQLite store, its tasks and runs' usage stood in for."""
    tasks = {("t0", 1): _task("t0", 1, "pi"), ("t1", 2): _task("t1", 2)}
    usage = {"solver": "opus", "judge": "sonnet"}

    def get_task(task_id, version):
        if (task_id, version) not in tasks:
            raise NotFoundError(task_id)
        return tasks[(task_id, version)]

    monkeypatch.setattr(load.Task, "get", staticmethod(get_task))
    monkeypatch.setattr(load, "find_task_instance", lambda instance_id: SimpleNamespace(usage=[
        {"role": role, "model": model, "attempt": 1, "input_tokens": 10, "output_tokens": 1, "cost_usd": 0.01,
         "cost_source": "litellm@1.80.0", "partial": False} for role, model in usage.items()]))
    made = instance(status=EvalInstanceStatus.RUNNING, intent=IntentLock(
        roles={"solver": RoleModel("opus", "config", None)}, overrides={}, result_rules_version=1, packages={}))
    instance_store.create_eval_instance(made, planned_slots(made.id, list(tasks), k=2))
    return made


def _run(lease, slot_id, n, state, outcome):
    lease.append_attempt(slot_id, Attempt(f"run-{slot_id}-{n}", f"inst-{slot_id}-{n}"), n=n)
    lease.end_attempt(slot_id, f"run-{slot_id}-{n}", state, outcome)


def test_a_summary_written_under_the_lease_is_progress_and_the_one_written_as_it_is_released_is_final(stored_eval):
    lease = instance_store.take_driver(stored_eval.id, instance_store.new_driver_holder())
    _run(lease, "t0@1#1", 1, *graded(1.0))
    _run(lease, "t0@1#2", 1, SlotState.UNGRADED, result("ungraded", cause="infra_environment"))
    _run(lease, "t0@1#2", 2, *graded(0.5))
    progress = read_summary_inputs(stored_eval.id).summarize()
    lease.update(summary=progress.stored())
    held = instance_store.get_eval_instance(stored_eval.id)
    assert held.summary == progress.stored() and held.final_summary is None
    assert "in progress, as of" in render_summary(held, progress.to_dict())[0]
    assert progress.to_dict()["stats"]["runs"]["pending"] == 2

    _run(lease, "t1@2#1", 1, *graded(1.0))
    _run(lease, "t1@2#2", 1, *graded(0.0))
    lease.update(status=EvalInstanceStatus.FINISHED)
    inputs = read_summary_inputs(stored_eval.id)
    final = inputs.summarize()
    lease.release(status=EvalInstanceStatus.FINISHED, summary=final.stored())
    done = instance_store.get_eval_instance(stored_eval.id)
    assert done.final_summary == final.stored()
    rebuilt = read_summary_inputs(stored_eval.id).summarize()
    assert {**rebuilt.stored(), "computed_at": None} == {**done.final_summary, "computed_at": None}
    assert final.to_dict()["usage"]["cost_usd"] == pytest.approx(5 * 0.02)
    lines = render_summary(done, rebuilt.to_dict())
    assert lines[0].startswith("evals/mail v4 · instance evals/mail-abcd1234 · finished in ") and lines[0].endswith(
        "· 2 tasks × 2 runs")
    assert lines[1] == "agent pi on opus · judge sonnet · stats v1, tasks independent · result rules 1"
    assert any(line.startswith("cost: $0.1000") for line in lines)


def test_reading_takes_each_tasks_solver_agent_unless_the_run_overrode_it(stored_eval):
    inputs = read_summary_inputs(stored_eval.id)
    assert inputs.agents == {("t0", 1): "pi", ("t1", 2): None}
    assert [task.key for task in inputs.tasks] == [("t0", 1), ("t1", 2)]
    assert solver_agent([_step("deploy_agent", agent_name="user", a2a_agent_id="sim"),
                         _step("prompt_agent", agent_name="solver", user_agent_name="user"),
                         _step("install_agent", agent_name="solver", a2a_agent_id="codex")]) == "codex"


def test_a_task_the_store_lost_is_refused_naming_it(stored_eval, monkeypatch):
    monkeypatch.setattr(load.Task, "get", staticmethod(lambda task_id, version: (_ for _ in ()).throw(
        NotFoundError(task_id))))
    with pytest.raises(ValueError, match="plans t0 v1, which the task store no longer has"):
        read_summary_inputs(stored_eval.id)
    with pytest.raises(ValueError, match="no eval instance 'nope'"):
        read_summary_inputs("nope")


def test_the_text_refuses_a_summary_stored_without_its_lists(stored_eval):
    stored = read_summary_inputs(stored_eval.id).summarize().stored()
    with pytest.raises(ValueError, match="rebuild it from the slots to print it"):
        render_summary(stored_eval, stored)
