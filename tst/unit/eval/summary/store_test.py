"""An eval instance's summary through the stores: read from them (eval.summary.load), written through the driver's
lease as progress and then as final, read back as stored, and printed (cli.eval.summary_output)."""

from datetime import datetime, timezone
from types import SimpleNamespace

import pytest

from agent_env.cli.eval.summary_output import render_summary
from agent_env.config import configure, reset_config
from agent_env.eval import instance_store
from agent_env.eval.instance import Attempt, EvalInstanceStatus, SlotState, planned_slots
from agent_env.eval.lock import IntentLock, LockedRead, RoleModel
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
    fields.setdefault("id", type_)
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

    read = []

    def find(instance_id):
        read.append(instance_id)
        return SimpleNamespace(usage=[{"role": role, "model": model, "attempt": 1, "input_tokens": 10,
                                       "output_tokens": 1, "cost_usd": 0.01, "cost_source": "litellm@1.80.0",
                                       "partial": False} for role, model in usage.items()])

    monkeypatch.setattr(load.Task, "get", staticmethod(get_task))
    monkeypatch.setattr(load, "find_task_instance", find)
    made = instance(status=EvalInstanceStatus.RUNNING, intent=IntentLock(
        roles={"solver": RoleModel("opus", "config", None)}, overrides={}, result_rules_version=1, packages={}))
    instance_store.create_eval_instance(made, planned_slots(made.id, list(tasks), k=2))
    return SimpleNamespace(id=made.id, made=made, read=read)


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
    assert held.summary == progress.stored() and held.final_summary is None and held.summary["form"] == "stored"
    assert "in progress, as of" in render_summary(held, progress.to_dict())[0]
    assert progress.to_dict()["stats"]["runs"]["pending"] == 2

    _run(lease, "t1@2#1", 1, *graded(1.0))
    _run(lease, "t1@2#2", 1, *graded(0.0))
    final = read_summary_inputs(stored_eval.id).summarize(status=EvalInstanceStatus.FINISHED)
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


def test_each_tasks_solver_agent_is_the_runs_override_for_its_step_or_for_all_else_its_own_else_its_locks(stored_eval):
    inputs = read_summary_inputs(stored_eval.id)
    assert inputs.agents == {("t0", 1): "pi", ("t1", 2): None}
    assert [task.key for task in inputs.tasks] == [("t0", 1), ("t1", 2)]
    steps = [_step("deploy_agent", id="sim", agent_name="user", a2a_agent_id="sim"),
             _step("prompt_agent", id="ask", agent_name="solver", user_agent_name="user"),
             _step("install_agent", id="install", agent_name="solver", a2a_agent_id="codex")]
    assert solver_agent(steps, {}) == "codex"
    assert solver_agent(steps, {"a2a_agent_id": "pi"}) == "pi"
    assert solver_agent(steps, {"a2a_agent_id": "pi", "step_params": {"install": {"a2a_agent_id": "muse"}}}) == "muse"
    unset = [_step("deploy_agent", id="deploy", agent_name="solver", a2a_agent_id=None),
             _step("prompt_agent", id="ask", agent_name="solver")]
    read = SimpleNamespace(reads=[LockedRead("agent", "claude-code", 3), LockedRead("env", "mail", 1)])
    assert solver_agent(unset, {}, read) == "claude-code"
    both = SimpleNamespace(reads=[*read.reads, LockedRead("agent", "user-sim", 1)])
    assert solver_agent(unset, {}, both) is None


def test_a_driver_hands_back_its_plan_and_ledger_cache_and_its_final_summary_reads_every_ledger_again(
        stored_eval, monkeypatch):
    """A run can add usage after its result, as its teardown's executor spend, so the final summary reads afresh."""
    lease = instance_store.take_driver(stored_eval.id, instance_store.new_driver_holder())
    _run(lease, "t0@1#1", 1, *graded(1.0))
    lease.append_attempt("t0@1#2", Attempt("run-running", "inst-running"), n=1)
    first = read_summary_inputs(stored_eval.id)
    monkeypatch.setattr(load.Task, "get", staticmethod(lambda *key: pytest.fail("the plan was handed back")))
    cache, stored_eval.read[:] = {}, []
    read_summary_inputs(stored_eval.id, tasks=first.tasks, agents=first.agents, ledgers=cache)
    read_summary_inputs(stored_eval.id, tasks=first.tasks, agents=first.agents, ledgers=cache)
    assert stored_eval.read == ["inst-t0@1#1-1", "inst-running", "inst-running"] and list(cache) == ["inst-t0@1#1-1"]
    stored_eval.read[:] = []
    cache["inst-t0@1#1-1"] = []
    final = read_summary_inputs(stored_eval.id, tasks=first.tasks, agents=first.agents, ledgers=cache, final=True)
    assert stored_eval.read == ["inst-t0@1#1-1", "inst-running"] and cache["inst-t0@1#1-1"] == final.ledgers[
        "inst-t0@1#1-1"] != []


def test_a_task_the_store_lost_is_refused_naming_it(stored_eval, monkeypatch):
    monkeypatch.setattr(load.Task, "get", staticmethod(lambda task_id, version: (_ for _ in ()).throw(
        NotFoundError(task_id))))
    with pytest.raises(ValueError, match="plans t0 v1, which the task store no longer has"):
        read_summary_inputs(stored_eval.id)
    with pytest.raises(ValueError, match="no eval instance 'nope'"):
        read_summary_inputs("nope")


def test_the_text_refuses_the_stored_view_and_a_summary_version_it_doesnt_print(stored_eval):
    summary = read_summary_inputs(stored_eval.id).summarize()
    with pytest.raises(ValueError, match="rebuild the summary from the slots to print it"):
        render_summary(stored_eval.made, summary.stored())
    with pytest.raises(ValueError, match="prints summary version 1, not 2"):
        render_summary(stored_eval.made, {**summary.to_dict(), "summary_version": 2})
