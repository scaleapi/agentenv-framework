"""``agent-env task diff`` lists what two attempts' run records differ in, exits by whether they ran the same thing, and
names what it can't compare."""

import asyncio
import importlib
import json
from dataclasses import replace

import pytest
from click.testing import CliRunner

from agent_env.a2a_agent import A2AAgent
from agent_env.cli.task.diff import _parse, diff
from agent_env.env.env import Env
from agent_env.eval.lock import RoleModel
from agent_env.task import Task
from agent_env.task.record_writer import flush_run_records
from agent_env.task.run_records import RunIntent, RunLock, RunRuntime, SandboxRecord, Stage, VerifierRecord
from agent_env.task.store import get_task_instance_store
from agent_env.task_step.context import TaskStepContext
from agent_env.task_step.task_step import TaskStep
from agent_env.task_step.task_steps.verifiers.verifier import Verification, VerifierTaskStep
from tst.util import entities

# The module, which the group's ``diff`` command shadows as an attribute of its package.
diff_module = importlib.import_module("agent_env.cli.task.diff")


class _Reads(TaskStep):
    """Reads an env and an agent at their latest, as a deploy does."""

    type = "task_diff_test_reads"
    entity_refs = ()

    @classmethod
    def from_dict(cls, data):
        return cls(**cls._base_from_dict(data))

    async def execute(self, context):
        await asyncio.to_thread(lambda: (Env.get("office"), A2AAgent.get("solver")))
        return context


class _Score(VerifierTaskStep):
    type = "task_diff_test_score"
    entity_refs = ()

    def __init__(self, *, threshold=0.5, **kwargs):
        super().__init__(**kwargs)
        self.threshold = threshold

    def to_dict(self):
        return {**super().to_dict(), "threshold": self.threshold}

    @classmethod
    def from_dict(cls, data):
        return cls(**cls._base_from_dict(data), threshold=data.get("threshold", 0.5))

    def verifier_settings(self, context):
        return {**super().verifier_settings(context), **self.step_param_overrides(context)}

    async def verify(self, context):
        return Verification(score=1.0)


@pytest.fixture(autouse=True)
def stores(local_stores):
    yield


def _instance(*attempts, sandboxes=()) -> str:
    """An instance whose attempts recorded the judge model and the threshold of each of ``attempts``, and created
    ``sandboxes``."""
    store = get_task_instance_store()
    instance_id = store.create_instance("t", 1, 1).instance_id
    for epoch, (judge, threshold) in enumerate(attempts):
        intent = RunIntent(task_id="t", task_version=1, content_hash="sha256:c", steps_hash="sha256:s",
                           roles={"judge": RoleModel(judge, "run", "models.example")}, result_rules_version=1)
        verifiers = {"score": VerifierRecord("grade", "agentenv-framework", "1.0", {"threshold": threshold})}
        store.record_run_records_sync(
            instance_id, RunRuntime(epoch, {"agentenv-framework": "1.0"}, "3.12.4", stage=Stage.FINISHED),
            RunLock(epoch, intent, verifiers, reads=[], sandboxes=list(sandboxes), stage=Stage.FINISHED))
    return instance_id


def _diff(*args):
    return CliRunner().invoke(diff, list(args))


def test_two_attempts_that_ran_the_same_thing_exit_0():
    result = _diff(_instance(("j", 0.5)), _instance(("j", 0.5)))
    assert result.exit_code == 0 and "no differences: the same thing ran" in result.output


def test_a_hard_difference_exits_1_and_a_verifier_settings_one_offers_a_regrade():
    result = _diff(_instance(("j", 0.5)), _instance(("k", 0.9)))

    assert result.exit_code == 1
    assert "hard   role model judge: j -> k" in result.output
    assert "hard   verifier settings score threshold: 0.5 -> 0.9  (regrade)" in result.output
    assert "2 hard, 0 soft, 0 never: they didn't run the same thing" in result.output
    assert "regrade one under the other's" in result.output


def test_one_instance_alone_compares_its_first_attempt_with_its_latest():
    instance_id = _instance(("j", 0.5), ("j", 0.5), ("k", 0.5))

    result = _diff(instance_id)

    assert result.exit_code == 1 and f"attempt 0 of {instance_id} -> attempt 2 of {instance_id}" in result.output


def test_an_attempt_is_named_after_its_instance_and_an_at_sign():
    instance_id = _instance(("j", 0.5), ("k", 0.5))

    assert _diff(f"{instance_id}@0", f"{instance_id}@0").exit_code == 0
    assert _diff(f"{instance_id}@0", f"{instance_id}@1").exit_code == 1
    assert _parse("@local/~/triage/runs-7f3a@2") == ("@local/~/triage/runs-7f3a", 2)
    assert _parse("@local/~/triage/runs-7f3a") == ("@local/~/triage/runs-7f3a", None)


def test_the_comparison_as_json():
    result = _diff(_instance(("j", 0.5)), _instance(("k", 0.5)), "--json")

    printed = json.loads(result.output)
    assert (result.exit_code, printed["like_for_like"], printed["regrade"]) == (1, False, False)
    assert printed["differences"] == [{"row": "role model", "key": ["judge"], "old": "j", "new": "k", "drift": "hard",
                                       "regrade": False}]


def test_a_deploy_a_fallback_served_on_another_provider_is_listed_and_ran_the_same_thing():
    local = SandboxRecord("deploy", "local", "container", None, "first")
    tried = SandboxRecord("deploy", "modal", "container", "linux/amd64", "m", served=False)

    result = _diff(_instance(("j", 0.5), sandboxes=[local]),
                   _instance(("j", 0.5), sandboxes=[tried, replace(local, sandbox_id="second")]))

    assert result.exit_code == 0, result.output
    assert ('never  sandboxes created deploy: ["local container"] -> '
            '["local container", "modal container linux/amd64 (discarded)"]') in result.output
    assert "0 hard, 0 soft, 1 never: the same thing ran" in result.output


@pytest.mark.parametrize("args, message", [
    (["nowhere"], "no task instance 'nowhere'"),
    (["ONE"], "has records of 1 attempt; name a second instance"),
    (["ONE@3", "ONE"], "has no records of attempt 3"),
    (["ONE@0"], "name a second attempt to compare attempt 0 with"),
])
def test_what_cant_be_compared_exits_2_and_says_why(args, message):
    instance_id = _instance(("j", 0.5))

    result = _diff(*[arg.replace("ONE", instance_id) for arg in args])

    assert result.exit_code == 2 and message in result.output


def test_a_store_that_fails_exits_2_never_1_which_is_a_verdict(monkeypatch):
    def unreachable(instance_id):
        raise ConnectionError("the store is unreachable")

    monkeypatch.setattr(diff_module, "find_task_instance", unreachable)
    result = _diff("one", "two")

    assert result.exit_code == 2 and "ConnectionError: the store is unreachable" in result.output


def test_two_runs_of_a_task_with_different_step_params_and_a_resume_of_one():
    """Records real runs wrote, through Task.run: a run with another verifier threshold differs in its override and
    its verifier's settings; a resume that reruns only the verifier, reading nothing, ran the same thing as its first
    attempt, what only the first read not compared."""
    entities.office()
    task = Task(id="t", version=1, steps=[_Reads(id="reads", version=None),
                                          _Score(id="score", version=None, verifier_id="score")])

    def run(**kwargs):
        context = TaskStepContext(metadata={"user_overrides": kwargs.pop("overrides", {})})
        asyncio.run(task.run(context=context, **kwargs))
        assert flush_run_records(10)
        return context.instance_id

    first = run()
    other = run(overrides={"step_params": {"score": {"threshold": 0.9}}})
    run(instance_id=first, start_step=1)

    differs = _diff(first, other)
    resumed = _diff(first)

    assert differs.exit_code == 1, differs.output
    assert "hard   override step_params score threshold: - -> 0.9" in differs.output
    assert "verifier settings score threshold: 0.5 -> 0.9  (regrade)" in differs.output
    assert resumed.exit_code == 0 and f"attempt 0 of {first} -> attempt 1 of {first}" in resumed.output
    assert 'never  steps it ran: ["reads", "score"] -> ["score"]' in resumed.output
    assert "not compared: entity version of " in resumed.output
    assert "only one of them read it, and they didn't both run and complete" in resumed.output
    assert "0 hard, 0 soft, 1 never: the same thing ran, in what both recorded" in resumed.output
