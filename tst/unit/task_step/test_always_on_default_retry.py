"""An always_on step the task gives no ``retry_config`` is redone once from the first env deploy before it, so a failed
run, a turn that failed for an infrastructure reason or an attempt a dead worker lost, runs again on a fresh world. The
default is the step type's, never written into the stored task; a task's own ``retry_config`` wins."""
from __future__ import annotations

import pytest

from agent_env.task import Task
from agent_env.task.store import set_task_instance_store
from agent_env.task.task import substitute_seed_in_steps
from agent_env.task_step.context import AgentTurnInfraError, TaskStepContext
from agent_env.task_step.task_step import RetryConfig
from agent_env.task_step.task_steps import always_on as ao
from agent_env.task_step.task_steps.deploy_env import DeployEnvTaskStep
from tst.unit.task_step.retry_test import _FakeDeployEnv, _FlakyPrompt, _sqlite_store


def _steps(**settings):
    return [DeployEnvTaskStep(id="env", version=None, env_id="mail"),
            ao.AlwaysOnTaskStep("week", None, user_sim="linda", prompt_id="ask", agent_name="solver", **settings)]


def test_an_always_on_step_without_one_is_redone_once_from_the_env_deploy():
    task = Task(id="t", version=None, steps=_steps())

    assert task.retry_config_of(task.steps[1]) == RetryConfig("env", max_retries=1)
    assert task.retry_config_of(task.steps[1]).implied
    assert task.steps[1].retry_config is None


def test_the_default_is_not_written_into_the_stored_task_and_comes_back_on_load():
    stored = Task(id="t", version=None, steps=_steps()).to_dict()

    assert "retry_config" not in stored["steps"][1]
    assert Task.from_dict(stored).steps[1].retry_config == RetryConfig("env", max_retries=1)


def test_a_seeded_run_keeps_the_default():
    task = Task(id="t", version=None, steps=_steps())
    [_, seeded] = substitute_seed_in_steps(task.steps, {"name": "Linda"})

    assert task.retry_config_of(seeded) == RetryConfig("env", max_retries=1)


def test_a_seeded_run_works_its_defaults_out_from_its_seeded_steps():
    task = Task(id="t", version=None, steps=[DeployEnvTaskStep(id="env-<week>", version=None, env_id="mail"),
                                             ao.AlwaysOnTaskStep("week-<week>", None, user_sim="linda", prompt_id="ask",
                                                                 agent_name="solver")])
    seeded = substitute_seed_in_steps(task.steps, {"week": "3"})

    assert task._run_implied_retries(seeded) == {"week-3": RetryConfig("env-3", max_retries=1)}
    assert task._run_implied_retries(task.steps) == {"week-<week>": RetryConfig("env-<week>", max_retries=1)}


def test_a_seeded_run_of_a_task_that_takes_no_default_takes_none():
    steps = [DeployEnvTaskStep(id="env-<week>", version=None, env_id="mail"),
             ao.AlwaysOnTaskStep("week-<week>", None, user_sim="linda", prompt_id="ask", agent_name="solver")]
    task = Task(id="t", version=None, steps=steps, implied_retries=False)

    assert task._run_implied_retries(substitute_seed_in_steps(task.steps, {"week": "3"})) == {}


def test_a_tasks_own_retry_config_wins_and_is_stored():
    task = Task(id="t", version=None, steps=_steps(retry_config={"retry_from_step_id": "week", "max_retries": 0}))

    assert task.steps[1].retry_config == RetryConfig("week", max_retries=0)
    assert task.to_dict()["steps"][1]["retry_config"] == {"retry_from_step_id": "week", "max_retries": 0}


def test_an_always_on_step_with_no_env_deploy_before_it_takes_none():
    task = Task(id="t", version=None, steps=_steps()[1:])

    assert task.retry_config_of(task.steps[0]) is None


def test_no_default_when_a_step_it_depends_on_runs_beside_the_deploy_a_rollback_would_not_redo():
    steps = [DeployEnvTaskStep(id="env", version=None, env_id="mail", depends_on=[]),
             DeployEnvTaskStep(id="env-b", version=None, env_id="shop", depends_on=[]),
             ao.AlwaysOnTaskStep("week", None, depends_on=["env", "env-b"], user_sim="linda", prompt_id="ask",
                                 agent_name="solver")]

    assert (task := Task(id="t", version=None, steps=steps)).retry_config_of(task.steps[2]) is None


def test_the_default_holds_when_every_step_it_depends_on_comes_after_the_deploy():
    steps = [DeployEnvTaskStep(id="env", version=None, env_id="mail", depends_on=[]),
             DeployEnvTaskStep(id="env-b", version=None, env_id="shop", depends_on=["env"]),
             ao.AlwaysOnTaskStep("week", None, depends_on=["env", "env-b"], user_sim="linda", prompt_id="ask",
                                 agent_name="solver")]

    assert (task := Task(id="t", version=None, steps=steps)).retry_config_of(task.steps[2]) == RetryConfig("env")


def test_a_task_built_again_from_the_same_steps_reads_its_own_graph_not_the_last_tasks():
    env, week = DeployEnvTaskStep(id="env", version=None, env_id="mail"), _steps()[1]
    Task(id="t", version=None, steps=[env, week])
    beside = DeployEnvTaskStep(id="env-b", version=None, env_id="shop", depends_on=[])

    assert Task(id="t2", version=None, steps=[env, beside, week]).retry_config_of(week) is None


def test_a_task_built_from_the_same_steps_leaves_the_first_tasks_default_alone():
    env, week = DeployEnvTaskStep(id="env", version=None, env_id="mail"), _steps()[1]
    first = Task(id="t", version=None, steps=[env, week])
    Task(id="t2", version=None, steps=[env, DeployEnvTaskStep(id="env-b", version=None, env_id="shop", depends_on=[]),
                                        week])

    assert first.retry_config_of(week) == RetryConfig("env", max_retries=1)


def test_the_deploy_must_be_an_ancestor_not_just_an_earlier_step():
    steps = [DeployEnvTaskStep(id="env", version=None, env_id="mail"),
             ao.AlwaysOnTaskStep("week", None, depends_on=[], user_sim="linda", prompt_id="ask", agent_name="solver")]

    assert (task := Task(id="t", version=None, steps=steps)).retry_config_of(task.steps[1]) is None


class _AlwaysOnLike(_FlakyPrompt):
    """A step that takes always_on's default retry and fails its first attempts with ``error``."""

    type = ao.AlwaysOnTaskStep.type
    default_retry_config = ao.AlwaysOnTaskStep.default_retry_config

    def __init__(self, id: str, error: BaseException, fail_times: int = 1):
        super().__init__(id, fail_times=fail_times)
        self._error = error

    async def execute(self, context: TaskStepContext) -> TaskStepContext:
        try:
            return await super().execute(context)
        except RuntimeError:
            raise self._error from None


@pytest.fixture
def store(tmp_path):
    set_task_instance_store(store := _sqlite_store(tmp_path))
    try:
        yield store
    finally:
        set_task_instance_store(None)


@pytest.mark.asyncio
async def test_an_infra_failed_run_is_redeployed_and_run_again_once(store):
    deploy, week = _FakeDeployEnv("env"), _AlwaysOnLike("week", AgentTurnInfraError("gateway 502"))

    result = await Task(id="t", version=1, steps=[deploy, week]).run(context=TaskStepContext())

    assert deploy.deploy_calls == ["env", "env"]
    assert week.attempts == 2
    assert [p.response for p in result.prompt_responses] == ["attempt-2"]


@pytest.mark.asyncio
async def test_a_second_failure_fails_the_task(store):
    deploy, week = _FakeDeployEnv("env"), _AlwaysOnLike("week", AgentTurnInfraError("gateway 502"), fail_times=2)

    with pytest.raises(AgentTurnInfraError):
        await Task(id="t", version=1, steps=[deploy, week]).run(context=(ctx := TaskStepContext()))

    assert deploy.deploy_calls == ["env", "env"]
    assert week.attempts == 2
    assert store.get(ctx.instance_id).status == "failed"


@pytest.mark.asyncio
async def test_a_failure_that_isnt_infra_is_redone_once_too(store):
    deploy, week = _FakeDeployEnv("env"), _AlwaysOnLike("week", TypeError("user sim plugin broke"), fail_times=2)

    with pytest.raises(TypeError):
        await Task(id="t", version=1, steps=[deploy, week]).run(context=(ctx := TaskStepContext()))

    assert deploy.deploy_calls == ["env", "env"]
    assert week.attempts == 2
    assert store.get(ctx.instance_id).status == "failed"


@pytest.mark.asyncio
async def test_a_task_that_takes_no_default_retry_fails_without_redeploying(store):
    deploy, week = _FakeDeployEnv("env"), _AlwaysOnLike("week", AgentTurnInfraError("gateway 502"))
    Task(id="t", version=1, steps=[deploy, week])

    with pytest.raises(AgentTurnInfraError):
        await Task(id="t", version=1, steps=[deploy, week], implied_retries=False).run(context=TaskStepContext())

    assert deploy.deploy_calls == ["env"]
    assert week.attempts == 1
