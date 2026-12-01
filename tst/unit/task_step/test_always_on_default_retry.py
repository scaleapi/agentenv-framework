"""An always_on step the task gives no ``retry_config`` is redone once from the first env deploy before it, so a turn
that failed for an infrastructure reason, or an attempt a dead worker lost, runs again on a fresh world. The default is
the step type's, never written into the stored task; a task's own ``retry_config`` wins."""
from __future__ import annotations

from agent_env.task import Task
from agent_env.task.task import substitute_seed_in_steps
from agent_env.task_step.task_step import RetryConfig
from agent_env.task_step.task_steps import always_on as ao
from agent_env.task_step.task_steps.deploy_env import DeployEnvTaskStep


def _steps(**settings):
    return [DeployEnvTaskStep(id="env", version=None, env_id="mail"),
            ao.AlwaysOnTaskStep("week", None, user_sim="linda", prompt_id="ask", agent_name="solver", **settings)]


def test_an_always_on_step_without_one_is_redone_once_from_the_env_deploy():
    task = Task(id="t", version=None, steps=_steps())

    assert task.steps[1].retry_config == RetryConfig("env", max_retries=1)
    assert task.steps[1].retry_config.implied


def test_the_default_is_not_written_into_the_stored_task_and_comes_back_on_load():
    stored = Task(id="t", version=None, steps=_steps()).to_dict()

    assert "retry_config" not in stored["steps"][1]
    assert Task.from_dict(stored).steps[1].retry_config == RetryConfig("env", max_retries=1)


def test_a_seeded_run_keeps_the_default():
    [_, seeded] = substitute_seed_in_steps(Task(id="t", version=None, steps=_steps()).steps, {"name": "Linda"})

    assert seeded.retry_config == RetryConfig("env", max_retries=1) and seeded.retry_config.implied


def test_a_tasks_own_retry_config_wins_and_is_stored():
    task = Task(id="t", version=None, steps=_steps(retry_config={"retry_from_step_id": "week", "max_retries": 0}))

    assert task.steps[1].retry_config == RetryConfig("week", max_retries=0)
    assert task.to_dict()["steps"][1]["retry_config"] == {"retry_from_step_id": "week", "max_retries": 0}


def test_an_always_on_step_with_no_env_deploy_before_it_takes_none():
    task = Task(id="t", version=None, steps=_steps()[1:])

    assert task.steps[0].retry_config is None


def test_no_default_when_a_step_it_depends_on_runs_beside_the_deploy_a_rollback_would_not_redo():
    steps = [DeployEnvTaskStep(id="env", version=None, env_id="mail", depends_on=[]),
             DeployEnvTaskStep(id="env-b", version=None, env_id="shop", depends_on=[]),
             ao.AlwaysOnTaskStep("week", None, depends_on=["env", "env-b"], user_sim="linda", prompt_id="ask",
                                 agent_name="solver")]

    assert Task(id="t", version=None, steps=steps).steps[2].retry_config is None


def test_the_default_holds_when_every_step_it_depends_on_comes_after_the_deploy():
    steps = [DeployEnvTaskStep(id="env", version=None, env_id="mail", depends_on=[]),
             DeployEnvTaskStep(id="env-b", version=None, env_id="shop", depends_on=["env"]),
             ao.AlwaysOnTaskStep("week", None, depends_on=["env", "env-b"], user_sim="linda", prompt_id="ask",
                                 agent_name="solver")]

    assert Task(id="t", version=None, steps=steps).steps[2].retry_config == RetryConfig("env", max_retries=1)


def test_the_deploy_must_be_an_ancestor_not_just_an_earlier_step():
    steps = [DeployEnvTaskStep(id="env", version=None, env_id="mail"),
             ao.AlwaysOnTaskStep("week", None, depends_on=[], user_sim="linda", prompt_id="ask", agent_name="solver")]

    assert Task(id="t", version=None, steps=steps).steps[1].retry_config is None
