"""What a run's overrides name for each role: its model, endpoint and key, read alike by the steps that call the
role's model and by an eval's intent lock; and the credentials a record of them leaves out."""

import pytest

from agent_env.config.model import (
    ModelRole,
    role_model_overrides,
    run_api_key,
    run_endpoint,
    run_model,
    without_credentials,
)


def test_each_role_reads_its_own_model_and_a_judge_falls_back_to_the_runs_endpoint_and_key():
    overrides = {"agent_model": "s", "user_model": "u", "judge_model": "j", "litellm_base_url": "https://run.example",
                 "litellm_api_key": "env:RUN_KEY"}

    assert [run_model(role, overrides) for role in ModelRole] == ["s", "u", "j"]
    assert {run_endpoint(role, overrides) for role in ModelRole} == {"https://run.example"}
    assert {run_api_key(role, overrides) for role in ModelRole} == {"env:RUN_KEY"}


def test_a_judges_own_endpoint_and_key_win_for_the_judge_alone():
    overrides = {"litellm_base_url": "https://run.example", "judge_litellm_base_url": "https://judge.example",
                 "litellm_api_key": "env:RUN_KEY", "judge_litellm_api_key": "env:JUDGE_KEY"}

    assert run_endpoint(ModelRole.JUDGE, overrides) == "https://judge.example"
    assert run_api_key(ModelRole.JUDGE, overrides) == "env:JUDGE_KEY"
    assert run_endpoint(ModelRole.SOLVER, overrides) == "https://run.example"
    assert run_api_key(ModelRole.USER_SIMULATOR, overrides) == "env:RUN_KEY"


@pytest.mark.parametrize("role", list(ModelRole))
def test_overrides_that_name_nothing_name_none(role):
    empty = {"agent_model": "", "user_model": None, "judge_model": "", "litellm_base_url": ""}
    assert (run_model(role, empty), run_endpoint(role, empty), run_api_key(role, empty)) == (None, None, None)


def test_the_cli_names_only_the_models_it_was_given():
    assert role_model_overrides("u", None) == {"user_model": "u"}
    assert role_model_overrides(judge_model="j") == {"judge_model": "j"}
    assert role_model_overrides() == {}


def test_a_record_keeps_no_user_or_password_of_any_url_and_each_endpoint_as_its_host():
    recorded = without_credentials({
        "litellm_base_url": "https://u:p@models.example:8443/v1", "judge_model": "j", "n": 3,
        "step_params": {"deploy": {"judge_litellm_base_url": "https://u:p@judges.example/v1",
                                   "env_vars": {"HOOK": "https://bot:tok@hooks.example/x?a=1"},
                                   "urls": ["https://u@files.example/f", "plain text", "env:BASE"]}}})

    assert recorded == {
        "litellm_base_url": "models.example:8443", "judge_model": "j", "n": 3,
        "step_params": {"deploy": {"judge_litellm_base_url": "judges.example",
                                   "env_vars": {"HOOK": "https://hooks.example/x?a=1"},
                                   "urls": ["https://files.example/f", "plain text", "env:BASE"]}}}
