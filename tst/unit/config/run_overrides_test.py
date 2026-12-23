"""What a run's overrides name for each role: its model, endpoint and key, read alike by the steps that call the
role's model and by an eval's intent lock; and the credentials a record of them leaves out."""

import pytest

from agent_env.config.model import (
    JUDGE_FALLBACK_MODEL,
    ModelRole,
    ModelSource,
    role_model_overrides,
    run_api_key,
    run_endpoint,
    run_model,
    without_credentials,
)
from agent_env.task_step.context import credential_key, regraft_redacted_keys, strip_redacted_keys
from tst.util.config import install_model_config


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


def test_plugin_role_overrides_and_builtin_aliases():
    overrides = {"role_models": {"translator": "mapped"}, "role_endpoints": {"translator": "mapped-base"},
                 "role_api_keys": {"translator": "mapped-key"}, "litellm_base_url": "base", "litellm_api_key": "key",
                 "agent_model": "solver-model", "user_model": "sim-model"}

    def settings(role):
        return run_model(role, overrides), run_endpoint(role, overrides), run_api_key(role, overrides)

    assert settings("generator") == (None, "base", "key")
    assert settings("translator") == ("mapped", "mapped-base", "mapped-key")
    overrides.update(translator_model="direct", translator_litellm_base_url="other", translator_litellm_api_key="own")
    assert settings("translator") == ("direct", "other", "own")
    assert settings("agent") == settings("solver") == ("solver-model", "base", "key")
    assert settings("user") == settings("user_simulator") == ("sim-model", "base", "key")


def test_config_and_fallbacks_for_role_names(monkeypatch):
    config = install_model_config(monkeypatch, default="default", roles={"generator": "custom"})
    assert config.resolve_model("generator").model == "custom"
    assert config.resolve_model("translator").source == ModelSource.CONFIG_DEFAULT
    assert config.resolve_model("agent").role is ModelRole.SOLVER
    for name in ("user", "user_simulator"):
        assert config.resolve_model(name).model is None
        assert config.resolve_model(name, run="override").role is ModelRole.USER_SIMULATOR
    config = install_model_config(monkeypatch)
    assert config.resolve_model("judge").model == JUDGE_FALLBACK_MODEL
    assert config.resolve_model("translator").model is None


def test_plugin_role_credentials_are_removed_from_records_and_restored_only_in_memory():
    overrides = {"image_gen_litellm_base_url": "https://u:p@a.example:443/a?key=x",
                 "role_endpoints": {"translator": "https://u:p@b.example/v1?q=x"},
                 "generator_litellm_api_key": "env:PUBLIC_REF", "image_gen_litellm_api_key": "env:KEY?value",
                 "role_api_keys": {"translator": "value"}}
    assert without_credentials(strip_redacted_keys({"nested": [overrides]})) == {"nested": [{
        "image_gen_litellm_base_url": "a.example:443", "role_endpoints": {"translator": "b.example"},
        "generator_litellm_api_key": "env:PUBLIC_REF"}]}
    assert credential_key("image_gen_litellm_api_key") and credential_key("role_api_keys")
    target = {}
    regraft_redacted_keys({"outer": overrides}, target)
    assert target["outer"]["role_api_keys"] == {"translator": "value"}
    assert target["outer"]["image_gen_litellm_api_key"] == "env:KEY?value"
