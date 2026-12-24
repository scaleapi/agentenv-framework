"""Config.resolve_reference: the resolver a step applies to a per-run secret given by reference."""

import asyncio
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from agent_env.config import ConfigError, get_config, reset_config
from agent_env.config.describe import describe_config
from agent_env.providers.sandbox_providers.lume.provider import LumeSandboxProvider
from agent_env.providers.sandbox_providers.modal_sandbox import ModalSandboxProvider
from agent_env.store.secret_store import LocalSecretStore, SecretStore


def _sections(report):
    return {section.name: section for section in report.sections}


def test_an_env_reference_resolves_and_anything_else_passes_through(monkeypatch):
    monkeypatch.setenv("PER_RUN_KEY", "sk-from-env")
    config = get_config()
    assert config.resolve_reference("env:PER_RUN_KEY") == "sk-from-env"
    assert config.resolve_reference("sk-plain") == "sk-plain"
    assert config.resolve_reference(None) is None


class _TwoSecrets(SecretStore):
    def get(self, name):
        return {"run_key": "sk-run", "host_only": "host-secret"}.get(name)

    def referenceable(self, name):
        return name != "host_only"


@pytest.fixture
def host_with_limits(tmp_path, monkeypatch):
    (tmp_path / "config.toml").write_text('[references]\nenv = ["PER_RUN_KEY"]\n')
    monkeypatch.setenv("AGENT_ENV_CONFIG", str(tmp_path / "config.toml"))
    monkeypatch.setenv("PER_RUN_KEY", "sk-from-env")
    monkeypatch.setenv("HOST_ONLY", "host-value")
    reset_config()
    config = get_config()
    config.set_secret_store(_TwoSecrets())
    yield config
    reset_config()


def test_a_reference_names_only_what_the_host_allows(host_with_limits):
    config = host_with_limits

    assert config.resolve_reference("env:PER_RUN_KEY") == "sk-from-env"
    assert config.resolve_reference("secret:run_key") == "sk-run"
    assert config.resolve_reference({"a": ["secret:run_key"]}) == {"a": ["sk-run"]}
    for refused in ("env:HOST_ONLY", "env:HOST_ONLY?fallback", "secret:host_only", "secret:host_only?fallback"):
        with pytest.raises(ConfigError) as failure:
            config.resolve_reference(refused)
        assert refused.split("?")[0] in str(failure.value)
        assert "host-" not in str(failure.value) and "fallback" not in str(failure.value)
    for nested in ({"settings": ["env:HOST_ONLY"]}, {"settings": ["secret:host_only"]}):
        with pytest.raises(ConfigError):
            config.resolve_reference(nested)


def test_a_reference_in_the_hosts_own_config_names_anything(host_with_limits):
    config = host_with_limits

    assert config.resolve_reference("env:HOST_ONLY", trusted=True) == "host-value"
    assert config.resolve_reference("secret:host_only", trusted=True) == "host-secret"


def test_an_empty_list_allows_no_variable(tmp_path, monkeypatch):
    (tmp_path / "config.toml").write_text("[references]\nenv = []\n")
    monkeypatch.setenv("AGENT_ENV_CONFIG", str(tmp_path / "config.toml"))
    monkeypatch.setenv("PER_RUN_KEY", "sk-from-env")
    reset_config()
    try:
        with pytest.raises(ConfigError):
            get_config().resolve_reference("env:PER_RUN_KEY")
    finally:
        reset_config()


def test_a_steps_model_params_resolve_under_the_same_limits(host_with_limits):
    config = host_with_limits

    assert config.get_model_params({"key": "secret:run_key", "n": 2})["key"] == "sk-run"
    for refused in ("env:HOST_ONLY", "secret:host_only"):
        with pytest.raises(ConfigError):
            config.get_model_params({"key": refused})


def test_the_local_store_reads_no_variable_the_list_leaves_out(tmp_path, monkeypatch):
    (tmp_path / "config.toml").write_text('[references]\nenv = ["PER_RUN_KEY"]\n')
    monkeypatch.setenv("AGENT_ENV_CONFIG", str(tmp_path / "config.toml"))
    monkeypatch.setenv("PER_RUN_KEY", "sk-from-env")
    monkeypatch.setenv("HOST_ONLY", "host-value")
    reset_config()
    try:
        config = get_config()
        config.set_secret_store(LocalSecretStore({"in_file": "file-value"}))
        assert config.resolve_reference("secret:PER_RUN_KEY") == "sk-from-env"
        assert config.resolve_reference("secret:in_file") == "file-value"
        with pytest.raises(ConfigError, match="secret:HOST_ONLY is a secret the secret store does not let") as failure:
            config.resolve_reference("secret:HOST_ONLY")
        assert "host-value" not in str(failure.value)
        with pytest.raises(ConfigError, match="secret:NOT_SET is a secret the secret store does not let"):
            config.resolve_reference("secret:NOT_SET?fallback")
        assert config.resolve_reference("secret:HOST_ONLY", trusted=True) == "host-value"
    finally:
        reset_config()


@pytest.mark.parametrize("kind", ["env", "store"])
@pytest.mark.parametrize("value", ['"PER_RUN_KEY"', "3", '["PER_RUN_KEY", 3]'])
def test_a_list_that_is_not_a_list_of_names_is_a_config_error_for_every_reference(tmp_path, monkeypatch, kind, value):
    (tmp_path / "config.toml").write_text(f"[references]\n{kind} = {value}\n")
    monkeypatch.setenv("AGENT_ENV_CONFIG", str(tmp_path / "config.toml"))
    monkeypatch.setenv("KEY", "sk-from-env")
    reset_config()
    try:
        config = get_config()
        config.set_secret_store(LocalSecretStore({"in_file": "file-value"}, use_env=False))
        for reference in ("env:KEY", "secret:in_file"):
            with pytest.raises(ConfigError, match=f"{kind} must be a list of names"):
                config.resolve_reference(reference)
        assert f"{kind} must be a list of names" in _sections(describe_config())["references"].unresolved
    finally:
        reset_config()


def test_a_providers_own_references_name_anything(host_with_limits):
    provider = ModalSandboxProvider(token_id="env:HOST_ONLY", token_secret="secret:host_only")

    with patch("agent_env.providers.sandbox_providers.modal_sandbox.modal.Client.from_credentials") as credentials:
        credentials.aio = AsyncMock(return_value=MagicMock())
        asyncio.run(provider._get_client())

    credentials.aio.assert_awaited_once_with("host-value", "host-secret")
    assert LumeSandboxProvider.from_config(ssh_password="env:HOST_ONLY").ssh_password == "host-value"


def test_a_secret_list_limits_secrets_as_the_env_list_limits_variables(tmp_path, monkeypatch):
    (tmp_path / "config.toml").write_text('[references]\nenv = ["PER_RUN_KEY"]\nstore = ["run_key", "spare_key"]\n')
    monkeypatch.setenv("AGENT_ENV_CONFIG", str(tmp_path / "config.toml"))
    reset_config()
    try:
        config = get_config()
        config.set_secret_store(LocalSecretStore({"run_key": "sk-run", "other": "host-secret"}, use_env=False))
        assert config.resolve_reference("secret:run_key") == "sk-run"
        with pytest.raises(ConfigError, match=r"secret:other is not in \[references\] store"):
            config.resolve_reference("secret:other")
        assert config.resolve_reference("secret:other", trusted=True) == "host-secret"
        assert _sections(describe_config())["references"].value == {
            "env": ["PER_RUN_KEY"], "store": ["run_key", "spare_key"]}
    finally:
        reset_config()


def test_a_misspelled_limit_is_a_config_error_not_no_limit(tmp_path, monkeypatch):
    (tmp_path / "config.toml").write_text('[references]\nenvs = ["PER_RUN_KEY"]\n')
    monkeypatch.setenv("AGENT_ENV_CONFIG", str(tmp_path / "config.toml"))
    monkeypatch.setenv("HOST_ONLY", "host-value")
    reset_config()
    try:
        for reference in ("env:HOST_ONLY", "secret:HOST_ONLY"):
            with pytest.raises(ConfigError, match="takes env and store, not envs"):
                get_config().resolve_reference(reference)
    finally:
        reset_config()
