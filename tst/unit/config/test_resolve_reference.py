"""Config.resolve_reference: the resolver a step applies to a per-run secret given by reference."""

import pytest

from agent_env.config import ConfigError, get_config, reset_config
from agent_env.store.secret_store import SecretStore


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
        assert "host-" not in str(failure.value)
    with pytest.raises(ConfigError):
        config.resolve_reference({"settings": ["env:HOST_ONLY"]})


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
