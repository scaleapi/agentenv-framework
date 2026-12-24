"""Unit tests for config.toml-declared custom sandbox providers + the deploy-time type guard."""

import asyncio
import os
import textwrap

import pytest

from agent_env.config import ConfigError
from agent_env.providers.sandbox_providers import sandbox_provider
from agent_env.config import reset_config
from agent_env.providers.sandbox_providers.boxd.provider import BoxdSandboxProvider
from agent_env.providers.sandbox_providers.coreweave.provider import CoreWeaveSandboxProvider
from agent_env.providers.sandbox_providers.daytona.config import Settings as DaytonaSettings
from agent_env.providers.sandbox_providers.daytona.provider import DaytonaSandboxProvider
from agent_env.providers.sandbox_providers.e2b.provider import E2BSandboxProvider
from agent_env.providers.sandbox_providers.kosa8.provider import Kosa8SandboxProvider
from agent_env.providers.sandbox_providers.local_docker.provider import LocalSandboxProvider
from agent_env.providers.sandbox_providers.modal_vm_sandbox import ModalVmSandboxProvider
from agent_env.providers.sandbox_providers.sail_vm.provider import SailVmSandboxProvider
from agent_env.providers.sandbox_providers.sandbox import Sandbox
from agent_env.providers.sandbox_providers.sandbox_provider import (
    SandboxProvider,
    SandboxProviderTypeError,
    build_sandbox_provider,
)
from agent_env.providers.sandbox_providers.tenki.provider import TenkiSandboxProvider
from agent_env.providers.sandbox_providers.tensorlake.provider import TensorlakeSandboxProvider


class _RecordingProvider(SandboxProvider):
    """A custom, out-of-SDK provider that records the config it was built with."""

    def __init__(self, **config):
        self.config = config

    async def create_sandbox(self, **kwargs) -> Sandbox:
        raise NotImplementedError


class _NotAProvider:
    pass


class _FakeSandbox(Sandbox):
    """A Sandbox whose .type is set per-instance, recording whether it was terminated.
    `terminate_raises` exercises the guard's best-effort-cleanup branch."""

    def __init__(self, type_: str, terminate_raises: bool = False):
        self.type = type_
        self.sandbox_id = "fake-1"
        self.tunnel_urls = {}
        self.vnc_url = None
        self.mode = "container"
        self.terminated = False
        self._terminate_raises = terminate_raises

    async def terminate(self) -> None:
        if self._terminate_raises:
            raise RuntimeError("terminate boom")
        self.terminated = True


class _MintingProvider(SandboxProvider):
    """A custom provider that mints a _FakeSandbox with a configurable .type from every create_*
    method — used to exercise the deploy-time name==Sandbox.type guard (including the mismatch case)."""

    def __init__(self, produced_type: str, terminate_raises: bool = False):
        self._produced_type = produced_type
        self._terminate_raises = terminate_raises
        self.last_sandbox = None

    def _mint(self) -> Sandbox:
        self.last_sandbox = _FakeSandbox(self._produced_type, self._terminate_raises)
        return self.last_sandbox

    async def create_sandbox(self, **kwargs) -> Sandbox:
        return self._mint()

    async def create_vm(self, **kwargs) -> Sandbox:
        return self._mint()

    async def create_container(self, **kwargs) -> Sandbox:
        return self._mint()

    async def get_sandbox(self, sandbox_id: str) -> Sandbox:
        return _FakeSandbox(self._produced_type, self._terminate_raises)


_HERE = "tst.unit.providers.sandbox_providers.test_config_sandbox_providers"


def _write_config(tmp_path, body: str):
    cfg = tmp_path / ".agentenv" / "config.toml"
    cfg.parent.mkdir(parents=True, exist_ok=True)
    cfg.write_text(textwrap.dedent(body))
    return cfg


@pytest.fixture(autouse=True)
def _reset_sandbox_state():
    def _reset():
        reset_config()
        sandbox_provider.reset_sandbox_provider()
        sandbox_provider.reset_env_sandbox_provider()
        sandbox_provider.reset_agent_sandbox_provider()

    _reset()
    yield
    _reset()


# --- registry: custom providers + reconnect ---


def test_absent_config_resolves_builtin_and_rejects_unknown(monkeypatch, tmp_path):
    monkeypatch.delenv("AGENT_ENV_CONFIG", raising=False)
    monkeypatch.chdir(tmp_path)
    assert isinstance(build_sandbox_provider("local"), LocalSandboxProvider)
    with pytest.raises(ValueError, match="Unknown sandbox backend"):
        build_sandbox_provider("custom_test")


def test_a_host_that_lists_its_backends_builds_no_other(monkeypatch, tmp_path):
    cfg = _write_config(tmp_path, f"""
        [sandbox]
        default = "custom_test"
        backends = ["custom_test"]

        [sandbox.providers.custom_test]
        impl = "{_HERE}:_RecordingProvider"
    """)
    monkeypatch.setenv("AGENT_ENV_CONFIG", str(cfg))

    assert isinstance(build_sandbox_provider("custom_test"), _RecordingProvider)
    assert isinstance(sandbox_provider.get_sandbox_provider(), _RecordingProvider)
    for spec in ("local", "custom_test,local"):
        with pytest.raises(ValueError, match=r"'local' is not in \[sandbox\] backends"):
            build_sandbox_provider(spec)
    for spec in ("nosuch", "local,nosuch"):
        with pytest.raises(ValueError, match="Unknown sandbox backend: 'nosuch'"):
            build_sandbox_provider(spec)


@pytest.mark.parametrize("default", [
    sandbox_provider.get_sandbox_provider,
    sandbox_provider.get_env_sandbox_provider,
    sandbox_provider.get_agent_sandbox_provider,
])
def test_a_default_outside_the_hosts_own_list_is_refused(monkeypatch, tmp_path, default):
    cfg = _write_config(tmp_path, """
        [sandbox]
        default = "local"
        agent_default = "local"
        backends = []
    """)
    monkeypatch.setenv("AGENT_ENV_CONFIG", str(cfg))
    with pytest.raises(ValueError, match=r"not in \[sandbox\] backends"):
        default()


def test_teardown_still_reaches_a_sandbox_that_a_backend_outside_the_list_made(monkeypatch, tmp_path):
    from agent_env.task import teardown
    from agent_env.task.teardown import RecordedSandbox

    cfg = _write_config(tmp_path, f"""
        [sandbox]
        backends = ["local"]

        [sandbox.providers.custom_test]
        impl = "{_HERE}:_RecordingProvider"
    """)
    monkeypatch.setenv("AGENT_ENV_CONFIG", str(cfg))
    gone = []

    async def terminate_sandbox(self, sandbox_id):
        gone.append(sandbox_id)

    monkeypatch.setattr(_RecordingProvider, "terminate_sandbox", terminate_sandbox)

    built = []
    monkeypatch.setattr(_RecordingProvider, "__init__", lambda self, **config: built.append(config))

    assert teardown._sandbox_ids_of("a", "local", {"custom_test": "b"}) == [("a", "local"), ("b", "custom_test")]
    assert built == []
    asyncio.run(teardown.terminate(RecordedSandbox("b", "custom_test", "env")))
    assert gone == ["b"]


def test_without_a_list_a_backend_this_host_cannot_build_is_not_a_records_backend(monkeypatch, tmp_path):
    from agent_env.task import teardown

    cfg = _write_config(tmp_path, f"""
        [sandbox.providers.custom_test]
        impl = "{_HERE}:_RecordingProvider"
    """)
    monkeypatch.setenv("AGENT_ENV_CONFIG", str(cfg))

    def unbuildable(self, **config):
        raise ConfigError("no credentials")

    monkeypatch.setattr(_RecordingProvider, "__init__", unbuildable)

    assert teardown._sandbox_ids_of("a", "local", {"custom_test": "b"}) == [("a", "local"), ("b", "local")]


@pytest.mark.parametrize("value", ['"local"', "3", '["local", 3]'])
def test_a_backend_list_that_is_not_a_list_of_names_is_a_config_error(monkeypatch, tmp_path, value):
    cfg = _write_config(tmp_path, f"""
        [sandbox]
        backends = {value}
    """)
    monkeypatch.setenv("AGENT_ENV_CONFIG", str(cfg))
    with pytest.raises(ConfigError, match="list of backend names"):
        build_sandbox_provider("local")


def test_a_mistyped_backend_list_stops_teardown_before_it_reaches_any_sandbox(monkeypatch, tmp_path):
    from agent_env.task import teardown
    from agent_env.task.teardown import RecordedSandbox

    cfg = _write_config(tmp_path, """
        [sandbox]
        backends = "local"
    """)
    monkeypatch.setenv("AGENT_ENV_CONFIG", str(cfg))

    with pytest.raises(ConfigError, match="list of backend names"):
        teardown._sandbox_ids_of("a", "local", {"modal": "b"})
    with pytest.raises(ConfigError, match="list of backend names"):
        asyncio.run(teardown.terminate(RecordedSandbox("b", "modal", "env")))
    with pytest.raises(ConfigError, match="list of backend names"):
        build_sandbox_provider("no_such_backend", to_terminate=True)
    assert teardown._sandbox_ids_of("a", "local", None) == [("a", "local")]


def test_custom_provider_registered(monkeypatch, tmp_path):
    cfg = _write_config(tmp_path, f"""
        [sandbox.providers.custom_test]
        impl = "{_HERE}:_RecordingProvider"
    """)
    monkeypatch.setenv("AGENT_ENV_CONFIG", str(cfg))
    assert isinstance(build_sandbox_provider("custom_test"), _RecordingProvider)


def test_custom_provider_string_form(monkeypatch, tmp_path):
    cfg = _write_config(tmp_path, f"""
        [sandbox.providers]
        custom_test = "{_HERE}:_RecordingProvider"
    """)
    monkeypatch.setenv("AGENT_ENV_CONFIG", str(cfg))
    assert isinstance(build_sandbox_provider("custom_test"), _RecordingProvider)


def test_custom_provider_receives_interpolated_config(monkeypatch, tmp_path):
    cfg = _write_config(tmp_path, f"""
        [sandbox.providers.custom_test]
        impl = "{_HERE}:_RecordingProvider"
        [sandbox.providers.custom_test.config]
        region = "env:MY_TEST_REGION?us-east-1"
        instance_type = "m6i.xlarge"
    """)
    monkeypatch.setenv("AGENT_ENV_CONFIG", str(cfg))
    monkeypatch.delenv("MY_TEST_REGION", raising=False)
    provider = build_sandbox_provider("custom_test")
    assert provider.config == {"region": "us-east-1", "instance_type": "m6i.xlarge"}


def test_reconnect_round_trip_resolves_custom_by_persisted_type(monkeypatch, tmp_path):
    cfg = _write_config(tmp_path, f"""
        [sandbox.providers.custom_test]
        impl = "{_HERE}:_RecordingProvider"
    """)
    monkeypatch.setenv("AGENT_ENV_CONFIG", str(cfg))
    # A deployed record persists the concrete sandbox's .type; reconnect rebuilds from it.
    persisted_sandbox_type = "custom_test"
    provider = build_sandbox_provider(persisted_sandbox_type)
    assert isinstance(provider, _RecordingProvider)


def test_collision_with_builtin_raises(monkeypatch, tmp_path):
    cfg = _write_config(tmp_path, f"""
        [sandbox.providers.local]
        impl = "{_HERE}:_RecordingProvider"
    """)
    monkeypatch.setenv("AGENT_ENV_CONFIG", str(cfg))
    with pytest.raises(ConfigError, match="collides with a built-in"):
        build_sandbox_provider("local")


def test_builtin_string_form_collision_raises(monkeypatch, tmp_path):
    cfg = _write_config(tmp_path, f"""
        [sandbox.providers]
        modal = "{_HERE}:_RecordingProvider"
    """)
    monkeypatch.setenv("AGENT_ENV_CONFIG", str(cfg))
    with pytest.raises(ConfigError, match="collides with a built-in"):
        build_sandbox_provider("modal")


def test_builtin_accepts_a_config_only_table(monkeypatch, tmp_path):
    cfg = _write_config(tmp_path, """
        [sandbox.providers.modal.config]
        ecr_pull_secret_name = "my-ecr-reader"
    """)
    monkeypatch.setenv("AGENT_ENV_CONFIG", str(cfg))
    provider = build_sandbox_provider("modal")
    assert provider._ecr_pull_secret_name == "my-ecr-reader"


@pytest.mark.parametrize("name", ["modal", "modal_vm"])
def test_modal_builtins_accept_an_environment_name(monkeypatch, tmp_path, name):
    cfg = _write_config(tmp_path, f"""
        [sandbox.providers.{name}.config]
        environment_name = "rl-prod"
    """)
    monkeypatch.setenv("AGENT_ENV_CONFIG", str(cfg))
    assert build_sandbox_provider(name)._environment_name == "rl-prod"


def test_modal_vm_takes_a_region_and_an_idle_timeout_unset_by_default(monkeypatch, tmp_path):
    cfg = _write_config(tmp_path, """
        [sandbox.providers.modal_vm.config]
        region = "us-west"
        idle_timeout = 600
    """)
    monkeypatch.setenv("AGENT_ENV_CONFIG", str(cfg))
    provider = build_sandbox_provider("modal_vm")

    assert (provider._region, provider._idle_timeout) == ("us-west", 600)
    assert (ModalVmSandboxProvider()._region, ModalVmSandboxProvider()._idle_timeout) == (None, None)


def test_e2b_builtin_receives_interpolated_key_and_versioned_base(monkeypatch, tmp_path):
    cfg = _write_config(tmp_path, """
        [sandbox.providers.e2b.config]
        api_key = "env:E2B_TEST_API_KEY"
        base_template = "agent-env-docker-base-v1"
    """)
    monkeypatch.setenv("AGENT_ENV_CONFIG", str(cfg))
    monkeypatch.setenv("E2B_TEST_API_KEY", "resolved-test-key")

    provider = build_sandbox_provider("e2b")

    assert isinstance(provider, E2BSandboxProvider)
    assert provider._api_key == "resolved-test-key"
    assert provider.base_template == "agent-env-docker-base-v1"


def test_e2b_missing_base_template_is_a_config_error(monkeypatch, tmp_path):
    cfg = _write_config(tmp_path, """
        [sandbox.providers.e2b.config]
        api_key = "env:E2B_TEST_API_KEY"
    """)
    monkeypatch.setenv("AGENT_ENV_CONFIG", str(cfg))
    monkeypatch.setenv("E2B_TEST_API_KEY", "resolved-test-key")

    with pytest.raises(ConfigError, match="requires a non-empty 'base_template'"):
        build_sandbox_provider("e2b")


def test_sail_builtin_receives_interpolated_key_without_touching_the_sdk(monkeypatch, tmp_path):
    cfg = _write_config(tmp_path, """
        [sandbox.providers.sail_vm.config]
        api_key = "env:SAIL_TEST_API_KEY"
        app = "agent-env-test"
        auto_sleep_min_idle_seconds = 600
    """)
    monkeypatch.setenv("AGENT_ENV_CONFIG", str(cfg))
    monkeypatch.setenv("SAIL_TEST_API_KEY", "resolved-sail-key")
    monkeypatch.delenv("SAIL_API_KEY", raising=False)

    provider = build_sandbox_provider("sail_vm")

    assert isinstance(provider, SailVmSandboxProvider)
    assert provider._api_key == "resolved-sail-key"
    assert provider._app_name == "agent-env-test"
    assert provider._auto_sleep_min_idle_seconds == 600
    assert "SAIL_API_KEY" not in os.environ
    assert "resolved-sail-key" not in repr(provider)


def test_sail_missing_api_key_is_a_config_error(monkeypatch, tmp_path):
    cfg = _write_config(tmp_path, """
        [sandbox.providers.sail_vm.config]
        app = "agent-env-test"
    """)
    monkeypatch.setenv("AGENT_ENV_CONFIG", str(cfg))

    with pytest.raises(ConfigError, match="requires a non-empty 'api_key'"):
        build_sandbox_provider("sail_vm")


def test_tensorlake_builtin_receives_interpolated_key_and_image(monkeypatch, tmp_path):
    cfg = _write_config(tmp_path, """
        [sandbox.providers.tensorlake.config]
        api_key = "env:TL_TEST_API_KEY"
        image = "team-docker-host"
    """)
    monkeypatch.setenv("AGENT_ENV_CONFIG", str(cfg))
    monkeypatch.setenv("TL_TEST_API_KEY", "resolved-test-key")

    provider = build_sandbox_provider("tensorlake")

    assert isinstance(provider, TensorlakeSandboxProvider)
    assert provider._api_key == "resolved-test-key"
    assert provider._image == "team-docker-host"


def test_tensorlake_missing_api_key_is_a_config_error(monkeypatch, tmp_path):
    cfg = _write_config(tmp_path, """
        [sandbox.providers.tensorlake.config]
        image = "team-docker-host"
    """)
    monkeypatch.setenv("AGENT_ENV_CONFIG", str(cfg))

    with pytest.raises(ConfigError, match="requires a non-empty 'api_key'"):
        build_sandbox_provider("tensorlake")


def test_tenki_builtin_receives_interpolated_key_and_snapshot(monkeypatch, tmp_path):
    cfg = _write_config(tmp_path, """
        [sandbox.providers.tenki.config]
        api_key = "env:TENKI_TEST_API_KEY"
        snapshot_id = "snap-docker"
        min_disk_gb = 40
    """)
    monkeypatch.setenv("AGENT_ENV_CONFIG", str(cfg))
    monkeypatch.setenv("TENKI_TEST_API_KEY", "resolved-test-key")

    provider = build_sandbox_provider("tenki")

    assert isinstance(provider, TenkiSandboxProvider)
    assert provider._api_key == "resolved-test-key"
    assert provider._snapshot_id == "snap-docker"
    assert provider._min_disk_gb == 40


def test_tenki_missing_api_key_is_a_config_error(monkeypatch, tmp_path):
    cfg = _write_config(tmp_path, """
        [sandbox.providers.tenki.config]
        snapshot_id = "snap-docker"
    """)
    monkeypatch.setenv("AGENT_ENV_CONFIG", str(cfg))

    with pytest.raises(ConfigError, match="requires a non-empty 'api_key'"):
        build_sandbox_provider("tenki")


def test_boxd_builtin_receives_interpolated_key_and_org(monkeypatch, tmp_path):
    cfg = _write_config(tmp_path, """
        [sandbox.providers.boxd.config]
        api_key = "env:BOXD_TEST_API_KEY"
        org = "research"
    """)
    monkeypatch.setenv("AGENT_ENV_CONFIG", str(cfg))
    monkeypatch.setenv("BOXD_TEST_API_KEY", "resolved-test-key")

    provider = build_sandbox_provider("boxd")

    assert isinstance(provider, BoxdSandboxProvider)
    assert provider._api_key == "resolved-test-key"
    assert provider._org == "research"


def test_boxd_missing_api_key_is_a_config_error(monkeypatch, tmp_path):
    cfg = _write_config(tmp_path, """
        [sandbox.providers.boxd.config]
        org = "research"
    """)
    monkeypatch.setenv("AGENT_ENV_CONFIG", str(cfg))

    with pytest.raises(ConfigError, match="requires a non-empty 'api_key'"):
        build_sandbox_provider("boxd")


def test_kosa8_builtin_receives_interpolated_key_and_region(monkeypatch, tmp_path):
    cfg = _write_config(tmp_path, """
        [sandbox.providers.kosa8.config]
        api_key = "env:KOSA8_TEST_API_KEY"
        region = "eu"
    """)
    monkeypatch.setenv("AGENT_ENV_CONFIG", str(cfg))
    monkeypatch.setenv("KOSA8_TEST_API_KEY", "resolved-test-key")

    provider = build_sandbox_provider("kosa8")

    assert isinstance(provider, Kosa8SandboxProvider)
    assert provider._api._api_key == "resolved-test-key"
    assert provider._region == "eu"


def test_kosa8_missing_api_key_is_a_config_error(monkeypatch, tmp_path):
    cfg = _write_config(tmp_path, """
        [sandbox.providers.kosa8.config]
        region = "eu"
    """)
    monkeypatch.setenv("AGENT_ENV_CONFIG", str(cfg))

    with pytest.raises(ConfigError, match="requires a non-empty 'api_key'"):
        build_sandbox_provider("kosa8")


def test_coreweave_builtin_receives_an_interpolated_key(monkeypatch, tmp_path):
    cfg = _write_config(tmp_path, """
        [sandbox.providers.coreweave.config]
        wandb_api_key = "env:CW_TEST_WANDB_API_KEY"
        wandb_entity = "team"
        docker_storage = "memory"
    """)
    monkeypatch.setenv("AGENT_ENV_CONFIG", str(cfg))
    monkeypatch.setenv("CW_TEST_WANDB_API_KEY", "resolved-test-key")

    provider = build_sandbox_provider("coreweave")

    assert isinstance(provider, CoreWeaveSandboxProvider)
    assert provider._client.auth.headers == {"x-wandb-api-key": "resolved-test-key", "x-entity-id": "team"}
    assert provider._docker_storage == "memory"


def test_coreweave_without_a_key_is_a_config_error(monkeypatch, tmp_path):
    cfg = _write_config(tmp_path, """
        [sandbox.providers.coreweave.config]
        image = "registry.test/host:1"
    """)
    monkeypatch.setenv("AGENT_ENV_CONFIG", str(cfg))

    with pytest.raises(ConfigError, match="requires exactly one of 'api_key' and 'wandb_api_key'"):
        build_sandbox_provider("coreweave")


def test_daytona_builtin_receives_interpolated_key_and_settings(monkeypatch, tmp_path):
    cfg = _write_config(tmp_path, """
        [sandbox.providers.daytona.config]
        api_key = "env:DAYTONA_TEST_API_KEY"
        target = "eu"
        snapshot = "agentenv-docker"
        egress_hosts = ["registry.example.com"]
    """)
    monkeypatch.setenv("AGENT_ENV_CONFIG", str(cfg))
    monkeypatch.setenv("DAYTONA_TEST_API_KEY", "resolved-test-key")

    provider = build_sandbox_provider("daytona")

    assert isinstance(provider, DaytonaSandboxProvider)
    assert provider._settings == DaytonaSettings(
        api_key="resolved-test-key", target="eu", snapshot="agentenv-docker", egress_hosts=("registry.example.com",),
    )


def test_daytona_missing_api_key_is_a_config_error(monkeypatch, tmp_path):
    cfg = _write_config(tmp_path, """
        [sandbox.providers.daytona.config]
        snapshot = "agentenv-docker"
    """)
    monkeypatch.setenv("AGENT_ENV_CONFIG", str(cfg))

    with pytest.raises(ConfigError, match="requires a non-empty 'api_key'"):
        build_sandbox_provider("daytona")


def test_builtin_config_reaches_chain_members(monkeypatch, tmp_path):
    cfg = _write_config(tmp_path, """
        [sandbox.providers.modal.config]
        ecr_pull_secret_name = "my-ecr-reader"
    """)
    monkeypatch.setenv("AGENT_ENV_CONFIG", str(cfg))
    chain = build_sandbox_provider("local,modal")
    assert chain._providers[1]._ecr_pull_secret_name == "my-ecr-reader"


def test_builtin_table_with_non_config_keys_raises(monkeypatch, tmp_path):
    cfg = _write_config(tmp_path, """
        [sandbox.providers.modal]
        region = "us-west-2"
    """)
    monkeypatch.setenv("AGENT_ENV_CONFIG", str(cfg))
    with pytest.raises(ConfigError, match="only a 'config' table"):
        build_sandbox_provider("modal")


def test_builtin_non_table_config_values_raise(monkeypatch, tmp_path):
    cfg = _write_config(tmp_path, """
        [sandbox.providers.modal]
        config = "not-a-table"
    """)
    monkeypatch.setenv("AGENT_ENV_CONFIG", str(cfg))
    with pytest.raises(ConfigError, match="must be a table"):
        build_sandbox_provider("modal")


def test_builtin_scalar_entry_raises(monkeypatch, tmp_path):
    cfg = _write_config(tmp_path, """
        [sandbox.providers]
        modal = 3
    """)
    monkeypatch.setenv("AGENT_ENV_CONFIG", str(cfg))
    with pytest.raises(ConfigError, match="collides with a built-in"):
        build_sandbox_provider("modal")


def test_missing_impl_raises(monkeypatch, tmp_path):
    cfg = _write_config(tmp_path, """
        [sandbox.providers.custom_test.config]
        region = "us-west-2"
    """)
    monkeypatch.setenv("AGENT_ENV_CONFIG", str(cfg))
    with pytest.raises(ConfigError, match="missing an 'impl'"):
        build_sandbox_provider("custom_test")


def test_unimportable_impl_raises(monkeypatch, tmp_path):
    cfg = _write_config(tmp_path, """
        [sandbox.providers.custom_test]
        impl = "no.such.module:Thing"
    """)
    monkeypatch.setenv("AGENT_ENV_CONFIG", str(cfg))
    with pytest.raises(ConfigError, match="Cannot import"):
        build_sandbox_provider("custom_test")


def test_non_subclass_impl_raises(monkeypatch, tmp_path):
    cfg = _write_config(tmp_path, f"""
        [sandbox.providers.custom_test]
        impl = "{_HERE}:_NotAProvider"
    """)
    monkeypatch.setenv("AGENT_ENV_CONFIG", str(cfg))
    with pytest.raises(ConfigError, match="not a subclass"):
        build_sandbox_provider("custom_test")


def test_failed_merge_does_not_memoize_partial_registry(monkeypatch, tmp_path):
    cfg = _write_config(tmp_path, """
        [sandbox.providers.custom_test]
        impl = "no.such.module:Thing"
    """)
    monkeypatch.setenv("AGENT_ENV_CONFIG", str(cfg))
    with pytest.raises(ConfigError):
        build_sandbox_provider("local")
    # A bad manifest must fail loud on EVERY call, not just the first.
    with pytest.raises(ConfigError):
        build_sandbox_provider("local")


# --- config-driven getter defaults ---


def test_default_spec_falls_back_to_builtins(monkeypatch, tmp_path):
    monkeypatch.delenv("AGENT_ENV_CONFIG", raising=False)
    monkeypatch.chdir(tmp_path)
    assert sandbox_provider._default_sandbox_spec() == "local"
    assert sandbox_provider._agent_sandbox_spec() == "local"


def test_default_getter_honors_config(monkeypatch, tmp_path):
    cfg = _write_config(tmp_path, """
        [sandbox]
        default = "local"
    """)
    monkeypatch.setenv("AGENT_ENV_CONFIG", str(cfg))
    assert isinstance(sandbox_provider.get_sandbox_provider(), LocalSandboxProvider)
    assert isinstance(sandbox_provider.get_env_sandbox_provider(), LocalSandboxProvider)


def test_agent_default_getter_honors_config(monkeypatch, tmp_path):
    cfg = _write_config(tmp_path, """
        [sandbox]
        agent_default = "local"
    """)
    monkeypatch.setenv("AGENT_ENV_CONFIG", str(cfg))
    assert isinstance(sandbox_provider.get_agent_sandbox_provider(), LocalSandboxProvider)


def test_explicit_set_beats_config_default(monkeypatch, tmp_path):
    cfg = _write_config(tmp_path, """
        [sandbox]
        default = "local"
    """)
    monkeypatch.setenv("AGENT_ENV_CONFIG", str(cfg))
    injected = _RecordingProvider()
    sandbox_provider.set_sandbox_provider(injected)
    assert sandbox_provider.get_sandbox_provider() is injected


# --- deploy-time name == Sandbox.type guard ---


def test_type_mismatch_terminates_sandbox_and_fails_loud(monkeypatch, tmp_path):
    cfg = _write_config(tmp_path, f"""
        [sandbox.providers.myprov]
        impl = "{_HERE}:_MintingProvider"
        [sandbox.providers.myprov.config]
        produced_type = "wrong"
    """)
    monkeypatch.setenv("AGENT_ENV_CONFIG", str(cfg))
    provider = build_sandbox_provider("myprov")
    with pytest.raises(SandboxProviderTypeError, match=r"produced a sandbox with .type='wrong'"):
        asyncio.run(provider.create_sandbox(image_name="x", port=0, env={}))
    # the mis-typed sandbox is terminated before raising, so it can't leak
    assert provider.last_sandbox.terminated is True


def test_matching_type_passes_the_guard(monkeypatch, tmp_path):
    cfg = _write_config(tmp_path, f"""
        [sandbox.providers.myprov]
        impl = "{_HERE}:_MintingProvider"
        [sandbox.providers.myprov.config]
        produced_type = "myprov"
    """)
    monkeypatch.setenv("AGENT_ENV_CONFIG", str(cfg))
    provider = build_sandbox_provider("myprov")
    sandbox = asyncio.run(provider.create_sandbox(image_name="x", port=0, env={}))
    assert sandbox.type == "myprov"
    assert sandbox.terminated is False


def test_builtin_provider_is_not_guarded(monkeypatch, tmp_path):
    monkeypatch.delenv("AGENT_ENV_CONFIG", raising=False)
    monkeypatch.chdir(tmp_path)
    provider = build_sandbox_provider("local")
    assert isinstance(provider, LocalSandboxProvider)
    # built-ins satisfy name==type by construction, so create_* stay the class methods (no per-instance guard)
    assert "create_sandbox" not in vars(provider)


def test_guard_preserves_provider_identity(monkeypatch, tmp_path):
    cfg = _write_config(tmp_path, f"""
        [sandbox.providers.myprov]
        impl = "{_HERE}:_MintingProvider"
        [sandbox.providers.myprov.config]
        produced_type = "myprov"
    """)
    monkeypatch.setenv("AGENT_ENV_CONFIG", str(cfg))
    provider = build_sandbox_provider("myprov")
    assert isinstance(provider, _MintingProvider)  # decorated in place -> isinstance/logging unaffected
    assert "create_sandbox" in vars(provider)  # guard installed on the instance


def test_create_vm_guard_rejects_mismatch(monkeypatch, tmp_path):
    # env/gateway deploys call create_vm (not create_sandbox), so the guard must cover it too.
    cfg = _write_config(tmp_path, f"""
        [sandbox.providers.myprov]
        impl = "{_HERE}:_MintingProvider"
        [sandbox.providers.myprov.config]
        produced_type = "wrong"
    """)
    monkeypatch.setenv("AGENT_ENV_CONFIG", str(cfg))
    provider = build_sandbox_provider("myprov")
    with pytest.raises(SandboxProviderTypeError, match=r"produced a sandbox with .type='wrong'"):
        asyncio.run(provider.create_vm())
    assert provider.last_sandbox.terminated is True


def test_terminate_failure_does_not_mask_config_error(monkeypatch, tmp_path):
    # best-effort cleanup: if terminate() raises, the actionable config error must still surface.
    cfg = _write_config(tmp_path, f"""
        [sandbox.providers.myprov]
        impl = "{_HERE}:_MintingProvider"
        [sandbox.providers.myprov.config]
        produced_type = "wrong"
        terminate_raises = true
    """)
    monkeypatch.setenv("AGENT_ENV_CONFIG", str(cfg))
    provider = build_sandbox_provider("myprov")
    with pytest.raises(SandboxProviderTypeError):  # NOT the RuntimeError from terminate()
        asyncio.run(provider.create_sandbox(image_name="x", port=0, env={}))
