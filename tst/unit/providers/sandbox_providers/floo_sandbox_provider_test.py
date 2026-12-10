"""Floo provider unit tests: the SDK is faked, no network."""

from __future__ import annotations

import os
from types import SimpleNamespace

import pytest

from agent_env.config.errors import ConfigError
from agent_env.providers.sandbox_providers.floo.provider import (
    FlooSandboxProvider,
    sandbox_size,
)
from agent_env.providers.sandbox_providers.sandbox import NetworkMode, NetworkPolicy
from agent_env.providers.sandbox_providers.sandbox_provider import SandboxNotFoundError


class _NotFoundError(Exception):
    pass


class _Aio:
    """A callable with an ``.aio`` twin, as the Floo SDK hands its methods out."""

    def __init__(self, func):
        self._func = func

    async def aio(self, *args, **kwargs):
        return self._func(*args, **kwargs)


class _FakeSandbox:
    def __init__(self, sdk, object_id, ports):
        self._sdk = sdk
        self.object_id = object_id
        self._ports = ports
        self.tags = {}
        self.finished = False
        self.terminated = False
        self.tunnels = _Aio(lambda: {
            port: SimpleNamespace(url=f"https://sb-{object_id}-{port}.example.test")
            for port in self._ports
        })
        self.poll = _Aio(lambda: 0 if self.finished else None)
        self.set_tags = _Aio(self._set_tags)
        self.get_tags = _Aio(lambda: dict(self.tags))
        self.terminate = _Aio(self._terminate)
        self.exec = _Aio(self._exec)
        self.filesystem = SimpleNamespace(write_text=_Aio(self._write_text))

    def _set_tags(self, tags):
        self.tags = dict(tags)

    def _terminate(self):
        self.terminated = True
        self.finished = True

    def _exec(self, *command, text=False):
        self._sdk.exec_calls.append(command)
        stream = SimpleNamespace(read=_Aio(lambda: b"out"))
        return SimpleNamespace(stdout=stream, stderr=stream, wait=_Aio(lambda: 0))

    def _write_text(self, content, path):
        self._sdk.writes.append((content, path))


class _FakeSdk:
    exception = SimpleNamespace(NotFoundError=_NotFoundError)

    def __init__(self):
        self.created = []
        self.exec_calls = []
        self.writes = []
        self.sandboxes = {}
        self.env_at_lookup = None
        self.Image = SimpleNamespace(from_registry=lambda ref: ("image", ref))
        self.App = SimpleNamespace(lookup=_Aio(self._lookup))
        self.Sandbox = SimpleNamespace(
            create=_Aio(self._create), from_id=_Aio(self._from_id)
        )

    def _lookup(self, name, create_if_missing=False):
        self.env_at_lookup = os.environ.get("FLOO_API_KEY")
        return SimpleNamespace(name=name)

    def _create(self, *command, **kwargs):
        self.created.append((command, kwargs))
        sb = _FakeSandbox(self, f"id-{len(self.created)}", kwargs["encrypted_ports"])
        self.sandboxes[sb.object_id] = sb
        return sb

    def _from_id(self, sandbox_id):
        if sandbox_id not in self.sandboxes:
            raise _NotFoundError(sandbox_id)
        return self.sandboxes[sandbox_id]


def _provider(sdk=None, **kwargs):
    return FlooSandboxProvider(
        api_key="test-key", command=["python", "-m", "agent"], sdk=sdk or _FakeSdk(), **kwargs
    )


@pytest.mark.asyncio
async def test_create_sandbox_runs_the_configured_command_and_stamps_policy():
    sdk = _FakeSdk()
    provider = _provider(sdk)
    policy = NetworkPolicy(
        mode=NetworkMode.ALLOWLIST, allow_hosts=("example.com",), allow_cidrs=("203.0.113.0/24",)
    )
    sandbox = await provider.create_sandbox(
        image_name="registry.example/agent:1", port=8000, env={"A": "b"},
        cpu=2, memory=2048, disk_size_gb=8, timeout=600,
        attribution={"run_id": "r1"}, network_policy=policy,
    )
    assert (sandbox.type, sandbox.mode) == ("floo", "container")
    assert sandbox.tunnel_urls == {8000: "https://sb-id-1-8000.example.test"}
    assert sandbox.network_policy.allow_hosts[0] == "example.com"
    command, kwargs = sdk.created[0]
    assert command == ("python", "-m", "agent")
    assert kwargs["image"] == ("image", "registry.example/agent:1")
    assert (kwargs["cpu"], kwargs["memory"], kwargs["timeout"]) == (2, 2048, 600)
    assert kwargs["outbound_domain_allowlist"][0] == "example.com"
    assert kwargs["outbound_cidr_allowlist"] == ["203.0.113.0/24"]
    raw = sdk.sandboxes["id-1"]
    assert raw.tags["run_id"] == "r1"
    # Credentials reach the SDK through its environment for the lookup only.
    assert sdk.env_at_lookup == "test-key"
    assert "FLOO_API_KEY" not in os.environ or os.environ["FLOO_API_KEY"] != "test-key"


@pytest.mark.asyncio
async def test_get_sandbox_restores_ports_and_policy_and_refuses_finished():
    sdk = _FakeSdk()
    provider = _provider(sdk)
    policy = NetworkPolicy(mode=NetworkMode.ALLOWLIST, allow_hosts=("example.com",))
    created = await provider.create_sandbox(
        image_name="img:1", port=8000, env={}, network_policy=policy
    )
    reconnected = await _provider(sdk).get_sandbox(created.sandbox_id)
    assert reconnected.tunnel_urls == created.tunnel_urls
    assert reconnected.network_policy == created.network_policy

    await reconnected.terminate()
    await reconnected.terminate()  # idempotent
    with pytest.raises(SandboxNotFoundError):
        await provider.get_sandbox(created.sandbox_id)
    with pytest.raises(SandboxNotFoundError):
        await provider.get_sandbox("missing")
    await provider.terminate_sandbox("missing")  # already gone is done


@pytest.mark.asyncio
async def test_closed_policy_blocks_network_and_allow_all_passes_nothing():
    sdk = _FakeSdk()
    provider = _provider(sdk)
    # A closed policy still unions the platform egress hosts (the framework's
    # effective policy), so it reaches Floo as an allowlist of those hosts.
    closed = NetworkPolicy(mode=NetworkMode.ALLOWLIST)
    sandbox = await provider.create_sandbox(
        image_name="img:1", port=8000, env={}, network_policy=closed
    )
    assert sdk.created[0][1]["outbound_domain_allowlist"] == list(
        sandbox.network_policy.allow_hosts
    )
    assert sandbox.network_policy.restricts_egress
    await provider.create_sandbox(image_name="img:1", port=8000, env={})
    assert "block_network" not in sdk.created[1][1]
    assert "outbound_domain_allowlist" not in sdk.created[1][1]
    assert provider.supports_network_policy(closed)


def test_sizes_fit_or_refuse():
    assert sandbox_size(1, 512, 4) == (1, 512, 4)
    assert sandbox_size(1, 8192 - 6144, 10) == (4, 4096, 16)
    with pytest.raises(ValueError, match="at most 4 vCPU"):
        sandbox_size(1, 8192, 10)
    with pytest.raises(ValueError):
        sandbox_size(0, 512, 4)


@pytest.mark.asyncio
async def test_oversized_request_creates_nothing():
    sdk = _FakeSdk()
    with pytest.raises(ValueError, match="cannot size"):
        await _provider(sdk).create_sandbox(image_name="img:1", port=8000, env={}, memory=8192)
    assert sdk.created == []


def test_from_config_requires_key_and_command_and_refuses_unknown_keys():
    with pytest.raises(ConfigError, match="api_key"):
        FlooSandboxProvider.from_config(command=["run"])
    with pytest.raises(ConfigError, match="command"):
        FlooSandboxProvider.from_config(api_key="k")
    with pytest.raises(ConfigError, match="unknown"):
        FlooSandboxProvider.from_config(api_key="k", command=["run"], region="us")
    provider = FlooSandboxProvider.from_config(api_key="k", command=["run"], org_id="org-1")
    assert provider._org_id == "org-1"


@pytest.mark.asyncio
async def test_exec_and_write_file_from_text():
    sdk = _FakeSdk()
    sandbox = await _provider(sdk).create_sandbox(image_name="img:1", port=8000, env={})
    code, out, _ = await sandbox.exec_with_output("true")
    assert (code, out) == (0, "out")
    await sandbox.write_file_from_text("hello", "/tmp/hello.txt")
    assert sdk.writes == [("hello", "/tmp/hello.txt")]
    assert await sandbox.exit_status() is None
