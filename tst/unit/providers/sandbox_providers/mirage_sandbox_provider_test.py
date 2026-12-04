"""Offline unit tests for the Mirage workspace sandbox provider."""

from __future__ import annotations

import asyncio
import logging

import httpx
import pytest

from agent_env.config.errors import ConfigError
from agent_env.providers.sandbox_providers.mirage.provider import (
    NAME_SUFFIX_LENGTH,
    MirageSandboxProvider,
    network_setting,
    workspace_id,
)
from agent_env.providers.sandbox_providers.mirage.sandbox import MirageError
from agent_env.providers.sandbox_providers.sandbox import NetworkMode, NetworkPolicy
from agent_env.providers.sandbox_providers.sandbox_provider import SandboxNotFoundError
from tst.unit.providers.sandbox_providers.mirage_fakes import TOKEN, URL, FakeMirage, error

ALLOWLIST = NetworkMode.ALLOWLIST
RAM_ROOT = {"vfs": "ram", "mode": "exec"}
NO_CAPS = {"@all": {"max_lines": None, "max_bytes": None}, "@line": {"timeout_seconds": None}}


@pytest.fixture
def api():
    return FakeMirage()


def _provider(api: FakeMirage, **kwargs) -> MirageSandboxProvider:
    return MirageSandboxProvider(url=URL, transport=api.transport(), **kwargs)


def test_workspace_ids_are_unique_and_carry_no_attribution():
    name = workspace_id()
    assert name.startswith("agentenv-") and len(name) == len("agentenv-") + NAME_SUFFIX_LENGTH
    assert workspace_id() != name


def test_network_setting_is_anywhere_nowhere_or_what_the_policy_allows():
    assert network_setting(NetworkPolicy()) is True
    assert network_setting(NetworkPolicy(mode=ALLOWLIST)) is False
    policy = NetworkPolicy(mode=ALLOWLIST, allow_hosts=("pypi.org", "*.npmjs.org"), allow_cidrs=("10.0.0.0/8",))
    assert network_setting(policy) == {"allowed_domains": ["pypi.org", "*.npmjs.org", "10.0.0.0/8"]}


@pytest.mark.parametrize("policy", [
    NetworkPolicy(),
    NetworkPolicy(mode=ALLOWLIST),
    NetworkPolicy(mode=ALLOWLIST, allow_hosts=("pypi.org", "*.npmjs.org", "203.0.113.7", "api.example.com:443"),
                  allow_cidrs=("10.0.0.0/8", "2001:db8::/32")),
])
def test_supports_every_policy(policy):
    assert MirageSandboxProvider.supports_network_policy(policy)


def test_from_config_takes_the_known_keys():
    workspace = {"mounts": {"/data": {"vfs": "s3", "config": {"bucket": "b"}}}, "env": {"A": "1"}}
    provider = MirageSandboxProvider.from_config(url="http://mirage.internal:9000/", token="t", workspace=workspace)
    assert (provider._api.url, provider._api._token) == ("http://mirage.internal:9000", "t")
    assert provider._workspace == {"command_limits": NO_CAPS, "mounts": {"/": RAM_ROOT, **workspace["mounts"]},
                                   "env": {"A": "1"}}
    assert MirageSandboxProvider.from_config()._api.url == URL


@pytest.mark.parametrize(("config", "message"), [
    ({"api_key": "k"}, "unknown key"),
    ({"url": " "}, "non-empty string"),
    ({"token": 3}, "non-empty string"),
    ({"workspace": "mirage.yaml"}, "must be a table"),
    ({"workspace": {"network": False}}, r"sets \['network'\]"),
    ({"workspace": {"max_memory": "1GB", "workspace_id": "w"}}, r"sets \['max_memory', 'workspace_id'\]"),
    ({"workspace": {"mounts": ["/data"]}}, "table of mounts"),
])
def test_from_config_refuses_bad_config(config, message):
    with pytest.raises(ConfigError, match=message):
        MirageSandboxProvider.from_config(**config)


@pytest.mark.asyncio
async def test_create_vm_makes_a_workspace_with_a_ram_root_a_staging_dir_and_the_requested_memory(api):
    sandbox = await _provider(api).create_vm(memory=1024)

    assert sandbox.sandbox_id.startswith("agentenv-")
    assert api.workspaces[sandbox.sandbox_id] == {
        "command_limits": NO_CAPS,
        "mounts": {"/": RAM_ROOT},
        "network": True,
        "max_memory": 1024 * 1024 * 1024,
    }
    assert api.lines == [(sandbox.sandbox_id, "mkdir -p /tmp", "/")]
    assert (sandbox.type, sandbox.mode, sandbox.tunnel_urls, sandbox.vnc_url) == ("mirage", "vm", {}, None)
    assert sandbox.network_policy == NetworkPolicy()


@pytest.mark.asyncio
async def test_create_vm_holds_the_workspace_to_the_allowlist_from_its_first_line(api):
    policy = NetworkPolicy(mode=ALLOWLIST, allow_hosts=("pypi.org",), allow_cidrs=("10.0.0.0/8",))
    provider = _provider(api)

    sandbox = await provider.create_vm(network_policy=policy)

    effective = provider.effective_network_policy(policy)
    assert sandbox.network_policy == effective
    assert api.workspaces[sandbox.sandbox_id]["network"] == {
        "allowed_domains": [*effective.allow_hosts, *effective.allow_cidrs]}
    assert effective.allow_hosts[0] == "pypi.org" and "10.0.0.0/8" in effective.allow_cidrs


@pytest.mark.asyncio
async def test_create_vm_adds_the_configured_workspaces_mounts_and_settings(api):
    s3 = {"vfs": "s3", "mode": "read", "config": {"bucket": "data", "access_key_id": "resolved"}}
    limits = {"grep": {"max_lines": 50}}
    sandbox = await _provider(api, workspace={"mounts": {"/data": s3}, "env": {"TZ": "UTC"},
                                              "command_limits": limits}).create_vm()

    config = api.workspaces[sandbox.sandbox_id]
    assert config["mounts"] == {"/": RAM_ROOT, "/data": s3}
    assert (config["env"], config["command_limits"]) == ({"TZ": "UTC"}, limits)


@pytest.mark.asyncio
async def test_a_configured_root_mount_replaces_the_ram_root(api):
    disk = {"vfs": "disk", "mode": "write", "config": {"root": "/srv/sandboxes"}}
    sandbox = await _provider(api, workspace={"mounts": {"/": disk}}).create_vm()
    assert api.workspaces[sandbox.sandbox_id]["mounts"] == {"/": disk}


@pytest.mark.asyncio
@pytest.mark.parametrize(("kwargs", "message"), [
    ({"image": "ubuntu:24.04"}, "boots no image"),
    ({"exposed_ports": [8080]}, r"serves no ports, so it can't expose \[8080\]"),
])
async def test_create_vm_refuses_an_image_or_ports_before_anything_is_made(api, kwargs, message):
    with pytest.raises(ValueError, match=message):
        await _provider(api).create_vm(**kwargs)
    assert api.requests == []


@pytest.mark.asyncio
async def test_create_vm_ignores_boot_mode_and_env_with_a_warning(api, caplog):
    with caplog.at_level(logging.WARNING):
        await _provider(api).create_vm(boot_mode="uefi", env={"A": "1"})
    assert "Ignoring boot_mode=uefi" in caplog.text and "Ignoring env" in caplog.text


@pytest.mark.asyncio
async def test_a_create_whose_setup_fails_deletes_its_workspace(api):
    api.shell_answers = [{"exit_code": 1, "stderr": "mkdir: /tmp: Disk quota exceeded"}]
    with pytest.raises(RuntimeError, match="Disk quota exceeded"):
        await _provider(api).create_vm()
    assert api.workspaces == {} and len(api.deleted) == 1


@pytest.mark.asyncio
async def test_a_create_the_daemon_refuses_raises_its_error_and_deletes_nothing(api):
    api.create_answer = error(400, "invalid_value")
    with pytest.raises(MirageError, match="400 invalid_value") as raised:
        await _provider(api).create_vm()
    assert (raised.value.status_code, raised.value.code) == (400, "invalid_value")
    assert [request.method for request in api.requests] == ["POST"]


@pytest.mark.asyncio
async def test_a_create_whose_answer_is_lost_deletes_the_workspace_it_made(api):
    api.create_answer = httpx.ReadError("connection lost")
    with pytest.raises(httpx.ReadError):
        await _provider(api).create_vm()
    assert api.workspaces == {} and len(api.deleted) == 1


@pytest.mark.asyncio
async def test_a_create_cancelled_while_the_daemon_answers_deletes_the_workspace_it_made(api):
    arrived, never = asyncio.Event(), asyncio.Event()

    async def slow_create(request: httpx.Request) -> httpx.Response:
        response = api._handle(request)
        if request.method == "POST" and request.url.path == "/v1/workspaces":
            arrived.set()
            await never.wait()
        return response

    create = asyncio.create_task(MirageSandboxProvider(url=URL, transport=httpx.MockTransport(slow_create)).create_vm())
    await arrived.wait()
    create.cancel()
    with pytest.raises(asyncio.CancelledError):
        await create
    assert api.workspaces == {} and len(api.deleted) == 1


@pytest.mark.asyncio
async def test_a_daemon_that_doesnt_answer_deletes_nothing():
    methods = []

    def refuse(request: httpx.Request) -> httpx.Response:
        methods.append(request.method)
        raise httpx.ConnectError("connection refused", request=request)

    provider = MirageSandboxProvider(url=URL, transport=httpx.MockTransport(refuse))
    with pytest.raises(httpx.ConnectError):
        await provider.create_vm()
    assert methods == ["POST"]


@pytest.mark.asyncio
async def test_get_sandbox_reconnects_from_a_fresh_provider(api):
    created = await _provider(api).create_vm()
    api.shell_answers = [{"stdout": "hi\n"}]

    reconnected = await _provider(api).get_sandbox(created.sandbox_id)

    assert (reconnected.sandbox_id, reconnected.network_policy) == (created.sandbox_id, None)
    assert await reconnected.exec_with_output("echo", "hi") == (0, "hi\n", "")


@pytest.mark.asyncio
async def test_a_gone_workspace_is_not_found_and_terminating_it_is_not_an_error(api):
    provider = _provider(api)
    sandbox = await provider.create_vm()

    await sandbox.terminate()
    await sandbox.terminate()
    await provider.terminate_sandbox(sandbox.sandbox_id)

    assert api.deleted == [sandbox.sandbox_id]
    with pytest.raises(SandboxNotFoundError):
        await provider.get_sandbox(sandbox.sandbox_id)


@pytest.mark.asyncio
async def test_a_container_is_refused_before_anything_is_made(api):
    with pytest.raises(ValueError, match=r"serves no ports, so it can't expose \[8080\]"):
        await _provider(api).create_container(image_name="ghcr.io/acme/agent:1", port=8080, env={})
    assert api.requests == []


@pytest.mark.asyncio
async def test_the_token_goes_to_the_daemon_on_every_call():
    api = FakeMirage(token=TOKEN)
    provider = _provider(api, token=TOKEN)
    sandbox = await provider.create_vm()
    await sandbox.terminate()
    assert {request.headers["Authorization"] for request in api.requests} == {f"Bearer {TOKEN}"}
