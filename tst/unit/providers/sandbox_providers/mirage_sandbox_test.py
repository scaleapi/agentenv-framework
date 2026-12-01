"""Offline unit tests for the Mirage workspace sandbox: lines, file writes and what it refuses."""

from __future__ import annotations

import io
import os
from types import SimpleNamespace

import httpx
import pytest

from agent_env.providers.sandbox_providers.mirage import sandbox as sandbox_module
from agent_env.providers.sandbox_providers.mirage.sandbox import (
    FILE_PIECE_BYTES,
    MirageApi,
    MirageSandbox,
)
from agent_env.providers.sandbox_providers.sandbox import NetworkPolicy
from agent_env.providers.sandbox_providers.sandbox_provider import SandboxNotFoundError
from tst.unit.providers.sandbox_providers.mirage_fakes import URL, FakeMirage, error

WORKSPACE = "agentenv-0123456789abcdef"


@pytest.fixture
def api():
    fake = FakeMirage()
    fake.workspaces[WORKSPACE] = {}
    return fake


def _sandbox(api: FakeMirage) -> MirageSandbox:
    return MirageSandbox(MirageApi(URL, transport=api.transport()), WORKSPACE, network_policy=NetworkPolicy())


def _lines(api: FakeMirage) -> list[str]:
    return [line for _, line, _ in api.lines]


@pytest.mark.asyncio
async def test_exec_runs_argv_as_a_line_from_root_without_sudo(api):
    api.shell_answers = [{"stdout": "hi there\n"}]
    assert await _sandbox(api).exec_with_output("sudo", "echo", "hi there") == (0, "hi there\n", "")
    assert api.lines == [(WORKSPACE, "echo 'hi there'", "/")]


@pytest.mark.asyncio
async def test_bash_c_runs_its_script_as_the_line(api):
    sandbox = _sandbox(api)
    await sandbox.exec_script("cd /app && (bash check.sh\n)")
    await sandbox.exec("bash", "-c", 'echo "$0"', "zero")
    await sandbox.exec("echo", "sudo")
    assert _lines(api) == ["cd /app && (bash check.sh\n)", "bash -c 'echo \"$0\"' zero", "echo sudo"]


@pytest.mark.asyncio
async def test_exec_keeps_the_lines_exit_code_and_streams_apart(api):
    api.shell_answers = [{"exit_code": 3, "stdout": "out\n", "stderr": "err\n"}]
    assert await _sandbox(api).exec_with_output("bash", "-c", "exit 3") == (3, "out\n", "err\n")


@pytest.mark.asyncio
async def test_only_a_line_waits_for_its_answer_with_no_read_timeout(api):
    timeouts = []
    handle = api._handle

    def record(request: httpx.Request) -> httpx.Response:
        timeouts.append((request.url.path.rsplit("/", 1)[-1], request.extensions["timeout"]["read"]))
        return handle(request)

    sandbox = MirageSandbox(MirageApi(URL, transport=httpx.MockTransport(record)), WORKSPACE, network_policy=None)
    await sandbox.exec("true")
    await sandbox.terminate()
    assert timeouts == [("shell", None), (WORKSPACE, 60.0)]


@pytest.mark.asyncio
async def test_a_lost_answer_is_exit_minus_one(api):
    api.shell_answers = [httpx.RemoteProtocolError("closed"), httpx.ConnectError("refused")]
    sandbox = _sandbox(api)

    code, stdout, stderr = await sandbox.exec_with_output("true")
    assert (code, stdout) == (-1, "") and "RemoteProtocolError: closed" in stderr
    with pytest.raises(RuntimeError, match=r"exit -1"):
        await sandbox.exec_script("true")


@pytest.mark.asyncio
async def test_a_line_in_a_gone_workspace_is_not_found(api):
    del api.workspaces[WORKSPACE]
    with pytest.raises(SandboxNotFoundError):
        await _sandbox(api).exec("true")


@pytest.mark.asyncio
async def test_a_file_call_into_a_missing_folder_is_its_errno_not_a_gone_workspace(api):
    api.write_answer = error(404, "not_found", errno="ENOENT")
    with pytest.raises(sandbox_module.MirageError, match="404 not_found") as raised:
        await _sandbox(api)._write_bytes_to_vm_path(b"x", "/no/such/dir/f")
    assert raised.value.errno == "ENOENT"


@pytest.mark.asyncio
async def test_a_line_the_daemon_refuses_raises_its_error(api):
    api.shell_answers = [error(429, "rate_limited")]
    with pytest.raises(sandbox_module.MirageError, match="429 rate_limited"):
        await _sandbox(api).exec("true")


@pytest.mark.asyncio
async def test_load_object_file_writes_the_object_through_file_calls_a_piece_at_a_time(api, monkeypatch):
    payload = os.urandom(2 * FILE_PIECE_BYTES + 17)
    store = SimpleNamespace(open=lambda url: io.BytesIO(payload) if url == "s3://bucket/blob" else None)
    monkeypatch.setattr(sandbox_module, "get_config", lambda: SimpleNamespace(get_object_store_at=lambda url: store))

    await _sandbox(api).load_object_file("s3://bucket/blob", "/app/blob.bin")

    assert api.files[(WORKSPACE, "/app/blob.bin")] == payload
    assert api.file_calls == [("write", "/app/blob.bin", FILE_PIECE_BYTES), ("append", "/app/blob.bin", FILE_PIECE_BYTES),
                              ("append", "/app/blob.bin", 17)]
    assert api.lines == []


@pytest.mark.asyncio
async def test_an_empty_object_is_an_empty_file(api, monkeypatch):
    store = SimpleNamespace(open=lambda url: io.BytesIO(b""))
    monkeypatch.setattr(sandbox_module, "get_config", lambda: SimpleNamespace(get_object_store_at=lambda url: store))
    await _sandbox(api).load_object_file("s3://bucket/empty", "/app/empty")
    assert api.files[(WORKSPACE, "/app/empty")] == b""


@pytest.mark.asyncio
async def test_a_secret_reaches_its_file_through_file_calls_never_a_line(api):
    await _sandbox(api).write_secret_file(b"hunter2", "/run/secrets/password")
    assert api.files[(WORKSPACE, "/run/secrets/password")] == b"hunter2"
    assert _lines(api) == ["mkdir -p /run/secrets"]


@pytest.mark.asyncio
async def test_a_workspace_is_ready_once_the_daemon_has_it(api):
    sandbox = _sandbox(api)
    await sandbox.setup_vm_for_gateway([])
    del api.workspaces[WORKSPACE]
    with pytest.raises(SandboxNotFoundError):
        await sandbox.wait_for_vm()
