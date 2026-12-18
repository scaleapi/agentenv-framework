"""Large collected files go from the sandbox to the object store as a presigned multipart upload."""

import asyncio
import re
import threading

import pytest

import agent_env.task_step.task_steps.collect_artifacts as ca
from agent_env.providers.sandbox_providers.sandbox_provider import SANDBOX_MODE_VM
from agent_env.store.object_store import ObjectMetadata
from agent_env.task_step.context import TaskStepContext
from agent_env.task_step.task_steps.collect_artifacts import (
    DIRECT_UPLOAD_THRESHOLD_BYTES,
    CollectArtifactsTaskStep,
    _part_plan,
)

MIB = 1024**2
OBJECT_URL = "s3://bucket/artifacts/collected_artifacts/uid/1/task.zip"


class _ObjectStore:
    def __init__(self, *, presigns=True, stored_size=None):
        self.presigns = presigns
        self.stored_size = stored_size
        self.started, self.completed, self.aborted = [], [], []

    def start_multipart_upload(self, object_url, content_type):
        self.started.append((object_url, content_type))
        return "upload-1" if self.presigns else None

    def signed_upload_part_url(self, object_url, upload_id, part_number, expires_in=3600):
        return f"https://bucket.s3.example/key?uploadId={upload_id}&partNumber={part_number}"

    def complete_multipart_upload(self, object_url, upload_id, etags):
        self.completed.append(etags)
        return object_url

    def abort_multipart_upload(self, object_url, upload_id):
        self.aborted.append(upload_id)

    def get_object_metadata_at(self, object_url):
        return ObjectMetadata(size=self.stored_size)


class _ArtifactStore:
    def __init__(self, object_store):
        self.object_store = object_store

    def object_destination(self, artifact_type, id, version, object_name):
        assert (artifact_type, id, version, object_name) == ("collected_artifacts", "uid", 1, "task.zip")
        return self.object_store, OBJECT_URL


class _Sandbox:
    """Container-mode sandbox answering the curl probe, `stat`, and part uploads."""

    sandbox_id = "sb-1"

    def __init__(self, *, size=0, has_curl=True, failing_parts=(), fail_times=99, mode="container"):
        self.mode = mode
        self.size = size
        self.commands: list[tuple] = []
        self.has_curl = has_curl
        self.failing_parts = set(failing_parts)
        self.fail_times = fail_times
        self.attempts: dict[int, int] = {}
        self.scripts: list[str] = []

    async def exec_with_output(self, *args):
        if args[:2] == ("sh", "-c"):
            return (0, "/usr/bin/curl\n/bin/bash\n", "") if self.has_curl else (1, "", "")
        if "stat" in args[:7]:
            return 0, f"81a4:{self.size}\n", ""
        if args[0] == "find":
            return 0, "", ""
        self.commands.append(args)
        bash = args[1:] if args[:1] == ("sudo",) else args
        assert bash[:2] == ("bash", "-c")
        script = bash[2]
        self.scripts.append(script)
        part = int(re.search(r"partNumber=(\d+)", script).group(1))
        self.attempts[part] = self.attempts.get(part, 0) + 1
        if part in self.failing_parts and self.attempts[part] <= self.fail_times:
            return 22, "", "curl: (22) The requested URL returned error: 403"
        return 0, f'HTTP/1.1 100 Continue\r\n\r\nHTTP/1.1 200 OK\r\nETag: "etag-{part}"\r\n\r\n', ""


def _step():
    return CollectArtifactsTaskStep(id="collect", version=None)


async def _upload(sandbox, object_store, size):
    sandbox.size = sandbox.size or size
    return await _step()._upload_direct(
        sandbox, None, "/tmp/harbor/out/task.zip", size, "task.zip", _ArtifactStore(object_store), "uid", 1,
        "application/zip",
    )


@pytest.mark.parametrize(
    ("size", "expected"),
    [
        (1, (512 * MIB, 1)),
        (512 * MIB, (512 * MIB, 1)),
        (512 * MIB + 1, (512 * MIB, 2)),
        (34 * 10**9, (512 * MIB, 64)),
        (10_000 * 512 * MIB, (512 * MIB, 10_000)),
        (10_000 * 512 * MIB + 1, (513 * MIB, 9_981)),
        (5 * 1024**4, (525 * MIB, 9_987)),
        (10_000 * 5 * 1024**3, (5 * 1024**3, 10_000)),
    ],
)
def test_parts_are_whole_mib_and_never_more_than_s3_allows(size, expected):
    part_size, count = _part_plan(size)
    assert (part_size, count) == expected
    assert part_size % MIB == 0
    assert (count - 1) * part_size < size <= count * part_size


def test_a_file_too_big_for_one_multipart_upload_is_refused():
    with pytest.raises(ValueError):
        _part_plan(10_000 * 5 * 1024**3 + 1)


@pytest.mark.parametrize(
    ("size", "direct"),
    [(DIRECT_UPLOAD_THRESHOLD_BYTES - 1, False), (DIRECT_UPLOAD_THRESHOLD_BYTES, True)],
)
@pytest.mark.asyncio
async def test_the_threshold_picks_the_direct_upload(monkeypatch, size, direct):
    step = _step()
    calls = []

    async def upload_direct(*args):
        calls.append("direct")
        return "s3://bucket/direct"

    async def collect_file(*args):
        calls.append("exec")
        return "s3://bucket/exec"

    monkeypatch.setattr(step, "_upload_direct", upload_direct)
    monkeypatch.setattr(step, "_collect_file", collect_file)
    monkeypatch.setattr(step, "_register_file_artifact", lambda *a: None)

    class _Provider:
        async def close(self):
            pass

    collected, _, _ = await step._collect_items(
        _Provider(), _Sandbox(size=size), None, [("task.zip", "/tmp/task.zip", "task.zip")],
        TaskStepContext(), object(), "uid", 1,
    )
    assert calls == (["direct"] if direct else ["exec"])
    assert collected == {"task.zip": "s3://bucket/direct" if direct else "s3://bucket/exec"}


@pytest.mark.asyncio
async def test_a_store_that_cannot_presign_falls_back_to_exec(monkeypatch):
    step = _step()
    monkeypatch.setattr(step, "_collect_file", _returning("s3://bucket/exec"))
    monkeypatch.setattr(step, "_register_file_artifact", lambda *a: None)
    object_store = _ObjectStore(presigns=False)

    class _Provider:
        async def close(self):
            pass

    class _Store(_ArtifactStore):
        def object_destination(self, *args):
            return self.object_store, OBJECT_URL

    collected, _, _ = await step._collect_items(
        _Provider(), _Sandbox(size=DIRECT_UPLOAD_THRESHOLD_BYTES), None, [("task.zip", "/tmp/task.zip", "task.zip")],
        TaskStepContext(), _Store(object_store), "uid", 1,
    )
    assert collected == {"task.zip": "s3://bucket/exec"}
    assert len(object_store.started) == 1 and not object_store.completed


@pytest.mark.asyncio
async def test_a_sandbox_without_curl_falls_back_before_starting_an_upload():
    object_store = _ObjectStore()
    assert await _upload(_Sandbox(has_curl=False), object_store, 3 * MIB) is None
    assert object_store.started == []


@pytest.mark.asyncio
async def test_parts_stream_their_exact_byte_ranges_and_complete_in_order(monkeypatch):
    monkeypatch.setattr(ca, "_PART_SIZE_BYTES", MIB)
    size = 2 * MIB + 100
    object_store = _ObjectStore(stored_size=size)
    sandbox = _Sandbox()

    assert await _upload(sandbox, object_store, size) == OBJECT_URL
    assert object_store.completed == [['"etag-1"', '"etag-2"', '"etag-3"']]
    assert object_store.aborted == []
    by_part = {int(re.search(r"partNumber=(\d+)", s).group(1)): s for s in sandbox.scripts}
    assert "skip=0 count=1 " in by_part[1] and "'Content-Length: 1048576'" in by_part[1]
    assert "skip=2 count=1 " in by_part[3] and "'Content-Length: 100'" in by_part[3]
    assert all(s.startswith("dd if=/tmp/harbor/out/task.zip bs=1048576 ") for s in sandbox.scripts)
    assert all(c[:2] == ("bash", "-c") for c in sandbox.commands)


@pytest.mark.asyncio
async def test_in_a_vm_sudo_leads_the_command_and_the_script_starts_with_the_docker_exec(monkeypatch):
    """Providers that run as root drop only a standalone sudo, and the local one leaves a script's container
    paths alone only when it starts with ``docker exec``."""
    monkeypatch.setattr(ca, "_PART_SIZE_BYTES", MIB)
    object_store = _ObjectStore(stored_size=MIB)
    sandbox = _Sandbox(size=MIB, mode=SANDBOX_MODE_VM)

    await _step()._upload_direct(
        sandbox, "agent-1", "/app/artifact/task.zip", MIB, "task.zip", _ArtifactStore(object_store), "uid", 1,
        "application/zip",
    )
    [command] = sandbox.commands
    assert command[:3] == ("sudo", "bash", "-c")
    assert command[3].startswith("docker exec -u 0 agent-1 dd if=/app/artifact/task.zip ")
    assert "sudo" not in command[3]


@pytest.mark.asyncio
async def test_a_file_that_grows_while_it_uploads_aborts_the_upload(monkeypatch):
    monkeypatch.setattr(ca, "_PART_SIZE_BYTES", MIB)
    object_store = _ObjectStore(stored_size=2 * MIB)
    sandbox = _Sandbox(size=2 * MIB + 7)  # it was 2 MiB when the collect sized it

    with pytest.raises(RuntimeError, match="changed from"):
        await _upload(sandbox, object_store, 2 * MIB)
    assert object_store.completed == []
    assert object_store.aborted == ["upload-1"]


@pytest.mark.asyncio
async def test_a_cancel_while_the_upload_starts_aborts_it_once_it_exists():
    started = threading.Event()
    release = threading.Event()

    class _SlowStart(_ObjectStore):
        def start_multipart_upload(self, object_url, content_type):
            started.set()
            release.wait(5)
            return super().start_multipart_upload(object_url, content_type)

    object_store = _SlowStart(stored_size=MIB)
    task = asyncio.ensure_future(_upload(_Sandbox(size=MIB), object_store, MIB))
    await asyncio.to_thread(started.wait, 5)
    task.cancel()
    await asyncio.sleep(0)
    release.set()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert object_store.aborted == ["upload-1"]


@pytest.mark.asyncio
async def test_a_part_that_fails_once_is_retried(monkeypatch):
    monkeypatch.setattr(ca, "_PART_SIZE_BYTES", MIB)
    monkeypatch.setattr(ca.asyncio, "sleep", _returning(None))
    object_store = _ObjectStore(stored_size=2 * MIB)
    sandbox = _Sandbox(failing_parts={2}, fail_times=1)

    assert await _upload(sandbox, object_store, 2 * MIB) == OBJECT_URL
    assert sandbox.attempts == {1: 1, 2: 2}
    assert object_store.completed == [['"etag-1"', '"etag-2"']]


@pytest.mark.asyncio
async def test_a_failed_part_aborts_the_upload_and_fails_the_collect(monkeypatch):
    monkeypatch.setattr(ca, "_PART_SIZE_BYTES", MIB)
    monkeypatch.setattr(ca.asyncio, "sleep", _returning(None))
    object_store = _ObjectStore(stored_size=3 * MIB)
    sandbox = _Sandbox(size=3 * MIB, failing_parts={2})
    monkeypatch.setattr(ca, "DIRECT_UPLOAD_THRESHOLD_BYTES", MIB)
    step = _step()

    async def no_exec_fallback(*args):
        raise AssertionError("a failed direct upload must not fall back to the exec read")

    monkeypatch.setattr(step, "_collect_file", no_exec_fallback)

    class _Provider:
        async def close(self):
            pass

    class _Store(_ArtifactStore):
        def object_destination(self, *args):
            return self.object_store, OBJECT_URL

    context = TaskStepContext()
    collected, artifacts, failures = await step._collect_items(
        _Provider(), sandbox, None, [("task.zip", "/tmp/harbor/out/task.zip", "task.zip")],
        context, _Store(object_store), "uid", 1,
    )
    assert (collected, artifacts, failures) == ({}, {}, ["/tmp/harbor/out/task.zip"])
    assert object_store.aborted == ["upload-1"] and object_store.completed == []
    assert sandbox.attempts[2] == ca._PART_ATTEMPTS

    with pytest.raises(RuntimeError, match="part 2 of /tmp/harbor/out/task.zip failed after 3 attempts"):
        await _upload(_Sandbox(failing_parts={2}), _ObjectStore(), 3 * MIB)


@pytest.mark.asyncio
async def test_a_sandbox_that_cannot_reach_the_store_falls_back_to_exec(monkeypatch):
    monkeypatch.setattr(ca, "_PART_SIZE_BYTES", MIB)
    monkeypatch.setattr(ca.asyncio, "sleep", _returning(None))
    monkeypatch.setattr(ca, "DIRECT_UPLOAD_THRESHOLD_BYTES", MIB)
    object_store = _ObjectStore()
    sandbox = _Sandbox(size=3 * MIB, failing_parts={1, 2, 3})
    step = _step()
    read_over_exec = []

    async def exec_read(sandbox, container, source_path, *args):
        read_over_exec.append(source_path)
        return OBJECT_URL

    monkeypatch.setattr(step, "_collect_file", exec_read)

    class _Provider:
        async def close(self):
            pass

    class _Store(_ArtifactStore):
        def object_destination(self, *args):
            return self.object_store, OBJECT_URL

    collected, _, failures = await step._collect_items(
        _Provider(), sandbox, None, [("task.zip", "/tmp/harbor/out/task.zip", "task.zip")],
        TaskStepContext(), _Store(object_store), "uid", 1,
    )
    assert (collected, failures) == ({"task.zip": OBJECT_URL}, [])
    assert read_over_exec == ["/tmp/harbor/out/task.zip"]
    assert object_store.aborted == ["upload-1"] and object_store.completed == []


@pytest.mark.asyncio
async def test_a_size_mismatch_after_completing_fails(monkeypatch):
    monkeypatch.setattr(ca, "_PART_SIZE_BYTES", MIB)
    object_store = _ObjectStore(stored_size=2 * MIB - 1)

    with pytest.raises(RuntimeError, match="holds 2097151 bytes after the upload but /tmp/harbor/out/task.zip is 2097152"):
        await _upload(_Sandbox(), object_store, 2 * MIB)
    assert object_store.completed and object_store.aborted == []


def _returning(value):
    async def fn(*args, **kwargs):
        return value
    return fn
