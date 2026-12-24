from __future__ import annotations

import asyncio
import logging
import threading
from unittest.mock import AsyncMock

import httpx
import pytest

from agent_env.config import configure, get_config, reset_config
from agent_env.providers.sandbox_providers.local_docker import (
    provider as local_docker_provider,
)
from agent_env.providers.sandbox_providers import sandbox as sandbox_module
from agent_env.providers.sandbox_providers import sandbox_provider as sp_mod
from agent_env.store.object_store import LocalFilesystemObjectStore
from agent_env.store.routing import LocalRunObjectStore
from agent_env.task.outcome import FailedStep, error_text
from agent_env.task_step.task_steps import load_artifact
from agent_env.task_step.context import DeployedSandbox, TaskStepContext
from agent_env.providers.sandbox_providers.local_docker.provider import LocalSandbox
from agent_env.task_step.task_steps.load_artifact import LoadArtifactTaskStep

PRIVATE = "https://files.example/private/report.pdf"
PUBLIC = "https://files.example/public/notes.txt"
SIGNED = "https://files.example/private/report.pdf?signature=abc"


class _SigningStore(LocalFilesystemObjectStore):
    def signed_fetch_url(self, url: str, *, task_instance_id: str | None = None) -> str | None:
        return SIGNED if url == PRIVATE else None


@pytest.fixture
def signing_store(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    store = _SigningStore(str(tmp_path / "objects"))
    configure(object_store=store)
    yield store
    reset_config()


def _context(sandbox, monkeypatch, mode="container"):
    async def _get_sandbox(sandbox_id):
        return sandbox

    monkeypatch.setattr(
        sp_mod,
        "get_sandbox_provider",
        lambda: type("P", (), {"get_sandbox": staticmethod(_get_sandbox)})(),
    )
    ctx = TaskStepContext()
    ctx.deployed_sandboxes = [
        DeployedSandbox(sandbox_name="bundler", sandbox_id="sb-1", sandbox_mode=mode)
    ]
    return ctx


def _sandbox():
    sandbox = AsyncMock()
    sandbox.mode = "container"
    sandbox.container_name = "agent-local-1"
    return sandbox


@pytest.mark.asyncio
async def test_a_url_the_store_signs_is_fetched_signed_and_the_rest_as_written(
    signing_store, monkeypatch
):
    sandbox = _sandbox()
    step = LoadArtifactTaskStep(
        id="load",
        version=None,
        sandbox_name="bundler",
        urls=[PRIVATE, PUBLIC],
        destination_path="/work/inputs",
    )

    await step.execute(_context(sandbox, monkeypatch))

    assert sorted(c.args for c in sandbox.write_file_from_url.await_args_list) == [
        (SIGNED, "/work/inputs/report.pdf"),
        (PUBLIC, "/work/inputs/notes.txt"),
    ]


@pytest.mark.asyncio
async def test_the_signed_url_is_kept_out_of_the_log_and_the_run_record(
    signing_store, monkeypatch, caplog
):
    sandbox = _sandbox()
    step = LoadArtifactTaskStep(
        id="load",
        version=None,
        sandbox_name="bundler",
        urls=[PRIVATE],
        destination_path="/work/inputs",
    )

    with caplog.at_level(logging.INFO):
        ctx = await step.execute(_context(sandbox, monkeypatch))

    assert PRIVATE in caplog.text
    assert "signature=abc" not in caplog.text
    assert "signature=abc" not in repr(ctx.metadata)
    assert step.to_dict()["urls"] == [PRIVATE]


class _Vm:
    """A VM whose shell logs each script the way the local sandbox does."""

    def __init__(self, fails=False):
        self.scripts: list[str] = []
        self.fails = fails

    def scoped_name(self, name):
        return name

    async def exec_script(self, script, **kw):
        self.scripts.append(script)
        logging.getLogger(local_docker_provider.__name__).debug(
            "LocalSandbox exec: %s", script
        )
        if self.fails and script.startswith("curl"):
            raise RuntimeError(f"Script failed: {script}")
        return ""

    async def docker_cp(self, source, destination, *, remove_source=False):
        pass


@pytest.mark.asyncio
@pytest.mark.parametrize("container_name", [None, "task-container"])
async def test_a_vm_and_a_named_container_fetch_the_signed_url(
    signing_store, monkeypatch, caplog, container_name
):
    vm = _Vm()
    ctx = _context(vm, monkeypatch, mode="vm")
    ctx.metadata["deployed_docker_containers"] = [
        {"container_name": "task-container", "sandbox_name": "bundler"}
    ]
    step = LoadArtifactTaskStep(
        id="load",
        version=None,
        sandbox_name="bundler",
        container_name=container_name,
        urls=[PRIVATE],
        destination_path="/work/inputs",
    )

    with caplog.at_level(logging.DEBUG):
        ctx = await step.execute(ctx)

    assert [SIGNED in script for script in vm.scripts if script.startswith("curl")] == [
        True
    ]
    assert "curl" in caplog.text and PRIVATE in caplog.text
    assert "signature=abc" not in caplog.text
    assert "signature=abc" not in repr(ctx.metadata)


@pytest.mark.asyncio
async def test_a_failed_vm_download_names_the_url_as_written(
    signing_store, monkeypatch
):
    step = LoadArtifactTaskStep(
        id="load",
        version=None,
        sandbox_name="bundler",
        urls=[PRIVATE],
        destination_path="/work/inputs",
    )

    with pytest.raises(RuntimeError) as failure:
        await step.execute(_context(_Vm(fails=True), monkeypatch, mode="vm"))

    assert PRIVATE in str(failure.value)
    assert "signature=abc" not in str(failure.value)
    assert failure.value.__context__ is None


def _http_sandbox(status, redirect_to=None):
    """A sandbox that downloads over httpx and follows redirects, as the sandboxes without curl do."""
    sandbox = _sandbox()

    def reply(request):
        if redirect_to and request.url.host == "files.example" and request.url.query:
            return httpx.Response(307, headers={"location": redirect_to})
        return httpx.Response(status, content=b"pdf")

    async def write_file_from_url(url, destination_path, **kw):
        async with httpx.AsyncClient(transport=httpx.MockTransport(reply), follow_redirects=True) as http:
            (await http.get(url)).raise_for_status()

    sandbox.write_file_from_url = write_file_from_url
    return sandbox


REDIRECT = "https://eu.files.example/private/report.pdf?signature=abc"


@pytest.mark.asyncio
@pytest.mark.parametrize("status", [200, 403])
async def test_a_redirected_signed_download_keeps_the_signature_out_of_the_log_and_the_error(
    signing_store, monkeypatch, caplog, status
):
    step = LoadArtifactTaskStep(
        id="load", version=None, sandbox_name="bundler", urls=[PRIVATE], destination_path="/work/inputs",
    )
    failure = None

    with caplog.at_level(logging.INFO, logger="httpx"):
        try:
            await step.execute(_context(_http_sandbox(status, REDIRECT), monkeypatch))
        except httpx.HTTPStatusError as error:
            failure = str(error)

    assert "eu.files.example/private/report.pdf" in caplog.text
    assert "signature=abc" not in caplog.text
    assert (failure is None) == (status == 200)
    assert "signature=abc" not in (failure or "")


@pytest.mark.asyncio
async def test_a_signed_url_the_client_respells_keeps_the_signature_out_of_the_log_and_the_error(
    tmp_path, monkeypatch, caplog
):
    class _PortStore(LocalFilesystemObjectStore):
        def signed_fetch_url(self, url, *, task_instance_id=None):
            return "https://FILES.example:443/private/report.pdf?signature=abc"

    monkeypatch.chdir(tmp_path)
    configure(object_store=_PortStore(str(tmp_path / "objects")))
    step = LoadArtifactTaskStep(
        id="load", version=None, sandbox_name="bundler", urls=[PRIVATE], destination_path="/work/inputs",
    )

    try:
        with caplog.at_level(logging.INFO, logger="httpx"), pytest.raises(httpx.HTTPStatusError) as failure:
            await step.execute(_context(_http_sandbox(403), monkeypatch))
    finally:
        reset_config()

    assert "403" in str(failure.value) and PRIVATE in str(failure.value)
    assert "signature=abc" not in str(failure.value)
    assert "signature=abc" not in caplog.text


@pytest.mark.asyncio
@pytest.mark.parametrize("failure", ["config", "credentials"])
async def test_urls_still_load_when_no_object_store_can_be_built(monkeypatch, failure):
    monkeypatch.setenv("AGENT_ENV_OBJECT_STORE", "nonsense")
    reset_config()
    if failure == "credentials":

        def _unreachable(self):
            raise OSError("credentials endpoint unreachable")

        monkeypatch.setattr(type(get_config()), "get_object_store", _unreachable)
    sandbox = _sandbox()
    step = LoadArtifactTaskStep(
        id="load", version=None, sandbox_name="bundler", urls=[PUBLIC], destination_path="/work/inputs",
    )

    try:
        await step.execute(_context(sandbox, monkeypatch))
    finally:
        reset_config()

    sandbox.write_file_from_url.assert_awaited_once_with(PUBLIC, "/work/inputs/notes.txt")


@pytest.mark.asyncio
async def test_an_http_download_logs_the_url_as_written(
    signing_store, monkeypatch, caplog
):
    step = LoadArtifactTaskStep(
        id="load",
        version=None,
        sandbox_name="bundler",
        urls=[PRIVATE, PUBLIC],
        destination_path="/work/inputs",
    )

    with caplog.at_level(logging.INFO, logger="httpx"):
        await step.execute(_context(_http_sandbox(200), monkeypatch))

    assert f"GET {PRIVATE}?<redacted> " in caplog.text and f"GET {PUBLIC} " in caplog.text
    assert "signature=abc" not in caplog.text


@pytest.mark.asyncio
async def test_a_failed_http_download_names_the_url_as_written(
    signing_store, monkeypatch, caplog
):
    step = LoadArtifactTaskStep(
        id="load",
        version=None,
        sandbox_name="bundler",
        urls=[PRIVATE],
        destination_path="/work/inputs",
    )

    with (
        caplog.at_level(logging.INFO, logger="httpx"),
        pytest.raises(httpx.HTTPStatusError) as failure,
    ):
        await step.execute(_context(_http_sandbox(403), monkeypatch))

    assert "403" in str(failure.value) and PRIVATE in str(failure.value)
    assert failure.value.__context__ is None
    assert "through its signed URL (HTTPStatusError" in caplog.text
    assert "signature=abc" not in str(failure.value)
    assert "signature=abc" not in caplog.text


@pytest.mark.asyncio
async def test_a_failed_download_of_an_unsigned_url_raises_what_the_sandbox_raised(
    signing_store, monkeypatch
):
    step = LoadArtifactTaskStep(
        id="load",
        version=None,
        sandbox_name="bundler",
        urls=[PUBLIC],
        destination_path="/work/inputs",
    )

    with pytest.raises(httpx.HTTPStatusError):
        await step.execute(_context(_http_sandbox(403), monkeypatch))


@pytest.mark.asyncio
async def test_the_local_sandbox_keeps_the_signature_out_of_its_log_and_error(tmp_path, monkeypatch, caplog):
    class _LoopbackStore(LocalFilesystemObjectStore):
        def signed_fetch_url(self, url, *, task_instance_id=None):
            return f"{url}?signature=abc"

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(sandbox_module, "CURL_RETRY_FLAGS", "--retry 0")
    configure(object_store=_LoopbackStore(str(tmp_path / "objects")))
    step = LoadArtifactTaskStep(
        id="load", version=None, sandbox_name="bundler", urls=["http://127.0.0.1:9/my report.pdf"],
        destination_path=str(tmp_path / "inputs"),
    )

    try:
        with caplog.at_level(logging.DEBUG), pytest.raises(RuntimeError) as failure:
            await step.execute(_context(LocalSandbox(sandbox_id="local-1"), monkeypatch, mode="vm"))
    finally:
        reset_config()

    assert "http://127.0.0.1:9/my report.pdf?<redacted>" in caplog.text
    assert "signature=abc" not in caplog.text
    assert "signature=abc" not in str(failure.value)


@pytest.mark.asyncio
async def test_a_traceback_a_sandbox_logs_during_a_signed_download_loses_the_signature(signing_store, monkeypatch, caplog):
    sandbox = _sandbox()

    async def write_file_from_url(url, destination_path, **kw):
        try:
            raise RuntimeError(f"hiccup fetching {url}")
        except RuntimeError:
            logging.getLogger("httpx").warning("retrying", exc_info=True)

    sandbox.write_file_from_url = write_file_from_url
    step = LoadArtifactTaskStep(
        id="load", version=None, sandbox_name="bundler", urls=[PRIVATE], destination_path="/work/inputs",
    )

    with caplog.at_level(logging.WARNING, logger="httpx"):
        await step.execute(_context(sandbox, monkeypatch))

    assert f"hiccup fetching {PRIVATE}?<redacted>" in caplog.text
    assert "signature=abc" not in caplog.text


@pytest.mark.asyncio
async def test_a_url_is_fetched_as_written_when_the_store_fails_to_sign(tmp_path, monkeypatch, caplog):
    class _BrokenStore(LocalFilesystemObjectStore):
        def signed_fetch_url(self, url, *, task_instance_id=None):
            raise OSError("token endpoint unreachable")

    monkeypatch.chdir(tmp_path)
    configure(object_store=_BrokenStore(str(tmp_path / "objects")))
    sandbox = _sandbox()
    step = LoadArtifactTaskStep(
        id="load", version=None, sandbox_name="bundler", urls=[PUBLIC], destination_path="/work/inputs",
    )

    try:
        with caplog.at_level(logging.WARNING):
            await step.execute(_context(sandbox, monkeypatch))
    finally:
        reset_config()

    sandbox.write_file_from_url.assert_awaited_once_with(PUBLIC, "/work/inputs/notes.txt")
    assert "could not sign" in caplog.text


@pytest.mark.asyncio
async def test_a_signed_url_that_does_not_download_is_fetched_as_written(signing_store, monkeypatch, caplog):
    sandbox = _sandbox()
    fetched = []

    async def _only_the_plain_host_is_reachable(url, dest, **kwargs):
        fetched.append(url)
        if url == SIGNED:
            raise ConnectionError(f"egress refused {url}")

    sandbox.write_file_from_url.side_effect = _only_the_plain_host_is_reachable
    step = LoadArtifactTaskStep(
        id="load", version=None, sandbox_name="bundler", urls=[PRIVATE], destination_path="/work/inputs",
    )

    with caplog.at_level(logging.WARNING):
        await step.execute(_context(sandbox, monkeypatch))

    assert fetched == [SIGNED, PRIVATE]
    assert "through its signed URL (ConnectionError" in caplog.text
    assert "signature=abc" not in caplog.text


@pytest.mark.asyncio
async def test_a_signing_error_that_holds_a_signed_url_is_logged_without_the_signature(tmp_path, monkeypatch, caplog):
    class _LeakyStore(LocalFilesystemObjectStore):
        def signed_fetch_url(self, url, *, task_instance_id=None):
            raise OSError(f"could not check {SIGNED}")

    monkeypatch.chdir(tmp_path)
    configure(object_store=_LeakyStore(str(tmp_path / "objects")))
    sandbox = _sandbox()
    step = LoadArtifactTaskStep(
        id="load", version=None, sandbox_name="bundler", urls=[PRIVATE], destination_path="/work/inputs",
    )

    try:
        with caplog.at_level(logging.DEBUG):
            await step.execute(_context(sandbox, monkeypatch))
    finally:
        reset_config()

    sandbox.write_file_from_url.assert_awaited_once_with(PRIVATE, "/work/inputs/report.pdf")
    assert "could not sign" in caplog.text and "OSError" in caplog.text
    assert "signature=abc" not in caplog.text
    assert not any(record.exc_info for record in caplog.records)


@pytest.mark.asyncio
async def test_the_store_is_told_which_run_asks_and_is_built_off_the_event_loop(tmp_path, monkeypatch):
    asked = []

    class _RecordingStore(LocalFilesystemObjectStore):
        def signed_fetch_url(self, url, *, task_instance_id=None):
            asked.append((url, task_instance_id, threading.current_thread() is threading.main_thread()))
            return None

    monkeypatch.chdir(tmp_path)
    configure(object_store=_RecordingStore(str(tmp_path / "objects")))
    built_on_main = []
    build = type(get_config()).get_object_store

    def _recording_build(self):
        built_on_main.append(threading.current_thread() is threading.main_thread())
        return build(self)

    monkeypatch.setattr(type(get_config()), "get_object_store", _recording_build)
    context = _context(_sandbox(), monkeypatch)
    context.instance_id = "run-7"
    step = LoadArtifactTaskStep(
        id="load", version=None, sandbox_name="bundler", urls=[PUBLIC], destination_path="/work/inputs",
    )

    try:
        await step.execute(context)
    finally:
        reset_config()

    assert asked == [(PUBLIC, "run-7", False)]
    assert built_on_main == [False]


_SIGNATURE_SHAPES = [
    "Max retries exceeded with url: /private/report.pdf?signature=abc",
    "failed curl 'https://files.example/private/report.pdf%3Fsignature=abc'",
    "failed params={'signature': 'abc'}",
    "https:\\/\\/files.example\\/private\\/report.pdf?signature=abc",
]


@pytest.mark.asyncio
@pytest.mark.parametrize("text", _SIGNATURE_SHAPES)
async def test_an_error_that_holds_the_signature_in_any_shape_is_not_logged(tmp_path, monkeypatch, caplog, text):
    class _LeakyStore(LocalFilesystemObjectStore):
        def signed_fetch_url(self, url, *, task_instance_id=None):
            if url == PUBLIC:
                raise OSError(text)
            return SIGNED

    monkeypatch.chdir(tmp_path)
    configure(object_store=_LeakyStore(str(tmp_path / "objects")))
    sandbox = _sandbox()

    async def _signed_fails(url, dest, **kwargs):
        if url == SIGNED:
            raise RuntimeError(text)

    sandbox.write_file_from_url.side_effect = _signed_fails
    step = LoadArtifactTaskStep(
        id="load", version=None, sandbox_name="bundler", urls=[PRIVATE, PUBLIC], destination_path="/work/inputs",
    )

    try:
        with caplog.at_level(logging.DEBUG):
            await step.execute(_context(sandbox, monkeypatch))
    finally:
        reset_config()

    assert "could not sign" in caplog.text and "through its signed URL (RuntimeError)" in caplog.text
    assert "abc" not in caplog.text


@pytest.mark.asyncio
async def test_when_the_signed_and_the_plain_download_both_fail_the_error_says_a_signed_url_was_tried(
    signing_store, monkeypatch
):
    sandbox = _sandbox()

    async def _fails(url, dest, **kwargs):
        if url == SIGNED:
            raise LookupError(f"no such container while fetching {url}")
        raise PermissionError("403 Forbidden")

    sandbox.write_file_from_url.side_effect = _fails
    step = LoadArtifactTaskStep(
        id="load", version=None, sandbox_name="bundler", urls=[PRIVATE], destination_path="/work/inputs",
    )

    with pytest.raises(PermissionError) as failure:
        await step.execute(_context(sandbox, monkeypatch))

    assert failure.value.__notes__ == ["A signed URL for it was tried first and failed with LookupError."]
    assert failure.value.__context__ is None
    stored = error_text(failure.value)
    assert stored == "403 Forbidden\nA signed URL for it was tried first and failed with LookupError."


@pytest.mark.asyncio
async def test_a_store_that_cannot_be_built_is_tried_once_for_the_step(monkeypatch, caplog):
    builds = []

    def _unreachable(self):
        builds.append(1)
        raise OSError("credentials endpoint unreachable")

    monkeypatch.setattr(type(get_config()), "get_object_store", _unreachable)
    sandbox = _sandbox()
    urls = [f"https://files.example/public/{n}.txt" for n in range(5)]
    step = LoadArtifactTaskStep(id="load", version=None, sandbox_name="bundler", urls=urls, destination_path="/in")

    with caplog.at_level(logging.WARNING):
        await step.execute(_context(sandbox, monkeypatch))

    assert sandbox.write_file_from_url.await_count == 5
    assert len(builds) == 1
    assert caplog.text.count("No object store to sign URLs (OSError)") == 1


@pytest.mark.asyncio
async def test_a_signed_load_says_so_in_the_log(signing_store, monkeypatch, caplog):
    step = LoadArtifactTaskStep(
        id="load", version=None, sandbox_name="bundler", urls=[PRIVATE, PUBLIC], destination_path="/work/inputs",
    )

    with caplog.at_level(logging.INFO):
        await step.execute(_context(_sandbox(), monkeypatch))

    assert f"through a signed URL: {PRIVATE} -> /work/inputs/report.pdf" in caplog.text
    assert f"through a signed URL: {PUBLIC}" not in caplog.text
    assert "signature=abc" not in caplog.text


@pytest.mark.asyncio
async def test_a_failed_signed_download_is_logged_with_its_status_and_no_error_text(signing_store, monkeypatch, caplog):
    step = LoadArtifactTaskStep(
        id="load", version=None, sandbox_name="bundler", urls=[PRIVATE], destination_path="/work/inputs",
    )

    with caplog.at_level(logging.WARNING), pytest.raises(httpx.HTTPStatusError) as failure:
        await step.execute(_context(_http_sandbox(403), monkeypatch))

    assert "through its signed URL (HTTPStatusError, HTTP 403)" in caplog.text
    assert failure.value.__notes__ == ["A signed URL for it was tried first and failed with HTTPStatusError, HTTP 403."]


@pytest.mark.asyncio
async def test_a_copy_that_fails_after_a_signed_download_is_raised_and_not_downloaded_again(signing_store, monkeypatch):
    class _NoContainer(_Vm):
        async def docker_cp(self, source, destination, *, remove_source=False):
            raise LookupError("No such container: db")

    vm = _NoContainer()
    step = LoadArtifactTaskStep(
        id="load", version=None, sandbox_name="bundler", container_name="db", urls=[PRIVATE],
        destination_path="/work/inputs",
    )

    ctx = _context(vm, monkeypatch, mode="vm")
    ctx.metadata["deployed_docker_containers"] = [{"container_name": "db", "sandbox_name": "bundler"}]

    with pytest.raises(LookupError, match="No such container"):
        await step.execute(ctx)

    assert len([script for script in vm.scripts if script.startswith("curl")]) == 1


def _cancelled_while_handling(url):
    try:
        raise RuntimeError(f"curl failed {url}")
    except RuntimeError:
        raise asyncio.CancelledError() from None


_CANCELLATIONS = {
    "flat group": lambda url: BaseExceptionGroup(f"fetch {url}", [asyncio.CancelledError(), RuntimeError(url)]),
    "nested group": lambda url: BaseExceptionGroup(
        "g", [ExceptionGroup("inner", [RuntimeError(url)]), asyncio.CancelledError()]
    ),
    "while handling the sandbox error": None,
}


@pytest.mark.asyncio
@pytest.mark.parametrize("shape", _CANCELLATIONS)
async def test_a_cancellation_during_a_signed_download_ends_the_load_without_the_signed_url(
    signing_store, monkeypatch, shape
):
    sandbox = _sandbox()

    async def _cancelled(url, dest, **kwargs):
        if _CANCELLATIONS[shape] is None:
            _cancelled_while_handling(url)
        raise _CANCELLATIONS[shape](url)

    sandbox.write_file_from_url.side_effect = _cancelled
    step = LoadArtifactTaskStep(
        id="load", version=None, sandbox_name="bundler", urls=[PRIVATE], destination_path="/work/inputs",
    )

    with pytest.raises(asyncio.CancelledError) as ended:
        await step.execute(_context(sandbox, monkeypatch))

    assert sandbox.write_file_from_url.await_count == 1
    assert "signature=abc" not in repr(ended.value)
    assert ended.value.__context__ is None and ended.value.__cause__ is None


@pytest.mark.asyncio
@pytest.mark.parametrize("signing", ["raises", "hangs", "no store"])
async def test_a_failed_plain_download_says_that_signing_failed_first(tmp_path, monkeypatch, signing):
    release = threading.Event()

    class _Store(LocalFilesystemObjectStore):
        def signed_fetch_url(self, url, *, task_instance_id=None):
            if signing == "hangs":
                release.wait(5)
            raise OSError(f"could not check {SIGNED}")

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(load_artifact, "_SIGNING_TIMEOUT_S", 0.1)
    configure(object_store=_Store(str(tmp_path / "objects")))
    if signing == "no store":

        def _unreachable(self):
            raise OSError("credentials endpoint unreachable")

        monkeypatch.setattr(type(get_config()), "get_object_store", _unreachable)
    sandbox = _sandbox()
    sandbox.write_file_from_url.side_effect = PermissionError("403 Forbidden")
    step = LoadArtifactTaskStep(
        id="load", version=None, sandbox_name="bundler", urls=[PRIVATE], destination_path="/work/inputs",
    )

    try:
        with pytest.raises(PermissionError) as failure:
            await step.execute(_context(sandbox, monkeypatch))
    finally:
        release.set()
        reset_config()

    kind = "TimeoutError" if signing == "hangs" else "OSError"
    recorded = FailedStep.from_exception(
        step, failure.value, started_at_utc="2026-01-01T00:00:00Z", duration_seconds=1.0, is_fatal=True
    )
    assert recorded.error == f"403 Forbidden\nThe object store could not sign it ({kind})."


@pytest.mark.asyncio
async def test_a_failed_vm_download_notes_the_curl_exit_code_of_the_signed_attempt(signing_store, monkeypatch):
    class _Refused(_Vm):
        async def exec_script(self, script, **kw):
            if script.startswith("curl"):
                raise RuntimeError(f"Script failed (exit 22): {script} curl: (22) The requested URL returned error: 403")
            return ""

    step = LoadArtifactTaskStep(
        id="load", version=None, sandbox_name="bundler", urls=[PRIVATE], destination_path="/work/inputs",
    )

    with pytest.raises(RuntimeError) as failure:
        await step.execute(_context(_Refused(), monkeypatch, mode="vm"))

    assert failure.value.__notes__ == [
        "A signed URL for it was tried first and failed with RuntimeError, curl exit 22."
    ]


@pytest.mark.asyncio
async def test_a_store_that_hangs_while_signing_is_given_up_on(tmp_path, monkeypatch, caplog):
    release = threading.Event()

    class _HungStore(LocalFilesystemObjectStore):
        def signed_fetch_url(self, url, *, task_instance_id=None):
            release.wait(5)
            return SIGNED

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(load_artifact, "_SIGNING_TIMEOUT_S", 0.1)
    configure(object_store=_HungStore(str(tmp_path / "objects")))
    sandbox = _sandbox()
    step = LoadArtifactTaskStep(
        id="load", version=None, sandbox_name="bundler", urls=[PRIVATE], destination_path="/work/inputs",
    )

    try:
        with caplog.at_level(logging.WARNING):
            await step.execute(_context(sandbox, monkeypatch))
    finally:
        release.set()
        reset_config()

    sandbox.write_file_from_url.assert_awaited_once_with(PRIVATE, "/work/inputs/report.pdf")
    assert "could not sign" in caplog.text and "TimeoutError" in caplog.text


def test_a_store_signs_nothing_by_default(tmp_path):
    assert LocalFilesystemObjectStore(str(tmp_path)).signed_fetch_url(PRIVATE) is None


def test_a_local_run_signs_through_the_configured_store(tmp_path):
    routed = LocalRunObjectStore(
        _SigningStore(str(tmp_path / "hosted")),
        LocalFilesystemObjectStore(str(tmp_path / "local")),
    )

    assert routed.signed_fetch_url(PRIVATE) == SIGNED
    assert routed.signed_fetch_url(PUBLIC) is None
