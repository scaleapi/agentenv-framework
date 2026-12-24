from __future__ import annotations

import logging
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
from agent_env.task_step.context import DeployedSandbox, TaskStepContext
from agent_env.providers.sandbox_providers.local_docker.provider import LocalSandbox
from agent_env.task_step.task_steps.load_artifact import LoadArtifactTaskStep

PRIVATE = "https://files.example/private/report.pdf"
PUBLIC = "https://files.example/public/notes.txt"
SIGNED = "https://files.example/private/report.pdf?signature=abc"


class _SigningStore(LocalFilesystemObjectStore):
    def signed_fetch_url(self, url: str) -> str | None:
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
        if redirect_to and request.url.host == "files.example":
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
        except RuntimeError as error:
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
        def signed_fetch_url(self, url):
            return "https://FILES.example:443/private/report.pdf?signature=abc"

    monkeypatch.chdir(tmp_path)
    configure(object_store=_PortStore(str(tmp_path / "objects")))
    step = LoadArtifactTaskStep(
        id="load", version=None, sandbox_name="bundler", urls=[PRIVATE], destination_path="/work/inputs",
    )

    try:
        with caplog.at_level(logging.INFO, logger="httpx"), pytest.raises(RuntimeError) as failure:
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
        pytest.raises(RuntimeError) as failure,
    ):
        await step.execute(_context(_http_sandbox(403), monkeypatch))

    assert "HTTPStatusError" in str(failure.value) and "403" in str(failure.value) and PRIVATE in str(failure.value)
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
        def signed_fetch_url(self, url):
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
        def signed_fetch_url(self, url):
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


def test_a_store_signs_nothing_by_default(tmp_path):
    assert LocalFilesystemObjectStore(str(tmp_path)).signed_fetch_url(PRIVATE) is None


def test_a_local_run_signs_through_the_configured_store(tmp_path):
    routed = LocalRunObjectStore(
        _SigningStore(str(tmp_path / "hosted")),
        LocalFilesystemObjectStore(str(tmp_path / "local")),
    )

    assert routed.signed_fetch_url(PRIVATE) == SIGNED
    assert routed.signed_fetch_url(PUBLIC) is None
