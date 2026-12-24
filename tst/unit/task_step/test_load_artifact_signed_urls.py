from __future__ import annotations

import logging
from unittest.mock import AsyncMock

import pytest

from agent_env.config import configure, reset_config
from agent_env.providers.sandbox_providers import sandbox_provider as sp_mod
from agent_env.store.object_store import LocalFilesystemObjectStore
from agent_env.store.routing import LocalRunObjectStore
from agent_env.task_step.context import DeployedSandbox, TaskStepContext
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


def _context(sandbox, monkeypatch):
    async def _get_sandbox(sandbox_id):
        return sandbox

    monkeypatch.setattr(
        sp_mod, "get_sandbox_provider",
        lambda: type("P", (), {"get_sandbox": staticmethod(_get_sandbox)})(),
    )
    ctx = TaskStepContext()
    ctx.deployed_sandboxes = [DeployedSandbox(sandbox_name="bundler", sandbox_id="sb-1", sandbox_mode="container")]
    return ctx


def _sandbox():
    sandbox = AsyncMock()
    sandbox.mode = "container"
    sandbox.container_name = "agent-local-1"
    return sandbox


@pytest.mark.asyncio
async def test_a_url_the_store_signs_is_fetched_signed_and_the_rest_as_written(signing_store, monkeypatch):
    sandbox = _sandbox()
    step = LoadArtifactTaskStep(
        id="load", version=None, sandbox_name="bundler", urls=[PRIVATE, PUBLIC], destination_path="/work/inputs",
    )

    await step.execute(_context(sandbox, monkeypatch))

    assert sorted(c.args for c in sandbox.write_file_from_url.await_args_list) == [
        (SIGNED, "/work/inputs/report.pdf"),
        (PUBLIC, "/work/inputs/notes.txt"),
    ]


@pytest.mark.asyncio
async def test_the_signed_url_is_kept_out_of_the_log_and_the_run_record(signing_store, monkeypatch, caplog):
    sandbox = _sandbox()
    step = LoadArtifactTaskStep(
        id="load", version=None, sandbox_name="bundler", urls=[PRIVATE], destination_path="/work/inputs",
    )

    with caplog.at_level(logging.INFO):
        ctx = await step.execute(_context(sandbox, monkeypatch))

    assert PRIVATE in caplog.text
    assert "signature=abc" not in caplog.text
    assert "signature=abc" not in repr(ctx.metadata)
    assert step.to_dict()["urls"] == [PRIVATE]


def test_a_store_signs_nothing_by_default(tmp_path):
    assert LocalFilesystemObjectStore(str(tmp_path)).signed_fetch_url(PRIVATE) is None


def test_a_local_run_signs_through_the_configured_store(tmp_path):
    routed = LocalRunObjectStore(_SigningStore(str(tmp_path / "hosted")), LocalFilesystemObjectStore(str(tmp_path / "local")))

    assert routed.signed_fetch_url(PRIVATE) == SIGNED
    assert routed.signed_fetch_url(PUBLIC) is None
