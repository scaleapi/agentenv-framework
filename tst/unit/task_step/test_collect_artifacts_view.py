"""`view` on a collect step names the view that draws the FileArtifactUniverse it writes.

The step stores it on that Universe (``Universe.view``), so the data names its view and whatever shows the Universe,
the explorer's View tab or a review's object view, draws it with that view. A step without one, and every step stored
before the field existed, writes and serialises exactly as before.
"""

from __future__ import annotations

import base64

import pytest

from agent_env.artifact import FileArtifactUniverse
from agent_env.task_step.context import DeployedSandbox, TaskStepContext
from agent_env.task_step.task_steps.collect_artifacts import CollectArtifactsTaskStep

CONTENT = b"name,owner\nAlder Freight,ops\n"


class _Stdout:
    def __init__(self, data: bytes):
        self._data = data

    async def read(self):
        return self._data


class _Proc:
    def __init__(self, data: bytes):
        self.stdout = _Stdout(data)
        self.stderr = _Stdout(b"")

    async def wait(self):
        return 0


class _VmSandbox:
    """A VM whose ``/app/artifact`` holds one file, ``crm/accounts.csv``."""

    mode = "vm"

    async def exec_with_output(self, *args):
        if "find" in args:
            return (0, "crm\n", "") if "-maxdepth" in args else (0, "crm/accounts.csv\n", "")
        if "stat" in args:
            return 0, f"81a4:{len(CONTENT)}", ""
        return 0, "", ""

    async def exec(self, *args):
        return _Proc(base64.b64encode(CONTENT))


@pytest.fixture
def sandbox(local_stores, monkeypatch):
    """The local stores, and a sandbox provider whose every sandbox is ``_VmSandbox``."""
    from agent_env.providers.sandbox_providers import sandbox_provider as sp_mod

    class _Provider:
        @staticmethod
        async def get_sandbox(sandbox_id):
            return _VmSandbox()

        async def close(self):
            return None

    monkeypatch.setattr(sp_mod, "get_sandbox_provider", lambda: _Provider())


def _ctx(instance_id: str) -> TaskStepContext:
    ctx = TaskStepContext()
    ctx.instance_id = instance_id
    ctx.deployed_sandboxes = [DeployedSandbox(sandbox_name="vm", sandbox_id="sb-1", sandbox_mode="vm")]
    return ctx


def _step(view=None) -> CollectArtifactsTaskStep:
    return CollectArtifactsTaskStep(id="collect-crm", version=None, sandbox_name="vm", view=view)


@pytest.mark.asyncio
async def test_the_universe_a_collect_step_writes_names_the_steps_view(sandbox):
    ctx = await _step(view="accounts:2").execute(_ctx("view-run-1"))

    ref = ctx.metadata["collected_artifacts"]["collect-crm"]["file_artifact_universe"]
    universe = FileArtifactUniverse.get(ref["id"], ref["version"])
    assert universe.view == "accounts:2"
    assert {path: fa.load() for path, fa in universe.get_file_artifacts().items()} == {"crm/accounts.csv": CONTENT}


@pytest.mark.asyncio
async def test_a_collect_step_without_a_view_writes_a_universe_that_names_none(sandbox):
    ctx = await _step().execute(_ctx("view-run-2"))

    ref = ctx.metadata["collected_artifacts"]["collect-crm"]["file_artifact_universe"]
    universe = FileArtifactUniverse.get(ref["id"], ref["version"])
    assert universe.view is None
    assert "view" not in universe.model_dump()


def test_a_view_round_trips_and_a_step_without_one_serialises_as_before():
    named = _step(view="accounts")
    assert named.to_dict()["view"] == "accounts"
    assert CollectArtifactsTaskStep.from_dict(named.to_dict()).view == "accounts"

    plain = _step()
    assert "view" not in plain.to_dict()
    assert CollectArtifactsTaskStep.from_dict(plain.to_dict()).view is None


def test_a_step_stored_before_the_field_existed_reads_with_no_view():
    stored = {"type": "collect_artifacts", "id": "collect", "version": None, "agent_name": "solver",
              "base_path": "/app/artifact", "artifacts_key": "expected_artifacts", "artifact_paths": ["report.md"],
              "env_id": None, "manifest_step_id": None, "exclude_basenames": [], "sandbox_name": None,
              "container_name": None, "universe_id_suffix": None}

    step = CollectArtifactsTaskStep.from_dict(stored)

    assert step.view is None
    assert {k: v for k, v in step.to_dict().items() if k in stored} == stored and "view" not in step.to_dict()


@pytest.mark.parametrize("view", ["", "   ", 3])
def test_a_view_that_names_nothing_is_refused(view):
    with pytest.raises(ValueError, match="view"):
        _step(view=view)


def test_the_universe_put_keeps_its_signature_for_a_step_without_a_view(sandbox, monkeypatch):
    """A step with no view calls ``FileArtifactUniverse.put`` as it did before the field, with no ``view`` keyword."""
    import asyncio

    seen: list[dict] = []
    real = FileArtifactUniverse.put.__func__

    def put(cls, id, file_artifacts, **kw):
        seen.append(kw)
        return real(cls, id, file_artifacts=file_artifacts, **kw)

    monkeypatch.setattr(FileArtifactUniverse, "put", classmethod(put))
    asyncio.run(_step().execute(_ctx("view-run-3")))
    asyncio.run(_step(view="accounts").execute(_ctx("view-run-4")))

    assert seen == [{}, {"view": "accounts"}]
