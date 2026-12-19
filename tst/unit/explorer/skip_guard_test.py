"""The run routes refuse a run that would start past a review no decision lets it past, before any run is created."""

import uuid

import pytest

pytest.importorskip("fastapi")

from fastapi.testclient import TestClient

from agent_env.artifact.store import reset_artifact_store
from agent_env.config import configure, reset_config, set_runner
from agent_env.runner import store as run_store
from agent_env.runner.runner import RunHandle, Runner
from agent_env.task import Task
from agent_env.task_step.task_steps.collect_artifacts import CollectArtifactsTaskStep
from agent_env.task_step.task_steps.review import ReviewTaskStep


class SubmitsNothing(Runner):
    """Records each submit and runs nothing."""

    type = "records"

    def __init__(self) -> None:
        self.submitted: list[dict] = []

    async def submit(self, task_id, task_version=None, **kwargs) -> RunHandle:
        self.submitted.append({"task_id": task_id, **kwargs})
        return RunHandle(run_id=f"run-{uuid.uuid4().hex}", instance_id=f"{task_id}-{uuid.uuid4().hex[:8]}")

    async def status(self, run_id):
        return None

    async def cancel(self, run_id):
        return False


@pytest.fixture
def client(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("AGENT_ENV_OBJECT_STORE", "local")
    monkeypatch.setenv("AGENT_ENV_DOCUMENT_STORE", "local")
    (tmp_path / "config.toml").write_text("")
    monkeypatch.setenv("AGENT_ENV_CONFIG", str(tmp_path / "config.toml"))
    reset_config()
    configure()
    reset_artifact_store()
    run_store.ensure_indexes()
    runner = SubmitsNothing()
    set_runner(runner)

    from agent_env.explorer.app import create_app

    with TestClient(create_app(), base_url="http://localhost") as c:
        c.runner = runner
        yield c
    reset_config()
    reset_artifact_store()


@pytest.fixture
def reviewed():
    """A task whose second step is a review."""
    return Task.put(id=f"reviewed-{uuid.uuid4().hex[:8]}", steps=[
        CollectArtifactsTaskStep(id="collect", version=None, agent_name="solver", artifact_paths=["report.md"]),
        ReviewTaskStep(id="r", version=None),
        CollectArtifactsTaskStep(id="after", version=None, agent_name="solver", artifact_paths=["final.md"])])


@pytest.mark.parametrize("route, extra", [("run", {}), ("runs", {"count": 2})])
@pytest.mark.parametrize("body", [{"start_step": 2}, {"metadata": {"start_step": 2}}], ids=["field", "metadata"])
def test_a_run_that_would_start_past_an_undecided_review_is_refused_before_any_run_is_created(
        client, reviewed, route, extra, body):
    response = client.post(f"/api/v1/tasks/{reviewed.id}/{route}", json={**body, **extra})

    assert response.status_code == 409
    assert "'r'" in response.json()["detail"]
    assert client.runner.submitted == []


@pytest.mark.parametrize("start_step", [0, 1])
def test_a_run_that_starts_at_or_before_the_review_is_submitted(client, reviewed, start_step):
    response = client.post(f"/api/v1/tasks/{reviewed.id}/run", json={"start_step": start_step})

    assert response.status_code == 200
    assert len(client.runner.submitted) == 1
