"""The explorer's views route: a view reference resolved to the document the host draws."""

import json
from urllib.parse import quote

import pytest

pytest.importorskip("fastapi")

from fastapi.testclient import TestClient

from agent_env.artifact import FileArtifact, ViewArtifact

SCRIPT = "function view(state, ctx) { return h('text', { value: 'hi' }); }\n"


@pytest.fixture
def client(local_stores, tmp_path):
    static = tmp_path / "static"
    static.mkdir()
    (static / "index.html").write_text("<!doctype html><title>explorer</title>")
    from agent_env.explorer.app import create_app

    with TestClient(create_app(static_dir=str(static)), base_url="http://localhost") as c:
        yield c


def _put_view(tmp_path, id, title, name):
    folder = tmp_path / name
    folder.mkdir()
    (folder / "view.json").write_text(json.dumps({"format": "agentenv-view/v1", "title": title, "script": "view.js"}))
    (folder / "view.js").write_text(SCRIPT)
    return ViewArtifact.put(id, view_dir=folder)


def test_a_bare_id_resolves_to_the_latest_version_and_an_id_with_a_version_to_that_one(client, tmp_path):
    _put_view(tmp_path, "report-review", "First", "a")
    _put_view(tmp_path, "report-review", "Second", "b")

    latest = client.get("/api/v1/views/report-review").json()
    pinned = client.get("/api/v1/views/report-review:1").json()

    assert (latest["id"], latest["version"], latest["document"]["title"]) == ("report-review", 2, "Second")
    assert (pinned["version"], pinned["document"]["title"]) == (1, "First")
    assert latest["document"]["script"] == SCRIPT
    assert latest["entry"] == "view.json"


def test_a_namespaced_id_travels_as_one_encoded_segment(client, tmp_path):
    _put_view(tmp_path, "pkg/views/accounts", "Accounts", "a")

    body = client.get(f"/api/v1/views/{quote('pkg/views/accounts', safe='')}:1").json()

    assert (body["id"], body["version"]) == ("pkg/views/accounts", 1)


def test_an_unknown_view_or_an_artifact_of_another_type_is_not_found(client, tmp_path):
    data = tmp_path / "notes.txt"
    data.write_text("x")
    FileArtifact.put("notes", description="notes", file_path=str(data))

    assert client.get("/api/v1/views/nothing-here").status_code == 404
    refused = client.get("/api/v1/views/notes")
    assert refused.status_code == 404
    assert "not a view" in refused.json()["detail"]
