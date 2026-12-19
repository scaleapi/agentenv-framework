"""View folders: an ``artifacts/<name>/`` folder whose artifact.toml says ``type = "view"`` is written as a view over its
files, and a document that breaks the view format is refused when the bundle is planned, before anything is written."""

import json

import pytest

from agent_env.artifact import ViewArtifact
from agent_env.bundle import BundleError
from agent_env.bundle.materialize import materialize
from agent_env.bundle.parse import parse_bundle
from agent_env.bundle.plan import plan_entities
from agent_env.bundle.resolve import resolve_bundle
from agent_env.store.routing import namespace_routing
from tst.unit.bundle._support import layout

ROOT = "@local/~/views"
VIEW = f"{ROOT}/greeting"
DOC = {"format": "agentenv-view/v1", "title": "Greeting", "script": "view.js"}
FILES = {
    "artifacts/greeting/artifact.toml": 'type = "view"\n',
    "artifacts/greeting/view.json": json.dumps(DOC),
    "artifacts/greeting/view.js": "function view() { return h('text', { value: 'hi' }); }\n",
}


@pytest.fixture
def bundle_dir(tmp_path, monkeypatch, local_stores, cli_routing):
    monkeypatch.setenv("HOME", str(tmp_path))
    return tmp_path / "views"


def _plan(root):
    """What registering a bundle of views alone plans: every entity in it, as with no tasks."""
    bundle = parse_bundle(root)
    return plan_entities(resolve_bundle(bundle), [entry.id for entry in bundle.entries])


def _problems(root):
    with pytest.raises(BundleError) as caught:
        _plan(root)
    return caught.value.problems


def test_a_view_folder_is_written_as_a_view_over_its_files(bundle_dir):
    layout(bundle_dir, FILES)

    materialize(_plan(bundle_dir))

    with namespace_routing():
        view = ViewArtifact.get(VIEW)
        document = view.document()
    assert (view.title, view.entry) == ("Greeting", "view.json")
    assert document["script"].startswith("function view()")


def test_a_view_folder_names_another_entry(bundle_dir):
    layout(bundle_dir, {**FILES, "artifacts/greeting/artifact.toml": 'type = "view"\nentry = "main.json"\n',
                        "artifacts/greeting/main.json": json.dumps({**DOC, "title": "Main"})})

    materialize(_plan(bundle_dir))

    with namespace_routing():
        assert ViewArtifact.get(VIEW).title == "Main"


@pytest.mark.parametrize("files, problem", [
    ({"artifacts/greeting/view.json": json.dumps({**DOC, "script": "missing.js"})},
     "artifacts/greeting: view.json: script: missing.js isn't among the view's files"),
    ({"artifacts/greeting/view.json": json.dumps({"format": "agentenv-view/v1", "title": "x",
                                                  "ui": {"type": "iframe"}})},
     'artifacts/greeting: view.json: ui: unknown primitive "iframe"'),
    ({"artifacts/greeting/artifact.toml": 'type = "view"\nentry = "nope.json"\n'},
     "artifacts/greeting: artifact.toml: entry 'nope.json' isn't one of this folder's files"),
    ({"artifacts/greeting/artifact.toml": 'type = "view"\nscript = "view.js"\n'},
     "artifacts/greeting: artifact.toml: unknown key 'script'"),
], ids=["missing-script", "unknown-primitive", "missing-entry", "unknown-key"])
def test_a_broken_view_folder_is_refused_when_planned(bundle_dir, files, problem):
    layout(bundle_dir, {**FILES, **files})

    assert any(p.startswith(problem) for p in _problems(bundle_dir)), _problems(bundle_dir)
