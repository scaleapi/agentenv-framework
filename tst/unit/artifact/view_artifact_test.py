"""Writing a view: its document is checked before anything is stored, each put is a new version, and a Universe names
its view as written."""

import json

import pytest

from agent_env.artifact import FileArtifactUniverse, ViewArtifact
from agent_env.artifact.artifacts.file import FileArtifact
from agent_env.store import NotFoundError
from agent_env.view.schema import VIEW_FORMAT, ViewDocumentError

SCRIPT = "function init(ctx) { return {}; }\nfunction view(state, ctx) { return h('text', { value: 'hi' }); }\n"


def _folder(tmp_path, doc, *, script=SCRIPT, name="v"):
    folder = tmp_path / name
    folder.mkdir()
    (folder / "view.json").write_text(json.dumps(doc))
    if script is not None:
        (folder / "view.js").write_text(script)
    return folder


def test_a_scripted_view_is_stored_with_its_script_and_read_back_inlined(local_stores, tmp_path):
    folder = _folder(tmp_path, {"format": VIEW_FORMAT, "title": "Greeting", "script": "view.js"})

    view = ViewArtifact.put("greeting", view_dir=folder)
    document = ViewArtifact.get("greeting").document()

    assert (view.version, view.title, view.entry) == (1, "Greeting", "view.json")
    assert sorted(view.get_view_files().get_file_artifacts()) == ["view.js", "view.json"]
    assert document["format"] == VIEW_FORMAT
    assert document["script"] == SCRIPT


def test_a_static_view_needs_no_script(local_stores, tmp_path):
    folder = _folder(tmp_path, {"format": VIEW_FORMAT, "title": "Static",
                                "ui": {"type": "text", "value": "hello"}}, script=None)

    document = ViewArtifact.put("static", view_dir=folder).document()

    assert document["ui"] == {"type": "text", "value": "hello"}
    assert "script" not in document


def test_every_put_is_a_new_version_and_old_versions_stay(local_stores, tmp_path):
    first = ViewArtifact.put("v", view_dir=_folder(tmp_path, {"format": VIEW_FORMAT, "title": "One",
                                                              "ui": {"type": "text"}}, script=None, name="one"))
    second = ViewArtifact.put("v", view_dir=_folder(tmp_path, {"format": VIEW_FORMAT, "title": "Two",
                                                               "ui": {"type": "text"}}, script=None, name="two"))

    assert (first.version, second.version) == (1, 2)
    assert ViewArtifact.get("v").title == "Two"
    assert ViewArtifact.get("v", version=1).document()["title"] == "One"


@pytest.mark.parametrize("doc, script, expected", [
    ({"format": VIEW_FORMAT, "title": "x", "script": "view.js"}, None, "view.js isn't among the view's files"),
    ({"format": "agentenv-view/v9", "title": "x", "ui": {"type": "text"}}, None, "format"),
    ({"format": VIEW_FORMAT, "title": "x", "ui": {"type": "iframe", "src": "http://x"}}, None, "unknown primitive"),
], ids=["missing-script", "unknown-format", "unknown-primitive"])
def test_a_bad_document_is_refused_before_anything_is_stored(local_stores, tmp_path, doc, script, expected):
    with pytest.raises(ViewDocumentError, match=expected):
        ViewArtifact.put("bad", view_dir=_folder(tmp_path, doc, script=script))

    with pytest.raises(NotFoundError):
        ViewArtifact.get("bad")


def test_a_listing_without_its_entry_is_refused(local_stores, tmp_path):
    folder = _folder(tmp_path, {"format": VIEW_FORMAT, "title": "x", "script": "view.js"})

    with pytest.raises(ValueError, match="entry 'main.json' isn't among the view's files"):
        ViewArtifact.put("v", files={"view.js": folder / "view.js"}, entry="main.json")


def test_a_document_that_is_not_json_is_refused(local_stores, tmp_path):
    folder = tmp_path / "v"
    folder.mkdir()
    (folder / "view.json").write_text("{not json")

    with pytest.raises(ViewDocumentError, match="view.json: not JSON"):
        ViewArtifact.put("v", view_dir=folder)


def test_a_universe_names_its_view_as_written_and_only_when_it_has_one(local_stores, tmp_path):
    data = tmp_path / "accounts.jsonl"
    data.write_text('{"id": 1}\n')
    file = FileArtifact.put("accounts-file", description="accounts", file_path=str(data))

    named = FileArtifactUniverse.put("crm", file_artifacts={"crm/accounts.jsonl": file}, view="accounts-view")
    plain = FileArtifactUniverse.put("plain", file_artifacts={"a.jsonl": file})

    assert FileArtifactUniverse.get("crm").view == "accounts-view"
    assert named.model_dump(by_alias=True)["view"] == "accounts-view"
    assert FileArtifactUniverse.get("plain").view is None
    assert "view" not in plain.model_dump(by_alias=True)
