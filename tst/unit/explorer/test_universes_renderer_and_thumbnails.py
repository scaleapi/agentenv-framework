"""Universe detail and thumbnails over stored, versioned documents."""

import re
import subprocess
from pathlib import Path
from urllib.error import HTTPError
from urllib.request import urlopen
from xml.etree import ElementTree

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from agent_env.config import set_object_store
from agent_env.explorer.entity_ids import EncodedIdRouting
from agent_env.explorer.routers.thumbnails import router
from agent_env.explorer.routers.universes import enrich_universe
from tst.unit.store.fakes import FakeObjectStore


@pytest.fixture
def store(local_stores):
    return local_stores.get_document_store()


def _insert(store, id, type, version=1, **fields):
    doc = {"id": id, "type": type, "version": version, **fields}
    store.insert("envs" if type == "mcp_server" else "artifacts", doc)
    return doc


def _file(store, name, url, *, version=1, filename="index.html", content_type="text/html"):
    _insert(store, name, "file", version, filename=filename, content_type=content_type, object_url=url)
    return {"id": name, "version": version}


def test_environment_ref_pins_renderer_and_preserves_child_files(store):
    inbox = _file(store, "data", "fake://home/inbox", filename="inbox.json", content_type="application/json")
    _insert(store, "page", "file", s3_url="fake://home/page", filename="viewer.html")
    _file(store, "page", "fake://home/new", version=2)
    _insert(store, "mail", "mcp_server", renderer="page:1")
    _insert(store, "mail", "mcp_server", version=2, renderer="page")
    pin = {"id": "mail", "version": 1}
    _insert(store, "state", "environment", service_name="mailbox", environment_ref=pin, file_artifact_ref=inbox)
    world = _insert(store, "world", "environment_universe", service_artifact_refs=[{"id": "state", "version": 1}])

    assert enrich_universe(world, store, "artifacts")["services"] == [{
        "service_name": "mailbox", "environment_name": "mailbox", "artifact_id": "state", "version": 1,
        "environment_ref": pin,
        "renderer": {"ref": "page:1", "kind": "html", "object_url": "fake://home/page",
                     "filename": "viewer.html", "env_id": "mail", "env_version": 1},
        "files": [{"artifact_id": "data", "version": 1, "filename": "inbox.json",
                   "content_type": "application/json", "object_url": "fake://home/inbox"}],
    }]


@pytest.mark.parametrize(("name", "ref", "kind", "filename", "url"), [
    ("environment_name", "pages/home.html", "html", "pages/home.html", "fake://home/local"),
    ("service_name", "report", "view", None, None),
    ("id", "pages@1", "html", "index.html", "fake://home/index"),
])
def test_legacy_services_find_the_latest_environment(store, name, ref, kind, filename, url):
    local = _file(store, "local", "fake://home/local")
    index = _file(store, "index", "fake://home/index")
    _insert(store, "report", "view")
    _insert(store, "pages", "file_artifact_universe", file_artifact_refs={"other.htm": local, "index.html": index})
    _insert(store, "pages", "file_artifact_universe", version=2, file_artifact_refs={"alternate.htm": local})
    _insert(store, "mail", "mcp_server", renderer="missing")
    _insert(store, "mail", "mcp_server", version=2, environment_name="mailbox", service_name="inbox", renderer=ref)
    service = {"environment_name": "mailbox", "service_name": "inbox", "id": "mail"}[name]
    _insert(store, "state", "environment", service_name=service, file_artifact_refs={"pages/home.html": local})
    world = _insert(store, "world", "environment_universe", service_artifact_ids=["state"])
    child, = enrich_universe(world, store, "artifacts")["services"]
    assert child["environment_ref"] is None
    assert child["renderer"] == {"ref": ref, "kind": kind, "filename": filename, "object_url": url,
                                 "env_id": "mail", "env_version": 2}


@pytest.fixture
def objects(store):
    backend = FakeObjectStore()
    set_object_store(backend)
    return backend


@pytest.fixture
def client(objects, monkeypatch):
    monkeypatch.setenv("AGENT_ENV_THUMBNAIL_CHROME", "none")
    app = FastAPI()
    app.add_middleware(EncodedIdRouting, prefixes=("/api/v1/artifacts",))
    app.include_router(router)
    with TestClient(app) as client:
        yield client


def _check_image(response, media_type):
    assert response.status_code == 200
    assert response.headers["content-type"] == media_type
    assert response.headers["cache-control"] == "private, max-age=86400, immutable"
    assert response.headers["x-content-type-options"] == "nosniff"
    assert re.fullmatch(r'"[a-f0-9]{16}"', response.headers["etag"])
    if media_type == "image/svg+xml":
        assert response.headers["content-security-policy"] == "default-src 'none'; style-src 'unsafe-inline'; sandbox"


def test_explicit_thumbnails_and_missing_versions(client, store, objects):
    png = _file(store, "cover", objects.put("cover", b"original"), filename="cover.png", content_type="image/png")
    webp = _file(store, "poster", objects.put("poster", b"poster"), filename="image.webp", content_type="image/webp")
    _insert(store, "kit/world", "file_artifact_universe", file_artifact_refs={"THUMBNAIL.PNG": png})
    _insert(store, "kit/world", "environment_universe", version=2, metadata_refs={"thumbnail": webp})
    root = "/api/v1/artifacts/kit%2Fworld"
    first = client.get(f"{root}/versions/1/thumbnail")
    _check_image(first, "image/png")
    assert first.content == b"original"
    latest = client.get(f"{root}/thumbnail")
    _check_image(latest, "image/webp")
    assert latest.content == b"poster"
    assert latest.headers["etag"] != first.headers["etag"]
    assert not objects.list("thumbnails/")
    assert client.get(f"{root}/versions/3/thumbnail").status_code == 404
    assert client.get("/api/v1/artifacts/absent/thumbnail").status_code == 404


def test_svg_fallback_is_escaped_and_cached_by_resolved_content(client, store, objects):
    _file(store, "page", objects.put("index", b"<p>Hi</p>"))
    _insert(store, "world", "file_artifact_universe", title="Mail & <tasks>", metadata={"description": "Test <text>"},
            file_artifact_ids={"index.html": "page", "notes&more.txt": "missing", "thumbnail.svg": "absent"})
    first = client.get("/api/v1/artifacts/world/thumbnail")
    _check_image(first, "image/svg+xml")
    svg = ElementTree.fromstring(first.content)
    assert svg.get("viewBox") == "0 0 640 360"
    text = "".join(svg.itertext())
    assert "Mail & <tasks>" in text and "Test <text>" in text and "notes&more.txt" in text
    key, = objects.list("thumbnails/world/v1/")
    assert key.endswith(first.headers["etag"].strip('"') + ".svg")
    assert objects.read(key) == first.content
    cached = b'<svg viewBox="0 0 640 360"/>'
    objects.put(key, cached, allow_overwrite=True)
    second = client.get("/api/v1/artifacts/world/versions/1/thumbnail")
    assert second.content == cached
    assert second.headers["etag"] == first.headers["etag"]
    _file(store, "page", objects.put("updated", b"<p>New</p>"), version=2)
    assert client.get("/api/v1/artifacts/world/thumbnail").headers["etag"] != first.headers["etag"]


def test_unreadable_thumbnail_and_read_only_cache_still_give_a_card(client, store, objects, monkeypatch):
    ref = _file(store, "cover", "fake://home/missing", filename="thumbnail.svg", content_type="image/svg+xml")
    _insert(store, "world", "environment_universe", metadata_refs={"thumbnail": ref}, service_artifact_ids=["mail"])

    def read_only(*args, **kwargs):
        raise PermissionError()

    monkeypatch.setattr(objects, "put", read_only)
    response = client.get("/api/v1/artifacts/world/thumbnail")
    _check_image(response, "image/svg+xml")
    assert "mail" in "".join(ElementTree.fromstring(response.content).itertext())


@pytest.mark.usefixtures("socket_enabled")
def test_chromium_sees_only_the_rendered_service_and_png_is_cached(client, store, objects, monkeypatch):
    monkeypatch.setenv("AGENT_ENV_THUMBNAIL_CHROME", "test-chrome")
    _file(store, "viewer", objects.put("viewer", b"<p>Viewer</p>"))
    data = _file(store, "data", objects.put("data", b"[]"), filename="list.json", content_type="application/json")
    _insert(store, "first", "environment", service_name="other", file_artifact_refs={"other.html": data})
    _insert(store, "second", "environment", service_name="mail", environment_ref={"id": "server"},
            file_artifact_refs={"inbox/list.json": data})
    _insert(store, "server", "mcp_server", renderer="viewer")
    _insert(store, "world", "environment_universe", service_artifact_ids=["first", "second"])
    captures = []

    def chrome(args, **options):
        captures.append(args)
        assert args[0] == "test-chrome" and "--window-size=1280,720" in args
        assert "--virtual-time-budget=3000" in args and options["timeout"] == 10
        url = args[-1]
        assert url.startswith("http://127.0.0.1:") and url.endswith("/harness.html")
        root = url.removesuffix("/harness.html")
        with urlopen(url) as response:
            harness = response.read()
        assert b'sandbox="allow-scripts"' in harness and b"inbox/list.json" in harness
        assert b"other.html" not in harness and b"fake://" not in harness
        with urlopen(root + "/page.html") as response:
            assert response.read() == b"<p>Viewer</p>"
            assert "default-src 'none'" in response.headers["Content-Security-Policy"]
        with urlopen(root + "/file/inbox%2Flist.json") as response:
            assert response.read() == b"[]"
        for path in ("other.html", "mail%2Finbox%2Flist.json", "..%2Fviewer"):
            with pytest.raises(HTTPError) as caught:
                urlopen(root + "/file/" + path)
            assert caught.value.code == 404
        output = next(arg.removeprefix("--screenshot=") for arg in args if arg.startswith("--screenshot="))
        Path(output).write_bytes(b"\x89PNG\r\n\x1a\n")
        return subprocess.CompletedProcess(args, 0)

    monkeypatch.setattr(subprocess, "run", chrome)
    response = client.get("/api/v1/artifacts/world/thumbnail")
    _check_image(response, "image/png")
    assert response.content.startswith(b"\x89PNG")
    assert client.get("/api/v1/artifacts/world/versions/1/thumbnail").content == response.content
    assert len(captures) == 1
    _file(store, "viewer", objects.put("updated", b"<p>Updated</p>"), version=2)
    monkeypatch.setenv("AGENT_ENV_THUMBNAIL_CHROME", "0")
    updated = client.get("/api/v1/artifacts/world/thumbnail")
    _check_image(updated, "image/svg+xml")
    assert updated.headers["etag"] != response.headers["etag"]


@pytest.mark.usefixtures("socket_enabled")
@pytest.mark.parametrize(("pages", "expected"), [
    (["other.htm", "index.html"], b"index.html"),
    (["view/index.html", "report.htm"], b"report.htm"),
])
def test_html_selection_and_failed_capture_fall_back_once(client, store, objects, monkeypatch, pages, expected):
    refs = {path: _file(store, f"page{i}", objects.put(path, path.encode())) for i, path in enumerate(pages)}
    _insert(store, "world", "file_artifact_universe", file_artifact_refs=refs)
    url = "/api/v1/artifacts/world/thumbnail"
    _check_image(client.get(url), "image/svg+xml")
    captures = []

    def timeout(args, **options):
        with urlopen(args[-1].replace("harness.html", "page.html")) as response:
            captures.append(response.read())
        raise subprocess.TimeoutExpired(args, options["timeout"])

    monkeypatch.setattr(subprocess, "run", timeout)
    monkeypatch.setenv("AGENT_ENV_THUMBNAIL_CHROME", "test-chrome")
    _check_image(client.get(url), "image/svg+xml")
    _check_image(client.get(url), "image/svg+xml")
    assert captures == [expected]


def test_a_missing_pin_never_substitutes_an_unrelated_environment(store):
    _insert(store, "same-name", "mcp_server", environment_name="mail", renderer="report")
    _insert(store, "report", "view")
    pin = {"id": "missing", "version": 2}
    _insert(store, "state", "environment", service_name="mail", environment_ref=pin)
    world = _insert(store, "world", "environment_universe", service_artifact_ids=["state", "missing"])
    first, second = enrich_universe(world, store, "artifacts")["services"]
    assert first["environment_ref"] == pin and first["renderer"] is None
    assert second["environment_name"] == "missing" and second["environment_ref"] is None and second["renderer"] is None
