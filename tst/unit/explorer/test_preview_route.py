"""Browser requests for files the Explorer can run in a frame or save to disk."""

import pytest
from fastapi.testclient import TestClient

from agent_env.config import configure, set_object_store
from agent_env.explorer.app import create_app
from tst.unit.store.fakes import FakeObjectStore

PREVIEW = "/api/v1/objects/preview"
FRAME = {"Sec-Fetch-Dest": "iframe", "Sec-Fetch-Site": "same-origin"}
PAGE = b"<script>document.title = 'report'</script>"


@pytest.fixture
def client(local_stores):
    with TestClient(create_app(), base_url="http://localhost") as client:
        yield client


@pytest.mark.parametrize("headers", [
    {"Sec-Fetch-Dest": "document", "Sec-Fetch-Site": "none"},
    {},
    {"Sec-Fetch-Dest": "empty", "Sec-Fetch-Site": "same-origin"},
    {"Sec-Fetch-Dest": "iframe", "Sec-Fetch-Site": "cross-site"},
    {"Sec-Fetch-Dest": "iframe", "Sec-Fetch-Site": "same-site"},
])
def test_preview_refuses_non_viewer_requests_before_looking_up_the_object(client, headers):
    response = client.get(PREVIEW, headers=headers, params={"object_url": "file:///outside.html"})
    assert response.status_code == 403
    if headers.get("Sec-Fetch-Dest") == "document":
        assert response.json()["detail"] == "This file opens only inside the Explorer file viewer."


def test_html_runs_in_an_opaque_frame_without_network_or_device_access(client, local_stores):
    url = local_stores.get_object_store().put("report.HTML", PAGE)
    response = client.get(PREVIEW, headers=FRAME, params={"object_url": url})

    assert response.status_code == 200
    assert response.content == PAGE
    headers = response.headers
    assert headers["content-type"] == "text/html; charset=utf-8"
    assert headers["content-security-policy"] == (
        "default-src 'none'; script-src 'unsafe-inline' 'unsafe-eval'; style-src 'unsafe-inline'; "
        "img-src data: blob:; media-src data: blob:; font-src data:; worker-src blob:; form-action 'none'; "
        "base-uri 'none'; sandbox allow-scripts; frame-ancestors 'self'"
    )
    assert headers["permissions-policy"] == (
        "accelerometer=(), attribution-reporting=(), autoplay=(), bluetooth=(), browsing-topics=(), "
        "camera=(), clipboard-read=(), clipboard-write=(), display-capture=(), encrypted-media=(), "
        "fullscreen=(), gamepad=(), geolocation=(), gyroscope=(), hid=(), idle-detection=(), "
        "local-fonts=(), magnetometer=(), microphone=(), midi=(), payment=(), picture-in-picture=(), "
        "publickey-credentials-get=(), screen-wake-lock=(), serial=(), storage-access=(), usb=(), "
        "window-management=(), xr-spatial-tracking=()"
    )
    assert headers["x-content-type-options"] == "nosniff"
    assert headers["referrer-policy"] == "no-referrer"
    assert headers["cross-origin-resource-policy"] == "same-origin"
    assert headers["x-frame-options"] == "SAMEORIGIN"
    assert headers["cache-control"] == "private, no-store"
    assert "frame-src 'self'" in client.get("/health").headers["content-security-policy"]


def test_preview_requires_an_owned_html_object_of_at_most_twenty_mib(client, local_stores):
    store = local_stores.get_object_store()
    for url, expected in (
        ("file:///outside.html", 400),
        (store.object_url("missing.html"), 404),
        (store.put("notes.txt", PAGE), 400),
        (store.put("large.htm", b"x" * (20 * 1024 * 1024 + 1)), 413),
    ):
        assert client.get(PREVIEW, headers=FRAME, params={"object_url": url}).status_code == expected


def test_development_viewer_can_frame_by_media_type_and_preflight_put(local_stores, tmp_path, monkeypatch):
    origin = "http://localhost:3000"
    config = tmp_path / "config.toml"
    config.write_text(f'[explorer]\ncors_origins = ["{origin}"]\n')
    monkeypatch.setenv("AGENT_ENV_CONFIG", str(config))
    configure()
    store = FakeObjectStore()
    set_object_store(store)
    url = store.put("report", PAGE, content_type="Text/HTML; charset=UTF-8")
    with TestClient(create_app(), base_url="http://localhost") as client:
        frame = {"Sec-Fetch-Dest": "iframe", "Sec-Fetch-Site": "same-site"}
        response = client.get(PREVIEW, headers=frame, params={"object_url": url})
        assert response.status_code == 200
        assert response.headers["content-security-policy"].endswith(f"frame-ancestors 'self' {origin}")
        assert response.headers["cross-origin-resource-policy"] == "same-site"
        assert client.get("/api/v1/reviews", headers=frame).status_code == 403
        preflight = client.options("/api/v1/reviews/run/check/draft", headers={
            "Origin": origin, "Access-Control-Request-Method": "PUT",
        })
        assert preflight.status_code == 200
        assert "PUT" in preflight.headers["access-control-allow-methods"]


@pytest.mark.parametrize("path, params", [("download", {}), ("content", {"download": 1})])
def test_download_is_a_scriptless_attachment_even_for_html(client, local_stores, path, params):
    url = local_stores.get_object_store().put('out/报告 "v2".html', PAGE)
    response = client.get(f"/api/v1/objects/{path}", params={"object_url": url, **params})

    assert response.status_code == 200
    assert response.content == PAGE
    assert response.headers["content-disposition"] == (
        "attachment; filename=\"__ _v2_.html\"; filename*=UTF-8''%E6%8A%A5%E5%91%8A%20%22v2%22.html"
    )
    assert response.headers["content-security-policy"] == (
        "default-src 'none'; style-src 'unsafe-inline'; sandbox; frame-ancestors 'none'"
    )
    assert response.headers["x-content-type-options"] == "nosniff"
    assert response.headers["cache-control"] == "private, no-store"
