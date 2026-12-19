"""The view runtime is served under a policy of its own that allows no network, apart from the explorer's pages."""

import pytest

pytest.importorskip("fastapi")

from fastapi.testclient import TestClient

from agent_env.explorer.app import VIEW_RUNTIME_POLICY

RUNTIME = "/* the view runtime */\n"


@pytest.fixture
def client(local_stores, tmp_path):
    static = tmp_path / "static"
    static.mkdir()
    (static / "index.html").write_text("<!doctype html><title>explorer</title>")
    (static / "view-runtime.js").write_text(RUNTIME)
    from agent_env.explorer.app import create_app

    with TestClient(create_app(static_dir=str(static)), base_url="http://localhost") as c:
        yield c


def test_the_view_runtime_is_served_under_its_own_policy(client):
    served = client.get("/view-runtime.js")

    assert served.status_code == 200
    assert served.text == RUNTIME
    assert served.headers["content-type"].startswith("text/javascript")
    assert served.headers["content-security-policy"] == VIEW_RUNTIME_POLICY
    assert served.headers["x-content-type-options"] == "nosniff"


def test_the_runtime_policy_allows_no_network_and_only_its_own_script_and_webassembly():
    directives = dict(d.strip().split(" ", 1) for d in VIEW_RUNTIME_POLICY.split(";"))

    assert directives == {"default-src": "'none'", "script-src": "'self' 'wasm-unsafe-eval'"}


def test_the_explorers_own_pages_cannot_compile_webassembly(client):
    """The runtime runs WebAssembly only because its worker has a policy of its own: the page that starts it doesn't
    allow it, so a browser test can tell the two apart."""
    page_policy = client.get("/").headers["content-security-policy"]

    assert "wasm-unsafe-eval" not in page_policy
    assert "connect-src 'self'" in page_policy


def test_without_a_built_runtime_there_is_nothing_to_serve(local_stores, tmp_path):
    static = tmp_path / "bare"
    static.mkdir()
    (static / "index.html").write_text("<!doctype html>")
    from agent_env.explorer.app import create_app

    with TestClient(create_app(static_dir=str(static)), base_url="http://localhost") as c:
        assert c.get("/view-runtime.js").status_code == 404
