"""The release workflow's read-only infra images script, ``.github/scripts/infra_images.py``."""

from __future__ import annotations

import json
import sys
import tomllib

import pytest

from agent_env.env import bootstrap
from agent_env.env.published_images import BUNDLE_IMAGES, release_digests, released_computers
from agent_env.store.image_store.registry_api import NoSuchImageError, RegistryRefusedError
from tst.util.scripts import load_script

_DIGEST = "sha256:" + "e" * 64


@pytest.fixture
def script(monkeypatch):
    monkeypatch.delenv("GHCR_TOKEN", raising=False)
    return load_script("infra_images.py")


def _run(script, monkeypatch, *args: str) -> int:
    monkeypatch.setattr(sys, "argv", ["infra_images.py", *args])
    return script.main()


def _registry(script, monkeypatch, served: dict[str, Exception | str]):
    """The registry serves ``_DIGEST`` under every ref but those ``served`` maps to an error; returns the auth it saw."""
    seen = []

    def pin_digest(ref, auth):
        seen.append(auth)
        if isinstance(answer := served.get(ref, _DIGEST), Exception):
            raise answer
        return f"{ref}@{answer}"

    monkeypatch.setattr(script, "pin_digest", pin_digest)
    return seen


def test_plan_lists_every_image_with_its_checkout_paths_and_tag(script, monkeypatch, capsys):
    assert _run(script, monkeypatch, "plan") == 0

    planned = json.loads(capsys.readouterr().out)
    assert [entry["name"] for entry in planned] == [image.name for image in bootstrap.PUBLISHED_IMAGES]
    assert planned[0] == {"name": "agentenv-gateway", "repository": "ghcr.io/scaleapi/agentenv-gateway",
                          "tag": bootstrap.PUBLISHED_IMAGES[0].tag(), "dockerfile": "src/agent_env/env/gateway/Dockerfile",
                          "context": "src/agent_env/env/gateway"}


def test_plan_only_lists_the_infra_images_the_agents_images_or_the_disk_forms(script, monkeypatch, capsys):
    """The release builds the infra images before it publishes the protocol, the images that install it, the bundles'
    and the Playwright MCP browser's, after, and the disk forms over their base computers' published images."""
    planned = {}
    for only in ("infra", "agents", "disks"):
        assert _run(script, monkeypatch, "plan", "--only", only) == 0
        planned[only] = json.loads(capsys.readouterr().out)

    bundles = [image.name for image in BUNDLE_IMAGES]
    after = [*bundles, "agentenv-playwright-mcp"]  # the browser's recorder installs the protocol too
    disks = ["agentenv-ubuntu-24.04-disk"]
    names = {only: [entry["name"] for entry in entries] for only, entries in planned.items()}
    assert names == {"infra": [image.name for image in bootstrap.PUBLISHED_IMAGES if image.name not in after + disks],
                     "agents": after, "disks": disks}
    assert "agentenv-disk-tools" in names["infra"] and "agentenv-qemu-launcher" in names["infra"]
    (disk,) = planned["disks"]
    base = next(image for image in BUNDLE_IMAGES if image.name == "agentenv-ubuntu-24.04")
    assert disk["args"] == {"ROOTFS": base.ref(), "TOOLS": next(image.ref() for image in bootstrap.PUBLISHED_IMAGES
                                                                if image.name == "agentenv-disk-tools"),
                            "SIZE_GB": str(tomllib.loads(base.dockerfile.with_name("artifact.toml").read_text())[
                                "forms"]["disk"]["min_disk_gb"])}
    assert "args" not in planned["infra"][0]
    assert "agentenv-gateway" in names["infra"] and bundles == [
        "agentenv-antigravity", "agentenv-browser-use", "agentenv-claude-code", "agentenv-codex", "agentenv-gemini",
        "agentenv-grok-build", "agentenv-hermes", "agentenv-letta-code", "agentenv-mistral-vibe", "agentenv-muse-code",
        "agentenv-opencode",
        "agentenv-openhands",
        "agentenv-pi", "agentenv-prime-agent", "agentenv-proxy", "agentenv-pydantic-ai", "agentenv-mail-mcp", "agentenv-ubuntu-24.04",
        "agentenv-ubuntu-24.04-browser"]


def test_plan_missing_lists_the_images_the_registry_lacks_or_refuses_to_show(script, monkeypatch, capsys):
    gateway, service_db, *rest = bootstrap.PUBLISHED_IMAGES
    _registry(script, monkeypatch, {gateway.ref(): NoSuchImageError("no such image"),
                                    service_db.ref(): RegistryRefusedError("refused to serve it (HTTP 403)")})

    assert _run(script, monkeypatch, "plan", "--missing") == 0

    assert [entry["name"] for entry in json.loads(capsys.readouterr().out)] == [gateway.name, service_db.name]


def test_plan_fails_when_the_registry_cant_say(script, monkeypatch):
    _registry(script, monkeypatch, {bootstrap.PUBLISHED_IMAGES[0].ref(): ValueError("ghcr.io answered HTTP 500")})

    with pytest.raises(ValueError, match="HTTP 500"):
        _run(script, monkeypatch, "plan", "--missing")


def test_write_records_the_digest_served_under_every_tag(script, monkeypatch, tmp_path, capsys):
    _registry(script, monkeypatch, {})
    path = tmp_path / "published_images.json"

    assert _run(script, monkeypatch, "write", str(path)) == 0

    assert release_digests(path) == {image.ref(): _DIGEST for image in bootstrap.PUBLISHED_IMAGES}


def test_write_records_the_composed_computers_it_is_handed_beside_the_images(script, monkeypatch, tmp_path):
    _registry(script, monkeypatch, {})
    computers = [{"env": "@local/agentenv-framework/browsers/chromium", "form": "container",
                  "index": f"ghcr.io/scaleapi/agentenv-chromium:index-{'a' * 64}@sha256:{'b' * 64}", "arches": {
                      arch: {"key": "sha256:" + "c" * 64, "image": f"ghcr.io/scaleapi/agentenv-chromium@sha256:{c * 64}",
                             "lock": {"inputs": "sha256:" + "d" * 64, "arch": arch}}
                      for arch, c in (("amd64", "1"), ("arm64", "2"))}}]
    handed, path = tmp_path / "computers.json", tmp_path / "published_images.json"
    handed.write_text(json.dumps(computers))

    assert _run(script, monkeypatch, "write", str(path), "--computers", str(handed)) == 0

    assert released_computers(path) == computers
    assert release_digests(path) == {image.ref(): _DIGEST for image in bootstrap.PUBLISHED_IMAGES}


def test_write_records_nothing_when_an_image_is_missing(script, monkeypatch, tmp_path, capsys):
    db_mcp = next(image for image in bootstrap.PUBLISHED_IMAGES if image.name == "agentenv-db-mcp")
    _registry(script, monkeypatch, {db_mcp.ref(): NoSuchImageError("no such image")})
    path = tmp_path / "published_images.json"

    assert _run(script, monkeypatch, "write", str(path)) == 1

    assert not path.exists()
    assert f"::error::the registry has no image under {db_mcp.ref()}" in capsys.readouterr().out


def test_the_registry_is_read_with_the_token_when_one_is_given(script, monkeypatch, capsys):
    seen = _registry(script, monkeypatch, {})
    monkeypatch.setenv("GHCR_TOKEN", "a-token")
    monkeypatch.setenv("GITHUB_ACTOR", "release-bot")

    _run(script, monkeypatch, "plan", "--missing")

    assert {(auth.registry, auth.username, auth.password) for auth in seen} == {("ghcr.io", "release-bot", "a-token")}


def test_the_registry_is_read_anonymously_without_a_token(script, monkeypatch, capsys):
    seen = _registry(script, monkeypatch, {})

    _run(script, monkeypatch, "plan", "--missing")

    assert seen and set(seen) == {None}


def test_public_warns_about_each_image_an_anonymous_pull_doesnt_get(script, monkeypatch, capsys):
    gateway, db_web, *rest = bootstrap.PUBLISHED_IMAGES
    seen = _registry(script, monkeypatch, {
        gateway.ref(): RegistryRefusedError(f"{gateway.ref()}: ghcr.io refused to serve it (HTTP 401); agent-env reaches"),
        db_web.ref(): NoSuchImageError(f"{db_web.ref()}: ghcr.io has no such image")})
    monkeypatch.setenv("GHCR_TOKEN", "a-token")

    assert _run(script, monkeypatch, "public") == 0

    warnings = [line for line in capsys.readouterr().out.splitlines() if line.startswith("::warning")]
    assert [line.split("::")[1] for line in warnings] == [f"warning title={gateway.name} isn't public",
                                                          f"warning title={db_web.name} isn't public"]
    assert f"{gateway.ref()}: ghcr.io refused to serve it (HTTP 401). Make the package public at " \
           "https://github.com/orgs/scaleapi/packages/container/agentenv-gateway/settings" in warnings[0]
    assert set(seen) == {None}
