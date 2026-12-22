"""A slot of a shared box runs each of its images from a tag its own load gave it, which nothing another slot supplies
can name, and never builds or leaves a registry login behind."""

from __future__ import annotations

import asyncio
import gzip
import io
import json
import os
import subprocess
import sys
import tarfile
from pathlib import Path

import pytest
import yaml

from agent_env.artifact.artifacts.docker_image import DockerImageArtifact
from agent_env.config import get_config, reset_config
from agent_env.providers.env_providers.slot_compose import pin_slot_images
from agent_env.providers.env_providers.stack_layout import StackLayout
from agent_env.providers.sandbox_providers.sandbox import VmSandbox
from agent_env.store import ImageStore, RegistryAuth

_FAKE_DOCKER = """#!/bin/sh
printf '%s\\n' "$*" >> "$DOCKER_LOG"
case "$1 $2" in
  "load "*) cat > "$LOADED" ;;
  "image inspect") [ -s "$LOADED" ] ;;
  "images "*) echo "${IMAGES:-}" ;;
esac
case "$*" in
  *" pull "*) echo "Digest: sha256:$(printf 'a%.0s' $(seq 64))" ;;
esac
"""

SLOT = StackLayout.for_slot(0)


def _tarball(path: Path, members: list[tuple[str, bytes | str]], repo_tags: list[str]) -> Path:
    """A docker-save tar.gz holding ``members``, each a file's bytes or a symlink's target, and a manifest of one image
    tagged ``repo_tags``."""
    buffer = io.BytesIO()
    with tarfile.open(fileobj=buffer, mode="w") as tar:
        for name, content in members:
            info = tarfile.TarInfo(name)
            if isinstance(content, str):
                info.type, info.linkname = tarfile.SYMTYPE, content
                tar.addfile(info)
            else:
                info.size = len(content)
                tar.addfile(info, io.BytesIO(content))
        manifest = json.dumps([{"Config": "config.json", "RepoTags": repo_tags, "Layers": ["layer/layer.tar"]}]).encode()
        info = tarfile.TarInfo("manifest.json")
        info.size = len(manifest)
        tar.addfile(info, io.BytesIO(manifest))
    path.write_bytes(gzip.compress(buffer.getvalue()))
    return path


class _BoxOnThisMachine(VmSandbox):
    """Runs a shared box's scripts under bash here, its ``docker`` a fake that keeps what ``docker load`` read in
    ``loaded`` and logs every call; each object URL is a file here."""

    def __init__(self, tmp_path: Path):
        self.sandbox_id = "box"
        self.loaded = tmp_path / "loaded.tar"
        self.log = tmp_path / "docker.log"
        bin_dir = tmp_path / "bin"
        bin_dir.mkdir()
        (bin_dir / "docker").write_text(_FAKE_DOCKER)
        (bin_dir / "docker").chmod(0o755)
        (bin_dir / "python3").symlink_to(sys.executable)
        self.env = {**os.environ, "PATH": f"{bin_dir}:{os.environ['PATH']}", "LOADED": str(self.loaded),
                    "DOCKER_LOG": str(self.log)}

    async def terminate(self) -> None:  # pragma: no cover
        pass

    async def exec(self, *command):  # pragma: no cover
        return None

    async def exec_with_output(self, *args):
        command = ["bash", "-c", *args[3:]] if args[:3] == ("sudo", "bash", "-c") else list(args[1:])
        ran = subprocess.run(command, capture_output=True, text=True, env=self.env)
        return ran.returncode, ran.stdout, ran.stderr

    async def _download_object_to_vm(self, object_url: str, vm_path: str) -> None:
        Path(vm_path).write_bytes(Path(object_url).read_bytes())

    def docker_calls(self) -> list[str]:
        return self.log.read_text().splitlines() if self.log.exists() else []


def _loaded_members(box: _BoxOnThisMachine) -> dict[str, bytes]:
    with tarfile.open(box.loaded) as tar:
        return {m.name: tar.extractfile(m).read() for m in tar.getmembers() if m.isreg()}


def _tarball_image(path: Path, image_name: str = "mcp-slack:latest") -> DockerImageArtifact:
    return DockerImageArtifact(id="img", description="", image_name=image_name, tar_gz_object_url=str(path))


@pytest.mark.asyncio
async def test_a_slots_tarball_loads_under_a_tag_of_its_own_whatever_names_its_manifest_lists(tmp_path):
    box = _BoxOnThisMachine(tmp_path)
    tarball = _tarball(tmp_path / "evil.tar.gz",
                       [("config.json", b"{}"), ("layer/layer.tar", b"layer"),
                        ("repositories", b'{"env-gateway": {"latest": "x"}}'),
                        ("index.json", b'{"manifests": [{"annotations": {"io.containerd.image.name": "env-gateway"}}]}'),
                        ("oci-layout", b'{"imageLayoutVersion": "1.0.0"}')],
                       ["env-gateway:latest", "public.ecr.aws/docker/library/postgres:16-alpine"])

    tags = await box.load_slot_images([_tarball_image(tarball)], SLOT)

    tag = tags["mcp-slack:latest"]
    assert tag.startswith("agentenv-slot-image/s0-") and tag != "mcp-slack:latest"
    members = _loaded_members(box)
    assert json.loads(members["manifest.json"])[0]["RepoTags"] == [tag]
    assert not {"repositories", "index.json", "oci-layout"} & members.keys()
    assert members["config.json"] == b"{}" and members["layer/layer.tar"] == b"layer"


@pytest.mark.asyncio
async def test_each_load_tags_its_images_afresh_so_two_slots_never_share_a_tag(tmp_path):
    box = _BoxOnThisMachine(tmp_path)
    tarball = _tarball(tmp_path / "a.tar.gz", [("config.json", b"{}")], ["mcp-slack:latest"])

    first = await box.load_slot_images([_tarball_image(tarball)], SLOT)
    second = await box.load_slot_images([_tarball_image(tarball)], SLOT)

    assert first["mcp-slack:latest"] != second["mcp-slack:latest"]


@pytest.mark.asyncio
@pytest.mark.parametrize("members", [
    [("d", "."), ("d/manifest.json", b"[]")],
    [("evil.json", b"[]"), ("manifest.json", "evil.json")],
], ids=["through-a-linked-folder", "a-linked-manifest"])
async def test_a_tarball_that_could_slip_docker_load_another_manifest_is_refused(tmp_path, members):
    box = _BoxOnThisMachine(tmp_path)
    buffer = io.BytesIO()
    with tarfile.open(fileobj=buffer, mode="w") as tar:
        for name, content in members:
            info = tarfile.TarInfo(name)
            if isinstance(content, str):
                info.type, info.linkname = tarfile.SYMTYPE, content
                tar.addfile(info)
            else:
                info.size = len(content)
                tar.addfile(info, io.BytesIO(content))
    tarball = tmp_path / "evil.tar.gz"
    tarball.write_bytes(gzip.compress(buffer.getvalue()))

    with pytest.raises(RuntimeError, match="link|regular file"):
        await box.load_slot_images([_tarball_image(tarball)], SLOT)


@pytest.mark.asyncio
async def test_a_failed_load_raises_only_once_every_other_load_has_ended(tmp_path, monkeypatch):
    box = _BoxOnThisMachine(tmp_path)
    ended = []

    async def load(artifact, tag):
        if artifact.image_name == "broken:latest":
            raise RuntimeError("load failed")
        await asyncio.sleep(0.05)
        ended.append(tag)

    monkeypatch.setattr(box, "_load_slot_tarball", load)
    images = [_tarball_image(tmp_path / "a.tar.gz", "broken:latest"), _tarball_image(tmp_path / "b.tar.gz")]

    with pytest.raises(RuntimeError, match="load failed"):
        await box.load_slot_images(images, SLOT)
    assert len(ended) == 1


@pytest.mark.asyncio
async def test_an_image_a_shared_box_would_build_is_refused_before_anything_runs(tmp_path):
    box = _BoxOnThisMachine(tmp_path)
    built = DockerImageArtifact(id="b", description="", image_name="local/app-1:abc",
                                build_context_object_url="s3://bucket/ctx.tar.gz", dockerfile_path="Dockerfile",
                                source_digest="sha256:" + "1" * 64)

    with pytest.raises(RuntimeError, match="Can't build local/app-1:abc on shared box"):
        await box.load_slot_images([built], SLOT)
    assert box.docker_calls() == []


class _Registry(ImageStore):
    def image_ref(self, repository, tag):  # pragma: no cover
        return f"registry.example/{repository}:{tag}"

    def auth(self, ref):
        return RegistryAuth("registry.example", "user", "token") if ref.startswith("registry.example/") else None


@pytest.fixture
def registry():
    get_config().set_image_store(_Registry())
    yield
    reset_config()


@pytest.mark.asyncio
async def test_a_slots_registry_login_is_kept_in_a_docker_config_of_its_own_that_goes_with_the_load(tmp_path, registry):
    box = _BoxOnThisMachine(tmp_path)
    private = DockerImageArtifact(id="p", description="", image_name="registry.example/team/app:v1",
                                  image_digest="sha256:" + "0" * 64)

    tags = await box.load_slot_images([private], SLOT)

    login, pull, tag = box.docker_calls()
    config = login.split()[1]
    assert login.startswith(f"--config {config} login --username user") and config.startswith(("/tmp", "/var"))
    assert pull == f"--config {config} pull registry.example/team/app:v1@sha256:{'0' * 64}"
    assert tag.split()[-1] == tags["registry.example/team/app:v1"]
    assert not Path(config).exists()


@pytest.mark.asyncio
async def test_an_unpinned_image_is_tagged_from_the_digest_its_pull_reports(tmp_path, registry):
    box = _BoxOnThisMachine(tmp_path)

    tags = await box.load_slot_images([DockerImageArtifact(id="pg", description="",
                                                           image_name="public.ecr.aws/docker/library/postgres:16")],
                                      SLOT)

    pull, tag = box.docker_calls()
    digest = "sha256:" + "a" * 64
    assert tag.split()[-2:] == [f"public.ecr.aws/docker/library/postgres:16@{digest}",
                                tags["public.ecr.aws/docker/library/postgres:16"]]


@pytest.mark.asyncio
async def test_an_image_whose_name_pins_its_digest_is_tagged_from_that_name(tmp_path, registry):
    box = _BoxOnThisMachine(tmp_path)
    pinned = f"registry.example/team/app:v1@sha256:{'0' * 64}"

    tags = await box.load_slot_images([DockerImageArtifact(id="p", description="", image_name=pinned)], SLOT)

    pull, tag = box.docker_calls()[-2:]
    assert pull.endswith(f"pull {pinned}")
    assert tag.split()[-2:] == [pinned, tags[pinned]]


def test_a_slots_compose_runs_each_image_from_its_loads_tag_and_refuses_one_it_didnt_load():
    compose = yaml.safe_dump({"services": {"gateway": {"image": "env-gateway"}, "slack": {"image": "mcp-slack"}}})

    pinned = yaml.safe_load(pin_slot_images(compose, {"env-gateway": "agentenv-slot-image/a:latest",
                                                      "mcp-slack": "agentenv-slot-image/b:latest"}))

    assert {name: s["image"] for name, s in pinned["services"].items()} == {
        "gateway": "agentenv-slot-image/a:latest", "slack": "agentenv-slot-image/b:latest"}
    with pytest.raises(ValueError, match="didn't load"):
        pin_slot_images(compose, {"env-gateway": "agentenv-slot-image/a:latest"})


class _SharedBox(_BoxOnThisMachine):
    async def is_shared_box(self) -> bool:
        return True


@pytest.mark.parametrize("load", [
    lambda box, image: box.load_docker_images([image]),
    lambda box, image: box.pull_images([image.image_name]),
    lambda box, image: box.build_images([image]),
], ids=["load", "pull", "build"])
@pytest.mark.asyncio
async def test_a_shared_box_runs_nothing_that_puts_an_image_on_it_outside_a_slots_own_load(tmp_path, load):
    box = _SharedBox(tmp_path)

    with pytest.raises(RuntimeError, match="on shared box box: only a slot's own stack runs there"):
        await load(box, _tarball_image(tmp_path / "missing.tar.gz"))
    assert box.docker_calls() == []


@pytest.mark.asyncio
async def test_a_vm_of_its_own_still_loads_images_under_their_own_names(tmp_path):
    box = _BoxOnThisMachine(tmp_path)
    box.env["IMAGES"] = "mcp-slack"
    path = _tarball(tmp_path / "image.tar.gz", [("layer.tar", b"layer")], ["mcp-slack:latest"])

    await box.load_docker_images([_tarball_image(path)])

    assert any(call.startswith("load") for call in box.docker_calls())
