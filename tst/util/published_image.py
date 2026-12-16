"""Tag an image on this machine's Docker the way the gateway tier's and the base computer's fixtures do: pulled when the
registry serves the image agent-env published from the same Dockerfile and build context, else built here. And hold the
registry still for a test, as the integration tier does for each."""

from __future__ import annotations

import logging
import shlex
import subprocess
import threading
import time
from pathlib import Path

import pytest

from agent_env.env import published_images
from agent_env.env.bootstrap import PUBLISHED_IMAGES
from agent_env.env.published_images import published_pinned
from agent_env.store.image_store.registry_api import read_manifest
from agent_env.utils.docker.build import DockerBuildError, build_image

logger = logging.getLogger(__name__)
# A fixture build that fails is built once more after this pause: its base layers and packages come from registries and
# PyPI, which now and then answer 429 or not in time, and a real error fails the second build too.
BUILD_RETRY_PAUSE_S = 30

_PUBLISHED_IMAGES = {(image.dockerfile, image.dockerfile.parent): image for image in PUBLISHED_IMAGES}


def pull_published_else_build(name: str, dockerfile: Path, context: Path, tag: str,
                              platform: str = "linux/amd64") -> None:
    """``tag``, pulled for ``platform`` when the registry serves the published image of these sources, whose tag is a
    digest of them, so a change to them is built; also built when the lookup or pull fails. A build that fails twice,
    `BUILD_RETRY_PAUSE_S` apart, raises."""
    published = _PUBLISHED_IMAGES.get((dockerfile, context))
    try:
        if pinned := published and _platform_image(published_pinned(published), platform):
            logger.info(f"Pulling {name}'s published image {pinned}...")
            _docker("pull", "--platform", platform, pinned)
            _docker("tag", pinned, tag)
            return
    except (RuntimeError, ValueError) as e:
        logger.warning(f"Pulling {name}'s published image failed, so it's built: {e}")
    logger.info(f"Building {name} Docker image...")
    try:
        build_image(dockerfile, context, tag, platform=platform)
    except DockerBuildError as e:
        logger.warning(f"Building {name} failed, so it's built once more in {BUILD_RETRY_PAUSE_S} s: {e}")
        time.sleep(BUILD_RETRY_PAUSE_S)
        build_image(dockerfile, context, tag, platform=platform)


def hold_registry(monkeypatch: pytest.MonkeyPatch) -> None:
    """For the rest of the test, each image's published digest, or that it has none, as the test's first lookup of it
    found it: a release can publish an image between two runs of one test's bundle, and the second would then plan a
    pull where the first built. The lookup keeps what it finds published for the process, not what it doesn't. Two
    lookups at once, as parallel builds make, both get the answer stored first."""
    lookup = published_images._registry_digest
    answers: dict[str, str | None] = {}
    lock = threading.Lock()

    def held(ref: str) -> str | None:
        with lock:
            if ref in answers:
                return answers[ref]
        found = lookup(ref)
        with lock:
            return answers.setdefault(ref, found)

    monkeypatch.setattr(published_images, "_registry_digest", held)


def _platform_image(pinned: str | None, platform: str) -> str | None:
    """``pinned``'s image for ``platform``, pinned by its own digest: the containerd image store keeps a pulled index
    whole, and ``docker save`` of one it holds only some platforms of fails."""
    if pinned is None:
        return None
    manifest = read_manifest(pinned, None)
    if "manifests" not in manifest:
        return pinned
    os, _, architecture = platform.partition("/")
    digest = next((m["digest"] for m in manifest["manifests"]
                   if m.get("platform", {}).get("os") == os and m["platform"].get("architecture") == architecture), None)
    return digest and f"{pinned.partition('@')[0]}@{digest}"


def _docker(*args: str) -> None:
    result = subprocess.run(["docker", *args], capture_output=True, text=True)
    if result.returncode != 0:
        raise RuntimeError(f"{shlex.join(['docker', *args])} failed: {result.stderr}")
