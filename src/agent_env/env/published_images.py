"""The images agent-env publishes for the infra envs, the agents it ships, an example's env, its base computers and their
disk forms, for linux/amd64 and linux/arm64: one per Dockerfile, built from the Dockerfile's folder. Each is tagged by
its build context's content, and an image built over other published images by theirs too, so an install holding the
same sources finds the image built from them; a release wheel also records the digest its release published under each
tag. A release also publishes the computer apps it ships composed, each in a package named for it, chromium's in
``agentenv-chromium``, and its wheel records each pair's key, image and lock (``released_computers``), so a compose of
the same inputs pulls it."""

from __future__ import annotations

import hashlib
import json
import logging
import re
import tomllib
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

from agent_env.store.image_store.registry_api import NoSuchImageError, pin_digest
from agent_env.utils.docker.context import BuildContext

logger = logging.getLogger(__name__)

REGISTRY = "ghcr.io/scaleapi"
# The release workflow writes this into the wheels it publishes; a checkout, or a wheel built elsewhere, has none.
RELEASE_FILE = Path(__file__).with_name("published_images.json")
_DIGEST = re.compile(r"^sha256:[a-f0-9]{64}$")
# An image by digest, tagged or not, its registry's port allowed.
_PINNED = re.compile(r"^[a-z0-9.-]+(:[0-9]+)?(/[a-z0-9._-]+)+(:[A-Za-z0-9._-]+)?@sha256:[a-f0-9]{64}$")
# Short, so a network that drops requests doesn't hold up a run's checks for long.
_LOOKUP_TIMEOUT_SECONDS = 10
_SERVED: dict[str, str] = {}  # the digest the registry served each ref under, which never changes: no tag is moved
# The agents bundle agent-env ships, whose agents a run deploys like a bundle's own.
_AGENTS = Path(__file__).parents[1] / "agents" / "agents"
_EXAMPLES = Path(__file__).parents[1] / "examples"
_COMPUTERS = Path(__file__).parents[1] / "computers" / "artifacts"
# The Linux disk form's boot recipe, disk tools and QEMU launcher.
DISK = Path(__file__).parents[1] / "computers" / "disk" / "linux"


@dataclass(frozen=True)
class PublishedImage:
    """An image agent-env publishes, under ``name`` in the registry, built from ``dockerfile`` with its folder as the
    build context, with each of ``args``, a build arg its Dockerfile builds from, set to that published image, and each
    of ``build_args`` set to its value."""

    name: str
    dockerfile: Path
    args: tuple[tuple[str, PublishedImage], ...] = ()
    build_args: tuple[tuple[str, str], ...] = ()

    @property
    def repository(self) -> str:
        return f"{REGISTRY}/{self.name}"

    def tag(self) -> str:
        """``src-`` and the hex of the build context's source digest, with each of ``args``' tags and ``build_args``'
        values when it has any: the same for the same sources on any platform."""
        digest = BuildContext.of(self.dockerfile.parent, self.dockerfile).source_digest(None)
        if self.args or self.build_args:
            digest = hashlib.sha256("\0".join([digest.removeprefix("sha256:"),
                                               *(f"{arg}={image.tag()}" for arg, image in self.args),
                                               *(f"{arg}={value}" for arg, value in self.build_args)]).encode()).hexdigest()
        return source_tag(digest)

    def ref(self) -> str:
        """The repository and the tag of the image built from these sources."""
        return f"{self.repository}:{self.tag()}"


# The images of the agents agent-env ships that its releases publish: one per agent folder, Claude Code's CLI included.
AGENT_IMAGES = tuple(PublishedImage(f"agentenv-{folder.name}", folder / "Dockerfile")
                     for folder in sorted(_AGENTS.iterdir()) if (folder / "Dockerfile").is_file())
# The example env `a2a-agent validate` deploys, so a remote sandbox pulls its image rather than building it.
EXAMPLE_IMAGES = (PublishedImage("agentenv-mail-mcp", _EXAMPLES / "mail-mcp" / "envs" / "mail" / "Dockerfile"),)
# The base computers the computers bundle ships, so a run pulls a base rather than building its desktop.
COMPUTER_IMAGES = (PublishedImage("agentenv-ubuntu-24.04", _COMPUTERS / "ubuntu-24.04" / "Dockerfile"),
                   PublishedImage("agentenv-ubuntu-24.04-browser",
                                  _COMPUTERS / "ubuntu-24.04-browser" / "Dockerfile"))
# The shipped bundles' published images, whose requirements keep a protocol floor.
BUNDLE_IMAGES = AGENT_IMAGES + EXAMPLE_IMAGES + COMPUTER_IMAGES
# What makes and boots a Linux disk form: the disk tools a build runs on its own platform, and the QEMU launcher.
DISK_TOOLS_IMAGE = PublishedImage("agentenv-disk-tools", DISK / "tools" / "Dockerfile")
LAUNCHER_IMAGE = PublishedImage("agentenv-qemu-launcher", DISK / "launcher" / "Dockerfile")
# Each base computer's disk form, for a base that has one: its container form's root filesystem on the boot recipe, at
# the size its [forms.disk] declares, so a run pulls it rather than building it from the two.
DISK_IMAGES = tuple(PublishedImage(
    f"{image.name}-disk", DISK / "boot" / "Dockerfile", (("ROOTFS", image), ("TOOLS", DISK_TOOLS_IMAGE)),
    (("SIZE_GB", str(disk["min_disk_gb"])),)) for image in COMPUTER_IMAGES
    if (disk := tomllib.loads((image.dockerfile.parent / "artifact.toml").read_text())["forms"].get("disk")))


def source_tag(digest: str) -> str:
    """The tag of a published image whose sources have the digest ``digest``."""
    return f"src-{digest.removeprefix('sha256:')}"


def published_digest(image: PublishedImage) -> str | None:
    """The digest ``image`` is published under for the sources installed: the one this install's release recorded, else
    the one the registry serves under its tag now; None when it serves none or can't be asked."""
    ref = image.ref()
    return release_digests(RELEASE_FILE).get(ref) or _registry_digest(ref)


def published_pinned(image: PublishedImage) -> str | None:
    """``image``'s ref pinned to the digest it's published under for the sources installed, or None."""
    digest = published_digest(image)
    return f"{image.ref()}@{digest}" if digest else None


def published_disk(sources: str) -> str | None:
    """The pinned disk form published for the shipped base computer whose container image's installed build context has
    the source digest ``sources``, or None when no shipped base has those sources or its disk isn't published."""
    return next((published_pinned(disk) for disk in DISK_IMAGES if dict(disk.args)["ROOTFS"].tag() == source_tag(sources)),
                None)


def published_bundle_image(sources: str) -> tuple[str, str] | None:
    """The ref and digest of the image published for a shipped bundle's image (an agent's, an example env's or a base
    computer's) whose
    installed build context has the source digest ``sources`` (``BuildContext.source_digest(None)``), or None when no
    shipped image has those sources or the registry doesn't serve it anonymously, as a sandbox pulls it: a new package
    stays private until a package admin makes it public, and a sandbox running an image by name can't build it
    instead."""
    for image in BUNDLE_IMAGES:
        if image.tag() == source_tag(sources):
            ref = image.ref()
            if (served := _registry_digest(ref)) is None:
                return None
            return ref, release_digests(RELEASE_FILE).get(ref) or served
    return None


def _registry_digest(ref: str) -> str | None:
    """A lookup that couldn't reach the registry is tried once more: without the digest a compose builds the image
    itself, under another key, so one timeout would change what it builds."""
    if ref not in _SERVED:
        try:
            _SERVED[ref] = _lookup(ref)
        except ValueError as e:
            logger.info(f"No published image for {ref}: {e}")
            return None
    return _SERVED[ref]


def _lookup(ref: str) -> str:
    try:
        pinned = pin_digest(ref, None, timeout=_LOOKUP_TIMEOUT_SECONDS)
    except NoSuchImageError:
        raise
    except ValueError:
        pinned = pin_digest(ref, None, timeout=_LOOKUP_TIMEOUT_SECONDS)
    return pinned.rpartition("@")[2]


def release_digests(path: Path = RELEASE_FILE) -> dict[str, str]:
    """The digest the release published under each ref (``repository:tag``), as its wheel records them; empty when the
    install records none. Raises ValueError when the file isn't such a record."""
    if not path.is_file():
        return {}
    try:
        images = json.loads(path.read_text())["images"]
        digests = {f"{image['repository']}:{image['tag']}": image["digest"] for image in images}
    except (ValueError, KeyError, TypeError) as e:
        raise ValueError(f"{path} isn't a record of published images: {type(e).__name__}: {e}") from e
    if bad := [ref for ref, digest in digests.items() if not (isinstance(digest, str) and _DIGEST.match(digest))]:
        raise ValueError(f"{path} records no sha256 digest for {', '.join(bad)}")
    return digests


def write_release_digests(digests: Mapping[str, str], path: Path = RELEASE_FILE,
                          computers: Sequence[dict] = ()) -> None:
    """Record ``digests`` (``repository:tag`` to digest) as ``release_digests`` reads them, and ``computers`` as
    ``released_computers`` reads them."""
    images = []
    for ref, digest in sorted(digests.items()):
        repository, _, tag = ref.rpartition(":")
        images.append({"repository": repository, "tag": tag, "digest": digest})
    path.write_text(json.dumps({"images": images, **({"computers": list(computers)} if computers else {})},
                               indent=2) + "\n")


def released_computers(path: Path | None = None) -> list[dict]:
    """The computer apps the release published composed, as its wheel records them: each one's installed env id, its
    form, its index in the package it's published in, and for each arch, the key it was composed under, its image
    there by digest and the lock it was composed from. Empty when the install records none. Raises ValueError when
    the record of them isn't such a list. ``path`` is the record, by default the one the install carries."""
    path = path or RELEASE_FILE
    if not path.is_file():
        return []
    try:
        computers = json.loads(path.read_text()).get("computers", [])
        for computer in computers:
            if not (isinstance(computer["env"], str) and computer["form"] == "container"
                    and _PINNED.match(computer["index"]) and computer["arches"]):
                raise ValueError(f"{computer!r} isn't a composed computer's env, form, index and arches")
            for arch, built in computer["arches"].items():
                if not (_DIGEST.match(built["key"]) and _PINNED.match(built["image"])
                        and isinstance(built["lock"].get("inputs"), str) and built["lock"].get("arch") == arch):
                    raise ValueError(f"{computer['env']}'s {arch} isn't a key, an image by digest and its lock")
    except (ValueError, KeyError, TypeError, AttributeError) as e:
        raise ValueError(f"{path} isn't a record of released computers: {type(e).__name__}: {e}") from e
    return computers


def released_lock(inputs: str, path: Path | None = None) -> dict | None:
    """The lock the release composed a computer app's pair from when it was resolved from ``inputs``, or None."""
    return next((built["lock"] for computer in released_computers(path) for built in computer["arches"].values()
                 if built["lock"]["inputs"] == inputs), None)


def released_image(key: str, path: Path | None = None) -> str | None:
    """The image, by digest, the release published composed under ``key``, or None."""
    return next((built["image"] for computer in released_computers(path) for built in computer["arches"].values()
                 if built["key"] == key), None)


def released_index(images: Mapping[str, str], path: Path | None = None) -> str | None:
    """The index the release published of exactly ``images``, by arch, or None."""
    return next((computer["index"] for computer in released_computers(path)
                 if {arch: built["image"] for arch, built in computer["arches"].items()} == dict(images)), None)
