"""The images a sandbox's containers run, noted for the run that deploys them (``deployed.ran_image``), each with its
digest: on a VM sandbox, whose Docker host this process execs on, as its Docker daemon names the image a container
runs; on another, as its provider booted it (``Sandbox.booted_image``), else as the deploy asked for it, which names a
digest only when it's pinned. Each keeps the identity of the artifact the deploy took it from, when what ran is the
reference it was asked to run. Nothing is looked up outside a run that records them, and a lookup is bounded and never
fails a deploy: one that fails notes what was asked for."""

from __future__ import annotations

import asyncio
import dataclasses
import logging
from typing import TYPE_CHECKING, Iterable, Mapping, Optional, Sequence

from agent_env.providers.sandbox_providers.deployed import ran_image, recording_active
from agent_env.providers.sandbox_providers.sandbox import ImageSource, RanImage, Sandbox, VmSandbox

if TYPE_CHECKING:
    from agent_env.artifact.artifacts.docker_image import DockerImageArtifact

logger = logging.getLogger(__name__)

# How long a lookup may take before it's given up, with a warning.
_LOOKUP_TIMEOUT_S = 30
# Each container's name, compose service, the image it was run as and the id its Docker daemon gives that image.
_INSPECT_FORMAT = '{{.Name}}\t{{index .Config.Labels "com.docker.compose.service"}}\t{{.Config.Image}}\t{{.Image}}'
# What a daemon says of its storage, which names the containerd snapshotter when it keeps images in containerd.
_STORE_FORMAT = "{{json .DriverStatus}}"


def asked(reference: str, identity: Optional[str] = None) -> RanImage:
    """``reference`` as a deploy asked for it, with the ``identity`` its artifact gives it: its digest the one it's
    pinned to, if it's pinned (``name@sha256:...``)."""
    _, at, digest = reference.partition("@")
    if at and digest.startswith("sha256:"):
        return RanImage(reference, digest, ImageSource.PINNED, identity)
    return RanImage(reference, identity=identity)


def of_artifact(artifact: DockerImageArtifact) -> RanImage:
    """The image ``artifact`` holds as a deploy asks for it: by its name, with its identity."""
    return asked(artifact.image_name, artifact.image_identity)


def identities(artifacts: Iterable[DockerImageArtifact]) -> dict[str, str]:
    """The identity of each of ``artifacts`` that has one, by its image's name."""
    return {artifact.image_name: artifact.image_identity for artifact in artifacts if artifact.image_identity}


def identity_of(by_name: Mapping[str, str], reference: str) -> Optional[str]:
    """The identity ``by_name`` gives the image ``reference`` names: by its name exactly, else the one identity of the
    names it's the same image as (``_same_image``), None when none is or they give several."""
    if reference in by_name:
        return by_name[reference]
    found = {identity for name, identity in by_name.items() if _same_image(name, reference)}
    return found.pop() if len(found) == 1 else None


def _same_image(name: str, reference: str) -> bool:
    """Whether ``reference`` names the image ``name`` does: the same name, pinned to the same digest where both are."""
    (base, _, pin), (ran_base, _, ran_pin) = name.partition("@"), reference.partition("@")
    return base == ran_base and (not pin or not ran_pin or pin == ran_pin)


async def note_image(sandbox: Sandbox, service: str, image: RanImage, *, container: Optional[str] = None) -> None:
    """Note the image the container ``service`` runs on ``sandbox``, asked for as ``image``: on a VM sandbox, the one its
    container (``container``, the sandbox's own by default) runs, by ``docker inspect``, else ``image``, when the lookup
    fails or outlasts ``_LOOKUP_TIMEOUT_S``, with a warning; on another, the one its provider booted it from, else
    ``image``, as for a provider whose handle isn't a ``Sandbox`` and so has no ``booted_image``. It keeps ``image``'s
    identity only when it ran the reference ``image`` names."""
    if not recording_active():
        return
    ran = image
    if isinstance(sandbox, VmSandbox):
        try:
            async with asyncio.timeout(_LOOKUP_TIMEOUT_S):
                ran = next(iter((await _inspect(sandbox, [container or sandbox.container_name])).values()), image)
        except Exception as e:
            logger.warning("The image %s runs on sandbox %s couldn't be read: %s", service, sandbox.sandbox_id, e)
    else:
        ran = getattr(sandbox, "booted_image", None) or image
    identity = image.identity if _same_image(image.reference, ran.reference) else None
    ran_image(sandbox.sandbox_id, service, dataclasses.replace(ran, identity=identity))


async def note_compose_images(sandbox: VmSandbox, compose_argv: Sequence[str], services: Mapping[str, str],
                              by_name: Mapping[str, str]) -> None:
    """Note the image each of ``services`` of the compose stack ``compose_argv`` runs on ``sandbox``, by its service
    name: as found, or as the reference it was asked to run, ``services``' value, for one the lookup doesn't find, or
    for every one when it fails or outlasts ``_LOOKUP_TIMEOUT_S``, with a warning. Each has the identity ``by_name``
    gives the image it ran (``identity_of``), if any."""
    if not recording_active():
        return
    found: dict[str, RanImage] = {}
    try:
        async with asyncio.timeout(_LOOKUP_TIMEOUT_S):
            found = await _compose_images(sandbox, compose_argv, list(services))
    except Exception as e:
        logger.warning("The images sandbox %s's services run couldn't be read, so they're noted as asked for: %s",
                       sandbox.sandbox_id, e)
    for service, reference in services.items():
        ran = found.get(service) or asked(reference)
        ran_image(sandbox.sandbox_id, service, dataclasses.replace(ran, identity=identity_of(by_name, ran.reference)))


async def _compose_images(sandbox: VmSandbox, compose_argv: Sequence[str], services: list[str]) -> dict[str, RanImage]:
    code, stdout, stderr = await sandbox.exec_with_output("sudo", *compose_argv, "ps", "-a", "-q", *services)
    if code != 0:
        raise RuntimeError(f"docker compose ps exited {code}: {stderr.strip()[-300:]}")
    return await _inspect(sandbox, stdout.split())


async def _inspect(sandbox: VmSandbox, containers: Sequence[str]) -> dict[str, RanImage]:
    """Each of ``containers`` it finds by its compose service, else its name, with the image it runs, its digest's
    source the daemon's image store; one gone by now left out, as ``docker inspect`` prints those it finds."""
    if not containers:
        return {}
    code, stdout, stderr = await sandbox.exec_with_output("sudo", "docker", "info", "--format", _STORE_FORMAT)
    if code != 0:
        raise RuntimeError(f"docker info exited {code}: {stderr.strip()[-300:]}")
    store = ImageSource.DOCKER_CONTAINERD if "containerd.snapshotter" in stdout else ImageSource.DOCKER
    code, stdout, stderr = await sandbox.exec_with_output("sudo", "docker", "inspect", "--type", "container",
                                                          "--format", _INSPECT_FORMAT, *containers)
    if code != 0 and not stdout.strip():
        raise RuntimeError(f"docker inspect exited {code}: {stderr.strip()[-300:]}")
    found = {}
    for line in stdout.splitlines():
        name, service, reference, image_id = (line.split("\t") + ["", "", "", ""])[:4]
        service = "" if service == "<no value>" else service
        found[service or name.lstrip("/")] = RanImage(reference, image_id or None, store if image_id else None)
    return found
