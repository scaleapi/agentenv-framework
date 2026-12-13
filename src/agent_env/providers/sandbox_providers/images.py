"""The images a sandbox's containers run, noted for the run that deploys them (``deployed.ran_image``), each with its
digest: on a VM sandbox, whose Docker host this process execs on, as its Docker daemon names the image a container
runs; on another, as its provider booted it (``Sandbox.booted_image``), else as the deploy asked for it, which names a
digest only when it's pinned. Each keeps the identity the deploy's artifact gives it. Nothing is looked up outside a run
that records them, and a lookup is bounded and never fails a deploy: one that fails notes what was asked for."""

from __future__ import annotations

import asyncio
import dataclasses
import logging
from typing import TYPE_CHECKING, Mapping, Optional, Sequence

from agent_env.providers.sandbox_providers.deployed import ran_image, recording_active
from agent_env.providers.sandbox_providers.sandbox import ImageSource, RanImage, Sandbox, VmSandbox

if TYPE_CHECKING:
    from agent_env.artifact.artifacts.docker_image import DockerImageArtifact

logger = logging.getLogger(__name__)

# How long a lookup may take before it's given up, with a warning.
_LOOKUP_TIMEOUT_S = 30
# Each container's name, compose service, the image it was run as and the id its Docker daemon gives that image.
_INSPECT_FORMAT = '{{.Name}}\t{{index .Config.Labels "com.docker.compose.service"}}\t{{.Config.Image}}\t{{.Image}}'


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


async def note_image(sandbox: Sandbox, service: str, image: RanImage, *, container: Optional[str] = None) -> None:
    """Note the image the container ``service`` runs on ``sandbox``, asked for as ``image``: on a VM sandbox, the one its
    container (``container``, the sandbox's own by default) runs, by ``docker inspect``; on another, the one its provider
    booted it from; else ``image``. A lookup that fails or outlasts ``_LOOKUP_TIMEOUT_S`` is a warning, and notes
    ``image``."""
    if not recording_active():
        return
    ran = sandbox.booted_image or image
    if isinstance(sandbox, VmSandbox):
        try:
            async with asyncio.timeout(_LOOKUP_TIMEOUT_S):
                found = await _inspect(sandbox, [container or sandbox.container_name])
            ran = next(iter(found.values()), ran)
        except Exception as e:
            logger.warning("The image %s runs on sandbox %s couldn't be read: %s", service, sandbox.sandbox_id, e)
    ran_image(sandbox.sandbox_id, service, dataclasses.replace(ran, identity=image.identity))


async def note_compose_images(sandbox: VmSandbox, compose_argv: Sequence[str], images: Mapping[str, RanImage]) -> None:
    """Note the image each service of the compose stack ``compose_argv`` runs on ``sandbox``, by its service name, each
    of ``images``, the services asked for, by the image it was asked for as: one the lookup doesn't find, or every one
    when it fails or outlasts ``_LOOKUP_TIMEOUT_S``, which is a warning, noted as asked for."""
    if not recording_active():
        return
    found: dict[str, RanImage] = {}
    try:
        async with asyncio.timeout(_LOOKUP_TIMEOUT_S):
            found = await _compose_images(sandbox, compose_argv)
    except Exception as e:
        logger.warning("The images sandbox %s's services run couldn't be read, so they're noted as asked for: %s",
                       sandbox.sandbox_id, e)
    for service in {**images, **found}:
        ran = found.get(service) or images[service]
        identity = images[service].identity if service in images else None
        ran_image(sandbox.sandbox_id, service, dataclasses.replace(ran, identity=identity))


async def _compose_images(sandbox: VmSandbox, compose_argv: Sequence[str]) -> dict[str, RanImage]:
    code, stdout, stderr = await sandbox.exec_with_output("sudo", *compose_argv, "ps", "-a", "-q")
    if code != 0:
        raise RuntimeError(f"docker compose ps exited {code}: {stderr.strip()[-300:]}")
    return await _inspect(sandbox, stdout.split())


async def _inspect(sandbox: VmSandbox, containers: Sequence[str]) -> dict[str, RanImage]:
    """Each of ``containers`` it finds by its compose service, else its name, with the image it runs; one gone by now
    left out, as ``docker inspect`` prints those it finds."""
    if not containers:
        return {}
    code, stdout, stderr = await sandbox.exec_with_output("sudo", "docker", "inspect", "-f", _INSPECT_FORMAT,
                                                          *containers)
    if code != 0 and not stdout.strip():
        raise RuntimeError(f"docker inspect exited {code}: {stderr.strip()[-300:]}")
    found = {}
    for line in stdout.splitlines():
        name, service, reference, image_id = (line.split("\t") + ["", "", "", ""])[:4]
        service = "" if service == "<no value>" else service
        source = ImageSource.DOCKER if image_id else None
        found[service or name.lstrip("/")] = RanImage(reference, image_id or None, source)
    return found
