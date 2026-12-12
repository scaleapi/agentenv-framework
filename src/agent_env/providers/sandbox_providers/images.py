"""The images a sandbox's containers run, noted for the run that deploys them (``deployed.ran_image``), each with its
digest: on a VM sandbox, whose Docker host this process execs on, as its Docker daemon names the image a container
runs; on another, as its provider booted it (``Sandbox.booted_image``), else as the deploy asked for it, which names a
digest only when it's pinned. Nothing is looked up outside a run that records them, and a lookup is bounded and never
fails a deploy."""

from __future__ import annotations

import asyncio
import logging
from typing import Optional, Sequence

from agent_env.providers.sandbox_providers.deployed import RanImage, ran_image, recording_active
from agent_env.providers.sandbox_providers.sandbox import Sandbox, VmSandbox

logger = logging.getLogger(__name__)

# How long a lookup may take before it's given up, with a warning.
_LOOKUP_TIMEOUT_S = 30
# Each container's name, compose service, the image it was run as and the id its Docker daemon gives that image.
_INSPECT_FORMAT = '{{.Name}}\t{{index .Config.Labels "com.docker.compose.service"}}\t{{.Config.Image}}\t{{.Image}}'


def asked(reference: str) -> RanImage:
    """``reference`` as a deploy asked for it: its digest the one it's pinned to, if it's pinned (``name@sha256:...``)."""
    _, at, digest = reference.partition("@")
    return RanImage(reference, digest, "pinned") if at and digest.startswith("sha256:") else RanImage(reference)


async def note_images(sandbox: Sandbox, service: str, reference: str, *, container: Optional[str] = None) -> None:
    """Note the image the container ``service`` runs on ``sandbox``: on a VM sandbox, the one its container
    (``container``, the sandbox's own by default) runs, by ``docker inspect``; on another, the one its provider booted it
    from; else ``reference``, the one the deploy asked for. A lookup that fails or outlasts ``_LOOKUP_TIMEOUT_S`` is a
    warning, and notes what was asked for."""
    if not recording_active():
        return
    image = getattr(sandbox, "booted_image", None) or asked(reference)
    if isinstance(sandbox, VmSandbox):
        try:
            found = await asyncio.wait_for(_inspect(sandbox, [container or sandbox.container_name]), _LOOKUP_TIMEOUT_S)
            image = found[0][1] if found else image
        except Exception as e:
            logger.warning("The image %s runs on sandbox %s couldn't be read: %s", service, sandbox.sandbox_id, e)
    ran_image(sandbox.sandbox_id, service, image)


async def note_compose_images(sandbox: VmSandbox, compose_argv: Sequence[str]) -> None:
    """Note the image each service of the compose stack ``compose_argv`` runs on ``sandbox``, by its service name. A
    lookup that fails or outlasts ``_LOOKUP_TIMEOUT_S`` is a warning, and notes nothing."""
    if not recording_active():
        return
    try:
        found = await asyncio.wait_for(_compose_images(sandbox, compose_argv), _LOOKUP_TIMEOUT_S)
    except Exception as e:
        logger.warning("The images sandbox %s's services run couldn't be read: %s", sandbox.sandbox_id, e)
        return
    for service, image in found:
        ran_image(sandbox.sandbox_id, service, image)


async def _compose_images(sandbox: VmSandbox, compose_argv: Sequence[str]) -> list[tuple[str, RanImage]]:
    code, stdout, stderr = await sandbox.exec_with_output("sudo", *compose_argv, "ps", "-q")
    if code != 0:
        raise RuntimeError(f"docker compose ps exited {code}: {stderr.strip()[-300:]}")
    return await _inspect(sandbox, stdout.split())


async def _inspect(sandbox: VmSandbox, containers: Sequence[str]) -> list[tuple[str, RanImage]]:
    """Each of ``containers`` by its compose service, else its name, with the image it runs."""
    if not containers:
        return []
    code, stdout, stderr = await sandbox.exec_with_output("sudo", "docker", "inspect", "-f", _INSPECT_FORMAT,
                                                          *containers)
    if code != 0:
        raise RuntimeError(f"docker inspect exited {code}: {stderr.strip()[-300:]}")
    found = []
    for line in stdout.splitlines():
        name, service, reference, image_id = (line.split("\t") + ["", "", "", ""])[:4]
        service = "" if service == "<no value>" else service
        found.append((service or name.lstrip("/"), RanImage(reference, image_id or None, "docker" if image_id else None)))
    return found
