"""What a run's deployments ran that its context doesn't keep, noted as they run, so the run's records list it beside the
deployments its context keeps (``agent_env.task.run_lock``): each deployment it keeps out of its context, as a judge's
own agent, noted where it succeeds (``A2AAgent.deploy``), and the images its sandboxes run, noted as each container
starts (``images.note_images``). Only a ``recording`` block's context notes, so nothing outside a run is noted, and a
deployment that fails is never noted itself; an image noted on a sandbox the run doesn't list is left out."""

from __future__ import annotations

import contextlib
import threading
from contextvars import ContextVar
from dataclasses import dataclass
from typing import Iterator, Optional


@dataclass(frozen=True)
class Deployed:
    """A deployment's sandbox: what was deployed, its ``kind`` (``agent``) and ``name``, and the sandbox it ran on."""

    kind: str
    name: str
    sandbox_id: str
    sandbox_type: Optional[str]


@dataclass(frozen=True)
class RanImage:
    """An image a sandbox ran: the ``reference`` it ran as, its ``digest`` and where that came from (``source``):
    ``docker``, the id the sandbox's Docker daemon gives the image its container runs; ``pinned``, the digest the
    reference it was run by names; ``modal``, the id of the image Modal built from its context; None, as ``digest``,
    when nothing names one, as a tag a provider runs by its name alone."""

    reference: str
    digest: Optional[str] = None
    source: Optional[str] = None


@dataclass(frozen=True)
class SandboxImage:
    """The image the container ``service`` ran on the sandbox ``sandbox_id``."""

    sandbox_id: str
    service: str
    image: RanImage


class Deployments:
    """The deployments and images a ``recording`` block's run noted, each in the order it was noted."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._noted: list[Deployed] = []
        self._images: list[SandboxImage] = []

    def add(self, deployed: Deployed) -> None:
        with self._lock:
            self._noted.append(deployed)

    def add_image(self, image: SandboxImage) -> None:
        with self._lock:
            self._images.append(image)

    @property
    def images(self) -> list[SandboxImage]:
        with self._lock:
            return list(self._images)

    def __iter__(self) -> Iterator[Deployed]:
        with self._lock:
            return iter(list(self._noted))


_RECORDING: ContextVar[Optional[Deployments]] = ContextVar("agentenv_run_deployments", default=None)


@contextlib.contextmanager
def recording() -> Iterator[Deployments]:
    """The deployments noted in the block, by its work and the tasks it starts."""
    deployments = Deployments()
    token = _RECORDING.set(deployments)
    try:
        yield deployments
    finally:
        _RECORDING.reset(token)


def deployed_on(kind: str, name: str, sandbox_id: str, sandbox_type: Optional[str]) -> None:
    """Note that the deployment of ``kind`` ``name`` succeeded on the sandbox ``sandbox_id``, in the block ``recording``
    lists, if any."""
    if (deployments := _RECORDING.get()) is not None:
        deployments.add(Deployed(kind, name, sandbox_id, sandbox_type))


def recording_active() -> bool:
    """Whether a ``recording`` block lists what's noted here, so a note that costs a call can be skipped outside one."""
    return _RECORDING.get() is not None


def ran_image(sandbox_id: str, service: str, image: RanImage) -> None:
    """Note that the container ``service`` ran ``image`` on the sandbox ``sandbox_id``, in the block ``recording``
    lists, if any."""
    if (deployments := _RECORDING.get()) is not None:
        deployments.add_image(SandboxImage(sandbox_id, service, image))
