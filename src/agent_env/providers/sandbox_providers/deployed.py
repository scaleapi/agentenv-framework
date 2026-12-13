"""The deployments a run makes and doesn't keep in its context, as a judge deploys an agent of its own: each noted where
it succeeds (``A2AAgent.deploy``), so the run lists the sandbox it ran on beside those of the deployments its context
keeps (``agent_env.task.run_lock``). Only a ``recording`` block's context notes, so a deployment outside a run isn't
listed; one that fails is never noted."""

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


class Deployments:
    """The deployments a ``recording`` block's run noted, in the order each succeeded."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._noted: list[Deployed] = []

    def add(self, deployed: Deployed) -> None:
        with self._lock:
            self._noted.append(deployed)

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
