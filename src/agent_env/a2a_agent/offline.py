"""agent-env's reach to an agent's atif/1 adapter with no task running: the agent's own image, deployed with no env and
no credentials, converts through its trajectory extension's ``convert``, and its sandbox is torn down after. agent-env
imports none of the agent's code, so an agent known only by its image converts like one whose folder is here."""
from __future__ import annotations

import base64
import copy
from collections.abc import AsyncIterator, Mapping, Sequence
from contextlib import asynccontextmanager
from dataclasses import dataclass
from typing import Any, TypeVar

import httpx
from agentenv_protocol.a2a_agent import TrajectoryFromAtifResponse, TrajectoryToAtifResponse
from agentenv_protocol.atif import FORMAT as ATIF_FORMAT

from .a2a_agent import A2AAgent, DeployedA2AAgent
from .object_transfer import TrajectoryFormats
from .protocol import extension_error_code

_Answer = TypeVar("_Answer", TrajectoryToAtifResponse, TrajectoryFromAtifResponse)

# Long enough for a long context's records and media, which travel inline both ways.
CONVERT_TIMEOUT_SECONDS = 600.0
# How much of an error answer that isn't the SDK's own form is quoted.
_ERROR_TEXT_CHARS = 500


class AdapterUnavailable(Exception):
    """The agent can't convert: it offers no atif/1 adapter, or its image's SDK predates ``convert``."""

    def __init__(self, agent_id: str, version: int | None, reason: str) -> None:
        super().__init__(f"agent {agent_id!r} v{version} can't convert through an atif/1 adapter: {reason}")
        self.agent_id, self.version, self.reason = agent_id, version, reason


class ConversionFailed(Exception):
    """The agent answered a conversion with an error: its code (``conversion_failed``, ``from_atif_unsupported``, a
    refused body) and message."""

    def __init__(self, agent_id: str, status: int, code: str | None, message: str) -> None:
        super().__init__(f"agent {agent_id!r} refused the conversion with HTTP {status}"
                         f"{f' {code}' if code else ''}: {message}")
        self.agent_id, self.status, self.code, self.message = agent_id, status, code, message


@dataclass(frozen=True)
class AtifConversion:
    """A context's recorded tasks as one atif/1 document, None when they wrote no step, with the media files the
    adapter stored, by path."""

    document: dict[str, Any] | None
    media: dict[str, bytes]
    schema_version: str
    profile_version: str
    adapter_version: str


@dataclass(frozen=True)
class NativeConversion:
    """A document back in the agent's native format: its log, and the files a session resumes from, by name, or None."""

    log: list[Any]
    session: dict[str, bytes] | None
    adapter_version: str


class OfflineAdapter:
    """A deployed agent's adapter, reached through its ``convert``; refuses an agent whose card offers neither. An
    answer the agent refused raises ConversionFailed; a call that never got one raises httpx's error, which a caller
    may retry."""

    def __init__(self, deployed: DeployedA2AAgent, *, timeout: float = CONVERT_TIMEOUT_SECONDS) -> None:
        extension = A2AAgent.find_extension(deployed.agent_card or {}, A2AAgent.EXT_TRAJECTORY)
        if ATIF_FORMAT not in TrajectoryFormats.of(extension).formats:
            raise AdapterUnavailable(deployed.agent_id, deployed.agent_version,
                                     f"its card offers no {ATIF_FORMAT}, so it has no adapter")
        method, path = A2AAgent.operation(extension, "convert")
        if method is None or path is None:
            raise AdapterUnavailable(deployed.agent_id, deployed.agent_version,
                                     "its card offers no trajectory/v1 convert: its image's "
                                     "agentenv-framework-protocol predates it")
        self.deployed = deployed
        self._url = deployed.a2a_url.rstrip("/") + path
        self._timeout = timeout

    async def to_atif(self, tasks: Sequence[Mapping[str, Any]], *,
                      trajectory_id: str | None = None) -> AtifConversion:
        """``tasks``, a context's from its first, each ``{turn, native, aux}`` as its atif/1 final read serves its
        ``turn_context`` and ``aux`` and its native read its events (``[]`` for a task whose native read finds none), as
        one document named ``trajectory_id``. The agent checks them, and refuses what isn't."""
        body: dict[str, Any] = {"tasks": list(tasks)}
        if trajectory_id is not None:
            body["trajectory_id"] = trajectory_id
        answer = _known(TrajectoryToAtifResponse, await self._convert(body))
        return AtifConversion(document=answer.trajectory,
                              media={path: base64.b64decode(data) for path, data in answer.media.items()},
                              schema_version=answer.schema_version, profile_version=answer.profile_version,
                              adapter_version=answer.adapter_version)

    async def from_atif(self, document: Mapping[str, Any]) -> NativeConversion:
        """An ATIF document, with or without agentenv's profile, back to the agent's native format."""
        answer = _known(TrajectoryFromAtifResponse, await self._convert({"document": dict(document)}))
        return NativeConversion(log=answer.log, adapter_version=answer.adapter_version,
                                session=None if answer.session is None else {
                                    name: base64.b64decode(data) for name, data in answer.session.items()})

    async def _convert(self, body: dict[str, Any]) -> Any:
        async with httpx.AsyncClient(timeout=self._timeout) as client:
            response = await client.post(self._url, json=body, headers=self.deployed.control_headers)
        if response.is_success:
            return response.json()
        try:
            message = response.json()["error"]["message"]
        except (ValueError, KeyError, TypeError):
            message = response.text[:_ERROR_TEXT_CHARS]
        raise ConversionFailed(self.deployed.agent_id, response.status_code, extension_error_code(response), message)


def _known(model: type[_Answer], answer: Any) -> _Answer:
    """``answer`` as ``model``, its fields this protocol doesn't know left out: an agent's image installs the newest
    protocol at or above its floor, which may answer with more."""
    fields = answer.items() if isinstance(answer, Mapping) else ()
    return model.model_validate({name: value for name, value in fields if name in model.model_fields})


@asynccontextmanager
async def offline_adapter(agent: A2AAgent, *, sandbox_type: str | None = None,
                          timeout: float = CONVERT_TIMEOUT_SECONDS) -> AsyncIterator[OfflineAdapter]:
    """``agent``'s adapter: its image, the version ``agent`` is, deployed on a sandbox of its own with no env and no
    credentials, torn down when the block ends, however it ends. A caller with the agent already deployed builds
    ``OfflineAdapter`` on it instead."""
    # A deploy keeps its sandbox on the agent, so each block deploys a copy: blocks on one agent can't cross.
    agent = copy.copy(agent)
    try:
        deployed = await agent.deploy(sandbox_type=sandbox_type, credentials=False)
        yield OfflineAdapter(deployed, timeout=timeout)
    finally:
        await agent.close()
