"""A Mirage workspace presented through the :class:`VmSandbox` contract.

Mirage is a virtual terminal for agents: a bash-compatible shell over one virtual filesystem that mounts RAM, disk,
object stores and SaaS at prefixes. A Mirage daemon holds each workspace, and every call here goes to its HTTP API. A
command runs in the workspace's shell in a session of its own, so a ``cd`` or ``export`` doesn't outlive it, as with
``docker exec``. The shell has no users, so the ``sudo`` agent-env prefixes is dropped. A file reaches it through the
daemon's file calls, not a download inside it.
"""

from __future__ import annotations

import asyncio
import base64
import contextlib
import io
import logging
import shlex
import weakref
from typing import IO, Any

import httpx

from agent_env.config import get_config
from agent_env.providers.sandbox_providers.sandbox import NetworkPolicy, VmSandbox
from agent_env.providers.sandbox_providers.sandbox_provider import SANDBOX_MODE_VM, SandboxNotFoundError

logger = logging.getLogger(__name__)

DEFAULT_URL = "http://127.0.0.1:8765"
# What exec returns when the daemon's answer is lost; exec_script retries only this.
UNKNOWN_EXIT_CODE = -1
# The bytes one file call carries, base64 in its JSON body, which the daemon takes up to 4 MiB of.
FILE_PIECE_BYTES = 2 * 1024 * 1024
# A line's answer comes when it ends, which no time limit of the client's holds.
_TIMEOUT = httpx.Timeout(60.0, read=None)


class MirageError(RuntimeError):
    """A Mirage daemon call that failed, with the status and error code it answered."""

    def __init__(self, response: httpx.Response):
        self.status_code = response.status_code
        self.code, message = _error_of(response)
        super().__init__(f"Mirage {response.request.method} {response.request.url.path} answered "
                         f"{response.status_code} {self.code}: {message}")


class MirageUnreachable(RuntimeError):
    """No Mirage daemon answers at the provider's URL: a call that never reached one."""


def _error_of(response: httpx.Response) -> tuple[str, str]:
    """``(code, message)`` of the daemon's ``{"error": {"code": "...", "message": "..."}}`` answer."""
    try:
        body = response.json()
    except ValueError:
        return "unknown", response.text[:500]
    error = body.get("error") if isinstance(body, dict) else None
    if not isinstance(error, dict):
        return "unknown", str(body)[:500]
    return str(error.get("code", "unknown")), str(error.get("message", ""))


class MirageApi:
    """The Mirage daemon calls a sandbox makes, the same on the Python and the TypeScript daemon.

    The token comes from the provider's resolved config and is sent only to ``url``. ``transport`` is injectable so unit
    tests never open a connection."""

    def __init__(self, url: str = DEFAULT_URL, *, token: str | None = None,
                 transport: httpx.AsyncBaseTransport | None = None):
        self.url = url.rstrip("/")
        self._token = token
        self._transport = transport
        # One client per event loop: a client's connections belong to the loop that opened them, and the CLI runs
        # several loops in one process.
        self._clients: weakref.WeakKeyDictionary[asyncio.AbstractEventLoop, httpx.AsyncClient] = (
            weakref.WeakKeyDictionary())

    def _client(self) -> httpx.AsyncClient:
        loop = asyncio.get_running_loop()
        client = self._clients.get(loop)
        if client is None:
            headers = {"User-Agent": "agentenv-framework"}
            if self._token:
                headers["Authorization"] = f"Bearer {self._token}"
            client = self._clients[loop] = httpx.AsyncClient(base_url=self.url, transport=self._transport,
                                                             timeout=_TIMEOUT, headers=headers)
        return client

    async def close(self) -> None:
        client = self._clients.pop(asyncio.get_running_loop(), None)
        if client is not None:
            await client.aclose()

    async def _call(self, method: str, path: str, **kwargs: Any) -> httpx.Response:
        try:
            response = await self._client().request(method, path, **kwargs)
        except httpx.ConnectError as exc:
            raise MirageUnreachable(f"No Mirage daemon answers at {self.url}: {exc}") from exc
        if response.status_code >= 400:
            raise MirageError(response)
        return response

    async def health(self) -> dict[str, Any]:
        return (await self._call("GET", "/v1/health")).json()

    async def create_workspace(self, workspace_id: str, config: dict[str, Any]) -> dict[str, Any]:
        response = await self._call("POST", "/v1/workspaces", json={"id": workspace_id, "config": config})
        return response.json()

    async def get_workspace(self, workspace_id: str) -> dict[str, Any]:
        try:
            return (await self._call("GET", f"/v1/workspaces/{workspace_id}")).json()
        except MirageError as exc:
            if exc.status_code == 404:
                raise SandboxNotFoundError(f"Mirage workspace {workspace_id!r} was not found") from exc
            raise

    async def delete_workspace(self, workspace_id: str) -> None:
        """Delete a workspace; one that is already gone is not an error."""
        try:
            await self._call("DELETE", f"/v1/workspaces/{workspace_id}")
        except MirageError as exc:
            if exc.status_code != 404:
                raise
            logger.info("Mirage workspace %s was already gone at terminate", workspace_id)

    async def shell(self, workspace_id: str, line: str) -> tuple[int, bytes, bytes]:
        """Run ``line`` from ``/`` in a session of its own and return ``(exit, stdout, stderr)``. One whose answer is
        lost is exit -1: the daemon cancels a line whose caller is gone, so nothing of it runs on."""
        try:
            response = await self._client().post(f"/v1/workspaces/{workspace_id}/shell",
                                                 json={"command": line, "cwd": "/"})
        except httpx.TransportError as exc:
            return UNKNOWN_EXIT_CODE, b"", f"{type(exc).__name__}: {exc}".encode()
        if response.status_code == 404:
            raise SandboxNotFoundError(f"Mirage workspace {workspace_id!r} was not found")
        if response.status_code >= 400:
            raise MirageError(response)
        result = response.json()
        return result["exit_code"], result["stdout"].encode(), result["stderr"].encode()

    async def write(self, workspace_id: str, path: str, data: bytes, *, append: bool = False) -> None:
        call = "append" if append else "write"
        await self._call("POST", f"/v1/workspaces/{workspace_id}/vfs/{call}",
                         json={"path": path, "data": base64.b64encode(data).decode()})


class _BytesReader:
    """The small ``StreamReader`` subset consumed by ``Sandbox.exec_with_output``."""

    def __init__(self, value: bytes):
        self._value = value

    async def read(self) -> bytes:
        return self._value


class _CompletedProcess:
    """A finished line in the common process protocol."""

    def __init__(self, stdout: bytes, stderr: bytes, exit_code: int):
        self.stdout = _BytesReader(stdout)
        self.stderr = _BytesReader(stderr)
        self._exit_code = exit_code

    async def wait(self) -> int:
        return self._exit_code


class MirageSandbox(VmSandbox):
    """A workspace on a Mirage daemon; its client is its provider's, shared with the provider's other sandboxes."""

    type = "mirage"

    def __init__(self, api: MirageApi, workspace_id: str, *, network_policy: NetworkPolicy | None):
        self._api = api
        self.sandbox_id = workspace_id
        self.mode = SANDBOX_MODE_VM
        self.vnc_url = None
        self.tunnel_urls = {}
        self.network_policy = network_policy

    async def terminate(self) -> None:
        await self._api.delete_workspace(self.sandbox_id)

    async def exec(self, *command: str) -> _CompletedProcess:
        """Run argv as a line of the workspace's shell. A ``bash -c`` runs its script as the line itself."""
        argv = list(command[1:] if command[:1] == ("sudo",) else command)
        line = argv[2] if len(argv) == 3 and argv[:2] == ["bash", "-c"] else shlex.join(argv)
        exit_code, stdout, stderr = await self._api.shell(self.sandbox_id, line)
        return _CompletedProcess(stdout, stderr, exit_code)

    async def wait_for_vm(self) -> None:
        """A workspace answers once the daemon has made it."""
        await self._api.get_workspace(self.sandbox_id)

    async def setup_vm_for_gateway(self, exposed_ports: list[int] | None = None) -> None:
        await self.wait_for_vm()

    async def _download_object_to_vm(self, object_url: str, vm_path: str) -> None:
        """Read the object here and write it through the daemon's file calls, which need no egress from the
        workspace."""
        object_store = get_config().get_object_store_at(object_url)
        with contextlib.closing(await asyncio.to_thread(object_store.open, object_url)) as source:
            await self._upload(source, vm_path)

    async def _write_bytes_to_vm_path(self, data: bytes, vm_path: str) -> None:
        await self._upload(io.BytesIO(data), vm_path)

    async def _upload(self, source: IO[bytes], vm_path: str) -> None:
        """Write ``source`` to ``vm_path`` a piece per call: the first replaces the file, the rest append to it."""
        piece = await asyncio.to_thread(source.read, FILE_PIECE_BYTES)
        await self._api.write(self.sandbox_id, vm_path, piece)
        while piece := await asyncio.to_thread(source.read, FILE_PIECE_BYTES):
            await self._api.write(self.sandbox_id, vm_path, piece, append=True)
