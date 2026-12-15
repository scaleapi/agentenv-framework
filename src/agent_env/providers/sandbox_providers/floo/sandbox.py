"""One Floo sandbox, as agent-env's handle on it.

A Floo sandbox is a container-mode backend: the image boots in an isolated
micro-VM and the configured command is its main process. There is no Docker
daemon for agent-env to drive, so this is a ``Sandbox``, not a ``VmSandbox``.
"""

from __future__ import annotations

import asyncio
import base64
import contextlib
import shlex
from typing import Any, AsyncIterator

import httpx

from agent_env.config import get_config
from agent_env.providers.sandbox_providers.sandbox import NetworkPolicy, Sandbox
from agent_env.providers.sandbox_providers.sandbox_provider import SANDBOX_MODE_CONTAINER

# Raw bytes per exec-stdin write; base64 inflates them by a third. Keep
# non-final chunks divisible by 3 so concatenated base64 has padding only
# at EOF, as the Modal provider does for the same write path.
_STDIN_CHUNK_BYTES = 8 * 1024 * 1024 - ((8 * 1024 * 1024) % 3)


class _StreamAdapter:
    def __init__(self, stream: Any):
        self._stream = stream

    async def read(self) -> bytes:
        return await self._stream.read.aio()

    async def __aiter__(self):
        async for chunk in self._stream:
            yield chunk


class _ProcessAdapter:
    def __init__(self, process: Any):
        self._process = process
        self.stdout = _StreamAdapter(process.stdout)
        self.stderr = _StreamAdapter(process.stderr)

    async def wait(self) -> int:
        return await self._process.wait.aio()


class FlooSandbox(Sandbox):
    type = "floo"
    mode = SANDBOX_MODE_CONTAINER
    vnc_url = None

    def __init__(
        self,
        sb: Any,
        tunnel_urls: dict[int, str],
        network_policy: NetworkPolicy | None = None,
        *,
        not_found_error: type[BaseException] | None = None,
    ):
        self._sb = sb
        self.sandbox_id = sb.object_id
        self.tunnel_urls = tunnel_urls
        self.network_policy = network_policy
        self._not_found_error = not_found_error

    async def terminate(self) -> None:
        """End the sandbox; one that is already gone is not an error."""
        try:
            await self._sb.terminate.aio()
        except Exception as exc:
            if self._not_found_error is None or not isinstance(exc, self._not_found_error):
                raise

    async def exit_status(self) -> int | None:
        return await self._sb.poll.aio()

    async def exec(self, *command: str):
        process = await self._sb.exec.aio(*command, text=False)
        return _ProcessAdapter(process)

    async def write_file_from_text(self, content: str, destination_path: str) -> None:
        await self._sb.filesystem.write_text.aio(content, destination_path)

    async def _write_stream_via_exec(
        self, stream: AsyncIterator[bytes], destination_path: str
    ) -> None:
        # The filesystem API replaces a whole file in one call, so a streamed
        # object or URL goes through `base64 -d` over exec stdin instead, as
        # on Modal. The image needs `sh` and `base64` for this path.
        parent = "/".join(destination_path.split("/")[:-1])
        mkdir = f"mkdir -p {shlex.quote(parent)} && " if parent else ""
        cmd = f"{mkdir}base64 -d > {shlex.quote(destination_path)}"
        proc = await self._sb.exec.aio("sh", "-c", cmd, text=False)
        buf = bytearray()
        async for chunk in stream:
            buf.extend(chunk)
            while len(buf) >= _STDIN_CHUNK_BYTES:
                proc.stdin.write(base64.b64encode(bytes(buf[:_STDIN_CHUNK_BYTES])))
                del buf[:_STDIN_CHUNK_BYTES]
                await proc.stdin.drain.aio()
        if buf:
            proc.stdin.write(base64.b64encode(bytes(buf)))
            await proc.stdin.drain.aio()
        proc.stdin.write_eof()
        await proc.stdin.drain.aio()
        rc = await proc.wait.aio()
        if rc != 0:
            stderr = await proc.stderr.read.aio()
            raise RuntimeError(f"write to {destination_path} failed (exit={rc}): {stderr!r}")

    async def write_file_from_object(self, object_url: str, destination_path: str) -> None:
        body = await asyncio.to_thread(get_config().get_object_store_at(object_url).open, object_url)
        with contextlib.closing(body):

            async def _aiter() -> AsyncIterator[bytes]:
                while chunk := await asyncio.to_thread(body.read, _STDIN_CHUNK_BYTES):
                    yield chunk

            await self._write_stream_via_exec(_aiter(), destination_path)

    async def write_file_from_url(self, url: str, destination_path: str) -> None:
        async with httpx.AsyncClient(follow_redirects=True, timeout=120) as client:
            async with client.stream("GET", url) as response:
                response.raise_for_status()
                await self._write_stream_via_exec(
                    response.aiter_bytes(_STDIN_CHUNK_BYTES), destination_path
                )
