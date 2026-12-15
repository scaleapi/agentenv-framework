"""Floo sandbox smoke test.

Runs when the resolved config can build the ``floo`` sandbox provider (the
``floo`` extra and ``[sandbox.providers.floo.config]`` with ``api_key`` and a
``command`` that serves HTTP on the exposed port from the image below), the
``remote_sandbox`` capability, and skips with the declared reason otherwise.
The test never reads or prints the API key.
"""

from __future__ import annotations

import asyncio

import httpx
import pytest

from agent_env.providers.sandbox_providers.sandbox import NetworkPolicy
from agent_env.providers.sandbox_providers.sandbox_provider import (
    SandboxNotFoundError,
    build_sandbox_provider,
)
from tst.util.capabilities import skip_without_remote_sandbox

_PORT = 8080
_IMAGE = "public.ecr.aws/docker/library/python:3.12-slim"

pytestmark = [
    pytest.mark.integration,
    pytest.mark.int_test_slow,
    pytest.mark.asyncio,
    skip_without_remote_sandbox("floo"),
]


async def _wait_for_200(url: str) -> None:
    async with httpx.AsyncClient(timeout=10) as client:
        for _ in range(60):
            try:
                if (await client.get(url)).status_code == 200:
                    return
            except httpx.HTTPError:
                pass
            await asyncio.sleep(2)
    pytest.fail(f"{url} never answered 200")


async def test_floo_sandbox_port_exec_files_and_reconnect():
    """A public port end to end, exec, a file write, reconnect, then terminate twice.

    The configured ``command`` must serve HTTP on ``_PORT`` from ``_IMAGE``
    (for example ``["python", "-m", "http.server", "8080"]``).
    """
    provider = build_sandbox_provider("floo")
    sandbox = await provider.create_sandbox(
        image_name=_IMAGE, port=_PORT, env={}, cpu=1, memory=512, disk_size_gb=4, timeout=900
    )
    try:
        assert (sandbox.type, sandbox.mode) == ("floo", "container")
        assert sandbox.network_policy == NetworkPolicy()
        await _wait_for_200(sandbox.tunnel_urls[_PORT])
        assert (await sandbox.exec_with_output("true"))[0] == 0
        await sandbox.write_file_from_text("hello", "/tmp/hello.txt")
        assert (await sandbox.exec_with_output("cat", "/tmp/hello.txt"))[1] == "hello"

        reconnected = await build_sandbox_provider("floo").get_sandbox(sandbox.sandbox_id)
        assert reconnected.tunnel_urls == sandbox.tunnel_urls
        assert reconnected.network_policy == NetworkPolicy()
    finally:
        await sandbox.terminate()
    await sandbox.terminate()
    with pytest.raises(SandboxNotFoundError):
        await provider.get_sandbox(sandbox.sandbox_id)
