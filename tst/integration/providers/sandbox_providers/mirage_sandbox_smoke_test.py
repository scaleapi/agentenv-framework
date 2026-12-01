"""Mirage workspace sandbox smoke test.

Runs when a Mirage daemon answers at the ``mirage`` provider's ``url`` (``[sandbox.providers.mirage.config]``, or
``http://127.0.0.1:8765``), the ``remote_sandbox`` capability, and skips with the declared reason otherwise. Start one
as the provider's README says, with ``python -m pip install mirage-ai`` in a venv of its own.
"""

from __future__ import annotations

import asyncio
import hashlib
import os

import pytest
import pytest_asyncio

from agent_env.providers.sandbox_providers.sandbox import NetworkMode, NetworkPolicy, read_vm_file
from agent_env.providers.sandbox_providers.sandbox_provider import SandboxNotFoundError, build_sandbox_provider
from tst.util.capabilities import skip_without_remote_sandbox

pytestmark = [
    pytest.mark.integration,
    pytest.mark.int_test_slow,
    pytest.mark.asyncio,
    skip_without_remote_sandbox("mirage"),
]


@pytest.fixture(scope="module")
def mirage_provider():
    return build_sandbox_provider("mirage")


@pytest_asyncio.fixture(scope="module")
async def mirage_sandbox(mirage_provider):
    """One workspace, always deleted after the module."""
    sandbox = await mirage_provider.create_vm(memory=512)
    try:
        yield sandbox
    finally:
        await sandbox.terminate()


async def test_mirage_sandbox_commands_files_and_reconnect(mirage_provider, mirage_sandbox, tmp_path):
    """Lines as a VM runs them, a file in and out larger than one file call, output no cap cuts, and reconnect."""
    assert (mirage_sandbox.type, mirage_sandbox.mode, mirage_sandbox.tunnel_urls) == ("mirage", "vm", {})

    assert await mirage_sandbox.exec_with_output("sudo", "bash", "-c", "cd /tmp && pwd; exit 3") == (3, "/tmp\n", "")
    assert (await mirage_sandbox.exec_script("pwd")).strip() == "/"

    payload = os.urandom(5 * 1024 * 1024 + 17)
    await mirage_sandbox.write_host_file(payload, "/opt/smoke/payload.bin")
    digest = await mirage_sandbox.exec_script("sha256sum /opt/smoke/payload.bin")
    assert digest.split()[0] == hashlib.sha256(payload).hexdigest()
    await read_vm_file(mirage_sandbox, "/opt/smoke/payload.bin", str(tmp_path / "payload.bin"))
    assert (tmp_path / "payload.bin").read_bytes() == payload

    assert (await mirage_sandbox.exec_script("seq 5000 | tee /opt/smoke/lines >/dev/null; cat /opt/smoke/lines | tail -n 1"
                                             )).strip() == "5000"
    assert len((await mirage_sandbox.exec_script("cat /opt/smoke/lines")).splitlines()) == 5000
    long_script = "printf '%s' " + "y" * 20000 + " | wc -c"
    assert (await mirage_sandbox.exec_script(long_script)).strip() == "20000"

    reconnected = await build_sandbox_provider("mirage").get_sandbox(mirage_sandbox.sandbox_id)
    assert (reconnected.sandbox_id, reconnected.tunnel_urls) == (mirage_sandbox.sandbox_id, {})
    assert (await reconnected.exec_script("cat /opt/smoke/lines | wc -l")).strip() == "5000"


async def test_mirage_concurrent_lines_each_get_their_own_answer(mirage_sandbox):
    results = await asyncio.wait_for(
        asyncio.gather(*(mirage_sandbox.exec_with_output("bash", "-c", f"cd /tmp; echo {i}") for i in range(6))), 60,
    )
    assert [(code, out.strip()) for code, out, _ in results] == [(0, str(i)) for i in range(6)]


async def test_mirage_allowlisted_sandbox_reaches_its_hosts_and_nothing_else(mirage_provider):
    """An allowlisted workspace reaches an allowed host and nothing else; terminate twice, then it is gone."""
    policy = NetworkPolicy(mode=NetworkMode.ALLOWLIST, allow_hosts=("example.com",))
    sandbox = await mirage_provider.create_vm(network_policy=policy)
    try:
        async def fetch(url: str) -> int:
            return (await sandbox.exec_with_output("curl", "-fsS", "-o", "/dev/null", "--max-time", "15", url))[0]

        assert await fetch("https://example.com") == 0
        assert await fetch("https://www.wikipedia.org") != 0
        assert sandbox.network_policy.restricts_egress
    finally:
        await sandbox.terminate()
    await sandbox.terminate()
    with pytest.raises(SandboxNotFoundError):
        await mirage_provider.get_sandbox(sandbox.sandbox_id)
