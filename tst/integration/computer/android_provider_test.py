"""An android guest's hand-packed disk, as an image, booted through a provider's disk link as a computer env's deploy
boots one: on this machine's Docker with KVM, its disk folder mounted or copied into the launcher; and on a Modal VM
sandbox, its layers exported once, compressed, carried there and expanded by the launcher. Its services start with the
computer's variables once Android has booted, and a reset in place boots it afresh with new ones. Needs Docker; local
needs an amd64 machine with /dev/kvm, modal_vm Modal credentials."""

import asyncio
import subprocess
import time
from collections.abc import AsyncIterator, Callable

import pytest

from agent_env.env.envs.computer.utils import boot
from agent_env.providers.sandbox_providers.host_images import host_platform
from agent_env.providers.sandbox_providers.local_docker.disk import launcher
from agent_env.providers.sandbox_providers.local_docker.provider import LocalSandbox, LocalSandboxProvider
from agent_env.providers.sandbox_providers.modal_vm_sandbox import ModalVmSandboxProvider
from agent_env.providers.sandbox_providers.sandbox import Sandbox
from tst.integration.computer.android_disk import STAND_IN_OUT, android_disk_image
from tst.util.capabilities import skip_without_kvm, skip_without_remote_sandbox

pytestmark = [pytest.mark.integration, pytest.mark.int_test_slow]

PORT = 8000
SANDBOX_LIFETIME_S = 1800
STAND_IN_WAIT_READY_TIMEOUTS = 2
STATE = "/var/lib/agentenv-vm"
#: The emulator runs on amd64 alone, so this machine's Docker boots it only there.
AMD64 = pytest.mark.skipif(host_platform() != "linux/amd64", reason="the Android emulator runs on amd64 alone")


@pytest.fixture(scope="module")
def image() -> str:
    return android_disk_image(launcher())


@pytest.mark.asyncio
@pytest.mark.parametrize("provider", [
    pytest.param(LocalSandboxProvider, marks=[skip_without_kvm(), AMD64], id="local"),
    pytest.param(ModalVmSandboxProvider, marks=skip_without_remote_sandbox("modal_vm"), id="modal_vm"),
])
async def test_an_android_disk_boots_through_the_providers_disk_link_and_resets_in_place_with_new_variables(image,
                                                                                                            provider):
    sandbox_provider = provider()
    cpu, memory = boot.entry_for(boot.DISK_SIZES, "android")
    sandbox = await sandbox_provider.create_vm(image=image, env={"GREETING": "hello"}, exposed_ports=[PORT], cpu=cpu,
                                               memory=memory, timeout=SANDBOX_LIFETIME_S)
    try:
        first = await _stand_in(sandbox, lambda env: True)
        await sandbox_provider.reset_vm(sandbox, image=image, env={"GREETING": "again"})
        second = await _stand_in(sandbox, lambda env: env.get("GREETING") == "again")
    finally:
        await boot.discard(sandbox)

    assert first["GREETING"] == "hello" and second["GREETING"] == "again"
    assert first["ANDROID_SERIAL"] == "emulator-5554" and first["AGENTENV_EMULATOR_GRPC_TOKEN"]
    assert first["MCP_PORT"] == str(PORT + 10000) and PORT in sandbox.tunnel_urls


async def _stand_in(sandbox: Sandbox, written: Callable[[dict[str, str]], bool]) -> dict[str, str]:
    """The environment the stand-in service wrote once Android booted, once ``written`` takes it; failing if the
    sandbox stops first or Android isn't up within an android computer's ready timeout."""
    deadline = time.monotonic() + boot.ready_timeout([], "android") * STAND_IN_WAIT_READY_TIMEOUTS
    while time.monotonic() < deadline:
        if (text := await _read(sandbox, f"{STATE}/{STAND_IN_OUT}")) is not None:
            env = dict(line.split("=", 1) for line in text.splitlines() if "=" in line)
            if written(env):
                return env
        if (status := await sandbox.exit_status()) is not None:
            pytest.fail(f"the android computer's sandbox stopped ({status}) before its stand-in started")
        await asyncio.sleep(2)
    pytest.fail("the android computer's stand-in didn't start in time")


async def _read(sandbox: Sandbox, path: str) -> str | None:
    """``path`` in the launcher's container, None while it's missing: through Docker for a local sandbox, whose exec
    runs on this machine, else the sandbox's own exec."""
    if isinstance(sandbox, LocalSandbox):
        done = await asyncio.to_thread(subprocess.run, ["docker", "exec", sandbox.container_name, "cat", path],
                                       capture_output=True, text=True)
        return done.stdout if done.returncode == 0 else None
    code, out, _ = await sandbox._exec_with_stdin(f"cat {path}", _nothing())
    return out if code == 0 else None


async def _nothing() -> AsyncIterator[bytes]:
    return
    yield
