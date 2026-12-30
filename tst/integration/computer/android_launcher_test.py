"""The QEMU launcher booting an android guest's hand-packed disk folder on this machine's Docker, as the local
provider runs it: the emulator headless under KVM, the services beside it started once Android has booted, with what
reaches the emulator and the computer's variables; a reset cold-booting it in the same container with the new
variables; and the emulator or a service exiting, with no reset asked for, stopping the computer non-zero. Each runs
as the host's user, as local runs it, and as root, as modal_vm does, the services then as nobody, on a state folder
only its owner can enter, as the provider makes it. Without KVM an android guest is refused at once. Needs Docker; all
but the refusal need /dev/kvm."""

import base64
import os
import subprocess
import time
from collections.abc import Callable, Iterator
from pathlib import Path

import pytest

from agent_env.providers.sandbox_providers.host_images import host_platform
from agent_env.providers.sandbox_providers.local_docker.disk import launcher
from tst.integration.computer.android_disk import STAND_IN_OUT, STAND_IN_PID, android_disk
from tst.util.capabilities import skip_without_kvm

pytestmark = [pytest.mark.integration, pytest.mark.int_test_slow]

PORT = 8000
BOOT_TIMEOUT_S = 600

#: The emulator these tests boot runs on amd64 alone.
AMD64 = pytest.mark.skipif(host_platform() != "linux/amd64", reason="the Android emulator runs on amd64 alone")


@pytest.fixture(scope="module")
def image() -> str:
    return launcher()


@pytest.fixture(scope="module")
def disk(image) -> Path:
    return android_disk(image)


@pytest.fixture(params=["host", "root"])
def computer(request, image, disk, tmp_path) -> Iterator[tuple[str, Path]]:
    """A running android computer's container and its state folder, its stand-in service started."""
    state = tmp_path / "state"
    state.mkdir(mode=0o700)
    user = ["--user", "0:0"] if request.param == "root" else ["--group-add", str(os.stat("/dev/kvm").st_gid)]
    container = _run(image, disk, state, "-d", "--device", "/dev/kvm", *user,
                     "-e", f"VM_ENV_GREETING={_b64('hello')}").stdout.strip()
    try:
        _wait_for(state / STAND_IN_OUT, container, lambda env: True)
        yield container, state
    finally:
        subprocess.run(["docker", "rm", "-f", container], capture_output=True)
        subprocess.run(["docker", "run", "--rm", "-v", f"{state}:/state", "--entrypoint", "sh", image, "-c",
                        "rm -rf /state/*"], capture_output=True)


@skip_without_kvm()
@AMD64
def test_services_start_once_android_has_booted_and_a_reset_cold_boots_it_with_the_new_variables(computer):
    container, state = computer
    first = _environment(state / STAND_IN_OUT)
    emulator = (state / "control" / "qemu.pid").read_text()
    linked = (state / "android" / "avd" / "config.ini").is_symlink()

    reset = subprocess.run(["docker", "exec", "-i", container, "/usr/local/bin/launch", "reset"],
                           input=f"VM_ENV_GREETING={_b64('again')}\n", text=True, capture_output=True, timeout=90)
    if reset.returncode:
        logs = subprocess.run(["docker", "logs", "--tail", "40", container], capture_output=True, text=True)
        pytest.fail(f"{reset.stderr}the launcher last wrote:\n{logs.stdout}{logs.stderr}")
    _wait_for(state / STAND_IN_OUT, container, lambda env: env.get("GREETING") == "again")
    second = _environment(state / STAND_IN_OUT)

    assert first["ANDROID_SERIAL"] == "emulator-5554" and first["AGENTENV_EMULATOR_GRPC"] == "127.0.0.1:8554"
    assert first["AGENTENV_EMULATOR_GRPC_TOKEN"] and first["MCP_PORT"] == str(PORT + 10000)
    assert first["ADB_SERVER_SOCKET"].startswith("localfilesystem:") and Path(first["AGENTENV_ADB"]).name == "adb"
    assert (first["GREETING"], second["GREETING"]) == ("hello", "again")
    assert (state / "control" / "qemu.pid").read_text() != emulator and not linked


@skip_without_kvm()
@AMD64
@pytest.mark.parametrize(("stopped", "said"), [
    # Killed outright: a SIGTERM has the emulator shut Android down first, which takes over a minute on a busy runner.
    ('kill -KILL "$(cat /var/lib/agentenv-vm/control/qemu.pid)"', "the emulator exited"),
    (f'kill -KILL "$(cat /var/lib/agentenv-vm/{STAND_IN_PID})"', "a service beside the emulator exited"),
])
def test_the_emulator_or_a_service_exiting_unasked_stops_the_computer_non_zero(computer, stopped, said):
    container, _ = computer

    subprocess.run(["docker", "exec", container, "sh", "-c", stopped], check=True)
    try:
        status = int(subprocess.run(["docker", "wait", container], capture_output=True, text=True, timeout=60).stdout)
    except subprocess.TimeoutExpired:
        logs = subprocess.run(["docker", "logs", "--tail", "40", container], capture_output=True, text=True)
        pytest.fail(f"the computer kept running 60 s after `{stopped}`; the launcher last wrote:\n{logs.stdout}{logs.stderr}")

    assert status != 0
    assert said in subprocess.run(["docker", "logs", container], capture_output=True, text=True).stderr


def test_an_android_guest_is_refused_at_once_without_kvm(image, tmp_path):
    disk, state = tmp_path / "disk", tmp_path / "state"
    disk.mkdir()
    state.mkdir()
    (disk / "guest").write_text("android")
    started = time.monotonic()

    done = _run(image, disk, state, "-e", "VM_ARCH=amd64", check=False)

    assert time.monotonic() - started < 30
    assert done.returncode == 3 and "an android guest needs KVM (there's no /dev/kvm)" in done.stderr


def _run(image: str, disk: Path, state: Path, *args: str, check: bool = True) -> subprocess.CompletedProcess[str]:
    return subprocess.run(["docker", "run", *(["--rm"] if "-d" not in args else []),
                           "--user", f"{os.getuid()}:{os.getgid()}", "-v", f"{disk}:/disk:ro",
                           "-v", f"{state}:/var/lib/agentenv-vm", "-e", f"VM_PORTS={PORT}", *args, image],
                          capture_output=True, text=True, check=check, timeout=120)


def _wait_for(path: Path, container: str, written: Callable[[dict[str, str]], bool]) -> None:
    """Wait for the stand-in to write ``path`` with an environment ``written`` takes, failing if the launcher stops."""
    deadline = time.monotonic() + BOOT_TIMEOUT_S
    while not (path.exists() and written(_environment(path))):
        running = subprocess.run(["docker", "inspect", "-f", "{{.State.Running}}", container],
                                 capture_output=True, text=True).stdout.strip()
        if running != "true" or time.monotonic() > deadline:
            logs = subprocess.run(["docker", "logs", "--tail", "30", container], capture_output=True, text=True)
            pytest.fail(f"no {path.name} (running: {running}); the launcher last wrote:\n{logs.stdout}{logs.stderr}")
        time.sleep(1)


def _environment(path: Path) -> dict[str, str]:
    return dict(line.split("=", 1) for line in path.read_text().splitlines() if "=" in line)


def _b64(value: str) -> str:
    return base64.b64encode(value.encode()).decode()
