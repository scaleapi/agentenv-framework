"""``StackLayout.teardown_script`` against a real Docker daemon: two teardowns of one slot run at once end its
containers, volumes, networks, dir and scratch files, and leave a slot whose name it prefixes whole. The script runs in a throwaway Docker CLI container that holds the
slots' dirs, so it never touches this machine's /app or /tmp. Needs Docker."""

import fcntl
import shutil
import subprocess
import tempfile
import uuid
from pathlib import Path

import pytest

from agent_env.providers.env_providers.stack_layout import StackLayout
from tst.util.capabilities import missing_capability_reason

pytestmark = [pytest.mark.integration, pytest.mark.int_test_slow]

BUSYBOX = "mirror.gcr.io/library/busybox:1.37"
DOCKER_CLI = "mirror.gcr.io/library/docker:28-cli"
COMPOSE = f"""services:
  web:
    image: {BUSYBOX}
    command: ["sleep", "3600"]
    volumes: ["data:/data", "/scratch"]
volumes:
  data: {{}}
"""
GONE, KEPT = StackLayout.for_slot(4), StackLayout.for_slot(43)


def _docker(*args: str) -> str:
    return subprocess.run(["docker", *args], check=True, capture_output=True, text=True).stdout


def _labelled(kind: str, layout: StackLayout) -> list[str]:
    listing = ["ps", "-aq"] if kind == "container" else [kind, "ls", "-q"]
    return _docker(*listing, "--filter", f"label=com.docker.compose.project={layout.compose_project}").split()


@pytest.fixture
def two_slots(tmp_path: Path):
    if shutil.which("docker") is None or subprocess.run(["docker", "info"], capture_output=True).returncode != 0:
        pytest.skip(missing_capability_reason("docker_daemon"))
    compose_file = tmp_path / "docker-compose.yml"
    compose_file.write_text(COMPOSE)
    with open(Path(tempfile.gettempdir()) / "agentenv-slot-teardown-test.lock", "a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        try:
            for layout in (GONE, KEPT):
                _docker("compose", "-p", layout.compose_project, "-f", str(compose_file), "up", "-d", "--quiet-pull")
            yield
        finally:
            for layout in (GONE, KEPT):
                subprocess.run(
                    ["docker", "compose", "-p", layout.compose_project, "-f", str(compose_file), "down", "-v"],
                    capture_output=True,
                )


def _run_two_teardowns_at_once_beside_both_slots_files() -> str:
    files = f"{GONE.app_dir} {KEPT.app_dir} {GONE.scratch_path('pgdata')} {KEPT.scratch_path('pgdata')} /tmp/s4x-other"
    script = "\n".join([
        f"mkdir -p {GONE.app_dir} {KEPT.app_dir} && touch {GONE.scratch_path('pgdata')} {KEPT.scratch_path('pgdata')} "
        "/tmp/s4x-other",
        f"( {GONE.teardown_script}\n) & ( {GONE.teardown_script}\n) & wait",
        f"for f in {files}; do [ -e $f ] && echo kept $f || echo gone $f; done",
    ])
    return _docker("run", "--rm", "--name", f"slot-teardown-{uuid.uuid4().hex[:8]}",
                   "-v", "/var/run/docker.sock:/var/run/docker.sock", DOCKER_CLI, "sh", "-c", script)


def test_two_teardowns_of_one_slot_at_once_end_its_stack_and_files_and_leave_a_slot_it_prefixes_whole(two_slots):
    kept_before = {kind: _labelled(kind, KEPT) for kind in ("container", "volume", "network")}
    assert all(kept_before.values()) and all(_labelled(kind, GONE) for kind in kept_before)

    report = _run_two_teardowns_at_once_beside_both_slots_files()

    assert {kind: _labelled(kind, GONE) for kind in kept_before} == {"container": [], "volume": [], "network": []}
    assert {kind: _labelled(kind, KEPT) for kind in kept_before} == kept_before
    assert report.split("\n")[:-1] == [
        f"gone {GONE.app_dir}", f"kept {KEPT.app_dir}", f"gone {GONE.scratch_path('pgdata')}",
        f"kept {KEPT.scratch_path('pgdata')}", "kept /tmp/s4x-other",
    ]
