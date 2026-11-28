"""The OpenCode CLI the agent's package-lock.json pins, installed once for the tests that run it."""
import shutil
import subprocess
from pathlib import Path

import pytest

import agent_env

OPENCODE_DIR = Path(agent_env.__file__).parent / "agents" / "agents" / "opencode"


@pytest.fixture(scope="session")
def opencode_bin(tmp_path_factory) -> Path:
    """The CLI installed as the image installs it: npm ci from the lockfile, then opencode-ai's own postinstall."""
    npm, node = shutil.which("npm"), shutil.which("node")
    assert npm and node, "node and npm install the pinned OpenCode CLI"
    folder = tmp_path_factory.mktemp("opencode")
    for name in ("package.json", "package-lock.json"):
        shutil.copy(OPENCODE_DIR / name, folder / name)
    subprocess.run([npm, "ci", "--ignore-scripts", "--omit=dev", "--no-audit", "--no-fund", "--loglevel=error"],
                   cwd=folder, check=True, timeout=600)
    subprocess.run([node, "node_modules/opencode-ai/postinstall.mjs"], cwd=folder, check=True, timeout=120)
    return folder / "node_modules" / ".bin" / "opencode"
