"""The CLIs the agents pin, installed once for the tests that run them: OpenCode's from its package-lock.json, Grok
Build's from the npm platform package its Dockerfile pins."""
import base64
import hashlib
import platform
import re
import shutil
import subprocess
import urllib.request
from pathlib import Path

import brotli
import pytest

import agent_env

OPENCODE_DIR = Path(agent_env.__file__).parent / "agents" / "agents" / "opencode"
GROK_DIR = Path(agent_env.__file__).parent / "agents" / "agents" / "grok-build"
_GROK_CPUS = {"x86_64": "x64", "aarch64": "arm64"}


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


def _dockerfile_arg(name: str) -> str:
    return re.search(rf"^ARG {name}=(\S+)$", (GROK_DIR / "Dockerfile").read_text(), re.M).group(1)


@pytest.fixture(scope="session")
def grok_bin(tmp_path_factory) -> Path:
    """The CLI installed as the image installs it: the npm platform package its Dockerfile pins, checked against the
    integrity it pins, its brotli-compressed binary decompressed."""
    cpu = _GROK_CPUS.get(platform.machine())
    assert platform.system() == "Linux" and cpu, "Grok Build ships its CLI for Linux x86_64 and arm64"
    version, integrity = _dockerfile_arg("GROK_VERSION"), _dockerfile_arg(f"GROK_SHA512_{cpu.upper()}")
    url = f"https://registry.npmjs.org/@xai-official/grok-linux-{cpu}/-/grok-linux-{cpu}-{version}.tgz"
    folder = tmp_path_factory.mktemp("grok")
    with urllib.request.urlopen(url, timeout=300) as answer:
        package = answer.read()
    assert hashlib.sha512(package).digest() == base64.b64decode(integrity), f"{url} doesn't match the pinned integrity"
    (folder / "grok.tgz").write_bytes(package)
    subprocess.run(["tar", "-xzf", "grok.tgz", "package/bin/grok.br"], cwd=folder, check=True, timeout=120)
    binary = folder / "grok"
    binary.write_bytes(brotli.decompress((folder / "package" / "bin" / "grok.br").read_bytes()))
    binary.chmod(0o755)
    return binary
