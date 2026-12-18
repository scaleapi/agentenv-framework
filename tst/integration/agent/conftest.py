"""The CLIs the agents pin, installed once for the tests that run them: OpenCode's from its package-lock.json, Grok
Build's from the npm platform package its Dockerfile pins, Muse Code's from the build its Dockerfile pins."""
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
MUSE_DIR = Path(agent_env.__file__).parent / "agents" / "agents" / "muse-code"
_MUSE_BUILDS = {"x86_64": ("muse-x86-linux", "X64"), "aarch64": ("muse-aarch64-linux", "ARM64")}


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


def _dockerfile_arg(name: str, folder: Path = GROK_DIR) -> str:
    return re.search(rf"^ARG {name}=(\S+)$", (folder / "Dockerfile").read_text(), re.M).group(1)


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


@pytest.fixture(scope="session")
def muse_bin(tmp_path_factory) -> Path:
    """The CLI installed as the image installs it: Meta's static build its Dockerfile pins, checked against the sha256
    it pins."""
    build = _MUSE_BUILDS.get(platform.machine())
    assert platform.system() == "Linux" and build, "Muse Code ships its CLI for Linux x86_64 and arm64"
    file, cpu = build
    version, sha256 = _dockerfile_arg("MUSE_VERSION", MUSE_DIR), _dockerfile_arg(f"MUSE_SHA256_{cpu}", MUSE_DIR)
    url = f"https://lookaside.facebook.com/lookaside/muse/download/?channel=muse&version={version}&file={file}"
    binary = tmp_path_factory.mktemp("muse") / "muse"
    digest = hashlib.sha256()
    with urllib.request.urlopen(url, timeout=600) as answer, binary.open("wb") as out:
        while chunk := answer.read(1 << 20):
            digest.update(chunk)
            out.write(chunk)
    assert digest.hexdigest() == sha256, f"{url} doesn't match the pinned sha256"
    binary.chmod(0o755)
    return binary
