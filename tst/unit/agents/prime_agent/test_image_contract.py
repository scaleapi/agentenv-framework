"""The agent's folder is its build context: the Dockerfile copies only its own files and those its
``shared_sources.toml`` takes from agent-env's sources, fetches Prime Intellect's release tarball and uv pinned by
version and sha256, builds the CLI's Python kernel with the CLI's own install step, keeps TLS checks on, and installs
the protocol at or above its floor, which a release doesn't pin; install.sh brings the same builds, checked the same
way, onto a glibc target only."""

from __future__ import annotations

import ast
import hashlib
import re
import subprocess
import sys
import tomllib

import pytest

from tst.unit.agents.prime_agent.agent import AGENT_DIR, prime_agent_atif, prime_bridge

DOCKERFILE = (AGENT_DIR / "Dockerfile").read_text()
INSTALL_SH = (AGENT_DIR / "install.sh").read_text()
SOURCES = AGENT_DIR.parents[2]
SHARED = tomllib.loads((AGENT_DIR / "shared_sources.toml").read_text())
PIN = ("PRIME_AGENT_VERSION", "PRIME_AGENT_SHA256_X64", "PRIME_AGENT_SHA256_ARM64", "UV_VERSION", "UV_SHA256_X64",
       "UV_SHA256_ARM64")
RELEASES = "https://github.com/PrimeIntellect-ai/prime-agent/releases/download/v"
UV_RELEASES = "https://github.com/astral-sh/uv/releases/download/"

# Harbor bundles pin the same versions (agentenvhub-sdk's _DOC_TOOL_PACKAGES), so a task's documents read alike in both.
DOC_LIBS = ["openpyxl==3.1.5", "pypdf==6.21.3", "python-docx==1.2.0", "python-pptx==1.0.2"]
REQUIREMENTS = ["agentenv-framework-protocol[agent]>=0.1.709", "jsonschema>=4.18,<5", "aiohttp>=3.9,<4", "certifi"]
# What the protocol's agent extra brings, which the agent's modules import without requiring it themselves.
FROM_THE_PROTOCOL = {"a2a", "agentenv_protocol", "httpx", "pydantic", "starlette"}


def _copied() -> list[str]:
    return [name for line in re.findall(r"^COPY (?!--from=)(.+) \S+$", DOCKERFILE, re.MULTILINE)
            for name in line.split()]


def _source(name: str):
    """Where the build context's ``name`` comes from: the folder, or a folder shared_sources.toml takes from agent-env's
    own sources at that name."""
    first, _, rest = name.partition("/")
    return SOURCES / SHARED[first] / rest if first in SHARED else AGENT_DIR / name


def _in_context(name: str) -> bool:
    path = _source(name)
    return path.is_dir() if name.endswith("/") else path.is_file()


def _args() -> dict[str, str]:
    return dict(re.findall(r"^ARG (\w+)=(\S+)$", DOCKERFILE, re.MULTILINE))


def test_every_file_the_image_copies_is_in_the_folder():
    copied = _copied()

    assert copied and all(_in_context(name) for name in copied), [name for name in copied if not _in_context(name)]
    # install.sh and run.sh are install/v1's; a build context pruned to what the Dockerfile reads keeps them so.
    assert {"a2a_server.py", "prime_bridge.py", "prime_kit.py", "prime_agent_atif.py", "entrypoint.sh", "install.sh",
            "run.sh", "requirements.txt", "model-requirements.txt"} <= set(copied)


def _imported(path) -> set[str]:
    names = set()
    for node in ast.walk(ast.parse(path.read_text())):
        if isinstance(node, ast.Import):
            names |= {alias.name.split(".")[0] for alias in node.names}
        elif isinstance(node, ast.ImportFrom) and node.module:
            names.add(node.module.split(".")[0])
    return names


def _needed() -> set[str]:
    """The build context's names of the modules the server imports, its own and those it imports in turn."""
    shared = {path.stem: f"{name}/{path.name}" for name, source in SHARED.items()
              for path in (SOURCES / source).glob("*.py")}
    modules = {**shared, **{path.stem: path.name for path in AGENT_DIR.glob("*.py")}}
    needed, pending = set(), ["a2a_server"]
    while pending:
        if (name := modules[pending.pop()]) not in needed:
            needed.add(name)
            pending += _imported(_source(name)) & set(modules)
    return needed


def test_the_image_and_an_install_carry_every_module_the_server_imports():
    """The folder's own modules and those the build context takes from agent-env's sources, the egress rule, the clock
    page's format, the model relay and the session logs' follower among them, each by its name in the context."""
    needed = _needed()
    installed = set(re.search(r'^AGENT_FILES="([^"]+)"$', INSTALL_SH, re.MULTILINE).group(1).split())

    assert {"agent_clock/agent_egress.py", "clock/clockpage.py", "model_relay/model_relay.py",
            "tail_follow/tail_follow.py", "prime_bridge.py", "prime_kit.py", "prime_agent_atif.py"} <= needed
    assert needed <= set(_copied()) and needed <= installed, (needed, installed)


def test_the_requirements_are_the_protocol_floor_and_the_bridges_relays_and_installs_own():
    requirements = [line for line in (AGENT_DIR / "requirements.txt").read_text().splitlines()
                    if line and not line.startswith("#")]

    assert requirements == REQUIREMENTS


def test_every_package_the_agents_modules_import_is_a_requirement_and_every_requirement_is_used():
    """The protocol's agent extra brings what the server is built on; any other package a module imports is one the
    agent requires, and none it requires goes unimported but certifi, whose bundle an install trusts."""
    local = {path.rsplit("/", 1)[-1].removesuffix(".py") for path in _needed()}
    packages = {name for path in _needed() for name in _imported(_source(path))
                if name not in sys.stdlib_module_names and name not in local}

    assert packages - FROM_THE_PROTOCOL == {"jsonschema", "aiohttp"} and "agentenv_protocol" in packages, packages


def test_the_models_kernel_gets_the_document_libraries_and_the_server_its_requirements():
    packages = [line for line in (AGENT_DIR / "model-requirements.txt").read_text().splitlines()
                if line and not line.startswith("#")]

    assert packages == DOC_LIBS
    assert "COPY requirements.txt model-requirements.txt ./" in DOCKERFILE
    assert "RUN pip install --no-cache-dir -r requirements.txt -r model-requirements.txt" in DOCKERFILE
    assert "--python /opt/prime-kernel/venv/bin/python -r model-requirements.txt" in DOCKERFILE
    assert "--python kernel/venv/bin/python -r app/model-requirements.txt" in INSTALL_SH
    assert re.search(r"^RUN apt-get update && apt-get install .* poppler-utils ripgrep", DOCKERFILE, re.MULTILINE)


def test_the_cli_and_uv_are_their_releases_pinned_by_version_and_sha256_for_the_image_and_an_install():
    args = _args()

    assert re.fullmatch(r"\d+\.\d+\.\d+", args["PRIME_AGENT_VERSION"]) and re.fullmatch(r"\d+\.\d+\.\d+",
                                                                                         args["UV_VERSION"])
    assert all(re.fullmatch(r"[0-9a-f]{64}", args[name]) for name in PIN if "SHA256" in name)
    assert len({args[name] for name in PIN if "SHA256" in name}) == 4
    assert f'"{RELEASES}$PRIME_AGENT_VERSION/$archive"' in DOCKERFILE
    assert f'"{UV_RELEASES}$UV_VERSION/$uv_archive"' in DOCKERFILE
    assert 'echo "$sha256  /tmp/$archive" | sha256sum -c -' in DOCKERFILE
    assert 'echo "$uv_sha256  /tmp/$uv_archive" | sha256sum -c -' in DOCKERFILE
    assert re.findall(r"^COPY --from=prime (.+)$", DOCKERFILE, re.MULTILINE) == [
        "/out/prime-agent /opt/prime-agent", "/out/uv /usr/local/bin/uv"]
    # install.sh reads the pins from the Dockerfile, so the two can't drift apart.
    assert f'"{RELEASES}$PRIME_AGENT_VERSION/$prime_archive"' in INSTALL_SH
    assert f'"{UV_RELEASES}$UV_VERSION/$uv_archive"' in INSTALL_SH
    assert 'checked "$stage/$prime_archive" "$prime_sha256"' in INSTALL_SH
    assert 'checked "$stage/$uv_archive" "$uv_sha256"' in INSTALL_SH
    for name in PIN:
        assert f"dockerfile_arg {name}" in INSTALL_SH
        assert args[name] not in INSTALL_SH


def test_the_pinned_cli_is_the_one_the_skills_catalog_and_adapter_were_checked_against():
    pinned = _args()["PRIME_AGENT_VERSION"]

    assert prime_bridge.TOOLS_CLI_VERSION == pinned, (
        "the CLI version changed: record the skills the new release bundles (its tarball's skills/*/SKILL.md) in "
        "PrimeTool and its INTELLECT-4 catalog entry in INTELLECT_4, check the adapter against its session log, then "
        "move TOOLS_CLI_VERSION and TESTED_WITH")
    assert prime_agent_atif.TESTED_WITH[-1] == pinned
    assert len(prime_bridge.PRIME_TOOLS) == 17 and "websearch" in prime_bridge.PRIME_TOOLS


def test_the_image_and_an_install_take_the_same_build_for_each_cpu():
    image = {cpu: (prime, uv, arg) for cpu, prime, uv, arg in re.findall(
        r"\b(x86_64|aarch64)\) cpu=(\w+) uv_cpu=(\w+) sha256=\$(PRIME_AGENT_SHA256_\w+) ", DOCKERFILE)}
    install = {cpu: (prime, uv, arg) for cpu, prime, uv, arg in re.findall(
        r"^  (x86_64|aarch64)\|\w+\) prime_cpu=(\w+) uv_cpu=(\w+)\n\s+prime_sha256=\$\(dockerfile_arg "
        r"(PRIME_AGENT_SHA256_\w+)\)", INSTALL_SH, re.MULTILINE)}

    assert image == install == {"x86_64": ("x64", "x86_64", "PRIME_AGENT_SHA256_X64"),
                                "aarch64": ("arm64", "aarch64", "PRIME_AGENT_SHA256_ARM64")}


def test_neither_runs_prime_intellects_installer_which_is_piped_into_a_shell():
    for text in (DOCKERFILE, INSTALL_SH):
        assert "install.sh |" not in text and "install-rust.sh" not in text
        assert not re.search(r"\|\s*(ba)?sh\b", text)


def _install_function(name: str) -> str:
    """install.sh's shell function ``name``, written on one line or closed by a line of its own."""
    return re.search(rf"^{name}\(\) \{{[^\n]*\}}$|^{name}\(\) \{{.*?^\}}$", INSTALL_SH, re.MULTILINE | re.DOTALL).group(0)


def test_an_install_takes_the_build_its_sha256_names_and_refuses_any_other(tmp_path):
    functions = "\n".join(_install_function(name) for name in ("sha256", "checked"))
    build = tmp_path / "prime-agent.tar.gz"
    build.write_bytes(b"the build Prime Intellect published")
    published = hashlib.sha256(build.read_bytes()).hexdigest()

    def check() -> subprocess.CompletedProcess:
        return subprocess.run(["bash", "-c", f'{functions}\nchecked "$1" "$2"', "-", str(build), published],
                              capture_output=True, text=True, timeout=30)

    assert check().returncode == 0
    build.write_bytes(b"another build")
    refused = check()
    assert refused.returncode == 1 and "doesn't match its published checksum" in refused.stderr


_LIBC_CHECK = re.search(r"^glibc=\$\(on .*?^fi\nif .*?^fi$", INSTALL_SH, re.MULTILINE | re.DOTALL).group(0)


@pytest.mark.parametrize(("getconf", "musl", "refusal"), [
    ("glibc 2.36", "", None),
    ("glibc 2.35", "", None),
    ("glibc 2.31", "", "the target's glibc is 2.31: Prime Agent's Linux builds need glibc 2.35 or newer"),
    ("", "1", "musl libc is not supported: Prime Agent's Linux builds are glibc binaries (glibc 2.35 or newer)"),
    ("", "", "the target's C library isn't glibc"),
], ids=["newer", "the-floor", "older", "musl", "another-libc"])
def test_an_install_goes_on_only_onto_glibc_at_or_above_the_clis_floor(getconf, musl, refusal):
    """Before it fetches anything: Prime's Linux builds are glibc binaries, which an Alpine target can't run."""
    target = 'on() { case $1 in getconf*) [ -z "$GETCONF" ] || echo "$GETCONF" ;; *) [ -n "$MUSL" ] ;; esac; }'
    script = f"set -euo pipefail\nGLIBC_FLOOR=2.35\n{target}\n{_LIBC_CHECK}\necho went-on"
    done = subprocess.run(["bash", "-c", script], capture_output=True, text=True, timeout=30,
                          env={"PATH": "/usr/bin:/bin", "GETCONF": getconf, "MUSL": musl})

    if refusal is None:
        assert done.returncode == 0 and done.stdout.strip() == "went-on", done.stderr
    else:
        assert done.returncode == 1 and refusal in done.stderr and "went-on" not in done.stdout


def test_tls_checks_stay_on():
    for name in ("Dockerfile", "entrypoint.sh", "start-agent", "install.sh", "run.sh", "prime_bridge.py",
                 "prime_kit.py", "a2a_server.py"):
        text = (AGENT_DIR / name).read_text()
        assert "verify=False" not in text and "ssl=False" not in text and "CERT_NONE" not in text, name
    for text in (DOCKERFILE, INSTALL_SH):
        assert not re.search(r"curl [^|;\n]*(-k\b|--insecure)", text)
    assert DOCKERFILE.count("curl -fsSL --proto '=https' --tlsv1.2 ") == 2


def test_the_image_starts_through_cmd_which_modal_passes_its_env_to():
    assert 'CMD ["/usr/local/bin/start-agent"]' in DOCKERFILE
    assert not re.search(r"^ENTRYPOINT", DOCKERFILE, re.MULTILINE)


def _env() -> dict[str, str]:
    lines = re.findall(r"^ENV (.+?)(?<!\\)$", DOCKERFILE.replace("\\\n", " "), re.MULTILINE)
    return {key: value for line in lines for key, value in re.findall(r"(\w+)=(\S+)", line)}


def test_the_cli_finds_its_runtime_and_never_updates_fetches_a_catalog_or_reports_home_in_the_image_or_an_install():
    env = _env()

    assert {key: env[key] for key in ("HOME", "PI_PACKAGE_DIR", "PI_OFFLINE", "PI_SKIP_VERSION_CHECK", "DO_NOT_TRACK",
                                      "PRIME_AGENT_TELEMETRY")} == {
        "HOME": "/home/agent", "PI_PACKAGE_DIR": "/opt/prime-agent", "PI_OFFLINE": "1", "PI_SKIP_VERSION_CHECK": "1",
        "DO_NOT_TRACK": "1", "PRIME_AGENT_TELEMETRY": "0"}
    assert "useradd --create-home --uid 10001 agent" in DOCKERFILE
    assert "PI_OFFLINE=1\\nPI_SKIP_VERSION_CHECK=1\\nDO_NOT_TRACK=1\\nPRIME_AGENT_TELEMETRY=0\\n" in INSTALL_SH
    # An installed agent's, under a home of its own beside the rest of the install, the CLI's runtime beside it.
    assert '"$(quoted "$root/home")"' in INSTALL_SH and "HOME=%s" in INSTALL_SH
    assert "PI_PACKAGE_DIR=%s\\nPRIME_AGENT_KERNEL_VENV=%s" in INSTALL_SH


def test_the_kernel_is_built_at_build_time_by_the_clis_own_install_step_as_the_agents_user_under_opt():
    """Under /opt, where the egress proxy's boot adds its CA to certifi's bundles, and the agent's, so a skill's
    packages can be added to it at run time."""
    assert _env()["PRIME_AGENT_KERNEL_VENV"] == "/opt/prime-kernel/venv"
    assert "install -d -o agent -g agent /opt/prime-kernel" in DOCKERFILE
    assert re.search(r"runuser -u agent -- env HOME=/home/agent [^&]*PI_PACKAGE_DIR=/opt/prime-agent [^&]*"
                     r"prime-agent --prime-agent-bootstrap", DOCKERFILE)
    # Before the clock's preload is in place, so the build runs on the real clock.
    assert DOCKERFILE.index("--prime-agent-bootstrap") < DOCKERFILE.index("/etc/ld.so.preload")
    assert "bin/prime-agent --prime-agent-bootstrap" in INSTALL_SH
    assert "PRIME_AGENT_KERNEL_VENV=$r/kernel/venv" in INSTALL_SH
