"""The agent's folder is its build context: the Dockerfile copies only its own files and those its
``shared_sources.toml`` takes from agent-env's sources, fetches the CLI's own build from Meta pinned by version and
sha256, keeps TLS checks on, and installs the protocol at or above its floor, which a release doesn't pin; install.sh
brings the same CLI, checked the same way."""

from __future__ import annotations

import ast
import hashlib
import re
import subprocess
import sys
import tomllib

from tst.unit.agents.muse_code.agent import AGENT_DIR

DOCKERFILE = (AGENT_DIR / "Dockerfile").read_text()
INSTALL_SH = (AGENT_DIR / "install.sh").read_text()
SOURCES = AGENT_DIR.parents[2]
SHARED = tomllib.loads((AGENT_DIR / "shared_sources.toml").read_text())
PIN = ("MUSE_VERSION", "MUSE_SHA256_X64", "MUSE_SHA256_ARM64")
CLI_URL = "https://lookaside.facebook.com/lookaside/muse/download/?channel=muse&version="

# Harbor bundles pin the same versions (agentenvhub-sdk's _DOC_TOOL_PACKAGES), so a task's documents read alike in both.
DOC_LIBS = ["openpyxl==3.1.5", "pypdf==6.21.3", "python-docx==1.2.0", "python-pptx==1.0.2"]
REQUIREMENTS = ["agentenv-framework-protocol[agent]>=0.1.660", "jsonschema>=4.18,<5", "aiohttp>=3.9,<4", "certifi"]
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
    assert {"a2a_server.py", "muse_bridge.py", "muse_date.py", "muse_kit.py", "muse_code_atif.py", "entrypoint.sh",
            "install.sh", "run.sh", "requirements.txt", "model-requirements.txt"} <= set(copied)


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
    page's format, the model relay and the session log's follower among them, each by its name in the context."""
    needed = _needed()
    installed = set(re.search(r'^AGENT_FILES="([^"]+)"$', INSTALL_SH, re.MULTILINE).group(1).split())

    assert {"agent_clock/agent_egress.py", "clock/clockpage.py", "model_relay/model_relay.py",
            "tail_follow/tail_follow.py", "muse_bridge.py", "muse_date.py", "muse_code_atif.py"} <= needed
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


def test_the_image_gives_the_models_python_the_document_libraries():
    packages = [line for line in (AGENT_DIR / "model-requirements.txt").read_text().splitlines()
                if line and not line.startswith("#")]

    assert packages == DOC_LIBS
    assert "COPY requirements.txt model-requirements.txt ./" in DOCKERFILE
    assert "RUN pip install --no-cache-dir -r requirements.txt -r model-requirements.txt" in DOCKERFILE


def test_the_image_gives_the_model_node_alone_from_a_pinned_image_and_pdftoppm_and_ripgrep():
    assert re.search(r"^FROM public\.ecr\.aws/docker/library/node:\d+-slim@sha256:[0-9a-f]{64} AS node$", DOCKERFILE,
                     re.MULTILINE)
    assert re.findall(r"^COPY --from=node (.+)$", DOCKERFILE, re.MULTILINE) == ["/usr/local/bin/node /usr/local/bin/node"]
    assert re.search(r"^RUN apt-get update && apt-get install .* poppler-utils ripgrep", DOCKERFILE, re.MULTILINE)


def test_the_cli_is_metas_own_build_pinned_by_version_and_sha256_for_the_image_and_an_install():
    args = _args()

    assert re.fullmatch(r"\d+\.\d+\.\d+-R\d+(\.\d+)?", args["MUSE_VERSION"])
    assert all(re.fullmatch(r"[0-9a-f]{64}", args[name]) for name in PIN[1:])
    assert args["MUSE_SHA256_X64"] != args["MUSE_SHA256_ARM64"]
    assert f'"{CLI_URL}${{MUSE_VERSION}}&file=${{file}}"' in DOCKERFILE
    assert 'echo "$sha256  /out/muse" | sha256sum -c -' in DOCKERFILE
    assert re.findall(r"^COPY --from=muse (.+)$", DOCKERFILE, re.MULTILINE) == ["/out/muse /usr/local/bin/muse"]
    assert "chmod 0755 /out/muse" in DOCKERFILE
    # install.sh reads the pin from the Dockerfile, so the two can't drift apart.
    assert f'"{CLI_URL}$MUSE_VERSION&file=$muse_file"' in INSTALL_SH
    for name in PIN:
        assert f"dockerfile_arg {name}" in INSTALL_SH
        assert args[name] not in INSTALL_SH


def test_the_image_and_an_install_take_the_same_build_for_each_cpu():
    image = {cpu: (file, arg) for cpu, file, arg in re.findall(
        r"\b(x86_64|aarch64)\) file=(muse-\S+) sha256=\$(MUSE_SHA256_\w+) ;;", DOCKERFILE)}
    install = {cpu: (file, arg) for cpu, file, arg in re.findall(
        r"^  (x86_64|aarch64)\|\w+\) muse_file=(muse-\S+) .*?muse_sha256=\$\(dockerfile_arg (MUSE_SHA256_\w+)\)",
        INSTALL_SH, re.MULTILINE | re.DOTALL)}

    assert image == install == {"x86_64": ("muse-x86-linux", "MUSE_SHA256_X64"),
                                "aarch64": ("muse-aarch64-linux", "MUSE_SHA256_ARM64")}


def test_neither_runs_metas_installer_or_launcher_which_update_the_cli_in_the_background():
    for text in (DOCKERFILE, INSTALL_SH):
        assert "muse-launcher" not in text and "dev.meta.ai/install" not in text
        assert not re.search(r"\|\s*(ba)?sh\b", text)
        assert not re.search(r"\bnpm (ci|install|i)\b", text)


def _install_function(name: str) -> str:
    """install.sh's shell function ``name``, written on one line or closed by a line of its own."""
    return re.search(rf"^{name}\(\) \{{[^\n]*\}}$|^{name}\(\) \{{.*?^\}}$", INSTALL_SH, re.MULTILINE | re.DOTALL).group(0)


def test_an_install_takes_the_build_its_sha256_names_and_refuses_any_other(tmp_path):
    functions = "\n".join(_install_function(name) for name in ("sha256", "checked"))
    build = tmp_path / "muse"
    build.write_bytes(b"the build Meta published")
    published = hashlib.sha256(build.read_bytes()).hexdigest()

    def check() -> subprocess.CompletedProcess:
        return subprocess.run(["bash", "-c", f'{functions}\nchecked "$1" "$2"', "-", str(build), published],
                              capture_output=True, text=True, timeout=30)

    assert check().returncode == 0
    build.write_bytes(b"another build")
    refused = check()
    assert refused.returncode == 1 and "doesn't match its published checksum" in refused.stderr


def test_tls_checks_stay_on():
    for name in ("Dockerfile", "entrypoint.sh", "start-agent", "install.sh", "run.sh", "muse_bridge.py",
                 "a2a_server.py"):
        text = (AGENT_DIR / name).read_text()
        assert "NODE_TLS_REJECT_UNAUTHORIZED=0" not in text and '"NODE_TLS_REJECT_UNAUTHORIZED": "0"' not in text
    for text in (DOCKERFILE, INSTALL_SH):
        assert not re.search(r"curl [^|;\n]*(-k\b|--insecure)", text)
    assert "curl -fsSL --proto '=https' --tlsv1.2 " in DOCKERFILE


def test_the_image_starts_through_cmd_which_modal_passes_its_env_to():
    assert 'CMD ["/usr/local/bin/start-agent"]' in DOCKERFILE
    assert not re.search(r"^ENTRYPOINT", DOCKERFILE, re.MULTILINE)


def test_the_clis_state_stays_under_the_agents_home_whatever_the_uid_and_it_never_updates_itself_or_reports_home():
    env = dict(re.findall(r"(\w+)=(\S+)", re.search(r"^ENV (.+)$", DOCKERFILE, re.MULTILINE).group(1)))

    assert {key: env[key] for key in ("HOME", "MUSE_NO_AUTO_UPDATE", "TBH_DISABLE_TELEMETRY")} == {
        "HOME": "/home/agent", "MUSE_NO_AUTO_UPDATE": "1", "TBH_DISABLE_TELEMETRY": "1"}
    assert "useradd --create-home --uid 10001 agent" in DOCKERFILE
    # An installed agent's, under a home of its own beside the rest of the install.
    assert '"$(quoted "$root/home")"' in INSTALL_SH and "HOME=%s" in INSTALL_SH
    assert "MUSE_NO_AUTO_UPDATE=1" in INSTALL_SH and "TBH_DISABLE_TELEMETRY=1" in INSTALL_SH
