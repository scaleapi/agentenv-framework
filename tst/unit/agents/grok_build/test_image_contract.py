"""The agent's folder is its build context: the Dockerfile copies only its own files and those its
``shared_sources.toml`` takes from agent-env's sources, pins the CLI's npm platform package by version and integrity,
keeps TLS checks on, and installs the protocol at or above its floor, which a release doesn't pin; install.sh brings
the same CLI, checked and decompressed the same way."""

from __future__ import annotations

import ast
import base64
import hashlib
import re
import subprocess
import sys
import tomllib

import brotli

from tst.unit.agents.grok_build.agent import AGENT_DIR

DOCKERFILE = (AGENT_DIR / "Dockerfile").read_text()
INSTALL_SH = (AGENT_DIR / "install.sh").read_text()
SOURCES = AGENT_DIR.parents[2]
SHARED = tomllib.loads((AGENT_DIR / "shared_sources.toml").read_text())
PIN = ("GROK_VERSION", "GROK_SHA512_X64", "GROK_SHA512_ARM64")

# Harbor bundles pin the same versions (agentenvhub-sdk's _DOC_TOOL_PACKAGES), so a task's documents read alike in both.
DOC_LIBS = ["openpyxl==3.1.5", "pypdf==6.21.3", "python-docx==1.2.0", "python-pptx==1.0.2"]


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
    assert {"a2a_server.py", "grok_bridge.py", "grok_build_atif.py", "grok_date.py", "grok_kit.py", "entrypoint.sh",
            "install.sh", "run.sh", "requirements.txt", "model-requirements.txt"} <= set(copied)


def _imported(path) -> set[str]:
    names = set()
    for node in ast.walk(ast.parse(path.read_text())):
        if isinstance(node, ast.Import):
            names |= {alias.name.split(".")[0] for alias in node.names}
        elif isinstance(node, ast.ImportFrom) and node.module:
            names.add(node.module.split(".")[0])
    return names


def test_the_image_and_an_install_carry_every_module_the_server_imports():
    """The folder's own modules and those the build context takes from agent-env's sources, the egress rule, the clock
    page's format and the model relay among them, each by its name in the context."""
    shared = {path.stem: f"{name}/{path.name}" for name, source in SHARED.items()
              for path in (SOURCES / source).glob("*.py")}
    modules = {**shared, **{path.stem: path.name for path in AGENT_DIR.glob("*.py")}}
    needed, pending = set(), ["a2a_server"]
    while pending:
        if (name := modules[pending.pop()]) not in needed:
            needed.add(name)
            pending += _imported(_source(name)) & set(modules)
    installed = set(re.search(r'^AGENT_FILES="([^"]+)"$', INSTALL_SH, re.MULTILINE).group(1).split())

    assert {"agent_clock/agent_egress.py", "clock/clockpage.py", "model_relay/model_relay.py", "grok_date.py"} <= needed
    assert needed <= set(_copied()) and needed <= installed, (needed, installed)


def test_the_requirements_are_the_protocol_floor_and_the_bridges_relays_and_installs_own():
    requirements = [line for line in (AGENT_DIR / "requirements.txt").read_text().splitlines()
                    if line and not line.startswith("#")]

    assert requirements == ["agentenv-framework-protocol[agent]>=0.1.660", "jsonschema>=4.18,<5", "tomli-w==1.2.0",
                            "aiohttp>=3.9,<4", "certifi", "brotli>=1.2,<2"]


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


def test_the_cli_is_its_npm_platform_package_pinned_by_version_and_integrity_for_the_image_and_an_install():
    args = _args()

    assert re.fullmatch(r"\d+\.\d+\.\d+", args["GROK_VERSION"])
    assert all(len(base64.b64decode(args[name], validate=True)) == 64 for name in PIN[1:])
    assert "https://registry.npmjs.org/@xai-official/grok-linux-${cpu}/-/grok-linux-${cpu}-${GROK_VERSION}.tgz" \
        in DOCKERFILE
    assert "sha512sum -c" in DOCKERFILE and "brotli -d /tmp/package/bin/grok.br -o /out/grok" in DOCKERFILE
    assert re.findall(r"^COPY --from=grok (.+)$", DOCKERFILE, re.MULTILINE) == ["/out/grok /usr/local/bin/grok"]
    # install.sh reads the pin from the Dockerfile, so the two can't drift apart.
    assert "https://registry.npmjs.org/@xai-official/grok-linux-$cpu/-/$grok_package" in INSTALL_SH
    for name in PIN:
        assert f"dockerfile_arg {name}" in INSTALL_SH
        assert args[name] not in INSTALL_SH
    for text in (DOCKERFILE, INSTALL_SH):
        assert not re.search(r"\bnpm (ci|install|i)\b", text)


def _install_function(name: str) -> str:
    """install.sh's shell function ``name``, written on one line or closed by a line of its own."""
    return re.search(rf"^{name}\(\) \{{[^\n]*\}}$|^{name}\(\) \{{.*?^\}}$", INSTALL_SH, re.MULTILINE | re.DOTALL).group(0)


def test_an_install_takes_the_package_its_integrity_names_and_refuses_any_other(tmp_path):
    functions = "\n".join(_install_function(name) for name in ("sha512", "integrity_checked"))
    package = tmp_path / "grok-linux-x64.tgz"
    package.write_bytes(b"the package npm published")
    integrity = base64.b64encode(hashlib.sha512(package.read_bytes()).digest()).decode()

    def check() -> subprocess.CompletedProcess:
        return subprocess.run(["bash", "-c", f'{functions}\nintegrity_checked "$1" "$2"', "-", str(package), integrity],
                              capture_output=True, text=True, timeout=30)

    assert check().returncode == 0
    package.write_bytes(b"another package")
    refused = check()
    assert refused.returncode == 1 and "doesn't match its published integrity" in refused.stderr


def test_an_install_decompresses_the_whole_build_and_refuses_one_cut_short(tmp_path):
    """The script install.sh has the agent's own Python run, with the brotli its requirements bring."""
    script = tmp_path / "unbrotli.py"
    script.write_text(re.search(r"<<'EOF'\n(.*?)^EOF$", INSTALL_SH, re.MULTILINE | re.DOTALL).group(1))
    build = bytes(range(256)) * 20_000 + b"the end"
    whole, cut = tmp_path / "grok.br", tmp_path / "cut.br"
    whole.write_bytes(brotli.compress(build))
    cut.write_bytes(whole.read_bytes()[: len(whole.read_bytes()) // 2])

    def run(source) -> subprocess.CompletedProcess:
        return subprocess.run([sys.executable, "-I", str(script), str(source), str(tmp_path / "grok")],
                              capture_output=True, text=True, timeout=60)

    assert run(whole).returncode == 0 and (tmp_path / "grok").read_bytes() == build
    refused = run(cut)
    assert refused.returncode == 1 and "ends before its brotli stream does" in refused.stderr


def test_tls_checks_stay_on():
    for name in ("Dockerfile", "entrypoint.sh", "start-agent", "install.sh", "run.sh", "grok_bridge.py",
                 "a2a_server.py"):
        text = (AGENT_DIR / name).read_text()
        assert "NODE_TLS_REJECT_UNAUTHORIZED=0" not in text and '"NODE_TLS_REJECT_UNAUTHORIZED": "0"' not in text
    for text in (DOCKERFILE, INSTALL_SH):
        assert not re.search(r"curl [^|;\n]*(-k\b|--insecure)", text)


def test_the_image_starts_through_cmd_which_modal_passes_its_env_to():
    assert 'CMD ["/usr/local/bin/start-agent"]' in DOCKERFILE
    assert not re.search(r"^ENTRYPOINT", DOCKERFILE, re.MULTILINE)


def test_the_clis_state_stays_under_the_agents_home_whatever_the_uid_and_it_never_updates_itself():
    env = dict(re.findall(r"(\w+)=(\S+)", re.search(r"^ENV (.+)$", DOCKERFILE, re.MULTILINE).group(1)))

    assert {key: env[key] for key in ("HOME", "GROK_DISABLE_AUTOUPDATER")} == {
        "HOME": "/home/agent", "GROK_DISABLE_AUTOUPDATER": "1"}
    assert "useradd --create-home --uid 10001 agent" in DOCKERFILE
    # An installed agent's, under a home of its own beside the rest of the install.
    assert '"$(quoted "$root/home")"' in INSTALL_SH and "HOME=%s" in INSTALL_SH
    assert "GROK_DISABLE_AUTOUPDATER=1" in INSTALL_SH
