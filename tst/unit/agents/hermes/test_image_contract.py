"""The agent's folder is its build context: the Dockerfile copies only its own files and those its
``shared_sources.toml`` takes from agent-env's sources, every module the server imports among them, the plugin Hermes
loads too; the build reads Hermes' launcher as the bridge does on an armed clock; and it installs the protocol at or
above the floor its atif/1 adapter needs, which a release doesn't pin."""
from __future__ import annotations

import ast
import re
import tomllib

from tst.unit.agents.hermes.agent import AGENT_DIR

DOCKERFILE = (AGENT_DIR / "Dockerfile").read_text()
SOURCES = AGENT_DIR.parents[2]
SHARED = tomllib.loads((AGENT_DIR / "shared_sources.toml").read_text())


def _copied() -> list[str]:
    return [name for line in re.findall(r"^COPY (?!--from=)(.+) \S+$", DOCKERFILE, re.MULTILINE)
            for name in line.split()]


def _source(name: str):
    """Where the build context's ``name`` comes from: the folder, or a folder shared_sources.toml takes from agent-env's
    own sources at that name."""
    first, _, rest = name.partition("/")
    return SOURCES / SHARED[first] / rest if first in SHARED else AGENT_DIR / name


def _imported(path) -> set[str]:
    names = set()
    for node in ast.walk(ast.parse(path.read_text())):
        if isinstance(node, ast.Import):
            names |= {alias.name.split(".")[0] for alias in node.names}
        elif isinstance(node, ast.ImportFrom) and node.module:
            names.add(node.module.split(".")[0])
    return names


def test_every_file_the_image_copies_is_in_the_folder():
    copied = _copied()

    assert copied and all(_source(name.rstrip("/")).exists() for name in copied), copied
    assert {"root.conf", "start-agent", "agentenv_plugin"} <= set(copied)


def test_the_image_carries_every_module_the_server_imports():
    """The folder's own modules and those the build context takes from agent-env's sources, the egress rule and the clock
    page's format among them, each by its name in the context."""
    shared = {path.stem: f"{name}/{path.name}" for name, source in SHARED.items()
              for path in (SOURCES / source).glob("*.py")}
    modules = {**shared, **{path.stem: path.name for path in AGENT_DIR.glob("*.py")}}
    needed, pending = set(), ["a2a_server"]
    while pending:
        if (name := modules[pending.pop()]) not in needed:
            needed.add(name)
            pending += _imported(_source(name)) & set(modules)

    assert {"hermes_atif.py", "agent_clock/agent_egress.py", "clock/clockpage.py"} <= needed
    assert needed | {"agentenv_plugin", "entrypoint.sh"} <= set(_copied()), needed


def test_the_build_reads_hermes_launcher_as_the_bridge_does_on_an_armed_clock():
    """A Hermes whose installer writes another launcher fails the build, not the first armed turn."""
    assert "python3 -c 'import hermes_bridge; hermes_bridge.launcher_command()'" in DOCKERFILE


def test_the_protocol_floor_is_the_one_the_adapter_needs():
    requirements = [line for line in (AGENT_DIR / "requirements.txt").read_text().splitlines()
                    if line and not line.startswith("#")]

    assert "agentenv-framework-protocol[agent]>=0.1.709" in requirements
