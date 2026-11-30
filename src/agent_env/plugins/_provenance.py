"""Which installed distribution supplies a class, which agent-env plugins are installed, and how a distribution was
installed, read from installed metadata alone, so nothing is imported to answer. A run records these
(``agent_env.task.run_lock``) so two runs of a task can be told apart by the code that ran them."""

from __future__ import annotations

import functools
import json
from collections.abc import Iterator
from importlib.metadata import Distribution, EntryPoint, PackageNotFoundError, distribution, distributions, packages_distributions
from typing import Optional, Union

from packaging.utils import canonicalize_name

from agent_env.plugins._requirements import CORE, distribution_holding, installed

FRAMEWORK, PROTOCOL = CORE
_OWN = {"agent_env": FRAMEWORK, "agentenv_protocol": PROTOCOL}
_GROUP_PREFIX = "agent_env."


def distribution_of(target: Union[type, str]) -> Optional[str]:
    """The distribution that supplies ``target``, a class or its ``module:Class`` path, as a registry holds it:
    agent-env's own for its modules; else the one whose entry point names it; else the one whose files hold its module;
    None when none can be told, as for a module on the path."""
    module, name = (target.split(":", 1) if isinstance(target, str) else (target.__module__, target.__qualname__))
    if own := _OWN.get(module.partition(".")[0]):
        return own
    if declared := _entry_point_classes().get(f"{module}:{name}"):
        return declared
    holder = distribution_holding(module, _packages())
    return canonicalize_name(holder) if holder else None


def distribution_version(target: Union[type, str]) -> Optional[str]:
    """The installed version of the distribution that supplies ``target``; None when none can be told."""
    name = distribution_of(target)
    return installed(name) if name else None


@functools.cache
def installed_plugins() -> dict[str, Optional[str]]:
    """Every installed distribution declaring an agent-env entry point, by name, with its version."""
    plugins = {}
    for name, version, _ in _agent_env_entry_points():
        if name not in CORE:
            plugins.setdefault(name, version)
    return dict(sorted(plugins.items()))


def install_origin(name: str) -> Optional[str]:
    """How ``name`` was installed, as a kind and never a path: ``index``, ``vcs@<commit>``, ``editable`` or ``local``;
    None when it isn't installed."""
    try:
        found = distribution(name)
    except PackageNotFoundError:
        return None
    return _origin(found)


def _origin(found: Distribution) -> str:
    text = found.read_text("direct_url.json")
    if not text:
        return "index"
    try:
        direct = json.loads(text)
    except ValueError:
        return "local"
    if commit := (direct.get("vcs_info") or {}).get("commit_id"):
        return f"vcs@{commit}"
    if (direct.get("dir_info") or {}).get("editable"):
        return "editable"
    return "local"


@functools.cache
def _entry_point_classes() -> dict[str, str]:
    """Each class an agent-env entry point names (``module:Class``), by the distribution declaring it."""
    classes: dict[str, str] = {}
    for name, _, point in _agent_env_entry_points():
        classes.setdefault(point.value.strip(), name)
    return classes


def _agent_env_entry_points() -> Iterator[tuple[str, Optional[str], EntryPoint]]:
    """Each installed distribution's agent-env entry points, with its name and version: Python 3.11's
    ``entry_points()`` with no group gives group names, not entry points, so the scan goes through the distributions.
    A distribution whose metadata names none is skipped."""
    for found in distributions():
        if not (name := found.metadata["Name"]):
            continue
        for point in found.entry_points:
            if point.group.startswith(_GROUP_PREFIX):
                yield canonicalize_name(name), found.version, point


@functools.cache
def _packages() -> dict:
    return packages_distributions()
