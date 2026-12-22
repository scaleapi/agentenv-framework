"""An env's topology: named segments of the nodes a deploy of it runs, each a group whose members all reach each other,
with the env's entry point in every one. An env that names none gets the built-in ``env`` and ``sites`` segments. How a
segment is made is the deploying provider's (``supports_topology``); the gateway's is ``gateway_topology``."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any

ENV_SEGMENT = "env"
SITES_SEGMENT = "sites"

SERVERS = "@servers"
SITES = "@sites"
DB = "@db"
BROWSER = "@browser"
GROUPS = (SERVERS, SITES, DB, BROWSER)

DEFAULT_SEGMENTS: dict[str, tuple[str, ...]] = {ENV_SEGMENT: (SERVERS, SITES, DB),
                                                SITES_SEGMENT: (BROWSER, SITES)}
_SEGMENT_NAME = re.compile(r"[a-z0-9][a-z0-9-]*")
_SERVER, _SITE = "server:", "site:"
BROWSER_NODE, DB_NODE = "browser", "db"


def server_node(name: str) -> str:
    return _SERVER + name


def site_node(name: str) -> str:
    return _SITE + name


@dataclass(frozen=True)
class Nodes:
    """What a deploy of an env runs, by the names a topology's entries use. ``browser_apart``: its website browser runs
    on a sandbox of its own, as a browser computer does, so no segment can hold it."""
    servers: tuple[str, ...] = ()
    sites: tuple[str, ...] = ()
    browser: str | None = None
    browser_apart: bool = False


@dataclass(frozen=True)
class OffDatabase:
    """The servers and sites a topology keeps from the state store: no schema, no DATABASE_URL, nothing in its
    snapshots."""
    servers: frozenset[str] = frozenset()
    sites: frozenset[str] = frozenset()

    @property
    def names(self) -> frozenset[str]:
        return self.servers | self.sites


def is_default(topology: Any) -> bool:
    if not topology:
        return True
    return isinstance(topology, dict) and set(topology) <= {"segments"} and topology.get("segments", {}) == {}


def named_segments(topology: Any) -> frozenset[str]:
    return frozenset() if is_default(topology) else frozenset(topology["segments"])


def shape_problems(topology: Any) -> list[str]:
    if topology is None:
        return []
    if not isinstance(topology, dict):
        return ["topology is a table with a segments table"]
    problems = [f"topology takes segments only, not {key!r}" for key in topology if key != "segments"]
    segments = topology.get("segments", {})
    if not isinstance(segments, dict):
        return [*problems, "topology.segments is a table of segment names, each a list of entries"]
    for name, entries in segments.items():
        where = f"topology.segments.{name}"
        if not isinstance(name, str) or not _SEGMENT_NAME.fullmatch(name):
            problems.append(f"{where}: a segment's name is lowercase letters, digits and hyphens, a letter or digit first")
        if not isinstance(entries, list) or not all(isinstance(entry, str) and entry.lstrip("-") for entry in entries):
            problems.append(f"{where} is a list of names, each a server's or a site's, a group ({', '.join(GROUPS)}), "
                            "or one of those after a minus to leave it out")
            continue
        for entry in entries:
            name_ = entry[1:] if entry.startswith("-") else entry
            if name_ == "gateway":
                problems.append(f"{where}: the gateway is in every segment, so leave it out")
            elif name_.startswith("@") and name_ not in GROUPS:
                problems.append(f"{where}: there is no group {name_}; the groups are {', '.join(GROUPS)}")
    return problems


def problems(topology: Any, nodes: Nodes) -> list[str]:
    found = shape_problems(topology)
    if found or is_default(topology):
        return found
    for segment, entries in topology["segments"].items():
        found += _resolve(segment, entries, nodes)[1]
    return found


def segments(topology: Any, nodes: Nodes) -> dict[str, frozenset[str]]:
    """Each segment's members, built-ins first (``sites`` only with a browser) and the segments ``topology`` names over
    them; ValueError for a topology that can't name ``nodes``."""
    if found := shape_problems(topology):
        raise ValueError(f"Can't place the stack: {'; '.join(found)}")
    entries_of: dict[str, Any] = {name: entries for name, entries in DEFAULT_SEGMENTS.items()
                                  if name != SITES_SEGMENT or nodes.browser is not None}
    if not is_default(topology):
        entries_of.update(topology["segments"])
    members: dict[str, frozenset[str]] = {}
    found = []
    for segment, entries in entries_of.items():
        ids, segment_problems = _resolve(segment, entries, nodes)
        found += segment_problems
        members[segment] = frozenset(ids)
    if found:
        raise ValueError(f"Can't place the stack: {'; '.join(found)}")
    return members


def database_nodes(members: dict[str, frozenset[str]]) -> frozenset[str]:
    """The servers and sites that share a segment with the state store, which alone get a schema."""
    return frozenset(node for ids in members.values() if DB_NODE in ids
                     for node in ids if node.startswith((_SERVER, _SITE)))


def off_database(topology: Any, nodes: Nodes) -> OffDatabase:
    if is_default(topology):
        return OffDatabase()
    database = database_nodes(segments(topology, nodes))
    return OffDatabase(servers=frozenset(name for name in nodes.servers if server_node(name) not in database),
                       sites=frozenset(name for name in nodes.sites if site_node(name) not in database))


def _resolve(segment: str, entries: list[str], nodes: Nodes) -> tuple[set[str], list[str]]:
    added: set[str] = set()
    removed: set[str] = set()
    found: list[str] = []
    for entry in entries:
        minus = entry.startswith("-")
        ids, problem = _nodes(entry[1:] if minus else entry, nodes)
        if problem:
            found.append(f"topology.segments.{segment}: {problem}")
        (removed if minus else added).update(ids)
    return added - removed, found


def _nodes(name: str, nodes: Nodes) -> tuple[set[str], str | None]:
    servers = {server_node(server) for server in nodes.servers}
    sites = {site_node(site) for site in nodes.sites}
    if name == BROWSER and nodes.browser_apart:
        return set(), f"{BROWSER} names the website browser, which runs on a sandbox of its own and joins no segment"
    if name in GROUPS:
        return {SERVERS: servers, SITES: sites, DB: {DB_NODE},
                BROWSER: {BROWSER_NODE} if nodes.browser else set()}[name], None
    if name.startswith((_SERVER, _SITE)):
        matches = {name} & (servers | sites)
    else:
        matches = {node for node in (server_node(name), site_node(name)) if node in servers | sites}
        if name == nodes.browser:
            matches.add(BROWSER_NODE)
    if not matches:
        browser = ("runs on a sandbox of its own and joins no segment" if nodes.browser_apart
                   else f"is {BROWSER}")
        return set(), f"the env has no server or site named {name!r} (the website browser {browser})"
    if len(matches) > 1:
        return set(), f"{name!r} names more than one of the env's nodes: write server:{name} or site:{name}"
    return matches, None
