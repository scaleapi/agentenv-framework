"""Named segments of a gateway stack: each is a group of nodes that all reach each other, with the gateway in every
one, and becomes one Docker network. An env that names none gets the built-in ``env`` and ``sites`` segments."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any

ENV_SEGMENT = "env"
SITES_SEGMENT = "sites"
ENV_NETWORK = "env-network"
SITES_NETWORK = "website-network"
DB_LINK_NETWORK = "servicedb-link"

SERVERS = "@servers"
SITES = "@sites"
DB = "@db"
BROWSER = "@browser"
SIDECARS = "@sidecars"
GROUPS = (SERVERS, SITES, DB, BROWSER, SIDECARS)

DEFAULT_SEGMENTS: dict[str, tuple[str, ...]] = {ENV_SEGMENT: (SERVERS, SITES, DB, SIDECARS),
                                                SITES_SEGMENT: (BROWSER, SITES)}
_BUILTIN_NETWORKS = {ENV_SEGMENT: ENV_NETWORK, SITES_SEGMENT: SITES_NETWORK}
_SEGMENT_NAME = re.compile(r"[a-z0-9][a-z0-9-]*")
_SERVER, _SITE, _SIDECAR = "server:", "site:", "sidecar:"
_BROWSER_ID, _DB_ID = "browser", "db"


@dataclass(frozen=True)
class Site:
    """A ``live`` site serves no pages in the stack, so it has no front door."""

    name: str
    backend: str
    frontend: str | None = None
    live: bool = False

    @property
    def front_door(self) -> str | None:
        """The service a browser opens the site at. A live site's backend serves no pages, so only its frontend can be one."""
        if self.frontend:
            return self.frontend
        return None if self.live else self.backend


@dataclass(frozen=True)
class Stack:
    """The nodes one gateway deploy runs beside the gateway, each by its service's name. ``db_containers`` says the
    state store runs in the stack, as the local one does; an external store has no container to place."""

    servers: tuple[str, ...] = ()
    sites: tuple[Site, ...] = ()
    browser: str | None = None
    sidecars: tuple[str, ...] = ()
    db_containers: bool = True


@dataclass(frozen=True)
class Network:
    name: str
    services: tuple[str, ...]
    holds_db: bool = False


@dataclass(frozen=True)
class Placement:
    """Where a stack's containers sit: its networks, in the order a service lists them, and which nodes the state
    store serves."""

    networks: tuple[Network, ...]
    database: frozenset[str] = frozenset()
    warnings: tuple[str, ...] = field(default=(), compare=False)

    @property
    def names(self) -> tuple[str, ...]:
        return tuple(network.name for network in self.networks)

    def of(self, service: str) -> tuple[str, ...]:
        return tuple(network.name for network in self.networks if service in network.services)

    @property
    def db_networks(self) -> tuple[str, ...]:
        return tuple(network.name for network in self.networks if network.holds_db)

    def server_gets_schema(self, name: str) -> bool:
        return _SERVER + name in self.database

    def site_gets_schema(self, name: str) -> bool:
        return _SITE + name in self.database


def is_default(topology: Any) -> bool:
    if not topology:
        return True
    return isinstance(topology, dict) and set(topology) <= {"segments"} and topology.get("segments", {}) == {}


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


def problems(topology: Any, *, servers: list[str], sites: list[str], browser: str | None = None) -> list[str]:
    found = shape_problems(topology)
    if found or is_default(topology):
        return found
    stack = Stack(servers=tuple(servers), sites=tuple(Site(name, backend=name) for name in sites), browser=browser)
    for segment, entries in topology["segments"].items():
        found += _resolve(segment, entries, stack)[1]
    return found


def off_database(topology: Any, *, servers: list[str], sites: list[str],
                 browser: str | None = None) -> tuple[frozenset[str], frozenset[str]]:
    """The servers and the sites that share no segment with the state store."""
    if is_default(topology):
        return frozenset(), frozenset()
    placement = realize(topology, Stack(servers=tuple(servers), sites=tuple(Site(name, backend=name) for name in sites),
                                        browser=browser))
    return (frozenset(name for name in servers if not placement.server_gets_schema(name)),
            frozenset(name for name in sites if not placement.site_gets_schema(name)))


def realize(topology: Any, stack: Stack) -> Placement:
    """``stack`` placed as ``topology`` says: a named segment replaces the built-in of that name, an unnamed built-in
    keeps its members, and any other name adds a segment. A site's backend joins only a segment that holds the state
    store; a frontend cut off from its backend, and a container in no segment, each get a network of their own."""
    if found := shape_problems(topology):
        raise ValueError(f"Can't place the stack: {'; '.join(found)}")
    named = {} if is_default(topology) else dict(topology["segments"])
    segments: dict[str, Any] = {name: entries for name, entries in DEFAULT_SEGMENTS.items()
                                if name != SITES_SEGMENT or stack.browser is not None}
    segments.update(named)

    networks: list[Network] = []
    database: set[str] = set()
    warnings: list[str] = []
    found = []
    for segment, entries in segments.items():
        ids, segment_problems = _resolve(segment, entries, stack)
        found += segment_problems
        holds_db = _DB_ID in ids
        services = _services(ids, stack, holds_db)
        if holds_db:
            database |= {node for node in ids if node.startswith((_SERVER, _SITE))}
        if services or (holds_db and stack.db_containers) or segment == ENV_SEGMENT and segment not in named:
            networks.append(Network(name=_BUILTIN_NETWORKS.get(segment, f"{segment}-segment"), services=services,
                                    holds_db=holds_db))
        elif segment in named:
            warnings.append(f"segment {segment} holds nothing the stack runs, so it makes no network")
    if found:
        raise ValueError(f"Can't place the stack: {'; '.join(found)}")

    def placed(service: str) -> bool:
        return any(service in network.services for network in networks)

    for site in stack.sites:
        if site.frontend and not any(site.frontend in n.services and site.backend in n.services for n in networks):
            networks.append(Network(name=f"{site.name}-site", services=(site.frontend, site.backend)))
        if _SITE + site.name not in database:
            warnings.append(f"site {site.name} shares no segment with {DB}, so its backend gets no database")
    containers = [*stack.servers, *([stack.browser] if stack.browser else []),
                  *(service for site in stack.sites for service in (site.backend, site.frontend) if service),
                  *stack.sidecars]
    for service in dict.fromkeys(containers):
        if not placed(service):
            networks.append(Network(name=f"{service}-link", services=(service,)))
            warnings.append(f"{service} is in no segment, so it reaches the gateway alone")
    if stack.db_containers and not any(network.holds_db for network in networks):
        networks.append(Network(name=DB_LINK_NETWORK, services=(), holds_db=True))
        warnings.append(f"no segment holds {DB}, so the state store reaches the gateway alone")
    if not networks:
        networks.append(Network(name=ENV_NETWORK, services=()))
    doors = [site.front_door for site in stack.sites if site.front_door]
    if stack.browser and doors and not any(stack.browser in n.services and door in n.services
                                           for n in networks for door in doors):
        warnings.append("the browser shares no segment with any site, so it can open none of them")
    return Placement(networks=tuple(networks), database=frozenset(database), warnings=tuple(warnings))


def _resolve(segment: str, entries: list[str], stack: Stack) -> tuple[set[str], list[str]]:
    added: set[str] = set()
    removed: set[str] = set()
    found: list[str] = []
    for entry in entries:
        minus = entry.startswith("-")
        ids, problem = _nodes(entry[1:] if minus else entry, stack)
        if problem:
            found.append(f"topology.segments.{segment}: {problem}")
        (removed if minus else added).update(ids)
    return added - removed, found


def _nodes(name: str, stack: Stack) -> tuple[set[str], str | None]:
    servers = {_SERVER + server for server in stack.servers}
    sites = {_SITE + site.name for site in stack.sites}
    if name in GROUPS:
        return {SERVERS: servers, SITES: sites, DB: {_DB_ID},
                BROWSER: {_BROWSER_ID} if stack.browser else set(),
                SIDECARS: {_SIDECAR + sidecar for sidecar in stack.sidecars}}[name], None
    if name.startswith((_SERVER, _SITE)):
        matches = {name} & (servers | sites)
    else:
        matches = {node for node in (_SERVER + name, _SITE + name) if node in servers | sites}
        if name == stack.browser:
            matches.add(_BROWSER_ID)
    if not matches:
        return set(), f"the env has no server or site named {name!r}"
    if len(matches) > 1:
        return set(), f"{name!r} names more than one of the env's nodes: write server:{name} or site:{name}"
    return matches, None


def _services(ids: set[str], stack: Stack, holds_db: bool) -> tuple[str, ...]:
    services = [server for server in stack.servers if _SERVER + server in ids]
    if _BROWSER_ID in ids and stack.browser:
        services.append(stack.browser)
    for site in stack.sites:
        if _SITE + site.name in ids:
            services += [service for service in (site.front_door, site.backend if holds_db else None) if service]
    services += [sidecar for sidecar in stack.sidecars if _SIDECAR + sidecar in ids]
    return tuple(dict.fromkeys(services))
