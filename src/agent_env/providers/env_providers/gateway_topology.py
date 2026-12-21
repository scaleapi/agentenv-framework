"""How the gateway makes an env's segments (``agent_env.env.topology``): each one Docker network of its compose stack,
which the gateway joins, holding the containers of the nodes in it. It adds a network with the gateway for a container
no segment places, one for a site's frontend and backend that would share none, and one for a state store in none. A
sidecar a caller adds, which no topology names, joins the ``env`` segment's network."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from agent_env.env import topology as policy
from agent_env.providers.env_providers.constants import ENV_NETWORK, SITES_NETWORK

DB_LINK_NETWORK = "servicedb-link"
_BUILTIN_NETWORKS = {policy.ENV_SEGMENT: ENV_NETWORK, policy.SITES_SEGMENT: SITES_NETWORK}


@dataclass(frozen=True)
class Site:
    name: str
    backend: str
    frontend: str | None = None
    live: bool = False

    @property
    def front_door(self) -> str | None:
        if self.frontend:
            return self.frontend
        return None if self.live else self.backend


@dataclass(frozen=True)
class Stack:
    servers: tuple[str, ...] = ()
    sites: tuple[Site, ...] = ()
    browser: str | None = None
    sidecars: tuple[str, ...] = ()
    store_in_stack: bool = True

    def nodes(self) -> policy.Nodes:
        return policy.Nodes(servers=self.servers, sites=tuple(site.name for site in self.sites), browser=self.browser)


@dataclass(frozen=True)
class Network:
    name: str
    services: tuple[str, ...]
    holds_db: bool = False


@dataclass(frozen=True)
class Placement:
    networks: tuple[Network, ...]
    schema_nodes: frozenset[str] = frozenset()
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
        return policy.server_node(name) in self.schema_nodes

    def site_gets_schema(self, name: str) -> bool:
        return policy.site_node(name) in self.schema_nodes


def realize(topology: Any, stack: Stack) -> Placement:
    members = policy.segments(topology, stack.nodes())
    named = policy.named_segments(topology)
    networks: list[Network] = []
    warnings: list[str] = []
    for segment, ids in members.items():
        holds_db = policy.DB_NODE in ids
        services = _services(ids, stack, holds_db) + (stack.sidecars if segment == policy.ENV_SEGMENT else ())
        if services or (holds_db and stack.store_in_stack) or segment == policy.ENV_SEGMENT and segment not in named:
            networks.append(Network(name=_BUILTIN_NETWORKS.get(segment, f"{segment}-segment"), services=services,
                                    holds_db=holds_db))
        elif segment in named:
            warnings.append(f"segment {segment} holds nothing the stack runs, so it makes no network")
    database = policy.database_nodes(members)

    def placed(service: str) -> bool:
        return any(service in network.services for network in networks)

    for site in stack.sites:
        if site.frontend and not any(site.frontend in n.services and site.backend in n.services for n in networks):
            networks.append(Network(name=f"{site.name}-site", services=(site.frontend, site.backend)))
        if policy.site_node(site.name) not in database:
            warnings.append(f"site {site.name} shares no segment with {policy.DB}, so its backend gets no database")
    containers = [*stack.servers, *([stack.browser] if stack.browser else []),
                  *(service for site in stack.sites for service in (site.backend, site.frontend) if service),
                  *stack.sidecars]
    for service in dict.fromkeys(containers):
        if not placed(service):
            networks.append(Network(name=f"{service}-link", services=(service,)))
            warnings.append(f"{service} is in no segment, so it reaches the gateway alone")
    if stack.store_in_stack and not any(network.holds_db for network in networks):
        networks.append(Network(name=DB_LINK_NETWORK, services=(), holds_db=True))
        warnings.append(f"no segment holds {policy.DB}, so the state store reaches the gateway alone")
    if not networks:
        networks.append(Network(name=ENV_NETWORK, services=()))
    doors = [site.front_door for site in stack.sites if site.front_door]
    if stack.browser and doors and not any(stack.browser in n.services and door in n.services
                                           for n in networks for door in doors):
        warnings.append("the browser shares no segment with any site, so it can open none of them")
    return Placement(networks=tuple(networks), schema_nodes=database, warnings=tuple(warnings))


def _services(ids: frozenset[str], stack: Stack, holds_db: bool) -> tuple[str, ...]:
    services = [server for server in stack.servers if policy.server_node(server) in ids]
    if policy.BROWSER_NODE in ids and stack.browser:
        services.append(stack.browser)
    for site in stack.sites:
        if policy.site_node(site.name) in ids:
            services += [service for service in (site.front_door, site.backend if holds_db else None) if service]
    return tuple(dict.fromkeys(services))
