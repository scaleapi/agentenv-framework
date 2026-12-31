"""The gateway environment provider: MCP servers and websites behind one agent-env gateway, on a VM or on Modal containers."""

from __future__ import annotations

import asyncio
import functools
import json
import math
import logging
import re
import secrets
import shlex
import time
import warnings
from collections import Counter
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field, replace
from datetime import datetime, timezone
from typing import TYPE_CHECKING, Optional

import httpx
import yaml
from agentenv_protocol.client import control_headers
from agentenv_protocol.website import (
    SESSION_SECRET_ENV,
    SITE_READY_TIMEOUT_S,
    WEBSITE_EXTENSION_URI,
    WEBSITE_READY_OP,
    WEBSITE_SETTINGS_ENV,
    WebsiteReadiness,
    website_readiness,
)

from agent_env.artifact.artifacts.docker_image import pull_problem
from agent_env.attribution import Attribution
from agent_env.config import get_config
from agent_env.config.errors import ConfigError
from agent_env.env import topology as env_topology
from agent_env.env.door_headers import slot_token_headers
from agent_env.env.env import DeployedGatewayEnv, _mcp_url
from agent_env.env.gateway import AGENT_ENV_GATEWAY_MCP_PORT, ExternalChild, GatewayMode
from agent_env.env.gateway.console_session import frame_ancestor_problem
from agent_env.env.gateway.constants import (
    CLOCK_FOLLOWERS_ENV,
    COMPUTERS_ENV,
    CONSOLE_FRAME_ANCESTORS_ENV,
    CONSOLE_URLS_ENV,
    CHILD_CONTROL_TOKENS_ENV,
    CONTROL_TOKEN_ENV,
    DEFAULT_MCP_SERVER_NAME,
    GATEWAY_PROVIDER_HEADERS_ENV,
    REQUIRE_ROLE_TOKENS_ENV,
    STATE_TOOL_NAME_CLASHES_KEY,
    WEBSITE_LISTED_BY_NAME_ENV,
    WEBSITE_NAMES_ENV,
    WELL_KNOWN_PATH,
    random_mcp_server_name,
    tool_name_clashes_text,
)
from agent_env.env.envs._settings import settings_environment
from agent_env.env.envs.service_db import (
    CONSOLE_SERVICE_NAMES,
    DATABASE_SERVICE_NAME,
    DB_MCP_SERVICE_NAME,
    PGWEB_SERVICE_NAME,
)
from agent_env.env.envs.computer.utils.boot import control_token as new_control_token
from agent_env.providers.env_providers import gateway_topology
from agent_env.providers.env_providers.constants import (
    AGENT_ENV_WEBSITE_BACKEND_PORT,
    AGENT_ENV_WEBSITE_BACKEND_SUFFIX,
    AGENT_ENV_WEBSITE_FRONTEND_SUFFIX,
    AGENT_ENV_WEBSITE_HEALTH_PATH,
    ENV_NETWORK,
    GATEWAY_SERVICE_NAME,
    GATEWAY_SERVICE_NAMES,
    SITES_NETWORK,
)
from agent_env.providers.sandbox_providers.slot_limits import SlotLimits, read_slot_limits
from agent_env.providers.env_providers.slot_compose import (
    pin_slot_images,
    resolv_conf_path,
    slot_compose,
    slot_resolv_conf,
)
from agent_env.providers.env_providers.shared_box_slot import (
    SLOT_DISK_SIZE_GB,
    ClaimRefused,
    SharedBoxSlot,
    SlotRefused,
    check_owner,
    check_slot_placement,
    claim_slot,
    new_claim,
    tear_down_slot,
)
from agent_env.providers.env_providers.stack_layout import DEFAULT_STACK_LAYOUT, StackLayout
from agent_env.providers.env_providers.env_provider import (
    DeployRefused,
    _SandboxEnvironmentProvider,
    _size_kwargs,
    _tool_names,
)
from agent_env.providers.sandbox_providers.chained_sandbox_provider import skip_refusing
from agent_env.providers.sandbox_providers.images import (
    asked,
    identities,
    identity_of,
    note_compose_images,
    note_image,
    of_artifact,
)
from agent_env.providers.sandbox_providers.local_docker.provider import remove_local_work_dir
from agent_env.providers.sandbox_providers.sandbox import RanImage, Sandbox, VmSandbox, port_bindings
from agent_env.providers.sandbox_providers.sandbox_provider import (
    SANDBOX_MODE_CONTAINER,
    SANDBOX_MODE_VM,
    Accepts,
    SandboxProvider,
    sandbox_request_header_names,
)
from agent_env.store.image_store.oci_registry_credentials import image_reference_problem

if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable

    from agent_env.artifact import DockerImageArtifact
    from agent_env.env.env import DeployedEnv, Env
    from agent_env.env.envs.mcp_server import MCPServerEnv
    from agent_env.env.envs.website import WebsiteEnv
    from agent_env.providers.env_state import DatabaseStateProvider, EnvStateInstance, LocalPostgresStoreSpec

logger = logging.getLogger(__name__)

_TRAJECTORY_READ_ATTEMPTS = 3

# A gateway deploy's website browser when its caller names none: the run's, for one with websites.
_THE_RUNS = object()

# How much of a service's output a failed deploy's error carries: enough for the end of a traceback.
_LOG_TAIL_LINES = 30
_LOG_LINE_CHARS = 300
# Gathering it may stall with the connection; past this, the deploy raises the error it had.
_DOWN_SERVICES_TIMEOUT_S = 60.0
_DOOR_PROBE_TIMEOUT_S = 5

# What Docker says when its address pools hold no subnet for another network, in current and older releases.
_ADDRESS_POOLS_EXHAUSTED = ("all predefined address pools have been fully subnetted",
                            "could not find an available, non-overlapping IPv4 address pool")

# MCP server health-check budget. Some servers wait on an upstream before they bind; a server
# that is up passes its first probe, so the long start period only delays failing a broken one.
MCP_HC_RETRIES = 30

MCP_HC_START_PERIOD = "60s"

WEBSITE_READY_TIMEOUT_S = SITE_READY_TIMEOUT_S
WEBSITE_READY_MARGIN_S = 30.0
WEBSITE_READY_POLL_S = 2.0


@dataclass
class MCPServerConfig:
    """Configuration for an MCP server in a gateway deployment."""

    image: str
    environment_name: str
    extra_env_vars: dict[str, str] | None = None
    networks: tuple[str, ...] = (ENV_NETWORK,)
    settings: dict = field(default_factory=dict)
    secret_settings: tuple[str, ...] = ()
    # The website browser a deploy with websites runs among its servers, which the env's topology places with the sites.
    # ``networks=(SITES_NETWORK,)`` is the deprecated way to say so; ``networks`` no longer places a server.
    website_browser: bool = False

    def __post_init__(self) -> None:
        self.networks = tuple(self.networks)
        if self.networks not in ((ENV_NETWORK,), (SITES_NETWORK,)):
            raise ValueError(f"MCP server {self.environment_name!r}: networks is {(ENV_NETWORK,)}, or "
                             f"{(SITES_NETWORK,)} for the website browser, not {self.networks!r}; the env's "
                             "topology places a server in any other network")
        if self.networks == (SITES_NETWORK,) and not self.website_browser:
            warnings.warn("MCPServerConfig(networks=('website-network',)) is deprecated: pass website_browser=True",
                          DeprecationWarning, stacklevel=3)
            self.website_browser = True
        self.networks = (SITES_NETWORK,) if self.website_browser else (ENV_NETWORK,)


async def _check_slot_caps(sandbox: VmSandbox, layout: StackLayout, *, cpu: float | None,
                           memory_mb: int | None) -> SlotLimits:
    """The caps of slot ``layout``'s cgroup, once they hold the env's own ``cpu`` and ``memory_mb``. Caps below them
    raise ``SlotRefused``, leaving the slot as it is."""
    limits = await read_slot_limits(sandbox, layout.slot_index)
    if (cpu is not None and cpu > limits.cpus) or (memory_mb is not None and memory_mb > limits.memory_mb):
        raise SlotRefused(f"Can't deploy into slot {layout.compose_project} of {sandbox.sandbox_id}: the env asks for "
                          f"{cpu} CPUs and {memory_mb} MiB, and the slot is capped at {limits.cpus} CPUs and "
                          f"{limits.memory_mb} MiB")
    return limits


async def _refuse_open_door(sandbox: VmSandbox, port: int) -> None:
    """Raise unless the door on ``port`` answers a request without the slot's token with 401."""
    _, status, stderr = await sandbox.exec_with_output(
        "curl", "-s", "--max-time", str(_DOOR_PROBE_TIMEOUT_S), "-o", "/dev/null", "-w", "%{http_code}",
        f"http://localhost:{port}{WELL_KNOWN_PATH}")
    if status.strip() != "401":
        raise RuntimeError(f"The door of {sandbox.sandbox_id} on port {port} answered a request without its token with "
                           f"{status.strip() or stderr.strip()!r}, not 401")


@dataclass
class DeployedGateway:
    """Result of a gateway deployment."""

    gateway_url: str
    mcp_url: str
    db_web_gateway_url: str | None = None
    db_mcp_gateway_url: str | None = None
    website_frontend_urls: dict[str, str] | None = None
    mcp_server_name: str | None = None
    # Ids of the EnvStateInstance record(s) this deploy acquired; the caller records them
    # on DeployedGatewayEnv.env_state_instance_ids. One entry today (one backend per deploy).
    env_state_instance_ids: list[str] = field(default_factory=list)
    # The env card the readiness probe read, and when (ISO 8601, UTC).
    environment_card: dict | None = None
    environment_card_read_at_utc: str | None = None
    # The token the gateway's control routes take, which the record keeps; None for a gateway started without one.
    control_token: str | None = None
    # The token a slot's door takes on every request to the slot's ports, which the record keeps; None for the default stack.
    door_token: str | None = None


@dataclass
class WebsiteConfig:
    """Configuration for a website in a gateway deployment: its server image, which serves the site's pages and API and
    says when it's ready by its card's ``website/v1`` ``ready`` (``health_path``, deprecated, for a site whose card
    has none), and a deprecated separate frontend image for a site built on one."""

    backend_image: str
    frontend_image: str | None
    environment_name: str
    health_path: str = AGENT_ENV_WEBSITE_HEALTH_PATH
    # A live site's server serves no pages, so the gateway gives it no site route; ``settings`` are handed to its
    # server, each ``secret:`` or ``env:`` reference resolved only as the compose file is written.
    live: bool = False
    settings: dict = field(default_factory=dict)
    # How long its server may take from its container starting to ready, which its health check allows before it counts
    # a failure and the deploy waits, and its server's /dev/shm in MiB; None keeps the gateway's own and Docker's.
    ready_timeout_s: float | None = None
    shm_mb: int | None = None
    # The names its env stores, one of which it takes as its Host when a client reaches it there (its card's stand in
    # for none), and whether list_website_urls gives it at its first name, as a browser computer opens it.
    domains: tuple[str, ...] = ()
    listed_by_name: bool = False


@dataclass
class SidecarConfig:
    """A plain co-deployed container on the gateway that is *not* an MCP server.

    Rendered into the gateway's docker-compose as its own service, with its env
    (secrets included) injected via the compose ``environment:`` block — so nothing
    lands on a ``docker run`` command line / the host process table — and its port
    published on the VM host so callers can reach it over the sandbox tunnel.

    ``image_artifact`` is side-loaded onto the VM from the object store exactly like the
    MCP server images (``load_docker_images``): no external-registry pull happens at
    ``docker compose up`` time, so the deploy has no registry dependency or ``docker login``.
    """

    environment_name: str
    image_artifact: "DockerImageArtifact"
    container_port: int
    host_port: int
    env: dict[str, str] | None = None
    restart: str = "unless-stopped"

    @property
    def image(self) -> str:
        """The local image tag compose references — the same tag ``load_docker_images``
        restores on the VM (the artifact's agent-env image name)."""
        return self.image_artifact.image_name


async def _console_answer(client: httpx.AsyncClient, url: str, headers: dict[str, str]) -> int | str:
    """The status ``url`` answers, or the name of the error when it doesn't answer. A console still booting, or a
    sandbox tunnel dropping a connection, leaves a timeout, a connection error or a 502-504, so such an answer is asked
    again, ``_CONSOLE_ATTEMPTS`` times in all."""
    answer: int | str = "unasked"
    for attempt in range(_CONSOLE_ATTEMPTS):
        if attempt:
            await asyncio.sleep(_CONSOLE_RETRY_PAUSE_S)
        try:
            answer = (await client.get(url, headers=headers)).status_code
            if answer not in (502, 503, 504):
                return answer
        except httpx.TransportError as e:
            answer = type(e).__name__
        except httpx.HTTPError as e:
            return type(e).__name__
    return answer


class EnvironmentGatewayProvider(_SandboxEnvironmentProvider):
    """Provider for creating gateway deployments."""

    type = "gateway"
    record_class = DeployedGatewayEnv
    supports_topology = True
    _topology: dict | None = None

    @staticmethod
    def in_vm(sandbox_provider: SandboxProvider) -> bool:
        """Whether a deploy on ``sandbox_provider`` runs in a VM, as one on a provider that creates VMs does; on one
        that doesn't, the gateway and each server run in a container of their own, on the provider's private network."""
        return SANDBOX_MODE_VM in sandbox_provider.SUPPORTED_SANDBOX_MODES

    @classmethod
    def accepts(cls, sandbox_provider: SandboxProvider) -> Accepts:
        """The images a deploy on ``sandbox_provider`` runs: in a VM, any it loads; in containers, those the provider's
        containers run, as it prepares each (its servers', the gateway's and its service-db's)."""
        if cls.in_vm(sandbox_provider):
            return Accepts.LOADABLE
        return sandbox_provider.CONTAINER_ACCEPTS

    @classmethod
    def sandbox_problem(cls, sandbox_provider: SandboxProvider, *, websites: bool, segments: bool = False) -> str | None:
        """Why a deploy, with ``websites`` or without, can't run on ``sandbox_provider``, or None when it can."""
        if cls.in_vm(sandbox_provider):
            return None
        if not sandbox_provider.PRIVATE_NETWORK:
            return "creates no VM, and can't put the gateway's containers on a private network"
        if websites:
            return "runs the gateway in containers, and they can't serve websites"
        if segments:
            return ("runs each of the gateway's containers on a sandbox of its own, so it doesn't support the segments "
                    "the env's topology sets; deploy on a VM sandbox instead")
        return None

    def __init__(self):
        super().__init__()
        self._sandbox: Sandbox | None = None
        self._db_sandbox: Sandbox | None = None
        self._pgweb_sandbox: Sandbox | None = None
        self._db_mcp_sandbox: Sandbox | None = None
        # Set by _deploy_gateway (external instance) or _build_local_store (local) on deploy, and by _reattach
        self._state_provider: "DatabaseStateProvider | None" = None
        self._state_instance: "EnvStateInstance | None" = None
        self._slot_claim: str | None = None

    @property
    def sandbox(self) -> Sandbox | None:
        return self._sandbox

    async def close(self) -> None:
        """End what this provider deployed. A slot's stack is torn down first, leaving its shared VM and the other slots
        running; a teardown that fails raises, so the caller keeps the provider for another close. A slot whose claim
        this provider doesn't know is left as it is, as it may hold a later deploy's stack."""
        if self._stack_layout.is_slot and self._sandbox is not None:
            if self._slot_claim is None:
                logger.warning(f"Slot {self._stack_layout.compose_project} on {self._sandbox.sandbox_id} isn't torn "
                               f"down: its record names no claim, so it may hold another deploy's stack")
            else:
                await tear_down_slot(self._sandbox, self._stack_layout, self._slot_claim)
            self._sandbox = None
        if self._state_provider is not None and self._state_instance is not None:
            try:
                await self._state_provider.teardown(self._state_instance)
            except Exception as e:
                logger.warning(f"Failed to tear down state backend {type(self._state_provider).__name__}: {e}")
            finally:
                self._state_provider = None
                self._state_instance = None
        await super().close()
        self._db_sandbox = None
        self._pgweb_sandbox = None
        self._db_mcp_sandbox = None

    async def install_changelog_triggers(self, environment_name: str) -> None:
        """Install audit triggers on the given service schema.

        Thin shim over the state provider (which owns the changelog SQL). The provider +
        instance are set by ``_build_local_store``/``_deploy_gateway`` (deploy) or ``_reattach``
        (reattach); when neither ran (no state store wired — e.g. a standalone env reattached without one) this is
        a no-op, skipping rather than guessing a local backend.
        """
        from agent_env.providers.env_state import DatabaseStateProvider

        state_provider, state_instance = self._state_provider, self._state_instance
        if state_provider is None or state_instance is None:
            logger.debug("install_changelog_triggers: no state provider/instance set; skipping")
            return
        if not isinstance(state_provider, DatabaseStateProvider):
            return

        if self._db_sandbox is not None:
            async def store_exec(argv: list[str]) -> tuple[int, str, str]:
                return await self._db_sandbox.exec_with_output(*argv)
        else:
            store_name = state_provider.env_state_docker_service_name()

            async def store_exec(argv: list[str]) -> tuple[int, str, str]:
                return await self._sandbox.exec_with_output(
                    "sudo", *self._stack_layout.compose_argv,
                    "exec", "-T", store_name, *argv,
                )

        try:
            await state_provider.install_changelog_triggers(
                environment_name, instance=state_instance, store_exec=store_exec,
            )
            logger.info(f"Changelog triggers installed for schema '{environment_name}'")
        except Exception as e:
            logger.warning(f"Failed to install changelog triggers for schema '{environment_name}': {type(e).__name__}: {e}")

    def _all_environments(self, mcp_servers, website_configs, topology: dict | None = None) -> list[str]:
        """The DB-client services (one schema each) for a deploy: the MCP servers other than the website browser,
        and the website backends, that share a segment with the database, deduped. This is the authoritative list: it drives the rendered compose,
        the local store's schemas and the state provider's ``prepare``."""
        placement = self._placement(mcp_servers, website_configs, topology=topology)
        return list(dict.fromkeys(
            [s.environment_name for s in mcp_servers if placement.server_gets_schema(s.environment_name)]
            + [wc.environment_name for wc in (website_configs or []) if placement.site_gets_schema(wc.environment_name)]
        ))

    def _placement(self, mcp_servers: list[MCPServerConfig], website_configs: list[WebsiteConfig] | None = None,
                   sidecars: list[SidecarConfig] | None = None, *, topology: dict | None,
                   store_in_stack: bool = True) -> gateway_topology.Placement:
        browser = next((s.environment_name for s in mcp_servers if s.website_browser), None)
        stack = gateway_topology.Stack(
            servers=tuple(s.environment_name for s in mcp_servers if not s.website_browser),
            sites=tuple(gateway_topology.Site(
                name=wc.environment_name, backend=f"{wc.environment_name}-{AGENT_ENV_WEBSITE_BACKEND_SUFFIX}",
                frontend=f"{wc.environment_name}-{AGENT_ENV_WEBSITE_FRONTEND_SUFFIX}" if wc.frontend_image else None,
                live=wc.live) for wc in (website_configs or [])),
            browser=browser, sidecars=tuple(sc.environment_name for sc in (sidecars or [])),
            store_in_stack=store_in_stack,
        )
        return gateway_topology.realize(topology, stack)

    def _placed_store(self, mcp_servers, website_configs, sidecars, state_provider, state_instance, *,
                      host_port, host_ips, topology: dict | None) -> tuple[list[str], gateway_topology.Placement]:
        names = self._all_environments(mcp_servers, website_configs, topology)
        lines = state_provider.render_compose_containers(names, instance=state_instance, host_port=host_port, host_ips=host_ips)
        placement = self._placement(mcp_servers, website_configs, sidecars, topology=topology, store_in_stack=bool(lines))
        if placement.db_networks != (ENV_NETWORK,) and lines:
            if not state_provider.renders_on_networks:
                raise ValueError(f"State store {type(state_provider).__name__} can't place its containers on the networks "
                                 f"the env's topology puts {env_topology.DB} on ({', '.join(placement.db_networks)}); keep "
                                 f"{env_topology.DB} in the env segment alone, or deploy on a store that can")
            lines = state_provider.render_compose_containers(names, instance=state_instance, host_port=host_port,
                                                             host_ips=host_ips, networks=placement.db_networks)
        return lines, placement

    def create_docker_compose(
        self,
        mcp_servers: list[MCPServerConfig],
        gateway_image: str = "env-gateway",
        gateway_port: int = AGENT_ENV_GATEWAY_MCP_PORT,
        website_configs: list[WebsiteConfig] | None = None,
        expose_gateway_port: bool = True,
        gateway_mode: GatewayMode = GatewayMode.PERFORMANCE,
        sidecars: list[SidecarConfig] | None = None,
        *,
        state_provider: "DatabaseStateProvider",
        state_instance: "EnvStateInstance",
        host_port: Optional[Callable[[int], int]] = None,
        host_ips: tuple[str, ...] = (),
        extra_hosts: tuple[str, ...] = (),
        mcp_server_name: str | None = None,
        external_children: tuple[ExternalChild, ...] = (),
        control_token: str | None = None,
        stack_layout: StackLayout = DEFAULT_STACK_LAYOUT,
        door_token: str | None = None,
        require_role_tokens: bool = False,
        topology: dict | None = None,
    ) -> str:
        """Generate docker-compose.yml content for a gateway deployment onto a VM/laptop/arbitrary machine.

        For a slot's ``stack_layout``, the default stack's file refitted to the slot's walls, its ports behind a door
        that takes ``door_token`` (``slot_compose``).

        Supports MCP servers, websites, or both. The gateway receives WEBSITE_URLS env var for discovery. ``topology``
        is the env's (``MultiEnv.topology``), which places every service on its segments' networks; None is the default.

        Args:
            mcp_servers: List of MCP server configurations for internal servers.
            gateway_image: Docker image for the gateway.
            gateway_port: Port to expose for the gateway.
            website_configs: Optional list of website configurations (frontend + backend pairs).

        Returns:
            docker-compose.yml content as a string.

        Example output for mcp_servers=[MCPServerConfig("mcp-slack", "slack")]
        and website_configs=[WebsiteConfig("slack-web-be", "slack-web-fe", "slack")]
        (using AGENT_ENV_GATEWAY_MCP_PORT=18765):

            services:
              servicedb:
                image: public.ecr.aws/docker/library/postgres:16-alpine
                command: ["postgres", "-c", "max_connections=300"]
                environment:
                  - POSTGRES_USER=agentenv
                  - POSTGRES_PASSWORD=agentenv
                  - POSTGRES_DB=agentenv
                healthcheck:
                  test: ["CMD-SHELL", "pg_isready -U agentenv"]
                  interval: 5s
                  timeout: 5s
                  retries: 5
                volumes:
                  - ./init-schemas.sql:/docker-entrypoint-initdb.d/init-schemas.sql
                networks:
                  - env-network

              slack:
                image: mcp-slack
                depends_on:
                  servicedb:
                    condition: service_healthy
                environment:
                  - MCP_HOST=0.0.0.0
                  - MCP_PORT=<gateway_port>
                  - SERVICE_NAME=slack
                  - ENVIRONMENT_NAME=slack
                  - DATABASE_URL=postgresql://agentenv:agentenv@servicedb:5432/agentenv?options=-c%20search_path%3D%22slack%22,public
                networks:
                  - env-network

              gateway:
                image: env-gateway
                depends_on:
                  - slack
                environment:
                  - MCP_HOST=0.0.0.0
                  - MCP_PORT=<gateway_port>
                  - MCP_SERVER_NAME=crm
                  - INTERNAL_MCP_SERVERS=slack
                  - INTERNAL_MCP_PORT=<gateway_port>
                  - WEBSITE_URLS=http://slack-website-frontend:80
                  - REST_PROXY_URLS=slack=http://slack-website-backend:8000
                ports:
                  - "<gateway_port>:<gateway_port>"
                networks:
                  - env-network

              slack-website-backend:
                image: slack-web-be
                depends_on:
                  servicedb:
                    condition: service_healthy
                environment:
                  - DATABASE_URL=postgresql://agentenv:agentenv@servicedb:5432/agentenv?options=-c%20search_path%3D%22slack%22,public
                  - SERVICE_NAME=slack
                  - ENVIRONMENT_NAME=slack
                  - PYTHONUNBUFFERED=1
                healthcheck:
                  test: ["CMD", "curl", "-f", "http://localhost:8000/api/health"]
                  interval: 10s
                  timeout: 5s
                  start_period: 30s
                  retries: 3
                networks:
                  - env-network

              slack-website-frontend:
                image: slack-web-fe
                depends_on:
                  slack-website-backend:
                    condition: service_healthy
                networks:
                  - env-network

            networks:
              env-network:
                driver: bridge
        """
        problems = _compose_name_problems(mcp_servers, website_configs, sidecars, images=(gateway_image,))
        if mcp_server_name and ("\n" in mcp_server_name or "\r" in mcp_server_name):
            problems.append(f"MCP server name {mcp_server_name!r} must be one line")
        if problems:
            raise ValueError(f"Can't render the gateway's docker-compose.yml: {'; '.join(problems)}")
        lines = ["services:"]

        store_lines, placement = self._placed_store(mcp_servers, website_configs, sidecars, state_provider,
                                                    state_instance, host_port=host_port, host_ips=host_ips,
                                                    topology=topology)
        for warning in placement.warnings:
            logger.warning("topology: %s", warning)
        lines.extend(store_lines)
        store_dep_lines = state_provider.docker_service_dependency()

        # Add internal server services
        website_configs = website_configs or []
        website_backend_servers = {
            wc.environment_name: f"{wc.environment_name}-{AGENT_ENV_WEBSITE_BACKEND_SUFFIX}"
            for wc in website_configs
        }
        for server in mcp_servers:
            lines.extend([
                f"  {server.environment_name}:",
                f"    image: {server.image}",
            ])
            uses_database = placement.server_gets_schema(server.environment_name)
            dep_lines = list(store_dep_lines) if uses_database else []
            if server.environment_name in website_backend_servers:
                dep_lines += [
                    f"      {website_backend_servers[server.environment_name]}:",
                    "        condition: service_healthy",
                ]
            if dep_lines:
                lines.append("    depends_on:")
                lines.extend(dep_lines)
            lines.extend([
                "    environment:",
                "      - MCP_HOST=0.0.0.0",
                f"      - MCP_PORT={gateway_port}",
                # Both names are injected during the service_name -> environment_name
                # migration. The SDK resolves identity from ENVIRONMENT_NAME
                # (then the card's own name) and no longer consults SERVICE_NAME; it stays
                # only for images that read it themselves, and a later pass drops it.
                f"      - SERVICE_NAME={server.environment_name}",
                f"      - ENVIRONMENT_NAME={server.environment_name}",
            ])
            if uses_database:
                db_url = state_provider.url_for_environment(server.environment_name, instance=state_instance)
                lines.append(f"      - DATABASE_URL={db_url}")
            if server.extra_env_vars:
                lines.extend(_environment_line(key, value) for key, value in server.extra_env_vars.items())
            lines.extend(_environment_lines(settings_environment(server.settings)))
            lines.extend([
                "    healthcheck:",
                f'      test: ["CMD-SHELL", "python3 -c \\"import socket; s=socket.create_connection((\'localhost\',{gateway_port}),2); s.close()\\""]',
                "      interval: 5s",
                "      timeout: 5s",
                f"      retries: {MCP_HC_RETRIES}",
                f"      start_period: {MCP_HC_START_PERIOD}",
                *_network_lines(*placement.of(server.environment_name)),
                "",
            ])

        # Add gateway service
        mcp_server_names = [s.environment_name for s in mcp_servers]
        lines.extend([
            f"  {GATEWAY_SERVICE_NAME}:",
            f"    image: {gateway_image}",
        ])
        dep_lines = list(store_dep_lines)
        for name in mcp_server_names:
            dep_lines += [f"      {name}:", "        condition: service_healthy"]
        for backend_name in website_backend_servers.values():
            dep_lines += [f"      {backend_name}:", "        condition: service_healthy"]
        if dep_lines:
            lines.append("    depends_on:")
            lines.extend(dep_lines)
        server_name = (mcp_server_name or DEFAULT_MCP_SERVER_NAME).replace("$", "$$")  # compose would interpolate a bare $
        gateway_env = [
            "      - MCP_HOST=0.0.0.0",
            f"      - MCP_PORT={gateway_port}",
            f"      - MCP_SERVER_NAME={server_name}",
            f"      - INTERNAL_MCP_SERVERS={','.join([*mcp_server_names, *(f'{c.name}={c.mcp_url}' for c in external_children)])}",
            f"      - INTERNAL_MCP_PORT={gateway_port}",
            "      - GATEWAY_TRAJECTORY_FILE=/var/log/agentenv/trajectory.jsonl",
        ]
        # Build REST_PROXY_URLS: mcp-{name} for MCP servers + {name} for website backends. An MCP server's card and
        # extensions are read on its MCP port, the website browser's included, as the containers deploy reads them.
        rest_proxy_urls = [f"mcp-{server.environment_name}=http://{server.environment_name}:{gateway_port}"
                           for server in mcp_servers]
        if website_configs:
            website_urls = ",".join(
                f"{wc.environment_name}=http://{wc.environment_name}-{AGENT_ENV_WEBSITE_FRONTEND_SUFFIX}:80"
                if wc.frontend_image else
                f"{wc.environment_name}=http://{wc.environment_name}-{AGENT_ENV_WEBSITE_BACKEND_SUFFIX}:{AGENT_ENV_WEBSITE_BACKEND_PORT}"
                for wc in website_configs if not wc.live
            )
            if website_urls:
                gateway_env.append(f"      - WEBSITE_URLS={website_urls}")
            if names := ",".join(f"{wc.environment_name}={'|'.join(wc.domains)}"
                                 for wc in website_configs if wc.domains and not wc.live):
                gateway_env.append(f"      - {WEBSITE_NAMES_ENV}={names}")
            if listed := ",".join(wc.environment_name for wc in website_configs if wc.listed_by_name and not wc.live):
                gateway_env.append(f"      - {WEBSITE_LISTED_BY_NAME_ENV}={listed}")
            for wc in website_configs:
                rest_proxy_urls.append(
                    f"{wc.environment_name}=http://{wc.environment_name}-{AGENT_ENV_WEBSITE_BACKEND_SUFFIX}:{AGENT_ENV_WEBSITE_BACKEND_PORT}"
                )
        rest_proxy_urls += [f"{child.name}={child.base_url}" for child in external_children]
        if rest_proxy_urls:
            gateway_env.append(f"      - REST_PROXY_URLS={','.join(rest_proxy_urls)}")
        gateway_env.append(f"      - GATEWAY_MODE={gateway_mode.value}")
        gateway_env.append(f"      - SERVICE_DB_URL={state_provider.base_url(state_instance)}")
        gateway_env.extend(f"      - {key}={value}" for key, value in consoles_environment(state_provider.console_urls()).items())
        gateway_env.extend(f"      - {key}={value}" for key, value in control_token_environment(control_token).items())
        gateway_env.extend(f"      - {key}={value}" for key, value in role_tokens_environment(require_role_tokens).items())
        gateway_env.extend(f"      - {key}={value}" for key, value in clock_followers_environment(external_children).items())
        gateway_env.extend(f"      - {key}={value}"
                           for key, value in child_control_tokens_environment(external_children).items())
        gateway_env.extend(f"      - {key}={value}" for key, value in computers_environment(external_children).items())
        if provider_headers := sandbox_request_header_names():
            gateway_env.append(f"      - {GATEWAY_PROVIDER_HEADERS_ENV}={','.join(provider_headers)}")
        publish = host_port or (lambda port: port)
        exposed_gateway_ports = []
        if expose_gateway_port:
            exposed_gateway_ports.extend([
                "    ports:",
                *(f'      - "{spec}"' for spec in port_bindings(host_ips, publish(gateway_port), gateway_port)),
            ])
        # The gateway calls out to agents, as a trigger's executor, through the host.
        gateway_extra_hosts = ["    extra_hosts:", *(f'      - "{entry}"' for entry in extra_hosts)] if extra_hosts else []
        lines.extend([
            "    environment:",
            *gateway_env,
            *exposed_gateway_ports,
            *gateway_extra_hosts,
            "    restart: on-failure",
            "    healthcheck:",
            f'      test: ["CMD-SHELL", "python3 -c \\"import socket; s=socket.create_connection((\'localhost\',{gateway_port}),2); s.close()\\""]',
            "      interval: 15s",
            "      timeout: 5s",
            "      retries: 10",
            "      start_period: 15s",
            *_network_lines(*placement.names),
            "",
        ])

        # Add website services
        for wc in website_configs:
            backend_name = f"{wc.environment_name}-{AGENT_ENV_WEBSITE_BACKEND_SUFFIX}"
            frontend_name = f"{wc.environment_name}-{AGENT_ENV_WEBSITE_FRONTEND_SUFFIX}"
            lines.extend([
                f"  {backend_name}:",
                f"    image: {wc.backend_image}",
            ])
            database_lines = []
            if placement.site_gets_schema(wc.environment_name):
                lines.append("    depends_on:")
                lines.extend(store_dep_lines)
                db_url = state_provider.url_for_environment(wc.environment_name, instance=state_instance)
                database_lines = [f"      - DATABASE_URL={db_url}"]
            lines.extend([
                "    environment:",
                *database_lines,
                f"      - SERVICE_NAME={wc.environment_name}",
                f"      - ENVIRONMENT_NAME={wc.environment_name}",
                f"      - PORT={AGENT_ENV_WEBSITE_BACKEND_PORT}",
                f"      - {SESSION_SECRET_ENV}={secrets.token_hex(32)}",
                "      - PYTHONUNBUFFERED=1",
                *_settings_lines(wc.settings),
                "    healthcheck:",
                f'      test: ["CMD-SHELL", {json.dumps(_http_probe(AGENT_ENV_WEBSITE_BACKEND_PORT, WELL_KNOWN_PATH, wc.health_path))}]',
                "      interval: 10s",
                "      timeout: 5s",
                f"      start_period: {_seconds(wc.ready_timeout_s) if wc.ready_timeout_s else '30s'}",
                "      retries: 3",
                *([f"    shm_size: {wc.shm_mb}m"] if wc.shm_mb else []),
                *_network_lines(*placement.of(backend_name)),
                "",
            ])
            if not wc.frontend_image:
                continue
            lines.extend([
                f"  {frontend_name}:",
                f"    image: {wc.frontend_image}",
                "    depends_on:",
                f"      {backend_name}:",
                "        condition: service_healthy",
                *_network_lines(*placement.of(frontend_name)),
                "",
            ])

        # Add sidecar services.
        # Secrets go through the compose environment block, never a docker-run command line.
        for sc in sidecars or []:
            lines.extend([
                f"  {sc.environment_name}:",
                f"    image: {sc.image}",
            ])
            if sc.env:
                lines.append("    environment:")
                lines.extend(_environment_line(key, value) for key, value in sc.env.items())
            lines.extend([
                "    ports:",
                *(f'      - "{spec}"' for spec in port_bindings(host_ips, publish(sc.host_port), sc.container_port)),
                f"    restart: {sc.restart}",
                *_network_lines(*placement.of(sc.environment_name)),
                "",
            ])

        # Add networks
        lines.extend([
            "networks:",
            *(line for network in placement.names for line in (f"  {network}:", "    driver: bridge")),
        ])
        if stack_layout.is_slot:
            return slot_compose("\n".join(lines), stack_layout, door_image=gateway_image, door_token=door_token)
        return "\n".join(lines)

    async def deploy(
        self,
        env: Env,
        sandbox_provider: SandboxProvider,
        *,
        gateway_mode: GatewayMode = GatewayMode.PERFORMANCE,
        env_state_type: str | None = None,
        env_state_instance_id: str | None = None,
        ttl_seconds: int = 10800,
        disk_size_gb: float = 10,
        cpu: float | None = None,
        memory_mb: int | None = None,
        attribution: Optional[Attribution] = None,
        artifact_id: str | None = None,
        artifact_version: int | None = None,
        children: "Callable[[Optional[str]], Awaitable[list[ExternalChild]]] | None" = None,
        slot: SharedBoxSlot | None = None,
        require_role_tokens: bool = False,
    ) -> DeployedGatewayEnv:
        """A gateway in front of the env, with the state store it acquires (local Postgres by default); returns the record.

        With ``slot``, the stack goes into that slot of a shared box, reattached by its id, on that box's backend. It is
        refused unless the box's walls are verified and the slot has its capped cgroup. What a caller does when a deploy
        into a slot fails depends on its error's type (``shared_box_slot``).

        A MultiEnv's gateway fronts its MCP servers and websites, a WebsiteEnv's its website, and any other env's its one MCP server.
        ``children`` starts the env's children that run on sandboxes of their own, given the gateway's address where it's
        known before the gateway starts and the gateway's control token, which their framework-only routes take and the
        gateway passes on to them alone, and returns them; the gateway starts once they have, fronting them too.
        With ``require_role_tokens`` the gateway serves a role other than the default one only to a request that presents
        the role's token, which the record gives (``role_headers``), or the control token.
        """
        from agent_env.config import get_config, service_db_env_id
        from agent_env.env.env import Env
        from agent_env.providers import build_sandbox_provider
        from agent_env.providers.env_state import LOCAL_POSTGRES_STATE_TYPE, acquire_state_for_deploy

        fronted = _fronted(env)
        if problems := (_compose_name_problems(fronted.mcp_servers, fronted.website_configs)
                        or _segment_problems(fronted)):
            raise ValueError(f"Can't deploy {env.id!r} behind a gateway: {'; '.join(problems)}")
        segments = not env_topology.is_default(fronted.segments)
        if slot is not None and disk_size_gb != SLOT_DISK_SIZE_GB:
            raise SlotRefused(f"Can't deploy {env.id!r} into a slot with a {disk_size_gb} GB disk: a slot shares its "
                              f"box's disk, so only a deploy with the default {SLOT_DISK_SIZE_GB} GB goes into one")
        if slot is not None and segments:
            raise SlotRefused(f"Can't deploy {env.id!r} into a slot: a slot has subnets only for the built-in env and "
                              f"sites segments, not {sorted(env_topology.named_segments(fronted.segments))}")
        if segments:
            def refusal(link: SandboxProvider) -> str | None:
                problem = self.sandbox_problem(link, websites=bool(fronted.website_configs), segments=True)
                return f"which {problem}" if problem else None
            sandbox_provider = skip_refusing(sandbox_provider, refusal, what=f"{env.id!r} behind a gateway")
        placement = {}
        slot_provider = None
        if slot is not None:
            sandbox_provider = slot_provider = build_sandbox_provider(slot.sandbox_type)
        try:
            if slot is not None:
                placement = {"existing_sandbox": await slot.box(sandbox_provider), "stack_layout": slot.layout,
                             "slot_owner": slot.owner}
            state_instance = await acquire_state_for_deploy(
                env_state_type=env_state_type, ttl_seconds=ttl_seconds, name_hint=env.id,
                env_state_instance_id=env_state_instance_id,
            )
            if state_instance is None or state_instance.state_type == LOCAL_POSTGRES_STATE_TYPE:
                Env.get(service_db_env_id(get_config()))  # the local store runs from it: check it before any sandbox
            deployed = await self._launch(
                sandbox_provider, env.id, state_instance=state_instance, mcp_servers=fronted.mcp_servers,
                mcp_server_images=fronted.mcp_server_images, website_configs=fronted.website_configs,
                website_images=fronted.website_images, mcp_server_name=fronted.mcp_server_name,
                gateway_mode=gateway_mode, ttl_seconds=ttl_seconds, disk_size_gb=disk_size_gb, cpu=cpu,
                memory_mb=memory_mb, attribution=attribution, children=children,
                website_browser=fronted.website_browser, control_token=new_control_token(),
                require_role_tokens=require_role_tokens, topology=fronted.segments, **placement,
            )
        finally:
            if slot_provider is not None:
                await slot_provider.close()
        return DeployedGatewayEnv(
            env_id=env.id,
            env_version=env.version,
            env_provider_type=self.type,
            gateway_url=deployed.gateway_url,
            sandbox_id=self._sandbox.sandbox_id, sandbox_type=self._sandbox.type,
            sandbox_ids=self._sandbox_ids(always_name_gateway=fronted.names_gateway_on_vm),
            db_web_gateway_url=deployed.db_web_gateway_url,
            db_mcp_gateway_url=deployed.db_mcp_gateway_url,
            environment_card_url=f"{deployed.gateway_url}{WELL_KNOWN_PATH}",
            environment_card=deployed.environment_card,
            environment_card_read_at_utc=deployed.environment_card_read_at_utc,
            website_frontend_urls=deployed.website_frontend_urls,
            gateway_mode=gateway_mode.value,
            require_role_tokens=require_role_tokens,
            env_state_instance_ids=deployed.env_state_instance_ids,
            control_token=deployed.control_token,
            stack_layout=self._stack_layout.to_record(),
            door_token=deployed.door_token,
            slot_claim={"box_id": slot.box_id, "claim": self._slot_claim} if slot is not None else None,
        )

    async def create_gateway(
        self,
        sandbox_provider: SandboxProvider,
        mcp_servers: list[MCPServerConfig],
        mcp_server_images: list[DockerImageArtifact],
        gateway_port: int = AGENT_ENV_GATEWAY_MCP_PORT,
        website_configs: list[WebsiteConfig] | None = None,
        website_images: list[DockerImageArtifact] | None = None,
        gateway_mode: GatewayMode = GatewayMode.PERFORMANCE,
        ttl_seconds: int = 10800,
        disk_size_gb: float = 10,
        cpu: float | None = None,
        memory_mb: int | None = None,
        existing_sandbox: Sandbox | None = None,
        env_id: str | None = None,
        state_instance: "EnvStateInstance | None" = None,
        sidecars: list[SidecarConfig] | None = None,
        mcp_server_name: str | None = None,
        *,
        attribution: Optional[Attribution] = None,
        control_token: str | None = None,
        require_role_tokens: bool = False,
    ) -> DeployedGateway:
        """Create and start a gateway from explicit topology, for a caller that builds its own record rather than calling ``deploy()``.

        ``state_instance`` is a pre-acquired *external* store handle (e.g. remote Postgres),
        provisioned upstream by the caller. ``None`` => local Postgres, which the gateway self-provisions
        (its store container's host doesn't exist until deploy). See ``_build_local_store``.

        ``existing_sandbox`` lets callers pre-allocate the gateway VM in parallel
        with other work and pass the handle in. VM-mode only — Modal container
        deploys manage their own sandbox lifecycle and reject this kwarg.

        ``mcp_server_name`` is the name the gateway presents on its card and as its MCP server; drawn as ``env`` +
        4 random digits when the env declares none; the record takes it from the gateway's card.

        ``control_token`` is the token the gateway's control routes take, which the caller's record must keep; without one
        they stay open. With ``require_role_tokens`` the gateway serves a role other than the default one only to a request
        that presents the role's token (``role_token``) or ``control_token``, which it then needs.
        """
        return await self._launch(
            sandbox_provider, env_id, state_instance=state_instance, mcp_servers=mcp_servers, mcp_server_images=mcp_server_images,
            gateway_port=gateway_port, website_configs=website_configs, website_images=website_images,
            gateway_mode=gateway_mode, ttl_seconds=ttl_seconds, disk_size_gb=disk_size_gb, cpu=cpu, memory_mb=memory_mb,
            existing_sandbox=existing_sandbox, sidecars=sidecars, mcp_server_name=mcp_server_name,
            attribution=attribution, control_token=control_token, require_role_tokens=require_role_tokens,
        )

    async def _launch(self, sandbox_provider: SandboxProvider, env_id: str | None, *, mcp_server_name: str | None = None, **gateway) -> DeployedGateway:
        """One gateway, deployed on the sandbox provider or each chained member in turn, then its tools probed."""
        attempt = functools.partial(
            self._deploy_gateway, **gateway,
            mcp_server_name=mcp_server_name or random_mcp_server_name(),  # drawn once, so every chained attempt presents the same name
        )
        earlier_sandbox = self._sandbox
        result = await self._run(sandbox_provider, env_id, attempt)
        try:
            await _probe_tools(env_id, result)
        except BaseException:  # a cancellation: the probe itself never raises
            if self._stack_layout.is_slot:
                await self._tear_down_failed_slot(gateway.get("existing_sandbox"))
            await self._terminate_new_sandbox(
                earlier_sandbox=earlier_sandbox, existing_sandbox=gateway.get("existing_sandbox"))
            await self.close()
            raise
        return result

    async def _terminate_new_sandbox(
        self, *, earlier_sandbox: Sandbox | None, existing_sandbox: Sandbox | None,
    ) -> None:
        """Terminate the sandbox a deploy that failed or was cancelled created, and remove a local one's work folder once
        it's down: no record names it yet, so no teardown would. Leaves alone an earlier deploy's sandbox, the caller's
        existing_sandbox, and the container sandboxes close() ends."""
        new_sandbox, self._sandbox = self._sandbox, earlier_sandbox
        if (new_sandbox is None or new_sandbox is earlier_sandbox or new_sandbox is existing_sandbox
                or new_sandbox in self._container_sandboxes):
            return
        try:
            await new_sandbox.terminate()
        except Exception as e:
            logger.warning(
                f"Failed to terminate {type(new_sandbox).__name__} {new_sandbox.sandbox_id} after a failed deploy: {e}")
            return
        if new_sandbox.ON_THIS_MACHINE:
            try:
                await asyncio.to_thread(remove_local_work_dir, new_sandbox.sandbox_id)
            except OSError as e:
                logger.warning(f"{new_sandbox.sandbox_id}'s work folder was not removed after a failed deploy: {e}")

    async def _deploy_via_vm(
        self,
        sandbox_provider: SandboxProvider,
        mcp_servers: list[MCPServerConfig],
        mcp_server_images: list[DockerImageArtifact],
        gateway_port: int,
        website_configs: list[WebsiteConfig] | None,
        website_images: list[DockerImageArtifact] | None,
        gateway_mode: GatewayMode,
        ttl_seconds: int,
        disk_size_gb: float,
        cpu: float | None = None,
        memory_mb: int | None = None,
        attribution: Optional[Attribution] = None,
        existing_sandbox: Sandbox | None = None,
        sidecars: list[SidecarConfig] | None = None,
        mcp_server_name: str | None = None,
        children: "Callable[[Optional[str]], Awaitable[list[ExternalChild]]] | None" = None,
        website_browser: "MCPServerEnv | None | object" = _THE_RUNS,
        control_token: str | None = None,
        require_role_tokens: bool = False,
    ) -> DeployedGateway:
        from agent_env.env.env import Env
        from agent_env.config import gateway_env_id, get_config

        website_configs = website_configs or []
        website_images = website_images or []
        sidecars = sidecars or []
        layout = self._stack_layout
        door_token = secrets.token_urlsafe(32) if layout.is_slot else None
        door = slot_token_headers(door_token)

        config = get_config()
        gateway_env = Env.get(gateway_env_id(config))

        if website_browser is _THE_RUNS:
            website_browser = run_website_browser() if website_configs else None
        if website_browser is not None:
            mcp_servers, mcp_server_images = _with_browser(mcp_servers, mcp_server_images, website_browser)
        if not env_topology.is_default(self._topology):  # refuses a store that can't keep it before the VM exists
            self._placed_store(mcp_servers, website_configs, sidecars, self._state_provider, self._state_instance,
                               host_port=None, host_ips=(), topology=self._topology)

        # Local Postgres also preloads its servicedb image set (servicedb + pgweb + db-mcp); an
        # external store has no co-deployed containers, and image pull dominates VM deploy latency.
        all_images = [
            gateway_env.docker_image_artifact,
            *mcp_server_images,
            *website_images,
            *[sc.image_artifact for sc in sidecars],  # sidecars side-load like MCP images (no registry pull)
        ]
        if self._needs_local_postgres:
            all_images += self._state_provider.store_images_to_load()
        # Every image is checked before the VM is created, so one it can't get leaves nothing to close.
        here = (existing_sandbox or sandbox_provider).ON_THIS_MACHINE
        if problems := [problem for image in all_images
                        if (problem := Accepts.LOADABLE.problem(image, on_this_machine=here))]:
            raise ValueError(f"Can't deploy a gateway on {type(sandbox_provider).__name__}, whose VM can't run its "
                             f"images: {'; '.join(problems)}")

        if existing_sandbox is not None:
            self._sandbox = existing_sandbox
        else:
            vm_kwargs: dict = {}
            if cpu is not None:
                vm_kwargs["cpu"] = cpu
            if memory_mb is not None:
                vm_kwargs["memory"] = memory_mb
            self._sandbox = await sandbox_provider.create_vm(
                exposed_ports=[gateway_port] + [sc.host_port for sc in sidecars],
                timeout=ttl_seconds,
                disk_size_gb=disk_size_gb,
                attribution=attribution,
                **vm_kwargs,
            )
        sandbox = self._sandbox

        def publish(port: int) -> int:
            return sandbox.host_port(layout.host_port(port))

        def tunnel_url(port: int) -> str | None:
            host_port = layout.host_port(port)
            url = sandbox.tunnel_urls.get(host_port)
            if url is None and layout.is_slot:
                raise RuntimeError(
                    f"Sandbox {sandbox.sandbox_id} has no tunnel for slot port {host_port} (container port {port}); "
                    "a shared VM must be created exposing every slot's ports"
                )
            return url
        if layout.is_slot:
            slot_image_tags = await sandbox.load_slot_images(all_images, layout)
        else:
            await sandbox.load_docker_images(all_images)

        # Compose declares the local_state service by name, so "standing up" is just naming the host;
        # the container is rendered into the compose and started on deploy.
        async def _stand_up(_spec):
            return DATABASE_SERVICE_NAME

        local_store_spec = (
            await self._build_local_store(
                mcp_servers, _stand_up, website_configs=website_configs, ttl_seconds=ttl_seconds
            )
            if self._needs_local_postgres else None
        )
        state_instance = self._state_instance

        # Stage 2 (prepare): create per-service schemas now that the final service list is known. The website browser
        # added above takes none. Local no-ops (its servicedb container runs the init script declaratively);
        # remote/external stores create schemas here.
        if self._state_provider is not None:
            await self._state_provider.prepare(
                self._all_environments(mcp_servers, website_configs, self._topology), instance=state_instance
            )

        compose = functools.partial(
            self.create_docker_compose,
            mcp_servers=mcp_servers,
            gateway_image=gateway_env.docker_image_artifact.image_name,
            gateway_port=gateway_port,
            website_configs=website_configs,
            gateway_mode=gateway_mode,
            sidecars=sidecars,
            state_provider=self._state_provider,
            state_instance=state_instance,
            host_port=publish,
            host_ips=sandbox.host_ips,
            extra_hosts=sandbox.extra_hosts,
            mcp_server_name=mcp_server_name,
            control_token=control_token,
            stack_layout=layout,
            door_token=door_token,
            topology=self._topology,
            require_role_tokens=require_role_tokens,
        )
        compose_content = compose()
        if layout.is_slot:
            compose_content = pin_slot_images(compose_content, slot_image_tags)
        services = _compose_services(compose_content)
        logger.info(f"Generated docker-compose.yml with {len(services)} services: {', '.join(services)}")

        # Write files to VM
        logger.info("Writing files to VM...")
        await sandbox.exec_script(f"mkdir -p {layout.app_dir}", max_retries=2)
        if layout.is_slot:
            code, box_resolv_conf, stderr = await sandbox.exec_with_output("cat", "/etc/resolv.conf")
            if code:
                raise RuntimeError(f"couldn't read /etc/resolv.conf on {sandbox.sandbox_id} (exit {code}): {stderr.strip()}")
            await self._write_file(sandbox, resolv_conf_path(layout), slot_resolv_conf(box_resolv_conf).rstrip("\n"))

        # Only local postgres needs its init script to be directly run by the gateway's servicedb
        # container; remote/external stores are already initialized upstream.
        if self._needs_local_postgres:
            init_script = local_store_spec.init_sql
            logger.info(f"Generated init-schemas.sql:\n{init_script}")
            await self._write_file(sandbox, layout.init_schemas_file, init_script)

        await self._write_file(sandbox, layout.compose_file, compose_content)

        # Start MCP services with docker compose
        logger.info("Starting MCP services...")
        if children is None:
            await self._compose_up(sandbox)
        else:
            # Everything but the gateway, beside the children; then the gateway, which waits for every child it fronts.
            # Both run to the end before either's failure is raised, so no child is still starting when the deploy closes.
            up, started = await asyncio.gather(self._compose_up(sandbox, f"--scale {GATEWAY_SERVICE_NAME}=0"),
                                               children(tunnel_url(gateway_port)),
                                               return_exceptions=True)
            for result in (up, started):
                if isinstance(result, BaseException):
                    raise result
            external = tuple(replace(child, mcp_url=sandbox.url_from_sandbox(child.mcp_url),
                                     base_url=sandbox.url_from_sandbox(child.base_url)) for child in started)
            await self._write_file(sandbox, layout.compose_file, compose(external_children=external))
            await self._compose_up(sandbox)

        # Wait for containers to start
        await asyncio.sleep(10)

        # Verify containers are running
        logger.info("Verifying containers...")
        exit_code, stdout, stderr = await sandbox.exec_with_output( "sudo", "docker", "ps", "-a")
        logger.info(f"  docker ps -a:\n{stdout}")
        if exit_code != 0:
            raise RuntimeError(f"docker ps failed: {stderr}")

        running, listing = await self._gateway_running(sandbox)
        if not running:
            down = await self._down_services(sandbox)
            raise RuntimeError(f"Gateway container not running:\n{down}" if down else
                               f"Gateway container not running. docker ps: {listing}")

        # Wait for gateway to be fully ready (needs time to discover internal servers)
        # Host-side port: exec_with_output runs inside the VM on per-VM backends but on
        # the host for LocalSandbox, where the gateway is published elsewhere.
        gateway_ready = await self._wait_for_gateway(sandbox, publish(gateway_port), headers=door)

        # Print gateway logs for debugging
        logger.info("Gateway logs:")
        await self._log_service(sandbox, GATEWAY_SERVICE_NAME)
        if not gateway_ready:
            down = await self._down_services(sandbox)
            raise RuntimeError("Gateway did not become ready in time" + (f":\n{down}" if down else ""))
        if layout.is_slot:
            await check_slot_placement(sandbox, layout)
            await _refuse_open_door(sandbox, publish(gateway_port))

        # Check container status only on the sidecars the provider actually rendered
        sidecar_names = (
            self._state_provider.rendered_sidecar_service_names()
            if self._needs_local_postgres else []
        )
        for name in sidecar_names:
            logger.info(f"{name} logs:")
            if not await self._log_service(sandbox, name):
                logger.warning(f"{name} container not found")

        gateway_url = tunnel_url(gateway_port)

        # Wait for the tunnel to serve the env card, which the deploy records
        card = await self._wait_for_tunnel(gateway_url, timeout=120, headers=door)
        if card is None:
            raise RuntimeError("Tunnel did not become ready in time")
        if website_configs:
            await _wait_for_websites(gateway_url, website_configs, headers={**door, **control_headers(control_token)},
                                     door_headers=door)
            card = await self._wait_for_tunnel(gateway_url, timeout=120, headers=door) or card
        card_read_at_utc = datetime.now(timezone.utc).isoformat()
        await self._refuse_tool_name_clashes(gateway_url, headers=door)
        mcp_url = _mcp_url(gateway_url, card)
        logger.info(f"MCP endpoint: {mcp_url}")
        consoles = await self._served_consoles(gateway_url, sidecar_names, control_token, door=door)

        website_frontend_urls = _frontend_urls(gateway_url, website_configs)
        for svc_name, url in (website_frontend_urls or {}).items():
            logger.info(f"Website frontend ({svc_name}): {url}")

        logger.info(f"Gateway URL: {gateway_url}")
        await note_compose_images(sandbox, layout.compose_argv, _service_images(compose_content),
                                  identities(all_images))
        return DeployedGateway(
            gateway_url=gateway_url, mcp_url=mcp_url, db_web_gateway_url=consoles.get(PGWEB_SERVICE_NAME), db_mcp_gateway_url=consoles.get(DB_MCP_SERVICE_NAME),
            website_frontend_urls=website_frontend_urls, mcp_server_name=mcp_server_name,
            env_state_instance_ids=[state_instance.instance_id],
            environment_card=card, environment_card_read_at_utc=card_read_at_utc, control_token=control_token,
            door_token=door_token,
        )

    async def _deploy_via_containers(
        self,
        sandbox_provider: SandboxProvider,
        mcp_servers: list[MCPServerConfig],
        mcp_server_images: list[DockerImageArtifact],
        gateway_port: int,
        website_configs: list[WebsiteConfig] | None,
        gateway_mode: GatewayMode,
        ttl_seconds: int,
        disk_size_gb: float,
        cpu: float | None = None,
        memory_mb: int | None = None,
        attribution: Optional[Attribution] = None,
        mcp_server_name: str | None = None,
        children: "Callable[[Optional[str]], Awaitable[list[ExternalChild]]] | None" = None,
        control_token: str | None = None,
        require_role_tokens: bool = False,
    ) -> DeployedGateway:
        from agent_env.env.env import Env
        from agent_env.config import gateway_env_id, get_config

        gateway_env = Env.get(gateway_env_id(get_config()))
        # Each image is checked, and prepared (one the provider can't pull, built from its build context), before
        # anything is created, so an image the provider can't run, or a failed build, leaves nothing.
        images = [gateway_env.docker_image_artifact, *mcp_server_images]
        problems = []
        if self._needs_local_postgres:  # the servicedb and its sidecars, by the names the state provider picks
            stored = {image.image_name: image for image in self._state_provider.store_images_to_load()}
            for name in self._state_provider.container_images():
                if name in stored:
                    images.append(stored[name])
                elif problem := pull_problem(name, on_this_machine=sandbox_provider.ON_THIS_MACHINE):
                    problems.append(problem)
        accepts = self.accepts(sandbox_provider)
        problems += [problem for image in images
                     if (problem := accepts.problem(image, on_this_machine=sandbox_provider.ON_THIS_MACHINE))]
        if problems:
            raise ValueError(f"Can't deploy a gateway on {type(sandbox_provider).__name__}, which runs its images by "
                             f"name: {'; '.join(problems)}")
        await asyncio.gather(*(sandbox_provider.prepare_image(image, attribution=attribution) for image in images))

        deploy = _ContainerDeploy(
            sandbox_provider=sandbox_provider, cpu=cpu, disk_size_gb=disk_size_gb, ttl_seconds=ttl_seconds,
            attribution=attribution,
        )

        try:
            if self._needs_local_postgres:
                await self._build_local_store(
                    mcp_servers, functools.partial(self._stand_up_servicedb, deploy), ttl_seconds=ttl_seconds
                )
            state_instance = self._state_instance

            # Stage 2 (prepare): create per-service schemas before the MCP servers connect. Local
            # no-ops (its servicedb init runs above); remote/external stores create schemas here.
            if self._state_provider is not None:
                await self._state_provider.prepare(
                    self._all_environments(mcp_servers, None, self._topology), instance=state_instance
                )

            sidecar_specs = (
                self._state_provider.sidecar_specs(instance=state_instance)
                if self._needs_local_postgres else []
            )
            # Step 2: MCP server sandboxes (HTTPS), provisioned in parallel. Each is recorded as it's created, so a
            # deploy that fails or is cancelled mid-batch closes the ones already made.
            mcp_coros = [
                self._provision_mcp(deploy, cfg, art, state_instance)
                for cfg, art in zip(mcp_servers, mcp_server_images)
            ]
            aux_coros = [self._provision_sidecar(deploy, spec) for spec in sidecar_specs]
            # The children start beside them; the gateway, created last, has no address to give them.
            child_coros = [children(None)] if children is not None else []
            all_results = await asyncio.gather(*mcp_coros, *aux_coros, *child_coros, return_exceptions=True)
            external: list[ExternalChild] = []

            mcp_results: list[tuple[str, "Sandbox"]] = []
            consoles: dict[str, str] = {}
            errors: list[BaseException] = []
            for i, r in enumerate(all_results):
                if isinstance(r, BaseException):
                    logger.warning(f"sandbox batch child failed [{type(r).__name__}]: {(str(r) or repr(r))[-500:]}")
                    errors.append(r)
                    continue
                if i < len(mcp_coros):
                    environment_name, mcp_sb = r
                    self._environment_sandboxes[environment_name] = mcp_sb
                    mcp_results.append((environment_name, mcp_sb))
                elif i >= len(mcp_coros) + len(aux_coros):
                    external = r
                else:
                    spec = sidecar_specs[i - len(mcp_coros)]
                    if r.private_host:
                        consoles[spec.name] = f"http://{r.private_host}:{spec.port}"
                    if spec.name == PGWEB_SERVICE_NAME:
                        self._pgweb_sandbox = r
                    elif spec.name == DB_MCP_SERVICE_NAME:
                        self._db_mcp_sandbox = r

            if errors:
                raise RuntimeError(f"{len(errors)} of {len(all_results)} sandbox provisioning tasks failed") from errors[0]

            # The gateway reaches each server over the provider's private network.
            if missing := [name for name, mcp_sb in mcp_results if not mcp_sb.private_host]:
                raise RuntimeError(f"{type(sandbox_provider).__name__} gave the MCP servers {missing} no address on its "
                                   "private network")
            internal_servers_by_name = {name: f"http://{mcp_sb.private_host}:{AGENT_ENV_GATEWAY_MCP_PORT}/mcp"
                                        for name, mcp_sb in mcp_results}

            # Step 3: gateway sandbox (HTTPS) with full MCP URLs in env
            logger.info(f"Provisioning gateway from {gateway_env.docker_image_artifact.image_name}...")
            gateway_env_vars = {
                "INTERNAL_MCP_SERVERS": ",".join([*(f"{name}={url}" for name, url in internal_servers_by_name.items()),
                                                  *(f"{c.name}={sandbox_provider.url_from_sandbox(c.mcp_url)}" for c in external)]),
                "REST_PROXY_URLS": ",".join([*(f"mcp-{name}={url.removesuffix('/mcp')}" for name, url in internal_servers_by_name.items()),
                                             *(f"{c.name}={sandbox_provider.url_from_sandbox(c.base_url)}" for c in external)]),
                "GATEWAY_MODE": gateway_mode.value,
                "SERVICE_DB_URL": self._state_provider.base_url(state_instance),
                **consoles_environment(consoles),
                "MCP_SERVER_NAME": mcp_server_name or DEFAULT_MCP_SERVER_NAME,
                **control_token_environment(control_token),
                **role_tokens_environment(require_role_tokens),
                **clock_followers_environment(external),
                **child_control_tokens_environment(external),
                **computers_environment(external),
                **({GATEWAY_PROVIDER_HEADERS_ENV: ",".join(names)} if (names := sandbox_request_header_names()) else {}),
            }
            gateway_sb = await sandbox_provider.create_container(
                image_name=gateway_env.docker_image_artifact.image_name,
                port=gateway_port,
                env=gateway_env_vars,
                **_size_kwargs(cpu, memory_mb),
                disk_size_gb=disk_size_gb, timeout=ttl_seconds,
                attribution=attribution,
                private_network=True,
            )
            self._container_sandboxes.append(gateway_sb)
            self._sandbox = gateway_sb
            await note_image(gateway_sb, GATEWAY_SERVICE_NAME, of_artifact(gateway_env.docker_image_artifact))
            gateway_url = gateway_sb.tunnel_urls[gateway_port]
            logger.info(f"Gateway URL: {gateway_url}")

            card = await self._wait_for_tunnel(gateway_url, timeout=120)
            if card is None:
                raise RuntimeError("Gateway tunnel did not become ready in time")
            card_read_at_utc = datetime.now(timezone.utc).isoformat()
            await self._refuse_tool_name_clashes(gateway_url)

            served = await self._served_consoles(gateway_url, consoles, control_token)
            return DeployedGateway(
                gateway_url=gateway_url,
                mcp_url=_mcp_url(gateway_url, card),
                db_web_gateway_url=served.get(PGWEB_SERVICE_NAME),
                db_mcp_gateway_url=served.get(DB_MCP_SERVICE_NAME),
                website_frontend_urls=None,
                mcp_server_name=mcp_server_name,
                env_state_instance_ids=[state_instance.instance_id],
                environment_card=card,
                environment_card_read_at_utc=card_read_at_utc,
                control_token=control_token,
            )
        except Exception:
            await self.close()
            raise

    async def _served_consoles(self, gateway_url: str, consoles: Iterable[str], control_token: str | None, *,
                               door: dict[str, str] | None = None) -> dict[str, str]:
        """Each of ``consoles`` at the gateway, by key, that the gateway guards and reaches: it refuses a request without
        its control token, and with the token it gets the console's answer rather than a 5xx. An older gateway image
        answers 404, and a console the gateway can't reach (a server bound to an address family the private network
        lacks) leaves it a 502, so the record names neither. In a slot both asks carry the door's header (``door``), so
        the 401 the first must get is the gateway's, not the door's."""
        keys = list(consoles)
        door = door or {}
        if not keys or not control_token:
            return {}

        async def served(client: httpx.AsyncClient, key: str) -> bool:
            url = f"{gateway_url}/svc/{key}/"
            if (bare := await _console_answer(client, url, door)) != 401:
                logger.warning(f"the gateway answered {bare}, not 401, at /svc/{key}/: the record names no {key}")
                return False
            if not isinstance(answer := await _console_answer(client, url, {**door, **control_headers(control_token)}), int) \
                    or answer >= 500:
                logger.warning(f"the gateway answered {answer} with its token at /svc/{key}/: it can't reach {key}, so "
                               f"the record names none")
                return False
            return True

        async with httpx.AsyncClient(timeout=_CONSOLE_PROBE_TIMEOUT_S) as client:
            found = await asyncio.gather(*(served(client, key) for key in keys))
        return {key: f"{gateway_url}/svc/{key}{_CONSOLE_PATHS[key]}" for key, ok in zip(keys, found) if ok}

    async def _refuse_tool_name_clashes(self, gateway_url: str, *, headers: dict[str, str] | None = None) -> None:
        """Refuse the deploy when the gateway reports tool names more than one of its sources serves, which leaves it
        serving none of its servers' tools. A gateway whose /state can't be read, or that doesn't report clashes (an
        image older than the report), is let through as before."""
        try:
            async with httpx.AsyncClient(headers=headers) as client:
                response = await client.get(f"{gateway_url}/state", timeout=_STATE_READ_TIMEOUT_S)
            response.raise_for_status()
            clashes = response.json().get(STATE_TOOL_NAME_CLASHES_KEY)
        except Exception as e:
            logger.warning(f"Couldn't read the gateway's /state, so its tool names aren't checked for clashes: {e!r}")
            return
        if clashes and isinstance(clashes, dict):
            raise DeployRefused(
                f"The env's MCP servers serve duplicate tool names, which an agent couldn't tell apart, so its gateway "
                f"serves none of their tools: {tool_name_clashes_text(clashes)}. Rename the tools, or deploy those "
                f"servers in separate envs")

    async def _wait_for_gateway(self, sandbox: VmSandbox, port: int, timeout: int = 300, *,
                                headers: dict[str, str] | None = None) -> bool:
        """Wait for the gateway to answer on ``port``, sending ``headers``: a slot's door answers 401 without its
        header, which would pass for the gateway being up.

        Probes the well-known document, not ``/mcp``: a healthy MCP endpoint replies with
        an open event-stream, which a readiness check has no business holding. Any status
        below 500 means the app is up and routing.

        Each attempt is bounded so one hung request cannot consume the whole budget --
        ``exec_with_output`` runs on the host for some backends, where a stream can stall.
        """
        logger.info(f"Waiting for gateway to be ready (timeout={timeout}s)...")
        probe_url = f"http://localhost:{port}{WELL_KNOWN_PATH}"
        header_args = [arg for name, value in (headers or {}).items() for arg in ("-H", f"{name}: {value}")]
        for i in range(timeout):
            exit_code, stdout, stderr = await sandbox.exec_with_output(
                "curl", "-s", "--max-time", "5", *header_args, "-o", "/dev/null", "-w", "%{http_code}", probe_url
            )
            http_code = stdout.strip()
            if http_code.isdigit() and int(http_code) > 0 and int(http_code) < 500:
                logger.info(f"  Gateway ready (HTTP {http_code}) after {i+1}s")
                return True
            if i % 10 == 0:
                logger.info(f"  Still waiting... (HTTP {http_code})")
            await asyncio.sleep(1)
        logger.info(f"  Gateway not ready after {timeout}s")
        return False

    async def read_trajectory(self, sandbox: VmSandbox) -> list[dict]:
        """Read trajectory JSONL from gateway container. A read whose exec transport failed (exit -1) may
        hold only part of the history, so it is retried and then raised, never parsed."""
        container_id = await self._get_container_id(sandbox, GATEWAY_SERVICE_NAME)
        if not container_id:
            return []

        for attempt in range(_TRAJECTORY_READ_ATTEMPTS):
            exit_code, stdout, stderr = await sandbox.exec_with_output(
                "sudo", "docker", "exec", container_id, "cat", "/var/log/agentenv/trajectory.jsonl"
            )
            if exit_code != -1:
                break
            logger.warning(f"Trajectory read lost its exec transport (attempt {attempt + 1}): {stderr[-200:]}")
        else:
            raise RuntimeError(f"Could not read the gateway trajectory: exec transport failed {_TRAJECTORY_READ_ATTEMPTS} times")
        events = []
        for line in stdout.strip().split("\n"):
            if line:
                events.append(json.loads(line))
        return events

    @staticmethod
    async def _write_file(sandbox: VmSandbox, path: str, content: str) -> None:
        await sandbox.write_secret_file(f"{content}\n".encode(), path, max_retries=2)

    async def _compose_up(self, sandbox: VmSandbox, args: str = "") -> None:
        """``docker compose up -d`` the stack, whose failure names each service that went down and ends with its
        output, which compose's own error leaves out."""
        try:
            layout = self._stack_layout
            await sandbox.exec_script(f"cd {layout.app_dir} && {layout.compose_command_from_app_dir} up -d {args}".rstrip(),
                                      max_retries=2)
        except RuntimeError as e:
            if any(marker in str(e) for marker in _ADDRESS_POOLS_EXHAUSTED):
                raise RuntimeError(
                    "The sandbox's Docker daemon has no network address space left for this stack's networks: a stock "
                    "daemon allows about 29 bridge networks across every stack it runs. Remove networks other stacks "
                    "left (docker network prune), or deploy on a sandbox of its own") from e
            down = await self._down_services(sandbox)
            if down is None:
                raise
            logger.info(f"docker compose up failed: {e}")
            raise RuntimeError(f"The env's services didn't start:\n{down}") from e

    async def _down_services(self, sandbox: VmSandbox) -> str | None:
        """Each compose service that exited, keeps restarting or failed its health check, with the end of its output,
        or None when none did. Diagnostics only: a lookup that fails or runs past its time is a warning and None."""
        try:
            return await asyncio.wait_for(self._read_down_services(sandbox), _DOWN_SERVICES_TIMEOUT_S)
        except TimeoutError:
            logger.warning(f"Can't list the stack's services: no answer in {_DOWN_SERVICES_TIMEOUT_S:.0f}s")
            return None

    async def _read_down_services(self, sandbox: VmSandbox) -> str | None:
        try:
            exit_code, stdout, stderr = await sandbox.exec_with_output(
                "sudo", *self._stack_layout.compose_argv, "ps", "-a", "--format", "json"
            )
            if exit_code != 0:
                logger.warning(f"Can't list the stack's services: docker compose ps exited {exit_code}: {stderr.strip()[-500:]}")
                return None
            down = [(row, why) for row in _compose_ps_rows(stdout) if (why := _why_down(row))]
            reports = []
            for row, why in down:
                tail = await self._log_tail(sandbox, str(row.get("ID") or ""))
                reports.append(f"{row.get('Service')} {why}" + (f":\n{tail}" if tail else ""))
        except Exception as e:
            logger.warning(f"Can't list the stack's services: {e}")
            return None
        return "\n".join(reports) or None

    async def _log_tail(self, sandbox: VmSandbox, container_id: str) -> str | None:
        """The last lines a container wrote, stdout and stderr in order, indented; None when there are none."""
        if not container_id:
            return None
        try:
            exit_code, logs, _ = await sandbox.exec_with_output(
                "sudo", "bash", "-c", f"docker logs --tail {_LOG_TAIL_LINES} {shlex.quote(container_id)} 2>&1"
            )
        except Exception as e:
            logger.warning(f"Can't read container {container_id}'s logs: {e}")
            return None
        lines = [line[:_LOG_LINE_CHARS] for line in logs.splitlines() if line.strip()] if exit_code == 0 else []
        return "\n".join(f"    {line}" for line in lines) or None

    async def _log_service(self, sandbox: VmSandbox, compose_service: str) -> bool:
        """Log a compose service's container output; False when it has no container. Diagnostics only, so
        a lookup or ``docker logs`` that fails is reported as a warning, never raised into the deploy."""
        try:
            container_id = await self._get_container_id(sandbox, compose_service)
            if not container_id:
                return False
            exit_code, logs, stderr = await sandbox.exec_with_output("sudo", "docker", "logs", container_id)
        except Exception as e:
            logger.warning(f"Skipping {compose_service} logs: {e}")
            return True
        if exit_code != 0:
            logger.warning(f"Skipping {compose_service} logs: docker logs exited {exit_code}: {stderr.strip()[-500:]}")
            return True
        logger.info(f"  stdout:\n{logs}")
        if stderr:
            logger.info(f"  stderr:\n{stderr}")
        return True

    async def _get_container_id(self, sandbox: VmSandbox, compose_service: str) -> str | None:
        """Get container ID for a docker-compose service (including exited containers). A lookup whose
        exec transport failed (exit -1) is retried, then raised: it can't tell "no container" apart."""
        for attempt in range(_TRAJECTORY_READ_ATTEMPTS):
            exit_code, stdout, stderr = await sandbox.exec_with_output(
                "sudo", *self._stack_layout.compose_argv, "ps", "-a", "-q", compose_service
            )
            if exit_code != -1:
                break
            logger.warning(f"Container lookup for {compose_service} lost its exec transport (attempt {attempt + 1}): {stderr[-200:]}")
        else:
            raise RuntimeError(f"Could not look up the {compose_service} container: exec transport failed {_TRAJECTORY_READ_ATTEMPTS} times")
        container_id = stdout.strip()
        return container_id if container_id else None

    async def _gateway_running(self, sandbox: VmSandbox) -> tuple[bool, str]:
        """Whether this stack's gateway container is running, and the listing that says so.

        The default stack keeps today's plain ``docker ps`` check, which any gateway container on the VM satisfies. That is
        safe because a VM runs either one default stack or only slot stacks, never both. A slot asks its own compose project
        (``compose ps --status running -q``), since another slot's gateway would satisfy the plain check.
        """
        layout = self._stack_layout
        if not layout.is_slot:
            _, stdout, _ = await sandbox.exec_with_output("sudo", "docker", "ps")
            return GATEWAY_SERVICE_NAME in stdout, stdout
        _, stdout, _ = await sandbox.exec_with_output(
            "sudo", *layout.compose_argv, "ps", "--status", "running", "-q", GATEWAY_SERVICE_NAME
        )
        return bool(stdout.strip()), stdout

    def _asked_store_image(self, reference: str) -> RanImage:
        """``reference``, an image the local state store starts, as asked for, with its artifact's identity if it's one
        of the store's own."""
        return asked(reference, identity_of(identities(self._state_provider.store_images_to_load()), reference))

    async def _provision_sidecar(self, deploy: _ContainerDeploy, spec) -> Sandbox:
        logger.info(f"Provisioning {spec.name} from {spec.image}...")
        sb = await deploy.sandbox_provider.create_container(
            image_name=spec.image,
            port=spec.port,
            env=spec.env,
            command=spec.command,
            **_size_kwargs(deploy.cpu, None),
            disk_size_gb=deploy.disk_size_gb, timeout=deploy.ttl_seconds,
            expose_externally=False,
            attribution=deploy.attribution,
            private_network=True,
        )
        self._container_sandboxes.append(sb)
        await note_image(sb, spec.name, self._asked_store_image(spec.image))
        return sb

    @property
    def _needs_local_postgres(self) -> bool:
        from agent_env.providers.env_state import LocalPostgresStateProvider

        return isinstance(self._state_provider, LocalPostgresStateProvider)

    async def _build_local_store(
        self,
        mcp_servers: list[MCPServerConfig],
        stand_up: Callable[[LocalPostgresStoreSpec], Awaitable[str]],
        website_configs: list[WebsiteConfig] | None = None,
        ttl_seconds: int = 10800,
    ) -> LocalPostgresStoreSpec:
        """A **local** Postgres store, which can only be built within the gateway."""
        from agent_env.providers.env_state import (
            LocalPostgresStateContext,
            LocalPostgresStateProvider,
        )

        environment_names = self._all_environments(mcp_servers, website_configs, self._topology)
        provider = self._state_provider  # set by _deploy_gateway
        assert isinstance(provider, LocalPostgresStateProvider)
        spec = provider.store_spec(environment_names)
        host = await stand_up(spec)
        self._state_instance = await provider.acquire(
            LocalPostgresStateContext(
                environment_names=environment_names, host=host, ttl_seconds=ttl_seconds
            )
        )
        return spec

    async def _init_service_db_via_exec(self, db_sb: Sandbox, init_sql: str) -> None:
        from agent_env.env.envs.service_db import DB_NAME, DB_USER

        logger.info("Initializing service-db schemas + changelog functions via sandbox exec...")
        for attempt in range(60):
            exit_code, _, stderr = await db_sb.exec_with_output("pg_isready", "-U", DB_USER, "-d", DB_NAME)
            if exit_code == 0:
                break
            if attempt % 10 == 0:
                logger.info(f"  Waiting for postgres to be ready... (last stderr: {stderr.strip()[-200:]})")
            await asyncio.sleep(1)
        else:
            raise RuntimeError("Postgres not ready after 60s")

        await db_sb.write_file_from_text(init_sql, "/tmp/init-schemas.sql")
        exit_code, stdout, stderr = await db_sb.exec_with_output(
            "psql", "-U", DB_USER, "-d", DB_NAME, "-v", "ON_ERROR_STOP=1", "-f", "/tmp/init-schemas.sql",
        )
        if exit_code != 0:
            raise RuntimeError(f"Service-db init failed: {stderr[-1000:]}")
        logger.info("Service-db schemas initialized.")

    async def _stand_up_servicedb(self, deploy: _ContainerDeploy, spec: "LocalPostgresStoreSpec") -> str:
        """Container mode stands the servicedb up as its own sandbox, on the private network only; returns its host."""
        logger.info("Provisioning service-db sandbox (private network only)...")
        # Local backend only (external skips standup); the provider is set by _deploy_gateway.
        db_sb = await deploy.sandbox_provider.create_container(
            image_name=self._state_provider.container_store_image(),
            port=spec.port,
            env=spec.env,
            command=spec.command,
            **_size_kwargs(deploy.cpu, None),
            disk_size_gb=deploy.disk_size_gb, timeout=deploy.ttl_seconds,
            expose_externally=False,
            attribution=deploy.attribution,
            private_network=True,
        )
        self._container_sandboxes.append(db_sb)
        self._db_sandbox = db_sb
        await note_image(db_sb, DATABASE_SERVICE_NAME,
                         self._asked_store_image(self._state_provider.container_store_image()))
        host = db_sb.private_host
        if not host:
            raise RuntimeError("service-db has no address on the private network; cannot route postgres traffic")
        await self._init_service_db_via_exec(db_sb, spec.init_sql)
        logger.info(f"Service-db ready at {host}:{spec.port} (private network only)")
        return host

    async def _provision_mcp(
        self,
        deploy: _ContainerDeploy,
        cfg: MCPServerConfig,
        image_artifact: "DockerImageArtifact",
        state_instance: "EnvStateInstance | None",
    ) -> tuple[str, Sandbox]:
        logger.info(f"Provisioning MCP server '{cfg.environment_name}' from {image_artifact.image_name}...")
        env = {**(cfg.extra_env_vars or {}), **settings_environment(cfg.settings)}
        env["DATABASE_URL"] = self._state_provider.url_for_environment(cfg.environment_name, instance=state_instance)
        env["ENVIRONMENT_NAME"] = cfg.environment_name
        env.setdefault("MCP_HOST", "::")  # every address, IPv6 included, as a private network may use
        sb = await deploy.sandbox_provider.create_container(
            image_name=image_artifact.image_name,
            port=AGENT_ENV_GATEWAY_MCP_PORT,
            env=env,
            **_size_kwargs(deploy.cpu, None),
            disk_size_gb=deploy.disk_size_gb, timeout=deploy.ttl_seconds,
            attribution=deploy.attribution,
            private_network=True,
        )
        self._container_sandboxes.append(sb)
        await note_image(sb, cfg.environment_name, of_artifact(image_artifact))
        return cfg.environment_name, sb

    async def _deploy_gateway(
        self,
        sandbox_provider: SandboxProvider,
        *,
        state_instance: "EnvStateInstance | None",
        mcp_servers: list[MCPServerConfig],
        mcp_server_images: list[DockerImageArtifact],
        gateway_port: int = AGENT_ENV_GATEWAY_MCP_PORT,
        website_configs: list[WebsiteConfig] | None = None,
        website_images: list[DockerImageArtifact] | None = None,
        gateway_mode: GatewayMode = GatewayMode.PERFORMANCE,
        ttl_seconds: int = 10800,
        disk_size_gb: float = 10,
        cpu: float | None = None,
        memory_mb: int | None = None,
        existing_sandbox: Sandbox | None = None,
        sidecars: list[SidecarConfig] | None = None,
        mcp_server_name: str | None = None,
        control_token: str | None = None,
        require_role_tokens: bool = False,
        attribution: Optional[Attribution] = None,
        children: "Callable[[Optional[str]], Awaitable[list[ExternalChild]]] | None" = None,
        website_browser: "MCPServerEnv | None | object" = _THE_RUNS,
        stack_layout: StackLayout = DEFAULT_STACK_LAYOUT,
        slot_owner: str | None = None,
        topology: dict | None = None,
    ) -> DeployedGateway:
        """One gateway deploy on one (unchained) sandbox provider: a VM on one that creates VMs, else a container per
        server on its private network. ``website_browser`` runs among its MCP servers, on the network it shares with
        the sites; by default the run's (``run_website_browser``) when there are websites, which only a VM runs.

        ``stack_layout`` places the stack in a VM; the provider keeps it for the commands it later runs on that stack.
        A slot's is claimed for ``slot_owner``.
        """
        from agent_env.providers.env_state import LocalPostgresStateProvider, build_state_provider

        if stack_layout.is_slot and (existing_sandbox is None or not existing_sandbox.walls_verified):
            raise ValueError(f"Can't deploy into slot {stack_layout.compose_project}: a slot needs an existing sandbox "
                             f"whose walls between slots are verified")
        if stack_layout.is_slot and children is not None:
            raise ValueError(f"Can't deploy into slot {stack_layout.compose_project}: a computer runs on a sandbox of "
                             "its own, and its clock follower and site routing would need the slot's door token there")
        if stack_layout.is_slot and not env_topology.is_default(topology):
            raise ValueError(f"Can't deploy into slot {stack_layout.compose_project}: a slot has subnets only for the "
                             f"built-in env and sites segments, not {sorted(env_topology.named_segments(topology))}")
        self._stack_layout = stack_layout
        self._topology = topology
        # Every attempt starts from the caller's store: a failed attempt's close() cleared it.
        self._state_instance = state_instance
        self._state_provider = (
            build_state_provider(state_instance.state_type)
            if state_instance is not None
            else LocalPostgresStateProvider()
        )
        deploy_kwargs = {"attribution": dict(attribution or {})}
        if not self.in_vm(sandbox_provider):
            if problem := self.sandbox_problem(sandbox_provider, websites=bool(website_configs),
                                               segments=not env_topology.is_default(topology)):
                raise ValueError(f"Can't deploy a gateway on {type(sandbox_provider).__name__}, which {problem}")
            if existing_sandbox is not None:
                raise ValueError("existing_sandbox is only supported for VM-mode providers")
            if sidecars:
                raise NotImplementedError("sidecars are only supported for VM-mode gateway deploys")
            if website_browser is not _THE_RUNS and website_browser is not None:
                mcp_servers, mcp_server_images = _with_browser(mcp_servers, mcp_server_images, website_browser)
            return await self._deploy_via_containers(
                sandbox_provider, mcp_servers, mcp_server_images,
                gateway_port=gateway_port, website_configs=website_configs, gateway_mode=gateway_mode,
                ttl_seconds=ttl_seconds, disk_size_gb=disk_size_gb,
                cpu=cpu, memory_mb=memory_mb, mcp_server_name=mcp_server_name, children=children,
                control_token=control_token, require_role_tokens=require_role_tokens, **deploy_kwargs,
            )
        if stack_layout.is_slot:
            await self._claim_slot(existing_sandbox, slot_owner, cpu=cpu, memory_mb=memory_mb)
        earlier_sandbox = self._sandbox
        try:
            return await self._deploy_via_vm(
                sandbox_provider, mcp_servers, mcp_server_images,
                gateway_port=gateway_port, website_configs=website_configs, website_images=website_images,
                gateway_mode=gateway_mode, ttl_seconds=ttl_seconds, disk_size_gb=disk_size_gb,
                cpu=cpu, memory_mb=memory_mb, existing_sandbox=existing_sandbox, sidecars=sidecars,
                mcp_server_name=mcp_server_name, children=children, website_browser=website_browser,
                control_token=control_token, require_role_tokens=require_role_tokens, **deploy_kwargs,
            )
        except BaseException:
            if stack_layout.is_slot:
                await self._tear_down_failed_slot(existing_sandbox)
            await self._terminate_new_sandbox(earlier_sandbox=earlier_sandbox, existing_sandbox=existing_sandbox)
            raise

    async def _claim_slot(self, box: VmSandbox, owner: str, *, cpu: float | None, memory_mb: int | None) -> None:
        """Claim this provider's slot of ``box`` for ``owner`` once its caps hold the env's ``cpu`` and ``memory_mb``.
        The claim's id is kept before the box is asked, so a claim cancelled or cut off after the box may have granted
        it is torn down under that id; a claim the box refused leaves the slot, and this provider's claim, as they
        are."""
        check_owner(owner)
        limits = await _check_slot_caps(box, self._stack_layout, cpu=cpu, memory_mb=memory_mb)
        claim = new_claim()
        try:
            await claim_slot(box, self._stack_layout, owner, claim)
        except ClaimRefused:
            raise
        except BaseException:
            self._slot_claim = claim
            await self._tear_down_failed_slot(box)
            raise
        self._slot_claim = claim
        logger.info(f"Slot {self._stack_layout.compose_project} on {box.sandbox_id} is claimed by {owner} ({claim}), "
                    f"capped at {limits}")

    async def _tear_down_failed_slot(self, box: Sandbox) -> None:
        """Tear down the slot of ``box`` that a deploy which failed or was cancelled claimed, before its handle is
        dropped: no record names the slot yet. A teardown that fails is logged."""
        try:
            await tear_down_slot(box, self._stack_layout, self._slot_claim)
        except Exception as e:
            logger.warning(f"Slot {self._stack_layout.compose_project} on {box.sandbox_id} wasn't torn down after its "
                           f"deploy failed: {e}")

    def _sandbox_ids(self, always_name_gateway: bool = False) -> dict[str, str | dict[str, str]]:
        """The containers a container-mode deploy created, in the record's ``sandbox_ids`` shape; ``{}`` on a VM, or only the
        gateway where ``always_name_gateway``, as a MultiEnv's records have always named it."""
        from agent_env.env.envs.gateway_server import GatewayEnv
        from agent_env.env.envs.mcp_server import MCPServerEnv
        from agent_env.env.envs.service_db import ServiceDBEnv

        if not self._environment_sandboxes and not always_name_gateway:
            return {}
        sandbox_ids: dict[str, str | dict[str, str]] = {GatewayEnv.type: self._sandbox.sandbox_id}
        if self._environment_sandboxes:
            sandbox_ids[MCPServerEnv.type] = {name: sb.sandbox_id for name, sb in self._environment_sandboxes.items()}
        service_db = {role: sb.sandbox_id for role, sb in [
            (DATABASE_SERVICE_NAME, self._db_sandbox), (PGWEB_SERVICE_NAME, self._pgweb_sandbox), (DB_MCP_SERVICE_NAME, self._db_mcp_sandbox),
        ] if sb is not None}
        if service_db:
            sandbox_ids[ServiceDBEnv.type] = service_db
        return sandbox_ids

    async def _reattach(self, env: Env, deployed: DeployedEnv) -> Sandbox:
        """A record this provider wrote, reattached: a MultiEnv's through its own rebuild, any other env's as the base reattaches it.
        Either way the provider takes back the stack layout and slot claim the record kept, so its commands reach the
        same stack and its close() tears down only that claim's."""
        from agent_env.env.envs.multi_env import MultiEnv

        self._stack_layout = StackLayout.from_record(getattr(deployed, "stack_layout", None))
        slot_claim = getattr(deployed, "slot_claim", None)
        claim = slot_claim.get("claim") if isinstance(slot_claim, dict) else None
        self._slot_claim = claim if self._stack_layout.is_slot and isinstance(claim, str) and claim else None
        if isinstance(env, MultiEnv):
            return await self._reattach_multi_env(deployed)
        return await super()._reattach(env, deployed)

    async def _reattach_multi_env(self, deployed: DeployedEnv) -> Sandbox:
        """A MultiEnv's record reattached: every sandbox it names and its state store, for its children's loads and close().

        Unlike a single server's reattach, which skips a dead database or sidecar, any dead sandbox the record names raises.
        """
        from agent_env.env.envs.mcp_server import MCPServerEnv
        from agent_env.env.envs.service_db import ServiceDBEnv
        from agent_env.providers import build_sandbox_provider, get_env_sandbox_provider
        from agent_env.providers.env_state import LocalPostgresStateProvider, build_state_provider
        from agent_env.providers.env_state.store import get_env_state_instance_store
        from agent_env.store.base import NotFoundError

        provider = build_sandbox_provider(deployed.sandbox_type) if deployed.sandbox_type else get_env_sandbox_provider()
        sandbox_ids = deployed.sandbox_ids or {}

        self._sandbox = await provider.get_sandbox(deployed.sandbox_id)

        for environment_name, sb_id in (sandbox_ids.get(MCPServerEnv.type) or {}).items():
            sb = await provider.get_sandbox(sb_id)
            self._environment_sandboxes[environment_name] = sb
            self._container_sandboxes.append(sb)

        db_ids = sandbox_ids.get(ServiceDBEnv.type) or {}
        for role, slot_name in [
            (DATABASE_SERVICE_NAME, "_db_sandbox"),
            (PGWEB_SERVICE_NAME, "_pgweb_sandbox"),
            (DB_MCP_SERVICE_NAME, "_db_mcp_sandbox"),
        ]:
            sb_id = db_ids.get(role)
            if sb_id:
                sb = await provider.get_sandbox(sb_id)
                setattr(self, slot_name, sb)
                self._container_sandboxes.append(sb)

        if self._sandbox.mode == SANDBOX_MODE_CONTAINER:
            self._container_sandboxes.append(self._sandbox)

        state_instance = None
        ids = deployed.env_state_instance_ids if isinstance(deployed, DeployedGatewayEnv) else None
        if ids:
            try:
                state_instance = get_env_state_instance_store().get(ids[0])
            except NotFoundError:
                logger.warning(f"env_state_instance {ids[0]} not found on reattach; defaulting to local")
        # No record (env predates state instances, or it expired) → default to the local store.
        state_instance = state_instance or LocalPostgresStateProvider.default_instance()
        self._state_instance = state_instance
        self._state_provider = build_state_provider(state_instance.state_type)
        return self._sandbox


@dataclass(frozen=True)
class _Fronted:
    """What a gateway fronts for one env, and the one way its record differs by env type."""

    mcp_servers: list[MCPServerConfig]
    mcp_server_images: list[DockerImageArtifact]
    website_configs: list[WebsiteConfig] | None
    website_images: list[DockerImageArtifact] | None
    mcp_server_name: str | None  # a MultiEnv's name; None draws one
    names_gateway_on_vm: bool  # a MultiEnv's record names its gateway sandbox even on a VM
    website_browser: "MCPServerEnv | None | object"  # the browser it runs among its MCP servers, or _THE_RUNS
    segments: dict | None = None  # a MultiEnv's topology
    browser_apart: bool = False  # its website browser is a computer, on a sandbox of its own


def website_config(env: WebsiteEnv, *, listed_by_name: bool = False) -> WebsiteConfig:
    """A website env as the gateway runs it: its server image, any deprecated frontend image, its health path, how long
    it may take to be ready, its shared memory and the names it stores, listed by its first when ``listed_by_name``."""
    frontend = env.frontend_docker_image_artifact
    return WebsiteConfig(backend_image=env.server_docker_image_artifact.image_name,
                         frontend_image=frontend.image_name if frontend else None,
                         environment_name=env.environment_name, health_path=env.health_path, live=env.live,
                         settings=dict(env.settings), ready_timeout_s=env.ready_timeout_s, shm_mb=env.shm_mb,
                         domains=tuple(env.domains), listed_by_name=listed_by_name)


def run_website_browser() -> "MCPServerEnv":
    """The run's website browser (``website_browser_env_id``), which a gateway with websites runs among its MCP servers
    when its env names none: an MCP server env, as ``playwright-mcp`` is. A browser computer runs on a sandbox of its
    own, which only a multi env gives it, so one named here is refused."""
    from agent_env.config import get_config, website_browser_env_id
    from agent_env.env.env import Env
    from agent_env.env.envs.computer import COMPUTER_ENV_TYPE
    from agent_env.env.registry import get_env_registry

    browser = Env.get(website_browser_env_id(get_config()))
    if isinstance(browser, get_env_registry()[COMPUTER_ENV_TYPE]):
        raise ValueError(f"the website browser {browser.id!r} is a {browser.type} env, which runs on a sandbox of "
                         "its own beside a multi env's websites, not among a gateway's MCP servers: deploy the website "
                         "in a multi env, or name an MCP server env such as playwright-mcp as the browser")
    return browser


def _with_browser(mcp_servers: list[MCPServerConfig], images: list[DockerImageArtifact],
                  browser: "MCPServerEnv") -> tuple[list[MCPServerConfig], list[DockerImageArtifact]]:
    """``mcp_servers`` and their ``images`` with the website browser ``browser`` among them, on the network it shares
    with the gateway and the sites."""
    return [*mcp_servers, mcp_server_config(browser, website_browser=True)], [*images, browser.docker_image_artifact]


def mcp_server_config(env: "MCPServerEnv", *, website_browser: bool = False) -> MCPServerConfig:
    return MCPServerConfig(image=env.docker_image_artifact.image_name, environment_name=env.environment_name,
                           settings=dict(env.settings), secret_settings=tuple(env.secret_settings),
                           website_browser=website_browser)


def _fronted(env: Env) -> _Fronted:
    """What a gateway fronts for env: a MultiEnv's MCP servers and websites (whatever their own env_provider_type) under its
    name and the website browser it names or the run's, its websites listed by name when that's a browser computer, a
    WebsiteEnv's website and the run's browser, or else the env's one MCP server."""
    from agent_env.env.envs.multi_env import MultiEnv
    from agent_env.env.envs.website import WebsiteEnv

    is_multi = isinstance(env, MultiEnv)
    by_name = False
    if is_multi:
        servers, websites, name = env.mcp_server_envs, env.website_envs, env.name
        placed = env.website_browser()
        browser = _THE_RUNS if placed.runs else placed.server
        by_name = placed.computer is not None  # it opens the sites at their names, on a sandbox of its own
    elif isinstance(env, WebsiteEnv):
        servers, websites, name, browser = [], [env], None, _THE_RUNS
    else:
        servers, websites, name, browser = [env], [], None, None
    return _Fronted(
        mcp_servers=[mcp_server_config(s) for s in servers],
        mcp_server_images=[s.docker_image_artifact for s in servers],
        website_configs=[website_config(w, listed_by_name=by_name) for w in websites] or None,
        website_images=[image for w in websites
                        for image in (w.server_docker_image_artifact, w.frontend_docker_image_artifact) if image] or None,
        mcp_server_name=name,
        names_gateway_on_vm=is_multi,
        website_browser=browser,
        segments=env.topology if is_multi else None,
        browser_apart=by_name,
    )


def _segment_problems(fronted: _Fronted) -> list[str]:
    """The env's topology checked against what this deploy fronts, the run's website browser now known."""
    browser = fronted.website_browser
    return env_topology.problems(fronted.segments, env_topology.Nodes(
        servers=tuple(s.environment_name for s in fronted.mcp_servers),
        sites=tuple(w.environment_name for w in fronted.website_configs or ()),
        browser=browser.environment_name if browser is not None and browser is not _THE_RUNS else None,
        browser_apart=fronted.browser_apart))


# Compose's service-name characters, with a letter or digit first so no name reads as a command-line option.
_ENVIRONMENT_NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]*")


def environment_name_problem(name: str) -> str | None:
    """Why ``name`` can't be an environment name, None when it can: a gateway deploy makes it a compose service, a
    container hostname and a schema, so it may carry nothing else."""
    if isinstance(name, str) and _ENVIRONMENT_NAME.fullmatch(name):
        return None
    return (f"environment name {name!r} must start with a letter or digit and hold only letters, digits, "
            f"'_', '.' and '-'")


def _compose_name_problems(mcp_servers: list[MCPServerConfig], website_configs: list[WebsiteConfig] | None,
                           sidecars: list[SidecarConfig] | None = None, *, images: tuple[str, ...] = ()) -> list[str]:
    """Why the environment names and images of a gateway deploy can't go into its compose file and shell lines: one
    can't be a service name, two of its services would share one (a website's are suffixed, so a website may share an
    MCP server's name), or one is a service every gateway deploy runs."""
    names = [c.environment_name for c in [*mcp_servers, *(website_configs or []), *(sidecars or [])]]
    refs = [*images, *(s.image for s in mcp_servers), *(s.image for s in sidecars or []),
            *(ref for w in website_configs or [] for ref in (w.backend_image, w.frontend_image) if ref is not None)]
    problems = [problem for problem in [*map(environment_name_problem, names), *map(image_reference_problem, refs)]
                if problem]
    services = Counter([*(c.environment_name for c in [*mcp_servers, *(sidecars or [])]),
                        *(f"{w.environment_name}-{suffix}" for w in website_configs or []
                          for suffix in (AGENT_ENV_WEBSITE_BACKEND_SUFFIX, AGENT_ENV_WEBSITE_FRONTEND_SUFFIX))])
    problems += [f"two of its services would both be named {name!r}" for name, count in services.items() if count > 1]
    problems += [f"environment name {name!r} is one a gateway deploy names its own containers "
                 f"({', '.join(sorted(GATEWAY_SERVICE_NAMES))})" for name in services if name in GATEWAY_SERVICE_NAMES]
    problems += [f"website name {w.environment_name!r} is the /svc key of a SQL console the gateway serves"
                 for w in website_configs or [] if w.environment_name in CONSOLE_SERVICE_NAMES]
    return problems


_COMPOSE_SERVICE_RE = re.compile(r"^  ([^\s#][^:]*):\s*$")


def _compose_ps_rows(text: str) -> list[dict]:
    """``docker compose ps --format json``'s services: one JSON array in older Compose releases, an object a line in
    newer ones."""
    text = text.strip()
    if not text:
        return []
    try:
        rows = json.loads(text)
    except json.JSONDecodeError:
        rows = [json.loads(line) for line in text.splitlines() if line.strip()]
    rows = rows if isinstance(rows, list) else [rows]
    return [row for row in rows if isinstance(row, dict)]


def _why_down(row: dict) -> str | None:
    """How a compose service went down, or None when it didn't. One that was never started, waiting on another, is
    not down. Every service is meant to keep running, so any exit is one."""
    state, health, code = row.get("State"), row.get("Health"), row.get("ExitCode")
    if state in ("exited", "dead"):
        return f"exited ({code})"
    if state == "restarting":
        return f"keeps restarting (last exit {code})"
    if health == "unhealthy":
        return "failed its health check"
    return None


_PROBE_REQUEST_TIMEOUT_S = 2
"""Each request of a site's health probe; two paths at most stay inside compose's 5 s check timeout."""


def _http_probe(port: int, *paths: str) -> str:
    """A shell check that passes once any of ``paths`` answers on ``port`` with a success. It fetches each path once,
    with the first of curl, wget, python3 or node the image has: a site's image is the author's, and many leave curl
    out. ``$$`` is compose's escape for a ``$`` the shell reads."""
    t = _PROBE_REQUEST_TIMEOUT_S
    fetchers = {
        "curl": f'curl -sf --max-time {t} -o /dev/null "$$1"',
        "wget": f'wget -q -T {t} -O /dev/null "$$1"',
        "python3": f"python3 -c 'import sys, urllib.request; urllib.request.urlopen(sys.argv[1], timeout={t})' \"$$1\"",
        "node": (f"node -e 'fetch(process.argv[1], {{signal: AbortSignal.timeout({t * 1000})}})"
                 f".then(r => process.exit(r.ok ? 0 : 1), () => process.exit(1))' \"$$1\""),
    }
    pick = "el".join(f"if command -v {name} >/dev/null 2>&1; then get() {{ {fetch}; }}; "
                      for name, fetch in fetchers.items())
    urls = " ".join(f"http://localhost:{port}{path}" for path in paths)
    return f"{pick}else exit 1; fi; for u in {urls}; do get \"$$u\" 2>/dev/null && exit 0; done; exit 1"


# Where each SQL console's users open it under its /svc/<key>/ route: pgweb's UI, db-mcp's MCP endpoint.
_CONSOLE_PATHS = {PGWEB_SERVICE_NAME: "/", DB_MCP_SERVICE_NAME: "/mcp"}


def _network_lines(*networks: str) -> list[str]:
    return ["    networks:", *(f"      - {network}" for network in networks)]


def _compose_services(compose_content: str) -> list[str]:
    """The services a rendered compose runs, read off its lines rather than parsed, as a YAML error quotes its line."""
    services, in_services = [], False
    for line in compose_content.splitlines():
        if line[:1].strip():
            in_services = line == "services:"
        elif in_services and (service := _COMPOSE_SERVICE_RE.match(line)):
            services.append(service[1])
    return services


def _service_images(compose_content: str) -> dict[str, str]:
    """The image each service of a rendered compose names, by its service; BaseLoader keeps every name a string."""
    services = yaml.load(compose_content, Loader=yaml.BaseLoader)["services"]
    return {name: service["image"] for name, service in services.items() if service.get("image")}


def clock_followers_environment(children: Iterable[ExternalChild]) -> dict[str, str]:
    """The gateway's declared clock followers: each child that is one, by the read token its watch carries."""
    followers = ",".join(f"{child.name}={child.clock_read_token}" for child in children if child.clock_read_token)
    return {CLOCK_FOLLOWERS_ENV: followers} if followers else {}


def control_token_environment(control_token: str | None) -> dict[str, str]:
    """The gateway's own control token, which its control routes, data plane and consoles take."""
    return {CONTROL_TOKEN_ENV: control_token} if control_token else {}


def role_tokens_environment(require_role_tokens: bool) -> dict[str, str]:
    """Whether the gateway serves a role other than the default one only to a request that presents the role's token."""
    return {REQUIRE_ROLE_TOKENS_ENV: "true"} if require_role_tokens else {}


def child_control_tokens_environment(children: Iterable[ExternalChild]) -> dict[str, str]:
    """Each child's own control token, by name, which the gateway sends it in place of its own on its /svc routes."""
    tokens = ",".join(f"{child.name}={child.control_token}" for child in children if child.control_token)
    return {CHILD_CONTROL_TOKENS_ENV: tokens} if tokens else {}


def computers_environment(children: Iterable[ExternalChild]) -> dict[str, str]:
    """The gateway's computers: every child it fronts on a sandbox of its own (``children``), a multi env's computers,
    with or without a control token."""
    names = ",".join(child.name for child in children)
    return {COMPUTERS_ENV: names} if names else {}


def consoles_environment(consoles: Mapping[str, str]) -> dict[str, str]:
    """The env's SQL consoles the gateway serves behind its control token, each at its address on the env's network,
    and the origins configured to show pgweb in a frame."""
    value = ",".join(f"{name}={url}" for name, url in consoles.items())
    if not value:
        return {}
    ancestors = " ".join(console_frame_ancestors())
    return {CONSOLE_URLS_ENV: value, **({CONSOLE_FRAME_ANCESTORS_ENV: ancestors} if ancestors else {})}


def console_frame_ancestors() -> tuple[str, ...]:
    """``[gateway] console_frame_ancestors``: the origins besides a gateway's own that may show pgweb in a frame, such as
    the apps that embed it; none by default."""
    origins = get_config().section("gateway").get("console_frame_ancestors", [])
    if not isinstance(origins, list) or not all(isinstance(origin, str) for origin in origins):
        raise ConfigError("[gateway] console_frame_ancestors is a list of origins, like [\"https://app.example.com\"]")
    if problems := [problem for origin in origins if (problem := frame_ancestor_problem(origin))]:
        raise ConfigError(f"[gateway] console_frame_ancestors: {'; '.join(problems)}")
    return tuple(origins)


def _frontend_urls(gateway_url: str, website_configs: Optional[list[WebsiteConfig]]) -> Optional[dict[str, str]]:
    """Each synthetic site's page route through the gateway, by its environment name; None with none, as when every
    site is live."""
    return {wc.environment_name: f"{gateway_url}/website/{wc.environment_name}/"
            for wc in website_configs or [] if not wc.live} or None


def _settings_lines(settings: dict) -> list[str]:
    """The compose line handing a site its ``settings`` in ``WEBSITE_SETTINGS_ENV``, each ``secret:`` or ``env:``
    reference resolved, quoted so any value is one YAML string, with each ``$`` doubled so Compose interpolates none;
    none for a site with none."""
    if not settings:
        return []
    resolved = {name: get_config().resolve_reference(value) for name, value in settings.items()}
    get_config().refuse_kept_model_key(resolved.values(), "A website's settings")
    return _environment_lines({WEBSITE_SETTINGS_ENV: json.dumps(resolved)})


def _environment_lines(environment: Mapping[str, str]) -> list[str]:
    """Quoted so any value is one YAML string, with each ``$`` doubled so Compose interpolates none."""
    return [f"      - {json.dumps(f'{name}={value}'.replace('$', '$$'))}" for name, value in environment.items()]



def _environment_line(key: str, value: object) -> str:
    """The compose line setting ``key`` to ``value`` in a service's environment list: as written when YAML reads it
    back as that one string, else quoted, so a newline or a ``: `` in a value can't add a key or a service."""
    entry = f"{key}={value}"
    try:
        plain = "\n" not in entry and "\r" not in entry and yaml.safe_load(f"- {entry}") == [entry]
    except yaml.YAMLError:
        plain = False
    return f"      - {entry}" if plain else f"      - {json.dumps(entry)}"


def _seconds(seconds: float) -> str:
    """``seconds`` as a compose duration, in whole seconds rounded up, so a health check never allows less."""
    return f"{math.ceil(seconds)}s"

# Budget for reading the gateway's /state once its card is served: answering it runs tool discovery, one server at a
# time, if startup's didn't complete.
_STATE_READ_TIMEOUT_S = 60.0
# Asking the gateway for each SQL console at deploy: each request's budget, and how often and how far apart it asks.
_CONSOLE_PROBE_TIMEOUT_S = 30.0
_CONSOLE_RETRY_PAUSE_S = 5.0
_CONSOLE_ATTEMPTS = 4

# Cap on the post-readiness tools/list probe; it only logs, so a slow gateway costs deploy time, never the deploy.
_TOOLS_PROBE_TIMEOUT_S = 10.0


class WebsiteContractError(RuntimeError):
    """A site breaks ``website/v1`` in a way waiting can't mend, so the deploy refuses it at once."""


async def _wait_for_websites(gateway_url: str, website_configs: list[WebsiteConfig], *,
                             headers: dict[str, str] | None = None, door_headers: dict[str, str] | None = None,
                             timeout_s: float = WEBSITE_READY_TIMEOUT_S, poll_s: float = WEBSITE_READY_POLL_S) -> None:
    """Wait until each site is ready, as its card says through ``/svc/<name>/``, asked with the gateway's control
    ``headers``, since its data plane takes them: by ``website/v1``'s ``ready``, or,
    for a card without it or a site serving none, by its stored health path answering 200, which is deprecated.
    A site whose answer says how long it may take (``timeout_s``) is waited that long, or its own ``ready_timeout_s``
    if longer, and ``WEBSITE_READY_MARGIN_S``; any other its ``ready_timeout_s`` and the margin, or ``timeout_s`` if
    longer. Raises naming each site still not ready, and why, once one is waited past its time, and at once, with
    ``WebsiteContractError``, for a site that answers its card's path with something that isn't a card. A slot's
    ``door_headers`` go on its card and health reads too."""
    started = time.monotonic()
    waiting = {wc.environment_name: wc for wc in website_configs}
    own = {wc.environment_name: wc.ready_timeout_s or 0 for wc in website_configs}
    why: dict[str, str] = {}
    limit: dict[str, float] = {}
    warned: set[str] = set()
    while waiting:
        for name, wc in list(waiting.items()):
            ready, why[name], declared = await _website_ready(f"{gateway_url}/svc/{name}", wc.health_path, headers=headers,
                                                              door_headers=door_headers)
            if declared is not None:
                limit[name] = max(declared, own[name]) + WEBSITE_READY_MARGIN_S
            if ready is None and name not in warned:
                warned.add(name)
                logger.warning(f"website {name!r} has no {WEBSITE_EXTENSION_URI} {WEBSITE_READY_OP} on its card, so its "
                               f"readiness is read at its health path {wc.health_path}, which is deprecated")
            if ready is not False:
                del waiting[name]
        if not waiting:
            return
        waited = time.monotonic() - started
        if any(waited >= limit.get(name, max(timeout_s, own[name] + WEBSITE_READY_MARGIN_S)) for name in waiting):
            raise RuntimeError("websites not ready after %ds: %s" % (
                waited, "; ".join(f"{name} ({why[name]})" for name in waiting)))
        await asyncio.sleep(poll_s)


async def _website_ready(base_url: str, health_path: str, *, headers: dict[str, str] | None = None,
                         door_headers: dict[str, str] | None = None) -> tuple[Optional[bool], str, Optional[float]]:
    """Whether the site at ``base_url`` is ready, why not, and how long it says it may take: True or False by the
    ``WebsiteReadiness`` its card's ``website/v1`` ``ready`` answers, as the protocol's ``website_readiness`` reads it,
    an answer that isn't one False; with no card or no ``ready`` on it, None once its health path answers 200 and False
    before."""
    async with httpx.AsyncClient(headers=door_headers) as client:
        try:
            card = _card_of(await client.get(base_url + WELL_KNOWN_PATH, timeout=10), base_url)
            readiness = None if card is None else await website_readiness(base_url, card, timeout=10, headers=headers)
            if readiness is not None:
                return readiness.ready, "" if readiness.ready else _not_ready_why(readiness), readiness.timeout_s
            health = await client.get(base_url + health_path, timeout=10)
        except (httpx.HTTPError, ValueError) as e:
            return False, f"{type(e).__name__}: {e}", None
    return (None, "", None) if health.status_code == 200 else (False, f"{health_path} answered {health.status_code}", None)


def _not_ready_why(readiness: WebsiteReadiness) -> str:
    """Why a site isn't ready, as its answer says, and for one that says how long it has waited, whether past its time."""
    problems = ", ".join(readiness.problems) or f"{WEBSITE_READY_OP} says not ready"
    if readiness.waited_s is None or readiness.timeout_s is None:
        return problems
    when = (f"not ready after {readiness.timeout_s:.0f} s" if readiness.waited_s > readiness.timeout_s
            else f"not ready yet, {readiness.waited_s:.0f} s in")
    return f"{when}: {problems}"


def _card_of(response: httpx.Response, base_url: str) -> Optional[dict]:
    """The env card a site answers its card's path with, None when it serves none there (any answer but 200).
    ``website/v1`` reserves that path for the card, so a 200 that isn't a JSON object, such as a single-page app's
    ``index.html``, breaks the contract and raises ``WebsiteContractError``."""
    if response.status_code != 200:
        return None
    try:
        card = response.json()
    except ValueError:
        card = None
    if not isinstance(card, dict):
        kind = response.headers.get("content-type", "").split(";")[0] or "no content type"
        raise WebsiteContractError(
            f"the website at {base_url} answers {WELL_KNOWN_PATH} with {kind}, not an env card; website/v1 reserves "
            f"that path for the card, so serve the card there or answer 404")
    return card


async def _probe_tools(env_id: str | None, gateway: DeployedGateway) -> None:
    """Log whether the gateway's MCP tools cover every tool its card's children advertise; never raises."""
    start = time.monotonic()
    head = f"env_deploy_tools_probe env_id={env_id or 'unknown'}"
    children = ""
    try:
        cards = (gateway.environment_card or {}).get("children_environments") or []
        children = ",".join(c.get("name") or "" for c in cards)
        async with asyncio.timeout(_TOOLS_PROBE_TIMEOUT_S):
            tools = set(await _tool_names(gateway.mcp_url, headers=slot_token_headers(gateway.door_token) or None))
        missing = [c.get("name") or "" for c in cards if not _card_tool_names(c) <= tools]
    except Exception as e:
        logger.warning(f"{head} status=failed duration_s={time.monotonic() - start:.1f} children={children} error_type={type(e).__name__} error={e!r}")
        return
    status = "ok" if tools and not missing else "missing"
    log = logger.info if status == "ok" else logger.warning
    log(f"{head} status={status} tools={len(tools)} duration_s={time.monotonic() - start:.1f} children={children} missing={','.join(missing)}")


def _card_tool_names(card: dict) -> set[str]:
    return {tool.get("name") for tool in (card.get("capabilities") or {}).get("tools") or []}


@dataclass(frozen=True)
class _ContainerDeploy:
    """What every container of one container-mode deploy is created with."""

    sandbox_provider: SandboxProvider
    cpu: float | None
    disk_size_gb: float
    ttl_seconds: int
    attribution: Optional[Attribution]
