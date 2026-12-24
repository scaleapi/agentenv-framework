"""Gateway that aggregates MCP tools and REST proxies for website backends."""
from __future__ import annotations

import asyncio
import atexit
import hmac
import json
import logging
import os
import posixpath
import socket
import subprocess
import time
from collections.abc import Collection, Iterable, Mapping
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import TYPE_CHECKING, Any, ClassVar, NamedTuple
from urllib.parse import parse_qsl, urljoin, urlsplit
from uuid import uuid4

import anyio
import httpx
import psycopg2
import uvicorn
from mcp import ClientSession
from mcp.server.fastmcp import FastMCP
from mcp.server.fastmcp.exceptions import ToolError
from mcp.server.fastmcp.tools import Tool as FastMCPTool
from mcp.server.fastmcp.utilities.func_metadata import FuncMetadata, ArgModelBase
from mcp.types import CallToolResult, TextContent, Tool as MCPTool
from pydantic import ConfigDict, create_model
from starlette.requests import HTTPConnection, Request
from starlette.responses import Response, StreamingResponse
from starlette.routing import WebSocketRoute
from starlette.websockets import WebSocket

if TYPE_CHECKING:
    from . import InternalMCPServer

# Relative import — gateway runs as a standalone container with no agent_env.*
from .constants import (
    AGENT_ENV_COMPUTER_HEADER,
    AGENT_ENV_HIDDEN_BY_DEFAULT_META_KEY,
    AGENT_ENV_ROLE_HEADER,
    AGENT_ENV_ROLE_TOKEN_HEADER,
    AGENT_ENV_ROLE_META_KEY,  # noqa: F401  (the server module serves the whole vocabulary, used in this file or not)
    AGENT_ENV_SESSION_META_KEY,  # noqa: F401
    CARD_FETCH_TIMEOUT_S,
    CHANGES_PAGE_DEFAULT,
    CLOCK_FOLLOWERS_PATH,
    CLOCK_WATCH_PATH,
    CHANGES_PAGE_MAX,
    CHILD_DISCOVERY_TIMEOUT_S,
    CONTROL_ROUTES,
    CONTROL_TOKEN_HEADER,
    DATA_PLANE_LOAD_TIMEOUT_MAX_S,
    DEFAULT_ROLE,
    EXT_WEBSITE_URI,
    GATEWAY_COMPOSE_HOST,
    GATEWAY_EXTENSIONS,
    GATEWAY_TRAJECTORY_FILE,
    IDLE_CONNECTION_TIMEOUT_S,
    MCP_TRANSPORT,
    METHOD_ADD,
    METHOD_GET,
    METHOD_RESET,
    PROTOCOL_VERSION,
    RPC_PATH,
    STATE_TOOL_NAME_CLASHES_KEY,
    STEP_SOURCE_POST_TURN_HOOK,
    TOOL_DISABLE_ACTION,
    TOOL_ENABLE_ACTION,
    WEBSITE_BROWSE_URL_PARAM,
    WELL_KNOWN_PATH,
    WILDCARD,
    PGWEB_CONSOLE,
    GatewayMode,
    LEGACY_STATE_ROUTES,
    SITE_LEGACY_STATE_ROUTES,
    tool_name_clashes_text,
)
from .browser_proxy import PING_INTERVAL_S, BrowserRoutes, TokenRedaction
from .caller import Caller
from .changes import ChangeAttribution
from .child_sessions import ChildSessions, is_dead_session
from .clock import Clock, ClockError, _iso
from .clock_followers import ClockFollowers, parse_wait
from .console_session import ConsoleSession, LinkRedaction, without_session_cookie
from .deferred_calls import DeferredCalls
from .get_time import GET_TIME_TOOL_NAME, build_get_time_tool
from .role_tokens import is_role_token
from .rest_proxy import (
    ROLE_HEADER_BYTES,
    UpstreamResponse,
    WebsiteRoute,
    declared_site_names,
    called_tools,
    canonical_path,
    fallback_name,
    served_names,
    website_card_name,
    fetch_child_card,
    forward,
    is_child_mcp_path,
    reaches,
    listed_url,
    lowered,
    operations,
    reaches_child_mcp,
    read_child_card,
    refuse_websocket,
    relay_websocket,
    rewrite_child_card,
    route_name,
    tool_call_refusal,
    upstream_url,
    website_routes,
)
from .triggers import TriggerEngine, TriggerError
from .notifications import CHECK_TOOL_NAMES, NotificationError, Notifications, build_check_tools
from .user_chat import MESSAGE_USER_TOOL_NAME, UserChat, UserChatError, build_user_chat_tool
from .user_chat import STAY_QUIET_TOOL_NAME, build_stay_quiet_tool

logger = logging.getLogger(__name__)

# RFC 9110's safe methods: a request using one asks for no change, so the proxy measures no write window for it.
_SAFE_METHODS = frozenset({"GET", "HEAD", "OPTIONS", "TRACE"})
# A CDP address at the gateway: the website browser behind the /svc child <key>, discovery and its WebSocket.
BROWSER_ROUTE = "/browser/{key}/cdp/{token}/{path:path}"
# The loggers that write a request's path or a forwarded URL: uvicorn's, for HTTP requests and WebSocket handshakes,
# and httpx's, for each request the gateway forwards.
_TOKEN_LOGGERS = ("uvicorn.access", "uvicorn.error", "httpx")
_STEP_API = {"source": "step_api"}


class SiteCard(NamedTuple):
    """What the gateway keeps from a site's card: the paths it advertises for agentenv, which its route refuses, the
    names it declares (hostnames), and the card's own name (``website_card_name``), which needn't be the name the
    gateway serves the site as."""

    reserved: frozenset[str]
    names: tuple[str, ...]
    card_name: str | None = None


class ToolNameClash(ValueError):
    """More than one source serves a tool under one name, so an agent couldn't tell which it calls: the gateway serves
    none of its servers' tools rather than a set missing some."""

    def __init__(self, clashes: dict[str, list[str]]):
        self.clashes = clashes
        super().__init__(f"Duplicate tool name{'s' if len(clashes) > 1 else ''} {tool_name_clashes_text(clashes)}")



def _read_only(tool: MCPTool) -> bool:
    """Whether a tool says it only reads (``readOnlyHint``), as a computer's screenshots and waits do."""
    annotations = getattr(tool, "annotations", None)
    return annotations is not None and getattr(annotations, "readOnlyHint", None) is True

class Gateway:
    """Gateway that aggregates MCP tools and REST proxies for website backends."""

    TOOL_CALL_TIMEOUT_S = 600.0
    STARTUP_DISCOVERY_TIMEOUT_S = 60.0  # startup discovery past it fails open, like a failed one; uvicorn must come up
    BARRIER_READ_AHEAD_MAX_BYTES = 8 * 1024 * 1024  # a larger sized body held by a barrier streams, its window to the last byte
    TRIGGER_BARRIER_TIMEOUT_S = 30.0  # a barrier may ask for less; past it the call is answered anyway
    SERVER_CONFIG_TIMEOUT_S = 30.0  # one config extension call, as long as apply_server_config gives one by default
    SERVER_CONFIG_REPLY_EXCERPT_CHARS = 200
    SERVER_CONFIG_DETAIL_MAX_CHARS = 300
    # Must be >= the largest timeout any client can ask for, or the proxy severs a load the
    # client was still legitimately waiting on -- the ordering this module's constants file
    # documents (client add_data >= gateway REST proxy >= actual load time). Clients now
    # scale their own timeout by payload size, and the gateway can't cheaply know that size
    # per request, so it holds the ceiling for all of them.
    REST_PROXY_TIMEOUT_S = float(DATA_PLANE_LOAD_TIMEOUT_MAX_S)  # data-plane loads
    REST_PROXY_CONNECT_TIMEOUT_S = 10.0  # a service that never answers the TCP connect fails in seconds, not an hour
    REST_PROXY_TIMEOUT = httpx.Timeout(REST_PROXY_TIMEOUT_S, connect=REST_PROXY_CONNECT_TIMEOUT_S)

    def __init__(
        self,
        host: str,
        port: int,
        server_name: str,
        internal_mcp_servers: list[InternalMCPServer],
        website_urls: dict[str, str] | None = None,
        rest_proxy_urls: dict[str, str] | None = None,
        gateway_mode: GatewayMode = GatewayMode.PERFORMANCE,
        service_db_url: str | None = None,
        control_token: str | None = None,
        control_token_children: Iterable[str] = (),
        child_control_tokens: Mapping[str, str] | None = None,
        computers: Iterable[str] = (),
        provider_headers: Iterable[str] = (),
        clock_followers: Mapping[str, str] | None = None,
        site_names: dict[str, Iterable[str]] | None = None,
        listed_by_name: Iterable[str] = (),
        console_urls: Mapping[str, str] | None = None,
        console_frame_ancestors: Iterable[str] = (),
        require_role_tokens: bool = False,
    ):
        """`provider_headers` names the headers the sandbox provider in front of the gateway is sent, its credentials,
        which the gateway takes off every request it forwards to a service behind it. `clock_followers` names the
        followers of its clock, each with the read token its watch carries. `site_names` are each site's names as its
        env stores them, the names its card declares standing in for a site's that stores none: a site reached at one
        takes it as its ``Host``. ``list_website_urls`` gives each site `listed_by_name` at its first name, as a browser
        computer opens it, and the others at their ``website_urls``. `child_control_tokens` are its children's own
        control tokens, a multi env's computers', by name: a request to one's /svc routes with the gateway's token goes
        on with the child's instead, and a child's token goes on only to that child and to the clock watch, where the
        child sends it as its read token. `control_token_children` are the children its /svc routes pass its own token on
        to unchanged, the computers an older agent-env booted with it. `computers` are its children
        that are computers, a multi env's: an input call to one's tools makes its caller the role driving it, which the
        requests its browser sends take. `console_urls` are the env's SQL consoles by key, each served at /svc/<key>/
        only with the control token or, on pgweb, a session minted from it, and not at all without one;
        `console_frame_ancestors` are the origins besides its own that may show pgweb in a frame. With
        `require_role_tokens`, a request is served as a role other than the default one when it presents that role's
        token (``role_token``) or the control token, which the gateway then needs, and takes the role driving a
        computer when it presents that computer's own control token or the gateway's."""
        if require_role_tokens and not control_token:
            raise ValueError("require_role_tokens needs a control token: a role's token is derived from it")
        self.host = host
        self.port = port
        self.server_name = server_name
        self.internal_mcp_servers = internal_mcp_servers
        self.website_urls = website_urls or {}
        self.rest_proxy_urls = rest_proxy_urls or {}
        self._site_names = {site: lowered(names) for site, names in (site_names or {}).items()}
        self._listed_by_name = frozenset(listed_by_name)
        self._mcp_endpoints = mcp_endpoints(internal_mcp_servers, self.website_urls, self.rest_proxy_urls)
        self._site_cards: dict[str, SiteCard] = {}
        self._withheld = frozenset(name.strip().lower().encode() for name in provider_headers if name.strip())
        self._browsers = BrowserRoutes(self.rest_proxy_urls, self.REST_PROXY_TIMEOUT, self._log_event,
                                       self._attribution, self._request_role, withheld=self._withheld)
        for name in _TOKEN_LOGGERS:  # each names a CDP address's path, its token in it, at INFO
            log = logging.getLogger(name)
            if not any(isinstance(f, TokenRedaction) for f in log.filters):
                log.addFilter(TokenRedaction())
                log.addFilter(LinkRedaction())
        self.gateway_mode = gateway_mode
        self._service_db_url = service_db_url
        self._control_bearer = f"Bearer {control_token}".encode() if control_token else None
        self._role_token_key = control_token if require_role_tokens else None
        self._control_token_children = frozenset(control_token_children)
        self._child_bearers = {name: f"Bearer {token}".encode() for name, token in (child_control_tokens or {}).items()}
        self._token_paths = token_paths(self._mcp_endpoints, self.rest_proxy_urls,
                                        {*self._control_token_children, *self._child_bearers})
        self._consoles = dict(console_urls or {}) if control_token else {}
        self._console_session = ConsoleSession(control_token) if PGWEB_CONSOLE in self._consoles else None
        self._console_csp = " ".join(["frame-ancestors 'self'", *console_frame_ancestors]).encode()
        if clashes := sorted(self._consoles.keys() & self.rest_proxy_urls.keys()):
            raise ValueError(f"console keys {clashes} are also backing servers' /svc keys")
        self._computers = frozenset(computers)
        # The computer each computer tool is one of, the computer tools that take input rather than read, and the role
        # driving each computer now: the last to make an input call to its tools.
        self._computer_of: dict[str, str] = {}
        self._input_tools: frozenset[str] = frozenset()
        self._drivers: dict[str, str] = {}
        self._website_routes: dict[str, list[WebsiteRoute] | None] = {}
        self._db_conn: psycopg2.extensions.connection | None = None
        if service_db_url:
            self._db_conn = psycopg2.connect(service_db_url)
            self._db_conn.autocommit = True
        # Each child's session, shared by the MCP proxy, /step and triggers (its locks are taken after _discover_lock)
        self._sessions = ChildSessions(self.internal_mcp_servers)
        self._discover_lock = asyncio.Lock()
        self._server_tools: dict[str, list[MCPTool]] = {}
        self._tools_discovered = False
        self._tool_name_clashes: dict[str, list[str]] = {}  # found once, by a discovery that then registered nothing
        self._tool_server_urls: dict[str, str] = {}
        self._tool_call_lock: asyncio.Lock | None = asyncio.Lock() if self.gateway_mode == GatewayMode.CONSISTENT else None
        self._role_rules: dict[str, dict[str, bool]] = {}
        self._hidden_by_default: set[str] = set()  # tools a server listed hidden: only rules naming them apply
        self._role_rules_lock = asyncio.Lock()

        self._event_counter = 0
        self._event_lock = asyncio.Lock()
        self._changes = ChangeAttribution(lambda: self._computer_of)
        Path(GATEWAY_TRAJECTORY_FILE).parent.mkdir(parents=True, exist_ok=True)
        self._trajectory_file = open(GATEWAY_TRAJECTORY_FILE, "a")
        atexit.register(self._close_trajectory_file)

        self._mcp = FastMCP(server_name, lifespan=self._session_lifespan)
        self._mcp.settings.host = host
        self._mcp.settings.port = port
        self._mcp.settings.transport_security.enable_dns_rebinding_protection = False
        self._trigger_engine = TriggerEngine(self)
        self._deferred = DeferredCalls(self)
        if self.website_urls:
            @self._mcp.tool(name="list_website_urls", description="List available website URLs that can be browsed.")
            async def list_website_urls() -> list[str]:
                return await self._listed_urls()
            self._server_tools.setdefault("gateway", []).append(
                MCPTool(
                    name="list_website_urls",
                    description="List available website URLs that can be browsed.",
                    inputSchema={"type": "object", "properties": {}},
                )
            )
        self._clock = Clock()
        self._clock_followers = ClockFollowers(lambda: self._clock, clock_followers or {})
        self._notifications = Notifications(lambda: self._clock)
        self._user_chat = UserChat(lambda: self._clock)
        self._env_get_time_url_cache: str | None = None
        self._install_role_filters()

        if self.rest_proxy_urls or self._consoles:
            @self._mcp.custom_route(
                "/svc/{service_name}/{path:path}",
                methods=["GET", "POST", "PUT", "DELETE", "PATCH"],
            )
            async def proxy_to_service(request: Request) -> Response:
                if request.path_params["service_name"] in self._consoles:
                    return await self._proxy_console_request(request)
                return await self._proxy_rest_request(request)

        if self.rest_proxy_urls:
            @self._mcp.custom_route(BROWSER_ROUTE, methods=["GET", "HEAD"])
            async def browser_discovery(request: Request) -> Response:
                return await self._browsers.discovery(request)

        if self.website_urls:
            @self._mcp.custom_route(
                "/website/{service_name}/{path:path}",
                methods=["GET", "POST", "PUT", "DELETE", "PATCH", "OPTIONS"],
            )
            async def proxy_to_frontend(request: Request) -> Response:
                return await self._proxy_website_request(request)

            @self._mcp.custom_route(
                "/website/{service_name}",
                methods=["GET", "POST", "PUT", "DELETE", "PATCH", "OPTIONS"],
            )
            async def proxy_to_frontend_root(request: Request) -> Response:
                return await self._proxy_website_request(request)

            self._mcp._custom_starlette_routes += [
                WebSocketRoute("/website/{service_name}/{path:path}", self._proxy_website_socket),
                WebSocketRoute("/website/{service_name}", self._proxy_website_socket),
            ]

        @self._mcp.custom_route(f"/tools/{TOOL_DISABLE_ACTION}", methods=["POST"])
        async def tools_disable(request: Request) -> Response:
            return await self._handle_role_mutation(request, action=TOOL_DISABLE_ACTION)

        @self._mcp.custom_route(f"/tools/{TOOL_ENABLE_ACTION}", methods=["POST"])
        async def tools_enable(request: Request) -> Response:
            return await self._handle_role_mutation(request, action=TOOL_ENABLE_ACTION)

        @self._mcp.custom_route("/state", methods=["GET"])
        async def get_state(request: Request) -> Response:
            try:
                await self._ensure_tools_discovered()
            except Exception:
                pass  # already logged; return whatever state we have
            mcp_servers = [
                {
                    "name": server_name,
                    "tools": [
                        {
                            "name": tool.name,
                            "description": tool.description or "",
                            "parameters": tool.inputSchema or {"type": "object", "properties": {}},
                        }
                        for tool in tools
                    ],
                }
                for server_name, tools in self._server_tools.items()
            ]
            changelog_id = self._query_changelog_id()
            roles = {role: self._format_role_rules(rules) for role, rules in self._role_rules.items()}
            return self._json_response({"mcp_servers": mcp_servers, "changelog_id": changelog_id, "roles": roles,
                                        STATE_TOOL_NAME_CLASHES_KEY: self._tool_name_clashes}, 200)

        @self._mcp.custom_route("/step", methods=["POST"])
        async def step_endpoint(request: Request) -> Response:
            return await self._handle_step(request)

        async def _trigger_write(request: Request, method, prepare=None) -> Response:
            """Shared body for the trigger write routes: parse JSON, await `prepare` with it, invoke the engine
            method, map a TriggerError (bad config) to a 400."""
            try:
                body = await request.json()
            except Exception:
                return self._json_response({"ok": False, "error": "Invalid JSON body"}, 400)
            if prepare is not None:
                await prepare(body)
            try:
                return self._json_response(method(body), 200)
            except TriggerError as e:
                return self._json_response({"ok": False, "error": str(e)}, 400)

        @self._mcp.custom_route("/triggers/register", methods=["POST"])
        async def triggers_register(request: Request) -> Response:
            return await _trigger_write(request, self._trigger_engine.register, prepare=self._read_trigger_website_routes)

        @self._mcp.custom_route("/triggers/remove", methods=["POST"])
        async def triggers_remove(request: Request) -> Response:
            return await _trigger_write(request, self._trigger_engine.remove)

        @self._mcp.custom_route("/triggers/config", methods=["POST"])
        async def triggers_config(request: Request) -> Response:
            return await _trigger_write(request, self._trigger_engine.config)

        @self._mcp.custom_route("/triggers/clear", methods=["POST"])
        async def triggers_clear(request: Request) -> Response:
            return self._json_response(self._trigger_engine.clear(), 200)

        @self._mcp.custom_route("/triggers/state", methods=["GET"])
        async def triggers_state(request: Request) -> Response:
            return self._json_response(self._deferred.in_state(self._trigger_engine.state()), 200)

        @self._mcp.custom_route("/triggers/usage", methods=["GET"])
        async def triggers_usage(request: Request) -> Response:
            return self._json_response(self._trigger_engine.usage(), 200)

        @self._mcp.custom_route("/clock/set-time", methods=["PUT"])
        async def clock_set_time(request: Request) -> Response:
            if GET_TIME_TOOL_NAME in self._tool_server_urls:
                return self._json_response(
                    {"ok": False, "error": f"'{GET_TIME_TOOL_NAME}' is already registered by a backing server"}, 409)

            def arm(body: dict) -> dict:
                state = self._clock.set_time(body.get("virtual_time"), body.get("virtual_seconds_per_real_second"),
                                             body.get("time_zone"))
                self._register_get_time_tool()
                return state

            return await self._clock_write(request, arm)

        @self._mcp.custom_route("/clock/set-rate", methods=["PUT"])
        async def clock_set_rate(request: Request) -> Response:
            return await self._clock_write(
                request, lambda body: self._clock.set_rate(body.get("virtual_seconds_per_real_second")))

        @self._mcp.custom_route("/clock/advance", methods=["PUT"])
        async def clock_advance(request: Request) -> Response:
            return await self._clock_write(request, lambda body: self._clock.advance(body.get("virtual_time")))

        @self._mcp.custom_route("/clock/clear", methods=["POST"])
        async def clock_clear(request: Request) -> Response:
            def disarm(body: dict) -> dict:
                self._unregister_get_time_tool()
                return self._clock.clear()

            return await self._clock_write(request, disarm, body_optional=True)

        @self._mcp.custom_route(CLOCK_WATCH_PATH, methods=["GET"])
        async def clock_watch(request: Request) -> Response:
            received = time.time()
            token = request.headers.get("authorization", "").removeprefix("Bearer ").strip()
            follower = self._clock_followers.follower_for(request.query_params.get("follower"), token)
            await self._clock_followers.watch(request.query_params.get("after", ""), follower)
            return self._json_response({**self._clock.state(), "received": received, "sent": time.time()}, 200)

        @self._mcp.custom_route(CLOCK_FOLLOWERS_PATH, methods=["PUT"])
        async def clock_declare_follower(request: Request) -> Response:
            try:
                body = await request.json()
            except Exception:
                return self._json_response({"ok": False, "error": "Invalid JSON body"}, 400)
            if not isinstance(body, dict):
                return self._json_response({"ok": False, "error": "body must be a JSON object"}, 400)
            try:
                self._clock_followers.declare(str(body.get("name") or ""), str(body.get("read_token") or ""))
            except ClockError as e:
                return self._json_response({"ok": False, "error": str(e)}, 400)
            return self._json_response({"ok": True, "followers": self._clock_followers.state()}, 200)

        @self._mcp.custom_route(CLOCK_FOLLOWERS_PATH, methods=["DELETE"])
        async def clock_retire_follower(request: Request) -> Response:
            try:
                body = await request.json()
            except Exception:
                return self._json_response({"ok": False, "error": "Invalid JSON body"}, 400)
            if not isinstance(body, dict) or not isinstance(body.get("name"), str) or not body["name"]:
                return self._json_response({"ok": False, "error": "body must be a JSON object naming the follower"}, 400)
            retired = await self._clock_followers.retire(body["name"])
            return self._json_response({"ok": True, "retired": retired, "followers": self._clock_followers.state()}, 200)

        @self._mcp.custom_route("/clock/time", methods=["GET"])
        async def clock_time(request: Request) -> Response:
            try:
                return self._json_response(self._clock.read(), 200)
            except ClockError:
                return self._json_response({"ok": False, "error": "clock not armed"}, 404)

        @self._mcp.custom_route("/clock/state", methods=["GET"])
        async def clock_state(request: Request) -> Response:
            st = self._clock.state()
            if st.get("armed"):
                st["env_get_time_url"] = await self._env_get_time_url()
            return self._json_response({**st, "followers": self._clock_followers.state()}, 200)

        async def _notifications_write(request: Request, method) -> Response:
            try:
                body = await request.json()
            except Exception:
                return self._json_response({"ok": False, "error": "Invalid JSON body"}, 400)
            try:
                return self._json_response(method(body), 200)
            except NotificationError as e:
                return self._json_response({"ok": False, "error": str(e)}, 400)

        @self._mcp.custom_route("/notifications/config", methods=["POST"])
        async def notifications_config(request: Request) -> Response:
            try:
                body = await request.json()
            except Exception:
                return self._json_response({"ok": False, "error": "Invalid JSON body"}, 400)
            # A config that names roles registers the tools, so the backing servers' tools must be known (or a later
            # discovery would replace ours unseen) and none may have their names. One that turns checks off
            # (roles: [], the default) registers nothing, so neither can block it.
            if not (isinstance(body, dict) and body.get("roles", []) == []):
                try:
                    await self._ensure_tools_discovered()
                except Exception as e:
                    return self._json_response(
                        {"ok": False, "error": f"tool discovery has not completed ({type(e).__name__}); retry"}, 503)
                taken = sorted(set(CHECK_TOOL_NAMES) & set(self._tool_server_urls))
                if taken:
                    return self._json_response(
                        {"ok": False, "error": f"{taken} already registered by a backing server"}, 409)
            try:
                state = self._notifications.configure(body)
            except NotificationError as e:
                return self._json_response({"ok": False, "error": str(e)}, 400)
            if self._notifications.enabled:
                self._register_check_tools()
            else:
                self._unregister_check_tools()
            return self._json_response(state, 200)

        @self._mcp.custom_route("/notifications/state", methods=["GET"])
        async def notifications_state(request: Request) -> Response:
            try:  # ?to=<role> for one recipient's; every recipient's without it
                return self._json_response(self._notifications.state(request.query_params.get("to")), 200)
            except NotificationError as e:
                return self._json_response({"ok": False, "error": str(e)}, 400)

        @self._mcp.custom_route("/notifications/take", methods=["POST"])
        async def notifications_take(request: Request) -> Response:
            return await _notifications_write(request, self._notifications.take)

        @self._mcp.custom_route("/notifications/clear", methods=["POST"])
        async def notifications_clear(request: Request) -> Response:
            self._unregister_check_tools()
            return self._json_response(self._notifications.clear(), 200)

        @self._mcp.custom_route("/user_chat/config", methods=["POST"])
        async def user_chat_config(request: Request) -> Response:
            try:
                body = await request.json()
            except Exception:
                return self._json_response({"ok": False, "error": "Invalid JSON body"}, 400)
            if isinstance(body, dict) and body.get("roles"):
                try:
                    await self._ensure_tools_discovered()
                except Exception as e:
                    return self._json_response(
                        {"ok": False, "error": f"tool discovery has not completed ({type(e).__name__}); retry"}, 503)
                if MESSAGE_USER_TOOL_NAME in self._tool_server_urls:
                    return self._json_response(
                        {"ok": False, "error": f"'{MESSAGE_USER_TOOL_NAME}' already registered by a backing server"}, 409)
            try:
                state = self._user_chat.configure(body)
            except UserChatError as e:
                return self._json_response({"ok": False, "error": str(e)}, 400)
            if self._user_chat.enabled:
                self._register_user_chat_tool()
            else:
                self._unregister_user_chat_tool()
            return self._json_response(state, 200)

        @self._mcp.custom_route("/user_chat/state", methods=["GET"])
        async def user_chat_state(request: Request) -> Response:
            return self._json_response(self._user_chat.state(), 200)

        @self._mcp.custom_route("/user_chat/take", methods=["POST"])
        async def user_chat_take(request: Request) -> Response:
            try:
                body = await request.json()
            except Exception:
                body = {}
            try:
                return self._json_response(self._user_chat.take(body), 200)
            except UserChatError as e:
                return self._json_response({"ok": False, "error": str(e)}, 400)

        @self._mcp.custom_route("/user_chat/clear", methods=["POST"])
        async def user_chat_clear(request: Request) -> Response:
            self._unregister_user_chat_tool()
            return self._json_response(self._user_chat.clear(), 200)

        @self._mcp.custom_route("/trajectory", methods=["GET"])
        async def env_trajectory(request: Request) -> Response:
            return self._serve_trajectory()

        @self._mcp.custom_route("/changes", methods=["GET"])
        async def env_changes(request: Request) -> Response:
            return await self._serve_changes(request)

        @self._mcp.custom_route(WELL_KNOWN_PATH, methods=["GET"])
        async def get_env_card(request: Request) -> Response:
            return await self._serve_env_card()

        @self._mcp.custom_route(RPC_PATH, methods=["POST"])
        async def env_data_plane(request: Request) -> Response:
            return await self._serve_env_data_plane(request)

    def run(self) -> None:
        logger.info(f"Starting Gateway on {self.host}:{self.port} (mode={self.gateway_mode.value})")
        server = uvicorn.Server(self._server_config())
        if self._resolve_i6pn_host():
            # On Modal's i6pn, serve both families: IPv4 for the orchestrator's HTTPS tunnel and
            # IPv6 for backing servers reaching the gateway over the i6pn mesh. A lone `::` bind
            # comes up IPv6-only on this image and starves the tunnel.
            anyio.run(server.serve, [self._listen_socket(socket.AF_INET, "0.0.0.0"),
                                     self._listen_socket(socket.AF_INET6, "::")])
        else:
            anyio.run(server.serve)

    def _server_config(self) -> uvicorn.Config:
        return uvicorn.Config(
            self._asgi_app(),
            host=self._mcp.settings.host,
            port=self._mcp.settings.port,
            log_level=self._mcp.settings.log_level.lower(),
            ws_ping_interval=PING_INTERVAL_S,
            ws_ping_timeout=PING_INTERVAL_S,
            timeout_keep_alive=IDLE_CONNECTION_TIMEOUT_S,
        )

    # The three scopes a Caller is bound in, innermost first. Request: the served app binds the role the
    # AgentEnv-Role header named. Session: mcp's Server.run enters the session lifespan once per inbound MCP
    # session, in the session's server task before any handler task is spawned, so the key bound there is inherited
    # by every tools/call of that session (and the role is the one its initialize request carried, which that task
    # inherited). Process: child sessions and the time-trigger driver, outer to the MCP session manager's lifespan.

    def _passed_authorization(self, path: str, value: bytes) -> bytes | None:
        """The ``Authorization`` a request to ``path`` that carries ``value`` goes on with, None for none. The gateway's
        token goes on as a child's own token to that child's /svc routes, as itself to the clock watch, which reads it,
        and to an older agent-env's computers (``control_token_children``), and nowhere else. A child's token goes on
        only to that child's /svc routes and to the clock watch, where the child sends it as its read token. Any other
        value goes on as it came."""
        child = route[0] if (route := svc_route(path)) else None
        if self._control_bearer is not None and hmac.compare_digest(value, self._control_bearer):
            if child in self._child_bearers:
                return self._child_bearers[child]
            return value if path == CLOCK_WATCH_PATH or child in self._control_token_children else None
        owner = next((name for name, bearer in self._child_bearers.items() if hmac.compare_digest(value, bearer)), None)
        if owner is None:
            return value
        return value if path == CLOCK_WATCH_PATH or child == owner else None

    def _with_token_header(self, path: str, headers: list[tuple[bytes, bytes]]) -> list[tuple[bytes, bytes]]:
        """``headers`` going on to ``path``, with the token they carry to a child's /svc route in ``CONTROL_TOKEN_HEADER``
        too when it is one the gateway passes on (``_passed_authorization``): a child on a sandbox of its own is
        reached through that sandbox's tunnel, and a front door that takes Authorization off every request (ARP's
        tunnels do) passes the header on. Any other Authorization goes on alone."""
        if svc_route(path) is None:
            return headers
        sent = next((value for name, value in headers if name == b"authorization"), None)
        ours = [*self._child_bearers.values(), *([self._control_bearer] if self._control_bearer else [])]
        if sent is None or not any(hmac.compare_digest(sent, bearer) for bearer in ours):
            return headers
        return [*headers, (_CONTROL_TOKEN_HEADER, sent.removeprefix(b"Bearer "))]

    def _asgi_app(self):
        """The served app: FastMCP's Starlette app with the request's caller bound around it, the control routes behind
        the deploy's token when it has one, and the process lifespan wrapped around the MCP session manager's."""
        inner = self._mcp.streamable_http_app()
        inner.router.lifespan_context = self._process_lifespan(inner.router.lifespan_context)
        if self.rest_proxy_urls:
            inner.router.routes.append(WebSocketRoute(BROWSER_ROUTE, self._browsers.relay))

        async def app(scope, receive, send):
            scope = control_header_as_bearer(scope)
            if self._role_token_key and scope["type"] in ("http", "websocket"):
                served = self._with_role_honored(scope)
                if served is None:
                    # Its route alone: the rest of a path can hold a token of its own.
                    logger.warning("refused a request to /%s: it names a role without the role's token",
                                   scope["path"].lstrip("/").split("/", 1)[0])
                    refusal = self._json_response({"ok": False, "error": _ROLE_TOKEN_REFUSAL}, 403)
                    if scope["type"] == "websocket":
                        await refuse_websocket(WebSocket(scope, receive, send), refusal)
                    else:
                        await refusal(scope, receive, send)
                    return
                scope = served
            if (self._control_bearer or self._child_bearers) and scope["type"] in ("http", "websocket"):
                headers = scope.get("headers", ())
                pgweb = scope["type"] == "http" and self._console_session is not None and self._is_pgweb(scope)
                link = self._console_session.opening_link(scope) if pgweb else None
                bearer = self._control_bearer is not None and hmac.compare_digest(
                    dict(headers).get(b"authorization", b""), self._control_bearer)
                session = pgweb and not bearer and self._console_session.admits(scope)
                if pgweb:
                    send = self._pgweb_send(send, renew=session and self._console_session.renews(scope))
                if link is not None and self._console_session.opens(link):
                    await self._console_opened(scope)(scope, receive, send)
                    return
                if self._control_bearer and scope["type"] == "http" and self._takes_control_token(scope) and \
                        not bearer and not session:
                    reason, error = (("its pgweb link is spent, expired or not this env's",
                                      "this link is not valid for this env") if link is not None
                                     else ("it takes the env's control token", "this route takes the env's control token"))
                    logger.warning("refused %s %s: %s", scope["method"], scope["path"], reason)
                    await self._json_response({"ok": False, "error": error}, 401)(scope, receive, send)
                    return
                passed = [(name, self._passed_authorization(scope["path"], value) if name == b"authorization" else value)
                          for name, value in headers]
                scope = {**scope, "headers": without_session_cookie(self._with_token_header(
                    scope["path"], [(name, value) for name, value in passed if value is not None]))}
            if scope["type"] != "http":
                await inner(scope, receive, send)
                return
            role = DEFAULT_ROLE
            for name, value in scope.get("headers", ()):
                if name == ROLE_HEADER_BYTES:
                    role = value.decode(errors="ignore").strip() or DEFAULT_ROLE
                    break
            token = Caller(role=role, session=Caller.current().session).bind()
            try:
                await inner(scope, receive, send)
            finally:
                Caller.reset(token)

        return app

    def _with_role_honored(self, scope: dict) -> dict | None:
        """``scope`` as a gateway that requires role tokens serves it, None for a request it refuses: a request that
        names a role other than the default one is served as that role when it presents the role's token or the env's
        control token, and one that names a computer takes the role driving it (``_request_role``) when it presents
        that computer's own control token, as the computer's site proxy does, or the env's; any other goes on without
        the computer's name, as the default role. The role and the computer go on as they were read here, so every
        route attributes the request to what was honored, and the token presented for either goes no further."""
        headers = scope.get("headers", ())
        sent = dict(headers)
        role, computer = (next((value for name, value in headers if name == header), b"").decode(errors="ignore").strip()
                          for header in (ROLE_HEADER_BYTES, _COMPUTER_HEADER))
        control = hmac.compare_digest(sent.get(b"authorization", b""), self._control_bearer)
        token = sent.get(_ROLE_TOKEN_HEADER, b"").strip()
        if role and role != DEFAULT_ROLE and not (control or is_role_token(self._role_token_key, role, token)):
            return None
        if not (control or hmac.compare_digest(b"Bearer " + token, self._child_bearers.get(computer, b""))):
            computer = ""
        kept = [(name, value) for name, value in headers
                if name not in (ROLE_HEADER_BYTES, _COMPUTER_HEADER, _ROLE_TOKEN_HEADER)]
        return {**scope, "headers": [*kept, *((header, value.encode()) for header, value in (
            (ROLE_HEADER_BYTES, role), (_COMPUTER_HEADER, computer)) if value)]}

    def _console_opened(self, scope: dict) -> Response:
        """The answer to a link that opened the pgweb console: its session cookie, and the console's index without the
        link, relative to the request, so a proxy in front of the gateway keeps its own path prefix."""
        location = "./" if scope["path"].endswith("/") else f"{PGWEB_CONSOLE}/"
        return Response(status_code=303, headers={"location": location, "set-cookie": self._console_session.set_cookie(),
                                                  "cache-control": "no-store", "referrer-policy": "no-referrer"})

    def _pgweb_send(self, send, *, renew: bool):
        """``send`` for a request to the pgweb console: every answer names the origins that may frame it, and one to a
        session past half its life carries a fresh cookie."""
        added = [(b"content-security-policy", self._console_csp),
                 *([(b"set-cookie", self._console_session.set_cookie().encode())] if renew else [])]

        async def sending(message):
            if message["type"] == "http.response.start":
                message = {**message, "headers": [*message.get("headers", []), *added]}
            await send(message)
        return sending

    @staticmethod
    def _is_pgweb(scope: dict) -> bool:
        """Whether ``scope`` is routed to the pgweb console: the service its path names, as the /svc route reads it."""
        prefix, _, rest = scope["path"].lstrip("/").partition("/")
        return prefix == "svc" and rest.partition("/")[0] == PGWEB_CONSOLE

    def _takes_control_token(self, scope: dict) -> bool:
        """Whether a request takes the deploy's control token: a control route, the env's data plane, any path of a SQL
        console behind /svc, or one of ``token_paths`` behind /svc (a backing server's data plane, its MCP endpoint and
        its LEGACY_STATE_ROUTES), by the path as routed or by the one the backing server receives (``reaches``), after
        dot-segment normalisation. A site's /website route never reaches its data plane."""
        path = scope["path"]
        if path in CONTROL_ROUTES or is_child_mcp_path(path, RPC_PATH):
            return True
        service, rest = svc_route(path) or (None, "")
        if service in self._consoles:
            return True
        guarded = self._token_paths.get(service, ())
        raw, base = scope.get("raw_path") or path.encode(), self.rest_proxy_urls.get(service, "")
        return any(reaches(base, raw, path, rest, endpoint) for endpoint in guarded)

    @asynccontextmanager
    async def _session_lifespan(self, mcp: FastMCP):
        """Once per inbound MCP session: the session's key joins the caller, and a connect gets to heal a failed
        startup discovery (tools/list is synchronous and cannot). Nothing process-scoped lives here."""
        Caller(role=Caller.current().role, session=uuid4().hex).bind()
        try:
            await self._ensure_tools_discovered()
        except ToolNameClash as e:
            logger.error(f"MCP session started on an env serving none of its servers' tools: {e}")
        except Exception:
            logger.exception("Tool discovery failed at MCP session start; proxy tools stay unavailable until it succeeds")
        yield

    def _process_lifespan(self, mcp_lifespan):
        """Once per process (uvicorn's lifespan), outer to the MCP session manager's: at shutdown the MCP sessions end
        first, then the driver stops, the deferred calls and then the scheduled trigger actions are cancelled, and the
        child sessions close."""
        @asynccontextmanager
        async def lifespan(app):
            try:
                await asyncio.wait_for(self._ensure_tools_discovered(), timeout=self.STARTUP_DISCOVERY_TIMEOUT_S)
            except ToolNameClash:
                pass  # logged by discovery; the gateway stays up to report the clash on /state
            except Exception:
                # a raised startup makes uvicorn exit the process; discovery is retried on first use instead
                logger.exception("Tool discovery failed at startup; retrying on first use")
            self._trigger_engine.start_driver()
            try:
                async with mcp_lifespan(app):
                    yield
            finally:
                self._sessions.closing = True
                await self._trigger_engine.stop_driver()
                await self._deferred.cancel()
                await self._trigger_engine.cancel_scheduled()
                await self._close_child_sessions()

        return lifespan

    def _listen_socket(self, family: int, host: str) -> socket.socket:
        sock = socket.socket(family, socket.SOCK_STREAM)
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        if family == socket.AF_INET6:
            sock.setsockopt(socket.IPPROTO_IPV6, socket.IPV6_V6ONLY, 1)
        sock.bind((host, self.port))
        sock.listen()
        return sock

    def _is_disabled(self, role: str, name: str) -> bool:
        """Walk the rule chain (role first, then WILDCARD) returning the first concrete True/False; default False.
        A tool listed hidden by default skips "*"-tool rules: only rules naming it apply, and with none it is hidden.
        The scheduled-check tools exist only for the roles the notifications config names, whatever the rules say.
        A role the user-chat config names always has message_user, get_time and the scheduled-check tools the
        notifications config gives it, whatever the rules say."""
        if name in CHECK_TOOL_NAMES and name not in self._tool_server_urls and role not in self._notifications.roles:
            return True
        if name == MESSAGE_USER_TOOL_NAME and name not in self._tool_server_urls:
            return role not in self._user_chat.roles  # built in: role rules don't hide it from a configured role
        if (name == GET_TIME_TOOL_NAME or name in CHECK_TOOL_NAMES) and name not in self._tool_server_urls \
                and role in self._user_chat.roles:
            return False
        if name == STAY_QUIET_TOOL_NAME and name not in self._tool_server_urls:
            return not (self._user_chat.stay_quiet and role in self._user_chat.roles)  # opt-in, like message_user
        hidden = name in self._hidden_by_default
        for r in (role, WILDCARD):
            rules = self._role_rules.get(r, {})
            if name in rules:
                return rules[name]
            if WILDCARD in rules and not hidden:
                return rules[WILDCARD]
        return hidden

    def _install_role_filters(self) -> None:
        """Wrap the FastMCP tool manager so MCP tools/list and tools/call honor the current caller's role."""
        tm = self._mcp._tool_manager
        original_list_tools = tm.list_tools
        original_call_tool = tm.call_tool

        def filtered_list_tools():
            role = Caller.current().role
            return [t for t in original_list_tools() if not self._is_disabled(role, t.name)]

        async def filtered_call_tool(name, arguments, context=None, convert_result=False):
            role = Caller.current().role
            if self._is_disabled(role, name):
                raise ToolError(f"Tool '{name}' is disabled for role '{role}'")
            native = name not in self._tool_server_urls
            event_id = await self._log_native_tool_call(name, arguments, role) if native else None
            result = await original_call_tool(name, arguments, context=context, convert_result=convert_result)
            if native:
                await self._log_native_tool_result(event_id, result)
            barrier_tasks, barrier_timeout_s = self._fire_triggers(role, name, arguments, result)
            await self._await_barriers(barrier_tasks, barrier_timeout_s)
            return result

        tm.list_tools = filtered_list_tools
        tm.call_tool = filtered_call_tool

    def _fire_triggers(self, role: str, name: str, arguments: dict | None,
                       result: Any) -> tuple[list[asyncio.Task], float | None]:
        """Feed a completed external tool call to the trigger engine (fail-open). Hooked at every
        external boundary (MCP filter + both `/step` handlers) and for each deferred call an external call declared,
        once made, as the call it stands for; the engine's `_internal_call` reads, and the calls they declare, bypass
        these, so internal reads never re-trigger (no recursion). Only watched roles fire."""
        try:
            return self._trigger_engine.on_tool_call(role, name, arguments or {}, result)
        except Exception:
            logger.exception("Trigger evaluation failed (fail-open)")
            return [], None

    async def _await_barriers(self, pending: list[asyncio.Task], timeout_s: float | None = None) -> None:
        """Block until the pending tasks (i.e. barriers) finish, for a maximum of `timeout_s`."""
        if not pending:
            return
        timeout = timeout_s or self.TRIGGER_BARRIER_TIMEOUT_S
        try:
            _, still_running = await asyncio.wait(pending, timeout=timeout)
            if still_running:
                trigger_ids = sorted(t.get_name() for t in still_running)
                logger.warning(f"barrier fire(s) {trigger_ids} still running after {timeout}s; "
                               "answering the provoking call")
                await self._log_event({"event_type": "trigger_barrier_timeout", "source": "trigger_engine",
                                       "at": "provoking_call", "trigger_ids": trigger_ids, "timeout_s": timeout})
        except Exception:
            logger.exception("Awaiting trigger barriers failed (fail-open)")

    async def _clock_write(self, request: Request, change, *, body_optional: bool = False) -> Response:
        """A clock write route: its JSON object body (none at all when ``body_optional``) applied by ``change`` through
        ``_change_clock``; 400 for a body or value the clock refuses, else 200, or 504 naming the followers behind, with
        what each follower last showed and when it last watched."""
        try:
            body = await request.json() if not body_optional or await request.body() else {}
        except Exception:
            return self._json_response({"ok": False, "error": "Invalid JSON body"}, 400)
        if not isinstance(body, dict):
            return self._json_response({"ok": False, "error": "body must be a JSON object"}, 400)
        try:
            wait = parse_wait(body.get("wait_followers_s"))
            state, stale = await self._change_clock(lambda: change(body), wait)
        except ClockError as e:
            return self._json_response({"ok": False, "error": str(e)}, 400)
        if stale:
            return self._json_response({**state, "ok": False, "stale": stale, "followers": self._clock_followers.state(),
                                        "error": (f"the clock is at version {state['version']}, but {', '.join(stale)} "
                                                  f"didn't show it (waited up to {wait:g} s; one that has stopped "
                                                  "watching isn't waited for): their clocks are behind")}, 504)
        return self._json_response(state, 200)

    async def _change_clock(self, change, wait_s: float = 0.0) -> tuple[dict, list[str]]:
        """Every change of the clock goes through here. ``change`` applied, then: the time triggers re-evaluated when it
        moved time on the current arm (it kept the clock's generation, as an advance or a rate change does; a re-arm or
        clear re-anchors them by its new one), every held watch answered, and, given ``wait_s``, a wait for each declared
        follower to show the new version. Either way, the fires waiting out virtual time are woken to read the clock
        again (clock_advanced does it too). The state ``change`` left, with the triggers it made ``due``, and the
        followers still behind."""
        generation = self._clock.generation
        state = change()
        if self._clock.generation == generation:
            state = {**state, "due": self._trigger_engine.clock_advanced()}
        else:
            self._trigger_engine.clock_changed()
        self._clock_followers.changed()
        return state, await self._clock_followers.stale_after(state["version"], wait_s) if wait_s else []

    async def _env_get_time_url(self) -> str:
        """The gateway's own server-reachable /clock/time URL (cached, resolved off the event loop): modal i6pn if resolvable, else the compose service name."""
        if self._env_get_time_url_cache is None:
            host = await asyncio.to_thread(self._resolve_i6pn_host) or GATEWAY_COMPOSE_HOST
            self._env_get_time_url_cache = f"http://{host}:{self.port}/clock/time"
        return self._env_get_time_url_cache

    @staticmethod
    def _resolve_i6pn_host() -> str | None:
        """Resolve this container's own Modal i6pn IPv6 (bracketed for a URL), or None outside Modal."""
        try:
            out = subprocess.run(["getent", "ahostsv6", "i6pn.modal.local"],
                                 capture_output=True, text=True, timeout=5)
            addr = out.stdout.split()[0] if out.stdout.strip() else None
            return f"[{addr}]" if addr else None
        except Exception:
            return None

    @asynccontextmanager
    async def _tool_call_guard(self):
        if self._tool_call_lock is not None:
            async with self._tool_call_lock:
                yield
        else:
            yield

    def _query_changelog_id(self) -> int | None:
        if self._db_conn is None:
            return None
        try:
            with self._db_conn.cursor() as cur:
                cur.execute("SELECT MAX(id) FROM public._changelog")
                row = cur.fetchone()
                return row[0] if row else None
        except Exception:
            logger.debug("Changelog ID query failed", exc_info=True)
            try:
                self._db_conn = psycopg2.connect(self._service_db_url)
                self._db_conn.autocommit = True
            except Exception:
                self._db_conn = None
            return None

    async def _proxy_rest_request(self, request: Request, url_map: dict[str, str] | None = None,
                                  site_names: tuple[str, ...] = ()) -> Response:
        """Reverse-proxy an HTTP request to an internal service, streaming the response through; a site reached at one
        of its `site_names` takes it as its ``Host``. A call to a backing server's own MCP endpoint that the caller's
        role may not make is refused here, as ``/mcp`` refuses it."""
        url_map = self.rest_proxy_urls if url_map is None else url_map
        service_name = request.path_params["service_name"]
        base_url = url_map.get(service_name)
        if base_url is None:
            return self._json_response({"error": f"Unknown service: {service_name}"}, 404)
        role = self._request_role(request)
        mcp_endpoint = self._mcp_endpoints.get(service_name) if url_map is self.rest_proxy_urls else None
        mcp_server = mcp_endpoint is not None
        mcp_endpoint = mcp_endpoint or "mcp"
        if url_map is self.rest_proxy_urls and (cdp := await self._browsers.cdp_answer(request, base_url, role)) is not None:
            return cdp
        if mcp_server and request.method == "POST" and reaches_child_mcp(request, base_url, mcp_endpoint):
            if (refusal := await self._refuse_disabled_calls(await request.body(), role)) is not None:
                return refusal
        if request.method in _SAFE_METHODS:
            return await forward(request, base_url, role=role, timeout=self.REST_PROXY_TIMEOUT, mcp_server=mcp_server,
                                 withheld=self._withheld, mcp_endpoint=mcp_endpoint, site_names=site_names)
        changelog_before = self._query_changelog_id()
        attribution = self._attribution(role)  # at the start: a fire may be gone by the time the response ends

        async def log_write(status: int) -> None:
            changelog_after = self._query_changelog_id()
            if changelog_after is None or changelog_after <= (changelog_before or 0):
                return  # only a request that wrote changelog rows is a write window
            path = "/" + request.path_params.get("path", "")
            op = (self._website_op(service_name, request.method, site_request_path(request) or path)
                  if url_map is self.website_urls else None)
            await self._log_event({
                "event_type": "http_request",
                "route": "website" if url_map is self.website_urls else "svc",
                "service": service_name,
                "method": request.method,
                "path": path,
                **({"op": op} if op else {}),
                "status": status,
                **attribution,
                "changelog_id_before": changelog_before,
                "changelog_id_after": changelog_after,
            })

        return await forward(request, base_url, role=role, timeout=self.REST_PROXY_TIMEOUT, mcp_server=mcp_server,
                             on_done=log_write, withheld=self._withheld, mcp_endpoint=mcp_endpoint,
                             site_names=site_names)

    async def _proxy_console_request(self, request: Request) -> Response:
        """Forward a request to one of the env's SQL consoles. Only the deploy's owner reaches one, with the control
        token or, on pgweb, a session minted from it; what it writes there is no role's, so it opens no write window."""
        return await forward(request, self._consoles[request.path_params["service_name"]],
                             role=self._request_role(request), timeout=self.REST_PROXY_TIMEOUT, mcp_server=False,
                             withheld=self._withheld)

    async def _proxy_website_request(self, request: Request) -> Response:
        """Proxy a website request; with a website or state trigger registered, feed it to the engine and hold barriers.
        A site's data plane and card, and every path its card advertises for agentenv (``site_reserved_paths``), are
        never reached through its route, so an agent browsing the site can't read its data or what grades it; agentenv
        reaches them through /svc/<name>/. On a gateway with a token, neither is SITE_LEGACY_STATE_ROUTES
        (``_site_reserved``)."""
        app = request.path_params["service_name"]
        card = await self._site_card(app)
        if card is None:
            return self._json_response({"error": "website card unavailable"}, 503)
        if reserved_site_request(request, self._site_reserved(card), self.website_urls.get(app, "http://site")):
            return self._json_response({"error": "not found"}, 404)
        response = await self._proxy_rest_request(request, url_map=self.website_urls, site_names=self._names(app, card))
        engine = self._trigger_engine
        if app in self.website_urls and (engine.has_website_triggers or engine.has_state_triggers):
            path = site_request_path(request) or "/" + request.path_params.get("path", "")
            if isinstance(response, UpstreamResponse):
                if not engine.may_hold_website_request(self._request_role(request), app, request.method, path,
                                                       response.status_code, self._website_op(app, request.method, path)):
                    response.after_body(lambda status: self._fire_website_triggers(request, app, status))  # answered at its last byte
                    return response
                await response.read_ahead_if_sized(self.BARRIER_READ_AHEAD_MAX_BYTES)  # its window ends before its triggers run
            barrier_tasks, barrier_timeout_s = await self._fire_website_triggers(request, app, response.status_code)
            await self._await_barriers(barrier_tasks, barrier_timeout_s)
        return response

    async def _proxy_website_socket(self, websocket: WebSocket) -> None:
        """Relay a WebSocket on a site's route to its server, as its HTTP requests are: its data plane and card, and
        every path its card advertises for agentenv (``site_reserved_paths``), are refused, as ``_site_reserved``
        says, and it goes upstream with the role, role key and forwarded address an HTTP request would carry."""
        service_name = websocket.path_params["service_name"]
        card = await self._site_card(service_name)
        if card is None:
            await refuse_websocket(websocket, self._json_response({"error": "website card unavailable"}, 503))
            return
        if reserved_site_request(websocket, self._site_reserved(card),
                                 self.website_urls.get(service_name, "http://site")):
            await refuse_websocket(websocket, self._json_response({"error": "not found"}, 404))
            return
        base_url = self.website_urls.get(service_name)
        if base_url is None:
            await refuse_websocket(websocket, self._json_response({"error": f"Unknown service: {service_name}"}, 404))
            return
        await relay_websocket(websocket, base_url, role=self._request_role(websocket),
                              open_timeout=self.REST_PROXY_CONNECT_TIMEOUT_S, withheld=self._withheld,
                              site_names=self._names(service_name, card))

    def _site_reserved(self, card: SiteCard) -> frozenset[str]:
        """The paths a site's route never reaches: those its card advertises for agentenv, and on a gateway with a
        token SITE_LEGACY_STATE_ROUTES, which an older site's frontend passes on to its backend."""
        return card.reserved | SITE_LEGACY_STATE_ROUTES if self._control_bearer else card.reserved

    async def _fire_website_triggers(self, request: Request, app: str,
                                     status: int) -> tuple[list[asyncio.Task], float | None]:
        """Feed an answered website request to the trigger engine (fail-open)."""
        try:
            # Only a website trigger reads the request's args; a state re-check needs just the method and status.
            args = _request_args(request, await request.body()) if self._trigger_engine.has_website_triggers else {}
            path = site_request_path(request) or "/" + request.path_params.get("path", "")
            return self._trigger_engine.on_website_request(self._request_role(request), app, request.method, path,
                                                           status, args, self._website_op(app, request.method, path))
        except Exception:
            logger.exception("Trigger evaluation failed (fail-open)")
            return [], None

    def _request_role(self, request: HTTPConnection) -> str:
        """The role the gateway attributes a REST request to: the first AgentEnv-Role header; else, from a computer's
        site proxy (AgentEnv-Computer), the role driving that computer as the request arrived; else the default role.
        Read once per request, so its forwarding, its write and its triggers name one role, whoever drives after."""
        known = getattr(request.state, "agentenv_role", None)
        if known is None:
            role = request.headers.get(AGENT_ENV_ROLE_HEADER, "").strip()
            computer = request.headers.get(AGENT_ENV_COMPUTER_HEADER, "").strip()
            known = role or self._drivers.get(computer) or DEFAULT_ROLE
            request.state.agentenv_role = known
        return known

    def _drive(self, role: str, tool_name: str) -> None:
        """An input call to a computer's tools makes its caller that computer's driver as it starts, so a request the
        page sends before the call returns is the caller's too. A read (a screenshot, a wait) changes nothing."""
        if tool_name in self._input_tools:
            self._drivers[self._computer_of[tool_name]] = role


    async def _read_trigger_website_routes(self, body: Any) -> None:
        """Read the routes of each website a website trigger in a register `body` names an `op` of, so registration
        can check the op and requests can be matched by it; one whose card could not be read before is read again."""
        triggers = body.get("triggers") if isinstance(body, dict) else None
        apps = {trigger["when"]["app"] for trigger in triggers if isinstance(trigger, dict)
                and isinstance(trigger.get("when"), dict) and trigger["when"].get("type") == "website"
                and trigger["when"].get("op") is not None and isinstance(trigger["when"].get("app"), str)
                and trigger["when"]["app"] in self.website_urls} if isinstance(triggers, list) else set()
        await asyncio.gather(*(self._read_website_routes(app, again=True) for app in apps))

    async def _read_website_routes(self, app: str, *, again: bool = False) -> None:
        """Read website `app`'s routes from its card once (`again`: once more, when its card could not be read). The
        env card's composition reads them too, so a deploy, which reads that card, leaves them read."""
        if app in self._website_routes and not (again and self._website_routes[app] is None):
            return
        async with httpx.AsyncClient() as client:
            card = await fetch_child_card(client, app, self.rest_proxy_urls.get(app) or self.website_urls[app])
        self._website_routes[app] = website_routes(card) if card is not None else None

    def website_route_names(self, app: str) -> set[str] | None:
        """The names of the routes website `app`'s card names, as last read; None when it has not been read."""
        routes = self._website_routes.get(app)
        return None if routes is None else {route.name for route in routes if route.name is not None}

    def _website_op(self, app: str, method: str, path: str) -> str | None:
        """The name of the route of website `app` a request reached, by the routes last read from its card; never a
        read of its own, so answering a request waits on no card."""
        return route_name(self._website_routes.get(app) or [], method, path)

    async def _site_card(self, app: str) -> SiteCard | None:
        """What ``app``'s card says (``SiteCard``): the paths it advertises for agentenv (``site_reserved_paths``) and
        the names it declares, read once from its server, the one its /svc/ route reaches (else the one its website
        route does), and kept; neither for a site serving no card, one whose card path answers a 4xx or what isn't a
        JSON object, and None, read again next time, while its card can't be read, unreachable or answering a 5xx, so
        its route serves nothing until it knows what to refuse."""
        if app in self._site_cards:
            return self._site_cards[app]
        base_url = self.rest_proxy_urls.get(app) or self.website_urls.get(app)
        if base_url is None:
            return SiteCard(frozenset(), ())
        try:
            async with httpx.AsyncClient() as client:
                response = await client.get(f"{base_url.rstrip('/')}{WELL_KNOWN_PATH}", timeout=CARD_FETCH_TIMEOUT_S)
            if response.status_code >= 500:
                response.raise_for_status()
        except Exception as e:
            logger.warning(f"website {app}: its card could not be read ({type(e).__name__}: {e}), so its route answers "
                           "503 until it can be")
            return None
        try:
            card = response.json() if response.is_success else None
        except ValueError:
            card = None
        address = self.website_urls.get(app) or base_url
        self._site_cards[app] = (SiteCard(site_reserved_paths(card, address), declared_site_names(card),
                                          website_card_name(card))
                                 if isinstance(card, dict) else SiteCard(frozenset(), ()))
        return self._site_cards[app]

    def _names(self, app: str, card: SiteCard | None) -> tuple[str, ...]:
        """The names website ``app`` is reached at: those its env stores, else those its ``card`` declares."""
        return self._site_names.get(app) or (card.names if card else ())

    async def _listed_urls(self) -> list[str]:
        """The address ``list_website_urls`` gives each site, at its url behind the gateway: for a site listed by name,
        its first name (``listed_url``), those its env stores, else those its card declares, else, for a site declaring
        none, the ``fallback_name`` its browser's site proxy routes it at, of the name it goes by (``served_names``:
        its card's, unless two sites' cards give one); else, or while its card can't be read, its url. Cards are read
        together, and those of sites with stored names only when some site needs a fallback."""
        by_name = [site for site in self.website_urls if site in self._listed_by_name]
        cards = await self._site_cards_of([site for site in by_name if site not in self._site_names])
        if any(card is not None and not card.names for card in cards.values()):
            cards |= await self._site_cards_of([site for site in by_name if site in self._site_names])
        goes_by = served_names({site: card.card_name or site for site, card in cards.items() if card is not None})
        listed = []
        for site, url in self.website_urls.items():
            card = cards.get(site)
            names = self._names(site, card) if site in self._listed_by_name else ()
            if not names and card is not None:
                names = (fallback_name(goes_by[site]),)
            listed.append(listed_url(names) or url)
        return listed

    async def _site_cards_of(self, sites: list[str]) -> dict[str, SiteCard | None]:
        """Each of ``sites``' cards (``_site_card``), read at once."""
        return dict(zip(sites, await asyncio.gather(*(self._site_card(site) for site in sites)), strict=True))

    def _backing_keys(self) -> list[str]:
        # rest_proxy_urls entries are the env's backing servers: mcp-<svc> (MCP) + <svc> (website
        # backends). Non-v1 backers (e.g. the injected website_browser) self-omit from the card via 404.
        return list(self.rest_proxy_urls)

    def _environment_name(self, key: str) -> str:
        """The name the env behind the backing server ``key`` is registered as (``route_environment_name``)."""
        return route_environment_name(key, self.rest_proxy_urls.get(key, ""), self.internal_mcp_servers,
                                      website=key in self.website_urls)

    def _rewrite_child_card(self, key: str, card: dict) -> dict:
        """One backing server's card rooted at the gateway (``rewrite_child_card``), stating the ``environment_name``
        the env behind it is registered as, which its own card's name needn't be; a website's ``website/v1`` params
        also name the route the gateway serves it to a browser at, ``/website/<key>/``, as ``browse_url``."""
        card = rewrite_child_card(key, card, self._gateway_extensions())
        card["environment_name"] = self._environment_name(key)
        if key in self.website_urls:
            for ext in (card.get("capabilities") or {}).get("extensions") or []:
                if isinstance(ext, dict) and ext.get("uri") == EXT_WEBSITE_URI:
                    params = ext.get("params") if isinstance(ext.get("params"), dict) else {}
                    ext["params"] = {**params, WEBSITE_BROWSE_URL_PARAM: f"/website/{key}/"}
        return card

    async def _fetch_child_card(self, client: httpx.AsyncClient, key: str, base_url: str) -> dict | None:
        """Fetch + rewrite one backing server's card; None (omit) on 404 / error / timeout / malformed JSON. A
        website's card read here also refreshes the routes its requests are named by."""
        child = await fetch_child_card(client, key, base_url)
        if child is not None and key in self.website_urls:
            self._website_routes[key] = website_routes(child)
        return None if child is None else self._rewrite_child_card(key, child)

    def _gateway_extensions(self) -> list[dict]:
        return GATEWAY_EXTENSIONS

    async def _serve_env_card(self) -> Response:
        """Compose the env card: the gateway's own extensions + each backing server's card nested
        under children_environments (endpoints rewritten to gateway-rooted)."""
        keys = self._backing_keys()
        children: list[dict] = []
        if keys:
            async with httpx.AsyncClient() as client:
                results = await asyncio.gather(
                    *(self._fetch_child_card(client, k, self.rest_proxy_urls[k]) for k in keys),
                    return_exceptions=True,
                )
            for key, result in zip(keys, results):
                if isinstance(result, BaseException):
                    logger.warning(f"env card: child {key} raised {result!r}; omitting")
                elif result is not None:
                    children.append(result)
        card = {
            "name": self.server_name,
            "protocolVersion": PROTOCOL_VERSION,
            "url": RPC_PATH,
            "preferredTransport": "JSONRPC",
            "additionalInterfaces": [{"url": self._mcp.settings.streamable_http_path, "transport": MCP_TRANSPORT}],
            "capabilities": {"extensions": self._gateway_extensions()},
            "children_environments": children,
        }
        return self._json_response(card, 200)

    async def _configure_servers(self, service: str, uri: str, args: dict, *, tolerate: bool) -> list[dict]:
        """Invoke config extension ``uri`` on the server ``service`` names (an MCP server before a website) or on each for
        ``*``, at its own address: never through the gateway's routes, which a bundle's lock may have closed."""
        if service == WILDCARD:
            keys = list(self.rest_proxy_urls)
        else:
            named = [key for key in self.rest_proxy_urls if self._environment_name(key) == service]
            keys = [next((key for key in named if key not in self.website_urls), named[0])] if named else []
        if not keys:
            detail = "the env has no backing servers" if service == WILDCARD else f"no backing server is named {service!r}"
            return [{"service": service, "outcome": "failed", "detail": detail}]
        async with httpx.AsyncClient() as client:
            return list(await asyncio.gather(*(self._configure_server(client, key, uri, args, broadcast=service == WILDCARD,
                                                                      tolerate=tolerate) for key in keys)))

    async def _configure_server(self, client: httpx.AsyncClient, key: str, uri: str, args: dict, *, broadcast: bool,
                                tolerate: bool) -> dict:
        """One server's outcome: a live card that 404s or lacks ``uri`` is skipped if lenient, else failed; any other
        card failure or a missing endpoint fails; a 2xx reply to ``args`` applies, whatever its body; any other fails."""
        website = key in self.website_urls
        lenient = tolerate or (broadcast and website)
        outcome = {"service": self._environment_name(key), **({"website": True} if website else {})}
        base = self.rest_proxy_urls[key].rstrip("/")
        try:
            card = await read_child_card(client, base)
            if card is None and lenient:
                return {**outcome, "outcome": "skipped", "reason": "no_env_card"}
            if card is None:
                raise ValueError(f"it serves no env card, so it advertises no {uri!r}")
            ext = next((e for e in (card.get("capabilities") or {}).get("extensions") or []
                        if isinstance(e, dict) and e.get("uri") == uri), None)
            if ext is None and lenient:
                return {**outcome, "outcome": "skipped", "reason": "extension_not_advertised"}
            if ext is None:
                raise ValueError(f"its card does not advertise {uri!r}")
            ops = operations(ext["params"]) if isinstance(ext.get("params"), dict) else []
            if not ops:
                raise ValueError(f"its card names no endpoint for {uri!r}")
            _, _, _, verb, endpoint = ops[0]
            body = {"params": args} if verb == "GET" else {"json": args}
            response = await client.request(verb, f"{base}{endpoint}", timeout=self.SERVER_CONFIG_TIMEOUT_S, **body)
            if not response.is_success:
                excerpt = response.text[:self.SERVER_CONFIG_REPLY_EXCERPT_CHARS]
                raise ValueError(f"{uri!r} answered HTTP {response.status_code}: {excerpt}")
        except httpx.HTTPStatusError as e:
            return {**outcome, "outcome": "failed", "detail": f"its card answered HTTP {e.response.status_code}"}
        except Exception as e:  # any one server's failure is its outcome, so a broadcast still tries every other
            detail = str(e) or type(e).__name__
            return {**outcome, "outcome": "failed", "detail": detail[:self.SERVER_CONFIG_DETAIL_MAX_CHARS]}
        return {**outcome, "outcome": "applied"}

    def _jsonrpc_error(self, request_id: Any, code: int, message: str) -> Response:
        return self._json_response({"jsonrpc": "2.0", "id": request_id, "error": {"code": code, "message": message}}, 200)

    async def _serve_env_data_plane(self, request: Request) -> Response:
        """Env-level v1 data plane: forward data/reset|add|get to the single backing MCP server
        (`-32000` unless exactly one). Multi-child fan-out is a MultiEnv follow-up."""
        try:
            body = await request.json()
        except Exception:
            return self._jsonrpc_error(None, -32700, "Parse error")
        if not isinstance(body, dict):
            return self._jsonrpc_error(None, -32600, "Invalid request")
        request_id = body.get("id")
        method = body.get("method")
        if method not in (METHOD_RESET, METHOD_ADD, METHOD_GET):
            return self._jsonrpc_error(request_id, -32601, f"Method not found: {method}")
        keys = self._backing_keys()
        if len(keys) != 1:
            return self._jsonrpc_error(request_id, -32000, f"env-level {method} requires exactly one backing server, found {len(keys)}")
        target_url = f"{self.rest_proxy_urls[keys[0]].rstrip('/')}{RPC_PATH}"
        try:
            async with httpx.AsyncClient() as client:
                response = await client.post(target_url, json=body, timeout=self.REST_PROXY_TIMEOUT_S)
        except Exception as e:
            logger.error(f"env data plane forward to {target_url} failed: {e}")
            return self._jsonrpc_error(request_id, -32000, f"forward failed: {e}")
        return Response(
            content=response.content,
            status_code=response.status_code,
            media_type=response.headers.get("content-type", "application/json"),
        )

    async def _ensure_child_sessions(self) -> dict[str, ClientSession]:
        return await self._sessions.sessions()

    async def _close_child_sessions(self) -> None:
        await self._sessions.close()

    async def _call_child_tool(self, server_url: str, tool_name: str, arguments: dict, *,
                               caller: Caller | None = None, report: bool) -> CallToolResult:
        """Every child tools/call (MCP proxy, /step, trigger engine, deferred calls), with the caller's `_meta` stamp
        (none for an unattributed trigger action), on its child's session (see child_sessions). Discovery is not redone
        on a reconnect; the registered proxies look their child up by URL. The deferred calls a result declares are taken
        off it here, before anyone sees it, and scheduled as the caller's role, reported to the triggers once made unless
        ``report`` is False (the trigger engine's own calls). It has no default: a trigger action's call that left it
        out would have the calls it defers provoke triggers again."""
        meta = caller.meta() if caller is not None else None
        role = caller.role if caller is not None else DEFAULT_ROLE
        self._drive(role, tool_name)
        result = await self._sessions.call(server_url, tool_name, arguments, meta, timeout=self.TOOL_CALL_TIMEOUT_S)
        return self._deferred.take(result, server_url, role, report=report)

    async def _ensure_tools_discovered(self) -> None:
        """Idempotent discovery over the process's child sessions (startup, MCP session start, /step, /state, triggers)."""
        if self._tools_discovered:
            return
        async with self._discover_lock:
            if self._tools_discovered:
                return
            if self._tool_name_clashes:  # the servers' names don't change, so neither does a clash
                raise ToolNameClash(self._tool_name_clashes)
            sessions = await self._ensure_child_sessions()
            try:
                await self._discover_and_register_tools(sessions)
            except ToolNameClash as e:
                self._tool_name_clashes = e.clashes
                logger.error(f"Tool discovery refused: {e}. The env serves none of its servers' tools")
                raise
            except Exception:
                logger.exception("Tool discovery failed")
                for server in self.internal_mcp_servers:
                    self._server_tools.pop(server.name, None)  # the gateway's own entry stays
                self._tools_discovered = False
                raise

    async def _discover_and_register_tools(self, sessions: dict[str, ClientSession]) -> None:
        """Discover tools from all internal servers via persistent sessions and register proxies: for every tool once
        every server has listed and no two sources share a name (ToolNameClash), else for none."""
        logger.info(f"Discovering tools from {len(self.internal_mcp_servers)} internal server(s)...")
        listed: list[tuple[InternalMCPServer, list[MCPTool]]] = []
        for server in self.internal_mcp_servers:
            try:
                session = sessions[server.mcp_url]
                # bounded: this runs under _discover_lock, which startup and every MCP connect wait on
                tools_result = await asyncio.wait_for(session.list_tools(), timeout=CHILD_DISCOVERY_TIMEOUT_S)
            except Exception as e:
                logger.error(f"Failed to discover tools from {server.name}: {e}")
                child = self._sessions.current.get(server.mcp_url)
                if is_dead_session(e) and child is not None and child.session is session:
                    await self._sessions.replace(child)
                raise
            logger.info(f"Found {len(tools_result.tools)} tool(s) from {server.name}")
            listed.append((server, tools_result.tools))
        # get_time and the scheduled-check tools are left out: a backing server's tool of that name wins, and the
        # clock and the checks refuse to turn on over it
        sources: dict[str, list[str]] = {
            tool.name: ["gateway"] for tool in self._server_tools.get("gateway", [])
            if tool.name != GET_TIME_TOOL_NAME and tool.name not in CHECK_TOOL_NAMES
            and tool.name != MESSAGE_USER_TOOL_NAME and tool.name != STAY_QUIET_TOOL_NAME}
        for server, tools in listed:
            for tool in tools:
                sources.setdefault(tool.name, []).append(server.name)
        clashes = {name: names for name, names in sources.items() if len(names) > 1}
        if clashes:
            raise ToolNameClash(clashes)
        proxies = [(server, tool, self._proxy_tool(server.mcp_url, tool)) for server, tools in listed for tool in tools]
        for server, tool, proxy in proxies:
            self._mcp._tool_manager._tools[tool.name] = proxy
            self._tool_server_urls[tool.name] = server.mcp_url
            logger.debug(f"Registered proxy tool: {tool.name}")
        for server, tools in listed:
            self._server_tools[server.name] = tools
        computer_tools = [(server.name, tool) for server, tools in listed if server.name in self._computers
                          for tool in tools]
        self._computer_of = {tool.name: computer for computer, tool in computer_tools}
        self._input_tools = frozenset(tool.name for _, tool in computer_tools if not _read_only(tool))
        self._hidden_by_default = {
            tool.name for _, tools in listed for tool in tools
            if (tool.meta or {}).get(AGENT_ENV_HIDDEN_BY_DEFAULT_META_KEY) is True}
        self._tools_discovered = True
        if self._mirror_get_time_descriptor():
            logger.info(f"Re-mirrored '{GET_TIME_TOOL_NAME}' descriptor after tool discovery")
        if self._mirror_check_descriptors():
            logger.info("Re-mirrored the scheduled-check tool descriptors after tool discovery")
        # list_website_urls sits in _server_tools from construction, so a memo may predate the backing tools
        self._trigger_engine.invalidate_readonly_cache()

    @staticmethod
    def _json_response(data: dict | list, status_code: int) -> Response:
        return Response(content=json.dumps(data), status_code=status_code, media_type="application/json")

    @staticmethod
    def _format_role_rules(rules: dict[str, bool]) -> dict:
        return {
            "disabled": sorted(k for k, v in rules.items() if v),
            "allowed": sorted(k for k, v in rules.items() if not v),
        }

    def _apply_rule(self, role: str, tool: str, value: bool) -> None:
        if role == WILDCARD and tool == WILDCARD:
            self._role_rules.clear()
            self._role_rules[WILDCARD] = {WILDCARD: value}
        elif role == WILDCARD:
            for r in self._role_rules:
                self._role_rules[r][tool] = value
            self._role_rules.setdefault(WILDCARD, {})[tool] = value
        elif tool == WILDCARD:
            self._role_rules[role] = {WILDCARD: value}
        else:
            self._role_rules.setdefault(role, {})[tool] = value

    async def _handle_role_mutation(self, request: Request, action: str) -> Response:
        try:
            body = await request.json()
        except Exception:
            return self._json_response({"error": "Invalid JSON body"}, 400)
        role = body.get("role")
        if not isinstance(role, str) or not role:
            return self._json_response({"error": "Missing or invalid 'role' field"}, 400)
        tools = body.get("tools")
        if tools == WILDCARD:
            target_keys = [WILDCARD]
        elif isinstance(tools, list) and all(isinstance(t, str) for t in tools):
            target_keys = tools
        else:
            return self._json_response(
                {"error": "'tools' must be a list of strings or the string '*'"},
                400,
            )
        value = action == TOOL_DISABLE_ACTION
        async with self._role_rules_lock:
            for tool in target_keys:
                self._apply_rule(role, tool, value)
            snapshot = self._format_role_rules(self._role_rules.get(role, {}))
        return self._json_response({"role": role, **snapshot}, 200)

    async def _handle_step(self, request: Request) -> Response:
        if (unavailable := await self._discovery_unavailable()) is not None:
            return unavailable
        try:
            body = await request.json()
        except Exception:
            return self._json_response({"error": "Invalid JSON body"}, 400)
        action = body.get("action")
        role = self._request_role(request)
        source = _step_source(body)
        if source is None:
            return self._json_response({"error": f"'source' may only be '{STEP_SOURCE_POST_TURN_HOOK}', with a "
                                                 "non-empty 'hook_artifact_id' naming the hook"}, 400)
        if action == "list_tools":
            return self._step_list_tools(role)
        elif action == "call_tool":
            return await self._step_call_tool(body, role, source)
        else:
            return self._json_response({"error": f"Unknown action: {action}. Expected 'list_tools' or 'call_tool'."}, 400)

    def _step_list_tools(self, role: str) -> Response:
        """Return a flat list of all registered tools, filtered by role."""
        tools = [
            {
                "name": tool.name,
                "description": tool.description or "",
                "parameters": tool.inputSchema or {"type": "object", "properties": {}},
            }
            for server_tools in self._server_tools.values()
            for tool in server_tools
            if not self._is_disabled(role, tool.name)
        ]
        return self._json_response({"tools": tools}, 200)

    async def _step_call_tool(self, body: dict, role: str, source: dict = _STEP_API) -> Response:
        tool_name = body.get("tool_name")
        if not tool_name or not isinstance(tool_name, str):
            return self._json_response({"error": "Missing or invalid 'tool_name' field"}, 400)
        arguments = body.get("arguments", {})
        if not isinstance(arguments, dict):
            return self._json_response({"error": "'arguments' must be a JSON object"}, 400)

        if self._is_disabled(role, tool_name):
            return self._json_response(
                {"error": f"Tool '{tool_name}' is disabled for role '{role}'"},
                403,
            )

        server_url = self._tool_server_urls.get(tool_name)
        if server_url is None:
            return await self._step_call_gateway_tool(tool_name, arguments, role, source)
        tool_call_event_id = await self._log_event({
            "event_type": "tool_call",
            **source,
            "tool_call": {"function_name": tool_name, "arguments": arguments},
            **self._attribution(role),
        })
        try:
            async with self._tool_call_guard():
                changelog_before = self._query_changelog_id()
                try:
                    result = await self._call_child_tool(server_url, tool_name, arguments, caller=Caller(role=role),
                                                         report=True)
                except Exception as e:
                    await self._log_failed_call(tool_call_event_id, changelog_before, e, **source)
                    raise
                changelog_id = self._query_changelog_id()

            await self._log_event({
                "event_type": "tool_call_result",
                **source,
                "tool_call_event_id": tool_call_event_id,
                "tool_call_result": result.model_dump(mode="json"),
                "changelog_id_before": changelog_before,
                "changelog_id": changelog_id,
            })
            barrier_tasks, barrier_timeout_s = self._fire_triggers(role, tool_name, arguments, result)
            await self._await_barriers(barrier_tasks, barrier_timeout_s)
            response_data = result.model_dump(mode="json", exclude_none=True)
            response_data["changelog_id"] = changelog_id
            return self._json_response(response_data, 200)
        except asyncio.TimeoutError:
            return self._json_response({"error": f"Tool '{tool_name}' timed out after {self.TOOL_CALL_TIMEOUT_S}s"}, 504)
        except Exception as e:
            logger.exception(f"/step call_tool '{tool_name}' failed")
            error_detail = str(e) or repr(e)
            return self._json_response({"error": f"Tool execution failed ({type(e).__name__}): {error_detail}"}, 500)

    async def _step_call_gateway_tool(self, tool_name: str, arguments: dict, role: str = DEFAULT_ROLE,
                                      source: dict = _STEP_API) -> Response:
        """Call a FastMCP-registered tool (e.g. list_website_urls) for /step."""
        tool = self._mcp._tool_manager._tools.get(tool_name)
        if tool is None:
            return self._json_response({"error": f"Unknown tool: {tool_name}"}, 404)
        tool_call_event_id = await self._log_event({
            "event_type": "tool_call",
            **source,
            "tool_call": {"function_name": tool_name, "arguments": arguments},
            **self._attribution(role),
        })
        try:
            async with self._tool_call_guard():
                # bound as the MCP path binds it, so a tool that acts for its caller (schedule_check) reads the role
                token = Caller(role=role, session=Caller.current().session).bind()
                try:
                    result = await tool.run(arguments)
                finally:
                    Caller.reset(token)
                changelog_id = self._query_changelog_id()
            if isinstance(result, CallToolResult):
                response_data = result.model_dump(mode="json", exclude_none=True)
            else:
                text = json.dumps(result) if not isinstance(result, str) else result
                result = CallToolResult(content=[TextContent(type="text", text=text)], isError=False)
                response_data = result.model_dump(mode="json", exclude_none=True)
            await self._log_event({
                "event_type": "tool_call_result",
                **source,
                "tool_call_event_id": tool_call_event_id,
                "tool_call_result": response_data,
                "changelog_id": changelog_id,
            })
            barrier_tasks, barrier_timeout_s = self._fire_triggers(role, tool_name, arguments, result)
            await self._await_barriers(barrier_tasks, barrier_timeout_s)
            response_data["changelog_id"] = changelog_id
            return self._json_response(response_data, 200)
        except Exception as e:
            logger.exception(f"/step call_tool '{tool_name}' failed")
            error_detail = str(e) or repr(e)
            return self._json_response({"error": f"Tool execution failed ({type(e).__name__}): {error_detail}"}, 500)

    def _register_get_time_tool(self) -> None:
        """Expose the agent-facing clock read (idempotent). Called on arm only."""
        if GET_TIME_TOOL_NAME in self._tool_server_urls:
            raise ValueError(f"'{GET_TIME_TOOL_NAME}' is already registered by a backing server")
        tools = self._mcp._tool_manager._tools
        if GET_TIME_TOOL_NAME in tools:
            return
        tool = build_get_time_tool(self._clock, self._create_arg_model_from_schema)
        tools[GET_TIME_TOOL_NAME] = tool
        if self._mirror_get_time_descriptor():
            self._trigger_engine.invalidate_readonly_cache()

    def _mirror_get_time_descriptor(self) -> bool:
        """Mirror the registered tool into `_server_tools` — what `/step list_tools`, `/state` and
        `TriggerEngine._is_readonly` read. Derived from the tool so the two cannot drift. Returns
        whether it appended."""
        if not self._tools_discovered or GET_TIME_TOOL_NAME in self._tool_server_urls:
            return False
        tool = self._mcp._tool_manager._tools.get(GET_TIME_TOOL_NAME)
        if tool is None:
            return False
        mirrored = self._server_tools.setdefault("gateway", [])
        if any(t.name == GET_TIME_TOOL_NAME for t in mirrored):
            return False
        mirrored.append(MCPTool(name=tool.name, description=tool.description,
                                inputSchema=tool.parameters, annotations=tool.annotations))
        return True

    def _unregister_get_time_tool(self) -> None:
        """Remove it on clear (idempotent). A backing server's tool of the same name is left alone."""
        tools = self._mcp._tool_manager._tools
        if GET_TIME_TOOL_NAME in self._tool_server_urls or GET_TIME_TOOL_NAME not in tools:
            return
        del tools[GET_TIME_TOOL_NAME]
        remaining = [t for t in self._server_tools.get("gateway", []) if t.name != GET_TIME_TOOL_NAME]
        if remaining:
            self._server_tools["gateway"] = remaining
        else:
            self._server_tools.pop("gateway", None)
        self._trigger_engine.invalidate_readonly_cache()

    def _register_check_tools(self) -> None:
        """Expose schedule_check and its siblings when a config names roles, rebuilt on each config so their
        descriptions carry its max_active and min_interval."""
        self._unregister_check_tools()
        tools = self._mcp._tool_manager._tools
        for tool in build_check_tools(self._notifications, self._create_arg_model_from_schema):
            if tool.name not in self._tool_server_urls:
                tools[tool.name] = tool
        if self._mirror_check_descriptors():
            self._trigger_engine.invalidate_readonly_cache()

    def _mirror_check_descriptors(self) -> bool:
        """Mirror the registered scheduled-check tools into `_server_tools`, as `_mirror_get_time_descriptor` does for
        get_time. Returns whether it appended."""
        if not self._tools_discovered or not self._notifications.enabled:
            return False
        mirrored = self._server_tools.setdefault("gateway", [])
        present = {t.name for t in mirrored}
        added = False
        for name in CHECK_TOOL_NAMES:
            tool = self._mcp._tool_manager._tools.get(name)
            if tool is None or name in present or name in self._tool_server_urls:
                continue
            mirrored.append(MCPTool(name=tool.name, description=tool.description,
                                    inputSchema=tool.parameters, annotations=tool.annotations))
            added = True
        return added

    def _unregister_check_tools(self) -> None:
        """Remove them when a task turns scheduled checks off or clears (idempotent); a backing server's are left."""
        tools = self._mcp._tool_manager._tools
        for name in CHECK_TOOL_NAMES:
            if name not in self._tool_server_urls:
                tools.pop(name, None)
        remaining = [t for t in self._server_tools.get("gateway", []) if t.name not in CHECK_TOOL_NAMES
                     or t.name in self._tool_server_urls]
        if remaining:
            self._server_tools["gateway"] = remaining
        else:
            self._server_tools.pop("gateway", None)
        self._trigger_engine.invalidate_readonly_cache()

    def _register_user_chat_tool(self) -> None:
        """Expose message_user to the roles the user-chat config names (rebuilt so it names the user)."""
        tools = self._mcp._tool_manager._tools
        if MESSAGE_USER_TOOL_NAME in self._tool_server_urls:
            return
        tool = build_user_chat_tool(self._user_chat, self._create_arg_model_from_schema)
        tools[MESSAGE_USER_TOOL_NAME] = tool
        mirrored = [t for t in self._server_tools.get("gateway", []) if t.name != MESSAGE_USER_TOOL_NAME]
        mirrored.append(MCPTool(name=tool.name, description=tool.description, inputSchema=tool.parameters,
                                annotations=tool.annotations))
        self._server_tools["gateway"] = mirrored
        self._sync_stay_quiet_tool()
        self._trigger_engine.invalidate_readonly_cache()

    def _sync_stay_quiet_tool(self) -> None:
        """stay_quiet exists only while the user-chat config turns it on (opt-in); otherwise it is absent."""
        tools = self._mcp._tool_manager._tools
        if STAY_QUIET_TOOL_NAME in self._tool_server_urls:
            return
        mirrored = [t for t in self._server_tools.get("gateway", []) if t.name != STAY_QUIET_TOOL_NAME]
        if self._user_chat.stay_quiet:
            tool = build_stay_quiet_tool(self._user_chat, self._create_arg_model_from_schema)
            tools[STAY_QUIET_TOOL_NAME] = tool
            mirrored.append(MCPTool(name=tool.name, description=tool.description, inputSchema=tool.parameters,
                                    annotations=tool.annotations))
        else:
            tools.pop(STAY_QUIET_TOOL_NAME, None)
        if mirrored:
            self._server_tools["gateway"] = mirrored
        else:
            self._server_tools.pop("gateway", None)

    def _unregister_user_chat_tool(self) -> None:
        """Remove message_user and stay_quiet when the chat is turned off or cleared; a backing server's are left."""
        tools = self._mcp._tool_manager._tools
        if MESSAGE_USER_TOOL_NAME in self._tool_server_urls:
            return
        tools.pop(MESSAGE_USER_TOOL_NAME, None)
        if STAY_QUIET_TOOL_NAME not in self._tool_server_urls:
            tools.pop(STAY_QUIET_TOOL_NAME, None)
        remaining = [t for t in self._server_tools.get("gateway", [])
                     if t.name not in (MESSAGE_USER_TOOL_NAME, STAY_QUIET_TOOL_NAME)]
        if remaining:
            self._server_tools["gateway"] = remaining
        else:
            self._server_tools.pop("gateway", None)
        self._trigger_engine.invalidate_readonly_cache()

    def _create_and_register_proxy_tool(self, server_url: str, tool: MCPTool) -> None:
        self._mcp._tool_manager._tools[tool.name] = self._proxy_tool(server_url, tool)

    def _proxy_tool(self, server_url: str, tool: MCPTool) -> FastMCPTool:
        """A proxy tool that forwards calls to an internal server via its persistent session."""
        tool_name = tool.name
        tool_description = tool.description or ""
        input_schema = tool.inputSchema or {"type": "object", "properties": {}}

        async def proxy(**kwargs) -> CallToolResult:
            # The session's own caller, never anything the inbound request wrote: the same value the disabled check
            # and trigger attribution already keyed this call on.
            caller = Caller.current()
            tool_call_event_id = await self._log_event({
                "event_type": "tool_call",
                "tool_call": {
                    "function_name": tool_name,
                    "arguments": kwargs,
                },
                **self._attribution(caller.role),
            })

            async with self._tool_call_guard():
                changelog_before = self._query_changelog_id()
                try:
                    result = await self._call_child_tool(server_url, tool_name, kwargs, caller=caller, report=True)
                except Exception as e:
                    await self._log_failed_call(tool_call_event_id, changelog_before, e)
                    raise
                changelog_id = self._query_changelog_id()

            await self._log_event({
                "event_type": "tool_call_result",
                "tool_call_event_id": tool_call_event_id,
                "tool_call_result": result.model_dump(mode="json"),
                "changelog_id_before": changelog_before,
                "changelog_id": changelog_id,
            })
            return result

        # The child validates its own arguments: the model declares none and forwards what the caller sent, as /step
        # does, so a missing, misnamed, undeclared or wrong-typed argument gets the child's own answer. The one repair
        # kept from the typed model: a JSON string for a declared parameter that takes no strings is decoded to the
        # list, dict or null it holds when the parameter takes that.
        arg_model = create_model(f"{tool_name}Args", __base__=_ForwardingArgModelBase)
        arg_model.json_container_params = _json_container_params(input_schema)
        return FastMCPTool(
            fn=proxy,
            name=tool_name,
            description=tool_description,
            parameters=input_schema,
            fn_metadata=FuncMetadata(arg_model=arg_model),
            is_async=True,
        )

    @staticmethod
    def _create_arg_model_from_schema(tool_name: str, schema: dict[str, Any]):
        fields = {}
        properties = schema.get("properties", {})
        required = set(schema.get("required", []))
        for name in properties:
            if name in required:
                fields[name] = (Any, ...)
            else:
                fields[name] = (Any, None)
        if not fields:
            return create_model(f"{tool_name}Args", __base__=_ProxyArgModelBase)
        return create_model(f"{tool_name}Args", __base__=_ProxyArgModelBase, **fields)

    def _close_trajectory_file(self) -> None:
        if self._trajectory_file and not self._trajectory_file.closed:
            self._trajectory_file.close()

    async def _log_native_tool_call(self, name: str, arguments: dict | None, role: str) -> str | None:
        """Trajectory record for a gateway-owned tool on the MCP path (fail-open)."""
        try:
            return await self._log_event({
                "event_type": "tool_call",
                "tool_call": {"function_name": name, "arguments": arguments or {}},
                **self._attribution(role),
            })
        except Exception:
            logger.exception(f"Failed to log tool_call for gateway tool '{name}'")
            return None

    async def _log_native_tool_result(self, event_id: str | None, result: Any) -> None:
        if event_id is None:
            return
        try:
            await self._log_event({
                "event_type": "tool_call_result",
                "tool_call_event_id": event_id,
                "tool_call_result": result,
            })
        except Exception:
            logger.exception("Failed to log tool_call_result for a gateway tool")

    async def _log_failed_call(self, tool_call_event_id: str, changelog_before: int | None, error: Exception,
                               **source: str) -> None:
        """Close a failed call's write window, which may hold a write it committed first (fail-open)."""
        try:
            await self._log_event({"event_type": "tool_call_failed", **source, "tool_call_event_id": tool_call_event_id,
                                   "error": f"{type(error).__name__}: {str(error)[:300]}",
                                   "changelog_id_before": changelog_before, "changelog_id": self._query_changelog_id()})
        except Exception:
            logger.exception("Failed to log a failed tool call")

    def _attribution(self, role: str) -> dict:
        """Who made a tool call, for its trajectory event: the caller's role, and the trigger fires it was made for
        when that role is an executor realizing them."""
        causes = self._trigger_engine.caused_by(role)
        return {"role": role, **({"caused_by": causes} if causes else {})}

    async def _log_event(self, event: dict) -> str:
        async with self._event_lock:
            self._event_counter += 1
            event_id = f"event_{self._event_counter}"
            event["event_id"] = event_id
            event["timestamp_utc"] = datetime.now(timezone.utc).isoformat()
            # Wall time says nothing under a fast clock; stamp the gateway clock too — omitted when unarmed (TriggerEngine._emit's idiom).
            virtual = self._clock.now()
            if virtual is not None:
                event["virtual_time"] = _iso(virtual)
            self._trajectory_file.write(json.dumps(
                event, default=lambda o: o.model_dump(mode="json") if hasattr(o, "model_dump") else str(o),
            ) + "\n")
            self._trajectory_file.flush()
            self._changes.observe(event)
        return event_id

    async def _serve_changes(self, request: Request) -> Response:
        """The changelog rows after ``after_id`` (at most ``limit``, oldest first), each with its actors (see ``changes``)."""
        try:
            after_id = int(request.query_params.get("after_id", 0))
            limit = int(request.query_params.get("limit", CHANGES_PAGE_DEFAULT))
        except ValueError:
            return self._json_response({"ok": False, "error": "after_id and limit must be integers"}, 400)
        if after_id < 0 or not 1 <= limit <= CHANGES_PAGE_MAX:
            return self._json_response(
                {"ok": False, "error": f"after_id must be >= 0 and limit between 1 and {CHANGES_PAGE_MAX}"}, 400)
        if self._db_conn is None:
            return self._json_response({"ok": False, "error": "this env keeps no changelog"}, 404)
        try:
            rows = await asyncio.to_thread(self._read_changelog, after_id, limit + 1)
        except Exception as e:
            logger.exception("Reading the changelog failed")
            return self._json_response({"ok": False, "error": f"changelog unavailable: {e}"}, 503)
        rows, has_more = rows[:limit], len(rows) > limit
        actors = self._changes.actors([row["id"] for row in rows])
        return self._json_response(
            {"changes": [{**row, "actors": who} for row, who in zip(rows, actors)], "has_more": has_more}, 200)

    def _read_changelog(self, after_id: int, count: int) -> list[dict]:
        with self._db_conn.cursor() as cur:
            cur.execute('SELECT id, "timestamp", schema_name, table_name, operation, row_id, summary, changed_fields '
                        "FROM public._changelog WHERE id > %s ORDER BY id LIMIT %s", (after_id, count))
            names = [column[0] for column in cur.description]
            rows = [dict(zip(names, values)) for values in cur.fetchall()]
        for row in rows:
            row["timestamp"] = row["timestamp"].isoformat()
        return rows

    def _serve_trajectory(self) -> Response:
        """Stream the whole env trajectory as JSONL; only a mid-write tail line can arrive torn."""
        try:
            total = os.path.getsize(GATEWAY_TRAJECTORY_FILE)
        except OSError as e:
            return self._json_response({"ok": False, "error": f"trajectory file unavailable: {e}"}, 404)

        def _iter():
            with open(GATEWAY_TRAJECTORY_FILE, "rb") as f:
                while chunk := f.read(65536):
                    yield chunk

        return StreamingResponse(_iter(), media_type="application/jsonl", headers={"X-Trajectory-Total-Bytes": str(total)})

    async def _discovery_unavailable(self) -> Response | None:
        """The 503 for a request that needs the servers' tools while their discovery can't complete; None once it has."""
        try:
            await self._ensure_tools_discovered()
        except ToolNameClash as e:
            return self._json_response({"error": f"{e}, so the env serves none of its servers' tools."}, 503)
        except Exception:
            return self._json_response(
                {"error": "Tool discovery has not completed. Internal MCP servers may be unavailable."},
                503,
            )
        return None

    async def _refuse_disabled_calls(self, body: bytes, role: str) -> Response | None:
        """The refusal for a child MCP POST through ``/svc`` calling a tool `role` may not call; None to forward it."""
        if (names := called_tools(body)) is None:  # unread, it could carry a call a lenient server parses (gzip)
            return tool_call_refusal(body, "The request body is not JSON")
        if not names:
            return None
        if (unavailable := await self._discovery_unavailable()) is not None:
            return unavailable  # a tool hidden by default is known only once discovery has listed it
        disabled = next((name for name in names if self._is_disabled(role, name)), None)
        return None if disabled is None else tool_call_refusal(body, f"Tool '{disabled}' is disabled for role '{role}'")


class _ProxyArgModelBase(ArgModelBase):
    """ArgModelBase subclass that excludes unset fields from model_dump_one_level().

    This keeps a tool the gateway serves itself from receiving null values for
    optional parameters that the caller didn't provide. Pydantic's model_fields_set
    tracks which fields were actually present in the input, so explicitly
    provided null values are still forwarded correctly.
    """

    def model_dump_one_level(self) -> dict[str, Any]:
        kwargs: dict[str, Any] = {}
        for field_name, field_info in self.__class__.model_fields.items():
            if field_name not in self.model_fields_set:
                continue
            value = getattr(self, field_name)
            output_name = field_info.alias if field_info.alias else field_name
            kwargs[output_name] = value
        return kwargs


class _ForwardingArgModelBase(ArgModelBase):
    """A child proxy's arguments: no declared fields, so nothing is required or typed, and every key the caller sent
    (an explicit null included) is forwarded as sent. The exception is the JSON-string repair the gateway's typed model
    used to give through FastMCP's pre-parsing: a string sent for a declared parameter that takes no strings is decoded
    when it decodes to a list, dict or null the parameter takes (``_json_container_params``), so a model's '["a"]'
    still reaches a strict child as a list and "null" as null."""

    model_config = ConfigDict(extra="allow")
    json_container_params: ClassVar[dict[str, tuple[type, ...]]] = {}

    def model_dump_one_level(self) -> dict[str, Any]:
        kwargs = dict(self.model_extra or {})
        for name, kinds in self.json_container_params.items():
            value = kwargs.get(name)
            if not isinstance(value, str):
                continue
            try:
                decoded = json.loads(value)
            except ValueError:
                continue
            if isinstance(decoded, kinds):
                kwargs[name] = decoded
        return kwargs


_JSON_CONTAINER_TYPES: dict[str, type] = {"array": list, "object": dict}


_JSON_VALUE_TYPES: dict[type, str] = {str: "string", type(None): "null", list: "array", dict: "object", bool: "boolean"}
_SCHEMA_REF_DEPTH = 8  # local $ref hops followed when typing a property; deeper (or cyclic) refs add no type


def _schema_types(schema: Any, root: Any = None, depth: int = 0) -> set[str]:
    """The JSON types a property schema allows: its `type` (a name or a list), those of its anyOf/oneOf/allOf branches
    (allOf: [{$ref}] is how older pydantic and zod wrap a reference), and those of a local `$ref` (``#/$defs/...``,
    ``#/definitions/...``) into ``root``, the tool's input schema, plus the types of its `enum` / `const` values.
    Empty when the schema says nothing about type."""
    if not isinstance(schema, dict) or depth > _SCHEMA_REF_DEPTH:
        return set()
    declared = schema.get("type")
    types = {declared} if isinstance(declared, str) else {t for t in declared or () if isinstance(t, str)}
    values = list(schema.get("enum") or ()) + ([schema["const"]] if "const" in schema else [])
    types |= {_JSON_VALUE_TYPES.get(type(v), "number") for v in values}
    for key in ("anyOf", "oneOf", "allOf"):
        for branch in schema.get(key) or ():
            types |= _schema_types(branch, root, depth + 1)
    ref = schema.get("$ref")
    if isinstance(ref, str) and ref.startswith("#/"):
        target: Any = root
        for part in ref[2:].split("/"):
            part = part.replace("~1", "/").replace("~0", "~")
            target = target.get(part) if isinstance(target, dict) else None
        types |= _schema_types(target, root, depth + 1)
    return types


def _json_container_params(input_schema: dict[str, Any]) -> dict[str, tuple[type, ...]]:
    """Each declared property that takes no string, with the Python types a JSON string sent for it may decode to, as
    the typed model's FastMCP pre-parsing did: a list or dict when the child types it array or object, or names no
    type at all (``{}``), and None (the string "null") always. A property that accepts a string keeps the string the
    caller sent, and a string decoding to a number or boolean stays a string."""
    params: dict[str, tuple[type, ...]] = {}
    for name, schema in (input_schema.get("properties") or {}).items():
        types = _schema_types(schema, input_schema)
        if "string" in types:
            continue
        containers = types & _JSON_CONTAINER_TYPES.keys() if types else _JSON_CONTAINER_TYPES.keys()
        params[name] = (*(_JSON_CONTAINER_TYPES[t] for t in sorted(containers)), type(None))
    return params


def _step_source(body: dict) -> dict | None:
    """The trajectory tag of a /step call: step_api, or the post-turn hook its body names; None for any other source."""
    if "source" not in body:
        return _STEP_API
    hook = body.get("hook_artifact_id")
    if body["source"] != STEP_SOURCE_POST_TURN_HOOK or not isinstance(hook, str) or not hook:
        return None
    return {"source": STEP_SOURCE_POST_TURN_HOOK, "hook_artifact_id": hook}


def _request_args(request: Request, body: bytes) -> dict:
    """A request's query parameters and form or JSON-object body fields (the body wins a clash; repeats become lists)."""
    args = _fields(parse_qsl(request.url.query, keep_blank_values=True))
    media_type = request.headers.get("content-type", "").partition(";")[0].strip().lower()
    if media_type == "application/x-www-form-urlencoded":
        args.update(_fields(parse_qsl(body.decode("utf-8", "replace"), keep_blank_values=True)))
    elif media_type == "application/json" or media_type.endswith("+json"):
        try:
            parsed = json.loads(body)
        except ValueError:
            parsed = None
        if isinstance(parsed, dict):
            args.update(parsed)
    return args


def _fields(pairs: list[tuple[str, str]]) -> dict:
    grouped: dict[str, list[str]] = {}
    for key, value in pairs:
        grouped.setdefault(key, []).append(value)
    return {key: values[0] if len(values) == 1 else values for key, values in grouped.items()}


def _normalized(path: str) -> str:
    return posixpath.normpath("/" + path.lstrip("/"))


def reserved_site_path(path: str, reserved: frozenset[str] = frozenset()) -> bool:
    """Whether ``path``, as a site's server would route it, is its data plane or its env card, or one of the paths
    ``reserved`` names (``site_reserved_paths``), or under one, judged as the /svc guard judges
    (``is_child_mcp_path``)."""
    return canonical_path(path) == WELL_KNOWN_PATH or any(is_child_mcp_path(path, base)
                                                          for base in (RPC_PATH, *reserved))


def route_environment_name(key: str, base_url: str, servers: list[InternalMCPServer], *, website: bool) -> str:
    """The name the env behind the backing server ``key``, at ``base_url``, is registered as. A website's key is its
    name. Any other key is an MCP server's route, ``mcp-<name>``, or a child env's own name, a computer's, which may
    start ``mcp-`` too; the internal MCP server whose endpoint is at the route's backend says which: one under the
    route's base address first, else one on its host, as a server whose card is on another port than its MCP endpoint
    is. With no such server, an ``mcp-`` key is an MCP server's route."""
    stripped = key.removeprefix("mcp-")
    if website or stripped == key:
        return key
    base = base_url.rstrip("/")
    host = urlsplit(base).hostname

    def at_backend(name: str) -> int:
        urls = [server.mcp_url for server in servers if server.name == name]
        if any(url.startswith(f"{base}/") for url in urls) and base:
            return 2
        return 1 if host and any(urlsplit(url).hostname == host for url in urls) else 0

    route, own = at_backend(stripped), at_backend(key)
    return key if own > route else stripped


def site_mcp_endpoints(servers: list[InternalMCPServer], website_urls: dict[str, str],
                       rest_proxy_urls: dict[str, str]) -> dict[str, str]:
    """The MCP endpoint, as a path under its /svc/<name>/ base, of each site that is an internal MCP server too, by
    name: where a call through /svc/<name>/ gets the gateway's role in its JSON-RPC ``_meta``, as an MCP server's does."""
    endpoints = {}
    for server in servers:
        base = rest_proxy_urls.get(server.name, "")
        if server.name not in website_urls or not base:
            continue
        resolved = card_url(base, server.mcp_url)
        if resolved is not None and resolved.own_server and resolved.route_path is not None:
            endpoints[server.name] = resolved.route_path
    return endpoints


def mcp_endpoints(servers: list[InternalMCPServer], website_urls: dict[str, str],
                  rest_proxy_urls: dict[str, str]) -> dict[str, str]:
    """The MCP endpoint, as a path under its /svc/<key>/ route, of each backing route that is an MCP server's: a site
    that is an internal MCP server too (``site_mcp_endpoints``), and each ``mcp-`` route at the path its server's
    ``mcp_url`` gives, ``/mcp`` when none is under the route's address. Where the proxy stamps the role and applies the
    tool rules, and where the control token is taken."""
    endpoints = site_mcp_endpoints(servers, website_urls, rest_proxy_urls)
    for key, base in rest_proxy_urls.items():
        if key in endpoints or not key.startswith("mcp-"):
            continue
        name = route_environment_name(key, base, servers, website=False)
        found = [resolved.route_path for server in servers if server.name == name
                 if (resolved := card_url(base, server.mcp_url)) is not None and resolved.own_server
                 and resolved.route_path is not None]
        endpoints[key] = found[0] if found else "/mcp"
    return endpoints


def svc_route(path: str) -> tuple[str, str] | None:
    """The child a /svc/<child>/<rest> path is routed to and the rest of its path, None for a path outside /svc."""
    prefix, _, rest = path.lstrip("/").partition("/")
    if prefix != "svc":
        return None
    child, _, rest = rest.partition("/")
    return child, rest


def token_paths(endpoints: Mapping[str, str], rest_proxy_urls: dict[str, str],
                children: Collection[str]) -> dict[str, tuple[str, ...]]:
    """The paths under /svc/<key>/ that take the gateway's control token, by key: every backing server's data plane,
    extensions included, its LEGACY_STATE_ROUTES, and an MCP server's own endpoint as ``endpoints`` names it
    (``mcp_endpoints``), which skips the gateway's trajectory and triggers. Only the ``children`` the gateway was told
    take a token of their own, a multi env's computers, are left out; any other key is guarded whatever its name, a
    live site's that an MCP server shares included."""
    return {key: (RPC_PATH, *LEGACY_STATE_ROUTES, *((endpoints[key],) if key in endpoints else ()))
            for key in rest_proxy_urls if key not in children}


class CardURL(NamedTuple):
    """A URL a site's card names, as the site at an address serves it: its path and query; the path a request on the
    site's route reaches it at, its path under the address's (None when it isn't under it); and whether it is on the
    site's own server."""
    path: str
    query: str
    route_path: str | None
    own_server: bool


def card_url(base: str, url: str) -> CardURL | None:
    """``url``, which a site's card names, against the site's address ``base`` (a URL, or only its path): a path,
    absolute or relative, joined under the address's path, since a card's paths are relative to where it was read, and
    on the site's own server; a full URL as it is, on the site's own server when its scheme, host and port are the
    address's. The one reading of a card's URLs that discovery, /svc role stamping and a route's reserved paths share.
    None for one with no path, or that can't be read."""
    try:
        own, given = urlsplit(base.rstrip("/")), urlsplit(url)
        full = bool(given.scheme or given.netloc)
        same = not full or _address(given) == _address(own)
    except ValueError:
        return None
    under = own.path.rstrip("/")
    if full:
        path = given.path
    elif given.path.startswith("/"):
        path = under + given.path
    else:
        path = urljoin(under + "/", given.path) if given.path else ""
    if not path.startswith("/"):
        return None
    normalized = _normalized(path)
    route = (normalized[len(under):] or "/") if normalized == under or normalized.startswith(under + "/") else None
    return CardURL(path, given.query, route, same)


def _address(url) -> tuple:
    """A split URL's scheme, host and port, its scheme's default port when it names none."""
    return url.scheme, url.hostname, url.port or {"http": 80, "https": 443}.get(url.scheme)


def site_reserved_paths(card: dict, base: str = "") -> frozenset[str]:
    """The paths a site's card advertises for agentenv, which its route never reaches: its ``url``, every interface's,
    such as the MCP endpoint of a site that is an MCP server too, and every extension's endpoint and each of its
    methods'; each one a path of its own, not the site's root, read from a full URL or one with a query as well as from
    a bare path, as ``card_url`` reads them against the site's address ``base``. A full URL's path is reserved
    whatever its host, since a site is reached under names it never sees in advance: as its route reaches it, under the
    address's path, or as it is when it isn't under it."""
    urls = [card.get("url")]
    urls += [i.get("url") for i in card.get("additionalInterfaces") or [] if isinstance(i, dict)]
    for ext in (card.get("capabilities") or {}).get("extensions") or []:
        params = ext.get("params") if isinstance(ext, dict) else None
        if not isinstance(params, dict):
            continue
        urls += [endpoint for *_, endpoint in operations(params)]
        urls.append(params.get("endpoint"))
    resolved = (card_url(base, url) for url in urls if isinstance(url, str))
    paths = (_normalized(r.path if r.route_path is None else r.route_path) for r in resolved if r is not None)
    return frozenset(p for p in paths if p != "/")


def site_request_path(request: HTTPConnection, base_url: str = "http://site") -> str | None:
    """The path a site's server receives for a request on its route, relative to the path of its address
    ``base_url``: the raw path forwarded, decoded and its dot segments removed, with the address's path taken off. It differs from the path as routed here when an encoded slash sits beside a dot segment
    (``public%2Fx/../api`` reaches ``/api``), or when dot segments climb out of the address's path and back into it
    (``../base/api`` under ``/base`` reaches ``/api``). A path that climbs out and stays out is given whole. None for
    a request-target the proxy can't build a URL for: ``forward()`` refuses it."""
    try:
        sent = _normalized(httpx.URL(upstream_url(base_url.rstrip("/"), request)).path)
        under = _normalized(httpx.URL(base_url).path).rstrip("/")
    except (ValueError, httpx.InvalidURL):
        return None
    if under and (sent == under or sent.startswith(under + "/")):
        return sent[len(under):] or "/"
    return sent


def reserved_site_request(request: HTTPConnection, reserved: frozenset[str] = frozenset(),
                          base_url: str = "http://site") -> bool:
    """Whether a request or WebSocket on a site's route reaches its data plane or env card, or one of the paths
    ``reserved`` names (``site_reserved_paths``): by the path as routed here, or by the one its server at
    ``base_url`` receives (``site_request_path``). A request-target the proxy can't build a URL for isn't reserved
    here: ``forward()`` refuses it."""
    if reserved_site_path("/" + request.path_params.get("path", ""), reserved):
        return True
    sent = site_request_path(request, base_url)
    return sent is not None and reserved_site_path(sent, reserved)


_CONTROL_TOKEN_HEADER = CONTROL_TOKEN_HEADER.lower().encode()
_ROLE_TOKEN_HEADER = AGENT_ENV_ROLE_TOKEN_HEADER.lower().encode()
_COMPUTER_HEADER = AGENT_ENV_COMPUTER_HEADER.lower().encode()
_ROLE_TOKEN_REFUSAL = (f"this env serves a role other than the default one to a request that carries the role's token "
                       f"in {AGENT_ENV_ROLE_TOKEN_HEADER}, or the env's control token")


def control_header_as_bearer(scope: dict) -> dict:
    """``scope`` with the token a request carries in ``CONTROL_TOKEN_HEADER`` moved into its ``Authorization``, as its
    bearer, when it carries no ``Authorization`` of its own: a front door that takes ``Authorization`` off every request
    (ARP's sandbox tunnels do) passes that header on. The header itself never goes on to a route or a backing server,
    and a request that carries both keeps its own ``Authorization``."""
    if scope["type"] not in ("http", "websocket"):
        return scope
    headers = scope.get("headers", ())
    sent = next((value.strip() for name, value in headers if name == _CONTROL_TOKEN_HEADER), None)
    if sent is None:
        return scope
    kept = [(name, value) for name, value in headers if name != _CONTROL_TOKEN_HEADER]
    if sent and not any(name == b"authorization" for name, _ in kept):
        kept.append((b"authorization", b"Bearer " + sent))
    return {**scope, "headers": kept}
