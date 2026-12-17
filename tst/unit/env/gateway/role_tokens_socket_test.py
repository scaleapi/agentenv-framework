"""A gateway that requires role tokens serves a request as a role other than the default one when the request presents
that role's token or the env's control token, on /step, on an MCP session and behind its proxy alike, and gives a
request the role driving a computer when it presents that computer's own token; one that doesn't require them, the
default, serves the role a request names. Over real loopback sockets and the app `run()` serves."""
from __future__ import annotations

import logging
import socket
from contextlib import asynccontextmanager
from types import SimpleNamespace

import httpx
import pytest
import uvicorn
from mcp import ClientSession
from mcp.client.streamable_http import streamable_http_client
from mcp.types import CallToolResult, TextContent, Tool as MCPTool, ToolAnnotations
from pytest_socket import enable_socket
from starlette.applications import Starlette
from starlette.responses import JSONResponse
from starlette.routing import Route, WebSocketRoute
from websockets.asyncio.client import connect
from websockets.exceptions import InvalidStatus

from agent_env.env.gateway import (
    AGENT_ENV_ROLE_HEADER,
    AGENT_ENV_ROLE_META_KEY,
    AGENT_ENV_ROLE_TOKEN_HEADER,
    InternalMCPServer,
    role_token,
)
from agent_env.env.gateway.constants import AGENT_ENV_COMPUTER_HEADER, CONTROL_TOKEN_HEADER
from agent_env.env.gateway.gateway import Gateway

CONTROL = "control-token"
ROLE = "alice@example.com"
DESKTOP_TOKEN = "desktop-token"
STEP = {"action": "call_tool", "tool_name": "svc_thing", "arguments": {}}
CLICK = {"action": "call_tool", "tool_name": "desktop_computer_click", "arguments": {}}
INITIALIZE = {"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {
    "protocolVersion": "2025-03-26", "capabilities": {}, "clientInfo": {"name": "t", "version": "0"}}}
MCP_ACCEPT = {"accept": "application/json, text/event-stream"}


@pytest.fixture(autouse=True)
def _disable_network():
    """Override the suite-wide socket block (tst/unit/conftest.py) for this module: loopback is the point here."""
    enable_socket()
    yield


def _role(role: str, token_of: str | None = None, control: str = CONTROL) -> dict[str, str]:
    return {AGENT_ENV_ROLE_HEADER: role, **({AGENT_ENV_ROLE_TOKEN_HEADER: role_token(control, token_of)} if token_of else {})}


class _Child:
    def __init__(self, tool: str = "svc_thing"):
        self.tool, self.roles = tool, []

    async def list_tools(self):
        return SimpleNamespace(tools=[MCPTool(name=self.tool, description="", annotations=ToolAnnotations(
            readOnlyHint=False), inputSchema={"type": "object", "properties": {}})])

    async def call_tool(self, name, arguments, *args, meta=None, **kwargs):
        self.roles.append(meta[AGENT_ENV_ROLE_META_KEY])
        return CallToolResult(content=[TextContent(type="text", text="ok")], isError=False)


async def _serve(app) -> tuple[uvicorn.Server, str]:
    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    sock.bind(("127.0.0.1", 0))
    config = uvicorn.Config(app, log_level="critical", access_log=False, timeout_graceful_shutdown=3)
    config.load()
    server = uvicorn.Server(config)
    server.lifespan = config.lifespan_class(config)
    await server.startup(sockets=[sock])
    return server, f"http://127.0.0.1:{sock.getsockname()[1]}"


@asynccontextmanager
async def _stack(*, require_role_tokens: bool, backing_url: str | None = None):
    """The real gateway app on a loopback server, in front of the computer `desktop`, which has a control token of its
    own, and a backing MCP server, a fake session that records each call's role."""
    child, desktop = _Child(), _Child("desktop_computer_click")
    gw = Gateway(host="127.0.0.1", port=0, server_name="t", internal_mcp_servers=[
        InternalMCPServer("svc", "http://b/mcp"), InternalMCPServer("desktop", "http://desktop/mcp")],
                 rest_proxy_urls={"api": backing_url} if backing_url else None, control_token=CONTROL,
                 computers=["desktop"], child_control_tokens={"desktop": DESKTOP_TOKEN},
                 require_role_tokens=require_role_tokens)

    async def _open(server, stack, report):
        return desktop if server.name == "desktop" else child

    gw._sessions.open_session = _open  # type: ignore[method-assign]
    server, url = await _serve(gw._asgi_app())
    try:
        yield url, child
    finally:
        await server.shutdown()


async def _mcp_call(url: str, headers: dict[str, str]) -> None:
    async with (
        httpx.AsyncClient(headers=headers, timeout=httpx.Timeout(10, read=60)) as http,
        streamable_http_client(f"{url}/mcp", http_client=http) as (read, write, _),
        ClientSession(read, write) as session,
    ):
        await session.initialize()
        assert not (await session.call_tool("svc_thing", {})).isError


SERVED = [
    pytest.param({}, "default", id="no-role"),
    pytest.param(_role("default"), "default", id="default-role"),
    pytest.param(_role(ROLE, token_of=ROLE), ROLE, id="role-token"),
    pytest.param({**_role(ROLE), "Authorization": f"Bearer {CONTROL}"}, ROLE, id="control-token-bearer"),
    pytest.param({**_role(ROLE), CONTROL_TOKEN_HEADER: CONTROL}, ROLE, id="control-token-header"),
]
REFUSED = [
    pytest.param(_role(ROLE), id="no-token"),
    pytest.param(_role(ROLE, token_of="bob@example.com"), id="another-roles-token"),
    pytest.param(_role(ROLE, token_of=ROLE, control="another-env"), id="another-envs-token"),
    pytest.param({**_role(ROLE), AGENT_ENV_ROLE_TOKEN_HEADER: CONTROL}, id="control-token-as-role-token"),
]


@pytest.mark.asyncio
async def test_a_gateway_that_requires_no_role_tokens_serves_the_role_a_request_names():
    async with _stack(require_role_tokens=False) as (url, child):
        async with httpx.AsyncClient() as http:
            assert (await http.post(f"{url}/step", headers=_role(ROLE), json=STEP)).status_code == 200
        await _mcp_call(url, _role("bob@example.com"))
    assert child.roles == [ROLE, "bob@example.com"]


@pytest.mark.asyncio
@pytest.mark.parametrize("headers, role", SERVED)
async def test_step_is_served_as_the_role_whose_token_or_the_control_token_the_request_presents(headers, role):
    async with _stack(require_role_tokens=True) as (url, child):
        async with httpx.AsyncClient() as http:
            answer = await http.post(f"{url}/step", headers=headers, json=STEP)
    assert answer.status_code == 200, answer.text
    assert child.roles == [role]


@pytest.mark.asyncio
@pytest.mark.parametrize("headers, role", SERVED)
async def test_an_mcp_session_is_served_as_the_role_whose_token_or_the_control_token_it_presents(headers, role):
    async with _stack(require_role_tokens=True) as (url, child):
        await _mcp_call(url, headers)
    assert child.roles == [role]


@pytest.mark.asyncio
@pytest.mark.parametrize("headers", REFUSED)
async def test_a_named_role_without_its_token_is_answered_403_on_step_and_on_mcp(headers):
    async with _stack(require_role_tokens=True) as (url, child):
        async with httpx.AsyncClient() as http:
            step = await http.post(f"{url}/step", headers=headers, json=STEP)
            mcp = await http.post(f"{url}/mcp", headers={**headers, **MCP_ACCEPT}, json=INITIALIZE)
    assert (step.status_code, mcp.status_code) == (403, 403)
    assert AGENT_ENV_ROLE_TOKEN_HEADER in step.json()["error"] and step.json() == mcp.json()
    assert child.roles == []


@asynccontextmanager
async def _backing():
    """A backing server that records the headers each request and WebSocket reaches it with."""
    seen: list[dict[str, str]] = []

    async def page(request):
        seen.append(dict(request.headers))
        return JSONResponse({})

    async def feed(websocket):
        seen.append(dict(websocket.headers))
        await websocket.accept()
        await websocket.close()

    server, url = await _serve(Starlette(routes=[Route("/page", page), WebSocketRoute("/feed", feed)]))
    try:
        yield url, seen
    finally:
        await server.shutdown()


@pytest.mark.asyncio
async def test_a_proxied_request_goes_on_as_the_honored_role_and_without_its_role_token():
    async with _backing() as (backing_url, seen), _stack(require_role_tokens=True, backing_url=backing_url) as (url, _):
        async with httpx.AsyncClient() as http:
            served = await http.get(f"{url}/svc/api/page", headers=_role(ROLE, token_of=ROLE))
            refused = await http.get(f"{url}/svc/api/page", headers=_role(ROLE))
    assert (served.status_code, refused.status_code) == (200, 403)
    assert [(sent[AGENT_ENV_ROLE_HEADER.lower()], AGENT_ENV_ROLE_TOKEN_HEADER.lower() in sent) for sent in seen] == [(ROLE, False)]


FROM_DESKTOP = {AGENT_ENV_COMPUTER_HEADER: "desktop"}
PRESENTING = {
    "nothing": {},
    "its-token": {AGENT_ENV_ROLE_TOKEN_HEADER: DESKTOP_TOKEN},
    "control-token": {"Authorization": f"Bearer {CONTROL}"},
    "another-token": {AGENT_ENV_ROLE_TOKEN_HEADER: "laptop-token"},
    "its-drivers-role-token": {AGENT_ENV_ROLE_TOKEN_HEADER: role_token(CONTROL, ROLE)},
}


async def _roles_of_a_driven_computers_requests(*, require_role_tokens: bool) -> dict[str, str]:
    """The role each request naming `desktop` reaches the backing server as, by what it presents, once ROLE drives
    `desktop`; none reaches it with the token it presented."""
    async with _backing() as (backing_url, seen), _stack(require_role_tokens=require_role_tokens,
                                                         backing_url=backing_url) as (url, _):
        async with httpx.AsyncClient() as http:
            drove = await http.post(f"{url}/step", headers=_role(ROLE, token_of=ROLE), json=CLICK)
            assert drove.status_code == 200, drove.text
            for presented in PRESENTING.values():
                assert (await http.get(f"{url}/svc/api/page", headers={**FROM_DESKTOP, **presented})).status_code == 200
    if require_role_tokens:
        assert not any(AGENT_ENV_ROLE_TOKEN_HEADER.lower() in sent for sent in seen)
    return {case: sent[AGENT_ENV_ROLE_HEADER.lower()] for case, sent in zip(PRESENTING, seen, strict=True)}


@pytest.mark.asyncio
async def test_a_request_takes_the_role_driving_a_computer_when_it_presents_that_computers_token_or_the_control_token():
    assert await _roles_of_a_driven_computers_requests(require_role_tokens=True) == {
        "nothing": "default", "its-token": ROLE, "control-token": ROLE, "another-token": "default",
        "its-drivers-role-token": "default"}


@pytest.mark.asyncio
async def test_a_gateway_that_requires_no_role_tokens_gives_a_computers_request_the_role_driving_it():
    assert set((await _roles_of_a_driven_computers_requests(require_role_tokens=False)).values()) == {ROLE}


@pytest.mark.asyncio
async def test_a_websocket_is_refused_at_its_handshake_without_the_named_roles_token(caplog):
    caplog.set_level(logging.WARNING, logger="agent_env.env.gateway.gateway")
    async with _stack(require_role_tokens=True) as (url, _):
        with pytest.raises(InvalidStatus) as refused:
            async with connect(f"{url.replace('http', 'ws')}/browser/api/cdp/t0ken/devtools",
                               additional_headers=_role(ROLE)):
                pass
    assert refused.value.response.status_code == 403
    assert AGENT_ENV_ROLE_TOKEN_HEADER.encode() in refused.value.response.body
    assert [record.getMessage() for record in caplog.records if "refused" in record.getMessage()] == [
        "refused a request to /browser: it names a role without the role's token"]
    assert "t0ken" not in caplog.text


def test_a_role_token_is_stable_and_differs_by_role_and_by_env():
    token = role_token(CONTROL, ROLE)
    assert token == role_token(CONTROL, ROLE) and len(token) == 64 and CONTROL not in token
    assert len({token, role_token(CONTROL, "bob@example.com"), role_token("another-env", ROLE)}) == 3


def test_requiring_role_tokens_needs_a_control_token():
    with pytest.raises(ValueError, match="control token"):
        Gateway(host="127.0.0.1", port=0, server_name="t", internal_mcp_servers=[], require_role_tokens=True)
