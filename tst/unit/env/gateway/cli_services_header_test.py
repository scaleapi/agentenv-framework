"""CLI service selection belongs to an MCP session; CLI calls retain their real role."""
from __future__ import annotations

import asyncio
import json
import socket
from contextlib import asynccontextmanager
from types import SimpleNamespace

import httpx
import pytest
import pytest_asyncio
import uvicorn
from mcp import ClientSession
from mcp.client.streamable_http import streamable_http_client
from mcp.server.fastmcp.exceptions import ToolError
from mcp.types import CallToolResult, TextContent, Tool as MCPTool, ToolAnnotations
from pytest_socket import enable_socket

from agent_env.env.gateway import InternalMCPServer
from agent_env.env.gateway import gateway as gateway_module
from agent_env.env.gateway.caller import Caller
from agent_env.env.gateway.constants import (
    AGENT_ENV_CLI_SERVICES_HEADER,
    AGENT_ENV_COMPUTER_HEADER,
    AGENT_ENV_ROLE_HEADER,
    AGENT_ENV_ROLE_META_KEY,
    AGENT_ENV_SESSION_META_KEY,
    AGENT_ENV_VIA_HEADER,
    EXT_CLI_INTERFACE_URI,
)
from agent_env.env.gateway.gateway import Gateway
from agent_env.env.gateway.notifications import CHECK_TOOL_NAMES

ROLE = "solver"
MAIL = "http://mail/mcp"
CALENDAR = "http://calendar/mcp"
DESKTOP = "http://desktop/mcp"
MAIL_TOOLS = {"mail_read", "send"}
CALENDAR_TOOLS = {"calendar_list"}
DESKTOP_TOOL = "desktop_click"
ALL_TOOLS = {*MAIL_TOOLS, *CALENDAR_TOOLS, DESKTOP_TOOL, "get_time"}
HEADERS = {AGENT_ENV_ROLE_HEADER: ROLE, AGENT_ENV_CLI_SERVICES_HEADER: "mail"}
CLI_HEADERS = {AGENT_ENV_ROLE_HEADER: ROLE, AGENT_ENV_VIA_HEADER: "cli"}
T0 = "2027-02-01T15:00:00Z"


class _Child:
    def __init__(self, names):
        self.tools = [MCPTool(name=name, inputSchema={"type": "object"},
                              annotations=ToolAnnotations(readOnlyHint=False)) for name in names]
        self.calls = []

    async def list_tools(self):
        return SimpleNamespace(tools=self.tools)

    async def call_tool(self, name, arguments, *args, meta=None, **kwargs):
        self.calls.append((name, arguments, meta))
        return CallToolResult(content=[TextContent(type="text", text="ok")], isError=False)


@pytest_asyncio.fixture
async def office(tmp_path, monkeypatch):
    monkeypatch.setattr(gateway_module, "GATEWAY_TRAJECTORY_FILE", str(tmp_path / "trajectory.jsonl"))
    gw = Gateway(host="127.0.0.1", port=0, server_name="unit",
                 internal_mcp_servers=[InternalMCPServer("mail", MAIL), InternalMCPServer("calendar", CALENDAR),
                                       InternalMCPServer("desktop", DESKTOP)],
                 rest_proxy_urls={"mcp-mail": "http://mail", "mcp-calendar": "http://calendar", "desktop": "http://desktop"},
                 computers=["desktop"])
    children = {MAIL: _Child(sorted(MAIL_TOOLS)), CALENDAR: _Child(sorted(CALENDAR_TOOLS)),
                DESKTOP: _Child([DESKTOP_TOOL])}

    async def open_session(server, stack, report):
        return children[server.mcp_url]

    monkeypatch.setattr(gw._sessions, "open_session", open_session)
    gw._clock.set_time(T0, 0)
    gw._register_get_time_tool()
    await gw._ensure_tools_discovered()
    try:
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=gw._asgi_app()),
                                     base_url="http://gateway") as client:
            yield gw, client, children
    finally:
        await gw._close_child_sessions()
        gw._close_trajectory_file()


@asynccontextmanager
async def _serve(gw):
    enable_socket()
    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    config = uvicorn.Config(gw._asgi_app(), log_level="critical", access_log=False,
                            timeout_graceful_shutdown=3)
    config.load()
    server = uvicorn.Server(config)
    server.lifespan = config.lifespan_class(config)
    try:
        sock.bind(("127.0.0.1", 0))
        await server.startup(sockets=[sock])
        try:
            yield f"http://127.0.0.1:{sock.getsockname()[1]}"
        finally:
            await server.shutdown()
    finally:
        sock.close()


@asynccontextmanager
async def _connect(url, headers):
    async with (
        httpx.AsyncClient(headers=headers, timeout=httpx.Timeout(10, read=60)) as http,
        streamable_http_client(f"{url}/mcp", http_client=http) as (read, write, _),
        ClientSession(read, write) as session,
    ):
        await session.initialize()
        yield session, http


def _mcp_names(gw, caller):
    token = caller.bind()
    try:
        return {tool.name for tool in gw._mcp._tool_manager.list_tools()}
    finally:
        Caller.reset(token)


async def _mcp_call(gw, caller, name, arguments=None):
    token = caller.bind()
    try:
        return await gw._mcp._tool_manager.call_tool(name, arguments or {})
    finally:
        Caller.reset(token)


async def _step_names(client, headers):
    response = await client.post("/step", headers=headers, json={"action": "list_tools"})
    assert response.status_code == 200, response.text
    return {tool["name"] for tool in response.json()["tools"]}


async def _step_call(client, headers, name, arguments=None):
    return await client.post("/step", headers=headers, json={
        "action": "call_tool", "tool_name": name, "arguments": arguments or {}})


def _events(gw):
    gw._trajectory_file.flush()
    with open(gw._trajectory_file.name) as trajectory:
        return [json.loads(line) for line in trajectory]


@pytest.mark.asyncio
@pytest.mark.enable_socket
@pytest.mark.parametrize("value,hidden", [
    ("mail", MAIL_TOOLS),
    (", mail, , calendar, unknown, mail,", MAIL_TOOLS | CALENDAR_TOOLS),
    ("unknown,gateway", set()),
    (", ,", set()),
])
async def test_streamable_http_filters_services_for_every_call_of_only_that_session(office, value, hidden):
    gw, _, children = office
    async with _serve(gw) as url, _connect(url, {**HEADERS, AGENT_ENV_CLI_SERVICES_HEADER: value}) as (session, http):
        assert {tool.name for tool in (await session.list_tools()).tools} == ALL_TOOLS - hidden
        del http.headers[AGENT_ENV_CLI_SERVICES_HEADER]
        for _ in range(2):
            for name in sorted(MAIL_TOOLS | CALENDAR_TOOLS):
                result = await session.call_tool(name, {})
                assert bool(result.isError) is (name in hidden)
                if name in hidden:
                    assert "disabled" in result.content[0].text
            assert not (await session.call_tool(DESKTOP_TOOL, {})).isError
            clock = await session.call_tool("get_time", {})
            assert not clock.isError and "2027-02-01" in clock.content[0].text
            assert {tool.name for tool in (await session.list_tools()).tools} == ALL_TOOLS - hidden
        for name in hidden:
            child = children[MAIL if name in MAIL_TOOLS else CALENDAR]
            assert all(called != name for called, _, _ in child.calls)
        metas = [meta for child in children.values() for _, _, meta in child.calls]
        assert metas and {meta[AGENT_ENV_ROLE_META_KEY] for meta in metas} == {ROLE}
        assert len({meta[AGENT_ENV_SESSION_META_KEY] for meta in metas}) == 1
        assert all(meta[AGENT_ENV_SESSION_META_KEY] for meta in metas)
        assert all(set(meta) == {AGENT_ENV_ROLE_META_KEY, AGENT_ENV_SESSION_META_KEY} for meta in metas)
        async with _connect(url, {AGENT_ENV_ROLE_HEADER: ROLE}) as (plain, _):
            assert {tool.name for tool in (await plain.list_tools()).tools} == ALL_TOOLS
            for name in sorted(ALL_TOOLS):
                assert not (await plain.call_tool(name, {})).isError
            assert {tool.name for tool in (await session.list_tools()).tools} == ALL_TOOLS - hidden
        assert gw._role_rules == {}


@pytest.mark.asyncio
@pytest.mark.parametrize("value,hidden", [
    ("  , mail , , calendar , unknown ,  ", MAIL_TOOLS | CALENDAR_TOOLS),
    ("", set()),
])
async def test_cli_service_header_tolerates_outer_whitespace_and_empty_values(office, value, hidden):
    _, client, _ = office
    assert await _step_names(client, {**HEADERS, AGENT_ENV_CLI_SERVICES_HEADER: value}) == ALL_TOOLS - hidden


@pytest.mark.asyncio
@pytest.mark.enable_socket
async def test_cli_service_header_never_overrides_ordinary_role_rules(office):
    gw, client, children = office
    for action, role, tools in (("disable", ROLE, [DESKTOP_TOOL]), ("disable", "*", ["calendar_list"]),
                                ("enable", ROLE, sorted(MAIL_TOOLS))):
        response = await client.post(f"/tools/{action}", json={"role": role, "tools": tools})
        assert response.status_code == 200
    async with _serve(gw) as url, _connect(url, HEADERS) as (session, _):
        assert {tool.name for tool in (await session.list_tools()).tools} == {"get_time"}
        for name in ALL_TOOLS - {"get_time"}:
            assert (await session.call_tool(name, {})).isError
        assert not (await session.call_tool("get_time", {})).isError
    assert all(child.calls == [] for child in children.values())
    assert await _step_names(client, CLI_HEADERS) == MAIL_TOOLS | {"get_time"}
    assert (await _step_call(client, CLI_HEADERS, DESKTOP_TOOL)).status_code == 403


@pytest.mark.asyncio
async def test_cli_step_and_state_reach_selected_services_with_the_real_role_and_via(office):
    gw, client, children = office
    assert await _step_names(client, HEADERS) == ALL_TOOLS - MAIL_TOOLS
    assert await _step_names(client, CLI_HEADERS) == ALL_TOOLS
    state = await client.get("/state", headers=CLI_HEADERS)
    assert state.status_code == 200
    assert {server["name"]: {tool["name"] for tool in server["tools"]}
            for server in state.json()["mcp_servers"]} == {
        "mail": MAIL_TOOLS, "calendar": CALENDAR_TOOLS, "desktop": {DESKTOP_TOOL}, "gateway": {"get_time"}}
    for name in sorted(ALL_TOOLS):
        response = await _step_call(client, CLI_HEADERS, name)
        assert response.status_code == 200 and not response.json().get("isError"), response.text
    rows = [event for event in _events(gw) if event["event_type"] in {"tool_call", "tool_call_result"}]
    assert len(rows) == 2 * len(ALL_TOOLS)
    assert all(row["source"] == "step_api" and row["via"] == "cli" for row in rows)
    calls = {row["event_id"]: row for row in rows if row["event_type"] == "tool_call"}
    assert {row["role"] for row in calls.values()} == {ROLE}
    assert {row["tool_call"]["function_name"] for row in calls.values()} == ALL_TOOLS
    assert {row["tool_call_event_id"] for row in rows if row["event_type"] == "tool_call_result"} == set(calls)
    assert all(meta == {AGENT_ENV_ROLE_META_KEY: ROLE}
               for child in children.values() for _, _, meta in child.calls)


@pytest.mark.asyncio
@pytest.mark.parametrize("via", ["CLI", "c" * 33, "cli runner", " cli", "cli ", " ", ""])
async def test_junk_via_is_not_recorded_and_does_not_change_access_or_role(office, via):
    gw, client, children = office
    response = await _step_call(client, {AGENT_ENV_ROLE_HEADER: ROLE, AGENT_ENV_VIA_HEADER: via}, "mail_read")
    assert response.status_code == 200, response.text
    rows = [event for event in _events(gw) if event["event_type"] in {"tool_call", "tool_call_result"}]
    assert len(rows) == 2 and all("via" not in row for row in rows)
    assert rows[0]["role"] == ROLE
    assert children[MAIL].calls[0][2] == {AGENT_ENV_ROLE_META_KEY: ROLE}


@pytest.mark.asyncio
async def test_via_is_kept_on_failed_step_calls(office, monkeypatch):
    gw, client, children = office

    async def fails(*args, **kwargs):
        raise ValueError("child failed")

    monkeypatch.setattr(children[MAIL], "call_tool", fails)
    response = await _step_call(client, CLI_HEADERS, "mail_read")
    assert response.status_code == 500
    rows = [event for event in _events(gw) if event["event_type"] in {"tool_call", "tool_call_failed"}]
    assert len(rows) == 2 and all(row["via"] == "cli" and row["source"] == "step_api" for row in rows)
    assert rows[0]["role"] == ROLE


@pytest.mark.asyncio
async def test_session_lifespan_keeps_cli_services_without_forwarding_them_to_children(office):
    gw, _, children = office

    async def session():
        token = Caller(role=ROLE, cli_services=frozenset({"mail"})).bind()
        try:
            async with gw._session_lifespan(gw._mcp):
                caller = Caller.current()
                assert caller.role == ROLE and caller.cli_services == frozenset({"mail"}) and caller.session
                for _ in range(2):
                    assert _mcp_names(gw, caller) == ALL_TOOLS - MAIL_TOOLS
                    for name in MAIL_TOOLS:
                        with pytest.raises(ToolError, match="disabled"):
                            await gw._mcp._tool_manager.call_tool(name, {})
                    await gw._mcp._tool_manager.call_tool(DESKTOP_TOOL, {})
                return caller.meta()
        finally:
            Caller.reset(token)

    meta = await asyncio.create_task(session())
    assert children[MAIL].calls == []
    assert [stamp for _, _, stamp in children[DESKTOP].calls] == [meta, meta]
    assert set(meta) == {AGENT_ENV_ROLE_META_KEY, AGENT_ENV_SESSION_META_KEY}


@pytest.mark.asyncio
async def test_native_chat_notifications_and_get_time_remain_available_when_all_services_use_clis(office):
    gw, client, children = office
    for path, body in (("/notifications/config", {"roles": [ROLE]}),
                       ("/user_chat/config", {"roles": [ROLE], "stay_quiet": True})):
        response = await client.post(path, json=body)
        assert response.status_code == 200, response.text
    services = frozenset({"mail", "calendar", "desktop", "gateway"})
    caller = Caller(role=ROLE, cli_services=services)
    expected = {"get_time", "message_user", "stay_quiet", *CHECK_TOOL_NAMES}
    assert _mcp_names(gw, caller) == expected
    headers = {**HEADERS, AGENT_ENV_CLI_SERVICES_HEADER: ",".join(sorted(services))}
    assert await _step_names(client, headers) == expected
    await _mcp_call(gw, caller, "message_user", {"text": "hello"})
    response = await _step_call(client, headers, "schedule_check", {"note": "later", "at": "PT1H"})
    assert response.status_code == 200, response.text
    messages = (await client.get("/user_chat/state")).json()["pending"]
    assert [(item["from"], item["text"]) for item in messages] == [(ROLE, "hello")]
    assert gw._notifications.state()["checks"][0]["to"] == ROLE
    assert all(child.calls == [] for child in children.values())


@pytest.mark.asyncio
@pytest.mark.parametrize("first,role", [(ROLE, ROLE), ("  ", "default")])
async def test_first_role_header_wins_alongside_cli_services(office, monkeypatch, first, role):
    gw, client, children = office
    seen = []
    original = gw._step_list_tools

    def list_tools(request_role):
        seen.append(Caller.current())
        return original(request_role)

    monkeypatch.setattr(gw, "_step_list_tools", list_tools)
    headers = [(AGENT_ENV_ROLE_HEADER, first), (AGENT_ENV_CLI_SERVICES_HEADER, "mail"),
               (AGENT_ENV_ROLE_HEADER, "judge")]
    assert await _step_names(client, headers) == ALL_TOOLS - MAIL_TOOLS
    assert seen[0].role == role and seen[0].cli_services == frozenset({"mail"})
    assert (await _step_call(client, headers, DESKTOP_TOOL)).status_code == 200
    assert children[DESKTOP].calls[0][2] == {AGENT_ENV_ROLE_META_KEY: role}


@pytest.mark.asyncio
@pytest.mark.parametrize("path", ["/svc/mcp-mail/mcp", "/svc/mcp-mail/MCP/", "/svc/mcp-mail/public%2Fx/../mcp"])
async def test_svc_mcp_calls_cannot_bypass_the_cli_service_filter(office, monkeypatch, path):
    gw, client, children = office
    forwarded = []

    async def forward(request, base_url, **kwargs):
        forwarded.append((base_url, kwargs["role"]))
        return gw._json_response({"ok": True}, 200)

    monkeypatch.setattr(gateway_module, "forward", forward)
    body = {"jsonrpc": "2.0", "id": 1, "method": "tools/call", "params": {"name": "send", "arguments": {}}}
    response = await client.post(path, headers=HEADERS, json=body)
    assert response.status_code == 200 and response.json()["result"]["isError"]
    assert "disabled" in response.json()["result"]["content"][0]["text"]
    assert forwarded == [] and children[MAIL].calls == []
    response = await client.post(path, headers=CLI_HEADERS, json=body)
    assert response.status_code == 200 and response.json() == {"ok": True}
    assert forwarded == [("http://mail", ROLE)]


@pytest.mark.asyncio
async def test_cli_labels_keep_computer_driving_and_site_proxy_attribution(office, monkeypatch):
    gw, client, children = office
    response = await _step_call(client, CLI_HEADERS, DESKTOP_TOOL)
    assert response.status_code == 200 and gw._drivers == {"desktop": ROLE}
    assert children[DESKTOP].calls[0][2] == {AGENT_ENV_ROLE_META_KEY: ROLE}
    forwarded = []

    async def forward(request, base_url, **kwargs):
        forwarded.append(kwargs["role"])
        return gw._json_response({"ok": True}, 200)

    monkeypatch.setattr(gateway_module, "forward", forward)
    for headers in ({AGENT_ENV_COMPUTER_HEADER: "desktop", AGENT_ENV_VIA_HEADER: "cli"},
                    {AGENT_ENV_COMPUTER_HEADER: "desktop", **CLI_HEADERS, AGENT_ENV_ROLE_HEADER: "judge"}):
        response = await client.get("/svc/mcp-mail/api/drafts", headers=headers)
        assert response.status_code == 200
    assert forwarded == [ROLE, "judge"]


@pytest.mark.asyncio
async def test_card_advertises_cli_headers_without_an_endpoint(office, monkeypatch):
    gw, _, _ = office

    async def no_card(*args):
        return None

    monkeypatch.setattr(gw, "_fetch_child_card", no_card)
    card = json.loads((await gw._serve_env_card()).body)
    [extension] = [ext for ext in card["capabilities"]["extensions"] if ext["uri"] == EXT_CLI_INTERFACE_URI]
    assert extension["params"] == {"headers": {
        "cli_services": AGENT_ENV_CLI_SERVICES_HEADER, "via": AGENT_ENV_VIA_HEADER}}
    assert extension["required"] is False
