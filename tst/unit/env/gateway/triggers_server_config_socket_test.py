"""A server_config trigger action over real loopback sockets: a call to one server's tool arms another server's forced
errors through its set-errors extension and a time trigger clears them, so that server fails only inside the window,
also when every gateway route but /mcp is closed, as a bundle's lock closes them."""
from __future__ import annotations

import asyncio
import json
import socket
import time
from contextlib import asynccontextmanager

import httpx
import pytest
import uvicorn
from mcp import ClientSession
from mcp.client.streamable_http import streamable_http_client
from pytest_socket import enable_socket
from starlette.responses import JSONResponse

from agent_env.env.gateway import AGENT_ENV_ROLE_HEADER, InternalMCPServer
from agent_env.env.gateway import gateway as gw_mod
from agent_env.env.gateway.gateway import Gateway
from agentenv_protocol import AgentEnvEnvironment, environment_card, extension, tool

SET_ERRORS = "urn:agentenv:set-errors/v1"
T0 = "2026-07-06T09:00:00Z"
OUTAGE = [
    {"id": "mail_down", "when": {"type": "action", "tool": "notes_save"}, "barrier": {"at": "provoking_call"},
     "actions": [{"type": "server_config", "service": "mail", "uri": SET_ERRORS,
                  "args": {"tool_name": "*", "error_rate": 1.0, "error_type": "unavailable"}}]},
    {"id": "mail_up", "when": {"type": "time", "after": "mail_down", "offset": "PT2H"},
     "actions": [{"type": "server_config", "service": "mail", "uri": SET_ERRORS,
                  "args": {"tool_name": "*", "error_rate": 0.0}}]},
]


@pytest.fixture(autouse=True)
def _disable_network():
    """Override the suite-wide socket block (tst/unit/conftest.py) for this module: loopback is the point here."""
    enable_socket()
    yield


@environment_card(name="mail")
class _Mail(AgentEnvEnvironment):
    def __init__(self) -> None:
        self.error_rate = 0.0
        self.sent: list[str] = []

    @tool()
    def mail_send(self, to: str) -> str:
        if self.error_rate >= 1.0:
            raise RuntimeError("mail is unavailable")
        self.sent.append(to)
        return json.dumps({"ok": True})

    @extension(SET_ERRORS)
    def set_errors(self, tool_name: str, error_rate: float, error_type: str = "server_error") -> dict:
        self.error_rate = error_rate
        return {"ok": True, "tool_name": tool_name, "error_rate": error_rate}


@environment_card(name="notes")
class _Notes(AgentEnvEnvironment):
    @tool()
    def notes_save(self, text: str) -> str:
        return json.dumps({"ok": True})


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


def _lock(app, locked: list[bool]):
    """``app`` behind a guard that, once ``locked`` holds True, answers 404 to every route but /mcp."""
    async def guarded(scope, receive, send):
        if scope["type"] == "http" and locked and scope["path"].rstrip("/") != "/mcp":
            await JSONResponse({"error": "locked"}, 404)(scope, receive, send)
            return
        await app(scope, receive, send)
    return guarded


@asynccontextmanager
async def _env(tmp_path, monkeypatch, locked: list[bool]):
    monkeypatch.setattr(gw_mod, "GATEWAY_TRAJECTORY_FILE", str(tmp_path / "trajectory.jsonl"))
    mail = _Mail()
    mail_server, mail_url = await _serve(mail.create_app().streamable_http_app())
    notes_server, notes_url = await _serve(_Notes().create_app().streamable_http_app())
    gw = Gateway(host="127.0.0.1", port=0, server_name="t",
                 internal_mcp_servers=[InternalMCPServer("mail", f"{mail_url}/mcp"),
                                      InternalMCPServer("notes", f"{notes_url}/mcp")],
                 rest_proxy_urls={"mcp-mail": mail_url, "mcp-notes": notes_url})
    gateway, url = await _serve(_lock(gw._asgi_app(), locked))
    try:
        yield gw, url, mail
    finally:
        await gateway.shutdown()
        await notes_server.shutdown()
        await mail_server.shutdown()


@asynccontextmanager
async def _agent(url: str):
    async with (
        httpx.AsyncClient(headers={AGENT_ENV_ROLE_HEADER: "default"}, timeout=httpx.Timeout(10, read=60)) as http,
        streamable_http_client(f"{url}/mcp", http_client=http) as (read, write, _),
        ClientSession(read, write) as session,
    ):
        await session.initialize()
        yield session


async def _sends(agent: ClientSession) -> bool:
    """Whether a mail_send call goes through."""
    return not (await agent.call_tool("mail_send", {"to": "lin@example.com"})).isError


async def _until(predicate, seconds: float = 10.0) -> None:
    deadline = time.monotonic() + seconds
    while not predicate():
        assert time.monotonic() < deadline, "condition not reached"
        await asyncio.sleep(0.02)


def _config_events(tmp_path) -> list[dict]:
    lines = (tmp_path / "trajectory.jsonl").read_text().splitlines()
    return [event for event in map(json.loads, lines) if event["event_type"] == "server_config"]


@pytest.mark.asyncio
@pytest.mark.timeout(60)
async def test_a_call_on_one_server_takes_another_down_until_a_time_trigger_clears_it(tmp_path, monkeypatch):
    async with _env(tmp_path, monkeypatch, locked=[]) as (gw, url, mail), httpx.AsyncClient(base_url=url) as http:
        r = await http.put("/clock/set-time", json={"virtual_time": T0, "virtual_seconds_per_real_second": 0})
        assert r.status_code == 200, r.text
        r = await http.post("/triggers/register", json={"triggers": OUTAGE})
        assert r.status_code == 200, r.text

        async with _agent(url) as agent:
            sent = [await _sends(agent)]
            assert not (await agent.call_tool("notes_save", {"text": "draft"})).isError
            sent.append(await _sends(agent))
            r = await http.put("/clock/advance", json={"virtual_time": "2026-07-06T10:59:59Z"})
            assert r.status_code == 200 and r.json()["due"] == [], r.text
            sent.append(await _sends(agent))
            r = await http.put("/clock/advance", json={"virtual_time": "2026-07-06T11:00:00Z"})
            assert r.status_code == 200 and r.json()["due"] == ["mail_up"], r.text
            await _until(lambda: gw._trigger_engine._triggers["mail_up"]["status"] == "fired")
            sent.append(await _sends(agent))

    assert sent == [True, False, False, True]
    assert mail.sent == ["lin@example.com", "lin@example.com"]
    assert [(e["trigger_id"], e["virtual_time"], e["servers"], e["ok"]) for e in _config_events(tmp_path)] == [
        ("mail_down", "2026-07-06T09:00:00Z", [{"service": "mail", "outcome": "applied"}], True),
        ("mail_up", "2026-07-06T11:00:00Z", [{"service": "mail", "outcome": "applied"}], True)]


@pytest.mark.asyncio
@pytest.mark.timeout(60)
async def test_the_fault_is_armed_and_cleared_with_every_route_but_mcp_closed(tmp_path, monkeypatch):
    locked: list[bool] = []
    async with _env(tmp_path, monkeypatch, locked) as (gw, url, mail), httpx.AsyncClient(base_url=url) as http:
        await http.put("/clock/set-time", json={"virtual_time": T0, "virtual_seconds_per_real_second": 0})
        r = await http.post("/triggers/register", json={"triggers": OUTAGE})
        assert r.status_code == 200, r.text
        locked.append(True)
        r = await http.post("/svc/mcp-mail/agentenv/ext/set_errors", json={"tool_name": "*", "error_rate": 1.0})
        assert r.status_code == 404

        async with _agent(url) as agent:
            await agent.call_tool("notes_save", {"text": "draft"})
            down = await _sends(agent)
            await gw._change_clock(lambda: gw._clock.advance("2026-07-06T11:00:00Z"))
            await _until(lambda: gw._trigger_engine._triggers["mail_up"]["status"] == "fired")
            up = await _sends(agent)

    assert (down, up, mail.sent) == (False, True, ["lin@example.com"])
