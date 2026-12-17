"""The control token: with CONTROL_TOKEN_ENV set when an env mounts, everything it serves but its MCP endpoint and its
card refuses a call without that token, or with another, before the route runs, and answers one with it; the MCP
endpoint and the card stay open, and without the variable every route is open. The client sends a call's own headers,
or else the headers a grant gives the address it calls."""
from __future__ import annotations

import contextlib
import hashlib

import anyio
import httpx
import pytest

pytest.importorskip("mcp.server.fastmcp")

from mcp import ClientSession  # noqa: E402
from mcp.client import streamable_http as _streamable_http  # noqa: E402
from mcp.server.fastmcp import FastMCP  # noqa: E402

from agentenv_protocol import (  # noqa: E402
    CONTROL_TOKEN_ENV,
    CONTROL_TOKEN_HEADER,
    CONTROL_TOKEN_SHA256_ENV,
    RPC_PATH,
    WELL_KNOWN_PATH,
    AgentEnvEnvironment,
    add_data,
    client,
    environment_card,
    extension,
    tool,
)

pytestmark = pytest.mark.skipif(not hasattr(_streamable_http, "streamable_http_client"),
                                reason="mcp without streamable_http_client")

_BASE = "http://127.0.0.1:8000"
RAN: list[str] = []


@environment_card(name="desk")
class _Desk(AgentEnvEnvironment):
    tool_access = True

    @tool()
    def read(self) -> str:
        return "read"

    @add_data
    async def load(self, parts: list) -> None:
        RAN.append("data/add")

    @extension("urn:agentenv:test-exec/v1", op="run")
    async def run(self, argv: list) -> dict:
        RAN.append("run")
        return {"ran": argv}


@contextlib.asynccontextmanager
async def _served():
    """An ``_Desk`` mounted on mcp's FastMCP as the environment's variables stand, and its REST and MCP clients."""
    app = FastMCP("desk", json_response=True)
    _Desk().mount(app)
    asgi = app.streamable_http_app()
    async with app.session_manager.run():
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=asgi), base_url=_BASE) as rest:
            async with _streamable_http.streamable_http_client(f"{_BASE}/mcp", http_client=rest) as (read, write, _):
                async with ClientSession(read, write) as mcp:
                    await mcp.initialize()
                    yield rest, mcp


async def _calls(rest: httpx.AsyncClient, headers: dict) -> list[int]:
    """The status of a call to each framework-only route with ``headers``: the data plane, an extension, tool access."""
    load = {"jsonrpc": "2.0", "id": 1, "method": "data/add", "params": {"parts": [{"kind": "data", "data": {}}]}}
    return [(await rest.post(RPC_PATH, json=load, headers=headers)).status_code,
            (await rest.post("/agentenv/ext/test-exec/run", json={"argv": ["ls"]}, headers=headers)).status_code,
            (await rest.post("/tools/disable", json={"role": "agent", "tools": ["read"]}, headers=headers)).status_code]


@pytest.mark.asyncio
async def test_with_a_token_every_framework_only_route_refuses_a_call_without_it_before_it_runs(monkeypatch):
    monkeypatch.setenv(CONTROL_TOKEN_ENV, "s3cret")
    RAN.clear()

    with anyio.fail_after(30):
        async with _served() as (rest, mcp):
            without = await _calls(rest, {})
            wrong = await _calls(rest, client.control_headers("guess"))
            refusal = (await rest.post("/agentenv/ext/test-exec/run", json={"argv": ["ls"]})).json()
            ran_before = list(RAN)
            right = await _calls(rest, client.control_headers("s3cret"))
            card = await rest.get(WELL_KNOWN_PATH)
            tools = [t.name for t in (await mcp.list_tools()).tools]

    assert without == wrong == [401, 401, 401] and ran_before == []
    assert refusal["error"]["code"] == "unauthorized" and refusal["error"]["applied"] == "no"
    assert right == [200, 200, 200] and RAN == ["data/add", "run"]
    assert card.status_code == 200 and tools == ["read"]


@pytest.mark.asyncio
@pytest.mark.parametrize("plain", [None, "a-different-token"], ids=["alone", "beside-a-token"])
async def test_given_only_the_tokens_sha256_every_framework_only_route_takes_the_token_itself(monkeypatch, plain):
    """An env handed the token's sha256 holds nothing a caller could send: the digest itself is refused, the token
    answers, and a plain token beside the digest is ignored."""
    digest = hashlib.sha256(b"s3cret").hexdigest()
    monkeypatch.setenv(CONTROL_TOKEN_SHA256_ENV, digest)
    if plain is None:
        monkeypatch.delenv(CONTROL_TOKEN_ENV, raising=False)
    else:
        monkeypatch.setenv(CONTROL_TOKEN_ENV, plain)

    with anyio.fail_after(30):
        async with _served() as (rest, _):
            without = await _calls(rest, {})
            the_digest = await _calls(rest, client.control_headers(digest))
            not_bearer = await _calls(rest, {"Authorization": "s3cret"})
            beside = await _calls(rest, client.control_headers(plain)) if plain else [401, 401, 401]
            right = await _calls(rest, client.control_headers("s3cret"))

    assert without == the_digest == not_bearer == beside == [401, 401, 401]
    assert right == [200, 200, 200]


def test_a_grant_for_a_route_under_an_address_wins_over_the_address():
    gateway = "http://gw:18765"
    with client.authorized({gateway: client.control_headers("env"), f"{gateway}/svc/desk": client.control_headers("desk")}):
        sent = [client.request_headers(url) for url in (f"{gateway}/svc/desk/agentenv", f"{gateway}/svc/desk",
                                                        f"{gateway}/svc/desk-2/agentenv", f"{gateway}/state")]
    assert sent == [{"Authorization": "Bearer desk", "AgentEnv-Control-Token": "desk"}] * 2 + [{"Authorization": "Bearer env", "AgentEnv-Control-Token": "env"}] * 2


@pytest.mark.asyncio
async def test_without_a_token_every_route_is_open(monkeypatch):
    monkeypatch.delenv(CONTROL_TOKEN_ENV, raising=False)
    monkeypatch.delenv(CONTROL_TOKEN_SHA256_ENV, raising=False)

    with anyio.fail_after(30):
        async with _served() as (rest, _):
            assert await _calls(rest, {}) == [200, 200, 200]


def test_a_call_sends_its_own_headers_or_else_the_ones_its_grant_gives_an_address_under_the_envs():
    env = "http://desk:18765"

    with client.authorized({env: client.control_headers("s3cret"), "http://other:1": {},
                            None: client.control_headers("orphan")}):
        granted = [client.request_headers(url) for url in (env, f"{env}/svc/mail/agentenv", f"{env}0/x",
                                                            "http://other:1/x")]
        own = client.request_headers(f"{env}/agentenv", {"X-Mine": "1"})
        with client.authorized({env: client.control_headers("rotated")}):
            inner = client.request_headers(f"{env}/agentenv")
        outer = client.request_headers(f"{env}/agentenv")
    after = client.request_headers(f"{env}/agentenv")

    bearer = {"Authorization": "Bearer s3cret", "AgentEnv-Control-Token": "s3cret"}
    assert granted == [bearer, bearer, {}, {}] and own == {"X-Mine": "1"}
    assert inner == {"Authorization": "Bearer rotated", "AgentEnv-Control-Token": "rotated"} and outer == bearer and after == {}
    assert client.control_headers(None) == {} and client.control_headers("") == {}


def test_an_agents_token_travels_in_its_own_header_not_authorization():
    assert client.control_token_headers("s3cret") == {"AgentEnv-Control-Token": "s3cret"}
    assert client.control_token_headers(None) == {} and client.control_token_headers("") == {}


@pytest.mark.parametrize("url, granted", [
    ("http://proxy/sandbox/A/svc/mcp-x/agentenv", True),
    ("http://PROXY:80/sandbox/A/./svc/x", True),
    ("http://proxy/sandbox/A/svc/x/../y", True),
    ("http://proxy/sandbox/A/svc/mcp-x/../../../B/x", False),
    ("http://proxy/sandbox/A/../B/x", False),
    ("http://proxy/sandbox/A/%2e%2e/B/x", False),
    ("http://proxy/sandbox/AB/x", False),
    ("https://proxy/sandbox/A/x", False),
    ("../sandbox/A/x", False),
])
def test_a_grant_covers_only_urls_that_resolve_under_its_address(url, granted):
    """The server resolves dot segments before it routes, so a dotted path that climbs out of the env's address
    reaches another env behind the same proxy."""
    assert client.granted_headers(url, {"http://proxy/sandbox/A/": client.control_headers("s3cret")}) == (
        {"Authorization": "Bearer s3cret", "AgentEnv-Control-Token": "s3cret"} if granted else {})


@pytest.mark.asyncio
async def test_invoke_extension_and_the_data_plane_send_the_token(monkeypatch):
    seen = []

    def handle(request: httpx.Request) -> httpx.Response:
        seen.append((request.url.path, request.headers.get("authorization")))
        return httpx.Response(200, json={"jsonrpc": "2.0", "id": 1, "result": {"parts": []}})

    real = httpx.AsyncClient
    monkeypatch.setattr(httpx, "AsyncClient", lambda *a, **k: real(transport=httpx.MockTransport(handle)))
    card = {"capabilities": {"extensions": [{"uri": "urn:agentenv:test-exec/v1", "params": {
        "methods": {"run": {"endpoint": "/agentenv/ext/test-exec/run"}}}}]}}

    await client.invoke_extension("http://desk", card, "urn:agentenv:test-exec/v1", {}, method="run",
                                  headers=client.control_headers("own"))
    await client.get_data("http://desk", headers=client.control_headers("own"))
    with client.authorized({"http://desk": client.control_headers("granted")}):
        await client.add_data("http://desk", [])
        await client.reset_data("http://desk", headers={})

    assert seen == [("/agentenv/ext/test-exec/run", "Bearer own"), ("/agentenv", "Bearer own"),
                    ("/agentenv", "Bearer granted"), ("/agentenv", None)]


def test_an_envs_token_also_travels_in_its_own_header_which_passes_a_front_door_that_takes_authorization_off():
    assert client.control_headers("s3cret") == {"Authorization": "Bearer s3cret", "AgentEnv-Control-Token": "s3cret"}


@pytest.mark.asyncio
async def test_every_framework_only_route_takes_the_token_in_its_own_header_alone(monkeypatch):
    """ARP's sandbox tunnels take Authorization off every request, so the token's own header is all that arrives."""
    monkeypatch.setenv(CONTROL_TOKEN_ENV, "s3cret")
    with anyio.fail_after(30):
        async with _served() as (rest, _):
            alone = await _calls(rest, {"AgentEnv-Control-Token": "s3cret"})
            wrong = await _calls(rest, {"AgentEnv-Control-Token": "guess"})
            own_wins = await _calls(rest, {"Authorization": "Bearer guess", "AgentEnv-Control-Token": "s3cret"})
    assert alone == [200, 200, 200]
    assert wrong == own_wins == [401, 401, 401]


def test_control_headers_send_the_token_as_the_bearer_and_in_the_control_token_header():
    """The one place the wire format is pinned; every other test compares against control_headers() itself."""
    assert client.control_headers("s3cret") == {"Authorization": "Bearer s3cret", CONTROL_TOKEN_HEADER: "s3cret"}
    assert client.control_headers(None) == {} and client.control_headers("") == {}
