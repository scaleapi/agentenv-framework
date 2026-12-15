"""The gateway's control routes, and behind its proxy the data plane, an MCP server's own endpoint and the older REST
routes that reset, load or export state, take the deploy's control token when it has one; every other route stays
open."""
from __future__ import annotations

import asyncio
import logging
from urllib.parse import unquote, urlsplit

import httpx
import pytest
from starlette.responses import JSONResponse

from agent_env.env.gateway import InternalMCPServer
from agent_env.env.gateway import rest_proxy as rest_proxy_module
from agent_env.env.gateway.constants import CONTROL_ROUTES, LEGACY_STATE_ROUTES, WELL_KNOWN_PATH
from agent_env.env.gateway.gateway import Gateway

TOKEN = "s3cret"
# A multi env's computers' own tokens, by name, as the gateway is started with them (CHILD_CONTROL_TOKENS).
DESK, LAPTOP = "the-desks-own", "the-laptops-own"
COMPUTERS = {"desk": DESK, "laptop": LAPTOP}
CONTROL = {
    "/tools/disable": "POST", "/tools/enable": "POST",
    "/triggers/register": "POST", "/triggers/remove": "POST", "/triggers/clear": "POST",
    "/notifications/config": "POST", "/notifications/take": "POST", "/notifications/clear": "POST",
    "/clock/followers": "PUT",
}
OPEN = {"/state": "GET", "/step": "POST", "/clock/time": "GET", "/clock/state": "GET", "/triggers/state": "GET",
        "/notifications/state": "GET", "/trajectory": "GET", "/changes": "GET", "/.well-known/agent-env.json": "GET",
        "/clock/set-time": "PUT", "/clock/advance": "PUT", "/clock/clear": "POST"}


LEGACY = {"/api/reset": "POST", "/api/add": "POST", "/api/bridge/apply": "POST", "/export-state": "GET",
          "/export-snapshot": "GET", "/snapshot-dirty": "GET", "/reset-memory": "POST", "/validate-rows": "POST",
          "/api/_state": "GET", "/api/_reset": "POST", "/api/debug/seed": "POST"}

# Behind the proxy: the data plane, its extensions, each service's included, an MCP server's own endpoint, and the
# older REST routes on an MCP server's route and a site's, however the path is spelt on its way to the gateway.
GUARDED = [("POST", "/agentenv"), ("POST", "/svc/mcp-svc/agentenv"), ("POST", "/svc/mcp-svc/agentenv/ext/grant"),
           ("POST", "/svc/mcp-svc/x/../agentenv"), ("POST", "/svc/mcp-svc/%61gentenv"), ("POST", "/svc/shop/agentenv"),
           ("POST", "/svc/mcp-svc/mcp"), ("GET", "/svc/mcp-svc/mcp/"),
           ("DELETE", "/svc/mcp-svc/./mcp"), ("POST", "/svc/mcp-svc//mcp"), ("POST", "/svc/mcp-svc/public%2Fx/../agentenv"),
           ("POST", "/svc/mcp-svc/public%2Fx/../mcp"), ("POST", "/svc/mcp-svc/public%2Fx/../agentenv/ext/set_acting_user"),
           ("POST", "/svc/mcp-svc/AgentEnv"), ("POST", "/svc/mcp-svc/MCP"),
           *((method, f"/svc/{key}{path}") for key in ("mcp-svc", "shop") for path, method in LEGACY.items()),
           ("GET", "/svc/mcp-svc/export-snapshot?stream=1"), ("POST", "/svc/shop/api/reset/x"),
           ("GET", "/svc/mcp-svc/x/../export-state"), ("GET", "/svc/mcp-svc/%65xport-state"),
           ("POST", "/svc/mcp-svc/public%2Fx/../api/reset"), ("POST", "/svc/shop/public%2Fx/../api/add"),
           ("POST", "/svc/mcp-svc/API/Reset"), ("GET", "/svc/shop/Export-Snapshot"), ("POST", "/svc/mcp-svc/api//reset"),
           ("POST", "/svc/mcp-svc/api/bridge/../bridge/apply"), ("GET", "/svc/shop/api/_state/"),
           ("GET", "/svc/shop/API/_State"), ("GET", "/svc/shop/x/../api/_state"), ("GET", "/svc/shop/api/%5Fstate")]
PROXIED_OPEN = [("GET", "/svc/mcp-svc/.well-known/agent-env.json"), ("GET", "/svc/mcp-svc/openapi.yaml"),
                ("POST", "/svc/shop/api/orders"), ("POST", "/svc/shop/mcp"), ("GET", "/website/shop/index.html"),
                ("GET", "/svc/mcp-svc/export-statex"), ("POST", "/svc/mcp-svc/api/resetx"),
                ("POST", "/svc/shop/api/address"), ("GET", "/svc/mcp-svc/x/export-state"),
                ("POST", "/svc/mcp-svc/api/bridge"), ("GET", "/website/shop/export-statex"),
                ("GET", "/svc/shop/api/_statex"), ("GET", "/svc/shop/api/state"), ("GET", "/website/shop/api/state"),
                ("GET", "/website/shop/api/_statex"), ("GET", "/svc/shop/api/debug/inspect")]
# A site's route never reaches these on a gateway with a token, however they are spelt, with the token or without.
SITE_REFUSED = [*(f"/website/shop{path}" for path in LEGACY), "/website/shop/api/reset/x",
                "/website/shop/export-snapshot?stream=1", "/website/shop/x/../export-state",
                "/website/shop/x/../api/add", "/website/shop/public%2Fx/../api/reset",
                "/website/shop/x/../api/_state", "/website/shop/api/%5Fstate", "/website/shop/API/Reset",
                "/website/shop/Export-Snapshot", "/website/shop/x/../API/_State", "/website/shop/%41PI/add",
                "/website/shop/EXPORT-STATE?stream=1"]
_RealAsyncClient = httpx.AsyncClient


def _client(token: str | None) -> httpx.AsyncClient:
    gw = Gateway(host="127.0.0.1", port=0, server_name="unit", internal_mcp_servers=[], control_token=token)
    return httpx.AsyncClient(transport=httpx.ASGITransport(app=gw._asgi_app()), base_url="http://gateway")


def test_the_routes_under_test_are_the_ones_the_gateway_covers():
    assert set(CONTROL) == CONTROL_ROUTES
    assert set(LEGACY) == set(LEGACY_STATE_ROUTES)


@pytest.mark.asyncio
@pytest.mark.parametrize("path", sorted(CONTROL))
@pytest.mark.parametrize("headers", [{}, {"Authorization": "Bearer wrong"}, {"Authorization": TOKEN}],
                         ids=["none", "wrong", "not-bearer"])
async def test_a_control_route_refuses_a_call_without_the_token(path, headers):
    async with _client(TOKEN) as client:
        before = (await client.get("/triggers/state")).json(), (await client.get("/notifications/state")).json()
        response = await client.request(CONTROL[path], path, json={}, headers=headers)
        after = (await client.get("/triggers/state")).json(), (await client.get("/notifications/state")).json()
    assert response.status_code == 401
    assert response.json() == {"ok": False, "error": "this route takes the env's control token"}
    assert after == before


@pytest.mark.asyncio
@pytest.mark.parametrize("path", sorted(CONTROL))
async def test_a_control_route_answers_a_call_with_the_token(path):
    async with _client(TOKEN) as client:
        response = await client.request(CONTROL[path], path, json={}, headers={"Authorization": f"Bearer {TOKEN}"})
    assert response.status_code != 401


@pytest.mark.asyncio
async def test_the_clock_is_armed_and_read_without_the_token():
    async with _client(TOKEN) as client:
        armed = await client.put("/clock/set-time", json={"virtual_time": "2019-06-15T12:00:00Z"})
        read = await client.get("/clock/time")
    assert (armed.status_code, read.status_code) == (200, 200)
    assert read.json()["virtual_time"].startswith("2019-06-15T12:00")


@pytest.mark.asyncio
@pytest.mark.parametrize("path", sorted(OPEN))
async def test_every_other_route_stays_open(path):
    async with _client(TOKEN) as client:
        response = await client.request(OPEN[path], path, json={} if OPEN[path] == "POST" else None)
    assert response.status_code != 401


@pytest.mark.asyncio
@pytest.mark.parametrize("value, seen", [(f"Bearer {TOKEN}", None), ("Bearer a-childs-own", "Bearer a-childs-own")],
                         ids=["the-gateways", "another"])
async def test_no_route_behind_the_gateway_reads_its_token(value, seen):
    gw = Gateway(host="127.0.0.1", port=0, server_name="unit", internal_mcp_servers=[], control_token=TOKEN)

    @gw._mcp.custom_route("/echo", methods=["GET"])
    async def echo(request):
        return JSONResponse({"authorization": request.headers.get("authorization")})

    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=gw._asgi_app()), base_url="http://gateway") as client:
        response = await client.get("/echo", headers={"Authorization": value})
    assert response.json() == {"authorization": seen}


@pytest.mark.asyncio
@pytest.mark.parametrize("path", sorted(OPEN))
async def test_a_gateway_started_without_a_token_lets_a_childs_through_nowhere_but_the_child(path):
    gw = Gateway(host="127.0.0.1", port=0, server_name="unit", internal_mcp_servers=[], control_token=None,
                 child_control_tokens={"desk": DESK})

    @gw._mcp.custom_route("/echo", methods=["GET"])
    async def echo(request):
        return JSONResponse({"authorization": request.headers.get("authorization")})

    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=gw._asgi_app()), base_url="http://gateway") as client:
        response = await client.get("/echo", headers={"Authorization": f"Bearer {DESK}"})
    assert response.json() == {"authorization": None}

@pytest.mark.asyncio
@pytest.mark.parametrize("path", sorted(CONTROL))
async def test_a_gateway_started_without_a_token_checks_none(path):
    async with _client(None) as client:
        response = await client.request(CONTROL[path], path, json={})
    assert response.status_code != 401


class _Backing:
    """The services behind the gateway's proxy: each answers every request, and the paths reaching them are kept."""

    def __init__(self, monkeypatch):
        self.paths: list[str] = []
        self.hosts: list[str] = []
        self.authorization: list[str | None] = []
        self.token_header: list[str | None] = []
        transport = httpx.MockTransport(self._answer)
        monkeypatch.setattr(rest_proxy_module.httpx, "AsyncClient", lambda **kw: _RealAsyncClient(transport=transport, **kw))

    def _answer(self, request: httpx.Request) -> httpx.Response:
        self.paths.append(request.url.path)
        self.hosts.append(request.url.host)
        self.authorization.append(request.headers.get("authorization"))
        self.token_header.append(request.headers.get("agentenv-control-token"))

        async def body():
            yield b'{"jsonrpc": "2.0", "id": 1, "result": {}}'

        return httpx.Response(200, headers={"content-type": "application/json"}, content=body())


async def _proxied(token: str | None, method: str, path: str, headers: dict[str, str], **children) -> int:
    """The status of one request through the gateway's served app, its path as uvicorn hands it: percent-decoded, its
    dot segments and doubled slashes kept; an MCP server and a website behind it unless ``children`` say otherwise."""
    gw = Gateway(host="127.0.0.1", port=0, server_name="unit", control_token=token, **{
        "internal_mcp_servers": [], "rest_proxy_urls": {"mcp-svc": "http://svc", "shop": "http://shop-backend"},
        "website_urls": {"shop": "http://shop-backend"}, **children})
    url = urlsplit(path)
    scope = {"type": "http", "asgi": {"version": "3.0", "spec_version": "2.3"}, "http_version": "1.1", "method": method,
             "scheme": "http", "path": unquote(url.path), "raw_path": url.path.encode(), "query_string": url.query.encode(),
             "root_path": "", "server": ("gateway", 80), "client": ("agent", 1),
             "headers": [(b"content-type", b"application/json"),
                         *((name.lower().encode(), value.encode()) for name, value in headers.items())]}
    received, started = False, []

    async def receive():
        nonlocal received
        if not received:
            received = True
            return {"type": "http.request", "body": b'{"jsonrpc": "2.0", "id": 1, "method": "data/reset"}',
                    "more_body": False}
        await asyncio.Event().wait()

    async def send(message):
        if message["type"] == "http.response.start":
            started.append(message["status"])

    await gw._asgi_app()(scope, receive, send)
    return started[0]


@pytest.mark.asyncio
@pytest.mark.parametrize("method, path", GUARDED)
@pytest.mark.parametrize("headers", [{}, {"Authorization": "Bearer wrong"}], ids=["none", "wrong"])
async def test_the_data_plane_and_a_servers_own_endpoint_behind_the_proxy_refuse_a_call_without_the_token(
        monkeypatch, caplog, method, path, headers):
    backing = _Backing(monkeypatch)
    caplog.set_level(logging.WARNING, logger="agent_env.env.gateway.gateway")
    assert await _proxied(TOKEN, method, path, headers) == 401
    assert backing.paths == []
    assert [r.getMessage() for r in caplog.records] == [
        f"refused {method} {unquote(urlsplit(path).path)}: it takes the env's control token"]


@pytest.mark.asyncio
@pytest.mark.parametrize("method, path", GUARDED)
async def test_the_data_plane_and_a_servers_own_endpoint_behind_the_proxy_answer_a_call_with_the_token(
        monkeypatch, method, path):
    _Backing(monkeypatch)
    assert await _proxied(TOKEN, method, path, {"Authorization": f"Bearer {TOKEN}"}) != 401


@pytest.mark.asyncio
@pytest.mark.parametrize("method, path", PROXIED_OPEN)
async def test_the_rest_of_the_proxy_stays_open(monkeypatch, method, path):
    backing = _Backing(monkeypatch)
    assert await _proxied(TOKEN, method, path, {}) != 401
    assert backing.paths


@pytest.mark.asyncio
@pytest.mark.parametrize("method, path", GUARDED)
async def test_a_gateway_started_without_a_token_guards_nothing_behind_its_proxy(monkeypatch, method, path):
    _Backing(monkeypatch)
    assert await _proxied(None, method, path, {}) != 401


@pytest.mark.asyncio
@pytest.mark.parametrize("path", SITE_REFUSED)
@pytest.mark.parametrize("headers", [{}, {"Authorization": f"Bearer {TOKEN}"}], ids=["none", "token"])
async def test_a_sites_route_never_reaches_its_reset_or_add_on_a_gateway_with_a_token(monkeypatch, path, headers):
    backing = _Backing(monkeypatch)
    assert await _proxied(TOKEN, "POST", path, headers) == 404
    assert [at for at in backing.paths if at != WELL_KNOWN_PATH] == []


@pytest.mark.asyncio
@pytest.mark.parametrize("path", SITE_REFUSED)
async def test_a_sites_route_passes_its_reset_and_add_on_a_gateway_without_a_token(monkeypatch, path):
    backing = _Backing(monkeypatch)
    assert await _proxied(None, "POST", path, {}) == 200
    assert [at for at in backing.paths if at != WELL_KNOWN_PATH]


@pytest.mark.asyncio
@pytest.mark.parametrize("method, path", [("POST", "/svc/mcp-x/rpc"), ("GET", "/svc/mcp-x/rpc/"), ("POST", "/svc/mcp-x/agentenv")])
async def test_an_mcp_server_whose_endpoint_is_elsewhere_is_guarded_at_its_endpoint(monkeypatch, method, path):
    backing = _Backing(monkeypatch)
    servers = {"internal_mcp_servers": [InternalMCPServer(name="x", mcp_url="http://x:8000/rpc")],
               "rest_proxy_urls": {"mcp-x": "http://x:8000"}, "website_urls": {}}
    assert await _proxied(TOKEN, method, path, {}, **servers) == 401
    assert await _proxied(TOKEN, method, path, {"Authorization": f"Bearer {TOKEN}"}, **servers) != 401
    assert backing.paths == [path.removeprefix("/svc/mcp-x")]


@pytest.mark.asyncio
@pytest.mark.parametrize("path", ["/svc/mcp-x/mcp", "/svc/mcp-x/%6dcp", "/svc/mcp-x/public%2Fx/../mcp"])
async def test_an_mcp_server_whose_endpoint_is_configured_encoded_is_guarded_at_it(monkeypatch, path):
    backing = _Backing(monkeypatch)
    encoded = {"internal_mcp_servers": [InternalMCPServer(name="x", mcp_url="http://x:8000/%6dcp")],
               "rest_proxy_urls": {"mcp-x": "http://x:8000"}, "website_urls": {}}
    assert await _proxied(TOKEN, "POST", path, {}, **encoded) == 401
    assert backing.paths == []


@pytest.mark.asyncio
@pytest.mark.parametrize("path", ["/svc/desk/agentenv/ext/browser/cdp", "/svc/desk/mcp"])
async def test_a_child_env_of_its_own_takes_its_own_token_through_the_proxy(monkeypatch, path):
    """A child the gateway was told takes a token of its own gets it; the same child unnamed has its data plane guarded,
    as any backing server's is, though its key is its own name."""
    backing = _Backing(monkeypatch)
    computer = {"internal_mcp_servers": [InternalMCPServer(name="desk", mcp_url="http://desk:18765/mcp")],
                "rest_proxy_urls": {"desk": "http://desk:18765"}, "website_urls": {}}
    assert await _proxied(TOKEN, "POST", "/svc/desk/agentenv", {"Authorization": "Bearer the-computers"},
                          **computer) == 401
    assert await _proxied(TOKEN, "POST", path, {"Authorization": "Bearer the-computers"},
                          child_control_tokens={"desk": "the-computers"}, **computer) != 401
    forwarded = [(at, sent) for at, sent in zip(backing.paths, backing.authorization) if at != WELL_KNOWN_PATH]
    assert forwarded == [(path.removeprefix("/svc/desk"), "Bearer the-computers")]


@pytest.mark.asyncio
@pytest.mark.parametrize("servers", [[], [InternalMCPServer(name="github", mcp_url="http://github-mcp:8000/mcp")]],
                         ids=["alone", "sharing-an-mcp-servers-name"])
async def test_a_live_websites_data_plane_is_guarded_though_it_has_no_website_route(monkeypatch, servers):
    backing = _Backing(monkeypatch)
    live = {"internal_mcp_servers": servers, "website_urls": {},
            "rest_proxy_urls": {"github": "http://github-website-backend:8000", "mcp-github": "http://github-mcp:8000"}}
    for path in ("/svc/github/agentenv", "/svc/github/x/../agentenv", "/svc/github/%61gentenv",
                 "/svc/github/agentenv/ext/website/ready", "/svc/github/export-state"):
        assert await _proxied(TOKEN, "POST", path, {}, **live) == 401, path
    assert await _proxied(TOKEN, "POST", "/svc/github/agentenv", {"Authorization": f"Bearer {TOKEN}"}, **live) != 401
    assert backing.paths == ["/agentenv"]


@pytest.mark.asyncio
@pytest.mark.parametrize("base", ["http://x:8000/prefix", "http://x:8000/%70refix"], ids=["plain", "encoded"])
@pytest.mark.parametrize("path", ["/svc/mcp-x/../prefix/mcp", "/svc/mcp-x/../prefix/agentenv", "/svc/mcp-x/mcp",
                                  "/svc/mcp-x/public%2Fx/../agentenv"])
async def test_a_server_behind_a_base_path_is_guarded_however_a_path_climbs_into_it(monkeypatch, base, path):
    backing = _Backing(monkeypatch)
    prefixed = {"internal_mcp_servers": [InternalMCPServer(name="x", mcp_url=f"{base}/mcp")],
                "rest_proxy_urls": {"mcp-x": base}, "website_urls": {}}
    assert await _proxied(TOKEN, "POST", path, {}, **prefixed) == 401
    assert backing.paths == []


def _computers(**extra) -> dict:
    """A multi env's two computers behind the gateway, each with its own token, beside an MCP server, a website and
    the SQL consoles."""
    return {"internal_mcp_servers": [InternalMCPServer(name="desk", mcp_url="http://desk:18765/mcp"),
                                     InternalMCPServer(name="laptop", mcp_url="http://laptop:18765/mcp")],
            "rest_proxy_urls": {"mcp-svc": "http://svc", "shop": "http://shop-backend", "desk": "http://desk:18765",
                                "laptop": "http://laptop:18765"},
            "website_urls": {"shop": "http://shop-backend"},
            "console_urls": {"pgweb": "http://pgweb:8081", "db-mcp": "http://db-mcp:8000"},
            "child_control_tokens": COMPUTERS, **extra}


def _reached(backing: _Backing) -> list[tuple[str, str | None]]:
    return [(at, sent) for at, sent in zip(backing.paths, backing.authorization) if at != WELL_KNOWN_PATH]


@pytest.mark.asyncio
@pytest.mark.parametrize("path", ["/svc/desk/agentenv", "/svc/desk/agentenv/ext/computer-exec", "/svc/desk/mcp",
                                  "/svc/desk/svc/notes/api"])
async def test_the_gateways_token_reaches_a_computer_as_that_computers_own(monkeypatch, path):
    """A harness caller holding the multi env's token reaches its computer's framework-only routes; the computer
    receives its own token, never the gateway's."""
    backing = _Backing(monkeypatch)
    assert await _proxied(TOKEN, "POST", path, {"Authorization": f"Bearer {TOKEN}"}, **_computers()) != 401
    assert _reached(backing) == [(path.removeprefix("/svc/desk"), f"Bearer {DESK}")]


@pytest.mark.asyncio
@pytest.mark.parametrize("path, reached", [
    ("/svc/desk/agentenv", ("/agentenv", f"Bearer {DESK}")),
    ("/svc/laptop/agentenv", ("/agentenv", None)),
    ("/svc/laptop/agentenv/ext/computer-exec", ("/agentenv/ext/computer-exec", None)),
    ("/svc/mcp-svc/api/messages", ("/api/messages", None)),
    ("/svc/shop/api/orders", ("/api/orders", None)),
    ("/website/shop/index.html", ("/index.html", None))])
async def test_a_computers_token_goes_on_only_to_that_computer(monkeypatch, path, reached):
    """A computer's token, read from it, carries to no other computer, server or site behind the gateway."""
    backing = _Backing(monkeypatch)
    await _proxied(TOKEN, "POST", path, {"Authorization": f"Bearer {DESK}"}, **_computers())
    assert _reached(backing) == [reached]


@pytest.mark.asyncio
@pytest.mark.parametrize("method, path", [
    ("GET", "/svc/pgweb/"), ("POST", "/svc/pgweb/api/query"), ("POST", "/svc/db-mcp/mcp"),
    *GUARDED])
async def test_a_computers_token_opens_no_route_that_takes_the_gateways(monkeypatch, method, path):
    """A computer's token is no key to the SQL consoles, the data plane or an MCP server's endpoint."""
    backing = _Backing(monkeypatch)
    assert await _proxied(TOKEN, method, path, {"Authorization": f"Bearer {DESK}"}, **_computers()) == 401
    assert backing.paths == []


@pytest.mark.asyncio
@pytest.mark.parametrize("path", sorted(CONTROL))
async def test_a_computers_token_opens_none_of_the_gateways_control_routes(path):
    gw = Gateway(host="127.0.0.1", port=0, server_name="unit", control_token=TOKEN, **_computers())
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=gw._asgi_app()), base_url="http://gateway") as client:
        response = await client.request(CONTROL[path], path, json={}, headers={"Authorization": f"Bearer {DESK}"})
    assert response.status_code == 401


@pytest.mark.asyncio
@pytest.mark.parametrize("path", ["/svc/desktop/agentenv/ext/computer-exec", "/svc/desktop/mcp"])
async def test_a_computer_an_older_agent_env_booted_with_the_gateways_token_still_takes_it(monkeypatch, path):
    """An older agent-env names its computers in CONTROL_TOKEN_CHILDREN, each booted with the gateway's own token."""
    backing = _Backing(monkeypatch)
    older = {"internal_mcp_servers": [], "rest_proxy_urls": {"desktop": "http://desktop:18765"}, "website_urls": {},
             "control_token_children": ["desktop"]}
    await _proxied(TOKEN, "POST", path, {"Authorization": f"Bearer {TOKEN}"}, **older)
    assert [sent for _, sent in _reached(backing)] == [f"Bearer {TOKEN}"]


@pytest.mark.asyncio
@pytest.mark.parametrize("path", ["/svc/desk/../pgweb/api/query", "/svc/desk/%2E%2E/pgweb/api/query",
                                  "/svc/desk/..%2Fpgweb/api/query"])
async def test_a_computers_route_that_climbs_out_of_it_reaches_only_that_computer(monkeypatch, path):
    """Whatever a path under a computer's route spells, its token goes only to that computer, never to a console."""
    backing = _Backing(monkeypatch)
    await _proxied(TOKEN, "GET", path, {"Authorization": f"Bearer {TOKEN}"}, **_computers())
    assert set(backing.hosts) <= {"desk"}
    assert set(backing.authorization) <= {f"Bearer {DESK}"}


# ARP's sandbox tunnels take Authorization off every request; the token also travels in AgentEnv-Control-Token.
@pytest.mark.asyncio
@pytest.mark.parametrize("path", sorted(CONTROL))
async def test_a_control_route_takes_the_token_in_its_own_header_when_a_front_door_took_authorization_off(path):
    async with _client(TOKEN) as client:
        answered = await client.request(CONTROL[path], path, json={}, headers={"AgentEnv-Control-Token": TOKEN})
        wrong = await client.request(CONTROL[path], path, json={}, headers={"AgentEnv-Control-Token": "wrong"})
        empty = await client.request(CONTROL[path], path, json={}, headers={"AgentEnv-Control-Token": ""})
    assert answered.status_code != 401
    assert (wrong.status_code, empty.status_code) == (401, 401)


@pytest.mark.asyncio
@pytest.mark.parametrize("headers, seen", [
    ({"AgentEnv-Control-Token": TOKEN}, None),
    ({"AgentEnv-Control-Token": DESK}, None),
    ({"AgentEnv-Control-Token": "a-childs-own"}, "Bearer a-childs-own"),
    ({"Authorization": "Bearer its-own", "AgentEnv-Control-Token": TOKEN}, "Bearer its-own"),
], ids=["the-gateways", "a-computers", "another", "beside-its-own-authorization"])
async def test_the_token_header_never_reaches_a_route_and_never_displaces_a_requests_own_authorization(headers, seen):
    gw = Gateway(host="127.0.0.1", port=0, server_name="unit", internal_mcp_servers=[], control_token=TOKEN,
                 child_control_tokens={"desk": DESK})

    @gw._mcp.custom_route("/echo", methods=["GET"])
    async def echo(request):
        return JSONResponse({"authorization": request.headers.get("authorization"),
                             "token_header": request.headers.get("agentenv-control-token")})

    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=gw._asgi_app()), base_url="http://gateway") as client:
        response = await client.get("/echo", headers=headers)
    assert response.json() == {"authorization": seen, "token_header": None}


@pytest.mark.asyncio
@pytest.mark.parametrize("method, path", GUARDED)
async def test_the_data_plane_behind_the_proxy_takes_the_token_in_its_own_header_and_passes_on_neither(
        monkeypatch, method, path):
    backing = _Backing(monkeypatch)
    assert await _proxied(TOKEN, method, path, {"AgentEnv-Control-Token": TOKEN}) != 401
    assert await _proxied(TOKEN, method, path, {"AgentEnv-Control-Token": "wrong"}) == 401
    assert set(backing.authorization) <= {None}
    assert set(backing.token_header) <= {None}


def _reached_tokens(backing: _Backing) -> list[tuple[str, str | None, str | None]]:
    return [(at, sent, header) for at, sent, header in zip(backing.paths, backing.authorization, backing.token_header)
            if at != WELL_KNOWN_PATH]


@pytest.mark.asyncio
@pytest.mark.parametrize("sent", [{"Authorization": f"Bearer {TOKEN}"}, {"AgentEnv-Control-Token": TOKEN}],
                         ids=["as-the-bearer", "in-the-header-alone"])
@pytest.mark.parametrize("path", ["/svc/desk/agentenv", "/svc/desk/agentenv/ext/computer-exec"])
async def test_a_computer_reached_through_its_sandboxs_tunnel_gets_its_own_token_in_the_header_too(
        monkeypatch, sent, path):
    """A computer on a sandbox of its own is reached through that sandbox's tunnel, which on ARP takes Authorization
    off, so the token the gateway hands it, its own and never the gateway's, also goes in AgentEnv-Control-Token."""
    backing = _Backing(monkeypatch)
    assert await _proxied(TOKEN, "POST", path, sent, **_computers()) != 401
    assert _reached_tokens(backing) == [(path.removeprefix("/svc/desk"), f"Bearer {DESK}", DESK)]


@pytest.mark.asyncio
async def test_an_older_agent_envs_computer_gets_the_gateways_token_in_the_header_too(monkeypatch):
    backing = _Backing(monkeypatch)
    older = {"internal_mcp_servers": [], "rest_proxy_urls": {"desktop": "http://desktop:18765"}, "website_urls": {},
             "control_token_children": ["desktop"]}
    await _proxied(TOKEN, "POST", "/svc/desktop/agentenv/ext/computer-exec", {"AgentEnv-Control-Token": TOKEN}, **older)
    assert [(sent, header) for _, sent, header in _reached_tokens(backing)] == [(f"Bearer {TOKEN}", TOKEN)]


@pytest.mark.asyncio
@pytest.mark.parametrize("path, headers", [
    ("/svc/laptop/agentenv", {"Authorization": f"Bearer {DESK}"}),
    ("/svc/mcp-svc/api/messages", {"Authorization": f"Bearer {TOKEN}"}),
    ("/svc/shop/api/orders", {"Authorization": "Bearer a-sites-own-session"}),
    ("/website/shop/index.html", {"Authorization": f"Bearer {TOKEN}"}),
], ids=["another-computers-token", "the-gateways-to-a-server", "a-sites-own", "a-sites-route"])
async def test_nothing_else_behind_the_gateway_gets_the_token_header(monkeypatch, path, headers):
    """Only a token the gateway hands a child goes on in the header: not one it withholds, and never a request's own
    Authorization, which goes on alone as it came."""
    backing = _Backing(monkeypatch)
    await _proxied(TOKEN, "POST", path, headers, **_computers())
    reached = _reached_tokens(backing)
    assert reached and all(header is None for _, _, header in reached)
