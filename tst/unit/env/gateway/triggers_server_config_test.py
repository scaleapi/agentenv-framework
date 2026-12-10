"""The server_config trigger action: which backing servers it reaches and how each one's outcome decides the action,
the trigger kinds that fire it, and the shapes registration refuses."""
from __future__ import annotations

import asyncio
import json
import time
from types import SimpleNamespace

import httpx
import pytest
from mcp.types import CallToolResult, TextContent

from agent_env.env.gateway import gateway as gw_mod
from agent_env.env.gateway.clock import Clock
from agent_env.env.gateway.constants import WELL_KNOWN_PATH
from agent_env.env.gateway.gateway import Gateway
from agent_env.env.gateway.rest_proxy import fetch_child_card
from agent_env.env.gateway.triggers import TriggerEngine, TriggerError

SET_ERRORS = "urn:agentenv:set-errors/v1"
T0 = "2026-07-06T09:00:00Z"
_RealAsyncClient = httpx.AsyncClient


def _card(*uris: str, method: str = "POST") -> dict:
    return {"name": "s", "url": "/agentenv", "capabilities": {"extensions": [
        {"uri": uri, "params": {"endpoint": "/agentenv/ext/set_errors", "methods": {"set_errors": {"method": method}}}}
        for uri in uris]}}


class _Servers:
    """Backing servers on a mock transport, by host: each serves its card (404 for None, that status for an int, a
    refused connection for "down") and answers its extension with its status or response in ``replies``, else 200."""

    def __init__(self, monkeypatch, cards: dict, replies: dict | None = None) -> None:
        self.cards, self.replies = cards, replies or {}
        self.calls: list[tuple[str, str, dict]] = []
        monkeypatch.setattr(httpx, "AsyncClient",
                            lambda *a, **k: _RealAsyncClient(transport=httpx.MockTransport(self.handle)))

    def handle(self, request: httpx.Request) -> httpx.Response:
        host = request.url.host
        if request.url.path == WELL_KNOWN_PATH:
            card = self.cards[host]
            if card == "down":
                raise httpx.ConnectError("connection refused", request=request)
            if card is None or isinstance(card, int):
                return httpx.Response(card or 404)
            return httpx.Response(200, json=card)
        sent = dict(request.url.params) if request.method == "GET" else json.loads(request.content)
        self.calls.append((host, request.method, sent))
        reply = self.replies.get(host, 200)
        return reply if isinstance(reply, httpx.Response) else httpx.Response(reply, json={"ok": reply < 400})


def _gateway(tmp_path, monkeypatch, hosts: dict[str, str], websites: tuple[str, ...] = ()) -> Gateway:
    """A gateway whose backing servers are ``hosts`` by /svc key, the ``websites`` among them websites."""
    monkeypatch.setattr(gw_mod, "GATEWAY_TRAJECTORY_FILE", str(tmp_path / "trajectory.jsonl"))
    urls = {key: f"http://{host}:8000" for key, host in hosts.items()}
    gw = Gateway(host="127.0.0.1", port=0, server_name="t", internal_mcp_servers=[], rest_proxy_urls=urls,
                 website_urls={key: urls[key] for key in websites})
    gw._clock.set_time(T0, rate=0)
    return gw


def _result() -> CallToolResult:
    return CallToolResult(content=[TextContent(type="text", text="{}")], isError=False)


def _config(service: str, **extra) -> dict:
    return {"type": "server_config", "service": service, "uri": SET_ERRORS,
            "args": {"tool_name": "*", "error_rate": 1.0}, **extra}


def _on_save(*actions: dict, **when) -> dict:
    return {"triggers": [{"id": "arm", "when": {"type": "action", "tool": "notes_save", **when},
                          "actions": list(actions)}]}


async def _fire(gw: Gateway, arguments: dict | None = None) -> list[dict]:
    """Call notes_save as the agent, wait for the fire to end, and return the firing log's action events."""
    gw._trigger_engine.on_tool_call("default", "notes_save", arguments or {}, _result())
    await _settled(gw._trigger_engine)
    return [e for e in gw._trigger_engine.state()["events"] if e["kind"] in ("action_ok", "action_failed")]


async def _settled(engine: TriggerEngine) -> None:
    deadline = time.monotonic() + 5
    while engine._tasks:
        assert time.monotonic() < deadline, "the fire never ended"
        await asyncio.sleep(0.01)


def _servers(event: dict) -> list[dict]:
    return event["detail"]["servers"] if event["kind"] == "action_ok" else event["servers"]


def _outcomes(event: dict) -> list[tuple]:
    return [(s["service"], s["outcome"], s.get("reason")) for s in _servers(event)]


def _logged(tmp_path) -> list[dict]:
    """The server_config events in the env trajectory."""
    lines = (tmp_path / "trajectory.jsonl").read_text().splitlines()
    return [event for event in map(json.loads, lines) if event["event_type"] == "server_config"]


_ENV = {"mcp-mail": "mail", "mcp-chat": "chat", "mcp-notes": "notes", "shop": "shop", "mcp-browser": "browser",
        "docs": "docs"}
_ENV_CARDS = {"mail": _card(SET_ERRORS), "chat": _card(SET_ERRORS), "notes": _card(), "shop": _card(),
              "browser": None, "docs": None}
_WEBSITES = ("shop", "docs")


@pytest.mark.asyncio
async def test_a_broadcast_reaches_each_server_advertising_the_extension_and_tolerates_the_rest(tmp_path, monkeypatch):
    servers = _Servers(monkeypatch, _ENV_CARDS)
    gw = _gateway(tmp_path, monkeypatch, _ENV, websites=_WEBSITES)
    gw._trigger_engine.register(_on_save(_config("*", tolerate_unadvertised=True)))

    [event] = await _fire(gw)

    outcomes = [{"service": "mail", "outcome": "applied"}, {"service": "chat", "outcome": "applied"},
                {"service": "notes", "outcome": "skipped", "reason": "extension_not_advertised"},
                {"service": "shop", "website": True, "outcome": "skipped", "reason": "extension_not_advertised"},
                {"service": "browser", "outcome": "skipped", "reason": "no_env_card"},
                {"service": "docs", "website": True, "outcome": "skipped", "reason": "no_env_card"}]
    assert event["kind"] == "action_ok"
    assert event["detail"]["servers"] == outcomes
    assert sorted(host for host, _, _ in servers.calls) == ["chat", "mail"]
    [logged] = _logged(tmp_path)
    assert (logged["trigger_id"], logged["service"], logged["uri"], logged["ok"]) == ("arm", "*", SET_ERRORS, True)
    assert logged["virtual_time"] == T0 and logged["servers"] == outcomes
    assert logged["arguments"] == {"tool_name": {"redacted": {"type": "str", "len": 1}},
                                   "error_rate": {"redacted": {"type": "float"}}}


@pytest.mark.asyncio
async def test_a_strict_broadcast_fails_on_a_server_not_advertising_it_after_applying_it_to_every_other(
        tmp_path, monkeypatch):
    """Only a website the broadcast reached is skipped, as apply_server_config skips it; an MCP server serving no
    card fails like one not advertising the extension."""
    servers = _Servers(monkeypatch, _ENV_CARDS)
    gw = _gateway(tmp_path, monkeypatch, _ENV, websites=_WEBSITES)
    gw._trigger_engine.register(_on_save(_config("*")))

    [event] = await _fire(gw)

    assert event["kind"] == "action_failed"
    assert event["detail"] == (f"notes: its card does not advertise {SET_ERRORS!r}; "
                               f"browser: it serves no env card, so it advertises no {SET_ERRORS!r}")
    assert _outcomes(event) == [("mail", "applied", None), ("chat", "applied", None), ("notes", "failed", None),
                                ("shop", "skipped", "extension_not_advertised"), ("browser", "failed", None),
                                ("docs", "skipped", "no_env_card")]
    assert sorted(host for host, _, _ in servers.calls) == ["chat", "mail"]
    assert gw._trigger_engine._triggers["arm"]["status"] == "armed"
    [logged] = _logged(tmp_path)
    assert (logged["ok"], logged["servers"], logged["detail"]) == (False, event["servers"], event["detail"])


@pytest.mark.asyncio
@pytest.mark.parametrize("tolerate", [False, True])
async def test_a_broadcast_on_an_env_with_no_backing_servers_fails(tmp_path, monkeypatch, tolerate):
    _Servers(monkeypatch, {})
    gw = _gateway(tmp_path, monkeypatch, {})
    gw._trigger_engine.register(_on_save(_config("*", tolerate_unadvertised=tolerate)))

    [event] = await _fire(gw)

    assert (event["kind"], event["detail"]) == ("action_failed", "*: the env has no backing servers")
    assert [logged["ok"] for logged in _logged(tmp_path)] == [False]


@pytest.mark.asyncio
async def test_a_server_whose_card_is_malformed_fails_while_the_broadcast_reaches_every_other(tmp_path, monkeypatch):
    servers = _Servers(monkeypatch, {"mail": {"capabilities": ["oops"]}, "chat": _card(SET_ERRORS)})
    gw = _gateway(tmp_path, monkeypatch, {"mcp-mail": "mail", "mcp-chat": "chat"})
    gw._trigger_engine.register(_on_save(_config("*")))

    [event] = await _fire(gw)

    assert event["kind"] == "action_failed" and event["detail"].startswith("mail: ")
    assert _outcomes(event) == [("mail", "failed", None), ("chat", "applied", None)]
    assert [host for host, _, _ in servers.calls] == ["chat"]
    assert [logged["servers"] for logged in _logged(tmp_path)] == [event["servers"]]


@pytest.mark.asyncio
@pytest.mark.parametrize("service, website, card", [("notes", False, _card()), ("browser", False, None),
                                                    ("shop", True, _card())],
                         ids=["unadvertised", "no-card", "website"])
@pytest.mark.parametrize("tolerate", [False, True])
async def test_a_named_server_that_cannot_take_it_fails_the_action_unless_tolerated(tmp_path, monkeypatch, service,
                                                                                     website, card, tolerate):
    servers = _Servers(monkeypatch, {service: card})
    gw = _gateway(tmp_path, monkeypatch, {service if website else f"mcp-{service}": service},
                  websites=(service,) if website else ())
    gw._trigger_engine.register(_on_save(_config(service, tolerate_unadvertised=tolerate)))

    [event] = await _fire(gw)

    [(name, outcome, _)] = _outcomes(event)
    assert (event["kind"], name, outcome) == (("action_ok", service, "skipped") if tolerate else
                                              ("action_failed", service, "failed"))
    assert servers.calls == []


@pytest.mark.asyncio
@pytest.mark.parametrize("card, tolerate, kind, outcome", [
    (None, True, "action_ok", {"outcome": "skipped", "reason": "no_env_card"}),
    (_card(), True, "action_ok", {"outcome": "skipped", "reason": "extension_not_advertised"}),
    (500, True, "action_failed", {"outcome": "failed", "detail": "its card answered HTTP 500"}),
    (_card(), False, "action_failed", {"outcome": "failed", "detail": f"its card does not advertise {SET_ERRORS!r}"}),
    (_card(SET_ERRORS), False, "action_ok", {"outcome": "applied"})],
    ids=["no-card", "unadvertised", "card-error", "failed", "applied"])
async def test_a_website_s_outcome_marks_it_a_website_whatever_the_outcome(tmp_path, monkeypatch, card, tolerate, kind,
                                                                          outcome):
    _Servers(monkeypatch, {"shop": card})
    gw = _gateway(tmp_path, monkeypatch, {"shop": "shop"}, websites=("shop",))
    gw._trigger_engine.register(_on_save(_config("shop", tolerate_unadvertised=tolerate)))

    [event] = await _fire(gw)

    assert event["kind"] == kind
    assert _servers(event) == [{"service": "shop", "website": True, **outcome}]
    assert [logged["servers"] for logged in _logged(tmp_path)] == [_servers(event)]


@pytest.mark.asyncio
@pytest.mark.parametrize("card, reply, detail", [
    (500, 200, "its card answered HTTP 500"), ("down", 200, "connection refused"), ({"not": "a card"}, 200, "does not advertise"),
    ({"capabilities": {"extensions": [{"uri": SET_ERRORS}]}}, 200, f"its card names no endpoint for {SET_ERRORS!r}"),
    (_card(SET_ERRORS), 422, "answered HTTP 422"), (_card(SET_ERRORS), 307, "answered HTTP 307")],
    ids=["card-500", "card-unreachable", "no-extensions", "no-endpoint", "refused", "redirected"])
async def test_a_server_whose_card_cannot_be_read_or_that_refuses_the_args_fails_even_when_tolerated(
        tmp_path, monkeypatch, card, reply, detail):
    _Servers(monkeypatch, {"mail": card}, replies={"mail": reply})
    gw = _gateway(tmp_path, monkeypatch, {"mcp-mail": "mail"})
    gw._trigger_engine.register(_on_save(_config("mail", tolerate_unadvertised=card != {"not": "a card"})))

    [event] = await _fire(gw)

    assert event["kind"] == "action_failed" and detail in event["detail"]
    assert _outcomes(event) == [("mail", "failed", None)]
    [logged] = _logged(tmp_path)
    assert (logged["ok"], logged["servers"], logged["detail"]) == (False, event["servers"], event["detail"])


@pytest.mark.asyncio
@pytest.mark.parametrize("reply", [httpx.Response(204), httpx.Response(200, text="ok")], ids=["no-content", "plain-text"])
async def test_a_success_status_applies_the_args_whatever_the_reply_s_body(tmp_path, monkeypatch, reply):
    servers = _Servers(monkeypatch, {"mail": _card(SET_ERRORS)}, replies={"mail": reply})
    gw = _gateway(tmp_path, monkeypatch, {"mcp-mail": "mail"})
    gw._trigger_engine.register(_on_save(_config("mail")))

    [event] = await _fire(gw)

    assert event["kind"] == "action_ok" and _outcomes(event) == [("mail", "applied", None)]
    assert [host for host, _, _ in servers.calls] == ["mail"]


@pytest.mark.asyncio
async def test_a_service_no_backing_server_is_named_fails_the_action(tmp_path, monkeypatch):
    servers = _Servers(monkeypatch, {"mail": _card(SET_ERRORS)})
    gw = _gateway(tmp_path, monkeypatch, {"mcp-mail": "mail"})
    gw._trigger_engine.register(_on_save(_config("calendar", tolerate_unadvertised=True)))

    [event] = await _fire(gw)

    assert event["kind"] == "action_failed" and event["detail"] == "calendar: no backing server is named 'calendar'"
    assert servers.calls == []


@pytest.mark.asyncio
async def test_a_name_a_website_shares_with_an_mcp_server_reaches_the_mcp_server(tmp_path, monkeypatch):
    servers = _Servers(monkeypatch, {"shop-mcp": _card(SET_ERRORS), "shop-site": _card(SET_ERRORS)})
    gw = _gateway(tmp_path, monkeypatch, {"shop": "shop-site", "mcp-shop": "shop-mcp"}, websites=("shop",))
    gw._trigger_engine.register(_on_save(_config("shop")))

    [event] = await _fire(gw)

    assert event["kind"] == "action_ok" and [host for host, _, _ in servers.calls] == ["shop-mcp"]


@pytest.mark.asyncio
@pytest.mark.parametrize("method", ["POST", "GET"])
async def test_the_args_are_templated_from_the_provoking_call_and_sent_as_the_extension_s_verb_takes_them(
        tmp_path, monkeypatch, method):
    servers = _Servers(monkeypatch, {"mail": _card(SET_ERRORS, method=method)})
    gw = _gateway(tmp_path, monkeypatch, {"mcp-mail": "mail"})
    gw._trigger_engine.register(_on_save({**_config("mail"), "args": {"tool_name": "${args.tool}", "error_rate": 1}}))

    [event] = await _fire(gw, {"tool": "mail_send"})

    assert event["kind"] == "action_ok"
    assert servers.calls == [("mail", method, {"tool_name": "mail_send", "error_rate": 1 if method == "POST" else "1"})]


@pytest.mark.asyncio
async def test_an_unresolved_placeholder_fails_the_action_without_reaching_any_server(tmp_path, monkeypatch):
    servers = _Servers(monkeypatch, {"mail": _card(SET_ERRORS)})
    gw = _gateway(tmp_path, monkeypatch, {"mcp-mail": "mail"})
    gw._trigger_engine.register(_on_save({**_config("mail"), "args": {"tool_name": "${args.tool}"}}))

    [event] = await _fire(gw)

    assert event["kind"] == "action_failed" and "unresolved placeholder" in event["detail"]
    assert (event["service"], servers.calls) == ("mail", [])
    [logged] = _logged(tmp_path)
    assert (logged["ok"], logged["servers"], logged["arguments"], logged["detail"]) == (False, [], None, event["detail"])


@pytest.mark.asyncio
async def test_a_state_trigger_arms_the_fault_once_its_check_holds(tmp_path, monkeypatch):
    servers = _Servers(monkeypatch, {"mail": _card(SET_ERRORS)})
    gw = _gateway(tmp_path, monkeypatch, {"mcp-mail": "mail"})

    async def read(self, tool_name, arguments, role=None):
        return CallToolResult(content=[TextContent(type="text", text=json.dumps({"drafts": 3}))], isError=False)

    monkeypatch.setattr(TriggerEngine, "_internal_call", read)
    gw._trigger_engine.register({"triggers": [{"id": "busy", "when": {"type": "state", "check": {"steps": [
        {"tool": "notes_count", "extract": "drafts", "predicate": {"equals": 3}}]}}, "actions": [_config("mail")]}]})

    [event] = await _fire(gw)

    assert event["kind"] == "action_ok" and [host for host, _, _ in servers.calls] == ["mail"]


@pytest.mark.asyncio
async def test_an_unless_call_before_the_deadline_cancels_the_arm(tmp_path, monkeypatch):
    servers = _Servers(monkeypatch, {"mail": _card(SET_ERRORS)})
    gw = _gateway(tmp_path, monkeypatch, {"mcp-mail": "mail"})
    engine = gw._trigger_engine
    engine.register({"triggers": [
        {"id": "asked", "when": {"type": "action", "tool": "notes_save"}, "actions": []},
        {"id": "outage", "when": {"type": "time", "after": "asked", "offset": "PT1H", "unless": {"tool": "notes_ack"}},
         "actions": [_config("mail")]}]})

    await _fire(gw)
    engine.on_tool_call("default", "notes_ack", {}, _result())
    gw._clock.advance("2026-07-06T10:00:00Z")
    assert engine.clock_advanced() == []
    await _settled(engine)

    assert engine._triggers["outage"]["status"] == "cancelled" and servers.calls == []


def test_a_stand_in_gateway_with_only_a_clock_registers_it():
    """An exporter replays registrations on a stand-in that has only the clock, so registration reads the trigger alone."""
    engine = TriggerEngine(SimpleNamespace(_clock=Clock()))

    assert engine.register(_on_save(_config("*", tolerate_unadvertised=True)))["added"] == ["arm"]


@pytest.mark.parametrize("action, fragment", [
    ({"type": "server_config", "uri": SET_ERRORS}, "service must be a non-empty string"),
    (_config(""), "service must be a non-empty string"),
    ({**_config("mail"), "uri": 7}, "uri must be a non-empty string"),
    (_config("${args.service}"), "service is not templated"),
    ({**_config("mail"), "uri": "${args.uri}"}, "uri is not templated"),
    ({**_config("mail"), "args": ["*"]}, "args must be an object"),
    ({**_config("mail"), "args": {"tool_name": "${result.tool"}}, "is not a placeholder the engine can resolve"),
    (_config("mail", tolerate_unadvertised="yes"), "tolerate_unadvertised must be true or false"),
    (_config("mail", verify={"steps": [{"tool": "mail_get_errors"}]}), "a server_config action has nothing to verify"),
    (_config("mail", **{"as": "bob"}), "'as' is only valid on tool actions"),
    ({"type": "tool", "tool": "t", "tolerate_unadvertised": True}, "only valid on server_config actions"),
])
def test_registration_refuses_a_malformed_server_config_action(action, fragment):
    engine = TriggerEngine(SimpleNamespace(_clock=Clock()))

    with pytest.raises(TriggerError, match=fragment.replace("(", r"\(").replace("$", r"\$").replace("{", r"\{")):
        engine.register(_on_save(action))
    assert engine.state()["triggers"] == []


def test_a_time_trigger_s_args_cannot_read_a_provoking_call():
    engine = TriggerEngine(SimpleNamespace(_clock=Clock()))

    with pytest.raises(TriggerError, match="needs a provoking tool call"):
        engine.register({"triggers": [{"id": "t", "when": {"type": "time", "at": T0},
                                       "actions": [{**_config("mail"), "args": {"tool_name": "${args.tool}"}}]}]})


@pytest.mark.asyncio
@pytest.mark.parametrize("served, card", [
    (httpx.Response(200, json={"name": "mail"}), {"name": "mail"}), (httpx.Response(404), None),
    (httpx.Response(500), None), (httpx.Response(200, text="<html>"), None), (httpx.Response(200, json=[1]), None),
    (httpx.ConnectError("refused"), None)], ids=["card", "none", "error", "malformed", "not-an-object", "down"])
async def test_the_env_card_still_omits_a_server_whose_card_cannot_be_read(served, card):
    def handle(request):
        if isinstance(served, Exception):
            raise served
        return served

    async with _RealAsyncClient(transport=httpx.MockTransport(handle)) as client:
        assert await fetch_child_card(client, "mcp-mail", "http://mail:8000") == card
