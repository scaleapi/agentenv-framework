"""The activity a backing server reports (urn:agentenv:activity/v1): what counts as at work, how the clock refuses to
jump past it, and how a server is woken at the times it declares."""
from __future__ import annotations

import asyncio
import json

import httpx
import pytest


from agent_env.env.gateway import activity, deferred_calls
from agent_env.env.gateway.activity import CARD_READ_TRIES
from agent_env.env.gateway.constants import (
    EXT_ACTIVITY_URI, EXT_CLOCK_URI, EXT_TRIGGERS_URI, GATEWAY_EXTENSIONS, WELL_KNOWN_PATH, clock_refused_for_work)
from agent_env.env.gateway.gateway import Gateway
from tst.unit.env.gateway.deferred_calls_test import (
    AT, NOTE, T0, _arm, _chat, _declared, _request, _schedule, _until)

_RealAsyncClient = httpx.AsyncClient
BUILD = "http://build:8000"


class _Build:
    """A backing server that advertises activity (unless ``advertise`` is off), on a mock transport: it reports the
    running work and declares the wakes it is set to, answers ``status`` as its state and ``wake_status`` to a wake,
    counts the calls it gets, and keeps each wake it is sent with the gateway's time then (``woken``)."""

    def __init__(self, monkeypatch, gw: Gateway, advertise: bool = True, name: str = "build"):
        self.running: list[str] = []
        self.declared: list[dict] = []
        self.name = name
        self.status = 200
        self.wake_status = 200
        self.woken: list[tuple[dict, str]] = []
        self.wake_verb = "POST"
        self.gw = gw
        self.card_status = 200
        self.advertise = advertise
        self.method = "state"
        self.verb = "GET"
        self.advertise_at: set[str] | None = None  # the hosts that advertise activity, every one when None
        self.calls: list[str] = []
        self.path = "/agentenv/ext/state"  # where the @extension decorator's default route puts the operation
        self.wake_path: str | None = "/agentenv/ext/wake"
        gw.rest_proxy_urls[f"mcp-{name}"] = BUILD
        monkeypatch.setattr(httpx, "AsyncClient", lambda *a, **k: _RealAsyncClient(
            *a, **({} if "transport" in k else {"transport": httpx.MockTransport(self.handle)}), **k))

    def handle(self, request: httpx.Request) -> httpx.Response:
        self.calls.append(request.url.path)
        if request.url.path == WELL_KNOWN_PATH:
            if self.card_status != 200:
                return httpx.Response(self.card_status)
            if not self.advertise or (self.advertise_at is not None and request.url.netloc.decode() not in self.advertise_at):
                return httpx.Response(404)
            return httpx.Response(200, json={"name": self.name, "capabilities": {"extensions": [
                {"uri": EXT_ACTIVITY_URI, "params": {"endpoint": self.path, "methods": {
                    self.method: {"method": self.verb},
                    **({"wake": {"method": self.wake_verb, "endpoint": self.wake_path}} if self.wake_path else {})}}}]}})
        if request.url.path == self.wake_path:
            assert request.method == "POST"
            self.woken.append((json.loads(request.content), self.gw._clock.read()["virtual_time"]))
            self.wake_authorization = request.headers.get("authorization")
            return httpx.Response(self.wake_status)
        assert request.method == "GET" and request.url.path == self.path
        self.authorization = request.headers.get("authorization")
        if self.status != 200:
            return httpx.Response(self.status)
        return httpx.Response(200, json={"running": [{"id": r, "label": r} for r in self.running],
                                         "wakes": self.declared})


def _wake(key: str = "w1", at: str = AT) -> dict:
    return {"key": key, "at": at}


async def _advance(gw: Gateway, virtual_time: str, **body) -> httpx.Response:
    transport = httpx.ASGITransport(app=gw._mcp.streamable_http_app())
    async with _RealAsyncClient(transport=transport, base_url="http://gateway") as client:
        return await client.put("/clock/advance", json={"virtual_time": virtual_time, **body})


async def _state(gw: Gateway) -> dict:
    answer = await _request(gw, "GET", "/triggers/state")
    assert answer.status_code == 200, answer.text
    return answer.json()


@pytest.mark.asyncio
async def test_with_no_server_reporting_activity_nothing_is_at_work(tmp_path, monkeypatch):
    async with _chat(tmp_path, monkeypatch) as (gw, _):
        await _arm(gw, rate=0)
        state = await _state(gw)
        assert state["at_work"] == [] and state["next_event_at"] is None


@pytest.mark.asyncio
async def test_running_work_is_listed_at_work_under_its_server_s_name(tmp_path, monkeypatch):
    async with _chat(tmp_path, monkeypatch) as (gw, _):
        await _arm(gw, rate=0)
        build = _Build(monkeypatch, gw)
        build.running = ["unit tests"]
        assert (await _state(gw))["at_work"] == ["build: unit tests"]
        build.running = []
        assert (await _state(gw))["at_work"] == []


@pytest.mark.asyncio
async def test_a_server_that_takes_a_control_token_is_asked_with_it(tmp_path, monkeypatch):
    async with _chat(tmp_path, monkeypatch) as (gw, _):
        await _arm(gw, rate=0)
        build = _Build(monkeypatch, gw)
        await _state(gw)
        assert build.authorization is None
        gw._child_bearers["mcp-build"] = b"Bearer its-token"
        await _state(gw)
        assert build.authorization == "Bearer its-token"


@pytest.mark.asyncio
async def test_a_server_that_advertises_no_activity_is_never_at_work_and_is_not_asked_again(tmp_path, monkeypatch):
    async with _chat(tmp_path, monkeypatch) as (gw, _):
        await _arm(gw, rate=0)
        build = _Build(monkeypatch, gw, advertise=False)
        build.running = ["unit tests"]
        assert (await _state(gw))["at_work"] == [] and (await _state(gw))["at_work"] == []
        assert build.calls == [WELL_KNOWN_PATH]


@pytest.mark.asyncio
async def test_a_server_whose_card_cannot_be_read_yet_is_asked_again(tmp_path, monkeypatch):
    async with _chat(tmp_path, monkeypatch) as (gw, _):
        await _arm(gw, rate=0)
        build = _Build(monkeypatch, gw)
        build.running, build.card_status = ["unit tests"], 503
        assert (await _state(gw))["at_work"] == []
        build.card_status = 200
        assert (await _state(gw))["at_work"] == ["build: unit tests"]


@pytest.mark.asyncio
async def test_a_server_whose_card_keeps_failing_stops_being_asked(tmp_path, monkeypatch):
    async with _chat(tmp_path, monkeypatch) as (gw, _):
        await _arm(gw, rate=0)
        build = _Build(monkeypatch, gw)
        build.card_status = 503
        monkeypatch.setattr(activity, "CARD_READ_GIVE_UP_S", 0)
        for _ in range(CARD_READ_TRIES + 2):
            assert (await _state(gw))["at_work"] == []
        assert build.calls == [WELL_KNOWN_PATH] * CARD_READ_TRIES


@pytest.mark.asyncio
async def test_a_server_whose_card_fails_many_times_while_it_starts_is_still_asked(tmp_path, monkeypatch):
    async with _chat(tmp_path, monkeypatch) as (gw, _):
        build = _Build(monkeypatch, gw)
        build.card_status, build.running = 503, ["unit tests"]
        for _ in range(CARD_READ_TRIES + 2):
            assert (await _state(gw))["at_work"] == []
        build.card_status = 200
        assert (await _state(gw))["at_work"] == ["build: unit tests"]


@pytest.mark.asyncio
@pytest.mark.parametrize("verb, path", [("POST", "/agentenv/ext/state"), ("GET", "@other.test/state")])
async def test_a_state_operation_that_is_not_a_get_at_a_path_is_not_called(tmp_path, monkeypatch, verb, path):
    async with _chat(tmp_path, monkeypatch) as (gw, _):
        build = _Build(monkeypatch, gw)
        build.verb, build.path, build.running = verb, path, ["unit tests"]
        assert (await _state(gw))["at_work"] == [] and build.calls == [WELL_KNOWN_PATH]


@pytest.mark.asyncio
async def test_two_servers_that_go_by_one_name_are_each_asked(tmp_path, monkeypatch):
    async with _chat(tmp_path, monkeypatch) as (gw, _):
        build = _Build(monkeypatch, gw)
        build.running = ["unit tests"]
        gw.rest_proxy_urls["build"] = "http://site:8000"  # a site named as the server is, which advertises nothing
        build.advertise_at = {"build:8000"}
        assert (await _state(gw))["at_work"] == ["build: unit tests"]
        assert (await _state(gw))["at_work"] == ["build: unit tests"]


@pytest.mark.asyncio
async def test_two_servers_that_go_by_one_name_are_each_asked_with_their_own_token(tmp_path, monkeypatch):
    async with _chat(tmp_path, monkeypatch) as (gw, _):
        build = _Build(monkeypatch, gw)
        gw.rest_proxy_urls["build"] = "http://site:8000"
        gw._child_bearers["mcp-build"], gw._child_bearers["build"] = b"Bearer servers", b"Bearer sites"
        tokens = {}
        handle = build.handle

        def keep_token(request):
            if request.url.path == build.path:
                tokens[request.url.netloc.decode()] = request.headers.get("authorization")
            return handle(request)

        build.handle = keep_token
        await _state(gw)
        assert tokens == {"build:8000": "Bearer servers", "site:8000": "Bearer sites"}


@pytest.mark.asyncio
async def test_an_activity_extension_with_no_state_operation_is_not_called(tmp_path, monkeypatch):
    async with _chat(tmp_path, monkeypatch) as (gw, _):
        await _arm(gw, rate=0)
        build = _Build(monkeypatch, gw)
        build.method = "report"
        assert (await _state(gw))["at_work"] == [] and build.calls == [WELL_KNOWN_PATH]


@pytest.mark.asyncio
async def test_a_server_that_advertises_activity_and_does_not_answer_counts_as_at_work(tmp_path, monkeypatch):
    async with _chat(tmp_path, monkeypatch) as (gw, _):
        await _arm(gw, rate=0)
        build = _Build(monkeypatch, gw)
        build.status = 500
        assert (await _state(gw))["at_work"] == ["build: not answering"]


@pytest.mark.asyncio
async def test_a_wake_a_server_declares_counts_in_next_event_at_and_is_sent_at_its_time(tmp_path, monkeypatch):
    async with _chat(tmp_path, monkeypatch) as (gw, chat):
        await _arm(gw, rate=0)
        build = _Build(monkeypatch, gw)
        build.declared = [_wake()]
        state = await _state(gw)
        assert state["at_work"] == [] and state["next_event_at"] == AT and not build.woken
        assert (await _advance(gw, AT)).status_code == 200
        await _until(lambda: build.woken)
        assert build.woken == [({"key": "w1", "at": AT}, AT)] and chat.calls == []


@pytest.mark.asyncio
async def test_a_wake_declared_on_every_read_is_sent_once(tmp_path, monkeypatch):
    async with _chat(tmp_path, monkeypatch) as (gw, _):
        await _arm(gw, rate=0)
        build = _Build(monkeypatch, gw)
        build.declared = [_wake()]
        await _state(gw)
        assert (await _advance(gw, AT)).status_code == 200
        await _until(lambda: build.woken)
        state = await _state(gw)
        assert len(build.woken) == 1 and state["next_event_at"] is None


@pytest.mark.asyncio
async def test_a_wake_the_server_refuses_is_not_sent_again_on_the_next_read(tmp_path, monkeypatch):
    async with _chat(tmp_path, monkeypatch) as (gw, _):
        await _arm(gw, rate=0)
        build = _Build(monkeypatch, gw)
        build.declared, build.wake_status = [_wake("w1", T0)], 404
        await _state(gw)
        await _until(lambda: build.woken)
        for _ in range(3):
            state = await _state(gw)
        assert len(build.woken) == 1 and state["next_event_at"] is None
        assert [c["status"] for c in state["deferred_calls"]] == ["failed"]


@pytest.mark.asyncio
async def test_a_wake_that_fails_at_the_server_is_tried_again(tmp_path, monkeypatch):
    async with _chat(tmp_path, monkeypatch) as (gw, _):
        await _arm(gw, rate=0)
        monkeypatch.setattr(deferred_calls.DeferredCalls, "RETRY_BACKOFF_S", 0)
        build = _Build(monkeypatch, gw)
        build.declared, build.wake_status = [_wake("w1", T0)], 500
        await _state(gw)
        await _until(lambda: len(build.woken) == deferred_calls.DeferredCalls.RETRY_ATTEMPTS)
        await asyncio.sleep(0.1)
        state = await _state(gw)
        assert len(build.woken) == deferred_calls.DeferredCalls.RETRY_ATTEMPTS
        assert [c["status"] for c in state["deferred_calls"]] == ["failed"]


@pytest.mark.parametrize("key", [["a"], {"a": 1}, None, 7])
@pytest.mark.asyncio
async def test_a_wake_whose_key_is_not_a_string_is_ignored_and_the_rest_are_taken(tmp_path, monkeypatch, key):
    async with _chat(tmp_path, monkeypatch) as (gw, _):
        await _arm(gw, rate=0)
        _Build(monkeypatch, gw).declared = [{"key": key, "at": AT}, _wake()]
        state = await _state(gw)
        assert [c["key"] for c in state["deferred_calls"]] == ["w1"]


@pytest.mark.asyncio
async def test_a_wake_is_sent_the_time_as_its_server_wrote_it(tmp_path, monkeypatch):
    async with _chat(tmp_path, monkeypatch) as (gw, _):
        await _arm(gw, rate=0)
        build = _Build(monkeypatch, gw)
        build.declared = [_wake("w1", "2026-07-06T12:00:00-07:00")]
        await _state(gw)
        await _until(lambda: build.woken)
        assert build.woken[0][0] == {"key": "w1", "at": "2026-07-06T12:00:00-07:00"}


@pytest.mark.asyncio
async def test_a_wake_shares_no_key_with_a_call_a_tool_result_declares(tmp_path, monkeypatch):
    async with _chat(tmp_path, monkeypatch) as (gw, chat):
        await _arm(gw, rate=0)
        await _schedule(gw, chat, _declared("w1", "2026-07-06T19:30:00Z"))
        _Build(monkeypatch, gw, name="chat").declared = [_wake("w1", AT)]
        state = await _state(gw)
        assert state["next_event_at"] == AT and len(state["deferred_calls"]) == 2


@pytest.mark.asyncio
async def test_a_server_cannot_have_more_than_the_limit_of_wakes_waiting(tmp_path, monkeypatch):
    async with _chat(tmp_path, monkeypatch) as (gw, _):
        await _arm(gw, rate=0)
        monkeypatch.setattr(deferred_calls, "STATE_DECLARED_MAX", 2)
        _Build(monkeypatch, gw).declared = [_wake(f"w{i}") for i in range(5)]
        assert len((await _state(gw))["deferred_calls"]) == 2


@pytest.mark.asyncio
async def test_a_wake_carries_the_control_token_its_server_takes(tmp_path, monkeypatch):
    async with _chat(tmp_path, monkeypatch) as (gw, _):
        await _arm(gw, rate=0)
        build = _Build(monkeypatch, gw)
        monkeypatch.setattr(gw, "_child_control_headers", lambda key: {"Authorization": "Bearer control"})
        build.declared = [_wake("w1", T0)]
        await _state(gw)
        await _until(lambda: build.woken)
        assert build.wake_authorization == "Bearer control"


@pytest.mark.asyncio
async def test_the_earlier_of_a_declared_wake_and_a_trigger_s_mark_is_next(tmp_path, monkeypatch):
    async with _chat(tmp_path, monkeypatch) as (gw, _):
        await _arm(gw, rate=0)
        gw._trigger_engine.register({"watch_roles": ["default"], "triggers": [{
            "id": "t", "when": {"type": "time", "at": "PT10M"},
            "actions": [{"type": "tool", "tool": NOTE, "as": "bob", "args": {"text": "x"}}]}]})
        server = _Build(monkeypatch, gw)
        server.declared = [_wake("late", "2026-07-06T19:30:00Z")]
        assert (await _state(gw))["next_event_at"] == "2026-07-06T19:10:00Z"
        server.declared = [_wake("early", "2026-07-06T19:05:00Z")]
        assert (await _state(gw))["next_event_at"] == "2026-07-06T19:05:00Z"


@pytest.mark.parametrize("wake_path,wake_verb", [(None, "POST"), ("/agentenv/ext/wake", "GET"), ("http://elsewhere/wake", "POST")])
@pytest.mark.asyncio
async def test_a_server_that_offers_no_wake_operation_declares_nothing(tmp_path, monkeypatch, wake_path, wake_verb):
    async with _chat(tmp_path, monkeypatch) as (gw, _):
        await _arm(gw, rate=0)
        build = _Build(monkeypatch, gw)
        build.declared, build.wake_path, build.wake_verb = [_wake()], wake_path, wake_verb
        state = await _state(gw)
        assert state["next_event_at"] is None and state["deferred_calls"] == []


@pytest.mark.asyncio
async def test_a_server_whose_declared_wakes_are_not_a_list_counts_as_not_answering(tmp_path, monkeypatch):
    async with _chat(tmp_path, monkeypatch) as (gw, _):
        _Build(monkeypatch, gw).declared = {"key": "w1"}
        assert (await _state(gw))["at_work"] == ["build: not answering"]


@pytest.mark.asyncio
async def test_the_clock_refuses_to_jump_past_work_under_way_and_jumps_once_it_ends(tmp_path, monkeypatch):
    async with _chat(tmp_path, monkeypatch) as (gw, _):
        await _arm(gw, rate=0)
        build = _Build(monkeypatch, gw)
        build.running = ["unit tests"]
        refused = await _advance(gw, AT)
        assert refused.status_code == 409 and refused.json()["at_work"] == ["build: unit tests"]
        assert gw._clock.read()["virtual_time"] == T0
        build.running = []
        assert (await _advance(gw, AT)).status_code == 200 and gw._clock.read()["virtual_time"] == AT


@pytest.mark.asyncio
async def test_the_clock_refuses_to_jump_while_a_server_does_not_answer(tmp_path, monkeypatch):
    async with _chat(tmp_path, monkeypatch) as (gw, _):
        await _arm(gw, rate=0)
        _Build(monkeypatch, gw).status = 500
        refused = await _advance(gw, AT)
        assert refused.status_code == 409 and refused.json()["at_work"] == ["build: not answering"]


@pytest.mark.asyncio
async def test_past_work_jumps_past_work_under_way(tmp_path, monkeypatch):
    async with _chat(tmp_path, monkeypatch) as (gw, _):
        await _arm(gw, rate=0)
        _Build(monkeypatch, gw).running = ["unit tests"]
        assert (await _advance(gw, AT, past_work=True)).status_code == 200 and gw._clock.read()["virtual_time"] == AT
        assert (await _advance(gw, "2026-07-06T19:04:00Z", past_work="yes")).status_code == 400


@pytest.mark.asyncio
async def test_an_advance_that_jumps_nowhere_is_not_refused_and_asks_no_server(tmp_path, monkeypatch):
    async with _chat(tmp_path, monkeypatch) as (gw, _):
        await _arm(gw, rate=0)
        build = _Build(monkeypatch, gw)
        build.running = ["unit tests"]
        assert (await _advance(gw, T0)).status_code == 200 and build.calls == []


@pytest.mark.asyncio
async def test_other_clock_writes_are_not_refused_while_work_is_under_way(tmp_path, monkeypatch):
    async with _chat(tmp_path, monkeypatch) as (gw, _):
        await _arm(gw, rate=0)
        _Build(monkeypatch, gw).running = ["unit tests"]
        await _request(gw, "PUT", "/clock/set-rate", json={"virtual_seconds_per_real_second": 1})
        await _arm(gw, AT)
        assert gw._clock.read()["virtual_time"][:19] == AT[:19]


def test_only_a_refusal_that_names_work_reads_as_one():
    request = httpx.Request("PUT", "http://gateway/clock/advance")

    def error(status: int, **body) -> httpx.HTTPStatusError:
        return httpx.HTTPStatusError(str(status), request=request, response=httpx.Response(status, json=body))

    assert clock_refused_for_work(error(409, at_work=["build: unit tests"])) == ["build: unit tests"]
    assert clock_refused_for_work(error(409, error="taken")) == []
    assert clock_refused_for_work(error(504, at_work=["build: unit tests"])) == []
    assert clock_refused_for_work(RuntimeError("boom")) == []


def test_the_card_says_what_activity_does_to_the_state_and_the_clock():
    by_uri = {e["uri"]: e for e in GATEWAY_EXTENSIONS}
    assert EXT_ACTIVITY_URI in by_uri[EXT_TRIGGERS_URI]["description"] and "at_work" in by_uri[EXT_TRIGGERS_URI]["description"]
    clock = by_uri[EXT_CLOCK_URI]
    assert EXT_ACTIVITY_URI in clock["description"]
    assert "past_work" in clock["params"]["methods"]["advance"]["request"]["properties"]
