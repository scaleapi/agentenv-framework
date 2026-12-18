"""The activity a backing server reports (urn:agentenv:activity/v1) as GET /triggers/state passes it on: what counts
as at work, and how a held release counts in next_event_at."""
from __future__ import annotations

import httpx
import pytest

from agent_env.env.gateway.activity import CARD_READ_TRIES
from agent_env.env.gateway.constants import EXT_ACTIVITY_URI, GATEWAY_EXTENSIONS, EXT_TRIGGERS_URI, WELL_KNOWN_PATH
from agent_env.env.gateway.gateway import Gateway
from tst.unit.env.gateway.deferred_calls_test import NOTE, _arm, _chat, _request

_RealAsyncClient = httpx.AsyncClient
BUILD = "http://build:8000"
BEFORE_T0, AFTER_T0 = "2000-01-01T00:00:00Z", "2100-01-01T00:00:00Z"


class _Build:
    """A backing server that advertises activity (unless ``advertise`` is off), on a mock transport: it reports the
    running work and held releases it is set to, answers ``status`` as its state, and counts the calls it gets."""

    def __init__(self, monkeypatch, gw: Gateway, advertise: bool = True):
        self.running: list[str] = []
        self.held: list[str] = []
        self.status = 200
        self.card_status = 200
        self.advertise = advertise
        self.method = "state"
        self.calls: list[str] = []
        self.path = "/agentenv/ext/state"  # where the @extension decorator's default route puts the operation
        gw.rest_proxy_urls["mcp-build"] = BUILD
        monkeypatch.setattr(httpx, "AsyncClient", lambda *a, **k: _RealAsyncClient(
            *a, **({} if "transport" in k else {"transport": httpx.MockTransport(self.handle)}), **k))

    def handle(self, request: httpx.Request) -> httpx.Response:
        self.calls.append(request.url.path)
        if request.url.path == WELL_KNOWN_PATH:
            if self.card_status != 200:
                return httpx.Response(self.card_status)
            if not self.advertise:
                return httpx.Response(404)
            return httpx.Response(200, json={"name": "build", "capabilities": {"extensions": [
                {"uri": EXT_ACTIVITY_URI, "params": {"endpoint": self.path, "methods": {self.method: {"method": "GET"}}}}]}})
        assert request.method == "GET" and request.url.path == self.path
        self.authorization = request.headers.get("authorization")
        if self.status != 200:
            return httpx.Response(self.status)
        return httpx.Response(200, json={"running": [{"id": r, "label": r} for r in self.running],
                                         "held": [{"id": h, "release_at": h} for h in self.held]})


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
        for _ in range(CARD_READ_TRIES + 2):
            assert (await _state(gw))["at_work"] == []
        assert build.calls == [WELL_KNOWN_PATH] * CARD_READ_TRIES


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
async def test_a_held_release_still_ahead_counts_in_next_event_at_and_is_not_at_work(tmp_path, monkeypatch):
    async with _chat(tmp_path, monkeypatch) as (gw, _):
        await _arm(gw, rate=0)
        build = _Build(monkeypatch, gw)
        build.held = [AFTER_T0]
        state = await _state(gw)
        assert state["at_work"] == [] and state["next_event_at"] == AFTER_T0


@pytest.mark.asyncio
async def test_the_earlier_of_a_held_release_and_a_trigger_s_mark_is_next(tmp_path, monkeypatch):
    async with _chat(tmp_path, monkeypatch) as (gw, _):
        await _arm(gw, rate=0)
        gw._trigger_engine.register({"watch_roles": ["default"], "triggers": [{
            "id": "t", "when": {"type": "time", "at": "PT10M"},
            "actions": [{"type": "tool", "tool": NOTE, "as": "bob", "args": {"text": "x"}}]}]})
        build = _Build(monkeypatch, gw)
        build.held = [AFTER_T0]
        assert (await _state(gw))["next_event_at"] == "2026-07-06T19:10:00Z"
        build.held = ["2026-07-06T19:05:00Z"]
        assert (await _state(gw))["next_event_at"] == "2026-07-06T19:05:00Z"


@pytest.mark.asyncio
async def test_a_held_release_the_clock_has_reached_is_at_work_until_its_server_drops_it(tmp_path, monkeypatch):
    async with _chat(tmp_path, monkeypatch) as (gw, _):
        await _arm(gw, rate=0)
        build = _Build(monkeypatch, gw)
        build.held = [BEFORE_T0]
        state = await _state(gw)
        assert state["at_work"] == ["held work being released"] and state["next_event_at"] is None
        build.held = []
        assert (await _state(gw))["at_work"] == []


@pytest.mark.asyncio
async def test_a_release_the_clock_passes_while_its_server_answers_is_still_ahead(tmp_path, monkeypatch):
    async with _chat(tmp_path, monkeypatch) as (gw, _):
        await _arm(gw, rate=0)
        build = _Build(monkeypatch, gw)
        build.held = [AFTER_T0]
        answer = build.handle

        def answer_then_pass_the_release(request: httpx.Request) -> httpx.Response:
            response = answer(request)
            if request.url.path == build.path:
                gw._clock.advance("2100-01-02T00:00:00Z")
            return response

        build.handle = answer_then_pass_the_release
        state = await _state(gw)
        assert state["at_work"] == [] and state["next_event_at"] == AFTER_T0


@pytest.mark.asyncio
async def test_with_no_clock_a_held_release_has_no_time_to_wait_for(tmp_path, monkeypatch):
    async with _chat(tmp_path, monkeypatch) as (gw, _):
        build = _Build(monkeypatch, gw)
        build.held, build.running = [AFTER_T0], ["unit tests"]
        state = await _state(gw)
        assert state["at_work"] == ["build: unit tests"] and state["next_event_at"] is None


def test_the_card_says_the_triggers_state_passes_activity_on():
    triggers = next(e for e in GATEWAY_EXTENSIONS if e["uri"] == EXT_TRIGGERS_URI)
    assert EXT_ACTIVITY_URI in triggers["description"] and "at_work" in triggers["description"]
