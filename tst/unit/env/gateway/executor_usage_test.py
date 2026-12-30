"""The gateway's list of every call made to a trigger's executor, with the usage its final message reported
(``TriggerEngine.usage``, GET /triggers/usage), which a run's steps and teardown price as its trigger executors' usage."""
from __future__ import annotations

import asyncio

import httpx
import pytest

from agent_env.env.gateway import gateway as gw_mod
from agent_env.env.gateway import triggers as triggers_mod
from agent_env.env.gateway.clock import Clock
from agent_env.env.gateway.constants import EXT_TRIGGERS_URI, GATEWAY_EXTENSIONS
from agent_env.env.gateway.gateway import Gateway
from agent_env.env.gateway.triggers import TriggerEngine
from tst.unit.env.gateway.triggers_time_test import FakeNow, _FakeGateway

EXECUTOR = {"a2a_url": "http://elias", "timeout_seconds": 5.0, "role": "elias"}
_CLIENT = httpx.AsyncClient
USAGE = {"input_tokens": 1200, "output_tokens": 80, "models": [
    {"model": "claude-sonnet-5-5", "input_tokens": 1200, "output_tokens": 80}]}


def _engine() -> TriggerEngine:
    return TriggerEngine(_FakeGateway(Clock(now_fn=FakeNow())))


def _executor_answers(monkeypatch, reply) -> None:
    """The executor's A2A server, answering every request with ``reply(request)``."""
    monkeypatch.setattr(triggers_mod.httpx, "AsyncClient",
                        lambda **kwargs: _CLIENT(transport=httpx.MockTransport(reply), **kwargs))


_SLEEP = asyncio.sleep


async def _no_wait(seconds: float) -> None:
    await _SLEEP(0)


def _task(state: str, *parts: dict) -> httpx.Response:
    return httpx.Response(200, json={"jsonrpc": "2.0", "id": "1", "result": {
        "id": "task-1", "status": {"state": state, "message": {"role": "agent", "parts": list(parts)}}}})


@pytest.mark.asyncio
async def test_a_reply_and_the_usage_its_final_message_reported_are_kept(monkeypatch):
    engine = _engine()
    _executor_answers(monkeypatch, lambda request: _task(
        "completed", {"kind": "text", "text": "Sure, I'll take it."}, {"kind": "data", "data": {"usage": USAGE}}))

    reply = await engine._call_executor(EXECUTOR, "Reply to Dana", context_id="trigger-t1")

    assert reply == "Sure, I'll take it."
    assert (engine.usage()["calls"], engine.usage()["reading"]) == ([{"role": "elias", "usage": USAGE}], 0)


@pytest.mark.asyncio
async def test_a_call_that_ends_without_a_reply_is_kept_with_what_it_reported(monkeypatch):
    engine = _engine()
    _executor_answers(monkeypatch, lambda request: _task("failed", {"kind": "data", "data": {"usage": USAGE}}))
    assert await engine._call_executor(EXECUTOR, "Reply", context_id="trigger-t1") is None

    _executor_answers(monkeypatch, lambda request: httpx.Response(502))
    with pytest.raises(httpx.HTTPStatusError):
        await engine._call_executor(EXECUTOR, "Reply", context_id="trigger-t1")

    _executor_answers(monkeypatch, lambda request: _task("completed", {"kind": "text", "text": "ok"}))
    await engine._call_executor(EXECUTOR, "Reply", context_id="trigger-t1")

    assert engine.usage()["calls"] == [{"role": "elias", "usage": USAGE}, {"role": "elias", "usage": None},
                                       {"role": "elias", "usage": None}]


@pytest.mark.asyncio
async def test_a_call_is_listed_while_it_waits_for_its_reply_and_every_change_raises_the_version(monkeypatch):
    engine, release = _engine(), asyncio.Event()

    async def replies_later(self, executor, instruction, context_id, call, answer):
        await release.wait()
        call["usage"] = USAGE
        self._usage_version += 1
        answer.set_result("ok")

    monkeypatch.setattr(TriggerEngine, "_exchange", replies_later)
    call = asyncio.ensure_future(engine._call_executor(EXECUTOR, "Reply", context_id="trigger-t1"))
    await asyncio.sleep(0)
    waiting = engine.usage()
    release.set()
    await call

    assert (waiting["version"], waiting["reading"], waiting["calls"]) == (1, 1, [{"role": "elias", "usage": None}])
    assert (engine.usage()["version"], engine.usage()["calls"]) == (2, [{"role": "elias", "usage": USAGE}])
    assert engine.usage()["reading"] == 0


@pytest.mark.asyncio
async def test_a_reply_held_past_its_time_limit_times_out_and_is_still_read_for_its_usage(monkeypatch):
    monkeypatch.setattr(triggers_mod, "_EXECUTOR_HTTP_TIMEOUT_S", 0.05)
    engine, release = _engine(), asyncio.Event()

    async def answers_late(request: httpx.Request) -> httpx.Response:
        await release.wait()
        return _task("completed", {"kind": "text", "text": "late"}, {"kind": "data", "data": {"usage": USAGE}})

    _executor_answers(monkeypatch, answers_late)
    with pytest.raises(httpx.ReadTimeout):
        await engine._call_executor({**EXECUTOR, "timeout_seconds": 0.05}, "Reply", context_id="trigger-t1")
    late = engine.usage()
    engine.clear()
    release.set()
    await asyncio.gather(*engine._exchanges)

    assert (late["calls"], late["reading"]) == ([{"role": "elias", "usage": None}], 1)
    assert (engine.usage()["version"], engine.usage()["calls"]) == (2, [{"role": "elias", "usage": USAGE}])
    assert engine.usage()["reading"] == 0


@pytest.mark.asyncio
async def test_a_task_still_working_at_its_time_limit_is_none_and_still_polled_for_its_usage(monkeypatch):
    monkeypatch.setattr(triggers_mod.asyncio, "sleep", _no_wait)
    engine, done = _engine(), asyncio.Event()

    def answers(request: httpx.Request) -> httpx.Response:
        if done.is_set() and b"tasks/get" in request.content:
            return _task("completed", {"kind": "text", "text": "late"}, {"kind": "data", "data": {"usage": USAGE}})
        return _task("working")

    _executor_answers(monkeypatch, answers)
    reply = await engine._call_executor({**EXECUTOR, "timeout_seconds": 0.0}, "Reply", context_id="trigger-t1")
    done.set()
    await asyncio.gather(*engine._exchanges)

    assert reply is None
    assert (engine.usage()["version"], engine.usage()["calls"]) == (2, [{"role": "elias", "usage": USAGE}])


@pytest.mark.asyncio
async def test_a_call_cancelled_while_its_task_is_polled_is_still_read_for_its_usage(monkeypatch):
    engine, polled, done = _engine(), asyncio.Event(), asyncio.Event()

    def answers(request: httpx.Request) -> httpx.Response:
        if b"tasks/get" in request.content:
            polled.set()
            if done.is_set():
                return _task("completed", {"kind": "text", "text": "ok"}, {"kind": "data", "data": {"usage": USAGE}})
        return _task("working")

    _executor_answers(monkeypatch, answers)
    monkeypatch.setattr(triggers_mod.asyncio, "sleep", _no_wait)
    call = asyncio.ensure_future(engine._call_executor(EXECUTOR, "Reply", context_id="trigger-t1"))
    await polled.wait()
    call.cancel()
    with pytest.raises(asyncio.CancelledError):
        await call
    done.set()
    await asyncio.gather(*engine._exchanges)

    assert (engine.usage()["version"], engine.usage()["calls"]) == (2, [{"role": "elias", "usage": USAGE}])


@pytest.mark.asyncio
async def test_a_read_that_fails_after_the_fire_has_its_answer_leaves_the_usage_unknown(monkeypatch):
    monkeypatch.setattr(triggers_mod.asyncio, "sleep", _no_wait)
    engine, broken = _engine(), asyncio.Event()

    def answers(request: httpx.Request) -> httpx.Response:
        return httpx.Response(502) if broken.is_set() else _task("working")

    _executor_answers(monkeypatch, answers)
    reply = await engine._call_executor({**EXECUTOR, "timeout_seconds": 0.0}, "Reply", context_id="trigger-t1")
    broken.set()
    await asyncio.gather(*engine._exchanges)

    assert reply is None
    assert (engine.usage()["calls"], engine.usage()["reading"]) == ([{"role": "elias", "usage": None}], 0)


@pytest.mark.asyncio
async def test_a_cleared_engine_keeps_the_calls_made_and_its_boot(monkeypatch):
    engine = _engine()
    _executor_answers(monkeypatch, lambda request: _task(
        "completed", {"kind": "text", "text": "ok"}, {"kind": "data", "data": {"usage": USAGE}}))
    await engine._call_executor(EXECUTOR, "Reply", context_id="trigger-t1")
    before = engine.usage()

    engine.clear()

    assert engine.usage() == before and len(before["calls"]) == 1
    assert _engine().usage()["boot"] != before["boot"]


@pytest.mark.asyncio
async def test_the_gateway_serves_the_list_and_its_card_offers_it(tmp_path, monkeypatch):
    monkeypatch.setattr(gw_mod, "GATEWAY_TRAJECTORY_FILE", str(tmp_path / "trajectory.jsonl"))
    gw = Gateway(host="127.0.0.1", port=0, server_name="AgentEnvGateway", internal_mcp_servers=[])
    try:
        gw._trigger_engine._executor_usage.append({"role": "elias", "usage": USAGE})
        transport = httpx.ASGITransport(app=gw._mcp.streamable_http_app())
        async with httpx.AsyncClient(transport=transport, base_url="http://gateway") as client:
            served = (await client.get("/triggers/usage")).json()
    finally:
        gw._close_trajectory_file()

    assert served == {"boot": gw._trigger_engine.usage()["boot"], "version": 0, "reading": 0,
                      "calls": [{"role": "elias", "usage": USAGE}]}
    [triggers] = [ext for ext in GATEWAY_EXTENSIONS if ext["uri"] == EXT_TRIGGERS_URI]
    assert triggers["params"]["methods"]["usage"] == {
        "method": "GET", "endpoint": "/triggers/usage", "request": {"type": "object", "properties": {}}}
