"""always_on moving an env's clock while a backing server has work under way: the clock refuses the jump, the step lets
real time pass until the work ends, and past its settle timeout it jumps anyway and says so."""
from __future__ import annotations

import asyncio
from datetime import datetime, timezone
from types import SimpleNamespace

import httpx
import pytest

from agent_env.task_step.task_steps import always_on
from agent_env.task_step.task_steps.always_on import _Run

TARGET = datetime(2026, 3, 2, 8, 10, tzinfo=timezone.utc)


class _Env:
    """An env whose clock refuses an advance while ``work`` is set, unless told to jump past it."""

    env_id = "items"

    def __init__(self, work: list[str]):
        self.work = work
        self.advances: list[dict] = []
        self.at = datetime(2026, 3, 2, 8, 0, tzinfo=timezone.utc)

    async def invoke(self, uri, method, params=None, timeout=None):
        if method == "state":
            return {"armed": True, "virtual_time": self.at.isoformat()}
        self.advances.append(params)
        if self.work and not params.get("past_work"):
            request = httpx.Request("PUT", "http://gateway/clock/advance")
            raise httpx.HTTPStatusError("409", request=request, response=httpx.Response(409, json={"at_work": self.work}))
        self.at = TARGET
        return {}


def _run(settle_timeout: float) -> _Run:
    run = object.__new__(_Run)
    run.step = SimpleNamespace(settle_timeout_seconds=settle_timeout)
    run.ctx = SimpleNamespace(heartbeat=lambda: None)
    run.logged = []
    run.log = lambda event, **fields: run.logged.append((event, fields))
    return run


@pytest.mark.asyncio
async def test_the_step_waits_for_work_under_way_then_moves_the_clock(monkeypatch):
    monkeypatch.setattr(always_on, "POLL_SECONDS", 0.01)
    env, run = _Env(["build: unit tests"]), _run(30)
    moved = asyncio.create_task(run._advance_env(env, TARGET))
    await asyncio.sleep(0.05)
    assert not moved.done() and env.at != TARGET
    env.work = []
    await moved
    assert env.at == TARGET and not any(a.get("past_work") for a in env.advances) and run.logged == []


@pytest.mark.asyncio
async def test_work_still_under_way_at_the_settle_timeout_is_jumped_past_and_logged(monkeypatch):
    monkeypatch.setattr(always_on, "POLL_SECONDS", 0.01)
    env, run = _Env(["build: unit tests"]), _run(0.03)
    await run._advance_env(env, TARGET)
    assert env.at == TARGET and env.advances[-1]["past_work"] is True
    assert run.logged == [("jumped_past_work", {"env_id": "items", "to": "2026-03-02T08:10:00Z",
                                               "still_at_work": ["build: unit tests"]})]


@pytest.mark.asyncio
async def test_a_refusal_for_work_is_an_answer_the_step_does_not_retry_as_a_failure(monkeypatch):
    env = _Env(["build: unit tests"])
    with pytest.raises(httpx.HTTPStatusError):
        await always_on._call(env, "urn:agentenv:clock/v1", "advance", {"virtual_time": "2026-03-02T08:10:00Z"},
                              attempts=3)
    assert len(env.advances) == 1


@pytest.mark.asyncio
async def test_a_clock_that_refuses_even_past_work_fails_the_move_instead_of_spinning(monkeypatch):
    monkeypatch.setattr(always_on, "POLL_SECONDS", 0.01)

    class _Stubborn(_Env):
        async def invoke(self, uri, method, params=None, timeout=None):
            return await super().invoke(uri, method, {k: v for k, v in (params or {}).items() if k != "past_work"}, timeout)

    env, run = _Stubborn(["build: unit tests"]), _run(0.03)
    with pytest.raises(httpx.HTTPStatusError):
        await run._advance_env(env, TARGET)
