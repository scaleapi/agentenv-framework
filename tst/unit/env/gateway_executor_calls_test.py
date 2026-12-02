"""A gateway-fronted env's list of the calls its gateway made to its triggers' executors
(``DeployedGatewayEnv.executor_calls``), read from ``GET /triggers/usage``."""
from __future__ import annotations

import logging

import pytest

from agent_env.env import env as env_module
from agent_env.env.env import DeployedGatewayEnv
from agent_env.env.gateway.constants import EXT_TRIGGERS_URI


def _call(model: str = "gpt-4.1-mini", input_tokens: int = 1000, output_tokens: int = 100) -> dict:
    return {"role": "elias", "usage": {"input_tokens": input_tokens, "output_tokens": output_tokens, "models": [
        {"model": model, "input_tokens": input_tokens, "output_tokens": output_tokens}]}}


class _Gateway(DeployedGatewayEnv):
    """A gateway that lists ``calls`` under ``boot``, or fails a read past the first ``fails_after`` with ``error``;
    with ``reading`` calls still being read, each read after the first takes one off, and the last one off lists
    ``arriving``."""

    def __init__(self, env_id: str = "office", calls=(), *, boot: str = "b1", lists: bool = True, error=None,
                 reading: int = 0, arriving=()):
        super().__init__(env_id=env_id, env_version=1, gateway_url=f"http://{env_id}", sandbox_id="sb")
        self.calls, self.boot, self.lists, self.error, self.reads = list(calls), boot, lists, error, 0
        self.reading, self.arriving, self.fails_after = reading, list(arriving), 0

    def supports(self, uri: str, method: str) -> bool:
        return self.lists and (uri, method) == (EXT_TRIGGERS_URI, "usage")

    async def invoke(self, uri: str, method: str, params=None, *, timeout=None, **kwargs):
        self.reads += 1
        if self.error is not None and self.reads > self.fails_after:
            raise self.error
        if self.reading and self.reads > 1:
            self.reading -= 1
            if not self.reading:
                self.calls += self.arriving
        return {"boot": self.boot, "version": len(self.calls) + self.reading, "reading": self.reading,
                "calls": list(self.calls)}


@pytest.mark.asyncio
async def test_the_list_carries_each_call_under_the_gateways_boot_and_version():
    listed = await _Gateway(calls=[_call(), _call("gpt-4.1")], boot="b7").executor_calls()

    assert (listed.boot, listed.version, listed.calls) == ("b7", 2, (_call(), _call("gpt-4.1")))


@pytest.mark.asyncio
async def test_a_wait_reads_until_no_call_is_still_being_read_and_no_longer_than_it_was_given(monkeypatch):
    monkeypatch.setattr(env_module, "EXECUTOR_CALLS_POLL_S", 0)
    finishing = _Gateway(calls=[_call()], reading=2, arriving=[_call()])
    stuck = _Gateway("lab", calls=[_call()], reading=10**9)
    unwaited = _Gateway(calls=[_call()], reading=2, arriving=[_call()])

    waited = await finishing.executor_calls(wait_seconds=30)
    capped = await stuck.executor_calls(wait_seconds=0.05)
    once = await unwaited.executor_calls()

    assert (len(waited.calls), finishing.reads) == (2, 3)
    assert len(capped.calls) == 1 and stuck.reads > 1
    assert (len(once.calls), unwaited.reads) == (1, 1)


@pytest.mark.asyncio
async def test_a_wait_whose_later_read_fails_keeps_the_list_it_last_read(monkeypatch):
    monkeypatch.setattr(env_module, "EXECUTOR_CALLS_POLL_S", 0)
    gateway = _Gateway(calls=[_call(), _call()], reading=5, error=TimeoutError("no answer"))
    gateway.fails_after = 1

    listed = await gateway.executor_calls(wait_seconds=30)

    assert (len(listed.calls), gateway.reads) == (2, 2)


@pytest.mark.asyncio
async def test_a_gateway_that_doesnt_list_or_cant_be_read_gives_none_and_a_failed_read_is_logged(caplog):
    unlisted, failing = _Gateway(lists=False), _Gateway("lab", error=TimeoutError("no answer"))

    with caplog.at_level(logging.WARNING, logger="agent_env.env.env"):
        assert (await unlisted.executor_calls(), await failing.executor_calls()) == (None, None)

    assert (unlisted.lists_executor_calls, unlisted.reads, failing.reads) == (False, 0, 1)
    assert any("lab" in record.getMessage() for record in caplog.records)
