"""A run's executors' usage: an env gateway's executor calls as one ``executor`` entry, written under the
``register_env_triggers`` step that set its executors up (``task_step.executors``)."""
from __future__ import annotations

import logging

import pytest

from agent_env.config.model_pricing import configured_prices
from agent_env.env.gateway.constants import EXT_TRIGGERS_URI
from agent_env.task_step import executors
from agent_env.task_step.executors import executor_entry, record_executor_usage
from agent_env.task_step.context import DeployedAgent, TaskStepContext


def _call(model: str = "gpt-4.1-mini", input_tokens: int = 1000, output_tokens: int = 100) -> dict:
    return {"role": "elias", "usage": {"input_tokens": input_tokens, "output_tokens": output_tokens, "models": [
        {"model": model, "input_tokens": input_tokens, "output_tokens": output_tokens}]}}


def _entry(calls: list[dict]):
    return executor_entry(calls, gateway_boot="b1", gateway_version=len(calls), env_id="office", endpoint_host=None,
                           prices=configured_prices())


def test_an_envs_executor_calls_are_one_executor_entry_priced_model_by_model():
    entry = _entry([_call(), _call("gpt-4.1", input_tokens=2000)])

    assert (entry["role"], entry["attempt"], entry["turns"], entry["env_id"], entry["gateway_boot"]) == (
        "executor", None, 2, "office", "b1")
    assert (entry["input_tokens"], entry["output_tokens"], entry["cost_status"], entry["partial"]) == (
        3000, 200, "priced", False)
    assert {row["model"]: row["input_tokens"] for row in entry["models"]} == {"gpt-4.1-mini": 1000, "gpt-4.1": 2000}
    assert entry["cost_usd"] == pytest.approx(sum(row["cost_usd"] for row in entry["models"]))


def test_a_call_that_reported_nothing_makes_the_entry_a_lower_bound_never_zero():
    some = _entry([_call(), {"role": "elias", "usage": None}])
    none = _entry([{"role": "elias", "usage": None}])

    assert (some["partial"], some["turns"], some["input_tokens"]) == (True, 2, 1000) and some["cost_usd"] > 0
    assert (none["cost_status"], none["cost_usd"], none["partial"]) == ("unpriced", None, True)
    assert _entry([]) is None


class _Env:
    """An env whose gateway lists ``calls`` under ``boot``, or fails the read with ``error``; with ``reading`` calls still
    being read, each read takes one off, and the last one off lists ``arriving``."""

    def __init__(self, env_id: str = "office", calls=(), *, boot: str = "b1", lists: bool = True, error=None,
                 reading: int = 0, arriving=()):
        self.env_id, self.calls, self.boot, self.lists, self.error, self.reads = env_id, list(calls), boot, lists, error, 0
        self.reading, self.arriving, self.fails_after = reading, list(arriving), 0

    def supports(self, uri: str, method: str) -> bool:
        return self.lists and (uri, method) == (EXT_TRIGGERS_URI, "usage")

    async def invoke(self, uri: str, method: str, params=None, *, timeout=None):
        self.reads += 1
        if self.error is not None and self.reads > self.fails_after:
            raise self.error
        if self.reading and self.reads > 1:
            self.reading -= 1
            if not self.reading:
                self.calls += self.arriving
        return {"boot": self.boot, "version": len(self.calls) + self.reading, "reading": self.reading,
                "calls": list(self.calls)}


def _context(*envs: str) -> TaskStepContext:
    context = TaskStepContext()
    context.metadata["env_trigger_registrations"] = [
        {"step_id": f"triggers-{env_id}", "env_id": env_id, "added": [], "executor_agent_name": None,
         "executor_agent_names": ["elias"]} for env_id in envs]
    context.deployed_agents.append(DeployedAgent(agent_name="elias", api_url="http://elias", role="elias",
                                                 model_endpoint_host="models.example"))
    return context


@pytest.mark.asyncio
async def test_the_entry_goes_under_the_step_that_set_the_executors_up_and_each_write_replaces_the_last():
    context, env = _context("office"), _Env(calls=[_call()])

    first = await record_executor_usage(context, [env])
    env.calls.append(_call())
    second = await record_executor_usage(context, [env])

    [kept] = context.metadata["step_usage"]["triggers-office"]
    assert (kept["turns"], kept["endpoint_host"]) == (2, "models.example")
    assert [(e["step_id"], e["turns"]) for e in first + second] == [("triggers-office", 1), ("triggers-office", 2)]


@pytest.mark.asyncio
async def test_a_read_of_an_earlier_list_never_replaces_a_later_one():
    context, env = _context("office"), _Env(calls=[_call(), _call()])
    await record_executor_usage(context, [env])

    await record_executor_usage(context, [_Env(calls=[_call()])])

    [kept] = context.metadata["step_usage"]["triggers-office"]
    assert (kept["turns"], kept["gateway_version"]) == (2, 2)


@pytest.mark.asyncio
async def test_a_wait_reads_until_no_call_is_still_being_read_and_no_longer_than_it_was_given(monkeypatch):
    monkeypatch.setattr(executors, "WAIT_POLL_SECONDS", 0)
    finishing = _Env(calls=[_call()], reading=2, arriving=[_call()])
    stuck = _Env("lab", calls=[_call()], reading=10**9)

    waited = await record_executor_usage(_context("office"), [finishing], wait_seconds=30)
    capped = await record_executor_usage(_context("lab"), [stuck], wait_seconds=0.05)
    prompt = _Env(calls=[_call()], reading=2, arriving=[_call()])
    unwaited = await record_executor_usage(_context("office"), [prompt])

    assert ([e["turns"] for e in waited], finishing.reads) == ([2], 3)
    assert [e["turns"] for e in capped] == [1] and stuck.reads > 1
    assert ([e["turns"] for e in unwaited], prompt.reads) == ([1], 1)


@pytest.mark.asyncio
async def test_a_wait_whose_later_read_fails_records_the_list_it_last_read(monkeypatch):
    monkeypatch.setattr(executors, "WAIT_POLL_SECONDS", 0)
    env = _Env(calls=[_call(), _call()], reading=5, error=TimeoutError("no answer"))
    env.fails_after = 1

    [entry] = await record_executor_usage(_context("office"), [env], wait_seconds=30)

    assert (entry["turns"], env.reads) == (2, 2)


@pytest.mark.asyncio
async def test_a_redeployed_gateways_calls_are_kept_beside_the_first_ones():
    context = _context("office")
    await record_executor_usage(context, [_Env(calls=[_call()], boot="b1")])
    await record_executor_usage(context, [_Env(calls=[_call(), _call()], boot="b2")])

    kept = context.metadata["step_usage"]["triggers-office"]
    assert [(e["gateway_boot"], e["turns"]) for e in kept] == [("b1", 1), ("b2", 2)]


@pytest.mark.asyncio
async def test_an_env_without_executors_is_skipped_and_a_failed_read_is_logged(caplog):
    context = _context("office")
    unregistered, failing = _Env("garage", [_call()]), _Env("office", error=TimeoutError("no answer"))

    with caplog.at_level(logging.WARNING, logger="agent_env.task_step.executors"):
        assert await record_executor_usage(context, [unregistered, failing]) == []

    assert (unregistered.reads, failing.reads) == (0, 1)
    assert "step_usage" not in context.metadata
    assert any("office" in record.getMessage() for record in caplog.records)


@pytest.mark.asyncio
async def test_an_env_whose_gateway_doesnt_list_its_calls_makes_the_cost_a_lower_bound_and_says_so_once(caplog):
    context, unlisted = _context("lab"), _Env("lab", [_call()], lists=False)

    with caplog.at_level(logging.WARNING, logger="agent_env.task_step.executors"):
        [first] = await record_executor_usage(context, [unlisted])
        [again] = await record_executor_usage(context, [unlisted])

    assert (first["gateway_boot"], first["turns"], first["partial"], first["cost_status"]) == (
        "unlisted", 1, True, "unpriced")
    assert again == first and unlisted.reads == 0
    assert len([record for record in caplog.records if "lab" in record.getMessage()]) == 1
