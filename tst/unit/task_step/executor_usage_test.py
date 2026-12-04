"""A run's executors' usage: an env gateway's executor calls as one ``executor`` entry (``usage.executor_entry``),
written under the ``register_env_triggers`` step that set its executors up (``record_executor_usage``)."""
from __future__ import annotations

import logging

import httpx
import pytest

from agent_env.config.model_pricing import configured_prices
from agent_env.env import env as env_module
from agent_env.env.env import DeployedEnv
from agent_env.env.gateway.constants import GATEWAY_EXTENSIONS, WELL_KNOWN_PATH
from agent_env.task_step.context import DeployedAgent, TaskStepContext
from agent_env.task_step.task_steps.register_env_triggers import record_executor_usage
from agent_env.task_step.usage import executor_entry
from tst.unit.env.executor_calls_test import _call, _Gateway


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
    context, gateway = _context("office"), _Gateway(calls=[_call()])

    first = await record_executor_usage(context, [gateway])
    gateway.calls.append(_call())
    second = await record_executor_usage(context, [gateway])

    [kept] = context.metadata["step_usage"]["triggers-office"]
    assert (kept["turns"], kept["endpoint_host"]) == (2, "models.example")
    assert [(e["step_id"], e["turns"]) for e in first + second] == [("triggers-office", 1), ("triggers-office", 2)]


@pytest.mark.asyncio
async def test_a_read_of_an_earlier_list_never_replaces_a_later_one():
    context = _context("office")
    await record_executor_usage(context, [_Gateway(calls=[_call(), _call()])])

    await record_executor_usage(context, [_Gateway(calls=[_call()])])

    [kept] = context.metadata["step_usage"]["triggers-office"]
    assert (kept["turns"], kept["gateway_version"]) == (2, 2)


@pytest.mark.asyncio
async def test_the_teardowns_wait_reaches_the_gateway_and_a_steps_read_doesnt_wait(monkeypatch):
    monkeypatch.setattr(env_module, "EXECUTOR_CALLS_POLL_S", 0)
    waited = _Gateway(calls=[_call()], reading=2, arriving=[_call()])
    unwaited = _Gateway(calls=[_call()], reading=2, arriving=[_call()])

    after_wait = await record_executor_usage(_context("office"), [waited], wait_seconds=30)
    at_once = await record_executor_usage(_context("office"), [unwaited])

    assert ([e["turns"] for e in after_wait], waited.reads) == ([2], 3)
    assert ([e["turns"] for e in at_once], unwaited.reads) == ([1], 1)


@pytest.mark.asyncio
async def test_a_redeployed_gateways_calls_are_kept_beside_the_first_ones():
    context = _context("office")
    await record_executor_usage(context, [_Gateway(calls=[_call()], boot="b1")])
    await record_executor_usage(context, [_Gateway(calls=[_call(), _call()], boot="b2")])

    kept = context.metadata["step_usage"]["triggers-office"]
    assert [(e["gateway_boot"], e["turns"]) for e in kept] == [("b1", 1), ("b2", 2)]


@pytest.mark.asyncio
async def test_a_gateway_outside_our_sandboxes_is_read_through_its_card(monkeypatch):
    listed = {"boot": "x1", "version": 1, "reading": 0, "calls": [_call()]}
    reads = []

    async def fake_get(self, url, timeout=None, params=None, headers=None, **kwargs):
        reads.append(url)
        return httpx.Response(200, json=listed, request=httpx.Request("GET", url))

    monkeypatch.setattr(httpx.AsyncClient, "get", fake_get)
    outside = DeployedEnv(env_id="office", env_version=1, environment_card_url=f"http://gw.example{WELL_KNOWN_PATH}",
                          environment_card={"capabilities": {"extensions": GATEWAY_EXTENSIONS}})

    [entry] = await record_executor_usage(_context("office"), [outside])

    assert (entry["gateway_boot"], entry["turns"], entry["step_id"]) == ("x1", 1, "triggers-office")
    assert reads == ["http://gw.example/triggers/usage"]


@pytest.mark.asyncio
async def test_an_env_without_executors_is_skipped_and_a_failed_read_is_logged(caplog):
    context = _context("office")
    unregistered, failing = _Gateway("garage", [_call()]), _Gateway("office", error=TimeoutError("no answer"))

    with caplog.at_level(logging.WARNING, logger="agent_env.env.env"):
        assert await record_executor_usage(context, [unregistered, failing]) == []

    assert (unregistered.reads, failing.reads) == (0, 1)
    assert "step_usage" not in context.metadata
    assert any("office" in record.getMessage() for record in caplog.records)


@pytest.mark.asyncio
async def test_an_env_whose_gateway_doesnt_list_its_calls_makes_the_cost_a_lower_bound_and_says_so_once(caplog):
    context, unlisted, bare = _context("lab", "shed"), _Gateway("lab", [_call()], lists=False), DeployedEnv(
        env_id="shed", env_version=1)

    with caplog.at_level(logging.WARNING, logger="agent_env.task_step.task_steps.register_env_triggers"):
        first = await record_executor_usage(context, [unlisted, bare])
        again = await record_executor_usage(context, [unlisted, bare])

    assert [(e["env_id"], e["gateway_boot"], e["turns"], e["partial"], e["cost_status"]) for e in first] == [
        ("lab", "unlisted", 1, True, "unpriced"), ("shed", "unlisted", 1, True, "unpriced")]
    assert again == first and unlisted.reads == 0
    assert [len([r for r in caplog.records if env in r.getMessage()]) for env in ("lab", "shed")] == [1, 1]
