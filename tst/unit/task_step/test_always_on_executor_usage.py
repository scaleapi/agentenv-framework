"""An always_on step records what its env's trigger executors spent as it ends, under the step that set them up, as a
prompt step does."""

from __future__ import annotations

import pytest

from agent_env.env.gateway.triggers import TriggerEngine
from tst.unit.task_step.always_on_harness import Rig

pytestmark = pytest.mark.usefixtures("local_stores")

USAGE = {"input_tokens": 1200, "output_tokens": 80, "models": [
    {"model": "claude-sonnet-5-5", "input_tokens": 1200, "output_tokens": 80}]}


def _estimate(rig, n):
    rig.alert("Live Oak: estimate attached, $2,400", channel="Gmail · Live Oak Arbor")


@pytest.mark.asyncio
async def test_an_always_on_step_records_what_its_envs_executors_spent_under_the_step_that_set_them_up(
        monkeypatch, tmp_path):
    rig = Rig(monkeypatch, tmp_path, rate=60.0)
    await rig.arm()
    liveoak = rig.contact("liveoak", seconds=0, reply=_estimate)
    replies = TriggerEngine._call_executor

    async def listed(engine, executor, instruction, context_id):
        """The contact's call, listed with the usage its reply reported, as the gateway's exchange lists it."""
        engine._executor_usage.append({"role": executor["role"], "usage": USAGE})
        engine._usage_version += 1
        return await replies(engine, executor, instruction, context_id)

    monkeypatch.setattr(TriggerEngine, "_call_executor", listed)
    rig.triggers({"id": "estimate", "when": {"type": "time", "at": "2026-11-09T15:00:00Z"},
                  "actions": [{"type": "nl", "executor": "liveoak", "instruction": "send Maya your estimate"}]},
                 executors={"liveoak": liveoak})
    ctx = rig.context()
    ctx.metadata["env_trigger_registrations"] = [
        {"step_id": "triggers", "env_id": "world", "added": ["estimate"], "executor_agent_names": ["liveoak"]}]

    ctx = await rig.run(rig.step(settle_timeout_seconds=0.2), ctx)

    assert len(rig.contact_calls) == 1
    [entry] = ctx.metadata["step_usage"]["triggers"]
    assert (entry["role"], entry["attempt"], entry["turns"], entry["input_tokens"], entry["output_tokens"]) == (
        "executor", None, 1, 1200, 80)
    assert entry["cost_status"] == "priced" and entry["cost_usd"] > 0
