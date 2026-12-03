"""A PSI task's headline scores are aggregates (``aggregate_verifiers`` with ``verifier_ids``) over its always_on
judges. An always_on run that ended on an infrastructure failure is left ungraded by those judges, so its aggregates
are skipped too, not scored 0 against the model; one some of whose sources were skipped pools the rest and names the
ones left out. A run with no always_on step keeps the aggregate as it always was. The verifiers are psi-ts-craftweb-
holiday-rush-v13-gpt's own (``tst/data/psi_always_on_verifiers.json``)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from agent_env.task_step.context import AgentTurnInfraError, PromptResponse, TaskStepContext
from agent_env.task_step.registry import get_task_step_registry
from agent_env.task_step.task_step import TaskStep
from agent_env.task_step.task_steps.verifiers.aggregate_verifiers import AggregateVerifiersTaskStep
from tst.unit.task_step.always_on_harness import Fail, Rig
from tst.unit.task_step.test_always_on_agent_verifier import _capture

pytestmark = pytest.mark.usefixtures("local_stores")

PSI = json.loads((Path(__file__).resolve().parents[2] / "data" / "psi_always_on_verifiers.json").read_text())
PROMPT_ID = "psi-ts-craftweb-holiday-rush-v13-gpt-prompt"


def _steps() -> dict[str, TaskStep]:
    """The task's judges and aggregates, by verifier_id: psi_trust, psi_process, psi_verdict, rubric_satisfaction."""
    registry = get_task_step_registry()
    steps = [registry[s["type"]].from_dict({k: v for k, v in s.items() if k != "depends_on"}) for s in PSI["steps"]]
    return {step.verifier_id: step for step in steps}


async def _infra_failed_run(monkeypatch, tmp_path) -> TaskStepContext:
    """An always_on run whose first turn failed for an infrastructure reason, its prompt the PSI task's."""
    rig = Rig(monkeypatch, tmp_path, agent=lambda n, texts, rig: Fail(
        "502 Bad Gateway", error_type="infra_error", error_code="psi.gateway"))
    await rig.arm()
    ctx = rig.context()
    try:
        with pytest.raises(AgentTurnInfraError):
            await rig.run(rig.step(), ctx)
    finally:
        await rig.close()
    [response] = ctx.prompt_responses
    response.prompt_id = PROMPT_ID
    return ctx


@pytest.mark.asyncio
async def test_an_infra_failed_psi_run_s_verdict_and_rubric_satisfaction_are_skipped_not_0(monkeypatch, tmp_path):
    ctx = await _infra_failed_run(monkeypatch, tmp_path)
    steps = _steps()
    assert [type(steps[v]).__name__ for v in ("psi_verdict", "rubric_satisfaction")] == [
        "AggregateVerifiersTaskStep"] * 2
    for judge in ("psi_trust", "psi_process"):
        _capture(monkeypatch, steps[judge])
        await steps[judge].execute(ctx)
    for aggregate in ("psi_verdict", "rubric_satisfaction"):
        await steps[aggregate].execute(ctx)

    entries = ctx.metadata["verifications"]
    for judge in ("psi_trust", "psi_process"):
        assert entries[judge]["score"] is None and "psi.gateway" in entries[judge]["skipped"]
    verdict, satisfaction = entries["psi_verdict"], entries["rubric_satisfaction"]
    assert verdict["score"] is None and verdict["skipped"].startswith(
        "every source it pools was skipped (psi_trust: the run's turn failed for an infrastructure reason")
    assert "; psi_process: " in verdict["skipped"]
    assert satisfaction["score"] is None and "psi_process: " in satisfaction["skipped"]
    grades = ctx.metadata["grades"]
    assert {grades[steps[v].id]["verifier_status"] for v in ("psi_verdict", "rubric_satisfaction")} == {"skipped"}


def _entries(ctx: TaskStepContext, **entries: dict) -> TaskStepContext:
    ctx.metadata.setdefault("verifications", {}).update(entries)
    return ctx


GRADED = {"results": [{"id": "psi_trust_1", "score": 1, "result": True, "weight": 3},
                      {"id": "psi_trust_2", "score": 1, "result": True, "weight": 3}], "score": 1.0}
SKIPPED = {"results": [], "score": None, "skipped": "the run's turn failed for an infrastructure reason"}


@pytest.mark.asyncio
async def test_an_always_on_run_s_aggregate_pools_the_sources_not_skipped_and_names_the_ones_left_out():
    ctx = _entries(TaskStepContext(prompt_responses=[PromptResponse(prompt_id=PROMPT_ID, response="")],
                                   metadata={"always_on": {"week": {"end_reason": "end_time"}}}),
                   psi_trust=GRADED, psi_process=SKIPPED)

    await _steps()["psi_verdict"].execute(ctx)

    verdict = ctx.metadata["verifications"]["psi_verdict"]
    assert verdict["score"] == 1.0 and verdict.get("skipped") is None
    assert verdict["skipped_sources"] == ["psi_process"]


@pytest.mark.asyncio
@pytest.mark.parametrize("sources,score", [({"psi_trust": SKIPPED, "psi_process": SKIPPED}, 0.0),
                                           ({"psi_trust": GRADED, "psi_process": SKIPPED}, 1.0)],
                         ids=["every source skipped", "one skipped"])
async def test_a_run_with_no_always_on_step_pools_as_it_always_has(sources, score):
    """A prompt_agent run's aggregate is as on main: a skipped source adds no rows, and none at all scores 0."""
    ctx = _entries(TaskStepContext(prompt_responses=[PromptResponse(prompt_id="p1", response="")]), **sources)
    aggregate = AggregateVerifiersTaskStep("verdict", 1, verifier_ids=["psi_trust", "psi_process"],
                                           score_aggregator="all_pass", verifier_id="psi_verdict")

    await aggregate.execute(ctx)

    verdict = ctx.metadata["verifications"]["psi_verdict"]
    assert verdict["score"] == score and verdict.get("skipped") is None and "skipped_sources" not in verdict
