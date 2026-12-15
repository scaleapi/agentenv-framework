"""The validator's modality probes start once the main agent's gated prompts end.

The probes and the protocol, skill and peer prompts all go to the main agent, which runs a few turns at a time. Fanned
out together, the audio and video probes held the turn slots and the skill and peer prompts timed out waiting.
"""

import pytest

from agent_env.a2a_agent.validator import MODALITY_PROBES
from agent_env.task_step.task_steps.deploy_agent import DeployAgentTaskStep
from agent_env.task_step.task_steps.prompt_agent import PromptAgentTaskStep
from tst.unit.a2a_agent.validator_snapshot_dag_test import _validation_steps, no_validation_env_write  # noqa: F401


@pytest.mark.asyncio
async def test_the_modality_probes_wait_for_the_main_agents_gated_prompts(monkeypatch):
    steps = await _validation_steps(monkeypatch)
    ids = [s.id for s in steps]
    main_prompts = [
        s for s in steps
        if isinstance(s, PromptAgentTaskStep) and s.agent_name == DeployAgentTaskStep.DEFAULT_AGENT_NAME
    ]
    probes = [s for s in main_prompts if s.id.endswith("-prompt-step")]
    gated = {s.id for s in main_prompts} - {s.id for s in probes}

    assert len(probes) == len(MODALITY_PROBES)
    assert {s for s in gated if s.endswith(("-protocol-prompt", "-skill-prompt", "-peer-prompt"))} == gated
    for probe in probes:
        assert gated <= {d.task_step_id for d in probe.depends_on}
        assert all(ids.index(g) < ids.index(probe.id) for g in gated)
