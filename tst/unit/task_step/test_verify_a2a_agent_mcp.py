from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest

from agent_env.a2a_agent import A2AAgent, protocol
from agent_env.env.env import DeployedGatewayEnv
from agent_env.task_step.context import TaskStepContext
from agent_env.task_step.task_steps.a2a_agent_validator import verify_a2a_agent_mcp
from agent_env.task_step.task_steps.a2a_agent_validator.verify_a2a_agent_mcp import (
    VerifyA2AAgentMCPStep,
)


@pytest.mark.asyncio
async def test_mcp_verifier_recognizes_typed_usage_telemetry(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    response = MagicMock()
    response.json.return_value = {"result": {"id": "task-1"}}

    client = AsyncMock()
    client.__aenter__.return_value = client
    client.post.return_value = response
    monkeypatch.setattr(verify_a2a_agent_mcp.httpx, "AsyncClient", lambda: client)

    agent = MagicMock()
    agent.metadata = {}
    monkeypatch.setattr(A2AAgent, "get", lambda *_args, **_kwargs: agent)

    step = VerifyA2AAgentMCPStep(
        id="verify-mcp",
        version=None,
        a2a_agent_id="agent-1",
    )
    monkeypatch.setattr(
        step,
        "_poll_task",
        AsyncMock(
            return_value={
                "status": {
                    "state": "completed",
                    "message": {
                        "parts": [
                            {"kind": "text", "text": "done"},
                            {
                                "kind": "data",
                                "data": {"usage": {"tool_call_count": 1}},
                            },
                        ]
                    },
                }
            }
        ),
    )
    monkeypatch.setattr(step, "_count_tool_calls", AsyncMock(return_value=1))
    context = TaskStepContext(
        deployed_agents=[
            SimpleNamespace(a2a_url="http://agent", api_url="", a2a_card={})
        ],
        deployed_envs=[DeployedGatewayEnv(env_id="env-1", env_version=1, gateway_url="https://gw.example", sandbox_id="sandbox-1")],
    )

    result = await step.execute(context)

    assert result.metadata["verifications"]["a2a_agent_mcp"] == {
        "passed": True,
        "tools_invoked": 1,
        "task_status": "completed",
        "task_id": "task-1",
        "agent_response": "done",
    }
    metadata = agent.update_metadata.call_args.args[0]
    assert metadata["validated_data_extensions"]["tool_call_count"] == {
        "supported": True
    }


@pytest.mark.asyncio
async def test_mcp_verifier_needs_a_gateway_before_it_prompts_the_agent() -> None:
    """It counts tool calls in the gateway's trajectory, so an env without one is refused before the agent runs."""
    step = VerifyA2AAgentMCPStep(id="verify-mcp", version=None, a2a_agent_id="agent-1")
    context = TaskStepContext(deployed_agents=[SimpleNamespace(a2a_url="http://agent", api_url="", a2a_card={})],
                              deployed_envs=[SimpleNamespace(env_id="env-1", sandbox_id="srv")])

    from agent_env.env.env import EnvNeedsGateway

    with pytest.raises(EnvNeedsGateway, match="verify_a2a_agent_mcp needs a gateway; env 'env-1' was deployed without one"):
        await step.execute(context)


@pytest.mark.asyncio
async def test_mcp_verifier_sends_the_solver_model_before_its_prompt(monkeypatch: pytest.MonkeyPatch) -> None:
    """Its prompt names no model, so an agent with none of its own is sent the run's, not left to a prompt step's."""
    sent: list[tuple] = []
    response = MagicMock()
    response.json.return_value = {"result": {"id": "task-1"}}

    async def post(url: str, json: dict, timeout: int) -> MagicMock:
        sent.append(("prompt", url, json["method"]))
        return response

    async def post_agent_config(url: str, payload: dict, timeout_seconds: int = 60, *, headers=None) -> None:
        sent.append(("config", url, payload, headers))

    client = AsyncMock()
    client.__aenter__.return_value = client
    client.post.side_effect = post
    monkeypatch.setattr(verify_a2a_agent_mcp.httpx, "AsyncClient", lambda: client)
    monkeypatch.setattr(protocol, "post_agent_config", post_agent_config)
    agent = MagicMock()
    agent.metadata = {}
    monkeypatch.setattr(A2AAgent, "get", lambda *_args, **_kwargs: agent)
    step = VerifyA2AAgentMCPStep(id="verify-mcp", version=None, a2a_agent_id="agent-1")
    monkeypatch.setattr(step, "_poll_task", AsyncMock(return_value={"status": {"state": "completed", "message": {
        "parts": [{"kind": "text", "text": "done"}]}}}))
    monkeypatch.setattr(step, "_count_tool_calls", AsyncMock(return_value=1))
    card = {"capabilities": {"extensions": [{"uri": A2AAgent.EXT_AGENT_CONFIG, "params": {
        "endpoint": "/ext/agent-config", "methods": {"set": {"request": {"supported": ["model", "timeout_seconds"]}}}}}]}}
    deployed = SimpleNamespace(a2a_url="http://agent", api_url="", a2a_card=card, control_headers={"AgentEnv-Control": "t"})
    context = TaskStepContext(
        deployed_agents=[deployed], default_agent_model="solver-model",
        deployed_envs=[DeployedGatewayEnv(env_id="env-1", env_version=1, gateway_url="https://gw.example",
                                          sandbox_id="sandbox-1")],
    )

    result = await step.execute(context)

    assert sent == [("config", "http://agent/ext/agent-config", {"model": "solver-model"}, {"AgentEnv-Control": "t"}),
                    ("prompt", "http://agent/a2a", "message/send")]
    assert result.metadata["verifications"]["a2a_agent_mcp"]["passed"] is True
