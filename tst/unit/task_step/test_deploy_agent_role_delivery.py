"""deploy_agent delivers the step's role to the agent, or fails the step before any request reaches it; it never
records a role the agent did not get. Its selection of the agent's own tools goes the same way: refused before any
request by an agent whose agent-config doesn't take it or names no such tool."""

import ast
import dataclasses
import json
import logging
from pathlib import Path
from types import SimpleNamespace
from typing import Literal
from unittest.mock import AsyncMock, MagicMock, patch

import httpx
import pytest
from agentenv_protocol.a2a_agent import AgentConfig, BuiltinTools

from agent_env.a2a_agent.a2a_agent import A2AAgent, DeployedA2AAgent
from agent_env.env.env import DeployedGatewayEnv
from agent_env.env.gateway import AGENT_ENV_ROLE_HEADER, AGENT_ENV_ROLE_TOKEN_HEADER, role_token
from agent_env.task_step.context import TaskStepContext
from agent_env.task_step.task_steps import deploy_agent
from agent_env.task_step.task_steps.deploy_agent import DeployAgentTaskStep
from agent_env.task_step.task_steps.mcp_cli_builder.codegen import ROLE_ENV_VAR

_LOGGER = "agent_env.task_step.task_steps.deploy_agent"
_GATEWAY_MCP_URL = "https://gw.example/mcp"
_LIVE_MCP_URL = "https://ext.example/mcp"


def _mcp_config(add_request: dict) -> dict:
    return {
        "uri": A2AAgent.EXT_MCP_CONFIG,
        "params": {"endpoint": "/ext/mcp-config", "methods": {"add": {"method": "POST", "request": add_request}}},
    }


def _agent_config(supported: list[str]) -> dict:
    return {
        "uri": A2AAgent.EXT_AGENT_CONFIG,
        "params": {"endpoint": "/ext/agent-config", "methods": {"set": {"method": "POST", "request": {"supported": supported}}}},
    }


def _card(*extensions: dict) -> dict:
    return {"capabilities": {"extensions": list(extensions)}}


HEADERS_MCP = _mcp_config({"required": ["url"], "optional": ["headers", "name"]})  # as the protocol renders it
LEGACY_MCP = _mcp_config({"required": ["url"]})
ROLE_CONFIG = _agent_config(["name", "description", "role"])
ROLELESS_CONFIG = _agent_config(["name", "description"])


class _ToolConfig(AgentConfig):
    builtin_tools: BuiltinTools[Literal["Bash", "Read"]] | None = None


TOOLS_CONFIG = _agent_config(["name", "description", "builtin_tools"])
TOOLS_CONFIG["params"]["methods"]["set"]["request"]["schema"] = _ToolConfig.model_json_schema()


@pytest.mark.asyncio
async def test_every_request_to_the_agent_carries_its_control_token_and_the_record_keeps_it(wiring):
    context = await wiring.deploy(_card(HEADERS_MCP, ROLE_CONFIG), role="executor")

    assert {r.url.path for r in wiring.requests} == {"/ext/mcp-config", "/ext/agent-config"}
    assert {r.headers.get("agentenv-control-token") for r in wiring.requests} == {"tok"}
    assert not any("authorization" in r.headers for r in wiring.requests)
    assert context.deployed_agents[0].control_token == "tok"


@pytest.mark.asyncio
async def test_a_card_with_both_paths_gets_the_role_on_both_and_the_agent_records_its_envs(wiring, caplog):
    with caplog.at_level(logging.WARNING, logger=_LOGGER):
        context = await wiring.deploy(_card(HEADERS_MCP, ROLE_CONFIG), role="executor")

    assert wiring.bodies("/ext/mcp-config") == [
        {"url": _GATEWAY_MCP_URL, "headers": {AGENT_ENV_ROLE_HEADER: "executor"}, "name": "crm"}
    ]
    assert wiring.bodies("/ext/agent-config") == [{"name": "solver", "role": "executor"}]
    assert not [m for m in caplog.messages if "role" in m]
    assert [(a.role, a.env_ids) for a in context.deployed_agents] == [("executor", ["crm"])]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "card", [_card(HEADERS_MCP), _card(HEADERS_MCP, ROLELESS_CONFIG)], ids=["no-agent-config", "roleless-agent-config"]
)
async def test_a_header_only_card_gets_the_role_on_its_mcp_registration(wiring, card):
    context = await wiring.deploy(card, role="executor")

    assert wiring.bodies("/ext/mcp-config") == [
        {"url": _GATEWAY_MCP_URL, "headers": {AGENT_ENV_ROLE_HEADER: "executor"}, "name": "crm"}
    ]
    assert all("role" not in body for body in wiring.bodies("/ext/agent-config"))
    assert [a.role for a in context.deployed_agents] == ["executor"]


@pytest.mark.asyncio
async def test_a_config_only_card_gets_the_role_through_agent_config(wiring):
    context = await wiring.deploy(_card(LEGACY_MCP, ROLE_CONFIG), role="executor")

    assert wiring.bodies("/ext/mcp-config") == [{"url": _GATEWAY_MCP_URL}]
    assert wiring.bodies("/ext/agent-config") == [{"name": "solver", "role": "executor"}]
    assert [a.role for a in context.deployed_agents] == ["executor"]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "card",
    [_card(LEGACY_MCP, ROLELESS_CONFIG), _card(LEGACY_MCP), {}],
    ids=["legacy-mcp-and-roleless-config", "legacy-mcp-alone", "empty-card"],
)
async def test_a_card_with_neither_path_fails_before_any_request(wiring, card):
    with pytest.raises(RuntimeError, match="cannot carry role 'grader'"):
        await wiring.deploy(card, role="grader")

    assert wiring.requests == []
    assert wiring.agent.close.await_count == 1
    assert wiring.context.deployed_agents == []


@pytest.mark.asyncio
async def test_an_env_that_is_not_behind_a_gateway_gets_the_header_too(wiring):
    """deploy_agent does not judge what the env does with the role: a protocol server reads the header itself."""
    context = await wiring.deploy(_card(HEADERS_MCP), role="grader", env_ids=["ext"])

    assert wiring.bodies("/ext/mcp-config") == [{"url": _LIVE_MCP_URL, "headers": {AGENT_ENV_ROLE_HEADER: "grader"}}]
    assert wiring.bodies("/ext/agent-config") == []
    assert [a.role for a in context.deployed_agents] == ["grader"]


@pytest.mark.asyncio
async def test_the_header_lands_on_every_mcp_registration(wiring):
    context = await wiring.deploy(_card(HEADERS_MCP), role="alice@example.com", env_ids=["crm", "ext"])

    assert wiring.bodies("/ext/mcp-config") == [
        {"url": _GATEWAY_MCP_URL, "headers": {AGENT_ENV_ROLE_HEADER: "alice@example.com"}, "name": "crm"},
        {"url": _LIVE_MCP_URL, "headers": {AGENT_ENV_ROLE_HEADER: "alice@example.com"}},
    ]
    assert wiring.bodies("/ext/agent-config") == []
    assert [a.role for a in context.deployed_agents] == ["alice@example.com"]


@pytest.mark.asyncio
async def test_the_role_header_joins_the_sandbox_headers_without_touching_them(wiring, monkeypatch):
    sandbox_headers = {"Modal-Key": "k"}
    monkeypatch.setattr(deploy_agent, "sandbox_request_headers_for_url", lambda url: sandbox_headers)

    await wiring.deploy(_card(HEADERS_MCP), role="executor")

    assert wiring.bodies("/ext/mcp-config")[0]["headers"] == {"Modal-Key": "k", AGENT_ENV_ROLE_HEADER: "executor"}
    assert sandbox_headers == {"Modal-Key": "k"}


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "add_request, takes_headers",
    [
        ({"required": ["url"]}, False),
        ({"required": ["url"], "optional": None}, False),
        ({"required": ["url"], "optional": ["headers", "name"]}, True),
        ({"supported": ["url", "headers"]}, True),
        ({"required": ["url", "name"], "optional": ["headers"]}, True),
        ({"required": ["url", "name"]}, False),
    ],
    ids=["legacy", "optional-none", "protocol-rendered", "hand-written-supported", "name-required", "name-required-no-headers"],
)
async def test_the_card_decides_whether_the_registration_carries_the_role(wiring, add_request, takes_headers):
    await wiring.deploy(_card(_mcp_config(add_request), ROLE_CONFIG), role="executor")

    body = wiring.bodies("/ext/mcp-config")[0]
    assert body.get("headers", {}).get(AGENT_ENV_ROLE_HEADER) == ("executor" if takes_headers else None)


@pytest.mark.asyncio
async def test_no_role_leaves_every_request_as_before(wiring, caplog):
    with caplog.at_level(logging.WARNING, logger=_LOGGER):
        context = await wiring.deploy(_card(HEADERS_MCP, ROLE_CONFIG), role=None)

    assert wiring.bodies("/ext/mcp-config") == [{"url": _GATEWAY_MCP_URL, "name": "crm"}]
    assert wiring.bodies("/ext/agent-config") == [{"name": "solver"}]
    assert not [m for m in caplog.messages if "role" in m]
    assert wiring.env_vars is None
    assert [a.role for a in context.deployed_agents] == [None]


@pytest.mark.asyncio
async def test_an_empty_role_is_no_role(wiring):
    assert DeployAgentTaskStep(id="ag", version=None, role="").role is None
    assert DeployAgentTaskStep.from_dict({"id": "ag", "type": "deploy_agent", "version": 1, "role": ""}).role is None

    context = await wiring.deploy(_card(LEGACY_MCP), role="")

    assert wiring.bodies("/ext/mcp-config") == [{"url": _GATEWAY_MCP_URL}]
    assert wiring.env_vars is None
    assert [a.role for a in context.deployed_agents] == [None]


@pytest.mark.asyncio
async def test_the_role_is_also_the_generated_clis_role(wiring):
    await wiring.deploy(_card(HEADERS_MCP), role="executor")
    assert wiring.env_vars == {ROLE_ENV_VAR: "executor"}


@pytest.mark.asyncio
async def test_an_explicit_cli_role_env_var_is_kept(wiring):
    await wiring.deploy(_card(HEADERS_MCP), role="executor", env_vars={ROLE_ENV_VAR: "cli"})
    assert wiring.env_vars == {ROLE_ENV_VAR: "cli"}


@pytest.mark.asyncio
async def test_a_selection_of_the_agents_own_tools_is_sent_once_with_its_identity(wiring):
    context = await wiring.deploy(_card(HEADERS_MCP, TOOLS_CONFIG), role=None, builtin_tools={"disable": "*"})

    assert wiring.bodies("/ext/agent-config") == [{"name": "solver", "builtin_tools": {"disable": "*"}}]
    assert len(context.deployed_agents) == 1


@pytest.mark.asyncio
@pytest.mark.parametrize("card, refusal", [
    (_card(HEADERS_MCP, ROLE_CONFIG), "takes no 'builtin_tools'"),
    (_card(HEADERS_MCP), "takes no 'builtin_tools'"),
    (_card(HEADERS_MCP, TOOLS_CONFIG), "'Glob' is not one of"),
], ids=["config-without-it", "no-agent-config", "unknown-tool"])
async def test_a_selection_the_agent_cannot_take_fails_before_any_request(wiring, card, refusal):
    with pytest.raises(RuntimeError, match=refusal):
        await wiring.deploy(card, role=None, builtin_tools={"only": ["Read", "Glob"]})

    assert wiring.requests == []
    assert wiring.agent.close.await_count == 1


PEER_CONFIG = _agent_config(["name", "description", "peer_tools"])


@pytest.mark.asyncio
async def test_peer_tools_off_is_sent_once_with_its_identity_and_kept_on_the_card(wiring):
    context = await wiring.deploy(_card(HEADERS_MCP, PEER_CONFIG), role=None, peer_tools=False)

    assert wiring.bodies("/ext/agent-config") == [{"name": "solver", "peer_tools": False}]
    assert context.deployed_agents[0].a2a_card["peer_tools"] is False


@pytest.mark.asyncio
async def test_peer_tools_left_unset_sends_none(wiring):
    await wiring.deploy(_card(HEADERS_MCP, PEER_CONFIG), role=None)

    assert wiring.bodies("/ext/agent-config") == [{"name": "solver"}]


@pytest.mark.asyncio
@pytest.mark.parametrize("card", [_card(HEADERS_MCP, ROLE_CONFIG), _card(HEADERS_MCP)],
                         ids=["config-without-it", "no-agent-config"])
async def test_peer_tools_off_on_an_agent_that_cannot_take_it_fails_before_any_request(wiring, card):
    with pytest.raises(RuntimeError, match="takes no 'peer_tools'"):
        await wiring.deploy(card, role=None, peer_tools=False)

    assert wiring.requests == []
    assert wiring.agent.close.await_count == 1


@pytest.mark.asyncio
async def test_peer_tools_on_for_an_agent_that_cant_take_it_is_dropped_and_the_deploy_goes_on(wiring):
    # true is the default an agent already has, so it isn't checked against the card: negotiation leaves it out.
    context = await wiring.deploy(_card(HEADERS_MCP, ROLE_CONFIG), role=None, peer_tools=True)

    assert wiring.bodies("/ext/agent-config") == [{"name": "solver"}]
    assert "peer_tools" not in context.deployed_agents[0].a2a_card


def test_peer_tools_is_a_bool_and_round_trips():
    with pytest.raises(ValueError):
        DeployAgentTaskStep(id="ag", version=None, peer_tools="no")
    step = DeployAgentTaskStep(id="ag", version=None, peer_tools=False)
    assert DeployAgentTaskStep.from_dict({**step.to_dict(), "version": 1}).peer_tools is False
    assert DeployAgentTaskStep.from_dict({**DeployAgentTaskStep(id="ag", version=None).to_dict(),
                                          "version": 1}).peer_tools is None


WEB_CONFIG = _agent_config(["name", "description", "web_tools"])
TOOLS_AND_WEB_CONFIG = _agent_config(["name", "description", "builtin_tools", "web_tools"])
TOOLS_AND_WEB_CONFIG["params"]["methods"]["set"]["request"]["schema"] = _ToolConfig.model_json_schema()
ALLOWLIST = {"mode": "allowlist", "allow_hosts": ["models.example"]}


@pytest.mark.asyncio
async def test_web_tools_off_is_sent_once_with_its_identity_and_kept_on_the_card(wiring):
    context = await wiring.deploy(_card(HEADERS_MCP, WEB_CONFIG), role=None, web_tools=False)

    assert wiring.bodies("/ext/agent-config") == [{"name": "solver", "web_tools": False}]
    assert context.deployed_agents[0].a2a_card["web_tools"] is False
    assert A2AAgent.tool_settings(context.deployed_agents[0].a2a_card) == {"web_tools": False}


@pytest.mark.asyncio
async def test_web_tools_left_unset_sends_none(wiring):
    await wiring.deploy(_card(HEADERS_MCP, WEB_CONFIG), role=None)

    assert wiring.bodies("/ext/agent-config") == [{"name": "solver"}]


@pytest.mark.asyncio
@pytest.mark.parametrize("card", [_card(HEADERS_MCP, ROLE_CONFIG), _card(HEADERS_MCP)],
                         ids=["config-without-it", "no-agent-config"])
async def test_web_tools_off_on_an_agent_that_cannot_take_it_fails_before_any_request(wiring, card):
    with pytest.raises(RuntimeError, match="cannot have its web tools turned off"):
        await wiring.deploy(card, role=None, web_tools=False)

    assert wiring.requests == []
    assert wiring.agent.close.await_count == 1


@pytest.mark.asyncio
async def test_web_tools_on_for_an_agent_that_cant_take_it_is_dropped_and_the_deploy_goes_on(wiring):
    context = await wiring.deploy(_card(HEADERS_MCP, ROLE_CONFIG), role=None, web_tools=True)

    assert wiring.bodies("/ext/agent-config") == [{"name": "solver"}]
    assert "web_tools" not in context.deployed_agents[0].a2a_card


@pytest.mark.asyncio
async def test_a_network_policy_that_restricts_egress_turns_web_tools_off_when_the_step_leaves_them_unset(wiring):
    await wiring.deploy(_card(HEADERS_MCP, WEB_CONFIG), role=None, network_policy=ALLOWLIST)

    assert wiring.bodies("/ext/agent-config") == [{"name": "solver", "web_tools": False}]


@pytest.mark.asyncio
async def test_a_network_policy_that_restricts_egress_keeps_web_tools_the_step_turns_on(wiring):
    await wiring.deploy(_card(HEADERS_MCP, WEB_CONFIG), role=None, network_policy=ALLOWLIST, web_tools=True)

    assert wiring.bodies("/ext/agent-config") == [{"name": "solver", "web_tools": True}]


@pytest.mark.asyncio
async def test_a_network_policy_that_restricts_egress_deploys_an_agent_that_cant_turn_web_tools_off_with_a_warning(
        wiring, caplog):
    with caplog.at_level(logging.WARNING, logger=_LOGGER):
        await wiring.deploy(_card(HEADERS_MCP, ROLE_CONFIG), role=None, network_policy=ALLOWLIST)

    assert wiring.bodies("/ext/agent-config") == [{"name": "solver"}]
    assert any("keeps its own web tools" in m for m in caplog.messages)


@pytest.mark.asyncio
async def test_an_open_network_policy_leaves_web_tools_alone(wiring):
    await wiring.deploy(_card(HEADERS_MCP, WEB_CONFIG), role=None, network_policy={"mode": "allow_all"})

    assert wiring.bodies("/ext/agent-config") == [{"name": "solver"}]


@pytest.mark.asyncio
@pytest.mark.parametrize("step_policy, run_policy, sent", [
    (None, ALLOWLIST, {"name": "solver", "web_tools": False}),
    (ALLOWLIST, {"mode": "allow_all"}, {"name": "solver"}),
], ids=["run-restricts", "run-opens"])
async def test_the_runs_network_policy_override_decides_the_web_tools_default(wiring, step_policy, run_policy, sent):
    wiring.context.metadata["user_overrides"] = {"network_policy": run_policy}
    await wiring.deploy(_card(HEADERS_MCP, WEB_CONFIG), role=None, network_policy=step_policy)

    assert wiring.bodies("/ext/agent-config") == [sent]


@pytest.mark.asyncio
@pytest.mark.parametrize("selection, sent", [
    ({"disable": ["WebFetch", "WebSearch"]}, {"name": "solver", "web_tools": False}),
    ({"disable": ["Bash", "webfetch", "websearch"]},
     {"name": "solver", "builtin_tools": {"disable": ["Bash"]}, "web_tools": False}),
], ids=["only-web-tools", "with-a-tool-it-names"])
async def test_another_agents_web_tools_in_a_selection_turn_this_agents_web_tools_off(wiring, caplog, selection, sent):
    with caplog.at_level(logging.WARNING, logger=_LOGGER):
        await wiring.deploy(_card(HEADERS_MCP, TOOLS_AND_WEB_CONFIG), role=None, builtin_tools=selection)

    assert wiring.bodies("/ext/agent-config") == [sent]
    assert any("turning its own web tools off with web_tools instead" in m for m in caplog.messages)


@pytest.mark.asyncio
async def test_another_agents_web_tools_turn_web_tools_off_on_an_agent_without_builtin_tools(wiring):
    await wiring.deploy(_card(HEADERS_MCP, WEB_CONFIG), role=None, builtin_tools={"disable": ["WebFetch", "WebSearch"]})

    assert wiring.bodies("/ext/agent-config") == [{"name": "solver", "web_tools": False}]


@pytest.mark.asyncio
@pytest.mark.parametrize("card, selection, refusal", [
    (_card(HEADERS_MCP, TOOLS_AND_WEB_CONFIG), {"disable": ["Glob", "WebFetch"]}, "'Glob' is not one of"),
    (_card(HEADERS_MCP, TOOLS_CONFIG), {"disable": ["WebFetch", "WebSearch"]}, "cannot have its web tools turned off"),
], ids=["a-name-that-is-no-web-tool", "an-agent-that-cant-take-web-tools"])
async def test_a_selection_the_web_tools_route_cant_carry_fails_before_any_request(wiring, card, selection, refusal):
    with pytest.raises(RuntimeError, match=refusal):
        await wiring.deploy(card, role=None, builtin_tools=selection)

    assert wiring.requests == []


def test_web_tools_is_a_bool_and_round_trips():
    with pytest.raises(ValueError):
        DeployAgentTaskStep(id="ag", version=None, web_tools="no")
    step = DeployAgentTaskStep(id="ag", version=None, web_tools=False)
    assert DeployAgentTaskStep.from_dict({**step.to_dict(), "version": 1}).web_tools is False
    assert DeployAgentTaskStep.from_dict({**DeployAgentTaskStep(id="ag", version=None).to_dict(),
                                          "version": 1}).web_tools is None


def test_a_selection_takes_exactly_one_of_disable_and_only():
    for selection in ({}, {"disable": "*", "only": ["Read"]}, {"enable": ["Read"]}):
        with pytest.raises(ValueError):
            DeployAgentTaskStep(id="ag", version=None, builtin_tools=selection)
    step = DeployAgentTaskStep(id="ag", version=None, builtin_tools={"disable": ["Bash"]})
    assert DeployAgentTaskStep.from_dict({**step.to_dict(), "version": 1}).builtin_tools == {"disable": ["Bash"]}


class _Wiring:
    """One deploy_agent run: the requests the agent received, the agent double, and the step's context."""

    def __init__(self, monkeypatch):
        self.requests: list[httpx.Request] = []
        self.agent = MagicMock(metadata={})
        self.agent.close = AsyncMock()
        self.context = TaskStepContext(deployed_envs=[_gateway_env()])
        real_client = httpx.AsyncClient
        monkeypatch.setattr(
            httpx, "AsyncClient", lambda **kw: real_client(transport=httpx.MockTransport(self._handle), **kw)
        )

    def _handle(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        return httpx.Response(200, json={"ok": True})

    async def deploy(self, card: dict, *, role: str | None, env_ids=("crm",), **step_kwargs) -> TaskStepContext:
        self.agent.deploy = AsyncMock(return_value=DeployedA2AAgent(
            agent_id="solver", agent_version=1, a2a_url="https://agent.example", sandbox_id="sb", agent_card=card,
            control_token="tok",
        ))
        step = DeployAgentTaskStep(
            id="ag", version=None, env_ids=list(env_ids), agent_name="solver", role=role, **step_kwargs
        )
        with (
            patch.object(A2AAgent, "get", return_value=self.agent),
            patch.object(deploy_agent.Env, "get", return_value=SimpleNamespace(mcp_url=_LIVE_MCP_URL)),
            patch("agent_env.task_step.task_steps.deploy_agent.get_config") as get_config,
        ):
            get_config.return_value.get_model_for_role.return_value = None
            return await step.execute(self.context)

    def bodies(self, path: str) -> list[dict]:
        return [json.loads(r.content) for r in self.requests if r.url.path == path]

    @property
    def env_vars(self) -> dict | None:
        return self.agent.deploy.await_args.kwargs["env_vars"]


@pytest.fixture
def wiring(monkeypatch) -> _Wiring:
    return _Wiring(monkeypatch)


def _gateway_env() -> DeployedGatewayEnv:
    return DeployedGatewayEnv(
        env_id="crm", env_version=1, gateway_url="https://gw.example", mcp_url=_GATEWAY_MCP_URL, sandbox_id="sb-1", environment_card_url="https://gw.example/.well-known/agent-env.json",
        environment_card={"name": "crm"},
    )


@pytest.mark.asyncio
async def test_an_env_that_requires_role_tokens_gets_the_roles_token_on_the_registration_beside_the_role(wiring):
    wiring.context.deployed_envs[0].control_token = "env-tok"
    wiring.context.deployed_envs[0].require_role_tokens = True

    await wiring.deploy(_card(HEADERS_MCP, ROLE_CONFIG), role="executor")

    assert wiring.bodies("/ext/mcp-config")[0]["headers"] == {
        AGENT_ENV_ROLE_HEADER: "executor", AGENT_ENV_ROLE_TOKEN_HEADER: role_token("env-tok", "executor")}
    assert "env-tok" not in json.dumps(wiring.bodies("/ext/mcp-config") + wiring.bodies("/ext/agent-config"))


@pytest.mark.asyncio
async def test_a_role_is_refused_before_any_request_when_its_token_cannot_reach_an_env_that_requires_it(wiring):
    wiring.context.deployed_envs[0].control_token = "env-tok"
    wiring.context.deployed_envs[0].require_role_tokens = True

    with pytest.raises(RuntimeError, match="requires role tokens"):
        await wiring.deploy(_card(LEGACY_MCP, ROLE_CONFIG), role="executor")

    assert wiring.requests == []


def test_a_deployed_gateway_env_gives_a_roles_token_only_when_it_requires_role_tokens():
    record = _gateway_env()
    record.control_token = "env-tok"
    assert record.role_headers("executor") == {AGENT_ENV_ROLE_HEADER: "executor"}
    assert DeployedGatewayEnv.from_dict(dataclasses.asdict(record)).require_role_tokens is False

    record.require_role_tokens = True
    restored = DeployedGatewayEnv.from_dict(dataclasses.asdict(record))
    assert restored.role_headers("executor") == {
        AGENT_ENV_ROLE_HEADER: "executor", AGENT_ENV_ROLE_TOKEN_HEADER: role_token("env-tok", "executor")}


def test_the_rewrite_takes_exactly_the_web_tools_the_agents_name_as_their_own():
    names: set[str] = set()
    for path in (Path(deploy_agent.__file__).parents[2] / "agents" / "agents").glob("*/*.py"):
        for node in ast.parse(path.read_text()).body:
            if isinstance(node, ast.Assign) and any(getattr(t, "id", None) == "_WEB_TOOLS" for t in node.targets):
                value = node.value.args[0] if isinstance(node.value, ast.Call) else node.value
                names |= set(ast.literal_eval(value))

    assert names == deploy_agent._OTHER_AGENTS_WEB_TOOLS
