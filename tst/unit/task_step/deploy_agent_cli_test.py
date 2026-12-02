"""CLI-selected envs retain aggregate MCP with connection headers hiding CLI-backed services."""

import json
import logging
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import httpx
import pytest
from agentenv_protocol import MCP_TRANSPORT
from agentenv_protocol.computer.card import COMPUTER

from agent_env.a2a_agent.a2a_agent import A2AAgent, DeployedA2AAgent
from agent_env.a2a_agent import clock
from agent_env.artifact.artifacts.cli import CliArtifact
from agent_env.artifact.artifacts.docker_image import DockerImageArtifact
from agent_env.entity.refs import EntityKind, ref_sites
from agent_env.env.env import DeployedGatewayEnv, Env
from agent_env.env.envs.mcp_server import MCPServerEnv
from agent_env.env.envs.multi_env import MultiEnv
from agent_env.env.gateway.rest_proxy import rewrite_child_card
from agent_env.env.gateway.constants import EXT_CLI_INTERFACE_URI, GATEWAY_EXTENSIONS
from agent_env.providers.sandbox_providers import sandbox_provider
from agent_env.task import Task
from agent_env.task.lint import Severity, lint
from agent_env.task_step.context import TaskStepContext
from agent_env.task_step.task_steps.add_skills import _env_skills
from agent_env.task_step.task_steps.deploy_agent import DeployAgentTaskStep


def _server(name, cli=None):
    return MCPServerEnv(id=f"env-{name}", version=2, environment_name=name,
                        docker_image_artifact=DockerImageArtifact(id=f"image-{name}", image_name=f"{name}:1", description=name),
                        metadata={"cli_artifact": cli} if cli else {})


def _cli(name):
    return CliArtifact(id=f"cli-{name}", version=3, command_name=name, entrypoint=f"bin/{name}",
                       cli_files_id=f"files-{name}", cli_object_url=f"file:///cli-{name}")


def _child(name):
    card = {"name": name, "url": "/agentenv", "additionalInterfaces": [{"transport": MCP_TRANSPORT, "url": "/mcp"}]}
    child = rewrite_child_card(f"mcp-{name}", card, [])
    child["environment_name"] = name
    return child


_SKILL_CONFIG = {"uri": A2AAgent.EXT_SKILL_CONFIG, "params": {"endpoint": "/ext/skill-config"}}


def _deployment(env, *, gateway="https://gateway.test/proxy", children=None, step="env-deploy"):
    if children is None:
        children = [_child(s.environment_name) for s in env.mcp_server_envs] if isinstance(env, MultiEnv) else []
    card = {"name": "office", "additionalInterfaces": [{"transport": MCP_TRANSPORT, "url": "/mcp"}]}
    card["capabilities"] = {"extensions": GATEWAY_EXTENSIONS}
    if children:
        card["children_environments"] = children
    return DeployedGatewayEnv(env_id=env.id, env_version=env.version, gateway_url=gateway,
                              environment_card_url=f"{gateway}/.well-known/agent-env.json", environment_card=card,
                              sandbox_id="env-sandbox", sandbox_type="local", metadata={"deploy_step_id": step},
                              control_token="env-token")


@pytest.fixture
def wiring(monkeypatch):
    requests = []

    def handler(request):
        requests.append(request)
        return httpx.Response(200, json={"ok": True})

    real_client = httpx.AsyncClient
    monkeypatch.setattr(httpx, "AsyncClient", lambda **kw: real_client(transport=httpx.MockTransport(handler), **kw))
    card = {"capabilities": {"extensions": [{
        "uri": A2AAgent.EXT_MCP_CONFIG, "params": {"endpoint": "/ext/mcp-config", "methods": {
            "add": {"request": {"required": ["url"], "optional": ["name", "headers"]}}}}}, _SKILL_CONFIG]}}
    deployed = DeployedA2AAgent(agent_id="agent", agent_version=1, a2a_url="https://agent.test", sandbox_id="agent-sandbox",
                                agent_card=card, sandbox_type="local", instance_id="agent-instance", control_token="agent-token")
    agent = SimpleNamespace(metadata={}, deploy=AsyncMock(return_value=deployed), close=AsyncMock(),
                            model_base_url=lambda *a: None)
    monkeypatch.setattr(A2AAgent, "get", Mock(return_value=agent))
    real_install_cli = A2AAgent.install_cli
    installed = AsyncMock(side_effect=lambda agent, artifact, url, **kw: f"/usr/local/bin/{artifact.command_name}")
    skill = AsyncMock(wraps=A2AAgent.add_skill)
    follow = AsyncMock(return_value={"synced": True, "follower": "agent-solver"})
    monkeypatch.setattr(A2AAgent, "install_cli", installed)
    monkeypatch.setattr(A2AAgent, "add_skill", skill)
    monkeypatch.setattr(A2AAgent, "register_skill", AsyncMock(return_value={"ok": True}))
    monkeypatch.setattr(clock, "follow", follow)
    artifacts = {artifact.id: artifact for artifact in [_cli("mail"), _cli("notes")]}
    get_cli = Mock(side_effect=lambda artifact_id, version=None: artifacts[artifact_id])
    monkeypatch.setattr(CliArtifact, "get", get_cli)
    invoked = AsyncMock(return_value={"ok": True})
    monkeypatch.setattr(DeployedGatewayEnv, "invoke", invoked)

    async def deploy(env, *, selections=None, metadata=None, deployed_env=None, role=None, context=None, step_kwargs=None):
        envs = env if isinstance(env, list) else [env]
        by_id = {env.id: env for env in envs}
        monkeypatch.setattr(Env, "get", Mock(side_effect=lambda env_id, version=None: by_id[env_id]))
        if context is None:
            context = TaskStepContext(deployed_envs=[deployed_env] if deployed_env else [_deployment(env) for env in envs],
                                      metadata=metadata or {})
        step = DeployAgentTaskStep(id="deploy", version=None, a2a_agent_id="agent", agent_name="solver", role=role,
                                   env_ids=selections or [{"id": env.id, "interface": "cli"} for env in envs], **(step_kwargs or {}))
        return await step.execute(context)

    return SimpleNamespace(deploy=deploy, requests=requests, agent=agent, deployed=deployed, installed=installed,
                           skill=skill, get_cli=get_cli, follow=follow, invoke=invoked, artifacts=artifacts,
                           real_install_cli=real_install_cli)


def _bodies(wiring):
    return [json.loads(r.content) for r in wiring.requests if r.url.path == "/ext/mcp-config"]


@pytest.mark.asyncio
async def test_multi_hides_cli_children_installs_shared_and_own_clis_once_and_keeps_bindings(wiring, caplog):
    ref = {"id": "cli-mail", "version": 3}
    env = MultiEnv(id="office", version=4, mcp_server_envs=[_server("mail", ref), _server("calendar", ref), _server("notes")],
                   metadata={"cli_artifacts": [ref, {"id": "cli-notes", "version": 3}]})
    with caplog.at_level(logging.INFO):
        context = await wiring.deploy(env, role="executor")

    body, = _bodies(wiring)
    assert body == {"url": "https://gateway.test/proxy/mcp", "name": "office",
                    "headers": {"AgentEnv-Role": "executor", "AgentEnv-CLI-Services": "mail,calendar"}}
    wiring.invoke.assert_not_awaited()
    assert [call.args[1].id for call in wiring.installed.await_args_list] == ["cli-mail", "cli-notes"]
    assert {call.args[2] for call in wiring.installed.await_args_list} == {"https://gateway.test/proxy"}
    assert [call.args[1].name for call in wiring.skill.await_args_list] == ["mail-cli", "notes-cli"]
    assert context.metadata["installed_clis"] == {"solver": {
        "cli-mail": {"version": 3, "install_path": "/usr/local/bin/mail", "command_name": "mail"},
        "cli-notes": {"version": 3, "install_path": "/usr/local/bin/notes", "command_name": "notes"}}}
    assert all(call.kwargs == {"env_vars": {"AGENT_ENV_ROLE": "executor", "AGENT_ENV_VIA": "cli"}}
               for call in wiring.installed.await_args_list)
    assert context.metadata["env_interfaces"] == {"solver": {"office": {"mail": "cli", "calendar": "cli", "notes": "mcp"}}}
    assert context.deployed_agents[0].env_ids == ["office"]
    assert context.deployed_agents[0].env_bindings == {"office": "env-deploy"}
    assert any("notes has no CLI artifact; falling back to MCP" in message for message in caplog.messages)
    assert wiring.agent.deploy.await_args.kwargs["env_vars"]["AGENT_ENV_ROLE"] == "executor"
    assert wiring.get_cli.call_args_list[0].args == ("cli-mail", 3)


@pytest.mark.asyncio
@pytest.mark.parametrize("selection", ["office", {"id": "office", "interface": "mcp"}])
async def test_mcp_selection_retains_aggregate_registration_even_with_cli_metadata(wiring, selection):
    env = MultiEnv(id="office", version=4, mcp_server_envs=[_server("mail", {"id": "cli-mail", "version": 3})])
    context = await wiring.deploy(env, selections=[selection])
    assert _bodies(wiring) == [{"url": "https://gateway.test/proxy/mcp", "name": "office"}]
    assert context.metadata["env_interfaces"]["solver"]["office"] == {"mail": "mcp"}
    wiring.installed.assert_not_awaited()
    wiring.invoke.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize("multi", [False, True])
async def test_all_services_cli_keeps_gateway_tools_and_preinstalled_artifact_skip(wiring, multi):
    server = _server("mail", {"id": "cli-mail", "version": 3})
    env = MultiEnv(id="office", version=4, mcp_server_envs=[server]) if multi else server
    context = await wiring.deploy(env)
    body, = _bodies(wiring)
    assert body == {"url": "https://gateway.test/proxy/mcp", "name": "office",
                    "headers": {"AgentEnv-CLI-Services": "mail"}}
    wiring.invoke.assert_not_awaited()
    assert context.metadata["env_interfaces"]["solver"][env.id] == {"mail": "cli"}
    wiring.installed.assert_awaited_once()
    assert wiring.installed.await_args.kwargs == {"env_vars": {"AGENT_ENV_ROLE": "default", "AGENT_ENV_VIA": "cli"}}

    wiring.installed.reset_mock()
    wiring.skill.reset_mock()
    await wiring.deploy(env, metadata={"installed_clis": context.metadata["installed_clis"]})
    wiring.installed.assert_not_awaited()
    wiring.skill.assert_not_awaited()


@pytest.mark.asyncio
async def test_all_cli_services_are_listed_on_one_mcp_registration(wiring):
    ref = {"id": "cli-mail", "version": 3}
    env = MultiEnv(id="office", version=4,
                   mcp_server_envs=[_server(name, ref) for name in ["mail", "calendar", "drive", "sheets"]])
    await wiring.deploy(env, role="executor")
    assert _bodies(wiring) == [{"url": "https://gateway.test/proxy/mcp", "name": "office",
                               "headers": {"AgentEnv-Role": "executor", "AgentEnv-CLI-Services": "mail,calendar,drive,sheets"}}]
    wiring.installed.assert_awaited_once()
    wiring.invoke.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize("conflict", ["gateway", "command", "version"])
async def test_conflicting_cli_installs_are_refused_before_any_install(wiring, conflict):
    first = _server("mail", {"id": "cli-mail", "version": 3})
    second_ref = {"id": "cli-notes" if conflict == "command" else "cli-mail", "version": 2 if conflict == "version" else 3}
    second = _server("notes", second_ref)
    if conflict == "command":
        wiring.artifacts["cli-notes"].command_name = "mail"
    if conflict == "version":
        older = _cli("mail").model_copy(update={"version": 2})
        wiring.get_cli.side_effect = lambda artifact_id, version=None: older if version == 2 else wiring.artifacts[artifact_id]
    gateway = "https://other-gateway.test" if conflict == "gateway" else "https://gateway.test/proxy"
    context = TaskStepContext(deployed_envs=[_deployment(first), _deployment(second, gateway=gateway)])
    message = {"gateway": "CLI artifact 'cli-mail' is needed against different gateways",
               "command": "both install the command 'mail'",
               "version": "'cli-mail' is needed at versions 3 and 2"}[conflict]
    with pytest.raises(RuntimeError, match=message):
        await wiring.deploy([first, second], context=context)
    wiring.installed.assert_not_awaited()
    wiring.skill.assert_not_awaited()
    assert _bodies(wiring) == []
    assert context.deployed_agents == []
    assert "installed_clis" not in context.metadata
    wiring.agent.close.assert_awaited_once()


@pytest.mark.asyncio
async def test_two_selected_envs_share_one_cli_install_at_the_same_gateway(wiring):
    ref = {"id": "cli-mail", "version": 3}
    first, second = _server("mail", ref), _server("calendar", ref)
    context = await wiring.deploy([first, second])
    wiring.installed.assert_awaited_once()
    wiring.skill.assert_awaited_once()
    assert [body["headers"]["AgentEnv-CLI-Services"] for body in _bodies(wiring)] == ["mail", "calendar"]
    assert context.deployed_agents[0].env_ids == [first.id, second.id]


@pytest.mark.asyncio
@pytest.mark.parametrize("multi", [False, True])
async def test_missing_cli_falls_back_to_aggregate_mcp(wiring, caplog, multi):
    server = _server("mail")
    env = MultiEnv(id="office", version=4, mcp_server_envs=[server]) if multi else server
    with caplog.at_level(logging.INFO):
        context = await wiring.deploy(env)
    assert _bodies(wiring) == [{"url": "https://gateway.test/proxy/mcp", "name": "office"}]
    assert context.metadata["env_interfaces"]["solver"][env.id] == {"mail": "mcp"}
    assert any("falling back to MCP" in message for message in caplog.messages)
    wiring.installed.assert_not_awaited()


@pytest.mark.asyncio
async def test_multi_own_clis_install_alongside_mcp_fallback(wiring):
    env = MultiEnv(id="office", version=4, mcp_server_envs=[_server("mail")],
                   metadata={"cli_artifacts": [{"id": "cli-notes", "version": 3}]})
    await wiring.deploy(env)
    assert _bodies(wiring) == [{"url": "https://gateway.test/proxy/mcp", "name": "office"}]
    assert wiring.installed.await_args.args[1].id == "cli-notes"


@pytest.mark.asyncio
async def test_aggregate_mcp_keeps_browser_and_filters_only_cli_services(wiring):
    env = MultiEnv(id="office", version=4, mcp_server_envs=[_server("mail", {"id": "cli-mail", "version": 3}), _server("notes")])
    browser = rewrite_child_card("browser", {"name": "browser", "url": "/agentenv", "capabilities": {
        "extensions": [{"uri": COMPUTER}]}}, [])
    deployment = _deployment(env, children=[_child("mail"), _child("notes"), browser])
    context = await wiring.deploy(env, deployed_env=deployment)
    body, = _bodies(wiring)
    assert body["url"] == "https://gateway.test/proxy/mcp"
    assert context.metadata["env_interfaces"]["solver"]["office"] == {"mail": "cli", "notes": "mcp", "browser": "mcp"}
    assert body["headers"] == {"AgentEnv-CLI-Services": "mail"}
    wiring.invoke.assert_not_awaited()


@pytest.mark.asyncio
async def test_cli_and_mcp_registrations_keep_the_step_role(wiring):
    env = MultiEnv(id="office", version=4, mcp_server_envs=[_server("mail", {"id": "cli-mail", "version": 3}), _server("notes")])
    await wiring.deploy(env, role="executor")
    await wiring.deploy(env, role="executor")
    roles = [body["headers"]["AgentEnv-Role"] for body in _bodies(wiring)]
    assert roles == ["executor", "executor"]
    assert all(call.kwargs["env_vars"]["AGENT_ENV_ROLE"] == "executor" for call in wiring.installed.await_args_list)
    await wiring.deploy(env, selections=[env.id], role="executor")
    assert _bodies(wiring)[-1] == {"url": "https://gateway.test/proxy/mcp", "name": "office",
                                  "headers": {"AgentEnv-Role": "executor"}}
    wiring.invoke.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize("step_role,defaults,overrides,expected", [
    ("executor", {}, {}, "executor"),
    (None, {}, {}, "default"),
    ("executor", {}, {"AGENT_ENV_ROLE": "custom"}, "custom"),
    ("executor", {"AGENT_ENV_ROLE": "agent-default"}, {}, "executor"),
    (None, {"AGENT_ENV_ROLE": "agent-default"}, {}, "agent-default"),
    ("executor", {"AGENT_ENV_ROLE": "agent-default"}, {"AGENT_ENV_ROLE": "custom"}, "custom"),
])
async def test_cli_uses_real_role_and_cli_via(wiring, step_role, defaults, overrides, expected):
    env = MultiEnv(id="office", version=4, mcp_server_envs=[_server("mail", {"id": "cli-mail", "version": 3}), _server("notes")])
    wiring.agent.default_env_vars = defaults
    await wiring.deploy(env, role=step_role, step_kwargs={"env_vars": overrides})
    assert wiring.installed.await_args.kwargs["env_vars"] == {"AGENT_ENV_ROLE": expected, "AGENT_ENV_VIA": "cli"}
    expected_headers = {"AgentEnv-CLI-Services": "mail"}
    if step_role:
        expected_headers["AgentEnv-Role"] = step_role
    assert _bodies(wiring)[0]["headers"] == expected_headers
    wiring.invoke.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize("role,env_vars,expected", [
    ("executor", {}, "executor"),
    (None, {}, "default"),
    ("executor", {"AGENT_ENV_ROLE": "custom"}, "custom"),
])
async def test_cli_role_and_via_are_written_to_the_installed_env_file(wiring, monkeypatch, role, env_vars, expected):
    sandbox = SimpleNamespace(write_file_from_text=AsyncMock(), exec=AsyncMock())
    provider = SimpleNamespace(get_sandbox=AsyncMock(return_value=sandbox))
    monkeypatch.setattr(sandbox_provider, "build_sandbox_provider", lambda sandbox_type: provider)
    monkeypatch.setattr(CliArtifact, "get_cli_files", lambda artifact: SimpleNamespace(get_file_artifacts=lambda: {}))
    wiring.installed.side_effect = wiring.real_install_cli
    await wiring.deploy(_server("mail", {"id": "cli-mail", "version": 3}), role=role, step_kwargs={"env_vars": env_vars})
    sandbox.write_file_from_text.assert_awaited_once_with(
        f"AGENT_ENV_GATEWAY_URL=https://gateway.test/proxy\nAGENT_ENV_ROLE={expected}\nAGENT_ENV_VIA=cli\n",
        "/opt/cli/mail/bin/.env")


@pytest.mark.asyncio
async def test_gateway_without_cli_interface_support_fails_before_registration(wiring):
    env = MultiEnv(id="office", version=4, mcp_server_envs=[_server("mail", {"id": "cli-mail", "version": 3}), _server("notes")])
    deployment = _deployment(env)
    deployment.environment_card["capabilities"]["extensions"] = [
        ext for ext in GATEWAY_EXTENSIONS if ext["uri"] != EXT_CLI_INTERFACE_URI]
    with pytest.raises(RuntimeError, match="does not support CLI interfaces; deploy an updated gateway"):
        await wiring.deploy(env, deployed_env=deployment)
    assert _bodies(wiring) == []
    wiring.invoke.assert_not_awaited()
    wiring.installed.assert_not_awaited()
    wiring.agent.close.assert_awaited_once()


@pytest.mark.asyncio
@pytest.mark.parametrize("mixed", [False, True])
async def test_mcp_config_without_headers_cannot_expose_cli_services(wiring, mixed):
    wiring.deployed.agent_card["capabilities"]["extensions"][0]["params"]["methods"]["add"]["request"] = {"required": ["url"]}
    env = MultiEnv(id="office", version=4, mcp_server_envs=[_server("mail", {"id": "cli-mail", "version": 3})]
                   + ([_server("notes")] if mixed else []))
    with pytest.raises(RuntimeError, match="cannot carry MCP CLI-services headers"):
        await wiring.deploy(env)
    assert _bodies(wiring) == []
    wiring.invoke.assert_not_awaited()
    wiring.installed.assert_not_awaited()


@pytest.mark.asyncio
async def test_local_gateway_is_reachable_from_agent_and_timezone_uses_bound_clock(wiring):
    env = _server("mail", {"id": "cli-mail", "version": 3})
    configurations = [{"env_id": env.id, "deploy_step_id": "env-deploy", "env_get_time_url": "http://localhost:8080/time",
                       "timezone": "Asia/Kolkata", "agent_clock": True},
                      {"env_id": env.id, "deploy_step_id": "other-deploy", "env_get_time_url": "wrong",
                       "timezone": "America/Chicago"},
                      {"env_id": env.id, "deploy_step_id": "env-deploy", "virtual_seconds_per_real_second": 2}]
    context = await wiring.deploy(env, deployed_env=_deployment(env, gateway="http://localhost:8080"),
                                  metadata={"clock_configurations": configurations})
    assert wiring.installed.await_args.args[2] == "http://host.docker.internal:8080"
    assert wiring.installed.await_args.kwargs == {"env_vars": {"AGENT_ENV_ROLE": "default", "AGENT_ENV_VIA": "cli",
                                                             "AGENT_ENV_USER_TIMEZONE": "Asia/Kolkata"}}
    assert wiring.follow.await_args.args[0].env_ids == [env.id]
    assert wiring.follow.await_args.kwargs["timezone"] == "Asia/Kolkata"
    assert context.metadata[clock.FOLLOWING_KEY]


@pytest.mark.asyncio
async def test_cli_only_agent_needs_no_mcp_config_and_env_skills_stay_available(wiring, monkeypatch, caplog):
    wiring.deployed.agent_card = {"capabilities": {"extensions": [_SKILL_CONFIG]}}
    env = _server("mail", {"id": "cli-mail", "version": 3})
    deployment = _deployment(env)
    deployment.environment_card["capabilities"] = {"extensions": [{"uri": "urn:agentenv:skill/v1", "params": {
        "methods": {"get": {"endpoint": "/skill", "method": "GET"}}}}]}
    with caplog.at_level(logging.INFO):
        context = await wiring.deploy(env, deployed_env=deployment, role="executor")
    invoke = AsyncMock(return_value={"name": "office", "description": "Mail", "skill_md": "# Mail"})
    monkeypatch.setattr(DeployedGatewayEnv, "invoke", invoke)
    assert await _env_skills(context, context.deployed_agents[0], env.id) == [invoke.return_value]
    assert wiring.requests == []
    wiring.skill.assert_awaited_once()
    assert any("has no MCP configuration" in message for message in caplog.messages)
    assert wiring.installed.await_args.kwargs == {"env_vars": {"AGENT_ENV_ROLE": "executor", "AGENT_ENV_VIA": "cli"}}


@pytest.mark.asyncio
@pytest.mark.parametrize("shape", ["mixed", "no child CLIs", "only the multi env's own CLIs"])
async def test_a_cli_selection_with_fallback_services_requires_mcp_config(wiring, shape):
    wiring.deployed.agent_card = {"capabilities": {"extensions": [_SKILL_CONFIG]}}
    mail = _server("mail", {"id": "cli-mail", "version": 3} if shape == "mixed" else None)
    own = {"cli_artifacts": [{"id": "cli-notes", "version": 3}]} if shape == "only the multi env's own CLIs" else {}
    env = MultiEnv(id="office", version=4, mcp_server_envs=[mail, _server("notes")], metadata=own)
    with pytest.raises(RuntimeError, match="needs MCP configuration.*fallback services"):
        await wiring.deploy(env)
    assert _bodies(wiring) == []
    wiring.installed.assert_not_awaited()
    wiring.agent.close.assert_awaited_once()


@pytest.mark.asyncio
async def test_failed_cli_install_closes_agent_and_does_not_record_deployment(wiring):
    wiring.installed.side_effect = RuntimeError("installation failed")
    env = _server("mail", {"id": "cli-mail", "version": 3})
    with pytest.raises(RuntimeError, match="installation failed"):
        await wiring.deploy(env)
    wiring.agent.close.assert_awaited_once()
    wiring.skill.assert_not_awaited()


@pytest.mark.asyncio
async def test_cli_installs_after_snapshot_and_changelog_restore(wiring, monkeypatch):
    events = []

    async def snapshot(*args, **kwargs):
        events.append("snapshot")

    async def changelog(*args, **kwargs):
        events.append("changelog")

    async def install(agent, artifact, url, **kwargs):
        events.append("cli")
        return "/usr/local/bin/mail"

    monkeypatch.setattr(DeployAgentTaskStep, "_load_snapshot", snapshot)
    monkeypatch.setattr(DeployAgentTaskStep, "_apply_agent_changelog", changelog)
    wiring.installed.side_effect = install
    await wiring.deploy(_server("mail", {"id": "cli-mail", "version": 3}), step_kwargs={
        "agent_snapshot_files_artifact_id": "snapshot", "agent_changelog_object_url": "file:///changelog"})
    assert events == ["snapshot", "changelog", "cli"]


@pytest.mark.asyncio
@pytest.mark.parametrize("failure", ["second_cli", "changelog_setup"])
async def test_failed_setup_keeps_cli_records_unpublished_and_retry_reinstalls(wiring, monkeypatch, failure):
    env = MultiEnv(id="office", version=4, mcp_server_envs=[_server("mail", {"id": "cli-mail", "version": 3})],
                   metadata={"cli_artifacts": [{"id": "cli-notes", "version": 3}]} if failure == "second_cli" else {})
    context = TaskStepContext(deployed_envs=[_deployment(env)])
    configure = AsyncMock(side_effect=RuntimeError("setup failed") if failure == "changelog_setup" else None)
    monkeypatch.setattr(DeployAgentTaskStep, "_configure_agent_changelog", configure)
    if failure == "second_cli":
        wiring.installed.side_effect = ["/usr/local/bin/notes", RuntimeError("setup failed")]
    step_kwargs = {"enable_agent_changelog": True}
    with pytest.raises(RuntimeError, match="setup failed"):
        await wiring.deploy(env, context=context, step_kwargs=step_kwargs)
    assert "installed_clis" not in context.metadata
    assert "env_interfaces" not in context.metadata
    assert context.deployed_agents == []
    wiring.agent.close.assert_awaited_once()

    wiring.installed.reset_mock()
    wiring.skill.reset_mock()
    wiring.installed.side_effect = lambda agent, artifact, url, **kw: f"/usr/local/bin/{artifact.command_name}"
    configure.side_effect = None
    await wiring.deploy(env, context=context, step_kwargs=step_kwargs)
    expected = {"cli-mail", "cli-notes"} if failure == "second_cli" else {"cli-mail"}
    assert {call.args[1].id for call in wiring.installed.await_args_list} == expected
    assert wiring.skill.await_count == len(expected)
    assert set(context.metadata["installed_clis"]["solver"]) == expected


def test_env_selections_roundtrip_rewrite_and_lint_keep_strings_for_runtime_readers():
    selections = ["mail", {"id": "mail", "interface": "cli"}, {"id": "notes", "interface": "mcp"}]
    step = DeployAgentTaskStep(id="deploy", version=None, env_ids=selections)
    assert step.env_ids == ["mail", "mail", "notes"]
    data = DeployAgentTaskStep.from_dict(step.to_dict()).to_dict()
    assert data["env_ids"] == selections
    sites = [site for site in ref_sites(step.entity_refs, data) if site.ref.kind is EntityKind.ENV]
    assert [site.value for site in sites] == ["mail", "mail", "notes"]
    for site in sites:
        site.rewrite(f"@local/demo/{site.value}")
    rewritten = DeployAgentTaskStep.from_dict(data)
    assert rewritten.env_ids == ["@local/demo/mail", "@local/demo/mail", "@local/demo/notes"]
    assert rewritten.to_dict()["env_ids"][1] == {"id": "@local/demo/mail", "interface": "cli"}
    task = Task.from_dict({"id": "task", "steps": [data]})
    assert not [finding for finding in lint(task, [data]) if finding.severity is Severity.ERROR]


@pytest.mark.parametrize("entry", [{"id": "mail", "interface": "http"}, {"id": "mail"},
                                  {"id": "", "interface": "cli"}, {"env_id": "mail", "interface": "cli"}, 3])
def test_invalid_env_interface_is_refused(entry):
    with pytest.raises(ValueError, match="env_ids entries"):
        DeployAgentTaskStep(id="deploy", version=None, env_ids=[entry])
