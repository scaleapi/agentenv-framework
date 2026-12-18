"""A run whose servers armed and fired faults keeps each advertising server's fault log in its context once the agent
finishes, beside server_config_changes. Against stub servers built with the protocol SDK the way a server opts into a
fault mixin (by inheriting it), fronted by the real gateway's composed card, with an SDK agent served in process."""

from __future__ import annotations

import asyncio
import contextlib
import dataclasses
import json
from types import SimpleNamespace
from typing import Any
from unittest.mock import ANY, patch

import httpx
import pytest
from agentenv_protocol.a2a_agent import AgentEnvAgent, AgentIdentity, TaskRequest, TaskResult, a2a_agent
from agentenv_protocol.agent_env_environment import AgentEnvEnvironment, environment_card, extension, tool
from agentenv_protocol.types import CONTROL_TOKEN_ENV

from agent_env.config import configure
from agent_env.env.env import DeployedGatewayEnv, DeployedSandboxEnv
from agent_env.env.gateway.constants import WELL_KNOWN_PATH
from agent_env.env.gateway.gateway import Gateway
from agent_env.env.legacy_protocol import BackingServer, card_servers
from agent_env.store.object_store import LocalFilesystemObjectStore
from agent_env.task_step.context import TaskStepContext
from agent_env.task_step.task_steps import server_fault_logs as sfl
from agent_env.task_step.task_steps.apply_server_config import ApplyServerConfigStep
from agent_env.task_step.task_steps.prompt_agent import PromptAgentTaskStep
from agent_env.task_step.task_steps.server_fault_logs import (
    GET_FAULT_LOG_URI,
    capture_server_fault_logs,
    load_server_fault_logs,
)
from tst.unit.task_step.prompt_agent_rig import AGENT_URL, card_of, deployed, quiet_conversations, route_clients

SET_ERRORS_URI = "urn:agentenv:set-errors/v1"
ENV_URL = "http://env.test"
FAULT_LOG_PATH = "/agentenv/ext/get_fault_log"


class ForcedErrorsMixin:
    """Fails a tool armed over set-errors/v1, as a server image from before the fault log does."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        self.armed: set[str] = set()
        super().__init__(*args, **kwargs)

    @extension(uri=SET_ERRORS_URI)
    async def set_errors(self, tool_name: str, error_type: str = "server_error") -> dict:
        self.armed.add(tool_name)
        return {"ok": True, "tool_name": tool_name, "error_type": error_type}

    def admit(self, tool_name: str) -> None:
        if tool_name in self.armed:
            self.fired(tool_name)
            raise RuntimeError(f"forced {tool_name} error")

    def fired(self, tool_name: str) -> None:
        pass


class FaultLogMixin:
    """Logs each fault the server fires, read over get-fault-log/v1, as a fault mixin that inherits it does."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        self.entries: list[dict] = []
        self.dropped = 0
        self.log: Any = None
        super().__init__(*args, **kwargs)

    def fired(self, tool_name: str) -> None:
        self.entries.append({"seq": len(self.entries) + 1, "kind": "error", "tool": tool_name,
                             "rule": {"tool_name": tool_name}})
        super().fired(tool_name)

    @extension(uri=GET_FAULT_LOG_URI, method="GET")
    async def get_fault_log(self) -> Any:
        if callable(self.log):
            return await self.log()
        return self.log if self.log is not None else {"entries": list(self.entries), "dropped": self.dropped}


def server(name: str, *mixins: type) -> AgentEnvEnvironment:
    @environment_card(name=name)
    class Server(*mixins, AgentEnvEnvironment):
        @tool(name="{environment_name}_send")
        async def send(self, text: str) -> dict:
            """Send a message."""
            self.admit(f"{name}_send")
            return {"sent": text}

    return Server()


class Env(httpx.AsyncBaseTransport):
    """Servers behind one gateway at ``ENV_URL``, each at its key: the run's record keeps the gateway's card composed
    over theirs, and each request under ``/svc/<key>/`` reaches that server's own app."""

    def __init__(self, monkeypatch: pytest.MonkeyPatch, tmp_path: Any, servers: dict[str, AgentEnvEnvironment],
                 calls: tuple[str, ...] = (), agent_fails: bool = False) -> None:
        self.servers = servers
        self.apps = {key: httpx.ASGITransport(app=s.create_app().streamable_http_app()) for key, s in servers.items()}
        self.store = LocalFilesystemObjectStore(str(tmp_path))
        configure(object_store=self.store)
        quiet_conversations(monkeypatch)
        self.agent = httpx.ASGITransport(app=self._agent_app(calls, agent_fails))
        self.requests: list[str] = []
        self.gateways: dict[str, dict[str, httpx.AsyncBaseTransport]] = {}
        route_clients(monkeypatch, self)
        monkeypatch.setattr("agent_env.env.env.Env.get", lambda *args, **kwargs: object())

    def _agent_app(self, calls: tuple[str, ...], fails: bool) -> Any:
        servers = {s.mounted_card().name: s for s in self.servers.values()}

        @a2a_agent(identity=AgentIdentity(name="solver", description="test", version="1"))
        class Agent(AgentEnvAgent):
            async def run(self, request: TaskRequest) -> TaskResult:
                for name in calls:
                    with contextlib.suppress(Exception):
                        await servers[name].mcp.call_tool(f"{name}_send", {"text": "hi"})
                if fails:
                    raise RuntimeError("agent crashed")
                return TaskResult.text("done")

        self.agent_app = Agent().create_app()
        return self.agent_app

    async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
        if request.url.host == httpx.URL(AGENT_URL).host:
            return await self.agent.handle_async_request(request)
        if request.url.host in self.apps:
            return await self.apps[request.url.host].handle_async_request(request)
        self.requests.append(f"{request.method} {request.url.path}")
        apps = self.gateways.get(request.url.host, self.apps)
        key, _, rest = request.url.path.removeprefix("/svc/").partition("/")
        if not request.url.path.startswith("/svc/") or key not in apps:
            return httpx.Response(404, request=request)
        forwarded = httpx.Request(request.method, request.url.copy_with(path=f"/{rest}"), headers=request.headers,
                                  content=await request.aread())
        return await apps[key].handle_async_request(forwarded)

    async def context(self, **metadata: Any) -> TaskStepContext:
        return TaskStepContext(instance_id="ti-1", deployed_envs=[await self.record("env-x", self.servers)],
                               metadata=metadata)

    async def record(self, env_id: str, keys: Any) -> DeployedGatewayEnv:
        """A deployed env whose gateway fronts the servers at ``keys``."""
        gateway = Gateway(host="127.0.0.1", port=0, server_name="env1234", internal_mcp_servers=[],
                          rest_proxy_urls={key: f"http://{key}:18765" for key in keys})
        card = json.loads((await gateway._serve_env_card()).body)
        return DeployedGatewayEnv(env_id=env_id, env_version=1, gateway_url="http://gw:18765", mcp_url="",
                                  sandbox_id="sb-env", environment_card_url=f"{ENV_URL}{WELL_KNOWN_PATH}",
                                  environment_card=card)

    def fault_log_reads(self) -> list[str]:
        return [r for r in self.requests if r.endswith(FAULT_LOG_PATH)]


def arm(*tools: str) -> ApplyServerConfigStep:
    return ApplyServerConfigStep(id="arm", version=None, env_id="env-x", directives=[
        {"service": name.removesuffix("_send"), "uri": SET_ERRORS_URI, "args": {"tool_name": name}} for name in tools])


def prompt() -> PromptAgentTaskStep:
    return PromptAgentTaskStep(id="solve", version=None, prompt="go", agent_name="solver", poll_interval_seconds=0)


async def run(env: Env, context: TaskStepContext, *steps: Any) -> TaskStepContext:
    context.deployed_agents.append(deployed(card_of(env.agent_app)))
    for step in steps:
        context = await step.execute(context)
    return context


def mail_chat_docs() -> dict[str, AgentEnvEnvironment]:
    return {"mcp-mail": server("mail", FaultLogMixin, ForcedErrorsMixin),
            "mcp-chat": server("chat", FaultLogMixin, ForcedErrorsMixin),
            "mcp-docs": server("docs", ForcedErrorsMixin)}


@pytest.mark.asyncio
async def test_a_run_whose_servers_fired_faults_keeps_every_advertising_servers_log_beside_its_config_changes(
        monkeypatch, tmp_path):
    env = Env(monkeypatch, tmp_path, mail_chat_docs(), calls=("mail", "chat", "docs"))

    context = await run(env, await env.context(), arm("mail_send", "docs_send"), prompt())

    assert [(c["service"], c["args"]["tool_name"]) for c in context.metadata["server_config_changes"]] == [
        ("mail", "mail_send"), ("docs", "docs_send")]
    assert context.metadata["server_fault_logs"] == {"env-x": {
        "captured_at_utc": ANY, "capture_step_id": "solve", "object_url": ANY, "not_advertised": ["docs"],
        "services": {"mail": {"entry_count": 1, "dropped": 0}, "chat": {"entry_count": 0, "dropped": 0}}}}
    assert load_server_fault_logs(context, "env-x") == {
        "mail": {"entries": [{"seq": 1, "kind": "error", "tool": "mail_send", "rule": {"tool_name": "mail_send"}}],
                 "dropped": 0, "complete": True},
        "chat": {"entries": [], "dropped": 0, "complete": True}}
    assert env.fault_log_reads() == [f"GET /svc/mcp-mail{FAULT_LOG_PATH}", f"GET /svc/mcp-chat{FAULT_LOG_PATH}"]


@pytest.mark.asyncio
async def test_a_run_that_configured_no_server_reads_no_fault_log(monkeypatch, tmp_path):
    env = Env(monkeypatch, tmp_path, mail_chat_docs(), calls=("mail",))

    context = await run(env, await env.context(), prompt())

    assert "server_fault_logs" not in context.metadata
    assert [r for r in env.requests if r.startswith("GET /svc/")] == []
    with pytest.raises(LookupError, match="no server fault logs were captured for env 'env-x'"):
        load_server_fault_logs(context, "env-x")


@pytest.mark.asyncio
async def test_an_env_the_run_deployed_but_did_not_configure_has_no_fault_log_read(monkeypatch, tmp_path):
    servers = {**mail_chat_docs(), "mcp-notes": server("notes", FaultLogMixin, ForcedErrorsMixin)}
    env = Env(monkeypatch, tmp_path, servers)
    deployed_envs = [await env.record("env-x", ["mcp-mail", "mcp-chat", "mcp-docs"]),
                     await env.record("env-y", ["mcp-notes"])]
    context = TaskStepContext(instance_id="ti-1", deployed_envs=deployed_envs,
                              metadata={"server_config_changes": [{"env_id": "env-x", "service": "mail"}]})

    await capture_server_fault_logs(context, "solve")

    assert list(context.metadata["server_fault_logs"]) == ["env-x"]
    assert [r for r in env.requests if "/svc/mcp-notes/" in r] == []


@pytest.mark.asyncio
async def test_a_server_the_env_names_but_its_card_does_not_list_is_not_advertised_and_not_read(monkeypatch, tmp_path):
    env = Env(monkeypatch, tmp_path, mail_chat_docs())
    definition = SimpleNamespace(mcp_server_envs=[SimpleNamespace(environment_name="legacy")], website_envs=[])
    monkeypatch.setattr("agent_env.env.env.Env.get", lambda *args, **kwargs: definition)
    context = await env.context(server_config_changes=[{"env_id": "env-x", "service": "mail"}])

    await capture_server_fault_logs(context, "solve")

    entry = context.metadata["server_fault_logs"]["env-x"]
    assert entry["not_advertised"] == ["docs", "legacy"]
    assert set(entry["services"]) == {"mail", "chat"}
    assert [r for r in env.requests if "legacy" in r] == []


@pytest.mark.asyncio
async def test_a_trigger_the_run_registered_on_an_env_has_its_fault_logs_read(monkeypatch, tmp_path):
    env = Env(monkeypatch, tmp_path, mail_chat_docs())
    context = await env.context(env_trigger_registrations=[{"env_id": "env-x", "trigger_id": "t-1"}])

    await capture_server_fault_logs(context, "solve")

    assert context.metadata["server_fault_logs"]["env-x"]["services"] == {
        "mail": {"entry_count": 0, "dropped": 0}, "chat": {"entry_count": 0, "dropped": 0}}


@pytest.mark.asyncio
async def test_a_log_that_dropped_entries_is_read_as_incomplete(monkeypatch, tmp_path):
    servers = mail_chat_docs()
    servers["mcp-mail"].dropped = 7
    env = Env(monkeypatch, tmp_path, servers, calls=("mail",))

    context = await run(env, await env.context(), arm("mail_send"), prompt())

    assert context.metadata["server_fault_logs"]["env-x"]["services"]["mail"] == {"entry_count": 1, "dropped": 7}
    assert load_server_fault_logs(context, "env-x")["mail"]["complete"] is False


@pytest.mark.asyncio
@pytest.mark.parametrize(("log", "error"), [
    ({"entries": "x", "dropped": 0}, "malformed fault log: "),
    ({"entries": [], "dropped": True}, "malformed fault log: "),
    ({"entries": [], "dropped": -1}, "malformed fault log: "),
    ({"entries": []}, "malformed fault log: "),
    ([], "malformed fault log: "),
], ids=["entries-not-a-list", "dropped-a-bool", "dropped-negative", "dropped-missing", "not-an-object"])
async def test_a_malformed_log_is_recorded_as_that_servers_error_and_the_others_are_still_read(
        monkeypatch, tmp_path, log, error):
    servers = mail_chat_docs()
    servers["mcp-mail"].log = log
    env = Env(monkeypatch, tmp_path, servers, calls=("mail",))

    context = await run(env, await env.context(), arm("mail_send"), prompt())

    services = context.metadata["server_fault_logs"]["env-x"]["services"]
    assert services["mail"]["error"].startswith(error)
    assert services["chat"] == {"entry_count": 0, "dropped": 0}
    assert load_server_fault_logs(context, "env-x")["mail"] == services["mail"]


@pytest.mark.asyncio
async def test_a_server_whose_log_route_fails_is_recorded_as_that_servers_error(monkeypatch, tmp_path):
    servers = mail_chat_docs()

    async def fails() -> dict:
        raise RuntimeError("log store down")

    servers["mcp-mail"].log = fails
    env = Env(monkeypatch, tmp_path, servers)

    context = await run(env, await env.context(), arm("mail_send"), prompt())

    services = context.metadata["server_fault_logs"]["env-x"]["services"]
    assert services["mail"] == {"error": "ExtensionCallError: 500 extension_failed: log store down"}
    assert services["chat"] == {"entry_count": 0, "dropped": 0}


@pytest.mark.asyncio
async def test_a_server_whose_read_times_out_is_recorded_so_and_the_run_still_passes(monkeypatch, tmp_path):
    servers = mail_chat_docs()
    release = asyncio.Event()

    async def hangs() -> dict:
        await release.wait()
        return {"entries": [], "dropped": 0}

    servers["mcp-mail"].log = hangs
    monkeypatch.setattr(sfl, "READ_TIMEOUT_SECONDS", 0.2)
    env = Env(monkeypatch, tmp_path, servers)

    context = await run(env, await env.context(), arm("mail_send"), prompt())
    release.set()

    assert context.prompt_responses[-1].response == "done"
    services = context.metadata["server_fault_logs"]["env-x"]["services"]
    assert services["mail"] == {"error": "read timed out after 0.2s"}
    assert services["chat"] == {"entry_count": 0, "dropped": 0}


@pytest.mark.asyncio
async def test_a_capture_past_its_budget_records_the_env_as_failed_and_reads_back_as_no_log(monkeypatch, tmp_path):
    servers = mail_chat_docs()
    release = asyncio.Event()

    async def hangs() -> dict:
        await release.wait()
        return {"entries": [], "dropped": 0}

    servers["mcp-mail"].log = hangs
    monkeypatch.setattr(sfl, "CAPTURE_BUDGET_SECONDS", 0.2)
    env = Env(monkeypatch, tmp_path, servers)
    context = await env.context(server_config_changes=[{"env_id": "env-x", "service": "mail"}])

    await capture_server_fault_logs(context, "solve")
    release.set()

    entry = context.metadata["server_fault_logs"]["env-x"]
    assert entry["error"] == "TimeoutError: capture budget of 0.2s exceeded"
    assert "services" not in entry
    with pytest.raises(LookupError, match="server fault log capture for env 'env-x' failed: TimeoutError"):
        load_server_fault_logs(context, "env-x")


@pytest.mark.asyncio
async def test_an_env_read_before_another_outlives_the_capture_budget_keeps_its_logs(monkeypatch, tmp_path):
    servers = mail_chat_docs()
    release = asyncio.Event()

    async def hangs() -> dict:
        await release.wait()
        return {"entries": [], "dropped": 0}

    servers["mcp-mail"].log = hangs
    servers["mcp-chat"].fired("chat_send")
    monkeypatch.setattr(sfl, "CAPTURE_BUDGET_SECONDS", 1.0)
    env = Env(monkeypatch, tmp_path, servers)
    context = await env.context(server_config_changes=[{"env_id": "env-x", "service": "mail"},
                                                       {"env_id": "env-y", "service": "chat"}])
    context.deployed_envs.append(await env.record("env-y", ["mcp-chat"]))

    await capture_server_fault_logs(context, "solve")
    release.set()

    logs = context.metadata["server_fault_logs"]
    assert logs["env-x"]["error"] == "TimeoutError: capture budget of 1.0s exceeded"
    assert "error" not in logs["env-y"]
    assert logs["env-y"]["services"] == {"chat": {"entry_count": 1, "dropped": 0}}
    assert load_server_fault_logs(context, "env-y")["chat"]["entries"][0]["tool"] == "chat_send"


@pytest.mark.asyncio
async def test_an_env_whose_servers_cant_be_listed_records_the_env_as_failed(monkeypatch, tmp_path):
    env = Env(monkeypatch, tmp_path, mail_chat_docs())
    context = await env.context(server_config_changes=[{"env_id": "env-x", "service": "mail"}])

    with patch("agent_env.env.legacy_protocol.backing_servers", side_effect=httpx.ConnectError("gateway down")):
        await capture_server_fault_logs(context, "solve")

    assert context.metadata["server_fault_logs"]["env-x"]["error"] == "ConnectError: gateway down"


@pytest.mark.asyncio
async def test_an_env_deployed_twice_is_recorded_as_ambiguous_and_neither_deployment_is_read(monkeypatch, tmp_path):
    servers = mail_chat_docs()
    servers["mcp-chat"].fired("chat_send")
    env = Env(monkeypatch, tmp_path, servers)
    first = dataclasses.replace(await env.record("env-x", ["mcp-mail"]), metadata={"deploy_step_id": "deploy-a"})
    second = dataclasses.replace(await env.record("env-x", ["mcp-chat"]), metadata={"deploy_step_id": "deploy-b"})
    context = TaskStepContext(instance_id="ti-1", deployed_envs=[first, second],
                              metadata={"env_trigger_registrations": [{"env_id": "env-x", "trigger_id": "t-1"}]})

    await capture_server_fault_logs(context, "solve")

    entry = context.metadata["server_fault_logs"]["env-x"]
    assert entry["error"].startswith("2 deployments of env 'env-x' (deployed by: ['deploy-a', 'deploy-b'])")
    assert "services" not in entry and env.fault_log_reads() == []
    with pytest.raises(LookupError, match="capture for env 'env-x' failed: 2 deployments"):
        load_server_fault_logs(context, "env-x")


@pytest.mark.asyncio
async def test_an_env_id_too_long_for_a_file_name_still_has_its_log_stored(monkeypatch, tmp_path):
    env_id = "env-" + "x" * 300
    servers = mail_chat_docs()
    servers["mcp-mail"].fired("mail_send")
    env = Env(monkeypatch, tmp_path, servers)
    context = TaskStepContext(instance_id="ti-1", deployed_envs=[await env.record(env_id, servers)],
                              metadata={"server_config_changes": [{"env_id": env_id, "service": "mail"}]})

    await capture_server_fault_logs(context, "solve")

    assert "error" not in context.metadata["server_fault_logs"][env_id]
    assert load_server_fault_logs(context, env_id)["mail"]["entries"][0]["tool"] == "mail_send"


@pytest.mark.asyncio
async def test_an_env_where_no_server_keeps_a_log_reads_back_as_no_logs(monkeypatch, tmp_path):
    env = Env(monkeypatch, tmp_path, {"mcp-docs": server("docs", ForcedErrorsMixin)}, calls=("docs",))

    context = await run(env, await env.context(), arm("docs_send"), prompt())

    entry = context.metadata["server_fault_logs"]["env-x"]
    assert entry["services"] == {} and entry["not_advertised"] == ["docs"] and "object_url" not in entry
    assert load_server_fault_logs(context, "env-x") == {}
    assert [path for path in tmp_path.rglob("*") if path.is_file()] == []


@pytest.mark.asyncio
async def test_a_website_keeps_its_name_unless_an_mcp_server_shares_it(monkeypatch, tmp_path):
    servers = {"mcp-mail": server("mail", FaultLogMixin, ForcedErrorsMixin),
               "mail": server("mail", FaultLogMixin, ForcedErrorsMixin),
               "shop": server("shop", FaultLogMixin, ForcedErrorsMixin)}
    servers["mail"].dropped = 3
    servers["shop"].dropped = 5
    env = Env(monkeypatch, tmp_path, servers)
    context = await env.context(server_config_changes=[{"env_id": "env-x", "service": "mail"}])

    await capture_server_fault_logs(context, "solve")

    assert context.metadata["server_fault_logs"]["env-x"]["services"] == {
        "mail": {"entry_count": 0, "dropped": 0}, "website:mail": {"entry_count": 0, "dropped": 3},
        "shop": {"entry_count": 0, "dropped": 5}}


@pytest.mark.asyncio
@pytest.mark.parametrize(("key", "other"), [("mcp-mail", "mail#2"), ("mail", "website:mail")],
                         ids=["mcp_servers", "websites"])
async def test_a_multi_envs_app_named_like_its_gateways_server_keeps_its_own_log_beside_that_servers(
        monkeypatch, tmp_path, key, other):
    env = Env(monkeypatch, tmp_path, {key: server("mail", FaultLogMixin, ForcedErrorsMixin)})
    env.servers[key].fired("mail_send")
    desk_mail = server("mail", FaultLogMixin, ForcedErrorsMixin)
    desk_mail.dropped = 4
    env.gateways["desk.test"] = {key: httpx.ASGITransport(app=desk_mail.create_app().streamable_http_app())}
    desktop = dataclasses.replace(await env.record("desk", [key]), gateway_url="http://desk.test",
                                  environment_card_url=f"http://desk.test{WELL_KNOWN_PATH}")
    context = await env.context(server_config_changes=[{"env_id": "env-x", "service": "mail"}])
    context.deployed_envs[0] = dataclasses.replace(context.deployed_envs[0],
                                                   child_envs={"desktop": dataclasses.asdict(desktop)})

    await capture_server_fault_logs(context, "solve")

    assert context.metadata["server_fault_logs"]["env-x"]["services"] == {
        "mail": {"entry_count": 1, "dropped": 0}, other: {"entry_count": 0, "dropped": 4}}
    assert load_server_fault_logs(context, "env-x")["mail"]["entries"][0]["tool"] == "mail_send"


WEBSITE, MCP = False, True


@pytest.mark.asyncio
@pytest.mark.parametrize(("servers", "keys"), [
    ([("mail", WEBSITE), ("website:mail", MCP), ("mail", MCP)], ["website:mail#2", "website:mail", "mail"]),
    ([("mail", MCP), ("mail#2", MCP), ("mail", MCP)], ["mail", "mail#2", "mail#3"]),
    ([("mail", MCP), ("mail", MCP), ("mail#2", MCP)], ["mail", "mail#3", "mail#2"]),
    ([("mail", WEBSITE), ("mail", MCP), ("mail", WEBSITE)], ["website:mail", "mail", "website:mail#2"]),
    ([("mail", WEBSITE), ("mail", WEBSITE), ("shop", WEBSITE)], ["mail", "website:mail", "shop"]),
], ids=["a_name_like_a_website_key", "a_name_like_a_numbered_key_first", "a_name_like_a_numbered_key_last",
        "websites_around_an_mcp_server", "two_websites"])
async def test_each_server_has_its_own_key_and_a_names_key_is_the_server_its_named_directive_configures(
        monkeypatch, servers, keys):
    listed = [BackingServer(name, mcp=mcp) for name, mcp in servers]
    names = list(dict.fromkeys(name for name, _ in servers))

    async def backing_servers(*args: Any, **kwargs: Any) -> list[BackingServer]:
        return listed

    monkeypatch.setattr("agent_env.env.legacy_protocol.backing_servers", backing_servers)
    monkeypatch.setattr("agent_env.env.env.Env.get", lambda *args, **kwargs: object())
    step = ApplyServerConfigStep(id="arm", version=None, env_id="env-x", directives=[
        {"service": name, "uri": SET_ERRORS_URI, "args": {}} for name in [*names, "*"]])
    record = DeployedGatewayEnv(env_id="env-x", env_version=1, gateway_url="http://gw", mcp_url="", sandbox_id="sb-env")
    expanded = await step._expand_directives(record)
    targeted = {d.service: next(i for i, s in enumerate(listed) if s is target) for d, target, _ in expanded[:len(names)]}

    assert sfl._keys(listed, await sfl._targets(listed, record, "http://gw")) == keys
    assert targeted == {name: keys.index(name) for name in names}


@pytest.mark.asyncio
@pytest.mark.parametrize(("keys", "on_computer", "defined", "broadcast", "configured"), [
    (["mail"], [], ["mail"], False, "mail"),
    (["mcp-mail", "mail"], [], ["mail"], False, "mcp-mail"),
    (["mcp-mail", "mail"], [], ["mail"], True, "mcp-mail"),
    (["mail"], ["mcp-mail"], [], False, "desk/mcp-mail"),
], ids=["a_website_whose_mcp_twin_serves_no_card", "a_website_and_its_mcp_twin",
        "a_website_and_its_mcp_twin_with_a_broadcast", "a_website_and_its_mcp_twin_on_a_computer"])
async def test_the_server_a_named_directive_configures_keeps_its_log_under_the_name_its_change_records(
        monkeypatch, tmp_path, keys, on_computer, defined, broadcast, configured):
    servers = {key: server("mail", FaultLogMixin, ForcedErrorsMixin) for key in keys}
    env = Env(monkeypatch, tmp_path, servers)
    definition = SimpleNamespace(mcp_server_envs=[SimpleNamespace(environment_name=name) for name in defined],
                                 website_envs=[SimpleNamespace(environment_name="mail")])
    monkeypatch.setattr("agent_env.env.env.Env.get", lambda *args, **kwargs: definition)
    context = await env.context()
    if on_computer:
        desk = {key: server("mail", FaultLogMixin, ForcedErrorsMixin) for key in on_computer}
        servers |= {f"desk/{key}": s for key, s in desk.items()}
        env.gateways["desk.test"] = {key: httpx.ASGITransport(app=s.create_app().streamable_http_app())
                                     for key, s in desk.items()}
        env.apps |= env.gateways["desk.test"]
        desktop = dataclasses.replace(await env.record("desk", list(desk)), gateway_url="http://desk.test",
                                      environment_card_url=f"http://desk.test{WELL_KNOWN_PATH}")
        context.deployed_envs[0] = dataclasses.replace(context.deployed_envs[0],
                                                       child_envs={"desktop": dataclasses.asdict(desktop)})
    directives = [{"service": "mail", "uri": SET_ERRORS_URI, "args": {"tool_name": "mail_send"}}]
    step = ApplyServerConfigStep(id="arm", version=None, env_id="env-x", tolerate_unadvertised=broadcast, directives=[
        *directives, *([{"service": "*", "uri": "urn:agentenv:unadvertised/v1", "args": {}}] if broadcast else [])])
    context = await step.execute(context)
    for s in servers.values():
        with contextlib.suppress(RuntimeError):
            s.admit("mail_send")

    await capture_server_fault_logs(context, "solve")

    assert [key for key, s in servers.items() if s.armed] == [configured]
    [change] = context.metadata["server_config_changes"]
    assert context.metadata["server_fault_logs"]["env-x"]["services"][change["service"]] == {"entry_count": 1,
                                                                                          "dropped": 0}


@pytest.mark.asyncio
async def test_a_name_two_mcp_servers_on_an_envs_card_share_keys_the_first_and_numbers_the_other():
    card = {"name": "env1234", "children_environments": [{"name": "mail", "url": "/svc/mcp-mail"},
                                                         {"name": "mail", "url": "/svc/mcp-mail-2"}]}
    record = DeployedGatewayEnv(env_id="env-x", env_version=1, gateway_url="http://gw", mcp_url="",
                                sandbox_id="sb-env", environment_card=card)
    listed = card_servers(card, ENV_URL)

    assert sfl._keys(listed, await sfl._targets(listed, record, "http://gw")) == ["mail", "mail#2"]


@pytest.mark.asyncio
async def test_a_servers_fault_log_is_read_with_its_envs_control_token(monkeypatch, tmp_path):
    monkeypatch.setenv(CONTROL_TOKEN_ENV, "gateway-token")
    env = Env(monkeypatch, tmp_path, mail_chat_docs(), calls=("mail",))
    context = await env.context()
    context.deployed_envs[0] = dataclasses.replace(context.deployed_envs[0], control_token="gateway-token")

    context = await run(env, context, arm("mail_send"), prompt())

    assert context.metadata["server_fault_logs"]["env-x"]["services"] == {
        "mail": {"entry_count": 1, "dropped": 0}, "chat": {"entry_count": 0, "dropped": 0}}


@pytest.mark.asyncio
async def test_a_multi_envs_computer_has_its_log_read_at_its_own_address_with_its_own_token(monkeypatch, tmp_path):
    monkeypatch.setenv(CONTROL_TOKEN_ENV, "gateway-token")
    env = Env(monkeypatch, tmp_path, {"mcp-mail": server("mail", FaultLogMixin, ForcedErrorsMixin)})
    monkeypatch.setenv(CONTROL_TOKEN_ENV, "desk-token")
    desktop = server("desktop", FaultLogMixin, ForcedErrorsMixin)
    env.apps["desk.test"] = httpx.ASGITransport(app=desktop.create_app().streamable_http_app())
    desktop.fired("desktop_send")
    async with httpx.AsyncClient() as client:
        card = (await client.get(f"http://desk.test{WELL_KNOWN_PATH}")).json()
    computer = DeployedSandboxEnv(env_id="desk", env_version=1, sandbox_id="sb-desk", control_token="desk-token",
                                  environment_card_url=f"http://desk.test{WELL_KNOWN_PATH}", environment_card=card)
    context = await env.context(server_config_changes=[{"env_id": "env-x", "service": "desktop"}])
    context.deployed_envs[0] = dataclasses.replace(context.deployed_envs[0], control_token="gateway-token",
                                                   child_envs={"desktop": dataclasses.asdict(computer)})

    await capture_server_fault_logs(context, "solve")

    assert context.metadata["server_fault_logs"]["env-x"]["services"] == {
        "mail": {"entry_count": 0, "dropped": 0}, "desktop": {"entry_count": 1, "dropped": 0}}


@pytest.mark.asyncio
async def test_a_run_whose_agent_failed_keeps_the_fault_log_of_what_fired(monkeypatch, tmp_path):
    env = Env(monkeypatch, tmp_path, mail_chat_docs(), calls=("mail",), agent_fails=True)
    context = await run(env, await env.context(), arm("mail_send"))

    with pytest.raises(RuntimeError, match="A2A task failed"):
        await prompt().execute(context)

    assert context.metadata["server_fault_logs"]["env-x"]["services"]["mail"] == {"entry_count": 1, "dropped": 0}


@pytest.mark.asyncio
@pytest.mark.usefixtures("local_stores")
async def test_an_always_on_run_has_its_servers_fault_logs_read_when_it_finishes(monkeypatch, tmp_path):
    from agent_env.env.gateway.rest_proxy import rewrite_child_card
    from tst.unit.task_step.always_on_harness import Rig

    rig = Rig(monkeypatch, tmp_path)
    gateway = httpx.ASGITransport(app=rig.gw._mcp.streamable_http_app())
    mail = server("mail", FaultLogMixin, ForcedErrorsMixin)
    mail_app = httpx.ASGITransport(app=mail.create_app().streamable_http_app())
    mail.fired("mail_send")

    class Routes(httpx.AsyncBaseTransport):
        async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
            if not request.url.path.startswith("/svc/mcp-mail/"):
                return await gateway.handle_async_request(request)
            path = request.url.path.removeprefix("/svc/mcp-mail")
            return await mail_app.handle_async_request(httpx.Request(
                request.method, request.url.copy_with(path=path), headers=request.headers, content=await request.aread()))

    route_clients(monkeypatch, Routes())
    monkeypatch.setattr("agent_env.env.env.Env.get", lambda *args, **kwargs: object())
    async with httpx.AsyncClient(base_url="http://mail.test") as client:
        child = rewrite_child_card("mcp-mail", (await client.get(f"/svc/mcp-mail{WELL_KNOWN_PATH}")).json(), [])
    context = rig.context()
    context.deployed_envs[0].environment_card["children_environments"] = [child]
    context.metadata["server_config_changes"] = [{"env_id": "world", "service": "mail"}]

    await rig.run(rig.step(), context)

    assert context.metadata["server_fault_logs"]["world"]["capture_step_id"] == "week"
    assert context.metadata["server_fault_logs"]["world"]["services"] == {"mail": {"entry_count": 1, "dropped": 0}}
    assert load_server_fault_logs(context, "world")["mail"]["entries"][0]["tool"] == "mail_send"
