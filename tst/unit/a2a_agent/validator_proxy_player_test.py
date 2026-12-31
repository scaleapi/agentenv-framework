"""``agent-env a2a-agent validate`` of the proxy agent, whose turns wait for a player outside it: validate plays each
deployment of it, served here in process, as a scripted model would, a turn naming an env tool calling it with the
prompt's quoted word, any other replying "OK". The atif/1 gate passes the proxy so played, and a turn the player can't
play ends failed rather than hanging."""

from __future__ import annotations

import uuid
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from urllib.parse import unquote

import httpx
import pytest
from agentenv_protocol import EnvironmentTool, ToolResult
from agentenv_protocol.a2a_agent import proxy as proxy_module
from agentenv_protocol.a2a_agent.proxy import ProxyAgent

from agent_env.a2a_agent import A2AAgent, proxy_player
from agent_env.a2a_agent import validator as validator_module
from agent_env.a2a_agent.object_transfer import send_and_wait
from agent_env.a2a_agent.proxy_player import ProxyPlayer
from agent_env.a2a_agent.validator import A2AAgentValidator
from agent_env.config import configure
from agent_env.task import Task
from agent_env.task.episode.proxy import ProxyClient, ProxyRefused
from agent_env.task_step.context import TaskStepContext
from agent_env.task_step.task_steps.a2a_agent_validator.verify_a2a_agent_mcp import TEST_PROMPT
from agent_env.task_step.task_steps.a2a_agent_validator.verify_a2a_atif import AGENT_NAME, VERIFICATION, VerifyA2AAtifStep
from tst.unit.task_step.prompt_agent_rig import card_of, deployed, route_clients
from tst.util.granting_object_store import GRANT_ORIGIN, GrantingObjectStore

MAIL_MCP = "http://mail.test/mcp"
SEARCH = {"type": "object", "properties": {"query": {"type": "string"}}, "required": ["query"]}
FOUND = '[{"subject": "Q3 report"}, {"subject": "Q4 report"}]'


class _Mail:
    """Stands in for the proxy's ``ToolSession`` to the validation env: one tool, its calls recorded."""

    def __init__(self, tool: str) -> None:
        self.tool = tool
        self.calls: list[tuple[str, dict]] = []

    def __call__(self, *, mcp_url: str, headers: Any = None, timeout: float) -> Any:
        mail = self

        class _Session:
            async def open(self) -> _Session:
                return self

            async def list_tools(self) -> list[EnvironmentTool]:
                return [EnvironmentTool(name=mail.tool, inputSchema=SEARCH)]

            async def call_tool(self, name: str, arguments: dict | None = None) -> ToolResult:
                mail.calls.append((name, arguments))
                return ToolResult(content=[{"type": "text", "text": FOUND}])

            async def close(self) -> None:
                pass

        return _Session()


class _Wire(httpx.AsyncBaseTransport):
    """A proxy per host, each served in process, and the store's grant URLs, which write into it. ``unavailable``
    counts, by path, how many requests to answer 503 first, as a sandbox's network can."""

    def __init__(self, store: GrantingObjectStore) -> None:
        self.store = store
        self.apps: dict[str, Any] = {}
        self.unavailable: dict[str, int] = {}

    def serve(self, host: str) -> str:
        self.apps[host] = ProxyAgent(long_poll_seconds=0.2).create_app()
        return f"http://{host}"

    async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
        if request.url.host == httpx.URL(GRANT_ORIGIN).host:
            self.store.put(unquote(request.url.path.lstrip("/")), await request.aread(),
                           content_type=request.headers["content-type"], allow_overwrite=True)
            return httpx.Response(200, request=request)
        if self.unavailable.get(request.url.path, 0) > 0:
            self.unavailable[request.url.path] -= 1
            return httpx.Response(503, request=request)
        return await httpx.ASGITransport(app=self.apps[request.url.host]).handle_async_request(request)


class _Proxies:
    """Proxies validate deploys, each with the validation env's mail server registered as ``deploy_agent`` registers
    it, and the context validate plays them in."""

    def __init__(self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path, *, tool: str = "search_emails") -> None:
        monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path / "state"))
        self.store = GrantingObjectStore(str(tmp_path / "store"), reaches=True)
        configure(object_store=self.store)
        self.wire = _Wire(self.store)
        route_clients(monkeypatch, self.wire)
        self.mail = _Mail(tool)
        monkeypatch.setattr(proxy_module, "ToolSession", self.mail)
        self.context = TaskStepContext(instance_id="ti-1", default_agent_model="solver-model-1")

    async def deploy(self, name: str) -> Any:
        url = self.wire.serve(f"{name}.test")
        agent = deployed(card_of(self.wire.apps[f"{name}.test"]), name=name, url=url)
        add = A2AAgent.find_extension(agent.a2a_card, A2AAgent.EXT_MCP_CONFIG)["params"]["endpoint"]
        async with httpx.AsyncClient() as client:
            (await client.post(url + add, json={"url": MAIL_MCP, "name": "mail"})).raise_for_status()
        self.context.deployed_agents.append(agent)
        return agent


async def _send(agent: Any, text: str) -> Any:
    return await send_and_wait(agent.a2a_url, [{"kind": "text", "text": text}], agent=agent,
                               message_id=uuid.uuid4().hex, context_id=uuid.uuid4().hex, timeout_seconds=30,
                               poll_interval_seconds=0)


@pytest.mark.asyncio
async def test_the_atif_gate_passes_a_proxy_validate_plays(monkeypatch, tmp_path):
    proxies = _Proxies(monkeypatch, tmp_path)
    metadata: dict[str, Any] = {"validated_a2a_extensions": {}}
    stored = SimpleNamespace(metadata=metadata, update_metadata=metadata.update)
    monkeypatch.setattr(A2AAgent, "get", classmethod(lambda cls, *args, **kwargs: stored))

    async def deploy(step: VerifyA2AAtifStep, context: TaskStepContext) -> Any:
        return await proxies.deploy(AGENT_NAME)

    monkeypatch.setattr(VerifyA2AAtifStep, "_deploy", deploy)
    await proxies.deploy("agent-under-test")

    async with ProxyPlayer(proxies.context):
        await VerifyA2AAtifStep(id="gate", version=None, a2a_agent_id="proxy", a2a_agent_version=1,
                                timeout_seconds=30, poll_interval_seconds=0).execute(proxies.context)

    gated = proxies.context.metadata["verifications"][VERIFICATION]
    assert gated["passed"] and gated["problems"] == [], gated
    assert [(turn["state"], turn["copy"], turn["steps_match"], turn["tool_calls"]) for turn in gated["turns"]] == [
        ("completed", "valid", True, 1), ("completed", "valid", True, 0)]
    assert proxies.mail.calls == [("search_emails", {"query": "report"})]


@pytest.mark.parametrize("tool", ["search_emails", "mail_search_emails"])
@pytest.mark.asyncio
async def test_the_mcp_checks_turn_calls_the_tool_it_names_and_replies_with_its_output(monkeypatch, tmp_path, tool):
    proxies = _Proxies(monkeypatch, tmp_path, tool=tool)

    async with ProxyPlayer(proxies.context):
        turn = await _send(await proxies.deploy("solver"), TEST_PROMPT)

    assert (turn.task["status"]["state"], turn.reply.response_text) == ("completed", FOUND)
    assert proxies.mail.calls == [(tool, {"query": "invoice"})]


@pytest.mark.asyncio
async def test_a_turn_naming_no_tool_it_offers_replies_ok(monkeypatch, tmp_path):
    proxies = _Proxies(monkeypatch, tmp_path)

    async with ProxyPlayer(proxies.context):
        agent = await proxies.deploy("solver")
        replies = [(await _send(agent, text)).reply.response_text
                   for text in ("Hello, respond with OK.", "Use the `send_email` tool to write to 'bob'.")]

    assert replies == ["OK", "OK"] and proxies.mail.calls == []


@pytest.mark.asyncio
async def test_a_claim_or_read_the_proxy_answers_503_is_made_again(monkeypatch, tmp_path):
    proxies = _Proxies(monkeypatch, tmp_path)
    monkeypatch.setattr(proxy_player, "_RETRY_SECONDS", 0)
    proxies.wire.unavailable.update({"/ext/proxy/claim": 2, "/ext/proxy/next": 2})

    async with ProxyPlayer(proxies.context):
        turn = await _send(await proxies.deploy("solver"), TEST_PROMPT)

    assert (turn.task["status"]["state"], turn.reply.response_text) == ("completed", FOUND)
    assert proxies.wire.unavailable == {"/ext/proxy/claim": 0, "/ext/proxy/next": 0}


async def _refused(self: ProxyClient, task_id: str, action: Any) -> Any:
    raise ProxyRefused("the last recorded model call didn't make this call")


@pytest.mark.asyncio
async def test_a_turn_the_player_cant_play_ends_failed_naming_why(monkeypatch, tmp_path):
    proxies = _Proxies(monkeypatch, tmp_path)
    monkeypatch.setattr(ProxyClient, "act", _refused)

    async with ProxyPlayer(proxies.context):
        turn = await _send(await proxies.deploy("solver"), TEST_PROMPT)

    assert turn.task["status"]["state"] == "failed"
    assert "validate couldn't play the turn: ProxyRefused" in turn.reply.response_text


@pytest.mark.parametrize("plays", [True, False])
@pytest.mark.asyncio
async def test_a_reply_the_proxy_answers_503_is_sent_again(monkeypatch, tmp_path, plays):
    """A reply ends its turn, a turn the player can't play too, so the network failing one leaves no turn open."""
    proxies = _Proxies(monkeypatch, tmp_path)
    monkeypatch.setattr(proxy_player, "_RETRY_SECONDS", 0)
    proxies.wire.unavailable["/ext/proxy/reply"] = 2
    if not plays:
        monkeypatch.setattr(ProxyClient, "act", _refused)

    async with ProxyPlayer(proxies.context):
        turn = await _send(await proxies.deploy("solver"), TEST_PROMPT)

    assert turn.task["status"]["state"] == ("completed" if plays else "failed")
    assert (turn.reply.response_text == FOUND if plays
            else "validate couldn't play the turn: ProxyRefused" in turn.reply.response_text)
    assert proxies.wire.unavailable["/ext/proxy/reply"] == 0


@pytest.mark.asyncio
async def test_validate_plays_proxies_from_its_first_deploy_to_its_install_check(monkeypatch):
    events: list[str] = []
    played: list[TaskStepContext] = []

    class Player:
        def __init__(self, context: TaskStepContext) -> None:
            played.append(context)

        async def __aenter__(self) -> None:
            events.append("play")

        async def __aexit__(self, *exc_info: object) -> None:
            events.append("stop")

    class FakeTask:
        id = "validation-task"
        version = 1

        async def run(self, *, context: TaskStepContext, **_kwargs) -> TaskStepContext:
            events.append("run")
            assert context is played[0]
            return context

    class FakeAgent:
        id = "agent-x"
        version = 7
        VALIDATION_ENV_ID = "a2a-validation-env"

    def step(name: str):
        async def record(*_args, **_kwargs) -> None:
            events.append(name)
        return record

    monkeypatch.setattr(validator_module, "ProxyPlayer", Player)
    monkeypatch.setattr(validator_module, "write_validation_env", lambda on_progress: None)
    monkeypatch.setattr(Task, "put", lambda **kwargs: FakeTask())
    monkeypatch.setattr(A2AAgentValidator, "_upload_skill_fixture", lambda *_args, **_kwargs: "s3://fixture/skill")
    monkeypatch.setattr(A2AAgentValidator, "_upload_probe_fixtures", lambda *_args: object())
    monkeypatch.setattr(A2AAgentValidator, "_build_modality_steps", lambda *_args: ([], []))
    for name in ("_validate_agent_changelog", "_validate_clock", "_validate_install", "_cleanup_sandboxes"):
        monkeypatch.setattr(A2AAgentValidator, name, step(name))

    await A2AAgentValidator.validate(FakeAgent())

    assert events == ["play", "run", "run", "_validate_agent_changelog", "_validate_clock", "_validate_install",
                      "stop", "_cleanup_sandboxes"]

