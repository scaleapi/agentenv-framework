"""The atif/1 gate of ``agent-env a2a-agent validate``, against an SDK agent served in process: a conversation of two
turns, each a tool call, its result and an answer, with pauses between, so its pages are read while it runs. The gate
passes it, and fails a copy that doesn't validate, a live page that isn't a prefix of the copy, cursor reads that miss
the copy's steps and an agent that won't build atif/1 when prescribed, naming the rule; an agent whose card doesn't list
atif/1 is left to today's checks."""

from __future__ import annotations

import asyncio
import itertools
import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Callable, Optional
from urllib.parse import unquote

import httpx
import pytest
from agentenv_protocol.a2a_agent import (
    TRAJECTORY_V1,
    AgentConfig,
    AgentEnvAgent,
    AgentIdentity,
    TaskRequest,
    TaskResult,
    a2a_agent,
    enable,
)
from agentenv_protocol.atif import FORMAT as ATIF, Adapter, atif_adapter, native

from agent_env.a2a_agent import A2AAgent
from agent_env.a2a_agent import validator as validator_module
from agent_env.a2a_agent.validator import A2AAgentValidator
from agent_env.config import configure
from agent_env.task import Task
from agent_env.task_step.context import TaskStepContext
from agent_env.task_step.task_steps.a2a_agent_validator.verify_a2a_agent_mcp import VerifyA2AAgentMCPStep
from agent_env.task_step.task_steps.a2a_agent_validator.verify_a2a_atif import AGENT_NAME, VERIFICATION, VerifyA2AAtifStep
from agent_env.task_step.task_steps.a2a_agent_validator.verify_a2a_trajectory import VerifyA2ATrajectoryStep
from tst.unit.task_step.prompt_agent_rig import card_of, deployed, route_clients
from tst.util.granting_object_store import GRANT_ORIGIN, GrantingObjectStore

NATIVE = "gate-events/1"
#: How long the agent pauses between its records, so a page read lands between them.
_PAUSE_SECONDS = 0.05


@atif_adapter(native_format=NATIVE, version="1.0.0", input_includes_cache=False)
class _Events(Adapter):
    """A spoken step, a step calling the tool, its result, and an answer."""

    @native(type="say")
    def say(self, record: dict, turn: Any) -> None:
        turn.step(key=record["step"], llm_call_count=1)
        turn.message(step=record["step"], text=record["text"])

    @native(type="call")
    def call(self, record: dict, turn: Any) -> None:
        turn.step(key=record["step"], llm_call_count=1)
        turn.tool_call(step=record["step"], tool_call_id=record["id"], function_name="search_emails",
                       arguments={"query": "report"})

    @native(type="result")
    def result(self, record: dict, turn: Any) -> None:
        turn.tool_result(source_call_id=record["id"], content=[record["text"]], status="ok")


class _Config(AgentConfig):
    model: str | None = None


def _app(*, atif: bool = True):
    turns = itertools.count(1)

    @a2a_agent(
        identity=AgentIdentity(name="gated", description="test", version="1"),
        config=_Config,
        extensions=(enable(TRAJECTORY_V1, live=True, native=NATIVE, **({"atif": _Events} if atif else {})),),
    )
    class Agent(AgentEnvAgent):
        async def run(self, request: TaskRequest) -> TaskResult:
            request.trajectory.set_format(NATIVE)
            n = next(turns)
            for record in ({"type": "say", "step": f"t{n}-a", "text": "Searching."},
                           {"type": "call", "step": f"t{n}-b", "id": f"call-{n}"},
                           {"type": "result", "id": f"call-{n}", "text": "2 emails: Q3 report, Q4 report"},
                           {"type": "say", "step": f"t{n}-c", "text": "2"}):
                request.trajectory.append(record)
                await asyncio.sleep(_PAUSE_SECONDS)
            return TaskResult.text("2")

    return Agent().create_app()


Rewrite = Callable[[dict, dict], Optional[dict]]


class _Wire(httpx.AsyncBaseTransport):
    """The agent at ``http://agent.test``, served in-process, and the store's grant URLs, which write into it. A test
    rewrites the answers of one kind of read: ``task`` (a task's copy), ``page`` (the context's live page), ``cursor``
    (a cursor read) or ``prescribe``."""

    def __init__(self, store: GrantingObjectStore, *, atif: bool) -> None:
        self.store = store
        self.app = _app(atif=atif)
        self._agent = httpx.ASGITransport(app=self.app)
        self.rewrites: dict[str, Rewrite] = {}
        #: The kinds of read answered 404, as an agent that serves none of them.
        self.refused: set[str] = set()
        #: How many reads of each kind to answer 503 first, as a sandbox's network can.
        self.unavailable: dict[str, int] = {}
        self.reads: dict[str, int] = {"task": 0, "page": 0, "cursor": 0, "prescribe": 0}
        #: Each agent-config the agent was sent, and each message, in order.
        self.sent: list[tuple[str, dict]] = []

    async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
        body = await request.aread()
        if request.url.host == httpx.URL(GRANT_ORIGIN).host:
            self.store.put(unquote(request.url.path.lstrip("/")), body, content_type=request.headers["content-type"],
                           allow_overwrite=True)
            return httpx.Response(200, request=request)
        sent = json.loads(body) if body and request.method == "POST" else {}
        if request.url.path == "/ext/agent-config" or sent.get("method") == "message/send":
            self.sent.append((request.url.path, sent))
        kind = self._kind(request.url.path, sent)
        if kind in self.refused:
            self.reads[kind] += 1
            return httpx.Response(404, json={"error": "not found"}, request=request)
        if self.unavailable.get(kind, 0) > 0:
            self.unavailable[kind] -= 1
            self.reads[kind] += 1
            return httpx.Response(503, json={"error": "unavailable"}, request=request)
        response = await self._agent.handle_async_request(request)
        if kind is None:
            return response
        self.reads[kind] += 1
        rewrite = self.rewrites.get(kind)
        if rewrite is None or response.status_code != 200:
            return response
        await response.aread()
        rewritten = rewrite(sent, json.loads(response.content))
        return response if rewritten is None else httpx.Response(200, json=rewritten, request=request)

    @staticmethod
    def _kind(path: str, sent: dict) -> Optional[str]:
        if path == "/ext/trajectory/prescribe":
            return "prescribe"
        if path != "/ext/trajectory" or sent.get("format") != ATIF:
            return None
        if "after" in sent:
            return "cursor"
        return "page" if "context_id" in sent else "task"


class _Gate:
    """The gate's step against the agent: its own deployment the agent served in process, and the agent's stored
    metadata a dict."""

    def __init__(self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path, *, atif: bool = True) -> None:
        monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path / "state"))
        self.store = GrantingObjectStore(str(tmp_path / "store"), reaches=True)
        configure(object_store=self.store)
        self.wire = _Wire(self.store, atif=atif)
        route_clients(monkeypatch, self.wire)
        self.metadata: dict[str, Any] = {"validated_a2a_extensions": {A2AAgent.EXT_TRAJECTORY: {"supported": True}}}
        stored = SimpleNamespace(metadata=self.metadata, update_metadata=self.metadata.update)
        monkeypatch.setattr(A2AAgent, "get", classmethod(lambda cls, *args, **kwargs: stored))
        self.deployments = 0

        async def deploy(step: VerifyA2AAtifStep, context: TaskStepContext):
            self.deployments += 1
            agent = deployed(card_of(self.wire.app), name=AGENT_NAME)
            context.deployed_agents.append(agent)
            return agent

        monkeypatch.setattr(VerifyA2AAtifStep, "_deploy", deploy)

    async def run(self) -> TaskStepContext:
        context = TaskStepContext(instance_id="ti-1", default_agent_model="solver-model-1")
        context.deployed_agents.append(deployed(card_of(self.wire.app), name="agent-under-test"))
        await VerifyA2AAtifStep(id="gate", version=None, a2a_agent_id="agent", a2a_agent_version=1,
                                poll_interval_seconds=0).execute(context)
        return context


def _gated(context: TaskStepContext) -> dict:
    return context.metadata["verifications"][VERIFICATION]


@pytest.mark.asyncio
async def test_an_agent_serving_valid_copies_passes_with_each_turns_pages_and_cursor_reads_checked(
        monkeypatch, tmp_path):
    gate = _Gate(monkeypatch, tmp_path)

    gated = _gated(await gate.run())

    assert gated["passed"] and gated["problems"] == [] and gated["rules"] == [], gated
    assert [(turn["state"], turn["copy"], turn["steps_match"], turn["tool_calls"]) for turn in gated["turns"]] == [
        ("completed", "valid", True, 1), ("completed", "valid", True, 1)]
    assert all(turn["pages"] >= 2 for turn in gated["turns"]), gated["turns"]
    assert gate.wire.reads["prescribe"] == 1 and gate.deployments == 1
    # Configured as a prompt step configures it, so an agent with no model of its own has one.
    (path, config), *messages = gate.wire.sent
    assert path == "/ext/agent-config" and config["model"] == "solver-model-1" and len(messages) == 2
    assert gate.metadata["validated_a2a_extensions"][A2AAgent.EXT_TRAJECTORY] == {
        "supported": True, "formats": {ATIF: {"supported": True, "rules": []}}}


@pytest.mark.asyncio
async def test_an_agent_whose_card_doesnt_list_atif_is_left_to_todays_checks(monkeypatch, tmp_path):
    gate = _Gate(monkeypatch, tmp_path, atif=False)

    context = await gate.run()

    assert VERIFICATION not in context.metadata.get("verifications", {})
    assert gate.deployments == 0 and gate.wire.reads == {"task": 0, "page": 0, "cursor": 0, "prescribe": 0}
    assert gate.metadata == {"validated_a2a_extensions": {A2AAgent.EXT_TRAJECTORY: {"supported": True}}}


def _broken_copy(sent: dict, body: dict) -> dict:
    body["trajectory"]["steps"][-1]["step_id"] = 99
    return body


def _rewritten_first_page(sent: dict, body: dict) -> Optional[dict]:
    steps = body["trajectory"]["steps"]
    if len(steps) >= 2 and not getattr(_rewritten_first_page, "done", False):
        _rewritten_first_page.done = True
        steps[1] = {**steps[1], "message": "something the copy never says"}
        return body
    return None


def _dropped_cursor_step(sent: dict, body: dict) -> dict:
    body["events"] = body["events"][1:]
    return body


@pytest.mark.parametrize("kind, rewrite, rule", [
    ("task", _broken_copy, "atif"),
    ("page", _rewritten_first_page, "live-prefix"),
    ("cursor", _dropped_cursor_step, "live-cursor"),
    ("prescribe", lambda sent, body: {**body, "formats": []}, "prescribe"),
])
@pytest.mark.asyncio
async def test_the_gate_fails_an_agent_naming_the_rule_it_broke(monkeypatch, tmp_path, kind, rewrite, rule):
    _rewritten_first_page.done = False
    gate = _Gate(monkeypatch, tmp_path)
    gate.wire.rewrites[kind] = rewrite

    gated = _gated(await gate.run())

    assert not gated["passed"] and rule in gated["rules"], gated
    assert gate.metadata["validated_a2a_extensions"][A2AAgent.EXT_TRAJECTORY]["formats"][ATIF] == {
        "supported": False, "rules": gated["rules"]}


@pytest.mark.asyncio
async def test_the_gate_runs_after_the_trajectory_check_with_the_validation_env(monkeypatch):
    """After the trajectory check, which runs after the MCP check: that one counts the env's tool calls, so the gate's
    calls can't pass it."""
    captured: dict = {}

    class FakeTask:
        id = "validation-task"
        version = 1

        async def run(self, *, context: TaskStepContext, **_kwargs) -> TaskStepContext:
            return context

    class FakeAgent:
        id = "agent-x"
        version = 7
        VALIDATION_ENV_ID = "a2a-validation-env"

    def capture_task_put(**kwargs):
        captured["steps"] = kwargs["steps"]
        return FakeTask()

    async def noop(*_args, **_kwargs) -> None:
        return None

    monkeypatch.setattr(validator_module, "write_validation_env", lambda on_progress: None)
    monkeypatch.setattr(Task, "put", capture_task_put)
    monkeypatch.setattr(A2AAgentValidator, "_upload_skill_fixture", lambda *_args, **_kwargs: "s3://fixture/skill")
    monkeypatch.setattr(A2AAgentValidator, "_upload_probe_fixtures", lambda *_args: object())
    monkeypatch.setattr(A2AAgentValidator, "_build_modality_steps", lambda *_args: ([], []))
    monkeypatch.setattr(A2AAgentValidator, "_validate_agent_changelog", noop)
    monkeypatch.setattr(A2AAgentValidator, "_validate_install", noop)
    monkeypatch.setattr(A2AAgentValidator, "_cleanup_sandboxes", noop)

    await A2AAgentValidator.validate(FakeAgent())

    steps = captured["steps"]
    (gate,) = [step for step in steps if isinstance(step, VerifyA2AAtifStep)]
    (trajectory,) = [step for step in steps if isinstance(step, VerifyA2ATrajectoryStep)]
    (mcp,) = [step for step in steps if isinstance(step, VerifyA2AAgentMCPStep)]
    assert [dependency.task_step_id for dependency in gate.depends_on] == [trajectory.id]
    assert [dependency.task_step_id for dependency in trajectory.depends_on] == [mcp.id]
    assert (gate.a2a_agent_id, gate.a2a_agent_version, gate.env_ids, gate.fail_task_on_error) == (
        "agent-x", 7, ["a2a-validation-env"], False)
    assert VerifyA2AAtifStep.from_dict(gate.to_dict()).to_dict() == gate.to_dict()


@pytest.mark.asyncio
async def test_cursor_reads_that_serve_nothing_fail_the_gate(monkeypatch, tmp_path):
    """A card that offers cursor reads is held to them: reads that never found the task hold none of its steps."""
    gate = _Gate(monkeypatch, tmp_path)
    gate.wire.refused.add("cursor")

    gated = _gated(await gate.run())

    assert not gated["passed"] and "live-cursor" in gated["rules"], gated
    assert [(turn["cursor_reads"], turn["steps_match"]) for turn in gated["turns"]] == [(0, False), (0, False)]
    assert gate.wire.reads["cursor"] > 0


@pytest.mark.asyncio
async def test_a_gate_that_cant_run_is_recorded_failed_for_an_agent_that_lists_atif(monkeypatch, tmp_path):
    gate = _Gate(monkeypatch, tmp_path)

    async def deploy(step, context):
        raise RuntimeError("the sandbox didn't start")

    monkeypatch.setattr(VerifyA2AAtifStep, "_deploy", deploy)

    gated = _gated(await gate.run())

    assert gated == {"passed": False, "rules": ["error"],
                     "problems": ["the gate couldn't run: RuntimeError(\"the sandbox didn't start\")"], "turns": []}
    assert gate.metadata["validated_a2a_extensions"][A2AAgent.EXT_TRAJECTORY]["formats"][ATIF] == {
        "supported": False, "rules": ["error"]}


@pytest.mark.asyncio
async def test_a_page_read_the_network_fails_once_is_read_again_and_the_agent_passes(monkeypatch, tmp_path):
    gate = _Gate(monkeypatch, tmp_path)
    gate.wire.unavailable["page"] = 1

    gated = _gated(await gate.run())

    assert gated["passed"], gated


@pytest.mark.asyncio
async def test_page_reads_that_are_never_answered_fail_the_gate(monkeypatch, tmp_path):
    gate = _Gate(monkeypatch, tmp_path)
    gate.wire.unavailable["page"] = 10_000

    gated = _gated(await gate.run())

    assert not gated["passed"] and "live-read" in gated["rules"], gated
    assert all("none of the turn's" in problem for problem in gated["problems"]), gated["problems"]

