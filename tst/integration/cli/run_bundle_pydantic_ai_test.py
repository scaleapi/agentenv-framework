"""``agent-env run`` and the task steps on the agents bundle's Pydantic AI agent: its image built from the shipped folder
with real docker, the real Pydantic AI and harness, and a fake OpenAI Chat Completions endpoint as the configured model
endpoint, so no model key is needed. Needs a Docker daemon and network access for the image's downloads."""

import asyncio
import base64
import json
import logging
import time
import uuid
from collections import deque
from typing import Final

import httpx
import pytest
from click.testing import CliRunner

from agentenv_protocol.a2a_agent import Usage

from agent_env.a2a_agent import protocol
from agent_env.artifact.store import reset_artifact_store
from agent_env.cli import cli
from agent_env.config import configure, reset_config
from agent_env.providers.sandbox_providers.local_docker.provider import _host_ips
from agent_env.store.object_store.local.grant_server import grant_server
from agent_env.store.routing import namespace_routing
from agent_env.task.teardown import teardown_run
from agent_env.task_step.context import TaskStepContext
from agent_env.task_step.task_steps.deploy_agent import DeployAgentTaskStep
from agent_env.task_step.task_steps.prompt_agent import PromptAgentTaskStep
from tst.util.fake_openai import Fault, FakeOpenAI, Text, ToolCall, answer, tool_result_text, tool_then_answer

pytestmark = [pytest.mark.integration, pytest.mark.int_test_slow]

AGENT: Final[str] = "@local/agentenv-framework/agents/pydantic-ai"
MODEL: Final[str] = "fake-model-1"
ECHO_ENV: Final[str] = "@local/agentenv-framework/echo-mcp/echo"
# A tool call and an answer from Claude through a LiteLLM proxy, whose prompt leaves out the cache it wrote and read,
# and an answer from GPT through it, whose prompt counts the cache.
CLAUDE_CALLS: Final[list[dict]] = [
    {"prompt_tokens": 10, "completion_tokens": 129, "total_tokens": 139, "cache_creation_input_tokens": 10363,
     "cache_read_input_tokens": 0},
    {"prompt_tokens": 13, "completion_tokens": 43, "total_tokens": 56, "cache_creation_input_tokens": 199,
     "cache_read_input_tokens": 10363},
]
# A PNG past the harness's 64,000-character cap as base64: its signature and zeros, written where read_file reads it.
SHOT_PATH: Final[str] = "/tmp/shot.png"
SHOT_ZEROS: Final[int] = 102400
SHOT: Final[str] = f"{{ printf '\\211PNG\\r\\n\\032\\n'; head -c {SHOT_ZEROS} /dev/zero; }} > {SHOT_PATH}"
SHOT_BYTES: Final[bytes] = b"\x89PNG\r\n\x1a\n" + bytes(SHOT_ZEROS)
GPT_CALL: Final[dict] = {"prompt_tokens": 2303, "completion_tokens": 2, "total_tokens": 2305,
                         "prompt_tokens_details": {"cached_tokens": 2048}}


@pytest.fixture
def endpoint():
    """The fake endpoint, where this machine's containers reach it: on Linux, the Docker bridge address."""
    with FakeOpenAI(host=_host_ips()[-1]) as fake:
        yield fake


@pytest.fixture
def state(monkeypatch, tmp_path, endpoint):
    """Local stores under this test's folder, and [model] pointed at the fake endpoint with a header of its own.
    Whatever ran, no sandbox work folder may be left behind."""
    sandboxes = tmp_path / "sandboxes"
    config = tmp_path / "config.toml"
    config.write_text(f'[model]\nbase_url = "{endpoint.url}"\napi_key = "fake-key"\ndefault = "{MODEL}"\n\n'
                      '[model.headers]\nX-Agentenv-Test = "header-check"\n')
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("AGENT_ENV_CONFIG", str(config))
    monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path / "state"))
    monkeypatch.setenv("AGENT_ENV_DOCUMENT_STORE", "local")
    monkeypatch.setenv("AGENT_ENV_OBJECT_STORE", "local")
    monkeypatch.setenv("AGENT_ENV_LOCAL_SANDBOX_DIR", str(sandboxes))
    for name in ("LITELLM_API_KEY", "LITELLM_BASE_URL"):
        monkeypatch.delenv(name, raising=False)
    configure()
    reset_artifact_store()
    logging.disable(logging.CRITICAL)  # pytest's live logging would take CliRunner's stdout
    try:
        yield tmp_path
        assert not sandboxes.exists() or not any(sandboxes.iterdir()), "a run left a sandbox work folder"
    finally:
        logging.disable(logging.NOTSET)
        grant_server(None, None).close()
        reset_artifact_store()
        reset_config()


def _bundle(root, name, steps):
    (root / "tasks").mkdir(parents=True)
    (root / f"tasks/{name}.json").write_text(json.dumps(steps))
    return root


def _ask(prompt, needle, env_ids=(), depends_on=()):
    return [
        {"id": "agent", "type": "deploy_agent", "a2a_agent_id": AGENT, "env_ids": list(env_ids),
         "sandbox_type": "local", **({"depends_on": list(depends_on)} if depends_on else {})},
        {"id": "ask", "type": "prompt_agent", "prompt_id": "ask", "prompt": prompt, "depends_on": ["agent"]},
        {"id": "check", "type": "agent_prompt_response_verifier", "prompt_id": "ask", "verifier_id": "answer",
         "criteria": [{"type": "response_contains", "needles": [needle]}], "depends_on": ["ask"]},
    ]


def _run(root):
    return CliRunner().invoke(cli, ["run", str(root)])


def _with_agent(state, steps):
    """Run ``steps`` against the shipped agent, after a bundle run has written it and its image to this test's
    stores, and tear down what they deployed."""
    assert _run(_bundle(state / "setup", "ask", _ask("Say pong.", "pong"))).exit_code == 0
    context = TaskStepContext()

    async def run():
        try:
            await steps(context)
        finally:
            await teardown_run(context)

    with namespace_routing():
        asyncio.run(run())


async def _deployed(context) -> tuple[str, dict[str, str]]:
    await DeployAgentTaskStep(id="agent", version=None, sandbox_type="local", a2a_agent_id=AGENT).execute(context)
    (agent,) = context.deployed_agents
    base_url = agent.a2a_url or agent.api_url
    await protocol.post_agent_config(f"{base_url}/ext/agent-config", {"model": MODEL}, headers=agent.control_headers)
    return base_url, agent.control_headers


async def _send(base_url: str, context_id: str, text: str) -> dict:
    async with httpx.AsyncClient(timeout=300) as client:
        response = await client.post(f"{base_url}/a2a", json={
            "jsonrpc": "2.0", "id": "1", "method": "message/send", "params": {
                "message": {"kind": "message", "messageId": uuid.uuid4().hex, "role": "user",
                            "contextId": context_id, "parts": [{"kind": "text", "text": text}]},
                "configuration": {"blocking": True}}})
    task = response.json()["result"]
    parts = task["status"]["message"]["parts"]
    return {"task_id": task["id"], "state": task["status"]["state"],
            "text": "".join(part.get("text", "") for part in parts if part["kind"] == "text"),
            "data": next((part["data"] for part in parts if part["kind"] == "data"), {})}


def test_the_shipped_pydantic_ai_answers_through_the_configured_endpoint(state, endpoint):
    endpoint.respond = answer("pong")

    result = _run(_bundle(state / "one", "ask", _ask("Say pong.", "pong")))

    assert result.exit_code == 0, result.output
    assert "tasks/ask.json v1: passed" in result.output, result.output
    calls = endpoint.completions()
    assert calls, "the agent never called the endpoint"
    assert {call.headers["authorization"] for call in calls} == {"Bearer fake-key"}
    assert {call.headers.get("x-agentenv-test") for call in calls} == {"header-check"}
    assert {call.body.get("model") for call in calls} == {MODEL}


def test_the_shipped_pydantic_ai_runs_a_shell_command_with_its_shell_tool(state, endpoint):
    endpoint.respond = tool_then_answer("shell", {"command": "echo $((6 * 7))"}, prefix="the shell said: ")

    result = _run(_bundle(state / "shell", "ask", _ask("What is six times seven? Use the shell.", "42")))

    seen = (result.output, endpoint.tool_results())
    assert result.exit_code == 0 and "tasks/ask.json v1: passed" in result.output, seen
    # The fake never computes, so 42 reached the answer through the container's shell.
    assert [result.startswith("42") for result in endpoint.tool_results()] == [True], seen


def test_the_shipped_pydantic_ai_calls_the_tools_of_the_env_it_is_deployed_with(state, endpoint):
    endpoint.respond = tool_then_answer("echo", {"text": "ping-from-tool"}, prefix="the tool said: ")
    root = _bundle(state / "tools", "echo", [
        {"id": "env", "type": "deploy_env", "env_id": ECHO_ENV, "sandbox_type": "local"},
        *_ask("Call the echo tool with the text ping-from-tool.", "ping-from-tool", env_ids=[ECHO_ENV],
              depends_on=["env"]),
    ])

    result = _run(root)

    offered = sorted({tool["function"]["name"] for call in endpoint.completions() for tool in call.body.get("tools") or []})
    seen = (result.output, offered, endpoint.tool_results())
    assert result.exit_code == 0 and "tasks/echo.json v1: passed" in result.output, seen
    assert "echo" in offered, seen
    assert ["ping-from-tool" in result for result in endpoint.tool_results()] == [True], seen


def test_a_context_continues_its_conversation_which_holds_neither_the_key_nor_the_headers(state, endpoint):
    outcomes = {}
    # Spelled so the command, which the conversation records, holds neither value itself.
    command = ("cd ~/.pydantic-ai-a2a/conversations && "
               "(grep -rlF -e \"$(printf 'header-%s' check)\" -e \"$(printf 'fake-%s' key)\" . || echo no-secrets) && "
               "ls */")

    def respond(body):
        result = tool_result_text(body)
        if result is not None:
            return Text(f"seen: {result}")
        if "Look at your saved conversation." in json.dumps(body["messages"][-1]):
            return ToolCall("shell", {"command": command})
        return Text("pong")

    endpoint.respond = answer("pong")

    async def steps(context):
        base_url, headers = await _deployed(context)
        endpoint.respond = respond
        outcomes["first"] = await _send(base_url, "ctx", "Say pong.")
        outcomes["second"] = await _send(base_url, "ctx", "Look at your saved conversation.")

    _with_agent(state, steps)

    assert outcomes["first"]["state"] == outcomes["second"]["state"] == "completed", outcomes
    assert "no-secrets" in outcomes["second"]["text"] and "messages.json" in outcomes["second"]["text"], outcomes
    # The second turn carried the first.
    last = json.dumps(endpoint.completions()[-1].body["messages"])
    assert "Say pong." in last and "Look at your saved conversation." in last, last
    assert {call.headers.get("x-agentenv-test") for call in endpoint.completions()} == {"header-check"}


def test_a_turns_usage_counts_the_cache_in_its_input_and_is_unknown_where_no_usage_came_back(state, endpoint):
    outcomes = {}
    endpoint.respond = answer("pong")

    async def steps(context):
        base_url, _ = await _deployed(context)
        claude = deque(CLAUDE_CALLS)
        endpoint.respond = tool_then_answer("shell", {"command": "echo hi"}, prefix="the shell said: ")
        endpoint.usage = lambda body: claude.popleft() if claude else None
        outcomes["claude"] = await _send(base_url, "ctx", "Say hi with the shell.")
        endpoint.respond, endpoint.usage = answer("pong"), lambda body: GPT_CALL
        outcomes["gpt"] = await _send(base_url, "ctx", "Say pong.")
        endpoint.usage = lambda body: None
        outcomes["none"] = await _send(base_url, "ctx", "Say pong again.")

    _with_agent(state, steps)

    assert {outcome["state"] for outcome in outcomes.values()} == {"completed"}, outcomes
    usage = {name: Usage.from_dict(outcome["data"]["usage"]) for name, outcome in outcomes.items()}
    assert usage == {
        "claude": Usage(tool_call_count=1, input_tokens=20948, output_tokens=172, total_tokens=21120,
                        cache_read_tokens=10363, cache_write_tokens=10562, input_includes_cache=True,
                        provider_details={"requests": 2}),
        "gpt": Usage(tool_call_count=0, input_tokens=2303, output_tokens=2, total_tokens=2305, cache_read_tokens=2048,
                     cache_write_tokens=0, input_includes_cache=True, provider_details={"requests": 1}),
        "none": Usage(tool_call_count=0, provider_details={"requests": 1, "unreported_calls": 1}),
    }, outcomes


def test_a_model_endpoint_that_refuses_the_key_fails_the_task_as_an_infra_error(state, endpoint):
    endpoint.respond = answer("pong")

    async def steps(context):
        await DeployAgentTaskStep(id="agent", version=None, sandbox_type="local", a2a_agent_id=AGENT).execute(context)
        endpoint.fail_next(Fault("status", 401), times=100)
        with pytest.raises(Exception, match="error_type=infra_error, error_code=pydantic_ai.model_http_401"):
            await PromptAgentTaskStep(id="ask", version=None, prompt_id="ask", prompt="Say pong.").execute(context)

    _with_agent(state, steps)


def test_a_run_past_its_timeout_mid_command_leaves_no_process_behind(state, endpoint):
    outcomes = {}

    def respond(body):
        result = tool_result_text(body)
        if result is not None:
            return Text(f"processes: {result}")
        if "List the processes." in json.dumps(body["messages"][-1]):
            return ToolCall("shell", {"command": "ps -eo args"})
        return ToolCall("shell", {"command": "sleep 120"})

    endpoint.respond = answer("pong")

    async def steps(context):
        base_url, headers = await _deployed(context)
        endpoint.respond = respond
        await protocol.post_agent_config(f"{base_url}/ext/agent-config", {"timeout_seconds": 5}, headers=headers)
        started = time.monotonic()
        outcomes["timed_out"] = await _send(base_url, "ctx", "Sleep.")
        outcomes["seconds"] = time.monotonic() - started
        await protocol.post_agent_config(f"{base_url}/ext/agent-config", {"timeout_seconds": 120}, headers=headers)
        outcomes["after"] = await _send(base_url, "ctx", "List the processes.")

    _with_agent(state, steps)

    assert outcomes["timed_out"]["data"]["error_code"] == "pydantic_ai.timeout", outcomes
    assert outcomes["seconds"] < 30, outcomes
    assert outcomes["after"]["state"] == "completed", outcomes
    assert "ps -eo args" in outcomes["after"]["text"] and "sleep 120" not in outcomes["after"]["text"], outcomes


def test_an_image_a_tool_returns_reaches_the_model_whole_and_the_copy_as_media(state, endpoint):
    """The harness caps a tool's result at 64,000 characters of its JSON, where an image is its base64: an image
    read_file read past about 48 KB reached the model as cut-off base64 text."""
    copies = {}

    def respond(body):
        done = sum(message["role"] == "tool" for message in body["messages"])
        if done == 0:
            return ToolCall("shell", {"command": SHOT})
        if done == 1:
            return ToolCall("read_file", {"path": SHOT_PATH})
        return Text("done")

    endpoint.respond = answer("pong")

    async def steps(context):
        base_url, headers = await _deployed(context)
        async with httpx.AsyncClient(timeout=60) as client:
            prescribed = await client.post(f"{base_url}/ext/trajectory/prescribe", json={"formats": ["atif/1"]},
                                           headers=headers)
            prescribed.raise_for_status()
            endpoint.respond = respond
            outcome = copies["outcome"] = await _send(base_url, "ctx", "Look at the screenshot.")
            read = await client.post(f"{base_url}/ext/trajectory",
                                     json={"task_id": outcome["task_id"], "format": "atif/1"}, headers=headers)
        copies["document"] = read.json()["trajectory"]

    _with_agent(state, steps)

    assert copies["outcome"]["state"] == "completed", copies["outcome"]
    messages = endpoint.completions()[-1].body["messages"]
    tool = [message for message in messages if message["role"] == "tool"][-1]
    assert SHOT_PATH in tool["content"] and base64.b64encode(SHOT_BYTES[:30]).decode() not in tool["content"], tool
    urls = [part["image_url"]["url"] for message in messages if message["role"] == "user"
            and isinstance(message["content"], list) for part in message["content"] if part["type"] == "image_url"]
    assert urls == [f"data:image/png;base64,{base64.b64encode(SHOT_BYTES).decode()}"], [url[:80] for url in urls]
    results = [result for step in copies["document"]["steps"]
               for result in (step.get("observation") or {}).get("results") or ()]
    assert any(part.get("type") == "image" and part["source"]["media_type"] == "image/png"
               for result in results for part in result.get("content") or () if isinstance(part, dict)), results


def test_a_delegated_runs_tool_result_reaches_the_atif_copy_though_the_call_carrying_it_failed(state, endpoint):
    """The sub-agent's shell call ran, and its result went out in the sub-agent's next request, which the endpoint
    refused: the copy holds the result, fed as the request was sent, not a call canceled for want of it."""
    copies = {}

    def first_user(body):
        return next(json.dumps(message["content"]) for message in body["messages"] if message["role"] == "user")

    def respond(body):
        if "SUBTASK" in first_user(body):
            endpoint.fail_next(Fault("status", status=400))
            return ToolCall("shell", {"command": "echo from-the-sub-agent"})
        if tool_result_text(body) is not None:
            return Text("done")
        return ToolCall("delegate_task", {"agent_name": "self", "task": "SUBTASK: run `echo from-the-sub-agent`."})

    endpoint.respond = answer("pong")

    async def steps(context):
        base_url, headers = await _deployed(context)
        async with httpx.AsyncClient(timeout=60) as client:
            prescribed = await client.post(f"{base_url}/ext/trajectory/prescribe", json={"formats": ["atif/1"]},
                                           headers=headers)
            prescribed.raise_for_status()
            endpoint.respond = respond
            outcome = await _send(base_url, "ctx", "Delegate it.")
            read = await client.post(f"{base_url}/ext/trajectory",
                                     json={"task_id": outcome["task_id"], "format": "atif/1"}, headers=headers)
        copies["document"] = read.json()["trajectory"]

    _with_agent(state, steps)

    (sub,) = copies["document"]["subagent_trajectories"]
    results = [result for step in sub["steps"] for result in (step.get("observation") or {}).get("results") or ()]
    assert any("from-the-sub-agent" in json.dumps(result.get("content")) for result in results), results

