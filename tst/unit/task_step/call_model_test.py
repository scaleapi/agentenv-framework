"""A model step against a local endpoint, including the wire body and the stored run."""

import asyncio
import base64
import json
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from types import SimpleNamespace

import httpx
import pytest
from pytest_socket import enable_socket, socket_allow_hosts

from agent_env.config.model import ModelConfig
from agent_env.runner.local_runner import LocalRunner
from agent_env.runner.runner import RunStatus
from agent_env.task import Task
from agent_env.task_step import CallModelTaskStep, TaskStepContext
from agent_env.task_step.registry import get_task_step_registry


def chat(content, **fields):
    return {"choices": [{"message": {"role": "assistant", "content": content, **fields}}]}


@pytest.fixture
def endpoint(monkeypatch):
    enable_socket()
    socket_allow_hosts(["127.0.0.1"], allow_unix_socket=True)
    state = SimpleNamespace(requests=[], answers=[], cost="0.012")

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            state.requests.append((self.path, body, self.headers))
            reply = state.answers.pop(0)
            reply.setdefault("usage", {"prompt_tokens": 10, "completion_tokens": 3, "total_tokens": 13})
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            if state.cost is not None:
                self.send_header("x-litellm-response-cost", state.cost)
            self.end_headers()
            self.wfile.write(json.dumps(reply).encode())

    with ThreadingHTTPServer(("127.0.0.1", 0), Handler) as server:
        state.host = f"127.0.0.1:{server.server_port}"
        state.url = "http://" + state.host
        monkeypatch.setenv("LITELLM_BASE_URL", state.url + "/v1/")
        monkeypatch.setenv("LITELLM_API_KEY", "local")
        worker = threading.Thread(target=server.serve_forever, args=(0.02,), daemon=True)
        worker.start()
        try:
            yield state
        finally:
            server.shutdown()
            worker.join()


@pytest.mark.asyncio
async def test_registered_step_runs_from_storage_and_records_its_call(local_stores, endpoint):
    endpoint.answers.append(chat("done"))
    cls = get_task_step_registry()["call_model"]
    assert cls is CallModelTaskStep
    step = cls("write", None, model="example/m", system_prompt="Be brief", prompt="go", result_id="answer",
               settings={"temperature": 0, "max_tokens": 17, "top_p": 0.9,
                         "extra_headers": {"X-Flag": "yes"}, "extra_body": {"seed": 8}})
    assert cls.from_dict(step.to_dict()).to_dict() == step.to_dict()
    task = Task.put(id="example", steps=[step])
    runner = LocalRunner(workers=1)
    await runner.start()
    try:
        handle = await runner.submit(task.id, task.version)
        async with asyncio.timeout(30):
            while not (record := await runner.status(handle.run_id)) or not record.status.is_terminal:
                await asyncio.sleep(0.02)
        assert record.status == RunStatus.COMPLETED, record
    finally:
        await runner.stop()
    metadata = Task.get_instance(handle.instance_id).context["metadata"]
    assert metadata["model_results"]["answer"] == {
        "content": "done", "parsed": None, "reasoning_content": None, "trace": None, "images": None,
        "model": "example/m", "endpoint_host": endpoint.host, "role": "generator", "calls": 1}
    assert metadata["model_endpoints"]["generator"]["write"] == {"model": "example/m", "endpoint_host": endpoint.host}
    [usage] = metadata["step_usage"]["write"]
    assert (usage["turns"], usage["input_tokens"], usage["cost_usd"]) == (1, 10, 0.012)
    [(path, body, headers)] = endpoint.requests
    assert path == "/v1/chat/completions"
    assert headers["Authorization"] == "Bearer local" and headers["X-Flag"] == "yes"
    assert body == {"model": "example/m", "temperature": 0, "max_tokens": 17, "top_p": 0.9, "seed": 8,
                    "messages": [{"role": "system", "content": [{"type": "text", "text": "Be brief"}]},
                                 {"role": "user", "content": [{"type": "text", "text": "go"}]}]}


@pytest.mark.asyncio
async def test_schema_correction_and_restart_count_every_call_and_apply_overrides(endpoint):
    endpoint.answers.extend([chat('{"n":"bad"}'), chat("invalid"), chat('<think>checked</think>\n```json\n{"n":3}\n```')])
    context = TaskStepContext(metadata={"user_overrides": {
        "role_models": {"translator": "run"}, "role_endpoints": {"translator": endpoint.url},
        "translator_litellm_api_key": "override", "step_params": {"translate": {"model": "final", "prompt": "go"}}}})
    schema = {"type": "object", "properties": {"n": {"type": "integer"}}, "required": ["n"]}
    step = CallModelTaskStep("translate", model="stored", role="translator", prompt="old",
                             api_base="http://unused.test", response_format={"type": "json_object"},
                             output_schema=schema, max_correction_steps=1, max_restarts=1,
                             extract_reasoning_content=True, with_trace="all_messages")
    await step.execute(context)
    first, correction, restart = endpoint.requests
    assert first[1] == restart[1] == {"model": "final", "response_format": {"type": "json_object"},
                                    "messages": [{"role": "user", "content": [{"type": "text", "text": "go"}]}]}
    assert first[2]["Authorization"] == "Bearer override"
    assert "integer" in correction[1]["messages"][-1]["content"][0]["text"]
    result = context.metadata["model_results"]["translate"]
    assert result["parsed"] == {"n": 3} and result["reasoning_content"] == "checked"
    assert len(result["trace"]) == 2 and result["calls"] == 3
    assert "think" not in result["content"] and step.prompt == "old"
    [entry] = context.metadata["step_usage"]["translate"]
    assert (entry["role"], entry["turns"], entry["input_tokens"]) == ("translator", 3, 30)
    assert entry["cost_usd"] == pytest.approx(0.036)


@pytest.mark.asyncio
async def test_exhausted_correction_budget_keeps_usage(endpoint):
    endpoint.answers.append(chat("not JSON"))
    ctx = TaskStepContext()
    step = CallModelTaskStep("parse", model="test", prompt="go", output_schema={})
    with pytest.raises(json.JSONDecodeError):
        await step.execute(ctx)
    assert ctx.metadata["step_usage"]["parse"][0]["turns"] == 1
    assert "model_results" not in ctx.metadata



_PNG = "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mNk+A8AAQUBAScY42YAAAAASUVORK5CYII="
_URI = "data:image/png;base64," + _PNG


@pytest.mark.asyncio
async def test_image_inputs_keep_wire_order_and_explicit_messages(endpoint, tmp_path):
    path = tmp_path / "some image.png"
    path.write_bytes(base64.b64decode(_PNG))
    url = "https://example.test/sample.png"
    endpoint.answers.append(chat("small", reasoning_content="inspected"))
    original = [{"role": "system", "content": "describe"}]
    step = CallModelTaskStep("describe", messages=original, model="vision", prompt="size?",
                             images=[url, str(path), path.as_uri(), _PNG, _URI],
                             with_trace="last_message", extract_reasoning_content=True)
    result = (await step.execute(TaskStepContext())).metadata["model_results"]["describe"]
    assert result["trace"] == [{"role": "assistant", "content": [{"type": "text", "text": "small"}],
                                "reasoning_content": "inspected"}]
    assert result["reasoning_content"] == "inspected"
    blocks = [{"type": "image_url", "image_url": {"url": item}} for item in [url, _URI, _URI, _URI, _URI]]
    assert endpoint.requests[0][1]["messages"] == original + [
        {"role": "user", "content": [*blocks, {"type": "text", "text": "size?"}]}]


@pytest.mark.asyncio
@pytest.mark.parametrize("mode", ["generation", "chat", "content"])
async def test_images_are_kept_verbatim(endpoint, tmp_path, mode):
    if mode == "generation":
        answer = {"data": [{"b64_json": _PNG}]}
    elif mode == "chat":
        answer = chat("ok", images=[{"image_url": {"url": _URI}}])
    else:
        answer = chat([{"type": "text", "text": "ok"}, {"type": "image_url", "image_url": {"url": _URI}}])
    endpoint.answers.extend([answer, answer])
    options = {"image_generation": True} if mode == "generation" else {"modalities": ["image", "text"]}
    step = CallModelTaskStep("draw", model="paint", prompt="a tree", output_dir=str(tmp_path), **options)
    ctx = await step.execute(TaskStepContext())
    [saved] = ctx.metadata["model_results"]["draw"]["images"]
    assert Path(saved).is_relative_to(tmp_path) and Path(saved).read_bytes() == base64.b64decode(_PNG)
    assert ctx.metadata["step_usage"]["draw"][0]["cost_usd"] == 0.012
    [(path, body, _)] = endpoint.requests
    if mode == "generation":
        assert path == "/v1/images/generations" and body == {"model": "paint", "prompt": "a tree"}
    else:
        assert path == "/v1/chat/completions" and body["modalities"] == ["image", "text"]
        assert ctx.metadata["model_results"]["draw"]["content"] == "ok"
    step = CallModelTaskStep("inline", model="paint", prompt="a tree", **options)
    inline = (await step.execute(TaskStepContext())).metadata["model_results"]["inline"]
    assert inline["images"] == [_PNG if mode == "generation" else _URI]



_SERVER = """
from mcp.server.fastmcp import FastMCP

server = FastMCP("tools")

@server.tool()
def echo(word: str) -> str:
    return word.upper()

@server.tool()
def other() -> str:
    return "not requested"

server.run(transport="stdio")
"""
_TOOL = {"type": "function", "id": "t1", "function": {"name": "echo", "arguments": '{"word":"hello"}'}}


@pytest.mark.asyncio
async def test_stdio_tool_loop_keeps_tool_ids_and_counts_both_replies(endpoint):
    endpoint.answers.extend([chat(None, tool_calls=[_TOOL], reasoning_content="check"), chat("HELLO")])
    step = CallModelTaskStep("use", model="tools", prompt="call echo", max_tool_call_turns=1,
                             mcp_servers={"example": {"command": sys.executable, "args": ["-c", _SERVER]}},
                             allow_tools=["echo"], with_trace="all_messages")
    ctx = await step.execute(TaskStepContext())
    [first, second] = [request[1] for request in endpoint.requests]
    [tool] = first["tools"]
    assert tool["function"]["name"] == "echo" and tool["type"] == "function"
    assert tool["function"]["parameters"]["required"] == ["word"]
    assert second["messages"][1:] == [
        {"role": "assistant", "content": [{"type": "text", "text": ""}], "tool_calls": [_TOOL],
         "reasoning_content": "check"},
        {"role": "tool", "tool_call_id": "t1", "content": [{"type": "text", "text": "HELLO"}]}]
    result = ctx.metadata["model_results"]["use"]
    assert result["trace"][:-1] == second["messages"] and result["content"] == "HELLO"
    assert ctx.metadata["step_usage"]["use"][0]["turns"] == result["calls"] == 2


@pytest.mark.asyncio
async def test_unrequested_tools_cannot_run(endpoint):
    endpoint.answers.append(chat(None, tool_calls=[_TOOL]))
    step = CallModelTaskStep("use", model="tools", prompt="go")
    ctx = TaskStepContext()
    with pytest.raises(ValueError, match="tool turn limit"):
        await step.execute(ctx)
    assert ctx.metadata["step_usage"]["use"][0]["turns"] == 1



@pytest.mark.asyncio
async def test_per_call_headers_preserve_configured_headers_and_resolve_templates(local_stores, endpoint, monkeypatch):
    monkeypatch.setattr(local_stores, "_model_cfg", ModelConfig(roles={"generator": "default"},
                                                               headers={"X-Project": "one", "X-Override": "old"}))
    monkeypatch.setenv("TAG", "new")
    endpoint.answers.append(chat("ok"))
    step = CallModelTaskStep("s", prompt="go", settings={"extra_headers": {"x-override": "${env:TAG}"}})
    ctx = await step.execute(TaskStepContext())
    [(_, body, headers)] = endpoint.requests
    assert body["model"] == "default" and headers["X-Project"] == "one" and headers.get_all("X-Override") == ["new"]
    assert "new" not in json.dumps(ctx.metadata)


@pytest.mark.asyncio
async def test_timed_out_call_records_an_unreported_turn(endpoint, monkeypatch):
    async def timed_out(*args, **kwargs):
        raise httpx.ReadTimeout("no answer")

    monkeypatch.setattr(httpx.AsyncClient, "post", timed_out)
    ctx = TaskStepContext()
    with pytest.raises(httpx.ReadTimeout):
        await CallModelTaskStep("s", prompt="hello", model="test").execute(ctx)
    [entry] = ctx.metadata["step_usage"]["s"]
    assert entry["turns"] == 1 and entry["cost_usd"] is None


@pytest.mark.parametrize("options", [
    {"role": ""}, {"with_trace": "unknown"}, {"max_tool_call_turns": -1}, {"max_restarts": -1},
    {"timeout_seconds": 0}, {"output_schema": {"type": "invalid"}}, {"settings": {"api_base": "other"}},
    {"image_generation": True, "messages": [{"role": "user", "content": "what?"}]},
])
def test_invalid_call_settings_are_caught_before_running(options):
    assert CallModelTaskStep("s", prompt="go", **options).config_problems()

