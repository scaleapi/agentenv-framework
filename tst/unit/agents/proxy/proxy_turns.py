"""Two turns of one conversation driven through the proxy in process, its env's tools answered in process, and the
spans it records for them, each span's times replaced by its place so two recordings compare. The first turn's model
calls are recorded: an Anthropic message with signed and redacted thinking, an env tool that returns a screenshot, and
an OpenAI message as LiteLLM gives one, its two thinking blocks signed and a call without an id among two alike. The
second turn records none. Run as a script to write the spans the installed proxy records:
``python tst/unit/agents/proxy/proxy_turns.py OUT``."""
from __future__ import annotations

import base64
import contextlib
import hashlib
import json
import struct
import sys
import tempfile
import time
import zlib
from pathlib import Path
from typing import Any

from starlette.testclient import TestClient

from agentenv_protocol.a2a_agent import proxy
from agentenv_protocol.a2a_agent.proxy import ProxyAgent
from agentenv_protocol.tool_client import ToolResult
from agentenv_protocol.types import EnvironmentTool

TOKEN = "t" * 32
SIGNATURE = "EqQBCkYIBxgCKkB+c2lnbmVkLWJ5LXRoZS1wcm92aWRlcg=="
DATA = "EmwKAhgBEgyHw4mFnZbN2tUkRxsaDKqz+cmVkYWN0ZWQ="
ANTHROPIC = {"role": "assistant", "content": [
    {"type": "thinking", "thinking": "Check the list first.", "signature": SIGNATURE},
    {"type": "redacted_thinking", "data": DATA},
    {"type": "text", "text": "Adding it."},
    {"type": "tool_use", "id": "toolu_1", "name": "add_item", "input": {"item": "crate"}},
    {"type": "tool_use", "id": "toolu_2", "name": "shot", "input": {}},
    {"type": "tool_use", "id": "toolu_3", "name": "bash", "input": {"command": "echo hi"}}]}
LITELLM = {"role": "assistant", "content": "Two more.", "reasoning_content": "First.\n\nSecond.",
           "thinking_blocks": [{"type": "thinking", "thinking": "First.", "signature": "c2lnLTE="},
                               {"type": "thinking", "thinking": "Second.", "signature": "c2lnLTI="}],
           "tool_calls": [
               {"type": "function", "function": {"name": "bash", "arguments": '{"command": "exit 3"}'}},
               {"id": "c1", "type": "function", "function": {"name": "add_item", "arguments": '{"item": "box"}'}},
               {"id": "c2", "type": "function", "function": {"name": "add_item", "arguments": '{"item": "box"}'}}]}
#: The call ids the recorded messages give; the proxy names a call given none itself.
GIVEN_IDS = {"toolu_1", "toolu_2", "toolu_3", "c1", "c2"}


def png(width: int, height: int) -> bytes:
    """A PNG of noise, so its base64 is long enough for a judge's image stripping to find."""
    def chunk(kind: bytes, body: bytes) -> bytes:
        return struct.pack(">I", len(body)) + kind + body + struct.pack(">I", zlib.crc32(kind + body))

    noise = b"".join(hashlib.sha256(bytes([row])).digest()[:width * 3] for row in range(height))
    rows = b"".join(b"\x00" + noise[row * width * 3:(row + 1) * width * 3] for row in range(height))
    return (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0))
            + chunk(b"IDAT", zlib.compress(rows)) + chunk(b"IEND", b""))


SHOT = png(10, 10)


class _InProcess(ProxyAgent):
    """The proxy with one env server, ``items``, answered here."""

    async def _listed(self, turn: Any, server: str) -> list[EnvironmentTool]:
        return [EnvironmentTool(name="add_item", inputSchema={"type": "object",
                                                               "properties": {"item": {"type": "string"}}}),
                EnvironmentTool(name="shot", inputSchema={"type": "object", "properties": {}})]

    async def _called(self, turn: Any, action: Any) -> ToolResult:
        if action.name == "shot":
            return ToolResult(content=[{"type": "text", "text": "The page."},
                                       {"type": "image", "data": base64.b64encode(SHOT).decode(),
                                        "mimeType": "image/png"}])
        return ToolResult(content=[{"type": "text", "text": json.dumps({"added": action.arguments["item"]})}])


def record() -> list[list[dict[str, Any]]]:
    """Each turn's spans, as the installed proxy records them."""
    skills = proxy.SKILLS_DIR
    with tempfile.TemporaryDirectory() as folder, contextlib.chdir(folder):
        proxy.SKILLS_DIR = Path(folder) / "skills"
        try:
            return _recorded()
        finally:
            proxy.SKILLS_DIR = skills


def _recorded() -> list[list[dict[str, Any]]]:
    with TestClient(_InProcess(long_poll_seconds=0.2).create_app()) as client:
        assert client.post("/ext/proxy/claim", json={"token": TOKEN}).status_code == 200
        assert client.post("/ext/mcp-config", json={"url": "http://items.test/mcp", "name": "items"}
                           ).status_code == 200
        first = _send(client, "Add a crate, look at the page and check the shell.")
        _record(client, first, ANTHROPIC, model="claude-x", usage={
            "input_tokens": 3, "output_tokens": 9, "cache_read_input_tokens": 100,
            "cache_creation_input_tokens": 20})
        _act(client, first, "a1", _tool("add_item", item="crate"))
        _act(client, first, "a2", _tool("shot"))
        _act(client, first, "a3", {"kind": "bash", "command": "echo hi"})
        _record(client, first, LITELLM, model="claude-x", usage={"prompt_tokens": 150, "completion_tokens": 12})
        _act(client, first, "a4", {"kind": "bash", "command": "exit 3"})
        _act(client, first, "a5", _tool("add_item", item="box"))
        _act(client, first, "a6", _tool("add_item", item="box"))
        _record(client, first, "Done.", model="claude-x", usage={"prompt_tokens": 170, "completion_tokens": 2})
        _reply(client, first, "Done.")
        second = _send(client, "Once more.")
        _act(client, second, "a7", {"kind": "bash", "command": "echo again"})
        _reply(client, second, "Again.")
        return [_placed(client.post("/ext/trajectory", json={"task_id": task_id}).json()["trajectory"])
                for task_id in (first, second)]


def _send(client: TestClient, text: str) -> str:
    message = {"kind": "message", "messageId": text, "role": "user", "contextId": "ctx",
               "parts": [{"kind": "text", "text": text}]}
    response = client.post("/a2a", json={"jsonrpc": "2.0", "id": "1", "method": "message/send",
                                         "params": {"message": message, "configuration": {"blocking": False}}})
    return response.json()["result"]["id"]


def _proxy(client: TestClient, operation: str, **body: Any) -> Any:
    response = client.post(f"/ext/proxy/{operation}", json={"token": TOKEN, **body})
    assert response.status_code == 200, response.text
    return response.json()


def _record(client: TestClient, task_id: str, message: Any, **body: Any) -> None:
    _proxy(client, "record", task_id=task_id, message=message, **body)


def _tool(name: str, **arguments: Any) -> dict[str, Any]:
    return {"kind": "tool", "server": "items", "name": name, "arguments": arguments}


def _act(client: TestClient, task_id: str, action_id: str, action: dict[str, Any]) -> None:
    state = _proxy(client, "act", task_id=task_id, action_id=action_id, action=action)
    while not state["done"]:
        state = _proxy(client, "result", action_id=action_id)


def _reply(client: TestClient, task_id: str, text: str) -> None:
    _proxy(client, "reply", task_id=task_id, parts=[{"kind": "text", "text": text}])
    deadline = time.monotonic() + 10
    while client.post("/a2a", json={"jsonrpc": "2.0", "id": "1", "method": "tasks/get", "params": {"id": task_id}}
                      ).json()["result"]["status"]["state"] != "completed":
        assert time.monotonic() < deadline
        time.sleep(0.02)


def _placed(spans: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [{**span, "start_time": f"2026-01-01T00:{index:02d}:00Z", "end_time": f"2026-01-01T00:{index:02d}:30Z"}
            for index, span in enumerate(spans)]


if __name__ == "__main__":
    Path(sys.argv[1]).write_text(json.dumps(record(), indent=1) + "\n")
