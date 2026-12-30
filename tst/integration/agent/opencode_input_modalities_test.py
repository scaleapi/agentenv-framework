"""The OpenCode CLI the agent's package-lock.json pins, given an MCP tool whose result has an image, for a model that
declares image input and for one that doesn't, against an endpoint that refuses a request with an image part (HTTP
400), as a text-only model's endpoint does. A model declaring text alone gets the CLI's note in the image's place and
finishes its turn; one declaring images sends the image and fails. Bumping the CLI runs this against the new version."""

import asyncio
import contextlib
import json
import os
import threading
import time

import pytest
import uvicorn
from mcp.server.fastmcp import FastMCP
from mcp.types import ImageContent, TextContent

from tst.unit.agents.opencode.agent import AGENT_DIR, opencode_bridge
from tst.util import fake_openai

pytestmark = [pytest.mark.integration]

VERSION = json.loads((AGENT_DIR / "package.json").read_text())["dependencies"]["opencode-ai"]
TEXT = '{"ok": true, "name": "shot.png"}'
PNG = "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mNk+M9QDwADhgGAWjR9awAAAABJRU5ErkJggg=="
# What the pinned CLI puts in a tool result in place of an image for a model that doesn't declare image input.
NO_IMAGE_NOTE = "Cannot read image"


@contextlib.contextmanager
def _image_server():
    """A streamable HTTP server whose one tool answers with a text part and an image, as a file-reading tool does on
    an image file; yields its url."""
    server = FastMCP("files")

    @server.tool()
    def read_file() -> list[TextContent | ImageContent]:
        """Read the shared file."""
        return [TextContent(type="text", text=TEXT), ImageContent(type="image", data=PNG, mimeType="image/png")]

    running = uvicorn.Server(uvicorn.Config(server.streamable_http_app(), host="127.0.0.1", port=0,
                                            log_level="warning"))
    thread = threading.Thread(target=running.run, daemon=True)
    thread.start()
    deadline = time.monotonic() + 30
    while not running.started:
        assert thread.is_alive() and time.monotonic() < deadline, "the MCP server didn't start"
        time.sleep(0.05)
    port = running.servers[0].sockets[0].getsockname()[1]
    try:
        yield f"http://127.0.0.1:{port}/mcp"
    finally:
        running.should_exit = True
        thread.join(timeout=10)


def _has_image(body: dict) -> bool:
    return "image_url" in json.dumps(body)


def _read_once(body: dict) -> fake_openai.Text | fake_openai.ToolCall:
    """Call the read_file tool, then answer once a tool result is in the history: the CLI follows a tool result that
    has media with a user message carrying that media, so the tool result needn't be the last message."""
    if any(message.get("role") == "tool" for message in body.get("messages") or []):
        return fake_openai.Text("done")
    names = [tool["function"]["name"] for tool in body.get("tools") or [] if tool["function"]["name"].endswith("read_file")]
    return fake_openai.ToolCall(names[0], {}) if names else fake_openai.Text("title")


@pytest.mark.parametrize("model, modalities, text_only", [
    ("bedrock/us.amazon.ergo-1.0", None, True),
    ("fireworks_ai/kimi-k3", "text", True),
    ("fireworks_ai/kimi-k3", None, False),
])
def test_a_tools_image_reaches_only_a_model_that_declares_image_input(model, modalities, text_only, opencode_bin,
                                                                       tmp_path, monkeypatch):
    for name in ("HOME", "XDG_CONFIG_HOME", "XDG_CACHE_HOME"):
        monkeypatch.setenv(name, str(tmp_path / name.lower()))
    monkeypatch.setenv("PATH", f"{opencode_bin.parent}{os.pathsep}{os.environ['PATH']}")
    monkeypatch.setenv("LITELLM_API_KEY", "sk-fake")
    monkeypatch.setenv("OPENCODE_API_ERROR_RETRIES", "0")
    if modalities is None:
        monkeypatch.delenv("OPENCODE_INPUT_MODALITIES", raising=False)
    else:
        monkeypatch.setenv("OPENCODE_INPUT_MODALITIES", modalities)
    monkeypatch.setattr(opencode_bridge, "SESSIONS_ROOT", str(tmp_path / "sessions"))
    (tmp_path / "work").mkdir()

    with _image_server() as url, \
            fake_openai.FakeOpenAI(respond=_read_once) as endpoint:
        endpoint.fail_next(fake_openai.Fault("status", status=400), times=100, when=_has_image)
        monkeypatch.setenv("LITELLM_BASE_URL", endpoint.url)
        result = asyncio.run(opencode_bridge.run_opencode("Read the shared file.", "ctx", model=model, timeout_s=300,
                                                          workspace=str(tmp_path / "work"), web_tools=True,
                                                          mcp_servers={"files": {"url": url}}))

    imaged = [seen for seen in endpoint.completions() if _has_image(seen.body)]
    if text_only:
        assert not result.error, f"OpenCode {VERSION}, {model}: {result.error}"
        assert not imaged, f"OpenCode {VERSION} sent text-only {model} an image part"
        last = json.dumps(endpoint.completions()[-1].body["messages"])
        assert json.dumps(TEXT)[1:-1] in last and NO_IMAGE_NOTE in last, (
            f"OpenCode {VERSION} gave {model} {last}, not the tool's text and the note in the image's place")
    else:
        assert imaged, f"OpenCode {VERSION} didn't send {model}, which declares image input, the tool's image"
        assert result.error, f"OpenCode {VERSION}: the endpoint refused {model}'s image, yet the turn succeeded"
