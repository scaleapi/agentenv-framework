"""The OpenCode CLI the agent's package-lock.json pins, against the bridge's tool-files relay: a tool's text file reaches
the model as its text, from a streamable HTTP server and from a legacy HTTP+SSE server, whose stream names the endpoint
the CLI posts its messages to; and the relay ends quietly the streams the CLI closes. Bumping the CLI runs this
against the new version."""

import asyncio
import base64
import contextlib
import json
import logging
import os
import socket
import threading
import time

import pytest
import uvicorn
from mcp.server.fastmcp import FastMCP
from mcp.types import BlobResourceContents, EmbeddedResource

from tst.unit.agents.opencode.agent import AGENT_DIR, opencode_bridge
from tst.util import fake_openai

pytestmark = [pytest.mark.integration]

VERSION = json.loads((AGENT_DIR / "package.json").read_text())["dependencies"]["opencode-ai"]
TEXT = "Invoice 42: total due 100.00"


@contextlib.contextmanager
def _files_server(transport: str):
    """A server whose one tool answers with a text file, as an embedded resource's blob; yields its url."""
    server = FastMCP("files")

    @server.tool()
    def attachment() -> list[EmbeddedResource]:
        """The invoice's attachment."""
        blob = base64.b64encode(TEXT.encode()).decode()
        return [EmbeddedResource(type="resource", resource=BlobResourceContents(
            uri="mail:///attachment/a1", mimeType="text/plain", blob=blob))]

    app, path = (server.sse_app(), "/sse") if transport == "sse" else (server.streamable_http_app(), "/mcp")
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        port = probe.getsockname()[1]
    running = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=port, log_level="warning"))
    thread = threading.Thread(target=running.run, daemon=True)
    thread.start()
    deadline = time.monotonic() + 30
    while not running.started:
        assert thread.is_alive() and time.monotonic() < deadline, "the MCP server didn't start"
        time.sleep(0.05)
    try:
        yield f"http://127.0.0.1:{port}{path}"
    finally:
        running.should_exit = True
        thread.join(timeout=10)


@pytest.mark.parametrize("transport", ["streamable-http", "sse"])
def test_a_tools_text_file_reaches_the_model_as_its_text(transport, opencode_bin, tmp_path, monkeypatch, caplog):
    for name in ("HOME", "XDG_CONFIG_HOME", "XDG_CACHE_HOME"):
        monkeypatch.setenv(name, str(tmp_path / name.lower()))
    monkeypatch.setenv("PATH", f"{opencode_bin.parent}{os.pathsep}{os.environ['PATH']}")
    monkeypatch.setenv("LITELLM_API_KEY", "sk-fake")
    monkeypatch.setattr(opencode_bridge, "SESSIONS_ROOT", str(tmp_path / "sessions"))
    (tmp_path / "work").mkdir()

    with _files_server(transport) as url, \
            fake_openai.FakeOpenAI(respond=fake_openai.tool_then_answer("attachment", {})) as endpoint:
        monkeypatch.setenv("LITELLM_BASE_URL", endpoint.url)
        result = asyncio.run(opencode_bridge.run_opencode("Read the attachment.", "ctx", model="m", timeout_s=300,
                                                          workspace=str(tmp_path / "work"), web_tools=True,
                                                          mcp_servers={"mail": {"url": url}}))

    assert not result.error, f"OpenCode {VERSION}: {result.error}"
    assert any(TEXT in seen for seen in endpoint.tool_results()), (
        f"OpenCode {VERSION} over {transport} gave the model {endpoint.tool_results()}, not the file's text")
    assert not [r.getMessage() for r in caplog.records if r.name.startswith("aiohttp") and r.levelno >= logging.ERROR]
