"""The proxy's folder installed into a running container by its own install.sh, as install_agent installs it there. It
brings its own Python and serves; its bash runs commands with bash, or with sh in a container that has only sh (Alpine,
musl), and says which. The container installs this checkout's protocol, so the test covers the code beside it; its
extension routes take the control token the install was handed, as install_agent hands it; and its card offers its
native trajectory format, which its reads name, and atif/1, whose copy a run that prescribes it reads, refusing any
other."""

import os
import shutil
import subprocess
import time
import uuid
from pathlib import Path
from typing import Any

import httpx
import pytest
from agentenv_protocol import CONTROL_TOKEN_ENV
from agentenv_protocol.client import control_token_headers

import agent_env

pytestmark = [pytest.mark.integration]

AGENT_DIR = Path(agent_env.__file__).parent / "agents" / "agents" / "proxy"
PROTOCOL_DIR = Path(agent_env.__file__).parents[2] / "packages" / "agentenv-protocol"
PORT = 8000
NATIVE = "agentenv-proxy/v1"
ATIF = "atif/1"
TOKEN = "t" * 32
CONTROL_TOKEN = "c" * 32


@pytest.fixture(params=[("alpine:3.20", "sh"), ("debian:12-slim", "bash")], ids=["sh-only", "with-bash"])
def container(request):
    image, shell = request.param
    name = f"proxy-{shell}-{uuid.uuid4().hex[:8]}"
    started = subprocess.run(["docker", "run", "-d", "--name", name, "-p", f"127.0.0.1::{PORT}",
                              f"mirror.gcr.io/library/{image}", "sleep", "infinity"], capture_output=True, text=True)
    assert started.returncode == 0, started.stderr
    try:
        yield name, shell
    finally:
        subprocess.run(["docker", "rm", "-f", name], capture_output=True)


def test_installed_into_a_container_the_proxy_serves_and_its_bash_runs_the_shell_there(container, tmp_path):
    name, shell = container
    has_bash = subprocess.run(["docker", "exec", name, "sh", "-c", "command -v bash"], capture_output=True).returncode == 0
    assert has_bash == (shell == "bash")
    folder = tmp_path / "agent"
    folder.mkdir()
    for file in ("install.sh", "versions.sh", "a2a_server.py"):
        shutil.copy(AGENT_DIR / file, folder / file)
    (folder / "requirements.txt").write_text("agentenv-framework-protocol[agent] @ file:///tmp/protocol\n")
    subprocess.run(["docker", "cp", f"{PROTOCOL_DIR}/.", f"{name}:/tmp/protocol"], check=True, capture_output=True)

    subprocess.run(["bash", str(folder / "install.sh"), "container", name, str(PORT)], check=True,
                   env={**os.environ, CONTROL_TOKEN_ENV: CONTROL_TOKEN})

    base_url = f"http://{_published(name)}"
    with httpx.Client(base_url=base_url, timeout=30, headers=control_token_headers(CONTROL_TOKEN)) as client:
        _serving(client)
        card = client.get("/.well-known/agent.json").json()
        assert httpx.post(f"{base_url}/ext/proxy/claim", json={"token": TOKEN}, timeout=30).status_code == 401
        assert client.post("/ext/proxy/claim", json={"token": TOKEN}).status_code == 200
        assert client.post("/ext/trajectory/prescribe", json={"formats": [ATIF]}).status_code == 200
        task_id = _send(client, "go")
        tools = _proxy(client, "tools", task_id=task_id).json()["tools"]
        result = _done(client, task_id, {"kind": "bash", "command": "echo $0; echo out"})
        page = client.post("/ext/trajectory", json={"task_id": task_id, "after": 0, "format": NATIVE})
        refused = client.post("/ext/trajectory", json={"task_id": task_id, "after": 0, "format": "other/1"})
        _replied(client, task_id)
        copy = client.post("/ext/trajectory", json={"task_id": task_id, "format": ATIF})

    assert [tool["name"] for tool in tools] == ["bash"]
    assert tools[0]["description"].startswith(
        "Run a bash command where" if shell == "bash" else "Run a command where the agent works, as its user, in its "
                                                           "folder, with POSIX sh: this place has no bash")
    assert (result["exit_code"], result["stdout"]) == (0, f"{shell}\nout\n")
    (trajectory,) = [e for e in card["capabilities"]["extensions"] if e["uri"] == "urn:agentenv:trajectory/v1"]
    assert {k: trajectory["params"][k] for k in ("formats", "native", "default")} == {
        "formats": [NATIVE, ATIF], "native": NATIVE, "default": NATIVE}
    assert (page.status_code, page.json()["format"]) == (200, NATIVE)
    assert (refused.status_code, refused.json()["error"]["code"]) == (400, "format_not_offered")
    assert (copy.status_code, copy.json()["format"]) == (200, ATIF), copy.text
    [action] = [step for step in copy.json()["trajectory"]["steps"] if step.get("tool_calls")]
    assert (action["llm_call_count"], action["tool_calls"][0]["function_name"]) == (0, "bash")
    assert action["observation"]["results"][0]["content"] == f"{shell}\nout\n"


def _published(container: str) -> str:
    return subprocess.run(["docker", "port", container, str(PORT)], check=True, capture_output=True,
                          text=True).stdout.splitlines()[0]


def _serving(client: httpx.Client) -> None:
    deadline = time.monotonic() + 120
    while True:
        try:
            if client.get("/.well-known/agent.json").status_code == 200:
                return
        except httpx.TransportError:
            pass
        assert time.monotonic() < deadline, "the proxy never served its card"
        time.sleep(1)


def _send(client: httpx.Client, text: str) -> str:
    response = client.post("/a2a", json={
        "jsonrpc": "2.0", "id": "1", "method": "message/send",
        "params": {"message": {"kind": "message", "messageId": f"message-{text}", "role": "user",
                               "contextId": "context-1", "parts": [{"kind": "text", "text": text}]},
                   "configuration": {"blocking": False}},
    })
    return response.json()["result"]["id"]


def _proxy(client: httpx.Client, operation: str, **body: Any) -> httpx.Response:
    return client.post(f"/ext/proxy/{operation}", json={"token": TOKEN, **body})


def _replied(client: httpx.Client, task_id: str) -> None:
    assert _proxy(client, "reply", task_id=task_id, parts=[{"kind": "text", "text": "Done."}]).status_code == 200
    deadline = time.monotonic() + 30
    while client.post("/a2a", json={"jsonrpc": "2.0", "id": "1", "method": "tasks/get", "params": {"id": task_id}}
                      ).json()["result"]["status"]["state"] != "completed":
        assert time.monotonic() < deadline, "the turn never completed"
        time.sleep(0.2)


def _done(client: httpx.Client, task_id: str, action: dict[str, Any]) -> dict[str, Any]:
    state = _proxy(client, "act", task_id=task_id, action_id="a1", action=action).json()
    while not state["done"]:
        state = _proxy(client, "result", action_id="a1").json()
    return state["result"]
