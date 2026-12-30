"""Record the proxy's ATIF fixtures (``tst/data/proxy_atif``) again, and check what a replay of them sends back. A
driver plays each scenario's turns through the proxy served here with atif/1 prescribed, as a trainer's driver does:
each model call made through the LiteLLM proxy and recorded with its message, model and usage, each call the model made
run as an action. For each turn it writes the atif/1 final read's turn context, the proxy's spans (the native final
read) and the usage the turn reported. Then it rebuilds the conversation from the copy with ``ProxyAtif.from_atif``,
through the results of the latest call that thought, and sends it back for the next call: through the scenario's own
route, and through chat completions, whose provider takes it only with that thinking's signature as the model gave it
(a LiteLLM proxy's messages route may send thinking on unchecked), so the same conversation with the signature changed
must be refused there.

The scenarios: ``messages`` (two coding turns of one conversation through Anthropic's Messages API, with thinking),
``chat`` (a coding turn through the OpenAI chat API, its thinking the blocks LiteLLM gives), ``browser`` (Playwright
MCP's screenshot returned to the model as an image) and ``unrecorded`` (a turn whose driver records no model call).
Needs Docker for ``browser``. Run by hand from a checkout with agent-env installed:

    LITELLM_BASE_URL=... LITELLM_API_KEY=... python tst/manual/proxy_atif/record.py [--only a,b] [--model M]
    python tst/unit/agents/proxy/test_proxy_atif_recorded.py

The key is never written: every text is masked, and the endpoint is named as ``http://litellm.test``."""
from __future__ import annotations

import argparse
import contextlib
import json
import os
import subprocess
import sys
import tempfile
import time
import uuid
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

import httpx
from starlette.testclient import TestClient

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO))

from agentenv_protocol.a2a_agent import proxy  # noqa: E402
from agentenv_protocol.a2a_agent.proxy import ProxyAgent  # noqa: E402
from agentenv_protocol.a2a_agent.proxy_atif import CALL_ID, ProxyAtif  # noqa: E402
from agentenv_protocol.atif import FORMAT, errors_in, validate  # noqa: E402

OUT = REPO / "tst" / "data" / "proxy_atif"
TOKEN = uuid.uuid4().hex
SECRET = os.environ.get("LITELLM_API_KEY", "")
ENDPOINT = "http://litellm.test"
PLAYWRIGHT_MCP = ("mcr.microsoft.com/playwright/mcp:v0.0.86"
                  "@sha256:2dfc17e08e8db54678ec965ce9ffb4100be0aa68135774d761bac9035ceb6668")
BROWSER_PORT = 18931
CODING = ["Create hello.py that prints the sum of the integers 1 to 100, run it with python3 using the bash tool, and "
          "reply with only the number it prints.",
          "Now change it to sum 1 to 1000, run it again, and reply with only the number."]
SCENARIOS: dict[str, dict[str, Any]] = {
    "messages": {"api": "messages", "prompts": CODING},
    "chat": {"api": "chat", "prompts": CODING[:1]},
    "browser": {"api": "messages", "browser": True, "prompts": [
        "Use the browser tools to open https://example.com, then call the screenshot tool with no filename so the "
        "image comes back to you, and reply with the main heading you see in it."]},
    "unrecorded": {"api": None, "prompts": ["Run echo hi."]},
}
THINKING = {"type": "enabled", "budget_tokens": 1024}


def mask(text: str) -> str:
    text = text.replace(SECRET, "***") if SECRET else text
    parts = urlsplit(os.environ.get("LITELLM_BASE_URL", ""))
    if parts.netloc:
        text = text.replace(f"{parts.scheme}://{parts.netloc}", ENDPOINT)
        if parts.hostname in text:
            raise SystemExit(f"the endpoint's host {parts.hostname} is still in what would be written")
    return text


class Model:
    """The LiteLLM proxy, called as a trainer's driver calls its model."""

    def __init__(self, name: str) -> None:
        self.name = name
        self.http = httpx.Client(base_url=os.environ["LITELLM_BASE_URL"].rstrip("/"), timeout=300,
                                 headers={"Authorization": f"Bearer {SECRET}"})

    def messages(self, system: str | None, messages: list[dict], tools: list[dict]) -> httpx.Response:
        body = {"model": self.name, "max_tokens": 4096, "thinking": THINKING, "messages": messages,
                **({"system": system} if system else {}),
                **({"tools": [{"name": t["name"], "description": t.get("description") or t["name"],
                               "input_schema": t.get("input_schema") or {"type": "object"}} for t in tools]}
                   if tools else {})}
        return self.http.post("/v1/messages", json=body, headers={"anthropic-version": "2023-06-01"})

    def chat(self, messages: list[dict], tools: list[dict]) -> httpx.Response:
        body = {"model": self.name, "max_tokens": 4096, "thinking": THINKING, "messages": messages,
                **({"tools": [{"type": "function", "function": {
                    "name": t["name"], "description": t.get("description") or t["name"],
                    "parameters": t.get("input_schema") or {"type": "object"}}} for t in tools]} if tools else {})}
        return self.http.post("/chat/completions", json=body)


class Driver:
    """The proxy in process, driven over its routes."""

    def __init__(self, client: TestClient) -> None:
        self.client = client
        self.actions = 0
        self.offered: list[dict] = []

    def proxy(self, operation: str, **body: Any) -> dict[str, Any]:
        response = self.client.post(f"/ext/proxy/{operation}", json={"token": TOKEN, **body})
        if response.status_code != 200:
            raise RuntimeError(f"{operation} answered {response.status_code}: {mask(response.text)[:500]}")
        return response.json()

    def send(self, context_id: str, text: str) -> str:
        message = {"kind": "message", "messageId": uuid.uuid4().hex, "role": "user", "contextId": context_id,
                   "parts": [{"kind": "text", "text": text}]}
        sent = self.client.post("/a2a", json={"jsonrpc": "2.0", "id": "1", "method": "message/send",
                                              "params": {"message": message, "configuration": {"blocking": False}}})
        return sent.json()["result"]["id"]

    def act(self, task_id: str, action: dict[str, Any]) -> dict[str, Any]:
        self.actions += 1
        action_id = f"action-{self.actions}"
        state = self.proxy("act", task_id=task_id, action_id=action_id, action=action)
        while not state["done"]:
            state = self.proxy("result", action_id=action_id)
        return state["result"]

    def run_call(self, task_id: str, tools: dict[str, dict], name: str, arguments: dict) -> dict[str, Any]:
        server = tools[name].get("server")
        if server is None:
            timeout = {"timeout_seconds": arguments["timeout"]} if arguments.get("timeout") else {}
            return self.act(task_id, {"kind": "bash", "command": arguments.get("command", ""), **timeout})
        return self.act(task_id, {"kind": "tool", "server": server, "name": name, "arguments": arguments})

    def task(self, task_id: str) -> dict[str, Any]:
        deadline = time.monotonic() + 120
        while True:
            task = self.client.post("/a2a", json={"jsonrpc": "2.0", "id": "1", "method": "tasks/get",
                                                  "params": {"id": task_id}}).json()["result"]
            if task["status"]["state"] in ("completed", "failed", "canceled") or time.monotonic() > deadline:
                return task
            time.sleep(0.05)


def _bash_text(result: dict[str, Any]) -> str:
    if result.get("kind") == "bash":
        if result.get("timed_out"):
            return "the command timed out"
        return f"{result.get('stdout', '')}{result.get('stderr', '')}exit code {result.get('exit_code')}"
    return "\n".join(block.get("text", "") for block in result.get("content", []) if block.get("type") == "text")


def _anthropic_result(call_id: str, result: dict[str, Any]) -> dict[str, Any]:
    if result.get("kind") == "bash":
        return {"type": "tool_result", "tool_use_id": call_id, "content": _bash_text(result)}
    content = []
    for block in result.get("content", []):
        if block.get("type") == "image":
            content.append({"type": "image", "source": {"type": "base64", "media_type": block["mimeType"],
                                                        "data": block["data"]}})
        elif block.get("type") == "text":
            content.append({"type": "text", "text": block["text"]})
    return {"type": "tool_result", "tool_use_id": call_id, "content": content or "",
            **({"is_error": True} if result.get("is_error") else {})}


def play_messages(driver: Driver, model: Model, task_id: str, history: list[dict], prompt: str,
                  system: str | None) -> str:
    tools = {tool["name"]: tool for tool in driver.proxy("tools", task_id=task_id)["tools"]}
    driver.offered = list(tools.values())
    history.append({"role": "user", "content": prompt})
    for _ in range(12):
        response = model.messages(system, history, list(tools.values()))
        if response.status_code != 200:
            raise RuntimeError(f"the model answered {response.status_code}: {mask(response.text)[:500]}")
        answer = response.json()
        message = {"role": "assistant", "content": answer["content"]}
        driver.proxy("record", task_id=task_id, message=message, model=model.name, usage=answer.get("usage"))
        history.append(message)
        uses = [block for block in answer["content"] if block.get("type") == "tool_use"]
        if not uses:
            return "".join(block.get("text", "") for block in answer["content"] if block.get("type") == "text")
        history.append({"role": "user", "content": [
            _anthropic_result(use["id"], driver.run_call(task_id, tools, use["name"], use.get("input") or {}))
            for use in uses]})
    raise RuntimeError("the model was still calling tools after 12 calls")


def play_chat(driver: Driver, model: Model, task_id: str, history: list[dict], prompt: str,
              system: str | None) -> str:
    tools = {tool["name"]: tool for tool in driver.proxy("tools", task_id=task_id)["tools"]}
    driver.offered = list(tools.values())
    if system and not history:
        history.append({"role": "system", "content": system})
    history.append({"role": "user", "content": prompt})
    for _ in range(12):
        response = model.chat(history, list(tools.values()))
        if response.status_code != 200:
            raise RuntimeError(f"the model answered {response.status_code}: {mask(response.text)[:500]}")
        answer = response.json()
        message = {key: value for key, value in answer["choices"][0]["message"].items()
                   if key in ("role", "content", "tool_calls", "reasoning_content", "thinking_blocks")
                   and value is not None}
        driver.proxy("record", task_id=task_id, message=message, model=model.name, usage=answer.get("usage"))
        history.append(message)
        calls = message.get("tool_calls") or []
        if not calls:
            return message.get("content") or ""
        for call in calls:
            result = driver.run_call(task_id, tools, call["function"]["name"],
                                     json.loads(call["function"]["arguments"] or "{}"))
            history.append({"role": "tool", "tool_call_id": call["id"], "content": _bash_text(result)})
    raise RuntimeError("the model was still calling tools after 12 calls")


def record(name: str, scenario: dict[str, Any], model: Model, folder: Path) -> dict[str, Any]:
    proxy.SKILLS_DIR = folder / "skills"
    with contextlib.chdir(folder), TestClient(ProxyAgent(long_poll_seconds=1.0).create_app()) as client:
        driver = Driver(client)
        driver.proxy("claim")
        assert client.post("/ext/trajectory/prescribe", json={"formats": [FORMAT]}).status_code == 200
        if scenario.get("browser"):
            assert client.post("/ext/mcp-config", json={"url": f"http://127.0.0.1:{BROWSER_PORT}/mcp",
                                                        "name": "browser"}).status_code == 200
        context_id, history, turns = f"ctx-proxy-{name}", [], []
        for prompt in scenario["prompts"]:
            task_id = driver.send(context_id, prompt)
            [turn] = [t for t in driver.proxy("next")["turns"] if t["task_id"] == task_id]
            if scenario["api"] == "messages":
                reply = play_messages(driver, model, task_id, history, prompt, turn.get("system_prompt"))
            elif scenario["api"] == "chat":
                reply = play_chat(driver, model, task_id, history, prompt, turn.get("system_prompt"))
            else:
                reply = driver.act(task_id, {"kind": "bash", "command": "echo hi"})["stdout"].strip()
            history.append({"role": "assistant", "content": reply})
            driver.proxy("reply", task_id=task_id, parts=[{"kind": "text", "text": reply or "(no text)"}])
            task = driver.task(task_id)
            read = client.post("/ext/trajectory", json={"task_id": task_id, "format": FORMAT}).json()
            native = client.post("/ext/trajectory", json={"task_id": task_id}).json()["trajectory"]
            usage = next((part["data"]["usage"] for part in task["status"]["message"]["parts"]
                          if part.get("kind") == "data" and "usage" in (part.get("data") or {})), None)
            turns.append({"turn": read["turn_context"], "native": native, "aux": read.get("aux") or [],
                          "usage": usage, "document": read["trajectory"]})
            print(f"{name}: turn {len(turns)} {task['status']['state']}: {mask(reply)[:80]!r}", flush=True)
        return {"scenario": name, "model": model.name, "turns": turns, "tools": driver.offered}


def replayed(document: dict[str, Any], api: str) -> list[dict]:
    """The copy's conversation through the results of the latest call that thought, rebuilt from the spans
    ``from_atif`` gives back, in the shape ``api`` takes: a provider asked to go on from a call's results checks the
    signature of that call's thinking, while it may drop the thinking of calls before it unchecked."""
    spans = ProxyAtif.from_atif(document).log
    results = {span["attributes"][CALL_ID]: _output(span) for span in spans
               if span["attributes"]["gen_ai.operation.name"] == "execute_tool"}
    messages: list[dict] = []
    held: list[dict] = []
    answered = 0
    for span in spans:
        if span["attributes"]["gen_ai.operation.name"] != "chain":
            held.append(span)
            continue
        messages.append({"role": "user", "content": json.loads(span["attributes"]["gen_ai.prompt"])["prompt"]})
        for chat in (held_span for held_span in held if held_span["attributes"]["gen_ai.operation.name"] == "chat"):
            blocks = json.loads(chat["attributes"]["gen_ai.completion"])["content"]
            messages.append(_assistant(blocks, api))
            uses = [block for block in blocks if block["type"] == "tool_use"]
            if uses and api == "messages":
                messages.append({"role": "user", "content": [
                    {"type": "tool_result", "tool_use_id": use["id"], "content": results.get(use["id"], "")}
                    for use in uses]})
            elif uses:
                messages.extend({"role": "tool", "tool_call_id": use["id"], "content": results.get(use["id"], "")}
                                for use in uses)
            if uses and any(block.get("signature") or block.get("data") for block in blocks):
                answered = len(messages)
        held = []
    return messages[:answered]


def _output(span: dict) -> str:
    completion = json.loads(span["attributes"]["gen_ai.completion"])
    return str(completion.get("output", completion.get("error", "")))


def _assistant(blocks: list[dict], api: str) -> dict:
    if api == "messages":
        return {"role": "assistant", "content": [
            {key: value for key, value in block.items() if value is not None} for block in blocks]}
    thinking = [block for block in blocks if block["type"] in ("thinking", "redacted_thinking")]
    text = "".join(block["text"] for block in blocks if block["type"] == "text")
    calls = [{"id": block["id"], "type": "function", "function": {"name": block["name"],
                                                                   "arguments": json.dumps(block["input"])}}
             for block in blocks if block["type"] == "tool_use"]
    return {"role": "assistant", "content": text or None, **({"tool_calls": calls} if calls else {}),
            **({"thinking_blocks": thinking} if thinking else {})}


def check_replay(recorded: dict[str, Any], api: str, model: Model) -> list[str]:
    """The copy's conversation sent back to go on from the results of its latest call that thought: through its own
    route as it is, and through chat completions, whose provider checks the thinking's signature (a LiteLLM proxy's
    messages route may send thinking on unchecked), as it is and with that signature changed, which must be refused."""
    document = recorded["turns"][-1]["document"]
    found = []
    for route, tampered in dict.fromkeys([(api, False), ("chat", False), ("chat", True)]):
        sent = replayed(document, route)
        if not _signed(sent, route):
            return [f"FAIL {recorded['scenario']}: the copy's conversation has no signed thinking to replay"]
        if tampered:
            block = _signed(sent, route)[-1]
            block["signature"] = block["signature"][:-12] + ("A" * 12 if block["signature"][-12:] != "A" * 12
                                                              else "B" * 12)
        response = (model.messages(None, sent, recorded["tools"]) if route == "messages"
                    else model.chat(sent, recorded["tools"]))
        accepted, want = response.status_code == 200, not tampered
        found.append(f"{'PASS' if accepted == want else 'FAIL'} {recorded['scenario']}: replay through {route} "
                     f"{'with a changed signature ' if tampered else ''}answered {response.status_code}"
                     f"{'' if accepted else ': ' + mask(response.text)[:200]}")
    return found


def _signed(messages: list[dict], api: str) -> list[dict]:
    return [block for message in messages if message["role"] == "assistant" for block in _blocks(message, api)
            if block.get("signature")]


def _blocks(message: dict, api: str) -> list[dict]:
    if api == "chat":
        return message.get("thinking_blocks") or []
    return message["content"] if isinstance(message.get("content"), list) else []


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--only", default=",".join(SCENARIOS))
    parser.add_argument("--model", default="anthropic/claude-haiku-4-5")
    args = parser.parse_args()
    names = [name for name in args.only.split(",") if name]
    model = Model(args.model)
    browser = f"proxy-atif-playwright-{uuid.uuid4().hex[:8]}"
    OUT.mkdir(parents=True, exist_ok=True)
    checks: list[str] = []
    try:
        if any(SCENARIOS[name].get("browser") for name in names):
            subprocess.run(["docker", "run", "-d", "--rm", "--name", browser, "-p",
                            f"127.0.0.1:{BROWSER_PORT}:8931", "--init", PLAYWRIGHT_MCP, "--headless", "--host",
                            "0.0.0.0", "--port", "8931", "--allowed-hosts", "*", "--isolated", "--no-sandbox",
                            "--image-responses", "allow"], check=True, capture_output=True)
            time.sleep(5)
        for name in names:
            with tempfile.TemporaryDirectory() as folder:
                recorded = record(name, SCENARIOS[name], model, Path(folder))
            for turn in recorded["turns"]:
                problems = errors_in(validate(turn["document"]))
                checks.append(f"{'PASS' if not problems else 'FAIL'} {name}: turn document valid"
                              f"{'' if not problems else ': ' + str(problems[:3])}")
            if SCENARIOS[name]["api"]:
                checks.extend(check_replay(recorded, SCENARIOS[name]["api"], model))
            fixture = {"scenario": name, "model": recorded["model"],
                       "turns": [{key: turn[key] for key in ("turn", "native", "aux", "usage")}
                                 for turn in recorded["turns"]]}
            (OUT / f"{name}.json").write_text(mask(json.dumps(fixture, indent=1, ensure_ascii=False)) + "\n")
            print("wrote", name, flush=True)
    finally:
        subprocess.run(["docker", "rm", "-f", browser], capture_output=True)
    print("\n".join(checks))


if __name__ == "__main__":
    main()
