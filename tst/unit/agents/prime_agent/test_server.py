"""The A2A server around the bridge: a context's session is bound as soon as the CLI names it and every later turn
resumes it; a turn's settings, failure, usage and structured output reach the task; the card offers what Muse Code's
does, and its agent-config takes a selection of the CLI's bundled skills and a Claude Code web-tools selection as
web_tools off; skills go where the CLI looks; a snapshot carries a context's agent dir, its subagents' sessions
included, to another context, which resumes the session it held; turns wait for memory rather than run out of it;
a turn still waiting for a slot when its time runs out fails rather than wait on, one whose time runs out
while an attachment is written lets the write finish first, and a download stops at the turn's deadline, over HTTP or
HTTPS, with its headers or a read still pending then."""

from __future__ import annotations

import asyncio
import base64
import json
import ssl
import tarfile
import threading
import time
from collections.abc import Iterator
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import httpx
import pytest
from agentenv_protocol.a2a_agent import Usage
from pytest_socket import enable_socket

from agent_env.a2a_agent import A2AAgent
from agent_env.store.object_store.local.tls import local_ca, server_context
from agent_env.task_step.task_steps.deploy_agent import _check_builtin_tools, _web_tools_from_selection
from tst.unit.agents.prime_agent.agent import a2a_server, prime_bridge

SESSION = "019b2a10-0c1e-7a40-9d1b-5e6f7a8b9c01"


def _result(**fields) -> prime_bridge.PrimeResult:
    return prime_bridge.PrimeResult(**{"response": "done", "tool_call_count": 1, "session_id": None, **fields})


@pytest.fixture
def runs(monkeypatch):
    """Stand in for run_prime: each run's keyword arguments, answered by ``answer``, which names a new session as the
    CLI does once it starts."""
    calls: list[dict] = []

    def named(kwargs):
        session = kwargs["session_id"] or f"sess-{len(calls)}"
        kwargs["on_session"](session)
        return _result(session_id=session)
    answer = {"fn": named}

    async def fake_run_prime(prompt, context_id, **kwargs):
        calls.append({"prompt": prompt, "context_id": context_id, **kwargs})
        return answer["fn"](kwargs)

    monkeypatch.setattr(a2a_server, "run_prime", fake_run_prime)
    return calls, answer


@pytest.mark.asyncio
async def test_a_contexts_session_is_bound_once_the_cli_names_it_and_resumed_by_the_next_turn(prime_agent, runs):
    calls, _ = runs
    async with prime_agent.client() as client:
        first = await prime_agent.send(client, "one", "ctx-1")
        second = await prime_agent.send(client, "two", "ctx-1")
        other = await prime_agent.send(client, "three", "ctx-2")

    assert [task["status"]["state"] for task in (first, second, other)] == ["completed"] * 3
    assert calls[0]["session_id"] is None and calls[1]["session_id"] == "sess-1" and calls[2]["session_id"] is None
    assert prime_agent.agent.session_ref_for_context("ctx-1") == "sess-1"


@pytest.mark.asyncio
async def test_a_turns_settings_reach_the_bridge(prime_agent, runs):
    calls, _ = runs
    async with prime_agent.client() as client:
        await prime_agent.send(client, [{"kind": "text", "text": "go"}, {"kind": "text", "text": "now"}], "ctx-1")

    call = calls[0]
    assert call["prompt"] == "go\nnow" and call["context_id"] == "ctx-1"
    assert 1795 <= call["timeout_s"] <= 1800 and call["web_tools"] is True and call["builtin_tools"] is None
    assert call["model"] is None and call["effort"] is None and call["max_turns"] is None
    assert call["workspace"] == str(a2a_server.WORKSPACE_DIR) and call["attachment_paths"] == []


@pytest.mark.parametrize("effort", ["none", "off", "low", "medium", "high", "xhigh", "max"])
def test_the_config_takes_every_level_of_the_clis_ladder(effort):
    assert a2a_server.PrimeAgentConfig(effort=effort).effort == effort


@pytest.mark.parametrize("config", [{"effort": "ultra"}, {"context_window": 0}, {"max_output_tokens": -1},
                                    {"output_format": {"type": "json_schema"}},
                                    {"builtin_tools": {"disable": ["WebSearch"]}}])
def test_the_config_refuses_what_the_cli_cant_take(config):
    with pytest.raises(ValueError):
        a2a_server.PrimeAgentConfig(**config)


@pytest.mark.asyncio
async def test_a_failed_turn_fails_the_task_with_the_clis_words_and_keeps_the_session(prime_agent, runs):
    _, answer = runs

    def failed(kwargs):
        kwargs["on_session"](SESSION)
        return _result(session_id=SESSION, response="", error="Reached maximum number of turns (3)")
    answer["fn"] = failed
    async with prime_agent.client() as client:
        task = await prime_agent.send(client, "go", "ctx-1")

    state, text, data = prime_agent.terminal(task)
    assert state == "failed" and text == "Reached maximum number of turns (3)"
    assert {"error_type": "cli_error", "error_message": "Reached maximum number of turns (3)"} in data
    assert prime_agent.agent.session_ref_for_context("ctx-1") == SESSION


@pytest.mark.asyncio
async def test_an_invocation_that_raises_fails_the_task_as_infra(prime_agent, monkeypatch):
    async def broken(*args, **kwargs):
        raise RuntimeError("boom")

    monkeypatch.setattr(a2a_server, "run_prime", broken)
    async with prime_agent.client() as client:
        task = await prime_agent.send(client, "go", "ctx-1")

    assert task["status"]["state"] == "failed" and "boom" not in json.dumps(task)


@pytest.mark.asyncio
async def test_a_turn_still_waiting_for_a_slot_when_its_time_runs_out_fails_rather_than_wait_on(prime_agent, runs):
    calls, _ = runs
    agent = prime_agent.agent
    agent._turn_slots = asyncio.Semaphore(1)
    await agent._turn_slots.acquire()  # another context's long turn holds the only slot
    try:
        async with prime_agent.client() as client:
            await client.post("/ext/agent-config", json={"timeout_seconds": 1})
            task = await asyncio.wait_for(prime_agent.send(client, "go", "ctx-1"), 10)
    finally:
        agent._turn_slots.release()

    state, text, _ = prime_agent.terminal(task)
    assert state == "failed" and "ran out before Prime Agent could start" in text and calls == []


@pytest.mark.asyncio
async def test_an_attachment_being_written_when_the_time_runs_out_is_finished_before_the_turn_lets_go(
        prime_agent, runs, monkeypatch):
    calls, _ = runs
    written: list[str] = []

    def slow_materialize(part, task_id, deadline):
        time.sleep(1.5)  # a worker thread a cancel can't stop, past its deadline
        written.append(part.name)
        return []

    monkeypatch.setattr(a2a_server, "_materialize_and_render", slow_materialize)
    file_part = {"kind": "file", "file": {"name": "notes.txt", "mimeType": "text/plain",
                                          "bytes": base64.b64encode(b"hi").decode()}}
    async with prime_agent.client() as client:
        await client.post("/ext/agent-config", json={"timeout_seconds": 1})
        task = await prime_agent.send(client, [{"kind": "text", "text": "go"}, file_part], "ctx-1")

    state, text, _ = prime_agent.terminal(task)
    assert state == "failed" and "ran out before Prime Agent could start" in text
    assert written == ["notes.txt"] and calls == []


def test_a_download_still_running_at_its_deadline_stops_and_leaves_no_file(tmp_path, monkeypatch):
    def trickle():
        for _ in range(100):  # 10 s of 10-byte chunks, each well inside a read timeout
            time.sleep(0.1)
            yield b"x" * 10

    client = httpx.Client
    monkeypatch.setattr(a2a_server.httpx, "Client", lambda **kwargs: client(
        transport=httpx.MockTransport(lambda request: httpx.Response(200, content=trickle())), **kwargs))
    target = tmp_path / "big.bin"
    started = time.monotonic()
    with pytest.raises(a2a_server._OutOfTime):
        a2a_server._download_uri_to("https://files.example/big.bin", target, started + 0.5)

    assert time.monotonic() - started < 3 and not target.exists()


@pytest.mark.parametrize("scheme", ["http", "https"])
def test_a_read_still_pending_at_the_deadline_is_cut_there_not_at_the_read_timeout(tmp_path, monkeypatch, scheme):
    target = tmp_path / "stalled.bin"
    with _loopback(_StalledBody, scheme, monkeypatch) as url:
        started = time.monotonic()
        with pytest.raises(a2a_server._OutOfTime):
            a2a_server._download_uri_to(f"{url}/stalled.bin", target, started + 1)
        elapsed = time.monotonic() - started

    # The read timeout is the second left at the start, so the stalled read alone would end only at about 1.8 s.
    assert elapsed < 1.5 and not target.exists()


@pytest.mark.parametrize("scheme", ["http", "https"])
def test_headers_trickled_in_under_the_read_timeout_are_cut_at_the_deadline(tmp_path, monkeypatch, scheme):
    target = tmp_path / "slow-headers.bin"
    with _loopback(_TrickledHeaders, scheme, monkeypatch) as url:
        started = time.monotonic()
        with pytest.raises(a2a_server._OutOfTime):
            a2a_server._download_uri_to(f"{url}/slow.bin", target, started + 0.5)

    assert time.monotonic() - started < 3 and not target.exists()


@pytest.mark.asyncio
async def test_the_turns_usage_reaches_the_task(prime_agent, runs):
    _, answer = runs
    usage = Usage(tool_call_count=1, input_tokens=4321, output_tokens=7, cost_usd=0.25,
                  provider_details={"model_calls": 2})
    answer["fn"] = lambda kwargs: _result(usage=usage)
    async with prime_agent.client() as client:
        task = await prime_agent.send(client, "go", "ctx-1")

    assert task["status"]["state"] == "completed" and "4321" in json.dumps(task)


def test_the_card_offers_what_muse_codes_does(prime_agent):
    card = prime_agent.card
    uris = json.dumps(card)
    for extension in ("agent-config", "mcp-config", "skill-config", "trajectory", "snapshot", "peer-agents",
                      "attribution-probe", "install", "triggers"):
        assert extension in uris, extension
    assert card["name"] == "Prime Agent" and "prime-agent-json/1" in uris


def test_the_card_takes_a_selection_of_the_clis_bundled_skills(prime_agent):
    extension = A2AAgent.find_extension(prime_agent.card, A2AAgent.EXT_AGENT_CONFIG)

    assert {"builtin_tools", "web_tools"} <= set(extension["params"]["methods"]["set"]["request"]["supported"])
    _check_builtin_tools(extension, "prime-agent", {"disable": ["websearch", "factory"]})
    _check_builtin_tools(extension, "prime-agent", {"only": ["edit", "apply-patch"]})
    with pytest.raises(RuntimeError, match="can't take builtin_tools"):
        _check_builtin_tools(extension, "prime-agent", {"disable": ["python_repl"]})


def test_a_claude_code_web_tools_selection_turns_the_clis_web_search_off_rather_than_fail(prime_agent):
    """A benchmark that selects ``{"disable": ["WebFetch", "WebSearch"]}`` for every agent, as Cooperation Bench's tasks
    do, deploys this one with web_tools off."""
    extension = A2AAgent.find_extension(prime_agent.card, A2AAgent.EXT_AGENT_CONFIG)

    assert _web_tools_from_selection(extension, {"disable": ["WebFetch", "WebSearch"]}) == (None, True)
    assert _web_tools_from_selection(extension, {"disable": ["factory", "WebSearch"]}) == ({"disable": ["factory"]},
                                                                                           True)
    settings, _ = prime_bridge.build_settings(None, None, web_tools=False)
    assert settings["bundledSkills"] == {"websearch": False}


@pytest.mark.asyncio
async def test_a_skill_goes_where_the_cli_looks(prime_agent):
    async with prime_agent.client() as client:
        response = await client.post("/ext/skill-config", json={
            "name": "greeter", "description": "Says hello.", "skill_md": "Say hello."})
        listed = await client.get("/ext/skill-config")

    assert response.status_code == 200, response.text
    assert "Say hello." in (a2a_server.SKILLS_DIR / "greeter" / "SKILL.md").read_text()
    assert listed.json()["skills"]["greeter"]["description"] == "Says hello."


def _agent_dir(context_id: str) -> Path:
    """A context's agent dir as the CLI leaves it: the session, a subagent's under session-artifacts, and what is not
    snapshotted (models.json, settings.json, the leases the CLI holds on its sessions)."""
    root = prime_bridge.agent_dir(context_id)
    (root / "sessions").mkdir(parents=True)
    (root / "sessions" / f"{SESSION}.jsonl").write_text(json.dumps({"text": "the code word is PELICAN"}) + "\n")
    child = root / "session-artifacts" / SESSION / "child-1"
    child.mkdir(parents=True)
    (child / "019b2a20.jsonl").write_text("{}\n")
    (root / "models.json").write_text('{"providers": {}}')
    (root / "settings.json").write_text("{}")
    (root / "session-leases").mkdir()
    (root / "session-leases" / "lease").write_text("held")
    return root


@pytest.mark.asyncio
async def test_a_snapshot_carries_a_contexts_agent_dir_to_another_context_which_resumes_its_session(
        prime_agent, monkeypatch, tmp_path):
    prime_agent.agent.set_session_ref_for_context("ctx-a", SESSION)
    _agent_dir("ctx-a")
    stored: dict[str, Path] = {}

    async def fake_upload(target, path):
        stored[str(target)] = Path(tmp_path / f"up-{len(stored)}.tgz")
        stored[str(target)].write_bytes(Path(path).read_bytes())
        return type("Uploaded", (), {"model_dump": lambda self, mode=None: {"ok": True}})()

    async def fake_download(source, path):
        Path(path).write_bytes(stored[str(source)].read_bytes())

    monkeypatch.setattr(a2a_server, "upload", fake_upload)
    monkeypatch.setattr(a2a_server, "download", fake_download)
    objects = type("Objects", (), {"trajectory": "trajectory-grant", "workspace": None})()

    saved = await prime_agent.agent.save_snapshot(type("Save", (), {"context_id": "ctx-a", "objects": objects})())

    assert saved["context_id"] == "ctx-a"
    with tarfile.open(stored["trajectory-grant"]) as archive:
        names = {name.removeprefix("./") for name in archive.getnames()}
    assert {f"sessions/{SESSION}.jsonl", f"session-artifacts/{SESSION}/child-1/019b2a20.jsonl"} <= names
    assert not {"models.json", "settings.json", "session-leases", "session-leases/lease"} & names

    loaded = await prime_agent.agent.load_snapshot(type("Load", (), {"target_context_id": "ctx-b",
                                                                      "objects": objects})())

    assert loaded == {"context_id": "ctx-b"}
    assert prime_agent.agent.session_ref_for_context("ctx-b") == SESSION
    assert "PELICAN" in prime_bridge.session_file("ctx-b", SESSION).read_text()
    assert (prime_bridge.agent_dir("ctx-b") / "session-artifacts" / SESSION / "child-1" / "019b2a20.jsonl").is_file()


@pytest.mark.asyncio
async def test_a_snapshot_of_a_context_with_no_session_is_refused(prime_agent):
    objects = type("Objects", (), {"trajectory": "grant", "workspace": None})()
    with pytest.raises(a2a_server.HTTPException) as refused:
        await prime_agent.agent.save_snapshot(type("Save", (), {"context_id": "nobody", "objects": objects})())

    assert refused.value.status_code == 404


def test_turns_wait_for_memory_rather_than_run_out_of_it(monkeypatch, tmp_path):
    limit = tmp_path / "memory.max"
    limit.write_text(str(2 * 2**30))

    assert a2a_server.memory_mb(limit) == 2048
    monkeypatch.setattr(a2a_server, "memory_mb", lambda: 2048)
    assert a2a_server.max_concurrent_turns({}) == 1
    monkeypatch.setattr(a2a_server, "memory_mb", lambda: 8192)
    assert a2a_server.max_concurrent_turns({}) == (8192 - 1024) // 900
    assert a2a_server.max_concurrent_turns({"PRIME_AGENT_MAX_CONCURRENT_TURNS": "3"}) == 3



class _StalledBody(BaseHTTPRequestHandler):
    def do_GET(self):
        self.send_response(200)
        self.send_header("Content-Length", "1000")
        self.end_headers()
        try:
            for _ in range(4):  # a byte every 0.2 s, then a stall: the last read starts 0.8 s in
                self.wfile.write(b"x")
                self.wfile.flush()
                time.sleep(0.2)
            time.sleep(10)
        except OSError:
            pass

    def log_message(self, *args):
        pass


class _TrickledHeaders(BaseHTTPRequestHandler):
    def do_GET(self):
        try:
            self.wfile.write(b"HTTP/1.1 200 OK\r\nX-Pad: ")
            for _ in range(50):  # 10 s of header, a byte every 0.2 s: each read is well inside its timeout
                self.wfile.flush()
                time.sleep(0.2)
                self.wfile.write(b"a")
        except OSError:
            pass

    def log_message(self, *args):
        pass


@contextmanager
def _loopback(handler: type[BaseHTTPRequestHandler], scheme: str, monkeypatch) -> Iterator[str]:
    """The URL ``handler`` is served at on loopback over ``scheme``; for HTTPS, with a certificate from the local CA,
    which the download then trusts."""
    enable_socket()  # the suite's autouse fixture blocks IP sockets and restores them after
    server = ThreadingHTTPServer(("127.0.0.1", 0), handler)
    if scheme == "https":
        ca = local_ca()
        server.socket = server_context(ca, ["127.0.0.1"]).wrap_socket(server.socket, server_side=True)
        trusted, client = ssl.create_default_context(cafile=ca.cert_path), httpx.Client
        monkeypatch.setattr(a2a_server.httpx, "Client", lambda **kwargs: client(verify=trusted, **kwargs))
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        yield f"{scheme}://127.0.0.1:{server.server_port}"
    finally:
        server.shutdown()
        server.server_close()
