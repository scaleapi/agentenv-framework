"""The A2A server around the bridge: a context's session id is bound before its first turn runs and every later turn
resumes it; a turn's failure, usage and structured output reach the task; the card offers what Claude Code's does;
skills go where the CLI always looks; and a snapshot carries a context's sessions to another context, which resumes
the session it held."""

from __future__ import annotations

import base64
import json
import tarfile
from pathlib import Path

import pytest
from agentenv_protocol.a2a_agent import Usage

from tst.unit.agents.grok_build.agent import a2a_server, grok_bridge


def _result(**fields) -> grok_bridge.GrokResult:
    return grok_bridge.GrokResult(**{"response": "done", "tool_call_count": 1, "session_id": None, **fields})


@pytest.fixture
def runs(monkeypatch):
    """Stand in for run_grok: each run's keyword arguments, answered by ``answer``."""
    calls: list[dict] = []
    answer = {"fn": lambda kwargs: _result(session_id=kwargs["session_id"])}

    async def fake_run_grok(**kwargs):
        calls.append(kwargs)
        return answer["fn"](kwargs)

    monkeypatch.setattr(a2a_server, "run_grok", fake_run_grok)
    return calls, answer


@pytest.mark.asyncio
async def test_a_contexts_session_is_bound_before_its_first_turn_and_resumed_by_the_next(grok_build, runs):
    calls, _ = runs
    async with grok_build.client() as client:
        first = await grok_build.send(client, "one", "ctx-1")
        second = await grok_build.send(client, "two", "ctx-1")
        other = await grok_build.send(client, "three", "ctx-2")

    assert [task["status"]["state"] for task in (first, second, other)] == ["completed"] * 3
    session = calls[0]["session_id"]
    assert session and calls[1]["session_id"] == session and calls[2]["session_id"] != session
    assert grok_build.agent.session_ref_for_context("ctx-1") == session


@pytest.mark.asyncio
async def test_a_turns_settings_reach_the_bridge(grok_build, runs):
    calls, _ = runs
    async with grok_build.client() as client:
        await grok_build.send(client, [{"kind": "text", "text": "go"}, {"kind": "text", "text": "now"}], "ctx-1")

    call = calls[0]
    assert call["prompt"] == "go\nnow" and call["context_id"] == "ctx-1"
    assert call["timeout_s"] == 1800 and call["web_tools"] is True and call["builtin_tools"] is None
    assert call["workspace"] == str(a2a_server.WORKSPACE_DIR) and call["attachment_paths"] == []


@pytest.mark.asyncio
async def test_a_failed_turn_fails_the_task_with_the_clis_words_and_keeps_the_session(grok_build, runs):
    _, answer = runs
    answer["fn"] = lambda kwargs: _result(session_id=kwargs["session_id"], response="",
                                          error="Reached maximum number of turns (3)")
    async with grok_build.client() as client:
        task = await grok_build.send(client, "go", "ctx-1")

    state, text, data = grok_build.terminal(task)
    assert state == "failed" and text == "Reached maximum number of turns (3)"
    assert {"error_type": "cli_error", "error_message": "Reached maximum number of turns (3)"} in data
    assert grok_build.agent.session_ref_for_context("ctx-1")


@pytest.mark.asyncio
async def test_an_invocation_that_raises_fails_the_task_as_infra(grok_build, monkeypatch):
    async def broken(**kwargs):
        raise RuntimeError("boom")

    monkeypatch.setattr(a2a_server, "run_grok", broken)
    async with grok_build.client() as client:
        task = await grok_build.send(client, "go", "ctx-1")

    assert task["status"]["state"] == "failed"


@pytest.mark.asyncio
async def test_the_turns_usage_reaches_the_task(grok_build, runs):
    _, answer = runs
    usage = Usage(tool_call_count=1, input_tokens=120, output_tokens=7, provider_details={"model_calls": 2})
    answer["fn"] = lambda kwargs: _result(session_id=kwargs["session_id"], usage=usage)
    async with grok_build.client() as client:
        task = await grok_build.send(client, "go", "ctx-1")

    assert "120" in json.dumps(task) and task["status"]["state"] == "completed"


def test_the_card_offers_what_claude_codes_does(grok_build):
    uris = json.dumps(grok_build.card)
    for extension in ("agent-config", "mcp-config", "skill-config", "trajectory", "snapshot", "peer-agents",
                      "attribution-probe", "install", "triggers"):
        assert extension in uris, extension
    assert "grok-streaming-json/1" in uris


@pytest.mark.asyncio
async def test_a_skill_goes_where_the_cli_always_looks(grok_build):
    async with grok_build.client() as client:
        response = await client.post("/ext/skill-config", json={
            "name": "greeter", "description": "Says hello.", "skill_md": "Say hello."})
        listed = await client.get("/ext/skill-config")
    assert response.status_code == 200, response.text
    assert "Say hello." in (a2a_server.SKILLS_DIR / "greeter" / "SKILL.md").read_text()
    assert listed.json()["skills"]["greeter"]["description"] == "Says hello."


def _session_folder(context_id: str, session_id: str, words: str) -> Path:
    folder = grok_bridge.session_dir(context_id, session_id, str(a2a_server.WORKSPACE_DIR))
    folder.mkdir(parents=True)
    (folder / "chat_history.jsonl").write_text(json.dumps({"text": words}) + "\n")
    (folder.parent / "session_search.sqlite").write_bytes(b"index")
    return folder


@pytest.mark.asyncio
async def test_a_snapshot_carries_a_contexts_sessions_to_another_context_which_resumes_its_session(
        grok_build, monkeypatch, tmp_path):
    grok_build.agent.set_session_ref_for_context("ctx-a", "sess-1")
    _session_folder("ctx-a", "sess-1", "the code word is PELICAN")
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
    save = type("Save", (), {"context_id": "ctx-a", "objects": objects})()

    saved = await grok_build.agent.save_snapshot(save)

    assert saved["context_id"] == "ctx-a"
    with tarfile.open(stored["trajectory-grant"]) as archive:
        names = archive.getnames()
    assert any(name.endswith("sess-1/chat_history.jsonl") for name in names)
    assert any(name.endswith("session_search.sqlite") for name in names)

    load = type("Load", (), {"target_context_id": "ctx-b", "objects": objects})()
    loaded = await grok_build.agent.load_snapshot(load)

    assert loaded == {"context_id": "ctx-b"}
    assert grok_build.agent.session_ref_for_context("ctx-b") == "sess-1"
    restored = grok_bridge.session_dir("ctx-b", "sess-1", str(a2a_server.WORKSPACE_DIR)) / "chat_history.jsonl"
    assert "PELICAN" in restored.read_text()


@pytest.mark.asyncio
async def test_a_snapshot_carries_the_contexts_memory_and_replaces_the_targets(grok_build, monkeypatch, tmp_path):
    grok_build.agent.set_session_ref_for_context("ctx-a", "sess-1")
    _session_folder("ctx-a", "sess-1", "hello")
    home_a = grok_bridge.context_home("ctx-a")
    (home_a / "memory-v2" / "global" / "topics").mkdir(parents=True)
    (home_a / "memory-v2" / "global" / "topics" / "tess.md").write_text("learned")
    (home_a / ".agentenv-memory-seeded").write_text("/app/memory")
    home_b = grok_bridge.context_home("ctx-b")
    (home_b / "memory-v2" / "global" / "topics").mkdir(parents=True)
    (home_b / "memory-v2" / "global" / "topics" / "stale.md").write_text("old")
    stored: dict[str, Path] = {}

    async def fake_upload(target, path):
        stored[str(target)] = tmp_path / "up.tgz"
        stored[str(target)].write_bytes(Path(path).read_bytes())
        return type("Uploaded", (), {"model_dump": lambda self, mode=None: {"ok": True}})()

    async def fake_download(source, path):
        Path(path).write_bytes(stored[str(source)].read_bytes())

    monkeypatch.setattr(a2a_server, "upload", fake_upload)
    monkeypatch.setattr(a2a_server, "download", fake_download)
    objects = type("Objects", (), {"trajectory": "t", "workspace": None})()
    await grok_build.agent.save_snapshot(type("Save", (), {"context_id": "ctx-a", "objects": objects})())
    await grok_build.agent.load_snapshot(type("Load", (), {"target_context_id": "ctx-b", "objects": objects})())

    topics = home_b / "memory-v2" / "global" / "topics"
    assert [p.name for p in topics.iterdir()] == ["tess.md"]
    assert (home_b / ".agentenv-memory-seeded").exists()
    assert not (home_b / "sessions" / "memory-v2").exists()


@pytest.mark.asyncio
async def test_a_snapshot_of_a_context_with_no_session_is_refused(grok_build):
    objects = type("Objects", (), {"trajectory": "grant", "workspace": None})()
    with pytest.raises(a2a_server.HTTPException) as refused:
        await grok_build.agent.save_snapshot(type("Save", (), {"context_id": "nobody", "objects": objects})())
    assert refused.value.status_code == 404


def test_turns_wait_for_memory_rather_than_run_out_of_it(monkeypatch, tmp_path):
    limit = tmp_path / "memory.max"
    limit.write_text(str(4 * 2**30))

    assert a2a_server.memory_mb(limit) == 4096
    monkeypatch.setattr(a2a_server, "memory_mb", lambda: 4096)
    assert a2a_server.max_concurrent_turns({}) == (4096 - 1024) // 600
    assert a2a_server.max_concurrent_turns({"GROK_MAX_CONCURRENT_TURNS": "2"}) == 2


@pytest.mark.asyncio
async def test_a_turn_that_waited_for_a_slot_gets_what_is_left_of_its_time(grok_build, runs, monkeypatch):
    calls, _ = runs
    clock, waits = {"now": 1000.0}, iter([600, 2000])
    monkeypatch.setattr(a2a_server.time, "monotonic", lambda: clock["now"])
    original = grok_build.agent._turn_slots

    class SlowSlot:
        async def __aenter__(self):
            clock["now"] += next(waits)
            return await original.__aenter__()

        async def __aexit__(self, *exc):
            return await original.__aexit__(*exc)

    grok_build.agent._turn_slots = SlowSlot()
    async with grok_build.client() as client:
        await grok_build.send(client, "go", "ctx-1")
        late = await grok_build.send(client, "again", "ctx-1")

    assert calls[0]["timeout_s"] == 1200
    assert len(calls) == 1 and late["status"]["state"] == "failed"


def test_an_unnamed_image_keeps_its_type(folders):
    part = a2a_server.FilePart(bytes=base64.b64encode(b"\x89PNG").decode(), mime_type="image/png")

    (path,) = a2a_server._materialize_and_render(part, "task-1")

    assert path.endswith(".png") and grok_bridge.prompt_blocks("look", [path])[1]["type"] == "image"


def test_a_downloads_url_is_logged_by_its_origin_alone(caplog):
    logger = a2a_server.logging.getLogger("httpx")
    with caplog.at_level("INFO", logger="httpx"), a2a_server._redacting_logged_urls():
        logger.info('HTTP Request: GET %s "HTTP/1.1 200 OK"', "https://bucket.example/obj?X-Amz-Signature=secret")
    logger.info("after %s", "https://plain.example/a?b=c")

    assert "secret" not in caplog.text and "https://bucket.example/<redacted>" in caplog.text


def test_sampling_memory_and_model_settings_come_from_model_params_and_the_deploys_environment(monkeypatch):
    monkeypatch.setenv("GROK_BUILD_MEMORY_DIR", "/app/memory")
    monkeypatch.setenv("GROK_BUILD_MODEL_SETTINGS", '{"claude-opus-5-5": {"context_window": 1000000}}')
    config = a2a_server.GrokBuildConfig(model="claude-opus-5-5",
                                        model_params={"temperature": 0.7, "max_completion_tokens": 9})

    assert a2a_server.GrokBuildAgent._cli_settings(config) == {
        "temperature": 0.7, "top_p": None, "memory": False, "memory_dir": "/app/memory",
        "model_settings": {"context_window": 1000000, "max_completion_tokens": 9}}
    # The config's own fields win over the environment and model_params.
    config = a2a_server.GrokBuildConfig(model="claude-opus-5-5", temperature=0.2, memory_dir="/m",
                                        model_params={"temperature": 0.7}, model_settings={"context_window": 5})
    got = a2a_server.GrokBuildAgent._cli_settings(config)
    assert got["temperature"] == 0.2 and got["memory_dir"] == "/m" and got["model_settings"] == {"context_window": 5}


@pytest.mark.asyncio
async def test_restoring_a_snapshot_without_memory_clears_the_targets_memory(grok_build, monkeypatch, tmp_path):
    grok_build.agent.set_session_ref_for_context("ctx-a", "sess-1")
    _session_folder("ctx-a", "sess-1", "hello")
    home_b = grok_bridge.context_home("ctx-b")
    (home_b / "memory-v2" / "global" / "topics").mkdir(parents=True)
    (home_b / "memory-v2" / "global" / "topics" / "stale.md").write_text("old")
    (home_b / ".agentenv-memory-seeded").write_text("/app/memory")
    stored: dict[str, Path] = {}

    async def fake_upload(target, path):
        stored[str(target)] = tmp_path / "up.tgz"
        stored[str(target)].write_bytes(Path(path).read_bytes())
        return type("Uploaded", (), {"model_dump": lambda self, mode=None: {"ok": True}})()

    async def fake_download(source, path):
        Path(path).write_bytes(stored[str(source)].read_bytes())

    monkeypatch.setattr(a2a_server, "upload", fake_upload)
    monkeypatch.setattr(a2a_server, "download", fake_download)
    objects = type("Objects", (), {"trajectory": "t", "workspace": None})()
    await grok_build.agent.save_snapshot(type("Save", (), {"context_id": "ctx-a", "objects": objects})())
    await grok_build.agent.load_snapshot(type("Load", (), {"target_context_id": "ctx-b", "objects": objects})())

    assert not (home_b / "memory-v2").exists() and not (home_b / ".agentenv-memory-seeded").exists()
