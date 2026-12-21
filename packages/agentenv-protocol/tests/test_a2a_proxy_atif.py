"""The proxy's atif/1 copy: what it records of a model call a driver gives it (its thinking's signature and redacted
data byte for byte, its whole usage, each call's id and place, carried by the action that runs the call) and of an env
tool's result (whole, when any of it isn't text), and its adapter (``proxy_atif.ProxyAtif``), which reads those spans
as ATIF and back."""
from __future__ import annotations

import base64
import json
import time
from typing import Any

import pytest
from mcp.types import CallToolResult, ImageContent, TextContent
from starlette.testclient import TestClient
from test_a2a_atif_media import _png
from test_a2a_proxy import TOKEN, _attrs, _bash, _done, _Items, _proxy, _register, _send, _served, _settled, _trajectory

from agentenv_protocol import tool
from agentenv_protocol.a2a_agent import proxy
from agentenv_protocol.a2a_agent.proxy import ProxyAgent
from agentenv_protocol.a2a_agent.proxy_atif import CALL_ID, CALL_INDEX, NATIVE_FORMAT, TOOL_CONTENT, USAGE, ProxyAtif
from agentenv_protocol.atif import FORMAT, Fed, RecordedTask, TurnContext, check_adapter, errors_in, validate

SHOT = _png(4, 3)
SIGNATURE = "EqQBCkYIBxgCKkB+c2lnbmVkLWJ5LXRoZS1wcm92aWRlcg=="
DATA = "EmwKAhgBEgyHw4mFnZbN2tUkRxsaDKqz+cmVkYWN0ZWQ="
SIGNED_BLOCKS = [{"type": "thinking", "thinking": "Check the list first.", "signature": SIGNATURE},
                 {"type": "redacted_thinking", "data": DATA}]


class _Shots:
    @tool()
    def shot(self) -> CallToolResult:
        """The page as it looks."""
        return CallToolResult(content=[TextContent(type="text", text="The page."),
                                       ImageContent(type="image", data=base64.b64encode(SHOT).decode(),
                                                    mimeType="image/png")])


@pytest.fixture(scope="module")
def env():
    yield from _served(_Items(), "items")


@pytest.fixture(scope="module")
def shots():
    yield from _served(_Shots(), "shots")


@pytest.fixture
def client(monkeypatch, tmp_path):
    """The proxy with atif/1 prescribed, as a run that reads its copies prescribes it before a conversation starts."""
    monkeypatch.setattr(proxy, "SKILLS_DIR", tmp_path / "skills")
    monkeypatch.chdir(tmp_path)
    with TestClient(ProxyAgent(long_poll_seconds=0.2).create_app()) as client:
        assert client.post("/ext/proxy/claim", json={"token": TOKEN}).status_code == 200
        assert client.post("/ext/trajectory/prescribe", json={"formats": [FORMAT]}).status_code == 200
        yield client


def _atif(client: TestClient, task_id: str) -> dict[str, Any]:
    response = client.post("/ext/trajectory", json={"task_id": task_id, "format": FORMAT})
    assert response.status_code == 200, response.text
    return response.json()["trajectory"]


def _add(item: str) -> dict[str, Any]:
    return {"kind": "tool", "server": "items", "name": "add_item", "arguments": {"item": item}}


def _openai_call(name: str, arguments: dict[str, Any], call_id: str | None = None) -> dict[str, Any]:
    return {**({"id": call_id} if call_id else {}), "type": "function",
            "function": {"name": name, "arguments": json.dumps(arguments)}}


def _reply(client: TestClient, task_id: str, text: str = "Done.") -> dict[str, Any]:
    assert _proxy(client, "reply", task_id=task_id, parts=[{"kind": "text", "text": text}]).status_code == 200
    return _settled(client, task_id)


def _agent_steps(document: dict[str, Any]) -> list[dict[str, Any]]:
    return [step for step in document["steps"] if step["source"] == "agent"]


def _results(document: dict[str, Any]) -> dict[str, dict[str, Any]]:
    return {result["source_call_id"]: result for step in _agent_steps(document)
            for result in (step.get("observation") or {}).get("results", ())}


@pytest.mark.parametrize("message", [
    {"role": "assistant", "content": [*SIGNED_BLOCKS, {"type": "text", "text": "Adding it."},
                                      {"type": "tool_use", "id": "toolu_1", "name": "add_item",
                                       "input": {"item": "crate"}}]},
    {"role": "assistant", "content": "Adding it.", "reasoning_content": "Check the list first.",
     "thinking_blocks": SIGNED_BLOCKS, "tool_calls": [_openai_call("add_item", {"item": "crate"}, "toolu_1")]},
], ids=["anthropic", "litellm"])
def test_a_recorded_calls_thinking_keeps_its_signature_and_redacted_data_byte_for_byte(client, env, message):
    """What a replay sends back to the provider, which refuses a thinking block whose signature changed."""
    _register(client, env[1])
    task_id = _send(client, "go")

    assert _proxy(client, "record", task_id=task_id, message=message).status_code == 200
    _done(client, task_id, "a", _add("crate"))
    _reply(client, task_id)

    assert _attrs(_trajectory(client, task_id)[0], "gen_ai.completion")["content"] == [
        *SIGNED_BLOCKS, {"type": "text", "text": "Adding it."},
        {"type": "tool_use", "id": "toolu_1", "name": "add_item", "input": {"item": "crate"}}]


@pytest.mark.parametrize("block", [{"type": "unknown"}, {"type": "thinking"}, "thinking"])
def test_a_thinking_block_that_cant_be_read_is_refused(client, block):
    task_id = _send(client, "go")

    message = {"role": "assistant", "content": "Hi.", "thinking_blocks": [block]}
    assert _proxy(client, "record", task_id=task_id, message=message).status_code == 400


def test_a_recorded_calls_whole_usage_is_kept_on_its_span(client):
    task_id = _send(client, "go")
    usage = {"input_tokens": 3, "output_tokens": 9, "cache_read_input_tokens": 100, "cache_creation_input_tokens": 20}

    recorded = _proxy(client, "record", task_id=task_id, message="Thinking.", model="claude", usage=usage)
    assert recorded.status_code == 200
    assert _proxy(client, "record", task_id=task_id, message="More.").status_code == 200
    _reply(client, task_id)

    first, second, _ = _trajectory(client, task_id)
    assert _attrs(first, USAGE) == {"input_tokens": 123, "output_tokens": 9, "total_tokens": 132,
                                    "cache_read_tokens": 100, "cache_write_tokens": 20, "input_includes_cache": True}
    assert (first["attributes"]["gen_ai.usage.input_tokens"], first["attributes"]["gen_ai.usage.output_tokens"]) == (
        123, 9)
    assert USAGE not in second["attributes"]


def test_each_action_records_the_id_and_place_of_the_call_it_ran_even_when_two_calls_are_alike(client, env):
    _register(client, env[1])
    task_id = _send(client, "go")
    message = {"role": "assistant", "content": None, "tool_calls": [
        _openai_call("add_item", {"item": "crate"}, "c1"), _openai_call("add_item", {"item": "crate"}, "c2"),
        _openai_call("bash", {"command": "true"})]}

    assert _proxy(client, "record", task_id=task_id, message=message).status_code == 200
    _done(client, task_id, "second", _add("crate"))
    _done(client, task_id, "first", _add("crate"))
    _done(client, task_id, "third", _bash("true"))
    _reply(client, task_id)

    chat, *actions, _ = _trajectory(client, task_id)
    minted = _attrs(chat, "gen_ai.completion")["content"][2]["id"]
    assert minted.startswith("call_") and len(minted) == len("call_") + 16
    assert [span["attributes"][CALL_ID] for span in actions] == ["c1", "c2", minted]
    assert [span["attributes"][CALL_INDEX] for span in actions] == [0, 1, 2]


def test_a_result_that_ends_after_the_next_call_reused_its_id_answers_its_own_call(client):
    """Each call's place counts on across the turn's recorded calls."""
    task_id = _send(client, "go")
    first, second = ({"role": "assistant", "content": None,
                      "tool_calls": [_openai_call("bash", {"command": command}, "call_0")]}
                     for command in ("sleep 1; echo one", "echo two"))

    assert _proxy(client, "record", task_id=task_id, message=first).status_code == 200
    started = _proxy(client, "act", task_id=task_id, action_id="slow", action=_bash("sleep 1; echo one"))
    assert started.status_code == 200 and not started.json()["done"]
    assert _proxy(client, "record", task_id=task_id, message=second).status_code == 200
    _done(client, task_id, "quick", _bash("echo two"))
    while not _proxy(client, "result", action_id="slow").json()["done"]:
        pass
    _reply(client, task_id)

    actions = [span for span in _trajectory(client, task_id) if span["attributes"]["gen_ai.operation.name"]
               == "execute_tool"]
    assert [(span["attributes"][CALL_ID], span["attributes"][CALL_INDEX]) for span in actions] == [
        ("call_0", 1), ("call_0", 0)]
    document = _atif(client, task_id)
    assert {call_id: result["content"] for call_id, result in _results(document).items()} == {
        "call_0": "one\n", "call_0#2": "two\n"}


def test_the_proxys_own_bash_calls_under_one_id_are_each_answered_by_their_own_result(client):
    """Its span records a command alone, so the first call's other arguments can't tell them apart: its place does."""
    count = "expr $(cat n 2>/dev/null || echo 0) + 1 > m; mv m n; cat n"
    task_id = _send(client, "go")
    message = {"role": "assistant", "content": None, "tool_calls": [
        _openai_call("bash", {"command": count, "timeout": 30}, "call_0"),
        _openai_call("bash", {"command": count}, "call_0")]}

    assert _proxy(client, "record", task_id=task_id, message=message).status_code == 200
    _done(client, task_id, "first", _bash(count))
    _done(client, task_id, "second", _bash(count))
    _reply(client, task_id)

    assert {call_id: result["content"] for call_id, result in _results(_atif(client, task_id)).items()} == {
        "call_0": "1\n", "call_0#2": "2\n"}


def test_an_action_no_recorded_call_made_answers_none_that_a_call_alike_recorded_while_it_ran_makes(client, tmp_path):
    """One started before the turn's first recorded call, ending after that call made the same call."""
    command = ("if mkdir held 2>/dev/null; then while [ ! -e go ]; do sleep 0.05; done; echo early; "
               "else touch go; sleep 0.5; echo made; fi")
    task_id = _send(client, "go")
    started = _proxy(client, "act", task_id=task_id, action_id="early", action=_bash(command))
    assert started.status_code == 200 and not started.json()["done"]
    deadline = time.monotonic() + 10
    while not (tmp_path / "held").exists():
        assert time.monotonic() < deadline
        time.sleep(0.01)
    message = {"role": "assistant", "content": None,
               "tool_calls": [_openai_call("bash", {"command": command}, "call_0")]}
    assert _proxy(client, "record", task_id=task_id, message=message).status_code == 200
    _done(client, task_id, "made", _bash(command))
    while not _proxy(client, "result", action_id="early").json()["done"]:
        pass
    _reply(client, task_id)

    document = _atif(client, task_id)
    assert {call_id: result["content"] for call_id, result in _results(document).items()} == {
        "call_0": "made\n", "early": "early\n"}
    assert [step["llm_call_count"] for step in _agent_steps(document)] == [1, 0, 0]


def test_an_action_no_recorded_call_made_records_its_own_id(client):
    task_id = _send(client, "go")

    _done(client, task_id, "b7", _bash("true"))
    _reply(client, task_id)

    [action, _] = _trajectory(client, task_id)
    assert action["attributes"][CALL_ID] == "b7" and CALL_INDEX not in action["attributes"]


def test_an_env_tools_result_is_kept_whole_on_its_span_only_when_some_of_it_isnt_text(client, env, shots):
    _register(client, env[1])
    _register(client, shots[1], "shots")
    task_id = _send(client, "go")

    _done(client, task_id, "s", {"kind": "tool", "server": "shots", "name": "shot", "arguments": {}})
    _done(client, task_id, "a", _add("crate"))
    _reply(client, task_id)

    shot, add, _ = _trajectory(client, task_id)
    [text, image] = _attrs(shot, TOOL_CONTENT)
    assert (text["type"], text["text"]) == ("text", "The page.")
    assert (image["type"], base64.b64decode(image["data"]), image["mimeType"]) == ("image", SHOT, "image/png")
    assert _attrs(shot, "gen_ai.completion") == {"output": "The page."}
    assert TOOL_CONTENT not in add["attributes"]


def test_a_turn_read_as_atif_is_its_model_calls_with_their_thinking_and_the_results_of_their_calls(client, env, shots):
    _register(client, env[1])
    _register(client, shots[1], "shots")
    task_id = _send(client, "Add a crate and look.")
    message = {"role": "assistant", "content": [
        *SIGNED_BLOCKS, {"type": "text", "text": "Adding it."},
        {"type": "tool_use", "id": "toolu_1", "name": "add_item", "input": {"item": "crate"}},
        {"type": "tool_use", "id": "toolu_2", "name": "shot", "input": {}},
        {"type": "tool_use", "id": "toolu_3", "name": "bash", "input": {"command": "exit 3"}},
        {"type": "tool_use", "id": "toolu_4", "name": "bash", "input": {"command": "sleep 5", "timeout": 1}}]}
    usage = {"input_tokens": 3, "output_tokens": 9, "cache_read_input_tokens": 100, "cache_creation_input_tokens": 20}

    assert _proxy(client, "record", task_id=task_id, message=message, model="claude-x", usage=usage).status_code == 200
    _done(client, task_id, "w", _bash("sleep 5", timeout_seconds=0.3))
    _done(client, task_id, "s", {"kind": "tool", "server": "shots", "name": "shot", "arguments": {}})
    _done(client, task_id, "e", _bash("exit 3"))
    _done(client, task_id, "a", _add("crate"))
    assert _proxy(client, "record", task_id=task_id, message="Added.", model="claude-x",
                  usage={"input_tokens": 200, "output_tokens": 4}).status_code == 200
    _reply(client, task_id, "Added.")
    document = _atif(client, task_id)

    assert errors_in(validate(document)) == []
    first, second = _agent_steps(document)
    assert (first["model_name"], first["message"], first["reasoning_content"]) == (
        "claude-x", "Adding it.", "Check the list first.")
    assert first["extra"]["agentenv"]["reasoning"] == [
        {"chars": len("Check the list first."), "visibility": "raw", "signature": SIGNATURE},
        {"chars": 0, "visibility": "redacted", "data": DATA}]
    assert {key: first["metrics"][key] for key in ("prompt_tokens", "completion_tokens", "cached_tokens")} == {
        "prompt_tokens": 123, "completion_tokens": 9, "cached_tokens": 100}
    assert [call["tool_call_id"] for call in first["tool_calls"]] == ["toolu_1", "toolu_2", "toolu_3", "toolu_4"]
    results = _results(document)
    assert "count" in json.loads(results["toolu_1"]["content"])
    [text, image] = results["toolu_2"]["content"]
    assert text == {"type": "text", "text": "The page."}
    assert image["type"] == "image" and image["source"]["path"].startswith("media/")
    assert base64.b64encode(SHOT).decode() not in json.dumps(document)
    assert {call_id: (results[call_id]["extra"]["agentenv"]["status"],
                      results[call_id]["extra"]["agentenv"].get("exit_code")) for call_id in ("toolu_3", "toolu_4")} \
        == {"toolu_3": ("error", 3), "toolu_4": ("timeout", None)}
    assert (second["message"], second["metrics"]["prompt_tokens"]) == ("Added.", 200)
    assert [span["attributes"]["gen_ai.operation.name"] for span in _trajectory(client, task_id)] == [
        "chat", "execute_tool", "execute_tool", "execute_tool", "execute_tool", "chat", "chain"]


def test_a_turn_with_no_recorded_calls_reads_each_action_as_a_step_with_no_model_call(client, env):
    _register(client, env[1])
    task_id = _send(client, "go")

    _done(client, task_id, "a1", _add("crate"))
    _done(client, task_id, "b1", _bash("echo hi"))
    _reply(client, task_id, "Both done.")
    document = _atif(client, task_id)

    assert errors_in(validate(document)) == []
    *actions, last = _agent_steps(document)
    assert [(step["llm_call_count"], [call["tool_call_id"] for call in step["tool_calls"]]) for step in actions] == [
        (0, ["a1"]), (0, ["b1"])]
    assert _results(document)["b1"]["content"] == "hi\n"
    assert (last["llm_call_count"], last["message"]) == (0, "Both done.")


def _context(index: int = 0) -> TurnContext:
    return TurnContext(index=index, context_id="ctx", task_id=f"t{index}", inbound=["go"],
                       started_at="2026-01-01T00:00:00Z")


def _chat(at: str, *content: dict[str, Any], **attributes: Any) -> dict[str, Any]:
    return {"name": "chat", "start_time": at, "end_time": at, "status": {"status_code": "OK"},
            "attributes": {"gen_ai.operation.name": "chat", "gen_ai.completion": json.dumps({"content": list(content)}),
                           **attributes}}


def _tool_span(at: str, name: str, arguments: dict[str, Any], output: str, call_id: str | None = None,
               index: int | None = None, **completion: Any) -> dict[str, Any]:
    attributes = {"gen_ai.operation.name": "execute_tool", "gen_ai.prompt": json.dumps({"input": arguments}),
                  "gen_ai.completion": json.dumps({"output": output, **completion})}
    if call_id is not None:
        attributes[CALL_ID] = call_id
    if index is not None:
        attributes[CALL_INDEX] = index
    return {"name": name, "start_time": at, "end_time": at, "status": {"status_code": "OK"}, "attributes": attributes}


def _use(call_id: str, name: str, arguments: dict[str, Any]) -> dict[str, Any]:
    return {"type": "tool_use", "id": call_id, "name": name, "input": arguments}


def _run(*spans: dict[str, Any]):
    result = check_adapter(ProxyAtif, [RecordedTask(context=_context(), records=[Fed(span) for span in spans],
                                                    final=["Done."], ended_at="2026-01-01T00:01:00Z")])
    result.raise_for_errors()
    return result


def _converted(*spans: dict[str, Any]) -> dict[str, Any]:
    return _run(*spans).document


def test_a_call_id_a_model_used_twice_is_numbered_and_each_result_answers_its_own(client):
    document = _converted(
        _chat("2026-01-01T00:00:01Z", _use("call_1", "add_item", {"item": "a"})),
        _tool_span("2026-01-01T00:00:02Z", "add_item", {"item": "a"}, "1", "call_1", 0),
        _chat("2026-01-01T00:00:03Z", _use("call_1", "add_item", {"item": "b"})),
        _tool_span("2026-01-01T00:00:04Z", "add_item", {"item": "b"}, "2", "call_1", 1))

    first, second, _ = _agent_steps(document)
    assert [call["tool_call_id"] for step in (first, second) for call in step["tool_calls"]] == ["call_1", "call_1#2"]
    assert {call_id: result["content"] for call_id, result in _results(document).items()} == {
        "call_1": "1", "call_1#2": "2"}


def test_a_result_answers_the_call_its_span_places_even_among_equal_calls_under_one_id(client):
    document = _converted(
        _chat("2026-01-01T00:00:01Z", _use("call_0", "add_item", {"item": "a"}),
              _use("call_0", "add_item", {"item": "a"})),
        _tool_span("2026-01-01T00:00:02Z", "add_item", {"item": "a"}, "second", "call_0", 1),
        _tool_span("2026-01-01T00:00:03Z", "add_item", {"item": "a"}, "first", "call_0", 0))

    assert {call_id: result["content"] for call_id, result in _results(document).items()} == {
        "call_0": "first", "call_0#2": "second"}
    assert len(_agent_steps(document)) == 2


def test_a_result_placing_a_call_that_has_one_is_a_step_of_its_own_rather_than_failing_the_copy(client):
    document = _converted(
        _chat("2026-01-01T00:00:01Z", _use("x", "add_item", {"item": "a"}), _use("y", "add_item", {"item": "a"})),
        _tool_span("2026-01-01T00:00:02Z", "add_item", {"item": "a"}, "first", "x", 0),
        _tool_span("2026-01-01T00:00:03Z", "add_item", {"item": "a"}, "again", "x", 0))

    assert {call_id: result["content"] for call_id, result in _results(document).items()} == {
        "x": "first", "x#2": "again"}
    assert [step["llm_call_count"] for step in _agent_steps(document)] == [1, 0, 0]


def test_a_span_recorded_before_the_proxy_placed_its_calls_answers_the_first_call_alike(client):
    """A bash call by its command alone, since the proxy's own bash span records nothing else."""
    document = _converted(
        _chat("2026-01-01T00:00:01Z", _use("x", "add_item", {"item": "a"}), _use("y", "add_item", {"item": "a"}),
              _use("z", "bash", {"command": "true", "timeout": 30})),
        _tool_span("2026-01-01T00:00:02Z", "bash", {"command": "true"}, "", exit_code=0),
        _tool_span("2026-01-01T00:00:03Z", "add_item", {"item": "a"}, "1"),
        _tool_span("2026-01-01T00:00:04Z", "add_item", {"item": "a"}, "2"))

    assert {call_id: result["content"] for call_id, result in _results(document).items()} == {
        "z": "", "x": "1", "y": "2"}
    assert len(_agent_steps(document)) == 2


def test_a_span_recorded_before_the_proxy_placed_its_calls_finds_an_envs_own_bash_call_by_all_its_arguments(client):
    """Only the proxy's own shell records a command alone."""
    document = _converted(
        _chat("2026-01-01T00:00:01Z", _use("x", "bash", {"command": "ls", "cwd": "/a"}),
              _use("y", "bash", {"command": "ls", "cwd": "/b"})),
        _tool_span("2026-01-01T00:00:02Z", "bash", {"command": "ls", "cwd": "/b"}, "b.txt"),
        _tool_span("2026-01-01T00:00:03Z", "bash", {"command": "ls", "cwd": "/a"}, "a.txt"))

    assert {call_id: result["content"] for call_id, result in _results(document).items()} == {
        "x": "a.txt", "y": "b.txt"}


def test_a_resources_bytes_are_a_media_file_and_a_block_whose_bytes_cant_be_typed_stays_as_written(client):
    """A resource's blob typed as it says, else as bytes alone; its text, a link, or an image with no media type, as
    its JSON."""
    pdf = b"%PDF-1.4 a page"
    content = [{"type": "resource", "resource": {"uri": "file:///r.pdf", "mimeType": "application/pdf",
                                                 "blob": base64.b64encode(pdf).decode()}},
               {"type": "resource", "resource": {"uri": "file:///r.bin", "blob": base64.b64encode(b"raw").decode()}},
               {"type": "resource", "resource": {"uri": "file:///r.png", "mimeType": "image/png",
                                                 "blob": base64.b64encode(SHOT).decode()}},
               {"type": "resource", "resource": {"uri": "file:///r.txt", "text": "notes"}},
               {"type": "resource_link", "uri": "file:///r.md", "name": "r.md"},
               {"type": "image", "data": base64.b64encode(SHOT).decode(), "mimeType": "png"}]
    span = _tool_span("2026-01-01T00:00:02Z", "read", {}, "", "r", 0)
    span["attributes"][TOOL_CONTENT] = json.dumps(content)

    run = _run(_chat("2026-01-01T00:00:01Z", _use("r", "read", {})), span)

    pdf_note, raw_note, image, text, link, unnamed = _results(run.document)["r"]["content"]
    assert [part["type"] for part in (pdf_note, raw_note, image)] == ["text", "text", "image"]
    assert sorted(run.media.values()) == sorted([pdf, b"raw", SHOT])
    assert [json.loads(part["text"]) for part in (text, link, unnamed)] == content[3:]
    assert base64.b64encode(pdf).decode() not in json.dumps(run.document)


@pytest.mark.parametrize(("usage", "metrics"), [
    ({"input_tokens": 120, "cache_read_tokens": 100, "input_includes_cache": True},
     {"prompt_tokens": 120, "completion_tokens": 7, "cached_tokens": 100}),
    ({"input_tokens": 120, "cache_read_tokens": 100}, {"completion_tokens": 7}),
    (None, {"prompt_tokens": 120, "completion_tokens": 7}),
    ({"input_tokens": 120, "cache_read_tokens": 100, "cache_write_tokens": 30, "input_includes_cache": True},
     {"completion_tokens": 7}),
])
def test_a_model_steps_prompt_is_written_only_when_its_call_says_whether_it_holds_its_cache(client, usage, metrics):
    """Nor when it says its input holds more cache than the input counts, as a driver may report."""
    attributes = {"gen_ai.usage.input_tokens": 120, "gen_ai.usage.output_tokens": 7,
                  **({USAGE: json.dumps(usage)} if usage else {})}

    [step, _] = _agent_steps(_converted(_chat("2026-01-01T00:00:01Z", {"type": "text", "text": "Hi."}, **attributes)))

    assert {key: value for key, value in step["metrics"].items() if key in (
        "prompt_tokens", "completion_tokens", "cached_tokens")} == metrics


def test_a_span_the_adapter_doesnt_know_is_counted_and_the_turns_own_is_left_to_the_task(client):
    document = _converted(
        {"name": "other", "attributes": {"gen_ai.operation.name": "embeddings"}},
        {"name": "turn", "attributes": {"gen_ai.operation.name": "chain"}})

    assert document["extra"]["agentenv"]["unmatched"] == {"embeddings": 1}


def test_from_atif_gives_back_the_spans_a_replay_sends_the_provider_signatures_and_all(client):
    """The replayed RL thinking turn: the model's blocks as it gave them, the results it was sent under its own ids."""
    shot = {"type": "image", "data": base64.b64encode(SHOT).decode(), "mimeType": "image/png"}
    recorded = [
        _chat("2026-01-01T00:00:01Z", *SIGNED_BLOCKS, {"type": "text", "text": "Looking."},
              _use("toolu_1", "shot", {}), **{"gen_ai.request.model": "claude-x", "gen_ai.usage.input_tokens": 50,
                                               "gen_ai.usage.output_tokens": 5}),
        {**_tool_span("2026-01-01T00:00:02Z", "shot", {}, "The page.", "toolu_1", 0),
         "attributes": {**_tool_span("2026-01-01T00:00:02Z", "shot", {}, "The page.", "toolu_1", 0)["attributes"],
                        TOOL_CONTENT: json.dumps([{"type": "text", "text": "The page."}, shot])}},
        _chat("2026-01-01T00:00:03Z", {"type": "text", "text": "Done."})]
    document = _converted(*recorded)

    spans = ProxyAtif.from_atif(document).log

    chat = next(span for span in spans if span["attributes"]["gen_ai.operation.name"] == "chat")
    assert json.loads(chat["attributes"]["gen_ai.completion"])["content"] == json.loads(
        recorded[0]["attributes"]["gen_ai.completion"])["content"]
    assert (chat["attributes"]["gen_ai.request.model"], chat["attributes"]["gen_ai.usage.input_tokens"]) == (
        "claude-x", 50)
    [result] = [span for span in spans if span["attributes"]["gen_ai.operation.name"] == "execute_tool"]
    assert (result["name"], result["attributes"][CALL_ID], result["attributes"][CALL_INDEX]) == ("shot", "toolu_1", 0)
    assert [span["attributes"]["gen_ai.operation.name"] for span in spans] == ["chat", "execute_tool", "chat", "chain"]
    assert json.loads(spans[-1]["attributes"]["gen_ai.prompt"])["prompt"] == "go"


def test_the_card_offers_atif_beside_the_proxys_own_spans_which_a_read_naming_no_format_still_gets(client):
    card = client.get("/.well-known/agent-card.json").json()
    [trajectory] = [ext for ext in card["capabilities"]["extensions"] if ext["uri"].endswith("trajectory/v1")]
    assert (trajectory["params"]["formats"], trajectory["params"]["native"], trajectory["params"]["default"]) == (
        [NATIVE_FORMAT, FORMAT], NATIVE_FORMAT, NATIVE_FORMAT)
    task_id = _send(client, "go")
    _reply(client, task_id)

    assert [span["name"] for span in _trajectory(client, task_id)] == ["turn"]
