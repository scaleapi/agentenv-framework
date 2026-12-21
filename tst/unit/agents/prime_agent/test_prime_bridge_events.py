"""A run's ``--mode json`` events (prime_bridge.EventParser), the session logs fed to the atif/1 copy
(prime_bridge.SessionFeed), and which failures a resume may get past (prime_bridge.resumable_failure): the answer is the
last response with text or without tool calls, an error when it ended in one; tool calls run from their start to their
end; a subagent's log, under its parent's session-artifacts, is read whole lines at a time, deepest first."""

from __future__ import annotations

import json

import pytest

from tst.unit.agents.prime_agent import records as r
from tst.unit.agents.prime_agent.agent import prime_bridge

SESSION = "019b2a10-0c1e-7a40-9d1b-5e6f7a8b9c01"


def _parse(*events: dict, max_turns: int | None = None, seen: list | None = None) -> prime_bridge.EventParser:
    named: list[str] = []
    parser = prime_bridge.EventParser(seen.append if seen is not None else None, on_session=named.append,
                                      max_turns=max_turns)
    for line in r.lines(*events).decode().splitlines():
        parser.on_line(line)
    parser.named = named
    return parser


def test_a_run_answers_with_its_last_response_and_counts_its_calls_and_responses():
    first = r.assistant(r.text("Looking."), r.tool_call("call_0", "print(1)"), r.tool_call("call_1", "print(2)"))
    seen: list[dict] = []
    parser = _parse(*r.run_events(SESSION, "go", first, r.result("call_0", r.text("1")),
                                  r.result("call_1", r.text("2")), r.assistant(r.text("Done: 3"))), seen=seen)

    result = parser.result(b"", 0)

    assert result.error is None and result.response == "Done: 3" and result.session_id == SESSION
    assert parser.named == [SESSION]
    assert (result.tool_call_count, result.responses) == (2, 2)
    assert result.trajectory == seen and seen[0]["type"] == "session" and seen[-1]["type"] == "agent_end"


def test_a_call_id_a_later_response_reuses_is_counted_again():
    """vLLM numbers each response's calls from zero (``functions.python_repl:0``)."""
    call = "functions.python_repl:0"
    parser = _parse(*r.run_events(SESSION, "go", r.assistant(r.tool_call(call, "print(1)")), r.result(call, r.text("1")),
                                  r.assistant(r.tool_call(call, "print(2)")), r.result(call, r.text("2")),
                                  r.assistant(r.text("Done"))))

    assert (parser.result(b"", 0).tool_call_count, parser.tools_running()) == (2, False)


def test_a_response_with_text_and_calls_answers_when_nothing_follows_it():
    parser = _parse(*r.run_events(SESSION, "go", r.assistant(r.text("Partial."), r.tool_call("call_0", "x")),
                                  r.result("call_0", r.text("ok"))))

    assert parser.result(b"", 0).response == "Partial."


def test_a_tool_runs_from_its_start_to_its_end():
    parser = prime_bridge.EventParser()
    parser.on_line(json.dumps(r.event("tool_execution_start", toolCallId="call_0", toolName="python_repl", args={})))
    assert parser.tools_running()
    parser.on_line(json.dumps(r.event("tool_execution_progress", toolCallId="call_0", elapsedMs=1000)))
    assert parser.tools_running()
    parser.on_line(json.dumps(r.event("tool_execution_end", toolCallId="call_0", toolName="python_repl",
                                      result={"content": []}, isError=True)))
    assert not parser.tools_running()


def test_a_compaction_runs_from_its_start_to_its_end():
    """The CLI prints nothing while it writes a compaction's summary: the stall watchdog waits as for a tool call."""
    parser = prime_bridge.EventParser()
    parser.on_line(json.dumps(r.event("compaction_start", reason="threshold")))
    assert parser.tools_running()
    parser.on_line(json.dumps(r.event("compaction_end", reason="threshold", aborted=False, willRetry=False)))
    assert not parser.tools_running()


def test_the_root_loop_waits_quietly_between_its_runs():
    """Once a run ends the CLI may hold the turn open, printing nothing, for a cell it auto-backgrounded: the stall
    watchdog waits until the cell's notice starts the next run, whose silence it watches again."""
    parser = prime_bridge.EventParser()
    parser.on_line(json.dumps(r.header(SESSION)))
    assert not parser.waiting()
    parser.on_line(json.dumps(r.event("agent_start")))
    assert not parser.waiting()
    parser.on_line(json.dumps(r.event("agent_end", messages=[])))
    assert parser.waiting() and not parser.tools_running()
    parser.on_line(json.dumps(r.event("agent_start")))
    assert not parser.waiting()


def test_the_streaming_events_are_neither_kept_nor_handed_on():
    """A message_update repeats the whole partial message at each delta; the message_end after it holds it whole."""
    seen: list[dict] = []
    parser = prime_bridge.EventParser(seen.append)
    for kind in ("message_update", "tool_execution_update"):
        parser.on_line(json.dumps(r.event(kind, message={"role": "assistant", "content": [r.text("x" * 1000)]})))
    parser.on_line(json.dumps(r.event("turn_start")))

    assert [event["type"] for event in parser.trajectory] == ["turn_start"] and seen == parser.trajectory


def test_a_response_that_ended_in_an_error_fails_the_run_with_its_message():
    failed = r.assistant(stop="error", error="502 upstream connect error")

    result = _parse(*r.run_events(SESSION, "go", failed)).result(b"", 0)

    assert result.error == result.failure == "502 upstream connect error" and result.response == ""


def test_an_aborted_response_fails_the_run():
    result = _parse(*r.run_events(SESSION, "go", r.assistant(stop="aborted"))).result(b"", 0)

    assert result.error == "Request error" and result.failure == "Request error"


def test_a_run_without_an_answer_fails_with_the_end_of_its_stderr():
    result = _parse(r.header(SESSION)).result(b"warning: x\nerror: no model named nope\n", 1)

    assert result.error == "warning: x | error: no model named nope" and result.failure is None
    assert _parse().result(b"", 2).error == "prime-agent exited with code 2 without an answer"


@pytest.mark.parametrize("stopped, error", [
    ("timeout", "prime-agent timed out after 30s"),
    ("stall", "prime-agent printed nothing and wrote no session log for"),
    ("turns", "Reached maximum number of turns (1)"),
])
def test_a_run_the_bridge_stopped_says_why(stopped, error):
    result = _parse(r.header(SESSION), max_turns=1).result(b"", None, stopped, 30)

    assert result.error.startswith(error)


def test_a_timeout_between_runs_leaves_the_runs_answer_standing():
    """The CLI holds the turn after the model has answered, for a cell it left running: a timeout then cuts only that
    cell. One inside a run, or after a run that ended in an error, still fails the run."""
    answered = r.run_events(SESSION, "go", r.assistant(r.text("Done; the poll reports overnight.")))
    held = _parse(*answered).result(b"", -9, "timeout", 30)
    mid_run = _parse(*answered, r.event("agent_start")).result(b"", -9, "timeout", 30)
    errored = _parse(*r.run_events(SESSION, "go", r.assistant(stop="error"))).result(b"", -9, "timeout", 30)

    assert (held.error, held.response) == (None, "Done; the poll reports overnight.")
    assert mid_run.error == errored.error == "prime-agent timed out after 30s"


def test_the_turn_limit_is_reached_at_the_last_allowed_response_that_asks_for_tools():
    asks = r.assistant(r.tool_call("call_0", "x"))
    events = r.run_events(SESSION, "go", asks)

    assert _parse(*events, max_turns=1).limited()
    assert not _parse(*events, max_turns=2).limited()
    assert not _parse(*r.run_events(SESSION, "go", r.assistant(r.text("done"))), max_turns=1).limited()
    assert not _parse(*events).limited()


def test_a_line_that_isnt_a_json_object_is_skipped():
    parser = prime_bridge.EventParser()
    for line in ("", "not json", "[1, 2]", json.dumps(r.header(SESSION))):
        parser.on_line(line)

    assert parser.session_id == SESSION and len(parser.trajectory) == 1


@pytest.mark.parametrize("failure, resumable", [
    ("502 upstream connect error", True), ("503 Service Unavailable", True), ("408 Request Timeout", True),
    ("HTTP 529 overloaded", True), ("400 invalid reasoning_effort", False), ("401 Unauthorized", False),
    ("429 rate limit exceeded", False), ("connection reset by peer", True), ("stream ended unexpectedly", True),
    ("context length exceeded", False), ("invalid api key", False), ("something odd", False),
])
def test_only_a_failure_the_endpoint_caused_is_resumed(failure, resumable):
    result = prime_bridge.PrimeResult(response="", tool_call_count=0, session_id=SESSION, error=failure,
                                      failure=failure)

    assert (prime_bridge.resumable_failure(result) == failure) is resumable


def test_a_failure_without_a_session_or_a_responses_error_is_not_resumed():
    assert prime_bridge.resumable_failure(prime_bridge.PrimeResult("", 0, None, error="502 x", failure="502 x")) is None
    assert prime_bridge.resumable_failure(prime_bridge.PrimeResult("", 0, SESSION, error="timed out")) is None


@pytest.fixture
def folder(monkeypatch, tmp_path):
    monkeypatch.setattr(prime_bridge, "CONTEXTS_ROOT", str(tmp_path))
    return prime_bridge.agent_dir("ctx")


def _append(path, *entries: dict, partial: str = "") -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a") as file:
        file.write("".join(json.dumps(entry) + "\n" for entry in entries) + partial)


def _entries(records: list[tuple[str, dict]]) -> list[tuple[str | None, str | None, str]]:
    assert {name for name, _ in records} <= {"session"}
    return [(record["session"], record["parent"], record["entry"]["type"]) for _, record in records]


def test_the_root_log_is_fed_from_where_it_ended_when_the_turn_began_whole_lines_at_a_time(folder):
    log = folder / "sessions" / f"{SESSION}.jsonl"
    _append(log, r.header(SESSION), r.message(r.user("earlier")))
    feed = prime_bridge.SessionFeed("ctx")
    assert feed.read() == []

    feed.root(SESSION)
    _append(log, r.message(r.user("now")), partial='{"type": "message", ')
    assert _entries(feed.read()) == [(SESSION, None, "message")]
    _append(log, partial='"id": "x"}')
    assert feed.read() == []
    assert _entries(feed.read(final=True)) == [(SESSION, None, "message")]


def test_a_subagents_log_is_found_under_its_parents_session_artifacts_and_fed_before_its_parents(folder):
    child, grandchild = "019b2a20-2e3f-7c61-9f3d-7a8b9c0d1e03", "019b2a20-3f40-7d72-8a4e-8b9c0d1e2f04"
    feed = prime_bridge.SessionFeed("ctx", SESSION)
    _append(folder / "sessions" / f"{SESSION}.jsonl", r.header(SESSION))
    _append(folder / "session-artifacts" / SESSION / "child-1" / f"{child}.jsonl",
            r.header(child, parent="/p.jsonl", depth=1), r.entry("session_info", name="counter"))
    _append(folder / "session-artifacts" / child / "child-2" / f"{grandchild}.jsonl",
            r.header(grandchild, parent="/c.jsonl", depth=2))
    # A file under session-artifacts that isn't a session log, and an unrelated session's subagent.
    _append(folder / "session-artifacts" / SESSION / "child-1" / "board.jsonl", {"kind": "note"})
    _append(folder / "session-artifacts" / "elsewhere" / "child-3" / "x.jsonl", r.header("x"))

    assert _entries(feed.read()) == [(grandchild, child, "session"), (child, SESSION, "session"),
                                     (child, SESSION, "session_info"), (SESSION, None, "session")]
    _append(folder / "sessions" / f"{SESSION}.jsonl", r.message(r.user("go")))
    _append(folder / "session-artifacts" / SESSION / "child-1" / f"{child}.jsonl", r.message(r.user("count")))
    assert _entries(feed.read()) == [(child, SESSION, "message"), (SESSION, None, "message")]


def test_an_earlier_turns_subagent_feeds_nothing_new(folder):
    child = "019b2a20-2e3f-7c61-9f3d-7a8b9c0d1e03"
    _append(folder / "sessions" / f"{SESSION}.jsonl", r.header(SESSION))
    _append(folder / "session-artifacts" / SESSION / "child-1" / f"{child}.jsonl", r.header(child, parent="/p"))
    feed = prime_bridge.SessionFeed("ctx", SESSION)

    assert feed.read() == []


def test_the_last_activity_is_any_of_the_contexts_logs_a_subagents_included(folder):
    assert prime_bridge.last_activity("ctx") == 0.0
    child = folder / "session-artifacts" / SESSION / "child-1" / "c.jsonl"
    _append(child, r.header("c"))

    assert prime_bridge.last_activity("ctx") == child.stat().st_mtime
