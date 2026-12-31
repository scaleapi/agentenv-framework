"""The CLI's streaming-json events, as the pinned CLI prints them (grok_bridge.EventParser): the answer is the run's
last model response's text, tool calls are counted once each, and a run that reached its turn limit, timed out,
stalled, failed or ended without an `end` event is a failure, which a resume may get past only when the endpoint failed
it."""

from __future__ import annotations

import json

import pytest

from tst.unit.agents.grok_build.agent import grok_bridge

USAGE = {"type": "usage", "usage": {"input_tokens": 11884, "output_tokens": 66, "cache_read_input_tokens": 1536,
                                    "cache_creation_input_tokens": 0, "reasoning_tokens": 19}, "signature": "sig"}
COMMANDS = {"type": "available_commands", "tools": [], "commands": []}


def _call(call_id: str, name: str = "run_terminal_command") -> list[dict]:
    return [{"type": "tool_call", "toolCallId": call_id, "title": name, "kind": "execute", "status": "pending",
             "toolName": name, "rawInput": {"command": "echo four"}, "content": [], "locations": []},
            {"type": "tool_call_update", "toolCallId": call_id, "status": None, "content": [], "rawOutput": None},
            {"type": "tool_call_update", "toolCallId": call_id, "status": "in_progress", "content": []},
            {"type": "tool_call_update", "toolCallId": call_id, "status": "completed",
             "content": [{"type": "content", "content": {"type": "text", "text": "four\n"}}]}]


def _text(*chunks: str) -> list[dict]:
    return [{"type": "text", "data": chunk} for chunk in chunks]


END = {"type": "end", "stopReason": "end_turn", "sessionId": "5db9bff0", "requestId": "r1", "num_turns": 2}


def _parse(events: list[dict], returncode: int = 0, stderr: bytes = b"", **kwargs):
    seen: list[dict] = []
    parser = grok_bridge.EventParser(seen.append, "minted")
    for event in events:
        parser.on_line(json.dumps(event))
    return parser.result(stderr, returncode, **kwargs), seen


def test_the_answer_is_the_last_responses_text_and_each_tool_call_counts_once():
    events = [COMMANDS, {"type": "thought", "data": "I will look."}, *_text("Let me ", "check."), USAGE,
              *_call("c-0", "read_file"), *_call("c-1"), COMMANDS, *_text("The answer", " is **4711**."), USAGE, END]

    result, seen = _parse(events)

    assert result.error is None
    assert result.response == "The answer is **4711**."
    assert (result.tool_call_count, result.responses, result.session_id) == (2, 2, "5db9bff0")
    assert [event["type"] for event in seen] == [event["type"] for event in events]
    assert all("timestamp" in event for event in seen) and seen == result.trajectory


def test_a_final_response_with_no_text_answers_nothing_rather_than_an_earlier_one():
    result, _ = _parse([*_text("Running it."), USAGE, *_call("c-0"), USAGE, END])

    assert result.response == ""


def test_a_line_that_isnt_a_json_object_is_skipped():
    parser = grok_bridge.EventParser()
    for line in ["", "not json", "[1, 2]", json.dumps(END)]:
        parser.on_line(line)

    assert [event["type"] for event in parser.trajectory] == ["end"]


def test_a_tool_call_runs_from_its_start_to_its_completed_or_failed_update():
    parser = grok_bridge.EventParser()
    first, *_, done = _call("c-0")
    parser.on_line(json.dumps(first))
    assert parser.tools_running()
    parser.on_line(json.dumps({**done, "status": "failed"}))
    assert not parser.tools_running()


@pytest.mark.parametrize("events, returncode, kwargs, error", [
    ([USAGE, *_call("c-0"), {"type": "max_turns_reached"}, {**END, "stopReason": "cancelled"}], 1, {},
     "Reached maximum number of turns"),
    ([USAGE], None, {"stopped": "timeout", "timeout_s": 90}, "grok timed out after 90s"),
    ([USAGE], None, {"stopped": "stall"}, "grok printed nothing for"),
    ([USAGE, {"type": "error", "message": 'Internal error: {"message":"upstream","http_status":502}'}], 1, {},
     'Internal error: {"message":"upstream","http_status":502}'),
    ([USAGE], 1, {"stderr": b"Error: Couldn't create session: Session does not exist\n"},
     "Error: Couldn't create session: Session does not exist"),
    ([], 2, {}, "grok exited with code 2 without ending its turn"),
])
def test_a_run_that_didnt_end_its_turn_is_a_failure(events, returncode, kwargs, error):
    stderr = kwargs.pop("stderr", b"")
    result, _ = _parse(events, returncode, stderr, **kwargs)

    assert result.error is not None and result.error.startswith(error)


@pytest.mark.parametrize("stop, code", [("max_tokens", "output_token_limit"), ("refusal", "refusal")])
def test_a_turn_the_model_cut_off_or_refused_is_a_failure_with_its_code(stop, code):
    result, _ = _parse([*_text("Partial"), USAGE, {**END, "stopReason": stop}])

    assert result.error_code == code and result.response == "Partial"


def test_the_clis_structured_output_and_its_failure_to_make_one_are_read_from_end():
    parser = grok_bridge.EventParser()
    parser.on_line(json.dumps({**END, "structuredOutput": {"ok": True}}))
    assert parser.structured_output == {"ok": True} and parser.result(b"", 0).error is None

    result, _ = _parse([{**END, "structuredOutputError": "no valid output after 3 tries"}])
    assert result.error_code == "invalid_output_format" and "after 3 tries" in result.error


@pytest.mark.parametrize("message, resumed", [
    ('Internal error: {"message":"upstream","http_status":502}', True),
    ('Internal error: {"message":"timeout","http_status":408}', True),
    ("Model is temporarily overloaded. Try again in a moment.", True),
    ("The model stopped responding after 300s.", True),
    ('Internal error: {"message":"bad","http_status":400}', False),
    ('Internal error: {"message":"context length exceeded","http_status":413}', False),
    ("Rate limited: try again later", False),
    ("Authentication required", False),
])
def test_only_an_endpoint_failure_after_the_clis_own_retries_is_resumed(message, resumed):
    result, _ = _parse([USAGE, {"type": "error", "message": message}], 1)

    assert (grok_bridge.resumable_failure(result) is not None) is resumed


def test_a_failure_the_endpoint_didnt_cause_is_never_resumed():
    timed_out, _ = _parse([USAGE], None, stopped="timeout", timeout_s=5)

    assert grok_bridge.resumable_failure(timed_out) is None


def test_a_foreground_sub_agents_events_are_neither_root_responses_nor_the_answer():
    spawn = {"type": "tool_call", "toolCallId": "spawn-1", "status": "pending", "toolName": "spawn_subagent",
             "rawInput": {"prompt": "count lines", "background": False}}
    done = {"type": "tool_call_update", "toolCallId": "spawn-1", "status": "completed",
            "content": [{"type": "content", "content": {"type": "text", "text": "21"}}]}
    events = [*_text("Delegating."), USAGE, spawn, USAGE, *_call("sub-call"), *_text("21 lines"), USAGE, done,
              *_text("There are 21."), USAGE, END]

    result, _ = _parse(events)

    assert result.response == "There are 21." and result.responses == 2 and result.tool_call_count == 2


# The events of a background monitor, as the CLI printed them in a run that waited 25 minutes for a reply.
MONITOR = [{"type": "tool_call", "toolCallId": "m-1", "title": "monitor", "kind": "monitor", "status": "pending",
            "toolName": "monitor", "rawInput": {"command": "sleep 1500 && echo CHECK", "timeout_ms": 1800000}},
           {"type": "tool_call_update", "toolCallId": "m-1", "status": None, "content": [], "rawOutput": None},
           {"type": "tool_call_update", "toolCallId": "m-1", "status": "completed", "content": [],
            "rawOutput": {"type": "Monitor", "taskId": "t-1", "timeoutMs": 1800000, "persistent": False}}]


def test_a_background_monitor_lets_the_cli_stay_quiet_until_it_times_out(monkeypatch):
    now = [1000.0]
    monkeypatch.setattr(grok_bridge.time, "monotonic", lambda: now[0])
    parser = grok_bridge.EventParser(None, "minted")
    assert parser.quiet_s() == grok_bridge._INACTIVITY_TIMEOUT_S

    for event in MONITOR:
        parser.on_line(json.dumps(event))

    assert not parser.tools_running()
    assert parser.quiet_s() == 1800 + grok_bridge._INACTIVITY_TIMEOUT_S
    now[0] += 1800 + 5
    assert parser.quiet_s() == grok_bridge._INACTIVITY_TIMEOUT_S
