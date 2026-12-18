"""The ``exec --json`` records of a run (muse_bridge.EventParser): its answer is the terminal record's text, else what
its output deltas printed; tool calls are its ``tool.*`` tasks, each counted once and running from its start to its end;
model calls are its ``model.*`` tasks; a run that failed, was cancelled or never ended says why; every record is kept
and handed on as it is parsed."""

from __future__ import annotations

from tst.unit.agents.muse_code import records as r
from tst.unit.agents.muse_code.agent import muse_bridge


def _parse(*entries) -> muse_bridge.EventParser:
    parser = muse_bridge.EventParser(session_id="sess")
    for line in r.lines(*entries).decode().splitlines():
        parser.on_line(line)
    return parser


def test_a_completed_run_answers_with_its_terminal_text_and_counts_its_calls():
    parser = _parse(r.model_call("m-1"), r.tool_call("t-1", "read_file"), r.tool_call("t-2", "bash"),
                    r.model_call("m-2"), r.delta("Not"), r.delta("es"), r.usage(), r.terminal(text="Notes: 4711"))

    result = parser.result(b"", 0)

    assert parser.finished() and result.error is None and result.terminal == "completed"
    assert result.response == "Notes: 4711"
    assert (result.tool_call_count, result.responses) == (2, 2)
    assert result.session_id == "sess" and len(result.trajectory) == 16


def test_without_terminal_text_the_answer_is_what_the_run_printed():
    result = _parse(r.model_call("m-1"), r.delta("hel"), r.delta("lo "), r.terminal(text=None)).result(b"", 0)

    assert result.response == "hello"


def test_a_tool_runs_from_its_start_to_its_end_however_it_ends():
    parser = muse_bridge.EventParser()
    for entry in [r.task("proposed", "t-1", "tool.bash"), r.task("started", "t-1")]:
        parser.on_line(r.lines(entry).decode())
    assert parser.tools_running()
    parser.on_line(r.lines(r.task("failed", "t-1")).decode())
    assert not parser.tools_running()
    for entry in [r.task("proposed", "m-1", "model.meta.response"), r.task("started", "m-1")]:
        parser.on_line(r.lines(entry).decode())
    assert not parser.tools_running()


def test_a_reminder_agents_task_is_neither_a_tool_call_nor_a_model_call():
    result = _parse(r.model_call("m-1"), [r.task("proposed", "x-1", "reminder.agent.goal-reminder"),
                                          r.task("started", "x-1"), r.task("completed", "x-1")],
                    r.terminal()).result(b"", 0)

    assert (result.tool_call_count, result.responses) == (0, 1)


def test_a_failed_run_fails_with_its_reason():
    result = _parse(r.model_call("m-1"), r.terminal("failed", text=None, reason="model request failed: HTTP 502")) \
        .result(b"", 1)

    assert result.error == result.failure == "model request failed: HTTP 502" and result.terminal == "failed"


def test_a_cancelled_run_without_a_reason_says_so():
    result = _parse(r.terminal("cancelled", text=None)).result(b"", 1)

    assert result.error == "the run cancelled"


def test_a_cli_that_never_ended_its_run_fails_with_its_stderr():
    result = _parse(r.model_call("m-1")).result(b"error: invalid value for '--model'\n", 2)

    assert result.error == "error: invalid value for '--model'" and result.failure is None
    assert _parse().result(b"", 2).error == "muse exited with code 2 without ending its run"


def test_lines_that_arent_records_are_skipped_and_every_record_is_handed_on_in_order():
    seen: list[dict] = []
    parser = muse_bridge.EventParser(seen.append)
    for line in ["", "not json", "[1, 2]", *r.lines(r.model_call("m-1"), r.terminal()).decode().splitlines()]:
        parser.on_line(line)

    assert seen == parser.trajectory and len(seen) == 4


def test_a_stopped_run_says_what_stopped_it():
    parser = _parse(r.model_call("m-1"))

    assert parser.result(b"", None, "timeout", 90).error == "muse timed out after 90s"
    assert parser.result(b"", None, "stall").error.startswith("muse printed nothing for")
