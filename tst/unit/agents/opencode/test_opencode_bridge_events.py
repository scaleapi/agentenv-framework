"""Regression tests for OpenCode's JSONL terminal/error event handling."""

import json

import pytest

from tst.unit.agents.opencode.agent import opencode_bridge
from tst.unit.agents.opencode.fake_cli import FakeCLI

_parse_events = opencode_bridge._parse_events


def _jsonl(*events: dict) -> bytes:
    return "".join(json.dumps(event) + "\n" for event in events).encode()


def test_structured_stdout_error_is_returned_with_status_code():
    event = {
        "type": "error",
        "sessionID": "ses_test",
        "error": {
            "name": "APIError",
            "data": {
                "message": (
                    "litellm.BadRequestError: reasoning_effort 'max' is not "
                    "supported; use xhigh"
                ),
                "statusCode": 400,
                "responseHeaders": {"authorization": "must-not-be-rendered"},
            },
        },
    }

    result = _parse_events(_jsonl(event), b"", 1)

    assert result.error == (
        "APIError: litellm.BadRequestError: reasoning_effort 'max' is not "
        "supported; use xhigh"
    )
    assert result.error_code == "400"
    assert result.session_id == "ses_test"
    assert "authorization" not in result.error
    assert result.trajectory == [event]


def test_stderr_remains_the_fallback_when_no_structured_error_exists():
    result = _parse_events(b"", b"configuration failed\n", 1)

    assert result.error == "configuration failed"
    assert result.error_code is None


def test_completed_turn_does_not_fail_for_an_earlier_error_event():
    result = _parse_events(
        _jsonl(
            {
                "type": "error",
                "error": {"name": "RetryError", "data": {"message": "retrying"}},
            },
            {"type": "step_finish", "part": {"type": "step-finish", "reason": "stop"}},
        ),
        b"",
        0,
    )

    assert result.error is None
    assert result.error_code is None


@pytest.mark.asyncio
@pytest.mark.parametrize("answer,expected_error", [
    ('{"answer":"done"}', None),
    ('{"other":"done"}', "invalid_output_format"),
    ("not JSON", "invalid_output_format"),
])
async def test_formatted_turn_requires_valid_json_schema_output(monkeypatch, answer, expected_error):
    async def fake_subprocess(*_args, **_kwargs):
        return FakeCLI(_jsonl(
            {"type": "text", "part": {"type": "text", "text": answer}},
            {"type": "step_finish", "part": {"type": "step-finish", "reason": "stop"}},
        ))

    monkeypatch.setattr(opencode_bridge.asyncio, "create_subprocess_exec", fake_subprocess)
    monkeypatch.setattr(opencode_bridge, "_context_xdg", lambda _context: {})
    result = await opencode_bridge.run_opencode(
        prompt="answer", context_id="format-test",
        output_format={"type": "json_schema", "schema": {
            "type": "object", "properties": {"answer": {"type": "string"}},
            "required": ["answer"],
        }}, web_tools=True)
    assert result.error_code == expected_error
    if expected_error is None:
        assert result.structured_output == {"answer": "done"}
    else:
        assert result.structured_output is None
        assert len(result.trajectory) == 2


@pytest.mark.asyncio
async def test_a_formatted_answer_after_an_earlier_steps_words_is_the_answer(monkeypatch):
    """The answer had every step's text joined, so a model that spoke before its tool call failed the format."""
    async def fake_subprocess(*_args, **_kwargs):
        return FakeCLI(_jsonl(*_step("msg_1", "tool-calls", "Let me check the file."),
                              *_step("msg_2", "stop", '{"answer":"done"}')))

    monkeypatch.setattr(opencode_bridge.asyncio, "create_subprocess_exec", fake_subprocess)
    monkeypatch.setattr(opencode_bridge, "_context_xdg", lambda _context: {})
    result = await opencode_bridge.run_opencode(
        prompt="answer", context_id="format-test",
        output_format={"type": "json_schema", "schema": {"type": "object", "required": ["answer"]}}, web_tools=True)

    assert (result.error_code, result.structured_output) == (None, {"answer": "done"})


def _step_finish(reason: str, **part) -> dict:
    return {"type": "step_finish", "part": {"type": "step-finish", "reason": reason, **part}}


# A prod turn's last step at opencode-ai 1.17.18's default cap of 32,000: `output` counts the text alone.
_CAPPED_TOKENS = {"total": 128270, "input": 13981, "output": 2, "reasoning": 31998, "cache": {"write": 0, "read": 82289}}


def test_a_turn_cut_off_at_the_output_cap_fails_with_its_token_counts():
    result = _parse_events(_jsonl(_step_finish("tool-calls"), _step_finish("length", tokens=_CAPPED_TOKENS)), b"", 0)

    assert result.error_code == "output_token_limit"
    assert result.error == ("model hit the output token cap (32000 tokens: 31998 reasoning + 2 text) before "
                            "finishing; raise max_output_tokens on the prompt_agent step")


def test_the_output_cap_error_wins_over_stderr_and_does_without_token_counts():
    result = _parse_events(_jsonl(_step_finish("length")), b"some log line\n", 0)

    assert result.error_code == "output_token_limit"
    assert result.error.startswith("model hit the output token cap before finishing;")


def test_an_error_event_wins_over_the_output_cap():
    error = {"type": "error", "error": {"name": "APIError", "data": {"message": "boom", "statusCode": 500}}}

    result = _parse_events(_jsonl(_step_finish("length", tokens=_CAPPED_TOKENS), error), b"", 0)

    assert (result.error, result.error_code) == ("APIError: boom", "500")


def test_a_stopped_turn_is_unaffected_by_an_earlier_cut_off_step():
    result = _parse_events(_jsonl(_step_finish("length", tokens=_CAPPED_TOKENS), _step_finish("stop")), b"", 0)

    assert (result.error, result.error_code) == (None, None)


def test_a_turn_ending_on_another_reason_keeps_the_generic_error():
    result = _parse_events(_jsonl(_step_finish("content-filter")), b"", 0)

    assert (result.error, result.error_code) == ("opencode exited with code 0 without completing", None)


def _step(message: str, reason: str, text: str | None = None) -> list[dict]:
    """A step's events as opencode-ai 1.17.18 prints them."""
    part = {"sessionID": "ses_test", "messageID": message}
    return [{"type": "step_start", "part": {**part, "type": "step-start"}},
            *([{"type": "text", "part": {**part, "type": "text", "text": text}}] if text else []),
            {"type": "step_finish", "part": {**part, "type": "step-finish", "reason": reason,
                                             "tokens": {"input": 4, "output": 5, "cache": {"read": 900, "write": 0}}}}]


_CONTINUE = {"type": "text", "part": {"sessionID": "ses_test", "messageID": "msg_continue", "type": "text",
                                      "text": "Continue if you have next steps.", "synthetic": True,
                                      "metadata": {"compaction_continue": True}}}


def test_a_compactions_summary_and_prompt_are_not_the_turns_answer():
    result = _parse_events(_jsonl(*_step("msg_1", "stop", "DONE"), *_step("msg_summary", "stop", "## Objective"),
                                  _CONTINUE, *_step("msg_2", "stop", "DONE again")), b"", 0)

    assert (result.error, result.response) == (None, "DONE again")


def test_a_turns_answer_is_its_last_messages_text_not_what_it_said_along_the_way():
    events = [*_step("msg_1", "tool-calls", "Now let me run it:"), *_step("msg_2", "stop", "5050")]
    two_parts = {"type": "text", "part": {"sessionID": "ses_test", "messageID": "msg_2", "type": "text", "text": "Done."}}

    assert _parse_events(_jsonl(*events), b"", 0).response == "5050"
    assert _parse_events(_jsonl(*events[:-1], two_parts, events[-1]), b"", 0).response == "5050\nDone."
    # A last step that wrote nothing leaves the answer to the last one that did.
    assert _parse_events(_jsonl(*events, *_step("msg_3", "stop")), b"", 0).response == "5050"


def test_a_turn_answered_only_before_its_compaction_keeps_that_answer():
    result = _parse_events(_jsonl(*_step("msg_1", "stop", "DONE"), *_step("msg_summary", "stop", "## Objective"),
                                  _CONTINUE, *_step("msg_2", "stop")), b"", 0)

    assert (result.error, result.response) == (None, "DONE")


def test_a_turn_that_fails_after_its_compaction_is_not_completed_by_the_summary():
    error = {"type": "error", "sessionID": "ses_test", "error": {"name": "APIError", "data": {"message": "overloaded"}}}

    result = _parse_events(_jsonl(*_step("msg_summary", "stop", "## Objective"), _CONTINUE, error), b"", 1)

    assert result.error == "APIError: overloaded"
