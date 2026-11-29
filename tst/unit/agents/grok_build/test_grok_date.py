"""The env's date in Grok Build's model calls (grok_date): on an armed clock the turn's relay puts the env's date, as a
``date`` started by the A2A server reads it, in the <user_info> block that opens a session's first user message, where
the CLI, on real time, put its own; a call whose date it can't read or place is refused; off the clock, or with
nothing to rewrite, a call goes as the CLI wrote it."""

from __future__ import annotations

import asyncio
import json
import time

import pytest

from tst.unit.agents.grok_build.agent import grok_date, model_relay
from tst.util import fake_date

# The block as the pinned CLI writes it (a recorded call's first user message).
USER_INFO = ("<user_info>\nOS Version: linux\nShell: /bin/bash\nWorkspace Path: /app\nToday's date: 2026-11-29\n"
             "</user_info>\n\n<rules>\nThe rules section has a number of possible rules.\n</rules>")
QUOTED = "Notes say:\n<user_info>\nToday's date: 1999-01-01\n</user_info>"


def _call(first: str = USER_INFO, *, parts: bool = True, role: str = "user") -> dict:
    content = [{"type": "input_text", "text": first}] if parts else first
    return {"model": "xai/grok-4.6", "stream": True, "instructions": "You are Grok 4.6 released by xAI.",
            "input": [{"type": "message", "role": "system", "content": "You are Grok 4.6 released by xAI."},
                      {"type": "message", "role": role, "content": content},
                      {"type": "message", "role": "user", "content": [{"type": "input_text", "text": QUOTED}]}]}


@pytest.fixture
def env_clock(tmp_path, monkeypatch):
    """An armed clock, in UTC, whose time the stand-in ``date`` prints (tst/util/fake_date.py)."""
    recorded = fake_date.install(tmp_path, monkeypatch)
    monkeypatch.setattr(grok_date, "clock_armed", lambda: True)
    yield recorded
    monkeypatch.undo()
    time.tzset()


def _rewrite(call: dict) -> dict:
    return json.loads(asyncio.run(grok_date.env_date_rewrite(json.dumps(call).encode())))


def _first(call: dict) -> str:
    content = call["input"][1]["content"]
    return content[0]["text"] if isinstance(content, list) else content


@pytest.mark.parametrize("date_out, today", [
    ("1801742400 000000000", "2027-02-04"),
    ("7258161600 250000000", "2200-01-01"),
    ("-631108800 000000000", "1950-01-01"),
    ("-631152001 500000000", "1949-12-31"),
])
@pytest.mark.parametrize("parts", [True, False])
def test_on_an_armed_clock_the_model_is_told_the_env_date_a_command_reads(env_clock, monkeypatch, date_out, today,
                                                                         parts):
    monkeypatch.setenv("FAKE_DATE_OUT", date_out)

    rewritten = _rewrite(_call(parts=parts))

    assert _first(rewritten) == USER_INFO.replace("2026-11-29", today)
    assert rewritten["input"][2]["content"][0]["text"] == QUOTED
    assert "AGENTENV_REAL_TIME" not in env_clock.read_text()


def test_a_block_the_message_only_quotes_is_left_as_written(env_clock, monkeypatch):
    monkeypatch.setenv("FAKE_DATE_OUT", "1801742400 000000000")
    call = _call(first=QUOTED)

    assert _rewrite(call) == call


def test_off_the_clock_a_call_goes_as_the_cli_wrote_it(monkeypatch):
    monkeypatch.setattr(grok_date, "clock_armed", lambda: False)
    body = b"not even json"

    assert asyncio.run(grok_date.env_date_rewrite(body)) == body


def test_a_call_that_isnt_json_is_refused_on_an_armed_clock(env_clock):
    with pytest.raises(model_relay.Refusal):
        asyncio.run(grok_date.env_date_rewrite(b"{not json"))


def test_a_date_this_doesnt_know_how_to_place_is_refused(env_clock, monkeypatch):
    monkeypatch.setenv("FAKE_DATE_OUT", "1801742400 000000000")

    with pytest.raises(model_relay.Refusal, match="doesn't know how to place"):
        _rewrite(_call(first=USER_INFO.replace("2026-11-29", "Sunday, November 29")))


@pytest.mark.parametrize("variables, reason", [
    ({}, "date exited 1: no clock"),
    ({"FAKE_DATE_OUT": "garbage"}, "date printed 'garbage"),
    ({"FAKE_DATE_OUT": "1 0", "FAKE_DATE_EXIT": "3"}, "date exited 3"),
])
def test_a_date_that_cant_be_read_refuses_the_call_rather_than_tell_the_machines(env_clock, monkeypatch, variables,
                                                                                reason):
    monkeypatch.delenv("FAKE_DATE_OUT", raising=False)
    for name, value in variables.items():
        monkeypatch.setenv(name, value)

    with pytest.raises(model_relay.Refusal, match=reason):
        _rewrite(_call())


def test_a_date_that_hangs_is_killed_and_refuses_the_call(env_clock, monkeypatch):
    monkeypatch.setenv("FAKE_DATE_OUT", "1 0")
    monkeypatch.setenv("FAKE_DATE_SLEEP", "30")
    monkeypatch.setattr(grok_date, "_DATE_TIMEOUT_S", 0.3)

    with pytest.raises(model_relay.Refusal, match="no answer within"):
        _rewrite(_call())


def test_a_call_with_no_dated_block_goes_as_written(env_clock):
    call = {"model": "m", "input": [{"type": "message", "role": "user", "content": "Title this session."}]}

    assert _rewrite(call) == call
