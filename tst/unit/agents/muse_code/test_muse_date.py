"""The env's date in Muse Code's model calls (muse_date): on an armed clock the turn's relay puts the env's date, as a
``date`` started by the A2A server reads it, in the dated session-log path the session-identity reminder names, where
the CLI, on real time, put its own; a call whose date it can't read or place is refused; off the clock, or with nothing
to rewrite, a call goes as the CLI wrote it."""

from __future__ import annotations

import asyncio
import json
import time

import pytest

from tst.unit.agents.muse_code.agent import model_relay, muse_date
from tst.util import fake_date

# The reminder as the pinned CLI writes it (a recorded call's developer message), with the text around it.
IDENTITY = ('<system-reminder source="session-identity">\nCurrent session id: c1c6a871\n'
            "Current session log: /root/contexts/ab12/data/muse/sessions/2026/11/29/c1c6a871/session.jsonl\n"
            "Usual session log pattern: ${XDG_DATA_HOME:-$HOME/.local/share}/muse/sessions/YYYY/MM/DD/SESSION_ID/"
            "session.jsonl\nMuse Code sessions live only under that pattern.\n</system-reminder>")
DEVELOPER = f"You are Muse Code.\n\n{IDENTITY}\n\n<system-reminder source=\"workspace\">\n/app\n</system-reminder>"
QUOTED = "Notes say:\nCurrent session log: /x/muse/sessions/1999/01/01/old/session.jsonl"


def _call(developer: str = DEVELOPER, *, parts: bool = False, role: str = "developer") -> dict:
    content = [{"type": "input_text", "text": developer}] if parts else developer
    return {"model": "muse-spark-1.3", "stream": True, "instructions": "You are Muse Code.",
            "input": [{"type": "message", "role": role, "content": content},
                      {"type": "message", "role": "user", "content": QUOTED}]}


@pytest.fixture
def env_clock(tmp_path, monkeypatch):
    """An armed clock, in UTC, whose time the stand-in ``date`` prints (tst/util/fake_date.py)."""
    recorded = fake_date.install(tmp_path, monkeypatch)
    monkeypatch.setattr(muse_date, "clock_armed", lambda: True)
    yield recorded
    monkeypatch.undo()
    time.tzset()


def _rewrite(call: dict) -> dict:
    return json.loads(asyncio.run(muse_date.env_date_rewrite(json.dumps(call).encode())))


def _first(call: dict) -> str:
    content = call["input"][0]["content"]
    return content[0]["text"] if isinstance(content, list) else content


@pytest.mark.parametrize("date_out, day", [
    ("1801742400 000000000", "2027/02/04"),
    ("7258161600 250000000", "2200/01/01"),
    ("-631108800 000000000", "1950/01/01"),
    ("-631152001 500000000", "1949/12/31"),
])
@pytest.mark.parametrize("parts", [True, False])
@pytest.mark.parametrize("role", ["developer", "system", "user"])
def test_on_an_armed_clock_the_model_is_told_the_env_date_a_command_reads(env_clock, monkeypatch, date_out, day, parts,
                                                                         role):
    monkeypatch.setenv("FAKE_DATE_OUT", date_out)

    rewritten = _rewrite(_call(parts=parts, role=role))

    assert _first(rewritten) == DEVELOPER.replace("sessions/2026/11/29/", f"sessions/{day}/")
    assert "YYYY/MM/DD" in _first(rewritten)
    assert rewritten["input"][1]["content"] == QUOTED
    assert "AGENTENV_REAL_TIME" not in env_clock.read_text()


def test_a_path_the_message_only_quotes_is_left_as_written(env_clock, monkeypatch):
    monkeypatch.setenv("FAKE_DATE_OUT", "1801742400 000000000")
    call = _call(developer=QUOTED)

    assert _rewrite(call) == call


def test_off_the_clock_a_call_goes_as_the_cli_wrote_it(monkeypatch):
    monkeypatch.setattr(muse_date, "clock_armed", lambda: False)
    body = b"not even json"

    assert asyncio.run(muse_date.env_date_rewrite(body)) == body


def test_a_call_that_isnt_json_is_refused_on_an_armed_clock(env_clock):
    with pytest.raises(model_relay.Refusal):
        asyncio.run(muse_date.env_date_rewrite(b"{not json"))


def test_a_date_this_doesnt_know_how_to_place_is_refused(env_clock, monkeypatch):
    monkeypatch.setenv("FAKE_DATE_OUT", "1801742400 000000000")

    with pytest.raises(model_relay.Refusal, match="doesn't know how to place"):
        _rewrite(_call(developer=DEVELOPER.replace("sessions/2026/11/29/", "sessions/2026-11-29/x/y/")))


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
    monkeypatch.setattr(muse_date, "_DATE_TIMEOUT_S", 0.3)

    with pytest.raises(model_relay.Refusal, match="no answer within"):
        _rewrite(_call())


def test_a_call_with_no_dated_path_goes_as_written(env_clock):
    call = {"model": "m", "input": [{"type": "message", "role": "user", "content": "Title this session."}]}

    assert _rewrite(call) == call
