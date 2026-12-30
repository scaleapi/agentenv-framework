"""A turn quiet while the model waits out its own `clock.sleep` isn't stalled until the watchdog's window has passed
after the sleep ends: the CLI prints nothing for that call, so its rollout is the only sign the turn is alive."""
import asyncio
import json
import time
from datetime import datetime, timedelta, timezone

import pytest

from tst.unit.agents.codex.agent import AGENT_DIR, codex_bridge


def _at(seconds_ago: float) -> str:
    return (datetime.now(timezone.utc) - timedelta(seconds=seconds_ago)).isoformat(timespec="milliseconds").replace(
        "+00:00", "Z")


def _sleep(call: str, duration_ms, seconds_ago: float = 0.0, timestamp: str | None = None) -> dict:
    return {"timestamp": timestamp or _at(seconds_ago), "type": "response_item",
            "payload": {"type": "function_call", "namespace": "clock", "name": "sleep", "call_id": call,
                        "arguments": json.dumps({"duration_ms": duration_ms})}}


def _output(call: str, seconds_ago: float = 0.0, kind: str = "function_call_output") -> dict:
    return {"timestamp": _at(seconds_ago), "type": "response_item",
            "payload": {"type": kind, "call_id": call, "output": "ok"}}


@pytest.fixture
def sessions(monkeypatch, tmp_path):
    root = tmp_path / "sessions"
    monkeypatch.setattr(codex_bridge, "SESSIONS_DIR", root)
    return root


def _rollout(sessions, thread: str, records: list, parent: str | None = None, extra_lines: list[str] = ()) -> None:
    day = sessions / "2026" / "12" / "17"
    day.mkdir(parents=True, exist_ok=True)
    meta = {"type": "session_meta", "payload": {"id": thread, **({"parent_thread_id": parent} if parent else {})}}
    lines = [json.dumps(meta), *extra_lines, *(json.dumps(record) for record in records)]
    (day / f"rollout-2026-12-17T07-00-00-{thread}.jsonl").write_text("\n".join(lines) + "\n")


def _from_now(thread: str) -> float:
    return codex_bridge.last_sleep_end(thread) - time.time()


def test_a_running_sleep_ends_its_duration_after_it_was_made(sessions):
    _rollout(sessions, "t1", [_sleep("c1", 90_000, seconds_ago=30)])
    assert 58 < _from_now("t1") <= 60


@pytest.mark.parametrize("kind", ["function_call_output", "custom_tool_call_output"])
def test_a_returned_sleep_ended_at_its_output(sessions, kind):
    _rollout(sessions, "t1", [_sleep("c1", 90_000, seconds_ago=50), _output("c1", seconds_ago=20, kind=kind)])
    assert -21 < _from_now("t1") <= -19


def test_a_sleep_still_running_past_its_duration_ended_by_it(sessions):
    _rollout(sessions, "t1", [_sleep("c1", 10_000, seconds_ago=60)])
    assert -51 < _from_now("t1") <= -49


def test_the_latest_sleep_decides(sessions):
    _rollout(sessions, "t1", [_sleep("c1", 20_000), _sleep("c2", 200_000), _sleep("c3", 900_000),
                              _output("c3", seconds_ago=0), _output("unknown", seconds_ago=0)])
    assert 198 < _from_now("t1") <= 200


def test_a_subagents_sleep_counts_and_another_threads_does_not(sessions):
    _rollout(sessions, "t1", [])
    _rollout(sessions, "t9", [_sleep("c9", 500_000)])
    assert codex_bridge.last_sleep_end("t1") is None
    _rollout(sessions, "child", [_sleep("c2", 100_000)], parent="t1")
    assert 98 < _from_now("t1") <= 100


def test_records_it_cannot_read_are_skipped(sessions):
    bad = [_sleep("nodur", None), _sleep("badtime", 50_000, timestamp="yesterday"),
           {"type": "response_item", "payload": {"type": "function_call", "namespace": "clock", "name": "sleep",
                                                 "call_id": "noargs", "arguments": "{not json"}, "timestamp": _at(0)},
           {"type": "response_item", "payload": "a string"}, ["a", "list"],
           {"type": "response_item", "payload": {"type": "function_call", "namespace": "shell", "name": "sleep",
                                                 "call_id": "other", "arguments": '{"duration_ms": 900000}'},
            "timestamp": _at(0)}]
    badout = {"type": "response_item", "timestamp": "never",
              "payload": {"type": "function_call_output", "call_id": "good", "output": "ok"}}
    _rollout(sessions, "t1", [*bad, _sleep("good", 40_000), badout], extra_lines=["not json at all", "{\"half\": "])
    assert 38 < _from_now("t1") <= 40


def test_no_thread_rollout_or_sleep_means_none(sessions):
    assert codex_bridge.last_sleep_end(None) is None
    assert codex_bridge.last_sleep_end("unknown") is None
    sessions.mkdir(parents=True)
    assert codex_bridge.last_sleep_end("unknown") is None
    _rollout(sessions, "t1", [_output("c1")])
    assert codex_bridge.last_sleep_end("t1") is None


def test_the_sleep_records_read_are_those_of_the_cli_version_package_json_pins():
    pinned = json.loads((AGENT_DIR / "package.json").read_text())["dependencies"]["@openai/codex"]
    assert codex_bridge.SLEEP_RECORDS_CLI_VERSION == pinned, (
        "the CLI version changed: run a clock.sleep through it and check that its rollout still records a "
        "function_call in the clock namespace named sleep with arguments.duration_ms, answered by a "
        "function_call_output or custom_tool_call_output of its call_id, then move SLEEP_RECORDS_CLI_VERSION")


# --- the watchdog waits a sleep out --------------------------------------------------------------------------------

class _Stdin:
    def write(self, data: bytes) -> None: ...
    async def drain(self) -> None: ...
    def close(self) -> None: ...


class _Empty:
    async def read(self, n: int = -1) -> bytes:
        return b""


class _Scripted:
    """A CLI's stdout that prints each line at its offset from the first read, then says nothing."""

    def __init__(self, script: list[tuple[float, dict]]):
        self.script = [(at, (json.dumps(event) + "\n").encode()) for at, event in script]
        self.t0: float | None = None

    async def read(self, n: int = -1) -> bytes:
        loop = asyncio.get_running_loop()
        self.t0 = loop.time() if self.t0 is None else self.t0
        if not self.script:
            await asyncio.sleep(3600)
            return b""
        at, data = self.script[0]
        await asyncio.sleep(max(0.0, self.t0 + at - loop.time()))
        self.script.pop(0)
        return data


class _Proc:
    pid = None

    def __init__(self, script):
        self.stdin, self.stdout, self.stderr = _Stdin(), _Scripted(script), _Empty()
        self.returncode = None

    async def wait(self):
        self.returncode = 0 if self.returncode is None else self.returncode
        return self.returncode

    def kill(self):
        self.returncode = -9


STARTED = {"type": "thread.started", "thread_id": "t-new"}
DONE = [{"type": "item.completed", "item": {"type": "agent_message", "text": "DONE"}},
        {"type": "turn.completed", "usage": {}}]


def _sleep_ends(monkeypatch, in_s: float, asked: list) -> None:
    end = time.time() + in_s

    def fake(thread_id):
        asked.append(thread_id)
        return end
    monkeypatch.setattr(codex_bridge, "last_sleep_end", fake)


def test_a_turn_waiting_out_its_sleep_is_not_stalled(monkeypatch):
    asked: list = []
    _sleep_ends(monkeypatch, 0.6, asked)
    events, _, timed_out, stalled, _ = asyncio.run(codex_bridge._read_with_watchdog(
        _Proc([(0, STARTED), (0.7, DONE[0]), (0.7, DONE[1])]), 30, b"prompt", inactivity_s=0.2))
    assert not stalled and not timed_out
    assert events[-1]["type"] == "turn.completed"
    assert asked and set(asked) == {"t-new"}


def test_a_sleep_that_ended_before_the_first_check_still_gets_the_window_after_it(monkeypatch):
    asked: list = []
    _sleep_ends(monkeypatch, 0.3, asked)
    events, _, timed_out, stalled, _ = asyncio.run(codex_bridge._read_with_watchdog(
        _Proc([(0, STARTED), (0.6, DONE[0]), (0.6, DONE[1])]), 30, b"prompt", inactivity_s=0.4))
    assert not stalled and not timed_out
    assert events[-1]["type"] == "turn.completed"


def test_the_watchdog_still_stalls_once_the_window_after_the_sleep_is_over(monkeypatch):
    began = time.monotonic()
    _sleep_ends(monkeypatch, 0.2, [])
    _, _, timed_out, stalled, after_sleep = asyncio.run(codex_bridge._read_with_watchdog(
        _Proc([(0, STARTED)]), 30, b"prompt", inactivity_s=0.1))
    assert stalled and after_sleep and not timed_out
    assert 0.28 <= time.monotonic() - began < 5


def test_output_after_a_held_sleep_makes_a_later_stall_a_plain_one(monkeypatch):
    _sleep_ends(monkeypatch, 0.3, [])
    thinking = {"type": "item.completed", "item": {"type": "reasoning", "text": "thinking"}}
    _, _, timed_out, stalled, after_sleep = asyncio.run(codex_bridge._read_with_watchdog(
        _Proc([(0, STARTED), (0.4, thinking)]), 30, b"prompt", inactivity_s=0.2))
    assert stalled and not after_sleep and not timed_out


def test_a_sleep_long_over_holds_nothing(monkeypatch):
    began = time.monotonic()
    _sleep_ends(monkeypatch, -60, [])
    _, _, timed_out, stalled, after_sleep = asyncio.run(codex_bridge._read_with_watchdog(
        _Proc([(0, STARTED)]), 30, b"prompt", inactivity_s=0.1))
    assert stalled and not after_sleep and not timed_out
    assert time.monotonic() - began < 1


def test_a_sleep_does_not_outlast_the_turns_deadline(monkeypatch):
    _sleep_ends(monkeypatch, 3600, [])
    _, _, timed_out, stalled, after_sleep = asyncio.run(codex_bridge._read_with_watchdog(
        _Proc([(0, STARTED)]), 0.3, b"prompt", inactivity_s=0.1))
    assert timed_out and not stalled and not after_sleep


def test_a_slow_read_gives_way_to_the_deadline(monkeypatch):
    def slow(thread_id):
        time.sleep(2)
        return time.time() + 3600
    monkeypatch.setattr(codex_bridge, "last_sleep_end", slow)

    async def watched():
        began = time.monotonic()
        verdict = await codex_bridge._read_with_watchdog(_Proc([(0, STARTED)]), 0.5, b"prompt", inactivity_s=0.1)
        return verdict, time.monotonic() - began

    (_, _, timed_out, stalled, _), took = asyncio.run(watched())
    assert timed_out and not stalled
    assert took < 1.5


def test_a_resumed_turn_asks_about_its_own_thread(monkeypatch):
    asked: list = []
    _sleep_ends(monkeypatch, -1, asked)
    _, _, _, stalled, _ = asyncio.run(codex_bridge._read_with_watchdog(
        _Proc([]), 30, b"prompt", inactivity_s=0.05, thread_id="t-resumed"))
    assert stalled and asked == ["t-resumed"]


def _run_once(monkeypatch, tmp_path, script):
    monkeypatch.delenv("AGENT_CLI_INACTIVITY_TIMEOUT_S", raising=False)
    monkeypatch.delenv("LITELLM_BASE_URL", raising=False)

    async def fake_exec(*cmd, **kwargs):
        return _Proc(script)

    monkeypatch.setattr(asyncio, "create_subprocess_exec", fake_exec)
    monkeypatch.chdir(tmp_path)
    return asyncio.run(codex_bridge._run_codex_once("wait for Kai", None, model="gpt-6.3-astra", timeout_s=30))


def test_a_run_through_the_cli_waits_out_the_sleep_its_rollout_shows(monkeypatch, sessions, tmp_path):
    """Through _run_codex_once, with the thread the CLI announces and the rollout it writes."""
    monkeypatch.setattr(codex_bridge, "_INACTIVITY_TIMEOUT_S", 0.3)
    _rollout(sessions, "t-new", [_sleep("c1", 1000)])
    result = _run_once(monkeypatch, tmp_path, [(0, STARTED), (1.1, DONE[0]), (1.1, DONE[1])])
    assert result.error is None, result.error
    assert result.response == "DONE" and result.session_id == "t-new"


def test_a_run_whose_sleep_is_long_over_is_still_caught_when_it_hangs(monkeypatch, sessions, tmp_path):
    monkeypatch.setattr(codex_bridge, "_INACTIVITY_TIMEOUT_S", 0.1)
    _rollout(sessions, "t-new", [_sleep("c1", 60_000, seconds_ago=120), _output("c1", seconds_ago=60)])
    result = _run_once(monkeypatch, tmp_path, [(0, STARTED)])
    assert result.error and "no output for 0.1s (stalled — likely a hung model call" in result.error, result.error


def test_a_run_hung_after_its_sleep_says_the_window_counted_from_it(monkeypatch, sessions, tmp_path):
    monkeypatch.setattr(codex_bridge, "_INACTIVITY_TIMEOUT_S", 0.1)
    _rollout(sessions, "t-new", [_sleep("c1", 200)])
    result = _run_once(monkeypatch, tmp_path, [(0, STARTED)])
    assert result.error and ("no output for 0.1s after the model's clock.sleep ended (stalled — likely a hung model "
                             "call") in result.error, result.error
