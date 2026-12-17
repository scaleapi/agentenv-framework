"""A turn quiet while the model waits out its own `clock.sleep` isn't stalled until the watchdog's window has passed
after the sleep ends: the CLI prints nothing for that call, so its rollout is the only sign the turn is alive."""
import asyncio
import json
import time
from datetime import datetime, timedelta, timezone

import pytest

from tst.unit.agents.codex.agent import codex_bridge


def _at(seconds_ago: float) -> str:
    return (datetime.now(timezone.utc) - timedelta(seconds=seconds_ago)).isoformat(timespec="milliseconds").replace(
        "+00:00", "Z")


def _sleep(call: str, duration_ms, seconds_ago: float = 0.0, timestamp: str | None = None) -> dict:
    return {"timestamp": timestamp or _at(seconds_ago), "type": "response_item",
            "payload": {"type": "function_call", "namespace": "clock", "name": "sleep", "call_id": call,
                        "arguments": json.dumps({"duration_ms": duration_ms})}}


def _output(call: str, kind: str = "function_call_output") -> dict:
    return {"timestamp": _at(0), "type": "response_item", "payload": {"type": kind, "call_id": call, "output": "ok"}}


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


def test_a_running_sleep_counts_the_time_it_has_left(sessions):
    _rollout(sessions, "t1", [_sleep("c1", 90_000, seconds_ago=30)])
    assert 58 < codex_bridge.sleep_left_s("t1") <= 60


@pytest.mark.parametrize("kind", ["function_call_output", "custom_tool_call_output"])
def test_a_sleep_that_returned_holds_nothing(sessions, kind):
    _rollout(sessions, "t1", [_sleep("c1", 90_000), _output("c1", kind)])
    assert codex_bridge.sleep_left_s("t1") == 0


def test_an_overdue_sleep_holds_nothing(sessions):
    _rollout(sessions, "t1", [_sleep("c1", 10_000, seconds_ago=60)])
    assert codex_bridge.sleep_left_s("t1") == 0


def test_the_longest_running_sleep_decides(sessions):
    _rollout(sessions, "t1", [_sleep("c1", 20_000), _sleep("c2", 200_000), _sleep("c3", 900_000), _output("c3")])
    assert 198 < codex_bridge.sleep_left_s("t1") <= 200


def test_a_subagents_sleep_counts_and_another_threads_does_not(sessions):
    _rollout(sessions, "t1", [])
    _rollout(sessions, "t9", [_sleep("c9", 500_000)])
    assert codex_bridge.sleep_left_s("t1") == 0
    _rollout(sessions, "child", [_sleep("c2", 100_000)], parent="t1")
    assert 98 < codex_bridge.sleep_left_s("t1") <= 100


def test_records_it_cannot_read_are_skipped(sessions):
    bad = [_sleep("nodur", None), _sleep("badtime", 50_000, timestamp="yesterday"),
           {"type": "response_item", "payload": {"type": "function_call", "namespace": "clock", "name": "sleep",
                                                 "call_id": "noargs", "arguments": "{not json"}, "timestamp": _at(0)},
           {"type": "response_item", "payload": "a string"}, ["a", "list"],
           {"type": "response_item", "payload": {"type": "function_call", "namespace": "shell", "name": "sleep",
                                                 "call_id": "other", "arguments": '{"duration_ms": 900000}'},
            "timestamp": _at(0)}]
    _rollout(sessions, "t1", [*bad, _sleep("good", 40_000)], extra_lines=["not json at all", "{\"half\": "])
    assert 38 < codex_bridge.sleep_left_s("t1") <= 40


def test_no_thread_or_rollout_means_no_sleep(sessions):
    assert codex_bridge.sleep_left_s(None) == 0
    assert codex_bridge.sleep_left_s("unknown") == 0
    sessions.mkdir(parents=True)
    assert codex_bridge.sleep_left_s("unknown") == 0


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


def _sleeping_until(monkeypatch, end: float, asked: list) -> None:
    def fake(thread_id):
        asked.append(thread_id)
        return end - time.monotonic()
    monkeypatch.setattr(codex_bridge, "sleep_left_s", fake)


def test_a_turn_waiting_out_its_sleep_is_not_stalled(monkeypatch):
    asked: list = []
    _sleeping_until(monkeypatch, time.monotonic() + 0.6, asked)
    events, _, timed_out, stalled = asyncio.run(codex_bridge._read_with_watchdog(
        _Proc([(0, STARTED), (0.7, DONE[0]), (0.7, DONE[1])]), 30, b"prompt", inactivity_s=0.2))
    assert not stalled and not timed_out
    assert events[-1]["type"] == "turn.completed"
    assert asked and set(asked) == {"t-new"}


def test_the_watchdog_still_stalls_once_the_sleep_is_over(monkeypatch):
    asked: list = []
    began = time.monotonic()
    _sleeping_until(monkeypatch, began + 0.2, asked)
    _, _, timed_out, stalled = asyncio.run(codex_bridge._read_with_watchdog(
        _Proc([(0, STARTED)]), 30, b"prompt", inactivity_s=0.1))
    assert stalled and not timed_out
    assert 0.28 <= time.monotonic() - began < 5


def test_a_sleep_does_not_outlast_the_turns_deadline(monkeypatch):
    monkeypatch.setattr(codex_bridge, "sleep_left_s", lambda thread_id: 3600.0)
    _, _, timed_out, stalled = asyncio.run(codex_bridge._read_with_watchdog(
        _Proc([(0, STARTED)]), 0.3, b"prompt", inactivity_s=0.1))
    assert timed_out and not stalled


def test_a_resumed_turn_asks_about_its_own_thread(monkeypatch):
    asked: list = []
    _sleeping_until(monkeypatch, time.monotonic() - 1, asked)
    _, _, _, stalled = asyncio.run(codex_bridge._read_with_watchdog(
        _Proc([]), 30, b"prompt", inactivity_s=0.05, thread_id="t-resumed"))
    assert stalled and asked == ["t-resumed"]


def test_a_run_through_the_cli_waits_out_the_sleep_its_rollout_shows(monkeypatch, sessions, tmp_path):
    """Through _run_codex_once, with the thread the CLI announces and the rollout it writes."""
    monkeypatch.delenv("AGENT_CLI_INACTIVITY_TIMEOUT_S", raising=False)
    monkeypatch.delenv("LITELLM_BASE_URL", raising=False)
    monkeypatch.setattr(codex_bridge, "_INACTIVITY_TIMEOUT_S", 0.3)
    _rollout(sessions, "t-new", [_sleep("c1", 1000)])

    async def fake_exec(*cmd, **kwargs):
        return _Proc([(0, STARTED), (1.1, DONE[0]), (1.1, DONE[1])])

    monkeypatch.setattr(asyncio, "create_subprocess_exec", fake_exec)
    monkeypatch.chdir(tmp_path)
    result = asyncio.run(codex_bridge._run_codex_once("wait for Kai", None, model="gpt-6.3-astra", timeout_s=30))
    assert result.error is None, result.error
    assert result.response == "DONE" and result.session_id == "t-new"


def test_a_run_whose_sleep_returned_is_still_caught_when_it_hangs(monkeypatch, sessions, tmp_path):
    monkeypatch.delenv("AGENT_CLI_INACTIVITY_TIMEOUT_S", raising=False)
    monkeypatch.delenv("LITELLM_BASE_URL", raising=False)
    monkeypatch.setattr(codex_bridge, "_INACTIVITY_TIMEOUT_S", 0.1)
    _rollout(sessions, "t-new", [_sleep("c1", 60_000), _output("c1")])

    async def fake_exec(*cmd, **kwargs):
        return _Proc([(0, STARTED)])

    monkeypatch.setattr(asyncio, "create_subprocess_exec", fake_exec)
    monkeypatch.chdir(tmp_path)
    result = asyncio.run(codex_bridge._run_codex_once("wait for Kai", None, model="gpt-6.3-astra", timeout_s=30))
    assert result.error and "no output for 0.1s" in result.error
