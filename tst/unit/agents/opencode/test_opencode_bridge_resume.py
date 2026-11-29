"""A turn the endpoint cut short by breaking a stream is resumed in its session: an error event that reads as the
endpoint's failure, or a last step that ended without a reason, as a dropped connection leaves; no other failure is,
nor one with no session, no retries left or too little of the turn's time left."""
import asyncio
import json

import pytest

from tst.unit.agents.opencode.agent import opencode_bridge
from tst.unit.agents.opencode.fake_cli import FakeCLI

_START = {"type": "step_start", "sessionID": "ses_1", "part": {"type": "step-start"}}
_TOOL = {"type": "tool_use", "sessionID": "ses_1", "part": {"type": "tool", "callID": "c-1", "tool": "bash"}}
_TOOL2 = {"type": "tool_use", "sessionID": "ses_1", "part": {"type": "tool", "callID": "c-2", "tool": "bash"}}
_TEXT = {"type": "text", "sessionID": "ses_1", "part": {"type": "text", "text": "done"}}
_STOP = {"type": "step_finish", "sessionID": "ses_1", "part": {"type": "step-finish", "reason": "stop"}}
_CUT = {"type": "step_finish", "sessionID": "ses_1", "part": {"type": "step-finish", "reason": "unknown"}}
_MIDSTREAM = ("Provider fireworks failed after the response stream started, not SMIG. Provider said: Internal server "
              "error")


def _error(message: str, *, name: str = "UnknownError", status: int | None = None) -> dict:
    data = {"message": message, **({"statusCode": status} if status is not None else {})}
    return {"type": "error", "sessionID": "ses_1", "error": {"name": name, "data": data}}


def _lines(*events) -> bytes:
    return "".join(json.dumps(e) + "\n" for e in events).encode()


@pytest.fixture
def cli(monkeypatch):
    """Queue the `opencode` processes run_opencode starts, and record each one's command and stdin."""
    queue: list = []
    started: list[tuple[list[str], FakeCLI]] = []

    async def _exec(*cmd, **kwargs):
        proc = queue.pop(0)()
        started.append((list(cmd), proc))
        return proc

    monkeypatch.setattr(opencode_bridge.asyncio, "create_subprocess_exec", _exec)
    monkeypatch.setattr(opencode_bridge, "_context_xdg", lambda _context: {})
    monkeypatch.setattr(opencode_bridge, "_RETRY_BACKOFF_S", (0,))
    monkeypatch.delenv("OPENCODE_API_ERROR_RETRIES", raising=False)
    return queue, started


def _run(**kwargs):
    reported: list[dict] = []
    result = asyncio.run(opencode_bridge.run_opencode(
        prompt="go", context_id="ctx", event_callback=reported.append, **{"web_tools": True, **kwargs}))
    return result, reported


@pytest.mark.parametrize("failed", [
    pytest.param(_lines(_START, _TOOL, _error(_MIDSTREAM)), id="error chunk mid-stream"),
    pytest.param(_lines(_START, _TOOL, {"type": "text", "sessionID": "ses_1", "part": {"type": "text", "text": "Wo"}},
                        _CUT), id="connection dropped mid-stream"),
    pytest.param(_lines(_START, _TOOL, _error("upstream", name="APIError", status=502)), id="5xx"),
    pytest.param(_lines(_START, _TOOL, _error("litellm timeout", name="APIError", status=408)), id="408"),
])
def test_a_broken_stream_is_resumed_in_its_session_and_the_turn_holds_both_attempts(cli, failed):
    queue, started = cli
    queue += [lambda: FakeCLI(failed, returncode=1), lambda: FakeCLI(_lines(_START, _TOOL2, _TEXT, _STOP))]

    result, reported = _run(attachment_paths=["/tmp/a.png"])

    assert result.error is None and result.response == "done"
    assert (result.attempts, result.tool_call_count, result.session_id) == (2, 2, "ses_1")
    first, second = started
    assert "-s" not in first[0] and "--file" in first[0]
    assert second[0][second[0].index("-s") + 1] == "ses_1" and "--file" not in second[0]
    assert second[1].stdin.data.decode() == opencode_bridge._RESUME_PROMPT
    assert reported == result.trajectory and len(result.trajectory) == len(failed.splitlines()) + 4


@pytest.mark.parametrize("failed", [
    pytest.param(_lines(_START, _error("bad request", name="APIError", status=400)), id="400"),
    pytest.param(_lines(_START, _error("rate limited", name="APIError", status=429)), id="429, which the CLI backs off"),
    pytest.param(_lines(_START, _error("quota", name="APIError")), id="an error that names no endpoint failure"),
    pytest.param(_lines(_START, _TOOL, {"type": "step_finish", "sessionID": "ses_1",
                                        "part": {"type": "step-finish", "reason": "length"}}), id="output cap"),
    pytest.param(_lines({"type": "error", "error": {"name": "UnknownError", "data": {"message": _MIDSTREAM}}}),
                 id="no session"),
])
def test_no_other_failure_is_resumed(cli, failed):
    queue, started = cli
    queue.append(lambda: FakeCLI(failed, returncode=1))

    result, _ = _run()

    assert result.error and result.attempts == 1 and len(started) == 1


def test_a_stream_broken_on_every_attempt_fails_naming_the_last_attempt_and_the_first_failure(cli):
    queue, started = cli
    queue += [lambda: FakeCLI(_lines(_START, _error(_MIDSTREAM)), returncode=1)] * 3

    result, _ = _run()

    assert result.attempts == 3 and len(started) == 3
    assert result.error.startswith(f"UnknownError: {_MIDSTREAM} on attempt 3 (attempt 1: UnknownError: ")


def test_retries_can_be_turned_off(cli, monkeypatch):
    queue, started = cli
    monkeypatch.setenv("OPENCODE_API_ERROR_RETRIES", "0")
    queue.append(lambda: FakeCLI(_lines(_START, _error(_MIDSTREAM)), returncode=1))

    result, _ = _run()

    assert result.error == f"UnknownError: {_MIDSTREAM}" and len(started) == 1


def test_a_turn_with_too_little_time_left_is_not_resumed(cli):
    queue, started = cli
    queue.append(lambda: FakeCLI(_lines(_START, _error(_MIDSTREAM)), returncode=1))

    result, _ = _run(timeout_s=opencode_bridge._MIN_RETRY_BUDGET_S - 1)

    assert result.error and len(started) == 1


def test_a_resumed_attempt_gets_what_is_left_of_the_turns_time(cli, monkeypatch):
    queue, _ = cli
    timeouts: list[int] = []
    real = opencode_bridge._run_opencode

    async def recording(prompt, context_id, **kwargs):
        timeouts.append(kwargs["timeout_s"])
        return await real(prompt, context_id, **kwargs)

    monkeypatch.setattr(opencode_bridge, "_run_opencode", recording)
    queue += [lambda: FakeCLI(_lines(_START, _error(_MIDSTREAM)), returncode=1), lambda: FakeCLI(_lines(_START, _STOP))]

    result, _ = _run(timeout_s=600)

    assert result.error is None
    assert timeouts[0] == 600 and 600 - opencode_bridge._DEADLINE_HEADROOM_S - 5 <= timeouts[1] < 600


def test_a_turn_cancelled_while_it_waits_to_resume_starts_no_other_run(cli, monkeypatch):
    queue, started = cli
    monkeypatch.setattr(opencode_bridge, "_RETRY_BACKOFF_S", (30,))
    queue += [lambda: FakeCLI(_lines(_START, _error(_MIDSTREAM)), returncode=1), lambda: FakeCLI(_lines(_START, _STOP))]

    async def scenario():
        task = asyncio.create_task(opencode_bridge.run_opencode(prompt="go", context_id="ctx", web_tools=True))
        while not started:
            await asyncio.sleep(0.01)
        await asyncio.sleep(0.1)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task

    asyncio.run(scenario())

    assert len(started) == 1


def _step(reason: str, id: str) -> dict:
    return {"type": "step_finish", "sessionID": "ses_1", "part": {"type": "step-finish", "reason": reason, "id": id}}


def test_a_resumed_attempt_counts_the_steps_before_it_against_max_turns(cli, monkeypatch):
    queue, _ = cli
    limits: list[tuple[int | None, int]] = []
    real = opencode_bridge._run_opencode

    async def recording(prompt, context_id, **kwargs):
        limits.append((kwargs["max_turns"], kwargs.get("steps_done", 0)))
        return await real(prompt, context_id, **kwargs)

    monkeypatch.setattr(opencode_bridge, "_run_opencode", recording)
    queue += [lambda: FakeCLI(_lines(_START, _TOOL, _step("tool-calls", "s1"), _TOOL2, _step("tool-calls", "s2"),
                                     _error(_MIDSTREAM)), returncode=1),
              lambda: FakeCLI(_lines(_START, _TEXT, _step("stop", "s3")))]

    result, _ = _run(max_turns=5)

    assert result.error is None
    assert limits == [(5, 0), (5, 2)] and result.steps == 3


def test_a_resumed_attempt_that_reaches_the_step_limit_names_the_turns_limit(cli):
    queue, started = cli
    queue += [lambda: FakeCLI(_lines(_START, _TOOL, _step("tool-calls", "s1"), _error(_MIDSTREAM)), returncode=1),
              lambda: FakeCLI(_lines(_START, _TOOL2, _step("tool-calls", "s2")), hang=True)]

    result, _ = _run(max_turns=2)

    assert len(started) == 2 and result.steps == 2
    assert result.error.startswith("Reached maximum number of turns (2) on attempt 2 (attempt 1: ")


def test_a_turn_stopped_at_its_step_limit_is_not_resumed(cli):
    """Its last allowed step ended without a reason, as a dropped stream's does, but it has no step left."""
    queue, started = cli
    queue.append(lambda: FakeCLI(_lines(_START, _TOOL, _step("unknown", "s1")), hang=True))

    result, _ = _run(max_turns=1)

    assert result.error == "Reached maximum number of turns (1)"
    assert result.attempts == 1 and len(started) == 1


def test_a_resume_is_fed_to_the_atif_copy_between_the_attempts_it_parts(cli):
    queue, _ = cli
    queue += [lambda: FakeCLI(_lines(_START, _TOOL, _error(_MIDSTREAM)), returncode=1),
              lambda: FakeCLI(_lines(_START, _TOOL2, _TEXT, _STOP))]
    fed: list[tuple[str, dict]] = []

    asyncio.run(opencode_bridge.run_opencode(
        prompt="go", context_id="ctx", web_tools=True, event_callback=lambda event: fed.append(("native", event)),
        aux_callback=lambda name, record: fed.append((name, record))))

    names = [name for name, _ in fed]
    attempt = names.index("attempt")
    assert fed[attempt][1] == {"type": "agentenv.attempt", "attempt": 2}
    assert [record["type"] for name, record in fed[:attempt] if name == "native"] == ["step_start", "tool_use", "error"]
    assert [record["type"] for name, record in fed[attempt:] if name == "native"] == [
        "step_start", "tool_use", "text", "step_finish"]

