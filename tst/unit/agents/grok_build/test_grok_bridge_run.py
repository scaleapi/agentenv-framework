"""One turn through ``run_grok``, with a scripted CLI: the command a first and a later turn run, the prompt file's ACP
blocks, the config.toml each run writes, a turn the endpoint failed resumed in its session within what's left of its
turn limit, a stalled CLI killed, and the turn limit in Claude Code's words."""

from __future__ import annotations

import asyncio
import base64
import json
import tomllib
from pathlib import Path

import pytest

from tst.unit.agents.grok_build.agent import grok_bridge

# The turn's relay listens on loopback.
pytestmark = pytest.mark.usefixtures("socket_enabled")

USAGE = {"type": "usage", "usage": {"input_tokens": 10, "output_tokens": 2}}
CALL = {"type": "tool_call", "toolCallId": "c-1", "status": "pending", "toolName": "run_terminal_command"}
DONE = {"type": "tool_call_update", "toolCallId": "c-1", "status": "completed"}


def _end(session: str, **fields) -> dict:
    return {"type": "end", "stopReason": "end_turn", "sessionId": session, **fields}


def _lines(*events) -> bytes:
    return "".join(json.dumps(event) + "\n" for event in events).encode()


class FakeCLI:
    """A scripted `grok` run: fixed stdout, stderr and exit code; ``hang`` keeps its output open."""

    def __init__(self, stdout: bytes = b"", stderr: bytes = b"", returncode: int = 0, *, hang: bool = False):
        self.stdout = asyncio.StreamReader()
        self.stdout.feed_data(stdout)
        self.stderr = asyncio.StreamReader()
        self.stderr.feed_data(stderr)
        if not hang:
            self.stdout.feed_eof()
            self.stderr.feed_eof()
        self.returncode = None if hang else returncode
        self._code = returncode
        self.killed = False

    def kill(self) -> None:
        self.killed = True
        self.returncode = -9

    async def wait(self) -> int:
        if self.returncode is None:
            self.returncode = self._code
        return self.returncode


@pytest.fixture
def cli(monkeypatch, tmp_path):
    """Queue the runs ``run_grok`` starts; record each one's command, environment, prompt blocks and config. A run
    creates its session's folder, as the CLI does."""
    monkeypatch.setattr(grok_bridge, "CONTEXTS_ROOT", str(tmp_path / "contexts"))
    monkeypatch.setattr(grok_bridge, "_RETRY_BACKOFF_S", (0,))
    monkeypatch.setattr(grok_bridge, "_MIN_RETRY_BUDGET_S", 0)
    monkeypatch.setenv("LITELLM_BASE_URL", "http://endpoint.invalid/v1")
    monkeypatch.delenv("GROK_API_ERROR_RETRIES", raising=False)
    queue: list = []
    started: list[dict] = []

    async def _exec(*cmd, env=None, **kwargs):
        cmd = list(cmd)
        session = cmd[cmd.index("-s" if "-s" in cmd else "-r") + 1]
        grok_bridge.session_dir("ctx", session, "/app").mkdir(parents=True, exist_ok=True)
        home = Path(env["GROK_HOME"])
        started.append({"cmd": cmd, "env": env, "session": session,
                        "blocks": json.loads(Path(cmd[cmd.index("--prompt-file") + 1]).read_text()),
                        "config": tomllib.loads((home / "config.toml").read_text())})
        return queue.pop(0)(session)

    monkeypatch.setattr(grok_bridge.asyncio, "create_subprocess_exec", _exec)
    return queue, started


def _run(**kwargs):
    reported: list[dict] = []
    result = asyncio.run(grok_bridge.run_grok("go", "ctx", event_callback=reported.append,
                                              **{"workspace": "/app", **kwargs}))
    return result, reported


def test_a_custom_effort_menu_in_model_settings_decides_the_efforts_the_command_asks_for(cli):
    queue, started = cli
    queue += [lambda s: FakeCLI(_lines({"type": "text", "data": "hi"}, USAGE, _end(s)))]
    _run(session_id="sess-1", model="claude-opus-5-5", effort="max",
         model_settings={"reasoning_efforts": [{"value": "high", "default": True}]})
    cmd = started[0]["cmd"]
    assert cmd[cmd.index("--reasoning-effort") + 1] == "high"


def test_a_first_turn_creates_its_session_under_the_id_it_was_given_and_a_later_one_resumes_it(cli):
    queue, started = cli
    queue += [lambda s: FakeCLI(_lines({"type": "text", "data": "hi"}, USAGE, _end(s))),
              lambda s: FakeCLI(_lines({"type": "text", "data": "again"}, USAGE, _end(s)))]

    first, _ = _run(session_id="sess-1", model="xai/grok-4.6", effort="xhigh", system_prompt="Be terse.")
    second, _ = _run(session_id="sess-1", model="xai/grok-4.6")

    assert (first.response, second.response) == ("hi", "again")
    one, two = (run["cmd"] for run in started)
    assert one[one.index("-s") + 1] == "sess-1" and "-r" not in one
    assert two[two.index("-r") + 1] == "sess-1" and "-s" not in two
    assert one[:6] == ["grok", "--prompt-file", one[2], "--output-format", "streaming-json", "--always-approve"]
    assert one[one.index("-m") + 1] == "grok-4.6" and one[one.index("--cwd") + 1] == "/app"
    assert one[one.index("--reasoning-effort") + 1] == "xhigh"
    assert one[one.index("--append-system-prompt") + 1] == "Be terse."
    assert "--reasoning-effort" not in two
    entry = started[0]["config"]["model"]["grok-4.6"]
    assert entry["model"] == "xai/grok-4.6" and entry["base_url"].startswith("http://127.0.0.1:")
    assert not Path(one[2]).exists()


def test_a_turn_without_a_session_gets_a_new_one(cli):
    queue, started = cli
    queue.append(lambda s: FakeCLI(_lines(USAGE, _end(s))))

    result, _ = _run()

    assert result.session_id == started[0]["session"] and "-s" in started[0]["cmd"]


def test_images_go_as_image_blocks_and_other_files_by_their_paths(cli, tmp_path):
    queue, started = cli
    queue.append(lambda s: FakeCLI(_lines(USAGE, _end(s))))
    image, notes = tmp_path / "shot.png", tmp_path / "notes.csv"
    image.write_bytes(b"\x89PNG-bytes")
    notes.write_text("a,b")

    _run(attachment_paths=[str(image), str(notes)])

    text, picture = started[0]["blocks"]
    assert text == {"type": "text", "text": f"go\n\nAttached files:\n- {notes}"}
    assert picture == {"type": "image", "mimeType": "image/png", "data": base64.b64encode(b"\x89PNG-bytes").decode()}


def test_a_turn_the_endpoint_failed_is_resumed_in_its_session_within_its_turn_limit(cli):
    queue, started = cli
    failure = {"type": "error", "message": 'Internal error: {"message":"upstream","http_status":502}'}
    queue += [lambda s: FakeCLI(_lines(USAGE, CALL, DONE, USAGE, failure), returncode=1),
              lambda s: FakeCLI(_lines({"type": "text", "data": "done"}, USAGE, _end(s)))]
    aux: list[tuple[str, dict]] = []

    result, reported = _run(session_id="sess-2", max_turns=5, attachment_paths=[],
                            aux_callback=lambda kind, record: aux.append((kind, record)))

    assert result.error is None and result.response == "done"
    assert (result.attempts, result.tool_call_count, result.responses) == (2, 1, 3)
    first, second = (run["cmd"] for run in started)
    assert first[first.index("--max-turns") + 1] == "5" and second[second.index("--max-turns") + 1] == "3"
    assert second[second.index("-r") + 1] == "sess-2"
    assert started[1]["blocks"] == [{"type": "text", "text": grok_bridge._RESUME_PROMPT}]
    assert reported == result.trajectory and len(reported) == 8
    assert [kind for kind, _ in aux] == ["turn", "attempt"]
    assert aux[0][1] == {"type": "agentenv.turn", "session_id": "sess-2", "model": grok_bridge.DEFAULT_MODEL,
                         "effort": None}


def test_a_failure_that_isnt_the_endpoints_is_not_resumed(cli):
    queue, started = cli
    queue.append(lambda s: FakeCLI(_lines(USAGE, {"type": "error", "message": "Authentication required"}),
                                   returncode=1))

    result, _ = _run(session_id="sess-3")

    assert len(started) == 1 and result.error == "Authentication required"


def test_the_turn_limit_reads_as_claude_codes(cli):
    queue, _ = cli
    queue.append(lambda s: FakeCLI(_lines(USAGE, CALL, DONE, {"type": "max_turns_reached"},
                                          _end(s, stopReason="cancelled")), returncode=1))

    result, _ = _run(max_turns=1)

    assert result.error == "Reached maximum number of turns (1)"


def test_a_cli_that_prints_nothing_while_no_tool_runs_is_killed_as_stalled(cli, monkeypatch):
    queue, _ = cli
    monkeypatch.setattr(grok_bridge, "_INACTIVITY_TIMEOUT_S", 0.2)
    hung: list[FakeCLI] = []

    def hang(session):
        hung.append(FakeCLI(_lines(USAGE), hang=True))
        return hung[-1]
    queue.append(hang)

    result, _ = _run(timeout_s=30)

    assert result.error.startswith("grok printed nothing for") and hung[0].killed


class LaterCLI(FakeCLI):
    """A `grok` run that prints ``first``, nothing for ``after_s``, then ``then`` and exits."""

    def __init__(self, first: bytes, then: bytes, after_s: float):
        super().__init__(first, hang=True)
        self._code = 0
        asyncio.get_running_loop().call_later(after_s, self._finish, then)

    def _finish(self, then: bytes) -> None:
        if not self.killed:
            self.stdout.feed_data(then)
            self.stdout.feed_eof()
            self.stderr.feed_eof()


MONITOR = [{"type": "tool_call", "toolCallId": "m-1", "status": "pending", "toolName": "monitor"},
           {"type": "tool_call_update", "toolCallId": "m-1", "status": "completed",
            "rawOutput": {"type": "Monitor", "taskId": "t-1", "timeoutMs": 2000, "persistent": False}}]


@pytest.mark.parametrize("monitor", [True, False])
def test_a_cli_waiting_on_a_background_monitor_is_not_stalled(cli, monkeypatch, monitor):
    queue, _ = cli
    monkeypatch.setattr(grok_bridge, "_INACTIVITY_TIMEOUT_S", 0.2)
    runs: list[LaterCLI] = []

    def later(session):
        first = _lines(*(MONITOR if monitor else []), {"type": "text", "data": "waiting"}, USAGE)
        runs.append(LaterCLI(first, _lines({"type": "text", "data": "done"}, USAGE, _end(session)), after_s=0.6))
        return runs[-1]
    queue.append(later)

    result, _ = _run(timeout_s=30)

    if monitor:  # quiet for 0.6 s, past the 0.2 s limit, but inside the monitor's 2 s
        assert result.error is None and result.response == "done" and not runs[0].killed
    else:
        assert result.error.startswith("grok printed nothing for") and runs[0].killed


def test_structured_output_is_held_to_the_schema(cli):
    queue, started = cli
    schema = {"type": "object", "properties": {"n": {"type": "integer"}}, "required": ["n"]}
    queue += [lambda s: FakeCLI(_lines(USAGE, _end(s, structuredOutput={"n": 3}))),
              lambda s: FakeCLI(_lines(USAGE, _end(s, structuredOutput={"n": "three"})))]

    good, _ = _run(output_format={"type": "json_schema", "schema": schema})
    bad, _ = _run(output_format={"type": "json_schema", "schema": schema})

    assert good.structured_output == {"n": 3} and good.error is None
    assert json.loads(started[0]["cmd"][started[0]["cmd"].index("--json-schema") + 1]) == schema
    assert bad.error_code == "invalid_output_format"


def test_the_runs_attribution_is_recorded_and_sent_as_headers(cli):
    queue, started = cli
    queue.append(lambda s: FakeCLI(_lines(USAGE, _end(s))))

    _run(project_id="proj", task_id="task")

    entry = started[0]["config"]["model"]["grok-4.6"]
    sent = {name: started[0]["env"][variable] for name, variable in entry["env_http_headers"].items()}
    assert sent == {"x-litellm-customer-id": "proj", "x-litellm-tags": "projectId:proj,taskId:task"}
    assert grok_bridge.get_last_attribution_snapshot()["project_id"] == "proj"


class LingeringCLI(FakeCLI):
    """A run that ends its turn but neither exits nor closes its output, as when a command it started holds it."""

    def __init__(self, stdout: bytes):
        super().__init__(stdout, hang=True)
        self._killed = asyncio.Event()

    def kill(self) -> None:
        super().kill()
        self._killed.set()

    async def wait(self) -> int:
        await self._killed.wait()
        return self.returncode


def test_a_run_that_ended_its_turn_is_done_though_its_output_stays_open(cli, monkeypatch):
    queue, _ = cli
    monkeypatch.setattr(grok_bridge, "_EXIT_WAIT_S", 0.2)
    monkeypatch.setattr(grok_bridge, "_PROCESS_CLEANUP_TIMEOUT_S", 0.2)
    lingering: list[LingeringCLI] = []

    def linger(session):
        lingering.append(LingeringCLI(_lines({"type": "text", "data": "done"}, USAGE, _end(session))))
        return lingering[-1]
    queue.append(linger)

    result, _ = _run(timeout_s=30)

    assert result.error is None and result.response == "done" and lingering[0].killed
