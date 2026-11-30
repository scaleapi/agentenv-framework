"""One turn through ``run_muse``, with a scripted CLI: the command a turn runs, the settings it writes, a turn the
endpoint failed resumed in its session within what's left of its step limit, the step limit in Claude Code's words, a
stalled CLI killed, a run that ended its turn while its output stays open, and the session log fed to the atif/1 copy
as the CLI writes it."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path

import pytest

from tst.unit.agents.muse_code import records as r
from tst.unit.agents.muse_code.agent import muse_bridge

# The turn's relay listens on loopback.
pytestmark = pytest.mark.usefixtures("socket_enabled")


class FakeCLI:
    """A scripted `muse exec` run: fixed stdout, stderr and exit code; ``hang`` keeps its output open."""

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
    """Queue the runs ``run_muse`` starts; record each one's command, environment, prompt and settings."""
    monkeypatch.setattr(muse_bridge, "CONTEXTS_ROOT", str(tmp_path / "contexts"))
    monkeypatch.setattr(muse_bridge, "_catalog", b'{"object": "list", "data": []}')
    monkeypatch.setattr(muse_bridge, "_RETRY_BACKOFF_S", (0,))
    monkeypatch.setattr(muse_bridge, "_MIN_RETRY_BUDGET_S", 0)
    monkeypatch.setenv("LITELLM_BASE_URL", "http://endpoint.invalid/v1")
    monkeypatch.setenv("LITELLM_API_KEY", "the-key")
    monkeypatch.delenv("MUSE_API_ERROR_RETRIES", raising=False)
    queue: list = []
    started: list[dict] = []

    async def _exec(*cmd, env=None, **kwargs):
        cmd = list(cmd)
        session = cmd[cmd.index("--session-id") + 1]
        settings = Path(env["XDG_CONFIG_HOME"]) / "muse" / "settings.json"
        started.append({"cmd": cmd, "env": env, "session": session,
                        "prompt": Path(cmd[cmd.index("--prompt-file") + 1]).read_text(),
                        "settings": json.loads(settings.read_text())})
        return queue.pop(0)(session)

    monkeypatch.setattr(muse_bridge.asyncio, "create_subprocess_exec", _exec)
    return queue, started


def _run(**kwargs):
    reported: list[dict] = []
    result = asyncio.run(muse_bridge.run_muse("go", "ctx", event_callback=reported.append,
                                              **{"workspace": "/app", **kwargs}))
    return result, reported


def _flag(cmd: list[str], name: str) -> str:
    return cmd[cmd.index(name) + 1]


def test_a_turn_runs_the_cli_headless_in_its_session_with_the_bare_model(cli):
    queue, started = cli
    queue += [lambda s: FakeCLI(r.lines(r.model_call("m-1"), r.terminal(text="hi"))),
              lambda s: FakeCLI(r.lines(r.model_call("m-2"), r.terminal(text="again")))]

    first, _ = _run(session_id="sess-1", model="meta_ai/muse-spark-1.3", effort="high", system_prompt="Be terse.")
    second, _ = _run(session_id="sess-1", model="meta_ai/muse-spark-1.3")

    assert (first.response, second.response) == ("hi", "again")
    one, two = (run["cmd"] for run in started)
    assert one[:6] == ["muse", "exec", "--json", "--yolo", "--disable-request-user-input", "--session-id"]
    assert _flag(one, "--session-id") == _flag(two, "--session-id") == "sess-1"
    assert _flag(one, "--model") == "muse-spark-1.3" and _flag(one, "--workspace") == "/app"
    assert _flag(one, "--reasoning-effort") == "high" and "--reasoning-effort" not in two
    assert not {"--preset", "--max-model-steps", "--output-schema", "--disable-web-tools", "--image"} & set(one)
    assert started[0]["prompt"] == "go" and not Path(_flag(one, "--prompt-file")).exists()
    settings = started[0]["settings"]
    assert settings["endpoint_transport"]["base_url"].startswith("http://127.0.0.1:")
    assert settings["run"] == {"system_prompt_append": "Be terse."} and "run" not in started[1]["settings"]
    assert started[0]["env"]["META_API_KEY"] == "the-key"


def test_a_turn_without_a_session_gets_a_new_one(cli):
    queue, started = cli
    queue.append(lambda s: FakeCLI(r.lines(r.terminal())))

    result, _ = _run()

    assert result.session_id == started[0]["session"]


def test_a_turns_options_reach_the_cli_as_its_own_flags(cli, tmp_path):
    queue, started = cli
    queue.append(lambda s: FakeCLI(r.lines(r.terminal())))
    image, notes = tmp_path / "shot.png", tmp_path / "notes.csv"
    image.write_bytes(b"\x89PNG")
    notes.write_text("a,b")

    _run(max_turns=7, web_tools=False, attachment_paths=[str(image), str(notes)],
         builtin_tools=muse_bridge.MuseTools.model_validate({"only": ["read_file", "web_fetch"]}),
         mcp_servers={"mail": {"url": "http://gw/mcp/mail"}})

    cmd = started[0]["cmd"]
    assert _flag(cmd, "--max-model-steps") == "7" and "--disable-web-tools" in cmd
    assert _flag(cmd, "--image") == str(image) and started[0]["prompt"] == f"go\n\nAttached files:\n- {notes}"
    assert started[0]["settings"]["run"]["toolset"] == ["read_file", "mcp__mail__*"]
    assert "--preset" not in cmd


def test_a_selection_of_none_of_the_clis_tools_keeps_only_the_mcp_servers(cli):
    queue, started = cli
    queue.append(lambda s: FakeCLI(r.lines(r.terminal())))

    _run(builtin_tools=muse_bridge.MuseTools.model_validate({"disable": "*"}),
         mcp_servers={"mail": {"url": "http://gw/mcp/mail"}})

    assert _flag(started[0]["cmd"], "--preset") == "empty" and "run" not in started[0]["settings"]
    assert "mail" in started[0]["settings"]["mcp_servers"]


def test_a_turn_the_endpoint_failed_is_resumed_in_its_session_within_its_step_limit(cli):
    queue, started = cli
    queue += [lambda s: FakeCLI(r.lines(r.model_call("m-1"), r.tool_call("t-1", "bash"), r.model_call("m-2"),
                                        r.terminal("failed", text=None, reason="model stream failed: HTTP 502")),
                                returncode=1),
              lambda s: FakeCLI(r.lines(r.model_call("m-3"), r.terminal(text="done")))]
    aux: list[tuple[str, dict]] = []

    result, reported = _run(session_id="sess-2", max_turns=5, attachment_paths=[],
                            aux_callback=lambda kind, record: aux.append((kind, record)))

    assert result.error is None and result.response == "done"
    assert (result.attempts, result.tool_call_count, result.responses) == (2, 1, 3)
    first, second = (run["cmd"] for run in started)
    assert _flag(first, "--max-model-steps") == "5" and _flag(second, "--max-model-steps") == "3"
    assert _flag(second, "--session-id") == "sess-2"
    assert started[1]["prompt"] == muse_bridge._RESUME_PROMPT
    assert reported == result.trajectory and len(reported) == 14
    assert [kind for kind, _ in aux] == ["turn", "attempt"]
    assert aux[0][1] == {"type": "agentenv.turn", "session_id": "sess-2", "model": muse_bridge.DEFAULT_MODEL,
                         "effort": None}


def test_a_failure_that_isnt_the_endpoints_is_not_resumed(cli):
    queue, started = cli
    queue.append(lambda s: FakeCLI(r.lines(r.terminal("failed", text=None, reason="invalid api key")), returncode=1))

    result, _ = _run(session_id="sess-3")

    assert len(started) == 1 and result.error == "invalid api key"


def test_the_step_limit_reads_as_claude_codes(cli):
    queue, _ = cli
    queue.append(lambda s: FakeCLI(r.lines(r.model_call("m-1"), r.tool_call("t-1", "bash"),
                                           r.terminal("failed", text=None, reason="max model steps (1) reached")),
                                   returncode=1))

    result, _ = _run(max_turns=1)

    assert result.error == "Reached maximum number of turns (1)"


def test_a_cli_that_prints_nothing_while_no_tool_runs_is_killed_as_stalled(cli, monkeypatch):
    queue, _ = cli
    monkeypatch.setattr(muse_bridge, "_INACTIVITY_TIMEOUT_S", 0.2)
    hung: list[FakeCLI] = []

    def hang(session):
        hung.append(FakeCLI(r.lines(r.task("proposed", "m-1", "model.meta.response")), hang=True))
        return hung[-1]
    queue.append(hang)

    result, _ = _run(timeout_s=30)

    assert result.error.startswith("muse printed nothing for") and hung[0].killed


def test_structured_output_is_held_to_the_schema(cli):
    queue, started = cli
    schema = {"type": "object", "properties": {"n": {"type": "integer"}}, "required": ["n"]}
    schemas: list[dict] = []

    def answer(text):
        def run(session):
            schemas.append(json.loads(Path(_flag(started[-1]["cmd"], "--output-schema")).read_text()))
            return FakeCLI(r.lines(r.terminal(text=text)))
        return run
    queue += [answer('{"n": 3}'), answer('{"n": "three"}')]

    good, _ = _run(output_format={"type": "json_schema", "schema": schema})
    bad, _ = _run(output_format={"type": "json_schema", "schema": schema})

    assert good.structured_output == {"n": 3} and good.error is None
    assert schemas == [schema, schema]
    assert bad.error_code == "invalid_output_format"


def test_the_runs_attribution_is_recorded_and_sent_as_headers(cli):
    queue, started = cli
    queue.append(lambda s: FakeCLI(r.lines(r.terminal())))

    _run(project_id="proj", task_id="task")

    transport = started[0]["settings"]["endpoint_transport"]
    sent = {name: started[0]["env"][variable] for name, variable in transport["env_http_headers"].items()}
    assert sent == {"x-litellm-customer-id": "proj", "x-litellm-tags": "projectId:proj,taskId:task"}
    assert muse_bridge.get_last_attribution_snapshot()["project_id"] == "proj"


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
    monkeypatch.setattr(muse_bridge, "_EXIT_WAIT_S", 0.2)
    monkeypatch.setattr(muse_bridge, "_PROCESS_CLEANUP_TIMEOUT_S", 0.2)
    lingering: list[LingeringCLI] = []

    def linger(session):
        lingering.append(LingeringCLI(r.lines(r.model_call("m-1"), r.terminal(text="done"))))
        return lingering[-1]
    queue.append(linger)

    result, _ = _run(timeout_s=30)

    assert result.error is None and result.response == "done" and lingering[0].killed


def test_the_session_log_the_turn_writes_is_fed_as_aux_and_an_earlier_turns_is_not(cli):
    queue, _ = cli
    log = muse_bridge.context_homes("ctx")[1] / "muse" / "sessions" / "2026" / "11" / "29" / "sess-4" / "session.jsonl"
    log.parent.mkdir(parents=True)
    log.write_text(json.dumps({"turn": 1}) + "\n")

    def write_log(session):
        with log.open("a") as file:
            file.write(json.dumps({"turn": 2, "n": 1}) + "\n" + json.dumps({"turn": 2, "n": 2}) + "\n")
        return FakeCLI(r.lines(r.terminal()))
    queue.append(write_log)
    aux: list[tuple[str, dict]] = []

    _run(session_id="sess-4", aux_callback=lambda kind, record: aux.append((kind, record)))

    assert [record for kind, record in aux if kind == "session"] == [{"turn": 2, "n": 1}, {"turn": 2, "n": 2}]


def test_a_session_tail_feeds_only_whole_lines_until_the_end(monkeypatch, tmp_path):
    monkeypatch.setattr(muse_bridge, "CONTEXTS_ROOT", str(tmp_path))
    tail = muse_bridge.SessionTail("ctx", "s")
    assert tail.read() == []
    log = muse_bridge.context_homes("ctx")[1] / "muse" / "sessions" / "2026" / "01" / "02" / "s" / "session.jsonl"
    log.parent.mkdir(parents=True)
    log.write_text('{"a": 1}\n{"b": ')

    assert tail.read() == [("session", {"a": 1})]
    with log.open("a") as file:
        file.write("2}")
    assert tail.read() == []
    assert tail.read(final=True) == [("session", {"b": 2})]


def test_reading_the_catalog_comes_out_of_the_turns_time_and_is_cut_short(cli, monkeypatch):
    queue, _ = cli
    queue += [lambda s: FakeCLI(r.lines(r.terminal())), lambda s: FakeCLI(r.lines(r.terminal()))]
    monkeypatch.setattr(muse_bridge, "_catalog", None)
    waits = iter([1.1, 30])

    async def slow_catalog(environ=None):
        await asyncio.sleep(next(waits))
        return b"{}"

    monkeypatch.setattr(muse_bridge, "read_catalog", slow_catalog)
    monkeypatch.setattr(muse_bridge, "_CATALOG_BUDGET_S", 2)
    given: list[int] = []
    original = muse_bridge._run_muse

    async def spy(*args, **kwargs):
        given.append(kwargs["timeout_s"])
        return await original(*args, **kwargs)

    monkeypatch.setattr(muse_bridge, "_run_muse", spy)
    _run(timeout_s=600)
    cut, _ = _run(timeout_s=600)

    assert given[0] <= 598
    assert cut.error is None and 595 <= given[1] <= 598
