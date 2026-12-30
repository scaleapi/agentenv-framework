"""One turn through ``run_prime``, with a scripted CLI and a fake endpoint: the command a turn runs, headless and
daemonless, with its prompt on stdin and its models.json and settings.json written; the relay carrying the endpoint's
key, headers and attribution, asking INTELLECT-4 only for efforts it serves, and counting and pricing every call; a turn
the endpoint failed resumed in its session; the turn limit in Claude Code's words; a stalled CLI killed; and the session
logs fed to the atif/1 copy as the CLI writes them."""

from __future__ import annotations

import asyncio
import inspect
import json
from pathlib import Path

import httpx
import pytest

from tst.unit.agents.prime_agent import records as r
from tst.unit.agents.prime_agent.agent import prime_bridge
from tst.util import fake_openai

# The turn's relay and the fake endpoint listen on loopback.
pytestmark = pytest.mark.usefixtures("socket_enabled")

I4 = "PrimeIntellect/INTELLECT-4"
SESSION = "019b2a10-0c1e-7a40-9d1b-5e6f7a8b9c01"


class FakeCLI:
    """A scripted ``prime-agent --mode json`` run: fixed stdout, stderr and exit code; ``hang`` keeps its output open
    and it running until it is killed."""

    def __init__(self, stdout: bytes = b"", stderr: bytes = b"", returncode: int = 0, *, hang: bool = False):
        self.stdout = asyncio.StreamReader()
        self.stdout.feed_data(stdout)
        self.stderr = asyncio.StreamReader()
        self.stderr.feed_data(stderr)
        self._exited = asyncio.Event()
        if not hang:
            self.stdout.feed_eof()
            self.stderr.feed_eof()
            self._exited.set()
        self.returncode = None if hang else returncode
        self.killed = False

    def kill(self) -> None:
        self.killed = True
        self.returncode = -9
        self._exited.set()

    async def wait(self) -> int:
        await self._exited.wait()
        return self.returncode

    def finish(self, stdout: bytes = b"") -> None:
        """End a hung run as the CLI ends one: the rest of its output, then exit 0."""
        self.stdout.feed_data(stdout)
        self.stdout.feed_eof()
        self.stderr.feed_eof()
        self.returncode = 0
        self._exited.set()


@pytest.fixture
def endpoint():
    with fake_openai.FakeOpenAI() as fake:
        yield fake


@pytest.fixture
def cli(monkeypatch, tmp_path, endpoint):
    """Queue the runs ``run_prime`` starts, each made from its run's record: its command, environment, working dir,
    the prompt it read and the models.json and settings.json it found."""
    monkeypatch.setattr(prime_bridge, "CONTEXTS_ROOT", str(tmp_path / "contexts"))
    monkeypatch.setattr(prime_bridge, "_RETRY_BACKOFF_S", (0,))
    monkeypatch.setattr(prime_bridge, "_MIN_RETRY_BUDGET_S", 0)
    monkeypatch.setenv("LITELLM_BASE_URL", f"{endpoint.url}/v1")
    monkeypatch.setenv("LITELLM_API_KEY", "the-key")
    for name in ("PRIME_AGENT_API_ERROR_RETRIES", "LITELLM_EXTRA_HEADERS", "AGENTENV_EGRESS_PROXY"):
        monkeypatch.delenv(name, raising=False)
    queue: list = []
    started: list[dict] = []

    async def _exec(*cmd, stdin=None, env=None, cwd=None, **kwargs):
        folder = Path(env["PRIME_AGENT_CODING_AGENT_DIR"])
        # Each appended system prompt is a file the CLI reads, removed when the turn ends: kept as it was read here.
        appended = [Path(cmd[i + 1]).read_text() for i, arg in enumerate(cmd) if arg == "--append-system-prompt"]
        run = {"cmd": list(cmd), "env": env, "cwd": cwd, "prompt": stdin.read().decode(), "folder": folder,
               "appended": appended,
               "models": json.loads((folder / "models.json").read_text()),
               "settings": json.loads((folder / "settings.json").read_text())}
        started.append(run)
        made = queue.pop(0)(run)
        return await made if inspect.isawaitable(made) else made

    monkeypatch.setattr(prime_bridge.asyncio, "create_subprocess_exec", _exec)
    return queue, started


def _run(**kwargs):
    reported: list[dict] = []
    result = asyncio.run(prime_bridge.run_prime("go", "ctx", event_callback=reported.append, **kwargs))
    return result, reported


def _answer(text: str, session: str = SESSION, prompt: str = "go") -> bytes:
    return r.lines(r.run_events(session, prompt, r.assistant(r.text(text))))


def _logged(run: dict, session: str = SESSION, *entries: dict) -> Path:
    """Write ``entries`` to ``session``'s log, as the CLI writes it once its first response is in."""
    log = run["folder"] / "sessions" / f"{session}.jsonl"
    with log.open("a") as file:
        file.write("".join(json.dumps(entry) + "\n" for entry in entries))
    return log


async def _call(run: dict, **body) -> httpx.Response:
    """A model call the CLI makes, through the relay its models.json names, with the key it names."""
    provider = run["models"]["providers"]["agentenv"]
    async with httpx.AsyncClient(trust_env=False) as client:
        return await client.post(f"{provider['baseUrl']}/chat/completions",
                                 json={"model": I4, "messages": [{"role": "user", "content": "go"}], **body},
                                 headers={"Authorization": f"Bearer {run['env'][provider['apiKey']]}"})


def test_a_turn_runs_the_cli_headless_and_daemonless_in_the_contexts_agent_dir(cli, tmp_path):
    queue, started = cli
    workspace = tmp_path / "app"
    workspace.mkdir()

    def first(run):
        _logged(run, SESSION, r.header(SESSION))
        return FakeCLI(_answer("hi"))
    queue += [first, lambda run: FakeCLI(_answer("again"))]

    one, _ = _run(model=I4, effort="max", system_prompt="Be terse.", workspace=str(workspace))
    two, _ = _run(model=I4, session_id=one.session_id, workspace=str(workspace))

    assert (one.response, two.response, one.session_id) == ("hi", "again", SESSION)
    sessions = str(prime_bridge.agent_dir("ctx") / "sessions")
    assert started[0]["cmd"][:-1] == ["prime-agent", "--mode", "json", "--provider", "agentenv", "--model", I4,
                                      "--session-dir", sessions, "--thinking", "max", "--append-system-prompt"]
    appended = Path(started[0]["cmd"][-1])
    assert started[0]["appended"] == ["Be terse."] and appended.parent.name == "turns" and not appended.exists()
    assert started[1]["cmd"] == ["prime-agent", "--mode", "json", "--provider", "agentenv", "--model", I4,
                                 "--session-dir", sessions, "--resume", f"{sessions}/{SESSION}.jsonl"]
    for run in started:
        assert run["prompt"] == "go" and run["cwd"] == str(workspace)
        assert not {"--system-prompt", "--no-skills", "--no-session", "--autonomous", "--goal",
                    "--subagent-effort", "-p", "--print"} & set(run["cmd"])
        assert "LITELLM_API_KEY" not in run["env"] and "the-key" not in json.dumps(run["env"])
        assert not Path(run["env"]["PRIME_AGENT_DAEMON_SOCKET"]).exists()
    assert not list((prime_bridge.context_root("ctx") / "turns").iterdir())
    provider = started[0]["models"]["providers"]["agentenv"]
    assert provider["baseUrl"].startswith("http://127.0.0.1:") and provider["models"][0]["maxTokens"] == 131_072
    assert started[0]["settings"]["telemetry"]["enabled"] is False


def test_the_relay_carries_the_key_headers_and_attribution_asks_intellect_4_for_efforts_it_serves_and_prices_calls(
        cli, endpoint, monkeypatch):
    queue, _ = cli
    monkeypatch.setenv("LITELLM_EXTRA_HEADERS", json.dumps({"x-litellm-tags": "team:env", "x-gw": "1"}))

    async def calls(run):
        assert (await _call(run, reasoning_effort="max")).status_code == 200
        # A subagent the model spawned with thinking off: the catalog sends none, which INTELLECT-4's endpoints refuse.
        assert (await _call(run, reasoning_effort="none")).status_code == 200
        return FakeCLI(_answer("done"))
    queue.append(calls)
    aux: list[tuple[str, dict]] = []

    result, _ = _run(model=I4, effort="max", project_id="proj", task_id="task",
                     aux_callback=lambda kind, record: aux.append((kind, record)))

    sent = endpoint.completions()
    assert [seen.body["reasoning_effort"] for seen in sent] == ["max", "low"]
    headers = [{name.lower(): value for name, value in seen.headers.items()} for seen in sent]
    assert all(seen["authorization"] == "Bearer the-key" for seen in headers)
    assert {name: headers[0][name] for name in ("x-litellm-customer-id", "x-litellm-tags", "x-gw")} == {
        "x-litellm-customer-id": "proj", "x-litellm-tags": "team:env,projectId:proj,taskId:task", "x-gw": "1"}
    assert prime_bridge.get_last_attribution_snapshot()["task_id"] == "task"
    assert result.usage.provider_details["model_calls"] == 2
    assert (result.usage.input_tokens, result.usage.output_tokens) == (200, 20)
    assert result.usage.cost_usd == pytest.approx((200 * 0.1 + 20 * 0.4) / 1_000_000)
    records = [record for kind, record in aux if kind == "calls"]
    assert [record["prime"]["reasoning_effort"] for record in records] == ["max", "none"]
    assert all(record["outcome"] == "answered" and record["cost_usd"] > 0 for record in records)
    assert aux[0] == ("turn", {"type": "agentenv.turn", "model": I4, "effort": "max", "session_id": None})


@pytest.mark.parametrize("effort, flag, level", [(None, None, "high"), ("none", "low", "low"),
                                                 ("medium", "medium", "high")])
def test_the_runs_effort_is_the_clis_thinking_flag_and_the_turn_record_names_the_level_it_runs_at(cli, effort, flag,
                                                                                                level):
    queue, started = cli
    queue.append(lambda run: FakeCLI(_answer("ok")))
    aux: list[tuple[str, dict]] = []

    _run(model=I4, effort=effort, aux_callback=lambda kind, record: aux.append((kind, record)))

    cmd = started[0]["cmd"]
    assert (cmd[cmd.index("--thinking") + 1] if "--thinking" in cmd else None) == flag
    assert aux[0][1]["effort"] == level


def test_a_turns_servers_skills_and_web_search_reach_the_settings_and_its_bearers_the_environment(cli):
    queue, started = cli
    queue.append(lambda run: FakeCLI(_answer("ok")))

    _run(model=I4, role="buyer", web_tools=False, timeout_s=300,
         builtin_tools=prime_bridge.PrimeTools.model_validate({"disable": ["factory"]}),
         mcp_servers={"mail": {"url": "http://gw/mcp/mail", "headers": {"Authorization": "Bearer gw"}},
                      "peer-agents": {"url": "http://127.0.0.1:9/mcp"}})

    settings, env = started[0]["settings"], started[0]["env"]
    assert settings["bundledSkills"] == {"websearch": False} and settings["skills"] == ["-factory/SKILL.md"]
    assert set(settings["mcpServers"]) == {"mail", "peer-agents"}
    assert settings["mcpServers"]["mail"]["headers"] == {"AgentEnv-Role": "buyer"}
    # A call may take what is left of the turn.
    assert 290_000 <= settings["mcpServers"]["mail"]["callTimeoutMs"] <= 300_000
    assert (env["AGENTENV_MCP_0_TOKEN"], env["AGENTENV_MCP_1_TOKEN"]) == ("gw", "agentenv")


def test_a_model_that_reads_images_gets_them_as_images_and_every_other_file_by_its_path(cli, tmp_path):
    queue, started = cli
    queue += [lambda run: FakeCLI(_answer("ok")), lambda run: FakeCLI(_answer("ok"))]
    image, notes = tmp_path / "shot.png", tmp_path / "notes.csv"
    image.write_bytes(b"\x89PNG")
    notes.write_text("a,b")

    _run(model="openai/gpt-5.4-mini", attachment_paths=[str(image), str(notes)])
    _run(model=I4, attachment_paths=[str(image), str(notes)])

    assert started[0]["cmd"][-1] == f"@{image}" and started[0]["prompt"] == f"go\n\nAttached files:\n- {notes}"
    assert not any(part.startswith("@") for part in started[1]["cmd"])
    assert started[1]["prompt"] == f"go\n\nAttached files:\n- {image}\n- {notes}"


def test_a_turn_the_endpoint_failed_is_resumed_in_its_session(cli, tmp_path):
    queue, started = cli
    failed = r.assistant(stop="error", error="502 upstream connect error")

    def cut_short(run):
        _logged(run, SESSION, r.header(SESSION))
        return FakeCLI(r.lines(r.run_events(SESSION, "go", r.assistant(r.tool_call("call_0", "x")),
                                            r.result("call_0", r.text("ok")), failed)), returncode=1)
    queue += [cut_short, lambda run: FakeCLI(_answer("done", prompt=prime_bridge._RESUME_PROMPT))]
    image = tmp_path / "shot.png"
    image.write_bytes(b"\x89PNG")
    aux: list[tuple[str, dict]] = []

    result, reported = _run(model="openai/gpt-5.4-mini", max_turns=5, attachment_paths=[str(image)],
                            aux_callback=lambda kind, record: aux.append((kind, record)))

    assert result.error is None and result.response == "done"
    assert (result.attempts, result.tool_call_count, result.responses) == (2, 1, 3)
    first, second = (run["cmd"] for run in started)
    assert first[-1] == f"@{image}" and not any(part.startswith("@") for part in second)
    assert second[second.index("--resume") + 1].endswith(f"/sessions/{SESSION}.jsonl")
    assert started[1]["prompt"] == prime_bridge._RESUME_PROMPT
    assert reported == result.trajectory
    assert [kind for kind, _ in aux if kind not in ("session", "calls")] == ["turn", "attempt"]
    assert next(record for kind, record in aux if kind == "attempt") == {"type": "agentenv.attempt", "attempt": 2}


def test_a_turn_the_endpoint_kept_failing_fails_with_each_attempts_error(cli):
    queue, started = cli
    failed = r.assistant(stop="error", error="503 Service Unavailable")

    def refused(run):
        _logged(run, SESSION, r.header(SESSION))
        return FakeCLI(r.lines(r.run_events(SESSION, "go", failed)))
    queue += [refused, refused, refused]

    result, _ = _run(model=I4)

    assert len(started) == 3 and result.attempts == 3
    assert result.error == ("503 Service Unavailable on attempt 3 (attempt 1: 503 Service Unavailable)")


def test_a_failure_that_isnt_the_endpoints_is_not_resumed(cli):
    queue, started = cli
    failed = r.assistant(stop="error", error="400 invalid model")
    queue.append(lambda run: FakeCLI(r.lines(r.run_events(SESSION, "go", failed))))

    result, _ = _run(model=I4)

    assert len(started) == 1 and result.error == "400 invalid model"


def test_the_turn_limit_stops_the_cli_and_reads_as_claude_codes(cli):
    queue, _ = cli
    runs: list[FakeCLI] = []

    def asks_for_tools(run):
        runs.append(FakeCLI(r.lines(r.run_events(SESSION, "go", r.assistant(r.tool_call("call_0", "x")))), hang=True))
        return runs[-1]
    queue.append(asks_for_tools)

    result, _ = _run(model=I4, max_turns=1)

    assert result.error == "Reached maximum number of turns (1)" and runs[0].killed


def test_a_cli_that_prints_and_logs_nothing_while_no_tool_runs_is_killed_as_stalled(cli, monkeypatch):
    queue, _ = cli
    monkeypatch.setattr(prime_bridge, "_INACTIVITY_TIMEOUT_S", 0.2)
    hung: list[FakeCLI] = []

    def hang(run):
        hung.append(FakeCLI(r.lines(r.header(SESSION), r.event("agent_start")), hang=True))
        return hung[-1]
    queue.append(hang)

    result, _ = _run(model=I4, timeout_s=30)

    assert result.error.startswith("prime-agent printed nothing and wrote no session log") and hung[0].killed


def test_a_cli_holding_the_turn_between_its_runs_for_a_backgrounded_cell_is_not_stalled(cli, monkeypatch):
    """Prime Agent auto-backgrounds a Python cell that outlives its call's wait budget, and its root loop may end its
    run while the cell still polls: the CLI holds the turn open, printing nothing and writing no log, until the cell's
    completion notice wakes a continuation run."""
    queue, _ = cli
    monkeypatch.setattr(prime_bridge, "_INACTIVITY_TIMEOUT_S", 0.2)
    backgrounded = ("The cell outlived this call's 60s wait budget; the cell was auto-backgrounded (cell c1) and keeps "
                    "running")
    first = r.run_events(SESSION, "go", r.assistant(r.tool_call("call_0", "result = await task")),
                         r.result("call_0", r.text(backgrounded)), r.assistant(r.text("Holding the turn for the poll.")))
    notice = '<harness_notice kind="cell_completed" id="c1" status="ok" duration="900.0s">OK</harness_notice>'
    woken = r.run_events(SESSION, notice, r.assistant(r.text("Carlos approved; done.")))[1:]
    held: list[FakeCLI] = []

    async def holds(run):
        held.append(FakeCLI(r.lines(first), hang=True))
        asyncio.get_running_loop().call_later(1.0, held[-1].finish, r.lines(woken))
        return held[-1]
    queue.append(holds)

    result, _ = _run(model=I4, timeout_s=30)

    assert (result.error, result.response, result.tool_call_count) == (None, "Carlos approved; done.", 1)
    assert not held[0].killed


def test_a_continuation_run_that_goes_quiet_is_killed_as_stalled(cli, monkeypatch):
    queue, _ = cli
    monkeypatch.setattr(prime_bridge, "_INACTIVITY_TIMEOUT_S", 0.2)
    hung: list[FakeCLI] = []

    async def wakes_then_hangs(run):
        hung.append(FakeCLI(_answer("Holding the turn for the poll."), hang=True))
        asyncio.get_running_loop().call_later(0.5, hung[-1].stdout.feed_data, r.lines(r.event("agent_start")))
        return hung[-1]
    queue.append(wakes_then_hangs)

    result, _ = _run(model=I4, timeout_s=30)

    assert result.error.startswith("prime-agent printed nothing and wrote no session log") and hung[0].killed


def test_a_turn_held_for_a_cell_past_its_timeout_answers_and_kills_the_cli(cli, monkeypatch):
    """A cell the model left polling may never end, and the headless CLI holds the turn for it without end: the turn's
    timeout ends the wait, kills the CLI and answers with what the model said."""
    queue, _ = cli
    monkeypatch.setattr(prime_bridge, "_INACTIVITY_TIMEOUT_S", 0.2)
    held: list[FakeCLI] = []
    queue.append(lambda run: held.append(FakeCLI(_answer("Approved; the poll reports overnight."), hang=True))
                 or held[-1])

    result, _ = _run(model=I4, timeout_s=1)

    assert (result.error, result.response) == (None, "Approved; the poll reports overnight.") and held[0].killed


def test_structured_output_is_asked_for_in_the_system_prompt_and_held_to_the_schema(cli):
    queue, started = cli
    schema = {"type": "object", "properties": {"n": {"type": "integer"}}, "required": ["n"]}
    queue += [lambda run: FakeCLI(_answer('{"n": 3}')), lambda run: FakeCLI(_answer('{"n": "three"}'))]

    good, _ = _run(model=I4, output_format={"type": "json_schema", "schema": schema})
    bad, _ = _run(model=I4, output_format={"type": "json_schema", "schema": schema})

    assert started[0]["appended"] == [prime_bridge.schema_instruction(schema)]
    assert good.structured_output == {"n": 3} and good.error is None
    assert bad.error_code == "invalid_output_format"


def test_the_session_logs_the_turn_writes_are_fed_as_aux_and_an_earlier_turns_are_not(cli):
    queue, started = cli
    child = "019b2a20-2e3f-7c61-9f3d-7a8b9c0d1e03"
    def first(run):
        _logged(run, SESSION, r.header(SESSION))
        return FakeCLI(_answer("first"))
    queue.append(first)
    _run(model=I4)

    def second(run):
        # The subagent's log first: the feed polls in a thread, so one poll may land between the two writes, and
        # with the root's line written first it would feed that line before the subagent's header.
        log = run["folder"] / "session-artifacts" / SESSION / "child-1" / f"{child}.jsonl"
        log.parent.mkdir(parents=True)
        log.write_text(json.dumps(r.header(child, parent="/p.jsonl", depth=1)) + "\n")
        _logged(run, SESSION, r.message(r.user("again")))
        return FakeCLI(_answer("second"))
    queue.append(second)
    aux: list[tuple[str, dict]] = []

    _run(model=I4, session_id=SESSION, aux_callback=lambda kind, record: aux.append((kind, record)))

    fed = [(record["session"], record["parent"], record["entry"]["type"]) for kind, record in aux if kind == "session"]
    assert fed == [(child, SESSION, "session"), (SESSION, None, "message")]


def test_a_session_the_cli_named_but_never_wrote_starts_the_turn_unbound(cli):
    """A first turn that failed before any response leaves a named session with no log: the next turn starts a new
    one, and neither its turn record nor its feed claims the old one."""
    queue, started = cli
    queue.append(lambda run: FakeCLI(_answer("fresh")))
    aux: list[tuple[str, dict]] = []

    result, _ = _run(model=I4, session_id="0000-never-written", aux_callback=lambda kind, record: aux.append((kind, record)))

    assert result.response == "fresh" and "--resume" not in started[0]["cmd"]
    assert aux[0] == ("turn", {"type": "agentenv.turn", "model": I4, "effort": "high", "session_id": None})
