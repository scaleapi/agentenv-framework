"""The OpenCode CLI the agent's package-lock.json pins, against the faults its bridge and image handle around it: a stream
the endpoint breaks after it started, which the CLI doesn't retry, is resumed in the turn's session, the work done before
it kept; and the folder the CLI's bash tool tells the model to work in is $TMPDIR/opencode, which the CLI makes whenever
it starts, so the image's build, which runs it as root, gives it a TMPDIR of its own. Bumping the CLI runs this against
the new version."""

import asyncio
import json
import os
import subprocess
from pathlib import Path

import pytest

from tst.unit.agents.opencode.agent import AGENT_DIR, opencode_bridge
from tst.util import fake_openai

pytestmark = [pytest.mark.integration]

VERSION = json.loads((AGENT_DIR / "package.json").read_text())["dependencies"]["opencode-ai"]


@pytest.fixture
def turn(opencode_bin, tmp_path, monkeypatch):
    """Run one turn of the CLI through the bridge against ``endpoint``, its home, state and TMPDIR under tmp_path."""
    for name in ("HOME", "XDG_CONFIG_HOME", "XDG_CACHE_HOME", "TMPDIR"):
        (tmp_path / name.lower()).mkdir()
        monkeypatch.setenv(name, str(tmp_path / name.lower()))
    monkeypatch.setenv("PATH", f"{opencode_bin.parent}{os.pathsep}{os.environ['PATH']}")
    monkeypatch.setenv("LITELLM_API_KEY", "sk-fake")
    monkeypatch.delenv("OPENCODE_API_ERROR_RETRIES", raising=False)
    monkeypatch.setattr(opencode_bridge, "SESSIONS_ROOT", str(tmp_path / "sessions"))
    monkeypatch.setattr(opencode_bridge, "_RETRY_BACKOFF_S", (0,))
    (tmp_path / "work").mkdir()

    def run(endpoint: fake_openai.FakeOpenAI, prompt: str) -> opencode_bridge.OpencodeResult:
        monkeypatch.setenv("LITELLM_BASE_URL", endpoint.url)
        return asyncio.run(opencode_bridge.run_opencode(prompt, "ctx", model="m", timeout_s=300,
                                                        workspace=str(tmp_path / "work"), web_tools=False))

    return run


def _tool_results(body: dict) -> list[str]:
    texts = []
    for message in body.get("messages") or []:
        if message.get("role") == "tool":
            content = message.get("content")
            texts.append("".join(part.get("text", "") for part in content if isinstance(part, dict))
                         if isinstance(content, list) else content or "")
    return texts


def _shell_then_answer(body: dict) -> fake_openai.Text | fake_openai.ToolCall:
    """The shell once, then an answer quoting it: a request that holds the shell's result is answered."""
    if results := _tool_results(body):
        return fake_openai.Text(f"the shell said: {results[-1].strip()}")
    names = [tool["function"]["name"] for tool in body.get("tools") or []]
    return fake_openai.ToolCall("bash", {"command": "echo hello", "description": "Say hello"}) if "bash" in names \
        else fake_openai.Text("title")


def test_the_answer_is_the_last_responses_text_not_what_the_model_said_before_its_tool_call(turn):
    def respond(body):
        if _tool_results(body):
            return fake_openai.Text("hello")
        names = [tool["function"]["name"] for tool in body.get("tools") or []]
        return fake_openai.ToolCall("bash", {"command": "echo hello", "description": "Say hello"},
                                    text="Let me run it.") if "bash" in names else fake_openai.Text("title")

    with fake_openai.FakeOpenAI(respond=respond) as endpoint:
        result = turn(endpoint, "Run `echo hello` in your shell and reply with only what it printed.")

    assert (result.error, result.tool_call_count, result.response) == (None, 1, "hello")
    assert any("Let me run it." in json.dumps(event) for event in result.trajectory), (
        f"OpenCode {VERSION} didn't print the model's words before its tool call")


@pytest.mark.parametrize("kind", ["midstream", "drop"])
def test_a_stream_the_endpoint_breaks_is_resumed_in_the_session_with_the_work_before_it(turn, kind):
    with fake_openai.FakeOpenAI(respond=_shell_then_answer) as endpoint:
        # The request after the shell's call, which holds its result, is the one broken off.
        endpoint.fail_next(fake_openai.Fault(kind), when=lambda body: bool(_tool_results(body)))
        result = turn(endpoint, "Run `echo hello` in your shell and tell me what it printed.")

    assert result.error is None, result.error
    assert (result.attempts, result.tool_call_count) == (2, 1)
    assert "the shell said: hello" in result.response
    resumed = [seen.body for seen in endpoint.completions() if seen.body.get("tools")][-1]
    assert "hello" in "".join(_tool_results(resumed)), f"OpenCode {VERSION} dropped the shell's result on resume"
    last = resumed["messages"][-1]
    assert last["role"] == "user" and "interrupted by a transient API error" in json.dumps(last["content"]), (
        f"OpenCode {VERSION} didn't send the resume prompt as the session's next user message")


def test_a_stream_broken_on_every_attempt_fails_the_turn_naming_its_attempts(turn):
    with fake_openai.FakeOpenAI(respond=_shell_then_answer) as endpoint:
        endpoint.fail_next(fake_openai.Fault("midstream"), times=3, when=lambda body: bool(body.get("tools")))
        result = turn(endpoint, "Say hi.")

    assert result.attempts == 3
    assert fake_openai.MIDSTREAM_ERROR in result.error and "on attempt 3 (attempt 1: " in result.error


def test_the_folder_its_bash_tool_names_is_the_one_it_makes_in_tmpdir(turn, opencode_bin, tmp_path):
    scratch = tmp_path / "version-check"
    scratch.mkdir()
    subprocess.run([str(opencode_bin), "--version"], env={**os.environ, "HOME": str(scratch), "TMPDIR": str(scratch)},
                   check=True, timeout=60, capture_output=True)
    assert (scratch / "opencode").is_dir(), f"OpenCode {VERSION} no longer makes $TMPDIR/opencode when it starts"

    with fake_openai.FakeOpenAI(respond=fake_openai.answer("done")) as endpoint:
        result = turn(endpoint, "Say done.")

    assert result.error is None, result.error
    bash = next(tool["function"] for seen in endpoint.completions() for tool in seen.body.get("tools") or []
                if tool["function"]["name"] == "bash")
    tmp = Path(os.environ["TMPDIR"]) / "opencode"
    assert f"`{tmp}`" in bash.get("description", ""), (
        f"OpenCode {VERSION}'s bash tool no longer tells the model to work in $TMPDIR/opencode")
