"""The OpenCode CLI the agent's package-lock.json pins, against how its bridge sets a turn's compaction window: with a
context_window, the CLI compacts the session once its last call's prompt nears the window, 20,000 tokens short of it,
and goes on, the summary it writes never the turn's answer; without one, it never compacts; and a window no compaction
can get under stops the turn at once instead of compacting on every step. Bumping the CLI runs this against the new
version, so a version that moves the threshold, refuses the limit the bridge writes, or marks its compactions
otherwise, fails here."""

import asyncio
import json
import os

import pytest

from tst.unit.agents.opencode.agent import AGENT_DIR, opencode_bridge
from tst.util import fake_openai

pytestmark = [pytest.mark.integration]

VERSION = json.loads((AGENT_DIR / "package.json").read_text())["dependencies"]["opencode-ai"]
WINDOW = 50_000
SUMMARY_PROMPT = "anchored summary"
SUMMARY = "SUMMARY-OF-THE-SESSION"


def _asks_for_summary(body: dict) -> bool:
    return SUMMARY_PROMPT in json.dumps(body.get("messages", [])[-1:])


def _summaries(endpoint: fake_openai.FakeOpenAI) -> int:
    return sum(_asks_for_summary(seen.body) for seen in endpoint.completions())


def _respond(body: dict) -> fake_openai.Text:
    return fake_openai.Text(SUMMARY if _asks_for_summary(body) else "done")


@pytest.fixture
def cli_env(opencode_bin, tmp_path, monkeypatch):
    for name in ("HOME", "XDG_CONFIG_HOME", "XDG_CACHE_HOME"):
        monkeypatch.setenv(name, str(tmp_path / name.lower()))
    monkeypatch.setenv("PATH", f"{opencode_bin.parent}{os.pathsep}{os.environ['PATH']}")
    monkeypatch.setenv("LITELLM_API_KEY", "sk-fake")
    monkeypatch.delenv(opencode_bridge.OUTPUT_TOKEN_MAX_ENV, raising=False)
    monkeypatch.setattr(opencode_bridge, "SESSIONS_ROOT", str(tmp_path / "sessions"))
    (tmp_path / "work").mkdir()
    return tmp_path / "work"


def _run(workspace, window: int | None, usage, monkeypatch) -> tuple[opencode_bridge.OpencodeResult,
                                                                       fake_openai.FakeOpenAI]:
    with fake_openai.FakeOpenAI(respond=_respond, usage=usage) as endpoint:
        monkeypatch.setenv("LITELLM_BASE_URL", endpoint.url)
        result = asyncio.run(opencode_bridge.run_opencode("Say done.", "ctx", model="m", timeout_s=120,
                                                          workspace=str(workspace), web_tools=True,
                                                          context_window=window))
    return result, endpoint


@pytest.mark.parametrize(("window", "prompt_tokens", "summaries"), [
    (WINDOW, WINDOW - 19_000, 1), (WINDOW, WINDOW - 21_000, 0), (None, WINDOW * 10, 0)])
def test_a_session_compacts_only_once_it_nears_its_window(window, prompt_tokens, summaries, cli_env, monkeypatch):
    agent_calls = 0

    def usage(body: dict) -> dict:
        """Only the first agent call is large: a summary that reported a full window would compact again forever."""
        nonlocal agent_calls
        agent_calls += bool(body.get("tools"))
        tokens = prompt_tokens if body.get("tools") and agent_calls == 1 else 100
        return {"prompt_tokens": tokens, "completion_tokens": 10, "total_tokens": tokens + 10}

    result, endpoint = _run(cli_env, window, usage, monkeypatch)

    assert not result.error, f"OpenCode {VERSION}: {result.error}"
    assert result.response == "done", f"OpenCode {VERSION}'s compaction reached the answer: {result.response!r}"
    assert _summaries(endpoint) == summaries, (
        f"OpenCode {VERSION} compacted {_summaries(endpoint)} times at {prompt_tokens} tokens of a {window} window")
    assert all(seen.body.get("max_tokens") == 32000 for seen in endpoint.completions()), (
        f"OpenCode {VERSION} changed the output cap under a context_window")


def test_a_window_no_compaction_can_get_under_stops_the_turn(cli_env, monkeypatch):
    result, endpoint = _run(cli_env, 20_500, lambda body: {"prompt_tokens": 600, "completion_tokens": 10,
                                                           "total_tokens": 610}, monkeypatch)

    assert result.error_code == "context_window_too_small", f"OpenCode {VERSION}: {result.error}"
    # The CLI asks for its next summary as the step that shows the loop ends, before the bridge can stop it.
    assert _summaries(endpoint) <= 2, f"OpenCode {VERSION} compacted {_summaries(endpoint)} times before it stopped"
