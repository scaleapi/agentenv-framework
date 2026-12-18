"""The Grok Build CLI the agent's Dockerfile pins, against what its bridge relies on to tell the model the env's date
while the CLI runs on real time: every place the CLI writes its date into a model call is one the turn's relay
rewrites, so the model is sent the env's date and no copy of the machine's, whether the turn starts a session or
resumes one. Bumping the CLI runs this against the new version, so a version that moves or adds a date fails here."""

import asyncio
import json
import time

import pytest

from tst.unit.agents.grok_build.agent import grok_bridge, grok_date
from tst.util import fake_responses

pytestmark = [pytest.mark.integration]

ENV_TODAY = "1950-01-01"
_DAY_S = 86400


def _machine_dates() -> set[str]:
    """This machine's date for yesterday, today and tomorrow, as the CLI writes one (``%Y-%m-%d``, in this zone and in
    UTC), so a turn across midnight is still caught."""
    return {time.strftime("%Y-%m-%d", read(time.time() + offset))
            for offset in (-_DAY_S, 0, _DAY_S) for read in (time.localtime, time.gmtime)}


def _texts(body: dict) -> list[str]:
    texts = [body["instructions"]] if isinstance(body.get("instructions"), str) else []
    for item in body.get("input") or []:
        if isinstance(item, dict) and item.get("type", "message") == "message":
            content = item.get("content")
            parts = content if isinstance(content, list) else [{"text": content}]
            texts += [part["text"] for part in parts if isinstance(part, dict) and isinstance(part.get("text"), str)]
    return texts


def test_a_turn_on_an_armed_clock_tells_the_model_the_env_date_and_no_other(grok_bin, tmp_path, monkeypatch):
    async def env_today() -> str:
        return ENV_TODAY

    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    monkeypatch.setenv("PATH", f"{grok_bin.parent}:{grok_bridge.os.environ['PATH']}")
    monkeypatch.setenv("LITELLM_API_KEY", "sk-fake")
    monkeypatch.setattr(grok_bridge, "CONTEXTS_ROOT", str(tmp_path / "contexts"))
    monkeypatch.setattr(grok_date, "clock_armed", lambda: True)
    monkeypatch.setattr(grok_date, "_env_today", env_today)
    work = tmp_path / "work"
    work.mkdir()

    respond = fake_responses.tool_then_answer("run_terminal_command", {"command": "echo hello", "description": "Echo"},
                                              prefix="the shell said: ")
    with fake_responses.FakeResponses(respond=respond) as endpoint:
        monkeypatch.setenv("LITELLM_BASE_URL", endpoint.url)
        first = asyncio.run(grok_bridge.run_grok("Run echo hello.", "ctx", session_id="7d1c2b9e-5a4f-4e0b-9d6c-1f2e3d4c5b6a",
                                                 model="xai/grok-4.6", timeout_s=300, workspace=str(work)))
        assert not first.error and first.session_id, (first.error, first.trajectory[-3:])
        second = asyncio.run(grok_bridge.run_grok("Again.", "ctx", session_id=first.session_id, model="xai/grok-4.6",
                                                  timeout_s=300, workspace=str(work)))

    assert not second.error, (second.error, second.trajectory[-3:])
    sent = [seen.body for seen in endpoint.calls()]
    assert len(sent) >= 3 and any("hello" in result for result in endpoint.tool_results()), endpoint.tool_results()
    dated = [text for body in sent for text in _texts(body) if "Today's date:" in text]
    assert dated and all(f"Today's date: {ENV_TODAY}\n" in text for text in dated), (
        f"Grok Build {grok_bridge.TOOLS_CLI_VERSION} no longer writes its date where grok_date finds it: {dated}")
    assert all(text.lstrip().startswith("<user_info>") for text in dated), (
        f"Grok Build {grok_bridge.TOOLS_CLI_VERSION} no longer opens a message with its <user_info> block")
    machine = _machine_dates()
    for body in sent:
        found = [date for date in machine if date in json.dumps(body)]
        assert not found, (f"Grok Build {grok_bridge.TOOLS_CLI_VERSION} wrote this machine's date {found} where the "
                           "relay doesn't rewrite it")
