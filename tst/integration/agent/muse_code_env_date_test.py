"""The Muse Code CLI the agent's Dockerfile pins, against what its bridge relies on to tell the model the env's date
while the CLI runs on real time: every place the CLI writes its date into a model call is one the turn's relay
rewrites, so the model is sent the env's date and no copy of the machine's, whether the turn starts a session or
resumes one. Bumping the CLI runs this against the new version, so a version that moves or adds a date fails here."""

import asyncio
import json
import time

import pytest

from tst.unit.agents.muse_code.agent import muse_bridge, muse_date
from tst.util import fake_responses
from tst.util.fake_openai import Text, ToolCall

pytestmark = [pytest.mark.integration]

ENV_DAY = "1950/01/01"
_DAY_S = 86400
# Meta's catalog entry for the model, as the endpoint serves it at its root.
CATALOG = {"object": "list", "data": [{"id": "muse-spark-1.3", "object": "model", "owned_by": "meta", "metadata": {
    "muse-code": {"name": "muse-spark-1.3", "family": "avocado", "is_hidden": False, "attachment": True,
                  "reasoning": True, "temperature": False, "tool_call": True,
                  "modalities": {"input": ["text", "image", "video"], "output": ["text"]},
                  "limit": {"context": 1007997, "output": 128000},
                  "options": {"reasoningEffort": "high", "forceReasoning": True,
                              "include": ["reasoning.encrypted_content"]},
                  "variants": {level: {"reasoningEffort": level}
                               for level in ("minimal", "low", "medium", "high", "xhigh", "max")},
                  "cost": {"currency": "USD", "input": "1.25", "output": "4.25", "cached": "0.15"}}}}]}


def _machine_dates() -> set[str]:
    """This machine's date for yesterday, today and tomorrow, as the CLI might write one (``%Y/%m/%d`` and
    ``%Y-%m-%d``, in this zone and in UTC), so a turn across midnight is still caught."""
    return {time.strftime(form, read(time.time() + offset)) for form in ("%Y/%m/%d", "%Y-%m-%d")
            for offset in (-_DAY_S, 0, _DAY_S) for read in (time.localtime, time.gmtime)}


def _texts(body: dict) -> list[str]:
    texts = [body["instructions"]] if isinstance(body.get("instructions"), str) else []
    for item in body.get("input") or []:
        if isinstance(item, dict) and item.get("type", "message") == "message":
            content = item.get("content")
            parts = content if isinstance(content, list) else [{"text": content}]
            texts += [part["text"] for part in parts if isinstance(part, dict) and isinstance(part.get("text"), str)]
    return texts


def bash_then_answer(command: str) -> fake_responses.Responder:
    """Run ``command`` with the CLI's shell, then answer with its output; a call that offers no shell, a reminder
    agent's, is answered with text."""
    def respond(body: dict) -> Text | ToolCall:
        if (result := fake_responses.tool_output(body)) is not None:
            return Text(f"the shell said: {result}")
        offered = {f"{spec.get('name')}.{tool.get('name')}" for spec in body.get("tools") or []
                   if isinstance(spec, dict) for tool in spec.get("tools") or [] if isinstance(tool, dict)}
        return ToolCall("muse.bash", {"command": command, "description": "Run it"}) if "muse.bash" in offered \
            else Text("ok")
    return respond


def test_a_turn_on_an_armed_clock_tells_the_model_the_env_date_and_no_other(muse_bin, tmp_path, monkeypatch):
    async def env_today() -> str:
        return ENV_DAY

    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    monkeypatch.setenv("PATH", f"{muse_bin.parent}:{muse_bridge.os.environ['PATH']}")
    monkeypatch.setenv("LITELLM_API_KEY", "sk-fake")
    monkeypatch.setattr(muse_bridge, "CONTEXTS_ROOT", str(tmp_path / "contexts"))
    monkeypatch.setattr(muse_bridge, "_catalog", None)
    monkeypatch.setattr(muse_date, "clock_armed", lambda: True)
    monkeypatch.setattr(muse_date, "_env_today", env_today)
    work = tmp_path / "work"
    work.mkdir()

    with fake_responses.FakeResponses(respond=bash_then_answer("echo hello"), pages={"/muse-code/models": CATALOG}) as endpoint:
        monkeypatch.setenv("LITELLM_BASE_URL", f"{endpoint.url}/v1")
        first = asyncio.run(muse_bridge.run_muse("Run echo hello.", "ctx", session_id="7d1c2b9e-5a4f-4e0b-9d6c-1f2e3d4c5b6a",
                                                 model="meta_ai/muse-spark-1.3", timeout_s=300, workspace=str(work)))
        assert not first.error and first.session_id, (first.error, first.trajectory[-3:])
        second = asyncio.run(muse_bridge.run_muse("Again.", "ctx", session_id=first.session_id,
                                                  model="meta_ai/muse-spark-1.3", timeout_s=300, workspace=str(work)))

    assert not second.error, (second.error, second.trajectory[-3:])
    sent = [seen.body for seen in endpoint.calls()]
    assert len(sent) >= 3 and any("hello" in result for result in endpoint.tool_results()), endpoint.tool_results()
    assert {body.get("model") for body in sent} == {"meta_ai/muse-spark-1.3"}
    assert first.usage.models[0].model == "meta_ai/muse-spark-1.3" and first.usage.cost_usd is not None
    dated = [text for body in sent for text in _texts(body) if "Current session log:" in text]
    assert dated and all(f"/sessions/{ENV_DAY}/" in text for text in dated), (
        f"Muse Code {muse_bridge.TOOLS_CLI_VERSION} no longer names its session log where muse_date finds it")
    machine = _machine_dates()
    for body in sent:
        found = [date for date in machine if date in json.dumps(body)]
        assert not found, (f"Muse Code {muse_bridge.TOOLS_CLI_VERSION} wrote this machine's date {found} where the "
                           "relay doesn't rewrite it")
