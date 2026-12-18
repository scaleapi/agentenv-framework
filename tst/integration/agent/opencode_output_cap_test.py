"""The OpenCode CLI the agent's package-lock.json pins, against how its bridge sets a turn's output cap: the CLI takes
the config the bridge writes, and every model request it sends asks for the cap the turn was given, raised or lowered,
or the CLI's own 32,000 when none. Bumping the CLI runs this against the new version, so a version that renames
OPENCODE_EXPERIMENTAL_OUTPUT_TOKEN_MAX, or refuses the config, fails here."""

import asyncio
import json
import os

import pytest

from tst.unit.agents.opencode.agent import AGENT_DIR, opencode_bridge
from tst.util import fake_openai

pytestmark = [pytest.mark.integration]

VERSION = json.loads((AGENT_DIR / "package.json").read_text())["dependencies"]["opencode-ai"]


@pytest.mark.parametrize(("max_output_tokens", "sent"), [(None, 32000), (64000, 64000), (1000, 1000)])
def test_every_request_of_a_turn_asks_for_its_output_cap(max_output_tokens, sent, opencode_bin, tmp_path, monkeypatch):
    for name in ("HOME", "XDG_CONFIG_HOME", "XDG_CACHE_HOME"):
        monkeypatch.setenv(name, str(tmp_path / name.lower()))
    monkeypatch.setenv("PATH", f"{opencode_bin.parent}{os.pathsep}{os.environ['PATH']}")
    monkeypatch.setenv("LITELLM_API_KEY", "sk-fake")
    monkeypatch.delenv(opencode_bridge.OUTPUT_TOKEN_MAX_ENV, raising=False)
    monkeypatch.setattr(opencode_bridge, "SESSIONS_ROOT", str(tmp_path / "sessions"))
    (tmp_path / "work").mkdir()

    with fake_openai.FakeOpenAI(respond=fake_openai.answer("done")) as endpoint:
        monkeypatch.setenv("LITELLM_BASE_URL", endpoint.url)
        result = asyncio.run(opencode_bridge.run_opencode("Say done.", "ctx", model="m", timeout_s=300,
                                                          workspace=str(tmp_path / "work"), web_tools=True,
                                                          max_output_tokens=max_output_tokens))

    assert not result.error, f"OpenCode {VERSION}: {result.error}"
    caps = [seen.body.get("max_tokens") for seen in endpoint.completions()]
    assert caps and all(cap == sent for cap in caps), (
        f"OpenCode {VERSION} asked for {caps} output tokens, not the turn's {sent}")
