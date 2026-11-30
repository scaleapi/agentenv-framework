"""The OpenCode CLI the agent's package-lock.json pins, against the API its bridge calls each model on: a Claude model on
Anthropic's Messages API with adaptive thinking at the turn's effort, a GPT model on OpenAI's Responses API with the
turn's reasoning effort, any other on chat completions as before, each request allowed the model's output limit as the
endpoint gives it; a tool's call and result go back to the model on each; and each step's counts, its cache and
reasoning included, are those of the relay's record of its call, by which the atif/1 copy joins them. Bumping the CLI
runs this against the new version."""

import asyncio
import json
import os

import pytest

from tst.integration.agent.opencode_endpoints import MODELS, USAGE, calls, endpoint
from tst.unit.agents.opencode.agent import AGENT_DIR, opencode_atif, opencode_bridge

pytestmark = [pytest.mark.integration]

VERSION = json.loads((AGENT_DIR / "package.json").read_text())["dependencies"]["opencode-ai"]
LIMIT = 128_000


@pytest.fixture
def cli(opencode_bin, tmp_path, monkeypatch):
    for name in ("HOME", "XDG_CONFIG_HOME", "XDG_CACHE_HOME"):
        monkeypatch.setenv(name, str(tmp_path / name.lower()))
    monkeypatch.setenv("PATH", f"{opencode_bin.parent}{os.pathsep}{os.environ['PATH']}")
    monkeypatch.setenv("LITELLM_API_KEY", "sk-fake")
    monkeypatch.delenv(opencode_bridge.OUTPUT_TOKEN_MAX_ENV, raising=False)
    monkeypatch.setattr(opencode_bridge, "SESSIONS_ROOT", str(tmp_path / "sessions"))
    monkeypatch.setattr(opencode_bridge, "_OUTPUT_LIMITS", {})
    (tmp_path / "work").mkdir()

    def run(fake, prompt: str, **kwargs):
        monkeypatch.setenv("LITELLM_BASE_URL", fake.url)
        return asyncio.run(opencode_bridge.run_opencode(prompt, "ctx", timeout_s=300, workspace=str(tmp_path / "work"),
                                                        web_tools=True, **kwargs))

    return run


@pytest.mark.parametrize(("api", "path", "expected"), [
    ("responses", "/v1/responses", {"reasoning": {"effort": "max"}, "max_output_tokens": LIMIT, "store": False,
                                    "include": ["reasoning.encrypted_content"]}),
    ("messages", "/v1/messages", {"thinking": {"type": "adaptive"}, "output_config": {"effort": "max"},
                                  "max_tokens": LIMIT}),
    ("chat", "/v1/chat/completions", {"reasoning_effort": "max", "max_tokens": LIMIT}),
])
def test_each_model_is_called_on_its_api_at_the_turns_effort_and_its_output_limit(api, path, expected, cli):
    """A Responses call keeps no state at the provider and carries its reasoning back encrypted, as Codex's do."""
    model = MODELS[api] if api != "chat" else "fireworks_ai/accounts/fireworks/models/kimi-k2"
    with endpoint(api, limit=LIMIT) as fake:
        result = cli(fake, "Say done.", model=model, effort="max")

    assert not result.error, f"OpenCode {VERSION}: {result.error}"
    main = [seen for seen in calls(fake) if seen.body.get("tools")]  # the session title's call offers none
    assert main and main[0].path == path, f"OpenCode {VERSION} called {[seen.path for seen in fake.seen]}"
    sent = {key: main[0].body.get(key) for key in expected}
    assert sent == expected, f"OpenCode {VERSION} sent {json.dumps(main[0].body)[:2000]}"


@pytest.mark.parametrize("api", ["responses", "messages"])
def test_a_tools_call_and_result_go_back_to_the_model(api, cli):
    with endpoint(api, tool=("bash", {"command": "echo native-api-ok", "description": "Print a word"})) as fake:
        result = cli(fake, "Run the command.", model=MODELS[api])

    assert not result.error, f"OpenCode {VERSION}: {result.error}"
    assert any("native-api-ok" in text for text in fake.tool_results()), (
        f"OpenCode {VERSION} sent {[json.dumps(seen.body)[-600:] for seen in calls(fake)]}")
    assert "native-api-ok" in result.response


@pytest.mark.parametrize("api", ["responses", "messages", "chat"])
def test_each_steps_counts_are_its_calls_as_the_relay_counts_them(api, cli):
    """The counts the atif/1 copy joins a step to its call by: input with the cache, output with the reasoning, and
    the cache read (``opencode_atif._same``)."""
    records: list[dict] = []
    tool = ("bash", {"command": "echo counted", "description": "Print a word"})
    with endpoint(api, tool=tool, usage=USAGE[api]) as fake:
        result = cli(fake, "Run the command.", model=MODELS[api],
                     aux_callback=lambda kind, record: records.append(record) if kind == "calls" else None)

    assert not result.error, f"OpenCode {VERSION}: {result.error}"
    joined = ("input_tokens", "output_tokens", "cache_read_tokens")
    relayed = [{name: opencode_atif._usage(record.get("usage")).get(name) for name in joined} for record in records]
    steps = [{name: opencode_atif._native_usage(event["part"]["tokens"]).get(name) for name in joined}
             for event in result.trajectory if event.get("type") == "step_finish"]
    assert len(steps) == 2 and all(step in relayed for step in steps), (
        f"OpenCode {VERSION} counted its steps {steps}, the relay their calls {relayed}")
    assert steps[0] == {"input_tokens": 1000, "output_tokens": 300, "cache_read_tokens": 400}
