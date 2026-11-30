"""The OpenCode CLI the agent's package-lock.json pins, against the API its bridge calls each model on: a Claude model on
Anthropic's Messages API with adaptive thinking at the turn's effort, a GPT model on OpenAI's Responses API with the
turn's reasoning effort, any other on chat completions as before; a Claude model asked for 128,000 output tokens, or the
limit the endpoint's refusal names, as Claude Code asks, a GPT model for no cap, as Codex; a tool's call and result go
back to the model on each; and each step's counts, its cache and reasoning included, are those of the relay's record of
its call, by which the atif/1 copy joins them. Bumping the CLI runs this against the new version."""

import asyncio
import json
import os

import pytest

from tst.integration.agent.opencode_endpoints import MODELS, USAGE, calls, endpoint
from tst.unit.agents.opencode.agent import AGENT_DIR, opencode_api, opencode_atif, opencode_bridge

pytestmark = [pytest.mark.integration]

VERSION = json.loads((AGENT_DIR / "package.json").read_text())["dependencies"]["opencode-ai"]


@pytest.fixture
def cli(opencode_bin, tmp_path, monkeypatch):
    for name in ("HOME", "XDG_CONFIG_HOME", "XDG_CACHE_HOME"):
        monkeypatch.setenv(name, str(tmp_path / name.lower()))
    monkeypatch.setenv("PATH", f"{opencode_bin.parent}{os.pathsep}{os.environ['PATH']}")
    monkeypatch.setenv("LITELLM_API_KEY", "sk-fake")
    monkeypatch.delenv(opencode_bridge.OUTPUT_TOKEN_MAX_ENV, raising=False)
    monkeypatch.setattr(opencode_bridge, "SESSIONS_ROOT", str(tmp_path / "sessions"))
    opencode_api.LEARNED.clear()  # the bridge holds the same dict
    (tmp_path / "work").mkdir()

    def run(fake, prompt: str, **kwargs):
        monkeypatch.setenv("LITELLM_BASE_URL", fake.url)
        return asyncio.run(opencode_bridge.run_opencode(prompt, "ctx", timeout_s=300, workspace=str(tmp_path / "work"),
                                                        web_tools=True, **kwargs))

    return run


@pytest.mark.parametrize(("api", "path", "expected"), [
    ("responses", "/v1/responses", {"reasoning": {"effort": "max", "summary": "auto"}, "max_output_tokens": None,
                                    "store": False, "include": ["reasoning.encrypted_content"]}),
    ("messages", "/v1/messages", {"thinking": {"type": "adaptive", "display": "summarized"},
                                  "output_config": {"effort": "max"}, "max_tokens": 128_000}),
    ("chat", "/v1/chat/completions", {"reasoning_effort": "max", "max_tokens": 32_000}),
])
def test_each_model_is_called_on_its_api_at_the_turns_effort_and_output(api, path, expected, cli):
    """A Responses call keeps no state at the provider and carries its reasoning back encrypted, as Codex's do."""
    model = MODELS[api] if api != "chat" else "fireworks_ai/accounts/fireworks/models/kimi-k2"
    with endpoint(api) as fake:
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


# What each API returns of a model's reasoning: Claude's thinking with its signature, a GPT model's encrypted content.
REASONING = {"messages": {"thinking": ("Checking the command first.", "c2lnbmVkLXRoaW5raW5n")},
             "responses": {"reasoning": "gAAAAB-encrypted-reasoning"}}


def _sent_back(api: str, body: dict) -> list:
    """The reasoning a request sends back: Messages thinking blocks as (text, signature), Responses reasoning items'
    encrypted content."""
    if api == "messages":
        return [(block.get("thinking"), block.get("signature")) for message in body.get("messages") or []
                if message.get("role") == "assistant" and isinstance(message.get("content"), list)
                for block in message["content"] if block.get("type") == "thinking"]
    return [item.get("encrypted_content") for item in body.get("input") or [] if item.get("type") == "reasoning"]


@pytest.mark.parametrize("api", ["messages", "responses"])
def test_a_models_reasoning_goes_back_to_it_unchanged_in_the_next_request(api, cli):
    """What chat completions lose: Claude's signed thinking, and a GPT model's reasoning, which a Responses call that
    stores nothing at the provider carries back encrypted."""
    with endpoint(api, tool=("bash", {"command": "echo reasoned", "description": "Print a word"}),
                  **REASONING[api]) as fake:
        result = cli(fake, "Run the command.", model=MODELS[api], effort="high")

    assert not result.error, f"OpenCode {VERSION}: {result.error}"
    after_tool = [seen.body for seen in calls(fake) if "reasoned" in json.dumps(seen.body)]
    expected = list(REASONING[api].values())
    assert after_tool and _sent_back(api, after_tool[0]) == expected, (
        f"OpenCode {VERSION} sent back {[_sent_back(api, body) for body in after_tool]}, not {expected}")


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


def test_a_claude_model_refused_above_its_limit_is_asked_that_limit_from_then_on(cli):
    """As Claude Code does when an endpoint refuses its max_tokens; the CLI never sees the refusal. The CLI's Anthropic
    provider holds the models it knows, such as claude-haiku-4-5, to their limits itself; this is one it doesn't, as a
    gateway's own name for a model."""
    with endpoint("messages", output_limit=64_000) as fake:
        first = cli(fake, "Say done.", model="claude-gateway-small")
        second = cli(fake, "Say done again.", model="claude-gateway-small")

    assert not first.error and not second.error, f"OpenCode {VERSION}: {first.error or second.error}"
    asked = [seen.body["max_tokens"] for seen in calls(fake)]
    assert asked[:2] == [128_000, 64_000] and set(asked[2:]) == {64_000}, f"OpenCode {VERSION} asked {asked}"


def _asked(body: dict) -> tuple:
    """What a call asked of the model's thinking: its kind and budget, and its effort on either API."""
    thinking = body.get("thinking") or {}
    return (thinking.get("type"), thinking.get("budget_tokens"), (body.get("output_config") or {}).get("effort"),
            (body.get("reasoning") or {}).get("effort"))


@pytest.mark.parametrize(("api", "model", "effort", "takes", "sent"), [
    ("messages", "claude-legacy", "high", {"adaptive": False},
     [("adaptive", None, "high", None), ("enabled", 4096, None, None)]),
    ("messages", "claude-sonnet-4-6", "xhigh", {"efforts": ("low", "medium", "high", "max")},
     [("adaptive", None, "xhigh", None), ("adaptive", None, "high", None)]),
    ("messages", "claude-fable-5-2", "minimal", {}, [("adaptive", None, "low", None)]),
    ("responses", "gpt-5.5", "max", {"efforts": ("none", "low", "medium", "high", "xhigh")},
     [(None, None, None, "max"), (None, None, None, "xhigh")]),
])
def test_a_model_that_refuses_what_it_was_asked_is_asked_what_it_takes_from_then_on(api, model, effort, takes, sent,
                                                                                    cli):
    """What LiteLLM's chat completions translated for each model: a Claude model without adaptive thinking thinks
    within a budget, and an effort level a model doesn't take is the nearest it takes at or below it."""
    with endpoint(api, **takes) as fake:
        first = cli(fake, "Say done.", model=model, effort=effort)
        second = cli(fake, "Say done again.", model=model, effort=effort)

    assert not first.error and not second.error, f"OpenCode {VERSION}: {first.error or second.error}"
    asked = [_asked(seen.body) for seen in calls(fake)]
    assert asked[:len(sent)] == sent and set(asked[len(sent) - 1:]) == {sent[-1]}, f"OpenCode {VERSION} asked {asked}"


def test_a_claude_call_carries_the_betas_opencodes_own_anthropic_provider_sends(cli):
    with endpoint("messages", tool=("bash", {"command": "echo betas", "description": "Print a word"})) as fake:
        result = cli(fake, "Run the command.", model=MODELS["messages"], effort="high")

    assert not result.error, f"OpenCode {VERSION}: {result.error}"
    betas = [set(seen.headers.get("anthropic-beta", "").split(",")) for seen in calls(fake)]
    assert betas and all({"interleaved-thinking-2025-05-14", "fine-grained-tool-streaming-2025-05-14"} <= sent
                         for sent in betas), betas


def test_what_a_refusal_changed_is_on_each_calls_record_and_the_turns_usage(cli):
    """So a run can tell its model was asked less than the task asked."""
    records: list[dict] = []
    with endpoint("messages", efforts=("low", "medium", "high", "max")) as fake:
        result = cli(fake, "Say done.", model="claude-sonnet-4-6", effort="xhigh",
                     aux_callback=lambda kind, record: records.append(record) if kind == "calls" else None)

    assert not result.error, f"OpenCode {VERSION}: {result.error}"
    assert {record["sent"].get("effort") for record in records} == {"high"}, records
    assert result.usage.provider_details["adapted"] == {"efforts": ["high", "low", "max", "medium"]}
