"""The per-turn OPENCODE_CONFIG_CONTENT (_build_config) and what reaches the CLI.

Each model is called on its vendor's API (``model_api``): a Claude model on the Messages API with adaptive thinking at
the turn's effort, a GPT model on the Responses API with its reasoning effort, any other on chat completions, where:

* `additional_drop_params: ["tool_choice"]` must be present on every model entry: some LiteLLM adapters
  (fireworks_ai, e.g. kimi-k3) hard-reject `tool_choice` (400 UnsupportedParamsError) instead of dropping it, and
  opencode always sends its tool set. Unknown snake_case option keys pass through @ai-sdk/openai-compatible into the
  request body verbatim, which is what makes this work.
* `reasoningEffort` (camelCase, the spelling the provider maps to the wire `reasoning_effort` param) merges alongside
  it when an effort is set.
"""
import asyncio
import json
from contextlib import asynccontextmanager
from pathlib import Path

import pytest

from tst.unit.agents.opencode.agent import a2a_server, model_relay, opencode_api, opencode_bridge
from tst.unit.agents.opencode.fake_cli import FakeCLI

_build_config = opencode_bridge._build_config
MODEL = "fireworks_ai/kimi-k3"
_STOP = {"type": "step_finish", "sessionID": "ses_1", "part": {"type": "step-finish", "reason": "stop"}}


def _model_entry(config: dict, model: str = MODEL) -> dict:
    return config["provider"]["litellm"]["models"][model]


@pytest.mark.parametrize(("model", "api"), [
    ("claude-fable-5-2", "messages"), ("anthropic/claude-sonnet-5-5", "messages"),
    ("bedrock/us.anthropic.claude-opus-5-5", "messages"), ("gpt-6.2-astra", "responses"),
    ("openai/gpt-5.5", "responses"), ("azure/gpt-6-sol", "responses"), ("gpt-oss-120b", "chat"),
    ("fireworks_ai/accounts/fireworks/models/gpt-oss-120b", "chat"), ("openrouter/openai/gpt-5.5", "chat"),
    (MODEL, "chat"), ("gemini/gemini-3-pro", "chat"), ("m", "chat"),
])
def test_each_model_is_called_on_its_vendors_api(model, api):
    assert opencode_bridge.model_api(model) == api


@pytest.mark.parametrize(("model", "npm", "options"), [
    ("claude-fable-5-2", "@ai-sdk/anthropic", {"thinking": {"type": "adaptive", "display": "summarized"},
                                                "effort": "max"}),
    ("gpt-6.2-astra", "@ai-sdk/openai", {"reasoningEffort": "max", "reasoningSummary": "auto"}),
    (MODEL, "@ai-sdk/openai-compatible", {"additional_drop_params": ["tool_choice"], "reasoningEffort": "max"}),
])
def test_each_api_has_its_provider_and_the_effort_as_that_provider_takes_it(model, npm, options):
    config = _build_config(model, None, {}, None, effort="max", web_tools=True)

    assert config["provider"]["litellm"]["npm"] == npm
    assert _model_entry(config, model)["options"] == options


@pytest.mark.parametrize(("model", "api", "npm"), [
    ("my-gateway-alias", "messages", "@ai-sdk/anthropic"), ("o4-mini", "responses", "@ai-sdk/openai"),
    ("claude-fable-5-2", "chat", "@ai-sdk/openai-compatible"),
])
def test_a_configured_api_overrides_the_one_the_models_name_picks(monkeypatch, spawned, model, api, npm):
    """For a model whose name doesn't say its family, such as a gateway's own alias."""
    asyncio.run(opencode_bridge.run_opencode(prompt="go", context_id="ctx", model=model, api=api, web_tools=True))

    ((_argv, env),) = spawned
    assert json.loads(env["OPENCODE_CONFIG_CONTENT"])["provider"]["litellm"]["npm"] == npm
    assert ("OPENCODE_EXPERIMENTAL_OUTPUT_TOKEN_MAX" in env) == (api == "messages")
    assert a2a_server.OpenCodeConfig(api=api).api == api


@pytest.mark.parametrize("model", ["claude-fable-5-2", "gpt-6.2-astra"])
def test_a_turn_with_no_effort_sends_no_thinking_or_reasoning_effort(model):
    assert _model_entry(_build_config(model, None, {}, None, web_tools=True), model)["options"] == {}


@pytest.mark.parametrize(("model", "betas"), [("claude-fable-5-2", opencode_api.ANTHROPIC_BETAS), ("gpt-6.2-astra", None)])
def test_a_claude_model_gets_the_betas_opencodes_own_anthropic_provider_sends(model, betas):
    headers = _build_config(model, None, {"x-route": "eu"}, None, web_tools=True)["provider"]["litellm"]["options"]["headers"]

    assert headers.get("anthropic-beta") == betas and headers["x-route"] == "eu"


def test_betas_the_endpoints_model_headers_name_win():
    config = _build_config("claude-fable-5-2", None, {"anthropic-beta": "mine"}, None, web_tools=True)

    assert config["provider"]["litellm"]["options"]["headers"]["anthropic-beta"] == "mine"


def test_a_turns_usage_says_what_its_models_refusals_taught(monkeypatch, spawned):
    learned = {"claude-haiku-4-5": opencode_api.Learned(budget_thinking=True)}
    monkeypatch.setattr(opencode_api, "LEARNED", learned)
    monkeypatch.setattr(opencode_bridge, "LEARNED", learned)

    result = asyncio.run(opencode_bridge.run_opencode(prompt="go", context_id="ctx", model="claude-haiku-4-5",
                                                      web_tools=True))

    assert result.usage.provider_details["adapted"] == {"budget_thinking": True}


def test_tool_choice_always_dropped():
    config = _build_config(MODEL, None, {}, None, web_tools=True)
    options = _model_entry(config)["options"]
    assert options["additional_drop_params"] == ["tool_choice"]


def test_effort_merges_with_drop_params():
    config = _build_config(MODEL, None, {}, None, effort="medium", web_tools=True)
    options = _model_entry(config)["options"]
    assert options["additional_drop_params"] == ["tool_choice"]
    assert options["reasoningEffort"] == "medium"


def test_no_effort_omits_reasoning_key():
    config = _build_config(MODEL, None, {}, None, web_tools=True)
    options = _model_entry(config)["options"]
    assert "reasoningEffort" not in options


def test_model_reference_and_provider_untouched():
    config = _build_config(MODEL, None, {"x-litellm-tags": "taskId:t1"}, None, web_tools=True)
    assert config["model"] == f"litellm/{MODEL}"
    assert config["provider"]["litellm"]["options"]["headers"]["x-litellm-tags"] == "taskId:t1"
    # The headless permission contract must survive options changes.
    assert config["permission"] == {"*": "allow", "question": "deny"}


@pytest.mark.parametrize("base, expected", [
    ("https://gateway.example", "https://gateway.example/v1"),
    ("https://gateway.example/", "https://gateway.example/v1"),
    ("https://gateway.example/v1", "https://gateway.example/v1"),
])
def test_the_endpoint_is_the_configured_base_urls_v1(base, expected):
    config = _build_config(MODEL, None, {}, None, environ={"LITELLM_BASE_URL": base}, web_tools=True)

    assert config["provider"]["litellm"]["options"]["baseURL"] == expected
    assert config["provider"]["litellm"]["options"]["apiKey"] == "{env:LITELLM_API_KEY}"


def test_the_endpoints_model_headers_go_under_the_runs_attribution_in_any_case():
    environ = {"LITELLM_EXTRA_HEADERS": json.dumps(
        {"X-Route": "eu", "X-LiteLLM-Customer-Id": "spoofed", "X-LiteLLM-Tags": "useCase:evals,taskId:own"})}

    headers = opencode_bridge.provider_headers(
        environ, {"x-litellm-customer-id": "p-1", "x-litellm-tags": "projectId:p-1,taskId:t-1"})

    assert headers == {"x-route": "eu", "x-litellm-customer-id": "p-1",
                       "x-litellm-tags": "useCase:evals,taskId:own,projectId:p-1"}


@pytest.mark.parametrize("raw", ["not json", '["x-route", "eu"]'])
def test_model_headers_that_are_not_a_json_object_are_ignored(raw):
    assert opencode_bridge.provider_headers({"LITELLM_EXTRA_HEADERS": raw}, {}) == {}


def test_the_runs_role_replaces_the_role_a_server_is_registered_with_in_any_case():
    servers = {"env": {"url": "https://mcp.example/mcp", "headers": {"agentenv-role": "registered", "X-Key": "k"}},
               "peer_agents": {"url": "http://127.0.0.1:8000/ext/peer-agents/mcp", "headers": None}}

    with_role = _build_config(MODEL, servers, {}, "solver", web_tools=True)["mcp"]
    without_role = _build_config(MODEL, servers, {}, None, web_tools=True)["mcp"]

    assert with_role == {
        "env": {"type": "remote", "url": "https://mcp.example/mcp", "enabled": True,
                "headers": {"X-Key": "k", "AgentEnv-Role": "solver"}},
        "peer_agents": {"type": "remote", "url": "http://127.0.0.1:8000/ext/peer-agents/mcp", "enabled": True,
                        "headers": {"AgentEnv-Role": "solver"}},
    }
    assert without_role["env"]["headers"] == {"agentenv-role": "registered", "X-Key": "k"}
    assert "headers" not in without_role["peer_agents"]


class _Spawns(list):
    """Each spawn's argv and environment; ``clis`` has the CLI that answered each, with what it read on stdin."""

    def __init__(self) -> None:
        super().__init__()
        self.clis: list[FakeCLI] = []


@pytest.fixture
def spawned(monkeypatch):
    """Every spawn's argv and environment, each answered by a CLI that finishes its turn."""
    calls = _Spawns()

    async def _exec(*cmd, **kwargs):
        calls.append((list(cmd), kwargs["env"]))
        calls.clis.append(FakeCLI(json.dumps(_STOP).encode() + b"\n"))
        return calls.clis[-1]

    monkeypatch.setattr(asyncio, "create_subprocess_exec", _exec)
    monkeypatch.setattr(opencode_bridge, "_context_xdg", lambda _context: {"XDG_DATA_HOME": "/ctx/share"})
    return calls


def test_a_turn_runs_in_its_workspace_with_tls_checks_on(monkeypatch, spawned):
    monkeypatch.setenv("LITELLM_BASE_URL", "https://gateway.example")
    monkeypatch.setenv("LITELLM_EXTRA_HEADERS", json.dumps({"x-route": "eu"}))
    monkeypatch.delenv("NODE_TLS_REJECT_UNAUTHORIZED", raising=False)

    asyncio.run(opencode_bridge.run_opencode(
        prompt="go", context_id="ctx", session_id="ses_0", model="m", project_id="p-1", task_id="t-1",
        attachment_paths=["/w/a.png"], workspace="/w", web_tools=True))

    ((argv, env),) = spawned
    assert argv == ["opencode", "run", "--format", "json", "--model", "litellm/m", "--dir", "/w", "-s", "ses_0",
                    "--file", "/w/a.png"]
    assert "NODE_TLS_REJECT_UNAUTHORIZED" not in env and env["XDG_DATA_HOME"] == "/ctx/share"
    options = json.loads(env["OPENCODE_CONFIG_CONTENT"])["provider"]["litellm"]["options"]
    assert options["baseURL"] == "https://gateway.example/v1"
    assert options["headers"] == {"x-route": "eu", "x-litellm-customer-id": "p-1",
                                  "x-litellm-tags": "projectId:p-1,taskId:t-1"}
    assert opencode_bridge.get_last_attribution_snapshot()["project_id"] == "p-1"


def test_a_turn_with_no_model_of_its_own_runs_the_default(monkeypatch, spawned):
    monkeypatch.setattr(opencode_bridge, "DEFAULT_MODEL", "provider/fallback")

    asyncio.run(opencode_bridge.run_opencode(prompt="go", context_id="ctx", web_tools=True))

    ((argv, env),) = spawned
    assert argv[argv.index("--model") + 1] == "litellm/provider/fallback"
    assert json.loads(env["OPENCODE_CONFIG_CONTENT"])["model"] == "litellm/provider/fallback"


def test_the_system_prompt_reaches_the_model_as_instructions_and_the_output_format_follows_the_message(spawned):
    """Prepended to the message, a system prompt read as the user's own words, which a model can refuse as an
    injection."""
    schema = {"type": "object"}

    asyncio.run(opencode_bridge.run_opencode(
        prompt="go", context_id="ctx", system_prompt="be brief",
        output_format={"type": "json_schema", "schema": schema}, web_tools=True))

    ((argv, env),) = spawned
    assert spawned.clis[0].stdin.data == (b'go\n\nReturn only a JSON object matching this schema, with no Markdown or '
                                          b'surrounding text: {"type":"object"}')
    (instructions,) = json.loads(env["OPENCODE_CONFIG_CONTENT"])["instructions"]
    assert Path(instructions) == opencode_bridge.context_data_dir("ctx") / "system-prompt.md"
    assert Path(instructions).read_text() == "be brief"


@pytest.mark.parametrize("armed", [False, True])
def test_on_an_armed_clock_only_the_endpoint_the_relay_dates_is_enabled(monkeypatch, spawned, armed):
    """A provider a project's opencode.json adds, as for a subagent's model, would reach a model with the real date."""
    monkeypatch.setattr(opencode_bridge, "clock_armed", lambda: armed)

    asyncio.run(opencode_bridge.run_opencode(prompt="go", context_id="ctx", web_tools=True))

    ((_argv, env),) = spawned
    assert json.loads(env["OPENCODE_CONFIG_CONTENT"]).get("enabled_providers") == (["litellm"] if armed else None)


def test_a_turn_with_no_system_prompt_names_no_instructions(spawned):
    asyncio.run(opencode_bridge.run_opencode(prompt="go", context_id="ctx", web_tools=True))

    ((_argv, env),) = spawned
    assert "instructions" not in json.loads(env["OPENCODE_CONFIG_CONTENT"])


# opencode-baseline-claude on claude-haiku-4-5, recorded on 2026-11-21 through Scale's LiteLLM proxy: each streamed
# call's usage as the proxy answered it, the session title's first, then the turn's two steps.
CLAUDE_TURN = [
    {"prompt_tokens": 598, "completion_tokens": 6, "total_tokens": 604,
     "prompt_tokens_details": {"cached_tokens": 0, "cache_write_tokens": 0},
     "cache_creation_input_tokens": 0, "cache_read_input_tokens": 0},
    {"prompt_tokens": 9345, "completion_tokens": 95, "total_tokens": 9440,
     "prompt_tokens_details": {"cached_tokens": 0, "cache_write_tokens": 9342},
     "cache_creation_input_tokens": 9342, "cache_read_input_tokens": 0},
    {"prompt_tokens": 9546, "completion_tokens": 4, "total_tokens": 9550,
     "prompt_tokens_details": {"cached_tokens": 9342, "cache_write_tokens": 197},
     "cache_creation_input_tokens": 197, "cache_read_input_tokens": 9342},
]


def test_a_turns_provider_calls_its_own_model_relay_and_its_usage_is_the_relays_count(monkeypatch, spawned):
    """The relay counts every call the CLI makes, the title's too: the recorded turn's equals the proxy's 19,489 in
    (9,342 read from the cache, 9,539 written) and 105 out."""
    relays = []

    @asynccontextmanager
    async def relay(upstream, calls, **kwargs):
        relays.append(upstream)
        for usage in CLAUDE_TURN:
            calls.add(200, model_relay.answer_usage(f"data: {json.dumps({'choices': [], 'usage': usage})}\n\n".encode()))
        yield "http://127.0.0.1:41000/token"

    monkeypatch.setenv("LITELLM_BASE_URL", "https://gateway.example/v1")
    monkeypatch.setattr(opencode_bridge, "model_relay", relay)

    result = asyncio.run(opencode_bridge.run_opencode(prompt="go", context_id="ctx", model="m", web_tools=True))

    ((_, env),) = spawned
    assert relays == ["https://gateway.example"]
    assert json.loads(env["OPENCODE_CONFIG_CONTENT"])["provider"]["litellm"]["options"]["baseURL"] == \
        "http://127.0.0.1:41000/token/v1"
    assert env["LITELLM_BASE_URL"] == "https://gateway.example/v1"
    assert result.usage.to_dict() == {
        "tool_call_count": 0, "input_tokens": 19489, "output_tokens": 105, "total_tokens": 19594,
        "cache_read_tokens": 9342, "cache_write_tokens": 9539, "input_includes_cache": True,
        "models": [{"model": "m", "calls": 3, "input_tokens": 19489, "output_tokens": 105, "cache_read_tokens": 9342,
                    "cache_write_tokens": 9539, "input_includes_cache": True}],
        "provider_details": {"model_calls": 3}}


def test_max_output_tokens_reaches_the_cli_as_its_output_cap_alone(spawned):
    """The CLI refuses a limit without a limit.context, which would turn on its auto-compaction."""
    asyncio.run(opencode_bridge.run_opencode(prompt="go", context_id="ctx", model="m", max_output_tokens=64000,
                                             web_tools=True))

    ((_argv, env),) = spawned
    assert env["OPENCODE_EXPERIMENTAL_OUTPUT_TOKEN_MAX"] == "64000"
    assert "limit" not in _model_entry(json.loads(env["OPENCODE_CONFIG_CONTENT"]), "m")


def test_a_context_window_turns_on_compaction_and_leaves_the_output_cap_alone(spawned):
    asyncio.run(opencode_bridge.run_opencode(prompt="go", context_id="ctx", model="m", max_output_tokens=64000,
                                             context_window=200000, web_tools=True))

    ((_argv, env),) = spawned
    assert env["OPENCODE_EXPERIMENTAL_OUTPUT_TOKEN_MAX"] == "64000"
    assert _model_entry(json.loads(env["OPENCODE_CONFIG_CONTENT"]), "m")["limit"] == {
        "context": 200000, "input": 200000, "output": 0}


def test_a_turn_with_no_max_output_tokens_sets_no_output_cap(monkeypatch, spawned):
    monkeypatch.delenv("OPENCODE_EXPERIMENTAL_OUTPUT_TOKEN_MAX", raising=False)

    asyncio.run(opencode_bridge.run_opencode(prompt="go", context_id="ctx", model="m", web_tools=True))

    ((_argv, env),) = spawned
    assert "OPENCODE_EXPERIMENTAL_OUTPUT_TOKEN_MAX" not in env
    assert "limit" not in _model_entry(json.loads(env["OPENCODE_CONFIG_CONTENT"]), "m")


@pytest.mark.parametrize(("model", "step", "cap"), [
    ("claude-fable-5-2", None, "128000"), ("claude-fable-5-2", 1000, "1000"), ("gpt-6.2-astra", None, None),
    ("gpt-6.2-astra", 1000, "1000"), ("m", None, None),
])
def test_a_claude_model_may_produce_its_limit_unless_the_step_sets_a_cap(monkeypatch, spawned, model, step, cap):
    """As Claude Code asks every current Claude model; a GPT model's cap the relay drops, as Codex sends none, and any
    other model keeps the CLI's 32,000."""
    monkeypatch.delenv("OPENCODE_EXPERIMENTAL_OUTPUT_TOKEN_MAX", raising=False)

    asyncio.run(opencode_bridge.run_opencode(prompt="go", context_id="ctx", model=model, max_output_tokens=step,
                                             web_tools=True))

    ((_argv, env),) = spawned
    assert env.get("OPENCODE_EXPERIMENTAL_OUTPUT_TOKEN_MAX") == cap


def _rewritten(api: str, call: dict, *, uncapped: bool = True) -> dict:
    return json.loads(asyncio.run(opencode_bridge._call_rewrite(api, uncapped=uncapped)(json.dumps(call).encode())))


def test_an_uncapped_responses_call_goes_without_the_clis_output_cap(monkeypatch):
    monkeypatch.setattr(opencode_api, "LEARNED", {})
    monkeypatch.setattr(opencode_bridge, "LEARNED", opencode_api.LEARNED)
    call = {"model": "gpt-6.2-astra", "max_output_tokens": 32000, "input": []}

    assert _rewritten("responses", call) == {"model": "gpt-6.2-astra", "input": []}
    assert _rewritten("responses", call, uncapped=False) == call
    assert _rewritten("chat", {**call, "max_tokens": 32000}) == {**call, "max_tokens": 32000}


def test_a_call_asks_from_the_start_what_its_models_refusals_said_it_takes(monkeypatch):
    learned = {"claude-haiku-4-5": opencode_api.Learned(budget_thinking=True)}
    monkeypatch.setattr(opencode_api, "LEARNED", learned)
    monkeypatch.setattr(opencode_bridge, "LEARNED", learned)
    call = {"model": "claude-haiku-4-5", "max_tokens": 64000, "thinking": {"type": "adaptive"},
            "output_config": {"effort": "high"}}

    assert _rewritten("messages", call) == {"model": "claude-haiku-4-5", "max_tokens": 64000,
                                            "thinking": {"type": "enabled", "budget_tokens": 4096}}


def test_a_claude_model_whose_limit_a_refusal_named_asks_it_on_later_turns(monkeypatch, spawned):
    learned = {"claude-gateway-small": opencode_api.Learned(output_limit=64000)}
    monkeypatch.setattr(opencode_api, "LEARNED", learned)
    monkeypatch.setattr(opencode_bridge, "LEARNED", learned)

    asyncio.run(opencode_bridge.run_opencode(prompt="go", context_id="ctx", model="claude-gateway-small",
                                             web_tools=True))

    ((_argv, env),) = spawned
    assert env["OPENCODE_EXPERIMENTAL_OUTPUT_TOKEN_MAX"] == "64000"


@pytest.mark.parametrize("field", ["max_output_tokens", "context_window"])
@pytest.mark.parametrize("value", [0, -1])
def test_the_config_refuses_a_token_setting_that_is_not_positive(field, value):
    with pytest.raises(ValueError):
        a2a_server.OpenCodeConfig(**{field: value})


def test_a_model_declares_text_and_image_input_by_default():
    config = _build_config(MODEL, None, {}, None, environ={}, web_tools=True)

    assert _model_entry(config)["modalities"] == {"input": ["text", "image"], "output": ["text"]}


@pytest.mark.parametrize("model", ["bedrock/us.amazon.ergo-1.0", "bedrock/eu.amazon.ergo-1.0", "amazon.ergo-1.0"])
def test_a_text_only_model_declares_text_input_alone(model):
    config = _build_config(model, None, {}, None, environ={}, web_tools=True)

    assert _model_entry(config, model)["modalities"] == {"input": ["text"], "output": ["text"]}


@pytest.mark.parametrize("raw, expected", [
    ("text", ["text"]),
    (" Text , ", ["text"]),
    ("image", ["text", "image"]),
    ("text,image,pdf", ["text", "image", "pdf"]),
    ("pdf,text,image", ["text", "image", "pdf"]),
    ("text,hologram", ["text"]),
])
def test_the_input_modalities_env_sets_what_a_model_declares(raw, expected):
    config = _build_config(MODEL, None, {}, None, environ={"OPENCODE_INPUT_MODALITIES": raw}, web_tools=True)

    assert _model_entry(config)["modalities"] == {"input": expected, "output": ["text"]}


def test_the_input_modalities_env_overrides_a_text_only_models_default():
    model = "bedrock/us.amazon.ergo-1.0"
    config = _build_config(model, None, {}, None, environ={"OPENCODE_INPUT_MODALITIES": "text,image"}, web_tools=True)

    assert _model_entry(config, model)["modalities"]["input"] == ["text", "image"]


@pytest.mark.parametrize("raw", ["", "   ", ","])
def test_an_empty_input_modalities_env_keeps_the_default(raw):
    config = _build_config(MODEL, None, {}, None, environ={"OPENCODE_INPUT_MODALITIES": raw}, web_tools=True)

    assert _model_entry(config)["modalities"]["input"] == ["text", "image"]


def test_a_turn_declares_the_input_modalities_its_environment_names(monkeypatch, spawned):
    monkeypatch.setenv("OPENCODE_INPUT_MODALITIES", "text")

    asyncio.run(opencode_bridge.run_opencode(prompt="go", context_id="ctx", model=MODEL, web_tools=True))

    ((_argv, env),) = spawned
    config = json.loads(env["OPENCODE_CONFIG_CONTENT"])
    assert _model_entry(config)["modalities"]["input"] == ["text"]
