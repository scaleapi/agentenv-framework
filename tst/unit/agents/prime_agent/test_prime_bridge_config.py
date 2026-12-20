"""Each turn's models.json, settings.json, environment and relay (prime_bridge): INTELLECT-4 runs exactly as the pinned
CLI's catalog runs it, another model on sensible defaults the run may raise; the run's effort is the CLI's thinking
level, INTELLECT-4's ``max`` included; every MCP server is an http server the kernel reaches, with its bearer in the
environment and the run's role; the CLI holds no endpoint key, reports nothing home and searches the web only when
asked; and the bundled skills are selected by their own names."""

from __future__ import annotations

import asyncio
import json

import pytest
from agentenv_protocol.a2a_agent import ModelUsage, Usage

from tst.unit.agents.prime_agent.agent import prime_bridge

RELAY = "http://127.0.0.1:4000/token"
I4 = "PrimeIntellect/INTELLECT-4"


@pytest.mark.parametrize("model", ["PrimeIntellect/INTELLECT-4", "prime-intellect/intellect-4", "hosted_vllm/intellect-4",
                                   "INTELLECT-4", "litellm/PrimeIntellect/Intellect-4"])
def test_intellect_4_is_known_by_its_bare_id_whatever_the_endpoint_calls_it(model):
    assert prime_bridge.is_intellect_4(model)


@pytest.mark.parametrize("model", ["PrimeIntellect/INTELLECT-3", "openai/gpt-5.4-mini", "intellect-4-mini"])
def test_another_model_is_not_intellect_4(model):
    assert not prime_bridge.is_intellect_4(model)


def test_intellect_4_runs_with_the_pinned_catalogs_values_when_the_run_sets_none():
    """No sandbagging: its window, its whole 131,072-token output cap, its reasoning map and its compat are the
    catalog's (crates/pa-ai/src/models_generated.rs)."""
    entry = prime_bridge.model_entry(I4, effort="low")

    assert entry == {
        "id": I4, "name": "INTELLECT-4", "reasoning": True,
        "thinkingLevelMap": {"off": "none", "minimal": None, "low": "low", "medium": None, "high": "high",
                             "xhigh": None, "max": "max"},
        "input": ["text"], "cost": {"input": 0.1, "output": 0.4, "cacheRead": 0.01, "cacheWrite": 0.1},
        "contextWindow": 1_048_576, "maxTokens": 131_072,
        "compat": {"supportsStore": False, "supportsDeveloperRole": False, "supportsReasoningEffort": True,
                   "maxTokensField": "max_tokens", "supportsStrictMode": False}}
    entry["compat"]["supportsStore"] = True
    assert prime_bridge.INTELLECT_4["compat"]["supportsStore"] is False


def test_intellect_4_takes_the_runs_own_window_and_output_cap():
    """An endpoint serving a smaller window: the output cap stays within half of it, unless the run sets its own."""
    entry = prime_bridge.model_entry(I4, context_window=262_144)
    assert (entry["contextWindow"], entry["maxTokens"]) == (262_144, 131_072)
    entry = prime_bridge.model_entry(I4, context_window=200_000)
    assert (entry["contextWindow"], entry["maxTokens"]) == (200_000, 100_000)
    entry = prime_bridge.model_entry(I4, context_window=8_000, max_output_tokens=1_000)
    assert (entry["contextWindow"], entry["maxTokens"]) == (8_000, 1_000)
    assert entry["thinkingLevelMap"]["max"] == "max"


def test_another_model_reasons_reads_images_and_takes_the_runs_window_and_output_cap():
    assert prime_bridge.model_entry("openai/gpt-5.4-mini", effort="high", context_window=400_000,
                                    max_output_tokens=64_000) == {
        "id": "openai/gpt-5.4-mini", "name": "gpt-5.4-mini", "reasoning": True, "input": ["text", "image"],
        "contextWindow": 400_000, "maxTokens": 64_000}
    plain = prime_bridge.model_entry("openai/gpt-5.4-mini", effort="none")
    assert plain["reasoning"] is False
    assert (plain["contextWindow"], plain["maxTokens"]) == (prime_bridge.DEFAULT_CONTEXT_WINDOW,
                                                            prime_bridge.DEFAULT_MAX_TOKENS)


@pytest.mark.parametrize("model, effort, thinking", [
    (I4, None, None), (I4, "max", "max"), (I4, "high", "high"), (I4, "none", "low"), (I4, "off", "low"),
    ("openai/gpt-5.4-mini", "none", "off"), ("openai/gpt-5.4-mini", "xhigh", "xhigh"),
])
def test_the_runs_effort_is_the_clis_thinking_level(model, effort, thinking):
    """For INTELLECT-4, off asks for low, the lowest its endpoints serve: the catalog would send ``none``."""
    assert prime_bridge.thinking_for(model, effort) == thinking


@pytest.mark.parametrize("asked, level, wire", [
    (None, "high", "high"), ("medium", "high", "high"), ("minimal", "low", "low"), ("low", "low", "low"),
    ("high", "high", "high"), ("xhigh", "max", "max"), ("max", "max", "max"), ("off", "off", "none"),
])
def test_intellect_4_runs_at_the_nearest_level_it_serves_and_sends_its_maps_effort(asked, level, wire):
    """The CLI's default, medium, is one INTELLECT-4's map leaves out, so it runs at high, the nearest above."""
    entry = prime_bridge.model_entry(I4)

    assert prime_bridge.running_level(entry, asked) == level
    assert prime_bridge.wire_effort(entry, level) == wire


@pytest.mark.parametrize("effort, asked, level, wire", [
    ("high", None, "medium", "medium"), ("high", "max", "high", "high"), ("high", "minimal", "minimal", "minimal"),
    ("none", "high", "off", None),
])
def test_another_model_runs_at_the_level_asked_up_to_high(effort, asked, level, wire):
    entry = prime_bridge.model_entry("openai/gpt-5.4-mini", effort=effort)

    assert prime_bridge.running_level(entry, asked) == level
    assert prime_bridge.wire_effort(entry, level) == wire


def test_models_json_declares_the_relay_as_the_one_provider_its_key_an_environment_variables_name():
    entry = prime_bridge.model_entry(I4)

    assert prime_bridge.build_models(RELAY, entry) == {"providers": {"agentenv": {
        "baseUrl": f"{RELAY}/v1", "api": "openai-completions", "apiKey": "AGENTENV_RELAY_KEY", "models": [entry]}}}


def test_settings_turn_off_telemetry_and_traces_and_say_nothing_else_by_default():
    settings, secrets = prime_bridge.build_settings(None, None)

    assert settings == {"telemetry": {"enabled": False, "noticeShown": True, "localMirror": False},
                        "agentTraces": {"enabled": False}}
    assert secrets == {}


def test_web_tools_off_turns_off_the_bundled_web_search():
    settings, _ = prime_bridge.build_settings(None, None, web_tools=False)

    assert settings["bundledSkills"] == {"websearch": False}


def test_every_mcp_server_is_an_http_server_with_its_bearer_in_the_environment_and_the_runs_role():
    servers = {
        "mail": {"url": "http://gw/mcp/mail", "headers": {"Authorization": "Bearer gw-token", "agentenv-role": "old",
                                                           "X-Env": "e1"}},
        "peer-agents": {"url": "http://127.0.0.1:9000/mcp"},
    }

    settings, secrets = prime_bridge.build_settings(servers, "buyer", timeout_s=900)

    assert settings["mcpServers"] == {
        "mail": {"type": "http", "url": "http://gw/mcp/mail", "headers": {"X-Env": "e1", "AgentEnv-Role": "buyer"},
                 "bearerTokenEnvVar": "AGENTENV_MCP_0_TOKEN", "startupTimeoutMs": 120_000, "callTimeoutMs": 900_000},
        "peer-agents": {"type": "http", "url": "http://127.0.0.1:9000/mcp", "headers": {"AgentEnv-Role": "buyer"},
                        "bearerTokenEnvVar": "AGENTENV_MCP_1_TOKEN", "startupTimeoutMs": 120_000,
                        "callTimeoutMs": 900_000}}
    # The CLI lists an http server only when its bearer variable holds a token: one without gets a placeholder.
    assert secrets == {"AGENTENV_MCP_0_TOKEN": "gw-token", "AGENTENV_MCP_1_TOKEN": "agentenv"}
    assert "gw-token" not in json.dumps(settings)


def test_a_servers_own_role_stands_when_the_run_has_none():
    settings, _ = prime_bridge.build_settings({"mail": {"url": "http://gw", "headers": {"AgentEnv-Role": "seller"}}},
                                              None)

    assert settings["mcpServers"]["mail"]["headers"] == {"AgentEnv-Role": "seller"}


@pytest.mark.parametrize("servers, names", [
    (["mail", "peer-agents", "web_tools"], ["mail", "peer-agents", "web_tools"]),
    (["a.b c", "_private", "-x"], ["a_b_c", "s_private", "s-x"]),
    (["linear", "Notion"], ["linear-env", "Notion-env"]),
    (["a.b", "a_b", "A-B"], ["a_b", "a_b-2", "A-B"]),
    (["x" * 70], ["x" * 64]),
])
def test_an_mcp_server_is_named_as_the_cli_lists_servers(servers, names):
    """Letters, digits, ``_`` and ``-``, starting with a letter or digit, 64 at most, and none the CLI keeps for its
    own catalog (crates/pa-core/src/mcp/mod.rs): any other name is never listed to the model."""
    assert list(prime_bridge.server_names(dict.fromkeys(servers)).values()) == names


@pytest.mark.parametrize("selection, off", [
    ({"disable": ["websearch", "factory"]}, ["factory", "websearch"]),
    ({"disable": "*"}, list(prime_bridge.PRIME_TOOLS)),
    ({"only": ["edit", "apply-patch"]}, [tool for tool in prime_bridge.PRIME_TOOLS if tool not in ("edit",
                                                                                                    "apply-patch")]),
])
def test_bundled_skills_are_selected_by_their_own_names(selection, off):
    tools = prime_bridge.PrimeTools.model_validate(selection)

    assert prime_bridge.disabled_skills(tools) == [f"-{tool}/SKILL.md" for tool in off]
    settings, _ = prime_bridge.build_settings(None, None, builtin_tools=tools)
    assert settings["skills"] == prime_bridge.disabled_skills(tools)


def test_a_selection_naming_another_agents_tool_is_refused():
    with pytest.raises(ValueError):
        prime_bridge.PrimeTools.model_validate({"disable": ["WebSearch"]})


def test_the_cli_env_holds_the_contexts_agent_dir_no_daemon_and_no_key(monkeypatch, tmp_path):
    monkeypatch.setattr(prime_bridge, "CONTEXTS_ROOT", str(tmp_path))
    environ = {"LITELLM_API_KEY": "the-key", "LITELLM_EXTRA_HEADERS": '{"x-k": "v"}', "PRIME_API_KEY": "p",
               "PRIME_AGENT_TRACES_API_KEY": "t", "SERPER_API_KEY": "s", "YOU_API_KEY": "y", "PATH": "/bin",
               "PRIME_AGENT_SESSION_DIR": "/elsewhere", "NO_PROXY": "gw.internal"}

    env = prime_bridge.cli_env("ctx", environ, secrets={"AGENTENV_MCP_0_TOKEN": "tok"})

    assert not {"LITELLM_API_KEY", "LITELLM_EXTRA_HEADERS", "PRIME_API_KEY", "PRIME_AGENT_TRACES_API_KEY",
                "SERPER_API_KEY", "YOU_API_KEY", "PRIME_AGENT_SESSION_DIR"} & env.keys()
    assert env["PRIME_AGENT_CODING_AGENT_DIR"] == str(prime_bridge.agent_dir("ctx"))
    socket = prime_bridge.context_root("ctx") / "no-daemon.sock"
    assert env["PRIME_AGENT_DAEMON_SOCKET"] == str(socket) and not socket.exists()
    assert {key: env[key] for key in ("PI_OFFLINE", "DO_NOT_TRACK", "PRIME_AGENT_TELEMETRY", "PI_SKIP_VERSION_CHECK",
                                      "AGENTENV_RELAY_KEY", "AGENTENV_MCP_0_TOKEN", "PATH")} == {
        "PI_OFFLINE": "1", "DO_NOT_TRACK": "1", "PRIME_AGENT_TELEMETRY": "0", "PI_SKIP_VERSION_CHECK": "1",
        "AGENTENV_RELAY_KEY": "relay", "AGENTENV_MCP_0_TOKEN": "tok", "PATH": "/bin"}
    assert env["NO_PROXY"] == env["no_proxy"] == "127.0.0.1,localhost,gw.internal"


def test_on_an_armed_clock_the_kernel_reaches_out_through_the_egress_proxy_and_the_relay_stays_direct(monkeypatch,
                                                                                                     tmp_path):
    monkeypatch.setattr(prime_bridge, "CONTEXTS_ROOT", str(tmp_path))
    environ = {"AGENTENV_EGRESS_PROXY": "http://127.0.0.1:3128"}

    env = prime_bridge.cli_env("ctx", environ, urls=["http://gw.internal/mcp"], armed=True)

    assert env["HTTPS_PROXY"] == env["https_proxy"] == "http://127.0.0.1:3128"
    assert {"127.0.0.1", "localhost", "gw.internal"} <= set(env["NO_PROXY"].split(","))


def test_the_relay_sends_the_endpoints_key_its_headers_and_the_runs_attribution():
    environ = {"LITELLM_API_KEY": "the-key",
               "LITELLM_EXTRA_HEADERS": '{"X-LiteLLM-Tags": "team:env", "Authorization": "Bearer other", "X-A": "1"}'}
    attribution = prime_bridge._attribution_headers("proj", "task")

    assert prime_bridge.relay_headers(environ, attribution) == {
        "authorization": "Bearer the-key", "x-litellm-tags": "team:env,projectId:proj,taskId:task", "x-a": "1",
        "x-litellm-customer-id": "proj"}
    assert prime_bridge.relay_headers({}, {}) == {}


@pytest.mark.parametrize("sent, forwarded", [
    ({"reasoning_effort": "none"}, {"reasoning_effort": "low"}),
    ({"reasoning_effort": "medium"}, {"reasoning_effort": "low"}),
    ({"reasoning_effort": "max"}, {"reasoning_effort": "max"}),
    ({"reasoning_effort": "high"}, {"reasoning_effort": "high"}),
    ({"messages": []}, {"messages": []}),
])
def test_the_relay_asks_intellect_4_only_for_efforts_its_endpoints_serve(sent, forwarded):
    """A subagent spawned with thinking off would send ``none``, which INTELLECT-4's vLLM renderer refuses."""
    rewrite = prime_bridge.relay_rewrite(I4)

    assert json.loads(asyncio.run(rewrite(json.dumps({"model": I4, **sent}).encode()))) == {"model": I4, **forwarded}
    assert asyncio.run(rewrite(b"not json")) == b"not json"
    assert prime_bridge.relay_rewrite("openai/gpt-5.4-mini") is None


def test_a_calls_record_holds_the_effort_the_cli_sent():
    assert prime_bridge.describe_call({}, b'{"reasoning_effort": "max"}') == {"prime": {"reasoning_effort": "max"}}
    assert prime_bridge.describe_call({}, b"{}") == {"prime": {"reasoning_effort": None}}
    assert prime_bridge.describe_call({}, b"[") == {"prime": {"reasoning_effort": None}}


def test_intellect_4_is_priced_at_its_list_prices_its_cache_reads_at_their_own():
    counts = {"input_tokens": 1_000_000, "output_tokens": 1_000_000, "cache_read_tokens": 400_000,
              "input_includes_cache": True}

    assert prime_bridge.list_cost(I4, counts) == pytest.approx(0.6 * 0.1 + 0.4 * 0.01 + 0.4)
    assert prime_bridge.list_cost(I4, {**counts, "input_includes_cache": False}) == pytest.approx(0.1 + 0.004 + 0.4)
    assert prime_bridge.list_cost("openai/gpt-5.4-mini", counts) is None
    assert prime_bridge.list_cost(I4, {"input_tokens": 1}) is None


def test_a_turns_usage_is_priced_only_when_every_call_reported_usage_on_a_priced_model():
    row = ModelUsage(model=I4, calls=2, input_tokens=2_000_000, output_tokens=0, cache_read_tokens=0,
                     input_includes_cache=True)
    usage = Usage(input_tokens=2_000_000, output_tokens=0, models=(row,), provider_details={"model_calls": 2})

    assert prime_bridge.priced(usage).cost_usd == pytest.approx(0.2)
    assert prime_bridge.priced(usage).models[0].cost_usd == pytest.approx(0.2)
    unreported = Usage(models=(row,), provider_details={"model_calls": 3, "unreported_calls": 1})
    assert prime_bridge.priced(unreported).cost_usd is None
    other = Usage(models=(ModelUsage(model="openai/gpt-5.4-mini", calls=1, input_tokens=1, output_tokens=1),),
                  provider_details={"model_calls": 1})
    assert prime_bridge.priced(other).cost_usd is None


def test_an_answered_calls_record_carries_its_cost_and_a_refused_ones_none():
    fed: list[tuple[str, dict]] = []
    sink = prime_bridge.priced_calls(lambda name, record: fed.append((name, record)))
    answered = {"outcome": "answered", "model": I4, "usage": {"input_tokens": 1_000_000, "output_tokens": 0}}

    sink(answered)
    sink({"outcome": "refused", "model": I4, "usage": None})

    assert [name for name, _ in fed] == ["calls", "calls"]
    assert fed[0][1]["cost_usd"] == pytest.approx(0.1) and "cost_usd" not in fed[1][1]


def test_images_go_as_images_to_a_model_that_reads_them_and_every_other_file_by_its_path():
    paths = ["/in/shot.PNG", "/in/notes.csv", "/in/photo.jpeg"]

    assert prime_bridge.split_attachments("go", paths) == (
        "go\n\nAttached files:\n- /in/notes.csv", ["/in/shot.PNG", "/in/photo.jpeg"])
    assert prime_bridge.split_attachments("go", paths, images=False) == (
        "go\n\nAttached files:\n- /in/shot.PNG\n- /in/notes.csv\n- /in/photo.jpeg", [])
    assert prime_bridge.split_attachments("go", None) == ("go", [])
