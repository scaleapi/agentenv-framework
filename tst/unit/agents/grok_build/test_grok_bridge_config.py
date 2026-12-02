"""Each turn's config.toml and environment (grok_bridge): the model runs under the CLI's own catalog key when it has one,
so a Grok model keeps what xAI tuned it with, and a Grok model it doesn't know gets its default's settings; only that
key is routed to the turn's relay; header values reach the CLI as environment, never the file; the CLI's tools are
selected by its own ids."""

from __future__ import annotations

import re
import tomllib
from pathlib import Path

import pytest

from tst.unit.agents.grok_build.agent import grok_bridge

RELAY = "http://127.0.0.1:4000/token"


@pytest.mark.parametrize("model, key", [("xai/grok-4.6", "grok-4.6"), ("grok-4.6", "grok-4.6"),
                                        ("xai/grok-4.5", "grok-4.5")])
def test_a_model_the_cli_has_built_in_runs_under_its_own_key_with_only_its_routing_set(model, key):
    config, _ = grok_bridge.build_config(model, RELAY, None, {}, None)

    assert config["models"]["default"] == key
    assert config["model"] == {key: {"model": model, "base_url": f"{RELAY}/v1", "env_key": "LITELLM_API_KEY"}}
    assert config["models"]["disabled_models"] == [name for name in grok_bridge.BUILTIN_MODELS if name != key]


@pytest.mark.parametrize("model, label", [("xai/grok-4.7", "Grok 4.7"), ("xai/grok-4.20-reasoning", "Grok 4.20"),
                                          ("grok-5", "Grok 5"), ("xai/grok-build-latest", "Grok"),
                                          ("xai/grok-code-fast-1", "Grok")])
def test_a_grok_model_the_cli_doesnt_know_gets_its_defaults_settings_and_its_own_label(model, label):
    key, settings = grok_bridge.catalog_entry(model)

    assert key == model.rsplit("/", 1)[-1]
    assert settings["system_prompt_label"] == label
    assert settings["context_window"] == 500_000 and settings["api_backend"] == "responses"
    assert settings["model_family"] == "xai" and settings["compactions_remaining"] == 1
    assert {"value": "high", "default": True} in settings["reasoning_efforts"]


@pytest.mark.parametrize("model, key", [("anthropic/claude-sonnet-5-5", "anthropic-claude-sonnet-5-5"),
                                        ("openai/gpt-6.2", "openai-gpt-6.2")])
def test_any_other_model_runs_as_the_cli_configures_a_model_it_doesnt_know(model, key):
    assert grok_bridge.catalog_entry(model) == (key, {})


def test_header_values_reach_the_cli_as_environment_the_config_names_never_as_text_in_it(tmp_path):
    servers = {"mail": {"url": "http://gw/mcp/mail", "headers": {"X-Token": "gw-secret", "AgentEnv-Role": "old"}}}
    config, secrets = grok_bridge.build_config("xai/grok-4.6", RELAY, servers,
                                               {"x-litellm-tags": "taskId:t", "x-gateway-key": "model-secret"}, "buyer")
    grok_bridge.write_config(tmp_path, config)
    written = (tmp_path / "config.toml").read_text()

    assert "gw-secret" not in written and "model-secret" not in written
    entry = tomllib.loads(written)["model"]["grok-4.6"]
    assert {name: secrets[variable] for name, variable in entry["env_http_headers"].items()} == {
        "x-litellm-tags": "taskId:t", "x-gateway-key": "model-secret"}
    headers = tomllib.loads(written)["mcp_servers"]["mail"]["headers"]
    resolved = {name: secrets[value.removeprefix("${").removesuffix("}")] for name, value in headers.items()}
    assert resolved == {"X-Token": "gw-secret", "AgentEnv-Role": "buyer", "Authorization": "Bearer agentenv"}
    assert (tmp_path / "config.toml").stat().st_mode & 0o777 == 0o600


def test_a_server_with_its_own_authorization_keeps_it():
    servers = {"s": {"url": "http://gw/mcp", "headers": {"authorization": "Bearer real"}}}
    config, secrets = grok_bridge.build_config("xai/grok-4.6", RELAY, servers, {}, None)

    assert sorted(secrets.values()) == ["Bearer real"]


def test_the_config_keeps_what_the_task_didnt_give_the_agent_out_and_raises_the_mcp_result_cap():
    config, _ = grok_bridge.build_config("xai/grok-4.6", RELAY, None, {}, None)

    assert config["features"] == {"remote_fetch": False, "telemetry": False, "ask_user_question": False}
    assert config["claude_compat"] == {"imported": True}
    assert config["compat"]["claude"] == {"hooks": False, "mcps": False}
    assert config["mcp"]["max_output_bytes"] == grok_bridge.MCP_MAX_OUTPUT_BYTES == 100_000
    assert "mcp_servers" not in config


def test_the_cli_runs_with_the_contexts_home_and_never_with_a_key_or_endpoint_of_its_own(monkeypatch, tmp_path):
    monkeypatch.setattr(grok_bridge, "CONTEXTS_ROOT", str(tmp_path))
    environ = {"PATH": "/bin", "XAI_API_KEY": "xai-leak", "GROK_CONFIG": "/x.toml", "NO_PROXY": "gw.internal",
               "LITELLM_API_KEY": "sk-key"}

    env = grok_bridge.cli_env("ctx", environ, secrets={"AGENTENV_MCP_0_HEADER_0": "v"}, web_tools=False)

    assert env["GROK_HOME"] == str(grok_bridge.context_home("ctx"))
    assert str(grok_bridge.context_home("ctx")).startswith(str(tmp_path))
    assert "XAI_API_KEY" not in env and "GROK_CONFIG" not in env
    assert env["LITELLM_API_KEY"] == "sk-key" and env["AGENTENV_MCP_0_HEADER_0"] == "v"
    assert env["GROK_TELEMETRY_TRACE_UPLOAD"] == "false" and env["GROK_FOLDER_TRUST"] == "0"
    assert env["NO_PROXY"].split(",")[:3] == ["127.0.0.1", "localhost", "gw.internal"]
    assert env["GROK_BACKEND_SEARCH"] == "0"
    assert "GROK_BACKEND_SEARCH" not in grok_bridge.cli_env("ctx", environ)


def test_contexts_get_homes_of_their_own():
    assert grok_bridge.context_home("a") != grok_bridge.context_home("b")
    assert grok_bridge.session_dir("a", "s1", "/home/u/real-probe/work").parts[-2:] == (
        "%2Fhome%2Fu%2Freal-probe%2Fwork", "s1")


@pytest.mark.parametrize("selection, web_tools, flags", [
    (None, True, []),
    (None, False, ["--disable-web-search"]),
    ({"disable": ["task", "web_search"]}, True, ["--disallowed-tools", "task,web_search"]),
    ({"disable": []}, True, []),
    ({"disable": "*"}, True, ["--tools", "search_tool,use_tool"]),
    ({"only": ["read_file", "grep"]}, True, ["--tools", "read_file,grep,search_tool,use_tool"]),
    ({"only": ["read_file", "web_search"]}, False, ["--tools", "read_file,search_tool,use_tool",
                                                    "--disable-web-search"]),
])
def test_the_clis_tools_are_selected_by_its_own_ids_and_mcp_tools_stay(selection, web_tools, flags):
    tools = grok_bridge.GrokTools(**selection) if selection is not None else None

    assert grok_bridge.tool_flags(tools, web_tools=web_tools) == flags


@pytest.mark.parametrize("selection, flags", [
    ({"disable": "*"}, ["--tools", "search_tool,use_tool", "--disallowed-tools", "search_tool,use_tool"]),
    ({"only": ["read_file"]}, ["--tools", "read_file,search_tool,use_tool", "--disallowed-tools", "search_tool,use_tool"]),
    ({"disable": ["task"]}, ["--disallowed-tools", "task"]),
    (None, []),
])
def test_with_no_mcp_servers_an_allowlist_leaves_out_the_tools_that_reach_them(selection, flags):
    tools = grok_bridge.GrokTools(**selection) if selection is not None else None

    assert grok_bridge.tool_flags(tools, web_tools=True, mcp=False) == flags


@pytest.mark.parametrize("selection", [{}, {"disable": "*", "only": ["grep"]}, {"only": ["search_tool"]}])
def test_a_selection_takes_exactly_one_of_disable_and_only_over_the_clis_own_tools(selection):
    with pytest.raises(ValueError):
        grok_bridge.GrokTools(**selection)


def test_attribution_joins_the_tags_the_endpoint_headers_name():
    environ = {grok_bridge.MODEL_HEADERS_ENV: '{"X-LiteLLM-Tags": "team:env,taskId:old", "X-Other": "1"}'}

    headers = grok_bridge.provider_headers(environ, grok_bridge._attribution_headers("p1", "t1"))

    assert headers == {"x-litellm-tags": "team:env,taskId:old,projectId:p1", "x-other": "1",
                       "x-litellm-customer-id": "p1"}


def test_describe_call_names_the_cli_session_a_call_came_from():
    described = grok_bridge.describe_call({"X-Grok-Session-Id": "s1", "x-grok-conv-id": "", "x-grok-agent-id": "a"},
                                          b"{}")

    assert described == {"grok": {"session": "s1", "conv": None, "agent": "a"}}


@pytest.mark.parametrize("model, effort, asked", [
    ("xai/grok-4.6", "high", "high"), ("xai/grok-4.6", "xhigh", "xhigh"), ("xai/grok-4.6", "max", "xhigh"),
    ("xai/grok-4.6", "none", "low"), ("xai/grok-4.6", "minimal", "low"), ("xai/grok-4.6", None, None),
    ("xai/grok-4.5", "xhigh", "high"), ("xai/grok-4.5", "max", "high"), ("xai/grok-4.7", "max", "xhigh"),
    ("anthropic/claude-sonnet-5-5", "max", "max"), ("xai/grok-4.6", "bogus", "bogus"),
])
def test_an_effort_the_models_menu_lacks_becomes_the_nearest_level_it_has(model, effort, asked):
    key, settings = grok_bridge.catalog_entry(model)

    assert grok_bridge.effort_for(key, settings, effort) == asked


def test_the_tool_ids_catalog_and_date_are_those_of_the_cli_the_image_pins():
    dockerfile = (Path(grok_bridge.__file__).parent / "Dockerfile").read_text()

    assert re.search(r"^ARG GROK_VERSION=(\S+)$", dockerfile, re.M).group(1) == grok_bridge.TOOLS_CLI_VERSION


def test_temperature_and_top_p_go_on_the_models_table():
    config, _ = grok_bridge.build_config("xai/grok-4.6", RELAY, None, {}, None, temperature=0.7, top_p=0.9)
    assert config["model"]["grok-4.6"]["temperature"] == 0.7
    assert config["model"]["grok-4.6"]["top_p"] == 0.9
    config, _ = grok_bridge.build_config("xai/grok-4.6", RELAY, None, {}, None)
    assert "temperature" not in config["model"]["grok-4.6"]


def test_model_settings_replace_the_fallback_of_a_model_the_cli_doesnt_know_but_never_its_routing():
    settings = {"context_window": 1_000_000, "system_prompt_label": "Claude Opus 5.5",
                "reasoning_efforts": [{"value": "high", "default": True}], "base_url": "http://elsewhere"}
    config, _ = grok_bridge.build_config("claude-opus-5-5", RELAY, None, {}, None, model_settings=settings)
    entry = config["model"]["claude-opus-5-5"]
    assert entry["context_window"] == 1_000_000 and entry["system_prompt_label"] == "Claude Opus 5.5"
    assert entry["base_url"] == f"{RELAY}/v1" and entry["model"] == "claude-opus-5-5"
    assert grok_bridge.effort_for("claude-opus-5-5", entry, "max") == "high"


def test_memory_is_off_unless_asked_for(monkeypatch):
    monkeypatch.setenv("GROK_MEMORY", "1")
    assert grok_bridge.cli_env("c")["GROK_MEMORY"] == "0"
    assert grok_bridge.cli_env("c", memory=True)["GROK_MEMORY"] == "1"
    assert "memory" not in grok_bridge.build_config("xai/grok-4.6", RELAY, None, {}, None)[0]
    assert grok_bridge.build_config("xai/grok-4.6", RELAY, None, {}, None, memory=True)[0]["memory"] == {"enabled": True}


def test_a_memory_folder_becomes_the_global_scopes_topics_once_per_context(tmp_path):
    source = tmp_path / "src"
    (source / "notes").mkdir(parents=True)
    (source / "MEMORY.md").write_text("index")
    (source / "Pour Days.md").write_text("pours")
    (source / "notes" / "old.md").write_text("old")
    (source / "artifact.toml").write_text("not memory")
    home = tmp_path / "home"
    topics = grok_bridge.seed_memory(home, str(source))
    assert topics == home / "memory-v2" / "global" / "topics"
    assert sorted(path.name for path in topics.iterdir()) == ["memory-index.md", "notes-old.md", "pour-days.md"]
    assert not (topics / "MEMORY.md").exists() and (topics / "memory-index.md").read_text() == "index"
    (topics / "pour-days.md").write_text("the CLI's own edit")
    grok_bridge.seed_memory(home, str(source))
    assert (topics / "pour-days.md").read_text() == "the CLI's own edit"
    with pytest.raises(FileNotFoundError):
        grok_bridge.seed_memory(tmp_path / "other", str(tmp_path / "nope"))


def test_memory_files_that_would_share_a_topic_name_are_refused_and_nothing_is_seeded(tmp_path):
    source = tmp_path / "src"
    (source / "a").mkdir(parents=True)
    (source / "a" / "b.md").write_text("one")
    (source / "a-b.md").write_text("two")
    home = tmp_path / "home"
    with pytest.raises(ValueError, match="a-b.md"):
        grok_bridge.seed_memory(home, str(source))
    assert not (home / grok_bridge.MEMORY_STATE[1]).exists()
    (source / "a-b.md").unlink()
    (source / "MEMORY.md").write_text("index")
    (source / "Memory-Index.md").write_text("clash")
    with pytest.raises(ValueError, match="memory-index.md"):
        grok_bridge.seed_memory(home, str(source))


def test_sampling_comes_from_the_steps_model_params_and_other_keys_are_left_out():
    params = {"temperature": 0.7, "max_completion_tokens": 8000, "frequency_penalty": 0.1, "top_p": None}
    assert grok_bridge.sampling_from_params(params) == {"temperature": 0.7, "max_completion_tokens": 8000}
    assert grok_bridge.sampling_from_params(None) == {}


def test_the_deploys_environment_gives_model_settings_by_model_and_a_memory_folder():
    env = {"GROK_BUILD_MODEL_SETTINGS": '{"claude-opus-5-5": {"context_window": 1000000}}',
           "GROK_BUILD_MEMORY_DIR": " /app/memory "}
    assert grok_bridge.env_model_settings("claude-opus-5-5", env) == {"context_window": 1000000}
    assert grok_bridge.env_model_settings("anthropic/claude-opus-5-5", env) == {"context_window": 1000000}
    assert grok_bridge.env_model_settings("xai/grok-4.6", env) == {}
    assert grok_bridge.env_model_settings("xai/grok-4.6", {}) == {}
    assert grok_bridge.env_memory_dir(env) == "/app/memory" and grok_bridge.env_memory_dir({}) is None


@pytest.mark.parametrize("raw", ["not json", "[1]", '{"m": 1}', '{"m": {"base_url": "x"}}'])
def test_bad_environment_model_settings_are_refused(raw):
    with pytest.raises(ValueError):
        grok_bridge.env_model_settings("m", {"GROK_BUILD_MODEL_SETTINGS": raw})
