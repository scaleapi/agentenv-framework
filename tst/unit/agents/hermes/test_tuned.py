"""Two variants from one image. Hermes as shipped is the image with none of Hermes tuned's settings: its profile config is
the one the bridge wrote before they existed, byte for byte. Hermes tuned turns on, by agent-config or by a
registration's environment, native transports (Claude through Anthropic's Messages API on the proxy's Anthropic
passthrough, its signed thinking replayed and bound to the conversation, Gemini through its own API on the proxy's Gemini
passthrough with its thought signatures, GPT, Grok and Muse through OpenAI's Responses API, each model sent its family's
level of the run's effort and the run's tags for the gateway too), the model's real window, and a compaction threshold;
each writes its own setting. The image's edits to Hermes for the first are tied to the Hermes commit they were read
against, and do nothing without the variable the bridge sets for a tuned turn."""

from __future__ import annotations

import asyncio
import importlib.util
import json
import os
import re
import shutil
import sys
import threading
import types
from pathlib import Path
from urllib.parse import urlparse

import httpx
import pytest

from agent_env.a2a_agent import A2AAgent
from tst.unit.agents.hermes.agent import AGENT_DIR, a2a_server, hermes_bridge, patch_hermes
from tst.unit.agents.hermes.conftest import Harness, result

SHIPPED = json.loads((Path(__file__).with_name("shipped_configs.json")).read_text())
PROXY = "https://litellm-proxy.ml.scale.com"
ENVIRON = {"LITELLM_BASE_URL": PROXY, "LITELLM_API_KEY": "sk-model", "HTTPS_PROXY": "http://127.0.0.1:3128",
           "SSL_CERT_FILE": "/etc/agentenv/ca-bundle.pem", "TZ": "America/Chicago"}
MODELS = ["anthropic/claude-opus-4-7", "openai/gpt-6.2-astra", "gemini/gemini-3-pro"]
TUNED = ("native_transports", "context_window", "compaction_threshold")


def _config(model: str, armed: bool, **tuned) -> dict:
    """The profile config of a turn as shipped_configs.json captured it, with ``tuned`` added."""
    return hermes_bridge.build_config(
        model, {"env": {"url": "https://mcp.example/mcp", "headers": {"X-Key": "k"}}}, {"x-litellm-tags": "taskId:t-1"},
        "solver", Path("/skills"), ENVIRON, web_tools=False, armed=armed,
        builtin_tools=hermes_bridge.HermesTools(disable=["cronjob_manage", "delegate_task"]), **tuned)


@pytest.fixture(autouse=True)
def no_registration_settings(monkeypatch):
    """The image as Hermes as shipped registers it: none of Hermes tuned's variables set."""
    monkeypatch.delenv(a2a_server.NATIVE_TRANSPORTS_ENV, raising=False)
    monkeypatch.delenv(a2a_server.CONTEXT_WINDOW_ENV, raising=False)
    monkeypatch.delenv(a2a_server.COMPACTION_THRESHOLD_ENV, raising=False)


@pytest.mark.parametrize("model", MODELS)
@pytest.mark.parametrize("armed", [False, True])
def test_hermes_as_shipped_writes_the_config_it_wrote_before_byte_for_byte(model, armed):
    shipped = a2a_server.HermesConfig()
    config = _config(model, armed, **{name: getattr(shipped, name) for name in TUNED})

    assert json.dumps(config, indent=2) == json.dumps(SHIPPED[f"{model}|{armed}"], indent=2)


def test_hermes_as_shipped_has_every_tuned_setting_off():
    shipped = a2a_server.HermesConfig()

    assert (shipped.native_transports, shipped.context_window, shipped.compaction_threshold) == (False, None, None)


@pytest.mark.parametrize("model, native", [
    ("anthropic/claude-opus-4-7", "anthropic_messages"),
    ("claude-sonnet-4-6", "anthropic_messages"),
    ("bedrock/us.anthropic.claude-haiku-5-5", "anthropic_messages"),
    ("openai/gpt-6.2-astra", "codex_responses"),
    ("gpt-5.4", "codex_responses"),
    ("azure/gpt-5.5-mini", "codex_responses"),
    ("openai/gpt-oss-120b", "chat_completions"),
    ("gemini/gemini-3-pro", "chat_completions"),
    ("xai/grok-4.7", "codex_responses"),
    ("grok-4.6", "codex_responses"),
    ("vertex_ai/xai/grok-4.7", "chat_completions"),
    ("meta_ai/muse-wonder-1.0", "codex_responses"),
    ("muse-ember-1.1", "codex_responses"),
    ("fireworks_ai/accounts/fireworks/models/muse-spark-open", "chat_completions"),
    ("moonshot/kimi-k3", "chat_completions"),
    ("fireworks_ai/kimi-k3p1-pro", "chat_completions"),
])
def test_native_transports_go_by_the_models_family(model, native):
    assert hermes_bridge.transport(model, native=True) == native
    assert hermes_bridge.transport(model, native=False) == "chat_completions"


# The comparison's 12 models: (model, tuned transport, the level tuned sends for a run's max), as the neutral harness v24
# sends each (hermes_bridge.EFFORTS).
COMPARISON = [
    ("claude-opus-5-5", "anthropic_messages", "max"),
    ("claude-sonnet-5-5", "anthropic_messages", "max"),
    ("gpt-6.1-terra", "codex_responses", "max"),
    ("openai/gpt-6.3-astra", "codex_responses", "max"),
    ("gemini-4-neon", "chat_completions", "xhigh"),
    ("gemini-4-carbon", "chat_completions", "high"),
    ("xai/grok-4.7", "codex_responses", "xhigh"),
    ("meta_ai/muse-wonder-1.0", "codex_responses", "max"),
    ("meta_ai/muse-ember-1.1", "codex_responses", "max"),
    ("fireworks_ai/deepseek-v4p1-flash", "chat_completions", "max"),
    ("fireworks_ai/kimi-k3p1-pro", "chat_completions", "max"),
    ("fireworks_ai/accounts/fireworks/models/inkling-2-small", "chat_completions", "max"),
]


@pytest.mark.parametrize("model, native, level", COMPARISON)
def test_hermes_tuned_sends_each_comparison_model_its_familys_level_of_a_runs_max(model, native, level):
    assert hermes_bridge.transport(model, native=True) == native
    assert hermes_bridge.turn_effort(model, "max", native) == level


@pytest.mark.parametrize("model, transport, effort, sent", [
    # Below a family's top a level goes as given.
    ("gemini-4-neon", "chat_completions", "high", "high"),
    ("xai/grok-4.7", "codex_responses", "medium", "medium"),
    # minimal, which GPT-6, Gemini 4, Grok and Claude refuse, goes as low; Muse and the open models take it.
    ("gpt-6.1-terra", "codex_responses", "minimal", "low"),
    ("gemini-4-carbon", "chat_completions", "minimal", "low"),
    ("xai/grok-4.7", "codex_responses", "minimal", "low"),
    ("claude-opus-5-5", "anthropic_messages", "minimal", "low"),
    ("meta_ai/muse-ember-1.1", "codex_responses", "minimal", "minimal"),
    ("fireworks_ai/kimi-k3p1-pro", "chat_completions", "minimal", "minimal"),
    # GPT-6 takes max on Responses alone; LiteLLM gives Azure's gpt-6.2-astra and gpt-6-cyber no max.
    ("openai/gpt-6.3-astra", "chat_completions", "max", "xhigh"),
    ("azure_ai/gpt-6.2-astra", "codex_responses", "max", "xhigh"),
    ("azure_ai/gpt-6.1-terra", "codex_responses", "max", "max"),
    ("gpt-6-cyber", "codex_responses", "max", "xhigh"),
    ("gpt-5.6", "codex_responses", "max", "xhigh"),
    # Never max to Gemini; Grok and Muse served by another host aren't xAI's or Meta's.
    ("gemini/gemini-3-pro", "chat_completions", "max", "high"),
    ("vertex_ai/xai/grok-4.7", "chat_completions", "max", "max"),
    ("fireworks_ai/accounts/fireworks/models/muse-spark-open", "chat_completions", "max", "max"),
    # Unset, none (Hermes turns reasoning off), a name off the ladder and a model no row matches go as given.
    ("gemini-4-carbon", "chat_completions", None, None),
    ("gemini-4-carbon", "chat_completions", "none", "none"),
    ("gemini-4-carbon", "chat_completions", "ultra", "ultra"),
    ("mistral/zai-glm-5-4", "chat_completions", "max", "max"),
    ("gemini-4-neon", "chat_completions", "MAX", "xhigh"),
])
def test_a_runs_effort_goes_as_the_nearest_level_at_or_below_it_that_the_family_takes(model, transport, effort, sent):
    assert hermes_bridge.turn_effort(model, effort, transport) == sent


@pytest.mark.asyncio
@pytest.mark.parametrize("model, shipped, tuned", [("gemini-4-carbon", "max", "high"), ("xai/grok-4.7", "max", "xhigh"),
                                                   ("gpt-6.1-terra", "max", "max"), ("claude-opus-5-5", "max", "max")])
async def test_only_hermes_tuned_changes_the_effort_hermes_is_given(fake_hermes, folders, model, shipped, tuned):
    sent = {}
    for label, native in [("shipped", False), ("tuned", True)]:
        _, ran = await _turn(fake_hermes, folders, model, effort="max", native_transports=native)
        sent[label] = ran["args"][ran["args"].index("--reasoning") + 1]

    assert sent == {"shipped": shipped, "tuned": tuned}


def test_each_tuned_setting_writes_its_own_part_of_the_config():
    shipped = _config("openai/gpt-6.2-astra", False)
    tuned = _config("openai/gpt-6.2-astra", False, native_transports=True, context_window=400_000,
                    compaction_threshold=0.75)

    assert tuned["providers"]["litellm"]["transport"] == "codex_responses"
    assert tuned["model"] == {**shipped["model"], "context_length": 400_000, "supports_vision": True}
    assert tuned["agent"] == {**shipped["agent"], "image_input_mode": "native"}
    assert tuned["compression"] == {"threshold": 0.75}
    changed = {"providers", "model", "agent", "compression"}
    assert {k: v for k, v in tuned.items() if k not in changed} == {k: v for k, v in shipped.items() if k not in changed}
    shipped_provider = shipped["providers"]["litellm"]
    assert tuned["providers"]["litellm"] == {**shipped_provider, "transport": "codex_responses", "extra_headers": {
        **shipped_provider["extra_headers"], "x-smig-tags": shipped_provider["extra_headers"]["x-litellm-tags"]}}


@pytest.mark.parametrize("model, api", [
    ("claude-opus-5-5", f"{PROXY}/anthropic"),
    ("anthropic/claude-opus-4-7", f"{PROXY}/anthropic"),
    ("bedrock/us.anthropic.claude-haiku-5-5", f"{PROXY}/v1"),
    ("anthropic/eu.claude-opus-5-5", f"{PROXY}/v1"),
    ("gemini-4-neon", f"{PROXY}/gemini/v1beta"),
    ("gemini/gemini-3-pro", f"{PROXY}/gemini/v1beta"),
    ("vertex_ai/gemini-3-pro", f"{PROXY}/v1"),
    ("google/gemini-3-pro", f"{PROXY}/v1"),
    ("openai/gpt-6.2-astra", f"{PROXY}/v1"),
    ("xai/grok-4.7", f"{PROXY}/v1"),
    ("fireworks_ai/kimi-k3p1-pro", f"{PROXY}/v1"),
])
def test_hermes_tuned_sends_claude_and_gemini_on_their_makers_apis_to_the_proxys_passthroughs(model, api):
    assert _config(model, False, native_transports=True)["providers"]["litellm"]["api"] == api
    assert _config(model, False)["providers"]["litellm"]["api"] == f"{PROXY}/v1"


def test_the_passthroughs_hang_off_the_proxys_root_whether_its_url_ends_in_v1_or_not():
    for base in (PROXY, f"{PROXY}/", f"{PROXY}/v1", f"{PROXY}/v1/"):
        environ = {**ENVIRON, "LITELLM_BASE_URL": base}
        assert hermes_bridge.provider_api("claude-opus-5-5", "anthropic_messages", environ, native=True) == (
            f"{PROXY}/anthropic")
        assert hermes_bridge.provider_api("gemini-4-neon", "chat_completions", environ, native=True) == (
            f"{PROXY}/gemini/v1beta")


def test_hermes_tuned_sends_the_runs_tags_to_the_gateway_too_and_claude_only_the_binding_beta():
    tags = {"x-litellm-tags": "taskId:t-1", "x-smig-tags": "taskId:t-1"}
    sent = {model: _config(model, False, native_transports=True)["providers"]["litellm"]["extra_headers"]
            for model in ("claude-opus-5-5", "bedrock/us.anthropic.claude-haiku-5-5", "gemini-4-neon", "gpt-6.1-terra")}

    assert sent == {"claude-opus-5-5": {**tags, "anthropic-beta": patch_hermes.CLAUDE_BINDING_BETA},
                    # Off the passthrough Hermes sends its own betas.
                    "bedrock/us.anthropic.claude-haiku-5-5": tags, "gemini-4-neon": tags, "gpt-6.1-terra": tags}


def test_the_gateways_tags_are_the_runs_unless_model_headers_name_their_own():
    assert hermes_bridge.tuned_headers({}, claude_passthrough=False) == {}
    assert hermes_bridge.tuned_headers({"x-litellm-tags": "a:1", "x-smig-tags": "b:2"}, claude_passthrough=False) == {
        "x-litellm-tags": "a:1", "x-smig-tags": "b:2"}


def test_a_registration_turns_hermes_tuned_on_through_its_environment(monkeypatch):
    """A registration's default_env_vars reach the server's environment, so one image serves both variants; a task's
    agent-config can still set each."""
    monkeypatch.setenv(a2a_server.NATIVE_TRANSPORTS_ENV, "1")
    monkeypatch.setenv(a2a_server.CONTEXT_WINDOW_ENV, "922000")
    monkeypatch.setenv(a2a_server.COMPACTION_THRESHOLD_ENV, "0.75")

    tuned = a2a_server.HermesConfig()
    assert (tuned.native_transports, tuned.context_window, tuned.compaction_threshold) == (True, 922_000, 0.75)
    assert a2a_server.HermesConfig(native_transports=False, compaction_threshold=None).native_transports is False


def test_a_steps_window_wins_and_a_step_that_sets_none_gets_the_registrations(monkeypatch):
    """A step that sets no context_window sends null to an agent whose card takes null, so null is the registration's
    window too."""
    monkeypatch.setenv(a2a_server.CONTEXT_WINDOW_ENV, "1_048_576")

    assert a2a_server.HermesConfig(context_window=200_000).context_window == 200_000
    assert a2a_server.HermesConfig(context_window=None).context_window == 1_048_576
    assert a2a_server.HermesConfig().context_window == 1_048_576


@pytest.mark.parametrize("name, value, match", [
    ("AGENTENV_HERMES_NATIVE_TRANSPORTS", "maybe", "neither on"),
    ("AGENTENV_HERMES_COMPACTION_THRESHOLD", "1.5", "less than or equal to 1"),
    ("AGENTENV_HERMES_COMPACTION_THRESHOLD", "0", "greater than 0"),
    ("AGENTENV_HERMES_COMPACTION_THRESHOLD", "most", "could not convert"),
    ("AGENTENV_HERMES_CONTEXT_WINDOW", "0", "positive whole number"),
    ("AGENTENV_HERMES_CONTEXT_WINDOW", "1e6", "positive whole number"),
    ("AGENTENV_HERMES_CONTEXT_WINDOW", "large", "positive whole number"),
])
def test_a_registration_setting_hermes_cant_take_fails_the_config(monkeypatch, name, value, match):
    monkeypatch.setenv(name, value)

    with pytest.raises(ValueError, match=match):
        a2a_server.HermesConfig()


@pytest.mark.parametrize("field, value", [("context_window", 0), ("compaction_threshold", 1.2)])
def test_agent_config_refuses_a_value_hermes_cant_take(field, value):
    with pytest.raises(ValueError):
        a2a_server.HermesConfig(**{field: value})


def test_the_card_takes_the_tuned_settings_and_a_steps_context_window(hermes):
    request = A2AAgent.find_extension(hermes.card, A2AAgent.EXT_AGENT_CONFIG)["params"]["methods"]["set"]["request"]

    assert set(TUNED) <= set(request["supported"])
    assert {"context_window", "compaction_threshold"} <= A2AAgent.nullable_config_fields(hermes.card)


@pytest.mark.asyncio
async def test_the_tuned_settings_set_by_agent_config_reach_the_turn(monkeypatch, hermes):
    calls = []

    async def stand_in(**kwargs):
        calls.append(kwargs)
        return result()

    monkeypatch.setattr(a2a_server, "run_hermes", stand_in)
    async with hermes.client() as client:
        await hermes.send(client, "shipped")
        tuned = {"native_transports": True, "context_window": 400_000, "compaction_threshold": 0.75}
        assert (await client.post("/ext/agent-config", json=tuned)).status_code == 200
        await hermes.send(client, "tuned")

    assert [{name: call[name] for name in TUNED} for call in calls] == [
        {"native_transports": False, "context_window": None, "compaction_threshold": None}, tuned]


def _server_started_with(monkeypatch, folders, **environ) -> types.ModuleType:
    """The agent's server as a process started with ``environ`` runs it: the SDK takes agent-config's defaults from the
    config class as the server's module loads, so the module is loaded again after the variables are set."""
    for name, value in environ.items():
        monkeypatch.setenv(name, value)
    spec = importlib.util.spec_from_file_location("hermes_a2a_server_tuned", AGENT_DIR / "a2a_server.py")
    server = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, spec.name, server)
    spec.loader.exec_module(server)
    for name in ("WORKSPACE_DIR", "INPUTS_DIR", "SKILLS_DIR", "FILE_TIMES_RECORD"):
        monkeypatch.setattr(server, name, getattr(a2a_server, name))
    return server


@pytest.mark.asyncio
async def test_a_tuned_registration_gives_each_turn_its_settings_whatever_a_step_leaves_unset(monkeypatch, folders):
    """As always_on and prompt_agent configure it: a step without a context_window sends null, and one with a window
    sends it; a turn before any step's config has the registration's settings too."""
    server = _server_started_with(monkeypatch, folders, AGENTENV_HERMES_NATIVE_TRANSPORTS="1",
                                  AGENTENV_HERMES_CONTEXT_WINDOW="1000000", AGENTENV_HERMES_COMPACTION_THRESHOLD="0.75")
    calls = []

    async def stand_in(**kwargs):
        calls.append(kwargs)
        return result()

    monkeypatch.setattr(server, "run_hermes", stand_in)
    app = server.build_app(server.HermesAgent())
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://hermes") as client:
        await Harness.send(client, "before any config")
        await client.post("/ext/agent-config", json={"model": "claude-opus-5-5", "context_window": None})
        await Harness.send(client, "a step without a window")
        await client.post("/ext/agent-config", json={"model": "claude-opus-5-5", "context_window": 200_000})
        await Harness.send(client, "a step with one")

    registered = {"native_transports": True, "context_window": 1_000_000, "compaction_threshold": 0.75}
    assert [{name: call[name] for name in TUNED} for call in calls] == [
        registered, registered, {**registered, "context_window": 200_000}]


async def _turn(fake_hermes, folders, model: str, effort: str | None = None, **tuned) -> tuple[dict, dict]:
    """A turn of the fake Hermes: its profile config and what its process was run with."""
    context = f"ctx-{model}-{sorted(tuned.items())}"
    turn = await hermes_bridge.run_hermes(prompt="go", context_id=context, model=model, workspace=str(folders),
                                          web_tools=True, effort=effort, **tuned)
    assert turn.error is None
    return (json.loads((hermes_bridge.profile_dir(context) / "config.yaml").read_text()),
            json.loads(fake_hermes.read_text()))


@pytest.mark.asyncio
async def test_only_a_tuned_claude_or_gemini_turn_names_its_passthrough_to_hermes(monkeypatch, fake_hermes, folders):
    monkeypatch.setenv("LITELLM_BASE_URL", PROXY)
    # Set in the server's environment, as a registration might: no turn but a tuned Claude or Gemini one passes on its own.
    monkeypatch.setenv(patch_hermes.CLAUDE_PROXY_HOST_ENV, "stale.example")
    monkeypatch.setenv(patch_hermes.GEMINI_PROXY_BASE_ENV, "https://stale.example/gemini/v1beta")
    monkeypatch.setenv(patch_hermes.CLAUDE_BINDING_ENV, "1")
    host = urlparse(PROXY).hostname

    seen = {}
    for label, model, tuned in [("tuned claude", "anthropic/claude-opus-4-7", True),
                                ("tuned bedrock claude", "bedrock/us.anthropic.claude-haiku-5-5", True),
                                ("tuned gemini", "gemini-4-neon", True),
                                ("tuned gpt", "openai/gpt-6.2-astra", True),
                                ("shipped claude", "anthropic/claude-opus-4-7", False),
                                ("shipped gemini", "gemini-4-neon", False)]:
        config, ran = await _turn(fake_hermes, folders, model, native_transports=tuned)
        provider = config["providers"]["litellm"]
        seen[label] = (provider["transport"], provider["api"], ran["env"][patch_hermes.CLAUDE_PROXY_HOST_ENV],
                       ran["env"][patch_hermes.CLAUDE_BINDING_ENV], ran["env"][patch_hermes.GEMINI_PROXY_BASE_ENV])

    # Claude off the passthrough keeps its thinking on the proxy but gets no binding: no beta goes with it there.
    assert seen == {"tuned claude": ("anthropic_messages", f"{PROXY}/anthropic", host, "1", None),
                    "tuned bedrock claude": ("anthropic_messages", f"{PROXY}/v1", host, None, None),
                    "tuned gemini": ("chat_completions", f"{PROXY}/gemini/v1beta", None, None, f"{PROXY}/gemini/v1beta"),
                    "tuned gpt": ("codex_responses", f"{PROXY}/v1", None, None, None),
                    "shipped claude": ("chat_completions", f"{PROXY}/v1", None, None, None),
                    "shipped gemini": ("chat_completions", f"{PROXY}/v1", None, None, None)}


@pytest.mark.parametrize("model, on_passthrough", [
    ("claude-opus-5-5", True), ("claude-sonnet-5-5", True), ("anthropic/claude-opus-4-7", True),
    ("bedrock/us.anthropic.claude-haiku-5-5", False), ("vertex_ai/claude-opus-5-5", False),
    ("anthropic/eu.claude-opus-5-5", False)])
@pytest.mark.parametrize("native", [False, True])
def test_claudes_thinking_is_bound_exactly_where_the_binding_beta_goes(model, on_passthrough, native):
    provider = _config(model, False, native_transports=native)["providers"]["litellm"]
    beta = (provider.get("extra_headers") or {}).get("anthropic-beta") == patch_hermes.CLAUDE_BINDING_BETA

    assert hermes_bridge.claude_passthrough(provider) is beta is (native and on_passthrough)


@pytest.mark.parametrize("model, vision", [
    ("claude-opus-5-5", True), ("gpt-6.1-terra", True), ("gemini-4-carbon", True), ("fireworks_ai/kimi-k3p1-pro", True),
    ("bedrock/us.amazon.ergo-1.0", False), ("global.amazon.ergo-1.0", False)])
def test_hermes_tuned_hands_images_to_every_model_but_a_text_only_one_and_shipped_leaves_it_to_hermes(model, vision):
    tuned, shipped = _config(model, False, native_transports=True), _config(model, False)

    assert (tuned["model"]["supports_vision"], tuned["agent"]["image_input_mode"]) == (
        vision, "native" if vision else "text")
    assert "supports_vision" not in shipped["model"] and "image_input_mode" not in shipped.get("agent", {})


def test_a_tuned_turn_without_disabled_tools_still_gets_its_image_settings():
    config = hermes_bridge.build_config("claude-opus-5-5", None, {}, None, Path("/skills"), ENVIRON, web_tools=True,
                                        native_transports=True)

    assert config["agent"] == {"image_input_mode": "native"}


@pytest.mark.asyncio
async def test_every_tuned_turn_and_no_other_has_hermes_send_mcp_files_as_tuned(monkeypatch, fake_hermes, folders):
    monkeypatch.setenv("LITELLM_BASE_URL", PROXY)
    monkeypatch.setenv(patch_hermes.MCP_FILES_ENV, "1")   # a stale value in the server's environment reaches no turn

    seen = {}
    for model in ("claude-opus-5-5", "fireworks_ai/kimi-k3p1-pro"):
        for tuned in (False, True):
            _, ran = await _turn(fake_hermes, folders, model, native_transports=tuned)
            seen[model, tuned] = ran["env"][patch_hermes.MCP_FILES_ENV]

    assert seen == {("claude-opus-5-5", False): None, ("claude-opus-5-5", True): "1",
                    ("fireworks_ai/kimi-k3p1-pro", False): None, ("fireworks_ai/kimi-k3p1-pro", True): "1"}


def _platform_check(environ_host: str | None, monkeypatch) -> types.ModuleType:
    """Hermes' endpoint module reduced to the edited check and stand-ins for what it calls, after the image's edit."""
    if environ_host is None:
        monkeypatch.delenv(patch_hermes.CLAUDE_PROXY_HOST_ENV, raising=False)
    else:
        monkeypatch.setenv(patch_hermes.CLAUDE_PROXY_HOST_ENV, environ_host)
    text = ("def base_url_hostname(url):\n    return (urlparse(url).hostname or '') if url else ''\n\n\n"
            "def _is_bedrock_runtime_endpoint(url):\n    return 'bedrock-runtime' in (url or '')\n\n\n"
            "def _is_vertex_ai_endpoint(url):\n    return 'aiplatform.googleapis.com' in (url or '')\n\n\n"
            "def _is_azure_anthropic_endpoint(url):\n    return False\n\n\n" + patch_hermes._PLATFORM_CHECK)
    module = types.ModuleType("anthropic_endpoints")
    module.urlparse = urlparse
    exec(patch_hermes.edited(text, patch_hermes.EDITS["agent/anthropic_endpoints.py"], "anthropic_endpoints"),
         module.__dict__)
    return module


def test_the_edited_check_takes_the_proxy_the_bridge_names_and_no_host_without_it(monkeypatch):
    unnamed = _platform_check(None, monkeypatch)
    assert not unnamed._is_claude_platform_endpoint(f"{PROXY}/v1")
    assert unnamed._is_claude_platform_endpoint("https://us-east5-aiplatform.googleapis.com/v1")

    named = _platform_check("litellm-proxy.ml.scale.com", monkeypatch)
    assert named._is_claude_platform_endpoint(f"{PROXY}/v1")
    assert not named._is_claude_platform_endpoint("https://litellm-proxy.ml.scale.com.evil.example/v1")
    assert not named._is_claude_platform_endpoint(None)


def _edited(name: str, text: str, monkeypatch, env: dict[str, str | None], count: int | None = None) -> types.ModuleType:
    """``text``, a stand-in for the Hermes file ``name`` holding the text the image edits, after its first ``count``
    edits (all by default), as a module, with the edits' variables as ``env`` sets them."""
    for variable, value in env.items():
        if value is None:
            monkeypatch.delenv(variable, raising=False)
        else:
            monkeypatch.setenv(variable, value)
    module = types.ModuleType(name)
    exec(patch_hermes.edited(text, patch_hermes.EDITS[name][:count], name), module.__dict__)
    return module


def _thinking(monkeypatch, host: str | None, binding: str | None) -> types.ModuleType:
    text = ("from typing import Any\n\n\n" + patch_hermes._THINKING_KWARGS_DEF
            + "    adaptive_effort = reasoning_config['effort']\n    if adaptive_effort:\n" + patch_hermes._ADAPTIVE_RETURN
            + "    return {}\n")
    return _edited("agent/anthropic_adapter.py", text, monkeypatch,
                   {patch_hermes.CLAUDE_PROXY_HOST_ENV: host, patch_hermes.CLAUDE_BINDING_ENV: binding})


def test_only_a_tuned_claude_turn_on_the_passthrough_binds_each_thinking_block_to_its_conversation(monkeypatch):
    adaptive = {"type": "adaptive", "display": "summarized"}
    binding = {"block_binding": {"prefix_mismatch_behavior": "drop_block"}}
    host = "litellm-proxy.ml.scale.com"

    def sent(host, bound):
        return _thinking(monkeypatch, host, bound)._thinking_kwargs({"effort": "max"}, "claude-opus-5-5", 128_000)

    assert sent(None, None) == {"thinking": adaptive, "output_config": {"effort": "max"}}
    # A tuned Claude turn off the passthrough (Bedrock, Vertex AI on /v1): the proxy's host, no binding.
    assert sent(host, None) == {"thinking": adaptive, "output_config": {"effort": "max"}}
    assert sent(host, "1") == {"thinking": {**adaptive, **binding}, "output_config": {"effort": "max"}}


GEMINI_BASE = f"{PROXY}/gemini/v1beta"
SKIP = "skip_thought_signature_validator"


def _gemini(monkeypatch, base: str | None) -> types.ModuleType:
    """The Gemini adapter's native check and the helpers the edits add, after the first two edits; the other three
    change the client's calls, which the wire check runs against Hermes itself."""
    text = ("from typing import Any, Optional\n_SKIP_SIGNATURE = " + repr(SKIP) + "\n\n\n"
            "def bare_gemini_model_id(model):\n    return model.removeprefix('gemini/')\n\n\n"
            "def is_vertex_express_base_url(url):\n    return 'aiplatform.googleapis.com' in url\n\n\n"
            + patch_hermes._NATIVE_CHECK_DEF
            + "    normalized = str(base_url or '').strip().rstrip('/').lower()\n" + patch_hermes._NATIVE_CHECK_RETURN)
    return _edited("agent/gemini_native_adapter.py", text, monkeypatch, {patch_hermes.GEMINI_PROXY_BASE_ENV: base},
                   count=2)


def test_hermes_takes_the_proxys_gemini_passthrough_as_geminis_own_api_only_on_a_tuned_gemini_turn(monkeypatch):
    unnamed = _gemini(monkeypatch, None)
    assert not unnamed.is_native_gemini_base_url(GEMINI_BASE)
    assert unnamed.is_native_gemini_base_url("https://generativelanguage.googleapis.com/v1beta")

    named = _gemini(monkeypatch, GEMINI_BASE)
    assert named.is_native_gemini_base_url(GEMINI_BASE)
    assert named.is_native_gemini_base_url(f"{GEMINI_BASE}/")
    assert named.is_native_gemini_base_url(f"{PROXY}/gemini")
    assert not named.is_native_gemini_base_url(f"{PROXY}/v1")
    assert not named.is_native_gemini_base_url(f"{PROXY}.evil.example/gemini/v1beta")


def test_a_tuned_gemini_turn_sends_its_effort_as_geminis_thinking_level_with_thoughts(monkeypatch):
    named = _gemini(monkeypatch, GEMINI_BASE)

    assert named._agentenv_thinking_config(GEMINI_BASE, "gemini-4-neon", "xhigh") == {
        "thinkingLevel": "xhigh", "includeThoughts": True}
    assert named._agentenv_thinking_config(GEMINI_BASE, "gemini-4-carbon", "High") == {
        "thinkingLevel": "high", "includeThoughts": True}
    assert named._agentenv_thinking_config(GEMINI_BASE, "gemini-4-neon", None) is None
    assert named._agentenv_thinking_config(f"{PROXY}/v1", "gemini-4-neon", "xhigh") is None
    assert _gemini(monkeypatch, None)._agentenv_thinking_config(GEMINI_BASE, "gemini-4-neon", "xhigh") is None


def test_effort_none_on_a_tuned_gemini_turn_is_hermes_own_thinking_off(monkeypatch):
    named = _gemini(monkeypatch, GEMINI_BASE)
    asked = []
    chat = types.ModuleType("agent.transports.chat_completions")
    chat._build_gemini_thinking_config = lambda model, config: asked.append((model, config)) or {"off": True}
    for name, module in (("agent", types.ModuleType("agent")), ("agent.transports", types.ModuleType("t")),
                         ("agent.transports.chat_completions", chat)):
        monkeypatch.setitem(sys.modules, name, module)

    assert named._agentenv_thinking_config(GEMINI_BASE, "gemini/gemini-4-neon", "none") == {"off": True}
    assert asked == [("gemini-4-neon", {"effort": "none"})]


def _hermes_modules(monkeypatch, gemini: types.ModuleType) -> None:
    """Hermes' ``agent`` package as the edited client builders import it: the edited Gemini adapter, with a stand-in
    for its client, and the auxiliary module's Gemini provider names."""
    gemini.GeminiNativeClient = lambda **kwargs: ("gemini", kwargs["base_url"])
    auxiliary = types.ModuleType("agent.auxiliary_client")
    auxiliary._GEMINI_NATIVE_PROVIDER_NAMES = {"gemini", "google"}
    for name, module in (("agent", types.ModuleType("agent")), ("agent.gemini_native_adapter", gemini),
                         ("agent.auxiliary_client", auxiliary)):
        monkeypatch.setitem(sys.modules, name, module)


def _client_builders(monkeypatch, base: str | None) -> tuple[types.ModuleType, types.ModuleType]:
    """Hermes' builders of the turn's client and of its auxiliary calls' client, reduced to the edited text."""
    _hermes_modules(monkeypatch, _gemini(monkeypatch, base))
    main = ("def _gemini_native_client(agent, client_kwargs, httpx_verify, *, reason, shared):\n"
            "    return ('gemini', client_kwargs['base_url'])\n\n\n"
            "def create_openai_client(agent, client_kwargs, *, reason='', shared=False):\n    httpx_verify = True\n"
            + patch_hermes._NATIVE_PROVIDER_GATE
            + "        client = _gemini_native_client(agent, client_kwargs, httpx_verify, reason=reason, shared=shared)\n"
              "        if client is not None:\n            return client\n"
              "    return ('openai', client_kwargs['base_url'])\n")
    auxiliary = ("def _openai_http_client_kwargs(base_url):\n    return {}\n\n\n"
                 "def _create_openai_client(*, api_key, base_url, **kwargs):\n" + patch_hermes._AUX_CLIENT
                 + "    return ('openai', base_url)\n")
    return (_edited("agent/agent_runtime_helpers.py", main, monkeypatch, {}),
            _edited("agent/auxiliary_client.py", auxiliary, monkeypatch, {}))


def test_hermes_builds_its_native_gemini_client_for_the_passthrough_only_on_a_tuned_gemini_turn(monkeypatch):
    custom = types.SimpleNamespace(provider="litellm")
    for base, client in [(GEMINI_BASE, "gemini"), (None, "openai")]:
        main, auxiliary = _client_builders(monkeypatch, base)
        assert main.create_openai_client(custom, {"base_url": GEMINI_BASE}) == (client, GEMINI_BASE)
        assert auxiliary._create_openai_client(api_key="k", base_url=GEMINI_BASE) == (client, GEMINI_BASE)
        assert main.create_openai_client(custom, {"base_url": f"{PROXY}/v1"}) == ("openai", f"{PROXY}/v1")
        assert auxiliary._create_openai_client(api_key="k", base_url=f"{PROXY}/v1") == ("openai", f"{PROXY}/v1")
        # Hermes' own Gemini provider keeps its native client.
        assert main.create_openai_client(types.SimpleNamespace(provider="gemini"), {"base_url": GEMINI_BASE})[0] == (
            "gemini")


def _turns(*model_parts) -> dict:
    """A request whose history is a user turn, then each model turn's parts, each answered with a function response."""
    contents = [{"role": "user", "parts": [{"text": "go"}]}]
    for parts in model_parts:
        contents += [{"role": "model", "parts": parts},
                     {"role": "user", "parts": [{"functionResponse": {"name": "todo_list", "response": {}}}]}]
    return {"contents": contents, "generationConfig": {"thinkingConfig": {"thinkingLevel": "xhigh"}}}


def test_a_refused_thought_signature_is_sent_again_once_with_its_turns_rebuilt_as_the_neutral_harness_does(monkeypatch):
    named = _gemini(monkeypatch, GEMINI_BASE)
    call = {"functionCall": {"name": "todo_list", "args": {}}}
    request = _turns([{"text": "thinking", "thought": True}, {**call, "thoughtSignature": "R1NJRy0"},
                      {**call, "thoughtSignature": "R1NJRy1"}],
                     [{"text": "only a thought", "thought": True}],
                     [{"text": "plain"}])
    refused = '{"error": {"code": 400, "message": "Corrupted thought signature.", "status": "INVALID_ARGUMENT"}}'

    rebuilt = named._agentenv_without_signatures(GEMINI_BASE, 400, refused, request)

    assert rebuilt == {**request, "contents": [
        request["contents"][0], {"role": "model", "parts": [{**call, "thoughtSignature": SKIP}, call]},
        request["contents"][2], request["contents"][4], request["contents"][5], request["contents"][6]]}
    # Once: the rebuilt request carries no signature to refuse again.
    assert named._agentenv_without_signatures(GEMINI_BASE, 400, refused, rebuilt) is None


@pytest.mark.parametrize("base, status, text", [
    (GEMINI_BASE, 400, "Request contains an invalid argument."),
    (GEMINI_BASE, 500, "thought_signature backend error"),
    (f"{PROXY}/v1", 400, "Corrupted thought signature."),
])
def test_any_other_refusal_or_endpoint_raises_as_hermes_does(monkeypatch, base, status, text):
    request = _turns([{"functionCall": {"name": "todo_list", "args": {}}, "thoughtSignature": "R1NJRy0"}])

    assert _gemini(monkeypatch, GEMINI_BASE)._agentenv_without_signatures(base, status, text, request) is None
    assert _gemini(monkeypatch, None)._agentenv_without_signatures(GEMINI_BASE, 400, "thought signature", request) is None


def _pdf(pages: list[str]) -> bytes:
    """A PDF of ``pages``, each page one line of text (an empty one has none), letter size."""
    font = 3 + 2 * len(pages)
    objs = ["<< /Type /Catalog /Pages 2 0 R >>",
            f"<< /Type /Pages /Kids [{' '.join(f'{3 + 2 * i} 0 R' for i in range(len(pages)))}] /Count {len(pages)} >>"]
    for i, text in enumerate(pages):
        stream = f"BT /F1 24 Tf 72 700 Td ({text}) Tj ET" if text else ""
        objs += [f"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Resources << /Font << /F1 {font} 0 R >> >> "
                 f"/Contents {4 + 2 * i} 0 R >>", f"<< /Length {len(stream)} >>\nstream\n{stream}\nendstream"]
    objs.append("<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>")
    out, offsets = b"%PDF-1.4\n", []
    for n, body in enumerate(objs, 1):
        offsets.append(len(out))
        out += f"{n} 0 obj\n{body}\nendobj\n".encode()
    xref = len(out)
    out += f"xref\n0 {len(objs) + 1}\n0000000000 65535 f \n".encode()
    out += b"".join(f"{o:010d} 00000 n \n".encode() for o in offsets)
    return out + f"trailer\n<< /Size {len(objs) + 1} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n".encode()


PDF_MIME, DOCX_MIME = "application/pdf", "application/vnd.openxmlformats-officedocument.wordprocessingml.document"
GMAIL_URI = "gmail:///attachment/liam%40gmail.com/att_0001"   # gmail_get_attachment's URI: the attachment id last


def _mcp_content(monkeypatch, tmp_path, files: bool, takes_images: bool = True) -> types.ModuleType:
    """Hermes' MCP content renderer after the image's edits, reduced to what they touch: the file's name from the URI's
    last segment (Hermes' own fallback for an empty one), the blob cached under it, and Hermes' line naming the file;
    its cache writes files under ``tmp_path`` and its native-image gate says ``takes_images``."""
    text = ("import logging\nimport mimetypes\nfrom pathlib import Path\nfrom typing import Optional\n"
            "logger = logging.getLogger('mcp')\n_MCP_HARD_RESULT_CAP_CHARS = 2_000_000\nCACHE = Path(" + repr(str(tmp_path))
            + ")\n\n\ndef _base_mime(mime_type):\n    return str(mime_type or '').split(';', 1)[0].strip().lower()\n\n\n"
            "def _write_block_cache(writer, what, skip_label, data, name=None, ext='', unavailable='', failed=''):\n"
            "    path = CACHE / (f'doc_{len(list(CACHE.iterdir()))}_{name}' if name else f'img_{len(list(CACHE.iterdir()))}{ext}')\n"
            "    path.write_bytes(data)\n    return str(path), ''\n\n\n"
            + patch_hermes._RESOURCE_NAME_DEF
            + "    name = uri.rsplit('/', 1)[-1]\n"
              "    return name or f\"resource{mimetypes.guess_extension(_base_mime(mime_type)) or '.bin'}\"\n\n\n"
            + patch_hermes._RESOURCE_RENDER_DEF
            + "    raw_bytes, uri, mime = block\n    kind = mime or 'unknown type'\n"
              "    path, err = _write_block_cache(\n"
              "        \"cache_document_from_bytes\", \"embedded resource\", \"resource\", "
            + patch_hermes._RESOURCE_CACHE_NAME + "\n    )\n" + patch_hermes._RESOURCE_SAVED)
    vision = types.ModuleType("tools.vision_tools")
    vision._should_use_native_vision_fast_path = lambda: takes_images
    monkeypatch.setitem(sys.modules, "tools", types.ModuleType("tools"))
    monkeypatch.setitem(sys.modules, "tools.vision_tools", vision)
    return _edited("tools/mcp_tool_content.py", text, monkeypatch, {patch_hermes.MCP_FILES_ENV: "1" if files else None})


@pytest.mark.parametrize("uri, mime, raw, tuned_name", [
    (GMAIL_URI, PDF_MIME, b"%PDF-1.4 x", "att_0001.pdf"),
    (GMAIL_URI, "application/octet-stream", b"%PDF-1.4 x", "att_0001.pdf"),   # a PDF by its bytes, whatever its label
    (GMAIL_URI, DOCX_MIME, b"PK\x03\x04", "att_0001.docx"),
    (GMAIL_URI, "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet", b"PK", "att_0001.xlsx"),
    (GMAIL_URI, "application/vnd.openxmlformats-officedocument.presentationml.presentation", b"PK", "att_0001.pptx"),
    (GMAIL_URI, "text/csv", b"a,b", "att_0001.csv"),
    ("file:///home/kennel.docx", "application/octet-stream", b"PK\x03\x04", "kennel.docx"),
    ("file:///home/Report.PDF", PDF_MIME, b"%PDF-1.4 x", "Report.PDF"),
    ("file:///home/photo.jpeg", "image/jpeg", b"\xff\xd8\xff", "photo.jpeg"),
    ("file:///home/notes.txt", PDF_MIME, b"%PDF-1.4 x", "notes.txt.pdf"),
    (GMAIL_URI, "application/x-agentenv-unknown", b"??", "att_0001"),
    (GMAIL_URI, "", b"??", "att_0001"),
])
def test_a_tuned_turn_caches_an_mcp_file_under_its_types_extension_and_shipped_as_hermes_does(
        monkeypatch, tmp_path, uri, mime, raw, tuned_name):
    def cached(files: bool) -> str:
        (tmp_path / str(files)).mkdir()
        line = _mcp_content(monkeypatch, tmp_path / str(files), files)._render_mcp_resource_block((raw, uri, mime))
        return re.search(r"saved to \S+/doc_\d+_(.+) \(", line).group(1)

    assert (cached(False), cached(True)) == (uri.rsplit("/", 1)[-1], tuned_name)


def _fake_poppler(monkeypatch, tmp_path, pages: list[str]) -> Path:
    """pdftotext and pdftoppm stand-ins first on PATH: the text of ``pages`` as pdftotext writes it (a form feed after
    each page), and a PNG a page asked for, of as many pages as there are; each logs its arguments."""
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    log = tmp_path / "poppler.log"
    text = "".join(f"{page}\f" for page in pages)
    (bin_dir / "pdftotext").write_text(
        f"#!{sys.executable}\nimport sys\nopen({str(log)!r}, 'a').write(' '.join(sys.argv[1:]) + '\\n')\n"
        f"open(sys.argv[-1], 'w').write({text!r})\n")
    (bin_dir / "pdftoppm").write_text(
        f"#!{sys.executable}\nimport sys\nopen({str(log)!r}, 'a').write(' '.join(sys.argv[1:]) + '\\n')\n"
        f"last = min(int(sys.argv[sys.argv.index('-l') + 1]), {len(pages)})\n"
        "for i in range(1, last + 1):\n"
        "    open(f'{sys.argv[-1]}-{i}.png', 'wb').write(b'\\x89PNG\\r\\n\\x1a\\n' + bytes([i]))\n")
    for name in ("pdftotext", "pdftoppm"):
        (bin_dir / name).chmod(0o755)
    monkeypatch.setenv("PATH", f"{bin_dir}{os.pathsep}{os.environ['PATH']}")
    return log


def test_a_tuned_pdf_result_carries_each_pages_text_and_images_of_its_first_three_pages(monkeypatch, tmp_path):
    log = _fake_poppler(monkeypatch, tmp_path, ["Kennel invoice  ", "", "Night | Price", "The code is HERON-4471.", "End"])
    (tmp_path / "cache").mkdir()
    content, images = _mcp_content(monkeypatch, tmp_path / "cache", files=True), []

    line = content._render_mcp_resource_block((_pdf(["a"]), GMAIL_URI, PDF_MIME), "gmail", images)

    assert [Path(p).read_bytes()[-1] for p in images] == [1, 2, 3]
    saved, label, *blocks = line.split("\n", 2)[:2] + line.split("\n", 2)[2].split("\n\n")
    assert saved.startswith("[MCP resource saved to ") and saved.endswith("att_0001.pdf (application/pdf, 576 bytes) — "
                                                                           "read it with read_file or terminal tools]")
    assert label == ("[PDF, 5 pages: the text of each page, and an image of pages 1 to 3, attached after this result in "
                     "order; pages 4 to 5 are text only: Hermes tuned sends images of a PDF's first 3 pages, as the "
                     "neutral harness does a tool's.]")
    assert blocks == [f"[Page 1 of 5]\nKennel invoice\nMEDIA:{images[0]}",
                      f"[Page 2 of 5]\n(no text on this page: likely a scanned image; its image follows)\nMEDIA:{images[1]}",
                      f"[Page 3 of 5]\nNight | Price\nMEDIA:{images[2]}",
                      "[Page 4 of 5]\nThe code is HERON-4471.", "[Page 5 of 5]\nEnd"]
    totext, toppm = log.read_text().splitlines()
    assert totext.startswith("-layout -enc UTF-8 -eol unix ") and totext.split()[-2].endswith("att_0001.pdf")
    assert toppm.split()[:7] == ["-png", "-scale-to", "1568", "-f", "1", "-l", "3"]


def test_a_tuned_pdf_result_for_a_model_that_takes_no_images_is_its_text(monkeypatch, tmp_path):
    log = _fake_poppler(monkeypatch, tmp_path, ["One", "Two"])
    (tmp_path / "cache").mkdir()
    content, images = _mcp_content(monkeypatch, tmp_path / "cache", files=True, takes_images=False), []

    line = content._render_mcp_resource_block((_pdf(["a"]), GMAIL_URI, PDF_MIME), "gmail", images)

    assert line.split("\n", 1)[1] == ("[PDF, 2 pages: the text of each page (no page images: this model takes no images "
                                      "in tool results).]\n[Page 1 of 2]\nOne\n\n[Page 2 of 2]\nTwo")
    assert images == [] and "-png" not in log.read_text()


def test_a_shipped_pdf_result_is_hermes_line_alone(monkeypatch, tmp_path):
    log = _fake_poppler(monkeypatch, tmp_path, ["One"])
    (tmp_path / "cache").mkdir()
    content, images = _mcp_content(monkeypatch, tmp_path / "cache", files=False), []

    line = content._render_mcp_resource_block((_pdf(["a"]), GMAIL_URI, PDF_MIME), "gmail", images)

    assert re.fullmatch(r"\[MCP resource saved to \S+/doc_0_att_0001 \(application/pdf, 576 bytes\) — read it with "
                        r"read_file or terminal tools\]", line)
    assert images == [] and not log.exists()


def test_a_tuned_pdf_result_says_why_it_has_no_text(monkeypatch, tmp_path):
    monkeypatch.setattr(shutil, "which", lambda name: None)
    (tmp_path / "cache").mkdir()
    content = _mcp_content(monkeypatch, tmp_path / "cache", files=True)

    line = content._render_mcp_resource_block((_pdf(["a"]), GMAIL_URI, PDF_MIME), "gmail", [])

    assert line.endswith("att_0001.pdf (application/pdf, 576 bytes) — read it with read_file or terminal tools]\n"
                         "[Its text couldn't be extracted: there is no pdftotext here.]")


@pytest.mark.skipif(not (shutil.which("pdftotext") and shutil.which("pdftoppm")), reason="needs poppler-utils")
def test_a_tuned_pdf_result_on_poppler_itself(monkeypatch, tmp_path):
    content, images = _mcp_content(monkeypatch, tmp_path, files=True), []

    line = content._render_mcp_resource_block((_pdf(["Kennel invoice", "", "The code is HERON-4471."]), GMAIL_URI,
                                               "application/octet-stream"), "gmail", images)

    pages = line.split("\n", 2)[2].split("\n\n")
    assert [page.split("\n")[:2] for page in pages] == [
        ["[Page 1 of 3]", "Kennel invoice"], ["[Page 2 of 3]", "(no text on this page: likely a scanned image; its "
                                              "image follows)"], ["[Page 3 of 3]", "The code is HERON-4471."]]
    sizes = [(int.from_bytes(Path(p).read_bytes()[16:20], "big"), int.from_bytes(Path(p).read_bytes()[20:24], "big"))
             for p in images]
    assert sizes == [(1212, 1568)] * 3   # a letter page, 1568 px on its long edge


def _handler(monkeypatch, files: bool) -> types.ModuleType:
    """Hermes' MCP tool call after the image's edits, reduced to its render step: which thread renders the result."""
    text = ("import asyncio\nimport threading\nfrom tools.mcp_tool_content import (\n"
            + patch_hermes._HANDLER_IMPORT + "\n\ndef _render_call_tool_result(result, server_name, image_paths):\n"
            "    return threading.current_thread().name\n\n\ndef _render_mcp_resource_block(*args):\n    return args\n\n\n"
            "def render_block(block, server_name, image_paths):\n    return None " + patch_hermes._RENDER_BLOCK
            + "\n\nasync def _call(result, server_name, image_paths):\n" + patch_hermes._RENDER_RESULT)
    content = types.ModuleType("tools.mcp_tool_content")
    content._truncate_mcp_text_result = None
    content._agentenv_mcp_files = lambda: files
    monkeypatch.setitem(sys.modules, "tools", types.ModuleType("tools"))
    monkeypatch.setitem(sys.modules, "tools.mcp_tool_content", content)
    return _edited("tools/mcp_tool_handlers.py", text, monkeypatch, {})


@pytest.mark.parametrize("files", [False, True])
def test_a_tuned_tool_result_is_rendered_off_the_mcp_loop_with_its_images_list(monkeypatch, files):
    handler = _handler(monkeypatch, files)
    images: list = []

    assert handler.render_block("block", "gmail", images) == ("block", "gmail", images)
    assert (asyncio.run(handler._call(None, "gmail", images)) == threading.main_thread().name) is not files


@pytest.mark.parametrize("times", [0, 2])
def test_the_edit_fails_unless_its_text_occurs_exactly_once(times):
    text = "header\n" + patch_hermes._PLATFORM_CHECK * times

    with pytest.raises(ValueError, match=f"{times} times, not once"):
        patch_hermes.edited(text, patch_hermes.EDITS["agent/anthropic_endpoints.py"], "agent/anthropic_endpoints.py")


def test_the_edit_was_read_against_the_hermes_the_image_installs():
    pinned = re.search(r"^ARG HERMES_COMMIT=(\w+)$", (AGENT_DIR / "Dockerfile").read_text(), re.MULTILINE).group(1)

    assert patch_hermes.PATCH_HERMES_COMMIT == pinned, (
        "Hermes moved: check that each file patch_hermes.EDITS names still holds the text its edits replace and that "
        "they still do what they did (the wire check), then move PATCH_HERMES_COMMIT")


def test_the_build_edits_hermes_and_installs_the_anthropic_extra_at_hermes_lock():
    dockerfile = (AGENT_DIR / "Dockerfile").read_text()

    assert "python3 patch_hermes.py /opt/hermes" in dockerfile
    assert "anthropic==0.87.0 docstring-parser==0.18.0" in dockerfile
