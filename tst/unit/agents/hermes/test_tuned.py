"""Two variants from one image. Hermes as shipped is the image with none of Hermes tuned's settings: its profile config is
the one the bridge wrote before they existed, byte for byte. Hermes tuned turns on, by agent-config or by a
registration's environment, native transports (Claude through Anthropic's Messages API with its signed thinking replayed
through the proxy, GPT, Grok and Muse through OpenAI's Responses API, each model sent its family's level of the run's
effort), the model's real window, and a compaction threshold; each writes its own setting. The image's edit to Hermes for the first is tied to the Hermes commit it was read against."""

from __future__ import annotations

import importlib.util
import json
import re
import sys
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
    assert tuned["model"] == {**shipped["model"], "context_length": 400_000}
    assert tuned["compression"] == {"threshold": 0.75}
    changed = {"providers", "model", "compression"}
    assert {k: v for k, v in tuned.items() if k not in changed} == {k: v for k, v in shipped.items() if k not in changed}
    assert {**tuned["providers"]["litellm"], "transport": "chat_completions"} == shipped["providers"]["litellm"]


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
    for name in ("WORKSPACE_DIR", "INPUTS_DIR", "SKILLS_DIR"):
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
async def test_only_a_tuned_claude_turn_names_the_proxy_to_hermes_as_a_claude_platform(monkeypatch, fake_hermes,
                                                                                    folders):
    monkeypatch.setenv("LITELLM_BASE_URL", PROXY)
    # Set in the server's environment, as a registration might: no turn but a tuned Claude one passes it on.
    monkeypatch.setenv(patch_hermes.CLAUDE_PROXY_HOST_ENV, "stale.example")
    host = urlparse(PROXY).hostname

    seen = {}
    for label, model, tuned in [("tuned claude", "anthropic/claude-opus-4-7", True),
                                ("tuned gpt", "openai/gpt-6.2-astra", True),
                                ("shipped claude", "anthropic/claude-opus-4-7", False)]:
        config, ran = await _turn(fake_hermes, folders, model, native_transports=tuned)
        seen[label] = (config["providers"]["litellm"]["transport"], ran["env"][patch_hermes.CLAUDE_PROXY_HOST_ENV])

    assert seen == {"tuned claude": ("anthropic_messages", host), "tuned gpt": ("codex_responses", None),
                    "shipped claude": ("chat_completions", None)}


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


@pytest.mark.parametrize("times", [0, 2])
def test_the_edit_fails_unless_its_text_occurs_exactly_once(times):
    text = "header\n" + patch_hermes._PLATFORM_CHECK * times

    with pytest.raises(ValueError, match=f"{times} times, not once"):
        patch_hermes.edited(text, patch_hermes.EDITS["agent/anthropic_endpoints.py"], "agent/anthropic_endpoints.py")


def test_the_edit_was_read_against_the_hermes_the_image_installs():
    pinned = re.search(r"^ARG HERMES_COMMIT=(\w+)$", (AGENT_DIR / "Dockerfile").read_text(), re.MULTILINE).group(1)

    assert patch_hermes.PATCH_HERMES_COMMIT == pinned, (
        "Hermes moved: check that agent/anthropic_endpoints.py's _is_claude_platform_endpoint is still the text "
        "patch_hermes.py edits and that the proxy still keeps Claude's thinking, then move PATCH_HERMES_COMMIT")


def test_the_build_edits_hermes_and_installs_the_anthropic_extra_at_hermes_lock():
    dockerfile = (AGENT_DIR / "Dockerfile").read_text()

    assert "python3 patch_hermes.py /opt/hermes" in dockerfile
    assert "anthropic==0.87.0 docstring-parser==0.18.0" in dockerfile
