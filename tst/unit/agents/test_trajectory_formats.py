"""Every bundled agent declares its trajectory's native format, so its card offers it as ``formats``, ``native`` and
``default``, the SDK holds its log and returned native trajectories to it, and every read it serves names it. An agent
that left ``native`` out would keep serving trajectories its card can't describe. One with an ATIF adapter offers atif/1
too, after native."""
import importlib
from pathlib import Path

import pytest
from agentenv_protocol.a2a_agent import TRAJECTORY_V1

import agent_env
from tst.util.atif_recorded import SERVES_ATIF

AGENTS_DIR = Path(agent_env.__file__).parent / "agents" / "agents"
REPO = Path(__file__).resolve().parents[3]
#: Each bundled agent's native format, and where its tests import the module holding its agent class.
AGENTS = {
    "antigravity": ("antigravity-sdk/1", "tst.unit.agents.antigravity.agent", "a2a_server"),
    "browser-use": ("browser-use-messages/1", "tst.unit.agents.browser_use.agent", "a2a_server"),
    "claude-code": ("claude-code-stream-json/1", "tst.unit.agents.claude_code.agent", "a2a_server"),
    "codex": ("codex-exec-json/1", "tst.unit.agents.codex.agent", "a2a_server"),
    "gemini": ("gemini-stream-json/1", "tst.unit.agents.gemini.agent", "a2a_server"),
    "grok-build": ("grok-streaming-json/1", "tst.unit.agents.grok_build.agent", "a2a_server"),
    "hermes": ("hermes-hook-events/1", "tst.unit.agents.hermes.agent", "a2a_server"),
    "letta-code": ("letta-code-events/1", "tst.unit.agents.letta_code.agent", "a2a_server"),
    "mistral-vibe": ("mistral-vibe-events/1", "tst.unit.agents.mistral_vibe.agent", "a2a_server"),
    "muse-code": ("muse-exec-json/1", "tst.unit.agents.muse_code.agent", "a2a_server"),
    "opencode": ("opencode-events/1", "tst.unit.agents.opencode.agent", "a2a_server"),
    "openhands": ("openhands-events/v1", "tst.unit.agents.openhands.agent", "openhands_agent"),
    "pi": ("pi-json-events/v1", "tst.unit.agents.pi.agent", "pi_agent"),
    "prime-agent": ("prime-agent-json/1", "tst.unit.agents.prime_agent.agent", "a2a_server"),
    "proxy": ("agentenv-proxy/v1", "tst.unit.agents.proxy.agent", "a2a_server"),
    "pydantic-ai": ("pydantic-ai-messages/v1", "tst.unit.agents.pydantic_ai.agent", "pydantic_ai_agent"),
}


def _trajectory(module) -> object:
    """The trajectory activation of the agent class the module itself declares."""
    (agent,) = [value for value in vars(module).values() if isinstance(value, type)
                and value.__module__ == module.__name__ and "_agentenv_a2a_definition" in vars(value)]
    (activation,) = [a for a in vars(agent)["_agentenv_a2a_definition"].extensions if a.definition is TRAJECTORY_V1]
    return activation


def test_every_bundled_agent_is_listed():
    folders = sorted(path.parent.name for path in AGENTS_DIR.glob("*/requirements.txt"))
    assert folders == sorted(AGENTS)


@pytest.mark.parametrize("agent", sorted(SERVES_ATIF))
def test_an_agent_offering_atif_has_recorded_runs_to_convert_offline(agent):
    """``tst/integration/agent/atif_offline_test.py`` converts each one's recorded runs through its image."""
    package = agent.replace("-", "_")
    assert agent in AGENTS
    assert any((REPO / "tst" / "data" / f"{package}_atif").glob("*.expected.json"))
    assert (REPO / "tst" / "unit" / "agents" / package / f"test_{package}_atif_recorded.py").is_file()


@pytest.mark.parametrize("agent", sorted(AGENTS))
def test_a_bundled_agent_declares_its_native_trajectory_format(agent):
    native, loader, attribute = AGENTS[agent]
    activation = _trajectory(getattr(importlib.import_module(loader), attribute))
    assert activation.options["native"] == native
    formats = [native, "atif/1"] if agent in SERVES_ATIF else [native]
    assert dict(activation.wire_params) == {"formats": formats, "native": native, "default": native}

