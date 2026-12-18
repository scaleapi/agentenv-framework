"""A selection of Hermes' own tools, as the toolsets the profile's agent.disabled_toolsets turns off: a list turns off
the toolsets whose tools it names, ``only`` every toolset but those it keeps, and ``"*"`` all of them; the last two, like
``web_tools`` False, turn the web's off too. The MCP servers agent-env gives the agent stay with any selection. The
card's agent-config takes the field, so deploy_agent accepts a selection for hermes, and a tool Hermes doesn't have, or
part of a toolset, is refused. The tool names are those of the Hermes commit the Dockerfile pins."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import pytest
from agentenv_protocol.a2a_agent import BuiltinTools

from agent_env.a2a_agent import A2AAgent
from agent_env.task_step.task_steps.deploy_agent import _check_builtin_tools, _web_tools_from_selection
from tst.unit.agents.hermes.agent import AGENT_DIR, a2a_server, hermes_bridge
from tst.unit.agents.hermes.conftest import result

_WEB = ["web", "search", "browser", "x_search"]
_ALL = ["terminal", "file", "code_execution", "delegation", "cronjob", "memory", "session_search", "skills", "todo",
        "clarify", "vision", "image_gen", "tts", "computer_use", "connections", "kanban"]


def _off(selection: dict | None, web_tools: bool = True) -> list[str]:
    config = a2a_server.HermesConfig(builtin_tools=selection, web_tools=web_tools)
    return hermes_bridge.disabled_toolsets(config.builtin_tools, web_tools=config.web_tools)


@pytest.mark.parametrize("selection, off", [
    (None, []),
    ({"disable": []}, []),
    ({"disable": ["cronjob_manage"]}, ["cronjob"]),
    ({"disable": ["delegate_task"]}, ["delegation"]),
    ({"disable": ["cronjob_manage", "delegate_task"]}, ["delegation", "cronjob"]),
    ({"disable": ["terminal", "process_manage"]}, ["terminal"]),
    ({"disable": "*"}, [*_ALL, *_WEB]),
    ({"only": []}, [*_ALL, *_WEB]),
    ({"only": ["read_file", "write_file", "patch", "search_files", "todo_list"]},
     [name for name in _ALL if name not in ("file", "todo")] + _WEB),
], ids=["no-selection", "empty-list", "cron", "delegation", "cron-and-delegation", "shell", "all", "only-nothing",
        "only-files-and-todo"])
def test_a_selection_is_the_toolsets_it_turns_off(selection, off):
    assert _off(selection) == off


@pytest.mark.parametrize("selection", [None, {"disable": ["cronjob_manage"]}, {"disable": "*"}, {"only": ["memory"]}],
                         ids=["no-selection", "disable-list", "all", "only"])
def test_web_tools_off_turns_the_web_toolsets_off_once_on_top_of_any_selection(selection):
    off = _off(selection, web_tools=False)

    assert [name for name in off if name in _WEB] == _WEB
    assert [name for name in off if name not in _WEB] == [name for name in _off(selection) if name not in _WEB]


@pytest.mark.parametrize("selection, match", [
    ({"disable": ["terminal"]}, "process_manage, terminal on and off together"),
    ({"only": ["read_file"]}, "on and off together"),
    ({"disable": ["web_search"]}, "web_search"),
    ({"only": ["Bash"]}, "Bash"),
    ({"disable": "*", "only": ["memory"]}, "exactly one"),
    ({}, "exactly one"),
])
def test_an_invalid_selection_is_refused(selection, match):
    with pytest.raises(ValueError, match=match):
        a2a_server.HermesConfig(builtin_tools=selection)


def test_the_card_takes_builtin_tools_so_deploy_agent_accepts_a_selection(hermes):
    extension = A2AAgent.find_extension(hermes.card, A2AAgent.EXT_AGENT_CONFIG)

    assert "builtin_tools" in extension["params"]["methods"]["set"]["request"]["supported"]
    _check_builtin_tools(extension, "hermes", {"disable": "*"})
    _check_builtin_tools(extension, "hermes", {"disable": ["cronjob_manage", "delegate_task"]})
    _check_builtin_tools(extension, "hermes", {"only": ["terminal", "process_manage"]})
    with pytest.raises(RuntimeError, match="can't take builtin_tools"):
        _check_builtin_tools(extension, "hermes", {"disable": ["Bash"]})


def test_another_agents_web_tool_in_a_selection_turns_hermes_web_tools_off(hermes):
    """Hermes' web tools aren't selectable, so deploy_agent takes another agent's web tool name as web_tools False,
    which turns Hermes' web toolsets off."""
    extension = A2AAgent.find_extension(hermes.card, A2AAgent.EXT_AGENT_CONFIG)

    assert _web_tools_from_selection(extension, {"disable": ["web_search", "cronjob_manage"]}) == (
        {"disable": ["cronjob_manage"]}, True)
    assert _web_tools_from_selection(extension, {"disable": ["WebFetch"]}) == (None, True)


def test_the_selection_has_the_protocols_schema():
    def untitled(schema: Any) -> Any:
        if isinstance(schema, dict):
            return {k: untitled(v) for k, v in schema.items() if k not in ("title", "description")}
        return [untitled(v) for v in schema] if isinstance(schema, list) else schema

    assert untitled(hermes_bridge.HermesTools.model_json_schema()) == untitled(
        BuiltinTools[hermes_bridge.HermesTool].model_json_schema())


def test_every_tool_is_in_one_toolset():
    named = [tool for tools in hermes_bridge._TOOLSETS.values() for tool in tools]

    assert sorted(named) == sorted(hermes_bridge.HermesTool.__args__)


def test_the_tool_names_are_those_of_the_hermes_commit_the_dockerfile_pins():
    pinned = re.search(r"^ARG HERMES_COMMIT=(\w+)$", (AGENT_DIR / "Dockerfile").read_text(), re.MULTILINE).group(1)

    assert hermes_bridge.TOOLSETS_COMMIT == pinned, (
        "Hermes moved: record the toolsets of its toolsets.py (the hermes-cli core tools but the web's) in _TOOLSETS "
        "and HermesTool, then move TOOLSETS_COMMIT")


@pytest.mark.asyncio
async def test_a_selection_set_by_agent_config_reaches_the_turn_and_reads_back(monkeypatch, hermes):
    calls = []

    async def stand_in(**kwargs):
        calls.append(kwargs)
        return result()

    monkeypatch.setattr(a2a_server, "run_hermes", stand_in)
    async with hermes.client() as client:
        await hermes.send(client, "one")
        assert (await client.post("/ext/agent-config", json={"builtin_tools": {"disable": "*"}})).status_code == 200
        read_back = (await client.get("/ext/agent-config")).json()["config"]["builtin_tools"]
        refused = await client.post("/ext/agent-config", json={"builtin_tools": {"only": ["no-such-tool"]}})
        await hermes.send(client, "two")

    assert {key: value for key, value in read_back.items() if value is not None} == {"disable": "*"}
    assert refused.status_code == 400
    assert calls[0]["builtin_tools"] is None
    assert calls[1]["builtin_tools"] == hermes_bridge.HermesTools(disable="*")


@pytest.mark.asyncio
async def test_the_turns_profile_turns_the_selected_toolsets_off_and_keeps_the_mcp_servers(monkeypatch, fake_hermes,
                                                                                          folders):
    monkeypatch.setenv("LITELLM_BASE_URL", "https://litellm.example.com")
    servers = {"env": {"url": "https://mcp.example/mcp", "headers": {"X-Key": "k"}}}

    async def turn(context_id: str, selection: dict | None) -> dict:
        tools = a2a_server.HermesConfig(builtin_tools=selection).builtin_tools
        await hermes_bridge.run_hermes(prompt="go", context_id=context_id, workspace=str(folders), web_tools=True,
                                       mcp_servers=servers, builtin_tools=tools)
        return json.loads((hermes_bridge.profile_dir(context_id) / "config.yaml").read_text())

    plain = await turn("ctx-plain", None)
    limited = await turn("ctx-limited", {"disable": ["cronjob_manage", "delegate_task"]})

    assert "agent" not in plain
    assert limited["agent"] == {"disabled_toolsets": ["delegation", "cronjob"]}
    assert limited["mcp_servers"] == plain["mcp_servers"] and set(plain["mcp_servers"]) >= {"env"}


def test_the_profile_config_takes_the_selection(tmp_path: Path):
    config = hermes_bridge.build_config("m", None, {}, None, tmp_path, {"LITELLM_BASE_URL": "x"}, web_tools=False,
                                        builtin_tools=hermes_bridge.HermesTools(disable=["cronjob_manage"]))

    assert config["agent"] == {"disabled_toolsets": ["cronjob", *_WEB]}
