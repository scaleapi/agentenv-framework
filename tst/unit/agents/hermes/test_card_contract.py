"""The Agent Card agent-env negotiates against: the wrapper's identity and extensions, clock/v1 in an image that runs the
clock follower, as the image does, and the card as agent-env reads it, by importing the server."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
from agentenv_protocol.computer import clock as follower

from agent_env.a2a_agent import clock as agent_clock
from tst.unit.agents.hermes.agent import AGENT_DIR, PYTHONPATH, a2a_server, hermes_bridge
from tst.unit.agents.hermes.conftest import Harness


def _methods(card: dict) -> dict[str, list[str]]:
    return {ext["uri"]: sorted((ext.get("params") or {}).get("methods") or {}) for ext in card["capabilities"]["extensions"]}


def test_identity(hermes):
    card = hermes.card
    assert {key: card[key] for key in ("name", "version", "defaultInputModes", "defaultOutputModes")} == {
        "name": "Hermes Agent",
        "version": "1.0.0",
        "defaultInputModes": ["text", "image/png", "image/jpeg", "image/gif", "image/webp", "application/pdf"],
        "defaultOutputModes": ["text"],
    }
    assert [skill["id"] for skill in card["skills"]] == ["hermes"]


def test_the_extensions_are_the_wrappers(hermes):
    assert _methods(hermes.card) == {
        "urn:agentenv:agent-config/v1": ["get", "set"],
        "urn:agentenv:mcp-config/v1": ["add", "list"],
        "urn:agentenv:trajectory/v1": ["convert", "get", "media", "prescribe"],
        "urn:agentenv:attribution-probe/v1": ["probe"],
        "urn:agentenv:peer-agents/v1": ["list", "set"],
        "urn:agentenv:skill-config/v1": ["add", "list"],
        "urn:agentenv:snapshot/v1": ["load", "save"],
        "urn:agentenv:staging/v1": [],
    }


@pytest.mark.parametrize("image_runs_the_follower", [True, False])
def test_in_an_image_that_runs_the_clock_follower_the_card_serves_clock_sync_time(monkeypatch, tmp_path,
                                                                                image_runs_the_follower):
    """sync_env_clock has an agent follow only when its card serves clock/v1's sync_time, and refuses it under
    require_agent_clock otherwise (not_advertised); the protocol's framework serves it where the image has the
    follower, as the Dockerfile installs it."""
    installed = Path(follower.FOLLOWER)
    if image_runs_the_follower:
        (tmp_path / installed.name).write_text("")
    monkeypatch.setattr(follower, "FOLLOWER", str(tmp_path / installed.name))
    monkeypatch.setattr(follower, "DISK_GUEST", str(tmp_path / "image.env"))
    monkeypatch.setattr(follower, "CONFIG", str(tmp_path / "follower.json"))

    card = Harness(a2a_server.HermesAgent()).card
    method, _ = agent_clock._sync_time(SimpleNamespace(a2a_card=card))

    assert _methods(card).get("urn:agentenv:clock/v1") == (["sync_time"] if image_runs_the_follower else None)
    if image_runs_the_follower:  # what follow() needs to declare it a follower, the task's zone included
        assert {*agent_clock.FOLLOWER_FIELDS, "timezone"} <= agent_clock._fields(method)
    else:
        assert method is None
    assert f"COPY clock/clockpage.py clock/{installed.name} {installed.parent}/" in (AGENT_DIR / "Dockerfile").read_text()


def test_the_card_offers_atif_beside_the_hook_events_which_stay_the_default(hermes):
    (trajectory,) = [ext for ext in hermes.card["capabilities"]["extensions"]
                     if ext["uri"] == "urn:agentenv:trajectory/v1"]
    assert trajectory["params"]["formats"] == ["hermes-hook-events/1", "atif/1"]
    assert trajectory["params"]["native"] == trajectory["params"]["default"] == "hermes-hook-events/1"


@pytest.mark.asyncio
async def test_the_attribution_probe_reads_back_what_the_last_turn_sent(monkeypatch, hermes):
    monkeypatch.setattr(hermes_bridge, "_last_attribution", {"project_id": None, "task_id": None,
                                                             "last_seen_at_utc": None})
    hermes_bridge._record_attribution("p-1", "t-1")

    async with hermes.client() as client:
        probed = (await client.post("/ext/attribution-probe")).json()

    assert probed["last_seen_attribution"] == {"project_id": "p-1", "task_id": "t-1"}
    assert probed["last_seen_at_utc"]


def test_the_card_is_read_by_importing_agent_card():
    """agent-env imports AGENT_CARD from the image with no agent environment, and parses its stdout as the card."""
    script = "import json; from a2a_server import AGENT_CARD; print(json.dumps(AGENT_CARD.model_dump(mode='json')))"
    env = {**{key: value for key, value in os.environ.items() if not key.startswith("LITELLM_")},
           "PYTHONPATH": PYTHONPATH}
    out = subprocess.run([sys.executable, "-c", script], cwd=AGENT_DIR, env=env, capture_output=True, text=True,
                         check=True)

    assert json.loads(out.stdout)["name"] == "Hermes Agent"


@pytest.mark.asyncio
async def test_errors_are_answered_with_a_detail_body(hermes):
    async with hermes.client() as client:
        response = await client.post("/ext/snapshot", json={"context_id": "never-ran", "objects": {
            "trajectory": {"media_type": "application/octet-stream", "max_bytes": 1024,
                           "write": {"kind": "http-put", "url": "https://objects.example/o",
                                     "expires_at": "2099-01-01T00:00:00Z"}}}})

    assert (response.status_code, response.json()) == (404, {"detail": "No active session for context_id"})
