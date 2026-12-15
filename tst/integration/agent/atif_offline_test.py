"""Each shipped agent's recorded atif/1 runs (``tst/data/<agent>_atif``), converted offline through the agent's own
image, give back the document it served live, and convert back to native: the agents bundle's image, written as a
bundle run writes it, is deployed by ``agent_env.a2a_agent.offline`` with no model, env or credentials configured, and
agent-env imports none of its code. Needs a Docker daemon, and network access to build an image no release published."""
import asyncio
import logging
from pathlib import Path

import pytest
from agentenv_protocol.atif import check_media, media_refs, strip_profile

import agent_env
from agent_env.a2a_agent import A2AAgent
from agent_env.a2a_agent.offline import offline_adapter
from agent_env.artifact.store import reset_artifact_store
from agent_env.bundle.installed import write_installed
from agent_env.config import configure, reset_config
from agent_env.store.object_store.local.grant_server import grant_server
from agent_env.store.routing import namespace_routing
from tst.util.atif_recorded import served

pytestmark = [pytest.mark.integration, pytest.mark.int_test_slow]

AGENTS = sorted(folder.name for folder in (Path(agent_env.__file__).parent / "agents" / "agents").iterdir()
                if any(folder.glob("*_atif.py")))


@pytest.fixture
def stores(monkeypatch, tmp_path):
    """Local stores under this test's folder and no model endpoint configured. Whatever ran, no sandbox work folder
    may be left behind."""
    sandboxes = tmp_path / "sandboxes"
    config = tmp_path / "config.toml"
    config.write_text("")
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("AGENT_ENV_CONFIG", str(config))
    monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path / "state"))
    monkeypatch.setenv("AGENT_ENV_DOCUMENT_STORE", "local")
    monkeypatch.setenv("AGENT_ENV_OBJECT_STORE", "local")
    monkeypatch.setenv("AGENT_ENV_LOCAL_SANDBOX_DIR", str(sandboxes))
    for name in ("LITELLM_API_KEY", "LITELLM_BASE_URL"):
        monkeypatch.delenv(name, raising=False)
    configure()
    reset_artifact_store()
    logging.disable(logging.CRITICAL)
    try:
        yield
        assert not sandboxes.exists() or not any(sandboxes.iterdir()), "the reach left a sandbox work folder"
    finally:
        logging.disable(logging.NOTSET)
        grant_server(None, None).close()
        reset_artifact_store()
        reset_config()


def _turn_media(tasks: list[dict]) -> set[str]:
    """The media the tasks' turn contexts name, which the agent stored live, so a conversion doesn't send them again."""
    return {item["media"]["path"] for task in tasks for key in ("inbound", "final")
            for item in task["turn"].get(key) or () if isinstance(item, dict) and "media" in item}


@pytest.mark.parametrize("agent", AGENTS)
def test_an_agents_recorded_runs_convert_offline_through_its_image_to_what_it_served(stores, agent: str) -> None:
    scenarios = served(agent)
    agent_id = f"@local/agentenv-framework/agents/{agent}"

    async def convert(stored: A2AAgent) -> None:
        async with offline_adapter(stored) as reach:
            for item in scenarios:
                conversion = await reach.to_atif(item.tasks, trajectory_id=item.document.get("trajectory_id"))
                assert conversion.document == item.document, item.scenario
                for path, data in conversion.media.items():
                    check_media(path, data)
                named = {ref.path for ref in media_refs(item.document)}
                assert named <= conversion.media.keys() | _turn_media(item.tasks), item.scenario
                assert isinstance((await reach.from_atif(strip_profile(item.document))).log, list), item.scenario

    with namespace_routing():
        stored = A2AAgent.get(agent_id, write_installed(agent_id))
        asyncio.run(convert(stored))
