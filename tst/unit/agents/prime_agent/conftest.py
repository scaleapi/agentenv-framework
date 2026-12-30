"""A fresh agent per test, driven over ASGI the way agent-env reaches it, its workspace, contexts, skills and changelog
under the test's own folder."""

from __future__ import annotations

import asyncio
import uuid

import httpx
import pytest
from starlette.testclient import TestClient

from tst.unit.agents.prime_agent.agent import a2a_server, prime_bridge


class Harness:
    """One fresh agent and its app, reached the way agent-env reaches it: over HTTP."""

    def __init__(self, agent: a2a_server.PrimeAgent) -> None:
        self.agent = agent
        self.app = a2a_server.build_app(agent)

    @property
    def card(self) -> dict:
        return self.app.state.agentenv_a2a.card.model_dump(mode="json", exclude_none=True, by_alias=True)

    def client(self) -> httpx.AsyncClient:
        return httpx.AsyncClient(transport=httpx.ASGITransport(app=self.app), base_url="http://prime-agent")

    def sync_client(self) -> TestClient:
        return TestClient(self.app)

    @staticmethod
    async def send(client: httpx.AsyncClient, parts: str | list[dict], context_id: str | None = None, *,
                   blocking: bool = True) -> dict:
        """message/send; the task, terminal unless ``blocking`` is False."""
        if isinstance(parts, str):
            parts = [{"kind": "text", "text": parts}]
        message = {"kind": "message", "role": "user", "messageId": uuid.uuid4().hex, "parts": parts}
        if context_id is not None:
            message["contextId"] = context_id
        response = await client.post("/a2a", json={
            "jsonrpc": "2.0", "id": 1, "method": "message/send",
            "params": {"message": message, "configuration": {"blocking": blocking}},
        })
        response.raise_for_status()
        return response.json()["result"]

    @staticmethod
    def answer_turns(monkeypatch, *turns: list[dict], gate: asyncio.Event | None = None) -> list[dict]:
        """Stand in for the CLI: each turn reports its records, then waits for ``gate`` if one is given. Each run's
        keyword arguments are kept, in order, in the list returned."""
        remaining, runs = iter(turns), []

        async def fake_run_prime(**kwargs):
            runs.append(kwargs)
            records = next(remaining)
            for record in records:
                kwargs["event_callback"](record)
            if gate is not None:
                await gate.wait()
            return prime_bridge.PrimeResult(response="done", tool_call_count=0, session_id=kwargs.get("session_id"),
                                          trajectory=records)

        monkeypatch.setattr(a2a_server, "run_prime", fake_run_prime)
        return runs

    @staticmethod
    def terminal(task: dict) -> tuple[str, str, list[dict]]:
        """A terminal task's state, its text, and its data parts in order."""
        parts = task["status"]["message"]["parts"]
        text = next(part["text"] for part in parts if part["kind"] == "text")
        return task["status"]["state"], text, [part["data"] for part in parts if part["kind"] == "data"]


@pytest.fixture
def folders(monkeypatch, tmp_path):
    """The agent's workspace, each context's agent dir, the skills and the changelog in the test's folder, never this
    machine's home."""
    workspace = tmp_path / "app"
    workspace.mkdir()
    monkeypatch.setattr(a2a_server, "WORKSPACE_DIR", workspace)
    monkeypatch.setattr(a2a_server, "INPUTS_DIR", workspace / "inputs")
    monkeypatch.setattr(a2a_server, "SKILLS_DIR", tmp_path / "skills")
    monkeypatch.setattr(a2a_server, "_CHANGELOG_DIR", tmp_path / "changelog")
    monkeypatch.setattr(a2a_server, "_CHANGELOG_SNAR", tmp_path / "changelog" / "state.snar")
    monkeypatch.setattr(a2a_server, "_CHANGELOG_META_DIR", tmp_path / f"changelog{a2a_server._META_DIR_SUFFIX}")
    monkeypatch.setattr(prime_bridge, "CONTEXTS_ROOT", str(tmp_path / "contexts"))
    return workspace


@pytest.fixture
def prime_agent(folders) -> Harness:
    return Harness(a2a_server.PrimeAgent())
