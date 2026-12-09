"""Views: a server built with ``@view`` serves the render extension's ``views`` and ``render`` methods, and the
client lists and draws them."""
from __future__ import annotations

from unittest.mock import patch

import httpx
import pytest

pytest.importorskip("mcp.server.fastmcp")

from agentenv_protocol import AgentEnvEnvironment, client, environment_card, view  # noqa: E402
from agentenv_protocol.views import RENDER_EXTENSION_URI, RenderReply, TablePanel, View  # noqa: E402

_NOTES = [{"id": f"n{i}", "text": f"note {i}", "done": i % 3 == 0} for i in range(7)]


@environment_card(name="notes")
class _Notes(AgentEnvEnvironment):
    @view("board", "Notes board", params={"show": ["all", "open", "done"]})
    def board(self, params: dict, cursor: str | None, limit: int) -> dict:
        shown = [n for n in _NOTES if params["show"] == "all" or n["done"] == (params["show"] == "done")]
        start = next((i + 1 for i, n in enumerate(shown) if n["id"] == cursor), 0)
        page = shown[start:start + limit]
        more = start + limit < len(shown)
        return {"panels": [{"kind": "table", "title": "Notes", "columns": [{"key": "text", "label": "Note"}],
                            "rows": [{"text": n["text"]} for n in page]}],
                "cursor": page[-1]["id"] if more else None}


def _app(env: AgentEnvEnvironment):
    return env.create_app().streamable_http_app()


def _http(app) -> httpx.AsyncClient:
    return httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://t")


async def _card(app) -> dict:
    async with _http(app) as http:
        return (await http.get("/.well-known/agent-env.json")).json()


def _render_extension(card: dict) -> dict | None:
    return next((e for e in card["capabilities"]["extensions"] if e["uri"] == RENDER_EXTENSION_URI), None)


@pytest.mark.asyncio
async def test_the_card_advertises_views_as_a_get_and_render_as_a_post_with_a_request_schema():
    methods = _render_extension(await _card(_app(_Notes())))["params"]["methods"]
    assert RENDER_EXTENSION_URI == "urn:agentenv:render/v1"
    assert methods["views"]["method"] == "GET" and methods["views"]["endpoint"] == "/agentenv/ext/render/views"
    assert methods["render"]["method"] == "POST" and methods["render"]["endpoint"] == "/agentenv/ext/render/render"
    request = methods["render"]["request"]
    assert set(request["properties"]) == {"view", "params", "cursor", "limit"} and request["required"] == ["view"]


async def _views(env: AgentEnvEnvironment) -> list[View]:
    app = _app(env)
    card = await _card(app)
    with patch("agentenv_protocol.client.httpx.AsyncClient", return_value=_http(app)):
        return (await client.list_views("http://t", card)).views


@pytest.mark.asyncio
async def test_views_lists_a_declared_view_with_its_parameters_as_a_choice_among_listed_values():
    assert await _views(_Notes()) == [View(name="board", title="Notes board", parameters={
        "type": "object", "properties": {"show": {"enum": ["all", "open", "done"]}}, "required": ["show"]})]


async def _render(env: AgentEnvEnvironment, view: str, params: dict, **page) -> RenderReply:
    app = _app(env)
    card = await _card(app)
    with patch("agentenv_protocol.client.httpx.AsyncClient", return_value=_http(app)):
        return await client.render_view("http://t", card, view, params, **page)


@pytest.mark.asyncio
async def test_a_declared_value_changes_the_page():
    done = await _render(_Notes(), "board", {"show": "done"})
    everything = await _render(_Notes(), "board", {"show": "all"})
    assert done.panels == [TablePanel(title="Notes", columns=[{"key": "text", "label": "Note"}],
                                      rows=[{"text": "note 0"}, {"text": "note 3"}, {"text": "note 6"}])]
    assert len(everything.panels[0].rows) == 7 and done.cursor is None and everything.cursor is None
