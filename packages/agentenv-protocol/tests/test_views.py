"""Views: a server built with ``@view`` serves the render extension's ``views`` and ``render`` methods, and the
client lists and draws them."""
from __future__ import annotations

from unittest.mock import patch

import httpx
import pytest

pytest.importorskip("mcp.server.fastmcp")

import agentenv_protocol  # noqa: E402
from agentenv_protocol import AgentEnvEnvironment, ExtensionCallError, client, environment_card, view  # noqa: E402
from agentenv_protocol import views as shapes  # noqa: E402
from pydantic import ValidationError  # noqa: E402

from agentenv_protocol.views import (  # noqa: E402
    RENDER_EXTENSION_URI,
    FilePanel,
    FramePanel,
    KeyValuePanel,
    RenderReply,
    TablePanel,
    TextPanel,
    View,
)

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
    return next((e for e in card["capabilities"]["extensions"] or [] if e["uri"] == RENDER_EXTENSION_URI), None)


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


@pytest.mark.asyncio
@pytest.mark.parametrize("view_name, params, code, message", [
    ("board", {"show": "archived"}, "invalid_argument",
     "the view 'board' takes show as one of ['all', 'open', 'done'], not 'archived'"),
    ("board", {}, "invalid_argument", "the view 'board' takes show as one of ['all', 'open', 'done'], not None"),
    ("board", {"show": "all", "sort": "new"}, "invalid_argument", "the view 'board' takes no parameter ['sort']"),
    ("calendar", {}, "unknown_view", "this environment has no view 'calendar'; it has ['board']"),
])
async def test_an_undeclared_value_and_an_unknown_view_are_refused(view_name, params, code, message):
    with pytest.raises(ExtensionCallError) as refused:
        await _render(_Notes(), view_name, params)
    assert refused.value.response.status_code == 400
    assert (refused.value.code, refused.value.detail) == (code, message)


@pytest.mark.asyncio
async def test_paging_returns_every_row_once_and_ends_with_no_cursor():
    env = _Notes()
    app = _app(env)
    card = await _card(app)
    rows, cursor, pages = [], None, 0
    while True:
        with patch("agentenv_protocol.client.httpx.AsyncClient", return_value=_http(app)):
            page = await client.render_view("http://t", card, "board", {"show": "all"}, cursor=cursor, limit=3)
        rows += page.panels[0].rows
        pages += 1
        if (cursor := page.cursor) is None or pages > 5:
            break
    assert pages == 3 and rows == [{"text": f"note {i}"} for i in range(7)]


@pytest.mark.asyncio
async def test_a_server_with_no_views_advertises_nothing():
    @environment_card(name="plain")
    class _Plain(AgentEnvEnvironment):
        pass

    assert _render_extension(await _card(_app(_Plain()))) is None


def test_a_reply_reads_each_panel_kind_by_its_kind_and_ignores_fields_it_does_not_know():
    reply = RenderReply.model_validate({"cursor": None, "later": 1, "panels": [
        {"kind": "key_value", "items": [{"key": "open", "value": 4}], "colour": "red"},
        {"kind": "text", "title": "About", "text": "# Notes", "markdown": True},
        {"kind": "frame", "data": "iVBORw0KGgo=", "media_type": "image/png", "alt": "the board"},
        {"kind": "file", "path": "notes/a.json"},
        {"kind": "file", "recording": "session-1"},
    ]})
    assert [type(p) for p in reply.panels] == [KeyValuePanel, TextPanel, FramePanel, FilePanel, FilePanel]
    assert reply.panels[0].items[0].value == 4 and reply.panels[1].markdown and reply.panels[1].title == "About"
    assert reply.panels[3].path == "notes/a.json" and reply.panels[4].recording == "session-1"


@pytest.mark.parametrize("panel", [{"path": "a.json", "recording": "r"}, {}, {"path": "../a.json"}])
def test_a_file_panel_names_one_path_in_the_universe_or_one_recording(panel):
    with pytest.raises(ValidationError):
        FilePanel.model_validate(panel)


@pytest.mark.parametrize("name, params, message", [
    ("Board View", None, "a view's name is lowercase letters and digits"),
    ("board", {"show": []}, r"the view 'board' lists no values for \['show'\]"),
])
def test_a_view_declared_with_a_bad_name_or_no_values_is_refused(name, params, message):
    with pytest.raises(ValueError, match=message):
        view(name, "Board", params=params)


def test_two_methods_drawing_one_view_are_refused():
    class _Twice(AgentEnvEnvironment):
        @view("board", "Board")
        def a(self, params, cursor, limit):
            return {"panels": []}

        @view("board", "Board again")
        def b(self, params, cursor, limit):
            return {"panels": []}

    with pytest.raises(ValueError, match="the view 'board' is drawn by two methods"):
        _app(_Twice())


async def _post_render(app, body: dict) -> httpx.Response:
    async with _http(app) as http:
        return await http.post("/agentenv/ext/render/render", json=body)


@pytest.mark.asyncio
@pytest.mark.parametrize("body, field", [
    ({"view": "board", "params": 5}, "params"),
    ({"view": "board", "params": "ab"}, "params"),
    ({"view": "board", "params": {"show": 1}}, "params.show"),
    ({"view": ["board"], "params": {"show": "all"}}, "view"),
    ({"view": "board", "params": {"show": "all"}, "limit": 2.5}, "limit"),
    ({"view": "board", "params": {"show": "all"}, "limit": True}, "limit"),
    ({"view": "board", "params": {"show": "all"}, "limit": 0}, "limit"),
    ({"view": "board", "params": {"show": "all"}, "limit": -5}, "limit"),
    ({"view": "board", "params": {"show": "all"}, "cursor": 5}, "cursor"),
])
async def test_a_malformed_render_request_is_refused_as_an_invalid_argument_naming_its_field(body, field):
    answer = await _post_render(_app(_Notes()), body)
    assert answer.status_code == 400
    error = answer.json()["error"]
    assert error["code"] == "invalid_argument"
    assert error["message"].startswith(f"a render request's {field} ")


def test_the_render_extension_and_its_shapes_are_exported_from_the_package():
    names = ["RENDER_EXTENSION_URI", "DEFAULT_RENDER_LIMIT", "View", "ViewList", "RenderRequest", "RenderReply",
             "TableColumn", "TablePanel", "KeyValueItem", "KeyValuePanel", "TextPanel", "FramePanel", "FilePanel",
             "Panel"]
    assert [name for name in names if name not in agentenv_protocol.__all__] == []
    assert all(getattr(agentenv_protocol, name) is getattr(shapes, name) for name in names)


@pytest.mark.parametrize("params, message", [
    ({"show": "all"}, r"the view 'board' lists show's values as a list of strings, not 'all'"),
    ({"show": ["all", 1]}, r"the view 'board' lists show's values as a list of strings, not \['all', 1\]"),
    ({"show": ["all", "all"]}, r"the view 'board' lists show's values more than once: \['all'\]"),
])
def test_a_view_whose_values_are_not_a_list_of_distinct_strings_is_refused(params, message):
    with pytest.raises(ValueError, match=message):
        view("board", "Board", params=params)


def test_a_view_method_that_does_not_take_params_cursor_and_limit_is_refused_when_the_class_is_defined():
    with pytest.raises(ValueError, match=r"@view 'board' needs a method taking \(params, cursor, limit\) besides "
                                         r"self, not \['params'\]"):
        class _Wrong(AgentEnvEnvironment):
            @view("board", "Board")
            def board(self, params):
                return {"panels": []}


@pytest.mark.asyncio
async def test_views_are_listed_in_the_order_they_are_declared():
    @environment_card(name="ordered")
    class _Ordered(AgentEnvEnvironment):
        @view("timeline", "Timeline")
        def timeline(self, params, cursor, limit):
            return {"panels": []}

        @view("board", "Board")
        def board(self, params, cursor, limit):
            return {"panels": []}

        @view("summary", "Summary")
        def a_summary(self, params, cursor, limit):
            return {"panels": []}

    assert [v.name for v in await _views(_Ordered())] == ["timeline", "board", "summary"]


@pytest.mark.asyncio
@pytest.mark.parametrize("limit", [0, -5])
async def test_the_client_refuses_a_limit_below_one_before_it_calls(limit):
    with pytest.raises(ValidationError, match="greater than or equal to 1"):
        await client.render_view("http://unreachable.invalid", {}, "board", {"show": "all"}, limit=limit)


@pytest.mark.asyncio
async def test_an_async_view_method_draws_its_page():
    @environment_card(name="async-notes")
    class _AsyncNotes(AgentEnvEnvironment):
        @view("count", "Count")
        async def count(self, params, cursor, limit):
            return {"panels": [{"kind": "text", "text": f"{len(_NOTES)} notes"}]}

    reply = await _render(_AsyncNotes(), "count", {})
    assert reply.panels == [TextPanel(text="7 notes")] and reply.cursor is None


async def _every_page(env: AgentEnvEnvironment, show: str, limit: int) -> tuple[list[dict], int]:
    app = _app(env)
    card = await _card(app)
    rows, cursor, pages = [], None, 0
    while True:
        with patch("agentenv_protocol.client.httpx.AsyncClient", return_value=_http(app)):
            page = await client.render_view("http://t", card, "board", {"show": show}, cursor=cursor, limit=limit)
        rows += page.panels[0].rows
        pages += 1
        if (cursor := page.cursor) is None or pages > 10:
            return rows, pages


@pytest.mark.asyncio
async def test_paging_at_an_exact_multiple_of_the_limit_ends_on_the_last_full_page():
    assert await _every_page(_Notes(), "done", 3) == ([{"text": "note 0"}, {"text": "note 3"}, {"text": "note 6"}], 1)
    assert await _every_page(_Notes(), "open", 2) == ([{"text": f"note {i}"} for i in (1, 2, 4, 5)], 2)


@pytest.mark.asyncio
async def test_a_view_with_no_rows_answers_one_empty_page():
    @environment_card(name="empty")
    class _Empty(AgentEnvEnvironment):
        @view("board", "Board", params={"show": ["all"]})
        def board(self, params, cursor, limit):
            return {"panels": [{"kind": "table", "columns": [{"key": "text", "label": "Note"}], "rows": []}]}

    assert await _every_page(_Empty(), "all", 3) == ([], 1)


@pytest.mark.asyncio
async def test_a_server_with_no_views_answers_views_and_render_as_any_undeclared_extension():
    @environment_card(name="plain")
    class _Plain(AgentEnvEnvironment):
        pass

    async with _http(_app(_Plain())) as http:
        undeclared = await http.post("/agentenv/ext/nothing/here", json={})
        views = await http.get("/agentenv/ext/render/views")
        render = await http.post("/agentenv/ext/render/render", json={"view": "board"})
    assert undeclared.status_code == 404
    assert (views.status_code, views.content) == (render.status_code, render.content) == (404, undeclared.content)
