"""The view document format: which documents and trees it accepts, and why it refuses the rest."""

import json
from pathlib import Path

import pytest

from agent_env.view.schema import (
    MAX_DEPTH,
    MAX_NODES,
    PRIMITIVES,
    VIEW_FORMAT,
    ViewDocumentError,
    parse_view_document,
    tree_problems,
)

UI_PRIMITIVES = Path(__file__).parents[3] / "src/agent_env/explorer/ui/src/lib/view-primitives.json"


def _doc(**fields):
    return {"format": VIEW_FORMAT, "title": "A view", **fields}


def _problems(doc, files=frozenset({"view.json", "view.js"})):
    with pytest.raises(ViewDocumentError) as caught:
        parse_view_document(json.dumps(doc).encode(), files=files)
    return caught.value.problems


def test_a_static_tree_bound_to_a_declared_input_is_accepted():
    doc = parse_view_document(json.dumps(_doc(
        inputs={"accounts": {"ref": "crm/accounts.jsonl", "as": "jsonl", "limit": 500}},
        values={"risk": "low"},
        ui={"type": "stack", "children": [
            {"type": "table", "input": "accounts"},
            {"type": "choice", "name": "risk", "options": ["low", "high"]},
            {"type": "button", "label": "Approve", "submit": "approve"},
        ]},
    )).encode(), files={"view.json"})

    assert doc.title == "A view"
    assert doc.inputs["accounts"].as_ == "jsonl"
    assert doc.script is None


def test_a_scripted_view_names_a_file_it_ships():
    doc = parse_view_document(json.dumps(_doc(script="view.js")).encode(), files={"view.json", "view.js"})

    assert doc.script == "view.js"
    assert "view.js isn't among the view's files" in " ".join(_problems(_doc(script="view.js"), files={"view.json"}))


@pytest.mark.parametrize("doc, expected", [
    ({"title": "x", "ui": {"type": "text"}}, "format"),
    (_doc(format="agentenv-view/v2", ui={"type": "text"}), "format"),
    (_doc(), "exactly one of ui and script"),
    (_doc(ui={"type": "text"}, script="view.js"), "exactly one of ui and script"),
    (_doc(ui={"type": "text"}, scope=["x"]), "scope"),
    (_doc(script="../view.js"), "script"),
    (_doc(script="https://example.com/view.js"), "script"),
    (_doc(ui={"type": "text"}, inputs={"a": {"ref": "a.txt", "as": "html"}}), "as"),
    (_doc(ui={"type": "text"}, inputs={"a": {"ref": "/etc/passwd", "as": "text"}}), "ref"),
    (_doc(ui={"type": "text"}, inputs={"a": {"ref": "a.txt", "as": "text", "round": "next"}}), "round"),
    (_doc(ui={"type": "text"}, values={"bad name!": 1}), "bad name!"),
], ids=["no-format", "unknown-format", "neither", "both", "unknown-key", "script-escapes", "script-url",
        "unknown-as", "absolute-ref", "unknown-round", "bad-value-name"])
def test_a_document_that_breaks_the_format_is_refused_saying_where(doc, expected):
    assert any(expected in p for p in _problems(doc)), _problems(doc)


@pytest.mark.parametrize("node, expected", [
    ({"type": "script", "value": "fetch('x')"}, 'unknown primitive "script"'),
    ({"type": "box", "style": "background:url(http://x)"}, 'box has no property "style"'),
    ({"type": "text", "value": "x", "src": "http://x"}, 'text has no property "src"'),
    ({"type": "file", "ref": "http://127.0.0.1:8291/leak"}, "file.ref"),
    ({"type": "html", "ref": "../../etc/passwd"}, "html.ref"),
    ({"type": "files", "refs": ["a.txt", "//host/b"]}, "files.refs"),
    ({"type": "table", "input": "undeclared"}, "names no declared input"),
    ({"type": "stack", "gap": 9}, "stack.gap"),
    ({"type": "meter", "value": "high"}, "meter.value"),
    ({"type": "input", "name": "x", "kind": "password"}, "input.kind"),
    ({"type": "button", "label": "go", "on": "a", "submit": "approve"}, "at most one of on, submit and open"),
    ({"type": "stack", "children": [{"type": "text", "on": "x"}]}, 'text has no property "on"'),
    ("just text", "a node must be an object"),
], ids=["unknown-primitive", "style", "src", "ref-to-host", "ref-out-of-folder", "refs-to-host",
        "undeclared-input", "bad-gap", "bad-number", "password-field", "two-actions", "nested", "bare-string"])
def test_a_tree_outside_the_primitive_set_is_refused(node, expected):
    problems = tree_problems(node, inputs={"report"})

    assert any(expected in p for p in problems), problems


def test_a_tree_is_limited_in_size_and_depth():
    wide = {"type": "stack", "children": [{"type": "text", "value": str(i)} for i in range(MAX_NODES)]}
    deep = {"type": "text"}
    for _ in range(MAX_DEPTH + 1):
        deep = {"type": "box", "children": [deep]}

    assert any("more than" in p and "nodes" in p for p in tree_problems(wide, inputs=set()))
    assert any("deeper than" in p for p in tree_problems(deep, inputs=set()))


def test_markdown_and_strings_in_a_tree_are_only_text():
    """A Markdown image or link, or a string that looks like HTML, is accepted: the host draws each as text."""
    node = {"type": "stack", "children": [
        {"type": "markdown", "value": "![leak](http://127.0.0.1:8291/a) [link](javascript:alert(1))"},
        {"type": "text", "value": "<img src=x onerror=alert(1)>"},
        {"type": "table", "columns": ["a"], "rows": [["<script>"], [{"type": "meter", "value": 1, "max": 2}]]},
    ]}

    assert tree_problems(node, inputs=set()) == []


def test_the_explorer_draws_the_same_primitive_set():
    """The UI validates every tree a script returns against its own copy of the table; the two must agree."""
    assert json.loads(UI_PRIMITIVES.read_text()) == json.loads(json.dumps(PRIMITIVES))
    assert len(PRIMITIVES) == 20

@pytest.mark.parametrize("node", [
    {"type": "badge", "tone": "muted", "value": "Pending"},
    {"type": "metric", "label": "Score", "value": "91%", "tone": "good"},
    {"type": "slider", "name": "frame", "min": 0, "max": 10, "step": 0.5, "on": "change"},
    {"type": "chart", "values": [0.5] * 10_000},
    {"type": "map_plot", "points": [[-1, 2]] * 9_999 + [{"x": 0.5, "y": 1, "label": "A"}]},
    {"type": "chart", "input": "data"},
    {"type": "map_plot", "input": "data"},
])
def test_bound_and_inline_plots_and_controls(node):
    assert not tree_problems(node, inputs={"data"})


@pytest.mark.parametrize("node", [
    {"type": "chart", "values": [True]},
    {"type": "chart", "values": [float("nan")]},
    {"type": "chart", "values": [float("-inf")]},
    {"type": "chart", "values": ["<script>"]},
    {"type": "chart", "values": [0] * 10_001},
    {"type": "chart", "input": "https://example.org"},
    {"type": "map_plot", "points": [[1, 2]] * 10_001},
    {"type": "map_plot", "points": [[0, 1, 2]]},
    {"type": "map_plot", "points": [[True, 1]]},
    {"type": "map_plot", "points": [{"x": 1, "y": float("inf")}]},
    {"type": "map_plot", "points": [{"x": 1, "y": 2, "label": 3}]},
    {"type": "map_plot", "points": [{"x": 1, "y": 2, "href": "https://example.org"}]},
    {"type": "map_plot", "points": [{"x": 1}]},
    {"type": "map_plot", "points": [{"x": 1, "y": 2, "label": "<b>text</b>"}]},
    {"type": "map_plot", "points": [{"x": 1, "y": 2, "label": "https://example.org"}]},
    {"type": "slider", "step": float("inf")},
    {"type": "badge", "href": "https://example.org"},
    {"type": "metric", "html": "<p>value</p>"},
])
def test_plot_data_and_controls_reject_malformed_values(node):
    assert tree_problems(node, inputs=set())
