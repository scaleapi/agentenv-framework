"""The ``agentenv-view/v1`` document and its closed set of primitives.

A view document holds either a static tree (``ui``) or the name of a script among the view's files that returns trees.
A tree is made only of the primitives below, each with a closed list of properties: no primitive takes a style, a
class, a URL or raw HTML, and every string is drawn as text. Refs name files in the scope of whatever the view draws,
so they are relative paths and never addresses. The explorer validates every tree a script returns against its own copy
of this table (``explorer/ui/src/lib/view-primitives.json``), and a test keeps the two equal.
"""

from __future__ import annotations

import json
import math
import re
from typing import Any, Literal, Optional

from pydantic import BaseModel, ConfigDict, Field, ValidationError

VIEW_FORMAT = "agentenv-view/v1"

MAX_NODES = 5000
MAX_DEPTH = 40
MAX_STRING = 200_000
MAX_PAYLOAD = 64 * 1024
MAX_INPUT_ROWS = 5000
MAX_PLOT_ITEMS = 10_000

_TONES = ["info", "good", "warn", "bad"]

#: Each primitive's properties, each a kind or the list of values it may take. Every node may also carry a ``key``.
PRIMITIVES: dict[str, dict[str, Any]] = {
    "stack": {"direction": ["row", "column"], "gap": [0, 1, 2, 3], "align": ["start", "center", "end"],
              "children": "nodes"},
    "box": {"title": "str", "tone": _TONES, "children": "nodes"},
    "tabs": {"labels": "strs", "children": "nodes"},
    "text": {"value": "str", "tone": ["muted", "small", "large", "strong"], "mono": "bool", "children": "strs"},
    "markdown": {"value": "str", "input": "input"},
    "table": {"columns": "strs", "rows": "rows", "input": "input", "on": "event", "selected": "str", "limit": "num"},
    "meter": {"value": "num", "max": "num", "label": "str"},
    "badge": {"value": "str", "tone": [*_TONES, "muted"]},
    "metric": {"label": "str", "value": "str", "tone": [*_TONES, "muted"]},
    "chart": {"title": "str", "values": "nums", "index": "num", "input": "input"},
    "map_plot": {"title": "str", "points": "points", "index": "num", "input": "input"},
    "file": {"ref": "ref"},
    "files": {"refs": "refs", "compare": ["previous"]},
    "diff": {"before": "str", "after": "str", "label": "str"},
    "html": {"ref": "ref", "title": "str"},
    "input": {"name": "name", "label": "str", "kind": ["text", "multiline", "number", "boolean"], "on": "event",
              "placeholder": "str"},
    "slider": {"name": "name", "label": "str", "min": "num", "max": "num", "step": "num", "on": "event"},
    "choice": {"name": "name", "label": "str", "options": "strs", "multiple": "bool", "on": "event"},
    "editor": {"name": "name", "ref": "ref", "label": "str"},
    "button": {"label": "str", "tone": _TONES, "on": "event", "payload": "json", "submit": "verdict", "open": "ref"},
}

_NAME = re.compile(r"[A-Za-z_][A-Za-z0-9_.-]{0,63}")
_VERDICT = re.compile(r"[a-z][a-z0-9_-]{0,31}")
_SCHEME = re.compile(r"[A-Za-z][A-Za-z0-9+.-]*:")
_ACTIONS = ("on", "submit", "open")


class ViewDocumentError(ValueError):
    """A view document that breaks the format, with every problem found, each ``<where>: <why>``."""

    def __init__(self, entry: str, problems: list[str]):
        self.entry = entry
        self.problems = problems
        super().__init__("\n".join(f"{entry}: {problem}" for problem in problems))


class ViewInput(BaseModel):
    """A file in scope that the host reads and hands the view, parsed ``as`` one of the kinds; ``round: previous``
    reads the version the earlier round of a review showed."""

    model_config = ConfigDict(extra="forbid", populate_by_name=True)

    ref: str
    as_: Literal["text", "json", "jsonl", "csv", "bytes"] = Field(alias="as")
    round: Optional[Literal["previous"]] = None
    limit: Optional[int] = Field(default=None, ge=1, le=MAX_INPUT_ROWS)


class ViewDocument(BaseModel):
    model_config = ConfigDict(extra="forbid")

    format: Literal["agentenv-view/v1"]
    title: str = Field(min_length=1, max_length=200)
    description: Optional[str] = Field(default=None, max_length=2000)
    inputs: dict[str, ViewInput] = Field(default_factory=dict)
    values: dict[str, Any] = Field(default_factory=dict)
    ui: Optional[Any] = None
    script: Optional[str] = None


def ref_problem(value: Any) -> Optional[str]:
    """Why ``value`` can't name a file in a view's scope, if it can't: a ref is a relative path as the Files view lists
    it, never an address, an absolute path or one that climbs out of its folder."""
    if not isinstance(value, str) or not value:
        return "must be a relative path"
    if len(value) > 1024 or any(ord(c) < 32 for c in value) or "\\" in value:
        return f"{value[:80]!r} must be a relative path"
    if value.strip().startswith("/") or _SCHEME.match(value.strip()) or "//" in value or "<" in value or ">" in value:
        return f"{value!r} must be a relative path in the view's scope, not an address"
    if any(part in ("", ".", "..") for part in value.split("/")):
        return f"{value!r} must not hold an empty, '.' or '..' segment"
    return None


def tree_problems(node: Any, *, inputs: set[str], at: str = "") -> list[str]:
    """Every way ``node`` steps outside the primitive set, each ``<path>: <why>``; ``inputs`` are the names a ``table``
    or ``markdown`` may bind to. Stops at the size limits."""
    problems: list[str] = []
    count = [0]
    too_deep = [False]

    def where(path: str) -> str:
        return f"{path}: " if path else ""

    def walk(node: Any, path: str, depth: int) -> None:
        if count[0] > MAX_NODES:
            return
        if depth > MAX_DEPTH:
            if not too_deep[0]:
                too_deep[0] = True
                problems.append(f"{where(at)}a tree may be no deeper than {MAX_DEPTH} levels")
            return
        if not isinstance(node, dict):
            problems.append(f"{where(path)}a node must be an object with a type")
            return
        count[0] += 1
        if count[0] > MAX_NODES:
            problems.append(f"{where(at)}a tree may hold no more than {MAX_NODES} nodes")
            return
        kind = node.get("type")
        spec = PRIMITIVES.get(kind) if isinstance(kind, str) else None
        if spec is None:
            problems.append(f"{where(path)}unknown primitive {json.dumps(kind)}")
            return
        if kind == "button" and sum(1 for action in _ACTIONS if action in node) > 1:
            problems.append(f"{where(path)}a button takes at most one of on, submit and open")
        for prop, value in node.items():
            if prop == "type":
                continue
            if prop == "key":
                if not isinstance(value, (str, int)) or isinstance(value, bool):
                    problems.append(f"{where(path)}{kind}.key must be a string or a number")
                continue
            rule = spec.get(prop)
            if rule is None:
                problems.append(f"{where(path)}{kind} has no property {json.dumps(prop)}")
            elif why := _value_problem(rule, value, inputs):
                problems.append(f"{where(path)}{kind}.{prop} {why}")
            elif rule == "nodes":
                for i, child in enumerate(value):
                    if not _scalar_text(child):
                        walk(child, f"{path}.children[{i}]" if path else f"children[{i}]", depth + 1)
            elif rule == "rows":
                for r, row in enumerate(value):
                    for c, cell in enumerate(row):
                        if isinstance(cell, dict):
                            walk(cell, f"{path}.rows[{r}][{c}]" if path else f"rows[{r}][{c}]", depth + 1)

    walk(node, at, 0)
    return problems


def _finite(value: Any) -> bool:
    if not isinstance(value, (int, float)) or isinstance(value, bool):
        return False
    try:
        return math.isfinite(value)
    except OverflowError:
        return False


def _point(value: Any) -> bool:
    if isinstance(value, list):
        return len(value) == 2 and all(map(_finite, value))
    if not isinstance(value, dict) or value.keys() - {"x", "y", "label"}:
        return False
    label = value.get("label", "")
    return (_finite(value.get("x")) and _finite(value.get("y"))
            and isinstance(label, str) and len(label) <= MAX_STRING
            and not _SCHEME.match(label.strip()) and not label.strip().startswith("//")
            and not re.search(r"<[/!a-zA-Z][^>]*>", label))


def _value_problem(rule: Any, value: Any, inputs: set[str]) -> Optional[str]:
    if isinstance(rule, list):
        ok = value in rule and type(value) is type(rule[0])
        return None if ok else f"must be one of {', '.join(map(str, rule))}"
    if rule == "str":
        return None if isinstance(value, str) and len(value) <= MAX_STRING else "must be a string"
    if rule == "strs":
        ok = isinstance(value, list) and all(_scalar_text(v) for v in value)
        return None if ok else "must be a list of strings"
    if rule == "num":
        return None if _finite(value) else "must be a finite number"
    if rule in ("nums", "points"):
        check = _finite if rule == "nums" else _point
        if isinstance(value, list) and len(value) <= MAX_PLOT_ITEMS and all(map(check, value)):
            return None
        kind = "finite numbers" if rule == "nums" else "finite x/y points with optional text labels"
        return f"must be a list of at most {MAX_PLOT_ITEMS} {kind}"
    if rule == "bool":
        return None if isinstance(value, bool) else "must be true or false"
    if rule == "name":
        return None if isinstance(value, str) and _NAME.fullmatch(value) else "must be a field name"
    if rule == "event":
        return None if isinstance(value, str) and 0 < len(value) <= 64 else "must be an event name"
    if rule == "verdict":
        return None if isinstance(value, str) and _VERDICT.fullmatch(value) else "must be a verdict"
    if rule == "input":
        return None if isinstance(value, str) and value in inputs else f"{json.dumps(value)} names no declared input"
    if rule == "ref":
        return ref_problem(value)
    if rule == "refs":
        if not isinstance(value, list):
            return "must be a list of relative paths"
        return next((why for why in map(ref_problem, value) if why), None)
    if rule == "json":
        try:
            size = len(json.dumps(value, allow_nan=False))
        except (TypeError, ValueError):
            return "must be JSON"
        return None if size <= MAX_PAYLOAD else f"must be at most {MAX_PAYLOAD} bytes of JSON"
    if rule == "nodes":
        return None if isinstance(value, list) else "must be a list of nodes"
    if rule == "rows":
        ok = isinstance(value, list) and all(
            isinstance(row, list) and all(_scalar_text(c) or c is None or isinstance(c, dict) for c in row)
            for row in value)
        return None if ok else "must be a list of rows, each a list of cells"
    raise AssertionError(f"unknown rule {rule!r}")


def _scalar_text(value: Any) -> bool:
    return (isinstance(value, str) and len(value) <= MAX_STRING) or _finite(value)


def parse_view_document(raw: bytes, *, files: set[str] | frozenset[str], entry: str = "view.json") -> ViewDocument:
    """The view document in ``raw``, the bytes of ``entry`` among the view's ``files``. Raises ViewDocumentError listing
    every problem."""
    try:
        data = json.loads(raw)
        json.dumps(data, allow_nan=False)
    except (ValueError, RecursionError) as e:
        raise ViewDocumentError(entry, [f"not JSON ({e})"]) from None
    if not isinstance(data, dict):
        raise ViewDocumentError(entry, ["must be a JSON object"])
    problems: list[str] = []
    try:
        document = ViewDocument.model_validate(data)
    except ValidationError as e:
        for error in e.errors():
            where = ".".join(str(part) for part in error["loc"]) or "document"
            problems.append(f"{where}: {error['msg']}")
        raise ViewDocumentError(entry, problems) from None

    if (document.ui is None) == (document.script is None):
        problems.append("a view has exactly one of ui and script")
    if document.script is not None:
        if why := ref_problem(document.script):
            problems.append(f"script: {why}")
        elif document.script not in files:
            problems.append(f"script: {document.script} isn't among the view's files")
    for name, declared in document.inputs.items():
        if not _NAME.fullmatch(name):
            problems.append(f"inputs: {name!r} must be a name of letters, digits, '_', '.' and '-'")
        if why := ref_problem(declared.ref):
            problems.append(f"inputs.{name}.ref: {why}")
    for name in document.values:
        if not _NAME.fullmatch(name):
            problems.append(f"values: {name!r} must be a field name of letters, digits, '_', '.' and '-'")
    if document.ui is not None:
        problems += tree_problems(document.ui, inputs=set(document.inputs), at="ui")
    if problems:
        raise ViewDocumentError(entry, problems)
    return document
