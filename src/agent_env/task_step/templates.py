"""Templates in a step's fields. In a field its class declares (``TaskStep.template_fields``), ``${env:NAME}`` and
``${env:NAME?default}`` read the environment of the process running the step when it runs, ``${$}`` writes ``$``, and
every other ``$`` stays as written. ``${secret:`` and ``${ctx:`` are reserved, refused as not in this release; any other
``${word:`` stays literal. Outside declared fields everything is literal.

One tokenizer serves the resolver, ``escape``, the seed pass and lint, so they never disagree on where a reference
starts or ends. A resolved value is never scanned again."""

from __future__ import annotations

import os
import re
from collections.abc import Iterable, Iterator, Mapping
from dataclasses import dataclass
from enum import StrEnum
from typing import TYPE_CHECKING, Any

from agent_env.entity.paths import PATH, field_sites
from agent_env.task_step.scrub import ScrubRegistry

if TYPE_CHECKING:
    from agent_env.task_step.context import TaskStepContext
    from agent_env.task_step.task_step import TaskStep


class TemplateKind(StrEnum):
    """Where a declared field's value goes, which decides the sources it may read."""

    ENV = "env"  # a process environment: a container's -e, an exec's env; never recorded
    HEADER = "header"  # an HTTP header value; never recorded
    TEXT = "text"  # recorded: a prompt, a rubric criterion
    JSON = "json"  # a JSON value passed as data, recorded


class TemplateError(Exception):
    """A step's templates that can't resolve, each named with its step, field and reference and why, never a value.
    Raised before the step's first side effect; the scheduler doesn't retry it."""

    def __init__(self, failures: list[str]):
        super().__init__("; ".join(failures))
        self.failures = failures


ESCAPE = "${$}"
_SOURCES = ("env",)
_RESERVED = ("secret", "ctx")
_STARTS = tuple(f"${{{source}:" for source in (*_SOURCES, *_RESERVED))
_UNRECORDED = frozenset({TemplateKind.ENV, TemplateKind.HEADER})
_NAME = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
_UNKNOWN = re.compile(r"\$\{([a-z][a-z0-9_]*):(?=[A-Za-z_])")
_PLACEHOLDER = re.compile(r"<[^<>\s]+>")
_SHOWN = 80
_CONTROL = {**{code: f"\\x{code:02x}" for code in (*range(32), 127)}, 9: "\\t", 10: "\\n", 13: "\\r"}


@dataclass(frozen=True)
class Reference:
    """One reference as written: ``raw`` is its text, ``${`` to ``}``; ``problem`` says why it can't resolve as written,
    as a clause that follows it, None when it can."""

    source: str
    name: str
    default: str | None
    raw: str
    problem: str | None = None

    @property
    def ref(self) -> str:
        return f"{self.source}:{self.name}"

    @property
    def shown(self) -> str:
        """``raw`` as a message quotes it: on one line, control characters escaped, cut at 80 characters."""
        raw = self.raw if len(self.raw) <= _SHOWN else self.raw[:_SHOWN] + "…"
        return raw.translate(_CONTROL)


class _Escape:
    def __repr__(self) -> str:
        return "ESCAPE"


ESCAPED = _Escape()
Token = str | Reference | _Escape


def tokens(text: str) -> list[Token]:
    """``text`` as literal runs, escapes and references, in order. At each ``$``: ``${$}`` is an escape, a reference
    start begins a reference that runs to the first ``}``, and anything else is a literal ``$``, so a reference inside
    other ``${…}`` text, as in ``${HOME:-${env:X}}``, is still one."""
    out: list[Token] = []
    literal: list[str] = []
    i = 0
    while (j := text.find("$", i)) != -1:
        literal.append(text[i:j])
        start = next((start for start in _STARTS if text.startswith(start, j)), None)
        if text.startswith(ESCAPE, j):
            token, i = ESCAPED, j + len(ESCAPE)
        elif start is not None:
            token, i = _reference(text, j, start)
        else:
            literal.append("$")
            i = j + 1
            continue
        if run := "".join(literal):
            out.append(run)
        literal = []
        out.append(token)
    if run := "".join(literal) + text[i:]:
        out.append(run)
    return out


def _reference(text: str, at: int, start: str) -> tuple[Reference, int]:
    source = start[2:-1]
    end = text.find("}", at + len(start))
    if end == -1:
        body = text[at + len(start):]
        return Reference(source, body, None, text[at:], ", which has no closing }"), len(text)
    name, question, default = text[at + len(start):end].partition("?")
    raw = text[at:end + 1]
    return Reference(source, name, default if question else None, raw, _problem(source, name, default, raw)), end + 1


def _problem(source: str, name: str, default: str, raw: str) -> str | None:
    if source in _RESERVED:
        return f", but the source {source}: isn't in this release"
    if placeholder := _PLACEHOLDER.search(raw):
        return f", which holds {placeholder.group(0)}: a seed placeholder can't go inside a reference"
    if not name:
        return ", which names no variable"
    if not _NAME.fullmatch(name):
        return ", whose name isn't an environment variable's (letters, digits and _, not starting with a digit)"
    if "{" in default:
        return ", whose default holds {: a default ends at the first }, so it can't hold {"
    return None


def escape(text: str) -> str:
    """``text`` written so it resolves to itself: ``${$}{`` for each reference or escape start."""
    out: list[str] = []
    at = 0
    for i in _starts(text):
        out += [text[at:i], ESCAPE]
        at = i + 1
    out.append(text[at:])
    return "".join(out)


def _starts(text: str) -> Iterator[int]:
    i = text.find("${")
    while i != -1:
        if _starts_at(text, i):
            yield i
        i = text.find("${", i + 1)


def _starts_at(text: str, i: int) -> bool:
    return text.startswith(ESCAPE, i) or any(text.startswith(start, i) for start in _STARTS)


def _first_start(text: str) -> str | None:
    """The first reference or escape start in ``text``, the only text a declared field doesn't take as written; None
    when it holds none."""
    i = next(_starts(text), None)
    if i is None:
        return None
    return ESCAPE if text.startswith(ESCAPE, i) else next(start for start in _STARTS if text.startswith(start, i))


def _unknown_sources(text: str) -> list[str]:
    """Each ``${word:`` in ``text``'s literal runs whose word isn't a source, which stays as written, when a name
    follows it as one would follow a source: a shell expansion such as ``${name:-default}`` or ``${s:0:3}`` isn't one."""
    return [match.group(0) for run in tokens(text) if isinstance(run, str) for match in _UNKNOWN.finditer(run)]


def declared_strings(step_type: type[TaskStep], data: dict) -> Iterator[tuple[str, TemplateKind, dict | list, str | int]]:
    """Each string in a field ``step_type`` declares in ``data``, at any depth under it: its path, its field's kind,
    what holds it and its key there."""
    for path, kind in step_type.template_fields.items():
        for where, holder, key in field_sites(data, path):
            yield from _strings(where, kind, holder, key)


def _strings(where: str, kind: TemplateKind, holder: dict | list, key: str | int,
             ) -> Iterator[tuple[str, TemplateKind, dict | list, str | int]]:
    value = holder[key]
    if isinstance(value, str):
        yield where, kind, holder, key
    elif isinstance(value, dict):
        for name in value:
            yield from _strings(f"{where}.{name}", kind, value, name)
    elif isinstance(value, list):
        for i in range(len(value)):
            yield from _strings(f"{where}[{i}]", kind, value, i)


def _all_strings(where: str, value: Any) -> Iterator[tuple[str, dict | list, str | int]]:
    items = value.items() if isinstance(value, dict) else enumerate(value) if isinstance(value, list) else ()
    for key, item in items:
        path = (f"{where}.{key}" if where else str(key)) if isinstance(value, dict) else f"{where}[{key}]"
        if isinstance(item, str):
            yield path, value, key
        else:
            yield from _all_strings(path, item)


def _failure(step: TaskStep, where: str, reference: Reference, clause: str) -> str:
    return f"{step.type} '{step.id}': {where} reads {reference.shown}{clause}"


def _kind_problem(reference: Reference, kind: TemplateKind) -> str | None:
    if reference.source == "env" and kind not in _UNRECORDED:
        return (f", but env values go only into env and header fields, which are never recorded, and this is a "
                f"{kind.value} field")
    return None


def template_problems(step: TaskStep) -> list[str]:
    """Each reference in a field ``step`` declares that can't resolve as written, whatever the environment: a syntax
    error, a reserved source, a seed placeholder inside it, a default holding ``{``, or an env value aimed at a recorded
    field. Lint and preflight report them as the step's config problems, and ``resolve_templates`` raises them again."""
    if not type(step).template_fields:
        return []
    problems = []
    for where, kind, holder, key in declared_strings(type(step), step.to_dict()):
        for token in tokens(holder[key]):
            if isinstance(token, Reference) and (clause := token.problem or _kind_problem(token, kind)):
                problems.append(_failure(step, where, token, clause))
    return problems


def template_warnings(step: TaskStep) -> list[str]:
    """What may be a mistake: a ``${word:`` that isn't a source in a declared field, which stays as written, and a
    reference or escape in a field the step doesn't declare, which stays as written too."""
    data = step.to_dict()
    warnings = []
    declared = set()
    for where, _kind, holder, key in declared_strings(type(step), data):
        declared.add((id(holder), key))
        for found in _unknown_sources(holder[key]):
            warnings.append(f"{step.type} '{step.id}': {where} holds {found}, which isn't a template source, so it "
                            "stays as written")
    for where, holder, key in _all_strings("", data):
        if (id(holder), key) in declared or (found := _first_start(holder[key])) is None:
            continue
        warnings.append(f"{step.type} '{step.id}': {where} holds {found}, which isn't resolved in this field, so it "
                        "stays as written")
    return warnings


def _resolve(step: TaskStep, where: str, kind: TemplateKind, text: str, environ: Mapping[str, str],
             failures: list[str], secrets: ScrubRegistry, key: str | int) -> tuple[str, list[dict[str, Any]]]:
    out: list[str] = []
    used: list[dict[str, Any]] = []
    for token in tokens(text):
        if isinstance(token, str):
            out.append(token)
        elif token is ESCAPED:
            out.append("$")
        elif clause := token.problem or _kind_problem(token, kind):
            failures.append(_failure(step, where, token, clause))
        elif (value := environ.get(token.name)) is None and token.default is None:
            failures.append(_failure(step, where, token, ", which is not set on this host and has no default"))
        else:
            value = token.default if value is None else value
            secrets.add(value, token.name, key)
            if kind is TemplateKind.HEADER and ("\r" in value or "\n" in value):
                failures.append(_failure(step, where, token, ", whose value holds a CR or LF, which a header can't"))
            elif kind is TemplateKind.ENV and "\0" in value:
                failures.append(_failure(step, where, token, ", whose value holds a NUL, which an environment "
                                                             "variable can't"))
            out.append(value)
            used.append({"ref": token.ref, "default_used": token.name not in environ})
    return "".join(out), used


def resolve_fields(step: TaskStep, data: dict, environ: Mapping[str, str],
                   secrets: ScrubRegistry) -> dict[str, list[dict[str, Any]]]:
    """Resolve every declared field of ``data`` in place, and return what each reference read, by field path, as
    ``{ref, default_used}`` with no value, giving ``secrets`` each env value, which it keeps when its name looks
    secret. Raises one ``TemplateError`` naming every reference that failed."""
    failures: list[str] = []
    used: dict[str, list[dict[str, Any]]] = {}
    for where, kind, holder, key in list(declared_strings(type(step), data)):
        holder[key], read = _resolve(step, where, kind, holder[key], environ, failures, secrets, key)
        if read:
            used[where] = read
    if failures:
        raise TemplateError(failures)
    return used


def register_run_secrets(steps: Iterable[TaskStep], context: TaskStepContext,
                         environ: Mapping[str, str] = os.environ) -> None:
    """Give ``context``'s scrub registry every env value the declared fields of ``steps``, with the run's
    ``step_params`` over them, resolve to in ``environ``, skipping a reference that doesn't resolve there, so a value
    one step resolves is scrubbed from every write the run makes, an earlier step's or a resumed run's included.
    ``Task.run`` calls it at its start; a runner that runs steps outside it calls it before each."""
    for step in steps:
        if not getattr(type(step), "template_fields", None):
            continue
        for where, kind, holder, key in declared_strings(type(step), step.run_fields(context)):
            _resolve(step, where, kind, holder[key], environ, [], context.scrub_registry, key)


def seed_template(step: TaskStep, where: str, text: str, placeholders: re.Pattern[str], seed: Mapping[str, Any]) -> str:
    """``text``, a declared field's, with its seed placeholders filled so each value arrives as given: every ``$`` of a
    value is written ``${$}``, and so is any ``$`` of ``text`` that would start a reference or an escape with it. Raises
    ``TemplateError`` for a placeholder inside a reference, where a seed value would change what it reads."""
    out: list[str] = []
    for token in tokens(text):
        if token is ESCAPED:
            out.append(ESCAPE)
        elif isinstance(token, Reference):
            if found := placeholders.search(token.raw):
                raise TemplateError([_failure(step, where, token, f", which holds {found.group(0)}: a seed "
                                                                  "placeholder can't go inside a reference")])
            out.append(token.raw)
        else:
            out.append(_seed_literal(token, placeholders, seed))
    return "".join(out)


def _seed_literal(run: str, placeholders: re.Pattern[str], seed: Mapping[str, Any]) -> str:
    pieces: list[tuple[str, bool]] = []
    at = 0
    for match in placeholders.finditer(run):
        pieces.append((run[at:match.start()], False))
        pieces.append((str(seed[match.group(0)[1:-1]]).replace("$", ESCAPE), True))
        at = match.end()
    pieces.append((run[at:], False))
    joined = "".join(text for text, _ in pieces)
    out: list[str] = []
    offset = 0
    for text, from_seed in pieces:
        for j, char in enumerate(text):
            out.append(ESCAPE if char == "$" and not from_seed and _starts_at(joined, offset + j) else char)
        offset += len(text)
    return "".join(out)


def check_declarations(step_type: type[TaskStep]) -> None:
    """Refuse a ``template_fields`` entry that isn't a field path with a ``TemplateKind``, or one that overlaps another,
    as ``env`` and ``env{}`` do, where a string under both would resolve twice, when the class is made."""
    keys: dict[str, tuple[str, ...]] = {}
    for path, kind in step_type.template_fields.items():
        if not isinstance(path, str) or not PATH.fullmatch(path):
            raise ValueError(f"{step_type.__name__}.template_fields: {path!r} is not dotted keys with optional [] or "
                             "{} suffixes")
        if not isinstance(kind, TemplateKind):
            raise ValueError(f"{step_type.__name__}.template_fields[{path!r}]: {kind!r} is not a TemplateKind")
        key = tuple(segment.removesuffix("[]").removesuffix("{}") for segment in path.split("."))
        for other, other_key in keys.items():
            if key[:len(other_key)] == other_key or other_key[:len(key)] == key:
                raise ValueError(f"{step_type.__name__}.template_fields: {other!r} and {path!r} overlap, so a string "
                                 "under both would resolve twice")
        keys[path] = key


def step_problems(step: TaskStep) -> list[str]:
    """What keeps ``step`` from running as written: its template problems and its own ``config_problems``. Every
    collector of a step's problems reads them here, since a step that overrides ``config_problems`` needn't call the
    base's."""
    return [*template_problems(step), *step.config_problems()]
