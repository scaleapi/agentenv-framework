"""The values a run keeps out of what it records: each env value its steps' templates resolve under a variable or key
name that looks secret (``is_secret_key``), written ``[redacted:<length>]`` wherever it occurs, raw, JSON-escaped or
percent-encoded, when it has 8 characters or more. The run's live context holds it; nothing stores it."""

from __future__ import annotations

import json
from typing import Any, TypeVar
from urllib.parse import quote

from agentenv_protocol.a2a_agent import Secrets

from agent_env.config.describe import is_secret_key

T = TypeVar("T")


class ScrubRegistry:
    """A run's scrubbed values. A copy of the context shares it rather than copying it, so the scheduler's snapshot of
    the context before a step scrubs what the step's own copy registers."""

    def __init__(self) -> None:
        self._secrets = Secrets()
        self._held = False
        self._forms: dict[str, set[str]] = {}
        self._shared: set[str] = set()
        self._structures: list[tuple[dict | list, str]] = []

    def add(self, value: str, *names: str | int) -> None:
        """Scrub ``value`` from now on when one of ``names``, the variable it was read from or the key it was given
        under, looks secret."""
        if any(isinstance(name, str) and is_secret_key(name) for name in names):
            self._secrets.add(value, source="a template", warn=False)
            if self._secrets.scrub(value) != value:
                self._held = True
                for form in _forms(value):
                    self._forms.setdefault(f"[redacted:{len(form)}]", set()).add(form)
                self._shared = {marker for marker, forms in self._forms.items() if len(forms) > 1}
                if (structure := _container(value)) is not None:
                    self._structures.append((structure, f"[redacted:{len(value)}]"))

    @property
    def held(self) -> bool:
        """Whether there is a value to scrub: one under ``Secrets``' 8-character floor never is."""
        return self._held

    def scrub(self, value: T) -> T:
        """``value`` with every scrubbed value redacted in its strings, its mappings' keys included; ``value`` itself
        while there is none."""
        return self._secrets.scrub(value)

    def scrub_text(self, text: str) -> str:
        """``text`` with every scrubbed value redacted; a JSON object or array, or lines of them, redacted as parsed
        values and written again when that redacts something, so a value inside a number can't leave it unparseable
        (the number stays as it is, as in every record). A string in it that is itself a JSON object or array, as an
        OpenTelemetry span's prompt and completion are, is redacted the same way, and so is an object or array equal to
        a value that is itself one, however it is written."""
        scrubbed = self.scrub(text)
        if scrubbed == text and not self._structures:
            return text
        if (rows := _json_lines(text)) is not None:
            out = [row if isinstance(row, str) else self._parsed(row) for row in rows]
            if out == rows:
                return text
            return "\n".join(row if isinstance(row, str) else json.dumps(new, ensure_ascii=False)
                             for row, new in zip(rows, out))
        if (document := _container(text)) is not None:
            out = self._parsed(document)
            return text if out == document else json.dumps(out, ensure_ascii=False, indent=1)
        return scrubbed

    def _parsed(self, value: Any) -> Any:
        if isinstance(value, (dict, list)):
            for structure, marker in self._structures:
                if value == structure:
                    return marker
        if isinstance(value, str):
            scrubbed = self.scrub(value)
            if (scrubbed != value or self._structures) and (inner := _container(value)) is not None:
                out = self._parsed(inner)
                if out == inner:
                    return value
                return out if isinstance(out, str) else json.dumps(out, ensure_ascii=False)
            return scrubbed
        if isinstance(value, dict):
            return {self.scrub(key): self._parsed(item) for key, item in value.items()}
        if isinstance(value, list):
            return [self._parsed(item) for item in value]
        return value

    def restore(self, stored: Any, live: Any) -> Any:
        """``stored``, a record of ``live``, with each part that is that part of ``live`` scrubbed taken from ``live``,
        unless it holds a marker two scrubbed strings of one length write, which could stand for either. Below a part
        the record changed, a mapping's key is matched to the one key of ``live`` that scrubs to it, none when two do,
        and a list's item to an item of ``live`` that scrubs to it, by the same rule; what matches nothing stays as the
        record has it."""
        if not self._held:
            return stored
        if self.scrub(live) == stored and not self._shares(stored):
            return live
        if isinstance(stored, dict) and isinstance(live, dict):
            keys: dict[Any, list[Any]] = {}
            for key in live:
                keys.setdefault(self.scrub(key), []).append(key)
            out: dict[Any, Any] = {}
            for key, value in stored.items():
                match = [] if self._shares(key) else keys.get(key, [])
                if len(match) == 1:
                    out[match[0]] = self.restore(value, live[match[0]])
                else:
                    out[key] = value
            return out
        if isinstance(stored, list) and isinstance(live, list):
            pool = [(self.scrub(item), item) for item in live]
            items = []
            for item in stored:
                at = None if self._shares(item) else next(
                    (i for i, (scrubbed, _) in enumerate(pool) if scrubbed == item), None)
                items.append(item if at is None else pool.pop(at)[1])
            return items
        return stored

    def _shares(self, part: Any) -> bool:
        """Whether ``part`` holds a marker that two scrubbed strings of one length write."""
        if not self._shared:
            return False
        if isinstance(part, str):
            return any(marker in part for marker in self._shared)
        if isinstance(part, dict):
            return any(self._shares(key) or self._shares(value) for key, value in part.items())
        if isinstance(part, list):
            return any(self._shares(item) for item in part)
        return False

    def __deepcopy__(self, memo: dict) -> ScrubRegistry:
        return self


def _container(text: str) -> dict | list | None:
    try:
        value = json.loads(text)
    except ValueError:
        return None
    return value if isinstance(value, (dict, list)) else None


def _json_lines(text: str) -> list[Any] | None:
    """``text``'s lines, each JSON object or array parsed and each blank one as it is, when every other line is one;
    None otherwise, as for a document spread over lines."""
    rows: list[Any] = []
    for line in text.split("\n"):
        row = line if not line.strip() else _container(line)
        if row is None:
            return None
        rows.append(row)
    return rows if any(not isinstance(row, str) for row in rows) else None


def _forms(value: str) -> set[str]:
    """The strings ``Secrets`` scrubs for ``value``: raw, JSON-escaped with and without ASCII escapes, and
    percent-encoded."""
    return {value, json.dumps(value)[1:-1], json.dumps(value, ensure_ascii=False)[1:-1], quote(value, safe="")}
