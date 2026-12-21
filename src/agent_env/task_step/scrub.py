"""The values a run keeps out of what it records: each env value its steps' templates resolve under a variable or key
name that looks secret (``is_secret_key``), written ``[redacted:<length>]`` wherever it occurs, raw, JSON-escaped or
percent-encoded, when it has 8 characters or more. The run's live context holds it; nothing stores it."""

from __future__ import annotations

from typing import Any, TypeVar

from agentenv_protocol.a2a_agent import Secrets

from agent_env.config.describe import is_secret_key

T = TypeVar("T")


class ScrubRegistry:
    """A run's scrubbed values. A copy of the context shares it rather than copying it, so the scheduler's snapshot of
    the context before a step scrubs what the step's own copy registers."""

    def __init__(self) -> None:
        self._secrets = Secrets()
        self._held = False

    def add(self, value: str, *names: str | int) -> None:
        """Scrub ``value`` from now on when one of ``names``, the variable it was read from or the key it was given
        under, looks secret."""
        if any(isinstance(name, str) and is_secret_key(name) for name in names):
            self._secrets.add(value, source="a template", warn=False)
            self._held = self._held or self._secrets.scrub(value) != value

    @property
    def held(self) -> bool:
        """Whether there is a value to scrub: one under ``Secrets``' 8-character floor never is."""
        return self._held

    def scrub(self, value: T) -> T:
        """``value`` with every scrubbed value redacted in its strings, its mappings' keys included; ``value`` itself
        while there is none."""
        return self._secrets.scrub(value)

    def scrub_bytes(self, body: bytes) -> bytes:
        """``scrub`` for a UTF-8 body, such as a JSON page."""
        return self.scrub(body.decode()).encode() if self._held else body

    def restore(self, stored: Any, live: Any) -> Any:
        """``stored``, a record of ``live``, with each part that is that part of ``live`` scrubbed taken from ``live``.
        Below a part the record changed, a mapping's key is matched to the one key of ``live`` that scrubs to it, none
        when two do, and a list's item to an item of ``live`` that scrubs to it; what matches nothing stays as the
        record has it."""
        if not self._held:
            return stored
        if self.scrub(live) == stored:
            return live
        if isinstance(stored, dict) and isinstance(live, dict):
            keys: dict[Any, list[Any]] = {}
            for key in live:
                keys.setdefault(self.scrub(key), []).append(key)
            out: dict[Any, Any] = {}
            for key, value in stored.items():
                match = keys.get(key, [])
                if len(match) == 1:
                    out[match[0]] = self.restore(value, live[match[0]])
                else:
                    out[key] = value
            return out
        if isinstance(stored, list) and isinstance(live, list):
            pool = [(self.scrub(item), item) for item in live]
            items = []
            for item in stored:
                at = next((i for i, (scrubbed, _) in enumerate(pool) if scrubbed == item), None)
                items.append(item if at is None else pool.pop(at)[1])
            return items
        return stored

    def __deepcopy__(self, memo: dict) -> ScrubRegistry:
        return self
