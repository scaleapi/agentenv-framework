"""What an export redacts from each document before writing it: the run's secrets this machine's config can resolve
(the model key and headers, and the per-run secrets the run names by reference) wherever they occur, in the forms an
agent's own atif/1 reads redact them in, and any string shaped like a well-known credential. Each is written
``[redacted:<length>]``, as an agent's reads write it; media files aren't scanned."""
from __future__ import annotations

import json
import logging
import re
from collections import Counter
from collections.abc import Iterable, Mapping
from typing import Any, TypeVar
from urllib.parse import quote

from agent_env.config import get_config
from agent_env.config.loader import ENV_REF_PREFIX, SECRET_REF_PREFIX
from agent_env.task_step.context import redacted_key

logger = logging.getLogger(__name__)

T = TypeVar("T")

#: A shorter value isn't redacted wherever it occurs, as an agent's reads leave it: that would mangle ordinary text.
MIN_SECRET_LENGTH = 8
#: The rule a value of the run's own secrets is counted under.
RUN_SECRET = "run-secret"
#: Credentials told by their shape alone, each by a prefix its issuer reserves for it, so ordinary text rarely matches.
CREDENTIAL_SHAPES: dict[str, re.Pattern[str]] = {
    "private-key": re.compile(r"-----BEGIN[A-Z ]{0,40} PRIVATE KEY-----.*?-----END[A-Z ]{0,40} PRIVATE KEY-----",
                              re.DOTALL),
    "aws-access-key-id": re.compile(r"\b(?:AKIA|ASIA)[0-9A-Z]{16}\b"),
    "github-token": re.compile(r"\b(?:gh[pousr]_[A-Za-z0-9]{36,255}|github_pat_[A-Za-z0-9_]{22,255})\b"),
    "slack-token": re.compile(r"\bxox[abposr]-[A-Za-z0-9-]{10,250}"),
    "anthropic-key": re.compile(r"\bsk-ant-[A-Za-z0-9_-]{20,}"),
    "openai-style-key": re.compile(r"\bsk-(?:proj-|svcacct-|admin-)?[A-Za-z0-9_-]{20,}"),
    "google-api-key": re.compile(r"\bAIza[0-9A-Za-z_-]{35}\b"),
    "hugging-face-token": re.compile(r"\bhf_[A-Za-z0-9]{30,}\b"),
    "stripe-live-key": re.compile(r"\b[rs]k_live_[A-Za-z0-9]{20,}\b"),
    "jwt": re.compile(r"\beyJ[A-Za-z0-9_-]{10,}\.eyJ[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,}"),
}
_PLAIN_HEADERS = frozenset({"accept", "content-encoding", "content-length", "content-type", "user-agent"})


class Redactor:
    """Redacts ``known`` values and credential-shaped strings from every string a value holds, its mappings' keys
    included, counting what it redacted by rule (``counts``)."""

    def __init__(self, known: Iterable[str] = ()) -> None:
        forms = {form for value in known if len(value) >= MIN_SECRET_LENGTH for form in _forms(value)}
        self._known = re.compile("|".join(map(re.escape, sorted(forms, key=len, reverse=True)))) if forms else None
        self.counts: Counter[str] = Counter()

    def redact(self, value: T) -> T:
        if isinstance(value, str):
            return self._text(value)  # type: ignore[return-value]
        if isinstance(value, dict):
            return {self.redact(key): self.redact(item) for key, item in value.items()}  # type: ignore[return-value]
        if isinstance(value, list):
            return [self.redact(item) for item in value]  # type: ignore[return-value]
        return value

    def _text(self, text: str) -> str:
        if self._known is not None:
            text = self._known.sub(lambda match: self._redacted(RUN_SECRET, match), text)
        for rule, shape in CREDENTIAL_SHAPES.items():
            text = shape.sub(lambda match, rule=rule: self._redacted(rule, match), text)
        return text

    def _redacted(self, rule: str, match: re.Match[str]) -> str:
        self.counts[rule] += 1
        return f"[redacted:{len(match.group(0))}]"


def run_secrets(user_overrides: Mapping[str, Any] | None) -> list[str]:
    """The run's secrets this machine's config resolves: the configured model key and credential headers, and each
    per-run secret the run names by a bare ``secret:``/``env:`` reference. One that doesn't resolve here is skipped with
    a warning naming its reference, never its value."""
    config = get_config()
    found: list[str] = []
    try:
        found.append(config.get_litellm_api_key())
    except ValueError:  # no model key configured here
        pass
    try:
        found += _header_values(config.get_model_headers(config.get_litellm_base_url()))
    except ValueError:  # no model endpoint configured here, so no headers
        pass
    for key, value in (user_overrides or {}).items():
        if not redacted_key(key):
            continue
        for reference in _references(value):
            try:
                resolved = config.resolve_reference(reference)
            except Exception as exc:
                logger.warning(f"the run's {key} names {reference}, which doesn't resolve here, so the export can't "
                               f"redact its value wherever it occurs ({type(exc).__name__})")
                continue
            if isinstance(resolved, str):
                found.append(resolved)
            elif isinstance(resolved, Mapping):
                found += _header_values(resolved)
    return [value for value in found if value]


def _references(value: Any) -> list[str]:
    if isinstance(value, str):
        return [value] if value.startswith((ENV_REF_PREFIX, SECRET_REF_PREFIX)) and "?" not in value else []
    if isinstance(value, Mapping):
        return [reference for item in value.values() for reference in _references(item)]
    return []


def _header_values(headers: Mapping[str, Any]) -> list[str]:
    return [value for name, value in headers.items()
            if isinstance(value, str) and str(name).lower() not in _PLAIN_HEADERS]


def _forms(text: str) -> set[str]:
    """How a secret can appear in a stored string, as an agent's reads match it: raw, JSON-escaped with and without
    ASCII escapes, and percent-encoded, as in another URL's query."""
    return {text, json.dumps(text)[1:-1], json.dumps(text, ensure_ascii=False)[1:-1], quote(text, safe="")}
