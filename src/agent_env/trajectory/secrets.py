"""What an export redacts from each document before writing it: the run's secrets this machine's config can resolve
(the model key and headers, and the per-run secrets the run names by reference) wherever they occur, in the forms an
agent's own atif/1 reads redact them in; the password and credential-like query values of any URL; the credential of
an Authorization header or a bearer token; and any string shaped like a well-known credential. Each is written
``[redacted:<length>]``, as an agent's reads write it; media files aren't scanned."""
from __future__ import annotations

import logging
import re
from collections import Counter
from collections.abc import Iterable, Mapping
from typing import Any, TypeVar

from agentenv_protocol.a2a_agent import Secrets, header_secrets, query_credentials

from agent_env.config import get_config
from agent_env.config.loader import ENV_REF_PREFIX, SECRET_REF_PREFIX
from agent_env.task_step.context import redacted_key

logger = logging.getLogger(__name__)

T = TypeVar("T")

#: The rule a value of the run's own secrets is counted under.
RUN_SECRET = "run-secret"
#: The rule a URL's password or credential-like query value is counted under.
URL_CREDENTIAL = "url-credential"
_MARKER = "[redacted:"
#: A run of the characters a URL holds, up to a space, a quote or an angle bracket; one holding ``://`` holds URLs.
_URL_TEXT = re.compile(r"[^\s\"'<>\\]+")
#: Each place a URL starts in such a run, a URL inside another URL's text included, and its authority, which runs to
#: the next ``/``, ``?`` or ``#`` (so no further than the next URL's ``//``) and ends in ``user:password@`` when it
#: carries one. A scheme is a letter and at most 15 letters, digits or ``+`` (https, postgres, git+ssh): one holding
#: ``-`` or ``.``, which a scheme may but a token followed by ``.https://`` would too, isn't taken as a URL's start.
_AUTHORITY = re.compile(r"\b(?=[A-Za-z][A-Za-z0-9+]{0,15}://([^/?#]*))")
#: A ``name=value`` query pair in such a run.
_QUERY_PAIR = re.compile(r"[?&]([^=&?#]*=[^&?#]*)")
#: What a sentence or a list puts after a URL, which isn't part of a query value it ends.
_TRAILING = ",.;)"
#: Credentials told by their shape alone: by a prefix their issuer reserves for them, or by the header or scheme that
#: carries them, whose credential alone (the group, which holds a digit, as a token does and a word doesn't) is
#: redacted. Ordinary text rarely matches.
CREDENTIAL_SHAPES: dict[str, re.Pattern[str]] = {
    "authorization": re.compile(
        r"(?i)\b(?:proxy-)?authorization[\"']?\s*[:=]\s*[\"']?(?:(?:bearer|basic|token|digest)\s+)?"
        r"((?=[A-Za-z._~+/=-]*[0-9])[A-Za-z0-9._~+/=-]{8,})"),
    "bearer-token": re.compile(r"(?i)\bbearer\s+((?=[A-Za-z._~+/=-]*[0-9])[A-Za-z0-9._~+/=-]{16,})"),
    "private-key": re.compile(r"-----BEGIN[A-Z ]{0,40} PRIVATE KEY-----.*?-----END[A-Z ]{0,40} PRIVATE KEY-----",
                              re.DOTALL),
    "aws-access-key-id": re.compile(r"\b(?:AKIA|ASIA)[0-9A-Z]{16}\b"),
    "github-token": re.compile(r"\b(?:gh[pousr]_[A-Za-z0-9]{36,255}|github_pat_[A-Za-z0-9_]{22,255})\b"),
    "slack-token": re.compile(r"\bxox[abposr]-[A-Za-z0-9-]{10,250}"),
    "anthropic-key": re.compile(r"\bsk-ant-[A-Za-z0-9_-]{20,}"),
    "openai-style-key": re.compile(r"\bsk-(?=[A-Za-z0-9_-]*[A-Z])(?=[A-Za-z0-9_-]*[0-9])(?:proj-|svcacct-|admin-)?[A-Za-z0-9_-]{20,}"),
    "google-api-key": re.compile(r"\bAIza[0-9A-Za-z_-]{35}\b"),
    "hugging-face-token": re.compile(r"\bhf_[A-Za-z0-9]{30,}\b"),
    "stripe-live-key": re.compile(r"\b[rs]k_live_[A-Za-z0-9]{20,}\b"),
    "jwt": re.compile(r"\beyJ[A-Za-z0-9_-]{10,}\.eyJ[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,}"),
}


class Redactor:
    """Redacts ``known`` values, URL credentials and credential-shaped strings from every string a value holds, its
    mappings' keys included, counting what it redacted by rule (``counts``). Values are matched as an agent's own reads
    match its secrets (``Secrets``), a value too short to redact everywhere left as they leave it."""

    def __init__(self, known: Iterable[str] = ()) -> None:
        self._known = Secrets()
        self._known.add_all(known, source="the run's configuration", warn=False)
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
        text = self._scrubbed(URL_CREDENTIAL, self._url_credentials(text), text)
        text = self._scrubbed(RUN_SECRET, self._known, text)
        for rule, shape in CREDENTIAL_SHAPES.items():
            text = shape.sub(lambda match, rule=rule: self._redacted(rule, match), text)
        return text

    def _url_credentials(self, text: str) -> Secrets:
        """The credentials ``text``'s URLs carry in the open, each password and credential-like query value. Read
        before any other rule writes a marker into a URL, and in one pass over each run of URL characters, however many
        URLs it holds."""
        found = Secrets()
        for run in _URL_TEXT.finditer(text):
            chunk = run.group(0)
            if "://" not in chunk:
                continue
            starts = list(_AUTHORITY.finditer(chunk))
            for start, after in zip(starts, [*(later.start() for later in starts[1:]), len(chunk)]):
                userinfo, at, _ = start.group(1).rpartition("@")
                if at and ":" in userinfo:
                    found.add(userinfo.partition(":")[2], source="a URL", warn=False)
                segment = chunk[start.start():after]
                # Its query as a parser reads it, a value holding '?' included, and each pair, as one that goes on
                # after a URL inside it does. A value ends where the next URL starts.
                values = query_credentials(segment.partition("?")[2].partition("#")[0])
                values += [value for pair in _QUERY_PAIR.finditer(segment) for value in query_credentials(pair.group(1))]
                found.add_all([value.rstrip(_TRAILING) for value in values], source="a URL", warn=False)
        return found

    def _scrubbed(self, rule: str, secrets: Secrets, text: str) -> str:
        """``text`` with ``secrets`` redacted wherever they occur, each counted under ``rule``."""
        before = text.count(_MARKER)
        text = secrets.scrub(text)
        if redacted := text.count(_MARKER) - before:
            self.counts[rule] += redacted
        return text

    def _redacted(self, rule: str, match: re.Match[str]) -> str:
        """The match with its credential redacted: the shape's group where it has one, else the whole match."""
        self.counts[rule] += 1
        group = 1 if match.re.groups else 0
        start, end = match.start(group) - match.start(), match.end(group) - match.start()
        whole = match.group(0)
        return f"{whole[:start]}[redacted:{end - start}]{whole[end:]}"


def run_secrets(user_overrides: Mapping[str, Any] | None) -> list[str]:
    """The run's secrets this machine's config resolves: the configured model key and credential headers, and each
    per-run secret the run names by a bare ``secret:``/``env:`` reference. One that doesn't resolve here is skipped with
    a warning naming its reference, never its value."""
    config = get_config()
    model = config.section("model")
    found: list[str] = []
    try:
        found.append(config.get_litellm_api_key())
    except ValueError as exc:
        if model.get("api_key"):
            _unresolved("[model] api_key", exc)
    try:
        base_url = config.get_litellm_base_url()
    except ValueError:  # no model endpoint here, so the run's agents were handed no headers from this config
        base_url = None
    if base_url:
        try:
            found += header_secrets(config.get_model_headers(base_url))
        except ValueError as exc:
            _unresolved("[model.headers]", exc)
    for key, value in (user_overrides or {}).items():
        if not redacted_key(key):
            continue
        for reference in _references(value):
            try:
                resolved = config.resolve_reference(reference)
            except Exception as exc:
                _unresolved(f"the run's {key} ({reference})", exc)
                continue
            if isinstance(resolved, str):
                found.append(resolved)
            elif isinstance(resolved, Mapping):
                found += header_secrets(resolved)
    return [value for value in found if value]


def _unresolved(what: str, exc: Exception) -> None:
    logger.warning(f"{what} doesn't resolve here, so the export can't redact its value wherever it occurs "
                   f"({type(exc).__name__}: {exc})")


def _references(value: Any) -> list[str]:
    if isinstance(value, str):
        return [value] if value.startswith((ENV_REF_PREFIX, SECRET_REF_PREFIX)) and "?" not in value else []
    if isinstance(value, Mapping):
        return [reference for item in value.values() for reference in _references(item)]
    return []
