"""The env's date in Grok Build's model calls. The Grok CLI is a static binary, which no preloaded library reaches, so it
stays on real time and writes the machine's date where it tells the model the date; while this agent follows an armed
clock, each CLI run's model relay puts the env's date there instead. The pattern below is where the pinned CLI,
TOOLS_CLI_VERSION, writes its date; tst/integration/agent/grok_build_env_date_test.py checks it against it."""

from __future__ import annotations

import asyncio
import contextlib
import json
import os
import re
import signal
import time

from agent_egress import clock_armed
from model_relay import Refusal

# The <user_info> block that opens the first user message of a session (the CLI's user-message preamble), and its date
# line. The CLI starts the text with the block, so a text that only quotes one, a task's prompt say, is left as written.
_USER_INFO = re.compile(r"<user_info>\n.*?</user_info>", re.S)
_DATE_LINE = re.compile(r"(?m)^Today's date: (?P<date>[^\n]*)$")
_ISO_DATE = re.compile(r"-?\d{4,}-\d{2}-\d{2}")
_ROLES = ("user", "developer", "system")
_DATE_TIMEOUT_S = 5
# How much of what a failing date printed its refusal quotes.
_SHOWN_CHARS = 200


async def env_date_rewrite(body: bytes) -> bytes:
    """The model call with the env's date in place of the CLI's, while this agent follows an armed clock; unchanged
    otherwise. A call that isn't JSON, a date this doesn't know how to place, or a date that can't be read is refused,
    so the model is never told the machine's date instead."""
    if not clock_armed():
        return body
    try:
        request = json.loads(body)
    except ValueError as exc:
        raise Refusal("the model call isn't JSON this agent can read, so the model can't be told the env's date") \
            from exc
    if not isinstance(request, dict):
        return body
    blocks = [(holder, key, block) for holder, key in _texts(request) if (block := _preamble(holder[key])) is not None]
    dated = [(holder, key, block) for holder, key, block in blocks if _DATE_LINE.search(block.group(0))]
    if not dated:
        return body
    if any(not _ISO_DATE.fullmatch(_DATE_LINE.search(block.group(0)).group("date")) for _, _, block in dated):
        raise Refusal("Grok Build's <user_info> block has a date this agent doesn't know how to place, so the model "
                      "can't be told the env's date")
    today = await _env_today()
    for holder, key, block in dated:
        text = holder[key]
        new_block = _DATE_LINE.sub(f"Today's date: {today}", block.group(0))
        holder[key] = text[:block.start()] + new_block + text[block.end():]
    # Escaped, so a lone surrogate an MCP server's tool sent, which UTF-8 can't encode, goes as it came.
    return json.dumps(request, separators=(",", ":")).encode()


def _texts(request: dict):
    """Each text of the request's input messages in ``_ROLES``, as (holder, key), so it can be replaced in place."""
    for item in request.get("input") or []:
        if not isinstance(item, dict) or item.get("role") not in _ROLES or item.get("type", "message") != "message":
            continue
        content = item.get("content")
        if isinstance(content, str):
            yield item, "content"
        elif isinstance(content, list):
            yield from ((part, "text") for part in content if isinstance(part, dict) and isinstance(part.get("text"), str))


def _preamble(text: str) -> re.Match | None:
    """The CLI's <user_info> block when it opens ``text``, else None."""
    return _USER_INFO.match(text, len(text) - len(text.lstrip()))


async def _env_today() -> str:
    """The env's date as the CLI writes its own (``%Y-%m-%d``, in this zone). It comes from ``date``: this server runs
    on real time, but what it starts reads the env's clock, as the model's commands do."""
    def unread(reason: str) -> Refusal:
        return Refusal(f"the env's date couldn't be read for the model: {reason}")

    try:
        code, out, err = await _read_date()
    except TimeoutError:
        raise unread(f"date gave no answer within {_DATE_TIMEOUT_S} s") from None
    except OSError as exc:
        raise unread(f"{type(exc).__name__}: {exc}") from exc
    if code != 0:
        raise unread(f"date exited {code}: {err.decode(errors='replace').strip()[:_SHOWN_CHARS]}")
    try:
        seconds, _ = out.decode().split()
        day = time.localtime(int(seconds))
    except (ValueError, OverflowError, OSError) as exc:
        raise unread(f"date printed {out.decode(errors='replace')[:_SHOWN_CHARS]!r}") from exc
    return f"{day.tm_year:04d}-{day.tm_mon:02d}-{day.tm_mday:02d}"


async def _read_date() -> tuple[int, bytes, bytes]:
    """``date``'s exit code and output. Past the timeout its process group is killed, which reaches anything it left
    holding its output, even after it exited itself."""
    environ = {name: value for name, value in os.environ.items() if name != "AGENTENV_REAL_TIME"}
    proc = await asyncio.create_subprocess_exec("date", "+%s %N", stdout=asyncio.subprocess.PIPE,
                                                stderr=asyncio.subprocess.PIPE, env=environ, start_new_session=True)
    try:
        out, err = await asyncio.wait_for(proc.communicate(), timeout=_DATE_TIMEOUT_S)
    except BaseException:
        with contextlib.suppress(ProcessLookupError, PermissionError):
            os.killpg(proc.pid, signal.SIGKILL)
        with contextlib.suppress(TimeoutError):
            await asyncio.wait_for(proc.wait(), _DATE_TIMEOUT_S)
        raise
    return proc.returncode, out, err
