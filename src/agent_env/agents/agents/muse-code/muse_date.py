"""The env's date in Muse Code's model calls. The Muse CLI is a static binary, which no preloaded library reaches, so it
stays on real time. It never states the date to the model, but it files each session's log under the day it began
(`sessions/YYYY/MM/DD/<id>/`) and names that path to the model; while this agent follows an armed clock, each CLI run's
model relay puts the env's date in that path instead. The pattern below is where the pinned CLI, TOOLS_CLI_VERSION, names
the path; tst/integration/agent/muse_code_env_date_test.py checks it against it."""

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

# The session-identity reminder at the head of a session's developer message, and the dated session-log path it names.
_IDENTITY = re.compile(r'<system-reminder source="session-identity">\n.*?</system-reminder>', re.S)
_LOG_PATH = re.compile(r"(?m)^(Current session log: .*?/sessions/)(?P<date>[^/\n]*/[^/\n]*/[^/\n]*)(/)")
_DAY = re.compile(r"\d{4,}/\d{2}/\d{2}")
_ROLES = ("developer", "system", "user")
_DATE_TIMEOUT_S = 5
# How much of what a failing date printed its refusal quotes.
_SHOWN_CHARS = 200


async def env_date_rewrite(body: bytes) -> bytes:
    """The model call with the env's date in the session-log path the CLI names, while this agent follows an armed
    clock; unchanged otherwise. A call that isn't JSON, a path whose date this doesn't know how to place, or a date that
    can't be read is refused, so the model is never told the machine's date instead."""
    if not clock_armed():
        return body
    try:
        request = json.loads(body)
    except ValueError as exc:
        raise Refusal("the model call isn't JSON this agent can read, so the model can't be told the env's date") \
            from exc
    if not isinstance(request, dict):
        return body
    dated = [(holder, key, block) for holder, key in _texts(request) for block in _IDENTITY.finditer(holder[key])
             if _LOG_PATH.search(block.group(0))]
    if not dated:
        return body
    if any(not _DAY.fullmatch(_LOG_PATH.search(block.group(0)).group("date")) for _, _, block in dated):
        raise Refusal("Muse Code's session-log path has a date this agent doesn't know how to place, so the model can't "
                      "be told the env's date")
    today = await _env_today()
    for holder, key in {(id(holder), key): (holder, key) for holder, key, _ in dated}.values():
        holder[key] = _IDENTITY.sub(lambda block: _LOG_PATH.sub(rf"\g<1>{today}\g<3>", block.group(0)), holder[key])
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


async def _env_today() -> str:
    """The env's date as the CLI files its session logs (``%Y/%m/%d``, in this zone). It comes from ``date``: this
    server runs on real time, but what it starts reads the env's clock, as the model's commands do."""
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
    return f"{day.tm_year:04d}/{day.tm_mon:02d}/{day.tm_mday:02d}"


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
