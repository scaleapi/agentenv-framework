"""A Hermes plugin, loaded by Hermes itself, that the agent's bridge drives each turn through.

`hermes agentenv turn` runs one turn in this process, the way `hermes -z` once did, rather than handing it to a Hermes
gateway: so the turn ends with this process, and a timeout or cancel that kills it stops the turn. Hermes' plugin
hooks write the turn's events, each as one JSON line, to the pipe AGENTENV_EVENTS_FD names, as they happen; the bridge
reads them as the turn's trajectory. Each event is a hook's name as ``type`` and the hook's fields the bridge keeps.

On an armed env clock the bridge runs this process on real time and passes ``--env-clock``: everything the process
starts follows the env's clock, and the dates Hermes shows the model are read from one of those (``_EnvDatetime``).
"""

from __future__ import annotations

import base64
import json
import mimetypes
import os
import re
import subprocess
import sys
import threading
import time
import types
from datetime import datetime
from pathlib import Path

_EVENTS_FD = "AGENTENV_EVENTS_FD"
#: Set by the bridge only for a task that builds an atif/1 copy, the one reader of a result's image bytes.
_RECORD_MEDIA = "AGENTENV_RECORD_MEDIA"
_write_lock = threading.Lock()
_MEDIA_TAG = re.compile(r"MEDIA:(/[^\s\"'\\]+)")
# The Hermes release whose names --env-clock replaces (hermes_time.datetime, hermes_state_ids.new_session_id and the
# copies its modules bind by import); a test holds it to the Dockerfile's HERMES_COMMIT, so a bump checks them again.
ENV_CLOCK_HERMES_COMMIT = "bf0203a794a07aac3ff764972ab9087baa4e4f4e"
# The env's time, in whole seconds since the epoch, as a command the model runs reads it: whole seconds, as %N beside a
# negative %s reads a second off before 1970.
ENV_TIME_COMMAND = ("date", "+%s")
# How long that command may take, as long as the other clocked agents give the date they read (codex_date.py and its
# like); one that takes longer fails the turn rather than show the model the machine's date.
_ENV_TIME_TIMEOUT_S = 5


def _message(message) -> dict:
    """The assistant message Hermes normalized from the model's answer, as plain data and whole: its text, its
    reasoning and its tool calls, each call's arguments the JSON string the model wrote."""
    calls = [{"id": call.id, "name": call.name, "arguments": call.arguments}
             for call in getattr(message, "tool_calls", None) or ()]
    reasoning = getattr(message, "reasoning", None) or getattr(message, "reasoning_content", None)
    shaped = {"content": getattr(message, "content", None), "reasoning": reasoning, "tool_calls": calls}
    return {name: value for name, value in shaped.items() if value}


def _answer(response) -> str | None:
    """An auxiliary call's answer text, from Hermes' sanitized record of its response."""
    message = response.get("assistant_message") if isinstance(response, dict) else None
    return message.get("content") if isinstance(message, dict) else None


def _media(payload: dict) -> list[dict] | None:
    """The images a tool's result names by ``MEDIA:<path>`` in Hermes' media cache, as a screenshot an MCP tool
    returned, read while the file is there: a route that takes no images hands the model that path alone. Only for a
    task that builds an atif/1 copy (``_RECORD_MEDIA``), so no other run's native log holds its screenshots twice."""
    result, home = payload.get("result"), os.environ.get("HERMES_HOME")
    if not isinstance(result, str) or not home or os.environ.get(_RECORD_MEDIA) != "1":
        return None
    cache, media = Path(home, "cache").resolve(), []
    for tagged in dict.fromkeys(_MEDIA_TAG.findall(result)):
        path = Path(tagged).resolve()
        kind = mimetypes.guess_type(path.name)[0] or ""
        if not (kind.startswith("image/") and path.is_relative_to(cache)):
            continue
        try:
            data = path.read_bytes()
        except OSError:
            continue
        media.append({"path": tagged, "media_type": kind, "data": base64.b64encode(data).decode()})
    return media or None


# Each hook this plugin records, and the fields of its payload an event keeps.
_HOOKS = {
    "on_session_start": ("session_id", "model"),
    "pre_tool_call": ("session_id", "turn_id", "api_request_id", "tool_call_id", "tool_name", "args"),
    # With ``media``, the images its result names in Hermes' media cache (``_ADDED``).
    "post_tool_call": ("session_id", "turn_id", "api_request_id", "tool_call_id", "tool_name", "result", "status",
                       "duration_ms", "error_type", "error_message"),
    # ``response`` is Hermes' sanitized record of the model's answer, its strings cut at 8000 characters; ``message``
    # the answer whole (``assistant_message``). ``usage`` is the call's token counts, normalized (``prompt_tokens``
    # counts the cache), never truncated; ``started_at`` when the request went out, in epoch seconds.
    "post_api_request": ("session_id", "turn_id", "api_request_id", "api_call_count", "model", "response_model",
                         "started_at", "finish_reason", "response", "usage", "assistant_message"),
    "api_request_error": ("session_id", "turn_id", "api_request_id", "api_call_count", "retry_count", "model",
                          "started_at", "status_code", "reason", "retryable", "error"),
    # A title, compression or vision call, each attempt: its counts as post_api_request's, and its answer's text
    # (``response``).
    "post_auxiliary_call": ("session_id", "turn_id", "api_request_id", "aux_task", "model", "response_model",
                            "started_at", "usage", "response", "error"),
    "subagent_start": ("parent_session_id", "child_session_id", "child_subagent_id", "child_role", "child_goal"),
    "subagent_stop": ("parent_session_id", "child_session_id", "child_status", "child_summary"),
    "post_compaction": ("session_id", "old_session_id", "kind", "reason", "before_tokens", "after_tokens"),
    "post_llm_call": ("session_id", "turn_id", "assistant_response"),
    "on_session_end": ("session_id", "turn_id", "completed", "failed", "interrupted", "turn_exit_reason"),
}
# Payload fields an event keeps under a name and in a form of their own, by hook.
_SHAPED = {
    "post_api_request": {"assistant_message": ("message", _message)},
    "post_auxiliary_call": {"response": ("content", _answer)},
}
# Fields an event adds, each made from the hook's whole payload, by hook.
_ADDED = {
    "post_tool_call": {"media": _media},
}


class _EnvDatetime(datetime):
    """``datetime`` whose ``now`` is the env's time, read from a command this process starts: this process stays on
    real time, and what it starts follows the env's clock."""

    @classmethod
    def now(cls, tz=None) -> datetime:
        out = subprocess.run(ENV_TIME_COMMAND, capture_output=True, text=True, check=True,
                             timeout=_ENV_TIME_TIMEOUT_S).stdout
        return datetime.fromtimestamp(int(out), tz)


def _show_the_envs_date() -> None:
    """Hermes' dates on the env's clock: the date it shows (``hermes_time.now``: the ``Conversation started`` line,
    ``Today's date`` after a rebuild, and a compaction summary's date) and the session ids it mints, whose stamp its
    start date is read from: ``new_session_id`` and every copy a loaded module bound by import, as ``agent.agent_init``
    and ``agent.conversation_compression`` (a compaction's new session) do. A module loaded later binds the
    replacement, and none is imported here, so Hermes loads its modules in its own order. Hermes' own modules, which only
    its process has, are imported here, as an unarmed turn needs neither."""
    import hermes_state_ids
    import hermes_time

    hermes_time.datetime = _EnvDatetime
    minted = hermes_state_ids.new_session_id

    def new_session_id(now: datetime | None = None, **kwargs) -> str:
        return minted(_EnvDatetime.now(), **kwargs)

    for module in list(sys.modules.values()):
        if isinstance(module, types.ModuleType):
            for name, value in list(vars(module).items()):
                if value is minted:
                    setattr(module, name, new_session_id)


def _write(event: dict) -> None:
    descriptor = os.environ.get(_EVENTS_FD)
    if not descriptor:
        return
    line = (json.dumps(event, ensure_ascii=False, default=str) + "\n").encode()
    with _write_lock:
        os.write(int(descriptor), line)


def _recorder(hook: str, fields: tuple[str, ...]):
    shaped, added = _SHAPED.get(hook, {}), _ADDED.get(hook, {})

    def record(**payload) -> None:
        event = {"type": hook, "timestamp": int(time.time() * 1000)}
        for name in fields:
            value = payload.get(name)
            if name in shaped and value is not None:
                name, value = shaped[name][0], shaped[name][1](value)
            if value is not None:
                event[name] = value
        for name, make in added.items():
            if (value := make(payload)) is not None:
                event[name] = value
        _write(event)
    return record


def _setup(parser) -> None:
    commands = parser.add_subparsers(dest="agentenv_command", required=True)
    turn = commands.add_parser("turn", help="Run one turn and exit")
    turn.add_argument("--prompt-file", required=True, help="The turn's message, read from this file")
    turn.add_argument("--model")
    turn.add_argument("--provider")
    turn.add_argument("--resume", help="The session the turn continues")
    turn.add_argument("--reasoning", help="The reasoning effort")
    turn.add_argument("--usage-file", help="Where to write the turn's usage report")
    turn.add_argument("--env-clock", action="store_true",
                      help="This process is on real time while the env's clock is armed: show the model the env's date")


def _handle(args) -> None:
    # The one-shot runner: the turn in this process, then Hermes' own cleanup and a hard exit.
    from hermes_cli.main import _run_and_exit_oneshot

    if args.env_clock:
        _show_the_envs_date()
    with open(args.prompt_file, encoding="utf-8") as prompt:
        message = prompt.read()
    _run_and_exit_oneshot(message, model=args.model, provider=args.provider, resume=args.resume,
                          reasoning=args.reasoning, usage_file=args.usage_file)


def register(ctx) -> None:
    ctx.register_cli_command("agentenv", "Run one agent-env turn in this process", _setup, _handle)
    for hook, fields in _HOOKS.items():
        ctx.register_hook(hook, _recorder(hook, fields))
