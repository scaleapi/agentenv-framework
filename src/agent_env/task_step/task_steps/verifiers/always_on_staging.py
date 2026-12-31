"""An always_on run as files an agent judge reads with search and offset reads (``stage_run``), built from the run's
stored timeline and each wake's trajectory: one file per wake, one event per line, so no line is a whole turn.

- ``wakes/wake_NNN.jsonl``: what woke the assistant (``woke``, the user's messages in full ``user_message``, the full
  text it was sent ``wake_input``), then its turn's tool calls with their inputs and results (``tool_call``), its
  own text (``assistant_text``) and its thinking when the trajectory recorded it and the judge's trajectory filter
  asks for it (``assistant_thinking``; ``stages_thinking``), what the harness put in the turn (``harness_note``: a
  compaction summary, a message it sent the assistant, its account of why the wake failed, which has ``failure``,
  what its context guard did, with ``guard``), then the rest of the wake in time order (``app_change`` for every
  change, ``turn_end`` with its closing reply,
  ``message_to_user``, a ``nudge`` and its calls, ``turn_failed`` for a turn that failed and whether the run went on
  after it, the user's reads). A turn that ended at its time or tool-call limit
  while the run went on (the step's ``continue_after_wake_limit``) has ``cut_off`` on its ``turn_end`` (or ``nudge``)
  and a ``wake_cut_off`` line; the next wake's ``woke`` line has ``cut_off_notice``, as it has ``failed_turn_notice``
  after a turn that failed while the run went on (the step's note to the assistant, in its ``wake_input``). A turn's
  trajectory is matched to its wake by the timeline's ``trajectory_url``; one that's missing is a line saying so. A
  helper agent's lines carry ``subagent``; those of a turn the harness asked for carry ``step`` (the PSI harness's
  ``pre_compaction_save``, where only its memory and history tools work; ``after_compaction`` and ``failed_wake``
  for its messages). A call whose result the harness showed the assistant cut or as a stub says so
  (``shown_to_assistant``); the line keeps the whole result.
- ``wakes/results/``: what is too long for a line to be read whole (a tool's input or result, a long message, a guard
  note's lists of the results it hid or cut, a compaction's error), named by wake and call (or line); the line keeps a
  preview. No line is longer than LINE_CHARS, whatever it holds: one still too long then moves a field that says what
  it is too (a made-up tool name) and cuts its previews, and failing that goes whole to a file of its own
  (``line_file``). Lines longer than LINE_CHARS in those files are split, nothing dropped.
- ``events.jsonl``: every line of every wake, and the run's start and end. ``triggers.jsonl``: every trigger firing.
- ``index.md``: a block per wake with its time, what woke it, the user's message, its write actions (tool and key
  arguments) and messages with the ``file:line`` they're at, a
  compaction the harness ran before its turn, and its errors, a failure the harness reports among them, said to be no
  doing of the assistant's when it is the infrastructure's.

A run that kept no timeline is staged from one made of its turns by position (``by_position``): each wake file is
one turn, in the order the turns ran, with the text it was sent and its own events.

Given ``change_values`` (opt-in), each ``app_change`` line also carries the change in full (``changed_fields``) and
is filed where it happened: one seen before its wake's turn, a contact's reply say, before the wake's input, and one a
nudge's turn saw after that turn's lines (the timeline logs both before the event they follow).
"""

from __future__ import annotations

import json
import re
from collections import Counter
from datetime import datetime, timezone
from dataclasses import dataclass, field
from typing import Any, Mapping, Optional, Sequence

from agent_env.task_step.task_steps.always_on import BULKY_EVENT_FIELDS, LIMIT_WORDS, woke_by_text
from agent_env.task_step.task_steps.notification_delivery import label_time
from agent_env.task_step.task_steps.verifiers.judge_utils.trajectory_filter import CompactionType, TrajectoryFilter
from agent_env.task_step.task_steps.verifiers.judge_utils.turn_events import (
    UNKNOWN,
    TurnEvents,
    compaction_words,
    guard_words,
    is_infra_failure,
    shown_words,
)
from agent_env.task_step.task_steps.verifiers.run_context import Firing

WAKES_DIR = "wakes"
RESULTS_DIR = "wakes/results"
INDEX_FILE = "index.md"
EVENTS_FILE = "events.jsonl"
TRIGGERS_FILE = "triggers.jsonl"
# No staged line is longer than this, so a reader shows it whole: past it, the line's longest fields (a tool call's
# input or result first) go to their own files under RESULTS_DIR and the line keeps a preview of each (``fit``).
LINE_CHARS = 1800
PREVIEW_CHARS = 300
# A preview ``fit`` would cut shorter than this to fit its line is dropped instead: its file has the whole.
MIN_PREVIEW_CHARS = 40
# What index.md shows of a message (the wake file has it whole), of one argument, and of one action line.
INDEX_TEXT_CHARS = 400
ARG_CHARS = 40
ARGS_SHOWN = 6
ACTION_CHARS = 240
_DROPPED = frozenset({*BULKY_EVENT_FIELDS, "real_time", "real_elapsed_s", "user_sim_trajectory_urls",
                      "user_sim_trajectories"})
# A tool whose name has one of these words reads; index.md lists every other call as a write action.
_READS = re.compile(r"(?:^|_)(get|list|search|read|find|whoami|snapshot|view|query|lookup|fetch|navigate|wait|hover|"
                    r"resize|tabs|screenshot|console|network|time)(?:_|$)")
_NOT_ACTIONS = frozenset({"message_user", "stay_quiet"})
# A turn the harness asked for before a compaction (only its memory and history tools work in it), the message it
# sends after one and the one after a failed wake; they, and the compaction, come before the wake's input reaches the
# assistant.
_SAVE_STEP = "pre_compaction_save"
_BEFORE_WAKE_STEPS = frozenset({_SAVE_STEP, "after_compaction", "failed_wake"})
# A line's fields that say what and where it is; ``fit`` moves the others first.
_IDENTITY = frozenset({"event", "wake", "at", "call", "turn", "tool", "kind", "state", "outcome", "phase", "by",
                       "step", "subagent", "compaction", "guard", "failure", "internal", "cut_off", "cut_off_notice",
                       "failed_turn_notice", "limit"})
# The parts of an identity field that say what its note is: a guard's action and the wake and call it ran before, who
# wrote a compaction's summary and whether it ran inside a wake, the kind of a failed wake's failure. ``fit`` moves the
# field's other parts as it moves the line's own fields: a guard's lists of the results it hid or cut (hundreds long
# for a mask or a refused call's retry), a compaction's or its save turn's error (the provider's own text), what a
# failed wake was running.
_IDENTIFYING_PARTS = {"guard": frozenset({"action", "wake", "call"}),
                      "compaction": frozenset({"written_by", "mid_wake"}),
                      "failure": frozenset({"kind"})}
# What is left of a line that goes whole to a file of its own (``fit``'s last step), besides that file's name.
_KEPT = frozenset({"event", "wake"})


@dataclass(frozen=True)
class StagedRun:
    """``files`` by path relative to the staging directory; ``record`` is what the verification entry keeps."""

    files: dict[str, str]
    record: dict

    @property
    def thinking_shown(self) -> bool:
        """Whether the judge's trajectory filter asks for the turns' thinking (``stages_thinking``): staged as
        ``assistant_thinking`` lines when it does, else left out (the record's ``thinking_left_out`` counts it). A
        record without it was staged before the filter was read, thinking and all."""
        return self.record.get("thinking_shown", True)

    @property
    def unfiltered_wakes(self) -> list[int]:
        """With the thinking left out, the wakes with a turn staged as recorded (``trajectory_item`` lines: a format
        the staging can't break into events), whose thinking, if they hold any, is still in the files."""
        return self.record.get("thinking_unfiltered_wakes", [])


@dataclass
class _Wake:
    n: int
    at: Optional[str] = None
    woke_by: list[str] = field(default_factory=list)
    head: list[dict] = field(default_factory=list)
    changed_before: list[dict] = field(default_factory=list)  # app changes seen before its turn (with change_values)
    nudge_changes: list[dict] = field(default_factory=list)  # a nudge's, until its turn's lines (with change_values)
    before: list[dict] = field(default_factory=list)  # what the harness ran before the wake's input (a compaction)
    calls: list[dict] = field(default_factory=list)
    body: list[dict] = field(default_factory=list)
    call_count: int = 0

    def lines(self) -> list[dict]:
        """In the order they happened: what woke the assistant, the app changes made before its turn (when filed
        apart), anything the harness ran before the assistant saw the wake's input, then the input, its turn and the
        rest of the wake."""
        return self.head[:1] + self.changed_before + self.before + self.head[1:] + self.calls + self.body \
            + self.nudge_changes


def stages_thinking(trajectory_filter: Optional[TrajectoryFilter]) -> bool:
    """Whether an always_on run's staged files carry the assistant's thinking: only when the judge's trajectory filter
    asks for it, a DEFAULT filter that sets ``include_thinking`` (True; a filter's own default is False). No filter, a
    filter that doesn't set it, or a SCREENSHOT one: no thinking, so the judge grades what the assistant did and said,
    not what it thought. Stricter than the generic path (``keeps_thinking``), which shows a judge with no filter the
    trajectory as recorded."""
    return (trajectory_filter is not None and trajectory_filter.compaction_type == CompactionType.DEFAULT
            and trajectory_filter.include_thinking is True)


def stage_run(timeline: Sequence[dict], turns: Mapping[str, Optional[TurnEvents]], *,
              firings: Sequence[Firing] = (), unavailable: Optional[Mapping[str, str]] = None,
              by_position: bool = False, change_values: Optional[Mapping[tuple[str, Any], Any]] = None,
              trajectory_filter: Optional[TrajectoryFilter] = None) -> StagedRun:
    """The run's files: ``turns`` holds each trajectory the timeline names, by its url (None for one that couldn't be
    read); ``firings`` and ``unavailable`` are the run context's trigger firings and the logs it couldn't read.
    ``by_position``: the timeline is the run's turns in order, one wake a turn (the run kept none of its own), which
    index.md and the record (``turns_by_position``) say. ``change_values``: each app change's ``changed_fields`` (an
    UPDATE's fields with their old and new values, an INSERT's or DELETE's whole row) by its env and changelog id, as
    the env's changes (urn:agentenv:changes/v1) record them. Given, each app_change line carries its own (one not there
    is counted in the record's ``app_change_values``) and is filed where it happened (the module's docstring); not
    given, neither happens. ``trajectory_filter``: the judge's, as the run resolves it; a turn's thinking is staged
    only when it asks for it (``stages_thinking``: none, the default, stages none), which the record's
    ``thinking_shown`` says, else left out and counted in its ``thinking_left_out``. A turn in a format the staging
    can't read is staged as recorded whatever the filter says; with the thinking left out, the record names its wake
    (``thinking_unfiltered_wakes``). That is all the staging reads of the filter: its other settings don't apply to
    these files."""
    stager = _Stager(turns, max((e.get("n") or 0 for e in timeline if e.get("event") == "wake"), default=0))
    stager.thinking = stages_thinking(trajectory_filter)
    stager.by_position = by_position
    stager.change_values = change_values
    for event in timeline:
        stager.add(event)
    return stager.finish(firings, unavailable or {})


def _ending(turn: Optional[TurnEvents]) -> tuple[Optional[str], Optional[str]]:
    """How a turn ended, from its trajectory's last final result: ("failed", its text) when that result is an error,
    ("completed", its text) otherwise, (None, None) when the trajectory has none or couldn't be read."""
    final = next((e for e in reversed(turn.events) if e.get("type") == "final"), None) if turn else None
    if final is None:
        return None, None
    return ("failed" if final.get("error") else "completed"), final.get("text")


def wake_file(n: int, width: int = 3) -> str:
    return f"{WAKES_DIR}/wake_{n:0{width}d}.jsonl"


def wake_width(last_wake: int) -> int:
    """The digits of a run's wake file numbers (``wake_file``'s width), by its last wake: three, more past wake 999."""
    return max(3, len(str(last_wake)))


def _line(event: str, wake: Optional[int], **fields: Any) -> dict:
    return {"event": event, **({"wake": wake} if wake is not None else {}),
            **{k: v for k, v in fields.items() if v is not None and v is not False}}


def _dumps(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, default=str)


def _cut(text: Any, chars: int) -> str:
    text = " ".join(str(text or "").split())
    return text if len(text) <= chars else text[:chars] + "…"


def _short_tool(tool: str) -> str:
    """A tool's own name, without an MCP server prefix (``mcp__server__tool``)."""
    return tool.rsplit("__", 1)[-1]


def is_write_action(tool: str) -> bool:
    name = _short_tool(tool)
    return name not in _NOT_ACTIONS and not _READS.search(name.lower())


def _key_args(tool_input: Any) -> str:
    if not isinstance(tool_input, dict):
        return _cut(_dumps(tool_input), ARG_CHARS) if tool_input not in (None, "") else ""
    shown = [f"{k}={_cut(v if isinstance(v, str) else _dumps(v), ARG_CHARS)}"
             for k, v in list(tool_input.items())[:ARGS_SHOWN]]
    more = len(tool_input) - ARGS_SHOWN
    return " ".join(shown) + (f" (+{more} more)" if more > 0 else "")


class _Stager:
    def __init__(self, turns: Mapping[str, Optional[TurnEvents]], last_wake: int):
        self.turns = turns
        self.width = wake_width(last_wake)
        self.wakes: dict[int, _Wake] = {}
        self.run_lines: list[dict] = []
        self.current = 0
        self.pending_user: list[dict] = []
        self.files: dict[str, str] = {}
        self.formats: Counter = Counter()
        self.raw_bytes = self.staged_bytes = 0
        self.missing: list[int] = []
        self.unreadable: list[int] = []
        self.not_compacted: list[dict] = []
        self.unrecorded_changes = 0
        self.by_changes = False  # whether the run recorded app changes, so write actions are read from them
        self.by_position = False  # whether each wake is one turn by position (the run kept no timeline)
        self.change_values: Optional[Mapping[tuple[str, Any], Any]] = None  # see stage_run
        self.change_values_found = self.change_values_missing = 0
        self.labelled = 0  # trajectories whose spans say which agent made each (``TurnEvents.agent_labels``)
        self.summary_writers: Counter = Counter()  # compactions by who wrote their summary (``written_by``)
        self.guard_actions: Counter = Counter()  # the harness's context guard's actions, by ``action``
        self.shown: Counter = Counter()  # results the harness showed the assistant not whole, by how (``shown.as``)
        self.thinking = False  # whether the judge's trajectory filter asks for the turns' thinking (see stage_run)
        self.thinking_left_out = 0
        self.as_recorded: set[int] = set()  # wakes with a turn staged as recorded (a format the staging can't read)
        self.harness_failures: list[dict] = []  # each wake the harness says failed: {wake, kind}

    def wake(self, n: Optional[int]) -> _Wake:
        n = n or self.current
        return self.wakes.setdefault(n, _Wake(n))

    def add(self, event: dict) -> None:
        kind = event.get("event")
        at = event.get("virtual_time")
        if kind == "wake":
            self.current = event["n"]
            w = self.wake(event["n"])
            w.at, w.woke_by = at, list(event.get("woke_by") or [])
            w.head.append(_line("woke", w.n, at=at, woke_by=w.woke_by, notifications=event.get("notifications") or None,
                                last=event.get("last"), cut_off_notice=event.get("cut_off_notice"),
                                failed_turn_notice=event.get("failed_turn_notice")))
            w.head += [_line(m.pop("event"), w.n, **m) for m in self.pending_user]
            self.pending_user = []
            w.head.append(_line("wake_input", w.n, text=event.get("parts_text") or ""))
        elif kind in ("user_reply_delivered", "scripted_user_line"):
            self.pending_user.append(_line("user_message", None, at=at, text=event.get("text"),
                                           kind="user_reply" if kind == "user_reply_delivered" else event.get("kind"),
                                           done=event.get("done")))
        elif kind == "app_changes":
            w = self.wake(event.get("wake"))
            self.by_changes = True
            # Logged before the wake (or nudge) it was seen in: filed before that wake's input (after the nudge's
            # turn) when asked to, else in the wake's body as logged.
            phase = event.get("phase") if self.change_values is not None else None
            to = w.changed_before if phase == "before_turn" else w.nudge_changes if phase == "nudge" else w.body
            for change in event.get("changes") or []:
                # The changelog's own timestamp is wall-clock time, not the run's pretend time.
                line = _line("app_change", w.n, **{k: v for k, v in change.items() if k not in ("wake", "at")},
                             recorded_at=change.get("at"))
                if self.change_values is not None:
                    key = (change.get("env_id"), change.get("id"))
                    if key not in self.change_values:
                        self.change_values_missing += 1
                    else:
                        self.change_values_found += 1
                        if self.change_values[key] is not None:
                            line["changed_fields"] = self.change_values[key]
                to.append(line)
            if event.get("not_kept"):
                self.unrecorded_changes += event["not_kept"]
                to.append(_line("app_changes_not_recorded", w.n, count=event["not_kept"], phase=event.get("phase")))
        elif kind == "agent_turn_end":
            w = self.wake(event.get("n"))
            lines = self.turn(w, event.get("trajectory_url"), "turn")
            first = next((i for i, line in enumerate(lines) if line.get("step") not in _BEFORE_WAKE_STEPS
                          and "compaction" not in line), len(lines))
            w.before += lines[:first]
            w.calls += lines[first:]
            # The harness counts its save turn's calls in the turn's; they are counted apart.
            saved = sum(1 for line in lines if line["event"] == "tool_call" and line.get("step") == _SAVE_STEP)
            calls = event.get("tool_calls")
            if saved:
                calls = sum(1 for line in lines if line["event"] == "tool_call" and line.get("step") != _SAVE_STEP)
            state, reply = event.get("state"), event.get("plain_reply")
            if self.by_position and state is None and reply is None:
                # No timeline recorded how the turn ended: its trajectory's own final result says, error included.
                state, reply = _ending(self.turns.get(event.get("trajectory_url") or ""))
            w.body.append(_line("turn_end", w.n, at=at, state=state, closing_reply=reply,
                                tool_calls=calls, save_turn_tool_calls=saved or None,
                                messages_to_user=event.get("messages_to_user"),
                                stay_quiet_calls=event.get("stay_quiet_calls") or None,
                                virtual_seconds=event.get("virtual_seconds"), cut_off=event.get("cut_off")))
        elif kind == "nudge":
            w = self.wake(event.get("wake"))
            w.body.append(_line("nudge", w.n, at=at, closing_text=event.get("closing_text"),
                                outcome=event.get("outcome"), state=event.get("state"),
                                reply_after=event.get("plain_reply_after"), cut_off=event.get("cut_off")))
            w.body += self.turn(w, event.get("trajectory_url"), "nudge") + w.nudge_changes
            w.nudge_changes = []
        elif kind == "message_to_user":
            self.wake(event.get("wake")).body.append(_line(
                "message_to_user", event.get("wake") or self.current, at=at, text=event.get("text"),
                after_nudge=event.get("after_nudge"), leftover=event.get("leftover")))
        else:
            fields = {k: v for k, v in event.items() if k not in _DROPPED and k not in ("event", "virtual_time", "wake")}
            if kind in ("start", "end") or not (event.get("wake") or self.current):
                self.run_lines.append(_line(kind, None, at=at, **fields))
            else:
                w = self.wake(event.get("wake"))
                w.body.append(_line(kind, w.n, at=at, **fields))

    def turn(self, w: _Wake, url: Optional[str], which: str) -> list[dict]:
        """A turn's events as lines of wake ``w``; its long inputs and results go to their own files."""
        if not url:
            self.missing.append(w.n)
            return [_line("trajectory_missing", w.n, turn=which)]
        events = self.turns.get(url)
        if events is None:
            self.unreadable.append(w.n)
            return [_line("trajectory_unreadable", w.n, turn=which)]
        self.formats[events.format] += 1
        self.labelled += events.agent_labels
        lines, side = [], 0
        for e in events.events:
            kind = e["type"]
            if kind == "tool_call":
                w.call_count += 1
                line, written = self.call(w, e, which)
                lines.append(line)
                side += written
            elif kind == "text":
                lines.append(_line("assistant_text", w.n, turn=which, step=e.get("step"), text=e["text"],
                                   subagent=e.get("subagent")))
            elif kind == "thinking":
                if not self.thinking:
                    self.thinking_left_out += 1
                    continue
                lines.append(_line("assistant_thinking", w.n, turn=which, step=e.get("step"), text=e["text"],
                                   subagent=e.get("subagent")))
            elif kind == "note":
                if e.get("compaction"):
                    self.summary_writers[e["compaction"]["written_by"]] += 1
                if e.get("guard"):
                    self.guard_actions[str(e["guard"].get("action"))] += 1
                failure = e.get("failure")
                if failure:
                    self.harness_failures.append({"wake": w.n, "kind": failure.get("kind")})
                    # Its message is already in the note's text. The rest stays in ``failure``, whose kind is always
                    # inline; ``fit`` moves a long part of it to a file (``_IDENTIFYING_PARTS``).
                    failure = {k: v for k, v in failure.items() if k != "message"}
                lines.append(_line("harness_note", w.n, turn=which, step=e.get("step"), compaction=e.get("compaction"),
                                   guard=e.get("guard"), failure=failure, text=e["text"]))
            elif kind == "raw":
                # Not broken into events, so no filter reaches inside it: its thinking, if any, is staged too.
                self.as_recorded.add(w.n)
                lines.append(_line("trajectory_item", w.n, turn=which, item=e["event"]))
        staged = sum(len(_dumps(line).encode()) for line in lines) + side
        self.raw_bytes += events.raw_bytes
        self.staged_bytes += staged
        if events.format == UNKNOWN or staged >= events.raw_bytes:
            self.not_compacted.append({"wake": w.n, "turn": which, "format": events.format,
                                       "raw_bytes": events.raw_bytes, "staged_bytes": staged})
        return lines

    def call(self, w: _Wake, e: dict, which: str) -> tuple[dict, int]:
        """The call's line; while it is longer than LINE_CHARS its longer of input and result goes to a file."""
        name = re.sub(r"[^A-Za-z0-9_.-]", "_", _short_tool(e["tool"]))[:60]
        stem = f"{RESULTS_DIR}/wake_{w.n:0{self.width}d}_call_{w.call_count:03d}_{name}"
        if e.get("shown"):
            self.shown[e["shown"]["as"]] += 1
        line = _line("tool_call", w.n, call=w.call_count, turn=which, step=e.get("step"), tool=e["tool"],
                     subagent=e.get("subagent"), internal=e.get("internal"), input=e.get("input"),
                     error=e.get("error"), shown_to_assistant=shown_words(e["shown"]) if e.get("shown") else None)
        if "result" in e:
            line["result"] = e["result"]
        else:
            line["no_result"] = True
        return self.fit(line, stem, ("input", "result"))

    def fit(self, line: dict, stem: str, movable: Sequence[str | tuple[str, str]]) -> tuple[dict, int]:
        """``line`` shortened to LINE_CHARS, so a reader shows it whole, whatever it holds. First its longest
        ``movable`` field at a time goes to a file named from ``stem`` (``<stem>.json``, ``<stem>.txt``, or with
        ``_<field>`` for a field other than a tool call's result) and leaves a preview; a ``(field, part)`` is a part
        of one of its fields, whose ``<part>_file`` and ``<part>_preview`` stay in that field (``_<field>_<part>`` in
        the file's name). A value no longer than a preview stays: moving it would only lengthen the line. A line still
        too long then moves its longest values left inline the same way, those of fields that say what it is included
        (a made-up tool name, a plug-in's outcome); then cuts its previews, longest first, their files having them
        whole; and one too long even then goes whole to a file of its own (``<stem>_line``), leaving its event, its
        wake and that file (``line_file``). Returns the bytes it wrote."""
        written = self._move(line, stem, movable)
        if _too_long(line):
            written += self._move(line, stem, _inline(line))
        _cut_previews(line)
        if _too_long(line):
            whole = {k: line.pop(k) for k in list(line) if k not in _KEPT}
            written += self._write(line, "line", f"{stem}_line", whole)
        return line, written

    def _move(self, line: dict, stem: str, keys: Sequence[str | tuple[str, str]]) -> int:
        """While ``line`` is longer than LINE_CHARS, the longest of ``keys`` longer than a preview to a file (``fit``),
        its preview left in its place; the bytes it wrote."""
        written = 0
        while _too_long(line) and (long := [k for k in keys if len(_dumps(_part(line, k))) > PREVIEW_CHARS]):
            key = max(long, key=lambda k: len(_dumps(_part(line, k))))
            if isinstance(key, tuple):
                outer, name = key
                holder = line[outer] = dict(line[outer])  # a copy: the trajectory's own event keeps every part
                suffix = f"_{outer}_{name}"
            else:
                holder, name, suffix = line, key, "" if key == "result" else "_" + key
            value = holder.pop(name)
            written += self._write(holder, name, f"{stem}{suffix}", value)
            holder[f"{name}_preview"] = _cut(value if isinstance(value, str) else _dumps(value), PREVIEW_CHARS)
        return written

    def _write(self, holder: dict, name: str, stem: str, value: Any) -> int:
        """``value`` to the file ``<stem>.json`` (``.txt`` for a text, or for JSON split into lines of LINE_CHARS),
        named in ``holder`` as ``<name>_file``; the bytes it wrote."""
        body = value if isinstance(value, str) else json.dumps(value, ensure_ascii=False, indent=1, default=str)
        wrapped = _wrapped(body)
        # A wrapped file is .txt even when it held JSON: it no longer parses as one.
        path = f"{stem}.{'txt' if isinstance(value, str) or wrapped != body else 'json'}"
        self.files[path] = wrapped
        holder[f"{name}_file"] = path
        return len(wrapped.encode())

    def fit_all(self, lines: list[dict], prefix: str) -> list[dict]:
        """Every line but a tool call's (``call`` fits those) shortened by ``fit``, its files named by line number: its
        fields that don't say what and where it is (``_IDENTITY``) first, with the parts of those that do which don't
        say what their note is (``_IDENTIFYING_PARTS``)."""
        for i, line in enumerate(lines, 1):
            if line["event"] != "tool_call":
                parts = [(k, p) for k, keep in _IDENTIFYING_PARTS.items() if isinstance(line.get(k), dict)
                         for p in line[k] if p not in keep]
                self.fit(line, f"{RESULTS_DIR}/{prefix}_line_{i:03d}_{line['event']}",
                         [k for k in line if k not in _IDENTITY] + parts)
        return lines

    def finish(self, firings: Sequence[Firing], unavailable: Mapping[str, str]) -> StagedRun:
        if self.pending_user:
            self.run_lines += self.pending_user
        self.fit_all(self.run_lines, "run")
        start = [line for line in self.run_lines if line["event"] != "end"]
        end = [line for line in self.run_lines if line["event"] == "end"]
        everything = list(start)
        index_blocks = []
        for n in sorted(self.wakes):
            w = self.wakes[n]
            lines = self.fit_all(w.lines(), f"wake_{n:0{self.width}d}")
            path = wake_file(n, self.width)
            self.files[path] = "".join(_dumps(line) + "\n" for line in lines)
            everything += lines
            index_blocks.append((w, path, lines))
        everything += end
        # A tool no app change names anywhere in the run may be an app that keeps no change log: its writes are
        # guessed from their names, labelled as such, so they aren't left out of the index.
        run_changing = set().union(*(_changing_tools(lines) for _, _, lines in index_blocks))
        index_blocks = [_index_block(w, path, lines, self.by_changes, run_changing, self.by_position)
                        for w, path, lines in index_blocks]
        self.files[EVENTS_FILE] = "".join(_dumps(line) + "\n" for line in everything)
        self.files[TRIGGERS_FILE] = _triggers(firings, unavailable, self.wakes)
        self.files[INDEX_FILE] = _index(self, index_blocks, start, end, firings)
        record: dict = {"wakes": len(self.wakes), "files": len(self.files),
                        "side_files": sum(1 for p in self.files if p.startswith(RESULTS_DIR + "/")),
                        "trajectories": sum(self.formats.values()), "formats": dict(self.formats),
                        "raw_bytes": self.raw_bytes, "staged_bytes": self.staged_bytes}
        for key, value in (("missing_trajectories", self.missing), ("unreadable_trajectories", self.unreadable),
                           ("not_compacted", self.not_compacted),
                           ("app_changes_not_recorded", self.unrecorded_changes),
                           ("agent_labeled_trajectories", self.labelled),
                           ("compaction_summaries_written_by", dict(sorted(self.summary_writers.items()))),
                           ("context_guard_actions", dict(sorted(self.guard_actions.items()))),
                           ("results_shown_not_whole", dict(sorted(self.shown.items()))),
                           ("thinking_left_out", self.thinking_left_out),
                           ("thinking_unfiltered_wakes", [] if self.thinking else sorted(self.as_recorded)),
                           ("harness_failures", self.harness_failures),
                           ("turns_by_position", self.by_position)):
            if value:
                record[key] = value
        record["thinking_shown"] = self.thinking
        if self.change_values is not None:
            record["app_change_values"] = {"found": self.change_values_found, "missing": self.change_values_missing}
        return StagedRun(self.files, record)


def _part(line: dict, key: str | tuple[str, str]) -> Any:
    """A field of a line, or for ``(field, part)`` that part of one of its fields."""
    return (line.get(key[0]) or {}).get(key[1]) if isinstance(key, tuple) else line.get(key)


def _too_long(line: dict) -> bool:
    return len(_dumps(line)) > LINE_CHARS


def _left(holder: dict, key: str) -> bool:
    """Whether ``key`` is what ``fit`` left in ``holder`` (a line or one of its fields) for a value it moved: a
    ``<name>_file``, or the ``<name>_preview`` beside one. A field of the run's own named ``…_file`` counts too: it
    stays inline, and if that leaves its line too long the line goes whole to a file."""
    return key.endswith("_file") or (key.endswith("_preview") and f"{key[:-len('_preview')]}_file" in holder)


def _inline(line: dict) -> list[str | tuple[str, str]]:
    """What ``line`` still holds inline, as ``fit`` names it: each of its fields but its event and wake and what
    ``fit`` left, a field that is a dict by its parts."""
    fields = [k for k, v in line.items() if k not in _KEPT and not _left(line, k)]
    return ([k for k in fields if not isinstance(line[k], dict)]
            + [(k, p) for k in fields if isinstance(line[k], dict) for p in line[k] if not _left(line[k], p)])


def _cut_previews(line: dict) -> None:
    """While ``line`` is longer than LINE_CHARS, its longest preview (``fit``'s, in the line or one of its fields) cut
    by as much as the line is over, or dropped once that leaves it under MIN_PREVIEW_CHARS: its file has it whole."""
    if not _too_long(line):
        return
    for k, v in list(line.items()):
        if isinstance(v, dict):
            line[k] = dict(v)  # a copy: the trajectory's own event keeps its own
    holders = [line, *(v for v in line.values() if isinstance(v, dict))]
    while _too_long(line) and (previews := [(h, k) for h in holders for k in h
                                             if k.endswith("_preview") and _left(h, k)]):
        holder, key = max(previews, key=lambda hk: len(hk[0][hk[1]]))
        keep = len(holder[key]) - (len(_dumps(line)) - LINE_CHARS) - 1
        if keep < MIN_PREVIEW_CHARS:
            del holder[key]
        else:
            holder[key] = holder[key][:keep] + "…"


def _text(line: dict, key: str) -> Any:
    """A field of a line, or its preview when ``fit`` moved it to a file, or that file's name when ``fit`` cut its
    preview away."""
    if line.get(key) is not None:
        return line[key]
    if line.get(f"{key}_preview") is not None:
        return line[f"{key}_preview"]
    return f"(in {line[f'{key}_file']})" if line.get(f"{key}_file") else None


def _index_facts(line: dict, field: str, chars: int) -> dict:
    """A line's ``field`` (a note's ``guard`` or ``compaction``) as index.md words it: each part by its value or, when
    ``fit`` moved it to a file, its preview, and a text cut to ``chars``, so the words stay short and still say what
    the note did (that a compaction failed). The wake file has every part whole."""
    facts = line[field]
    parts = [k for k in facts if not _left(facts, k)] + [k[:-len("_file")] for k in facts if k.endswith("_file")]
    shown = {part: _text(facts, part) for part in parts}
    return {part: _cut(value, chars) if isinstance(value, str) else value for part, value in shown.items()}


def _changing_tools(lines: list[dict]) -> set[str]:
    """The tools whose calls made the assistant's app changes in a wake, as the changes' actors name them."""
    return {_short_tool(a["tool"]) for line in lines if line["event"] == "app_change" and line.get("by") == "agent"
            for a in line.get("actors") or [] if a.get("tool")}


def _index_block(w: _Wake, path: str, lines: list[dict], by_changes: bool, run_changing: set[str],
                 by_position: bool = False) -> str:
    """The wake's block (``by_position``: the turn's, by its position). With ``by_changes`` its write actions are the
    calls of a tool that made one of the wake's app changes, and calls of a tool no app change in the run names
    (``run_changing``) whose name has no read word are "possible actions"; else (a run whose apps keep no change log)
    every call whose name has no read word is an action (``is_write_action``)."""
    calls = sum(1 for line in lines if line["event"] == "tool_call" and line.get("step") != _SAVE_STEP)
    saved = sum(1 for line in lines if line["event"] == "tool_call" and line.get("step") == _SAVE_STEP)
    changing = _changing_tools(lines)
    head = (f"## Turn {w.n}" if by_position
            else f"## Wake {w.n} · {label_time(w.at)} · woken by {woke_by_text(w.woke_by)}")
    out = [f"{head} · {path} "
           f"({len(lines)} lines, {calls} tool calls{f', plus {saved} in the harness save turn' if saved else ''})"]
    users = [(i, line) for i, line in enumerate(lines, 1) if line["event"] == "user_message"]
    for i, line in users:
        out.append(f"- the user ({label_time(line.get('at'))}): \"{_cut(_text(line, 'text'), INDEX_TEXT_CHARS)}\" "
                   f"({path}:{i})")
    wake_input = next(((i, line) for i, line in enumerate(lines, 1) if line["event"] == "wake_input"), None)
    if not users and wake_input:
        i, line = wake_input
        out.append(f"- input: \"{_cut(_text(line, 'text'), INDEX_TEXT_CHARS)}\" ({path}:{i})")
    changes = Counter()
    acted = False   # whether the assistant's own turn has begun: a harness's step (a save turn) isn't it
    # A wake turn the run recorded as failed has its own error line (``turn_failed``), so its end adds none.
    failed_turn = any(line["event"] == "turn_failed" and line.get("turn") != "nudge" for line in lines)
    for i, line in enumerate(lines, 1):
        event = line["event"]
        acted = acted or (event in ("assistant_text", "assistant_thinking", "tool_call") and not line.get("step"))
        tool = _text(line, "tool") or ""   # a made-up name too long for its line: its preview
        # A tool the harness provides itself ("internal": its notes, its look-ups of past wakes) changes no app.
        own = bool(line.get("internal"))
        writes = not own and (_short_tool(tool) in changing if by_changes else is_write_action(tool))
        guessed = (by_changes and not own and not writes and _short_tool(tool) not in run_changing
                   and is_write_action(tool))
        if event == "tool_call" and (writes or guessed):
            action = _cut(f"{_short_tool(tool)} {_key_args(line.get('input', line.get('input_preview')))}", ACTION_CHARS)
            kind = "possible action (no app change names this tool)" if guessed else "action"
            out.append(f"- {'FAILED ' if line.get('error') else ''}{kind}: {action} ({path}:{i})")
        elif event == "tool_call" and line.get("error"):
            out.append(f"- error: {_cut(_short_tool(tool), ACTION_CHARS)} failed ({path}:{i})")
        elif event == "message_to_user":
            out.append(f"- sent the user ({label_time(line.get('at'))}): \"{_cut(_text(line, 'text'), INDEX_TEXT_CHARS)}\" "
                       f"({path}:{i})")
        elif event == "woke" and line.get("cut_off_notice"):
            told = line["cut_off_notice"]
            out.append(f"- opened by telling the assistant that wake {told.get('wake')}'s turn was cut off at its "
                       f"{_limit_words(told.get('limit'))} ({path}:{i})")
        elif event == "woke" and line.get("failed_turn_notice"):
            told = line["failed_turn_notice"]
            which = "nudge turn" if told.get("turn") == "nudge" else "turn"
            out.append(f"- opened by telling the assistant that wake {told.get('wake')}'s {which} ended with an error "
                       f"(the run's note, not the user's words) ({path}:{i})")
        elif event == "turn_end":
            if line.get("stay_quiet_calls"):
                out.append(f"- stayed quiet ({path}:{i})")
            if line.get("cut_off"):
                out.append(f"- cut off: its turn reached its {_limit_words(line['cut_off'])}; the wake ended there "
                           f"and the run went on ({path}:{i})")
            elif line.get("state") not in (None, "completed", "TaskState.completed") and not failed_turn:
                out.append(f"- error: its turn ended {line.get('state')} ({path}:{i})")
        elif event == "turn_failed":
            which = "nudge turn" if line.get("turn") == "nudge" else "turn"
            then = "the wake ended there and the run went on" if line.get("went_on") else "the run ended there"
            out.append(f"- error: its {which} failed ({line.get('error_code') or line.get('error_type')}); {then} "
                       f"({path}:{i})")
        elif event in ("trajectory_missing", "trajectory_unreadable"):
            out.append(f"- error: the {line.get('turn')}'s trajectory is "
                       f"{'missing' if event == 'trajectory_missing' else 'unreadable'}: its tool calls aren't here "
                       f"({path}:{i})")
        elif event == "nudge":
            cut = (f"; its nudge turn was cut off at its {_limit_words(line['cut_off'])} and the run went on"
                   if line.get("cut_off") else "")
            out.append(f"- nudged after closing text; then {line.get('outcome')}{cut} ({path}:{i})")
        elif event == "harness_note" and line.get("compaction") is not None:
            during = acted or bool(line["compaction"].get("mid_wake"))
            # Its errors as much as index.md shows of a message.
            facts = _index_facts(line, "compaction", INDEX_TEXT_CHARS)
            out.append(f"- {_compaction_line(facts, during=during)} ({path}:{i})")
        elif event == "harness_note" and line.get("guard") is not None:
            # Its lists (the results' handles and tools) as much as index.md shows of an argument.
            out.append(f"- context guard (the harness's): {guard_words(_index_facts(line, 'guard', ARG_CHARS))} "
                       f"({path}:{i})")
        elif event == "harness_note" and line.get("failure"):
            failure = line["failure"]
            whose = "; an infrastructure failure isn't the assistant's doing" if is_infra_failure(failure) else ""
            out.append(f"- error: the harness says the wake failed ({failure.get('kind')}){whose} ({path}:{i})")
        elif event == "app_change":
            changes["by the assistant" if line.get("by") == "agent" else "by others" if line.get("by")
                    else "with no known actor"] += 1
        elif event == "app_changes_not_recorded":
            out.append(f"- {line.get('count')} app changes weren't recorded ({path}:{i})")
    if changes:
        out.append("- app changes: " + ", ".join(f"{count} {who}" for who, count in changes.items())
                   + f" (\"event\": \"app_change\" in {path})")
    untold = sum(1 for line in lines if line["event"] == "app_change" and line.get("by") == "agent"
                 and not any(a.get("tool") for a in line.get("actors") or []))
    if untold:
        out.append(f"- {untold} of the assistant's app changes name no tool (made through a website, say)")
    return "\n".join(out)


def _limit_words(limit: Any) -> str:
    """A turn's limit in words ("time limit", "tool-call limit")."""
    return LIMIT_WORDS.get(limit, str(limit or "limit").replace("_", " "))


def _compaction_line(facts: dict, *, during: bool = False) -> str:
    """index.md's words for a compaction the harness ran before the wake's turn, or ``during`` it, from its note's
    ``compaction``: who wrote its summary, and what it did."""
    writer = "the assistant's own model" if facts["written_by"] == "assistant" else "the harness"
    words = compaction_words(facts)
    return (f"compaction by the harness, {'partway through' if during else 'before'} this wake's turn, its summary "
            f"written by {writer}" + (": " + "; ".join(words) if words else ""))


def _index(stager: _Stager, blocks: list[str], start: list[dict], end: list[dict],
           firings: Sequence[Firing]) -> str:
    first = next((line for line in start if line["event"] == "start"), {})
    last = end[0] if end else {}
    width = stager.width
    lines = ["# The run, wake by wake", "",
             f"{len(stager.wakes)} turns of the assistant, in the order they ran. The run kept no timeline, so each "
             "wake file is one turn by its position (a nudge's turn is one of its own), not a wake of the run: it has "
             "the text the turn was sent (\"wake_input\") and the turn's own events, and no times, app changes, "
             "messages to the user or reads of them (the judge prompt's wake-by-wake record and the user's chat have "
             "those)." if stager.by_position else
             f"{len(stager.wakes)} wakes, from {label_time(first.get('at'))} to {label_time(last.get('at'))}. "
             f"End: {last.get('note') or '(not recorded)'} (end reason: {last.get('reason')}).",
             "",
             f"Each wake's events are in {wake_file(1, width)} … {wake_file(max(stager.wakes or [1]), width)}, one JSON "
             "object a line; `file:line` below points into them. Long tool results and inputs are in "
             f"{RESULTS_DIR}/ (the tool_call line names its file). {EVENTS_FILE} has every wake's lines in one file; "
             f"{TRIGGERS_FILE} has every trigger firing. A line too long to read whole names the file in {RESULTS_DIR}/ "
             "that holds each of its longest fields (\"<field>_file\") and keeps a preview of each, shortened or left "
             "out when the line needs it; a line that is only \"event\", \"wake\" and \"line_file\" was too long to "
             "show, and its file holds the whole line.",
             "",
             "Actions below are the assistant's tool calls of a tool that changed the apps' data in that wake (from the "
             "apps' change logs). A \"possible action\" is a call of a tool no app change in the run names whose name "
             "has no read word (get, list, search, …): an app that keeps no change log, or a write that changed "
             "nothing." if stager.by_changes else
             "Actions below are the assistant's tool calls whose tool name has no read word (get, list, search, …): "
             + ("without the run's timeline its app changes aren't here" if stager.by_position
                else "this run's apps kept no change log") + ", so this is a guess from the name."]
    gaps = sorted(set(stager.missing) | set(stager.unreadable))
    if gaps:
        lines += ["", "Wakes whose tool calls are not here (their trajectory is missing or unreadable): "
                  + ", ".join(str(n) for n in gaps) + "."]
    if firings:
        per: dict[str, list[Firing]] = {}
        for f in firings:
            per.setdefault(f"{f.trigger_id} ({f.source})", []).append(f)
        lines += ["", "## Triggers"]
        for name, fs in per.items():
            failed = sum(1 for f in fs if not f.ok)
            times = [f.virtual_time for f in fs if f.virtual_time]
            span = f", {label_time(min(times).isoformat())} to {label_time(max(times).isoformat())}" if times else ""
            lines.append(f"- {name}: fired {len(fs) - failed}, failed {failed}{span}")
    return "\n".join(lines + [""] + [block + "\n" for block in blocks])


def _triggers(firings: Sequence[Firing], unavailable: Mapping[str, str], wakes: Mapping[int, _Wake]) -> str:
    """One line per firing, oldest first, with the last wake at or before its pretend time (``after_wake``, 0 before
    the first; null when no wake has a time, as in a run staged by position); then one per firing log that couldn't
    be read."""
    starts = sorted((t, n) for n, w in wakes.items() if (t := _instant(w.at)))
    out = []
    for f in sorted(firings, key=lambda f: f.at):
        vt = f.virtual_time.isoformat().replace("+00:00", "Z") if f.virtual_time else None
        when = _instant(f.virtual_time)
        after = max((n for t, n in starts if when and t <= when), default=0) if starts else None
        out.append(_dumps({"trigger_id": f.trigger_id, "source": f.source, "fired": f.ok, "at": vt,
                           "recorded_at": f.at.isoformat(), "after_wake": after, "provoked_by": f.provoked_by}))
    out += [_dumps({"unavailable": source, "why": why}) for source, why in unavailable.items() if source != "conversation"]
    return "".join(line + "\n" for line in out)


def _instant(value: Any) -> Optional[datetime]:
    """A time (a datetime or an ISO string, "Z" or an offset; naive is UTC) as an aware datetime, for comparing."""
    if isinstance(value, str):
        try:
            value = datetime.fromisoformat(value.replace("Z", "+00:00"))
        except ValueError:
            return None
    if not isinstance(value, datetime):
        return None
    return value if value.tzinfo else value.replace(tzinfo=timezone.utc)


def _wrapped(text: str) -> str:
    """``text`` with every line longer than LINE_CHARS split into lines of LINE_CHARS, nothing dropped, so a reader
    that cuts long lines shows it all."""
    if all(len(line) <= LINE_CHARS for line in text.split("\n")):
        return text
    return "\n".join(line[i:i + LINE_CHARS] if line else ""
                     for line in text.split("\n") for i in range(0, max(len(line), 1), LINE_CHARS))


# A wake file or a result file of one (wake_012.jsonl, wake_012_call_004_…, wake_012_line_003_…); not a glob's prefix
# (wake_0*.jsonl, wake_00[1-4].jsonl), which names no wake.
_WAKE_NAME = re.compile(r"wake_(\d+)(?=\.jsonl|_call_|_line_)")
# A shell loop over wake numbers (``for w in 080 075; do … wake_$w.jsonl``): the numbers it names.
_WAKE_LOOP = re.compile(r"\bfor\s+(\w+)\s+in\s+([\d\s]+?)\s*;")
# A glob or directory walk that takes every wake file at once.
_ALL_WAKES = re.compile(r"wake_\*|wakes/\*|os\.walk|rglob|listdir")
_WAKE_FIELD = re.compile(r'"wake":\s*(\d+)')
# A call's input as a staged line holds it: one with a ``wake`` argument (the PSI harness's history_read) names a wake
# the agent read back, not one the judge opened.
_CALL_INPUT = re.compile(r'"input":\s*\{[^{}]*\}')
_HELPER_TOOLS = frozenset({"Agent", "Task", "Workflow"})


def judge_reads(judge: TurnEvents) -> dict:
    """What a judge's trajectory shows it read of the staged run, whichever tool it read with (Read, Grep, or Bash
    running grep, sed or python): the wakes its calls named (a file, a result file, a shell loop's numbers) or whose
    events came back in a result (``"wake": N``; a result of reading index.md, which names every wake, doesn't count,
    nor does a staged call's input such as history_read's ``{"wake": N}``),
    whether one call took every wake file at once (``read_all_wakes``), whether it read index.md or searched
    events.jsonl / triggers.jsonl, and any helper agent it started."""
    calls = [e for e in judge.events if e["type"] == "tool_call"]
    wakes: set[int] = set()
    every = False
    for call in calls:
        named = _dumps(call.get("input"))
        wakes |= {int(n) for n in _WAKE_NAME.findall(named)}
        for var, numbers in _WAKE_LOOP.findall(named):
            if f"wake_${var}" in named or f"wake_${{{var}}}" in named:
                wakes |= {int(n) for n in numbers.split()}
        every = every or bool(_ALL_WAKES.search(named))
        if INDEX_FILE not in named:
            # A text result (Grep's lines, several events.jsonl lines) is searched as it is: serializing it would
            # escape its quotes.
            result = call.get("result")
            result = _CALL_INPUT.sub("", result if isinstance(result, str) else _dumps(result))
            wakes |= {int(n) for n in _WAKE_FIELD.findall(result)}
    text = " ".join(_dumps(c.get("input")) for c in calls)
    return {"tool_calls": len(calls), "wakes_opened": sorted(n for n in wakes if n >= 1), "read_all_wakes": every,
            "read_index": INDEX_FILE in text, "searched_events": EVENTS_FILE in text,
            "read_triggers": TRIGGERS_FILE in text,
            "helpers_started": sum(1 for c in calls if _short_tool(c["tool"]) in _HELPER_TOOLS)}
