"""What an always_on step's prompt response keeps of each turn's prompt, and each cut turn's whole prompt again from the
run's stored timeline.

The prompt response keeps each turn's parts (``source_agent_per_turn_prompt_parts``) cut (``kept_parts``): each text
part to ``TURN_TEXT_CHARS``, and once ``TURN_TEXT_TOTAL_CHARS`` are kept in all, a note in place of the rest. The
timeline keeps each turn's whole text in its event, a wake's or a nudge's (``turn_text``): its text parts joined by a
newline, with each one's length, so the join splits back into them. ``whole_prompts`` gives each cut turn's parts back
from there, for ``agent-env trajectory renormalize``."""
from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Optional

TURN_TEXT_CHARS = 4000
TURN_TEXT_TOTAL_CHARS = 400_000
#: What ends a text part cut to its room.
CUT = "… (cut)"
#: The part that stands for the rest of a turn once the prompt response holds ``TURN_TEXT_TOTAL_CHARS``: always the
#: turn's last, so a text alike before it is the turn's own.
CUT_NOTE = {"kind": "text", "text": "(cut: the run's stored timeline has this wake's full text)"}
#: The timeline's events that are the step's turns, in the order its prompt response keeps them: a run's turns all
#: have one, and a turn that never answered, which has one but no trajectory, ends the run.
TURN_EVENTS = ("wake", "nudge")


@dataclass(frozen=True)
class WholePrompt:
    """A cut turn's prompt as the timeline gives it back: its parts, ``joined`` when the timeline doesn't say where
    its text parts begin, so they are one, as the timeline joins them; or, with no parts, why it stays cut."""

    parts: Optional[list[dict]] = None
    joined: bool = False
    reason: Optional[str] = None


def kept_parts(parts: Sequence[dict], used: int) -> list[dict]:
    """What the prompt response keeps of one turn's ``parts``, the turns before it having kept ``used`` characters:
    ``TURN_TEXT_CHARS`` of each text, until ``TURN_TEXT_TOTAL_CHARS`` in all; then the note. Other parts (files, data)
    as they are."""
    kept = []
    for part in parts:
        if part.get("kind") != "text":
            kept.append(part)
            continue
        text = part.get("text") or ""
        room = min(TURN_TEXT_CHARS, TURN_TEXT_TOTAL_CHARS - used)
        if room <= 0:
            kept.append(dict(CUT_NOTE))
            break
        if len(text) > room:
            part = {**part, "text": text[:room] + CUT}
        used += len(part["text"])
        kept.append(part)
    return kept


def kept_chars(turns: Iterable[Optional[Sequence[Mapping[str, Any]]]]) -> int:
    """The characters the prompt response kept of ``turns``' text, from which the next turn's cut counts."""
    return sum(len(part.get("text") or "") for turn in turns for part in turn or ())


def turn_text(parts: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """A turn's whole text as its timeline event keeps it: its text parts joined by a newline (``parts_text``), and
    each one's length (``text_lengths``)."""
    texts = [part.get("text", "") for part in parts if part.get("kind") == "text"]
    return {"parts_text": "\n".join(texts), "text_lengths": [len(text) for text in texts]}


def was_cut(kept: Optional[Sequence[Mapping[str, Any]]]) -> bool:
    """Whether the prompt response cut a turn it kept as ``kept``."""
    return _noted(kept) or any(part.get("kind") == "text" and (part.get("text") or "").endswith(CUT)
                               for part in kept or ())


def whole_prompts(kept_turns: Sequence[Optional[Sequence[dict]]], timeline: Optional[Sequence[Mapping[str, Any]]],
                  missing: Optional[str] = None) -> dict[int, WholePrompt]:
    """Each cut turn's whole prompt, by its 0-based place in ``kept_turns``, from its event in ``timeline``, whose
    ``TURN_EVENTS`` are the turns in order (``missing``: why there's no timeline). Split back by the event's lengths,
    its parts must cut to exactly what the step kept. Without lengths, as a timeline written before it kept them, its
    text parts are one, which must hold what the step kept of each, in order. A turn whose event is missing, holds no
    text, or doesn't match what the step kept stays cut, with the reason."""
    events = [event for event in timeline or () if event.get("event") in TURN_EVENTS]
    found = {}
    for index, kept in enumerate(kept_turns):
        if not was_cut(kept):
            continue
        if timeline is None:
            found[index] = WholePrompt(reason=missing or "the run stored no timeline")
        elif index >= len(events):
            found[index] = WholePrompt(reason="the run's timeline has no event for it")
        else:
            found[index] = _whole(list(kept or ()), events[index], kept_chars(kept_turns[:index]))
    return found


def _whole(kept: list[dict], event: Mapping[str, Any], used: int) -> WholePrompt:
    text = event.get("parts_text")
    if not isinstance(text, str):
        return WholePrompt(reason=f"its timeline {event.get('event')} event keeps no text")
    if "text_lengths" not in event:
        body = kept[:-1] if _noted(kept) else kept
        pieces = [part.get("text") or "" for part in body if part.get("kind") == "text"]
        if not _holds(text, [piece.removesuffix(CUT) for piece in pieces]):
            return WholePrompt(reason=f"its timeline {event.get('event')} event's text doesn't hold what its step kept")
        return WholePrompt(parts=_joined(kept, text), joined=True)
    texts = _split(text, event["text_lengths"])
    parts = _rebuilt(kept, texts) if texts is not None else None
    if parts is None or kept_parts(parts, used) != kept:
        return WholePrompt(reason=f"its timeline {event.get('event')} event's text doesn't cut to what its step kept")
    return WholePrompt(parts=parts)


def _split(text: str, lengths: Any) -> Optional[list[str]]:
    """``text`` split back into the parts of ``lengths`` joined by a newline, or None when it isn't such a join."""
    if not isinstance(lengths, list) or not all(isinstance(n, int) and not isinstance(n, bool) and n >= 0
                                                for n in lengths):
        return None
    if sum(lengths) + max(len(lengths) - 1, 0) != len(text):
        return None
    texts, at = [], 0
    for length in lengths:
        texts.append(text[at:at + length])
        at += length + 1
    return texts if "\n".join(texts) == text else None


def _rebuilt(kept: list[dict], texts: list[str]) -> Optional[list[dict]]:
    """The turn's parts: ``kept`` with each text part's whole text in its place, and at the note, the texts it stood
    for; None when the texts are more or fewer than that."""
    parts, rest, noted = [], iter(texts), _noted(kept)
    for part in kept[:-1] if noted else kept:
        if part.get("kind") == "text":
            text = next(rest, None)
            if text is None:
                return None
            part = {**part, "text": text}
        parts.append(part)
    if noted:
        return parts + [{"kind": "text", "text": text} for text in rest]
    return parts if next(rest, None) is None else None


def _joined(kept: list[dict], text: str) -> list[dict]:
    """``kept`` with its text parts, the note included, one part of ``text`` where the first was."""
    parts, placed = [], False
    for part in kept:
        if part.get("kind") != "text":
            parts.append(part)
        elif not placed:
            parts.append({"kind": "text", "text": text})
            placed = True
    return parts


def _noted(kept: Optional[Sequence[Mapping[str, Any]]]) -> bool:
    """Whether ``kept`` ends with the note that stands for the rest of its turn."""
    return bool(kept) and kept[-1] == CUT_NOTE


def _holds(text: str, pieces: Iterable[str]) -> bool:
    """Whether ``text`` holds each of ``pieces``, one after another."""
    at = 0
    for piece in pieces:
        found = text.find(piece, at)
        if found < 0:
            return False
        at = found + len(piece)
    return True
