"""What an always_on step keeps of each turn's prompt, cut, and each cut turn's whole prompt had again from the run's
stored timeline: split back by the text lengths its event keeps and checked to cut to what the step kept; joined, from
a timeline that kept no lengths; and left cut, with the reason, when the timeline doesn't give it."""
from __future__ import annotations

import pytest

from agent_env.task_step.task_steps import always_on_prompts as prompts
from agent_env.task_step.task_steps.always_on_prompts import (
    CUT,
    CUT_NOTE,
    TURN_TEXT_CHARS,
    WholePrompt,
    kept_chars,
    kept_parts,
    turn_text,
    was_cut,
    whole_prompts,
)

FILE = {"kind": "file", "file": {"name": "notes.pdf", "uri": "s3://bucket/notes.pdf"}}


def _text(text: str, source: str | None = None) -> dict:
    return {"kind": "text", "text": text, **({"metadata": {"agentenv": {"source": source}}} if source else {})}


def _run(turns: list[list[dict]], *, events: tuple[str, ...] = ()) -> tuple[list[list[dict]], list[dict]]:
    """What a run's prompt response keeps of ``turns`` and the timeline it stores, a wake event per turn but those
    ``events`` names (by its place) a nudge, as always_on logs them."""
    kept, timeline = [], [{"event": "start"}]
    for index, parts in enumerate(turns):
        kept.append(kept_parts(parts, kept_chars(kept)))
        kind = events[index] if index < len(events) else "wake"
        timeline += [{"event": kind, "n": index + 1, **turn_text(parts)}, {"event": "agent_turn_end", "n": index + 1}]
    return kept, timeline


def test_each_text_part_is_cut_to_its_room_and_past_the_total_a_note_stands_for_the_rest(monkeypatch):
    monkeypatch.setattr(prompts, "TURN_TEXT_TOTAL_CHARS", 9_000)
    long = "x" * 5_000
    kept = kept_parts([_text("short"), FILE, _text(long)], 0)
    assert kept == [_text("short"), FILE, _text("x" * TURN_TEXT_CHARS + CUT)]
    assert kept_parts([_text(long), _text("after"), FILE], 8_000) == [_text("x" * 1_000 + CUT), CUT_NOTE]
    assert kept_parts([_text("one"), _text("two")], 9_000) == [CUT_NOTE]
    assert not was_cut([_text("short"), FILE]) and was_cut(kept) and was_cut([CUT_NOTE])


def test_a_cut_turn_is_whole_again_from_its_wake_event_s_text_and_lengths():
    turn = [_text("rules", "rules"), FILE, _text("a" * 6_000 + "\nsecond line\n" + "b" * 100), _text("", "empty"),
            _text("line one\nline two", "reminder")]
    kept, timeline = _run([[_text("hello")], turn])
    assert not was_cut(kept[0]) and was_cut(kept[1])
    assert whole_prompts(kept, timeline) == {1: WholePrompt(parts=turn)}


def test_turns_past_the_total_have_every_text_the_note_stood_for(monkeypatch):
    monkeypatch.setattr(prompts, "TURN_TEXT_TOTAL_CHARS", 9_000)
    turns = [[_text("x" * 5_000), _text("y" * 3_000)], [_text("z" * 4_000), _text("late one"), _text("late two")],
             [_text("nudge text", "nudge")]]
    kept, timeline = _run(turns, events=("wake", "wake", "nudge"))
    assert kept[1] == [_text("z" * 1_993 + CUT), CUT_NOTE] and kept[2] == [CUT_NOTE]
    whole = whole_prompts(kept, timeline)
    assert sorted(whole) == [0, 1, 2]
    assert whole[0].parts == turns[0] and whole[2].parts == [_text("nudge text")]
    assert whole[1].parts == [_text("z" * 4_000), _text("late one"), _text("late two")]


def test_a_timeline_that_kept_no_lengths_gives_the_turn_s_text_joined_where_its_first_text_was():
    turn = [FILE, _text("a" * 5_000), _text("b" * 10)]
    kept, timeline = _run([turn])
    del timeline[1]["text_lengths"]
    [found] = whole_prompts(kept, timeline).values()
    assert found == WholePrompt(parts=[FILE, _text("a" * 5_000 + "\n" + "b" * 10)], joined=True)


def test_a_turn_the_timeline_doesn_t_give_stays_cut_with_the_reason():
    turns = [[_text("a" * 5_000)], [_text("nudge " * 1_000, "nudge")], [_text("c" * 5_000)]]
    kept, timeline = _run(turns, events=("wake", "nudge"))
    del timeline[3]["parts_text"], timeline[3]["text_lengths"]  # as a nudge event before it kept its text
    timeline = timeline[:-2]  # the run ended before its last turn's event was stored
    whole = whole_prompts(kept, timeline)
    assert whole[0].parts == turns[0]
    assert whole[1] == WholePrompt(reason="its timeline nudge event keeps no text")
    assert whole[2] == WholePrompt(reason="the run's timeline has no event for it")
    assert whole_prompts(kept, None, missing="the run's timeline wasn't stored") == {
        index: WholePrompt(reason="the run's timeline wasn't stored") for index in range(3)}


@pytest.mark.parametrize("change", ["other_text", "lengths_off", "lengths_short", "lengths_past_the_text",
                                    "lengths_not_ints", "no_lengths"])
def test_an_event_whose_text_doesn_t_match_what_the_step_kept_leaves_its_turn_cut(change):
    turn = [_text("a" * 5_000), _text("tail")]
    kept, timeline = _run([turn])
    event = timeline[1]
    if change == "other_text":
        event["parts_text"] = "q" * 5_000 + "\ntail"
    elif change == "lengths_off":
        event["text_lengths"] = [4_999, 5]
    elif change == "lengths_short":
        event["text_lengths"] = [5_000]
    elif change == "lengths_past_the_text":
        event["text_lengths"] = [5_000, 99]
    elif change == "lengths_not_ints":
        event["text_lengths"] = "5000,4"
    else:
        del event["text_lengths"]
        event["parts_text"] = "q" * 5_000
    [found] = whole_prompts(kept, timeline).values()
    assert found.parts is None and "doesn't" in found.reason and "what its step kept" in found.reason


def test_a_text_that_ends_as_a_cut_one_does_is_its_own_whole_text():
    turn = [_text("they said … (cut)")]
    kept, timeline = _run([turn])
    assert was_cut(kept[0]) and whole_prompts(kept, timeline) == {0: WholePrompt(parts=turn)}


def test_a_text_alike_the_note_is_the_turn_s_own_unless_last_where_it_reads_the_same_either_way():
    alike = _text(CUT_NOTE["text"])
    turn = [_text("a" * 5_000), alike, _text("after")]
    kept, timeline = _run([turn, [alike]])
    assert kept[0] == [_text("a" * TURN_TEXT_CHARS + CUT), alike, _text("after")]
    assert whole_prompts(kept, timeline) == {0: WholePrompt(parts=turn), 1: WholePrompt(parts=[alike])}
