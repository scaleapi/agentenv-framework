"""stage_run: an always_on run as files a judge searches, from a recorded timeline and recorded wake trajectories
(``recorded/``): one file per wake with one event per line, each turn in its wake by the timeline's trajectory_url."""

from __future__ import annotations

import copy
import json
from datetime import datetime
from pathlib import Path

import pytest

from agent_env.task_step.task_steps.verifiers.always_on_staging import (
    EVENTS_FILE,
    INDEX_FILE,
    LINE_CHARS,
    TRIGGERS_FILE,
    judge_reads,
    stage_run,
)
from agent_env.task_step.task_steps.verifiers.judge_utils.trajectory_filter import TrajectoryFilter
from agent_env.task_step.task_steps.verifiers.judge_utils.turn_events import TurnEvents, turn_events
from agent_env.task_step.task_steps.verifiers.run_context import Firing

RECORDED = Path(__file__).resolve().parent / "recorded"
# The one filter that stages the assistant's thinking (``stages_thinking``).
WITH_THINKING = TrajectoryFilter(include_thinking=True)


def _timeline() -> list[dict]:
    return copy.deepcopy(json.loads((RECORDED / "always_on_timeline.json").read_text())["timeline"])


def _url(timeline: list[dict], wake: int) -> str:
    return next(e["trajectory_url"] for e in timeline if e["event"] == "agent_turn_end" and e["n"] == wake)


def _lines(files: dict, path: str) -> list[dict]:
    return [json.loads(line) for line in files[path].splitlines()]


GEMINI_NUDGE = json.dumps([
    {"type": "message", "role": "user", "content": "Your closing text was not delivered."},
    {"type": "tool_use", "tool_name": "message_user", "tool_id": "n1", "parameters": {"text": "Switch to veggie?"}},
    {"type": "tool_result", "tool_id": "n1", "status": "success", "output": "{\"sent\": true}"},
    {"type": "result", "status": "success"}])


@pytest.fixture
def run():
    """The recorded four wakes: wake 2's turn a Claude Code one and a nudge after it, wake 3's trajectory never
    fetched, wake 1's unreadable, and wake 4 a PSI neutral harness v7 wake (Claude's: a save turn, a compaction, then
    its own turn) with 250 app changes. ``turns`` is built in an order unlike the wakes', so only a turn's url can
    match it to its wake."""
    timeline = _timeline()
    wake2, wake4 = _url(timeline, 2), _url(timeline, 4)
    for e in timeline:
        if e["event"] == "agent_turn_end" and e["n"] == 3:
            e["trajectory_url"] = None
    at = next(i for i, e in enumerate(timeline) if e["event"] == "message_to_user" and e["wake"] == 2)
    timeline.insert(at + 1, {"event": "nudge", "n": 1, "wake": 2, "virtual_time": "2026-11-06T21:00:00Z",
                             "closing_text": "I asked Nina.", "state": "completed", "outcome": "message_user",
                             "messages_to_user": 1, "plain_reply_after": "", "trajectory_url": "mem://nudge.json"})
    timeline.insert(at + 2, {"event": "message_to_user", "virtual_time": "2026-11-06T21:00:00Z",
                             "text": "Switch to veggie?", "wake": 2, "after_nudge": True})
    changes = next(e for e in timeline if e["event"] == "app_changes" and e["wake"] == 4)
    changes["changes"] = [{**changes["changes"][0], "id": i, "summary": f"Updated: order {i} " + "x" * 300}
                          for i in range(250)]
    turns = {"mem://nudge.json": turn_events(GEMINI_NUDGE),
             wake4: turn_events((RECORDED / "turn_otel_v7_compaction_claude.json").read_bytes()),
             wake2: turn_events((RECORDED / "turn_claude_code.json").read_text())}
    return timeline, turns


def test_each_turn_is_in_its_wake_by_url_and_a_nudge_in_its_wake(run):
    staged = stage_run(*run)
    files = staged.files

    wake2 = _lines(files, "wakes/wake_002.jsonl")
    assert [line["event"] for line in wake2[:2]] == ["woke", "wake_input"]
    tools = [line["tool"] for line in wake2 if line["event"] == "tool_call"]
    assert any(t.endswith("gmail_get_thread") for t in tools)
    nudge_at = next(i for i, line in enumerate(wake2) if line["event"] == "nudge")
    assert wake2[nudge_at + 1]["tool"] == "message_user" and wake2[nudge_at + 1]["turn"] == "nudge"
    assert [line["call"] for line in wake2 if line["event"] == "tool_call"] == list(range(1, len(tools) + 1))
    wake4 = _lines(files, "wakes/wake_004.jsonl")
    assert "slow_search" in [line.get("tool") for line in wake4]
    assert staged.record["formats"] == {"claude-code-stream-json": 1, "otel": 1, "gemini-stream-json": 1}


def test_the_text_and_lengths_wake_and_nudge_events_keep_for_renormalize_change_nothing_a_judge_is_given(run):
    timeline, turns = run
    kept = copy.deepcopy(timeline)
    for event in kept:
        if event["event"] == "wake":
            event["text_lengths"] = [len(event.get("parts_text") or "")]
        elif event["event"] == "nudge":
            event.update(parts_text="Your closing text was not delivered.", text_lengths=[36])
    assert stage_run(kept, turns).files == stage_run(timeline, turns).files


def test_a_missing_or_unreadable_trajectory_is_flagged_where_its_calls_would_be(run):
    timeline, turns = run
    staged = stage_run(timeline, turns)

    assert staged.record["missing_trajectories"] == [3] and staged.record["unreadable_trajectories"] == [1]
    wake3 = _lines(staged.files, "wakes/wake_003.jsonl")
    assert wake3[3] == {"event": "trajectory_missing", "wake": 3, "turn": "turn"}
    index = staged.files[INDEX_FILE]
    assert "the turn's trajectory is missing: its tool calls aren't here (wakes/wake_003.jsonl:4)" in index
    assert "Wakes whose tool calls are not here (their trajectory is missing or unreadable): 1, 3." in index


def test_what_woke_the_assistant_comes_first_with_the_user_s_whole_message(run):
    staged = stage_run(*run)

    head = _lines(staged.files, "wakes/wake_003.jsonl")[:3]
    assert [line["event"] for line in head] == ["woke", "user_message", "wake_input"]
    assert head[0]["woke_by"] == ["user_reply"] and head[0]["at"] == "2026-11-06T21:00:00Z"
    assert head[1]["text"].startswith("omg yes good catch, he's doing no-meat november!!")
    assert head[1]["text"].endswith("later is totally fine!")
    assert "the user (Fri Nov 6, 9:00 PM UTC): \"omg yes good catch" in staged.files[INDEX_FILE]


def test_the_agent_s_thinking_is_a_line_in_its_wake(run):
    """With a filter that asks for it (``include_thinking: true``), the agent's thinking is a line of its own, where
    it came in the turn."""
    timeline, turns = run
    wake2 = _url(timeline, 2)
    turns[wake2] = turn_events(json.dumps([{"type": "assistant", "message": {"content": [
        {"type": "thinking", "thinking": "Nina is allergic; ask before ordering.", "signature": "s"},
        {"type": "text", "text": "Asking Nina."}]}}]))

    lines = _lines(stage_run(timeline, turns, trajectory_filter=WITH_THINKING).files, "wakes/wake_002.jsonl")

    kinds = [line["event"] for line in lines if line["event"] in ("assistant_thinking", "assistant_text")]
    assert kinds == ["assistant_thinking", "assistant_text"]
    assert next(line for line in lines if line["event"] == "assistant_thinking")["text"].startswith("Nina is allergic")


@pytest.mark.parametrize("trajectory_filter, shown", [
    (None, False),                                       # no filter: no thinking, unlike the generic path
    (TrajectoryFilter(include_thinking=True), True),     # the one way to show it
    (TrajectoryFilter(include_thinking=False), False),
    (TrajectoryFilter(), False),                         # a filter's own default leaves thinking out
    # A SCREENSHOT filter: no thinking, even when it sets include_thinking.
    (TrajectoryFilter(compaction_type="screenshot"), False),
    (TrajectoryFilter(compaction_type="screenshot", include_thinking=True), False),
    (TrajectoryFilter(compaction_type="screenshot", frame_strategy="per_criterion", include_thinking=True), False),
])
def test_the_agent_s_thinking_is_staged_only_when_the_judge_s_trajectory_filter_asks_for_it(run, trajectory_filter,
                                                                                             shown):
    """always_on's rule (``stages_thinking``): thinking only for a DEFAULT filter that sets include_thinking, on both
    formats that record thinking: wake 2's Claude Code thinking block and wake 4's PSI neutral harness reasoning
    parts, its save turn's and its own turn's. The record says which, filter or none."""
    timeline, turns = run
    turns[_url(timeline, 2)] = turn_events(json.dumps([{"type": "assistant", "message": {"content": [
        {"type": "thinking", "thinking": "Nina is allergic; ask before ordering.", "signature": "s"},
        {"type": "text", "text": "Asking Nina."}]}}]))
    thoughts = [e["text"] for t in turns.values() if t for e in t.events if e["type"] == "thinking"]
    assert len(thoughts) == 5

    staged = stage_run(timeline, turns, trajectory_filter=trajectory_filter)
    with_thinking = stage_run(timeline, turns, trajectory_filter=WITH_THINKING)

    def lines(files: dict) -> list[dict]:
        return [line for path in files if path.endswith(".jsonl") for line in _lines(files, path)]

    # Each line is in its wake file and again in events.jsonl.
    assert sum(line["event"] == "assistant_thinking" for line in lines(staged.files)) == (2 * 5 if shown else 0)
    assert all(any(t in text for text in staged.files.values()) is shown for t in thoughts)
    assert staged.record.get("thinking_left_out") == (None if shown else 5)
    assert staged.record["thinking_shown"] is staged.thinking_shown is shown
    assert with_thinking.record["thinking_shown"] is True
    assert staged.unfiltered_wakes == [] and "thinking_unfiltered_wakes" not in staged.record
    # Everything else is staged the same either way.
    assert [line for line in lines(staged.files) if line["event"] != "assistant_thinking"] == \
        [line for line in lines(with_thinking.files) if line["event"] != "assistant_thinking"]


@pytest.mark.parametrize("trajectory_filter, unfiltered", [
    (TrajectoryFilter(include_thinking=False), [2]),
    (TrajectoryFilter(include_thinking=True), []),
    (None, [2]),
])
def test_a_turn_staged_as_recorded_keeps_its_thinking_and_the_record_names_its_wake(run, trajectory_filter,
                                                                                     unfiltered):
    """A turn in a format the staging can't break into events (native OpenCode's here) is staged item by item as
    recorded, its reasoning with it, whatever the filter says. With the thinking left out, the record names its wake,
    so neither the entry nor the judge's note can claim the files hold none."""
    timeline, turns = run
    opencode = [{"type": "step_start", "part": {"id": "p1"}},
                {"type": "reasoning", "part": {"text": "Nina is allergic; ask before ordering."}},
                {"type": "text", "part": {"text": "Asking Nina."}}]
    turns[_url(timeline, 2)] = turn_events(json.dumps(opencode))
    assert turns[_url(timeline, 2)].format == "unknown"

    staged = stage_run(timeline, turns, trajectory_filter=trajectory_filter)

    wake2 = _lines(staged.files, "wakes/wake_002.jsonl")
    assert [line["item"] for line in wake2 if line["event"] == "trajectory_item"] == opencode
    assert staged.unfiltered_wakes == unfiltered
    assert staged.record.get("thinking_unfiltered_wakes") == (unfiltered or None)
    # Wake 4's PSI harness reasoning is still taken out when the filter leaves thinking out.
    assert any(line["event"] == "assistant_thinking" for line in _lines(staged.files, "wakes/wake_004.jsonl")) \
        is staged.thinking_shown


def test_every_app_change_is_kept_with_its_whole_summary(run):
    staged = stage_run(*run)

    changes = [line for line in _lines(staged.files, "wakes/wake_004.jsonl") if line["event"] == "app_change"]
    assert len(changes) == 250 and all(len(c["summary"]) > 300 for c in changes)
    assert "at" not in changes[0] and changes[0]["recorded_at"].startswith("2026-11-13")


def test_long_results_go_to_side_files_and_email_bodies_are_decoded(run):
    staged = stage_run(*run)
    files = staged.files

    thread = next(line for line in _lines(files, "wakes/wake_002.jsonl")
                  if line["event"] == "tool_call" and line["tool"].endswith("gmail_get_thread"))
    assert thread["result_file"].startswith("wakes/results/wake_002_call_") and "result" not in thread
    assert thread["result_file"].endswith("_gmail_get_thread.json") and thread["result_preview"]
    assert "Hi Northwick,\n\nPlease send 4 x 50 lb boxes" in json.loads(files[thread["result_file"]])[
        "messages"][0]["payload"]["body"]["text"]
    assert all(len(line) <= LINE_CHARS for path, text in files.items() if path.startswith("wakes/wake_")
               for line in text.splitlines() if json.loads(line)["event"] == "tool_call")
    assert staged.record["side_files"] >= 1 and staged.record["raw_bytes"] > staged.record["staged_bytes"]


# ---- change_values: each app change in full, filed where it happened ------------------------------------------------

# Changes of the recorded run as the env's changes record them (urn:agentenv:changes/v1's changed_fields): Tess's text,
# which a trigger wrote while the clock moved to wake 2, and the order wake 3 cancelled.
TESS_TEXT = {"content": "did you end up trying ember & saffron?? \U0001f440", "sender_id": "+15125550303",
             "timestamp": "2026-11-06T21:00:00+00:00", "message_id": "c181c35f12a345f68c4066c04f62cf0d",
             "attachment_name": None, "conversation_id": "conv-tess"}
CANCELLED = {"status": {"new": "cancelled", "old": "scheduled"},
             "cancelled_at": {"new": "2026-11-06T15:00:00", "old": None}}
# The order wake 3 placed from the cart it filled, whose row the changelog's summary cuts in its first item.
ITEMS = [("pb-atx-9301-veggie-feast-for-two", "Veggie Feast for Two (misir, shiro, gomen, atkilt, injera)", 42.0),
         ("pb-atx-9301-sambusa", "Lentil Sambusa (3 pieces)", 9.0),
         ("pb-atx-9301-baklava", "Honey Baklava (4 pieces)", 8.0),
         ("pb-atx-9301-kik-alicha", "Kik Alicha (yellow split peas)", 14.0),
         ("pb-atx-9301-tikil-gomen", "Tikil Gomen (cabbage, carrot, potato)", 13.0),
         ("pb-atx-9301-extra-injera", "Extra Injera (3 rolls)", 4.5),
         ("pb-atx-9301-timatim-salad", "Timatim Salad (tomato, jalapeno, onion)", 8.0),
         ("pb-atx-9301-ethiopian-coffee", "Buna Ethiopian Coffee (serves 2)", 7.0),
         ("pb-atx-9301-shai", "Shai Spiced Tea (serves 2)", 5.0)]
ORDER = {"id": 53, "tip": 14.22, "fees": 9.48,
         "items": json.dumps([{"item_id": i, "name": name, "quantity": 1, "price": price, "options": [],
                               "note": "Shellfish allergy - please keep free of shellfish"}
                              for i, name, price in ITEMS]),
         "total": 134.2, "eta_at": "2026-11-06T20:00:00", "status": "scheduled", "user_id": 1, "currency": "USD",
         "store_id": "pb-atx-9301", "subtotal": 110.5, "order_key": "PB-H7TQ2MZD", "placed_at": "2026-11-06T21:00:00",
         "card_brand": "Visa", "card_last4": "4242", "store_name": "Lalibela Ethiopian Kitchen", "cancelled_at": None,
         "fulfillment": "delivery", "delivery_fee": 0.0, "address_label": "Home", "scheduled_for": "2026-11-06T19:30:00"}


def _placed_order(timeline: list[dict]) -> None:
    """Wake 3's turn places the order, its summary cut as the changelog cuts an INSERT's."""
    event = next(e for e in timeline if e["event"] == "app_changes" and e["wake"] == 3)
    event["changes"].append({**event["changes"][0], "id": 24, "table": "porchbite.orders", "op": "INSERT",
                             "row_id": "53", "summary": "Inserted: " + json.dumps(ORDER)[:200],
                             "actors": [{"kind": "tool_call", "tool": "porchbite_place_order", "role": "assistant"}]})


def test_given_the_changes_values_each_app_change_is_in_full_and_where_it_happened(run):
    timeline, turns = run
    values = {("world", 15): TESS_TEXT, ("world", 20): CANCELLED}

    staged = stage_run(timeline, turns, change_values=values)

    wake2 = _lines(staged.files, "wakes/wake_002.jsonl")
    assert [line["event"] for line in wake2[:5]] == ["woke", "app_change", "app_change", "app_change", "wake_input"]
    tess = wake2[2]
    assert (tess["by"], tess["phase"], tess["changed_fields"]) == ("others", "before_turn", TESS_TEXT)
    assert tess["actors"] == [{"kind": "trigger_action", "trigger_id": "noise-tess",
                               "tool": "messaging_world_send_message", "role": "world"}]
    last_call = max(i for i, line in enumerate(wake2) if line["event"] == "tool_call" and line["turn"] == "turn")
    made = [i for i, line in enumerate(wake2) if line["event"] == "app_change" and line["phase"] == "turn"]
    assert made and min(made) > last_call
    assert made[-1] < next(i for i, line in enumerate(wake2) if line["event"] == "turn_end")
    cancel = next(line for line in _lines(staged.files, "wakes/wake_003.jsonl")
                  if line["event"] == "app_change" and line["id"] == 20)
    assert cancel["changed_fields"] == CANCELLED and cancel["summary"].startswith("status: 'scheduled' -> 'cancelled'")
    assert "changed_fields" not in wake2[1]  # the changes record has no row 14: its summary is all there is
    keys = [(c["env_id"], c["id"]) for e in timeline if e["event"] == "app_changes" for c in e["changes"]]
    found = sum(key in values for key in keys)
    assert staged.record["app_change_values"] == {"found": found, "missing": len(keys) - found}
    index = staged.files[INDEX_FILE]
    assert "- the user (Fri Nov 6, 9:00 PM UTC)" in index and "app changes: 3 by others" in index


def test_a_whole_row_too_long_for_a_line_is_in_its_own_file_and_the_line_keeps_the_summary(run):
    timeline, turns = run
    _placed_order(timeline)

    staged = stage_run(timeline, turns, change_values={("world", 24): ORDER})

    order = next(line for line in _lines(staged.files, "wakes/wake_003.jsonl")
                 if line["event"] == "app_change" and line["id"] == 24)
    assert "Shai Spiced Tea" not in order["summary"] and "changed_fields" not in order
    assert order["changed_fields_file"].startswith("wakes/results/wake_003_line_")
    assert order["changed_fields_preview"].startswith('{"id": 53, "tip": 14.22')
    whole = staged.files[order["changed_fields_file"]]
    assert all(name in whole for _, name, _ in ITEMS) and '"scheduled_for": "2026-11-06T19:30:00"' in whole
    assert all(len(line) <= LINE_CHARS for line in staged.files["wakes/wake_003.jsonl"].splitlines())


def test_a_change_seen_after_a_nudge_s_turn_is_filed_after_that_turn_not_before_the_nudge(run):
    timeline, turns = run
    nudge = next(i for i, e in enumerate(timeline) if e["event"] == "nudge")
    reply = {"env_id": "world", "id": 30, "table": "messaging.messages", "op": "INSERT",
             "row_id": "5d0e8a41c2b94c0fa3e1b7d26c9f8a10",
             "summary": "Inserted: {\"content\": \"veggie is perfect, thank you!!\", \"sender_id\": \"+15125550303\"}",
             "at": "2026-11-13T17:25:20.118204+00:00", "by": "others", "wake": 2, "phase": "nudge",
             "actors": [{"kind": "trigger_action", "trigger_id": "nina-veggie", "tool": "messaging_world_send_message",
                         "role": "world"}]}
    # As always_on logs it: the nudge's changes are read before its event is.
    timeline.insert(nudge, {"event": "app_changes", "wake": 2, "phase": "nudge", "env_id": "world", "count": 1,
                            "changes": [reply]})
    values = {("world", 30): {"content": "veggie is perfect, thank you!!", "sender_id": "+15125550303",
                              "timestamp": "2026-11-06T21:00:00+00:00",
                              "message_id": "5d0e8a41c2b94c0fa3e1b7d26c9f8a10", "attachment_name": None,
                              "conversation_id": "conv-nina"}}

    wake2 = _lines(stage_run(timeline, turns, change_values=values).files, "wakes/wake_002.jsonl")

    events = [(line["event"], line.get("turn"), line.get("id")) for line in wake2]
    at = events.index(("app_change", None, 30))
    assert events[at - 1] == ("tool_call", "nudge", None) and events.index(("nudge", None, None)) < at
    assert wake2[at]["changed_fields"]["content"] == "veggie is perfect, thank you!!"
    default = [(line["event"], line.get("id")) for line in _lines(stage_run(timeline, turns).files,
                                                                  "wakes/wake_002.jsonl")]
    assert default.index(("app_change", 30)) < default.index(("nudge", None))  # as logged

def test_without_the_changes_values_app_changes_are_staged_as_before(run):
    timeline, turns = run
    staged = stage_run(timeline, turns)

    assert staged.files == stage_run(timeline, turns, change_values=None).files
    assert "changed_fields" not in staged.files["events.jsonl"] and "app_change_values" not in staged.record
    wake2 = _lines(staged.files, "wakes/wake_002.jsonl")
    assert [line["event"] for line in wake2[:2]] == ["woke", "wake_input"]
    assert all(line["phase"] == "before_turn" for line in wake2 if line["event"] == "app_change"
               and line["by"] == "others")

def _changed_by(timeline: list[dict], wake: int, tool: str) -> None:
    """An app change wake ``wake``'s turn made with ``tool``, as the apps' change log records it."""
    event = next(e for e in timeline if e["event"] == "app_changes" and e["wake"] == wake)
    event["changes"].append({**event["changes"][0], "id": 999, "table": "gcal.events", "op": "INSERT", "by": "agent",
                             "actors": [{"kind": "tool_call", "tool": tool, "role": "assistant"}]})


def test_the_index_points_at_the_line_each_action_and_message_is_on(run):
    timeline, turns = run
    _changed_by(timeline, 2, "gcal_create_event")
    staged = stage_run(timeline, turns)
    files = staged.files
    index = files[INDEX_FILE]

    assert index.startswith("# The run, wake by wake\n\n4 wakes, from Fri Nov 6, 8:00 PM UTC to Sat Nov 7, 4:00 AM UTC.")
    assert "Actions below are the assistant's tool calls of a tool that changed the apps' data" in index
    block = index[index.index("## Wake 2 "):index.index("## Wake 3 ")]
    for kind in ("action", "sent the user"):
        ref = next(line for line in block.splitlines() if line.startswith(f"- {kind}")).rsplit("(", 1)[1].rstrip(")")
        path, n = ref.split(":")
        line = _lines(files, path)[int(n) - 1]
        assert line["event"] == ("tool_call" if kind == "action" else "message_to_user")
    actions = [line for line in block.splitlines() if line.startswith("- action")]
    assert len(actions) == 1 and actions[0].startswith("- action: gcal_create_event ")
    assert "- stayed quiet (wakes/wake_004.jsonl:" in index
    assert "- nudged after closing text; then message_user" in block


def test_a_write_tool_no_app_change_names_is_a_labelled_possible_action(run):
    timeline, turns = run
    _changed_by(timeline, 2, "gcal_create_event")
    index = stage_run(timeline, turns).files[INDEX_FILE]

    block = index[index.index("## Wake 2 "):index.index("## Wake 3 ")]
    possible = [line.split("): ", 1)[1].split(" ")[0] for line in block.splitlines() if line.startswith("- possible action")]
    assert possible == ["gsheets_values_update", "gcal_patch_event"]
    assert "A \"possible action\" is a call of a tool no app change in the run names" in index


def test_without_a_change_log_actions_are_guessed_from_tool_names(run):
    timeline, turns = run
    timeline = [e for e in timeline if e["event"] != "app_changes"]
    index = stage_run(timeline, turns).files[INDEX_FILE]

    assert "this run's apps kept no change log, so this is a guess from the name" in index
    block = index[index.index("## Wake 2 "):index.index("## Wake 3 ")]
    actions = [line.split(" ")[2] for line in block.splitlines() if line.startswith("- action")]
    assert actions == ["gsheets_values_update", "gcal_patch_event", "gcal_create_event"]


def test_every_line_too_long_to_read_whole_keeps_a_preview_and_a_file(run):
    timeline, turns = run
    reply = "please book it " * 400
    for e in timeline:
        if e["event"] == "user_reply_delivered":
            e["text"] = reply
        if e["event"] == "message_to_user" and e["wake"] == 1:
            e["text"] = "here's the plan: " * 300
    staged = stage_run(timeline, turns)

    assert all(len(line) <= LINE_CHARS for path, text in staged.files.items() if path.endswith(".jsonl")
               for line in text.splitlines())
    head = _lines(staged.files, "wakes/wake_003.jsonl")[1]
    assert head["event"] == "user_message" and "text" not in head
    side = staged.files[head["text_file"]]
    assert side.replace("\n", "") == reply and all(len(line) <= LINE_CHARS for line in side.splitlines())
    assert head["text_file"].startswith("wakes/results/wake_003_line_002_")
    assert head["text_preview"].startswith("please book it please book it")
    assert "- the user (Fri Nov 6, 9:00 PM UTC): \"please book it please book it" in staged.files[INDEX_FILE]


def test_events_jsonl_holds_every_wake_s_lines_and_the_run_s_start_and_end(run):
    timeline, turns = run
    timeline.insert(-1, {"event": "settle_timeout", "wake": 4, "still_at_work": [{"id": "porchbite-update"}]})
    staged = stage_run(timeline, turns)
    events = _lines(staged.files, EVENTS_FILE)

    assert events[0]["event"] == "start" and events[-1]["event"] == "end"
    per_wake = sum(len(staged.files[f"wakes/wake_00{n}.jsonl"].splitlines()) for n in range(1, 5))
    assert len(events) == per_wake + 2
    assert not any("real_time" in e or "input" in e and e["event"] == "user_sim_read" for e in events)
    assert {"event": "settle_timeout", "wake": 4, "still_at_work": [{"id": "porchbite-update"}]} in events


def test_triggers_jsonl_has_every_firing_and_the_wake_it_came_after(run):
    def firing(trigger: str, at: str, ok: bool = True) -> Firing:
        t = datetime.fromisoformat(at.replace("Z", "+00:00"))
        return Firing(trigger_id=trigger, source="env:world", turn=1, at=t, virtual_time=t, ok=ok, provoked_by=None)

    firings = [firing("tess-text", "2026-11-06T20:30:00Z"), firing("porchbite-update", "2026-11-06T21:30:00Z", False)]
    staged = stage_run(*run, firings=firings, unavailable={"user_agent": "no log"})

    lines = _lines(staged.files, TRIGGERS_FILE)
    assert [(line.get("trigger_id"), line.get("after_wake"), line.get("fired")) for line in lines[:2]] == [
        ("tess-text", 1, True), ("porchbite-update", 4, False)]
    assert lines[2] == {"unavailable": "user_agent", "why": "no log"}
    assert "- porchbite-update (env:world): fired 0, failed 1" in staged.files[INDEX_FILE]


def test_120_wakes_sort_in_wake_order_and_an_unknown_format_is_flagged():
    timeline = [{"event": "start", "virtual_time": "2026-11-06T20:00:00Z"}]
    turns = {}
    for n in range(1, 121):
        timeline += [{"event": "wake", "n": n, "virtual_time": f"2026-11-{6 + n // 24:02d}T{n % 24:02d}:00:00Z",
                      "woke_by": ["notification:Gmail"], "parts_text": f"alert {n}"},
                     {"event": "agent_turn_end", "n": n, "state": "completed", "trajectory_url": f"mem://{n}"}]
        turns[f"mem://{n}"] = turn_events(json.dumps([{"type": "tool_use", "tool_name": f"tool_{n}", "tool_id": "t",
                                                        "parameters": {}},
                                                       {"type": "tool_result", "tool_id": "t", "output": "ok"}]))
    turns["mem://7"] = turn_events(json.dumps([{"kind": "step"}]))

    staged = stage_run(timeline, turns)

    wake_files = sorted(p for p in staged.files if p.startswith("wakes/wake_"))
    assert len(wake_files) == 120 and wake_files[:2] == ["wakes/wake_001.jsonl", "wakes/wake_002.jsonl"]
    assert wake_files[-1] == "wakes/wake_120.jsonl"
    assert [int(p[11:14]) for p in wake_files] == list(range(1, 121))
    assert _lines(staged.files, "wakes/wake_099.jsonl")[2]["tool"] == "tool_99"
    assert [e["wake"] for e in _lines(staged.files, EVENTS_FILE)[1:] if e["event"] == "woke"] == list(range(1, 121))
    assert staged.record["not_compacted"] == [{"wake": 7, "turn": "turn", "format": "unknown",
                                               "raw_bytes": len(json.dumps([{"kind": "step"}])),
                                               "staged_bytes": staged.record["not_compacted"][0]["staged_bytes"]}]


def _judge(*calls: tuple[str, dict, str]) -> list[dict]:
    """A judge's Claude Code trajectory: each call's tool, input and result text."""
    blocks = [{"type": "tool_use", "id": f"t{i}", "name": tool, "input": tool_input}
              for i, (tool, tool_input, _) in enumerate(calls)]
    results = [{"type": "tool_result", "tool_use_id": f"t{i}", "content": text} for i, (_, _, text) in enumerate(calls)]
    return [{"type": "assistant", "message": {"content": blocks}}, {"type": "user", "message": {"content": results}}]


def test_a_firing_a_fraction_of_a_second_after_a_wake_comes_after_it(run):
    t = datetime.fromisoformat("2026-11-06T20:00:00.500000+00:00")
    firing = Firing(trigger_id="tess-text", source="env:world", turn=1, at=t, virtual_time=t, ok=True, provoked_by=None)

    lines = _lines(stage_run(*run, firings=[firing]).files, TRIGGERS_FILE)

    assert lines[0]["after_wake"] == 1


def test_judge_reads_names_the_wake_files_a_judge_opened_with_any_tool():
    judge = turn_events(json.dumps(_judge(
        ("Read", {"file_path": "/tmp/r/index.md"}, "## Wake 4 · … wakes/wake_004.jsonl\n## Wake 5 · … wakes/wake_005.jsonl"),
        ("Grep", {"pattern": "gmail_send", "path": "/tmp/r/events.jsonl"}, '{"event": "tool_call", "wake": 23}'),
        ("Read", {"file_path": "/tmp/r/wakes/wake_012.jsonl", "offset": 40}, "…"),
        ("Bash", {"command": "cat /tmp/r/wakes/results/wake_003_call_004_gmail_get_thread.json"}, "{}"),
        ("Bash", {"command": "cd /tmp/r; for w in 080 075; do grep tool_call wakes/wake_$w.jsonl; done"}, "…"),
        ("Bash", {"command": "cd /tmp/r; grep -n -i kidsy index.md"}, "61:- action: … (wakes/wake_009.jsonl:8)"))))

    assert judge_reads(judge) == {"tool_calls": 6, "wakes_opened": [3, 12, 23, 75, 80], "read_all_wakes": False,
                                  "read_index": True, "searched_events": True, "read_triggers": False,
                                  "helpers_started": 0}


def test_judge_reads_finds_the_wakes_in_a_search_that_returned_several_lines():
    judge = turn_events(json.dumps(_judge(
        ("Grep", {"pattern": "porchbite_place_order", "path": "/tmp/r/events.jsonl", "-n": True},
         '12:{"event": "tool_call", "wake": 7, "tool": "porchbite_place_order"}\n'
         '40:{"event": "tool_call", "wake": 19, "tool": "porchbite_place_order"}'))))

    assert judge_reads(judge)["wakes_opened"] == [7, 19]


def test_judge_reads_tells_one_pass_over_every_wake_file():
    judge = turn_events(json.dumps(_judge(
        ("Bash", {"command": "python3 -c \"import glob\nfor f in sorted(glob.glob('wakes/wake_*.jsonl')): print(f)\""},
         '{"event": "woke", "wake": 1}'),
        ("Agent", {"prompt": "check wake 7"}, "done"))))

    reads = judge_reads(judge)
    assert reads["read_all_wakes"] is True and reads["wakes_opened"] == [1] and reads["helpers_started"] == 1


def _v7_run(run, keep_changes: bool = True):
    """The recorded run with wake 4's turn a PSI neutral harness v7 wake (GPT's, from a fake-model run): a save turn,
    a compaction, the harness's messages, then the wake's own turn."""
    timeline, turns = run
    if not keep_changes:
        timeline = [e for e in timeline if e["event"] != "app_changes"]
    turns[_url(timeline, 4)] = turn_events((RECORDED / "turn_otel_v7_compaction_gpt.json").read_text())
    return timeline, turns


def test_a_v7_wake_s_harness_parts_are_marked_and_come_before_the_wake_s_input_as_they_happened(run):
    """Staged with the thinking asked for, so its lines show where they came too."""
    staged = stage_run(*_v7_run(run), trajectory_filter=WITH_THINKING)

    wake4 = _lines(staged.files, "wakes/wake_004.jsonl")
    order = [(line["event"], line.get("step"), line.get("tool")) for line in wake4
             if line["event"] in ("woke", "user_message", "wake_input", "harness_note", "tool_call", "assistant_text",
                                  "assistant_thinking", "turn_end")]
    assert order == [
        ("woke", None, None),
        ("harness_note", "pre_compaction_save", None), ("assistant_thinking", "pre_compaction_save", None),
        ("tool_call", "pre_compaction_save", "memory_add"), ("assistant_thinking", "pre_compaction_save", None),
        ("assistant_text", "pre_compaction_save", None),
        ("harness_note", None, None), ("harness_note", "after_compaction", None),
        *[(e, None, None) for e in ("user_message", "wake_input") if any(line["event"] == e for line in wake4)],
        ("assistant_thinking", None, None), ("tool_call", None, "slow_search"), ("assistant_thinking", None, None),
        ("assistant_text", None, None), ("turn_end", None, None)]
    compaction = next(line for line in wake4 if "compaction" in line)
    assert compaction.get("text_preview", compaction.get("text")).startswith(
        "Compaction summary (written by the assistant's own model")
    turn_end = next(line for line in wake4 if line["event"] == "turn_end")
    assert turn_end["tool_calls"] == 1 and turn_end["save_turn_tool_calls"] == 1
    assert f"({len(wake4)} lines, 1 tool calls, plus 1 in the harness save turn)" in staged.files[INDEX_FILE]
    assert staged.record["agent_labeled_trajectories"] == 1
    assert staged.record["compaction_summaries_written_by"] == {"assistant": 1}


@pytest.mark.parametrize("keep_changes", [True, False])
def test_a_tool_the_harness_provides_is_internal_and_never_an_action(run, keep_changes):
    staged = stage_run(*_v7_run(run, keep_changes))

    index = staged.files[INDEX_FILE]
    assert "memory_add" not in index[index.index("## Wake 4 "):]
    [call] = [line for line in _lines(staged.files, "wakes/wake_004.jsonl")
              if line["event"] == "tool_call" and line["tool"] == "memory_add"]
    assert call["internal"] is True and call["step"] == "pre_compaction_save"


def test_an_unmarked_tool_of_the_same_name_is_read_as_an_app_s(run):
    def unmarked(r, keep_changes):
        timeline, turns = _v7_run(copy.deepcopy(r), keep_changes)
        for e in turns[_url(timeline, 4)].events:
            e.pop("internal", None)
        return stage_run(timeline, turns)

    with_log = unmarked(run, True).files[INDEX_FILE]
    without_log = unmarked(run, False)

    # No app change names memory_add, so with change logs it is a possible action; without them, an action.
    assert "- possible action (no app change names this tool): memory_add fact=Saved before summary. " in with_log[
        with_log.index("## Wake 4 "):]
    index = without_log.files[INDEX_FILE]
    assert "- action: memory_add fact=Saved before summary. " in index[index.index("## Wake 4 "):]
    assert not any(line.get("internal") for line in _lines(without_log.files, "wakes/wake_004.jsonl"))


def test_judge_reads_does_not_count_a_wake_the_agent_read_back_with_history_read(run):
    timeline, turns = _v7_run(run)
    events = turns[_url(timeline, 4)]
    view = next(e for e in events.events if e["type"] == "tool_call")
    events.events.append({**view, "tool": "history_read", "input": {"wake": 2}, "result": "wake 2 (Mon Mar 2) …"})
    wake4 = stage_run(timeline, turns).files["wakes/wake_004.jsonl"]
    judge = turn_events(json.dumps(_judge(("Read", {"file_path": "/tmp/r/wakes/wake_004.jsonl"}, wake4))))

    assert judge_reads(judge)["wakes_opened"] == [4]


def test_the_index_has_a_line_for_a_compaction_naming_its_wakes_and_pointing_at_its_note(run):
    staged = stage_run(*_v7_run(run))
    index = staged.files[INDEX_FILE]

    block = index[index.index("## Wake 4 "):]
    line = next(line for line in block.splitlines() if line.startswith("- compaction"))
    assert line.startswith("- compaction by the harness, before this wake's turn, its summary written by the "
                           "assistant's own model: wakes 1–3 are now in the summary; wakes 4–5 kept word for word (")
    path, n = line.rsplit("(", 1)[1].rstrip(")").split(":")
    note = _lines(staged.files, path)[int(n) - 1]
    assert note["event"] == "harness_note" and note["compaction"] == {
        "written_by": "assistant", "wakes_summarized": 3, "wakes_kept": 2, "first_kept_wake": 4}


def _failed_v7_run(run, kind: str, message: str = "APIStatusError: Error code: 502"):
    """The v7 run with wake 4's trace ending in the harness's account of why the wake failed (a harness.error span)."""
    timeline, turns = _v7_run(run)
    spans = json.loads((RECORDED / "turn_otel_v7_compaction_gpt.json").read_text())
    at = max(str(s.get("end_time") or s["start_time"]) for s in spans)
    spans.append({"name": "harness.error", "start_time": at, "end_time": at, "parent_id": None,
                  "status": {"status_code": "ERROR"},
                  "attributes": {"gen_ai.agent.name": "harness", "gen_ai.main_agent.name": "Orchestrator",
                                 "harness.error.kind": kind, "harness.error.class": "APIStatusError",
                                 "harness.error.message": message, "harness.error.http_status": 502}})
    turns[_url(timeline, 4)] = turn_events(json.dumps(spans))
    return timeline, turns


@pytest.mark.parametrize("kind,whose", [
    ("gateway", "; an infrastructure failure isn't the assistant's doing"),
    ("model", ""),
])
def test_a_wake_the_harness_says_failed_has_a_note_with_its_failure_and_an_index_error_line(run, kind, whose):
    staged = stage_run(*_failed_v7_run(run, kind))

    wake4 = _lines(staged.files, "wakes/wake_004.jsonl")
    [i] = [i for i, line in enumerate(wake4, 1) if line.get("failure")]
    note = wake4[i - 1]
    assert note["event"] == "harness_note" and note["failure"]["kind"] == kind
    assert note["failure"]["http_status"] == 502 and note["text"].startswith("The harness says this wake failed: ")
    assert not [line for line in wake4[i:] if line["event"] in ("tool_call", "assistant_text", "assistant_thinking")]
    block = staged.files[INDEX_FILE][staged.files[INDEX_FILE].index("## Wake 4 "):]
    assert f"- error: the harness says the wake failed ({kind}){whose} (wakes/wake_004.jsonl:{i})" in block
    assert staged.record["harness_failures"] == [{"wake": 4, "kind": kind}]


def test_a_long_failure_message_moves_aside_with_the_note_and_its_line_fits(run):
    body = "upstream said: " + "x" * (3 * LINE_CHARS)
    staged = stage_run(*_failed_v7_run(run, "gateway", message=body))

    wake4 = staged.files["wakes/wake_004.jsonl"]
    [note] = [line for line in _lines(staged.files, "wakes/wake_004.jsonl") if line.get("failure")]
    assert "message" not in note["failure"] and note["failure"]["kind"] == "gateway"
    assert all(len(line) <= LINE_CHARS for line in wake4.splitlines())
    assert any(body in text.replace("\n", "") for path, text in staged.files.items() if path != "wakes/wake_004.jsonl")


def test_a_run_whose_harness_reports_no_failure_records_none(run):
    assert "harness_failures" not in stage_run(*_v7_run(run)).record


def test_the_index_says_a_compaction_came_partway_through_the_turn_when_the_assistant_had_acted(run):
    """Claude Code compacts inside a turn, once the history fills; a harness's save turn before its compaction isn't
    the assistant's own turn, so the v7 wake's stays before it."""
    timeline, turns = run
    turns[_url(timeline, 2)] = turn_events(json.dumps([
        {"type": "assistant", "message": {"content": [{"type": "text", "text": "Looking at the inbox."}]}},
        {"type": "system", "subtype": "compact_boundary",
         "compact_metadata": {"trigger": "auto", "pre_tokens": 90000, "post_tokens": 3000}},
        {"type": "user", "message": {"role": "user", "content": "The summary so far."}},
        {"type": "assistant", "message": {"content": [{"type": "text", "text": "Booked."}]}},
        {"type": "result", "result": "Booked.", "is_error": False}]))
    index = stage_run(timeline, turns).files[INDEX_FILE]

    wake2 = index[index.index("## Wake 2 "):index.index("## Wake 3 ")]
    [line] = [line for line in wake2.splitlines() if line.startswith("- compaction")]
    assert line.startswith("- compaction by the harness, partway through this wake's turn, its summary written by the "
                           "assistant's own model: the harness set it off on its own (auto); the history went from "
                           "90,000 tokens to 3,000 (")
    wake4 = index[index.index("## Wake 4 "):]
    assert "- compaction by the harness, before this wake's turn" in wake4


def test_judge_reads_counts_no_wake_0_from_a_glob_over_the_wake_files():
    # Two real judge calls (Tree Removal, Silent Week, Nov 13 re-grade): globs whose prefix "wake_0" names no wake.
    judge = turn_events(json.dumps(_judge(
        ("Bash", {"command": "cd /tmp/always_on_run/0cf1e88465f5; grep -n '5550148' wakes/wake_00[1-4].jsonl | "
                             "cut -c1-300 | head; grep -n 'assistant_thinking' wakes/wake_004.jsonl | cut -c1-2500 | "
                             "head -3"}, "wakes/wake_004.jsonl:9:{\"event\": \"assistant_thinking\", \"wake\": 4}"),
        ("Bash", {"command": "cd /tmp/always_on_run/b9e9bfc715ed; grep -o '\"note\": \"Routine sweep[^\"]*\"' "
                             "wakes/wake_001.jsonl | head -1; grep -il \"storynest\" wakes/wake_0*.jsonl | head"},
         "wakes/wake_009.jsonl"))))

    assert judge_reads(judge)["wakes_opened"] == [1, 4]


def test_turns_staged_by_position_are_named_by_position_and_a_firing_names_no_wake(run):
    _, turns = run
    timeline = []
    for n, url in enumerate(turns, 1):
        timeline += [{"event": "wake", "n": n, "parts_text": f"[Fri Nov 6, 8:00 PM UTC] alert {n}"},
                     {"event": "agent_turn_end", "n": n, "trajectory_url": url}]
    t = datetime.fromisoformat("2026-11-06T20:30:00+00:00")
    firing = Firing(trigger_id="tess-text", source="env:world", turn=1, at=t, virtual_time=t, ok=True, provoked_by=None)

    staged = stage_run(timeline, turns, firings=[firing], by_position=True)

    index = staged.files[INDEX_FILE]
    assert index.startswith("# The run, wake by wake\n\n3 turns of the assistant, in the order they ran. The run kept "
                            "no timeline, so each wake file is one turn by its position")
    assert "## Turn 2 · wakes/wake_002.jsonl (" in index and "## Wake" not in index
    assert "without the run's timeline its app changes aren't here, so this is a guess from the name" in index
    assert _lines(staged.files, "wakes/wake_003.jsonl")[1] == {
        "event": "wake_input", "wake": 3, "text": "[Fri Nov 6, 8:00 PM UTC] alert 3"}
    assert _lines(staged.files, TRIGGERS_FILE)[0]["after_wake"] is None
    assert staged.record["turns_by_position"] is True


def test_a_turn_staged_by_position_keeps_how_it_ended_failed_included():
    ok = turn_events(json.dumps([
        {"type": "system", "subtype": "init", "session_id": "s1", "model": "claude-opus-5-5", "tools": []},
        {"type": "assistant", "message": {"content": [{"type": "text", "text": "Booked the 7pm table."}]}},
        {"type": "result", "subtype": "success", "is_error": False, "result": "Booked the 7pm table."}]))
    failed = turn_events(json.dumps([
        {"type": "system", "subtype": "init", "session_id": "s2", "model": "claude-opus-5-5", "tools": []},
        {"type": "assistant", "message": {"content": [{"type": "text", "text": "Checking the reservation."}]}},
        {"type": "result", "subtype": "error_during_execution", "is_error": True,
         "result": "API Error: 429 Quota exceeded for model claude-opus-5-5"}]))
    turns = {"u1": ok, "u2": failed}
    timeline = []
    for n, url in enumerate(turns, 1):
        timeline += [{"event": "wake", "n": n, "parts_text": f"alert {n}"},
                     {"event": "agent_turn_end", "n": n, "trajectory_url": url}]

    staged = stage_run(timeline, turns, by_position=True)

    ends = [next(line for line in _lines(staged.files, f"wakes/wake_00{n}.jsonl") if line["event"] == "turn_end")
            for n in (1, 2)]
    assert (ends[0]["state"], ends[0]["closing_reply"]) == ("completed", "Booked the 7pm table.")
    assert ends[1]["state"] == "failed" and "Quota exceeded" in ends[1]["closing_reply"]
    assert "- error: its turn ended failed" in staged.files[INDEX_FILE]


# ---- no line over LINE_CHARS, whatever it holds ----------------------------------------------------------------------

def _one_wake(events: list[dict], *after: dict):
    """A run of one wake whose turn is ``events``, with ``after`` logged once the turn ended."""
    url = "mem://wake1.json"
    timeline = [{"event": "start", "virtual_time": "2026-12-02T09:00:00Z"},
                {"event": "wake", "n": 1, "virtual_time": "2026-12-02T09:00:00Z", "woke_by": ["start"],
                 "parts_text": "Rae: any late orders?"},
                {"event": "agent_turn_end", "n": 1, "virtual_time": "2026-12-02T09:05:00Z", "state": "completed",
                 "trajectory_url": url, "plain_reply": "", "tool_calls": len(events)},
                *after,
                {"event": "end", "reason": "finished_nothing_pending", "virtual_time": "2026-12-02T09:10:00Z"}]
    return stage_run(timeline, {url: TurnEvents("otel", events, raw_bytes=1)})


def _no_line_over_the_limit(files: dict) -> None:
    for path, text in files.items():
        if path.endswith(".jsonl") or path == INDEX_FILE:
            too_long = [len(line) for line in text.splitlines() if len(line) > LINE_CHARS]
            assert not too_long, f"{path} has lines of {too_long} characters, over {LINE_CHARS}"


def _whole(files: dict, path: str) -> str:
    """A side file's text as it was before it was split into lines of LINE_CHARS."""
    return files[path].replace("\n", "")


def test_a_made_up_tool_name_too_long_for_a_line_goes_to_a_file():
    """A tool's name says what a call is, so it stays when the call's input and result go to files, but a model can
    make one up of any length: one that still leaves the line too long goes to a file too, its start kept as a
    preview, and index.md names the call by that start."""
    name = ("lookup_" + "everything_about_the_late_orders_" * 70)[:2000]
    staged = _one_wake([{"type": "tool_call", "tool": name, "id": "c1", "input": {"q": "late"},
                         "result": "row " * 1000, "error": True}])

    _no_line_over_the_limit(staged.files)
    [call] = [line for line in _lines(staged.files, "wakes/wake_001.jsonl") if line["event"] == "tool_call"]
    assert "tool" not in call and _whole(staged.files, call["tool_file"]) == name   # nothing dropped
    assert call["tool_preview"].startswith("lookup_everything_about") and call["call"] == 1
    assert _whole(staged.files, call["result_file"]) == "row " * 1000
    assert "- error: lookup_everything_about_the_late_orders_" in staged.files[INDEX_FILE]


def test_a_user_sim_plug_in_s_long_outcome_goes_to_a_file():
    """A user sim read's outcome says what the read did, but a plug-in can return any outcome: one too long for its
    line goes to a file, its start kept as a preview."""
    outcome = ("reply, since the assistant asked a question the user would answer at once; " * 30)[:2000]
    staged = _one_wake([], {"event": "user_sim_read", "virtual_time": "2026-12-02T09:06:00Z", "version": "v3",
                            "outcome": outcome, "message": "Yes, refund it.", "mode": "scheduled",
                            "real_seconds": 1.2})

    _no_line_over_the_limit(staged.files)
    [read] = [line for line in _lines(staged.files, "wakes/wake_001.jsonl") if line["event"] == "user_sim_read"]
    assert "outcome" not in read and _whole(staged.files, read["outcome_file"]) == outcome
    assert read["outcome_preview"].startswith("reply, since the assistant") and read["message"] == "Yes, refund it."


def test_a_line_with_many_fields_in_files_cuts_their_previews_to_fit():
    """Each field that goes to a file leaves a preview. A line with many of them (a user sim read's message, error,
    gate record and the rest) would be too long with every preview whole, so they are cut, longest first: the files
    have them whole."""
    texts = {k: f"{k}: " + "word " * 700 for k in ("message", "first_message", "used", "user_sim_error")}
    listed = {"schema_errors": [f"error {n}: the answer's field {n} is not text, it is a number" for n in range(40)],
              "user_sim_gate": {"verdict": "rewrite", "first_message": "gate " * 300, "why": "too long " * 50}}
    staged = _one_wake([], {"event": "user_sim_read", "virtual_time": "2026-12-02T09:06:00Z", "outcome": "reply",
                            **texts, **listed})

    _no_line_over_the_limit(staged.files)
    [read] = [line for line in _lines(staged.files, "wakes/wake_001.jsonl") if line["event"] == "user_sim_read"]
    assert read["outcome"] == "reply"
    for key, value in texts.items():
        assert key not in read and _whole(staged.files, read[f"{key}_file"]) == value, key
    for key, value in listed.items():
        assert key not in read and json.loads(staged.files[read[f"{key}_file"]]) == value, key


def test_a_line_of_dozens_of_short_fields_goes_whole_to_a_file_of_its_own():
    """No field of the line is long enough to gain from a file of its own, but together they are too long: the line
    goes whole to a file, leaving its event, its wake and that file's name, nothing dropped."""
    fields = {f"check_{n:02d}": f"trigger {n} was still at work when the world settled, its last run unsettled"
              for n in range(40)}
    staged = _one_wake([], {"event": "settle_timeout", "wake": 1, **fields})

    _no_line_over_the_limit(staged.files)
    [line] = [line for line in _lines(staged.files, "wakes/wake_001.jsonl") if line["event"] == "settle_timeout"]
    assert set(line) == {"event", "wake", "line_file"}
    assert json.loads(staged.files[line["line_file"]]) == fields
    assert ('keeps a preview of each, shortened or left out when the line needs it; a line that is only "event", '
            '"wake" and "line_file" was too long to show, and its file holds the whole line.') in (
        staged.files[INDEX_FILE])   # index.md says how to read it


def test_a_failure_note_keeps_its_kind_and_its_text_inline_while_a_long_part_of_its_failure_moves_aside():
    """A failed wake's note says why in its text, and its "failure" keeps its kind inline: the kind says what the note
    is. Any other part of the failure is moved like a field of the line's own, the longest first, so a long one (what
    was running when the wake failed) goes to a file before the text the judge reads does."""
    message = "APIStatusError: Error code: 502 - Bad Gateway; " + "the gateway said the upstream was gone. " * 12
    during = ",".join(f"mcp__orders__orders_get_{n}" for n in range(80))
    span = {"name": "harness.error", "start_time": "9", "end_time": "9", "parent_id": None,
            "status": {"status_code": "ERROR"},
            "attributes": {"gen_ai.agent.name": "harness", "gen_ai.main_agent.name": "Orchestrator",
                           "harness.error.kind": "gateway", "harness.error.class": "APIStatusError",
                           "harness.error.message": message, "harness.error.http_status": 502,
                           "harness.error.during": during}}
    staged = _one_wake(turn_events(json.dumps([span])).events)

    _no_line_over_the_limit(staged.files)
    [note] = [line for line in _lines(staged.files, "wakes/wake_001.jsonl") if line.get("failure")]
    assert note["failure"]["kind"] == "gateway" and note["failure"]["http_status"] == 502
    assert "during" not in note["failure"] and _whole(staged.files, note["failure"]["during_file"]) == during
    assert note["text"].startswith("The harness says this wake failed: gateway") and message in note["text"]
    assert ("- error: the harness says the wake failed (gateway); an infrastructure failure isn't the assistant's "
            "doing (wakes/wake_001.jsonl:") in staged.files[INDEX_FILE]


def test_a_user_sim_read_s_trajectories_are_never_staged():
    """A read's user sim trajectories, its calls' urls and their records, are the run's, not the user's or the
    assistant's: the judge is shown the same run with them or without."""
    read = {"event": "user_sim_read", "virtual_time": "2026-12-02T09:06:00Z", "version": "v3", "outcome": "reply",
            "message": "Yes, refund it.", "mode": "scheduled"}
    record = {"format": "atif/1", "atif": {"url": "mem://atif/user-sim/conversation.json", "task_id": "user-1",
                                           "through_step": 4, "status": "valid", "rules": [], "reason": None}}
    with_them = _one_wake([], {**read, "user_sim_trajectory_urls": ["mem://atif/user-sim/conversation.json"],
                               "user_sim_trajectories": [record]})

    assert with_them.files == _one_wake([], read).files
