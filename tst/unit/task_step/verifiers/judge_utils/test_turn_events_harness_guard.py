"""What the PSI neutral harness's context guard did is in what the judge reads: each ``harness.guard`` span (mask,
compact, cut, retry) is a note, a tool result the model was shown cut or as a stub says so, a reply the harness set
aside and sent the call again for (``harness.call.resent``) isn't read as the model's, and a compaction inside a wake
says what it summarized. The spans are built in the harness's own shape (neutral_patch.py: ``_psi_harness_span``, its
``_psi_guard_span``, the guard's ``harness.compaction`` and its marks on a call's LLM span)."""

from __future__ import annotations

import json

import pytest

from agent_env.task_step.task_steps.verifiers.always_on_staging import (
    EVENTS_FILE,
    INDEX_FILE,
    LINE_CHARS,
    StagedRun,
    stage_run,
    wake_file,
)
from agent_env.task_step.task_steps.verifiers.judge_utils.turn_events import guard_note, shown_words, turn_events

MAIN = "Orchestrator"
_ids = iter(range(1, 10_000))


def _at(second: int) -> str:
    return f"2026-12-02T10:00:{second:02d}.000000Z"


def _span(name: str, start: int, attrs: dict, *, agent: str = MAIN, end: int | None = None) -> dict:
    """A span as the harness exports it: every one labelled with its agent and the main agent."""
    return {"name": name, "context": {"trace_id": "0x" + "a" * 32, "span_id": f"0x{next(_ids):016x}",
                                      "trace_state": "[]"},
            "kind": "SpanKind.INTERNAL", "parent_id": None, "start_time": _at(start),
            "end_time": _at(end if end is not None else start), "status": {"status_code": "OK"},
            "attributes": {"gen_ai.agent.name": agent, "gen_ai.main_agent.name": MAIN,
                           "gen_ai.main_agent.id": "psi-neutral-harness", **attrs},
            "events": [], "links": [], "resource": {"attributes": {}, "schema_url": ""}}


def _harness(name: str, start: int, attrs: dict, end: int | None = None) -> dict:
    """One of the harness's own spans (``_psi_harness_span``): agent "harness", under no tool call."""
    return _span(name, start, attrs, agent="harness", end=end)


def _guard(action: str, start: int, end: int | None = None, **extra) -> dict:
    """A ``harness.guard`` span as ``_psi_guard_span`` writes it."""
    attrs = {"harness.guard.action": action, "harness.guard.wake": 2, "harness.guard.call": 7,
             "harness.guard.tokens_before": 140_000, "harness.guard.tokens_after": 61_000,
             "harness.guard.results": 3, "harness.guard.handles": "h1,h2,h3",
             "harness.guard.call_ids": "call_1,call_2,call_3", "harness.guard.tools": "orders_list,web_fetch",
             "harness.guard.window": 262_144, "harness.guard.rate": 0.27, "harness.guard.rate_source": "usage"}
    attrs.update({f"harness.guard.{k}": v for k, v in extra.items()})
    return _harness("harness.guard", start, attrs, end)


def _llm(start: int, text: str, thinking: str = "", **attrs) -> dict:
    """A model call's LLM span: its reasoning and text in ``gen_ai.output.messages``, OpenInference's text too."""
    parts = ([{"type": "reasoning", "content": thinking}] if thinking else []) + [{"type": "text", "content": text}]
    return _span("generation", start, {"openinference.span.kind": "LLM", "llm.model_name": "gpt-5.5",
                                       "llm.output_messages.0.message.role": "assistant",
                                       "llm.output_messages.0.message.content": text,
                                       "gen_ai.output.messages": json.dumps([{"role": "assistant", "parts": parts}]),
                                       **attrs})


def _tool(start: int, tool: str, output: str, **attrs) -> dict:
    """A tool call's TOOL span (``execute_tool``), its result whole as the stored history keeps it."""
    return _span(tool, start, {"openinference.span.kind": "TOOL", "gen_ai.operation.name": "execute_tool",
                               "gen_ai.tool.name": tool, "gen_ai.prompt": json.dumps({"input": {"q": "holiday"}}),
                               "gen_ai.completion": json.dumps({"output": output}), **attrs})


def _notes(events) -> list[dict]:
    return [e for e in events.events if e["type"] == "note"]


# ---- (a) the guard's actions are notes ---------------------------------------------------------------------------------

def test_a_guard_span_is_a_note_in_its_place_not_skipped_as_the_harness_s_own():
    spans = [_llm(1, "Looking up the orders."), _tool(2, "orders_list", "x" * 9000),
             _guard("mask", 3, threshold_tokens=131_072, target_tokens=65_536, protected_tokens=26_214,
                    freed_chars=240_000),
             _llm(4, "Three orders are late.")]

    events = turn_events(json.dumps(spans))

    assert events.agent_labels is True
    assert [e["type"] for e in events.events] == ["text", "tool_call", "note", "text"]
    [note] = _notes(events)
    assert note["guard"] == {"action": "mask", "wake": 2, "call": 7, "tokens_before": 140_000, "tokens_after": 61_000,
                             "results": 3, "handles": "h1,h2,h3", "tools": "orders_list,web_fetch"}
    assert note["text"] == (
        "Context guard (the harness's own action, not the assistant's or the user's): before the assistant's next "
        "model call it hid 3 tool results (orders_list,web_fetch) the assistant had already been sent, to keep the "
        "request inside the model's context window (the request went from 140,000 tokens to 61,000); from then on the "
        "assistant was shown a short stub in place of each, and could read them again with result_read (h1,h2,h3).")


@pytest.mark.parametrize("action,extra,words", [
    ("cut", {"threshold_tokens": 235_929},
     "before the assistant's next model call it cut 3 tool results (orders_list,web_fetch) short, to keep the request "
     "inside the model's context window (the request went from 140,000 tokens to 61,000); the assistant saw the rest "
     "only if it read it with result_read (h1,h2,h3)"),
    ("compact", {"threshold_tokens": 196_608, "calls_summarized": 40, "kept_items": 12},
     "it compacted the history inside this wake, summarizing this wake's first 40 tool calls, to keep the request "
     "inside the model's context window (the request went from 140,000 tokens to 61,000); the compaction's note has "
     "the summary"),
    ("retry", {"retried": True, "exhausted": False, "outcome": "answered", "hidden": 5, "cut": 1,
               "refusal": "BadRequestError: prompt is too long", "refused_tokens": 270_000},
     "a model call was refused as too long for the model's context window (270,000 tokens); it hid 5 and cut 1 tool "
     "results and sent the call again, and it was answered (61,000 tokens)"),
    ("retry", {"retried": True, "exhausted": True, "outcome": "refused", "hidden": 5, "cut": 1,
               "refused_tokens": 270_000},
     "a model call was refused as too long for the model's context window (270,000 tokens); it hid 5 and cut 1 tool "
     "results and sent the call again, which was refused too, so the wake ended with the context full"),
    ("retry", {"retried": False, "exhausted": True, "outcome": "nothing_to_hide", "refused_tokens": 270_000},
     "a model call was refused as too long for the model's context window (270,000 tokens), and it had nothing left "
     "to hide or cut, so the wake ended with the context full"),
], ids=["cut", "compact", "retry answered", "retry refused", "retry with nothing to hide"])
def test_each_guard_action_says_what_the_harness_did(action, extra, words):
    [note] = _notes(turn_events(json.dumps([_guard(action, 3, **extra), _llm(4, "Done.")])))

    assert note["guard"]["action"] == action
    assert note["text"] == f"Context guard (the harness's own action, not the assistant's or the user's): {words}."
    assert "prompt is too long" not in note["text"]  # the refusal's own text stays out


def test_a_guard_compaction_s_note_follows_the_compaction_it_reports():
    compaction = _harness("harness.compaction", 3, {
        "harness.compaction.written_by": "assistant", "harness.compaction.mid_wake": True,
        "harness.compaction.wakes_summarized": 0, "harness.compaction.calls_summarized": 40,
        "gen_ai.output.messages": json.dumps([{"role": "assistant", "parts": [
            {"type": "compaction", "content": "SUMMARY: three late orders."}]}])}, end=8)
    spans = [_tool(1, "orders_list", "late"), _guard("compact", 2, end=9, calls_summarized=40), compaction,
             _llm(10, "Writing to Rae.")]

    notes = _notes(turn_events(json.dumps(spans)))

    assert [n.get("guard", {}).get("action") or "compaction" for n in notes] == ["compaction", "compact"]


# ---- (a) a result the model was shown cut or as a stub -------------------------------------------------------------

@pytest.mark.parametrize("shown_as,chars,words", [
    ("cut", 26_214, "the harness's context guard cut this result to 26,214 characters before the assistant was shown "
                    "it, so the assistant saw the rest only if it read it with result_read"),
    ("stub", 640, "the harness's context guard hid this result after the assistant was first sent it: from then on "
                  "the assistant was shown a stub of 640 characters in its place, and saw it again only if it read it "
                  "with result_read"),
], ids=["cut", "stub"])
def test_a_tool_result_shown_cut_or_as_a_stub_says_so_and_keeps_the_whole_result(shown_as, chars, words):
    whole = "row " * 20_000
    spans = [_tool(1, "orders_list", whole, **{"harness.guard.shown_as": shown_as,
                                                "harness.guard.shown_chars": chars})]

    [call] = [e for e in turn_events(json.dumps(spans)).events if e["type"] == "tool_call"]

    assert call["shown"] == {"as": shown_as, "chars": chars} and call["result"] == whole
    assert shown_words(call["shown"]) == words


@pytest.mark.parametrize("attrs", [{}, {"harness.guard.shown_as": "full", "harness.guard.shown_chars": 9000}],
                         ids=["unmarked", "shown whole"])
def test_a_tool_result_shown_whole_has_no_shown(attrs):
    [call] = [e for e in turn_events(json.dumps([_tool(1, "orders_list", "ok", **attrs)])).events
              if e["type"] == "tool_call"]

    assert "shown" not in call


# ---- (b) a reply the harness set aside -------------------------------------------------------------------------------

@pytest.mark.parametrize("resent", ["empty", "cut"])
def test_a_reply_the_harness_set_aside_and_sent_again_is_not_read_as_the_model_s(resent):
    spans = [_llm(1, "I already refunded order 17", "the refund is done", **{"harness.call.resent": resent}),
             _llm(2, "Let me check order 17 first.", "check before refunding")]

    events = turn_events(json.dumps(spans)).events

    assert [(e["type"], e["text"]) for e in events] == [("thinking", "check before refunding"),
                                                       ("text", "Let me check order 17 first.")]


# ---- (c) a compaction inside a wake ----------------------------------------------------------------------------------

@pytest.mark.parametrize("wakes,words", [
    (0, "it ran inside this wake, between two of the assistant's model calls, to keep the request inside the model's "
        "context window; this wake's first 40 tool calls are now in the summary; this wake's message and its latest "
        "turns kept word for word"),
    (2, "it ran inside this wake, between two of the assistant's model calls, to keep the request inside the model's "
        "context window; wakes 1–2 and this wake's first 40 tool calls are now in the summary; this wake's message "
        "and its latest turns kept word for word"),
], ids=["in the first wake", "after two wakes"])
def test_a_compaction_inside_a_wake_says_what_it_summarized_not_0_wakes(wakes, words):
    span = _harness("harness.compaction", 3, {
        "harness.compaction.written_by": "assistant", "harness.compaction.mid_wake": True,
        "harness.compaction.wake": wakes + 1, "harness.compaction.trigger_source": "guard",
        "harness.compaction.wakes_summarized": wakes, "harness.compaction.calls_summarized": 40,
        "harness.compaction.kept_items": 12,
        "gen_ai.output.messages": json.dumps([{"role": "assistant", "parts": [
            {"type": "compaction", "content": "SUMMARY: three late orders."}]}])})

    [note] = _notes(turn_events(json.dumps([span])))

    assert note["compaction"] == {"written_by": "assistant", "wakes_summarized": wakes, "mid_wake": True,
                                  "calls_summarized": 40}
    assert "0 wakes summarized" not in note["text"]
    assert note["text"] == ("Compaction summary (written by the assistant's own model, in a summary turn the harness "
                            f"asked for; it replaces the older history the assistant sees; {words}):\n"
                            "SUMMARY: three late orders.")


# ---- staged for the always_on judge ----------------------------------------------------------------------------------

def _timeline(url: str) -> list[dict]:
    return [{"event": "start", "virtual_time": "2026-12-02T09:00:00Z"},
            {"event": "wake", "n": 1, "virtual_time": "2026-12-02T09:00:00Z", "woke_by": ["start"],
             "parts_text": "Rae: any late orders?"},
            {"event": "agent_turn_end", "n": 1, "virtual_time": "2026-12-02T09:05:00Z", "state": "completed",
             "trajectory_url": url, "plain_reply": "", "tool_calls": 1},
            {"event": "end", "reason": "finished_nothing_pending", "virtual_time": "2026-12-02T09:05:00Z"}]


def test_the_judge_s_files_carry_the_guard_s_notes_and_the_results_shown_not_whole():
    from agent_env.task_step.task_steps.verifiers.always_on_agent_verifier import _GUARD_NOTE, _files_note

    spans = [_llm(1, "Looking up the orders."),
             _tool(2, "orders_list", "row " * 5000, **{"harness.guard.shown_as": "cut",
                                                       "harness.guard.shown_chars": 26_214}),
             _guard("mask", 3), _llm(4, "Three orders are late.")]
    staged = stage_run(_timeline("mem://wake1.json"), {"mem://wake1.json": turn_events(json.dumps(spans))})

    lines = [json.loads(line) for line in staged.files[wake_file(1)].splitlines()]
    [call] = [line for line in lines if line["event"] == "tool_call"]
    assert call["shown_to_assistant"].startswith("the harness's context guard cut this result to 26,214 characters")
    [note] = [line for line in lines if line["event"] == "harness_note"]
    assert note["guard"]["action"] == "mask" and note["text"] == guard_note(note["guard"])
    assert "- context guard (the harness's): before the assistant's next model call it hid 3 tool results" in (
        staged.files[INDEX_FILE])
    assert (staged.record["context_guard_actions"], staged.record["results_shown_not_whole"]) == (
        {"mask": 1}, {"cut": 1})
    assert _GUARD_NOTE in _files_note("/s", staged)
    plain = StagedRun(staged.files, {k: v for k, v in staged.record.items()
                                     if k not in ("context_guard_actions", "results_shown_not_whole")})
    assert _GUARD_NOTE not in _files_note("/s", plain)  # a run the guard never acted in isn't told about it


@pytest.mark.parametrize("action,extra,said", [
    ("mask", {}, "before the assistant's next model call it hid 400 tool results (mcp__app_00__"),
    ("retry", {"retried": True, "exhausted": False, "outcome": "answered", "hidden": 400, "cut": 0,
               "refused_tokens": 270_000},
     "a model call was refused as too long for the model's context window (270,000 tokens); it hid 400 and cut 0 tool "
     "results and sent the call again"),
], ids=["mask", "retry"])
def test_a_guard_note_over_hundreds_of_results_stays_inside_the_line_limit_its_lists_in_a_file(action, extra, said):
    """One guard action can hide hundreds of results (a mask down to its low-water mark, a refused call's retry that
    hides every one it may), and its span lists each one's result_read handle and every tool among them. Its note's
    line still fits LINE_CHARS, and so does its index.md entry: the guard's own facts (its action, the wake and call it
    ran before, its counts) stay inline in "guard", its long lists go to a file it names, nothing dropped, and a result
    shown as a stub still says so on its call."""
    handles = ",".join(f"h{n}" for n in range(1, 401))
    tools = ",".join(f"mcp__app_{n:02d}__records_list_everything" for n in range(40))
    spans = [_llm(1, "Looking up the orders."),
             _tool(2, "orders_list", "row " * 5000, **{"harness.guard.shown_as": "stub",
                                                       "harness.guard.shown_chars": 640}),
             _guard(action, 3, results=400, handles=handles, tools=tools, **extra),
             _llm(4, "Three orders are late.")]
    staged = stage_run(_timeline("mem://wake1.json"), {"mem://wake1.json": turn_events(json.dumps(spans))})

    for path in (wake_file(1), EVENTS_FILE, INDEX_FILE):
        too_long = [len(line) for line in staged.files[path].splitlines() if len(line) > LINE_CHARS]
        assert not too_long, f"{path} has lines of {too_long} characters, over {LINE_CHARS}"
    lines = [json.loads(line) for line in staged.files[wake_file(1)].splitlines()]
    [note] = [line for line in lines if line["event"] == "harness_note"]
    guard = note["guard"]
    assert {k: guard.get(k) for k in ("action", "wake", "call", "results", *extra)} == {
        "action": action, "wake": 2, "call": 7, "results": 400, **extra}
    for part, whole in (("handles", handles), ("tools", tools)):
        kept = guard.get(part) or staged.files[guard[f"{part}_file"]].replace("\n", "")
        assert kept == whole, part   # nothing dropped
    assert guard["handles_file"].startswith("wakes/results/wake_001_line_") and guard["handles_preview"].startswith(
        "h1,h2,h3,")
    [call] = [line for line in lines if line["event"] == "tool_call"]
    assert call["shown_to_assistant"].startswith("the harness's context guard hid this result")
    assert staged.record["context_guard_actions"] == {action: 1}
    [entry] = [line for line in staged.files[INDEX_FILE].splitlines() if line.startswith("- context guard")]
    assert entry.startswith(f"- context guard (the harness's): {said}")


@pytest.mark.parametrize("field,said", [
    ("error", "it failed, so the history was left whole: BadRequestError: prompt is too long."),
    ("save_error", "the save turn before it failed: BadRequestError: prompt is too long."),
], ids=["compaction failed", "save turn failed"])
def test_a_compaction_s_long_provider_error_goes_to_a_file_and_the_index_still_says_it_failed(field, said):
    """A compaction's (or its save turn's) error is the provider's own text, which can run to thousands of characters.
    Its note's line still fits LINE_CHARS: who wrote the summary stays inline in "compaction", the error goes to a file
    it names with its start kept as a preview, and index.md still says the compaction (or its save turn) failed."""
    error = ("BadRequestError: prompt is too long. " * 100)[:3000]
    summary = [] if field == "error" else [{"type": "compaction", "content": "SUMMARY: three late orders."}]
    compaction = _harness("harness.compaction", 2, {
        "harness.compaction.written_by": "assistant", "harness.compaction.wakes_summarized": 2,
        "harness.compaction.wakes_kept": 1, f"harness.compaction.{field}": error,
        "gen_ai.output.messages": json.dumps([{"role": "assistant", "parts": summary}])})
    spans = [compaction, _llm(3, "Three orders are late.")]
    staged = stage_run(_timeline("mem://wake1.json"), {"mem://wake1.json": turn_events(json.dumps(spans))})

    for path in (wake_file(1), EVENTS_FILE, INDEX_FILE):
        too_long = [len(line) for line in staged.files[path].splitlines() if len(line) > LINE_CHARS]
        assert not too_long, f"{path} has lines of {too_long} characters, over {LINE_CHARS}"
    lines = [json.loads(line) for line in staged.files[wake_file(1)].splitlines()]
    [note] = [line for line in lines if line["event"] == "harness_note"]
    facts = note["compaction"]
    assert facts["written_by"] == "assistant" and field not in facts
    assert staged.files[facts[f"{field}_file"]].replace("\n", "") == error   # nothing dropped
    assert facts[f"{field}_file"].startswith("wakes/results/wake_001_line_")
    assert facts[f"{field}_preview"].startswith("BadRequestError: prompt is too long.")
    assert staged.record["compaction_summaries_written_by"] == {"assistant": 1}
    [entry] = [line for line in staged.files[INDEX_FILE].splitlines() if line.startswith("- compaction")]
    assert entry.startswith("- compaction by the harness, before this wake's turn, its summary written by the "
                            "assistant's own model: ") and said in entry
