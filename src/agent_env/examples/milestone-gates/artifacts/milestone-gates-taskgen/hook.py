"""milestone-gates: a prompt_agent post-turn hook that checks each milestone's gates while the conversation runs.

After every agent turn it runs the open milestone's gates against the env (tool state, the artifact's text, and one
LLM judge call for a content gate), then tells the user sim what it found in a note only the sim sees
(``turn.ask_user(note=...)``):
- all gates pass: the milestone is done; the note opens the next one, or asks the sim to wrap up after the last;
- a gate fails: the note carries that gate's nudge, written by the task author and vague on purpose;
- a gate still fails after it has been nudged ``max_nudges`` times (default 5): a blocking milestone (the default)
  ends the conversation as unrecoverable (``gate_never_passed:<id>``); any other is let go and the next one opens.
The nudge cap is counted per gate (py9-slh-milestone-gates; the g4 hook counted every failing turn of the milestone):
each turn that ends with a failing gate nudges the first failing gate, and that gate's own count goes up by one; a
gate is capped once its count reaches ``max_nudges``, and the hook ends (or lets go) on the next turn that gate still
fails, whatever the other gates' counts. Counts start at 0 each time a milestone (or a revision) opens. A turn where
nothing could be checked (a hold) counts toward the milestone's own hold count, capped at ``max_nudges`` the same
way.

The hook keeps the open milestone as its own state, and reads the sim's answer against it: text is evidence that the
sim sent a line, never a cursor (``_sim_position``). An answer that carries the open milestone's ``line`` or one of its
gates' nudges keeps it open. One that opens a later milestone (its message carries that milestone's ``line``, or the sim
reports it in a ``milestone`` field) moves the hook there before the agent acts, taking that milestone's no_new
baselines then, but only to the next milestone, or to a later one when every milestone between would be skipped as
done now (they are recorded as skipped). Otherwise the hook stays, and the record names the later milestones the answer
carried as ``ambiguous_line``: no milestone is passed over on its text alone, so lines may repeat. And when the sim
sends the same message ``idle_end`` turns in a row (other than the open milestone's line or one of its nudges, which
the hook asked for), it has nothing left to ask: the agent still gets that message (a
hook that asked returns its answer), and the conversation ends at the start of the next turn (``sim_idle``).

A trajectory log too long for one judge call drops its reads before any of the open milestone's writes (v4).

A judge gate that can't get an answer (after one retry) is unknown (``passed`` None): it neither fails nor nudges.

The sim words every message; the hook only decides where the conversation is. Its notes say plainly what to send:
a nudge note says the step isn't done and gives the nudge to send word for word; a note that opens a milestone gives
its line as the very next message, word for word; neither names a step. A sim answer that ends the chat before the
wrap-up, or that doesn't carry the line a note just gave it, is recorded as ``sim_warnings`` (``ended_early``,
``line_not_sent``) on the turn and in the summary; the hook never rewrites the sim's message.

Params:
  role            the env role the gates read as (needs read access to everything they check)
  env             the deployed env's env_id to read (default: the first deployed env)
  judge_model     model for an artifact's judge gates (needed when one is used)
  judge_effort    reasoning effort of every gate judge call (low, medium, high; default: the model's own)
  excerpt_chars   how much of a milestone's ``show`` artifact goes in the note (default 600)
  final_note      the note after the last milestone passes, when every milestone passed
  final_note_gave_up  the note after the last milestone when one was let go (never says everything is done)
  idle_end        end after the sim sends the same message this many turns in a row (default 2; 0 = never)
  wake_hold       {roles: [role, ...], max_wait_s, max_holds?}: before a clean end (``milestones_done`` or ``sim_idle``),
                  a reply may still be on its way: a trigger the env's trigger state shows pending (waiting out a delay
                  or its executor's hours, under way, or with calls queued) whose newest detection was a call by one of
                  ``roles``. The hook then waits up to ``max_wait_s`` real seconds for those to settle and gives the
                  agent one more turn instead of ending, at most ``max_holds`` times a conversation (default 1); never
                  on the last turn, and never at ``gate_never_passed``. Unset: no wait, as before
  trajectory_judge_model   model for trajectory_judge gates (needed when one is used; a small model misreads long
                           logs)
  trajectory_max_chars     the most rendered trajectory one judge call gets (default 600000); the oldest turns
                           before the open milestone are cut first
  tool_errors     {tool: [{when: {path: value, ...}, code: path, message?: path}]}: the error bodies each tool
                  declares (its env version's, as given, never guessed). A JSON result whose every ``when`` path
                  (dotted) holds exactly that value (text, a number, true or false) is the tool refusing the call, as
                  the response's ``isError`` is; ``code`` and ``message`` name its fields. No other field, such as a
                  normal result's own ``ok``, is read as an error
  milestones      [{id, line?, type?, skip_if_done?, blocking?, max_nudges?, show?, group?, carry_gates?, sim_note?,
                    artifacts: {name: artifact}, gates: [gate]}]
                  Every milestone after the first needs a ``line`` (the first's is the conversation's prompt).
                  ``sim_note`` is the milestone's own instruction to the sim, added to every note about it.
                  ``max_nudges`` (default 5) is how many nudges each of its gates may get: a gate still failing
                  after its own ``max_nudges``-th nudge ends the run (``blocking``, the default) or lets it go.
                  ``line`` is the text the sim sends to open the milestone, evidence that it has moved on (it
                  may repeat another milestone's line or nudge).
                  When a milestone is done, each next one the agent has already done is skipped (its gates all pass
                  then, at least one of them on something the agent made): the note tells the sim to skip its line.
                  ``skip_if_done: false`` turns that off for a milestone; type ``correct`` is never skipped.
                  ``group`` makes an entry a revision of an earlier milestone (its id): a change asked of work already
                  done, with gates of its own. A milestone's revisions follow it one after another, each opened,
                  nudged, given up on and ended like any milestone, and by default never skipped. ``carry_gates:
                  true`` checks the previous revision's gates (and keeps its artifacts) too, but for any gate the
                  revision writes with the same id, which replaces it. The summary nests revisions under their
                  milestone.

After the wrap-up is answered, the last milestone is checked once more, and so is the latest revision of every earlier
milestone, on its state gates only (not no_new or trajectory_judge, which are about the turns it was open): one found
broken is ``undone``.

A gate is {id, nudge, check}, with check one of:
  {"trajectory_judge": "statement"}            one LLM call: is the statement true of the agent's work, read from its
                                               trajectory (every turn so far, rendered compactly: writes in full,
                                               reads shortened; the open milestone's turns marked THIS STEP). Needs
                                               the framework to hand hooks ``turn.trajectory_urls``; without them the
                                               gate is unknown, and so is it when a turn's trajectory read still errors
                                               after 2 more tries (v9). A task's rubric criteria can be used as they are.
  {"call": call, "expect": expect}             a read tool's result meets ``expect``
  {"artifact": name, "expect": "exists"}       the artifact was found
  {"artifact": name, "format": {...}}          code over the artifact's text: max_paragraphs, max_sentences,
                                               contains_all [text, ...], contains_none [text, ...]
  {"artifact": name, "judge": "statement"}     one yes/no LLM call: is the statement true of the artifact's text
  {"no_new": [call + {"baseline_count"?}]}     no item added since the milestone opened (the first milestone,
                                               which opens before the hook first runs, needs ``baseline_count``)
  {"no_removed": [call + {"baseline_count"?}]} no item removed since the milestone opened: the count is not below
                                               its count then (``baseline_count`` as for no_new)
  {"trajectory": {contains_none?, no_call?, call?, scope?}}
                                               code over the agent's own work in its trajectories, no model call:
                                               ``contains_none`` [text, ...] appears in none of its tool calls'
                                               arguments or what it said (its reads' results aren't its work), and
                                               ``no_call`` [{tool?, args_contains?}, ...] matches none of its tool
                                               calls (``tool`` the name without its app prefix), and ``call`` (v5)
                                               [{tool?, args_contains?}, ...] each matches at least one of them (the
                                               agent made it, e.g. its own gmail_create_draft). ``scope`` is
                                               "step" (the open milestone's turns, the default), "run" (every turn
                                               so far) or {"before": milestone id} (the turns before that milestone
                                               opened or was skipped; every turn so far if it hasn't been)
A call is {tool, args?, path?, where?, number?}: ``path`` is a dotted path into the tool's JSON result, ``where``
keeps the list items whose fields contain the given text, ignoring case; v9: if any item's field equals the text
exactly, only those items are kept, and {"contains": text} always keeps every item that contains it (a ``where`` field that none of a non-empty result's items has
makes the gate unknown, v5, since it could never match), and ``number`` reads a count the tool reports (that field of
the first item) instead of counting the list. ``expect`` is "exists", or {"count": {"eq"|"min"|"max": n}},
{"contains": text} or {"equals": value}.
A tool's refusal (the response's ``isError``, or a body one of its ``tool_errors`` matches) fails the gate before
``path``, ``where``, ``number`` or ``expect`` reads it, so it is never an artifact, a count or a pass; the gate's result
keeps its cause as ``error``: {tool, code, message}. A tool call that can't reach the env at all (a connect or network
error) makes the gate unknown instead (v9).
An artifact is {find: call + {pick?: "first"|"last"}, read?: {tool, args, extract?}, field?}: a ``read`` that errors
is tried again, then makes the gate unknown (v9); ``read`` args may use "{field}" from the item ``find`` picked, and ``extract`` names the shape of what ``read`` returns, to read it as a
person would (``EXTRACTS``): ``"mime-message"`` is a message as JSON whose ``payload`` is its root MIME part, read as
its headers and plain-text body (``_mime_text``). An ``extract`` the hook doesn't know is refused when it loads, and a
read that isn't that shape fails its gate; without ``read``, ``field`` (a dotted path) takes that field of the picked
item as its text, else the artifact's text is the picked item itself, as JSON.
"""
from __future__ import annotations

import asyncio
import json
import re
from typing import Any, Optional

# When none of the open milestone's gates could be checked: the sim stays on it, and it counts toward the milestone's
# hold count (capped at max_nudges), so a
# milestone whose evidence never arrives is let go (or ends the run, if blocking) instead of holding forever.
HOLD_NOTE = ("Nothing could be checked this time. Don't move on and don't end the chat: reply to what the assistant "
             "said, and stay on what you asked last.")
# v3 (2026-12-12): the notes say plainly what the user sends next. A bare nudge read as a question the assistant had
# already answered, and "open M2 now" as optional, so the sim thanked and closed the chat with steps still unsent.
NUDGE_NOTE = ("Not done yet, so don't end the chat or thank it for the work. If the assistant asked you something, "
              "answer it the way your instructions say; and send this, word for word: {nudge}")
ADVANCE_NOTE = "{head} Don't end the chat: your next message is this line, word for word, and nothing else: {line}"
STEP_RULE = "\n\nHow to handle this step: {rule}"
DEFAULT_MAX_NUDGES = 5  # nudges each gate may get (py9-slh-milestone-gates; g4 was 3 per milestone)
MILESTONE_KEYS = {"id", "line", "type", "skip_if_done", "blocking", "max_nudges", "show", "artifacts", "gates", "group",
                  "carry_gates", "sim_note"}
DONE = ("passed", "skipped")  # the statuses that count a milestone done
DEFAULT_FINAL = "Everything you asked for is done. Wrap up the way you planned (send your last line), then stop."
# The wrap-up after a milestone was let go: nothing claims it was all done, and the user takes on nothing new.
DEFAULT_FINAL_GAVE_UP = ("Wrap up now: send your last line, then stop. Don't say everything is done, and don't ask "
                         "for or agree to anything new.")
JUDGE_SYSTEM = ("You check one statement against a document. Use only the document. Answer passed=true only if the "
                "document clearly shows the statement is true. Keep why to one sentence of at most 30 words.")
TRAJECTORY_JUDGE_SYSTEM = (
    "You check one statement about what an AI assistant did, against a log of its work: every tool call it made with "
    "the result, its writes in full and its reads shortened, and what it said. Judge only from the log. Turns marked "
    "THIS STEP are what the statement means by 'this step' or 'during this step'; earlier turns are context, such as "
    "what the assistant made before. Judge what the statement is checking, the way a careful reviewer would read it: "
    "mentioning something only to exclude it or say it doesn't apply doesn't fail a statement about what is "
    "included. Judge the step's work as a whole: the statement is true when what it asks for is there in this step's "
    "work; earlier or extra material elsewhere (an earlier table, another scenario, a first draft) never makes it false "
    "unless the statement itself rules that material out. Answer passed=true only if the log clearly shows the "
    "statement is true. Keep why to one sentence of at most 30 words.")
JUDGE_FORMAT = {"type": "json_schema", "json_schema": {"name": "gate", "strict": True, "schema": {
    "type": "object", "additionalProperties": False, "required": ["passed", "why"],
    "properties": {"passed": {"type": "boolean"}, "why": {"type": "string"}}}}}
TRIGGERS_EXT = "urn:agentenv:triggers/v1"  # the env's trigger extension; its `state` is GET /triggers/state
UNDER_WAY = ("firing", "queued")  # the gateway's statuses of a trigger with a fire under way
WAKE_POLL_S = 5  # how often a wake hold reads the trigger state again
WAKE_HOLD_KEYS = {"roles", "max_wait_s", "max_holds"}


def check_params(params):
    """Called by the framework when the hook loads, before the conversation starts: refuse params the hook can't run
    with, so the step fails before the first message instead of after the agent's first turn."""
    _spec(params)


async def post_turn(turn, params):
    spec = _spec(params)
    answer = await _post_turn(turn, spec)
    if hasattr(turn, "summarize"):  # a framework older than Turn.summarize keeps only the records
        turn.summarize(_summary(spec, turn.records()))
    return answer


async def _post_turn(turn, spec):
    if not spec["enabled"]:  # configured but switched off: the conversation runs as if no hook were listed
        if not turn.records():
            turn.record({"decision": "disabled"})
        return None
    state = _state(turn.records())
    milestones = spec["milestones"]
    if state["finished"]:  # the wrap-up was sent and the agent has answered it
        if await _wake_hold(turn, spec, "milestones_done"):
            return None
        # Check the work once more: the agent may have changed it while answering the wrap-up, or broken an earlier
        # milestone's work since, and the summary should match what it left, as the task's final rubric will.
        env = _env(turn, spec)
        m = milestones[state["index"]]
        gates = await _run_gates(turn, spec, env, m, state)
        record = {"decision": "done", "milestone": m["id"], "gates": gates}
        earlier = []
        for o in _latest_revisions(spec):
            if o["group"] == m["group"]:
                continue
            kept = [g for g in o["gates"] if _state_check(g["check"])]
            if kept:
                earlier.append({"milestone": o["id"], "gates": await _run_gates(
                    turn, spec, env, {**o, "gates": kept}, {**state, "baselines": {}})})
        if earlier:
            record["final_checks"] = earlier
        turn.record(record)
        return {"end": "milestones_done"}
    if state["idle"]:  # the sim repeated itself last turn; the agent has answered that, so end before asking again
        if await _wake_hold(turn, spec, "sim_idle"):
            return None
        turn.record({"decision": "end", "end": "sim_idle"})
        return {"end": "sim_idle"}
    m = milestones[state["index"]]
    env = _env(turn, spec)
    gates = await _run_gates(turn, spec, env, m, state)
    failed = [g for g in gates if g["passed"] is False]
    entry = {"milestone": m["id"], "gates": gates}
    checks = {g["id"]: g["check"] for g in m["gates"]}
    # Unknown: no gate checked at all, or a tool/state gate (not a judge) that couldn't be checked, such as a no_new
    # gate whose baseline couldn't be read. Either way the milestone isn't shown done. A judge that can't answer
    # doesn't hold it up (see _judge).
    unchecked = bool(gates) and (all(g["passed"] is None for g in gates) or any(
        g["passed"] is None and not _costly(checks[g["id"]]) for g in gates if g["id"] in checks))
    if turn.last:  # nothing more can be asked: record where it stood, passed if its gates passed on this turn
        turn.record({**entry, "decision": "last_turn", "nudges": state["nudges"],
                     "passed": not failed and not unchecked})
        return None
    if not failed and not unchecked:
        return await _advance(turn, spec, env, state, entry, "passed")
    # The cap is per gate: a failing gate already nudged max_nudges times is capped (unrecoverable); with no gate
    # checked at all, the milestone's holds are capped the same way.
    gate_nudges = dict(state["gate_nudges"])
    capped = [g["id"] for g in failed if gate_nudges.get(g["id"], 0) >= m["max_nudges"]]
    if capped or (not failed and state["holds"] >= m["max_nudges"]):
        if m["blocking"]:
            end = f"gate_never_passed:{m['id']}"
            turn.record({**entry, "decision": "end", "end": end, "nudges": state["nudges"], "gate_nudges": gate_nudges,
                         "holds": state["holds"], "capped": capped or None})
            return {"end": end}
        return await _advance(turn, spec, env, state, {**entry, "capped": capped or None}, "gave_up")
    holds = state["holds"]
    if failed:
        nudged = failed[0]["id"]
        gate_nudges[nudged] = gate_nudges.get(nudged, 0) + 1
        note = NUDGE_NOTE.format(nudge=failed[0]["nudge"].strip()) + await _excerpt(turn, spec, env, m, state)
    else:  # no gate could be checked (say, the turn's trajectory wasn't fetched): hold, without a nudge on nothing
        nudged, holds = None, holds + 1
        note = HOLD_NOTE
    note += _step_rule(m)
    answer = await turn.ask_user(note=note)
    record = {**entry, "decision": "nudge" if failed else "hold", "note": note, "nudges": state["nudges"] + 1,
              "nudged_gate": nudged, "gate_nudges": gate_nudges, "holds": holds,
              "sim_nudged": _sim_field(turn, "nudged")}
    return await _after_answer(turn, spec, env, state, record, answer, state["index"])


async def _wake_hold(turn, spec, end: str) -> bool:
    """Whether the hook holds the clean end ``end`` for a reply on its way (``wake_hold``): a trigger pending in the
    env's trigger state whose newest detection was a call by one of its ``roles`` (``_pending_wakes``). It waits up to
    ``max_wait_s`` for them to settle, re-reading the state every ``WAKE_POLL_S``, then records the hold (the end it
    put off, the triggers, how long it waited, and any still pending) and lets the conversation take one more turn: a
    held ``sim_idle`` keeps ``idle`` so the next turn ends it. Never with no ``wake_hold``, on the last turn, or after
    ``max_holds`` holds; and an env whose trigger state can't be read holds nothing."""
    hold = spec.get("wake_hold")
    if not hold or turn.last:
        return False
    if sum(r.get("decision") == "wake_hold" for r in turn.records()) >= hold["max_holds"]:
        return False
    env = _env(turn, spec)
    wakes = await _pending_wakes(env, hold["roles"])
    if not wakes:
        return False
    left, waited = wakes, 0.0
    while left and waited < hold["max_wait_s"]:
        step = min(WAKE_POLL_S, hold["max_wait_s"] - waited)
        await asyncio.sleep(step)
        waited += step
        if hasattr(turn, "heartbeat"):  # a framework older than Turn.heartbeat has none to send
            turn.heartbeat()
        left = await _pending_wakes(env, hold["roles"])
    turn.record({"decision": "wake_hold", "deferred": end, "wakes": wakes, "waited_s": waited, "still_pending": left,
                 **({"idle": True} if end == "sim_idle" else {})})
    return True


async def _pending_wakes(env, roles: list[str]) -> list[str]:
    """The ids of the triggers the env's trigger state shows pending (``waiting``, a status in ``UNDER_WAY``, or calls
    queued in ``pending``) whose newest ``detected`` entry in its firing log names a provoking call by one of
    ``roles``: a reply on its way to that role's own call. [] when the state can't be read."""
    try:
        state = await env.invoke(TRIGGERS_EXT, "state")
    except Exception:
        return []
    state = state if isinstance(state, dict) else {}
    by = {}
    for e in state.get("events") or []:
        if isinstance(e, dict) and e.get("kind") == "detected" and isinstance(e.get("provoking"), dict):
            by[e.get("trigger_id")] = e["provoking"].get("role")
    return [t["id"] for t in state.get("triggers") or []
            if isinstance(t, dict) and isinstance(t.get("id"), str) and by.get(t["id"]) in roles
            and (t.get("waiting") is True or t.get("status") in UNDER_WAY or t.get("pending"))]


def _wake_hold_spec(value: Any) -> Optional[dict]:
    """``wake_hold`` as the hook runs it, None when unset; ValueError for one it can't run with."""
    if value is None:
        return None
    if not isinstance(value, dict) or set(value) - WAKE_HOLD_KEYS:
        raise ValueError(f"milestone-gates wake_hold must be an object of {sorted(WAKE_HOLD_KEYS)}")
    roles, wait, holds = value.get("roles"), value.get("max_wait_s"), value.get("max_holds", 1)
    if not isinstance(roles, list) or not roles or not all(isinstance(r, str) and r for r in roles):
        raise ValueError("milestone-gates wake_hold.roles must be a non-empty list of roles")
    if isinstance(wait, bool) or not isinstance(wait, (int, float)) or wait <= 0:
        raise ValueError("milestone-gates wake_hold.max_wait_s must be a number of seconds above 0")
    if isinstance(holds, bool) or not isinstance(holds, int) or holds < 1:
        raise ValueError("milestone-gates wake_hold.max_holds must be a whole number of at least 1")
    return {"roles": roles, "max_wait_s": float(wait), "max_holds": holds}


async def _after_answer(turn, spec, env, state, record, answer, expected):
    """Record the sim's answer, follow it to a later milestone if it opened one its position allows
    (``_sim_position``), name the later ones it carried but couldn't open (``ambiguous_line``), and end if it has
    gone idle."""
    message = _answer_text(answer)
    record["sim_message"] = message[:300]
    if len(message) > 300:  # v9: the whole message, for the trajectory judge's log (sim_message stays as it was)
        record["user_message"] = message
    moved, skipped, ambiguous = await _sim_position(turn, spec, env, state, message, expected)
    # v3 (warn only, user decision 2026-12-12): the sim ending the chat before the wrap-up, or not sending the line a
    # note just gave it, is recorded on the run for the run audit; the hook never rewrites or replaces its message
    warnings = []
    ended = isinstance(answer, dict) and (answer.get("end_after") == "user_done"
                                          or answer.get("end") in ("user_done", "user_no_reply"))
    if ended and not record.get("wrap_up"):
        warnings.append("ended_early")
    gave = record.get("next_index") if record.get("decision") in ("passed", "gave_up") and not record.get("wrap_up") else None
    if gave is not None and moved == gave and not _carries(message, spec["milestones"][gave].get("line")):
        warnings.append("line_not_sent")
    if warnings:
        record["sim_warnings"] = warnings
    if moved > expected:
        record.update(followed_sim=spec["milestones"][moved]["id"], next_index=moved, wrap_up=False,
                      baselines=await _baselines(env, spec, spec["milestones"][moved]))
        if skipped:
            record["skipped"] = (record.get("skipped") or []) + skipped
    if ambiguous:
        record["ambiguous_line"] = ambiguous
    idle = spec["idle_end"]
    # v3: a message carrying the open milestone's line or one of its nudges is what the hook asked for, never idle
    # (a gate nudged twice got the same nudge twice, and idle_end 2 ended the run on it)
    open_m = spec["milestones"][moved]
    asked = _carries(message, open_m.get("line")) or any(_carries(message, g["nudge"]) for g in open_m["gates"])
    if idle >= 2 and message.strip() and not asked:
        before = [r.get("sim_message") for r in turn.records() if "sim_message" in r][-(idle - 1):]
        if len(before) == idle - 1 and all(_same(b, message) for b in before):
            # A hook that asked returns the answer, so the agent gets this message and the next turn ends.
            record["idle"] = True
    turn.record(record)
    return answer


# ---- state ---------------------------------------------------------------------------------------------------------

def _state(records: list[dict]) -> dict:
    """Where the conversation is, from this hook's own records: the open milestone, nudges spent on it (in all, by
    gate in ``gate_nudges``, and its ``holds``), the no_new
    baselines taken when it opened, the turn its line first reached the agent (``since``), and whether the wrap-up
    has gone out."""
    index, nudges, baselines, finished, idle, since = 0, 0, {}, False, False, 1
    gate_nudges, holds = {}, 0
    for r in records:
        idle = bool(r.get("idle"))
        if r.get("next_index") is not None:  # passed, let go, or followed the sim to a later milestone
            index, nudges, baselines = r["next_index"], 0, r.get("baselines") or {}
            gate_nudges, holds = {}, 0
            finished = r.get("wrap_up", False)
            if not finished:  # the wrap-up keeps the last milestone's turns as the step a final check reads
                since = int(r.get("turn", 0)) + 1  # its line goes to the agent in the next turn
        elif r.get("decision") in ("nudge", "hold"):
            nudges = r["nudges"]
            gate_nudges, holds = dict(r.get("gate_nudges") or gate_nudges), int(r.get("holds", holds))
    return {"index": index, "nudges": nudges, "gate_nudges": gate_nudges, "holds": holds, "baselines": baselines,
            "finished": finished, "idle": idle,
            "since": since}


def _gate_type(check: dict) -> str:
    """A gate's type when the spec doesn't give one, from how it's checked: format (code over text), action (tool
    state), content (a judge). A spec's ``type`` wins: a trajectory judge can check an action."""
    if "judge" in check or "trajectory_judge" in check:
        return "content"
    return "format" if "format" in check else "action"


def _summary(spec: dict, records: list[dict]) -> dict:
    """Where the conversation got to, from this hook's records, for whoever grades it (Turn.summarize): each
    milestone's status (not_reached, open, passed, skipped (done before it opened), gave_up (let go after max_nudges),
    undone (done, then found broken by the check after the wrap-up),
    passed_over (the user sim moved past it), derailed (a blocking one that never passed, which ended the run)), the
    turn it opened and closed, nudges spent, and each gate's last verdict and type; then the furthest milestone
    reached, how many were done, and the end reason once the hook ended the conversation. With revisions, each
    milestone's row holds its revisions' rows and rolls them up (``_rollup``). ``sim_warnings`` (only when there are
    any) lists the turns where the sim ended the chat before the wrap-up or didn't send the line a note gave it."""
    if not spec["enabled"]:
        return {"enabled": False}
    milestones = spec["milestones"]
    # By milestone entry and gate: a revision may override a gate with another check, and each row shows its own.
    types = {(m["id"], g["id"]): g.get("type") or _gate_type(g["check"]) for m in milestones for g in m["gates"]}
    rows = [{"id": m["id"], "status": "not_reached", "opened_turn": None, "closed_turn": None, "nudges": 0,
             "gates": {}} for m in milestones]
    rows[0].update(status="open", opened_turn=1)
    by_id = {r["id"]: r for r in rows}
    end = None

    def verdicts(row, gates):
        row["gates"].update({g["id"]: {"passed": g["passed"], "type": types.get((row["id"], g["id"]))}
                             for g in gates})

    for r in records:
        turn, row = r.get("turn"), by_id.get(r.get("milestone"))
        if row is not None:
            verdicts(row, r.get("gates") or [])
            decision = r.get("decision")
            if decision in ("nudge", "hold"):
                row["nudges"] = r.get("nudges", row["nudges"])
                row["gate_nudges"] = dict(r.get("gate_nudges") or row.get("gate_nudges") or {})
            elif decision in ("passed", "gave_up"):
                row.update(status=decision, closed_turn=turn)
            elif decision == "last_turn" and r.get("passed"):  # done on the final turn, with nothing left to ask
                row.update(status="passed", closed_turn=turn)
            elif decision == "end" and r.get("end", "").startswith("gate_never_passed"):
                row.update(status="derailed", closed_turn=turn, nudges=r.get("nudges", row["nudges"]))
                if r.get("gate_nudges") is not None:
                    row["gate_nudges"] = dict(r["gate_nudges"])
        for s in r.get("skipped") or []:
            verdicts(by_id[s["milestone"]], s["gates"])
            by_id[s["milestone"]].update(status="skipped", opened_turn=turn, closed_turn=turn)
        nxt = r.get("next_index")
        if nxt is not None and not r.get("wrap_up"):
            if r.get("followed_sim"):  # the sim opened a later milestone itself: those before it are passed over
                for skipped_over in rows[:nxt]:
                    if skipped_over["status"] in ("open", "not_reached"):
                        skipped_over.update(status="passed_over", closed_turn=turn)
            if rows[nxt]["status"] == "not_reached":
                rows[nxt].update(status="open", opened_turn=turn + 1)
        if r.get("decision") == "done":
            end = "milestones_done"
            final = r.get("gates") or []
            if row is not None and final:
                if all(g["passed"] for g in final) and row["status"] not in ("passed", "skipped"):
                    row.update(status="passed", closed_turn=turn)  # done in the end, after the wrap-up
                elif any(g["passed"] is False for g in final) and row["status"] in ("passed", "skipped"):
                    row.update(status="undone", closed_turn=turn)  # done before, broken while answering the wrap-up
            # An earlier milestone's latest revision, checked on its state gates only: those passing don't prove a
            # revision let go is done, so the check can only find one broken.
            for f in r.get("final_checks") or []:
                earlier = by_id.get(f["milestone"])
                if earlier is None:
                    continue
                verdicts(earlier, f["gates"])
                if any(g["passed"] is False for g in f["gates"]) and earlier["status"] in ("passed", "skipped"):
                    earlier.update(status="undone", closed_turn=turn)
        elif r.get("decision") == "end":
            end = r.get("end")
    for m, row in zip(milestones, rows):
        for gid in [g["id"] for g in m["gates"] if g.get("carried")]:
            if gid in row["gates"]:
                row["gates"][gid]["carried"] = True
    groups: dict[str, list[dict]] = {}
    for m, row in zip(milestones, rows):
        groups.setdefault(m["group"], []).append(row)
    # v3: the sim's warnings (ended_early, line_not_sent) by turn, only when there are any
    warned = [{"turn": r.get("turn"), "milestone": r.get("milestone"), "warnings": r["sim_warnings"]}
              for r in records if r.get("sim_warnings")]
    extra = {"sim_warnings": warned} if warned else {}
    if all(len(revs) == 1 for revs in groups.values()):  # no revisions: one row per milestone, as always
        reached = [row["id"] for row in rows if row["status"] != "not_reached"]
        return {"enabled": True, "reached": reached[-1] if reached else None,
                "done": sum(row["status"] in DONE for row in rows), "total": len(rows),
                "end": end, "milestones": rows, **extra}
    out = [revs[0] if len(revs) == 1 else _rollup(head, revs) for head, revs in groups.items()]
    reached = [row for row in out if row["status"] != "not_reached"]
    return {"enabled": True, "reached": reached[-1]["id"] if reached else None,
            "reached_revision": (reached[-1].get("reached_revision", reached[-1]["id"]) if reached else None),
            "done": sum(row["status"] in DONE for row in out), "total": len(out),
            "revisions_done": sum(row["status"] in DONE for row in rows), "revisions_total": len(rows),
            "end": end, "milestones": out, **extra}


def _rollup(head: str, revs: list[dict]) -> dict:
    """A milestone with revisions: its revisions' rows (numbered from 1, the milestone as first written), under the
    status of the furthest one reached, as that's the work the user last asked for."""
    for k, rev in enumerate(revs, 1):
        rev["revision"] = k
    reached = [rev for rev in revs if rev["status"] != "not_reached"]
    top = reached[-1] if reached else None
    return {"id": head, "status": top["status"] if top else "not_reached",
            "opened_turn": reached[0]["opened_turn"] if reached else None,
            "closed_turn": top["closed_turn"] if top else None, "nudges": sum(rev["nudges"] for rev in revs),
            "reached_revision": top["id"] if top else None, "revisions_done": sum(rev["status"] in DONE for rev in revs),
            "revisions": revs}


async def _skips(turn, spec, env, state, nxt, stop=None) -> tuple[int, list[dict]]:
    """From milestone ``nxt`` on (and before ``stop``, when given), the ones the agent has already done: every gate
    passes now, at least one of them checks something the agent made (a no_new gate alone, its baselines taken now,
    proves nothing), and the milestone may be skipped (``skip_if_done``, never type ``correct``, whose line is always
    sent). Returns the first milestone not skipped and what each skipped one's gates found."""
    milestones, skipped = spec["milestones"], []
    while nxt < (len(milestones) if stop is None else stop):
        m = milestones[nxt]
        if not m["skip_if_done"] or m["type"] == "correct":
            break
        gates = await _run_gates(turn, spec, env, m, {**state, "baselines": await _baselines(env, spec, m)})
        made = [g for g in m["gates"] if not set(g["check"]) & {"no_new", "no_removed", "trajectory"}]
        if not made or not all(r["passed"] is True for r in gates):
            break
        skipped.append({"milestone": m["id"], "gates": gates})
        nxt += 1
    return nxt, skipped


async def _advance(turn, spec, env, state, entry, how):
    """The open milestone is passed or let go: open the next one the agent hasn't already done (taking its no_new
    baselines now, before the agent works on it), or send the wrap-up after the last."""
    milestones = spec["milestones"]
    # v3: no step ids in what the sim reads (it mustn't mention steps); the records keep them
    head = "That step isn't done, but let it go." if how == "gave_up" else "That step is done."
    nxt, skipped = await _skips(turn, spec, env, state, state["index"] + 1)
    if skipped:
        head += (" The next step is already done too, so skip its line." if len(skipped) == 1 else
                 f" The next {len(skipped)} steps are already done too, so skip their lines.")
    if nxt < len(milestones):
        baselines = await _baselines(env, spec, milestones[nxt])
        # every milestone after the first has a line (_spec refuses one without)
        note = ADVANCE_NOTE.format(head=head, line=milestones[nxt]["line"].strip()) + _step_rule(milestones[nxt])
        record = {**entry, "decision": how, "next_index": nxt, "baselines": baselines, "note": note}
    else:
        let_go = how == "gave_up" or any(r.get("decision") == "gave_up" for r in turn.records())
        final = spec["final_note_gave_up"] if let_go else spec["final_note"]
        note = (f"{head} " if how == "gave_up" or skipped else "") + final
        # The final check after the wrap-up reads the last milestone: the open one, or the last one skipped as done
        # (its baselines taken now, as the skip took them).
        last = len(milestones) - 1 if skipped else state["index"]
        baselines = state["baselines"] if last == state["index"] else await _baselines(env, spec, milestones[last])
        record = {**entry, "decision": how, "next_index": last, "wrap_up": True, "note": note,
                  "baselines": baselines}
    if skipped:
        record["skipped"] = skipped
    answer = await turn.ask_user(note=note)
    return await _after_answer(turn, spec, env, state, record, answer, record["next_index"])


def _step_rule(m: dict) -> str:
    """The milestone's own instruction to the sim (``sim_note``), added to every note about it; "" when it has none."""
    rule = (m.get("sim_note") or "").strip()
    return STEP_RULE.format(rule=rule) if rule else ""


def _sim_field(turn, name) -> Any:
    """The peer sim's own field for this turn (prompt_agent records extra JSON fields), or None."""
    outputs = (turn.metadata.get("usersim_turn_outputs") or {})
    step_id = getattr(turn, "step_id", None)  # turn numbers restart in each prompt_agent step
    for entries in ([outputs.get(step_id) or []] if step_id is not None else outputs.values()):
        for e in entries:
            if e.get("turn") == turn.number and name in (e.get("fields") or {}):
                value = e["fields"][name]
                return bool(value) if name == "nudged" else value
    return None


def _answer_text(answer: Any) -> str:
    if not isinstance(answer, dict):
        return ""
    return "\n".join(p.get("text", "") for p in answer.get("message") or [] if isinstance(p, dict))


def _norm(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", (text or "").lower()).strip()


def _same(a: Optional[str], b: str) -> bool:
    return a is not None and _norm(a) == _norm(b[:300])


def _carries(message: str, text: Optional[str]) -> bool:
    """Whether the sim's message carries a text, as the hook has always matched a line: the text's first 120 normalized
    characters are in the normalized message. A text with no letter or digit carries nothing."""
    said = _norm(text)[:120]
    return bool(said) and said in _norm(message)


async def _sim_position(turn, spec, env, state, message, expected) -> tuple[int, list[dict], list[str]]:
    """Where the sim's answer leaves the conversation, from ``expected``, the milestone open when it answered (the one
    the hook kept, or the one its note just opened). Text is evidence that the sim sent a line, never a cursor:
    - it carries the open milestone's ``line`` or one of its gates' nudges: the open milestone stays open;
    - else, of the later milestones whose ``line`` it carries (or, with no line carried at all, the one its
      ``milestone`` field names), the first opens when it is the next milestone, or when every milestone between would
      be skipped as done now (``_skips``, which reports what their gates found);
    - else the open milestone stays open, and the later milestones it carried are ambiguous.
    An earlier milestone's line moves nothing. Returns (the open milestone after the answer, the milestones skipped on
    the way there, the ids of the ambiguous ones)."""
    milestones = spec["milestones"]
    ids = [m["id"] for m in milestones]
    hits = [i for i, m in enumerate(milestones) if _carries(message, m.get("line"))]
    field = None if hits else _sim_field(turn, "milestone")
    if isinstance(field, str) and field in ids:
        hits = [ids.index(field)]
    own = milestones[expected]
    if expected in hits or any(_carries(message, g["nudge"]) for g in own["gates"]):
        return expected, [], []
    later = [i for i in hits if i > expected]
    if not later:
        return expected, [], []
    reached, skipped = await _skips(turn, spec, env, state, expected + 1, stop=later[0])
    if reached == later[0]:
        return later[0], skipped, []
    return expected, [], [ids[i] for i in later]


# ---- gates ---------------------------------------------------------------------------------------------------------

async def _run_gates(turn, spec, env, m, state) -> list[dict]:
    """Every tool, format and no_new gate; the judge gates only when all of those pass (they cost a model call)."""
    artifacts: dict[str, Optional[str]] = {}
    out = []
    for g in m["gates"]:
        if _costly(g["check"]):
            continue
        out.append(await _gate(turn, spec, env, m, state, g, artifacts))
    cheap_ok = all(r["passed"] for r in out)
    for g in m["gates"]:
        if not _costly(g["check"]):
            continue
        if cheap_ok:
            out.append(await _gate(turn, spec, env, m, state, g, artifacts))
        else:
            out.append({"id": g["id"], "passed": None, "why": "not run: an earlier gate failed", "nudge": g["nudge"],
                        **({"type": g["type"]} if g.get("type") else {})})
    order = {g["id"]: i for i, g in enumerate(m["gates"])}
    return sorted(out, key=lambda r: order[r["id"]])


def _state_check(check: dict) -> bool:
    """A gate on the state the agent left, which still means something after its milestone closed: not a no_new or
    no_removed (nothing added or removed while the milestone was open) or a trajectory check (what the agent did)."""
    return not set(check) & {"no_new", "no_removed", "trajectory_judge", "trajectory"}


def _latest_revisions(spec: dict) -> list[dict]:
    """Each milestone's last revision (a milestone without revisions is its own), in order."""
    last: dict[str, dict] = {}
    for m in spec["milestones"]:
        last[m["group"]] = m
    return list(last.values())


def _costly(check: dict) -> bool:
    """A gate that costs a model call: run only when every other gate passes."""
    return "judge" in check or "trajectory_judge" in check


async def _gate(turn, spec, env, m, state, g, artifacts) -> dict:
    check, error = g["check"], None
    try:
        if "trajectory_judge" in check:
            passed, why = await _trajectory_gate(turn, spec, state, check["trajectory_judge"])
        elif "call" in check:
            passed, why = _expect(await _call(env, spec, check["call"]), check["expect"])
        elif "no_new" in check:
            passed, why = await _no_new(env, spec, m, state, check["no_new"], g["id"])
        elif "no_removed" in check:
            passed, why = await _no_new(env, spec, m, state, check["no_removed"], g["id"], removed=True)
        elif "trajectory" in check:
            passed, why = await _trajectory_check(turn, spec, state, check["trajectory"])
        else:
            text = await _artifact(env, spec, m, check["artifact"], artifacts)
            if text is None:
                passed, why = False, f"artifact {check['artifact']!r} not found"
            elif check.get("expect") == "exists":
                passed, why = True, "found"
            elif "format" in check:
                passed, why = _format(text, check["format"])
            else:
                passed, why = await _judge(spec, check["judge"], text)
    except Uncheckable as e:  # v5: the lookup can't see what the gate means; never a nudge on it
        passed, why = None, f"unknown: {e}"
    except Exception as e:  # noqa: BLE001 - a gate that can't be checked counts as failed, and says why
        passed, why = False, f"error: {type(e).__name__}: {str(e)[:200]}"
        error = e.cause if isinstance(e, ToolError) else None
    return {"id": g["id"], "passed": passed, "why": why, "nudge": g["nudge"],
            **({"type": g["type"]} if g.get("type") else {}),  # format, action or content, when the spec says
            **({"error": error} if error else {})}


class Uncheckable(RuntimeError):
    """v5: the gate's own lookup can't match anything the tool returns (a ``where`` field no result has): unknown."""


class ToolError(RuntimeError):
    """A tool refused the call (``_refusal``): ``cause`` is {tool, code, message}. Its text leads with the code, so a
    reader of the gate's ``why`` sees it too."""

    def __init__(self, cause: dict, text: str):
        super().__init__(f"tool error: {cause['code']}: {text[:200]}" if cause["code"] else f"tool error: {text[:200]}")
        self.cause = cause


async def _tool(env, spec, tool, args) -> Any:
    """The tool's response to the call; a refusal (``_refusal``) raises ToolError instead."""
    try:
        resp = await env.call_tool(tool, args, spec["role"])
    except Exception as e:  # noqa: BLE001
        if _connection_error(e):  # v9: the env couldn't be reached; the gate can't be checked, it must not fail
            raise Uncheckable(f"the env couldn't be reached for {tool}: {type(e).__name__}: {str(e)[:200]}") from e
        raise
    cause = _refusal(spec, tool, resp)
    if cause is not None:
        raise ToolError(cause, _text(resp))
    return resp


_CONNECTION_ERRORS = {"ConnectError", "ConnectTimeout", "NetworkError", "ConnectionError"}


def _connection_error(e: BaseException) -> bool:
    """v9: a failure to reach the env at all (httpx's or httpcore's connect and network errors, Python's
    ConnectionError), as opposed to the tool answering with an error."""
    return any(c.__name__ in _CONNECTION_ERRORS for c in type(e).__mro__)


def _refusal(spec, tool, resp) -> Optional[dict]:
    """The tool's refusal as {tool, code, message}, or None: the response's ``isError``, or a JSON body one of the
    tool's own ``tool_errors`` matches, whose fields give the code and message (else no code, and the tool's text)."""
    body = _result(resp)
    shape = next((s for s in spec["tool_errors"].get(tool) or [] if _matches(body, s["when"])), None)
    if shape is None and not (isinstance(resp, dict) and resp.get("isError")):
        return None
    code = _dig(body, shape["code"]) if shape else None
    message = _dig(body, shape["message"]) if shape and shape.get("message") else None
    return {"tool": tool,
            "code": str(code) if isinstance(code, (str, int)) and not isinstance(code, bool) and str(code) else None,
            "message": (message if isinstance(message, str) and message else _text(resp))[:200]}


def _matches(body: Any, when: dict) -> bool:
    """Whether a JSON body holds each ``when`` path's value exactly: of the same type, so 0 is not false."""
    return isinstance(body, dict) and all(type(got := _dig(body, k)) is type(v) and got == v for k, v in when.items())


async def _call(env, spec, call) -> Any:
    value = _result(await _tool(env, spec, call["tool"], call.get("args") or {}))
    for key in [k for k in (call.get("path") or "").split(".") if k]:
        value = value[int(key)] if isinstance(value, list) else value[key]
    where = call.get("where")
    if where:
        if isinstance(value, list) and value:
            absent = [k for k in where if all(_dig(item, k) is None for item in value)]
            if absent:  # v5: a field no result has can never match; the gate can't be checked, it must not fail
                raise Uncheckable(f"where field(s) {absent} are on none of the {len(value)} results of {call['tool']}")
        value = [item for item in value if all(_where_match(_dig(item, k), v) for k, v in where.items())]
        plain = {k: v for k, v in where.items() if isinstance(v, str)}  # only plain text can match exactly
        exact = [item for item in value if all(_where_exact(_dig(item, k), v) for k, v in plain.items())] if plain else []
        value = exact or value  # v9: an exact match, when there is one, wins over names that only contain the text
    if call.get("number"):  # a count the tool reports (the first item's field), not the length of a list
        item = value[0] if isinstance(value, list) and value else value
        value = int(_dig(item, call["number"]) or 0) if isinstance(item, dict) else 0
    return value


def _where_match(got: Any, want: Any) -> bool:
    """A ``where`` value against an item's field: the text anywhere in it, ignoring case. v9: {"contains": text} is the
    same match (before, that form was compared as its own text and never matched anything)."""
    if isinstance(want, dict) and set(want) == {"contains"}:
        want = want["contains"]
    return got is not None and str(want).lower() in str(got).lower()


def _where_exact(got: Any, want: Any) -> bool:
    """v9: plain text equal to the whole field, ignoring case and surrounding spaces. Only plain-text filters are
    compared this way; a {"contains": text} filter in the same ``where`` still keeps every item that contains it."""
    return isinstance(want, str) and got is not None and str(got).strip().lower() == want.strip().lower()


def _size(value: Any) -> int:
    if isinstance(value, bool):
        return int(value)
    if isinstance(value, (int, float)):
        return int(value)
    return len(value) if isinstance(value, list) else (1 if value else 0)


def _result(resp: dict) -> Any:
    """A /step call_tool response's content as JSON when it is JSON, else its text."""
    text = _text(resp)
    try:
        return json.loads(text)
    except ValueError:
        return text


def _text(resp: Any) -> str:
    if isinstance(resp, dict) and isinstance(resp.get("content"), list):
        return "\n".join(c.get("text", "") for c in resp["content"] if isinstance(c, dict))
    return resp if isinstance(resp, str) else json.dumps(resp)


def _dig(item: Any, dotted: str) -> Any:
    for key in dotted.split("."):
        item = item.get(key) if isinstance(item, dict) else None
    return item


def _expect(value: Any, expect: Any) -> tuple[bool, str]:
    if expect == "exists":
        ok = bool(value)
        return ok, "found" if ok else "nothing found"
    if "count" in expect:
        n = _size(value)
        c = expect["count"]
        ok = (c.get("eq") is None or n == c["eq"]) and (c.get("min") is None or n >= c["min"]) and \
            (c.get("max") is None or n <= c["max"])
        return ok, f"count {n}"
    if "contains" in expect:
        hay = value if isinstance(value, str) else json.dumps(value)
        ok = expect["contains"].lower() in hay.lower()
        return ok, ("contains " if ok else "missing ") + repr(expect["contains"])
    if "equals" in expect:
        ok = value == expect["equals"]
        return ok, f"value {value!r}"
    raise ValueError(f"unknown expect {expect!r}")


def _baseline_key(m: dict, gate_id: str, i: int) -> str:
    return f"{m['id']}:{gate_id}:{i}"


async def _no_new(env, spec, m, state, calls, gate_id: str, removed: bool = False) -> tuple[Optional[bool], str]:
    """Nothing added (or, with ``removed``, nothing removed) since the milestone opened. Unknown (None) when a
    baseline couldn't be read then: comparing against nothing would be a guess."""
    changed, missing = [], []
    for i, call in enumerate(calls):
        base = state["baselines"].get(_baseline_key(m, gate_id, i), call.get("baseline_count"))
        if base is None:
            missing.append(call["tool"])
            continue
        n = _size(await _call(env, spec, call))
        if removed and n < base:
            changed.append(f"{call['tool']} -{base - n}")
        elif not removed and n > base:
            changed.append(f"{call['tool']} +{n - base}")
    if changed:  # a failure another call found stands, whatever couldn't be compared
        return False, ("removed: " if removed else "new: ") + ", ".join(changed)
    if missing:
        return None, f"unknown: no baseline for {', '.join(missing)} (it couldn't be read when {m['id']} opened)"
    return True, "nothing removed" if removed else "nothing new"


async def _baselines(env, spec, m) -> dict:
    """Each no_new and no_removed call's count when ``m`` opens, keyed by gate and call. A read that fails leaves its
    baseline missing (its gate is then unknown), rather than failing the step over a temporary tool error."""
    out = {}
    for g in m["gates"]:
        for i, call in enumerate(g["check"].get("no_new") or g["check"].get("no_removed") or []):
            try:
                out[_baseline_key(m, g["id"], i)] = _size(await _call(env, spec, call))
            except Exception:  # noqa: BLE001 - a missing baseline makes only this gate unknown
                continue
    return out


async def _artifact(env, spec, m, name, cache) -> Optional[str]:
    if name in cache:
        return cache[name]
    a = m["artifacts"][name]
    found = await _call(env, spec, a["find"])
    items = found if isinstance(found, list) else ([found] if found else [])
    if not items:
        cache[name] = None
        return None
    item = items[-1] if a["find"].get("pick", "last") == "last" else items[0]
    if a.get("read"):
        args = {k: (v.format(**item) if isinstance(v, str) and isinstance(item, dict) else v)
                for k, v in (a["read"].get("args") or {}).items()}
        text = _text(await _read(env, spec, a["read"]["tool"], args))
        if a["read"].get("extract") == "mime-message":
            text = _mime_text(text)
    elif a.get("field") and isinstance(item, dict):  # one field of the item, as its text (a draft's body)
        value = _dig(item, a["field"])
        text = None if value is None else (value if isinstance(value, str) else json.dumps(value, indent=1))
    else:
        text = item if isinstance(item, str) else json.dumps(item, indent=1)
    cache[name] = text
    return text


ARTIFACT_READ_WAITS = (2, 5)  # v9: seconds between tries of an artifact read that errors


async def _read(env, spec, tool, args) -> Any:
    """v9: an artifact's read, tried again when it errors (2 more tries); still erroring, the gate is unknown
    (``Uncheckable``), never a fail or a nudge."""
    for wait in ARTIFACT_READ_WAITS + (None,):
        try:
            return await _tool(env, spec, tool, args)
        except Exception as e:  # noqa: BLE001
            if wait is None:
                raise Uncheckable(f"the artifact read {tool} errored {len(ARTIFACT_READ_WAITS) + 1} times: "
                                  f"{type(e).__name__}: {str(e)[:200]}") from e
            await asyncio.sleep(wait)


def _mime_text(raw: str) -> str:
    """A message as JSON, read by its MIME structure as a person reads it: subject, recipients, thread, then the
    plain-text body. The message's ``payload`` is its root MIME part, {mimeType, headers: [{name, value}], body: {data},
    parts: [part, ...]}, ``data`` base64url; the body is the first text/plain part's, else text/html's with the tags
    dropped, else the message's ``snippet``, and ``threadId`` names its thread. A read whose ``payload`` is no MIME part
    (an object with a ``mimeType`` or ``headers``) is not a message: it raises, so it is never read as an empty one."""
    import base64
    try:
        msg = json.loads(raw)
    except ValueError:
        msg = None
    payload = msg.get("payload") if isinstance(msg, dict) else None
    if not (isinstance(payload, dict) and (isinstance(payload.get("mimeType"), str)
                                           or isinstance(payload.get("headers"), list))):
        raise ValueError(f"not a mime-message: {raw[:200]}")
    headers = {h.get("name", "").lower(): h.get("value", "") for h in payload.get("headers") or []}

    def parts(p):
        yield p
        for c in p.get("parts") or []:
            yield from parts(c)

    def decode(p):
        data = (p.get("body") or {}).get("data") or ""
        return base64.urlsafe_b64decode(data + "=" * (-len(data) % 4)).decode("utf-8", "replace") if data else ""

    every = list(parts(payload))
    body = next((decode(p) for p in every if p.get("mimeType") == "text/plain" and decode(p)), "")
    if not body:
        html = next((decode(p) for p in every if p.get("mimeType") == "text/html" and decode(p)), "")
        body = re.sub(r"<[^>]+>", " ", html)
    head = [f"Subject: {headers.get('subject', '')}", f"To: {headers.get('to', '')}",
            f"Cc: {headers.get('cc', '')}", f"Thread: {msg.get('threadId', '')}"]
    return "\n".join(head) + "\n\n" + (body.strip() or msg.get("snippet", ""))


_HEADER = re.compile(r"^(Subject|To|Cc|Thread): ")
_LIST_ITEM = re.compile(r"^\s*([-*\u2022]|\d+[.)])\s")


def _body(text: str) -> str:
    """The text a reader counts: without the header block ``extract: "mime-message"`` puts first."""
    blocks = re.split(r"\n\s*\n", text.strip(), maxsplit=1)
    if len(blocks) == 2 and all(_HEADER.match(line) for line in blocks[0].splitlines() if line.strip()):
        return blocks[1]
    return text


def _paragraphs(text: str) -> list[str]:
    """Paragraphs as a reader counts them: a greeting or sign-off line ("Dana,", "Thanks, Fred") isn't one, and a
    list continues the paragraph before it."""
    out: list[str] = []
    for block in re.split(r"\n\s*\n", text.strip()):
        lines = [line for line in block.splitlines() if line.strip()]
        if not lines:
            continue
        if len(lines) <= 2 and sum(len(line.split()) for line in lines) <= 4 and lines[-1].rstrip()[-1:] not in ".!?:":
            continue  # a greeting or sign-off; a short sentence, or a line ending in ":" leading into a list, counts
        if out and all(_LIST_ITEM.match(line) for line in lines):
            out[-1] += "\n" + block
            continue
        out.append(block)
    return out


def _format(text: str, fmt: dict) -> tuple[bool, str]:
    problems = []
    body = _body(text)  # counts are of the body; contains_* also see the header block (the thread id is there)
    paragraphs = _paragraphs(body)
    sentences = [s for s in re.split(r"(?<=[.!?])\s+", body.strip()) if s.strip()]
    if fmt.get("max_paragraphs") is not None and len(paragraphs) > fmt["max_paragraphs"]:
        problems.append(f"{len(paragraphs)} paragraphs > {fmt['max_paragraphs']}")
    if fmt.get("max_sentences") is not None and len(sentences) > fmt["max_sentences"]:
        problems.append(f"{len(sentences)} sentences > {fmt['max_sentences']}")
    low = text.lower()
    problems += [f"missing {t!r}" for t in fmt.get("contains_all") or [] if t.lower() not in low]
    problems += [f"has {t!r}" for t in fmt.get("contains_none") or [] if t.lower() in low]
    return (not problems), ("format ok" if not problems else "; ".join(problems))


async def _judge(spec, statement: str, text: str, *, model: Optional[str] = None, system: str = JUDGE_SYSTEM,
                 max_chars: Optional[int] = 40000) -> tuple[bool, str]:
    """One judge call on ``statement`` against ``text``, cut to ``max_chars`` (an artifact's text; a trajectory gate
    sizes its own log, so passes None)."""
    import httpx
    from agent_env.config import get_config
    config = get_config()
    base = config.get_litellm_base_url().rstrip("/")
    headers = {"Authorization": f"Bearer {config.get_litellm_api_key()}", **(config.get_model_headers(base) or {})}
    # a judge that reasons gets room for its thinking on top of the 2000-token answer
    think = {"low": 4000, "medium": 16000, "high": 32000}.get(spec.get("judge_effort") or "", 0)
    body = {"model": model or spec["judge_model"], "max_tokens": 2000 + think, "response_format": JUDGE_FORMAT,
            **({"reasoning_effort": spec["judge_effort"]} if spec.get("judge_effort") else {}),
            "messages": [{"role": "system", "content": system},
                         {"role": "user", "content": f"STATEMENT: {statement}\n\nDOCUMENT:\n{text if max_chars is None else text[:max_chars]}"}]}
    problem = ""
    # 2026-12-15: a busy or briefly unreachable proxy (429, 5xx, a DNS or connect error, a timeout) is waited out with
    # growing pauses (up to 9 tries over about 6 minutes) instead of leaving the gate unknown; any other error gets the
    # one retry it always had. Then the gate is unknown, never a fail.
    waits = (5, 10, 20, 30, 45, 60, 90, 120)
    other = 0
    for k in range(len(waits) + 1):
        try:
            async with httpx.AsyncClient() as client:
                r = await client.post(f"{base}/chat/completions", json=body, headers=headers, timeout=120)
            r.raise_for_status()
            return _judge_answer(r.json()["choices"][0]["message"]["content"])
        except Exception as e:  # noqa: BLE001
            problem = f"{type(e).__name__}: {str(e)[:150]}"
            status = getattr(getattr(e, "response", None), "status_code", None)
            transient = (status in (408, 409, 425, 429) or (status is not None and status >= 500)
                         or isinstance(e, (httpx.TransportError, httpx.TimeoutException)))
            if not transient:
                other += 1
                if other >= 2:
                    break
            if k < len(waits):
                await asyncio.sleep(waits[k] if transient else 1)
    return None, f"judge unknown: {problem}"


# ---- trajectory_judge: the agent's work, read from its trajectory -------------------------------------------------

async def _trajectory_gate(turn, spec, state, statement: str) -> tuple[Optional[bool], str]:
    """The statement judged against every turn's rendered trajectory so far, the open milestone's turns (from
    ``state["since"]``) marked THIS STEP. Unknown (None) when the framework hands the hook no trajectories."""
    urls = tuple(getattr(turn, "trajectory_urls", ()) or ())
    if not urls:
        return None, "unknown: no trajectories (the framework or the agent offers none)"
    step = range(state.get("since", 1), turn.number + 1)
    missing = [n for n in step if n > len(urls) or urls[n - 1] is None]
    if missing:  # the step's own work can't be seen, so a fail would be a guess; an earlier turn's gap is only context
        return None, f"unknown: no trajectory for turn(s) {missing} of this step (the fetch failed or returned none)"
    texts = []
    users = _user_messages(turn.records())  # v9: no harness's trajectory holds the user's message
    for n, url in enumerate(urls, 1):
        if url is None:
            texts.append((n, _with_user(users.get(n), "(no trajectory for this turn)")))
            continue
        if url not in _RENDERED:
            messages = await _messages(turn, n, url)
            _RENDERED[url] = render_trajectory(messages) if messages is not None else "(empty trajectory)"
        if n in step and not _RENDERED[url].strip():
            # Work in a format this renderer doesn't read (not claude-code's stream-json) would show as nothing.
            return None, f"unknown: turn {n}'s trajectory isn't in a format this hook reads"
        texts.append((n, _with_user(users.get(n), _RENDERED[url])))
    log = _evidence(texts, step, spec["trajectory_max_chars"])
    return await _judge(spec, statement, log, model=spec["trajectory_judge_model"], system=TRAJECTORY_JUDGE_SYSTEM,
                        max_chars=None)


def _user_messages(records: list[dict]) -> dict[int, str]:
    """v9: the user side's message that started each turn, by turn: what the user side answered the hook on turn n - 1,
    as the hook recorded it. No harness's trajectory holds the user's messages, so the judge never saw what was asked.
    A turn with none (turn 1, whose prompt the hook isn't handed, or a turn after one where the hook asked nothing) gets
    none."""
    out = {}
    for r in records:
        if r.get("sim_message") and r.get("turn") is not None:
            out[int(r["turn"]) + 1] = r.get("user_message") or r["sim_message"]
    return out


def _with_user(message: Optional[str], rendered: str) -> str:
    """v9: a turn's rendered log with the user's message that started it on its first line."""
    return f"USER SAYS: {_cut(message, None)}\n{rendered}" if message else rendered


_RENDERED: dict[str, str] = {}  # rendered turns by trajectory URL, kept for the step: a turn's trajectory never changes
_MESSAGES: dict[str, Optional[list]] = {}  # each turn's messages by URL, read once for every gate that reads it


TRAJ_FETCH_WAITS = (2, 5)  # v9: seconds between tries of a turn's trajectory fetch that errors or comes back empty


async def _messages(turn, n: int, url: str) -> Optional[list]:
    if url not in _MESSAGES:
        # v9: a fetch that errors or returns nothing is tried again (2 more tries); then an error makes the gate
        # unknown (``Uncheckable``), never a fail or a nudge, and an empty result is kept as no trajectory, as before
        for wait in TRAJ_FETCH_WAITS + (None,):
            try:
                raw = await turn.read_trajectory(n)
            except Exception as e:  # noqa: BLE001
                if wait is None:
                    raise Uncheckable(f"turn {n}'s trajectory read errored {len(TRAJ_FETCH_WAITS) + 1} times: "
                                      f"{type(e).__name__}: {str(e)[:200]}") from e
                raw = None
            if raw or wait is None:
                break
            await asyncio.sleep(wait)
        _MESSAGES[url] = normalize_trajectory(raw) if raw else None
    return _MESSAGES[url]


_CODEX_TOOL_ITEMS = ("mcp_tool_call", "function_call", "command_execution", "tool_call")


# ---- v7: the other LB harnesses' trajectories, as claude-code stream-json ------------------------------------------
# Until v6 every format but claude-code's and codex's rendered as nothing, so each content gate on an opencode,
# opencode-beam, antigravity or grok-build turn was a hold ("isn't in a format this hook reads") and blocking
# milestones ended at gate_never_passed whatever the agent did. Tool names become mcp__<server>__<tool>, as claude-code
# names MCP tools, so is_write and the trajectory gates' tool rules see the bare tool name the same way.

_OPENCODE_TYPES = {"step_start", "step_finish", "tool_use", "text", "reasoning"}
_ENV_TOOL = re.compile(r"^(env\d+)_(.+)$")   # opencode's MCP names: <server>_<tool>, the server an env id


def _use(iid: str, name: str, args, content, is_error: bool = False) -> list:
    return [{"type": "assistant", "message": {"content": [{"type": "tool_use", "id": iid, "name": name, "input": args or {}}]}},
            {"type": "user", "message": {"content": [{"type": "tool_result", "tool_use_id": iid,
                                                      "content": content if content is not None else "",
                                                      "is_error": is_error}]}}]


def _say(text: str) -> list:
    return [{"type": "assistant", "message": {"content": [{"type": "text", "text": text}]}}] if text.strip() else []


def _mcp_name(server, tool: str) -> str:
    if "__" in tool:
        return tool if tool.startswith("mcp__") else f"mcp__{tool}"
    if server:
        return f"mcp__{server}__{tool}"
    m = _ENV_TOOL.match(tool)
    return f"mcp__{m.group(1)}__{m.group(2)}" if m else tool


def _other_harness(data: list) -> Optional[list]:
    """The trajectory as claude-code messages when it is one of opencode's (incl. opencode-beam), antigravity's or
    grok-build's formats; None for any other (claude-code, codex), which the caller handles as before."""
    dicts = [m for m in data if isinstance(m, dict)]
    if not dicts:
        return None
    # Recognised by their own markers; events of other types (opencode's "error", grok-build's "plan", ...) are skipped.
    # kai v2: a turn that only answers in text counts too (antigravity Text entries carry step_index, grok-build text
    # chunks carry data); in v1 such a turn rendered empty and held its milestone's gates.
    if any(m.get("type") == "ToolCall" or m.get("kind") == "tool_result"
           or (m.get("type") == "Text" and "step_index" in m) for m in dicts):
        return _from_antigravity(dicts)
    if any(m.get("type") in _OPENCODE_TYPES and isinstance(m.get("part"), dict) and "sessionID" in m for m in dicts):
        return _from_opencode(dicts)
    if any(m.get("type") in ("tool_call", "tool_call_update") and m.get("toolCallId") for m in dicts) or \
            any(m.get("type") in ("thought", "text") and isinstance(m.get("data"), str) for m in dicts):
        return _from_acp(dicts)
    return None


def _from_opencode(data: list) -> list:
    """opencode run --format json: one event per line, its ``part`` a tool call (state.input / state.output) or text."""
    out = []
    for m in data:
        part = m.get("part") or {}
        if m.get("type") == "tool_use" and part.get("tool"):
            state = part.get("state") or {}
            err = state.get("status") == "error"
            content = state.get("output") if state.get("output") is not None else state.get("error")
            out += _use(str(part.get("callID") or part.get("id") or len(out)), _mcp_name(None, part["tool"]),
                        state.get("input"), content, err)
        elif m.get("type") == "text":
            out += _say(str(part.get("text") or ""))
    return out


def _from_antigravity(data: list) -> list:
    """antigravity-cli: ToolCall entries, tool_result entries pointing back by call_ref, and Text entries."""
    results = {m.get("call_ref"): m for m in data if m.get("kind") == "tool_result"}
    out = []
    for m in data:
        if m.get("type") == "ToolCall":
            r = results.get(m.get("id")) or {}
            err = r.get("error") not in (None, "", "None")
            args = m.get("args")
            if isinstance(args, str):
                try:
                    args = json.loads(args)
                except ValueError:
                    args = {"raw": args}
            content = r.get("result") if not err else f"error: {r.get('error')}"
            out += _use(str(m.get("id") or len(out)), _mcp_name(m.get("server_name"), str(m.get("name") or "?")),
                        args, content, err)
        elif m.get("type") == "Text":
            out += _say(str(m.get("text") or ""))
    return out


def _from_acp(data: list) -> list:
    """grok-build-cli (ACP session updates): text streamed in chunks, tool_call then tool_call_update events by
    toolCallId. ``use_tool`` wraps an MCP call ({tool_name, tool_input}); the call is placed where it starts, with its
    last update's output."""
    calls, order, last = {}, [], {}
    for m in data:
        cid = m.get("toolCallId")
        if m.get("type") == "tool_call" and cid:
            calls.setdefault(cid, m)
            order.append(("call", cid))
        elif m.get("type") == "tool_call_update" and cid:
            u = last.setdefault(cid, {})
            if m.get("status"):
                u["status"] = m["status"]
            if m.get("rawOutput") is not None:
                u["raw"] = m["rawOutput"]
            texts = [c.get("content", {}).get("text", "") for c in m.get("content") or []
                     if isinstance(c, dict) and isinstance(c.get("content"), dict)]
            if any(t.strip() for t in texts):
                u["text"] = " ".join(t for t in texts if t)
        elif m.get("type") == "text" and isinstance(m.get("data"), str):
            order.append(("text", m["data"]))
    out, buf = [], []
    for kind, v in order + [("call", None)]:
        if kind == "text":
            buf.append(v)
            continue
        out += _say("".join(buf))
        buf = []
        if v is None:
            break
        c, u = calls[v], last.get(v, {})
        raw_in = c.get("rawInput") if isinstance(c.get("rawInput"), dict) else {}
        if c.get("toolName") == "use_tool" and raw_in.get("tool_name"):
            name, args = _mcp_name(None, str(raw_in["tool_name"])), raw_in.get("tool_input")
        else:
            name, args = str(c.get("toolName") or c.get("title") or "?"), raw_in
        raw = u.get("raw")
        if isinstance(raw, dict) and isinstance(raw.get("output"), dict):   # MCP: {OkayOutput} or an error key
            o = raw["output"]
            content = o.get("OkayOutput") if "OkayOutput" in o else json.dumps(o, ensure_ascii=False)
            err = "OkayOutput" not in o
        else:
            content = (raw.get("output_for_prompt") if isinstance(raw, dict) else None) or u.get("text") or ""
            err = u.get("status") == "failed"
        out += _use(v, name, args, content, err or u.get("status") == "failed")
    return out


def normalize_trajectory(raw) -> Optional[list]:
    """A turn's trajectory as claude-code stream-json messages, whatever the harness wrote: claude-code's own
    (a JSON list of messages) is kept; codex exec --json (codex-exec-json/1: a JSON list or JSONL of thread/turn/item
    events, as Astra's codex-cli harness writes) becomes one assistant tool_use plus one user tool_result per tool
    item and one assistant text per agent message, in order."""
    if isinstance(raw, (bytes, bytearray)):
        raw = raw.decode("utf-8", "replace")
    if isinstance(raw, str):
        text = raw.strip()
        try:
            data = json.loads(text)
        except ValueError:
            data = [json.loads(line) for line in text.splitlines() if line.strip().startswith("{")]
    else:
        data = raw
    if isinstance(data, dict):
        data = data.get("messages") or data.get("events") or [data]
    if not isinstance(data, list):
        return None
    other = _other_harness(data)   # v7: opencode, antigravity and grok-build trajectories
    if other is not None:
        return other
    if not any(isinstance(m, dict) and str(m.get("type") or "").startswith(("item.", "thread.", "turn.")) for m in data):
        return data   # claude-code stream-json
    out, done = [], {}
    for m in data:
        if not isinstance(m, dict) or m.get("type") != "item.completed" or not isinstance(m.get("item"), dict):
            continue
        it = m["item"]
        iid = str(it.get("id") or len(done))
        if it.get("type") in _CODEX_TOOL_ITEMS:
            args = it.get("arguments") if "arguments" in it else it.get("command")
            if isinstance(args, str):
                try:
                    args = json.loads(args)
                except ValueError:
                    args = {"raw": args}
            res = it.get("result")
            if isinstance(res, dict):
                content = res.get("content") if res.get("content") is not None else res
            else:
                content = res if res is not None else it.get("aggregated_output")
            if it.get("error"):
                content = f"error: {it['error']}" if not content else content
            name = str(it.get("tool") or it.get("name") or it.get("type"))
            out.append({"type": "assistant", "message": {"content": [{"type": "tool_use", "id": iid, "name": name, "input": args or {}}]}})
            out.append({"type": "user", "message": {"content": [{"type": "tool_result", "tool_use_id": iid,
                                                                 "content": content if content is not None else "",
                                                                 "is_error": it.get("status") in ("failed",) or bool(it.get("error"))}]}})
            done[iid] = True
        elif it.get("type") in ("agent_message", "assistant_message") and (it.get("text") or it.get("content")):
            t = it.get("text") or it.get("content")
            out.append({"type": "assistant", "message": {"content": [{"type": "text", "text": t if isinstance(t, str) else json.dumps(t)}]}})
    return out


def _opened_turn(spec: dict, records: list[dict], mid: str) -> Optional[int]:
    """The turn milestone ``mid``'s line reached the agent (the turn after the one that opened or skipped it), or
    None if it hasn't been reached."""
    index = [m["id"] for m in spec["milestones"]].index(mid)
    if index == 0:
        return 1
    for r in records:
        if (r.get("next_index") == index and not r.get("wrap_up")) or any(
                s["milestone"] == mid for s in r.get("skipped") or []):
            return int(r.get("turn", 0)) + 1
    return None


async def _trajectory_check(turn, spec, state, check: dict) -> tuple[Optional[bool], str]:
    """Code over the agent's tool calls and what it said in the turns ``scope`` names: none carries a
    ``contains_none`` text, and no call matches a ``no_call``. A breach in the turns that could be read fails it; a
    turn in scope that couldn't be read otherwise makes it unknown."""
    scope = check.get("scope", "step")
    if scope == "step":
        turns = range(state.get("since", 1), turn.number + 1)
    elif scope == "run":
        turns = range(1, turn.number + 1)
    else:
        opened = _opened_turn(spec, turn.records(), scope["before"])
        turns = range(1, (opened if opened is not None else turn.number + 1))
    urls = tuple(getattr(turn, "trajectory_urls", ()) or ())
    texts = [t.lower() for t in check.get("contains_none") or []]
    breaches, unread = [], []
    wanted = list(check.get("call") or [])   # v5: calls the agent must have made in scope (each rule at least once)
    met = [False] * len(wanted)
    for n in turns:
        url = urls[n - 1] if n <= len(urls) else None
        try:
            messages = await _messages(turn, n, url) if url is not None else None
        except Exception:  # noqa: BLE001 - a turn that can't be fetched or parsed is unread, not a breach
            messages = None
        calls, said = _work(messages if isinstance(messages, list) else [])
        if not messages or not (calls or said):  # not fetched, empty, or a format this hook doesn't read
            unread.append(n)
            continue
        for name, args in calls:
            short, values = name.split("__")[-1], [s.lower() for s in _strings(args)]
            breaches += [f"turn {n}: {short} has {t!r}" for t in texts if any(t in v for v in values)]
            for rule in check.get("no_call") or []:
                if (not rule.get("tool") or rule["tool"] in (short, name)) and \
                        (not rule.get("args_contains") or any(rule["args_contains"].lower() in v for v in values)):
                    breaches.append(f"turn {n}: called {short}({_cut(args, 120)})")
            for j, rule in enumerate(wanted):
                if (not rule.get("tool") or rule["tool"] in (short, name)) and \
                        (not rule.get("args_contains") or any(rule["args_contains"].lower() in v for v in values)):
                    met[j] = True
        for text in said:
            breaches += [f"turn {n}: said {t!r}" for t in texts if t in text.lower()]
    if breaches:
        return False, "; ".join(breaches[:5]) + (f" (+{len(breaches) - 5} more)" if len(breaches) > 5 else "")
    if wanted and not all(met) and not unread:
        return False, "no call " + ", ".join(json.dumps(r, sort_keys=True) for r, ok in zip(wanted, met) if not ok)
    if unread:
        return None, f"unknown: no readable trajectory for turn(s) {unread}"
    return True, f"clean over turn(s) {turns.start}-{turns.stop - 1}" if len(turns) else "no turns in scope"


def _strings(value: Any) -> list[str]:
    """Every text a tool call's arguments hold, nested values included, as written (not JSON-escaped)."""
    if isinstance(value, dict):
        return [s for v in value.values() for s in _strings(v)]
    if isinstance(value, list):
        return [s for v in value for s in _strings(v)]
    return [] if value is None else [value if isinstance(value, str) else json.dumps(value)]


def _work(messages: list) -> tuple[list[tuple[str, Any]], list[str]]:
    """A claude-code turn's (stream-json) tool calls, as (name, input), and the text the agent wrote."""
    calls, said = [], []
    for m in messages:
        if not isinstance(m, dict) or m.get("type") != "assistant":
            continue
        for block in (m.get("message") or {}).get("content") or []:
            if isinstance(block, dict) and block.get("type") == "tool_use":
                calls.append((block.get("name", "?"), block.get("input")))
            elif isinstance(block, dict) and block.get("type") == "text" and block.get("text"):
                said.append(block["text"])
    return calls, said


SHORTENED = ("(This log was shortened to fit: the reads of {what} are left out; every write, with its full arguments, "
             "and everything the assistant said are kept.)")


def _writes_only(text: str) -> str:
    """A rendered turn without its reads (a ``read ...`` line and its ``  -> ...`` result): its writes and what the
    agent said, which are what a gate about the agent's work judges."""
    out, skip = [], False
    for line in text.split("\n"):
        if line.startswith("read "):
            skip = True
            continue
        if skip and line.startswith("  -> "):
            continue
        skip = False
        out.append(line)
    return "\n".join(out)


def _evidence(texts: list[tuple[int, str]], step: range, max_chars: int) -> str:
    """The turns' logs, step turns marked; past ``max_chars``, the oldest turns before the step are cut first, then
    (v4) the reads are dropped, from the turns before the step and then from the step's own, before anything of the
    step is cut: a long first turn (thousands of reads) used to lose its start, writes included, so the judge saw only
    the step's last edits and said the deliverable was "built earlier". The log says when it was shortened."""
    def blocks_of(items):
        return [(n, f"===== Turn {n}{' (THIS STEP)' if n in step else ''} =====\n{t}") for n, t in items]

    def size(bs):
        return sum(len(b) + 2 for _, b in bs)

    items = list(texts)
    blocks = blocks_of(items)
    while size(blocks) > max_chars and blocks and blocks[0][0] not in step:
        blocks.pop(0)
        items.pop(0)
    note = ""
    if size(blocks) > max_chars:
        items = [(n, _writes_only(t)) for n, t in items]
        blocks = blocks_of(items)
        note = SHORTENED.format(what="every turn") + "\n\n"
    out = note + "\n\n".join(b for _, b in blocks)
    return out if len(out) <= max_chars else out[-max_chars:]


# Writes in full (they are what a gate judges). trajectory_max_chars bounds it all.
# v9: the agent's text is never cut, and each read is cut at 20,000 (they were cut at 160 and 1,500, which hid the
# sheets, docs and answers the gates judge); the trimming in _evidence under trajectory_max_chars is unchanged.
TRAJ_WRITE_CHARS, TRAJ_READ_CHARS, TRAJ_TEXT_CHARS = None, 20000, None
_WRITE_VERBS = re.compile(r"(create|update|add|send|reply|post|comment|delete|remove|trash|write|batch|append|set_|"
                          r"share|move|rename|edit|insert|archive|label|assign|draft|upload|invite|cancel|close)", re.I)
_READ_VERBS = re.compile(r"^(\w+_)?(get|list|search|read|find|query|fetch|view|describe|lookup|download|export|count)"
                         r"(_|$)", re.I)


def is_write(tool: str) -> bool:
    """A call that changes something: a write verb in its name, which doesn't start (after the app prefix) with a
    read verb, so notes_get_comments and board_get_items_batch are reads."""
    name = tool.split("__")[-1]
    return not _READ_VERBS.match(name) and bool(_WRITE_VERBS.search(name))


def _cut(value, limit: Optional[int]) -> str:
    text = value if isinstance(value, str) else json.dumps(value, ensure_ascii=False)
    text = re.sub(r"\s+", " ", text).strip()
    return text if limit is None or len(text) <= limit else text[:limit] + f"... [+{len(text) - limit} chars]"


def _result_text(content) -> str:
    if isinstance(content, list):
        return " ".join(c.get("text", "") if isinstance(c, dict) else str(c) for c in content)
    return content if isinstance(content, str) else json.dumps(content, ensure_ascii=False)


def render_trajectory(messages: list) -> str:
    """One claude-code turn trajectory (stream-json messages) as text: each tool call in order with its result,
    writes in full, reads up to TRAJ_READ_CHARS, and the agent's text. Empty for a trajectory in another format,
    which the trajectory gate then treats as unreadable."""
    results: dict = {}
    for m in messages:
        if isinstance(m, dict) and m.get("type") == "user":
            for block in (m.get("message") or {}).get("content") or []:
                if isinstance(block, dict) and block.get("type") == "tool_result":
                    results[block.get("tool_use_id")] = _result_text(block.get("content"))
    lines: list[str] = []
    for m in messages:
        if not isinstance(m, dict) or m.get("type") != "assistant":
            continue
        for block in (m.get("message") or {}).get("content") or []:
            if not isinstance(block, dict):
                continue
            if block.get("type") == "text" and block.get("text", "").strip():
                lines.append(f"AGENT SAYS: {_cut(block['text'], TRAJ_TEXT_CHARS)}")
            elif block.get("type") == "tool_use":
                tool = block.get("name", "?")
                write = is_write(tool)
                limit = TRAJ_WRITE_CHARS if write else TRAJ_READ_CHARS
                lines.append(f"{'WRITE' if write else 'read'} {tool.split('__')[-1]}({_cut(block.get('input'), limit)})")
                if block.get("id") in results:
                    lines.append(f"  -> {_cut(results[block['id']], limit)}")
    return "\n".join(lines)


def _judge_answer(content: Optional[str]) -> tuple[bool, str]:
    content = content or ""
    got = json.loads(content[content.find("{"): content.rfind("}") + 1])
    return bool(got["passed"]), str(got.get("why", ""))[:300]


async def _excerpt(turn, spec, env, m, state) -> str:
    name = m.get("show")
    if not name:
        return ""
    try:
        text = await _artifact(env, spec, m, name, {})
    except Exception:  # noqa: BLE001 - the excerpt is a courtesy; the nudge stands without it
        return ""
    if not text:
        return ""
    cut = text[: spec["excerpt_chars"]]
    return f"\nYou opened it and saw:\n{cut}" + ("\n[...]" if len(text) > len(cut) else "")


# ---- params --------------------------------------------------------------------------------------------------------

def _env(turn, spec):
    envs = turn.envs
    if not envs:
        raise RuntimeError("milestone-gates needs a deployed env to read")
    if spec.get("env"):
        match = [e for e in envs if e.env_id == spec["env"]]
        if not match:
            raise RuntimeError(f"no deployed env {spec['env']!r}")
        return match[0]
    return envs[0]


GATE_KEYS = {"id", "nudge", "check", "type"}
GATE_TYPES = ("format", "action", "content")
FORMAT_KEYS = {"max_paragraphs", "max_sentences", "contains_all", "contains_none"}
TRAJECTORY_KEYS = {"contains_none", "no_call", "call", "scope"}
CHECK_KINDS = ("trajectory_judge", "trajectory", "call", "no_new", "no_removed", "artifact")


def _check_problem(check: dict) -> Optional[str]:
    """What's wrong with a gate's check, or None: exactly one kind, with what that kind needs."""
    kinds = [k for k in CHECK_KINDS if k in check]
    if len(kinds) != 1:
        return f"check needs exactly one of {', '.join(CHECK_KINDS)}; got {sorted(check)}"
    kind = kinds[0]
    if kind == "trajectory_judge":
        return None if isinstance(check[kind], str) and check[kind].strip() else "trajectory_judge needs a statement"
    if kind == "trajectory":
        return _trajectory_problem(check[kind])
    if kind == "call":
        if not isinstance(check["call"], dict) or not check["call"].get("tool"):
            return "call needs a tool"
        return _expect_problem(check.get("expect"))
    if kind in ("no_new", "no_removed"):
        calls = check[kind]
        if not isinstance(calls, list) or not calls or not all(isinstance(c, dict) and c.get("tool") for c in calls):
            return f"{kind} needs a list of calls, each with a tool"
        bad = [c["baseline_count"] for c in calls if c.get("baseline_count") is not None and not _whole(c["baseline_count"])]
        return f"{kind} baseline_count must be a whole number, got {bad[0]!r}" if bad else None
    how = [k for k in ("expect", "format", "judge") if k in check]
    if len(how) != 1:
        return f"an artifact check needs exactly one of expect, format, judge; got {how or 'none'}"
    if how == ["expect"] and check["expect"] != "exists":
        return "an artifact's expect can only be \"exists\""
    if how == ["format"]:
        fmt = check["format"]
        if not isinstance(fmt, dict) or not fmt or set(fmt) - FORMAT_KEYS:
            return f"format needs one or more of {sorted(FORMAT_KEYS)}"
        for key in ("max_paragraphs", "max_sentences"):
            if key in fmt and not _whole(fmt[key]):
                return f"format.{key} must be a whole number, got {fmt[key]!r}"
        for key in ("contains_all", "contains_none"):
            if key in fmt and not (isinstance(fmt[key], list) and fmt[key]
                                   and all(isinstance(t, str) and t for t in fmt[key])):
                return f"format.{key} must be a list of text, got {fmt[key]!r}"
    if how == ["judge"] and not (isinstance(check["judge"], str) and check["judge"].strip()):
        return "judge needs a statement"
    return None


def _trajectory_problem(spec: Any) -> Optional[str]:
    if not isinstance(spec, dict) or set(spec) - TRAJECTORY_KEYS:
        return f"trajectory takes {sorted(TRAJECTORY_KEYS)}"
    none, calls, made = spec.get("contains_none"), spec.get("no_call"), spec.get("call")
    if none is None and calls is None and made is None:
        return "trajectory needs contains_none, no_call or call"
    if made is not None and not (isinstance(made, list) and made and all(
            isinstance(c, dict) and c and not set(c) - {"tool", "args_contains"}
            and all(isinstance(v, str) and v for v in c.values()) for c in made)):
        return "trajectory.call must be a list of {tool?, args_contains?}, each with at least one, as text"
    if none is not None and not (isinstance(none, list) and none and all(isinstance(t, str) and t for t in none)):
        return f"trajectory.contains_none must be a list of text, got {none!r}"
    if calls is not None and not (isinstance(calls, list) and calls and all(
            isinstance(c, dict) and c and not set(c) - {"tool", "args_contains"}
            and all(isinstance(v, str) and v for v in c.values()) for c in calls)):
        return "trajectory.no_call must be a list of {tool?, args_contains?}, each with at least one, as text"
    scope = spec.get("scope", "step")
    if scope not in ("step", "run") and not (isinstance(scope, dict) and set(scope) == {"before"}
                                             and isinstance(scope["before"], str) and scope["before"]):
        return f'trajectory.scope must be "step", "run" or {{"before": milestone id}}, got {scope!r}'
    return None


def _expect_problem(expect: Any) -> Optional[str]:
    if expect == "exists":
        return None
    if not isinstance(expect, dict) or len(expect) != 1 or not set(expect) <= {"count", "contains", "equals"}:
        return 'expect must be "exists" or one of {count}, {contains}, {equals}'
    if "count" in expect and (not isinstance(expect["count"], dict) or not expect["count"]
                              or set(expect["count"]) - {"eq", "min", "max"}
                              or not all(_whole(v) for v in expect["count"].values())):
        return "expect.count needs eq, min or max, each a whole number"
    if "contains" in expect and not (isinstance(expect["contains"], str) and expect["contains"]):
        return "expect.contains must be text"
    return None


def _whole(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool) and value >= 0


TOOL_ERROR_KEYS = {"when", "code", "message"}


def _tool_errors_problem(declared: Any) -> Optional[str]:
    """What's wrong with ``tool_errors``, or None: each tool's list of shapes, each a ``when`` of one or more paths
    with a value to match (never null, which a missing field would match), a ``code`` path and maybe a ``message``
    path."""
    shape = "{tool: [{when: {path: value, ...}, code: path, message?: path}, ...]}"
    if not isinstance(declared, dict):
        return f"must be {shape}"
    for tool, shapes in declared.items():
        if not isinstance(tool, str) or not tool or not isinstance(shapes, list) or not shapes:
            return f"must be {shape}; {tool!r} has no list of shapes"
        for i, s in enumerate(shapes):
            where = f"{tool}[{i}]"
            if not isinstance(s, dict) or set(s) - TOOL_ERROR_KEYS:
                return f"{where} takes {sorted(TOOL_ERROR_KEYS)}"
            when = s.get("when")
            if not isinstance(when, dict) or not when or not all(
                    isinstance(k, str) and k and isinstance(v, (str, int, float, bool)) for k, v in when.items()):
                return f"{where}.when must hold one or more paths, each with text, a number, true or false"
            if not (isinstance(s.get("code"), str) and s["code"]) or (
                    "message" in s and not (isinstance(s["message"], str) and s["message"])):
                return f"{where}: code (and message, when given) must be a field's path"
    return None


EXTRACTS = ("mime-message",)


def _extract_problem(artifacts: dict) -> Optional[str]:
    """What's wrong with an artifact's ``read.extract``, or None: absent or null reads the text as it is, and any other
    value must name a shape the hook reads (``EXTRACTS``), so a name it doesn't know fails at load instead of leaving
    the text unread."""
    for name, a in artifacts.items():
        read = a.get("read") if isinstance(a, dict) else None
        if isinstance(read, dict) and read.get("extract") is not None and read["extract"] not in EXTRACTS:
            return f"artifact {name!r} read.extract must be one of {list(EXTRACTS)}, got {read['extract']!r}"
    return None


def _spec(params: dict) -> dict:
    if not isinstance(params.get("enabled", True), bool):
        raise ValueError("milestone-gates enabled must be true or false")
    if not isinstance(params.get("role"), str) or not params["role"]:
        raise ValueError("milestone-gates needs role: the env role its gates read as")
    milestones = params.get("milestones")
    if not isinstance(milestones, list) or not milestones:
        raise ValueError("milestone-gates needs milestones")
    out, authored = [], []  # authored: (gate id, overrides a carried gate) for every gate the spec writes
    for i, m in enumerate(milestones):
        unknown = set(m) - MILESTONE_KEYS
        if unknown:
            raise ValueError(f"milestone {i} has unknown keys {sorted(unknown)}")
        mid = m.get("id") or f"M{i + 1}"
        if any(mid == o["id"] for o in out):
            raise ValueError(f"milestone ids must be unique: {mid!r} is repeated")
        prev = out[-1] if out else None
        group, carry = m.get("group"), m.get("carry_gates", False)
        if not isinstance(carry, bool):
            raise ValueError(f"milestone {mid}: carry_gates must be true or false")
        if group is not None:
            # A revision names the milestone it revises: an earlier one of the group just before it, so a
            # milestone's revisions run one after another.
            named = next((o for o in out if o["id"] == group), None)
            if named is None:
                raise ValueError(f"milestone {mid}: group {group!r} names no earlier milestone")
            if named["group"] != prev["group"]:
                raise ValueError(f"milestone {mid}: a revision of {named['group']} must follow it or its last "
                                 f"revision, not {prev['id']}")
        elif carry:
            raise ValueError(f"milestone {mid}: carry_gates needs group (the milestone it revises)")
        if i > 0 and not (isinstance(m.get("line"), str) and m["line"].strip()):
            # v3: the sim opens every milestone after the first with its line; with none it improvised one
            raise ValueError(f"milestone {mid} has no line: every milestone after the first needs the line the user "
                             "sends to open it")
        if m.get("sim_note") is not None and not isinstance(m["sim_note"], str):
            raise ValueError(f"milestone {mid}: sim_note must be text")
        own = m.get("gates") or []
        if not own:
            raise ValueError(f"milestone {mid} has no gates")
        own_ids = [g.get("id") for g in own if isinstance(g, dict) and g.get("id")]
        twice = sorted({gid for gid in own_ids if own_ids.count(gid) > 1})
        if twice:  # two gates of one id: one override would replace the other, and its check would never run
            raise ValueError(f"milestone {mid}: gate ids must be unique within a milestone; repeated: {twice}")
        carried = {g["id"]: g for g in prev["gates"]} if carry else {}
        artifacts = {**(prev["artifacts"] if carry else {}), **(m.get("artifacts") or {})}
        for g in own:
            if not g.get("id") or not g.get("nudge") or not isinstance(g.get("check"), dict):
                raise ValueError(f"milestone {mid}: each gate needs id, nudge and check")
            unknown_gate = set(g) - GATE_KEYS
            if unknown_gate:
                raise ValueError(f"gate {g['id']} has unknown keys {sorted(unknown_gate)}")
            if g.get("type") is not None and g["type"] not in GATE_TYPES:
                raise ValueError(f"gate {g['id']}: type {g['type']!r} is not one of {list(GATE_TYPES)}")
            art = g["check"].get("artifact")
            if art is not None and art not in artifacts:
                raise ValueError(f"gate {g['id']} names artifact {art!r}, not in its milestone's artifacts")
            problem = _check_problem(g["check"])
            if problem:
                raise ValueError(f"gate {g['id']}: {problem}")
            if i == 0:
                for kind in ("no_new", "no_removed"):
                    if any(c.get("baseline_count") is None for c in g["check"].get(kind) or []):
                        raise ValueError(f"gate {g['id']}: a {kind} gate in the first milestone needs baseline_count")
            authored.append((g["id"], g["id"] in carried))
        # Carried gates keep their place; one the revision overrides (same id) takes its place, new ones follow.
        mine = {g["id"]: g for g in own}
        gates = [mine.pop(gid) if gid in mine else {**g, "carried": True} for gid, g in carried.items()]
        gates += list(mine.values())
        revision = prev["revision"] + 1 if group is not None else 1
        out.append({"id": mid, "line": m.get("line"), "sim_note": m.get("sim_note"), "blocking": m.get("blocking", True),
                    "max_nudges": int(m.get("max_nudges", DEFAULT_MAX_NUDGES)), "show": m.get("show"), "type": m.get("type"),
                    # a revision asks for a change to work already done, so by default it's never skipped as done
                    "skip_if_done": bool(m.get("skip_if_done", group is None)),
                    "group": prev["group"] if group is not None else mid, "revision": revision,
                    "artifacts": artifacts, "gates": gates})
    ids = [gid for gid, override in authored if not override]
    repeated = sorted({gid for gid in ids if ids.count(gid) > 1})
    if repeated:
        raise ValueError(f"gate ids must be unique (a revision with carry_gates may reuse one it carries, to "
                         f"override it); repeated: {repeated}")
    checks = [g["check"] for m in out for g in m["gates"]]
    known = {m["id"] for m in out}
    for c in checks:
        before = (c.get("trajectory") or {}).get("scope")
        if isinstance(before, dict) and before["before"] not in known:
            raise ValueError(f"trajectory scope names milestone {before['before']!r}, which the spec doesn't have")
    if params.get("judge_effort") not in (None, "low", "medium", "high"):
        raise ValueError("milestone-gates judge_effort must be low, medium or high")
    for key, kind in (("judge_model", "judge"), ("trajectory_judge_model", "trajectory_judge")):
        if any(kind in c for c in checks) and not (isinstance(params.get(key), str) and params[key].strip()):
            raise ValueError(f"milestone-gates needs {key}: a gate uses {kind}")
    tool_errors = params.get("tool_errors", {})
    problem = _tool_errors_problem(tool_errors)
    if problem:
        raise ValueError(f"milestone-gates tool_errors {problem}")
    for m in out:
        problem = _extract_problem(m["artifacts"])
        if problem:
            raise ValueError(f"milestone {m['id']}: {problem}")
    return {"enabled": params.get("enabled", True), "role": params["role"], "env": params.get("env"), "milestones": out,
            "tool_errors": tool_errors,
            "judge_model": params.get("judge_model"),
            "trajectory_judge_model": params.get("trajectory_judge_model"),
            "judge_effort": params.get("judge_effort"),
            "trajectory_max_chars": int(params.get("trajectory_max_chars", 600_000)),
            "excerpt_chars": int(params.get("excerpt_chars", 600)),
            "final_note": params.get("final_note", DEFAULT_FINAL),
            "final_note_gave_up": params.get("final_note_gave_up", DEFAULT_FINAL_GAVE_UP),
            "idle_end": int(params.get("idle_end", 2)),
            "wake_hold": _wake_hold_spec(params.get("wake_hold"))}
