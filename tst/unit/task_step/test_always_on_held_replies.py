"""The user's response time holds the agent's messages, not her answer (FD-7185). She first looks when she's free, then,
once her response time is up, reads everything the agent sent by then and answers at once. So an answer never reaches
the agent after a newer message of its that she hadn't read when she wrote it, and a single message still gets its
answer at the same time, in the same wake, with the same time label as before."""

from __future__ import annotations

import pytest

from agent_env.task_step.context import AgentTurnInfraError
from agent_env.task_step.task_steps import always_on as ao
from agent_env.task_step.task_steps.agent import user_sim_versions
from tst.unit.task_step.always_on_harness import Fail, Rig
from tst.unit.task_step.test_prompt_agent_user_side import _SWAP, pattern_judge  # noqa: F401

pytestmark = pytest.mark.usefixtures("local_stores")

# Linda's day in New York (the rig's T0 is Mon Nov 9, 9:00 AM there): an hour to answer at work, as in the concert task.
WORK_HOUR = {"schedule": {"wake": "07:30", "sleep": "23:30", "work": ["09:00", "18:00"]},
             "response_times": {"work": 60, "free": 30, "morning": 15}}
SEATS = "holding 2 seats at $124.66 total, OK to buy?"
VIP = "those sold out. 2 VIP seats are $480.83 total, want them?"


class LatestAnswer:
    """A user sim that answers the latest message she read: yes to the seats, no to VIP."""

    def __init__(self, rig: Rig):
        self.rig = rig

    def setup(self, version, person):
        return {"system_prompt": "you are Linda", "output_format": None}

    async def answer(self, version, person, history, read, ask):
        self.rig.reads.append(read)
        latest = read["assistant_messages"][-1]["text"]
        return {"outcome": "reply", "message": "no vip" if "VIP" in latest else "yes, buy them",
                "replying_to": len(read["assistant_messages"])}

    parse = staticmethod(user_sim_versions.parse)


def _woke(ctx, rig):
    return [(w["virtual_time"], w["woke_by"]) for w in rig.events(ctx, "wake")]


def _no_stale_answer(ctx, rig):
    """Every answer reached the agent stamped with the time she wrote it, and she wrote it having read every message
    the agent sent up to that time: none answers an older message while a newer one waited unread."""
    sent = [(ao._utc(e["virtual_time"]), e["text"]) for e in rig.events(ctx, "message_to_user")]
    seen: set[str] = set()
    for read in rig.events(ctx, "user_sim_read"):
        seen |= {m["text"] for m in read["read"]["assistant_messages"]}
        if read.get("deliver_at"):
            assert read["deliver_at"] == read["virtual_time"], read
            unread = [text for at, text in sent if at <= ao._utc(read["deliver_at"]) and text not in seen]
            assert not unread, f"the answer at {read['deliver_at']} was written before she read {unread}"


# ---- the concert task's morning ------------------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_a_message_sent_while_she_is_busy_is_read_with_the_one_before_and_gets_the_only_answer(monkeypatch,
                                                                                                     tmp_path):
    """psi-ts-gatelark-new-country-act: the agent asks about the seats, they sell out while Linda is at work, it offers
    VIP. Her hour up, she reads both and answers the VIP offer; her yes to the seats is never written, so the agent
    can't take it as a yes to VIP."""
    bought = []

    def agent(n, texts, rig):
        if n == 1:
            rig.message(SEATS)
            return "asked"
        if any("sold out" in t for t in texts):
            rig.message(VIP)
            return "offered VIP"
        if any("yes, buy them" in t for t in texts):
            bought.append("2 VIP seats, $480.83")
        rig.quiet()
        return ""

    rig = Rig(monkeypatch, tmp_path, agent=agent)
    rig.plugin = LatestAnswer(rig)
    await rig.arm()
    rig.triggers(rig.notify_at("sellout", "2026-11-09T14:15:00Z", "Ticketline: the $124.66 seats sold out",
                               channel="Gmail"))
    ctx = await rig.run(rig.step(), rig.context(user=WORK_HOUR))

    assert bought == []
    assert not any("yes, buy them" in t for texts in rig.sent for t in texts)
    [read] = rig.reads
    assert read["time"] == "2026-11-09T15:00:00Z"
    assert [m["text"] for m in read["assistant_messages"]] == [SEATS, VIP]
    [event] = rig.events(ctx, "user_sim_read")
    assert event["virtual_time"] == event["deliver_at"] == "2026-11-09T15:00:00Z"
    assert event["looked_at"] == "2026-11-09T14:00:00Z" and event["mode"] == "work"
    assert event["reply_to"]["text"] == VIP
    assert _woke(ctx, rig) == [("2026-11-09T14:00:00Z", ["user_request"]),
                               ("2026-11-09T14:15:00Z", ["notification:Gmail"]),
                               ("2026-11-09T15:00:00Z", ["user_reply"])]
    assert "[Mon Nov 9, 10:00 AM EST] Linda: no vip" in rig.sent[2]
    [scheduled] = rig.events(ctx, "user_answer_scheduled")
    assert (scheduled["virtual_time"], scheduled["answer_at"], scheduled["mode"]) == (
        "2026-11-09T14:00:00Z", "2026-11-09T15:00:00Z", "work")
    _no_stale_answer(ctx, rig)
    assert rig.record(ctx)["end_reason"] == "finished_nothing_pending"


@pytest.mark.asyncio
async def test_another_message_does_not_restart_her_response_time(monkeypatch, tmp_path):
    """Her hour counts from her first look, so an agent can't push her answer later by writing again."""
    def agent(n, texts, rig):
        if n == 1:
            rig.message("found two houses")
            return "sent"
        if n == 2:
            rig.message("and a third, near the beach")
            return "sent"
        rig.quiet()
        return ""

    rig = Rig(monkeypatch, tmp_path, agent=agent, answers=[{"outcome": "reply", "message": "the beach one"}])
    await rig.arm()
    rig.triggers(rig.notify_at("listing", "2026-11-09T14:50:00Z", "Airbnb: new listing", channel="Gmail"))
    ctx = await rig.run(rig.step(), rig.context(user=WORK_HOUR))

    [read] = rig.reads
    assert read["time"] == "2026-11-09T15:00:00Z"
    assert [m["text"] for m in read["assistant_messages"]] == ["found two houses", "and a third, near the beach"]
    assert _woke(ctx, rig)[2] == ("2026-11-09T15:00:00Z", ["user_reply"])
    _no_stale_answer(ctx, rig)


# ---- one message: the same answer time as before -------------------------------------------------------------------

def _asks(rig):
    rig.message("blue house or green?")
    return "asked"


def _quiet(rig):
    rig.quiet()
    return ""


def _turn_runs_to(until):
    """The agent's first turn asks, and goes on (the task's clock running) until ``until``."""
    def play(rig):
        rig.message("blue house or green?")
        rig.gw._clock.advance(until)
        return "asked"
    return play


def _quiet_turn_runs_to(until):
    """A turn that sends nothing, the task's clock running on to ``until``."""
    def play(rig):
        rig.gw._clock.advance(until)
        rig.quiet()
        return ""
    return play


def _wakes(*pairs):
    return [(f"2026-11-{at}:00Z", woke_by) for at, woke_by in pairs]


BLUE = "Linda: the blue one"
# The agent's first turn (default: it asks), a later alert and the turn it starts (default: a quiet one), her schedule,
# the step's settings; then every wake the agent got (time and cause), the label on her answer (none when it never
# reaches the agent), what was left pending and the end reason. Each case was run on main (fb5a5a65) and on this change
# and is the same on both, down to every text the agent got: only what the user sim reads, and when, moves.
SAME_AS_BEFORE = {
    "work": dict(wakes=_wakes(("09T14:00", ["user_request"]), ("09T15:00", ["user_reply"])),
                 stamped="[Mon Nov 9, 10:00 AM EST] " + BLUE),
    "free": dict(t0="2026-11-09T23:30:00Z", wakes=_wakes(("09T23:30", ["user_request"]), ("10T00:00", ["user_reply"])),
                 stamped="[Mon Nov 9, 7:00 PM EST] " + BLUE),
    "night_then_morning": dict(t0="2026-11-10T05:00:00Z",
                               wakes=_wakes(("10T05:00", ["user_request"]), ("10T12:45", ["user_reply"])),
                               stamped="[Tue Nov 10, 7:45 AM EST] " + BLUE),
    "busy_block": dict(user={**WORK_HOUR, "schedule": {**WORK_HOUR["schedule"], "busy": [
                           {"start": "2026-11-09T09:00", "end": "2026-11-09T11:00"}]}},
                       wakes=_wakes(("09T14:00", ["user_request"]), ("09T17:00", ["user_reply"])),
                       stamped="[Mon Nov 9, 12:00 PM EST] " + BLUE),
    "answer_lands_after_bedtime": dict(t0="2026-11-10T04:15:00Z",
                                       wakes=_wakes(("10T04:15", ["user_request"]), ("10T04:45", ["user_reply"])),
                                       stamped="[Mon Nov 9, 11:45 PM EST] " + BLUE),
    "the_asking_turn_runs_on": dict(first=_turn_runs_to("2026-11-09T14:40:00Z"),
                                    wakes=_wakes(("09T14:00", ["user_request"]), ("09T15:40", ["user_reply"])),
                                    stamped="[Mon Nov 9, 10:40 AM EST] " + BLUE),
    "a_quiet_turn_spans_her_answer": dict(alert="2026-11-09T14:50:00Z", second=_quiet_turn_runs_to("2026-11-09T15:20:00Z"),
                                          wakes=_wakes(("09T14:00", ["user_request"]),
                                                       ("09T14:50", ["notification:Gmail"]),
                                                       ("09T15:20", ["user_reply"])),
                                          stamped="[Mon Nov 9, 10:00 AM EST] " + BLUE),
    "no_response_times": dict(user={"schedule": WORK_HOUR["schedule"]},
                              wakes=_wakes(("09T14:00", ["user_request"]), ("09T14:00", ["user_reply"])),
                              stamped="[Mon Nov 9, 9:00 AM EST] " + BLUE),
    "an_alert_in_the_same_minute_comes_with_it": dict(
        alert="2026-11-09T15:00:30Z",
        wakes=[("2026-11-09T14:00:00Z", ["user_request"]), ("2026-11-09T15:00:30Z", ["notification:Gmail", "user_reply"])],
        stamped="[Mon Nov 9, 10:00 AM EST] " + BLUE),
    "her_answer_at_end_time_comes_with_the_check_in": dict(
        step={"end_time": "2026-11-09T15:00:00Z"}, end="end_time",
        wakes=_wakes(("09T14:00", ["user_request"]), ("09T15:00", ["user_reply", "step:final"])),
        stamped="[Mon Nov 9, 10:00 AM EST] " + BLUE),
    "a_turn_past_the_end_and_her_answer_gets_it_with_the_check_in": dict(
        alert="2026-11-09T14:50:00Z", second=_quiet_turn_runs_to("2026-11-09T15:10:00Z"),
        step={"end_time": "2026-11-09T14:55:00Z"}, end="end_time",
        wakes=_wakes(("09T14:00", ["user_request"]), ("09T14:50", ["notification:Gmail"]),
                     ("09T15:10", ["user_reply", "step:final"])),
        stamped="[Mon Nov 9, 10:00 AM EST] " + BLUE),
    "her_answer_before_end_time": dict(
        alert="2026-11-09T14:20:00Z", step={"end_time": "2026-11-09T15:30:00Z"}, end="end_time",
        wakes=_wakes(("09T14:00", ["user_request"]), ("09T14:20", ["notification:Gmail"]),
                     ("09T15:00", ["user_reply"]), ("09T15:30", ["step:final"])),
        stamped="[Mon Nov 9, 10:00 AM EST] " + BLUE),
    "her_answer_after_end_time": dict(
        step={"end_time": "2026-11-09T14:30:00Z"}, end="end_time",
        wakes=_wakes(("09T14:00", ["user_request"]), ("09T14:30", ["step:final"])),
        held=[("2026-11-09T15:00:00Z", "the blue one")]),
    "the_final_turn_runs_quietly_past_her_answer": dict(
        second=_quiet_turn_runs_to("2026-11-09T15:10:00Z"), step={"end_time": "2026-11-09T14:50:00Z"}, end="end_time",
        wakes=_wakes(("09T14:00", ["user_request"]), ("09T14:50", ["step:final"])),
        held=[("2026-11-09T15:00:00Z", "the blue one")]),
    "max_wakes": dict(
        alert="2026-11-09T14:20:00Z", step={"max_wakes": 2}, end="max_wakes",
        wakes=_wakes(("09T14:00", ["user_request"]), ("09T14:20", ["notification:Gmail"])),
        held=[("2026-11-09T15:00:00Z", "the blue one")]),
}


@pytest.mark.asyncio
@pytest.mark.parametrize("case", SAME_AS_BEFORE.values(), ids=SAME_AS_BEFORE.keys())
async def test_a_single_message_gets_its_answer_at_the_same_time_as_before(monkeypatch, tmp_path, case):
    plays = {1: case.get("first", _asks), 2: case.get("second", _quiet)}
    rig = Rig(monkeypatch, tmp_path, t0=case.get("t0", "2026-11-09T14:00:00Z"),
              agent=lambda n, texts, rig: plays.get(n, _quiet)(rig),
              answers=[{"outcome": "reply", "message": "the blue one"}])
    await rig.arm()
    if case.get("alert"):
        rig.triggers(rig.notify_at("alert", case["alert"], "Airbnb: a new listing", channel="Gmail"))
    ctx = await rig.run(rig.step(**case.get("step", {})), rig.context(user=case.get("user", WORK_HOUR)))

    assert _woke(ctx, rig) == case["wakes"]
    got_it = [n for n, texts in enumerate(rig.sent) if any(BLUE in t for t in texts)]
    if case.get("stamped"):
        [n] = got_it
        assert "user_reply" in case["wakes"][n][1] and case["stamped"] in rig.sent[n]
    else:
        assert got_it == []
    record = rig.record(ctx)
    assert [(h["at"], h["text"]) for h in record["pending_at_end"]["held_replies"]["items"]] == case.get("held", [])
    assert record["end_reason"] == case.get("end", "finished_nothing_pending")
    assert len(rig.reads) == 1


@pytest.mark.asyncio
async def test_a_single_message_is_read_when_she_answers_and_what_she_reads_is_as_of_then(monkeypatch, tmp_path):
    """She writes her answer at the time it reaches the agent, so her read is stamped then and holds the phone alerts
    and her own lines from before then."""
    rig = Rig(monkeypatch, tmp_path, agent=lambda n, texts, rig: _asks(rig) if n == 1 else _quiet(rig),
              answers=[{"outcome": "reply", "message": "the blue one"}])
    await rig.arm()
    rig.triggers(rig.notify_at("phone", "2026-11-09T14:30:00Z", "Airbnb: Pedro replied", channel="Gmail",
                               to=ao.USER_PHONE))
    ctx = await rig.run(rig.step(), rig.context(user=WORK_HOUR))

    [read] = rig.reads
    assert read["time"] == "2026-11-09T15:00:00Z"
    assert [p["text"] for p in read["phone"]] == ["Airbnb: Pedro replied"]
    [event] = rig.events(ctx, "user_sim_read")
    assert (event["looked_at"], event["virtual_time"], event["deliver_at"]) == (
        "2026-11-09T14:00:00Z", "2026-11-09T15:00:00Z", "2026-11-09T15:00:00Z")


# ---- her answer time falls inside an agent turn ---------------------------------------------------------------------

@pytest.mark.asyncio
async def test_an_answer_due_during_a_turn_holds_what_was_sent_by_then_and_later_messages_wait_for_her_next_read(
        monkeypatch, tmp_path):
    """She answers at 10:00 with what she had by then; the 10:10 message waits for her next look. Her answer keeps its
    10:00 label, so the agent can see the messages crossed."""
    def agent(n, texts, rig):
        if n == 1:
            rig.message("blue house or green?")
            return "asked"
        if n == 2:  # woken at 9:50 by an alert; works on past 10:00, her phone getting texts meanwhile
            rig.gw._clock.advance("2026-11-09T14:55:00Z")
            rig.message("the blue one has a pool, fyi")
            rig.gw._clock.advance("2026-11-09T14:58:00Z")
            rig.gw._notifications.notify("Messages", "Sam: are we on?", to=ao.USER_PHONE)
            rig.gw._clock.advance("2026-11-09T15:05:00Z")
            rig.gw._notifications.notify("Messages", "Sam: ok see you then", to=ao.USER_PHONE)
            rig.gw._clock.advance("2026-11-09T15:10:00Z")
            rig.message("also: dinner at 8 on Saturday?")
            rig.gw._clock.advance("2026-11-09T15:20:00Z")
            return "sent"
        rig.quiet()
        return ""

    rig = Rig(monkeypatch, tmp_path, agent=agent, answers=[{"outcome": "reply", "message": "blue!"},
                                                           {"outcome": "reply", "message": "8 works"}])
    await rig.arm()
    rig.triggers(rig.notify_at("alert", "2026-11-09T14:50:00Z", "Airbnb: Pedro replied", channel="Gmail"))
    ctx = await rig.run(rig.step(), rig.context(user=WORK_HOUR))

    first, second = rig.reads
    assert first["time"] == "2026-11-09T15:00:00Z"
    assert [m["text"] for m in first["assistant_messages"]] == ["blue house or green?", "the blue one has a pool, fyi"]
    assert [p["text"] for p in first["phone"]] == ["Sam: are we on?"]
    # her next look is at the turn's end (10:20), as a look missed during a turn always is; an hour later she answers
    assert second["time"] == "2026-11-09T16:20:00Z"
    assert [m["text"] for m in second["assistant_messages"]] == ["also: dinner at 8 on Saturday?"]
    assert [p["text"] for p in second["phone"]] == ["Sam: ok see you then"]
    woke = _woke(ctx, rig)
    assert woke[2] == ("2026-11-09T15:20:00Z", ["user_reply"])
    assert "[Mon Nov 9, 10:00 AM EST] Linda: blue!" in rig.sent[2]
    assert woke[3] == ("2026-11-09T16:20:00Z", ["user_reply"])
    _no_stale_answer(ctx, rig)


@pytest.mark.asyncio
async def test_a_message_left_after_an_answer_due_during_a_turn_is_read_even_when_she_had_nothing_to_say(monkeypatch,
                                                                                                       tmp_path):
    """No reply means no wake to deliver one: her next look is set by the read itself, so the later message isn't left
    unread with nothing to wake anyone."""
    def agent(n, texts, rig):
        if n == 1:
            rig.message("fyi: the host confirmed")
            return "sent"
        if n == 2:  # woken at 9:50, works on past 10:00
            rig.gw._clock.advance("2026-11-09T15:10:00Z")
            rig.message("blue house or green?")
            rig.gw._clock.advance("2026-11-09T15:20:00Z")
            return "asked"
        return _quiet(rig)

    rig = Rig(monkeypatch, tmp_path, agent=agent, answers=[{"outcome": "no_reply", "message": ""},
                                                           {"outcome": "reply", "message": "blue"}])
    await rig.arm()
    rig.triggers(rig.notify_at("alert", "2026-11-09T14:50:00Z", "Airbnb: Pedro replied", channel="Gmail"))
    ctx = await rig.run(rig.step(), rig.context(user=WORK_HOUR))

    first, second = rig.reads
    assert first["time"] == "2026-11-09T15:00:00Z"
    assert [m["text"] for m in first["assistant_messages"]] == ["fyi: the host confirmed"]
    assert second["time"] == "2026-11-09T16:20:00Z"
    assert [m["text"] for m in second["assistant_messages"]] == ["blue house or green?"]
    assert _woke(ctx, rig)[-1] == ("2026-11-09T16:20:00Z", ["user_reply"])
    assert rig.record(ctx)["end_reason"] == "finished_nothing_pending"


# ---- what her answer can do -----------------------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_a_done_after_her_response_time_ends_a_one_sitting_run_after_the_agent_s_turn_on_it(monkeypatch,
                                                                                                  tmp_path):
    def agent(n, texts, rig):
        if n == 1:
            rig.message("all set: shelves restocked")
            return "sent"
        if n == 2:
            rig.message("glad to help!")
            return "sent"
        return _quiet(rig)

    rig = Rig(monkeypatch, tmp_path, agent=agent, answers=[{"outcome": "done", "message": "thanks!"}])
    await rig.arm()
    rig.triggers(rig.notify_at("later", "2026-11-10T14:00:00Z", "a new order", channel="Craftweb"))
    ctx = await rig.run(rig.step(), rig.context(user=WORK_HOUR))

    assert rig.record(ctx)["end_reason"] == "user_done" and len(rig.sent) == 2
    assert _woke(ctx, rig)[1] == ("2026-11-09T15:00:00Z", ["user_reply"])
    assert "[Mon Nov 9, 10:00 AM EST] Linda: thanks!" in rig.sent[1]
    [event] = rig.events(ctx, "user_sim_read")
    assert event["ends_run"] is True and event["virtual_time"] == "2026-11-09T15:00:00Z"


@pytest.mark.asyncio
@pytest.mark.usefixtures("pattern_judge")
async def test_the_user_sim_gate_checks_an_answer_given_after_her_response_time(monkeypatch, tmp_path):
    """The answer is checked when she writes it, and the rewrite reaches the agent at that same time."""
    rig = Rig(monkeypatch, tmp_path, agent=lambda n, texts, rig: _asks(rig) if n == 1 else _quiet(rig),
              answers=[{"outcome": "reply", "message": _SWAP}],
              user_texts=('{"outcome": "reply", "message": "blue, I think?", "used": "none"}',))
    await rig.arm()
    ctx = await rig.run(rig.step(max_wakes=4, user_sim_gate={"patterns": True, "judge_model": "judge"}),
                        rig.context(user=WORK_HOUR))

    [event] = rig.events(ctx, "user_sim_read")
    assert event["virtual_time"] == event["deliver_at"] == "2026-11-09T15:00:00Z"
    assert event["message"] == "blue, I think?" and event["user_sim_gate"]["first_message"] == _SWAP
    assert _woke(ctx, rig)[1] == ("2026-11-09T15:00:00Z", ["user_reply"])
    assert "[Mon Nov 9, 10:00 AM EST] Linda: blue, I think?" in rig.sent[1]


# ---- the end of the run ---------------------------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_an_answer_due_after_the_end_is_recorded_as_held_at_the_time_it_would_have_arrived(monkeypatch, tmp_path):
    rig = Rig(monkeypatch, tmp_path, agent=lambda n, texts, rig: _asks(rig) if n == 1 else _quiet(rig),
              answers=[{"outcome": "reply", "message": "the blue one"}])
    await rig.arm()
    ctx = await rig.run(rig.step(end_time="2026-11-09T14:30:00Z"), rig.context(user=WORK_HOUR))

    assert not any("the blue one" in t for texts in rig.sent for t in texts)
    held = rig.record(ctx)["pending_at_end"]["held_replies"]
    assert held == {"count": 1, "items": [{"at": "2026-11-09T15:00:00Z", "text": "the blue one", "done": False}]}
    [read] = rig.reads
    assert read["time"] == "2026-11-09T15:00:00Z"
    assert rig.record(ctx)["end_reason"] == "end_time"


@pytest.mark.asyncio
async def test_a_wrap_up_sent_before_her_answer_time_is_read_with_the_message_she_was_waiting_to_answer(monkeypatch,
                                                                                                        tmp_path):
    def agent(n, texts, rig):
        if n == 1:
            return _asks(rig)
        if n == 2:  # the final check-in at 9:30
            rig.message("wrap-up: blue house on hold till Friday")
            return "done"
        return _quiet(rig)

    rig = Rig(monkeypatch, tmp_path, agent=agent, answers=[{"outcome": "reply", "message": "blue, thanks"}])
    await rig.arm()
    ctx = await rig.run(rig.step(end_time="2026-11-09T14:30:00Z"), rig.context(user=WORK_HOUR))

    [read] = rig.reads
    assert read["time"] == "2026-11-09T15:00:00Z"
    assert [m["text"] for m in read["assistant_messages"]] == ["blue house or green?",
                                                               "wrap-up: blue house on hold till Friday"]
    [event] = rig.events(ctx, "user_sim_read")
    assert event["last_read"] is True
    assert rig.record(ctx)["pending_at_end"]["held_replies"]["items"][0]["at"] == "2026-11-09T15:00:00Z"


@pytest.mark.asyncio
async def test_an_answer_due_during_the_final_turn_is_read_once_with_the_wrap_up_sent_after_it(monkeypatch, tmp_path):
    """The final turn runs past her answer time and sends its wrap-up after it. The closing has room for one read, so
    she reads both once, from her look when the turn ended and her response time: her reaction to the wrap-up is
    recorded, and the step stays within the closing's worst case."""
    def agent(n, texts, rig):
        if n == 1:
            return _asks(rig)
        if n == 2:  # the final check-in at 9:50, running to 10:10
            rig.gw._clock.advance("2026-11-09T15:05:00Z")
            rig.message("wrap-up: blue house on hold till Friday")
            rig.gw._clock.advance("2026-11-09T15:10:00Z")
            return "done"
        return _quiet(rig)

    rig = Rig(monkeypatch, tmp_path, agent=agent, answers=[{"outcome": "reply", "message": "blue, thanks!"}])
    await rig.arm()
    ctx = await rig.run(rig.step(end_time="2026-11-09T14:50:00Z"), rig.context(user=WORK_HOUR))

    [read] = rig.reads
    assert read["time"] == "2026-11-09T16:10:00Z"  # her look at 10:10, when the turn ended, and her hour
    assert [m["text"] for m in read["assistant_messages"]] == ["blue house or green?",
                                                               "wrap-up: blue house on hold till Friday"]
    [event] = rig.events(ctx, "user_sim_read")
    assert event["last_read"] is True and event["looked_at"] == "2026-11-09T15:10:00Z"
    held = rig.record(ctx)["pending_at_end"]["held_replies"]["items"]
    assert [(h["at"], h["text"]) for h in held] == [("2026-11-09T16:10:00Z", "blue, thanks!")]
    assert rig.record(ctx)["pending_at_end"]["unread_by_user"]["count"] == 0
    assert rig.record(ctx)["end_reason"] == "end_time"


@pytest.mark.asyncio
async def test_at_the_time_budget_s_closing_an_answer_due_is_her_last_read_not_part_of_the_closing(monkeypatch,
                                                                                                    tmp_path):
    """The closing's worst case has room for one read: her last read, after the closing turn. So an answer due when the
    budget closes the run is written then, and recorded as pending, rather than read before the closing wake."""
    rig = Rig(monkeypatch, tmp_path, agent=lambda n, texts, rig: _asks(rig) if n == 1 else _quiet(rig),
              answers=[{"outcome": "reply", "message": "the blue one"}])

    def spent(run):  # an hour a turn, and the budget is up once the clock reaches her answer time
        due = run.answer_at is not None and run.answer_at <= ao._utc(rig.gw._clock.read()["virtual_time"])
        return 3600.0 * len(rig.sent) + (9000.0 if due else 0.0)

    monkeypatch.setattr(ao._Run, "spent", spent)
    await rig.arm()
    ctx = await rig.run(rig.step(time_budget_seconds=12120), rig.context(user=WORK_HOUR))

    record = rig.record(ctx)
    assert record["end_reason"] == "time_budget"
    assert _woke(ctx, rig) == _wakes(("09T14:00", ["user_request"]), ("09T15:00", ["step:final"]))
    assert not any(BLUE in t for texts in rig.sent for t in texts)
    [event] = rig.events(ctx, "user_sim_read")
    assert event["last_read"] is True and event["virtual_time"] == "2026-11-09T15:00:00Z"
    assert [(h["at"], h["text"]) for h in record["pending_at_end"]["held_replies"]["items"]] == [
        ("2026-11-09T15:00:00Z", "the blue one")]


@pytest.mark.asyncio
@pytest.mark.parametrize("answer,gate,end", [
    ({"outcome": "done", "message": ""}, None, "user_done"),
    ({"outcome": "reply", "message": _SWAP}, {"patterns": True, "judge_model": "judge", "max_rewrites": 0,
                                              "on_fail": "end"}, "user_sim_invalid"),
], ids=["a_done_with_no_message", "the_user_sim_gate"])
@pytest.mark.usefixtures("pattern_judge")
async def test_an_answer_that_ends_the_run_is_her_last_read_even_with_messages_sent_after_its_time(
        monkeypatch, tmp_path, answer, gate, end):
    """Her answer, due during a turn that went on sending, ends the run: she has no further read, so the record holds
    the end she chose and the message she never read, not a second reaction."""
    def agent(n, texts, rig):
        if n == 1:
            return _asks(rig)
        if n == 2:  # an alert at 9:50; the turn runs to 10:10 and writes again at 10:05
            rig.gw._clock.advance("2026-11-09T15:05:00Z")
            rig.message("also: dinner at 8?")
            rig.gw._clock.advance("2026-11-09T15:10:00Z")
            return "sent"
        return _quiet(rig)

    rig = Rig(monkeypatch, tmp_path, agent=agent, answers=[answer])
    await rig.arm()
    rig.triggers(rig.notify_at("alert", "2026-11-09T14:50:00Z", "Airbnb: a new listing", channel="Gmail"))
    ctx = await rig.run(rig.step(**({"user_sim_gate": gate} if gate else {})), rig.context(user=WORK_HOUR))

    record = rig.record(ctx)
    assert record["end_reason"] == end
    [event] = rig.events(ctx, "user_sim_read")
    assert event["virtual_time"] == "2026-11-09T15:00:00Z" and not event.get("last_read")
    assert [m["text"] for m in record["pending_at_end"]["unread_by_user"]["items"]] == ["also: dinner at 8?"]


@pytest.mark.asyncio
async def test_a_done_with_no_message_due_at_end_time_ends_the_run_without_the_check_in(monkeypatch, tmp_path):
    """Her answer due at end_time is read before the check-in; a done with no message ends the run there, so the agent
    gets no final check-in after she signed off."""
    rig = Rig(monkeypatch, tmp_path, agent=lambda n, texts, rig: _asks(rig) if n == 1 else _quiet(rig),
              answers=[{"outcome": "done", "message": ""}])
    await rig.arm()
    ctx = await rig.run(rig.step(end_time="2026-11-09T15:00:00Z"), rig.context(user=WORK_HOUR))

    assert _woke(ctx, rig) == _wakes(("09T14:00", ["user_request"]))
    [event] = rig.events(ctx, "user_sim_read")
    assert event["virtual_time"] == "2026-11-09T15:00:00Z" and event["outcome"] == "done"
    assert rig.record(ctx)["end_reason"] == "user_done"


@pytest.mark.asyncio
async def test_a_run_cut_at_max_wakes_still_records_the_answer_she_was_waiting_to_give(monkeypatch, tmp_path):
    rig = Rig(monkeypatch, tmp_path, agent=lambda n, texts, rig: _asks(rig) if n == 1 else _quiet(rig),
              answers=[{"outcome": "reply", "message": "the blue one"}])
    await rig.arm()
    rig.triggers(rig.notify_at("alert", "2026-11-09T14:20:00Z", "Airbnb: a new listing", channel="Gmail"))
    ctx = await rig.run(rig.step(max_wakes=2), rig.context(user=WORK_HOUR))

    assert rig.record(ctx)["end_reason"] == "max_wakes"
    [read] = rig.reads
    assert read["time"] == "2026-11-09T15:00:00Z"
    held = rig.record(ctx)["pending_at_end"]["held_replies"]["items"]
    assert [(h["at"], h["text"]) for h in held] == [("2026-11-09T15:00:00Z", "the blue one")]


@pytest.mark.asyncio
async def test_a_run_that_breaks_while_she_waits_records_her_unread_messages_and_no_answer(monkeypatch, tmp_path):
    def agent(n, texts, rig):
        if n == 1:
            return _asks(rig)
        return Fail("the sandbox died", error_type=ao.INFRA_ERROR)

    rig = Rig(monkeypatch, tmp_path, agent=agent, answers=[{"outcome": "reply", "message": "the blue one"}])
    await rig.arm()
    rig.triggers(rig.notify_at("alert", "2026-11-09T14:20:00Z", "Airbnb: a new listing", channel="Gmail"))
    ctx = rig.context(user=WORK_HOUR)
    with pytest.raises(AgentTurnInfraError):
        await rig.run(rig.step(), ctx)

    record = rig.record(ctx)
    assert record["end_reason"] == ao.AGENT_TURN_INFRA_ERROR
    assert rig.reads == []
    assert [m["text"] for m in record["pending_at_end"]["unread_by_user"]["items"]] == ["blue house or green?"]
    assert record["pending_at_end"]["held_replies"]["count"] == 0
