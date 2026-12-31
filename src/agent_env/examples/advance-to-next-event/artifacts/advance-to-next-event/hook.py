"""A prompt_agent post-turn hook that runs a conversation over simulated days by moving a frozen clock to the next
thing due for the agent: a check it scheduled for itself or a notification a trigger sent it (notifications/v1, which
prompt_agent delivers), or a message the person writes at a set time (which this hook sends). Everything else the
world does happens silently on the way, while the agent is away."""
import asyncio
import logging
import re
import time
from datetime import datetime, timedelta, timezone

from agent_env.env.gateway.constants import clock_refused_for_work, due_deferred_calls, trigger_in_flight
from agent_env.task_step.task_steps.notification_delivery import label_time

CLOCK = "urn:agentenv:clock/v1"
TRIGGERS = "urn:agentenv:triggers/v1"
NOTIFICATIONS = "urn:agentenv:notifications/v1"
PARAMS = ("end_time", "role", "person_messages", "settle_timeout_seconds", "max_jumps_per_turn",
          "work_timeout_seconds")
POLL_SECONDS = 0.5

logger = logging.getLogger(__name__)


async def post_turn(turn, params):
    """A firing agent trigger answers first; else move the clock, silently, to the next thing due for the agent."""
    if turn.last:
        return None
    end_time, role, person, settle_timeout, max_jumps, work_timeout = _params(params)
    envs = await _armed(turn.envs)
    if not envs:
        return _end(turn, "no_armed_env_with_clock_and_notifications")
    if (stuck := await _settle(turn, envs, settle_timeout)):
        return _end(turn, "triggers_still_firing", envs=stuck)
    answer = await turn.user_triggers()
    if answer is not None:
        return answer
    states = [await env.invoke(CLOCK, "state") for env in envs]
    t0 = min([_utc(state["t0"]) for state in states])
    zones = {state.get("time_zone") for state in states} - {None}
    zone = zones.pop() if len(zones) == 1 else "UTC"  # as prompt_agent labels what it delivers
    end = _end_instant(end_time, t0)
    sent = _delivered_person(turn)
    jumps, hold_until = 0, time.monotonic() + work_timeout
    while True:
        # read before what is due: work that ends says so (a notification) before its server stops listing it, so
        # work read as over has already sent what the reads below then find
        work = await _at_work(envs)
        now = await _now(envs)
        due = await _due(envs, role, now)
        due_person = [m for m in person if m["at"] <= now and _iso(m["at"]) not in sent]
        if due or due_person:
            turn.record({"woke_at": _iso(now), "for": due + ["person"] * len(due_person),
                         **({"person_at": [_iso(m["at"]) for m in due_person]} if due_person else {})})
            # prompt_agent puts what came due on notifications/v1 ahead of this; [] sends only that
            return {"message": _person_message(due_person, zone) if due_person else []}
        if jumps == max_jumps:  # checked above: what the last jump made due still wakes the agent
            return _end(turn, "max_jumps_per_turn", at=_iso(now))
        holding = time.monotonic() < hold_until
        nxt, passed = await _next(envs, role, person, now, sent)
        if nxt is None and holding and (passed or work or await _firing(envs)):
            # work under way may still send something, a trigger may still be firing, and the clock may have reached
            # something between the reads above and this one (a trigger's mark, a deferred call now being made):
            # what any of them sends is found on a later pass, so the conversation does not end on an old reading
            turn.heartbeat()
            await asyncio.sleep(POLL_SECONDS)
            continue
        if nxt is None:
            return _end(turn, "nothing_can_wake_the_agent", at=_iso(now), **({"still_at_work": work} if work else {}))
        if end is not None and nxt > end:
            return _end(turn, "end_time", next_at=_iso(nxt))
        refused = [w for env in envs for w in await _advance(env, nxt, past_work=not holding)]
        if refused:
            # the clock doesn't jump past work that takes real time (a build), so real time passes instead: a running
            # clock reaches what is due by itself, a frozen one waits
            turn.heartbeat()
            await asyncio.sleep(POLL_SECONDS)
            continue
        if work and not holding:
            logger.warning(f"{work} still under way {work_timeout}s on; moved the clock anyway")
            turn.record({"jumped_past_work": work, "at": _iso(now)})
        jumps += 1
        if (stuck := await _settle(turn, envs, settle_timeout)):
            # ending here would read unfinished work as nothing left to happen, and lose what it sends
            return _end(turn, "triggers_still_firing", envs=stuck, at=_iso(nxt))


def _params(params):
    unknown = sorted(set(params) - set(PARAMS))
    if unknown:
        raise ValueError(f"advance-to-next-event takes {list(PARAMS)}, not {unknown}")
    end_time = params.get("end_time")
    if end_time is not None:
        _end_spec(end_time)
    role = params.get("role", "default")
    if not isinstance(role, str) or not role.strip():
        raise ValueError(f"role must name the agent's AgentEnv-Role, e.g. 'default', got {role!r}")
    person = []
    for m in params.get("person_messages", []):
        if not isinstance(m, dict) or not isinstance(m.get("at"), str) or not isinstance(m.get("text"), str):
            raise ValueError("each person_messages entry is {at: RFC 3339 instant, text: what the person writes}")
        person.append({"at": _utc(m["at"]), "text": m["text"]})
    timeout = params.get("settle_timeout_seconds", 300)
    if isinstance(timeout, bool) or not isinstance(timeout, (int, float)) or timeout <= 0:
        raise ValueError(f"settle_timeout_seconds must be a positive number, got {timeout!r}")
    work_timeout = params.get("work_timeout_seconds", 600)
    if isinstance(work_timeout, bool) or not isinstance(work_timeout, (int, float)) or work_timeout <= 0:
        raise ValueError(f"work_timeout_seconds must be a positive number, got {work_timeout!r}")
    max_jumps = params.get("max_jumps_per_turn", 500)
    if isinstance(max_jumps, bool) or not isinstance(max_jumps, int) or max_jumps < 1:
        raise ValueError(f"max_jumps_per_turn must be a positive integer, got {max_jumps!r}")
    return end_time, role.strip(), sorted(person, key=lambda m: m["at"]), timeout, max_jumps, work_timeout


async def _armed(envs):
    """The envs with clock advance and notifications state whose clock is armed; an unarmed one has no time to move."""
    armed = []
    for env in envs:
        if env.supports(CLOCK, "advance") and env.supports(NOTIFICATIONS, "state"):
            if (await env.invoke(CLOCK, "state")).get("armed"):
                armed.append(env)
    return armed


async def _now(envs):
    return min([_utc((await env.invoke(CLOCK, "state"))["virtual_time"]) for env in envs])


async def _due(envs, role, now):
    """The source of each check and notification due for ``role`` by now, oldest first. Read, not taken: prompt_agent
    takes and delivers them."""
    due = []
    for env in envs:
        state = await env.invoke(NOTIFICATIONS, "state", {"to": role})
        due += [(_utc(c["next"]), "scheduled_check") for c in state.get("checks", [])
                if c["status"] == "active" and _utc(c["next"]) <= now]
        due += [(_utc(n["at"]) if n.get("at") else now, "trigger") for n in state.get("pending_notifications", [])
                if not n.get("at") or _utc(n["at"]) <= now]
    return [source for _, source in sorted(due, key=lambda d: d[0])]


async def _next(envs, role, person, now, sent):
    """The earliest instant after now at which anything happens: a world event (silent), a check or notification due
    for ``role``, or a person's message; and whether an env names an instant that ``now`` has already reached."""
    candidates = [m["at"] for m in person if m["at"] > now and _iso(m["at"]) not in sent]
    for env in envs:
        notes = await env.invoke(NOTIFICATIONS, "state", {"to": role})
        if notes.get("next_due_at"):
            candidates.append(_utc(notes["next_due_at"]))
        if env.supports(TRIGGERS, "state"):
            world = await env.invoke(TRIGGERS, "state")
            if world.get("next_event_at"):
                candidates.append(_utc(world["next_event_at"]))
    later = [c for c in candidates if c > now]
    return (min(later) if later else None), len(later) < len(candidates)


async def _at_work(envs):
    """What the envs' servers have under way that takes real time, as their triggers state lists it (`at_work`)."""
    work = []
    for env in envs:
        if env.supports(TRIGGERS, "state"):
            work += (await env.invoke(TRIGGERS, "state")).get("at_work", [])
    return work


def _delivered_person(turn):
    """The person's messages this hook already delivered in this conversation, from its own records (a module global
    would outlive the run, and another conversation's records are not this one's)."""
    sent = set()
    for entry in turn.records():
        sent.update(entry.get("person_at", []))
    return sent


def _person_message(person, zone):
    """One line per message, oldest first, each saying when it was written, in the world's time zone."""
    return "\n".join(f"[{label_time(_iso(m['at']), zone)}] {m['text']}" for m in person)


async def _advance(env, target, past_work=False):
    """Advance ``env``'s clock to ``target``. Returns the work its clock refused to jump past, nothing once it is
    there; ``past_work`` has it jump anyway."""
    try:
        await env.invoke(CLOCK, "advance", {"virtual_time": _iso(target), **({"past_work": True} if past_work else {})})
    except Exception as e:
        if (refused := clock_refused_for_work(e)):
            return refused
        clock = await env.invoke(CLOCK, "state")
        if not (clock.get("armed") and _utc(clock["virtual_time"]) >= target):
            raise
    return []


async def _firing(envs):
    """Whether a trigger on any env still fires, or a deferred call its clock has reached is still to make."""
    for env in envs:
        if env.supports(TRIGGERS, "state"):
            clock, state = await env.invoke(CLOCK, "state"), await env.invoke(TRIGGERS, "state")
            now = _utc(clock["virtual_time"])
            if any(trigger_in_flight(row, now) for row in state["triggers"]) or due_deferred_calls(state):
                return True
    return False


async def _settle(turn, envs, timeout):
    """Wait until no trigger still fires (bar one waiting for a later time) and no deferred call the clock has reached
    is still to make, so what an event set off has landed. Returns the ids of the envs still firing when ``timeout``
    ran out, empty when all settled."""
    deadline = time.monotonic() + timeout
    waiting = {i for i, env in enumerate(envs) if env.supports(TRIGGERS, "state")}
    while waiting and time.monotonic() < deadline:
        for i in sorted(waiting):
            env = envs[i]
            clock, state = await env.invoke(CLOCK, "state"), await env.invoke(TRIGGERS, "state")
            now = _utc(clock["virtual_time"])
            if state.get("next_event_at") is not None and _utc(state["next_event_at"]) <= now:
                await _advance(env, now)
            elif not any(trigger_in_flight(row, now) for row in state["triggers"]) and not due_deferred_calls(state):
                waiting.discard(i)
        if waiting:
            turn.heartbeat()
            await asyncio.sleep(POLL_SECONDS)
    stuck = sorted(envs[i].env_id for i in waiting)
    if stuck:
        logger.warning(f"env(s) {stuck} still had triggers firing {timeout}s on")
    return stuck


def _end_spec(end_time):
    if isinstance(end_time, str) and end_time.startswith("P"):
        return "after", _duration(end_time)
    if isinstance(end_time, str):
        at = _utc(end_time)
        return "at", at
    raise ValueError(f"end_time {end_time!r} is neither an RFC 3339 instant with an offset nor a duration like 'P4D'")


def _end_instant(end_time, t0):
    if end_time is None:
        return None
    kind, value = _end_spec(end_time)
    return value if kind == "at" else t0 + value


def _duration(text):
    m = re.fullmatch(r"P(?:(\d+)W)?(?:(\d+)D)?(?:T(?:(\d+)H)?(?:(\d+)M)?(?:(\d+(?:\.\d+)?)S)?)?", text)
    if m is None or not any(m.groups()):
        raise ValueError(f"invalid ISO 8601 duration {text!r}")
    weeks, days, hours, minutes, seconds = (float(g or 0) for g in m.groups())
    return timedelta(weeks=weeks, days=days, hours=hours, minutes=minutes, seconds=seconds)


def _end(turn, reason, **detail):
    turn.record({"end": reason, **detail})
    return {"end": reason}


def _utc(text):
    at = datetime.fromisoformat(text.replace("Z", "+00:00"))
    if at.tzinfo is None:
        raise ValueError(f"{text!r} has no UTC offset")
    return at.astimezone(timezone.utc)


def _iso(value):
    return value.astimezone(timezone.utc).isoformat().replace("+00:00", "Z")
