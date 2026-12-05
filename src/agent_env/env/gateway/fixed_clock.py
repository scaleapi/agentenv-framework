"""Fixed mode (urn:agentenv:clock/v1 ``fixed``, FD-7183): task time that passes as the agent works.

A task whose clock is frozen (rate 0) lives through none of the agent's work otherwise: a turn takes no task time, and a
trigger due in the middle of one waits for the next. In fixed mode the clock stays frozen and the gateway moves it on by
a charge for each tool call the agent makes, once the call is answered, an error result included. The charge is the
``seconds_per_tool_call`` the mode was turned on with, which turning it on requires: above 0 and at most
``FIXED_MAX_SECONDS_PER_CALL`` (a day). The clock steps send ``FIXED_SECONDS_PER_CALL`` (60 s) unless the task sets its
own (``fixed_time_increment_on_tool_call_seconds``). The state's ``fixed`` block shows it as ``seconds_per_call``, null
while the mode is off.
The gateway's own ``get_time`` and ``stay_quiet`` cost nothing. A call refused as disabled, or one that raised, costs
nothing, and neither do model latency, thinking or retries, so every model sees the same world for the same work.

Who the agent is, the step that runs it says: it opens a work window naming the agent's roles before the agent's turn
and closes it after (prompt_agent around its conversation, always_on around each turn, nudges included), and a call is
charged only while a window naming its role is open. Every other caller, a setup script, a verifier, collect_artifacts,
a user sim, a contact, a trigger's own tool action or a post-turn hook that shows the control token, is never charged,
and neither is the agent's own call outside its window (a late call of a turn cut off), which the trajectory records as
``fixed_clock_outside_window``.

The task's clock step turns the mode on (``sync_env_clock`` or ``set_env_clock_rate`` with ``clock_mode: "fixed"``), on
an armed clock at rate 0; any later set_time, set_rate or clear turns it off, ending every open window, so a task
without clock_mode runs as it always has. The gateway charges a call with Clock.advance_by, through
``Gateway._change_clock``, then holds its answer until the world's work runnable now has landed (``Gateway._settle_world``:
every trigger fire at work, every state check a write set going, and every deferred call the clock has reached, with
what each sets going), so the agent's next call sees the world they changed. The barrier wait and the hold share one
budget per call, ``HOLD_SECONDS`` or a barrier's own longer timeout. A charge is decided as the call is answered and
made once its barriers settle, only if the window it was decided in is still open as it was: fixed mode ended meanwhile
(even if turned on again), the clock re-armed or the window closed (even if opened again by the same id) skips it
(``fixed_clock_skipped``), so a call can't charge a clock its run has stopped, or a timeline it wasn't made on.
"""
from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass
from typing import Any

from .clock import ClockError
from .constants import fixed_seconds_per_call_error
from .get_time import GET_TIME_TOOL_NAME
from .user_chat import STAY_QUIET_TOOL_NAME

# How long a charged call's answer may wait, its barriers and the hold together.
HOLD_SECONDS = 30.0
# Reading the time, or saying there is nothing to do, is not work: the gateway's own tools of these names.
FREE_TOOLS = frozenset({GET_TIME_TOOL_NAME, STAY_QUIET_TOOL_NAME})
# The windows closed lately whose totals a retried close answers again.
CLOSED_KEPT = 64


class FixedModeOff(ClockError):
    """A window asked for while fixed mode is off (409)."""


class WindowConflict(ClockError):
    """A window opened again with other roles (409)."""


class NoSuchWindow(ClockError):
    """A close naming a window the gateway never opened, or no longer remembers (404)."""


class ChargeLapsed(ClockError):
    """A charge decided as a call was answered whose window is gone by the time its barriers settled: fixed mode ended
    (set_time, set_rate, clear or turned off, even if turned on again since) or the window closed (even if opened again
    by the same id). The clock is not moved."""


@dataclass(frozen=True)
class Ticket:
    """What a charge decided as a call is answered must still find once the call's barriers settle: the mode's
    session, and each window that charged the call's role, by the serial it was opened with."""
    session: int
    windows: dict[str, int]


def parse_fixed_body(body) -> tuple[bool, float | None]:
    """Whether a ``fixed`` request turns fixed mode on, and the task seconds each charged call then costs (None to turn
    it off): a JSON object holding ``on``, true or false, and, exactly when it is true, ``seconds_per_tool_call``
    (``fixed_seconds_per_call_error``), and nothing else. Raises ClockError for anything else."""
    if not isinstance(body, dict):
        raise ClockError("body must be a JSON object")
    unknown = sorted(set(body) - {"on", "seconds_per_tool_call"})
    if unknown:
        raise ClockError(f"unknown fixed mode setting(s) {unknown}: fixed takes 'on' and, to turn it on, "
                         "'seconds_per_tool_call'")
    if not isinstance(body.get("on"), bool):
        raise ClockError("on must be true or false")
    if not body["on"]:
        if "seconds_per_tool_call" in body:
            raise ClockError("seconds_per_tool_call is what each call costs while fixed mode is on: turning it off "
                             "takes none")
        return False, None
    if "seconds_per_tool_call" not in body:
        raise ClockError("turning fixed mode on needs seconds_per_tool_call, the task seconds each charged tool call "
                         "moves the clock on")
    error = fixed_seconds_per_call_error(body["seconds_per_tool_call"])
    if error:
        raise ClockError(f"seconds_per_tool_call {error}")
    return True, float(body["seconds_per_tool_call"])


def parse_window_body(body, *, opening: bool) -> tuple[str, list[str]]:
    """A window request's id, and for an open its roles (each named once, in order): a JSON object holding a non-empty
    ``window`` and, to open, a non-empty ``roles`` list of role names, and nothing else. Raises ClockError otherwise."""
    if not isinstance(body, dict):
        raise ClockError("body must be a JSON object")
    allowed = {"window", "roles"} if opening else {"window"}
    unknown = sorted(set(body) - allowed)
    if unknown:
        raise ClockError(f"unknown window setting(s) {unknown}: takes {sorted(allowed)}")
    window = body.get("window")
    if not isinstance(window, str) or not window.strip():
        raise ClockError("window must be a non-empty string naming the window")
    if not opening:
        return window, []
    roles = body.get("roles")
    if not isinstance(roles, list) or not roles or not all(isinstance(r, str) and r.strip() for r in roles):
        raise ClockError("roles must be a non-empty list of the role names whose calls the window charges")
    return window, list(dict.fromkeys(r.strip() for r in roles))


class FixedClock:
    """The gateway's fixed mode: whether it is on and at what charge per call, the windows open (each the roles it
    charges and what it charged), and what it has charged, in all and by role, since the gateway started."""

    def __init__(self) -> None:
        self.on = False
        self.seconds_per_call: float | None = None  # what each charged call costs while on; None while off
        self.calls = 0
        self.virtual_seconds = 0.0
        self.by_role: dict[str, dict] = {}
        self._windows: dict[str, dict] = {}
        self._closed: OrderedDict[str, dict] = OrderedDict()
        self._seen: set[str] = set()  # every role a window named since the mode came on
        self._session = 0  # one more each time the mode is turned on or off
        self._opened = 0  # the serial of the last window opened

    def turn(self, on: bool, seconds_per_call: float | None = None) -> None:
        """Turn the mode on, each charged call then costing ``seconds_per_call`` (parse_fixed_body checked it), or off,
        which forgets the charge. Either way every open window ends, its totals kept for its close."""
        if on and seconds_per_call is None:
            raise ValueError("fixed mode is turned on with its charge per call")
        for window in list(self._windows):
            self._end(window)
        self._seen.clear()
        self.on = on
        self.seconds_per_call = float(seconds_per_call) if on else None
        self._session += 1

    def open(self, window: str, roles: list[str]) -> dict:
        """Open ``window`` charging ``roles``; opening it again with the same roles answers it as it stands. Raises
        FixedModeOff with the mode off, WindowConflict for an open one with other roles."""
        if not self.on:
            raise FixedModeOff("fixed mode is off: the clock step turns it on (clock_mode 'fixed'), and set_time, "
                              "set_rate or clear turn it off")
        mine = self._windows.get(window)
        if mine is not None:
            if mine["roles"] != roles:
                raise WindowConflict(f"window {window!r} is open for {mine['roles']}, not {roles}")
            return self._view(window, mine)
        self._closed.pop(window, None)
        self._opened += 1
        self._windows[window] = {"roles": roles, "calls": 0, "virtual_seconds": 0.0, "serial": self._opened}
        self._seen.update(roles)
        return self._view(window, self._windows[window])

    def close(self, window: str) -> dict:
        """Close ``window``: what it charged. A window already closed, by a close or by the mode turning off, answers the
        same again. Raises NoSuchWindow for one never opened, or closed too long ago to remember."""
        if window in self._windows:
            self._end(window)
        if window not in self._closed:
            raise NoSuchWindow(f"no work window {window!r}")
        return dict(self._closed[window])

    def cost(self, role: str, tool: str, native: bool) -> float | None:
        """What an answered call of ``tool`` by ``role`` costs, in task seconds: the charge per call the mode was turned
        on with; None when it costs nothing: the mode off, the gateway's own free tool (``native``), or no open window
        naming the role."""
        if not self.on or (native and tool in FREE_TOOLS) or not self.windows_of(role):
            return None
        return self.seconds_per_call

    def windows_of(self, role: str) -> list[str]:
        """The open windows that charge ``role``."""
        return [w for w, mine in self._windows.items() if role in mine["roles"]]

    def ticket(self, role: str) -> Ticket:
        """The session and the windows charging ``role`` now, for ``lapsed`` to check the charge against later."""
        return Ticket(self._session, {w: mine["serial"] for w, mine in self._windows.items() if role in mine["roles"]})

    def lapsed(self, ticket: Ticket) -> tuple[list[str], str | None]:
        """The windows of ``ticket`` still open as they were opened, and why the charge has lapsed when none is: the
        mode ended since (turned off, or off and on again), or each of them closed (or closed and opened again)."""
        if not self.on or ticket.session != self._session:
            return [], "fixed mode ended"
        windows = [w for w, serial in ticket.windows.items()
                   if (mine := self._windows.get(w)) is not None and mine["serial"] == serial]
        return windows, None if windows else "the call's window closed"

    def outside(self, role: str, tool: str, native: bool) -> bool:
        """Whether a call costs nothing only for being outside its windows: a role a window named since the mode came
        on, its tool not free, and no window naming it open now (a late call of a turn cut off)."""
        return self.on and role in self._seen and not (native and tool in FREE_TOOLS) and not self.windows_of(role)

    def record(self, role: str, seconds: float, windows: list[str]) -> None:
        """Count a charge, in all, for ``role`` and in each of ``windows``, the ones it was made in (``lapsed``)."""
        self.calls += 1
        self.virtual_seconds += seconds
        mine = self.by_role.setdefault(role, {"calls": 0, "virtual_seconds": 0.0})
        mine["calls"] += 1
        mine["virtual_seconds"] += seconds
        for window in windows:
            target = self._windows.get(window, self._closed.get(window))
            if target is not None:
                target["calls"] += 1
                target["virtual_seconds"] = round(target["virtual_seconds"] + seconds, 6)

    def state(self) -> dict:
        """Whether it is on, its charge per call (``seconds_per_call``, None while off), the windows open, then what it
        has charged (``calls``, ``virtual_seconds``), in all and by role."""
        return {"on": self.on, "seconds_per_call": self.seconds_per_call,
                "windows": [self._view(w, mine) for w, mine in self._windows.items()],
                "calls": self.calls, "virtual_seconds": round(self.virtual_seconds, 6),
                "by_role": {role: {"calls": t["calls"], "virtual_seconds": round(t["virtual_seconds"], 6)}
                            for role, t in self.by_role.items()}}

    def _end(self, window: str) -> None:
        self._closed[window] = self._view(window, self._windows.pop(window))
        self._closed.move_to_end(window)
        while len(self._closed) > CLOSED_KEPT:
            self._closed.popitem(last=False)

    @staticmethod
    def _view(window: str, mine: dict[str, Any]) -> dict:
        return {"window": window, "roles": list(mine["roles"]), "calls": mine["calls"],
                "virtual_seconds": round(mine["virtual_seconds"], 6)}
