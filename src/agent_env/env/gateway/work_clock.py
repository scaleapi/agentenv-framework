"""Work mode (urn:agentenv:clock/v1 ``work``, FD-7183): task time that passes as the agent works.

A task whose clock is frozen (rate 0) lives through none of the agent's work otherwise: a turn takes no task time, and a
trigger due in the middle of one waits for the next. In work mode the clock stays frozen and the gateway moves it on by
``WORK_SECONDS_PER_CALL`` for each tool call the agent makes, once the call is answered, an error result included.
``get_time`` and ``stay_quiet`` cost nothing. A call refused as disabled, or one that raised, costs nothing, and neither
do model latency, thinking or retries, so every model sees the same world for the same work.

The agent is the trigger engine's: the roles whose calls provoke triggers (``watch_roles``, ``default`` when none were
registered) less every trigger executor's (``TriggerEngine.agent_roles``). Every other caller, a setup or verifier
step, a user sim, a contact, a trigger's own tool action or a post-turn hook, is never charged.

The task's clock step turns it on (``sync_env_clock`` or ``set_env_clock_rate`` with ``clock_mode: "work"``), on an
armed clock at rate 0; any later set_time, set_rate or clear turns it off, so a task without clock_mode runs as it always
has. The gateway charges a call with Clock.advance_by, through ``Gateway._change_clock``, then holds its answer until the
time triggers the charge made due have landed, each fire ended or waiting on a later task time, or ``HOLD_SECONDS`` have
passed (``TriggerEngine.settle_due``), so the agent's next call sees the world they changed.
"""
from __future__ import annotations

from typing import Callable, Iterable

from .clock import ClockError
from .constants import WORK_SECONDS_PER_CALL
from .get_time import GET_TIME_TOOL_NAME
from .user_chat import STAY_QUIET_TOOL_NAME

# How long a charged call's answer may wait for the time triggers its charge made due.
HOLD_SECONDS = 30.0
# Reading the time, or saying there is nothing to do, is not work.
FREE_TOOLS = frozenset({GET_TIME_TOOL_NAME, STAY_QUIET_TOOL_NAME})


def parse_work_body(body) -> bool:
    """Whether a ``work`` request turns work mode on: a JSON object holding ``on``, true or false, and nothing else.
    Raises ClockError for anything else."""
    if not isinstance(body, dict):
        raise ClockError("body must be a JSON object")
    unknown = sorted(set(body) - {"on"})
    if unknown:
        raise ClockError(f"unknown work setting(s) {unknown}: work takes only 'on' (the charge per call is fixed at "
                         f"{WORK_SECONDS_PER_CALL:g} s)")
    if not isinstance(body.get("on"), bool):
        raise ClockError("on must be true or false")
    return body["on"]


class WorkClock:
    """The gateway's work mode: whether it is on, who it counts (``agent_roles``, asked at each call, so triggers
    registered after it was turned on count), and what it has charged, in all and by role, since the gateway started."""

    def __init__(self, agent_roles: Callable[[], Iterable[str]]) -> None:
        self._agent_roles = agent_roles
        self.on = False
        self.calls = 0
        self.virtual_seconds = 0.0
        self.by_role: dict[str, dict] = {}

    def roles(self) -> list[str]:
        return sorted(self._agent_roles())

    def cost(self, role: str, tool: str) -> float | None:
        """What an answered call of ``tool`` by ``role`` costs, in task seconds; None when it costs nothing (work mode
        off, a role that isn't the agent's, a free tool)."""
        if not self.on or tool in FREE_TOOLS or role not in set(self._agent_roles()):
            return None
        return WORK_SECONDS_PER_CALL

    def record(self, role: str, seconds: float) -> None:
        self.calls += 1
        self.virtual_seconds += seconds
        mine = self.by_role.setdefault(role, {"calls": 0, "virtual_seconds": 0.0})
        mine["calls"] += 1
        mine["virtual_seconds"] += seconds

    def state(self) -> dict:
        """Whether it is on, its charge per call, the roles it counts now, then what it has charged (``calls``,
        ``virtual_seconds``), in all and by role."""
        return {"on": self.on, "seconds_per_call": WORK_SECONDS_PER_CALL, "roles": self.roles(),
                "calls": self.calls, "virtual_seconds": round(self.virtual_seconds, 6),
                "by_role": {role: {"calls": t["calls"], "virtual_seconds": round(t["virtual_seconds"], 6)}
                            for role, t in self.by_role.items()}}
