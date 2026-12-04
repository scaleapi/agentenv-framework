"""The clock setup steps' ``clock_mode`` (sync_env_clock, set_env_clock_rate), FD-7183.

Unset, the default, the clock runs at the step's rate, as it always has. ``"work"`` is work mode: the clock is frozen
(rate 0) and the gateway moves it on by a fixed charge for each tool call the agent makes (clock/v1 ``work``,
``agent_env.env.gateway.work_clock``), so the agent's work takes task time and thinking or model latency take none. A
rate other than 0 with it is an error. A later set_time or set_rate without it (sync_env_clock, or set_env_clock_rate to
0 after the agent's last prompt_agent) leaves work mode.
"""
from __future__ import annotations

from typing import Any, Optional

import httpx

from agent_env.env.gateway.constants import CLOCK_WORK_MODE, EXT_CLOCK_URI, WORK_SECONDS_PER_CALL
from agent_env.task_step.context import StepContextError

CLOCK_MODES = (CLOCK_WORK_MODE,)
_MAX_ERROR_CHARS = 300


def clock_mode_rate(step_type: str, clock_mode: Any, rate: Any, default: Optional[float]) -> Any:
    """The rate a clock step runs the clock at: ``rate``, or when it is None, 0 in work mode and else ``default``.
    Raises ValueError for a clock_mode other than None or ``"work"``, and for work mode with a rate other than 0."""
    if clock_mode is not None and (not isinstance(clock_mode, str) or clock_mode not in CLOCK_MODES):
        raise ValueError(f"{step_type}: clock_mode must be {' or '.join(repr(m) for m in CLOCK_MODES)}, or left out "
                         f"for a clock that runs at its rate; got {clock_mode!r}")
    if rate is None:
        return 0 if clock_mode == CLOCK_WORK_MODE else default
    if clock_mode == CLOCK_WORK_MODE and (isinstance(rate, bool) or not isinstance(rate, (int, float)) or rate != 0):
        raise ValueError(f"{step_type}: clock_mode 'work' runs the clock at rate 0, moving it on "
                         f"{WORK_SECONDS_PER_CALL:g} s for each of the agent's tool calls; got "
                         f"virtual_seconds_per_real_second={rate!r}: leave it out or set 0")
    return rate


def require_work(deployed, env_id: str) -> None:
    """Refuse, before the clock is touched, work mode on a gateway whose stored card offers no clock/v1 work. A
    record that kept no card is left to the clock call, which says so."""
    if deployed.environment_card and not deployed.supports(EXT_CLOCK_URI, "work"):
        raise StepContextError(f"env '{env_id}': clock_mode 'work' needs its gateway's {EXT_CLOCK_URI} work, which its "
                               "card does not offer; put the gateway env again (agent-env env gateway put) and redeploy")


async def start_work(deployed, env_id: str, timeout: int) -> dict:
    """Turn work mode on at ``deployed``'s gateway, its clock armed at rate 0; the gateway's work block."""
    try:
        answer = await deployed.invoke(EXT_CLOCK_URI, "work", {"on": True}, timeout=timeout)
    except httpx.HTTPStatusError as e:
        raise RuntimeError(f"env '{env_id}': turning work mode on failed (HTTP {e.response.status_code}): "
                           f"{e.response.text[:_MAX_ERROR_CHARS]}") from e
    return (answer or {}).get("work") or {}
