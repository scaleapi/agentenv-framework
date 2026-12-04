"""The clock setup steps' ``clock_mode`` (sync_env_clock, set_env_clock_rate), and the work window the steps that run
the agent open in it, FD-7183.

Unset, the default, the clock runs at the step's rate, as it always has. ``"work"`` is work mode: the clock is frozen
(rate 0) and the gateway moves it on by a fixed charge for each tool call the agent makes inside a work window (clock/v1
``work``, ``agent_env.env.gateway.work_clock``), so the agent's work takes task time and thinking or model latency take
none. A rate other than 0 with it is an error. A later set_time or set_rate without it (sync_env_clock, or
set_env_clock_rate to 0 after the agent's last prompt_agent) leaves work mode.

The clock step only turns the mode on; who the agent is, the step that runs it says. prompt_agent opens a window for
its agent's role around its conversation (``agent_work_window``) and always_on one around each of the agent's turns, so
a setup script, a verifier, collect_artifacts or a user sim calling the same gateway before, between or after is never
charged. Which env is in work mode the run's ``clock_configurations`` say (``work_mode_envs``), so a task that never
names the mode makes no window call at all. One env in work mode at most: two clocks charged for the same calls would
drift apart, and their totals would match neither.
"""
from __future__ import annotations

import logging
import uuid
from contextlib import asynccontextmanager
from typing import Any, AsyncIterator, Optional

import httpx

from agent_env.env.gateway.constants import CLOCK_WORK_MODE, EXT_CLOCK_URI, WORK_SECONDS_PER_CALL
from agent_env.task_step.context import StepContextError

logger = logging.getLogger(__name__)

CLOCK_MODES = (CLOCK_WORK_MODE,)
WORK_METHODS = ("work", "open_work_window", "close_work_window")
WORK_WINDOWS_KEY = "work_windows"  # context.metadata: each window a step opened, with what it charged
_WINDOW_TIMEOUT_S = 30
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
    """Refuse, before the clock is touched, work mode on a gateway whose stored card offers no clock/v1 work or work
    windows. A record that kept no card is left to the clock call, which says so."""
    missing = [m for m in WORK_METHODS if not deployed.supports(EXT_CLOCK_URI, m)] if deployed.environment_card else []
    if missing:
        raise StepContextError(f"env '{env_id}': clock_mode 'work' needs its gateway's {EXT_CLOCK_URI} "
                               f"{', '.join(missing)}, which its card does not offer; put the gateway env again "
                               "(agent-env env gateway put) and redeploy")


async def start_work(deployed, env_id: str, timeout: int) -> dict:
    """Turn work mode on at ``deployed``'s gateway, its clock armed at rate 0; the gateway's work block."""
    try:
        answer = await deployed.invoke(EXT_CLOCK_URI, "work", {"on": True}, timeout=timeout)
    except httpx.HTTPStatusError as e:
        raise RuntimeError(f"env '{env_id}': turning work mode on failed (HTTP {e.response.status_code}): "
                           f"{e.response.text[:_MAX_ERROR_CHARS]}") from e
    return (answer or {}).get("work") or {}


def work_mode_envs(context) -> list:
    """The deployed envs whose clock the run left in work mode: those whose latest clock step, by env and deployment,
    put it there (``clock_mode: "work"``). A clock step's record that names no deployment counts for every deployment
    of its env."""
    configurations = context.metadata.get("clock_configurations") or []
    envs = []
    for deployed in context.deployed_envs:
        step = (deployed.metadata or {}).get("deploy_step_id")
        latest = None
        for c in configurations:
            if c.get("env_id") == deployed.env_id and c.get("deploy_step_id") in (None, step):
                latest = c
        if latest is not None and latest.get("clock_mode") == CLOCK_WORK_MODE:
            envs.append(deployed)
    return envs


def one_work_mode_env(context, step: str) -> Optional[Any]:
    """The deployed env in work mode, or None; StepContextError for more than one."""
    envs = work_mode_envs(context)
    if len(envs) > 1:
        raise StepContextError(f"{step}: work mode is on at more than one env's clock "
                               f"({', '.join(e.env_id for e in envs)}), each charged the agent's tool calls: their task "
                               "times would drift apart and no total would match either; put one clock in work mode")
    return envs[0] if envs else None


@asynccontextmanager
async def agent_work_window(context, step_id: str, roles: list[str]) -> AsyncIterator[Optional[str]]:
    """A work window naming ``roles`` held open on the env in work mode, if there is one, around the agent's work:
    yields the window's id, or None with no env in work mode, or with work mode already ended there (logged). Closed
    however the work ends; what it charged is recorded under ``context.metadata["work_windows"]``. A close that fails
    is logged, not raised, so it never replaces the agent's own error. Refuses more than one env in work mode."""
    env = one_work_mode_env(context, step_id)
    if env is None:
        yield None
        return
    window = f"{step_id}:{uuid.uuid4().hex[:12]}"
    try:
        await _window_call(env, "open_work_window", {"window": window, "roles": list(roles)})
    except httpx.HTTPStatusError as e:
        if e.response.status_code != 409:
            raise RuntimeError(f"env '{env.env_id}': opening the agent's work window failed (HTTP "
                               f"{e.response.status_code}): {e.response.text[:_MAX_ERROR_CHARS]}") from e
        logger.warning(f"{step_id}: env '{env.env_id}' refused the agent's work window "
                       f"({e.response.text[:_MAX_ERROR_CHARS]}); the agent's work takes no task time")
        yield None
        return
    try:
        yield window
    finally:
        try:
            answer = await _window_call(env, "close_work_window", {"window": window})
        except Exception as e:
            logger.warning(f"{step_id}: closing the agent's work window {window!r} on env '{env.env_id}' failed: "
                           f"{type(e).__name__}: {str(e)[:_MAX_ERROR_CHARS]}")
        else:
            mine = (answer or {}).get("window") or {}
            context.metadata.setdefault(WORK_WINDOWS_KEY, []).append({
                "step_id": step_id, "env_id": env.env_id, "window": window, "roles": list(roles),
                "calls": mine.get("calls", 0), "virtual_seconds": mine.get("virtual_seconds", 0.0)})
            if not ((answer or {}).get("work") or {}).get("on", True):
                logger.warning(f"{step_id}: env '{env.env_id}' left work mode during the agent's work; the window "
                               "counts what it charged until then")


async def _window_call(env, method: str, params: dict) -> Any:
    """A window call, made once more after a failure that isn't the gateway's answer: both are safe to repeat."""
    try:
        return await env.invoke(EXT_CLOCK_URI, method, params, timeout=_WINDOW_TIMEOUT_S)
    except httpx.HTTPStatusError:
        raise
    except Exception as e:
        logger.warning(f"{method} on env '{env.env_id}' failed ({type(e).__name__}: {e}); trying once more")
        return await env.invoke(EXT_CLOCK_URI, method, params, timeout=_WINDOW_TIMEOUT_S)
