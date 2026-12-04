"""The clock setup steps' ``clock_mode`` (sync_env_clock, set_env_clock_rate), and the work window the steps that run
the agent open in it, FD-7183.

Unset, the default, the clock runs at the step's rate, as it always has. ``"fixed"`` is fixed mode: the clock is frozen
(rate 0) and the gateway moves it on by a fixed charge for each tool call the agent makes inside a work window (clock/v1
``fixed``, ``agent_env.env.gateway.fixed_clock``), so the agent's work takes task time and thinking or model latency take
none. A rate other than 0 with it is an error. A later set_time or set_rate without it (sync_env_clock, or
set_env_clock_rate to 0 after the agent's last prompt_agent) leaves fixed mode.

The clock step only turns the mode on; who the agent is, the step that runs it says. prompt_agent opens a window for
its agent's role around its conversation (``agent_work_window``) and always_on one around each of the agent's turns, so
a setup script, a verifier, collect_artifacts or a user sim calling the same gateway before, between or after is never
charged. A window that can't be closed fails the step as an infrastructure error (``WorkWindowError``), since it
would charge whoever calls after. Which env is in fixed mode the run's ``clock_configurations`` say
(``fixed_mode_envs``), so a task that never names the mode makes no window call at all. One env in fixed mode at most: two clocks charged for the same calls would
drift apart, and their totals would match neither.
"""
from __future__ import annotations

import logging
import uuid
from contextlib import asynccontextmanager
from typing import Any, AsyncIterator, Optional

import httpx

from agent_env.env.gateway.constants import CLOCK_FIXED_MODE, EXT_CLOCK_URI, FIXED_SECONDS_PER_CALL
from agent_env.task_step.context import INFRA_ERROR, AgentTurnInfraError, StepContextError

logger = logging.getLogger(__name__)

CLOCK_MODES = (CLOCK_FIXED_MODE,)
FIXED_METHODS = ("fixed", "open_work_window", "close_work_window")
WORK_WINDOWS_KEY = "work_windows"  # context.metadata: each window a step opened, with what it charged
_WINDOW_TIMEOUT_S = 30
_MAX_ERROR_CHARS = 300


def clock_mode_rate(step_type: str, clock_mode: Any, rate: Any, default: Optional[float]) -> Any:
    """The rate a clock step runs the clock at: ``rate``, or when it is None, 0 in fixed mode and else ``default``.
    Raises ValueError for a clock_mode other than None or ``"fixed"``, and for fixed mode with a rate other than 0."""
    if clock_mode is not None and (not isinstance(clock_mode, str) or clock_mode not in CLOCK_MODES):
        raise ValueError(f"{step_type}: clock_mode must be {' or '.join(repr(m) for m in CLOCK_MODES)}, or left out "
                         f"for a clock that runs at its rate; got {clock_mode!r}")
    if rate is None:
        return 0 if clock_mode == CLOCK_FIXED_MODE else default
    if clock_mode == CLOCK_FIXED_MODE and (isinstance(rate, bool) or not isinstance(rate, (int, float)) or rate != 0):
        raise ValueError(f"{step_type}: clock_mode 'fixed' runs the clock at rate 0, moving it on "
                         f"{FIXED_SECONDS_PER_CALL:g} s for each of the agent's tool calls; got "
                         f"virtual_seconds_per_real_second={rate!r}: leave it out or set 0")
    return rate


def require_fixed(deployed, env_id: str) -> None:
    """Refuse, before the clock is touched, fixed mode on a gateway whose stored card offers no clock/v1 fixed or work
    windows. A record that kept no card is left to the clock call, which says so."""
    missing = [m for m in FIXED_METHODS if not deployed.supports(EXT_CLOCK_URI, m)] if deployed.environment_card else []
    if missing:
        raise StepContextError(f"env '{env_id}': clock_mode 'fixed' needs its gateway's {EXT_CLOCK_URI} "
                               f"{', '.join(missing)}, which its card does not offer; put the gateway env again "
                               "(agent-env env gateway put) and redeploy")


async def start_fixed(deployed, env_id: str, timeout: int) -> dict:
    """Turn fixed mode on at ``deployed``'s gateway, its clock armed at rate 0; the gateway's fixed block."""
    try:
        answer = await deployed.invoke(EXT_CLOCK_URI, "fixed", {"on": True}, timeout=timeout)
    except httpx.HTTPStatusError as e:
        raise RuntimeError(f"env '{env_id}': turning fixed mode on failed (HTTP {e.response.status_code}): "
                           f"{e.response.text[:_MAX_ERROR_CHARS]}") from e
    return (answer or {}).get("fixed") or {}


def fixed_mode_envs(context) -> list:
    """The deployed envs whose clock the run left in fixed mode: those whose latest clock step, by env and deployment,
    put it there (``clock_mode: "fixed"``). A clock step's record that names no deployment counts for every deployment
    of its env."""
    configurations = context.metadata.get("clock_configurations") or []
    envs = []
    for deployed in context.deployed_envs:
        step = (deployed.metadata or {}).get("deploy_step_id")
        latest = None
        for c in configurations:
            if c.get("env_id") == deployed.env_id and c.get("deploy_step_id") in (None, step):
                latest = c
        if latest is not None and latest.get("clock_mode") == CLOCK_FIXED_MODE:
            envs.append(deployed)
    return envs


def one_fixed_mode_env(context, step: str) -> Optional[Any]:
    """The deployed env in fixed mode, or None; StepContextError for more than one."""
    envs = fixed_mode_envs(context)
    if len(envs) > 1:
        raise StepContextError(f"{step}: fixed mode is on at more than one env's clock "
                               f"({', '.join(e.env_id for e in envs)}), each charged the agent's tool calls: their task "
                               "times would drift apart and no total would match either; put one clock in fixed mode")
    return envs[0] if envs else None


# The error_code of a run whose agent's work window couldn't be opened or closed, beside error_type infra_error.
WORK_WINDOW_ERROR_CODE = "agent_env.work_window_failed"


class WorkWindowError(AgentTurnInfraError):
    """The agent's work window could not be opened, or, worse, closed: one left open would charge whoever calls with
    its roles after the agent (a verifier's or collect_artifacts' header-less reads, for the default role) and move the
    world on under the grading, so the run says nothing about the agent. An infrastructure failure, which a
    retry_config can redo; the run is recorded as one (error_type infra_error, ``WORK_WINDOW_ERROR_CODE``), so a
    verifier the task runs all the same (``fail_task_on_error`` off) doesn't grade what the agent did."""


@asynccontextmanager
async def agent_work_window(context, step_id: str, roles: list[str]) -> AsyncIterator[Optional[str]]:
    """A work window naming ``roles`` held open on the env in fixed mode, if there is one, around the agent's work:
    yields the window's id, or None with no env in fixed mode, or with fixed mode already ended there (409, logged).
    Closed however the work ends, and what it charged recorded under ``context.metadata["work_windows"]``. Fails
    closed: a close that still fails after a retry saves the step's responses as an infrastructure failure
    (``_saved_as_infra``) and raises WorkWindowError once the agent's work is done; when the work itself raised, that
    error stays the one raised, the close's failure logged and noted on it. Refuses more than one env in fixed mode."""
    env = one_fixed_mode_env(context, step_id)
    if env is None:
        yield None
        return
    window = f"{step_id}:{uuid.uuid4().hex[:12]}"
    try:
        await _window_call(env, "open_work_window", {"window": window, "roles": list(roles)})
    except httpx.HTTPStatusError as e:
        if e.response.status_code != 409:
            raise WorkWindowError(f"{step_id}: opening the agent's work window on env '{env.env_id}' failed (HTTP "
                                  f"{e.response.status_code}): {e.response.text[:_MAX_ERROR_CHARS]}") from e
        logger.warning(f"{step_id}: env '{env.env_id}' refused the agent's work window "
                       f"({e.response.text[:_MAX_ERROR_CHARS]}); the agent's work takes no task time")
        yield None
        return
    except Exception as e:
        raise WorkWindowError(f"{step_id}: opening the agent's work window on env '{env.env_id}' failed: "
                              f"{type(e).__name__}: {str(e)[:_MAX_ERROR_CHARS]}") from e
    try:
        yield window
    except BaseException as error:
        try:
            await _close_window(context, env, step_id, window, roles)
        except WorkWindowError as close_error:
            logger.error(str(close_error))
            error.add_note(str(close_error))
        raise
    await _close_window(context, env, step_id, window, roles)


async def _close_window(context, env, step_id: str, window: str, roles: list[str]) -> None:
    """Close ``window`` and record what it charged; WorkWindowError when it can't be closed, a retry included."""
    try:
        answer = await _window_call(env, "close_work_window", {"window": window})
    except Exception as e:
        detail = (f"HTTP {e.response.status_code}: {e.response.text[:_MAX_ERROR_CHARS]}"
                  if isinstance(e, httpx.HTTPStatusError) else f"{type(e).__name__}: {str(e)[:_MAX_ERROR_CHARS]}")
        error = WorkWindowError(f"{step_id}: closing the agent's work window {window!r} on env '{env.env_id}' failed "
                                f"({detail}): it may still charge calls made after the agent, so the run is not "
                                "graded")
        _saved_as_infra(context, step_id, str(error))
        raise error from e
    mine = (answer or {}).get("window") or {}
    context.metadata.setdefault(WORK_WINDOWS_KEY, []).append({
        "step_id": step_id, "env_id": env.env_id, "window": window, "roles": list(roles),
        "calls": mine.get("calls", 0), "virtual_seconds": mine.get("virtual_seconds", 0.0)})
    if not ((answer or {}).get("fixed") or {}).get("on", True):
        logger.warning(f"{step_id}: env '{env.env_id}' left fixed mode during the agent's work; the window counts what "
                       "it charged until then")


def work_window_failed(response) -> bool:
    """Whether ``response`` was saved as its agent's work window failing (error_type infra_error,
    ``WORK_WINDOW_ERROR_CODE``): the gateway's failure, not the agent's, so a verifier leaves the run ungraded
    (``always_on.ended_on_infra_failure``) rather than scoring it 0 as any other failed prompt_agent turn."""
    return response is not None and (response.error_type, response.error_code) == (INFRA_ERROR, WORK_WINDOW_ERROR_CODE)


def _saved_as_infra(context, step_id: str, message: str) -> None:
    """The responses ``step_id`` saved, marked an infrastructure failure (error_type infra_error,
    ``WORK_WINDOW_ERROR_CODE``): what the agent said stands, but a verifier leaves it ungraded
    (``work_window_failed``) rather than check it against a world its window may have moved on. An agent error the
    response had is kept in the message."""
    for response in context.prompt_responses:
        if response.step_id != step_id:
            continue
        before = (f" (before it: {response.error_type}"
                  + (f": {response.error_message}" if response.error_message else "") + ")") if response.error_type else ""
        response.error_type, response.error_code = INFRA_ERROR, WORK_WINDOW_ERROR_CODE
        response.error_message = message + before


async def _window_call(env, method: str, params: dict) -> Any:
    """A window call, made once more after a failure that isn't the gateway's own answer to it (a 4xx): both are safe
    to repeat."""
    try:
        return await env.invoke(EXT_CLOCK_URI, method, params, timeout=_WINDOW_TIMEOUT_S)
    except httpx.HTTPStatusError as e:
        if e.response.status_code < 500:
            raise
        logger.warning(f"{method} on env '{env.env_id}' failed (HTTP {e.response.status_code}); trying once more")
    except Exception as e:
        logger.warning(f"{method} on env '{env.env_id}' failed ({type(e).__name__}: {e}); trying once more")
    return await env.invoke(EXT_CLOCK_URI, method, params, timeout=_WINDOW_TIMEOUT_S)
