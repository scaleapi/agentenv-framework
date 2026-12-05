"""The clock setup steps' ``clock_mode`` (sync_env_clock, set_env_clock_rate), and the work window the steps that run
the agent open in it, FD-7183.

Unset, the default, the clock runs at the step's rate, as it always has. ``"fixed"`` is fixed mode: the clock is frozen
(rate 0) and the gateway moves it on by a charge for each tool call the agent makes inside a work window (clock/v1
``fixed``, ``agent_env.env.gateway.fixed_clock``), so the agent's work takes task time and thinking or model latency take
none. A rate other than 0 with it is an error. The charge defaults to 60 s (``FIXED_SECONDS_PER_CALL``), and a task may
set it with the step's ``fixed_time_increment_on_tool_call_seconds`` (``fixed_increment``): a number of seconds above 0
and at most a day, checked at load as the gateway checks it, and accepted only with ``clock_mode: "fixed"``. The step
sends it to the gateway as it turns the mode on (``start_fixed``) and records it in ``clock_configurations`` beside
``clock_mode``. A later set_time or set_rate without it (sync_env_clock, or set_env_clock_rate to 0 after the agent's
last prompt_agent) leaves fixed mode.

The clock step only turns the mode on; who the agent is, the step that runs it says. prompt_agent opens a window for
its agent's roles around its conversation (``agent_work_window``) and always_on one around each of the agent's turns,
so a setup script, a verifier, collect_artifacts or a user sim calling the same gateway before, between or after is
never charged. An agent with no role of its own is charged as two roles (``agent_window_roles``): the default role its
MCP calls take, and the one its generated MCP CLI sends (``DEFAULT_CLI_ROLE``), since deploy_agent sets the CLI's
role only for an agent that has one. A window that can't be closed fails the step as an infrastructure error
(``WorkWindowError``), since it would charge whoever calls after. Which env is in fixed mode the run's
``clock_configurations`` say (``fixed_mode_envs``), so a task that never names the mode makes no window call at all.
One env in fixed mode at most: two clocks charged for the same calls would drift apart, and their totals would match
neither.

A window that may still be open after its step (its close failed, or its open lost its answer and the close sent after
it failed too) is recorded in ``context.metadata["work_windows_left_open"]`` (``record_left_open``), and the next step to
open a window on that env closes it first (``close_left_open``), as it does any window the gateway shows open under its
own step id: one an earlier attempt of the same step left, whose record a retry's rollback or a dead worker took with
it. One that can't be closed fails that step too, before its agent starts. The gateway doesn't close them itself on the
next open: two windows naming the same role may be open at once on purpose (two prompt_agent steps the task runs side
by side, their agents on the same role), and each must go on charging until its own step closes it.
"""
from __future__ import annotations

import logging
import re
import uuid
from contextlib import asynccontextmanager
from typing import Any, AsyncIterator, Awaitable, Callable, Optional

import httpx

from agent_env.env.gateway.constants import (
    CLOCK_FIXED_MODE,
    DEFAULT_ROLE,
    EXT_CLOCK_URI,
    FIXED_SECONDS_PER_CALL,
    fixed_seconds_per_call_error,
)
from agent_env.task_step.context import INFRA_ERROR, AgentTurnInfraError, StepContextError
from agent_env.task_step.task_steps.mcp_cli_builder.codegen import DEFAULT_CLI_ROLE

logger = logging.getLogger(__name__)

CLOCK_MODES = (CLOCK_FIXED_MODE,)
INCREMENT_FIELD = "fixed_time_increment_on_tool_call_seconds"  # a clock step's charge per call in fixed mode
FIXED_METHODS = ("fixed", "open_work_window", "close_work_window")
WORK_WINDOWS_KEY = "work_windows"  # context.metadata: each window a step opened, with what it charged
LEFT_OPEN_KEY = "work_windows_left_open"  # context.metadata: each window a step couldn't be sure it closed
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
        raise ValueError(f"{step_type}: clock_mode 'fixed' runs the clock at rate 0, moving it on by a charge for each "
                         f"of the agent's tool calls ({INCREMENT_FIELD}, {FIXED_SECONDS_PER_CALL:g} s by default); got "
                         f"virtual_seconds_per_real_second={rate!r}: leave it out or set 0")
    return rate


def fixed_increment(step_type: str, clock_mode: Any, seconds: Any) -> Any:
    """A clock step's ``fixed_time_increment_on_tool_call_seconds``, as given: None, unset, for the default charge;
    else the task seconds each of the agent's charged tool calls takes in fixed mode. Raises ValueError for one set
    without ``clock_mode: "fixed"``, and for one the gateway would refuse (``fixed_seconds_per_call_error``)."""
    if seconds is None:
        return None
    if clock_mode != CLOCK_FIXED_MODE:
        raise ValueError(f"{step_type}: {INCREMENT_FIELD} is the task time each of the agent's tool calls takes in "
                         f"fixed mode, so it needs clock_mode 'fixed'; got clock_mode={clock_mode!r}")
    error = fixed_seconds_per_call_error(seconds)
    if error:
        raise ValueError(f"{step_type}: {INCREMENT_FIELD} {error}")
    return seconds


def seconds_per_call(increment: Optional[float]) -> float:
    """What each charged call costs for a step's ``fixed_time_increment_on_tool_call_seconds``: it, or
    ``FIXED_SECONDS_PER_CALL`` unset."""
    return FIXED_SECONDS_PER_CALL if increment is None else float(increment)


def require_fixed(deployed, env_id: str) -> None:
    """Refuse, before the clock is touched, fixed mode on a gateway whose stored card offers no clock/v1 fixed or work
    windows. A record that kept no card is left to the clock call, which says so."""
    missing = [m for m in FIXED_METHODS if not deployed.supports(EXT_CLOCK_URI, m)] if deployed.environment_card else []
    if missing:
        raise StepContextError(f"env '{env_id}': clock_mode 'fixed' needs its gateway's {EXT_CLOCK_URI} "
                               f"{', '.join(missing)}, which its card does not offer; put the gateway env again "
                               "(agent-env env gateway put) and redeploy")


async def start_fixed(deployed, env_id: str, timeout: int, seconds: float) -> dict:
    """Turn fixed mode on at ``deployed``'s gateway, its clock armed at rate 0, each of the agent's charged tool calls
    then moving the clock on ``seconds`` (``seconds_per_call``); the gateway's fixed block."""
    try:
        answer = await deployed.invoke(EXT_CLOCK_URI, "fixed", {"on": True, "seconds_per_tool_call": seconds},
                                       timeout=timeout)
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


def agent_window_roles(agent) -> list[str]:
    """The roles a work window names for ``agent``: its own role; for an agent with none, the gateway's default role,
    which its MCP calls take (they carry no role header), and the generated MCP CLI's ``DEFAULT_CLI_ROLE``, which the
    CLI sends when deploy_agent set it no AGENT_ENV_ROLE, as it does for an agent with no role."""
    return [agent.role] if agent.role else [DEFAULT_ROLE, DEFAULT_CLI_ROLE]


def opened_by(window: str, step_id: str) -> bool:
    """Whether ``window`` is an id a work window of step ``step_id`` is opened with: prompt_agent's
    ``<step id>:<hex>``, or always_on's ``<step id>:wake-<n>:<hex>``."""
    return re.fullmatch(rf"{re.escape(step_id)}:(?:wake-\d+:)?[0-9a-f]+", window) is not None


def record_left_open(context, step_id: str, env, window: str, error: str) -> None:
    """Record ``window``, which ``step_id`` opened on ``env``, as maybe still open there: its close failed, or its open
    failed and so did the close sent after it. The next step to open a window on ``env`` closes it first
    (``close_left_open``)."""
    left = context.metadata.setdefault(LEFT_OPEN_KEY, [])
    if not any(entry.get("window") == window for entry in left):
        left.append({"step_id": step_id, "env_id": env.env_id,
                     "deploy_step_id": (env.metadata or {}).get("deploy_step_id"), "window": window,
                     "error": error[:_MAX_ERROR_CHARS * 2]})


def _recorded_on(context, env) -> list[str]:
    """The windows recorded as left open on ``env``: this env id, this deployment."""
    step = (env.metadata or {}).get("deploy_step_id")
    return [e["window"] for e in context.metadata.get(LEFT_OPEN_KEY) or []
            if e.get("env_id") == env.env_id and e.get("deploy_step_id") == step]


def _forget_left_open(context, window: str) -> None:
    left = context.metadata.get(LEFT_OPEN_KEY)
    if left:
        left[:] = [e for e in left if e.get("window") != window]


def windows_in(fixed: Optional[dict]) -> list[str]:
    """The ids of the windows a clock state's fixed block shows open."""
    return [w["window"] for w in (fixed or {}).get("windows") or [] if isinstance(w, dict) and w.get("window")]


async def close_left_open(context, env, step_id: str, open_windows: list[str],
                          close: Callable[[str], Awaitable[Any]]) -> None:
    """Before ``step_id`` opens a work window on ``env``, close (``close``) each window left open there: those the run
    recorded (``record_left_open``), and those of ``open_windows`` (the gateway's) that an earlier attempt of this same
    step opened, whose record a retry's rollback or a dead worker took with it. A step never runs beside itself, so
    such a window is no live one. A 404 is a window already gone. Raises WorkWindowError when one can't be closed: it
    would go on charging its roles beside the step's own window, and after it."""
    for window in dict.fromkeys(_recorded_on(context, env) + [w for w in open_windows if opened_by(w, step_id)]):
        try:
            await close(window)
        except Exception as e:
            if not (isinstance(e, httpx.HTTPStatusError) and e.response.status_code == 404):
                raise WorkWindowError(f"{step_id}: closing the work window {window!r} left open on env '{env.env_id}' "
                                      f"failed ({_detail(e)}): it would go on charging beside the agent's own, so the "
                                      "agent isn't started") from e
        else:
            logger.warning(f"{step_id}: closed the work window {window!r} left open on env '{env.env_id}' before "
                           "opening the agent's own")
        _forget_left_open(context, window)


async def close_unsure_open(context, env, step_id: str, window: str, error: WorkWindowError,
                            close: Callable[[str], Awaitable[Any]]) -> None:
    """After the open of ``window`` failed (``error``): the gateway may have opened it all the same, only its answer
    lost, so close it (``close``); a 404 means it never opened. A close that fails too leaves it recorded as left open
    (``record_left_open``), for the next open on ``env`` to close first, and noted on ``error``."""
    try:
        await close(window)
    except Exception as e:
        if isinstance(e, httpx.HTTPStatusError) and e.response.status_code == 404:
            return
        note = (f"the close of window {window!r} sent after the failed open failed as well ({_detail(e)}): it may be "
                "open, so the next window opened on the env closes it first")
        logger.error(f"{step_id}: {note}")
        error.add_note(note)
        record_left_open(context, step_id, env, window, str(error))


async def _open_windows(env, step_id: str) -> list[str]:
    """The windows ``env``'s gateway shows open (its clock state's fixed block); WorkWindowError when it can't be read,
    since a window left open there would go unseen."""
    try:
        state = await _window_call(env, "state", None)
    except Exception as e:
        raise WorkWindowError(f"{step_id}: reading the work windows open on env '{env.env_id}' failed "
                              f"({_detail(e)}), so a window left open there can't be closed first") from e
    return windows_in((state or {}).get("fixed"))


def _detail(e: BaseException) -> str:
    return (f"HTTP {e.response.status_code}: {e.response.text[:_MAX_ERROR_CHARS]}"
            if isinstance(e, httpx.HTTPStatusError) else f"{type(e).__name__}: {str(e)[:_MAX_ERROR_CHARS]}")


@asynccontextmanager
async def agent_work_window(context, step_id: str, roles: list[str]) -> AsyncIterator[Optional[str]]:
    """A work window naming ``roles`` held open on the env in fixed mode, if there is one, around the agent's work:
    yields the window's id, or None with no env in fixed mode, or with fixed mode already ended there (409, logged).
    Each window left open on the env is closed first (``close_left_open``). Closed however the work ends, and what it
    charged recorded under ``context.metadata["work_windows"]``. Fails closed: an open that fails is closed again in
    case the gateway opened it, then raises WorkWindowError; a close that still fails after a retry saves the step's
    responses as an infrastructure failure (``_saved_as_infra``), records the window left open, and raises
    WorkWindowError once the agent's work is done; when the work itself raised, that error stays the one raised, the
    close's failure logged and noted on it. Refuses more than one env in fixed mode."""
    env = one_fixed_mode_env(context, step_id)
    if env is None:
        yield None
        return

    async def close(window: str) -> Any:
        return await _window_call(env, "close_work_window", {"window": window})

    await close_left_open(context, env, step_id, await _open_windows(env, step_id), close)
    window = f"{step_id}:{uuid.uuid4().hex[:12]}"
    try:
        await _window_call(env, "open_work_window", {"window": window, "roles": list(roles)})
    except Exception as e:
        if not (isinstance(e, httpx.HTTPStatusError) and e.response.status_code == 409):
            error = WorkWindowError(f"{step_id}: opening the agent's work window on env '{env.env_id}' failed "
                                    f"({_detail(e)})")
            await close_unsure_open(context, env, step_id, window, error, close)
            raise error from e
        logger.warning(f"{step_id}: env '{env.env_id}' refused the agent's work window "
                       f"({e.response.text[:_MAX_ERROR_CHARS]}); the agent's work takes no task time")
        yield None
        return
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
    """Close ``window`` and record what it charged; WorkWindowError when it can't be closed, a retry included, the
    window then recorded as left open."""
    try:
        answer = await _window_call(env, "close_work_window", {"window": window})
    except Exception as e:
        error = WorkWindowError(f"{step_id}: closing the agent's work window {window!r} on env '{env.env_id}' failed "
                                f"({_detail(e)}): it may still charge calls made after the agent, so the run is not "
                                "graded")
        _saved_as_infra(context, step_id, str(error))
        record_left_open(context, step_id, env, window, str(error))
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


async def _window_call(env, method: str, params: Optional[dict]) -> Any:
    """A window call, or the clock's state read, made once more after a failure that isn't the gateway's own answer to
    it (a 4xx): each is safe to repeat."""
    try:
        return await env.invoke(EXT_CLOCK_URI, method, params, timeout=_WINDOW_TIMEOUT_S)
    except httpx.HTTPStatusError as e:
        if e.response.status_code < 500:
            raise
        logger.warning(f"{method} on env '{env.env_id}' failed (HTTP {e.response.status_code}); trying once more")
    except Exception as e:
        logger.warning(f"{method} on env '{env.env_id}' failed ({type(e).__name__}: {e}); trying once more")
    return await env.invoke(EXT_CLOCK_URI, method, params, timeout=_WINDOW_TIMEOUT_S)
