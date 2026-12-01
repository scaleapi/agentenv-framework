"""What a run's trigger executors spent: the calls an env's gateway makes to them when a trigger fires, which no step
prompts, so no step's turns count them.

Each env's gateway lists every such call with the usage it reported (``GET /triggers/usage``). A step that reads the
env's triggers as it ends (``prompt_agent``, ``always_on``) and the run's teardown write that list as one ``executor``
entry per env and gateway boot into the context's step usage, under the ``register_env_triggers`` step that set its
executors up; every step's completion takes the context's executor entries into the ledger with its own, and the
teardown writes its own there (``teardown.tear_down``). Each write is the whole list so far, so it replaces the one
before (``ledger.merged``): a call counts once whoever writes it, and a gateway a retry redeployed, with a boot of its
own, is kept beside the first."""

from __future__ import annotations

import asyncio
import logging
from collections.abc import Iterable, Mapping, Sequence
from typing import TYPE_CHECKING, Optional

from agent_env.a2a_agent.protocol import read_usage
from agent_env.config.model import UsageRole
from agent_env.config.model_pricing import PriceSource, configured_prices
from agent_env.env.gateway.constants import EXT_TRIGGERS_URI
from agent_env.task_step.usage import STEP_USAGE_KEY, RoleUsage, UsageEntry, older, unreported

if TYPE_CHECKING:
    from agent_env.env.env import DeployedEnv
    from agent_env.task_step.context import TaskStepContext

logger = logging.getLogger(__name__)

#: How long each env's list may take to read, in seconds.
READ_TIMEOUT_SECONDS = 15
#: How long the teardown waits for an env's executor calls still being read before it records them, in seconds.
TEARDOWN_WAIT_SECONDS = 60
#: How often a wait reads the list again, in seconds.
WAIT_POLL_SECONDS = 2


# What an env whose gateway doesn't list its executors' calls is read as: one call of unknown usage, under a boot of
# its own, which makes its entry, and the run's cost, a lower bound.
UNLISTED = {"boot": "unlisted", "version": 0, "reading": 0, "calls": [{"usage": None}]}


def executor_entry(calls: Iterable[Mapping], *, gateway_boot: str, gateway_version: int, env_id: str,
                    endpoint_host: Optional[str], prices: PriceSource) -> Optional[UsageEntry]:
    """One env gateway's executor calls as one ``executor`` entry: each call's usage read as its executor reported it
    (``read_usage``), one still running or that reported none counted as a call of unknown usage, which makes the entry
    a lower bound, never $0; priced as any role's turns are, by model where the executors gave their counts by model.
    It has no attempt, since it holds the gateway's calls whichever attempt made them, and it keeps the version of the
    list it was read from (``ledger.older``). None when there were no calls."""
    role = RoleUsage(UsageRole.EXECUTOR.value, endpoint_host=endpoint_host, attempt=None)
    for call in calls:
        usage, unparsed = read_usage(call.get("usage"))
        role.add(usage if usage is not None else unreported(), unparsed)
    if not role.turns:
        return None
    entry = role.entry(prices)
    entry["env_id"] = env_id
    entry["gateway_boot"] = gateway_boot
    entry["gateway_version"] = gateway_version
    return entry


async def record_executor_usage(context: TaskStepContext, envs: Sequence[DeployedEnv], *,
                                 wait_seconds: float = 0) -> list[dict]:
    """Write each of ``envs``' executors' usage so far (``executor_entry``) into ``context``'s step usage, under the
    ``register_env_triggers`` step that set its executors up, and return them as ledger entries, each naming that step.
    With ``wait_seconds``, as the teardown gives it, an env whose gateway is still reading calls (a late reply's
    included) is read again until it isn't, for at most that long, so a reply its env's close would cut off is counted.
    An env whose gateway doesn't list its calls counts as one call of unknown usage (``UNLISTED``), so the run's cost
    reads as a lower bound; an env no such step set executors up on is skipped; a read that fails is logged. Never
    raises."""
    registrations = _registrations(context)
    found = await asyncio.gather(*(_read(context, env, registrations[env.env_id], wait_seconds) for env in envs
                                   if env.env_id in registrations))
    written = []
    for registration, entry in (pair for pair in found if pair is not None):
        _keep(context, registration["step_id"], entry)
        written.append({**entry, "step_id": registration["step_id"]})
    return written


async def _read(context: TaskStepContext, env: DeployedEnv, registration: dict,
                wait_seconds: float) -> Optional[tuple[dict, UsageEntry]]:
    """``env``'s executor entry, from its gateway's list (``_listed``), or ``UNLISTED`` when its gateway doesn't list
    its calls, said the first time a run reads it; None when it had no calls or couldn't be read at all."""
    if env.supports(EXT_TRIGGERS_URI, "usage"):
        report = await _listed(env, wait_seconds)
    else:
        report = UNLISTED
        if not _kept(context, registration["step_id"], env.env_id):
            logger.warning("env %s's gateway doesn't list its executors' calls, so what they spent is unknown and the "
                           "run's cost is a lower bound", env.env_id)
    if report is None:
        return None
    try:
        entry = executor_entry(report.get("calls") or [], gateway_boot=str(report.get("boot")),
                                gateway_version=int(report.get("version") or 0), env_id=env.env_id,
                                endpoint_host=_executors_host(context, registration), prices=configured_prices())
    except Exception as e:  # noqa: BLE001 - an executor's usage never fails its step or the teardown
        logger.warning("the executor usage on env %s wasn't read: %s", env.env_id, e)
        return None
    return None if entry is None else (registration, entry)


async def _listed(env: DeployedEnv, wait_seconds: float) -> Optional[dict]:
    """``env``'s gateway's list of executor calls, read again while it is still reading some, for at most
    ``wait_seconds``; the last list read when a later read fails, None when none could be read."""
    until = asyncio.get_running_loop().time() + wait_seconds
    try:
        report = await env.invoke(EXT_TRIGGERS_URI, "usage", timeout=READ_TIMEOUT_SECONDS)
    except Exception as e:  # noqa: BLE001 - an executor's usage never fails its step or the teardown
        logger.warning("the executor usage on env %s wasn't read: %s", env.env_id, e)
        return None
    while report.get("reading") and asyncio.get_running_loop().time() < until:
        await asyncio.sleep(WAIT_POLL_SECONDS)
        try:
            report = await env.invoke(EXT_TRIGGERS_URI, "usage", timeout=READ_TIMEOUT_SECONDS)
        except Exception as e:  # noqa: BLE001 - the last list read is recorded
            logger.warning("the executor usage on env %s wasn't read again, so its last read is recorded: %s",
                           env.env_id, e)
            break
    return report


def _kept(context: TaskStepContext, step_id: str, env_id: str) -> bool:
    """Whether ``context`` already holds ``env_id``'s executor entry under ``step_id``."""
    return any(entry.get("role") == UsageRole.EXECUTOR and entry.get("env_id") == env_id
               for entry in context.metadata.get(STEP_USAGE_KEY, {}).get(step_id) or [])


def _registrations(context: TaskStepContext) -> dict[str, dict]:
    """Each env's first ``register_env_triggers`` record that set executors up, by env id."""
    found: dict[str, dict] = {}
    for registration in context.metadata.get("env_trigger_registrations") or []:
        if (isinstance(registration, dict) and registration.get("env_id") and registration.get("step_id")
                and _executor_names(registration)):
            found.setdefault(registration["env_id"], registration)
    return found


def _executor_names(registration: dict) -> set[str]:
    return {name for name in (registration.get("executor_agent_name"), *(registration.get("executor_agent_names")
                                                                         or ())) if name}


def _executors_host(context: TaskStepContext, registration: dict) -> Optional[str]:
    """The host of the model endpoint the registration's executors were given, when they share one."""
    names = _executor_names(registration)
    hosts = {agent.model_endpoint_host for agent in context.deployed_agents if agent.agent_name in names}
    return hosts.pop() if len(hosts) == 1 else None


def _keep(context: TaskStepContext, step_id: str, entry: UsageEntry) -> None:
    """``entry`` in ``step_id``'s step usage, in place of that gateway's earlier one, unless it was read from an
    earlier copy of the gateway's list, as a step running beside another can read it."""
    kept = context.metadata.setdefault(STEP_USAGE_KEY, {}).setdefault(step_id, [])
    same = [e for e in kept if e.get("role") == entry["role"] and e.get("gateway_boot") == entry["gateway_boot"]]
    if any(older(entry, e) for e in same):
        return
    kept[:] = [*(e for e in kept if e not in same), entry]
