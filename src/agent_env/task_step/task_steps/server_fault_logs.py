"""The fault logs of the servers a run configured, read when its agent finishes: per env, each server's counts under
``metadata["server_fault_logs"][env_id]`` and its entries in the object store at that record's ``object_url``."""

from __future__ import annotations

import asyncio
import contextlib
import json
import logging
import uuid
from datetime import datetime, timezone
from typing import TYPE_CHECKING, Any

from agentenv_protocol import client as protocol_v1

from agent_env.config import get_config
from agent_env.store.ids import key_segment

if TYPE_CHECKING:
    from agent_env.env.env import DeployedEnv
    from agent_env.env.legacy_protocol import BackingServer
    from agent_env.task_step.context import TaskStepContext

logger = logging.getLogger(__name__)

GET_FAULT_LOG_URI = "urn:agentenv:get-fault-log/v1"
SERVER_FAULT_LOGS_KEY = "server_fault_logs"
READ_TIMEOUT_SECONDS: float = 15
CAPTURE_BUDGET_SECONDS: float = 60
ERROR_DETAIL_CHARS = 200
ADHOC_INSTANCE_HEX_CHARS = 12
FILE_SUFFIX_HEX_CHARS = 8


def configured_env_ids(context: TaskStepContext) -> set[str]:
    """The envs whose servers the run configured, by a setup step or a trigger it registered."""
    records = [*(context.metadata.get("server_config_changes") or []),
               *(context.metadata.get("env_trigger_registrations") or [])]
    return {r["env_id"] for r in records if isinstance(r, dict) and r.get("env_id")}


async def capture_server_fault_logs(context: TaskStepContext, step_id: str) -> None:
    """Record each configured env's server fault logs; never raises, and takes at most ``CAPTURE_BUDGET_SECONDS``."""
    env_ids = configured_env_ids(context)
    deployments: dict[str, list[DeployedEnv]] = {}
    for deployed in context.deployed_envs:
        if deployed.env_id in env_ids:
            deployments.setdefault(deployed.env_id, []).append(deployed)
    if not deployments:
        return
    now = datetime.now(timezone.utc).isoformat()
    entries: dict[str, dict[str, Any]] = {env_id: {"captured_at_utc": now, "capture_step_id": step_id}
                                          for env_id in deployments}
    envs = {env_id: found[0] for env_id, found in deployments.items() if len(found) == 1}
    for env_id, found in deployments.items():
        if len(found) > 1:
            steps = [(d.metadata or {}).get("deploy_step_id") for d in found]
            entries[env_id]["error"] = (f"{len(found)} deployments of env {env_id!r} (deployed by: {steps}); the run "
                                        "does not record which one it configured, so none is read")
    captures = asyncio.gather(*(_capture(entries[env_id], context, d) for env_id, d in envs.items()),
                              return_exceptions=True)
    try:
        outcomes = await asyncio.wait_for(captures, timeout=CAPTURE_BUDGET_SECONDS)
    except TimeoutError:
        outcomes = [TimeoutError(f"capture budget of {CAPTURE_BUDGET_SECONDS}s exceeded")] * len(envs)
    for env_id, outcome in zip(envs, outcomes):
        if isinstance(outcome, Exception) and "services" not in entries[env_id]:
            entries[env_id]["error"] = f"{type(outcome).__name__}: {str(outcome)[:ERROR_DETAIL_CHARS]}"
            logger.warning(f"server fault log capture for env {env_id!r} failed (continuing): {entries[env_id]['error']}")
    context.metadata.setdefault(SERVER_FAULT_LOGS_KEY, {}).update(entries)


async def _capture(entry: dict[str, Any], context: TaskStepContext, deployed: DeployedEnv) -> None:
    from agent_env.env import legacy_protocol
    from agent_env.env.env import Env, gateway_url_of

    gateway_url = gateway_url_of(deployed)
    env = await asyncio.to_thread(Env.get, deployed.env_id, deployed.env_version)
    servers = await legacy_protocol.backing_servers(deployed, gateway_url, env, timeout=READ_TIMEOUT_SECONDS)
    names = _keys(servers, await _targets(servers, deployed, gateway_url))
    reads = await asyncio.gather(*(_read(server, deployed, gateway_url) for server in servers))
    logs = {name: log for name, log in zip(names, reads) if log is not None}
    not_advertised = [name for name, log in zip(names, reads) if log is None]
    object_url = None
    if logs:
        payload = {**entry, "env_id": deployed.env_id, "services": logs, "not_advertised": not_advertised}
        instance_key = context.instance_id or f"adhoc-{uuid.uuid4().hex[:ADHOC_INSTANCE_HEX_CHARS]}"
        key = (f"{get_config().get_artifact_key_prefix()}{SERVER_FAULT_LOGS_KEY}/instance_id={instance_key}/"
               f"{key_segment(deployed.env_id)}-{uuid.uuid4().hex[:FILE_SUFFIX_HEX_CHARS]}.json")
        object_url = await asyncio.to_thread(get_config().get_object_store().put, key,
                                             json.dumps(payload, default=str).encode(), content_type="application/json")
    entry.update({"services": {name: _summary(log) for name, log in logs.items()}, "not_advertised": not_advertised,
                  **({"object_url": object_url} if object_url else {})})


async def _targets(servers: list[BackingServer], deployed: DeployedEnv,
                   gateway_url: str | None) -> dict[str, BackingServer | None]:
    """Per name, the server a named ``apply_server_config`` directive of that name configures, by the step's lookups:
    on the stored card (``child_env_card``) for an env that runs no computers, else, or when that finds none of
    ``servers``, as its broadcast picks (``named_server``); both agree on every directive that configures a server."""
    from agent_env.env import legacy_protocol

    targets: dict[str, BackingServer | None] = {}
    for name in dict.fromkeys(s.environment_name for s in servers):
        card = None
        if deployed.environment_card and not getattr(deployed, "child_envs", None):
            with contextlib.suppress(protocol_v1.AmbiguousChildError):
                _, card = await legacy_protocol.child_env_card(deployed, gateway_url, name)
        found = next((s for s in servers if card is not None and s.card is card), None)
        targets[name] = found or legacy_protocol.named_server(servers, name)
    return targets


def _keys(servers: list[BackingServer], targets: dict[str, BackingServer | None]) -> list[str]:
    """Each server's key in ``services``: its name if it is its name's target (``_targets``), else ``website:<name>``
    (a website) or ``<name>``, numbered from ``#2`` until it is unused."""
    taken, keys = set(targets), []
    for s in servers:
        if targets[s.environment_name] is s:
            keys.append(s.environment_name)
            continue
        base = s.environment_name if s.mcp else f"website:{s.environment_name}"
        key, n = base, 1
        while key in taken:
            n += 1
            key = f"{base}#{n}"
        taken.add(key)
        keys.append(key)
    return keys


async def _read(server: BackingServer, deployed: DeployedEnv, gateway_url: str | None) -> dict[str, Any] | None:
    """The server's ``{"entries", "dropped"}``, ``{"error"}`` when it can't be read, or None when it keeps no log."""
    from agent_env.env import legacy_protocol

    try:
        async with asyncio.timeout(READ_TIMEOUT_SECONDS):
            base_url, card = await legacy_protocol.server_card(server, gateway_url, timeout=READ_TIMEOUT_SECONDS)
            if card is None or protocol_v1.find_extension(card, GET_FAULT_LOG_URI) is None:
                return None
            log = await protocol_v1.invoke_extension(base_url, card, GET_FAULT_LOG_URI, timeout=READ_TIMEOUT_SECONDS,
                                                     headers=server.owner(deployed).control_headers)
    except Exception as e:
        detail = (f"read timed out after {READ_TIMEOUT_SECONDS}s" if isinstance(e, TimeoutError)
                  else f"{type(e).__name__}: {str(e)[:ERROR_DETAIL_CHARS]}")
        logger.warning(f"fault log of {server.environment_name!r} on env {deployed.env_id!r} not read: {detail}")
        return {"error": detail}
    entries, dropped = (log.get("entries"), log.get("dropped")) if isinstance(log, dict) else (None, None)
    if not isinstance(entries, list) or isinstance(dropped, bool) or not isinstance(dropped, int) or dropped < 0:
        return {"error": f"malformed fault log: {str(log)[:ERROR_DETAIL_CHARS]}"}
    return {"entries": entries, "dropped": dropped}


def _summary(log: dict[str, Any]) -> dict[str, Any]:
    return {"error": log["error"]} if "error" in log else {"entry_count": len(log["entries"]), "dropped": log["dropped"]}


def load_server_fault_logs(context: TaskStepContext, env_id: str) -> dict[str, dict[str, Any]]:
    """Each server's fault log captured for ``env_id``: ``{"entries", "dropped", "complete"}``, or ``{"error"}`` for one
    not read. Raises LookupError when none was captured, so a missing log never reads as one with no faults."""
    entry = (context.metadata.get(SERVER_FAULT_LOGS_KEY) or {}).get(env_id)
    if not isinstance(entry, dict):
        raise LookupError(f"no server fault logs were captured for env {env_id!r}")
    if entry.get("error"):
        raise LookupError(f"server fault log capture for env {env_id!r} failed: {entry['error']}")
    if not entry.get("object_url"):
        return {}
    stored = json.loads(get_config().get_object_store().get(entry["object_url"]))["services"]
    return {name: log if "error" in log else {**log, "complete": log["dropped"] == 0} for name, log in stored.items()}
