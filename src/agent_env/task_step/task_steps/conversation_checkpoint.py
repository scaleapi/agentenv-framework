"""prompt_agent's turn checkpoints, and the resume of a conversation from one.

A run that dies hours into a long conversation (a rate limit that outlasts the agent's retries, a sandbox that stops
answering, a provider that stops the run) would otherwise start again from turn 1. With checkpoints on (the run's
``user_overrides.checkpoint_turns``, set by ``agent-env task run --checkpoint-turns``, or the step's own
``checkpoint_turns``), prompt_agent writes one at every turn boundary, after the user side answered and right before
the next message goes to the agent, so nothing it holds is still changing:

- the agent's session, and the user sim's when the user side is an agent agent-env deployed: each agent's snapshot/v1
  ``save`` (its transcript and workspace), written below the checkpoint's own prefix in the object store, not
  registered as an artifact;
- each deployed env's state, exported through the same data plane ``snapshot_env`` reads into one versioned
  EnvironmentUniverseArtifact per run and env (a version per checkpoint), with the env's clock state and the
  changelog rows (changes/v1) written since the last checkpoint;
- what the step holds in memory: the turn count, the message the agent is sent next, the per-turn trajectory urls
  and prompt parts so far, the user side's history (and the built-in user sim's reads), the usage so far, and the
  whole run context, whose metadata holds what post-turn hooks recorded (their state: a milestone gate reads its own
  records) and every other record the step made.

``checkpoint.json`` is written last, so a checkpoint whose record exists is whole. A checkpoint that fails is logged
and recorded in ``metadata["conversation_checkpoints"]``; it never fails the conversation.

A resume (``agent-env task run --resume-from``) runs the task from its first step on fresh sandboxes, as any run, with
``metadata["conversation_resume"]`` naming the checkpoint. The checkpointed prompt_agent step then, before it sends
anything: loads each env's checkpoint universe into the fresh env (a load resets each service to the exported state,
ids and all) and sets its clock to the checkpoint's virtual time and rate; loads each agent's snapshot under the
context id it had; puts back the step's records; and goes on at the next turn with the same message the dead run was
about to send. Turns up to the checkpoint are kept as they were and never sent again; a turn the dead run had started
after it is dropped, its env writes and agent work with it, and run again from the checkpoint. The PromptResponse it
records is the whole conversation, so verifiers grade the run as one.
"""
from __future__ import annotations

import asyncio
import copy
import json
import logging
import re
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

import httpx
from agentenv_protocol.a2a_agent import ObjectSnapshotLoadResponse, ObjectSnapshotSaveResponse

from agent_env.a2a_agent import A2AAgent
from agent_env.a2a_agent.object_transfer import (
    SNAPSHOT_STATE_OBJECT_NAME,
    SNAPSHOT_TRAJECTORY_OBJECT_NAME,
    SNAPSHOT_WORKSPACE_OBJECT_NAME,
    TRANSFER_TIMEOUT_SECONDS,
    invoke_transfer,
    snapshot_load_call,
    snapshot_save_call,
)
from agent_env.a2a_agent.staging import transfer_store
from agent_env.env.gateway.constants import CHANGES_PAGE_MAX, EXT_CLOCK_URI
from agent_env.store import get_config
from agent_env.store.ids import derive_id
from agent_env.task_step.context import DeployedAgent, TaskStepContext

logger = logging.getLogger(__name__)

FORMAT = "agentenv-conversation-checkpoint/1"
#: The run override (and the step field) that turns checkpoints on.
CHECKPOINT_OVERRIDE = "checkpoint_turns"
#: The run override that spaces checkpoints out: a turn boundary less than this many seconds after the last checkpoint
#: (or the start of the conversation) is skipped; 0 checkpoints every boundary.
INTERVAL_OVERRIDE = "checkpoint_min_interval_seconds"
#: Its default: a checkpoint re-exports each service whose data changed, which takes minutes on a large one (a 6 GB
#: drive took 4-10 minutes), so by default a run checkpoints at most every 15 minutes, and a failure costs at most
#: about that much conversation and the turn it was in.
INTERVAL_DEFAULT_SECONDS = 900.0
#: Where a resumed run names the checkpoint it goes on from (set by ``task run --resume-from``).
RESUME_KEY = "conversation_resume"
#: Where each step records its latest checkpoint, or why the last one failed.
CHECKPOINTS_KEY = "conversation_checkpoints"
#: Where a resumed step records each resume it is made of, oldest first.
RESUMED_KEY = "conversation_resumed"
CHECKPOINT_FILE = "checkpoint.json"
_KEY_DIR = "conversation_checkpoints"
_TURN_DIR = re.compile(r"/turn-(\d+)/" + re.escape(CHECKPOINT_FILE) + "$")
#: Metadata keys keyed by step id that the step's resume does not carry over from the checkpoint: what the fresh
#: run's own steps record again (models, endpoints, conversation ids, prescriptions), what is carried another way
#: (usage, checkpoints, resumes) and what describes sandboxes that are gone.
_NOT_CARRIED = frozenset({
    "models", "model_endpoints", "a2a_conversations", "trajectory_formats", "step_usage", CHECKPOINTS_KEY, RESUMED_KEY,
    "env_trigger_state", "agent_trigger_state", "server_fault_logs", "agent_loaded_snapshots",
})
_ENV_EXPORT_TIMEOUT_SECONDS = 1800  # a large service (a 6 GB drive) can take minutes to export
_CHANGES_TIMEOUT_SECONDS = 120


def enabled(context: TaskStepContext, step_value: Optional[bool]) -> bool:
    """Whether the step checkpoints its turns: the run's override when it sets one, else the step's own setting; a
    resumed run always does, so it can be resumed again."""
    if context.metadata.get(RESUME_KEY):
        return True
    override = (context.metadata.get("user_overrides") or {}).get(CHECKPOINT_OVERRIDE)
    if override is not None:
        return bool(override)
    return bool(step_value)


def verifies(context: TaskStepContext) -> bool:
    """Whether a resume exports each restored env again to check it against its checkpoint (``conversation_resume``'s
    ``verify_env``, on unless set false): one more export per env, once per resume."""
    return (context.metadata.get(RESUME_KEY) or {}).get("verify_env", True) is not False


def run_prefix_key(instance_id: str, step_id: str) -> str:
    """The object key below which a run's checkpoints of a step are written, one ``turn-NNNN/`` each."""
    return f"{get_config().get_artifact_key_prefix()}{_KEY_DIR}/instance_id={instance_id}/{step_id}/"


def env_key(deployed) -> str:
    """One deployed env's name in a checkpoint: its env id, with the step that deployed it when a step did."""
    step = (deployed.metadata or {}).get("deploy_step_id")
    return f"{deployed.env_id}@{step}" if step else deployed.env_id


def now_utc() -> str:
    return datetime.now(timezone.utc).isoformat()


# ---- reading a checkpoint -----------------------------------------------------------------------------------------
class CheckpointNotFound(RuntimeError):
    pass


def read_json(object_url: str) -> dict:
    data = get_config().get_object_store_at(object_url).get(object_url)
    return json.loads(data)


def latest_in(instance_id: str, step_id: Optional[str] = None) -> str:
    """The object url of the latest whole checkpoint a run instance wrote (of ``step_id``, else of any step)."""
    store = get_config().get_object_store()
    base = f"{get_config().get_artifact_key_prefix()}{_KEY_DIR}/instance_id={instance_id}/"
    keys = store.list(base + (f"{step_id}/" if step_id else ""))
    found = [(int(m.group(1)), key) for key in keys if (m := _TURN_DIR.search("/" + key.lstrip("/")))]
    if not found:
        raise CheckpointNotFound(f"run instance {instance_id!r} wrote no checkpoint below {store.object_url(base)}")
    return store.object_url(max(found)[1])


def resolve(reference: str) -> str:
    """The object url of the checkpoint ``reference`` names: a checkpoint.json url; a run's context JSON, or the output
    folder ``task run`` wrote it to, whose ``metadata.conversation_checkpoints`` names it (else the run's instance id
    does); or a run instance id, whose latest checkpoint it is."""
    if "://" in reference:
        if reference.rstrip("/").endswith(CHECKPOINT_FILE):
            return reference
        store = get_config().get_object_store_at(reference)
        keys = store.list_at(reference.rstrip("/") + "/")
        found = [(int(m.group(1)), url) for url in keys if (m := _TURN_DIR.search(url))]
        if not found:
            raise CheckpointNotFound(f"no checkpoint below {reference}")
        return max(found)[1]
    path = Path(reference)
    if path.is_dir():
        contexts = sorted(p for p in path.glob("*.json") if p.is_file() and _is_context(p))
        if not contexts:
            raise CheckpointNotFound(
                f"{reference} holds no run context JSON (a run killed outright writes none): pass the run's "
                "instance id, which its log prints as '(instance <id>)'")
        path = contexts[-1]
    if path.is_file():
        raw = json.loads(path.read_text())
        context = raw.get("context", raw)
        metadata = context.get("metadata") or {}
        recorded = [entry for entry in (metadata.get(CHECKPOINTS_KEY) or {}).values()
                    if isinstance(entry, dict) and entry.get("object_url")]
        if recorded:
            return max(recorded, key=lambda entry: entry.get("turn") or 0)["object_url"]
        instance_id = context.get("instance_id") or metadata.get("instance_id")
        if not instance_id:
            raise CheckpointNotFound(f"{reference} names no checkpoint and no run instance")
        return latest_in(instance_id)
    return latest_in(reference)


def _is_context(path: Path) -> bool:
    try:
        raw = json.loads(path.read_text())
    except (OSError, ValueError):
        return False
    context = raw.get("context", raw) if isinstance(raw, dict) else None
    return isinstance(context, dict) and "metadata" in context and "prompt_responses" in context


# ---- agents --------------------------------------------------------------------------------------------------------
def can_snapshot(agent: Optional[DeployedAgent]) -> bool:
    if agent is None:
        return False
    ext = A2AAgent.find_extension(agent.a2a_card or {}, A2AAgent.EXT_SNAPSHOT)
    save, _ = A2AAgent.operation(ext, "save") if ext else (None, None)
    load, _ = A2AAgent.operation(ext, "load") if ext else (None, None)
    return save is not None and load is not None


async def save_agent(agent: DeployedAgent, url: str, context_id: str, prefix_url: str) -> dict:
    """The agent's snapshot of its session ``context_id`` (transcript and workspace), written below ``prefix_url``;
    what a load needs to restore it. Raises when the agent can't, or leaves an object out."""
    card = agent.a2a_card or {}
    ext = A2AAgent.find_extension(card, A2AAgent.EXT_SNAPSHOT)
    method, path = A2AAgent.operation(ext, "save")
    store = transfer_store(get_config().get_object_store(), url, card, sandbox_type=agent.sandbox_type)
    state = A2AAgent.keeps_snapshot_state(card)
    call = await asyncio.to_thread(snapshot_save_call, method, store, agent_name=agent.agent_name,
                                   context_id=context_id, capture_prefix=prefix_url,
                                   sandbox_type=agent.sandbox_type, state=state)
    await invoke_transfer(url + path, call, verb="POST", operation="snapshot save", timeout=TRANSFER_TIMEOUT_SECONDS,
                          response_model=ObjectSnapshotSaveResponse, store=store, headers=agent.control_headers)
    listed = {u.rsplit("/", 1)[-1] for u in await asyncio.to_thread(store.list_at, prefix_url.rstrip("/") + "/")}
    missing = {SNAPSHOT_TRAJECTORY_OBJECT_NAME} - listed
    if missing:
        raise RuntimeError(f"snapshot save from agent '{agent.agent_name}' left {sorted(missing)} out of the store")
    names = sorted(listed & {SNAPSHOT_TRAJECTORY_OBJECT_NAME, SNAPSHOT_WORKSPACE_OBJECT_NAME, SNAPSHOT_STATE_OBJECT_NAME})
    return {"agent_name": agent.agent_name, "context_id": context_id, "prefix_url": prefix_url, "files": names}


async def load_agent(agent: DeployedAgent, url: str, saved: dict) -> str:
    """Restore a snapshot ``save_agent`` wrote into the freshly deployed ``agent``, under the context id it was saved
    from; the context id the agent answers with."""
    card = agent.a2a_card or {}
    if not can_snapshot(agent):
        raise RuntimeError(f"agent '{agent.agent_name}' advertises no snapshot/v1 load, so its session can't be restored")
    ext = A2AAgent.find_extension(card, A2AAgent.EXT_SNAPSHOT)
    method, path = A2AAgent.operation(ext, "load")
    store = transfer_store(get_config().get_object_store(), url, card, sandbox_type=agent.sandbox_type)
    call = await asyncio.to_thread(snapshot_load_call, method, store, agent_name=agent.agent_name,
                                   bundle_url=saved["prefix_url"], file_names=set(saved["files"]),
                                   target_context_id=saved["context_id"], sandbox_type=agent.sandbox_type,
                                   state=A2AAgent.keeps_snapshot_state(card))
    answer = await invoke_transfer(url + path, call, verb="PUT", operation="snapshot load",
                                   timeout=TRANSFER_TIMEOUT_SECONDS, response_model=ObjectSnapshotLoadResponse,
                                   store=store, headers=agent.control_headers)
    if answer.context_id != saved["context_id"]:
        raise RuntimeError(f"agent '{agent.agent_name}' loaded its snapshot as context {answer.context_id!r}, not "
                           f"{saved['context_id']!r}")
    return answer.context_id


# ---- envs ----------------------------------------------------------------------------------------------------------
async def clock_state(deployed) -> Optional[dict]:
    if not deployed.supports(EXT_CLOCK_URI, "state"):
        return None
    try:
        return await deployed.invoke(EXT_CLOCK_URI, "state", timeout=15)
    except Exception as e:  # noqa: BLE001 - recorded, not fatal: a checkpoint without a clock still restores state
        logger.warning(f"checkpoint: clock state of env '{deployed.env_id}' unreadable: {e}")
        return None


async def read_changes(deployed, after_id: int) -> tuple[list[dict], int]:
    """The env's changelog rows (changes/v1) after ``after_id``, oldest first, and the last row's id."""
    from agent_env.task_step.task_steps.snapshot_env import _changes_route

    method, url = _changes_route(deployed, None)
    headers = deployed.control_headers_for(url)
    rows: list[dict] = []
    has_more = True
    async with httpx.AsyncClient(timeout=httpx.Timeout(_CHANGES_TIMEOUT_SECONDS, connect=30)) as client:
        while has_more:
            response = await client.request(method, url, params={"after_id": after_id, "limit": CHANGES_PAGE_MAX},
                                            headers=headers)
            response.raise_for_status()
            page = response.json()
            for change in page["changes"]:
                rows.append(change)
                after_id = change["id"]
            has_more = page["has_more"]
    return rows, after_id


async def save_env(context: TaskStepContext, deployed, step_id: str, prefix_key: str, last_change_id: int,
                   base: Optional[tuple[str, Optional[int]]] = None, exported_before: Optional[set[str]] = None) -> dict:
    """One deployed env at a checkpoint: its state in a new version of the run's checkpoint universe, its clock state,
    and its changelog rows since ``last_change_id``. Only the services whose changelog moved since ``base`` (the last
    checkpoint's universe, else the universe the env loaded) are exported again; the universe takes every other
    service's artifact from ``base``, whose state it still is. Without a readable changelog or a base, every service
    is exported."""
    from agent_env.artifact import EnvironmentUniverseArtifact
    from agent_env.env.env import Env, gateway_url_of
    from agent_env.task_step.task_steps.snapshot_env import SnapshotEnvTaskStep

    key = env_key(deployed)
    instance = context.instance_id or context.metadata.get("instance_id") or f"adhoc-{uuid.uuid4().hex[:12]}"
    snapshot_id = derive_id(instance, f"checkpoint-{step_id}-{re.sub(r'[^A-Za-z0-9_.-]', '-', key)}")
    clock = await clock_state(deployed)
    entry: dict[str, Any] = {"env_id": deployed.env_id, "deploy_step_id": (deployed.metadata or {}).get("deploy_step_id"),
                             "clock": clock}
    changed: Optional[set[str]] = None
    try:
        rows, last = await read_changes(deployed, last_change_id)
        changes_url = None
        if rows:
            data = "".join(json.dumps(row, default=str) + "\n" for row in rows).encode()
            changes_url = await asyncio.to_thread(get_config().get_object_store().put,
                                                  f"{prefix_key}env-{re.sub(r'[^A-Za-z0-9_.-]', '-', key)}-changes.jsonl",
                                                  data, content_type="application/jsonl")
        entry["changes"] = {"object_url": changes_url, "count": len(rows), "after_id": last_change_id, "last_id": last}
        schemas = {row.get("schema_name") for row in rows}
        changed = None if None in schemas else {str(name) for name in schemas}
    except Exception as e:  # noqa: BLE001 - without the changelog every service is exported
        logger.warning(f"checkpoint: changelog of env '{deployed.env_id}' unreadable, exporting every service: {e}")
        entry["changes"] = {"error": f"{type(e).__name__}: {str(e)[:200]}", "last_id": last_change_id}
    base = base or SnapshotEnvTaskStep._resolve_loaded_universe_ref(deployed)
    reuse = None
    if changed is not None and base is not None:
        try:
            reuse = await asyncio.to_thread(
                lambda: EnvironmentUniverseArtifact.get(base[0], version=base[1]).get_environment_artifacts())
        except Exception as e:  # noqa: BLE001 - exporting everything is always right, only slower
            logger.warning(f"checkpoint: base universe {base} of env '{deployed.env_id}' unreadable: {e}")
    if reuse is not None and not changed <= {a.environment_name for a in reuse}:
        reuse = None   # a schema the base doesn't name: the services aren't its environments one to one
    env = await asyncio.to_thread(Env.get, deployed.env_id, deployed.env_version)
    result = await SnapshotEnvTaskStep.snapshot_env_state(
        env=env, gateway_url=gateway_url_of(deployed), snapshot_id=snapshot_id, deployed=deployed,
        export_timeout_seconds=_ENV_EXPORT_TIMEOUT_SECONDS,
        only=changed if reuse is not None else None, reuse=reuse)
    entry["universe"] = {"id": result.environment_universe_artifact_id,
                         "version": result.environment_universe_artifact_version,
                         "services": result.environments_snapshotted}
    entry["exported"] = sorted(changed) if reuse is not None else "all"
    entry["base"] = list(base) if reuse is not None else None
    # Every service whose artifact in this universe is an export of this conversation's env (this checkpoint's or an
    # earlier one's), as against one taken unchanged from the universe the run loaded: what a resume's check compares.
    entry["exported_services"] = sorted((exported_before or set()) | changed) if reuse is not None \
        else sorted(result.environments_snapshotted)
    return entry


def find_deployed(context: TaskStepContext, saved: dict):
    """The fresh run's deployment of the env a checkpoint saved."""
    candidates = [d for d in context.deployed_envs if d.env_id == saved["env_id"]]
    if saved.get("deploy_step_id"):
        named = [d for d in candidates if (d.metadata or {}).get("deploy_step_id") == saved["deploy_step_id"]]
        candidates = named or candidates
    if len(candidates) != 1:
        raise RuntimeError(f"resume: the run has {len(candidates)} deployments of env '{saved['env_id']}' to restore "
                           "its checkpoint into, not one")
    return candidates[0]


async def restore_env(context: TaskStepContext, step_id: str, saved: dict) -> dict:
    """Load a checkpoint's universe into the fresh env: each service reset to the exported state, ids and all. What
    was restored; its clock is set by ``restore_clock``."""
    from agent_env.task_step.task_steps.load_artifact import LoadArtifactTaskStep

    deployed = find_deployed(context, saved)
    universe = saved["universe"]
    load = LoadArtifactTaskStep(id=f"{step_id}--resume-load", version=None, env_id=deployed.env_id,
                                env_step_id=(deployed.metadata or {}).get("deploy_step_id"),
                                artifacts=[{"id": universe["id"], "version": universe["version"]}])
    await load.execute(context)
    return {"env_id": deployed.env_id, "universe": universe, "clock": None}


async def restore_clock(context: TaskStepContext, step_id: str, saved: dict) -> Optional[dict]:
    """The env's clock back at the checkpoint's virtual time and rate, its servers following it again; run last in a
    resume, right before the first message, so the time a restore takes doesn't pass on the env's clock. None when the
    checkpoint's clock wasn't armed."""
    deployed = find_deployed(context, saved)
    clock = saved.get("clock") or {}
    if clock.get("armed") and clock.get("virtual_time") and deployed.supports(EXT_CLOCK_URI, "set_time"):
        return await resync_clock(context, step_id, deployed, clock)
    return None


async def verify_env(context: TaskStepContext, step_id: str, saved: dict) -> dict:
    """Export the restored env again and compare it, service by service, with the checkpoint's export: what a resume
    records of whether the env it goes on with is the env the conversation left. Never raises."""
    from agent_env.env.env import Env, gateway_url_of
    from agent_env.task_step.task_steps.snapshot_env import SnapshotEnvTaskStep

    try:
        deployed = find_deployed(context, saved)
        instance = context.instance_id or context.metadata.get("instance_id") or f"adhoc-{uuid.uuid4().hex[:12]}"
        env = await asyncio.to_thread(Env.get, deployed.env_id, deployed.env_version)
        exported = saved.get("exported_services")
        only = set(exported) if isinstance(exported, list) else None
        if only is not None and not only:
            return {"checked": True, "equal": True, "differences": {}, "compared": [],
                    "not_compared": "every service was loaded from the universe the run started from, unchanged"}
        result = await SnapshotEnvTaskStep.snapshot_env_state(
            env=env, gateway_url=gateway_url_of(deployed), deployed=deployed, only=only, reuse=[] if only else None,
            snapshot_id=derive_id(instance, f"resume-check-{step_id}-{re.sub(r'[^A-Za-z0-9_.-]', '-', env_key(deployed))}"),
            export_timeout_seconds=_ENV_EXPORT_TIMEOUT_SECONDS)
        differences = await asyncio.to_thread(
            compare_universes, (saved["universe"]["id"], saved["universe"]["version"]),
            (result.environment_universe_artifact_id, result.environment_universe_artifact_version), only)
    except Exception as e:  # noqa: BLE001 - a check that couldn't run says so; the restore itself already succeeded
        logger.warning(f"resume: couldn't check the restored env '{saved.get('env_id')}' against its checkpoint: {e}")
        return {"checked": False, "error": f"{type(e).__name__}: {str(e)[:300]}"}
    if differences:
        logger.warning(f"resume: the restored env '{saved['env_id']}' differs from its checkpoint: {differences}")
    return {"checked": True, "equal": not differences, "differences": differences,
            "compared": sorted(only) if only is not None else "all",
            **({"not_compared": "taken unchanged from the universe the run started from, and loaded from that same "
                                "artifact again"} if only is not None else {}),
            "restored_export": {"id": result.environment_universe_artifact_id,
                                "version": result.environment_universe_artifact_version}}


def compare_universes(before: tuple[str, Optional[int]], after: tuple[str, Optional[int]],
                      only: Optional[set[str]] = None) -> dict[str, str]:
    """Each service (of ``only``, else all) whose exported state differs between two universes, with how: {} when every
    service's files hold the same data (a zip member by member, its folders left out; a JSON file as parsed JSON, an
    empty list, object or null the same as an absent key; any other file byte for byte)."""
    from agent_env.artifact import EnvironmentUniverseArtifact

    def files(ref: tuple[str, Optional[int]]) -> dict[str, dict[str, bytes]]:
        universe = EnvironmentUniverseArtifact.get(ref[0], version=ref[1])
        return {e.environment_name: {path: f.load() for path, f in e.get_file_artifacts().items()}
                for e in universe.get_environment_artifacts() if only is None or e.environment_name in only}

    left, right = files(before), files(after)
    out: dict[str, str] = {}
    for name in sorted(set(left) | set(right)):
        if name not in left or name not in right:
            out[name] = "only in the " + ("checkpoint" if name in left else "restored env")
            continue
        a, b = left[name], right[name]
        if [_ext(p) for p in sorted(a)] != [_ext(p) for p in sorted(b)]:
            out[name] = f"files {sorted(a)} vs {sorted(b)}"
            continue
        for (pa, da), (_, db) in zip(sorted(a.items()), sorted(b.items())):
            why = _data_difference(pa, da, db)
            if why:
                out[name] = why
                break
    return out


def _ext(path: str) -> str:
    return path.rsplit(".", 1)[-1].lower() if "." in path else ""


def _data_difference(path: str, a: bytes, b: bytes) -> Optional[str]:
    import io
    import zipfile

    if a == b:
        return None
    if _ext(path) == "zip":
        with zipfile.ZipFile(io.BytesIO(a)) as za, zipfile.ZipFile(io.BytesIO(b)) as zb:
            names_a = sorted(n for n in za.namelist() if not n.endswith("/"))
            names_b = sorted(n for n in zb.namelist() if not n.endswith("/"))
            if names_a != names_b:
                return f"members {sorted(set(names_a) ^ set(names_b))[:10]} in one export only"
            for member in names_a:
                why = _data_difference(member, za.read(member), zb.read(member))
                if why:
                    return f"{member}: {why}"
        return None
    if _ext(path) in ("json", "jsonl", "ndjson"):
        try:
            if _ext(path) == "json":
                left, right = json.loads(a), json.loads(b)
            else:
                left = sorted(json.dumps(json.loads(x), sort_keys=True) for x in a.splitlines() if x.strip())
                right = sorted(json.dumps(json.loads(x), sort_keys=True) for x in b.splitlines() if x.strip())
            if _canonical(left) == _canonical(right):
                return None
            return _first_json_difference(left, right) or "parsed data differs"
        except ValueError:
            pass
    return f"{len(a)} vs {len(b)} bytes differ"


def _canonical(value: Any) -> Any:
    """``value`` with lists of rows put in one order, so an export that lists the same rows in another order compares
    equal, and keys holding nothing (an empty list or object, null) left out."""
    if isinstance(value, dict):
        return {k: _canonical(v) for k, v in value.items() if v not in (None, [], {})}
    if isinstance(value, list):
        items = [_canonical(v) for v in value]
        return sorted(items, key=lambda v: json.dumps(v, sort_keys=True, default=str))
    return value


def _first_json_difference(a: Any, b: Any, where: str = "") -> Optional[str]:
    if isinstance(a, dict) and isinstance(b, dict):
        a, b = ({k: v for k, v in d.items() if v not in (None, [], {})} for d in (a, b))
        for key in sorted(set(a) | set(b)):
            if key not in a or key not in b:
                return f"{where}/{key} only in the {'checkpoint' if key in a else 'restored env'}"
            why = _first_json_difference(a[key], b[key], f"{where}/{key}")
            if why:
                return why
        return None
    if isinstance(a, list) and isinstance(b, list):
        ca, cb = _canonical(a), _canonical(b)
        if ca == cb:
            return None
        if len(ca) != len(cb):
            return f"{where}: {len(ca)} vs {len(cb)} rows"
        for i, (x, y) in enumerate(zip(ca, cb)):
            why = _first_json_difference(x, y, f"{where}[{i}]")
            if why:
                return why
        return None
    return None if a == b else f"{where}: {str(a)[:80]!r} vs {str(b)[:80]!r}"


async def resync_clock(context: TaskStepContext, step_id: str, deployed, clock: dict) -> dict:
    """Arm the env's clock at the checkpoint's virtual time and rate, and have its servers (and agents, as the run's
    own sync had them) follow it again, as the run's sync_env_clock did: a load resets the servers it loads, so they
    must be told to follow the clock again, or they answer real time. What the sync was given."""
    from agent_env.task_step.task_steps.sync_env_clock import SyncEnvClockTaskStep

    step = (deployed.metadata or {}).get("deploy_step_id")
    configured = [c for c in context.metadata.get("clock_configurations") or []
                  if c.get("env_id") == deployed.env_id and (not step or c.get("deploy_step_id") in (None, step))]
    last = configured[-1] if configured else {}
    sync = SyncEnvClockTaskStep(
        id=f"{step_id}--resume-clock", version=None, env_id=deployed.env_id, env_step_id=step,
        virtual_time=clock["virtual_time"], virtual_seconds_per_real_second=clock_rate(context, deployed, clock),
        # the run's own sync already refused a server it needed to follow; one that doesn't follow is left alone
        tolerate_missing_sync_time=True,
        timezone=clock.get("time_zone") or last.get("timezone"),
        agent_clock=bool(last.get("agent_clock")), require_agent_clock=bool(last.get("require_agent_clock")))
    await sync.execute(context)
    return {"virtual_time": clock["virtual_time"], "virtual_seconds_per_real_second": sync.virtual_seconds_per_real_second,
            **({"time_zone": sync.timezone} if sync.timezone else {})}


def clock_rate(context: TaskStepContext, deployed, clock: dict) -> float:
    """The clock's rate at the checkpoint: as its state reports it, else as the run's last sync_env_clock set it."""
    for key in ("virtual_seconds_per_real_second", "rate"):
        if isinstance(clock.get(key), (int, float)):
            return float(clock[key])
    step = (deployed.metadata or {}).get("deploy_step_id")
    configured = [c for c in context.metadata.get("clock_configurations") or []
                  if c.get("env_id") == deployed.env_id and (not step or c.get("deploy_step_id") in (None, step))]
    return float(configured[-1].get("virtual_seconds_per_real_second", 1.0)) if configured else 1.0


# ---- the step's records --------------------------------------------------------------------------------------------
def carry_metadata(saved: dict, metadata: dict, step_id: str) -> list[str]:
    """Put back into the fresh run's ``metadata`` what the step recorded under its own id before the checkpoint (hook
    records and summaries, user sim reads, notes, gate verdicts ...); the keys carried."""
    carried = []
    for key, value in saved.items():
        if key in _NOT_CARRIED or not isinstance(value, dict) or step_id not in value:
            continue
        metadata.setdefault(key, {})[step_id] = copy.deepcopy(value[step_id])
        carried.append(key)
    return carried


def joined_changes(metadata: dict, env_id: str) -> list[dict]:
    """The changelog files a resumed run's envs held before it, for ``snapshot_env`` to put first in its record of
    the run's changes; [] for a run that wasn't resumed."""
    resume = metadata.get(RESUME_KEY) or {}
    out: list[dict] = []
    for key, files in (resume.get("env_changes") or {}).items():
        if key.split("@", 1)[0] == env_id:
            out.extend(files)
    return out


def segment_of(metadata: dict) -> int:
    """This run's segment: 0 for a run that wasn't resumed, else one more than the run it was resumed from."""
    return int((metadata.get(RESUME_KEY) or {}).get("segment") or 0)


# ---- writing checkpoints -------------------------------------------------------------------------------------------
def carry_forward(context: TaskStepContext, step_id: str, record: dict, source_url: str) -> Optional[str]:
    """Store the checkpoint a run resumed from under the resumed run's own instance too, so a resume of this run (by
    its instance id, its context JSON or its output folder) finds it even when this run dies before writing a
    checkpoint of its own. Its objects stay where they are; the record names them. Never raises."""
    instance = context.instance_id or context.metadata.get("instance_id")
    if not instance:
        return None
    try:
        key = f"{run_prefix_key(instance, step_id)}turn-{int(record['turn']):04d}/{CHECKPOINT_FILE}"
        url = get_config().get_object_store().put(key, json.dumps({**record, "carried_from": source_url},
                                                                  default=str).encode(),
                                                  content_type="application/json", allow_overwrite=True)
    except Exception as e:  # noqa: BLE001
        logger.warning(f"resume: couldn't store the checkpoint under this run's instance (continuing): {e}")
        return None
    context.metadata.setdefault(CHECKPOINTS_KEY, {})[step_id] = {
        "turn": record["turn"], "object_url": url, "at": now_utc(), "instance_id": instance, "carried_from": source_url}
    return url



class Checkpointer:
    """Writes a step's checkpoints, one per turn boundary. ``agents`` are the agents whose sessions a resume needs, each
    as (agent, its A2A url, the context id of its session in this conversation). ``resumed`` is the checkpoint record
    this run went on from, whose changelog files and resumes it carries forward."""

    def __init__(self, step_id: str, prompt_id: str, context: TaskStepContext,
                 agents: list[tuple[DeployedAgent, str, str]], resumed: Optional[dict] = None) -> None:
        self._step_id = step_id
        self._prompt_id = prompt_id
        self._context = context
        self._agents = agents
        self._instance = context.instance_id or context.metadata.get("instance_id") or f"adhoc-{uuid.uuid4().hex[:12]}"
        self._segment = segment_of(context.metadata)
        # Each env's changelog files so far, oldest first, and where its changelog stood at the last checkpoint.
        self._segments: dict[str, list[dict]] = copy.deepcopy((resumed or {}).get("env_changes_segments") or {})
        self._last_change_id: dict[str, int] = {}
        # A resumed run's env holds its checkpoint's universe, whose exported services stay exported ones.
        saved_envs = (resumed or {}).get("envs") or {}
        self._last_universe: dict[str, tuple[str, Optional[int]]] = {
            key: (e["universe"]["id"], e["universe"]["version"]) for key, e in saved_envs.items() if e.get("universe")}
        self._exported: dict[str, set[str]] = {key: set(e.get("exported_services") or []) for key, e in saved_envs.items()}
        self._last_started: datetime = datetime.now(timezone.utc)   # the conversation's start, until a checkpoint

    def due(self) -> bool:
        """Whether this turn boundary is checkpointed: the run's ``checkpoint_min_interval_seconds``
        (``INTERVAL_DEFAULT_SECONDS`` when unset) has passed since the last checkpoint started, or since the
        conversation (or its resume) started."""
        interval = (self._context.metadata.get("user_overrides") or {}).get(INTERVAL_OVERRIDE)
        interval = INTERVAL_DEFAULT_SECONDS if interval is None else float(interval)
        return (datetime.now(timezone.utc) - self._last_started).total_seconds() >= interval

    async def save(self, turn: int, state: dict) -> Optional[str]:
        """Write the checkpoint after ``turn`` completed turns; its url, or None when it failed (recorded, logged)."""
        started = datetime.now(timezone.utc)
        self._last_started = started
        prefix_key = f"{run_prefix_key(self._instance, self._step_id)}turn-{turn:04d}/"
        store = get_config().get_object_store()
        try:
            agents = await asyncio.gather(*(
                save_agent(agent, url, context_id, store.object_url(f"{prefix_key}agent-{agent.agent_name}/"))
                for agent, url, context_id in self._agents))
            envs: dict[str, dict] = {}
            for deployed in self._context.deployed_envs:
                key = env_key(deployed)
                envs[key] = await save_env(self._context, deployed, self._step_id, prefix_key,
                                           self._last_change_id.get(key, 0), self._last_universe.get(key),
                                           self._exported.get(key))
            segments = copy.deepcopy(self._segments)
            for key, entry in envs.items():
                changes = entry.get("changes") or {}
                if changes.get("object_url"):
                    segments.setdefault(key, []).append({"object_url": changes["object_url"], "segment": self._segment,
                                                         "count": changes.get("count")})
            record = {
                "format": FORMAT, "created_at_utc": now_utc(), "instance_id": self._instance,
                "task_id": self._context.metadata.get("task_id"),
                "task_version": self._context.metadata.get("task_version"),
                "step_id": self._step_id, "prompt_id": self._prompt_id, "turn": turn, "segment": self._segment,
                "agent_model": self._context.agent_model,
                "agents": {saved["agent_name"]: saved for saved in agents}, "envs": envs,
                "env_changes_segments": segments,
                "resumes": copy.deepcopy((self._context.metadata.get(RESUMED_KEY) or {}).get(self._step_id) or []),
                "state": state, "context": self._context.to_safe_dict(),
            }
            url = await asyncio.to_thread(store.put, prefix_key + CHECKPOINT_FILE,
                                          json.dumps(record, default=str).encode(), content_type="application/json")
        except Exception as e:  # noqa: BLE001 - a checkpoint never fails the conversation
            logger.warning(f"prompt_agent '{self._step_id}': checkpoint after turn {turn} failed (continuing): "
                           f"{type(e).__name__}: {e}")
            entry = self._context.metadata.setdefault(CHECKPOINTS_KEY, {}).setdefault(self._step_id, {})
            entry["last_error"] = {"turn": turn, "error": f"{type(e).__name__}: {str(e)[:500]}", "at": now_utc()}
            return None
        for key, entry in envs.items():
            self._last_change_id[key] = int((entry.get("changes") or {}).get("last_id") or 0)
            self._last_universe[key] = (entry["universe"]["id"], entry["universe"]["version"])
            self._exported[key] = set(entry.get("exported_services") or [])
        self._segments = segments
        seconds = round((datetime.now(timezone.utc) - started).total_seconds(), 1)
        self._context.metadata.setdefault(CHECKPOINTS_KEY, {})[self._step_id] = {
            "turn": turn, "object_url": url, "at": now_utc(), "seconds": seconds, "instance_id": self._instance}
        logger.info(f"prompt_agent '{self._step_id}': checkpoint after turn {turn} written in {seconds}s: {url}")
        return url
