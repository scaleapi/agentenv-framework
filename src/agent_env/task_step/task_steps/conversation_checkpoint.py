"""prompt_agent's turn checkpoints, and the resume of a conversation from one.

With checkpoints on (``user_overrides.checkpoint_turns``, ``agent-env task run --checkpoint-turns``, or the step's
``checkpoint_turns``), prompt_agent writes one at a turn boundary, once the user side answered and before the next
message goes to the agent: each agent's snapshot/v1 session, each deployed env's state (an export into one versioned
EnvironmentUniverseArtifact per run and env, with its clock, held still while the checkpoint is written, and its
changelog rows since the last checkpoint), the models the conversation runs, and the step's own records and state.
``checkpoint.json`` is written last, so a checkpoint whose record exists is whole; a checkpoint that fails is recorded
in ``metadata["conversation_checkpoints"]`` and never fails the conversation.

A resume (``agent-env task run --resume-from``) runs the task again on fresh sandboxes. The checkpointed step, before
it sends anything, loads each env's checkpoint universe, exports the env again and refuses to go on unless it equals
the checkpoint, loads each agent's session under its context id, puts back its records, sets each env's clock to the
checkpoint's time, and goes on with the message the dead run was about to send. Anything it can't restore, it refuses.
"""
from __future__ import annotations

import asyncio
import copy
import hashlib
import json
import logging
import os
import re
import tarfile
import tempfile
import uuid
import zipfile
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
from agent_env.artifact import EnvironmentUniverseArtifact
from agent_env.config.model import RUN_ENDPOINT_OVERRIDES, without_credentials
from agent_env.entity.pins import reads_so_far
from agent_env.entity.refs import EntityKind
from agent_env.env import legacy_protocol
from agent_env.env.env import Env, gateway_url_of
from agent_env.env.gateway.constants import CHANGES_PAGE_MAX, EXT_CLOCK_URI
from agent_env.store import get_config
from agent_env.store.ids import derive_id
from agent_env.task_step.context import DeployedAgent, StepContextError, TaskStepContext, strip_redacted_keys
from agent_env.task_step.task_steps.load_artifact import LoadArtifactTaskStep
from agent_env.task_step.task_steps.snapshot_env import (  # noqa: F401 - joined_changes re-exported
    RESUME_KEY, SnapshotEnvTaskStep, _changes_route, joined_changes, segment_of,
)

logger = logging.getLogger(__name__)

FORMAT = "agentenv-conversation-checkpoint/2"
#: The run override (and the step field) that turns checkpoints on.
CHECKPOINT_OVERRIDE = "checkpoint_turns"
#: The run override that spaces checkpoints out: a turn boundary less than this many seconds after the last checkpoint
#: (or the start of the conversation) is skipped; 0 checkpoints every boundary.
INTERVAL_OVERRIDE = "checkpoint_min_interval_seconds"
#: A checkpoint re-exports each service whose data changed, minutes on a large one (a 6 GB drive took 4-10), so by
#: default a run checkpoints at most every 15 minutes.
INTERVAL_DEFAULT_SECONDS = 900.0
#: Where each step records its latest checkpoint, or why the last one failed.
CHECKPOINTS_KEY = "conversation_checkpoints"
#: Where a resumed step records each resume it is made of, oldest first.
RESUMED_KEY = "conversation_resumed"
CHECKPOINT_FILE = "checkpoint.json"
#: The steps whose state lives in the gateway or an agent's memory, out of any export: a run that has them registers
#: triggers that would start over, and fire again, in a resumed run.
TRIGGER_REGISTRATIONS = ("env_trigger_registrations", "agent_trigger_registrations")
_KEY_DIR = "conversation_checkpoints"
# Each execution of a step writes its checkpoints below an attempt folder of its own, named so the latest sorts last.
_CHECKPOINT_KEY = re.compile(r"/(attempt-\d{8}T\d{12}Z-[0-9a-f]{6})/turn-(\d+)/" + re.escape(CHECKPOINT_FILE) + "$")
# Metadata keys keyed by step id a resume doesn't carry over: what the fresh run's steps record again, what is carried
# another way, and what describes sandboxes that are gone.
_NOT_CARRIED = frozenset({
    "models", "model_endpoints", "a2a_conversations", "trajectory_formats", "step_usage", CHECKPOINTS_KEY, RESUMED_KEY,
    "env_trigger_state", "agent_trigger_state", "server_fault_logs", "agent_loaded_snapshots",
})
_ENV_EXPORT_TIMEOUT_SECONDS = 1800  # a large service (a 6 GB drive) can take minutes to export
_CHANGES_TIMEOUT_SECONDS = 120
_CLOCK_TIMEOUT_SECONDS = 30
# How many times a clock held still for a checkpoint is asked to go again before the run fails.
_THAW_ATTEMPTS = 3
# How many times a resume exports the restored env and compares it before it refuses to go on.
_ENV_CHECK_ATTEMPTS = 2
# A JSON file or zip member that differs byte for byte is parsed to compare its rows only up to this size.
_JSON_COMPARE_MAX_BYTES = 256 * 1024 * 1024
# What mkstemp adds to the name of a service's one exported file (snapshot_env's ``<service>-XXXXXXXX.<ext>``).
_GENERATED_NAME = re.compile(r"^(?P<stem>.+)-[a-z0-9_]{8}(?P<ext>\.[^./]+)?$")


class CheckpointNotFound(RuntimeError):
    pass


class ClockThawError(RuntimeError):
    """A clock a checkpoint held still couldn't be set going again: the conversation can't go on at a stopped time."""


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
    """Whether a resume exports each restored env again and refuses to go on unless it equals its checkpoint
    (``conversation_resume``'s ``verify_env``, on unless set false)."""
    return (context.metadata.get(RESUME_KEY) or {}).get("verify_env", True) is not False


def registered_triggers(context: TaskStepContext) -> list[str]:
    """The trigger registrations the run made, which a checkpoint can't keep."""
    return [name for name in TRIGGER_REGISTRATIONS if context.metadata.get(name)]


def run_prefix_key(instance_id: str, step_id: str) -> str:
    """The object key below which a run's checkpoints of a step are written."""
    return f"{get_config().get_artifact_key_prefix()}{_KEY_DIR}/instance_id={instance_id}/{step_id}/"


def new_attempt() -> str:
    return f"attempt-{datetime.now(timezone.utc):%Y%m%dT%H%M%S%f}Z-{uuid.uuid4().hex[:6]}"


def checkpoint_key(instance_id: str, step_id: str, attempt: str, turn: int) -> str:
    return f"{run_prefix_key(instance_id, step_id)}{attempt}/turn-{turn:04d}/"


def env_key(deployed) -> str:
    """One deployed env's name in a checkpoint: its env id, with the step that deployed it when a step did."""
    step = (deployed.metadata or {}).get("deploy_step_id")
    return f"{deployed.env_id}@{step}" if step else deployed.env_id


def now_utc() -> str:
    return datetime.now(timezone.utc).isoformat()


def _safe_name(key: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]", "-", key)


# ---- reading a checkpoint -----------------------------------------------------------------------------------------
def read_json(object_url: str) -> dict:
    return json.loads(get_config().get_object_store_at(object_url).get(object_url))


def _latest(urls: list[str]) -> Optional[str]:
    """The checkpoint of ``urls`` written last: the latest attempt's, and of it the latest turn."""
    found = [(m.group(1), int(m.group(2)), url) for url in urls if (m := _CHECKPOINT_KEY.search("/" + url.lstrip("/")))]
    return max(found)[2] if found else None


def latest_in(instance_id: str, step_id: Optional[str] = None) -> str:
    """The object url of the latest whole checkpoint a run instance wrote (of ``step_id``, else of any step)."""
    store = get_config().get_object_store()
    base = f"{get_config().get_artifact_key_prefix()}{_KEY_DIR}/instance_id={instance_id}/"
    key = _latest(store.list(base + (f"{step_id}/" if step_id else "")))
    if key is None:
        raise CheckpointNotFound(f"run instance {instance_id!r} wrote no checkpoint below {store.object_url(base)}")
    return store.object_url(key)


def earlier_in_run(record: dict) -> list[str]:
    """The object urls of the other whole checkpoints the run that wrote ``record`` wrote of its step, latest first
    (by attempt, then turn), those after ``record``'s turn left out."""
    instance, step_id = record.get("instance_id"), record.get("step_id")
    if not instance or not step_id:
        return []
    store = get_config().get_object_store()
    found = [(m.group(1), int(m.group(2)), key) for key in store.list(run_prefix_key(instance, step_id))
             if (m := _CHECKPOINT_KEY.search("/" + key.lstrip("/")))]
    turn = int(record.get("turn") or 0)
    return [store.object_url(key) for attempt, t, key in sorted(found, reverse=True)
            if t < turn or (t == turn and attempt != record.get("attempt"))]


def resolve(reference: str) -> str:
    """The object url of the checkpoint ``reference`` names: a checkpoint.json url, or a prefix holding checkpoints
    (the latest); a run's context JSON, or the output folder ``task run`` wrote it to, whose
    ``metadata.conversation_checkpoints`` names it (else the run's instance id does); or a run instance id (its
    latest)."""
    if "://" in reference:
        if reference.rstrip("/").endswith(CHECKPOINT_FILE):
            return reference
        url = _latest(get_config().get_object_store_at(reference).list_at(reference.rstrip("/") + "/"))
        if url is None:
            raise CheckpointNotFound(f"no checkpoint below {reference}")
        return url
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
        recorded = [entry["object_url"] for entry in (metadata.get(CHECKPOINTS_KEY) or {}).values()
                    if isinstance(entry, dict) and entry.get("object_url")]
        if recorded:
            return _latest(recorded) or recorded[-1]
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


def saved_metadata(metadata: dict) -> dict:
    """The run's metadata as a checkpoint keeps it: without secrets (``strip_redacted_keys``) or a URL's credentials,
    an endpoint override kept as its host (``without_credentials``)."""
    return without_credentials(strip_redacted_keys(copy.deepcopy(metadata)))


def inherited_overrides(record: dict) -> dict:
    """The dead run's overrides a resume runs with, unless its own command sets them: all but the endpoints, which a
    checkpoint keeps only as their hosts."""
    overrides = ((record.get("context") or {}).get("metadata") or {}).get("user_overrides") or {}
    return {key: value for key, value in overrides.items() if key not in RUN_ENDPOINT_OVERRIDES}


def run_pins() -> dict[str, dict[str, int]]:
    """The version of each env and agent the run read at its latest so far, as ``user_overrides["pins"]`` takes them,
    so a resume deploys the env and agent builds the dead run did. Artifacts aren't pinned: a task names the ones it
    loads, and a run writes others under ids a later read takes at their latest."""
    pins: dict[str, dict[str, int]] = {}
    for read in reads_so_far():
        if read.asked is None and not read.alias and read.kind in (EntityKind.ENV, EntityKind.AGENT):
            pins.setdefault(str(read.kind), {}).setdefault(read.id, read.version)
    return pins


def model_mismatches(saved: dict, now: dict) -> list[str]:
    """What differs between the models (and their settings) a conversation ran and those a resume would run it on."""
    out = []
    for role in sorted(set(saved) | set(now)):
        before, after = saved.get(role) or {}, now.get(role) or {}
        for key in sorted(set(before) | set(after)):
            if before.get(key) != after.get(key):
                out.append(f"{role} {key}: {before.get(key)!r} in the conversation, {after.get(key)!r} now")
    return out


#: The agent config fields that change what a conversation's agent does: a resume must send each the same.
_RUN_SETTINGS = ("model", "effort", "harness", "max_turns", "max_thinking_tokens", "max_output_tokens", "context_window",
                 "output_format")


def run_settings(config: dict) -> dict:
    """What a conversation records of the config an agent was sent (``negotiate_agent_config``'s fields): its run
    settings, and digests of its system prompt and model params, which may be long."""
    out = {key: config[key] for key in _RUN_SETTINGS if config.get(key) is not None}
    for key in ("system_prompt", "model_params"):
        if config.get(key):
            out[f"{key}_sha256"] = hashlib.sha256(json.dumps(config[key], sort_keys=True, default=str).encode()).hexdigest()
    return out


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


async def load_agent(agent: DeployedAgent, url: str, saved: dict, context_id: Optional[str] = None) -> str:
    """Restore a snapshot ``save_agent`` wrote into the freshly deployed ``agent``, under ``context_id``, else the
    context id it was saved from; the context id the agent answers with."""
    target = context_id or saved["context_id"]
    card = agent.a2a_card or {}
    if not can_snapshot(agent):
        raise RuntimeError(f"agent '{agent.agent_name}' advertises no snapshot/v1 load, so its session can't be restored")
    ext = A2AAgent.find_extension(card, A2AAgent.EXT_SNAPSHOT)
    method, path = A2AAgent.operation(ext, "load")
    store = transfer_store(get_config().get_object_store(), url, card, sandbox_type=agent.sandbox_type)
    call = await asyncio.to_thread(snapshot_load_call, method, store, agent_name=agent.agent_name,
                                   bundle_url=saved["prefix_url"], file_names=set(saved["files"]),
                                   target_context_id=target, sandbox_type=agent.sandbox_type,
                                   state=A2AAgent.keeps_snapshot_state(card))
    answer = await invoke_transfer(url + path, call, verb="PUT", operation="snapshot load",
                                   timeout=TRANSFER_TIMEOUT_SECONDS, response_model=ObjectSnapshotLoadResponse,
                                   store=store, headers=agent.control_headers)
    if answer.context_id != target:
        raise RuntimeError(f"agent '{agent.agent_name}' loaded its snapshot as context {answer.context_id!r}, not "
                           f"{target!r}")
    return answer.context_id


def compare_agent_sessions(saved: dict, restored: dict) -> list[str]:
    """How a session ``load_agent`` restored, saved again (``save_agent``), differs from the one the checkpoint saved;
    [] when it is the same. Each object is streamed to a temporary file. The one difference a load makes is the
    session's own id, which the agent mints anew (Claude Code's ``sessionId``, Codex's thread id): it is put back to
    the saved one before comparing, so the transcript must be the same record for record, and each workspace file
    (Claude Code's CLI state included) the same bytes and mode at the same path. A file named by the session's id
    must also be there under the new id, as the CLI reads it under its session (a task list, a todo file), its
    transcript excepted, which is the transcript compared. The new id is put back only where the load wrote it (a
    load rewrites Claude Code's ``sessionId`` fields and Codex's ``session_meta`` id, and leaves the old id wherever
    else the session named it), so nothing else may differ."""
    out = []
    names = set(saved["files"]) | set(restored["files"])
    if set(saved["files"]) != set(restored["files"]):
        out.append(f"objects {sorted(saved['files'])} saved, {sorted(restored['files'])} restored")
    with tempfile.TemporaryDirectory(prefix="resume-agent-check-") as folder:
        local: dict[tuple[str, str], str] = {}
        for side, record in (("saved", saved), ("restored", restored)):
            for name in names & set(record["files"]):
                url = record["prefix_url"].rstrip("/") + "/" + name
                local[(side, name)] = path = os.path.join(folder, f"{side}-{name}")
                get_config().get_object_store_at(url).download_to_file(url, path)
        old_lines = _jsonl(local[("saved", SNAPSHOT_TRAJECTORY_OBJECT_NAME)])
        new_lines = _jsonl(local[("restored", SNAPSHOT_TRAJECTORY_OBJECT_NAME)])
        if old_lines is None or new_lines is None:
            # A transcript that isn't JSON lines (an agent that saves its session as an archive): the same members,
            # or else the same bytes, with no id to put back.
            pa, pb = (local[(side, SNAPSHOT_TRAJECTORY_OBJECT_NAME)] for side in ("saved", "restored"))
            if tarfile.is_tarfile(pa) and tarfile.is_tarfile(pb):
                out += [f"transcript archive: {d}" for d in _workspace_differences(pa, pb, {})]
            elif _sha256(pa) != _sha256(pb):
                out.append("transcript: its bytes differ")
            old_lines = new_lines = []
        ids = _id_mapping(old_lines, new_lines)
        if ids is None:
            out.append("the restored transcript's session ids don't map one to one onto the saved one's")
            ids = {}
        back = {after: before for before, after in ids.items()}
        swapped = [json.loads(_swap(json.dumps(line), back)) for line in new_lines]
        if swapped != old_lines:
            first = next((i for i, (a, b) in enumerate(zip(old_lines, swapped)) if a != b), min(len(swapped),
                                                                                                len(old_lines)))
            out.append(f"transcript: {len(old_lines)} vs {len(new_lines)} records, first differing at record {first}")
        if (("saved", SNAPSHOT_STATE_OBJECT_NAME) in local and ("restored", SNAPSHOT_STATE_OBJECT_NAME) in local
                and Path(local[("saved", SNAPSHOT_STATE_OBJECT_NAME)]).read_text(errors="replace")
                != _swap(Path(local[("restored", SNAPSHOT_STATE_OBJECT_NAME)]).read_text(errors="replace"), back)):
            out.append("state differs")
        if ("saved", SNAPSHOT_WORKSPACE_OBJECT_NAME) in local and ("restored", SNAPSHOT_WORKSPACE_OBJECT_NAME) in local:
            out += _workspace_differences(local[("saved", SNAPSHOT_WORKSPACE_OBJECT_NAME)],
                                          local[("restored", SNAPSHOT_WORKSPACE_OBJECT_NAME)], ids)
    return out


def _jsonl(path: str) -> Optional[list]:
    """The JSON records of a JSON lines file; None for a file that isn't one."""
    try:
        with open(path, "rb") as f:
            return [json.loads(line) for line in f if line.strip()]
    except (ValueError, UnicodeDecodeError):
        return None


def _session_ids(lines: list) -> set[str]:
    """The ids a transcript names its session by: Claude Code's ``sessionId`` on each record, Codex's thread id in its
    ``session_meta`` record."""
    found = set()
    for line in lines:
        if not isinstance(line, dict):
            continue
        if isinstance(line.get("sessionId"), str):
            found.add(line["sessionId"])
        payload = line.get("payload")
        if line.get("type") == "session_meta" and isinstance(payload, dict) and isinstance(payload.get("id"), str):
            found.add(payload["id"])
    return found


def _id_mapping(old_lines: list, new_lines: list) -> Optional[dict[str, str]]:
    old, new = _session_ids(old_lines), _session_ids(new_lines)
    if old == new:
        return {}
    if len(new) == 1:
        return {before: next(iter(new)) for before in old}
    return None


def _swap(text: str, ids: dict[str, str]) -> str:
    for before, after in ids.items():
        text = text.replace(before, after)
    return text


def _members(archive: str) -> dict[str, tuple]:
    """Each archive member by path: its kind, permission bits and content digest (a link's target); not its owner or
    times, which a restore sets afresh."""
    members = {}
    with tarfile.open(archive, mode="r:*") as tar:
        for info in tar:
            name = info.name.rstrip("/").removeprefix("./")
            if info.isfile():
                digest = hashlib.sha256()
                with tar.extractfile(info) as f:
                    for chunk in iter(lambda: f.read(1 << 20), b""):
                        digest.update(chunk)
                members[name] = ("file", info.mode & 0o7777, digest.hexdigest())
            elif info.issym() or info.islnk():
                members[name] = ("link", info.mode & 0o7777, info.linkname)
            else:
                members[name] = ("dir" if info.isdir() else str(info.type), info.mode & 0o7777, None)
    return members


def _id_named_contents(archive: str, ids: set[str]) -> dict[str, bytes]:
    """The bytes of each file whose path names one of ``ids``: a session's own state, kept small (a task list)."""
    contents = {}
    with tarfile.open(archive, mode="r:*") as tar:
        for info in tar:
            if info.isfile() and any(i in info.name for i in ids):
                with tar.extractfile(info) as f:
                    contents[info.name.rstrip("/").removeprefix("./")] = f.read()
    return contents


def _workspace_differences(saved: str, restored: str, ids: dict[str, str]) -> list[str]:
    before, after = _members(saved), _members(restored)
    out = []
    # A file named by the session's id may move to the new id's name (checked below), so only the others must stay.
    changed = sorted(name for name, member in before.items()
                     if after.get(name) != member and not any(old in name for old in ids))
    if changed:
        out.append(f"workspace: {changed[:10]} changed or missing")
    old_contents = _id_named_contents(saved, set(ids)) if ids else {}
    new_contents = _id_named_contents(restored, set(ids.values())) if ids else {}
    renamed = {}
    for name, member in before.items():
        target = _swap(name, ids)
        if target == name:
            continue
        renamed[target] = name
        if any(name.endswith(f"{old}.jsonl") for old in ids):
            continue   # the transcript, compared record for record
        if target not in after or after[target][:2] != member[:2] or (
                member[0] == "file" and old_contents.get(name, b"").decode(errors="replace")
                != _swap(new_contents.get(target, b"").decode(errors="replace"), {v: k for k, v in ids.items()})):
            out.append(f"workspace: {name} isn't there under the restored session as {target}")
    extra = sorted(name for name in set(after) - set(before) if name not in renamed)
    if extra:
        out.append(f"workspace: {extra[:10]} only in the restored agent")
    return out


# ---- clocks --------------------------------------------------------------------------------------------------------
async def clock_state(deployed) -> Optional[dict]:
    """The env's clock state; None for an env that keeps no clock. Raises when it keeps one it can't report."""
    if not deployed.supports(EXT_CLOCK_URI, "state"):
        return None
    state = await deployed.invoke(EXT_CLOCK_URI, "state", timeout=_CLOCK_TIMEOUT_SECONDS)
    return {k: v for k, v in state.items() if k not in ("followers", "env_get_time_url")}


async def freeze_clock(deployed, frozen: dict[str, tuple[Any, float]]) -> None:
    """Hold the env's clock still (clock/v1 set_rate 0, which keeps its time and its triggers' marks) while a checkpoint
    is written, so writing it takes no time on the env's clock, adding it to ``frozen`` with the rate to set it going
    again at before the write, so a write whose answer is lost is undone too. An unarmed or still clock is left be."""
    if not deployed.supports(EXT_CLOCK_URI, "set_rate"):
        return
    state = await clock_state(deployed) or {}
    rate = state.get("virtual_seconds_per_real_second")
    if not state.get("armed") or not isinstance(rate, (int, float)) or rate <= 0:
        return
    frozen[env_key(deployed)] = (deployed, float(rate))
    await deployed.invoke(EXT_CLOCK_URI, "set_rate", {"virtual_seconds_per_real_second": 0},
                          timeout=_CLOCK_TIMEOUT_SECONDS)


async def thaw_clocks(frozen: dict[str, tuple[Any, float]]) -> None:
    """Set each clock ``freeze_clock`` held going again at its rate, trying each ``_THAW_ATTEMPTS`` times; raises ClockThawError
    naming those that stayed still."""
    stuck = []
    for key, (deployed, rate) in frozen.items():
        for attempt in range(_THAW_ATTEMPTS):
            try:
                await deployed.invoke(EXT_CLOCK_URI, "set_rate", {"virtual_seconds_per_real_second": rate},
                                      timeout=_CLOCK_TIMEOUT_SECONDS)
                break
            except Exception as e:  # noqa: BLE001 - tried again, then raised
                logger.warning(f"checkpoint: setting env '{key}'s clock going again failed (try {attempt + 1}): {e}")
                await asyncio.sleep(2 * attempt + 1)
        else:
            stuck.append(key)
    if stuck:
        raise ClockThawError(f"the clocks of envs {stuck} were held still for a checkpoint and couldn't be set going "
                             "again; the conversation can't go on at a stopped time")


def clock_rate(context: TaskStepContext, deployed, clock: dict) -> float:
    """The clock's rate at the checkpoint: as its state reports it, else as the run's last sync_env_clock set it."""
    for key in ("virtual_seconds_per_real_second", "rate"):
        if isinstance(clock.get(key), (int, float)):
            return float(clock[key])
    configured = _clock_configurations(context, deployed)
    return float(configured[-1].get("virtual_seconds_per_real_second", 1.0)) if configured else 1.0


def _clock_configurations(context: TaskStepContext, deployed) -> list[dict]:
    step = (deployed.metadata or {}).get("deploy_step_id")
    return [c for c in context.metadata.get("clock_configurations") or []
            if c.get("env_id") == deployed.env_id and (not step or c.get("deploy_step_id") in (None, step))]


async def restore_clock(context: TaskStepContext, step_id: str, saved: dict) -> Optional[dict]:
    """The env's clock back at the checkpoint's exact virtual time, held still there (its servers following it again)
    until ``start_clock`` sets it going at the checkpoint's rate right before the first message, as the dead run set
    it going when its checkpoint was written. None for a clock that wasn't armed then and isn't now; raises when the
    fresh env can't be put exactly where the checkpoint's clock was."""
    deployed = find_deployed(context, saved)
    clock = saved.get("clock")
    if clock is None:
        return None
    if clock.get("armed"):
        if not clock.get("virtual_time") or not deployed.supports(EXT_CLOCK_URI, "set_time"):
            raise StepContextError(f"resume: env '{saved['env_id']}'s clock was armed at the checkpoint, and this run "
                                   "can't set it there")
        restored = await resync_clock(context, step_id, deployed, {**clock, "virtual_seconds_per_real_second": 0})
        now = await clock_state(deployed) or {}
        if (not now.get("armed") or _instant(now.get("virtual_time")) != _instant(clock["virtual_time"])
                or now.get("time_zone") != clock.get("time_zone")):
            raise StepContextError(f"resume: env '{saved['env_id']}'s clock reads {now.get('virtual_time')!r} "
                                   f"({now.get('time_zone')}), not the checkpoint's {clock['virtual_time']!r} "
                                   f"({clock.get('time_zone')})")
        return {**restored, "virtual_seconds_per_real_second": clock_rate(context, deployed, clock),
                "checked": now.get("virtual_time")}
    if ((await clock_state(deployed)) or {}).get("armed"):
        raise StepContextError(f"resume: env '{saved['env_id']}'s clock wasn't armed at the checkpoint, and this run "
                               "armed it")
    return None


async def start_clock(context: TaskStepContext, saved: dict, restored: Optional[dict]) -> None:
    """Set a clock ``restore_clock`` held at the checkpoint's time going at the checkpoint's rate (clock/v1 set_rate,
    which keeps its time)."""
    rate = (restored or {}).get("virtual_seconds_per_real_second")
    if rate:
        await find_deployed(context, saved).invoke(EXT_CLOCK_URI, "set_rate", {"virtual_seconds_per_real_second": rate},
                                                   timeout=_CLOCK_TIMEOUT_SECONDS)


def _instant(text: Any) -> Optional[datetime]:
    try:
        return datetime.fromisoformat(str(text).replace("Z", "+00:00"))
    except ValueError:
        return None


async def resync_clock(context: TaskStepContext, step_id: str, deployed, clock: dict) -> dict:
    """Arm the env's clock at the checkpoint's virtual time and rate, and have its servers (and agents, as the run's
    own sync had them) follow it again, as the run's sync_env_clock did: a load resets the servers it loads, so they
    must be told to follow the clock again, or they answer real time. What the sync was given."""
    # Here, not at the top: sync_env_clock imports a2a_agent.clock, which imports the task steps, this one among them.
    from agent_env.task_step.task_steps.sync_env_clock import SyncEnvClockTaskStep

    configured = _clock_configurations(context, deployed)
    last = configured[-1] if configured else {}
    sync = SyncEnvClockTaskStep(
        id=f"{step_id}--resume-clock", version=None, env_id=deployed.env_id,
        env_step_id=(deployed.metadata or {}).get("deploy_step_id"),
        virtual_time=clock["virtual_time"], virtual_seconds_per_real_second=clock_rate(context, deployed, clock),
        # the run's own sync already refused a server it needed to follow; one that doesn't follow is left alone
        tolerate_missing_sync_time=True,
        timezone=clock.get("time_zone") or last.get("timezone"),
        agent_clock=bool(last.get("agent_clock")), require_agent_clock=bool(last.get("require_agent_clock")))
    await sync.execute(context)
    return {"virtual_time": clock["virtual_time"], **({"time_zone": sync.timezone} if sync.timezone else {})}


# ---- envs ----------------------------------------------------------------------------------------------------------
async def read_changes(deployed, after_id: int) -> tuple[list[dict], int]:
    """The env's changelog rows (changes/v1) after ``after_id``, oldest first, and the last row's id."""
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


def changelog_tracked(env, servers: list, loaded: set[str]) -> set[str]:
    """The services whose every change the env's changelog shows: those a gateway fronts with a schema in its database
    (``legacy_protocol.definition_servers``: a multi env's MCP servers and websites, a website env's site, an env's one
    MCP server), whose changelog triggers a load installed (``loaded``). A computer, an app on one, the website
    browser, or a service the env never loaded keeps changes no changelog row shows, so a checkpoint exports it
    every time."""
    db_clients = {(server.environment_name, server.mcp) for server in legacy_protocol.definition_servers(env)}
    return {server.environment_name for server in servers
            if server.record is None and (server.environment_name, server.mcp) in db_clients
            and server.environment_name in loaded}


async def save_env(context: TaskStepContext, deployed, step_id: str, prefix_key: str, last_change_id: int,
                   base: Optional[tuple[str, Optional[int]]] = None, exported_before: Optional[set[str]] = None, *,
                   clock: Optional[dict] = None) -> dict:
    """One deployed env at a checkpoint: its state in a new version of the run's checkpoint universe, its ``clock``,
    and its changelog rows since ``last_change_id``. A service is exported again unless the changelog shows its every
    change (``changelog_tracked``) and shows none since ``base`` (the last checkpoint's universe, else the universe
    the env loaded), whose artifact for it the universe then takes. Without a readable changelog every service is
    exported."""
    key = env_key(deployed)
    instance = context.instance_id or context.metadata.get("instance_id") or f"adhoc-{uuid.uuid4().hex[:12]}"
    entry: dict[str, Any] = {"env_id": deployed.env_id, "deploy_step_id": (deployed.metadata or {}).get("deploy_step_id"),
                             "clock": clock}
    changed: Optional[set[str]] = None
    try:
        rows, last = await read_changes(deployed, last_change_id)
        changes_url = None
        if rows:
            data = "".join(json.dumps(row, default=str) + "\n" for row in rows).encode()
            changes_url = await asyncio.to_thread(get_config().get_object_store().put,
                                                  f"{prefix_key}env-{_safe_name(key)}-changes.jsonl",
                                                  data, content_type="application/jsonl")
        entry["changes"] = {"object_url": changes_url, "count": len(rows), "after_id": last_change_id, "last_id": last}
        schemas = {row.get("schema_name") for row in rows}
        changed = None if None in schemas else {str(name) for name in schemas}
    except Exception as e:  # noqa: BLE001 - without the changelog every service is exported
        logger.warning(f"checkpoint: changelog of env '{deployed.env_id}' unreadable, exporting every service: {e}")
        entry["changes"] = {"error": f"{type(e).__name__}: {str(e)[:200]}", "last_id": last_change_id}
    env = await asyncio.to_thread(Env.get, deployed.env_id, deployed.env_version)
    gateway = gateway_url_of(deployed)
    servers = SnapshotEnvTaskStep._snapshot_servers(await legacy_protocol.backing_servers(deployed, gateway, env), env)
    names = {server.environment_name for server in servers}
    reusable: dict[str, Any] = {}
    loaded_ref = SnapshotEnvTaskStep._resolve_loaded_universe_ref(deployed)
    base = base or loaded_ref
    if changed is not None and changed <= names and base is not None and loaded_ref is not None:
        try:
            loaded = {a.environment_name for a in await asyncio.to_thread(
                lambda: EnvironmentUniverseArtifact.get(loaded_ref[0], version=loaded_ref[1]).get_environment_artifacts())}
            previous = await asyncio.to_thread(
                lambda: EnvironmentUniverseArtifact.get(base[0], version=base[1]).get_environment_artifacts())
        except Exception as e:  # noqa: BLE001 - exporting everything is always right, only slower
            logger.warning(f"checkpoint: universes {loaded_ref} / {base} of env '{deployed.env_id}' unreadable: {e}")
        else:
            tracked = changelog_tracked(env, servers, loaded) - changed
            reusable = {a.environment_name: a for a in previous if a.environment_name in tracked}
    export = names - set(reusable)
    result = await SnapshotEnvTaskStep.snapshot_env_state(
        env=env, gateway_url=gateway, deployed=deployed, export_timeout_seconds=_ENV_EXPORT_TIMEOUT_SECONDS,
        snapshot_id=derive_id(instance, f"checkpoint-{step_id}-{_safe_name(key)}"),
        only=export, reuse=list(reusable.values()))
    snapshotted = set(result.environments_snapshotted)
    entry["universe"] = {"id": result.environment_universe_artifact_id,
                         "version": result.environment_universe_artifact_version,
                         "services": result.environments_snapshotted}
    entry["exported"] = sorted(export & snapshotted)
    entry["reused"] = sorted(reusable)
    entry["base"] = list(base) if reusable else None
    # Each service whose artifact in this universe is an export of this conversation's env, this checkpoint's or an
    # earlier one's, as against one taken unchanged from the universe the run loaded: what a resume compares.
    entry["exported_services"] = sorted((snapshotted - set(reusable)) | ((exported_before or set()) & set(reusable)))
    return entry


def find_deployed(context: TaskStepContext, saved: dict):
    """The fresh run's deployment of the env a checkpoint saved."""
    candidates = [d for d in context.deployed_envs if d.env_id == saved["env_id"]]
    if saved.get("deploy_step_id"):
        named = [d for d in candidates if (d.metadata or {}).get("deploy_step_id") == saved["deploy_step_id"]]
        candidates = named or candidates
    if len(candidates) != 1:
        raise StepContextError(f"resume: the run has {len(candidates)} deployments of env '{saved['env_id']}' to "
                               "restore its checkpoint into, not one")
    return candidates[0]


async def restore_env(context: TaskStepContext, step_id: str, saved: dict) -> dict:
    """Load a checkpoint's universe into the fresh env: each service reset to the exported state, ids and all. What
    was restored; its clock is set by ``restore_clock``."""
    deployed = find_deployed(context, saved)
    universe = saved["universe"]
    load = LoadArtifactTaskStep(id=f"{step_id}--resume-load", version=None, env_id=deployed.env_id,
                                env_step_id=(deployed.metadata or {}).get("deploy_step_id"),
                                artifacts=[{"id": universe["id"], "version": universe["version"]}])
    await load.execute(context)
    return {"env_id": deployed.env_id, "universe": universe, "clock": None}


async def verify_env(context: TaskStepContext, step_id: str, saved: dict) -> dict:
    """Export the restored env again and compare it, service by service, with the checkpoint's export: whether the env
    a resume goes on with is the env the conversation left. A service the checkpoint took unchanged from the universe
    the run loaded is loaded from that same artifact again and isn't compared. A check that fails (an export that
    timed out, say) is tried once more. Never raises; the caller refuses a check that failed or found a difference."""
    exported = saved.get("exported_services")
    only = set(exported) if isinstance(exported, list) else None
    if only is not None and not only:
        return {"checked": True, "equal": True, "differences": {}, "compared": [],
                "not_compared": "every service was loaded from the universe the run started from, unchanged"}
    instance = context.instance_id or context.metadata.get("instance_id") or f"adhoc-{uuid.uuid4().hex[:12]}"
    for attempt in range(_ENV_CHECK_ATTEMPTS):
        try:
            deployed = find_deployed(context, saved)
            env = await asyncio.to_thread(Env.get, deployed.env_id, deployed.env_version)
            result = await SnapshotEnvTaskStep.snapshot_env_state(
                env=env, gateway_url=gateway_url_of(deployed), deployed=deployed, only=only, reuse=[],
                snapshot_id=derive_id(instance, f"resume-check-{step_id}-{_safe_name(env_key(deployed))}"),
                export_timeout_seconds=_ENV_EXPORT_TIMEOUT_SECONDS)
            differences = await asyncio.to_thread(
                compare_universes, (saved["universe"]["id"], saved["universe"]["version"]),
                (result.environment_universe_artifact_id, result.environment_universe_artifact_version), only)
        except Exception as e:  # noqa: BLE001 - tried again, then recorded; the caller refuses to go on
            logger.warning(f"resume: couldn't check the restored env '{saved.get('env_id')}' against its checkpoint "
                           f"(try {attempt + 1}): {e}")
            error = f"{type(e).__name__}: {str(e)[:300]}"
            continue
        return {"checked": True, "equal": not differences, "differences": differences,
                "compared": sorted(only) if only is not None else "all",
                "restored_export": {"id": result.environment_universe_artifact_id,
                                    "version": result.environment_universe_artifact_version}}
    return {"checked": False, "error": error}


# ---- comparing exports ---------------------------------------------------------------------------------------------
def compare_universes(before: tuple[str, Optional[int]], after: tuple[str, Optional[int]],
                      only: Optional[set[str]] = None) -> dict[str, str]:
    """Each service (of ``only``, else all) whose exported state differs between two universes, with how; {} when
    each holds the same files at the same paths with the same data. One service, one file, one zip member at a time,
    each file streamed to a temporary file and removed once compared, so memory stays bounded by the largest JSON
    file or member that differs byte for byte (up to ``_JSON_COMPARE_MAX_BYTES``).

    What two exports of the same state may differ in, as real ones did: the generated name of a service's one file
    (``gdrive-ay7fi20m.zip`` against ``gdrive-jcrga_7o.zip``), a zip's own bytes (its members' timestamps), and the
    order of a JSON file's rows (slack's ``channels.json``). Everything else must match: each path, each zip member's
    name and its CRC-32 and size, or its rows."""
    left, right = _environments(before, only), _environments(after, only)
    out: dict[str, str] = {}
    for name in sorted(set(left) | set(right)):
        if name not in left or name not in right:
            out[name] = "only in the " + ("checkpoint" if name in left else "restored env")
            continue
        a, b = _files_by_path(left[name]), _files_by_path(right[name])
        if set(a) != set(b):
            out[name] = (f"files {sorted(set(a) - set(b))[:10]} only in the checkpoint, "
                         f"{sorted(set(b) - set(a))[:10]} only in the restored env")
            continue
        for path in sorted(a):
            why = _file_difference(path, a[path], b[path])
            if why:
                out[name] = f"{path}: {why}"
                break
    return out


def _environments(ref: tuple[str, Optional[int]], only: Optional[set[str]]) -> dict:
    universe = EnvironmentUniverseArtifact.get(ref[0], version=ref[1])
    return {e.environment_name: e for e in universe.get_environment_artifacts()
            if only is None or e.environment_name in only}


def _files_by_path(environment) -> dict:
    """The environment's files by path, the generated name of a service's one exported file put back to
    ``<service>.<ext>``."""
    files = environment.get_file_artifacts()
    if environment.file_artifact_refs is None and len(files) == 1:
        (path, file), = files.items()
        m = _GENERATED_NAME.match(path)
        if m and m["stem"] == environment.environment_name:
            return {f"{m['stem']}{m['ext'] or ''}": file}
    return files


def _file_difference(path: str, a, b) -> Optional[str]:
    if a.object_url == b.object_url or (a.sha256 and a.sha256 == b.sha256):
        return None
    with tempfile.TemporaryDirectory(prefix="resume-check-") as folder:
        pa, pb = os.path.join(folder, "a"), os.path.join(folder, "b")
        for file, local in ((a, pa), (b, pb)):
            get_config().get_object_store_at(file.object_url).download_to_file(file.object_url, local)
        if _sha256(pa) == _sha256(pb):
            return None
        if zipfile.is_zipfile(pa) and zipfile.is_zipfile(pb):
            return _zip_difference(pa, pb)
        sizes = (os.path.getsize(pa), os.path.getsize(pb))
        if _is_json(path) and max(sizes) <= _JSON_COMPARE_MAX_BYTES:
            return _json_difference(path, Path(pa).read_bytes(), Path(pb).read_bytes())
        return f"{sizes[0]} vs {sizes[1]} bytes differ"


def _sha256(path: str) -> str:
    with open(path, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def _is_json(path: str) -> bool:
    return path.lower().endswith((".json", ".jsonl", ".ndjson"))


def _zip_difference(pa: str, pb: str) -> Optional[str]:
    with zipfile.ZipFile(pa) as za, zipfile.ZipFile(pb) as zb:
        ia, ib = {i.filename: i for i in za.infolist()}, {i.filename: i for i in zb.infolist()}
        if set(ia) != set(ib):
            return f"members {sorted(set(ia) ^ set(ib))[:10]} in one export only"
        for name in sorted(ia):
            x, y = ia[name], ib[name]
            if x.CRC == y.CRC and x.file_size == y.file_size:
                continue
            if _is_json(name) and max(x.file_size, y.file_size) <= _JSON_COMPARE_MAX_BYTES:
                why = _json_difference(name, za.read(name), zb.read(name))
                if why is None:
                    continue
                return f"{name}: {why}"
            return f"{name}: {x.file_size} vs {y.file_size} bytes, CRC-32 {x.CRC:08x} vs {y.CRC:08x}"
    return None


def _json_difference(path: str, a: bytes, b: bytes) -> Optional[str]:
    """How two JSON (or JSON lines) files' data differ, rows in any order; None when they hold the same."""
    try:
        if path.lower().endswith(".json"):
            left, right = json.loads(a), json.loads(b)
        else:
            left = [json.loads(line) for line in a.splitlines() if line.strip()]
            right = [json.loads(line) for line in b.splitlines() if line.strip()]
    except ValueError:
        return f"{len(a)} vs {len(b)} bytes differ"
    if _canonical(left) == _canonical(right):
        return None
    return _first_json_difference(left, right) or "parsed data differs"


def _canonical(value: Any) -> Any:
    """``value`` with every list's items in one order, so the same rows listed in another order compare equal."""
    if isinstance(value, dict):
        return {k: _canonical(v) for k, v in value.items()}
    if isinstance(value, list):
        return sorted((_canonical(v) for v in value), key=lambda v: json.dumps(v, sort_keys=True, default=str))
    return value


def _first_json_difference(a: Any, b: Any, where: str = "") -> Optional[str]:
    if isinstance(a, dict) and isinstance(b, dict):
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


def state_differences(saved: Any, now: Any, where: str = "") -> list[str]:
    """Where the step's state, as a resume rebuilt it, differs from the state its checkpoint saved (both as JSON)."""
    saved, now = (json.loads(json.dumps(v, default=str)) for v in (saved, now))
    if isinstance(saved, dict) and isinstance(now, dict):
        return [d for key in sorted(set(saved) | set(now))
                for d in state_differences(saved.get(key), now.get(key), f"{where}/{key}")]
    if isinstance(saved, list) and isinstance(now, list) and len(saved) == len(now):
        return [d for i, (a, b) in enumerate(zip(saved, now)) for d in state_differences(a, b, f"{where}[{i}]")]
    return [] if saved == now else [where or "/"]


def record_differences(saved: dict, metadata: dict, step_id: str) -> list[str]:
    """The step's records (``carry_metadata``'s) that differ in the run's metadata from the checkpoint's."""
    return [key for key, value in saved.items()
            if key not in _NOT_CARRIED and isinstance(value, dict) and step_id in value
            and state_differences(value[step_id], (metadata.get(key) or {}).get(step_id))]


# ---- a resume onto another version of the task ---------------------------------------------------------------------
#: The keys of a post-turn hook's params that hold a line the user sim is given to send (the milestone gates' ``line``
#: and ``nudge``): text the conversation only reaches when the hook gives it, so one not given yet may be reworded.
USER_SIM_LINE_KEYS = frozenset({"line", "nudge"})
# How much of a line, normalized, is looked for in what a checkpoint holds, as the milestone gates match a line.
_LINE_MATCH_CHARS = 120
_MISSING = object()


def _leaf_differences(old: Any, new: Any, path: tuple = ()) -> list[tuple[tuple, Any, Any]]:
    """Each place two JSON values differ, as (path, old, new); a dict key or list item only one side has is a
    difference at its own path, a list of another length one at the list's."""
    if isinstance(old, dict) and isinstance(new, dict):
        return [d for key in sorted(set(old) | set(new), key=str)
                for d in _leaf_differences(old.get(key, _MISSING), new.get(key, _MISSING), (*path, key))]
    if isinstance(old, list) and isinstance(new, list) and len(old) == len(new):
        return [d for i, (a, b) in enumerate(zip(old, new)) for d in _leaf_differences(a, b, (*path, i))]
    return [] if old == new else [(path, old, new)]


def _path_text(path: tuple) -> str:
    return "".join(f"[{p}]" if isinstance(p, int) else f".{p}" for p in path).lstrip(".")


def task_changes(old: dict, new: dict, step_id: str, verifier_ids: set[str]) -> tuple[list[dict], list[dict], list[str]]:
    """What a resume of step ``step_id``'s conversation onto task ``new`` (a ``Task.to_dict()``) changes from ``old``,
    the version its checkpoint was written under: ``(lines, grading, refused)``.

    ``lines`` are the user sim's lines the new version rewords, each ``{"step_id", "path", "old", "new"}``: a text at a
    ``USER_SIM_LINE_KEYS`` key in the params of one of the resumed step's post-turn hooks. Whether each was already
    given is the checkpoint's to say (``said_lines``). ``grading`` names the verifier steps after the resumed step the
    new version changes (``verifier_ids``): they run once the conversation is over, on the whole of it, so nothing
    before the checkpoint read them. ``refused`` says what else differs, which a resume can't go on with: anything an
    earlier step did, what the conversation's agents run as, its prompt, persona, hooks or their other params."""
    lines: list[dict] = []
    grading: list[dict] = []
    refused: list[str] = []
    for key in sorted(set(old) | set(new)):
        if key not in ("version", "steps") and old.get(key) != new.get(key):
            refused.append(f"the task's {key}")
    old_steps, new_steps = old.get("steps") or [], new.get("steps") or []
    old_ids, new_ids = [s.get("id") for s in old_steps], [s.get("id") for s in new_steps]
    if old_ids != new_ids:
        return lines, grading, [*refused, f"its steps ({old_ids} in the checkpoint's version, {new_ids} now)"]
    after = False
    for before, now in zip(old_steps, new_steps):
        sid = before.get("id")
        # A step's own version is its record's, not what it does.
        differing = _leaf_differences({k: v for k, v in before.items() if k != "version"},
                                      {k: v for k, v in now.items() if k != "version"})
        if sid == step_id:
            for path, was, is_now in differing:
                if (len(path) >= 4 and path[0] == "post_turn_hooks" and isinstance(path[1], int)
                        and path[2] == "params" and path[-1] in USER_SIM_LINE_KEYS
                        and isinstance(was, str) and isinstance(is_now, str)):
                    lines.append({"step_id": sid, "path": _path_text(path), "old": was, "new": is_now})
                else:
                    refused.append(f"step {sid!r} {_path_text(path) or '(the whole step)'}")
            after = True
            continue
        if not differing:
            continue
        if after and sid in verifier_ids and before.get("type") == now.get("type"):
            grading.append({"step_id": sid, "paths": [_path_text(p) for p, _, _ in differing]})
        else:
            refused.append(f"step {sid!r} " + ", ".join(_path_text(p) or "(the whole step)" for p, _, _ in differing))
    return lines, grading, refused


def _norm(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", (text or "").lower()).strip()


def _texts(value: Any):
    if isinstance(value, str):
        yield value
    elif isinstance(value, dict):
        for item in value.values():
            yield from _texts(item)
    elif isinstance(value, (list, tuple)):
        for item in value:
            yield from _texts(item)


def said_lines(record: dict, lines: list[dict]) -> list[dict]:
    """The ``lines`` (``task_changes``') whose old text the checkpoint ``record`` already holds anywhere: sent to the
    agent, waiting to be sent (the next message), answered by the user sim, or given to it in a hook's note, its
    records or the user sim's history. Each text is matched as the milestone gates match a line: its first
    ``_LINE_MATCH_CHARS`` characters, lowercased with everything but letters and digits as one space, inside the
    held text normalized the same way. A line already given can't be reworded: the conversation went on from it."""
    held = " ".join(_norm(t) for t in _texts({"state": record.get("state"), "context": record.get("context")}))
    held = f" {held} "
    found = []
    for line in lines:
        needle = _norm(line["old"])[:_LINE_MATCH_CHARS]
        if needle and needle in held:
            found.append(line)
    return found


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


# ---- writing checkpoints -------------------------------------------------------------------------------------------
class Checkpointer:
    """Writes a step's checkpoints, one per turn boundary, below an attempt folder of its own. ``agents`` are the
    agents whose sessions a resume needs, each as (agent, its A2A url, the context id of its session in this
    conversation); ``models`` are the models and settings the conversation runs, which a resume must run too.
    ``resumed`` is the checkpoint record this run went on from, whose changelog files and resumes it carries
    forward."""

    def __init__(self, step_id: str, prompt_id: str, context: TaskStepContext,
                 agents: list[tuple[DeployedAgent, str, str]], models: dict, resumed: Optional[dict] = None) -> None:
        self._step_id = step_id
        self._prompt_id = prompt_id
        self._context = context
        self._agents = agents
        self._models = models
        self._instance = context.instance_id or context.metadata.get("instance_id") or f"adhoc-{uuid.uuid4().hex[:12]}"
        self.attempt = new_attempt()
        self._segment = segment_of(context.metadata)
        # Each env's changelog files so far, oldest first, and where its changelog stood at the last checkpoint.
        self._segments: dict[str, list[dict]] = copy.deepcopy((resumed or {}).get("env_changes_segments") or {})
        self._last_change_id: dict[str, int] = {}
        # A resumed run's env holds its checkpoint's universe, whose exported services stay exported ones.
        saved_envs = (resumed or {}).get("envs") or {}
        self._last_universe: dict[str, tuple[str, Optional[int]]] = {
            key: (e["universe"]["id"], e["universe"]["version"]) for key, e in saved_envs.items() if e.get("universe")}
        self._exported: dict[str, set[str]] = {key: set(e.get("exported_services") or []) for key, e in saved_envs.items()}
        self._pins: dict = copy.deepcopy((resumed or {}).get("pins") or {})
        self._last_started: datetime = datetime.now(timezone.utc)   # the conversation's start, until a checkpoint

    def due(self) -> bool:
        """Whether this turn boundary is checkpointed: the run's ``checkpoint_min_interval_seconds``
        (``INTERVAL_DEFAULT_SECONDS`` when unset) has passed since the last checkpoint started, or since the
        conversation (or its resume) started."""
        interval = (self._context.metadata.get("user_overrides") or {}).get(INTERVAL_OVERRIDE)
        interval = INTERVAL_DEFAULT_SECONDS if interval is None else float(interval)
        return (datetime.now(timezone.utc) - self._last_started).total_seconds() >= interval

    def pins(self) -> dict:
        """What the run read so far, pinned, over the pins of the run it went on from."""
        pins = copy.deepcopy(self._pins)
        for kind, versions in run_pins().items():
            for entity_id, version in versions.items():
                pins.setdefault(kind, {}).setdefault(entity_id, version)
        return pins

    async def save(self, turn: int, state: dict) -> Optional[str]:
        """Write the checkpoint after ``turn`` completed turns; its url, or None when it failed (recorded, logged).
        Each env's clock is held still while it is written; one that can't be set going again raises ClockThawError,
        which fails the conversation."""
        started = datetime.now(timezone.utc)
        self._last_started = started
        prefix_key = checkpoint_key(self._instance, self._step_id, self.attempt, turn)
        store = get_config().get_object_store()
        frozen: dict[str, tuple[Any, float]] = {}
        try:
            try:
                for deployed in self._context.deployed_envs:
                    await freeze_clock(deployed, frozen)
                agents = await asyncio.gather(*(
                    save_agent(agent, url, context_id, store.object_url(f"{prefix_key}agent-{agent.agent_name}/"))
                    for agent, url, context_id in self._agents))
                envs: dict[str, dict] = {}
                for deployed in self._context.deployed_envs:
                    key = env_key(deployed)
                    clock = await clock_state(deployed)
                    if clock is not None and key in frozen:
                        clock["virtual_seconds_per_real_second"] = frozen[key][1]
                    envs[key] = await save_env(self._context, deployed, self._step_id, prefix_key,
                                               self._last_change_id.get(key, 0), self._last_universe.get(key),
                                               self._exported.get(key), clock=clock)
                segments = copy.deepcopy(self._segments)
                for key, entry in envs.items():
                    changes = entry.get("changes") or {}
                    if changes.get("object_url"):
                        segments.setdefault(key, []).append({"object_url": changes["object_url"],
                                                             "segment": self._segment, "count": changes.get("count")})
                metadata = saved_metadata(self._context.metadata)
                record = {
                    "format": FORMAT, "created_at_utc": now_utc(), "instance_id": self._instance,
                    "attempt": self.attempt, "task_id": self._context.metadata.get("task_id"),
                    "task_version": self._context.metadata.get("task_version"),
                    "step_id": self._step_id, "prompt_id": self._prompt_id, "turn": turn, "segment": self._segment,
                    "models": self._models, "agent_model": self._context.agent_model, "pins": self.pins(),
                    "agents": {saved["agent_name"]: saved for saved in agents}, "envs": envs,
                    "env_changes_segments": segments,
                    "resumes": copy.deepcopy((self._context.metadata.get(RESUMED_KEY) or {}).get(self._step_id) or []),
                    "state": state, "context": {"instance_id": self._instance, "metadata": metadata},
                }
                url = await asyncio.to_thread(store.put, prefix_key + CHECKPOINT_FILE,
                                              json.dumps(record, default=str).encode(),
                                              content_type="application/json")
            except Exception as e:  # noqa: BLE001 - a checkpoint never fails the conversation
                logger.warning(f"prompt_agent '{self._step_id}': checkpoint after turn {turn} failed (continuing): "
                               f"{type(e).__name__}: {e}")
                entry = self._context.metadata.setdefault(CHECKPOINTS_KEY, {}).setdefault(self._step_id, {})
                entry["last_error"] = {"turn": turn, "error": f"{type(e).__name__}: {str(e)[:500]}", "at": now_utc()}
                return None
        finally:
            await thaw_clocks(frozen)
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

    def restore_check_prefix(self, turn: int) -> str:
        """Where a resume saves each restored agent's session again, to check it against the checkpoint's."""
        store = get_config().get_object_store()
        return store.object_url(checkpoint_key(self._instance, self._step_id, self.attempt, turn) + "restore-check/")

    def carry_forward(self, record: dict, source_url: str) -> Optional[str]:
        """Store the checkpoint a run resumed from under the resumed run's own instance too, so a resume of this run
        finds it even when this run dies before writing a checkpoint of its own. Its objects stay where they are; the
        record names them. Its ``task_version`` becomes this run's: a resume onto another version (``task_changes``)
        was checked against this record, and a resume of this run goes on under the version it runs. Never raises."""
        try:
            key = checkpoint_key(self._instance, self._step_id, self.attempt, int(record["turn"])) + CHECKPOINT_FILE
            carried = {**record, "carried_from": source_url,
                       "task_version": self._context.metadata.get("task_version", record.get("task_version"))}
            url = get_config().get_object_store().put(key, json.dumps(carried, default=str).encode(),
                                                      content_type="application/json")
        except Exception as e:  # noqa: BLE001
            logger.warning(f"resume: couldn't store the checkpoint under this run's instance (continuing): {e}")
            return None
        self._context.metadata.setdefault(CHECKPOINTS_KEY, {})[self._step_id] = {
            "turn": record["turn"], "object_url": url, "at": now_utc(), "instance_id": self._instance,
            "carried_from": source_url}
        return url
