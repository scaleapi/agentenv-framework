"""A stored run's native trajectories run again through each agent's atif/1 adapter, offline, at the agent version that
carries it: one document per agent and A2A context, a backfill for a run that didn't prescribe atif/1. A run that did
keeps each turn's atif/1 copy in place of its native one, so a context with such a turn has nothing to replay and is
refused. Each turn's context is rebuilt from what the run recorded of it, which holds no times, so the document has
none the native records don't give, and the final response of the last turn of each prompt step alone. An always_on
turn's prompt, which its step kept cut, is whole again from the run's stored timeline
(``always_on_prompts.whole_prompts``), and one the timeline doesn't give stays cut, the record naming it
(``prompts_cut``). Each document is redacted as an export is, checked, and stored beside the run's native copies, one
folder per attempt,
``{prefix}atif/instance_id=<run>/<agent>/renormalized/<attempt>/<trajectory id>.json`` with its media, and every
context's outcome, its adapter version among it, is recorded beside that folder as ``renormalized/<attempt>.json``;
stored prompt responses are never changed."""
from __future__ import annotations

import contextlib
import hashlib
import json
import re
import secrets as secrets_module
from collections.abc import Iterable, Mapping
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from typing import Any

import httpx
from agentenv_protocol.atif import FORMAT as ATIF, ServedTurn, errors_in, validate

from agent_env.a2a_agent.a2a_agent import A2AAgent
from agent_env.a2a_agent.offline import AdapterUnavailable, ConversionFailed, offline_adapter
from agent_env.a2a_agent.store import get_a2a_agent_instance_store
from agent_env.config import get_config
from agent_env.store.base import NotFoundError
from agent_env.store.routing import run_scope
from agent_env.store.object_store import ObjectStore
from agent_env.task_step.context import AtifCopiesMetadata, PromptResponse, TaskStepContext, turn_trajectories
from agent_env.task_step.snapshot_utils.agent_state_capture import trajectory_prefix_key
from agent_env.task_step.snapshot_utils.atif_copies import (
    ATIF_COPIES_KEY,
    agent_folder_key,
    document_name,
    run_folder_key,
)
from agent_env.task_step.task_steps.always_on import stored_timeline
from agent_env.task_step.task_steps.always_on_ends import ALWAYS_ON_KEY
from agent_env.task_step.task_steps.always_on_prompts import WholePrompt, was_cut, whole_prompts
from agent_env.trajectory.secrets import Redactor, run_secrets

#: The folder, in an agent's atif/1 folder, that holds its renormalized copies, one folder per adapter version.
RENORMALIZED = "renormalized"
#: What ``renormalized_copies`` takes for the newest attempt with a record: an attempt's id begins with the microsecond
#: it began, so ids sort by when they began.
LATEST = "latest"
#: A document's file name: at most this many characters of its context id made safe, then this many hex digits of the
#: whole id's sha256, so ids alike once made safe or cut still name files of their own.
DOCUMENT_ID_CHARS, DOCUMENT_ID_DIGEST_HEX = 100, 12
#: The random bytes an attempt's id takes after its UTC time, so attempts begun in the same second never share one; a
#: document is never written over, so one that somehow did would fail rather than overwrite another attempt's.
ATTEMPT_RANDOM_BYTES = 8
_TRAJECTORY_FILE = re.compile(r"trajectory-(.+)\.json")
_UNSAFE = re.compile(r"[^A-Za-z0-9._-]+")


@dataclass(frozen=True)
class NativeTurn:
    """One turn as the run recorded it: its stored native trajectory and what its prompt step kept of it."""

    url: str
    task_id: str
    inbound: list[str]
    final: list[str] | None
    error: dict[str, str] | None
    #: Why its prompt is as its step kept it, cut, when the run's timeline doesn't give it whole.
    prompt_cut: str | None = None
    #: Whether its prompt's text parts are one, as a timeline that didn't keep where each began joined them.
    prompt_joined: bool = False


@dataclass(frozen=True)
class NativeContext:
    """One agent's A2A context in the run, its turns in order, every one with its native trajectory stored."""

    agent: str
    context_id: str
    turns: list[NativeTurn]


@dataclass(frozen=True)
class Refused:
    """A context, or an agent's every context, that can't be renormalized, and why."""

    agent: str
    context_id: str | None
    reason: str


@dataclass
class Renormalized:
    """One context's new document: where it's stored, how it checked, and what was redacted from it; or why there's
    none (``reason``)."""

    agent: str
    context_id: str
    turns: int
    url: str | None = None
    adapter_version: str | None = None
    #: The renormalize attempt it's part of, which ``export --renormalized`` names.
    attempt: str | None = None
    status: str = "valid"
    rules: list[str] = field(default_factory=list)
    reason: str | None = None
    redacted: dict[str, int] = field(default_factory=dict)
    #: Each turn, by its number in the context, whose prompt stays as its step kept it, cut, and why.
    prompts_cut: list[dict[str, Any]] = field(default_factory=list)
    #: The turns whose prompt's text parts are one (``NativeTurn.prompt_joined``).
    prompts_joined: list[int] = field(default_factory=list)


def native_contexts(context: TaskStepContext) -> tuple[list[NativeContext], list[Refused]]:
    """Each agent's A2A contexts in the run, in the order their prompt steps ran, their turns in order: a context only
    when every turn of it stored its native trajectory, since a replay starts at a context's first task, else refused
    naming the first turn that didn't."""
    turns: dict[tuple[str, str], list[NativeTurn]] = {}
    refused: dict[tuple[str, str], str] = {}
    unkeyed: list[Refused] = []
    for response in context.prompt_responses:
        agent = response.agent_name or "agent"
        urls = response.target_agent_per_turn_trajectory_object_urls or (
            [response.agent_trajectory_object_url] if response.agent_trajectory_object_url else [])
        if not response.a2a_context_id:
            if urls:
                unkeyed.append(Refused(agent, None, f"prompt {response.prompt_id!r} recorded no A2A context id"))
            continue
        key = (agent, response.a2a_context_id)
        records = turn_trajectories(response.target_agent_per_turn_trajectories) or []
        parts = response.source_agent_per_turn_prompt_parts or []
        whole = _whole_prompts(context, response, parts)
        for index, url in enumerate(urls):
            number = len(turns.get(key, [])) + 1
            stored_as = records[index].get("format") if index < len(records) else None
            named = _TRAJECTORY_FILE.fullmatch(url.rsplit("/", 1)[-1]) if url else None
            if stored_as == ATIF:
                refused.setdefault(key, f"turn {number} was stored as its atif/1 copy, so the run keeps no native "
                                        "trajectory of it to replay")
            elif url is None or named is None:
                refused.setdefault(key, f"turn {number} stored no native trajectory")
            last = index == len(urls) - 1
            rebuilt = whole.get(index)
            prompt = rebuilt.parts if rebuilt is not None and rebuilt.parts is not None else (
                parts[index] if index < len(parts) else None)
            inbound = _texts(prompt) if prompt is not None else (
                [response.prompt_text] if index == 0 and response.prompt_text else [])
            error = {"kind": "agent_error", "message": response.error_message or response.error_type} if (
                last and response.error_type) else None
            turns.setdefault(key, []).append(NativeTurn(
                url=url or "", task_id=named.group(1) if named else f"turn-{number}", inbound=inbound,
                final=[response.response] if last and response.response and not error else None, error=error,
                prompt_cut=rebuilt.reason if rebuilt is not None else None,
                prompt_joined=rebuilt is not None and rebuilt.joined))
    found = [NativeContext(agent, context_id, recorded) for (agent, context_id), recorded in turns.items()
             if (agent, context_id) not in refused]
    return found, unkeyed + [Refused(agent, context_id, reason) for (agent, context_id), reason in refused.items()]


def _whole_prompts(context: TaskStepContext, response: PromptResponse, parts: list) -> dict[int, WholePrompt]:
    """Each turn an always_on step's ``response`` kept cut, by its index, whole again from the step's stored timeline,
    or why it stays cut; none for another step's, which keeps its turns' prompts whole."""
    record = (context.metadata.get(ALWAYS_ON_KEY) or {}).get(response.step_id or "")
    if not isinstance(record, dict) or not any(was_cut(turn) for turn in parts):
        return {}
    if not record.get("object_url"):
        error = record.get("timeline_store_error")
        return whole_prompts(parts, None, missing=f"the run's timeline wasn't stored{f' ({error})' if error else ''}")
    try:
        timeline = stored_timeline(record)
    except Exception as exc:
        return whole_prompts(parts, None, missing=f"the run's timeline doesn't read: {type(exc).__name__}: {exc}")
    return whole_prompts(parts, timeline)


async def renormalize_run(instance_id: str, context: TaskStepContext, *, agent_version: int | None = None,
                      sandbox_type: str | None = None) -> tuple[list[Renormalized], list[Refused]]:
    """Renormalize every context ``native_contexts`` finds, each agent deployed once, offline, at ``agent_version`` of
    the agent its run deployed (its latest by default, where an adapter fix lands). An agent this can't tell, or
    whose image offers no adapter, is refused whole; a context its adapter refuses is recorded and the rest go on."""
    with run_scope(instance_id):  # an @local run's copies go to the local stores its run wrote to
        return await _renormalize(instance_id, context, agent_version, sandbox_type)


async def _renormalize(instance_id: str, context: TaskStepContext, agent_version: int | None,
                       sandbox_type: str | None) -> tuple[list[Renormalized], list[Refused]]:
    found, refused = native_contexts(context)
    secrets = [*run_secrets(context.metadata.get("user_overrides")),
               *(agent.control_token for agent in context.deployed_agents if agent.control_token)]
    store = get_config().get_object_store()
    run = _run(instance_id, context)
    attempt = f"{datetime.now(timezone.utc):%Y%m%dT%H%M%S%fZ}-{secrets_module.token_hex(ATTEMPT_RANDOM_BYTES)}"
    done: list[Renormalized] = []
    for agent_name in dict.fromkeys(entry.agent for entry in found):
        mine = [entry for entry in found if entry.agent == agent_name]
        async with contextlib.AsyncExitStack() as deployed:
            try:
                agent = _agent(context, agent_name, agent_version)
                adapter = await deployed.enter_async_context(offline_adapter(agent, sandbox_type=sandbox_type))
            except (LookupError, AdapterUnavailable) as exc:
                refused += [Refused(agent_name, entry.context_id, str(exc)) for entry in mine]
                continue
            except Exception as exc:  # the deploy alone: a failure converting or storing is its own error
                refused += [Refused(agent_name, entry.context_id,
                                    f"the agent's deploy failed: {type(exc).__name__}: {exc}") for entry in mine]
                continue
            folder = trajectory_prefix_key(store, store.object_url(
                f"{agent_folder_key(run, agent_name)}{RENORMALIZED}/{attempt}/"))
            converted = [await _one(adapter, entry, attempt, folder, store, Redactor(secrets)) for entry in mine]
            _record(store, run, agent_name, agent, attempt, converted)  # before teardown, which may fail
        done += converted
    return done, refused


def renormalized_copies(instance_id: str, context: TaskStepContext, attempt: str) -> AtifCopiesMetadata:
    """The copies one renormalize ``attempt`` wrote (``latest``: the newest with a record), as ``export_copies`` reads
    a run's atif/1 copies: each agent with a record of that attempt, its folder that attempt's, which holds the
    documents of that attempt alone."""
    with run_scope(instance_id):
        store = get_config().get_object_store()
        run = _run(instance_id, context)
        root = run_folder_key(run)
        records: dict[str, list[str]] = {}
        for key in store.list(root):
            agent, _, rest = key[len(root):].rpartition(f"/{RENORMALIZED}/")
            if agent and rest.endswith(".json") and "/" not in rest:
                records.setdefault(rest.removesuffix(".json"), []).append(agent)
        if attempt == LATEST and records:
            attempt = max(records)
        if attempt not in records:
            raise ValueError(f"instance {instance_id} has no renormalize attempt {attempt}")
        folders = {agent: store.object_url(f"{agent_folder_key(run, agent)}{RENORMALIZED}/{attempt}/")
                   for agent in records[attempt]}
    return AtifCopiesMetadata(run=run, agents={agent: {"folder": folder if folder.endswith("/") else f"{folder}/",
                                                       "sessions": {}} for agent, folder in folders.items()})


def _agent(context: TaskStepContext, agent_name: str, version: int | None) -> A2AAgent:
    """The agent the run deployed as ``agent_name``, at ``version`` or its latest."""
    deployed = next((agent for agent in context.deployed_agents if agent.agent_name == agent_name and agent.instance_id),
                    None)
    if deployed is None:
        raise LookupError(f"the run recorded no deployment of {agent_name!r} to tell which agent it was")
    record = get_a2a_agent_instance_store().get(deployed.instance_id)
    return A2AAgent.get(record.agent_id, version)


async def _one(adapter: Any, entry: NativeContext, attempt: str, folder: str, store: ObjectStore,
               redactor: Redactor) -> Renormalized:
    result = Renormalized(agent=entry.agent, context_id=entry.context_id, turns=len(entry.turns), attempt=attempt,
                          prompts_cut=[{"turn": number, "reason": turn.prompt_cut}
                                       for number, turn in enumerate(entry.turns, 1) if turn.prompt_cut],
                          prompts_joined=[number for number, turn in enumerate(entry.turns, 1) if turn.prompt_joined])
    try:
        tasks = [{"turn": ServedTurn(index=index, context_id=entry.context_id, task_id=turn.task_id,
                                     agent_name=entry.agent, inbound=turn.inbound,
                                     state="failed" if turn.error else "completed", final=turn.final,
                                     error=turn.error).model_dump(mode="json", exclude_none=True),
                  "native": _records(turn.url), "aux": []}
                 for index, turn in enumerate(entry.turns)]
        conversion = await adapter.to_atif(tasks, trajectory_id=_document_id(entry.context_id))
    except (ConversionFailed, ValueError, NotFoundError, OSError, httpx.HTTPError) as exc:
        # The adapter refused it, a turn's records don't read, or the agent didn't answer: the rest go on.
        result.status = "failed"
        result.reason = f"{type(exc).__name__}: {exc}" if isinstance(exc, httpx.HTTPError) else str(exc)
        return result
    result.adapter_version = conversion.adapter_version
    if conversion.document is None:
        result.status, result.reason = "empty", "its turns wrote no step"
        return result
    document = redactor.redact(conversion.document)
    result.redacted = dict(redactor.counts)
    for path, data in conversion.media.items():
        store.put(f"{folder}{path}", data, allow_overwrite=True)
    errors = errors_in(validate(document, media=dict(conversion.media)))
    result.status = "invalid" if errors else "valid"
    result.rules = sorted({finding.rule for finding in errors})
    result.url = store.put(f"{folder}{document_name(document.get('trajectory_id') or _document_id(entry.context_id))}",
                           json.dumps(document, ensure_ascii=False).encode(), content_type="application/json")
    return result


def _records(url: str) -> list[Any]:
    """A turn's native records as its native read served them: the stored JSON array."""
    records = json.loads(get_config().get_object_store_at(url).get(url))
    if not isinstance(records, list):
        raise ValueError(f"{url} holds no list of native records")
    return records


def _record(store: ObjectStore, run: str, agent: str, a2a_agent: A2AAgent, attempt: str,
            entries: Iterable[Renormalized]) -> None:
    """What one attempt did for ``agent``, every context's outcome with its adapter version, beside the attempt's
    folder, so the folder holds documents alone."""
    body = {"agent": agent, "agent_id": a2a_agent.id, "agent_version": a2a_agent.version, "attempt": attempt,
            "renormalized_at": datetime.now(timezone.utc).isoformat(),
            "contexts": [asdict(entry) for entry in entries]}
    store.put(f"{agent_folder_key(run, agent)}{RENORMALIZED}/{attempt}.json", json.dumps(body).encode(),
              content_type="application/json")


def _run(instance_id: str, context: TaskStepContext) -> str:
    """The id a run's atif/1 folders are named by: its copies', else its instance's."""
    return (context.metadata.get(ATIF_COPIES_KEY) or {}).get("run") or instance_id


def _document_id(context_id: str) -> str:
    """A document's id for a context: its id made a safe file name, with a digest of the whole id, so ids that differ
    only in what's unsafe, or past the cut, name documents of their own."""
    safe = _UNSAFE.sub("_", context_id).strip("._-")[:DOCUMENT_ID_CHARS] or "context"
    return f"{safe}-{hashlib.sha256(context_id.encode()).hexdigest()[:DOCUMENT_ID_DIGEST_HEX]}"


def _texts(parts: Iterable[Mapping[str, Any]] | None) -> list[str]:
    """A prompt's text parts, as a turn's inbound holds text; a file part is named by its file's name."""
    found = []
    for part in parts or ():
        if not isinstance(part, Mapping):
            continue
        if part.get("kind") == "text" and isinstance(part.get("text"), str):
            found.append(part["text"])
        elif part.get("kind") == "file":
            file = part.get("file") if isinstance(part.get("file"), Mapping) else {}
            found.append(f"[file: {file.get('name') or file.get('uri') or 'unnamed'}]")
    return found
