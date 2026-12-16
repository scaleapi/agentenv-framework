"""A stored run's atif/1 copies written out in Harbor's trial layout. Each agent's documents for one A2A context go in
a trial folder of their own, ``<agent>__<context>/agent/``: ``trajectory.json``, the context's later documents after a
restart as ``trajectory.cont-<n>.json``, each earlier one naming the next in ``continued_trajectory_ref``, and the
media they name under ``media/``, where their paths resolve. Native copies are never written, the run's secrets and
credential-shaped strings are redacted, opaque reasoning is left out unless asked for, and each document written is
checked as a reader checks someone else's."""
from __future__ import annotations

import json
import re
import shutil
import uuid
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

from agentenv_protocol.atif import (
    MEDIA_PATH,
    PROFILE_KEY,
    AtifError,
    Finding,
    MediaRef,
    check_media,
    errors_in,
    media_refs,
    profile_of,
    validate,
)

from agent_env.config import get_config
from agent_env.store.object_store import ObjectStore
from agent_env.task_step.context import AtifCopiesMetadata
from agent_env.task_step.snapshot_utils.agent_state_capture import trajectory_prefix_key
from agent_env.task_step.snapshot_utils.atif_copies import is_document_name
from agent_env.trajectory.otel import trace
from agent_env.trajectory.secrets import Redactor

TRAJECTORY = "trajectory.json"
#: The file an OTel export writes: a line of OTLP JSON per trial, as an OTel Collector's otlpjsonfile receiver reads.
TRACES = "traces.jsonl"
#: A later document's name, as Harbor's own agents name a continuation: ``n`` counts from 1.
CONTINUATION = "trajectory.cont-{n}.json"
#: The fields of a profile reasoning block that are opaque to a reader: a provider's signature and a redacted block's
#: ciphertext. They resume a session; left in, they'd hand a dataset what the provider meant to keep.
OPAQUE_REASONING = ("signature", "data")
_UNSAFE = re.compile(r"[^A-Za-z0-9._-]+")


@dataclass(frozen=True)
class Trial:
    """One agent's record of one A2A context, written to ``folder``: its documents' file names in order, the media
    files it copied, what the export redacted by rule, and what checking the written documents found."""

    agent: str
    session_id: str
    folder: Path
    documents: list[str]
    media: list[str]
    redacted: dict[str, int]
    findings: list[Finding]
    #: The A2A tasks whose turns the documents hold, by the task ids the profile records on each task's user step.
    task_ids: frozenset[str] = frozenset()
    #: The spans an OTel export wrote for the trial (``export_traces``); 0 for an ATIF export.
    spans: int = 0

    @property
    def errors(self) -> list[Finding]:
        return errors_in(self.findings)


@dataclass(frozen=True)
class Export:
    """What an export wrote under ``out``: a trial per agent and A2A context."""

    out: Path
    trials: list[Trial] = field(default_factory=list)

    def unexported(self, records: Iterable[Mapping[str, Any]]) -> list[Mapping[str, Any]]:
        """The turn records (``AtifRecord``) whose atif/1 copy was never stored and whose task no document written
        holds: a context's document ends before such a turn when it was the context's last."""
        held = frozenset().union(*(trial.task_ids for trial in self.trials))
        return [record for record in records if record.get("status") == "unavailable" and record.get("task_id")
                and record["task_id"] not in held]


def export_copies(copies: AtifCopiesMetadata, out: Path, *, known_secrets: list[str] | None = None,
                  reasoning: bool = False) -> Export:
    """Write a run's atif/1 copies (``metadata["atif_copies"]``) under ``out``, which must be empty or absent, as
    Harbor's trial layout. ``known_secrets`` are redacted wherever they occur, as credential-shaped strings always are;
    ``reasoning`` keeps the opaque reasoning fields (``OPAQUE_REASONING``). Everything is written into a folder beside
    ``out`` that becomes ``out`` only once it's all there, so an export stopped partway leaves no ``out``."""
    _refuse_full(out)
    planned = []
    for agent, agent_copies in sorted(copies["agents"].items()):
        store = get_config().get_object_store_at(agent_copies["folder"])
        folder = trajectory_prefix_key(store, agent_copies["folder"])
        documents = _documents(store, folder)
        planned += [(agent, session_id, [documents[name] for name in chain], store, folder)
                    for session_id, chain in _chains(documents)]
    staging = _staging(out)
    try:
        trials, names = [], set()
        for agent, session_id, chain, store, folder in planned:
            name = base = f"{_safe(agent)}__{_safe(session_id)}"
            suffix = 1
            while name.lower() in names:  # names apart only in their unsafe characters, or case, on a folding disk
                suffix += 1
                name = f"{base}-{suffix}"
            names.add(name.lower())
            trials.append(_write(staging, name, agent, session_id, chain, store, folder,
                                 Redactor(known_secrets or ()), reasoning))
        if out.exists():
            out.rmdir()
        staging.rename(out)
    except BaseException:
        shutil.rmtree(staging, ignore_errors=True)
        raise
    return Export(out=out, trials=[replace(trial, folder=out / trial.folder.name) for trial in trials])


def export_traces(copies: AtifCopiesMetadata, out: Path, *, known_secrets: list[str] | None = None,
                  reasoning: bool = False) -> Export:
    """Write a run's atif/1 copies as OpenTelemetry traces, ``out/traces.jsonl``: a line of OTLP JSON per agent and A2A
    context (``otel.trace``), from the documents ``export_copies`` writes, so they're redacted, ordered and checked
    alike. ``out`` must be empty or absent, and becomes ``out`` only once it's all there."""
    _refuse_full(out)
    staging = _staging(out)
    try:
        atif = export_copies(copies, staging / "atif", known_secrets=known_secrets, reasoning=reasoning)
        trials = []
        with (staging / TRACES).open("w", encoding="utf-8") as lines:
            for trial in atif.trials:
                traced = trace([json.loads((trial.folder / "agent" / name).read_text()) for name in trial.documents],
                               seed=f"{copies['run']}:{trial.agent}:{trial.session_id}")
                lines.write(json.dumps(traced, ensure_ascii=False, separators=(",", ":")) + "\n")
                spans = sum(len(scope["spans"]) for resource in traced["resourceSpans"] for scope in resource["scopeSpans"])
                trials.append(replace(trial, folder=out / TRACES, media=[], spans=spans))
        shutil.rmtree(staging / "atif")
        if out.exists():
            out.rmdir()
        staging.rename(out)
    except BaseException:
        shutil.rmtree(staging, ignore_errors=True)
        raise
    return Export(out=out, trials=trials)


def _staging(out: Path) -> Path:
    """A new folder beside ``out`` to write into, which becomes ``out``: made as ``out`` itself would be, with the umask's
    permissions rather than ``tempfile.mkdtemp``'s owner-only ones, so others can read the export as they could any
    folder its owner makes."""
    out.parent.mkdir(parents=True, exist_ok=True)
    while True:
        staging = out.parent / f".{out.name}.{uuid.uuid4().hex[:8]}"
        try:
            staging.mkdir()
            return staging
        except FileExistsError:
            continue


def _refuse_full(out: Path) -> None:
    if out.exists() and (not out.is_dir() or any(out.iterdir())):
        raise ValueError(f"{out} already holds files: export into an empty or new folder")


def _documents(store: ObjectStore, folder: str) -> dict[str, dict[str, Any]]:
    """The documents an agent's folder holds, by file name."""
    found = {}
    for key in store.list(folder):
        name = key[len(folder):]
        if is_document_name(name):
            document = json.loads(store.read(key))
            if isinstance(document, dict):
                found[name] = document
    return found


def _chains(documents: Mapping[str, Mapping[str, Any]]) -> list[tuple[str, list[str]]]:
    """Each A2A context's documents in order, by file name. A context restarted is several documents sharing its
    ``session_id``, each earlier one naming the next in ``continued_trajectory_ref``; one the worker didn't get to link
    before the run ended starts a chain of its own, and a context's chains are joined in the order of their first
    steps' times."""
    named = {name for document in documents.values()
             if isinstance(name := document.get("continued_trajectory_ref"), str) and name in documents}
    by_time = sorted(documents, key=lambda name: (_first_time(documents[name]), name))
    order = {name: index for index, name in enumerate(by_time)}
    seen: set[str] = set()
    by_session: dict[str, list[list[str]]] = {}
    # Heads first; a document left over is in a loop of links, which no head reaches, and starts a chain of its own.
    for head in [name for name in by_time if name not in named] + by_time:
        if head in seen:
            continue
        chain = []
        name: Any = head
        while isinstance(name, str) and name in documents and name not in seen:
            chain.append(name)
            seen.add(name)
            name = documents[name].get("continued_trajectory_ref")
        session_id = documents[head].get("session_id")
        by_session.setdefault(session_id if isinstance(session_id, str) else head.removesuffix(".json"), []).append(chain)
    return [(session_id, [name for chain in sorted(chains, key=lambda chain: order[chain[0]]) for name in chain])
            for session_id, chains in by_session.items()]


def _first_time(document: Mapping[str, Any]) -> str:
    steps = document.get("steps")
    first = steps[0] if isinstance(steps, list) and steps and isinstance(steps[0], Mapping) else {}
    return str(first.get("timestamp") or "")


def _write(staging: Path, name: str, agent: str, session_id: str, chain: list[dict[str, Any]], store: ObjectStore,
           folder: str, redactor: Redactor, reasoning: bool) -> Trial:
    trial = staging / name
    directory = trial / "agent"
    (directory / "media").mkdir(parents=True)
    names = [TRAJECTORY, *(CONTINUATION.format(n=n) for n in range(1, len(chain)))]
    media = _copy_media(chain, store, folder, directory)
    written = []
    for index, document in enumerate(chain):
        document = redactor.redact(document if reasoning else _without_opaque_reasoning(document))
        document.pop("continued_trajectory_ref", None)
        if index + 1 < len(names):
            document["continued_trajectory_ref"] = names[index + 1]
        (directory / names[index]).write_text(json.dumps(document, indent=2, ensure_ascii=False))
        written.append(document)
    findings = [finding for document in written for finding in validate(document, reader=True, media=directory)]
    task_ids = frozenset(task_id for document in written for task_id in _task_ids(document))
    return Trial(agent=agent, session_id=session_id, folder=trial, documents=names, media=media,
                 redacted=dict(redactor.counts), findings=findings, task_ids=task_ids)


def _task_ids(document: Mapping[str, Any]) -> Iterable[str]:
    steps = document.get("steps")
    for step in steps if isinstance(steps, list) else ():
        task_id = profile_of(step).get("task_id") if isinstance(step, Mapping) else None
        if isinstance(task_id, str):
            yield task_id


def _copy_media(chain: list[dict[str, Any]], store: ObjectStore, folder: str, directory: Path) -> list[str]:
    """Copy each media file the chain names that the store holds as named, checked against its name. One it lacks,
    or holds other bytes for, isn't written, so checking the document reports it."""
    copied = []
    for path in sorted({ref.path for document in chain for ref in _media_refs(document) if MEDIA_PATH.match(ref.path)}):
        key = f"{folder}{path}"
        if store.get_object_metadata(key) is None:
            continue
        data = store.read(key)
        try:
            check_media(path, data)
        except AtifError:
            continue
        (directory / path).write_bytes(data)
        copied.append(path)
    return copied


def _media_refs(document: Mapping[str, Any]) -> list[MediaRef]:
    """The media a document names; none for one shaped as no ATIF is, as a copy the worker stored and found invalid
    can be, which checking the document reports."""
    try:
        return media_refs(document)
    except (AttributeError, TypeError):
        return []


def _without_opaque_reasoning(value: Any) -> Any:
    """``value`` with the opaque fields of every profile reasoning block it holds left out, sub-agents' included."""
    if isinstance(value, list):
        return [_without_opaque_reasoning(item) for item in value]
    if not isinstance(value, dict):
        return value
    result = {key: _without_opaque_reasoning(item) for key, item in value.items()}
    profile = (result.get("extra") or {}).get(PROFILE_KEY) if isinstance(result.get("extra"), dict) else None
    if isinstance(profile, dict) and isinstance(profile.get("reasoning"), list):
        profile["reasoning"] = [{key: item for key, item in block.items() if key not in OPAQUE_REASONING}
                                if isinstance(block, dict) else block for block in profile["reasoning"]]
    return result


def _safe(name: str) -> str:
    return _UNSAFE.sub("_", name).strip("._") or "_"
