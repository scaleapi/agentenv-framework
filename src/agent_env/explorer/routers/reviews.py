"""Reviews a person decides: the list, one review's packet, a private draft, and the decision.

Every route takes its caller from the identity resolver (``identity.caller``). The packet is what a reviewer's page
draws: what the review asks, of whom, since when and until when, the run and the sandboxes it still holds, the files
the review shows (each an object the object route serves), and the decisions before this one. The decision is checked
against the caller (``may_decide``), recorded through ``ReviewStore.set_decision``, and the configured runner is then
asked to continue the run; a continue that fails to start leaves the decision recorded, and the same request sent
again tries it again.

A run is a later round of a review when it was started with that review's decision from an earlier run: its run
record's submitted ``metadata["review_decisions"][<step id>]``, as a later run takes a decision from the run before
it. That decision's ``decision_id`` and ``decided_at`` find the earlier round's review record, whose instance holds the
files it showed.
"""

from __future__ import annotations

import base64
import binascii
import logging
import mimetypes
from typing import Any, Literal, Optional

from fastapi import APIRouter, Depends, HTTPException, Query
from fastapi.concurrency import run_in_threadpool
from pydantic import BaseModel, Field

from agent_env.config import get_runner
from agent_env.explorer.entity_ids import EntityId
from agent_env.explorer.identity import Identity, IdentityKind, caller
from agent_env.explorer.routers.common import PaginatedResponse, _file_entry, _resolve_doc, docs
from agent_env.explorer.routers.runs import TASK_INSTANCES_COLLECTION
from agent_env.runner import store as run_store
from agent_env.runner.runner import RunRecord
from agent_env.store import Filter
from agent_env.task import Task
from agent_env.task.store import TaskInstance, find_task_instance
from agent_env.task.task import _ancestor_ids, _dependency_ids
from agent_env.task_step.context import REVIEW_DECISIONS_KEY
from agent_env.task_step.task_steps.review import review_url
from agent_env.task_step.review_store import (
    ABORT,
    AWAITING,
    CANCELED,
    CONTINUE,
    REVIEWS_COLLECTION,
    TIMED_OUT,
    DecisionOutcome,
    InvalidDecisionError,
    get_review_store,
    may_decide,
    verdicts_of,
)

logger = logging.getLogger(__name__)

# Prefix hardcoded (not imported from app) to avoid a router->app import cycle.
router = APIRouter(prefix="/api/v1/reviews", tags=["reviews"])

STATES = (AWAITING, CONTINUE, ABORT, CANCELED, TIMED_OUT, "done", "all")
ARTIFACTS_COLLECTION = "artifacts"
# How many earlier rounds a packet follows back.
MAX_EARLIER_ROUNDS = 20
_DECISION_FIELDS = ("verdict", "comment", "values", "decision_id", "decided_by", "decided_by_tenant",
                    "decided_by_kind", "decided_at", "via", "attempt_epoch", "edits_universe", "decision_view")
_RUN_FIELDS = ("run_id", "runner", "status", "created_at_utc", "started_at_utc", "finished_at_utc", "error",
               "waiting")


def caller_may_decide(record: dict, identity: Identity) -> bool:
    """``may_decide`` for a person; a service decides only a review that names it or one of its groups."""
    if identity.kind is IdentityKind.SERVICE:
        return identity.id in (record.get("assigned_reviewers") or []) or \
            bool(set(identity.groups) & set(record.get("assigned_groups") or []))
    return may_decide(record, identity.id, identity.groups)


# --- the list -----------------------------------------------------------------------------------------------------


@router.get("", response_model=PaginatedResponse, summary="List Reviews")
def list_reviews(
    state: Optional[str] = Query(None, description=f"Only reviews in this state: one of {', '.join(STATES)}."),
    assigned_to_me: bool = Query(False, description="Only reviews that name the caller or one of its groups."),
    group: Optional[list[str]] = Query(None, description="Only reviews that name this group; repeat to union."),
    instance_id: Optional[str] = Query(None, description="Only the reviews of this run's instance."),
    limit: int = Query(50, ge=1, le=500),
    offset: int = Query(0, ge=0),
    identity: Identity = Depends(caller),
) -> PaginatedResponse:
    """Reviews, newest first, each with what it asks of whom, since when, its run and task, and its ``review_url``."""
    if state == "cancelled":
        state = CANCELED
    if state is not None and state not in STATES:
        raise HTTPException(status_code=422, detail=f"state must be one of {', '.join(STATES)}, got {state!r}")
    records = get_review_store().list_reviews(
        None if state == "all" else state, instance_id, assignee=identity.id if assigned_to_me else None,
        groups=identity.groups if assigned_to_me else None)
    if group:
        records = [r for r in records if set(group) & set(r.get("assigned_groups") or [])]
    records.sort(key=lambda r: r.get("awaiting_at") or "", reverse=True)
    page = records[offset:offset + limit]
    instances = _instances_of(page)
    return PaginatedResponse(items=[_entry(r, identity, instances.get(r["instance_id"])) for r in page],
                             total=len(records), limit=limit, offset=offset,
                             has_more=offset + len(page) < len(records))


def _instances_of(records: list[dict]) -> dict[str, dict]:
    ids = list(dict.fromkeys(r["instance_id"] for r in records))
    return {doc["instance_id"]: doc for doc in docs().find_many_by_id(TASK_INSTANCES_COLLECTION, "instance_id", ids)} \
        if ids else {}


def _entry(record: dict, identity: Identity, instance: Optional[dict]) -> dict:
    """A review as the list gives it; ``instance`` is its instance's document, None when there is none."""
    instance = instance or {}
    return {
        "instance_id": record["instance_id"],
        "step_id": record["step_id"],
        "label": record.get("label"),
        "state": record.get("state"),
        "assigned_reviewers": record.get("assigned_reviewers") or [],
        "assigned_groups": record.get("assigned_groups") or [],
        "awaiting_at": record.get("awaiting_at"),
        "deadline": record.get("deadline"),
        "attempt_epoch": record.get("attempt_epoch"),
        "run_id": record.get("run_id") or _workflow_id(instance.get("context")),
        "task_id": instance.get("task_id"),
        "task_version": instance.get("task_version"),
        "verdict": record.get("verdict"),
        "decided_by": record.get("decided_by"),
        "decided_at": record.get("decided_at"),
        "may_decide": caller_may_decide(record, identity),
        "review_url": review_url(record["instance_id"], record["step_id"]),
    }


def _workflow_id(context: Optional[dict]) -> Optional[str]:
    return ((context or {}).get("metadata") or {}).get("workflow_id")


# --- the packet ---------------------------------------------------------------------------------------------------


@router.get("/{instance_id}/{step_id}", summary="Get Review")
def get_review(instance_id: EntityId, step_id: EntityId, identity: Identity = Depends(caller)) -> dict:
    """One review's packet: the list's fields, with its ``instructions``, ``verdicts``, ``form_schema``, ``view``,
    ``upstream``, ``run``, the ``sandboxes`` its waiting run holds, the ``files`` it shows (each with the collected
    ``universe`` it belongs to and the view that names, the earlier round's version, ``earlier``, and that round's
    reviewer's edit of it, ``earlier_edit``), its ``decision``, the
    ``earlier_decisions`` of this review and the ``earlier_rounds``, newest first."""
    record = get_review_store().get(instance_id, step_id)
    if record is None:
        raise HTTPException(status_code=404, detail=f"no review {step_id!r} of instance {instance_id!r}")
    return _packet(record, identity)


def _packet(record: dict, identity: Identity) -> dict:
    store = docs()
    instance = find_task_instance(record["instance_id"])
    run = _run_of(record, instance)
    rounds = _earlier_rounds(store, record, run)
    files = _files(store, instance, record["step_id"])
    _mark_earlier(files, rounds[0] if rounds else None)
    attempts = [{**_decision(store, r), "instance_id": record["instance_id"]}
                for r in reversed(record.get("rounds") or []) if r.get("state") in (CONTINUE, ABORT)]
    return {
        **_entry(record, identity, _instance_doc(instance)),
        "instructions": record.get("instructions"),
        "verdicts": verdicts_of(record),
        "form_schema": record.get("form_schema"),
        "editable": record.get("editable") or [],
        "view": record.get("view"),
        "timeout_seconds": record.get("timeout_seconds"),
        "upstream": record.get("upstream") or {},
        "run": _run_view(run),
        "sandboxes": _sandboxes(instance, run),
        "files": files,
        "decision": _decision(store, record) if record.get("state") in (CONTINUE, ABORT) else None,
        "earlier_decisions": attempts + [r["decision"] for r in rounds if r["decision"] is not None],
        "earlier_rounds": rounds,
    }


def _run_view(run: Optional[RunRecord]) -> Optional[dict]:
    if run is None:
        return None
    stored = run.to_dict()
    return {key: stored[key] for key in _RUN_FIELDS}


def _instance_doc(instance: Optional[TaskInstance]) -> Optional[dict]:
    if instance is None:
        return None
    return {"task_id": instance.task_id, "task_version": instance.task_version, "context": instance.context}


def _run_of(record: dict, instance: Optional[TaskInstance]) -> Optional[RunRecord]:
    run_id = record.get("run_id") or _workflow_id(instance.context if instance else None)
    return run_store.get_run(run_id) if run_id else None


def _sandboxes(instance: Optional[TaskInstance], run: Optional[RunRecord]) -> list[dict]:
    """The sandboxes the run keeps up while it waits; none once it doesn't."""
    waiting = (instance.waiting if instance is not None else None) or (run.waiting if run is not None else None)
    return list((waiting or {}).get("sandboxes") or [])


def _files(store, instance: Optional[TaskInstance], step_id: str) -> list[dict]:
    """The files the run's collect steps stored before the review, those the review depends on when its task can be
    read, each as an object the object route serves."""
    if instance is None:
        return []
    collected = ((instance.context or {}).get("metadata") or {}).get("collected_artifacts") or {}
    shown = _ancestors(instance, step_id)
    files = []
    for collect_step, entry in collected.items():
        if shown is not None and collect_step not in shown:
            continue
        files += _collected_files(store, collect_step, entry)
    return files


def _ancestors(instance: TaskInstance, step_id: str) -> Optional[set[str]]:
    """The steps ``step_id`` depends on in the task the instance ran; None when that task can't be read."""
    try:
        task = Task.get(instance.task_id, instance.task_version)
    except Exception:  # noqa: BLE001 - a task no longer stored, or of a step type not installed here, shows every file
        logger.debug("Task %s v%s can't be read", instance.task_id, instance.task_version, exc_info=True)
        return None
    if task is None or step_id not in {step.id for step in task.steps}:
        return None
    return _ancestor_ids(step_id, _dependency_ids(task.steps))


def _collected_files(store, collect_step: str, entry: dict) -> list[dict]:
    """A collect step's files, each with the ``universe`` the step stored them as (its ``id``, ``version`` and the
    ``view`` it names, None for none), None for an entry that names no universe."""
    ref = entry.get("file_artifact_universe")
    universe = _resolve_doc(store, ARTIFACTS_COLLECTION, ref) if ref else None
    if universe is not None and universe.get("file_artifact_refs"):
        named = {"id": universe.get("id", ref.get("id")), "version": universe.get("version", ref.get("version")),
                 "view": universe.get("view")}
        return [{"step_id": collect_step, "path": path, **_object(store, file_ref), "universe": named}
                for path, file_ref in universe["file_artifact_refs"].items()]
    return [{"step_id": collect_step, "path": path, "object_url": url,
             "content_type": mimetypes.guess_type(path)[0], "artifact": None, "universe": None}
            for path, url in (entry.get("artifacts") or {}).items()]


def _object(store, ref: Any) -> dict:
    """A stored file artifact as the object route serves it: its ``object_url``, ``content_type`` and ``artifact``."""
    found = _file_entry(store, ARTIFACTS_COLLECTION, None, ref)
    artifact = {"id": found["artifact_id"], "version": found["version"]} if found["artifact_id"] else None
    return {"object_url": found["object_url"], "content_type": found["content_type"], "artifact": artifact}


def _decision(store, record: dict) -> dict:
    """A recorded decision, each edited file with the object it was stored as."""
    edits = [{**edit, **_object(store, edit.get("artifact"))} for edit in record.get("edits") or []]
    return {"state": record.get("state"), **{key: record.get(key) for key in _DECISION_FIELDS}, "edits": edits}


def _earlier_rounds(store, record: dict, run: Optional[RunRecord]) -> list[dict]:
    """The rounds before ``record``'s, newest first, each found from the decision its successor's run was started
    with."""
    rounds, seen = [], {record["instance_id"]}
    while len(rounds) < MAX_EARLIER_ROUNDS and (earlier := _earlier_record(store, record, run, seen)) is not None:
        seen.add(earlier["instance_id"])
        instance = find_task_instance(earlier["instance_id"])
        run = _run_of(earlier, instance)
        rounds.append({
            "instance_id": earlier["instance_id"],
            "run_id": run.run_id if run is not None else earlier.get("run_id"),
            "step_id": earlier["step_id"],
            "attempt_epoch": earlier.get("attempt_epoch"),
            "awaiting_at": earlier.get("awaiting_at"),
            "state": earlier.get("state"),
            "decision": ({**_decision(store, earlier), "instance_id": earlier["instance_id"]}
                         if earlier.get("state") in (CONTINUE, ABORT) else None),
            "files": _files(store, instance, earlier["step_id"]),
        })
        record = earlier
    return rounds


def _earlier_record(store, record: dict, run: Optional[RunRecord], seen: set[str]) -> Optional[dict]:
    if run is None:
        return None
    carried = ((run.overrides.get("metadata") or {}).get(REVIEW_DECISIONS_KEY) or {}).get(record["step_id"])
    if not isinstance(carried, dict):
        return None
    key = {field: carried[field] for field in ("decision_id", "decided_at") if carried.get(field)}
    if not key:
        return None
    found = store.query(REVIEWS_COLLECTION, Filter.of(step_id=record["step_id"], **key))
    return next((r for r in found if r["instance_id"] not in seen), None)


def _mark_earlier(files: list[dict], earlier: Optional[dict]) -> None:
    """Give each file the earlier round's version of it, by its collect step and path, and the edit that round's
    reviewer saved of it; None for each when there is no earlier round or it has no such file."""
    before = {(f["step_id"], f["path"]): f for f in (earlier or {}).get("files") or []}
    edits = {e["path"]: e for e in (((earlier or {}).get("decision") or {}).get("edits") or [])}
    for file in files:
        old = before.get((file["step_id"], file["path"]))
        edit = edits.get(file["path"])
        file["earlier"] = {key: old[key] for key in ("object_url", "content_type", "artifact")} if old else None
        file["earlier_edit"] = {key: edit[key] for key in ("object_url", "content_type", "artifact", "sha256")} \
            if edit else None


def _review_for_decider(instance_id: str, step_id: str, identity: Identity) -> dict:
    record = get_review_store().get(instance_id, step_id)
    if record is None:
        raise HTTPException(status_code=404, detail=f"no review {step_id!r} of instance {instance_id!r}")
    if not caller_may_decide(record, identity):
        raise HTTPException(status_code=403, detail=f"{identity.id} may not decide review {step_id!r}")
    return record


class DraftRequest(BaseModel):
    """An incomplete form and any text edits the caller wants to keep until the review is decided."""

    values: Optional[dict[str, Any]] = None
    comment: Optional[str] = None
    edits: Optional[dict[str, str]] = None
    attempt_epoch: Optional[int] = None


@router.get("/{instance_id}/{step_id}/draft", summary="Get Review Draft")
def get_review_draft(instance_id: EntityId, step_id: EntityId, identity: Identity = Depends(caller)) -> dict:
    """The caller's draft, or null if the current attempt has none or the review closed."""
    _review_for_decider(instance_id, step_id, identity)
    return {"draft": get_review_store().get_draft(instance_id, step_id, identity.id)}


@router.put("/{instance_id}/{step_id}/draft", summary="Save Review Draft")
def save_review_draft(instance_id: EntityId, step_id: EntityId, body: DraftRequest,
                      identity: Identity = Depends(caller)) -> dict:
    """Replace the caller's draft while the review is waiting on this attempt."""
    record = _review_for_decider(instance_id, step_id, identity)
    if record.get("state") != AWAITING:
        _refuse(DecisionOutcome.NOT_WAITING, record, instance_id, step_id)
    epoch = record.get("attempt_epoch")
    if body.attempt_epoch is not None and epoch is not None and body.attempt_epoch != epoch:
        _refuse(DecisionOutcome.STALE, record, instance_id, step_id)
    try:
        saved = get_review_store().save_draft(
            instance_id, step_id, identity.id, values=body.values, comment=body.comment, edits=body.edits,
            attempt_epoch=body.attempt_epoch if body.attempt_epoch is not None else epoch,
        )
    except InvalidDecisionError as e:
        raise HTTPException(status_code=422, detail={"error": "invalid_draft", "errors": e.errors}) from e
    if saved is None:
        raise HTTPException(status_code=404, detail=f"no review {step_id!r} of instance {instance_id!r}")
    return {"draft": saved}


# --- the decision -------------------------------------------------------------------------------------------------


class EditedFile(BaseModel):
    """A file the reviewer changed, its new content as ``text`` or as ``base64``, one of them."""

    text: Optional[str] = None
    base64: Optional[str] = None


class DecisionView(BaseModel):
    """The view a reviewer decided in, as the deciding page drew it."""

    ref: str = Field(min_length=1, max_length=512, description="The view's reference as written: an id, "
                     "'id:version', a path among the review's files, or a built-in view's name.")
    id: Optional[str] = Field(None, max_length=512, description="The stored view's id it resolved to.")
    version: Optional[int] = Field(None, description="The stored view's version it resolved to.")
    source: Literal["stored", "file", "built-in"] = Field(
        description="A stored view, a view file among the review's files, or a view the page builds in.")


class DecisionRequest(BaseModel):
    """A decision. Who decides is the caller the identity resolver names; any other field naming one is ignored."""

    verdict: str = Field(description="One of the review's verdicts.")
    comment: Optional[str] = None
    values: Optional[dict[str, Any]] = Field(None, description="Form values, checked against the review's form_schema.")
    edits: Optional[dict[str, EditedFile]] = Field(None, description="Each file the reviewer changed, by its path.")
    decision_id: Optional[str] = Field(None, max_length=256,
                                       description="The caller's id for the decision; sent again, it is a repeat.")
    attempt_epoch: Optional[int] = Field(None, description="The attempt the decision is for; another is stale.")
    via: str = Field("page", max_length=64, description="Where the decision was made: page, mcp, cli.")
    decision_view: Optional[DecisionView] = Field(
        None, description="The view the reviewer decided in, recorded with the decision; not compared on a repeat.")


@router.post("/{instance_id}/{step_id}/decision", summary="Decide Review")
async def decide_review(instance_id: EntityId, step_id: EntityId, body: DecisionRequest,
                        identity: Identity = Depends(caller)) -> dict:
    """Record the caller's decision and ask the runner to continue the run: 200 with ``outcome`` ``recorded`` or
    ``repeated``, the ``decision``, the ``review`` and the ``continue`` (``started``, ``in_process``, ``not_started``
    or ``pending``, which the same request sent again retries); 403 for a caller the review doesn't take, 404 for no
    such review, 409 ``already_decided``, ``not_waiting`` or ``stale``, 422 for a decision the review can't take."""
    answer, record, instance = await run_in_threadpool(_record_decision, instance_id, step_id, body, identity)
    return {**answer, "continue": await _continue(record, instance)}


def _record_decision(instance_id: str, step_id: str, body: DecisionRequest, identity: Identity):
    store = get_review_store()
    record = _review_for_decider(instance_id, step_id, identity)
    edits = _edit_bytes(body.edits) if body.edits else None
    try:
        result = store.set_decision(
            instance_id, step_id, verdict=body.verdict, comment=body.comment, values=body.values, edits=edits,
            decision_id=body.decision_id, decided_by=identity.id, via=body.via,
            attempt_epoch=body.attempt_epoch if body.attempt_epoch is not None else record.get("attempt_epoch"),
            decided_by_tenant=identity.tenant, decided_by_kind=str(identity.kind),
            decision_view=body.decision_view.model_dump(exclude_none=True) if body.decision_view else None)
    except InvalidDecisionError as e:
        raise HTTPException(status_code=422, detail={"error": "invalid_decision", "errors": e.errors})
    _refuse(result.outcome, result.record, instance_id, step_id)
    record, instance = result.record, find_task_instance(instance_id)
    answer = {"outcome": str(result.outcome), "review": _entry(record, identity, _instance_doc(instance)),
              "decision": _decision(docs(), record)}
    return answer, record, instance


def _refuse(outcome: DecisionOutcome, record: Optional[dict], instance_id: str, step_id: str) -> None:
    if record is None:
        raise HTTPException(status_code=404, detail=f"no review {step_id!r} of instance {instance_id!r}")
    if outcome is DecisionOutcome.ALREADY_DECIDED:
        raise HTTPException(status_code=409, detail={
            "error": "already_decided", "decided_by": record.get("decided_by"), "decided_at": record.get("decided_at"),
            "verdict": record.get("verdict")})
    if outcome is DecisionOutcome.NOT_WAITING:
        raise HTTPException(status_code=409, detail={"error": "not_waiting", "state": record.get("state")})
    if outcome is DecisionOutcome.STALE:
        raise HTTPException(status_code=409, detail={"error": "stale", "attempt_epoch": record.get("attempt_epoch")})


def _edit_bytes(edits: dict[str, EditedFile]) -> dict[str, bytes]:
    out, errors = {}, []
    for path, edit in edits.items():
        if (edit.text is None) == (edit.base64 is None):
            errors.append(f"edit {path!r}: give its content as text or as base64, one of them")
        elif edit.text is not None:
            out[path] = edit.text.encode()
        else:
            try:
                out[path] = base64.b64decode(edit.base64, validate=True)
            except binascii.Error as e:
                errors.append(f"edit {path!r}: its base64 doesn't decode: {e}")
    if errors:
        raise HTTPException(status_code=422, detail={"error": "invalid_decision", "errors": errors})
    return out


async def _continue(record: dict, instance: Optional[TaskInstance]) -> dict:
    """Ask the configured runner to continue the run the review holds: ``started``; ``in_process`` for a runner whose
    reviews wait in their run's process, which reads the decision itself; ``not_started`` when the runner started
    none, the run not waiting or not its own; ``pending`` when starting it failed."""
    runner = get_runner()
    run = await run_in_threadpool(_run_of, record, instance)
    run_id = run.run_id if run is not None else record.get("run_id")
    if not runner.saves_waiting_runs:
        return {"run_id": run_id, "state": "in_process", "error": None}
    if run is None or run.runner != runner.type:
        return {"run_id": run_id, "state": "not_started", "error": None}
    try:
        started = await runner.continue_run(run.run_id)
    except Exception as e:  # noqa: BLE001 - the decision stands; the same request sent again tries again
        logger.warning("Run %s: its review is decided but its continue didn't start", run.run_id, exc_info=True)
        return {"run_id": run_id, "state": "pending", "error": f"{type(e).__name__}: {e}"}
    return {"run_id": run_id, "state": "started" if started else "not_started", "error": None}
