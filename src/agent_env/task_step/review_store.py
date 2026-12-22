"""Store for human-in-the-loop review decisions, keyed by ``(instance_id, step_id)``.

Both the worker (``ReviewTaskStep``) and the hub write here, so it lives in
agent-env and the hub imports it.

A record holds what the review asks (``label``, ``instructions``, ``verdicts``, ``form_schema``, ``view``), who may
answer it (``assigned_reviewers``, ``assigned_groups``; ``may_decide``), the attempt it asks for
(``attempt_epoch``), when it began to wait and until when (``awaiting_at``, ``deadline``), and once decided the
decision: its ``verdict``, the ``state`` that verdict leads to, ``comment``, form ``values``, the files the reviewer
``edits``, ``decision_id``, ``decided_by``, ``decided_at``, ``via`` and, when the deciding page names it, the
``decision_view`` the reviewer decided in. When a step that a rollback runs again asks again, the record of the
earlier attempt moves to ``rounds``.
"""

from __future__ import annotations

import hashlib
import json
import mimetypes
import posixpath
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from enum import StrEnum
from typing import Any, Callable, Iterable, Mapping, Optional

import jsonschema

from agent_env.store import DuplicateKeyError, Eq, Filter, In, UpdateSpec, get_config
from agent_env.store.document_store import IndexedStores, compare_and_swap
from agent_env.store.ids import derive_id, derive_path_id
from agent_env.utils.paths import validate_relative_filename

REVIEWS_COLLECTION = "task_reviews"
REVIEW_DRAFTS_COLLECTION = "task_review_drafts"

AWAITING = "awaiting"
CONTINUE = "continue"
ABORT = "abort"
# A review whose run was canceled before anyone decided: nothing waits on it any more.
CANCELED = "canceled"
# A review whose deadline passed before anyone decided.
TIMED_OUT = "timed_out"
_DECISIONS = (CONTINUE, ABORT)

# The verdicts a review offers unless it names its own. Every verdict continues the run but ABORT_VERDICT, which
# aborts it: ``revise`` continues and carries its verdict and comment to the run's end, for whatever comes next.
DEFAULT_VERDICTS = ("approve", "revise", "reject")
ABORT_VERDICT = "reject"

# Reap old coordination docs a window after the later of their start and their deadline, so a review never expires
# while it may still be decided.
_TTL = timedelta(days=30)
# What a round of an earlier attempt keeps of its record: everything but the store's own bookkeeping.
_NOT_IN_ROUNDS = ("_id", "rounds", "expires_at", "rev")
# Where the view a reviewer decided in came from: a stored view, a view file among the reviewed files, or one the
# deciding page builds in.
DECISION_VIEW_SOURCES = ("stored", "file", "built-in")
_DECISION_VIEW_KEYS = {"ref": str, "id": str, "version": int, "source": str}


class DecisionOutcome(StrEnum):
    """What ``set_decision`` did. ``RECORDED``: the decision is the review's. ``REPEATED``: the same ``decision_id``
    with the same body, by the same person, was recorded already, and that is returned. ``ALREADY_DECIDED``: another
    decision was recorded first; the record names who and when. ``NOT_WAITING``: no review awaits a decision (none,
    or it was canceled or timed out). ``STALE``: the decision names an attempt other than the one the review asks
    for, as after a rollback asked again."""

    RECORDED = "recorded"
    REPEATED = "repeated"
    ALREADY_DECIDED = "already_decided"
    NOT_WAITING = "not_waiting"
    STALE = "stale"


@dataclass(frozen=True)
class DecisionResult:
    """``set_decision``'s answer: its ``outcome`` and the review's ``record`` as the store holds it after the call,
    None when there is none. True when the decision is the review's (recorded or repeated), as the old boolean
    answer was."""

    outcome: DecisionOutcome
    record: Optional[dict[str, Any]]

    def __bool__(self) -> bool:
        return self.outcome in (DecisionOutcome.RECORDED, DecisionOutcome.REPEATED)


class InvalidDecisionError(ValueError):
    """A decision the review can't take, refused before anything is stored: a verdict it doesn't offer, form values
    its ``form_schema`` refuses, or an edit whose path isn't a relative path inside the review. ``errors`` names
    each problem."""

    def __init__(self, errors: list[str]):
        super().__init__("; ".join(errors))
        self.errors = errors


def verdicts_of(record: Mapping[str, Any]) -> list[str]:
    """The verdicts a review offers: its own, else ``DEFAULT_VERDICTS``."""
    return list(record.get("verdicts") or DEFAULT_VERDICTS)


def deadline_of(record: Mapping[str, Any]) -> Optional[datetime]:
    """When a review stops waiting: its stored ``awaiting_at`` plus its ``timeout_seconds``, fixed when it began to
    wait, so a restart never extends it; None for a record that stores no timeout."""
    deadline = record.get("deadline")
    return datetime.fromisoformat(deadline) if deadline else None


def may_decide(record: Mapping[str, Any], identity_id: str, groups: Iterable[str] = ()) -> bool:
    """Whether ``identity_id``, a member of ``groups``, may decide the review: anyone may when it names neither
    reviewers nor groups, the person who started the run included; otherwise only a reviewer it names or a member of a
    group it names. Whether the identity may see the review at all, as within its tenant, is the caller's to check."""
    reviewers = record.get("assigned_reviewers") or []
    assigned_groups = record.get("assigned_groups") or []
    if not reviewers and not assigned_groups:
        return True
    return identity_id in reviewers or bool(set(groups) & set(assigned_groups))


can_review = may_decide


class ReviewStore:
    """The reviews of every run, in the configured document store. ``clock`` is the time decisions and deadlines are
    read against, the current UTC time by default."""

    def __init__(self, clock: Optional[Callable[[], datetime]] = None) -> None:
        self._indexed = IndexedStores()
        self._clock = clock or (lambda: datetime.now(timezone.utc))

    @property
    def _doc_store(self):
        # Resolved per call: a cached store outlives reset_config(), so a process that
        # re-pointed would read the new config and write the old backend.
        store = get_config().get_document_store()
        if store not in self._indexed:
            store.ensure_index(
                REVIEWS_COLLECTION, ["instance_id", "step_id"], unique=True
            )
            store.ensure_index(
                REVIEWS_COLLECTION, ["expires_at"], ttl_seconds=0
            )
            store.ensure_index(
                REVIEW_DRAFTS_COLLECTION, ["instance_id", "step_id", "reviewer_id"], unique=True
            )
            store.ensure_index(REVIEW_DRAFTS_COLLECTION, ["expires_at"], ttl_seconds=0)
            self._indexed.add(store)
        return store

    def _now(self) -> str:
        return self._clock().isoformat()

    def put_awaiting(
        self,
        instance_id: str,
        step_id: str,
        *,
        label: Optional[str] = None,
        upstream: Optional[dict[str, Any]] = None,
        attempt_epoch: Optional[int] = None,
        timeout_seconds: Optional[float] = None,
        instructions: Optional[str] = None,
        verdicts: Optional[list[str]] = None,
        form_schema: Optional[dict[str, Any]] = None,
        view: Optional[str] = None,
        editable: Optional[list[str]] = None,
        assigned_reviewers: Optional[list[str]] = None,
        assigned_groups: Optional[list[str]] = None,
        run_id: Optional[str] = None,
    ) -> Optional[dict[str, Any]]:
        """Register a review as awaiting a decision, and return the record the store holds. Idempotent — a retry
        won't clobber a recorded decision, and a second put for the same attempt keeps the first's ``awaiting_at``
        and deadline.

        ``attempt_epoch`` is the attempt the step asks for (``ATTEMPT_EPOCH``): a put for a later attempt than the
        record's, as a step a rollback runs again makes, asks again, moving the earlier attempt's record to
        ``rounds``; one for an earlier attempt changes nothing. ``timeout_seconds`` fixes the deadline,
        ``awaiting_at`` plus it. ``run_id`` is the run that asks (its ``workflow_id``). The other fields are stored
        when given (``verdicts_of`` reads the default)."""
        now = self._clock()
        doc: dict[str, Any] = {
            "instance_id": instance_id,
            "step_id": step_id,
            "state": AWAITING,
            "rev": 0,
            "label": label,
            "upstream": upstream or {},
            "awaiting_at": now.isoformat(),
        }
        deadline = None
        if timeout_seconds is not None:
            deadline = now + timedelta(seconds=timeout_seconds)
            doc["timeout_seconds"] = timeout_seconds
            doc["deadline"] = deadline.isoformat()
        doc["expires_at"] = max(now, deadline or now) + _TTL
        if editable is not None:
            doc["editable"] = list(editable)
        optional = {"attempt_epoch": attempt_epoch, "instructions": instructions, "verdicts": verdicts,
                    "form_schema": form_schema, "view": view, "assigned_reviewers": assigned_reviewers,
                    "assigned_groups": assigned_groups, "run_id": run_id}
        doc.update({key: value for key, value in optional.items() if value is not None})
        try:
            self._doc_store.insert(REVIEWS_COLLECTION, doc)
            return doc
        except DuplicateKeyError:
            pass

        def ask_again(current: dict) -> Optional[UpdateSpec]:
            if not _older_attempt(current, attempt_epoch):
                return None
            prior = {k: v for k, v in current.items() if k not in _NOT_IN_ROUNDS}
            fields = {k: v for k, v in doc.items() if k not in ("rev", "_id")}
            fields["rounds"] = [*(current.get("rounds") or []), prior]
            return UpdateSpec(set=fields, unset=set(prior) - fields.keys())

        updated = compare_and_swap(
            self._doc_store, REVIEWS_COLLECTION, Filter.of(instance_id=instance_id, step_id=step_id),
            ask_again, counter_field="rev",
        )
        if updated is not None:
            self.clear_drafts(instance_id, step_id)
            return updated
        return self.get(instance_id, step_id)

    def get(self, instance_id: str, step_id: str) -> Optional[dict[str, Any]]:
        record = self._doc_store.find_one(
            REVIEWS_COLLECTION, Filter.of(instance_id=instance_id, step_id=step_id)
        )
        if record and record.get("state") == "cancelled":
            record["state"] = CANCELED
        return record

    def save_draft(
        self,
        instance_id: str,
        step_id: str,
        reviewer_id: str,
        *,
        values: Optional[dict[str, Any]] = None,
        comment: Optional[str] = None,
        edits: Optional[Mapping[str, str]] = None,
        attempt_epoch: Optional[int] = None,
    ) -> Optional[dict[str, Any]]:
        """Replace a reviewer's work in progress. Only a submitted decision has to satisfy the form schema."""
        record = self.get(instance_id, step_id)
        if record is None:
            return None
        errors = []
        if not isinstance(reviewer_id, str) or not reviewer_id.strip():
            errors.append("reviewer_id must be a non-empty string")
        if values is not None and not isinstance(values, dict):
            errors.append("values must be an object")
        if comment is not None and not isinstance(comment, str):
            errors.append("comment must be a string")
        if edits is not None:
            if not isinstance(edits, Mapping):
                errors.append("edits must map file paths to text")
            else:
                errors.extend(_edit_path_errors(edits))
                errors.extend(f"edit {path!r}: content must be text"
                              for path, text in edits.items() if not isinstance(text, str))
        if errors:
            raise InvalidDecisionError(errors)

        key = {"instance_id": instance_id, "step_id": step_id, "reviewer_id": reviewer_id}
        updated_at = self._now()
        draft = {
            **key,
            "values": values or {},
            "comment": comment or "",
            "edits": dict(edits or {}),
            "attempt_epoch": attempt_epoch if attempt_epoch is not None else record.get("attempt_epoch"),
            "updated_at": updated_at,
            "expires_at": datetime.fromisoformat(updated_at) + _TTL,
        }
        self._doc_store.replace(REVIEW_DRAFTS_COLLECTION, Filter.of(**key), draft, upsert=True)
        return draft

    def get_draft(self, instance_id: str, step_id: str, reviewer_id: str) -> Optional[dict[str, Any]]:
        """Return only the reviewer's draft for the current, open attempt."""
        record = self.get(instance_id, step_id)
        if record is None or record.get("state") != AWAITING:
            return None
        key = Filter.of(instance_id=instance_id, step_id=step_id, reviewer_id=reviewer_id)
        draft = self._doc_store.find_one(REVIEW_DRAFTS_COLLECTION, key)
        if draft is None or _stale_attempt(record, draft.get("attempt_epoch")):
            return None
        return {field: draft[field] for field in (
            "instance_id", "step_id", "reviewer_id", "values", "comment", "edits", "attempt_epoch", "updated_at",
        )}

    def clear_drafts(self, instance_id: str, step_id: str, reviewer_id: Optional[str] = None) -> int:
        """Remove one reviewer's draft or every draft for this review. Each store delete removes one match."""
        key = Filter.of(instance_id=instance_id, step_id=step_id)
        store = self._doc_store
        if reviewer_id is not None:
            return store.delete(REVIEW_DRAFTS_COLLECTION, key.where("reviewer_id", Eq(reviewer_id)))
        count = 0
        while store.delete(REVIEW_DRAFTS_COLLECTION, key):
            count += 1
        return count

    def set_decision(
        self,
        instance_id: str,
        step_id: str,
        decision: Optional[str] = None,
        *,
        verdict: Optional[str] = None,
        comment: Optional[str] = None,
        values: Optional[dict[str, Any]] = None,
        edits: Optional[Mapping[str, bytes]] = None,
        decision_id: Optional[str] = None,
        decided_by: Optional[str] = None,
        decided_by_tenant: Optional[str] = None,
        decided_by_kind: Optional[str] = None,
        via: Optional[str] = None,
        attempt_epoch: Optional[int] = None,
        decision_view: Optional[Mapping[str, Any]] = None,
    ) -> DecisionResult:
        """Record a decision on a review that awaits one, and say what happened (``DecisionOutcome``).

        ``verdict`` is one the review offers (``verdicts_of``); every verdict leads to ``continue`` but
        ``ABORT_VERDICT``, which leads to ``abort``. ``decision``, ``continue`` or ``abort``, is the older form, with
        no verdict. ``values`` must pass the review's ``form_schema``. ``edits`` maps each file the reviewer changed,
        by its relative path, to its new bytes: each is stored as a new ``FileArtifact`` with its sha256, all of them
        in one ``FileArtifactUniverse`` (``edits_universe``), and nothing that was there before is changed. A decision
        the review can't take raises ``InvalidDecisionError`` before anything is stored.

        ``decision_id`` is the caller's id for the decision: the same id with the same body (verdict, comment, values
        and each edit's hash) by the same ``decided_by`` is answered ``REPEATED`` with the stored record and nothing
        changes; any other decision once one is recorded is ``ALREADY_DECIDED``. Of decisions racing on one review,
        the store's conditional update records exactly one. ``attempt_epoch``, when given, must be the attempt the
        review asks for, else ``STALE``. A review past its deadline is marked timed out and answered
        ``NOT_WAITING``. ``decided_by`` and ``via`` (``page``, ``mcp``, ``cli``, ...) are stored as given: the caller
        resolves who decided.

        ``decision_view`` is the view the reviewer decided in, as the deciding page drew it: its ``ref`` as written,
        the ``id`` and ``version`` it resolved to, and its ``source`` (``DECISION_VIEW_SOURCES``). It is stored as
        ``decision_view`` so the record shows what the reviewer saw; it is not part of the body a repeat is compared
        by, so a resend from a page that drew the view again is still the same decision."""
        state, verdict = self._state_of(decision, verdict)
        body_hash = _body_hash(state, verdict, comment, values, edits)
        record = self.get(instance_id, step_id)
        if (settled := self._settled(record, attempt_epoch, decision_id, body_hash, decided_by)) is not None:
            return settled
        if (deadline := deadline_of(record)) is not None and self._clock() >= deadline:
            self._close(record, {"state": TIMED_OUT, "timed_out_at": self._now()})
            return DecisionResult(DecisionOutcome.NOT_WAITING, self.get(instance_id, step_id))
        self._check(record, verdict, values, edits, decision_view)
        fields: dict[str, Any] = {"state": state, "verdict": verdict, "comment": comment, "values": values,
                                  "decision_id": decision_id, "decision_hash": body_hash, "decided_by": decided_by,
                                  "decided_at": self._now(), "via": via}
        if decided_by_tenant is not None:
            fields["decided_by_tenant"] = decided_by_tenant
        if decided_by_kind is not None:
            fields["decided_by_kind"] = decided_by_kind
        if decision_view is not None:
            fields["decision_view"] = dict(decision_view)
        if edits:
            fields.update(_store_edits(instance_id, step_id, edits))
        updated = self._close(record, fields)
        if updated is not None:
            self.clear_drafts(instance_id, step_id)
            return DecisionResult(DecisionOutcome.RECORDED, updated)
        # Another write landed between the read and the update: say what it left.
        record = self.get(instance_id, step_id)
        settled = self._settled(record, attempt_epoch, decision_id, body_hash, decided_by)
        return settled if settled is not None else DecisionResult(DecisionOutcome.STALE, record)

    def record_decision(self, instance_id: str, step_id: str, decision: Optional[str] = None, **fields) -> DecisionResult:
        """Accept a verdict by name as well as the original continue/abort decisions."""
        if decision is not None and decision not in _DECISIONS:
            return self.set_decision(instance_id, step_id, verdict=decision, **fields)
        return self.set_decision(instance_id, step_id, decision, **fields)

    @staticmethod
    def _state_of(decision: Optional[str], verdict: Optional[str]) -> tuple[str, Optional[str]]:
        if (decision is None) == (verdict is None):
            raise ValueError("set_decision takes a verdict, or a decision in the older form, not both or neither")
        if decision is not None:
            if decision not in _DECISIONS:
                raise ValueError(f"decision must be one of {_DECISIONS}, got {decision!r}")
            return decision, None
        return (ABORT if verdict in (ABORT_VERDICT, ABORT) else CONTINUE), verdict

    @staticmethod
    def _settled(record: Optional[dict], attempt_epoch: Optional[int], decision_id: Optional[str],
                 body_hash: str, decided_by: Optional[str]) -> Optional[DecisionResult]:
        """The answer for a review a decision can't be recorded on, as it stands; None when it awaits one."""
        if record is None:
            return DecisionResult(DecisionOutcome.NOT_WAITING, None)
        if _stale_attempt(record, attempt_epoch):
            return DecisionResult(DecisionOutcome.STALE, record)
        if record.get("state") in _DECISIONS:
            repeated = (decision_id is not None and record.get("decision_id") == decision_id
                        and record.get("decision_hash") == body_hash and record.get("decided_by") == decided_by)
            return DecisionResult(DecisionOutcome.REPEATED if repeated else DecisionOutcome.ALREADY_DECIDED, record)
        if record.get("state") != AWAITING:
            return DecisionResult(DecisionOutcome.NOT_WAITING, record)
        return None

    @staticmethod
    def _check(record: dict, verdict: Optional[str], values: Optional[dict],
               edits: Optional[Mapping[str, bytes]], decision_view: Optional[Mapping[str, Any]] = None) -> None:
        errors: list[str] = _decision_view_errors(decision_view)
        if verdict is not None and verdict not in verdicts_of(record):
            errors.append(f"verdict {verdict!r} is not one of the review's verdicts {verdicts_of(record)}")
        if values is not None and not isinstance(values, dict):
            errors.append(f"values must be an object, not {type(values).__name__}")
        elif record.get("form_schema"):
            validator = jsonschema.validators.validator_for(record["form_schema"])(record["form_schema"])
            errors += [f"values{''.join(f'[{p!r}]' for p in e.absolute_path)}: {e.message}"
                       for e in sorted(validator.iter_errors(values or {}), key=lambda e: list(e.absolute_path))]
        errors.extend(_edit_path_errors(edits or {}))
        if errors:
            raise InvalidDecisionError(errors)

    def _close(self, record: dict, fields: dict) -> Optional[dict]:
        """Only the revision we validated can take the decision, even across a rollback."""
        key = Filter.of(instance_id=record["instance_id"], step_id=record["step_id"], state=AWAITING)
        return compare_and_swap(
            self._doc_store, REVIEWS_COLLECTION, key,
            lambda doc: UpdateSpec(set=fields) if doc.get("rev") == record.get("rev") else None,
            counter_field="rev",
        )

    def mark_timed_out(self, instance_id: str, step_id: str) -> bool:
        record = self.get(instance_id, step_id)
        return bool(record and self._close(record, {"state": TIMED_OUT, "timed_out_at": self._now()}))

    def cancel_awaiting(self, instance_id: str, step_id: str, *, reason: Optional[str] = None) -> bool:
        record = self.get(instance_id, step_id)
        return bool(record and self._close(record, {
            "state": CANCELED, "canceled_at": self._now(), "cancel_reason": reason,
        }))

    def cancel_for_instance(self, instance_id: str) -> int:
        fields = {"state": CANCELED, "canceled_at": self._now()}
        return sum(self._close(r, fields) is not None for r in self.list_awaiting(instance_id))

    def list_awaiting(
        self,
        instance_id: Optional[str] = None,
        *,
        assignee: Optional[str] = None,
        groups: Optional[Iterable[str]] = None,
    ) -> list[dict[str, Any]]:
        """The reviews awaiting a decision, of ``instance_id`` when given. With ``assignee`` or ``groups``, only those
        that name ``assignee`` among their reviewers or one of ``groups`` among their groups; ``may_decide`` says who
        may decide one that names neither."""
        return self.list_reviews(AWAITING, instance_id, assignee=assignee, groups=groups)

    def list_reviews(
        self,
        state: Optional[str] = None,
        instance_id: Optional[str] = None,
        *,
        assignee: Optional[str] = None,
        groups: Optional[Iterable[str]] = None,
    ) -> list[dict[str, Any]]:
        """List reviews in one state, all terminal states (``done``), or any state (None).
        Filter by instance and the same assignments as ``list_awaiting``."""
        filt = Filter.of(state=state) if state is not None else Filter()
        if state == "done":
            filt = Filter().where("state", In([CONTINUE, ABORT, CANCELED, "cancelled", TIMED_OUT]))
        elif state == CANCELED:
            filt = Filter().where("state", In([CANCELED, "cancelled"]))
        if instance_id is not None:
            filt = filt.where("instance_id", Eq(instance_id))
        records = self._doc_store.query(REVIEWS_COLLECTION, filt)
        for record in records:
            if record.get("state") == "cancelled":
                record["state"] = CANCELED
        if assignee is None and groups is None:
            return records
        wanted = set(groups or ())
        return [r for r in records
                if (assignee is not None and assignee in (r.get("assigned_reviewers") or []))
                or wanted & set(r.get("assigned_groups") or [])]


def _edit_path_errors(paths: Iterable[str]) -> Iterable[str]:
    for path in paths:
        if not isinstance(path, str):
            yield f"edit {path!r}: path must be a string"
            continue
        try:
            validate_relative_filename(path)
        except ValueError as e:
            yield f"edit {path!r}: {e}"


def _decision_view_errors(view: Optional[Mapping[str, Any]]) -> list[str]:
    """What is wrong with a decision's ``decision_view``: none for None or for an object of a non-empty ``ref``, a
    ``source`` among ``DECISION_VIEW_SOURCES`` and, when given, a string ``id`` and an integer ``version``."""
    if view is None:
        return []
    if not isinstance(view, Mapping):
        return [f"decision_view must be an object, not {type(view).__name__}"]
    errors = [f"decision_view.{key}: not a field of a decision's view" for key in view if key not in _DECISION_VIEW_KEYS]
    for key, kind in _DECISION_VIEW_KEYS.items():
        value = view.get(key)
        if value is None and key in ("id", "version"):
            continue
        if not isinstance(value, kind) or isinstance(value, bool) or (kind is str and not value):
            errors.append(f"decision_view.{key} must be a{'n integer' if kind is int else ' non-empty string'}")
    if isinstance(view.get("source"), str) and view["source"] and view["source"] not in DECISION_VIEW_SOURCES:
        errors.append(f"decision_view.source must be one of {list(DECISION_VIEW_SOURCES)}, got {view['source']!r}")
    return errors


def _stale_attempt(record: Mapping[str, Any], attempt_epoch: Optional[int]) -> bool:
    return attempt_epoch is not None and record.get("attempt_epoch") is not None \
        and record["attempt_epoch"] != attempt_epoch


def _older_attempt(record: Mapping[str, Any], attempt_epoch: Optional[int]) -> bool:
    """Whether a put for ``attempt_epoch`` is for a later attempt than ``record``'s, which asks again."""
    return attempt_epoch is not None and record.get("attempt_epoch") is not None \
        and record["attempt_epoch"] < attempt_epoch


def _body_hash(state: str, verdict: Optional[str], comment: Optional[str], values: Optional[dict],
               edits: Optional[Mapping[str, bytes]]) -> str:
    if edits and any(not isinstance(data, (bytes, bytearray)) for data in edits.values()):
        raise InvalidDecisionError(["edit content must be bytes"])
    body = {"state": state, "verdict": verdict, "comment": comment, "values": values,
            "edits": {path: hashlib.sha256(bytes(content)).hexdigest() for path, content in (edits or {}).items()}}
    return hashlib.sha256(json.dumps(body, sort_keys=True, default=str).encode()).hexdigest()


def _store_edits(instance_id: str, step_id: str, edits: Mapping[str, bytes]) -> dict[str, Any]:
    """Store each edited file as a new ``FileArtifact`` and all of them as one ``FileArtifactUniverse``, beside the
    run's other artifacts (ids derived from the instance's); the decision's ``edits`` and ``edits_universe``."""
    from agent_env.artifact import FileArtifact, FileArtifactUniverse

    universe_id = derive_id(instance_id, f"review_{step_id}_edits")
    stored, recorded = {}, []
    for path in sorted(edits):
        content = bytes(edits[path])
        artifact = FileArtifact.put_bytes(
            derive_path_id(universe_id, path), description=f"Edited in review {step_id} of {instance_id}",
            filename=posixpath.basename(path), content=content,
            content_type=mimetypes.guess_type(path)[0] or "application/octet-stream")
        stored[path] = artifact
        recorded.append({"path": path, "sha256": hashlib.sha256(content).hexdigest(), "size": len(content),
                         "artifact": {"id": artifact.id, "version": artifact.version}})
    universe = FileArtifactUniverse.put(universe_id, file_artifacts=stored)
    return {"edits": recorded, "edits_universe": {"id": universe.id, "version": universe.version}}


_store: Optional[ReviewStore] = None


def get_review_store() -> ReviewStore:
    global _store
    if _store is None:
        _store = ReviewStore()
    return _store


def reset_review_store() -> None:
    global _store
    _store = None
