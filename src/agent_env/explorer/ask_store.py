"""Questions a run asks a person through the explorer's human A2A endpoint, one record per A2A task, keyed by
``ask_id`` (the task's id). An ask is ``working`` until a person replies, ``completed``, or its asker cancels it,
``canceled``, as one whose wait ran out does. The first reply wins: the record keeps it with who answered and when, and
any later reply, or a reply to a cancelled ask, finds nothing waiting."""

from __future__ import annotations

import uuid
from dataclasses import dataclass
from datetime import datetime, timezone
from enum import StrEnum
from typing import Any, Optional

from agent_env.store import Eq, Filter, Sort, UpdateSpec, get_config

ASKS_COLLECTION = "human_asks"

WORKING = "working"
COMPLETED = "completed"
CANCELED = "canceled"


class ReplyOutcome(StrEnum):
    """What ``reply`` did: ``ANSWERED``, the reply is the ask's; ``ALREADY_ANSWERED``, an earlier reply is, and the
    record names who and when; ``NOT_WAITING``, the ask was cancelled, or there is none (no record)."""

    ANSWERED = "answered"
    ALREADY_ANSWERED = "already_answered"
    NOT_WAITING = "not_waiting"


@dataclass(frozen=True)
class ReplyResult:
    outcome: ReplyOutcome
    record: Optional[dict[str, Any]]


def text_of(parts: list[dict]) -> str:
    return "\n".join(part.get("text", "") for part in parts if isinstance(part, dict) and part.get("kind") == "text")


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


class AskStore:
    """The asks of every run, in the configured document store."""

    def __init__(self) -> None:
        self._indexed = None

    @property
    def _doc_store(self):
        store = get_config().get_document_store()
        if self._indexed is not store:
            store.ensure_index(ASKS_COLLECTION, ["ask_id"], unique=True)
            store.ensure_index(ASKS_COLLECTION, ["state", "asked_at"])
            self._indexed = store
        return store

    def ask(self, message: dict, *, instance_id: Optional[str], run_id: Optional[str], task_id: Optional[str],
            asked_by: str, asked_by_tenant: str, asked_by_kind: str) -> dict[str, Any]:
        """Store an A2A ``message`` as a new working ask of ``instance_id`` (None for an ask not made for one), in
        the message's context or a new one, and return its record."""
        ask_id = uuid.uuid4().hex
        context_id = message.get("contextId") or uuid.uuid4().hex
        doc = {
            "ask_id": ask_id, "context_id": context_id, "instance_id": instance_id, "run_id": run_id,
            "task_id": task_id, "message": {**message, "kind": "message", "contextId": context_id, "taskId": ask_id},
            "text": text_of(message.get("parts") or []), "state": WORKING, "asked_at": _now(), "asked_by": asked_by,
            "asked_by_tenant": asked_by_tenant, "asked_by_kind": asked_by_kind,
        }
        self._doc_store.insert(ASKS_COLLECTION, doc)
        return doc

    def get(self, ask_id: str) -> Optional[dict[str, Any]]:
        return self._doc_store.find_one(ASKS_COLLECTION, Filter.of(ask_id=ask_id))

    def waiting(self, instance_id: Optional[str] = None) -> list[dict[str, Any]]:
        """The asks still working, of ``instance_id`` when given, newest first."""
        filt = Filter.of(state=WORKING)
        if instance_id is not None:
            filt = filt.where("instance_id", Eq(instance_id))
        return self._doc_store.query(ASKS_COLLECTION, filt, sort=Sort.by("asked_at", descending=True))

    def reply(self, ask_id: str, parts: list[dict], *, answered_by: str, answered_by_tenant: str,
              answered_by_kind: str) -> ReplyResult:
        """Complete a working ask with ``parts`` as the person's reply. Of replies racing on one ask, the store's
        conditional update takes exactly one."""
        record = self.get(ask_id)
        if record is None or record["state"] != WORKING:
            return self._settled(record)
        reply = {"kind": "message", "role": "agent", "messageId": uuid.uuid4().hex, "parts": parts,
                 "contextId": record["context_id"], "taskId": ask_id}
        fields = {"state": COMPLETED, "reply": reply, "answered_by": answered_by,
                  "answered_by_tenant": answered_by_tenant, "answered_by_kind": answered_by_kind,
                  "answered_at": _now()}
        if self._doc_store.update(ASKS_COLLECTION, Filter.of(ask_id=ask_id).where("state", Eq(WORKING)),
                                  UpdateSpec(set=fields)):
            return ReplyResult(ReplyOutcome.ANSWERED, self.get(ask_id))
        return self._settled(self.get(ask_id))

    @staticmethod
    def _settled(record: Optional[dict]) -> ReplyResult:
        if record is not None and record["state"] == COMPLETED:
            return ReplyResult(ReplyOutcome.ALREADY_ANSWERED, record)
        return ReplyResult(ReplyOutcome.NOT_WAITING, record)

    def cancel(self, ask_id: str) -> Optional[dict[str, Any]]:
        """Cancel a working ask, as its asker stopped waiting; the record as it stands after, None for no ask. An
        answered ask stays answered."""
        self._doc_store.update(ASKS_COLLECTION, Filter.of(ask_id=ask_id).where("state", Eq(WORKING)),
                               UpdateSpec(set={"state": CANCELED, "canceled_at": _now()}))
        return self.get(ask_id)


_store: Optional[AskStore] = None


def get_ask_store() -> AskStore:
    global _store
    if _store is None:
        _store = AskStore()
    return _store
