"""Wait for a review and publish its decision to downstream steps.

A local run polls until the stored deadline. A runner that saves waits releases its worker and
sandboxes, so collect files before the review and load the edits into a new sandbox afterwards.
A resume reads the original decision. A rollback starts a new round.
"""

from __future__ import annotations

import asyncio
import json
import logging
from datetime import datetime, timezone
from typing import Any, ClassVar, Optional
from urllib.parse import quote

import jsonschema

from agent_env.task_step import review_store
from agent_env.task_step.context import ATTEMPT_EPOCH, REVIEW_DECISIONS_KEY, SUSPEND_ON_WAIT_KEY, TaskStepContext
from agent_env.task_step.review_store import ABORT, CANCELED, CONTINUE, DEFAULT_VERDICTS, TIMED_OUT, deadline_of
from agent_env.task_step.suspend import StepSuspended
from agent_env.task_step.task_step import TaskStep, TaskStepDependency

logger = logging.getLogger(__name__)

DEFAULT_TIMEOUT_SECONDS = 10800  # 3h
DEFAULT_POLL_INTERVAL_SECONDS = 5
_UPSTREAM_RESPONSE_MAX_CHARS = 4000
_UPSTREAM_STRUCTURED_MAX_CHARS = 16000
# What a review's decision entry on the context carries from the review store's record, when the record holds it.
_DECISION_FIELDS = ("verdict", "comment", "values", "edits", "edits_universe", "decision_id", "via", "decided_at",
                    "decision_view")


class ReviewGateBypassError(ValueError):
    """A supplied starting point would skip a required decision."""


def decision_metadata(record: dict) -> dict:
    return {"decision": record["state"], "decided_by": record.get("decided_by"),
            **{key: record[key] for key in _DECISION_FIELDS if record.get(key) is not None}}


def review_url(instance_id: str, step_id: str) -> str:
    return f"/reviews/{quote(instance_id, safe='')}/{quote(step_id, safe='')}"


class ReviewAbortedError(RuntimeError):
    """Raised when an operator chooses not to continue past a review."""


def _bound_structured(value: Any) -> Any:
    """Return `value` as-is when small, else a truncated preview so a huge output can't bloat the polled review doc."""
    try:
        serialized = json.dumps(value, default=str)
    except (TypeError, ValueError):
        serialized = str(value)
    if len(serialized) <= _UPSTREAM_STRUCTURED_MAX_CHARS:
        return value
    return {
        "_truncated": True,
        "note": "output truncated for review; full output in the trajectory",
        "preview": serialized[:_UPSTREAM_STRUCTURED_MAX_CHARS],
    }


class ReviewTaskStep(TaskStep):
    """A review. Its optional fields say what it asks and of whom: ``instructions`` for the reviewer, the ``verdicts``
    a decision chooses from (``approve``, ``revise`` and ``reject`` unless set; ``reject`` aborts, every other
    continues), a ``form_schema`` (JSON Schema) the decision's form values must pass, the ``view`` that draws it,
    ``editable`` paths offered for inline edits, and
    ``assigned_reviewers`` and ``assigned_groups``, the identities and groups that may decide it, when either is set;
    with neither, anyone who may see the run may. A review with none of them is stored and runs as it always has."""

    type: ClassVar[str] = "review"
    entity_refs = ()

    def __init__(
        self,
        id: str,
        version: Optional[int],
        label: Optional[str] = None,
        timeout_seconds: int = DEFAULT_TIMEOUT_SECONDS,
        poll_interval_seconds: int = DEFAULT_POLL_INTERVAL_SECONDS,
        depends_on: Optional[list[TaskStepDependency]] = None,
        fail_task_on_error: bool = True,
        *,
        instructions: Optional[str] = None,
        verdicts: Optional[list[str]] = None,
        form_schema: Optional[dict[str, Any]] = None,
        view: Optional[str] = None,
        editable: Optional[list[str]] = None,
        assigned_reviewers: Optional[list[str]] = None,
        assigned_groups: Optional[list[str]] = None,
    ):
        super().__init__(id, version, depends_on=depends_on, fail_task_on_error=fail_task_on_error)
        self.label = label
        self.timeout_seconds = timeout_seconds
        self.poll_interval_seconds = poll_interval_seconds
        self.instructions = instructions
        self.verdicts = list(DEFAULT_VERDICTS) if verdicts is None else list(verdicts)
        self.form_schema = form_schema
        self.view = view
        self.editable = list(editable or [])
        self.assigned_reviewers = list(assigned_reviewers or [])
        self.assigned_groups = list(assigned_groups or [])

    def _asks(self) -> dict[str, Any]:
        """The optional fields that are set, as stored: a review with none of them is stored as it was before them."""
        asks = {"instructions": self.instructions,
                "verdicts": self.verdicts if self.verdicts != list(DEFAULT_VERDICTS) else None,
                "form_schema": self.form_schema, "view": self.view, "editable": self.editable or None,
                "assigned_reviewers": self.assigned_reviewers or None, "assigned_groups": self.assigned_groups or None}
        return {key: value for key, value in asks.items() if value is not None}

    def to_dict(self) -> dict:
        base = super().to_dict()
        base["label"] = self.label
        base["timeout_seconds"] = self.timeout_seconds
        base["poll_interval_seconds"] = self.poll_interval_seconds
        base.update(self._asks())
        return base

    @classmethod
    def from_dict(cls, data: dict) -> ReviewTaskStep:
        return cls(
            **cls._base_from_dict(data),
            label=data.get("label"),
            timeout_seconds=data.get("timeout_seconds", DEFAULT_TIMEOUT_SECONDS),
            poll_interval_seconds=data.get("poll_interval_seconds", DEFAULT_POLL_INTERVAL_SECONDS),
            instructions=data.get("instructions"),
            verdicts=data.get("verdicts"),
            form_schema=data.get("form_schema"),
            view=data.get("view"),
            editable=data.get("editable"),
            assigned_reviewers=data.get("assigned_reviewers"),
            assigned_groups=data.get("assigned_groups"),
        )

    def config_problems(self) -> list[str]:
        problems = []
        if not self.verdicts or not all(isinstance(v, str) and v for v in self.verdicts) \
                or len(set(self.verdicts)) != len(self.verdicts):
            problems.append(f"review '{self.id}': verdicts must be distinct non-empty names, got {self.verdicts!r}")
        if self.form_schema is not None:
            try:
                jsonschema.validators.validator_for(self.form_schema).check_schema(self.form_schema)
            except jsonschema.SchemaError as e:
                problems.append(f"review '{self.id}': form_schema is not a valid JSON Schema: {e.message}")
        for path in self.editable:
            if not isinstance(path, str) or not path.strip() or path.startswith("/") or ".." in path:
                problems.append(f"review '{self.id}': editable must contain relative file paths, got {path!r}")
        for name in ("assigned_reviewers", "assigned_groups"):
            if not all(isinstance(v, str) and v for v in getattr(self, name)):
                problems.append(f"review '{self.id}': {name} must be non-empty ids, got {getattr(self, name)!r}")
        return problems

    def skip_refusal(self, instance_id: Optional[str]) -> Optional[str]:
        """A run starts past a review only when the review store holds a ``continue`` decision for it on that
        instance, never on the word of a context its caller supplies."""
        if instance_id is None:
            return f"review '{self.id}' has no decision on a new run"
        record = review_store.get_review_store().get(instance_id, self.id) or {}
        if record.get("state") != CONTINUE:
            return (f"the review store holds no '{CONTINUE}' decision for review '{self.id}' of instance "
                    f"{instance_id} (it is {record.get('state') or 'missing'})")
        return None

    def _upstream_summary(self, context: TaskStepContext) -> dict[str, Any]:
        """Most recent prior step's output for the operator to review — structured verdict if present, else trimmed text. Bounded (polled by the UI)."""
        for response in reversed(context.prompt_responses):
            if response.structured_output is not None:
                return {
                    "step_id": response.step_id,
                    "structured_output": _bound_structured(response.structured_output),
                }
        if context.prompt_responses:
            last = context.prompt_responses[-1]
            return {"step_id": last.step_id, "response": (last.response or "")[:_UPSTREAM_RESPONSE_MAX_CHARS]}
        return {}

    async def execute(self, context: TaskStepContext) -> TaskStepContext:
        if not context.instance_id:
            raise RuntimeError("review: context has no instance_id — cannot register a decision")
        store = self._register_awaiting(context)
        record = await self._await_decision(store, context)
        return self._apply_decision(context, record)

    def _register_awaiting(self, context: TaskStepContext):
        store = review_store.get_review_store()
        store.put_awaiting(
            context.instance_id, self.id, label=self.label, upstream=self._upstream_summary(context),
            attempt_epoch=ATTEMPT_EPOCH.get(), timeout_seconds=self.timeout_seconds,
            run_id=context.metadata.get("workflow_id"), **self._asks(),
        )
        logger.info(f"review '{self.id}' awaiting operator decision (timeout={self.timeout_seconds}s)")
        return store

    async def _await_decision(self, store, context: TaskStepContext) -> dict:
        """Read the review until decided (return the record) or past its deadline (raise TimeoutError). Undecided on
        the first read, it asks the runner to save the run, which ends the step here when the runner will; otherwise
        it polls."""
        loop = asyncio.get_running_loop()
        # A record that stores no deadline is held to this process's clock (wall-clock, so a non-positive interval
        # can't spin forever).
        local_deadline = loop.time() + self.timeout_seconds
        interval = self.poll_interval_seconds if self.poll_interval_seconds > 0 else DEFAULT_POLL_INTERVAL_SECONDS
        while True:
            context.heartbeat()
            record = store.get(context.instance_id, self.id) or {}
            state = record.get("state")
            if state in (CONTINUE, ABORT):
                return record
            if state in (CANCELED, "cancelled"):
                raise ReviewAbortedError(f"review '{self.id}' was canceled before anyone decided")
            deadline = deadline_of(record)
            remaining = ((deadline - datetime.now(timezone.utc)).total_seconds() if deadline is not None
                         else local_deadline - loop.time())
            if state == TIMED_OUT or remaining <= 0:
                if deadline is not None:
                    store.mark_timed_out(context.instance_id, self.id)
                raise TimeoutError(
                    f"review '{self.id}' timed out after {self.timeout_seconds}s awaiting a decision"
                )
            if context.metadata.get(SUSPEND_ON_WAIT_KEY):
                raise StepSuspended(self.id, "review", f"{context.instance_id}:{self.id}", {
                    "label": record.get("label"), "summary": record.get("upstream") or {},
                    "since": record.get("awaiting_at"), "deadline": record.get("deadline"),
                    "timeout_seconds": record.get("timeout_seconds", self.timeout_seconds),
                    "assigned_reviewers": record.get("assigned_reviewers") or [],
                    "assigned_groups": record.get("assigned_groups") or [],
                    "verdicts": review_store.verdicts_of(record), "view": record.get("view"),
                    "review_url": review_url(context.instance_id, self.id),
                })
            try:
                await asyncio.sleep(min(interval, remaining))
            except asyncio.CancelledError:
                # The run was cancelled while this process waited: nothing will read a decision now.
                if deadline is not None:
                    store.cancel_awaiting(context.instance_id, self.id)
                raise

    def _apply_decision(self, context: TaskStepContext, record: dict) -> TaskStepContext:
        decided_by = record.get("decided_by")
        context.metadata.setdefault(REVIEW_DECISIONS_KEY, {})[self.id] = decision_metadata(record)
        if record.get("state") == CONTINUE:
            logger.info(f"review '{self.id}': operator chose continue")
            return context
        logger.info(f"review '{self.id}': operator chose abort")
        raise ReviewAbortedError(
            f"review '{self.id}' aborted by operator" + (f" ({decided_by})" if decided_by else "")
        )
