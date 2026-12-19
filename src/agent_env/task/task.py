"""Base Task model for AgentEnv."""

from __future__ import annotations

import asyncio
import copy
import dataclasses
import inspect
import itertools
import logging
import re
import time
import uuid
from dataclasses import dataclass
from datetime import datetime, timezone
from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING, Callable, ClassVar, Optional

from agentenv_protocol import client as protocol_v1

from agent_env.config import run_env_ids
from agent_env.entity.pins import run_pins
from agent_env.plugins import _registration
from agent_env.plugins._requirements import unmet_problems
from agent_env.store.document_store import UnknownDocumentTypeError
from agent_env.store.routing import run_scope
from agent_env.task_step import review_store
from agent_env.task_step.preflight import pinned
from agent_env.task_step.suspend import StepSuspended
from agent_env.task_step.task_steps.review import (
    ReviewAbortedError, ReviewGateBypassError, ReviewTaskStep, decision_metadata,
)
from agent_env.task.outcome import FailedStep
from agent_env.task.result import record_cancelled_run, record_run_end
from agent_env.task.run_lock import run_recorded, step_dispatched, step_ended
from agent_env.task.store import find_task_instance
from agent_env.task.teardown import TORN_DOWN_KEY, env_record_ids, tear_down_rolled_back
from agent_env.task.usage.ledger import entries_of
from agent_env.task.usage.running import running_usage
from agent_env.task_step.context import (
    ATTEMPT_EPOCH,
    ENTITY_IDS_KEY,
    REVIEW_DECISIONS_KEY,
    TaskStepContext,
    VerifierNotPassingError,
    regraft_redacted_keys,
)
from agent_env.task_step.context_ops import ContextUpdateOps, build_context_update_ops
from agent_env.task_step.task_step import RetryConfig, TaskStep, attach_base_fields
from agent_env.task_step.templates import TemplateError, declared_strings, seed_template, step_problems
from agent_env.task_step.usage import STEP_USAGE_KEY

if TYPE_CHECKING:
    from agent_env.task.store import TaskInstance, TaskQuery


logger = logging.getLogger(__name__)


def _sandbox_ids(key: str, record: dict) -> list[tuple[Optional[str], Optional[str], str]]:
    if key == "deployed_envs":
        return env_record_ids(record.get("sandbox_id"), record.get("sandbox_ids"))
    return [(None, None, record["sandbox_id"])] if record.get("sandbox_id") else []


def _rolled_back_sandboxes(before: dict, after: dict, live: dict) -> dict:
    """The sandbox coordinates of every sandbox that a deployed env / agent / sandbox in the stored
    context ``before`` an undo names and no record ``after`` it names, shaped like the context's own
    slices so the executor's cleanup can scan the marker exactly as it scans a context. The ``live``
    context the undo's rebuild replaces counts as ``before`` too. The undo is what removes these
    from the live and persisted context, so without this record an orphaned sandbox from the failed
    attempt is discoverable nowhere.
    """
    slices = ("deployed_envs", "deployed_agents", "deployed_sandboxes")
    kept = {i for key in slices for e in after.get(key) or [] for _, _, i in _sandbox_ids(key, e)}

    def gone(key: str) -> list[tuple[dict, list]]:
        named, found = set(kept), []
        for e in [*(before.get(key) or []), *(live.get(key) or [])]:
            if fresh := [entry for entry in _sandbox_ids(key, e) if entry[2] not in named]:
                named.update(i for _, _, i in fresh)
                found.append((e, fresh))
        return found

    def env(e: dict, fresh: list) -> dict:
        record = {"sandbox_id": None, "sandbox_type": e.get("sandbox_type"), "sandbox_ids": {}}
        for key, service, i in fresh:
            if key is None:
                record["sandbox_id"] = i
            elif service is None:
                record["sandbox_ids"][key] = i
            else:
                record["sandbox_ids"].setdefault(key, {})[service] = i
        return record

    return {
        "deployed_envs": [env(e, fresh) for e, fresh in gone("deployed_envs")],
        "deployed_agents": [
            {"sandbox_id": a["sandbox_id"], "sandbox_type": a.get("sandbox_type")} for a, _ in gone("deployed_agents")
        ],
        "deployed_sandboxes": [
            {"sandbox_id": x["sandbox_id"], "sandbox_type": x.get("sandbox_type")} for x, _ in gone("deployed_sandboxes")
        ],
    }


def _rebuild_context(context: TaskStepContext, stored: dict) -> None:
    """Replace ``context``'s fields in place from the context the store rebuilt. In place,
    because the scheduler and every step hold this object. The stored document never holds
    secrets (``_REDACTED_KEYS``), so they are grafted back from the live context first."""
    stored = copy.deepcopy(stored)
    regraft_redacted_keys({"metadata": context.metadata}, stored)
    rebuilt = TaskStepContext.from_dict(stored)
    for f in dataclasses.fields(TaskStepContext):
        setattr(context, f.name, getattr(rebuilt, f.name))


def _overlapping_survivors(
    rollback_ids: set[str], completed_ids: set[str], windows: dict[str, tuple[int, int]],
) -> list[str]:
    """Completed steps outside the span whose execution window overlapped a span member's.

    Until per-step isolation lands, a step's journaled diff is taken against the
    shared in-memory context, so a step that ran while a span member ran may have journaled
    the member's writes; replaying it would rebuild the span's world dirty. Windows are
    (dispatch tick, end tick); a step never dispatched has none and cannot overlap.
    """
    members = [windows[x] for x in rollback_ids if x in windows]
    return sorted(
        s for s in completed_ids - rollback_ids
        if s in windows and any(windows[s][0] < end and start < windows[s][1] for start, end in members)
    )


def _own_retry(step: "TaskStep") -> Optional[RetryConfig]:
    """The ``retry_config`` a task gave ``step``, not a type default a task put on it."""
    retry_config = getattr(step, "retry_config", None)
    return retry_config if retry_config is not None and not retry_config.implied else None


def substitute_seed_in_steps(steps: list["TaskStep"], seed: dict) -> list["TaskStep"]:
    """Round-trip each step through its own to_dict/from_dict with ``<key>``
    seed placeholders replaced in every string leaf, in one left-to-right pass
    so substituted text is never re-scanned. Returns a NEW list, never mutating
    the input. Used by Task.run(); a retry re-dispatches the same substituted
    step objects, so it executes exactly what the original run executed.

    In a field a step declares for templates, a seed value is data: it arrives as given and never forms a reference
    (``seed_template``), and a placeholder inside a reference raises ``TemplateError``."""
    if not seed:
        return list(steps)
    placeholders = re.compile("|".join(re.escape(f"<{key}>") for key in seed))
    seeded_in_place: set[tuple[int, object]] = set()

    def _sub(value):
        if isinstance(value, str):
            return placeholders.sub(lambda match: str(seed[match.group(0)[1:-1]]), value)
        if isinstance(value, list):
            return [x if (id(value), i) in seeded_in_place else _sub(x) for i, x in enumerate(value)]
        if isinstance(value, dict):
            return {k: v if (id(value), k) in seeded_in_place else _sub(v) for k, v in value.items()}
        return value

    out: list["TaskStep"] = []
    for step in steps:
        data = copy.deepcopy(step.to_dict())
        seeded_in_place.clear()
        for where, _kind, holder, key in list(declared_strings(type(step), data)):
            holder[key] = seed_template(step, where, holder[key], placeholders, seed)
            seeded_in_place.add((id(holder), key))
        data = _sub(data)
        seeded = attach_base_fields(type(step).from_dict(data), data)
        if (keep := getattr(seeded, "seeded_from", None)) is not None:  # a step that keeps something as written
            keep(step)
        out.append(seeded)
    return out


def _dependency_ids(steps: list["TaskStep"]) -> dict[str, set[str]]:
    """Direct dependency ids per step; depends_on None = all prior (scheduler semantics)."""
    deps: dict[str, set[str]] = {}
    for i, step in enumerate(steps):
        if step.depends_on is None:
            deps[step.id] = {prior.id for prior in steps[:i]}
        else:
            deps[step.id] = {d.task_step_id for d in step.depends_on}
    return deps


def _verify_review_gates(
    steps: list[TaskStep], active_ids: set[str], completed_ids: set[str], instance_id: str | None,
) -> dict[str, dict]:
    """Walk dependencies backwards. Only a stored decision can satisfy a skipped review."""
    verified = {}
    if not completed_ids:
        return verified
    needed = set(active_ids)
    all_prior = False
    for step in reversed(steps):
        if not all_prior and step.id not in needed:
            continue
        if step.id in completed_ids and isinstance(step, ReviewTaskStep):
            record = review_store.get_review_store().get(instance_id, step.id) if instance_id else None
            if not record or record["state"] != review_store.CONTINUE:
                raise ReviewGateBypassError(f"Cannot skip review '{step.id}' without a decision to proceed")
            verified[step.id] = decision_metadata(record)
        if step.depends_on is None:
            all_prior = True
        elif not all_prior:
            needed.update(dep.task_step_id for dep in step.depends_on)
    return verified


def _ancestor_ids(step_id: str, deps: dict[str, set[str]]) -> set[str]:
    """Transitive dependency ancestry of ``step_id`` under ``deps``."""
    seen: set[str] = set()
    frontier = list(deps.get(step_id, ()))
    while frontier:
        current = frontier.pop()
        if current in seen:
            continue
        seen.add(current)
        frontier.extend(deps.get(current, ()))
    return seen


def _dependents_closure(root: str, dependents: dict[str, list[str]]) -> set[str]:
    """``root`` plus every step that transitively depends on it.

    The rollback span: rebuilding the world from ``root`` invalidates everything
    built on top of it, not just the failed step's own ancestry. A step that
    depends on a span member but is not an ancestor of the failed step would
    otherwise be left in ``completed`` while its inputs are torn down, so the
    retry would run against a half-built world.
    """
    seen: set[str] = {root}
    frontier = [root]
    while frontier:
        current = frontier.pop()
        for nxt in dependents.get(current, ()):
            if nxt not in seen:
                seen.add(nxt)
                frontier.append(nxt)
    return seen


async def _roll_back_span(
    context: TaskStepContext,
    instance_id: str | None,
    steps: list["TaskStep"],
    dependents: dict[str, list[str]],
    failed_id: str,
    resume_from: str,
    cancelled_ids: set[str],
    attempt: int,
    windows: dict[str, tuple[int, int]],
    completed_ids: set[str],
    log_prefix: str,
    state: _SchedulerState,
    error: BaseException | None = None,
) -> set[str] | None:
    """Roll back a failed span so the scheduler can re-dispatch it on a clean world.

    The span is ``resume_from`` plus everything that transitively depends on it (the world is
    rebuilt from there, so every step built on top re-runs; the failed step is in that closure
    by ``_validate_dag``'s ancestry check), plus any sibling cancelled mid-execute (it may
    hold partial writes). Returns the rolled-back step ids, with ``state.epoch`` moved to the epoch to
    dispatch under, or None to abort: the task then fails with the original error and the live context
    untouched.

    The rollback is the store's ``undo_steps``: it replays the surviving steps' journaled
    diffs over the run's seed in one CAS, so everything the span wrote goes, whatever it was
    (typed entries, custom metadata, an overwritten scalar), with no per-producer bookkeeping.
    The scheduler's own record rides in the same CAS: the recovered failures flagged
    ``retried`` (kept in ``failed_steps`` as audit, but a consumer reading that list must not
    report a recovered run as failed), a ``retry_resets`` marker naming the span and the
    sandboxes the undo stripped, and the sandboxes the live context has torn down, so none is lost
    when its own write failed. The live context is then rebuilt from the returned document, and
    the sandboxes the marker names are terminated before the span runs again
    (``tear_down_rolled_back``), the wait bounded; one that fails is left to the run's teardown.

    Abort cases: no task-instance record (nothing to undo through); the store refuses (a run
    that predates the journal, or a surviving step with no entry); the write fails; or a
    surviving step ran concurrently with a span member, whose diff may carry the span's writes
    (``_overlapping_survivors``). The write is shielded from cancellation and, once landed,
    the live context is always brought in line with it.
    """
    from agent_env.task import store as _store

    span_ids = _dependents_closure(resume_from, dependents)
    span_order = [s.id for s in steps if s.id in span_ids]
    rollback_ids = span_ids | cancelled_ids
    logger.warning(
        "%sStep %s failed%s; rolling back span %s and re-dispatching from %s (attempt %d).",
        # The error's type alone: some steps put a response body in their messages, which the run record keeps.
        log_prefix, failed_id, f" ({type(error).__name__})" if error is not None else "", span_order,
        resume_from, attempt,
    )
    if not instance_id:
        logger.error(
            "%sCannot retry step %s: this run has no task-instance record to roll back "
            "through; failing with the original error.", log_prefix, failed_id,
        )
        return None
    overlapping = _overlapping_survivors(rollback_ids, completed_ids, windows)
    if overlapping:
        logger.error(
            "%sCannot retry step %s: steps %s completed while the span was executing, so "
            "their journaled diffs may include the span's writes (exact per-step diffs need "
            "per-step isolation, which is not yet implemented); failing with the original error.",
            log_prefix, failed_id, overlapping,
        )
        return None

    failed_steps = copy.deepcopy(context.metadata.get("failed_steps", []))
    for f in failed_steps:
        # A caller-seeded context may carry a legacy non-dict entry; leave it alone.
        if isinstance(f, dict) and f.get("step_id") in rollback_ids:
            f["retried"] = True
    resets = copy.deepcopy(context.metadata.get("retry_resets", []))
    marker = {
        "attempt": attempt,
        "step_id": failed_id,
        "retry_from_step_id": resume_from,
        "replayed": span_order,
        "at_utc": datetime.now(timezone.utc).isoformat(),
    }

    live = context.to_dict()

    def _audit(before: dict, after: dict) -> ContextUpdateOps:
        # Runs inside the store's CAS with the context as stored and as replayed.
        entry = {**marker, "rolled_back_sandboxes": _rolled_back_sandboxes(before, after, live)}
        torn_down = [*(after.get("metadata") or {}).get(TORN_DOWN_KEY, []), *live["metadata"].get(TORN_DOWN_KEY, [])]
        return ContextUpdateOps(sets={
            "context.metadata.failed_steps": failed_steps,
            "context.metadata.retry_resets": resets + [entry],
            **({f"context.metadata.{TORN_DOWN_KEY}": list(dict.fromkeys(torn_down))} if torn_down else {}),
        })

    persist = asyncio.ensure_future(_store.undo_steps(
        instance_id, rollback_ids, extra_ops=_audit, bump_epoch=True, attempt_epoch=state.epoch,
        usage=entries_of(context.metadata.get(STEP_USAGE_KEY), rollback_ids),
    ))
    try:
        doc = await asyncio.shield(persist)
    except asyncio.CancelledError:
        # The write runs in a thread and lands regardless; wait for it so the live
        # context matches the stored record before the cancellation unwinds.
        landed = (await asyncio.gather(persist, return_exceptions=True))[0]
        if isinstance(landed, dict):
            _rebuild_context(context, landed["context"])
            state.epoch = landed.get("attempt_epoch", 0)
        raise
    except ValueError as refusal:
        logger.error(
            "%sCannot retry step %s: %s; failing with the original error.",
            log_prefix, failed_id, refusal,
        )
        return None
    if doc is None:
        logger.error(
            "%sSpan rollback for step %s could not be persisted (instance_id=%s); "
            "failing the task instead of retrying on an inconsistent record.",
            log_prefix, failed_id, instance_id,
        )
        return None
    _rebuild_context(context, doc["context"])
    state.epoch = doc.get("attempt_epoch", 0)
    await tear_down_rolled_back(context)
    return rollback_ids


@dataclass
class _SchedulerState:
    """Initial state the DAG scheduler needs to drive execution.

    - `dependencies[step_id]`: steps `step_id` waits on; a retry's rearm recounts `pending` from it.
    - `dependents[step_id]`: steps released when `step_id` completes.
    - `pending[step_id]`: count of deps that still need to complete before `step_id` runs.
    - `completed`: steps skipped by position or already finished on the instance.
    - `ready`: steps whose deps are all satisfied and can launch immediately.
    - `epoch`: the attempt epoch steps dispatch under; registration and each rollback set it.
    """
    step_by_id: dict[str, "TaskStep"]
    dependencies: dict[str, set[str]]
    dependents: dict[str, list[str]]
    pending: dict[str, int]
    completed: set[str]
    ready: list["TaskStep"]
    epoch: int = 0
    review_epochs: dict[str, int] = dataclasses.field(default_factory=dict)

    def rearm(self) -> None:
        """Recompute readiness in task order. A skipped step still waits for its ancestors."""
        satisfied: set[str] = set()
        self.ready.clear()
        for step_id, deps in self.dependencies.items():
            self.pending[step_id] = len(deps - satisfied)
            if self.pending[step_id] == 0:
                if step_id in self.completed:
                    satisfied.add(step_id)
                else:
                    self.ready.append(self.step_by_id[step_id])

    def complete(self, step_id: str) -> None:
        """Release dependents through any skipped steps whose last dependency just finished."""
        self.completed.add(step_id)
        released = [step_id]
        while released:
            for dependent in self.dependents[released.pop()]:
                self.pending[dependent] -= 1
                if self.pending[dependent] == 0:
                    if dependent in self.completed:
                        released.append(dependent)
                    else:
                        self.ready.append(self.step_by_id[dependent])


class UnknownStepTypeError(UnknownDocumentTypeError):
    """A stored task naming a step type nothing here registers; ``requirements`` are the ones it records
    (``Task.requires``) that aren't met here, which the message names with the command that installs them."""

    def __init__(self, message: str, requirements: Sequence[str] = ()):
        super().__init__(message)
        self.requirements = tuple(requirements)


class Task:
    """A task is an ordered sequence of task steps.

    Steps are stored inline and executed by run() according to the DAG
    encoded in each step's depends_on. Independent steps run concurrently.
    ``requires`` names the plugin packages its steps and what they reference use, as pip requirements, which a
    registration records (``agent-env bundle register``); None when nothing recorded it.
    ``entity_ids`` maps each id a bundle rewrote in the task's steps, as the task names it, to the id the bundle gave
    it; ``run`` puts it in ``context.metadata`` for ``run_entity_id``. None for a task stored as written.
    ``headline_verifiers`` names, by step id, the grades that are the task's reward: one is the reward and the run's
    pass or fail, several a multi-reward over them; None, or empty, its only grade that can be a reward, else a
    multi-reward over every grade (``agent_env.eval.headline``).
    """

    type: ClassVar[str] = "task"

    def __init__(
        self,
        id: str,
        version: Optional[int],
        steps: list[TaskStep] | None = None,
        requires: Sequence[str] | None = None,
        entity_ids: Mapping[str, str] | None = None,
        headline_verifiers: Sequence[str] | None = None,
        *,
        implied_retries: bool = True,
    ):
        self.id = id
        self.version = version
        # False for a run that takes no step type's default retry (``retry_config_of``), as an episode's copy, whose
        # steps a rollback could replay an outside player's turn in.
        self.implied_retries = implied_retries
        self.steps: list[TaskStep] = steps or []
        self.requires: list[str] | None = list(requires) if requires is not None else None
        self.entity_ids: dict[str, str] | None = dict(entity_ids) if entity_ids else None
        self.headline_verifiers: list[str] | None = list(headline_verifiers) if headline_verifiers else None
        self._validate_dag(self.steps)
        self._validate_pairings(self.steps)
        self._validate_headlines(self.headline_verifiers, self.steps)
        # Each step's type default, by step id: this task's own, so steps it shares with another task are never changed.
        self._implied: dict[str, RetryConfig] = self._implied_retry_configs(self.steps) if implied_retries else {}

    def retry_config_of(self, step: TaskStep) -> Optional[RetryConfig]:
        """The retry this task runs ``step`` with: its own ``retry_config``, else its type's default unless this task
        takes none (``implied_retries``). A seeded run works its defaults out from its seeded steps."""
        return _own_retry(step) or self._implied.get(step.id)

    def _run_implied_retries(self, steps: list[TaskStep]) -> dict[str, RetryConfig]:
        """The defaults a run of ``steps`` takes: this task's own, or, for a run whose seed rebuilt its steps (ids and
        resume points with their placeholders filled in), those the seeded steps imply. Kept per run, never on the task,
        so concurrent runs with different seeds don't share them."""
        if steps is self.steps or not self.implied_retries:
            return self._implied
        return self._implied_retry_configs(steps)

    @staticmethod
    def _implied_retry_configs(steps: list[TaskStep]) -> dict[str, RetryConfig]:
        """For each step the task left without a ``retry_config``, the one its type implies
        (``TaskStep.default_retry_config``), when its rollback covers everything the step depends on: each of the step's
        ancestors comes before the step it resumes from or after it, none beside it, which a rollback would leave as the
        failed attempt left it. A step built without TaskStep, as some tests build one, has none."""
        deps: dict[str, set[str]] | None = None  # built only for a task with such a step: it costs a pass per step
        implied_by_id: dict[str, RetryConfig] = {}
        for step in steps:
            current = getattr(step, "retry_config", None)
            if (current is not None and not current.implied) or not hasattr(step, "default_retry_config"):
                continue
            deps = deps if deps is not None else _dependency_ids(steps)
            ancestors = _ancestor_ids(step.id, deps)
            implied = step.default_retry_config([s for s in steps if s.id in ancestors])
            if implied is None:
                continue
            start = implied.retry_from_step_id
            before = _ancestor_ids(start, deps)
            if beside := [a for a in ancestors - before - {start} if start not in _ancestor_ids(a, deps)]:
                logger.info("%s: no default retry from %s, which doesn't redo %s; give it a retry_config",
                            step.id, start, ", ".join(sorted(beside)))
                continue
            implied_by_id[step.id] = implied
        return implied_by_id

    @staticmethod
    def _validate_headlines(headlines: list[str] | None, steps: list[TaskStep]) -> None:
        """Refuse a headline that isn't a step id of this task, or that is named twice. Whether the step it names is a
        verifier is the task lint's to say."""
        if headlines is None:
            return
        ids = {step.id for step in steps}
        unknown = [h for h in headlines if not isinstance(h, str) or h not in ids]
        if unknown:
            raise ValueError(f"headline_verifiers names no step in this task: {unknown!r} (its steps: {sorted(ids)})")
        if len(set(headlines)) != len(headlines):
            twice = sorted({h for h in headlines if headlines.count(h) > 1})
            raise ValueError(f"headline_verifiers names {twice!r} more than once")

    @staticmethod
    def _validate_pairings(steps: list[TaskStep]) -> None:
        """Refuse steps that don't go together (``TaskStep.task_problems``), such as a verifier on a prompt it can't
        grade. A step built without TaskStep, as some tests build one, has none."""
        problems = []
        for step in steps:
            if (check := getattr(step, "task_problems", None)) is not None:
                problems.extend(check(steps))
        if problems:
            raise ValueError("; ".join(problems))

    @classmethod
    def _validate_dag(cls, steps: list[TaskStep]) -> None:
        ids = {s.id for s in steps} if any(s.depends_on is not None for s in steps) else set()
        seen: set[str] = set()
        for i, step in enumerate(steps):
            if step.id in seen:
                raise ValueError(
                    f"Duplicate step id '{step.id}' at position {i}; step ids must be unique within a task"
                )
            seen.add(step.id)
            retry_config = getattr(step, "retry_config", None)
            if retry_config is not None and retry_config.retry_from_step_id != step.id:
                # Trust the task author's resume point, but catch an obviously
                # invalid one at creation: it must be the step itself (re-run just
                # this step) or an earlier dependency ancestor. We do not judge
                # which spanned steps are replay-safe.
                ancestors = _ancestor_ids(step.id, _dependency_ids(steps[: i + 1]))
                if retry_config.retry_from_step_id not in ancestors:
                    raise ValueError(
                        f"Step '{step.id}' at position {i} declares retry_config.retry_from_step_id "
                        f"'{retry_config.retry_from_step_id}' which is not in the step's dependency "
                        f"ancestry (ancestor ids: {sorted(ancestors)})"
                    )
            if step.depends_on is None:
                continue
            prior = {s.id for s in steps[:i]}
            for dep in step.depends_on:
                if dep.task_step_id in prior:
                    continue
                why = ("doesn't come before it (forward refs are not allowed: a step depends only on the steps "
                       "before it)" if dep.task_step_id in ids else
                       f"names no step in this task (steps before it: {sorted(prior)})")
                raise ValueError(f"Step '{step.id}' at position {i} declares depends_on '{dep.task_step_id}', which {why}")

    def preflight(self) -> list[str]:
        """Every step's resolvable-config problems, in step order; empty when fine.

        Covers what needs the stores to answer; `_validate_dag` already covers ids and edges.
        """
        problems: list[str] = []
        versions: dict[str, Optional[int]] = {}
        for step in self.steps:
            problems.extend(step_problems(step))
            with pinned(versions):
                problems.extend(step.preflight())
            if (deployed := step.deploys_env()) is not None:
                versions.setdefault(*deployed)
        return problems

    def to_dict(self) -> dict:
        data = {
            "id": self.id,
            "type": self.type,
            "version": self.version,
            "steps": [step.to_dict() for step in self.steps],
        }
        if self.requires is not None:
            data["requires"] = list(self.requires)
        if self.entity_ids:
            data["entity_ids"] = dict(self.entity_ids)
        if self.headline_verifiers:
            data["headline_verifiers"] = list(self.headline_verifiers)
        return data

    @classmethod
    def from_dict(cls, data: dict) -> "Task":
        from agent_env.task_step.registry import get_task_step_registry

        registry = get_task_step_registry()
        steps = []
        for step_dict in data.get("steps", []):
            step_type = step_dict["type"]
            step_cls = registry.get(step_type)
            if step_cls is None:
                problems, unmet = unmet_problems(data.get("requires") or (), f"task {data['id']} v{data.get('version')}")
                raise UnknownStepTypeError(
                    "; ".join([f"Unknown task step type: {step_type}"
                               f"{_registration.failure_note(_registration.TASK_STEPS, step_type)}", *problems]),
                    unmet,
                )
            steps.append(attach_base_fields(step_cls.from_dict(step_dict), step_dict))
        task = cls(
            id=data["id"],
            version=data.get("version"),
            steps=steps,
            requires=data["requires"] if isinstance(data.get("requires"), list) else None,
            entity_ids=data["entity_ids"] if isinstance(data.get("entity_ids"), dict) else None,
            headline_verifiers=data["headline_verifiers"] if isinstance(data.get("headline_verifiers"), list) else None,
        )
        # These steps are this task's alone, so each carries its default too, for a runner that reads a step's
        # retry_config rather than asking the task (a hub worker reads them off Task.get).
        for step in steps:
            if step.retry_config is None and (implied := task._implied.get(step.id)) is not None:
                step.retry_config = implied
        return task

    async def run(
        self,
        on_step_start: Callable[[int, int, TaskStep, TaskStepContext], None] | None = None,
        on_step_complete: Callable[[int, int, TaskStep, TaskStepContext, float], None] | None = None,
        agent_model: str | None = None,
        agent_artifact_id: str | None = None,
        start_step: int = 0,
        end_step: int | None = None,
        context: TaskStepContext | None = None,
        instance_id: str | None = None,
        completed_step_ids: Optional[set[str]] = None,
    ) -> TaskStepContext:
        """Run steps per their depends_on DAG. Skip the prefix before `start_step` and any
        steps in `completed_step_ids` that finished on parallel branches. Per-step `fail_task_on_error`
        (default True) controls halt-on-failure; failures land in
        context.metadata['failed_steps']. The run is scoped to this task's id, so under namespace
        routing an ``@local`` task's records stay in the local stores, and an env, agent or artifact
        it reads at its latest is read at the version its ``user_overrides["pins"]`` name, if any.
        """
        with run_scope(self.id):
            stored = find_task_instance(instance_id) if instance_id else None
            paused = stored if stored and stored.status == "waiting" else None
            if paused and context is None:
                context = TaskStepContext.from_dict(paused.context or {})
            overrides = (context.metadata.get("user_overrides") or {}) if context else {}
            with run_env_ids(overrides), run_pins(overrides):
                return await self._run(
                    on_step_start, on_step_complete, agent_model, agent_artifact_id,
                    start_step, end_step, context, instance_id, completed_step_ids, paused,
                )

    async def _run(
        self,
        on_step_start: Callable[[int, int, TaskStep, TaskStepContext], None] | None,
        on_step_complete: Callable[[int, int, TaskStep, TaskStepContext, float], None] | None,
        agent_model: str | None,
        agent_artifact_id: str | None,
        start_step: int,
        end_step: int | None,
        context: TaskStepContext | None,
        instance_id: str | None,
        completed_step_ids: Optional[set[str]] = None,
        paused: TaskInstance | None = None,
    ) -> TaskStepContext:
        from .store import (
            EVAL_SLOT_KEY,
            TaskStepResult,
            TaskStepStatus,
            register_task_instance,
            resume_paused_instance,
            seed_task_instance_context,
        )

        if paused:
            if (paused.task_id, paused.task_version) != (self.id, self.version):
                raise ValueError(f"Waiting instance {instance_id!r} belongs to a different task or version")
            # A waiting pass has no fatal failure. Its journal includes completed, tolerated failures.
            completed_step_ids = {entry.step_id for entry in paused.completed_steps}
        if context is None:
            context = TaskStepContext()
        context.metadata.setdefault("run_group_id", uuid.uuid4().hex)
        if self.entity_ids:
            context.metadata.setdefault(ENTITY_IDS_KEY, dict(self.entity_ids))

        # Seed substitution for EVERY step field, not just prompts. The hub's
        # "Seed values" box writes context.metadata["seed"], and until now only
        # PromptAgentTaskStep._apply_seed consumed it — so a task could
        # parameterize what an LLM reads but not which env it deploys or which
        # artifact it loads. A `<multienv_id>` placeholder in deploy_env.env_id
        # was simply never substituted, and the step tried to deploy the literal
        # string. Applied by round-tripping each step through its own
        # to_dict/from_dict with `<key>` replaced in every string leaf: the
        # steps re-validate themselves, and prompt-level substitution keeps
        # working unchanged (a substituted prompt has no tokens left to apply).
        #
        # Into a LOCAL list, never self.steps: a Task object reused across runs
        # (--k batches) must not carry run 1's substituted values into run 2,
        # and concurrent runs must not race on a shared rewrite. And applied on
        # EVERY start_step, not only 0: a resume reloads the task with its
        # placeholders intact, so skipping substitution would hand later steps
        # literal `<multienv_id>` strings.
        seed = context.metadata.get("seed") or {}
        steps = substitute_seed_in_steps(self.steps, seed) if seed else self.steps
        if start_step < 0 or start_step >= len(steps):
            raise ValueError(f"start_step={start_step} out of range [0, {len(steps)})")
        if end_step is not None and (end_step <= start_step or end_step > len(steps)):
            raise ValueError(f"end_step={end_step} out of range ({start_step}, {len(steps)}]")
        if agent_model is not None:
            context.agent_model = agent_model
        if agent_artifact_id is not None:
            context.agent_artifact_id = agent_artifact_id
        for step in steps[:start_step]:
            refuses = getattr(step, "skip_refusal", None)
            if refuses is not None and (reason := refuses(instance_id)) is not None:
                raise ReviewGateBypassError(f"start_step={start_step} would skip step {step.id!r}: {reason}")
        state = self._build_scheduler_state(steps, start_step, end_step, completed_step_ids)
        rerun = set(state.step_by_id) - state.completed
        if verified := _verify_review_gates(steps, rerun, state.completed, instance_id):
            context.metadata.setdefault(REVIEW_DECISIONS_KEY, {}).update(verified)
        if context.metadata.get("failed_steps"):
            context.metadata["failed_steps"] = [
                f for f in context.metadata["failed_steps"] if not (isinstance(f, dict) and f.get("step_id") in rerun)]

        # Pre-format a bracketed prefix for pass@k-correlated log lines.
        # agent-env's log pipeline doesn't index ad-hoc `key=value` fields, so
        # we surface the id as a leading tag (mirroring the `[uid]` /
        # `[passAtK]` convention used upstream in the hub backend's pass@k workflows).
        # Empty string when not running under pass@k so non-pass@k callers
        # (playground, eval) don't get a noisy `[None]` prefix.
        pass_at_k_execution_id = context.metadata.get("pass_at_k_execution_id")
        log_prefix = f"[{pass_at_k_execution_id}] " if pass_at_k_execution_id else ""

        total = len(steps)
        if paused:
            instance = resume_paused_instance(paused.instance_id)
            state.review_epochs = dict((paused.wait_info or {}).get("review_epochs", {}))
        else:
            completed_steps = [
                TaskStepResult(step_id=step.id, status=TaskStepStatus.SUCCESS)
                for step in steps if step.id in state.completed
            ]
            instance = register_task_instance(
                self.id, self.version, total, len(completed_steps), instance_id=instance_id,
                completed_steps=completed_steps, eval_slot=context.metadata.get(EVAL_SLOT_KEY),
            )
        instance_id = instance.instance_id if instance else None
        context.instance_id = instance_id
        if instance_id and not paused:
            seed_task_instance_context(instance_id, context, instance.attempt_epoch)

        if instance:
            state.epoch = instance.attempt_epoch
        async with run_recorded(instance_id, self, steps, context, state.epoch):
            # _drive_dag drains in-flight steps and records the failure itself if it raises.
            first_error, first_error_step_id = await self._drive_dag(
                steps, state, total, context, instance_id,
                on_step_start, on_step_complete, log_prefix,
            )
            if first_error is not None:
                await self._handle_failure(first_error_step_id, first_error, steps, context, instance_id, state.epoch,
                                           self.headline_verifiers)
            elif instance_id and (end_step is None or end_step == total):
                await record_run_end(instance_id, steps, context, state.epoch, headlines=self.headline_verifiers)
        return context

    async def _drive_dag(
        self,
        steps: list[TaskStep],
        state: "_SchedulerState",
        total: int,
        context: TaskStepContext,
        instance_id: str | None,
        on_step_start,
        on_step_complete,
        log_prefix: str,
    ) -> tuple[BaseException | None, str | None]:
        """The DAG scheduler, with in-loop rollback-and-re-dispatch retry.

        Launches ready steps per their depends_on, records each on the instance,
        and returns ``(first_error, first_error_step_id)``. Cancels + drains
        in-flight steps on cancellation/error before re-raising.

        When a step that declares ``retry_config`` fails with retries left
        (whether or not it is tolerant), the scheduler drains in-flight work,
        rolls back the failed span through the store's step journal
        (``_roll_back_span`` -> ``undo_steps``), rebuilds the live context from
        the result, and re-dispatches the span as ordinary steps. Attempt 1 and a
        retry run the same guard-free path; the only difference is the
        ``attempt_epoch`` a completion write carries, which fences a straggler
        from a rolled-back attempt.
        """
        from agent_env.task import store as _store

        implied = self._run_implied_retries(steps)
        index_of = {s.id: i for i, s in enumerate(steps)}

        in_flight: dict[str, asyncio.Task] = {}
        task_to_step_id: dict[asyncio.Task, str] = {}
        suspensions: dict[str, StepSuspended] = {}
        review_epochs: dict[str, int] = {}
        first_error: BaseException | None = None
        first_error_step_id: str | None = None
        retry_counts: dict[str, int] = {}
        # Execution windows (dispatch tick, end tick) per step, for the retry's concurrency
        # gate: a step that ran while a span member ran may have journaled its writes.
        clock = itertools.count()
        started: dict[str, int] = {}
        ended: dict[str, int] = {}

        async def _heartbeat_step(
            step: TaskStep, pre_context: TaskStepContext, status, dispatch_epoch: int,
        ) -> None:
            if not instance_id:
                return
            ops = build_context_update_ops(pre_context, context)
            # Module attribute (not a bound import) so record_step_complete stays
            # patchable; the upsert-by-step_id keeps a re-dispatched step
            # idempotent, and dispatch_epoch fences a rolled-back straggler.
            await _store.record_step_complete(
                instance_id, step.id, ops, total, Task._utc_now_str(),
                status=status, attempt_epoch=dispatch_epoch,
            )

        async def _run_one(step: TaskStep, idx: int, dispatch_epoch: int) -> None:
            if on_step_start:
                result = on_step_start(idx, total, step, context)
                if inspect.isawaitable(result):
                    await result
            # Snapshot context before dispatch so we can emit only the fields
            # this step actually changed — concurrent sibling writes to other
            # fields are preserved by Mongo's single-document atomicity.
            pre_context = copy.deepcopy(context)
            started_mono = time.monotonic()
            started_utc = datetime.now(timezone.utc).isoformat()
            # This step's own asyncio task, so a sibling dispatched alongside it doesn't see it.
            # Resuming fences old step writes with a new epoch, but it still answers the same review.
            ATTEMPT_EPOCH.set(state.review_epochs.pop(step.id, dispatch_epoch))
            step_dispatched(step.id)
            try:
                with protocol_v1.authorized({url: sent for d in context.deployed_envs for url, sent in d.control_grants.items()}):
                    async with running_usage(instance_id, step.id, context):
                        await step.execute(context)
            except StepSuspended:
                step_ended(step.id)
                if isinstance(step, ReviewTaskStep):
                    review_epochs[step.id] = ATTEMPT_EPOCH.get()
                raise
            except asyncio.CancelledError:
                raise
            except BaseException as exc:
                step_ended(step.id, exc)
                duration = time.monotonic() - started_mono
                fatal = isinstance(exc, ReviewAbortedError) or getattr(step, "fail_task_on_error", True)
                context.metadata.setdefault("failed_steps", []).append(FailedStep.from_exception(
                    step, exc, started_at_utc=started_utc, duration_seconds=duration, is_fatal=fatal,
                ).to_dict())
                if not fatal:
                    await _heartbeat_step(step, pre_context, _store.TaskStepStatus.FAILURE, dispatch_epoch)
                raise
            step_ended(step.id)
            duration = time.monotonic() - started_mono
            await _heartbeat_step(step, pre_context, _store.TaskStepStatus.SUCCESS, dispatch_epoch)
            logger.info(
                "%sStep %s (%s) completed in %.1fs",
                log_prefix, step.id, step.type, duration,
            )
            if on_step_complete:
                result = on_step_complete(idx, total, step, context, duration)
                if inspect.isawaitable(result):
                    await result

        async def _drain_in_flight() -> set[str]:
            """Cancel and await every in-flight step; return the ids cancelled.

            A sibling cancelled mid-execute may hold partial context writes, so the
            caller rolls those ids back too. Cancellation cannot interrupt an
            in-flight persist; the epoch fence, not the cancel, stops a drained
            step's late write."""
            cancelled = set(in_flight)
            tick = next(clock)
            for sid in cancelled:
                ended[sid] = tick
            for t in list(in_flight.values()):
                t.cancel()
            await asyncio.gather(*in_flight.values(), return_exceptions=True)
            in_flight.clear()
            task_to_step_id.clear()
            return cancelled

        try:
            while state.ready or in_flight:
                while state.ready and first_error is None and not suspensions:
                    step = state.ready.pop(0)
                    started[step.id] = next(clock)
                    t = asyncio.create_task(_run_one(step, index_of[step.id], state.epoch))
                    in_flight[step.id] = t
                    task_to_step_id[t] = step.id
                if not in_flight:
                    break
                done, _ = await asyncio.wait(
                    list(in_flight.values()), return_when=asyncio.FIRST_COMPLETED,
                )
                # Classify the batch: a failed step with retry budget is a retry
                # candidate (tolerance applies only once the budget is spent); a
                # tolerant failure continues; any other failure is terminal.
                retryable: list[tuple[TaskStep, RetryConfig, BaseException]] = []
                for t in done:
                    step_id = task_to_step_id.pop(t)
                    in_flight.pop(step_id)
                    ended[step_id] = next(clock)
                    exc = t.exception()
                    if exc is None:
                        state.complete(step_id)
                        continue
                    if isinstance(exc, StepSuspended):
                        suspensions[step_id] = exc
                        continue
                    if isinstance(exc, ReviewAbortedError):
                        if first_error is None:
                            first_error, first_error_step_id = exc, step_id
                        continue
                    step_obj = state.step_by_id[step_id]
                    if isinstance(exc, _store.SupersededAttemptError):
                        # A later attempt owns the instance: no retry or tolerance makes this run's writes land.
                        logger.error("%sStep %s failed (superseded): %s", log_prefix, step_id, exc)
                        if first_error is None:
                            first_error, first_error_step_id = exc, step_id
                        continue
                    retry_cfg = _own_retry(step_obj) or implied.get(step_obj.id)
                    if (retry_cfg is not None and retry_counts.get(step_id, 0) < retry_cfg.max_retries
                            and not isinstance(exc, (VerifierNotPassingError, TemplateError))):
                        retryable.append((step_obj, retry_cfg, exc))
                        continue
                    if not getattr(step_obj, "fail_task_on_error", True):
                        logger.warning(
                            "%sStep %s failed (tolerant, continuing): %s", log_prefix, step_id, exc,
                        )
                        state.complete(step_id)
                        continue
                    # Every fatal failure is logged; only the first is the task's error.
                    logger.error("%sStep %s failed (fatal): %s", log_prefix, step_id, exc)
                    if first_error is None:
                        first_error, first_error_step_id = exc, step_id

                if first_error is not None:
                    continue  # a terminal fatal wins; the loop drains what's left
                if len(retryable) > 1:
                    # Two overlapping or independent spans can't be rebuilt in one
                    # pass (a non-rolled-back loser would silently re-run on a dirty
                    # world), so a multi-retryable batch is terminal.
                    step_obj, _, exc = retryable[0]
                    first_error, first_error_step_id = exc, step_obj.id
                    logger.error(
                        "%s%d retryable steps failed in one batch (%s); failing the task "
                        "rather than retrying overlapping spans.",
                        log_prefix, len(retryable), ", ".join(s.id for s, _, _ in retryable),
                    )
                elif len(retryable) == 1:
                    step_obj, retry_cfg, exc = retryable[0]
                    retry_counts[step_obj.id] = retry_counts.get(step_obj.id, 0) + 1
                    cancelled = await _drain_in_flight()
                    now_tick = next(clock)
                    outcome = await _roll_back_span(
                        context, instance_id, steps, state.dependents,
                        failed_id=step_obj.id, resume_from=retry_cfg.retry_from_step_id,
                        cancelled_ids=cancelled, attempt=retry_counts[step_obj.id] + 1,
                        windows={sid: (t0, ended.get(sid, now_tick)) for sid, t0 in started.items()},
                        completed_ids=set(state.completed), log_prefix=log_prefix, state=state, error=exc,
                    )
                    if outcome is None:
                        # Could not roll back (refused, unpersisted, or a concurrent survivor):
                        # fail with the original error, live context untouched.
                        first_error, first_error_step_id = exc, step_obj.id
                    else:
                        for sid in outcome:
                            state.completed.discard(sid)
                        state.rearm()
        except (asyncio.CancelledError, Exception) as exc:
            await _drain_in_flight()
            if instance_id and first_error is None and isinstance(exc, asyncio.CancelledError):
                await asyncio.to_thread(
                    record_cancelled_run, instance_id, str(exc) or "cancelled", Task._utc_now_str(), steps, context,
                    attempt_epoch=state.epoch, usage=entries_of(context.metadata.get(STEP_USAGE_KEY)),
                )
            elif instance_id:
                # Record with the fatal step's attribution: a cancellation landing
                # during the drain would otherwise overwrite the instance record
                # with the CancelledError and a null failing-step id.
                error = first_error if first_error is not None else exc
                await _store.record_task_failure(
                    instance_id, first_error_step_id, context, error, Task._utc_now_str(), state.epoch,
                )
                await record_run_end(instance_id, steps, context, state.epoch, error=error,
                                     headlines=self.headline_verifiers)
            raise

        if suspensions and first_error is None:
            suspension = suspensions[min(suspensions, key=index_of.get)]
            suspension.payload["steps"] = sorted(suspensions, key=index_of.get)
            suspension.payload["review_epochs"] = review_epochs
            if instance_id:
                await _store.record_task_waiting(
                    instance_id, suspension.step_id, context, suspension.to_dict(), state.epoch,
                )
            raise suspension
        return first_error, first_error_step_id

    def _build_scheduler_state(
        self, steps: list, start_step: int, end_step: int | None = None,
        completed_step_ids: Optional[set[str]] = None,
    ) -> _SchedulerState:
        # Truncate steps at end_step (exclusive); depends_on only ever points at
        # earlier steps, so active steps never reference truncated ones.
        active_steps = steps[:end_step] if end_step is not None else steps
        step_by_id = {s.id: s for s in active_steps}
        dependencies: dict[str, set[str]] = {}
        dependents: dict[str, list[str]] = {step_id: [] for step_id in step_by_id}
        implicit_dependencies = all(step.depends_on is None for step in active_steps)
        previous_step_id: str | None = None
        for i, step in enumerate(active_steps):
            if implicit_dependencies:
                # One predecessor has the same reachability as every earlier step here.
                dependency_step_ids = {previous_step_id} if previous_step_id is not None else set()
            elif step.depends_on is None:
                # When depends_on is None, we assume all prior steps are dependencies.
                dependency_step_ids = {s.id for s in active_steps[:i]}
            else:
                dependency_step_ids = {d.task_step_id for d in step.depends_on}
            dependencies[step.id] = dependency_step_ids
            for dependency_step_id in dependency_step_ids:
                dependents[dependency_step_id].append(step.id)
            previous_step_id = step.id

        completed = {s.id for s in active_steps[:start_step]}
        if completed_step_ids:
            completed.update(completed_step_ids.intersection(step_by_id))
        state = _SchedulerState(
            step_by_id=step_by_id, dependencies=dependencies, dependents=dependents,
            pending={}, completed=completed, ready=[],
        )
        state.rearm()
        return state

    @staticmethod
    async def _handle_failure(
        failing_step_id: str | None,
        error: BaseException,
        steps: list[TaskStep],
        context: TaskStepContext,
        instance_id: str | None,
        attempt_epoch: int,
        headlines: Sequence[str] | None,
    ) -> None:
        """Record the terminal failure and the run's result on the instance, and re-raise it."""
        from .store import record_task_failure

        if instance_id:
            await record_task_failure(
                instance_id, failing_step_id, context, error, Task._utc_now_str(), attempt_epoch,
            )
            await record_run_end(instance_id, steps, context, attempt_epoch, error=error,
                                 headlines=headlines)
        raise error

    @staticmethod
    def _utc_now_str() -> str:
        return datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")

    @classmethod
    def get(cls, id: str, version: Optional[int] = None) -> "Task":
        from .store import get_task_store

        return get_task_store().get(id, version)

    @classmethod
    def put(cls, **kwargs) -> "Task":
        from .store import get_task_store

        kwargs.setdefault("version", None)
        instance = cls(**kwargs)
        return get_task_store().put_document(instance)

    @classmethod
    def query(cls) -> "TaskQuery":
        from .store import TaskQuery, get_task_store

        return TaskQuery(get_task_store())

    @staticmethod
    def get_instance(instance_id: str) -> "TaskInstance":
        from .store import get_task_instance_store

        return get_task_instance_store().get(instance_id)
