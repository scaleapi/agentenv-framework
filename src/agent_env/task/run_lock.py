"""What each attempt of a run ran and was asked to do, recorded on its task instance by the process that runs its
steps, so two runs of a task, or a run and its resume, can be told apart and compared.

Each attempt a process starts keeps an entry in each of two lists, by the ``attempt_epoch`` it started under; an attempt
a retry starts within the run belongs to the entry before it, since the same process runs it with the same code.

- ``runtime``: the code that ran it. The core, protocol and Python versions; each installed agent-env plugin's version
  and how it was installed (``index``, ``vcs@<commit>``, ``editable`` or ``local``); how the config file was found
  (``loader.discover_config``); and the distribution supplying each type the run used, its steps' from the start and
  the envs, artifacts and providers it used once it ends. Never a path.
- ``lock``: ``intent``, what it was asked to do, as the eval engine's plan computes it (``agent_env.eval.intent``): the
  task's id, version and content hash, a hash of its steps as this run runs them (its seed applied), its pins, each
  role's model and the host its calls go to as this process's config resolves them, its overrides without secrets, and
  the result rules version. And ``resolved``, what this process found: each verifier's settings and version at the
  run's start, and, once the run ends, the settings each grade records (a judge completes them as it calls) and every
  entity version it read (``entity.pins.recording``), each image with its identity, so a rebuild of an unchanged
  context reads as the same.

Both are written when the run starts and again, with what it read, when it ends, however it ends, so a run that dies
midway keeps what it started with, unless it dies within moments of starting. A write that fails is logged, never failing
the run. Neither write is awaited: both go to a few writer threads of their own, in the run's context, so neither holds
up the event loop or the threads its other work shares when the store is slow, nor adds a point where a cancel can land
outside the run's own handling of one. The end may land just after the run returns (``flush_run_records`` waits for
it), and a process exiting waits ``EXIT_WAIT_SECONDS`` at most for records still pending, then logs those it drops.
The writes may land in either order, and the store keeps the end (``record_run_lock_sync``). ``Task.run`` records them
through ``run_recorded``; a worker that runs a task's steps itself enters ``run_recorded`` around them the same way.
Reads made on a thread that doesn't carry the run's context, as the computer composer's pool, aren't listed.
"""

from __future__ import annotations

import atexit
import contextlib
import contextvars
import functools
import hashlib
import logging
import platform
import queue
import threading
from typing import TYPE_CHECKING, Any, AsyncIterator, Callable, Mapping, Optional, Sequence

from agent_env.config import get_config
from agent_env.entity.pins import PINS_KEY, Read, checked_pins, recording
from agent_env.eval.intent import content_hash, recorded_overrides, role_models, run_overrides
from agent_env.plugins import (
    ARTIFACTS,
    ENV_PROVIDERS,
    ENVS,
    SANDBOX_PROVIDERS,
    TASK_STEPS,
    distribution_of,
    distribution_version,
    install_origin,
    installed_plugins,
)
from agent_env.plugins._provenance import FRAMEWORK, PROTOCOL
from agent_env.plugins._requirements import installed
from agent_env.task.result import RESULT_RULES_VERSION
from agent_env.task.store import record_run_lock
from agent_env.task_step.context import TaskStepContext
from agent_env.task_step.task_step import TaskStep
from agent_env.task_step.task_steps.verifiers.verifier import GRADES_KEY, VerifierTaskStep
from agent_env.utils.canonical import canonical_json

if TYPE_CHECKING:
    from agent_env.task import Task

logger = logging.getLogger(__name__)

RUN_LOCK_VERSION = 1


def _group(entry_point_group: str) -> str:
    """A registry's name in a record: its entry-point group's without the ``agent_env.`` prefix (``task_steps``)."""
    return entry_point_group.removeprefix("agent_env.")


_READ_KINDS = {"env": _group(ENVS), "artifact": _group(ARTIFACTS)}


def runtime_entry(attempt_epoch: int, steps: Sequence[TaskStep]) -> dict[str, Any]:
    """The ``runtime`` entry of an attempt this process starts, with its steps' types; ``finished_entries`` adds the
    other types the run used."""
    return {
        "attempt_epoch": attempt_epoch,
        "agentenv_framework": installed(FRAMEWORK),
        "agentenv_protocol": installed(PROTOCOL),
        "python": platform.python_version(),
        "plugins": {name: {"version": version, "origin": install_origin(name)}
                    for name, version in installed_plugins().items()},
        "config": {"selected_by": get_config().config_found_by()},
        "types": {_group(TASK_STEPS): {step.type: distribution_of(type(step)) for step in steps}},
    }


def lock_entry(task: "Task", steps: Sequence[TaskStep], context: TaskStepContext, attempt_epoch: int) -> dict[str, Any]:
    """The ``lock`` entry of an attempt this process starts: its intent and what it resolved at the start. ``steps`` are
    the steps it runs, its seed applied; ``task`` the task as stored, whose content its hash names."""
    user_overrides = context.metadata.get("user_overrides") or {}
    overrides = run_overrides(user_overrides, agent_model=context.agent_model,
                              agent_artifact_id=context.agent_artifact_id)
    return {
        "attempt_epoch": attempt_epoch,
        "lock_version": RUN_LOCK_VERSION,
        "intent": {
            "task_id": task.id,
            "task_version": task.version,
            "content_hash": content_hash(task),
            "steps_hash": steps_hash(steps),
            "pins": checked_pins(user_overrides.get(PINS_KEY)),
            "roles": {name: role.to_dict() for name, role in role_models(overrides).items()},
            "overrides": recorded_overrides(overrides),
            "result_rules_version": RESULT_RULES_VERSION,
        },
        "resolved": {
            "verifiers": {step.id: {"type": step.type, "distribution": distribution_of(type(step)),
                                    "version": distribution_version(type(step)),
                                    "settings": step.recorded_settings(context)}
                          for step in steps if isinstance(step, VerifierTaskStep)},
            "reads": None,
        },
    }


def steps_hash(steps: Sequence[TaskStep]) -> str:
    """A hash of the steps as this run runs them, its seed applied, beside the task's own content hash: two runs of one
    task with different seeds ask different things of their agents, which this tells apart without recording the
    seed's values."""
    return "sha256:" + hashlib.sha256(canonical_json([step.to_dict() for step in steps])).hexdigest()


def finished_entries(runtime: dict[str, Any], lock: dict[str, Any], reads: Sequence[Read], context: TaskStepContext,
                     graded_before: Optional[Mapping[str, Any]] = None) -> tuple[dict[str, Any], dict[str, Any]]:
    """The attempt's entries once its run ends: in its lock, ``reads``, every entity version it read, and each verifier
    it graded with the settings its grade records (``graded_settings``), which a judge completes as it calls, beside
    those it started with; in its runtime, the types of the envs, artifacts and providers it used. ``graded_before`` are
    the grades the context held as the attempt started, as a resume's restored context does: a grade still the one it
    held is an earlier attempt's, whose settings this one didn't grade with."""
    types = {group: dict(found) for group, found in runtime["types"].items()}
    for read in reads:
        if (group := _READ_KINDS.get(str(read.kind))) and read.type and read.cls is not None:
            types.setdefault(group, {})[read.type] = distribution_of(read.cls)
    for group, used in ((_group(SANDBOX_PROVIDERS), _sandbox_types(context)),
                        (_group(ENV_PROVIDERS), _env_provider_types(context))):
        for name, impl in used.items():
            types.setdefault(group, {})[name] = distribution_of(impl) if impl is not None else None
    grades, before = context.metadata.get(GRADES_KEY) or {}, graded_before or {}
    verifiers = {step_id: ({**verifier, "graded_settings": grades[step_id].get("verifier_settings")}
                           if isinstance(grades.get(step_id), dict) and grades[step_id] is not before.get(step_id)
                           else verifier)
                 for step_id, verifier in lock["resolved"]["verifiers"].items()}
    return ({**runtime, "types": types},
            {**lock, "resolved": {**lock["resolved"], "verifiers": verifiers, "reads": read_entries(reads)}})


def read_entries(reads: Sequence[Read]) -> list[dict[str, Any]]:
    """Each entity version ``reads`` name, once, in order: ``latest`` when any read asked for its latest, which the run's
    pins answer when they name it; ``alias`` when it came through an installed bundle's alias."""
    entries: dict[tuple[str, str, int], dict[str, Any]] = {}
    for read in reads:
        key = (str(read.kind), read.id, read.version)
        entry = entries.setdefault(key, {"kind": key[0], "id": read.id, "version": read.version, "type": read.type,
                                         "latest": False, "alias": False})
        entry["latest"] = entry["latest"] or read.asked is None
        entry["alias"] = entry["alias"] or read.alias
        if read.image_identity:
            entry["image_identity"] = read.image_identity
    return [entries[key] for key in sorted(entries)]


@contextlib.asynccontextmanager
async def run_recorded(instance_id: Optional[str], task: "Task", steps: Sequence[TaskStep],
                       context: TaskStepContext, attempt_epoch: int) -> AsyncIterator[None]:
    """Record the attempt's start on ``instance_id``, list every entity the block reads, and record that when the block
    ends, however it ends. Without an instance, as when registering the run failed, the block runs unrecorded. Neither
    write is awaited, so the block's cancel and its end are the run's own."""
    started = _started(instance_id, task, steps, context, attempt_epoch) if instance_id else None
    if started is None:
        yield
        return
    runtime, lock = started
    _write_unawaited(instance_id, runtime, lock)
    graded_before = dict(context.metadata.get(GRADES_KEY) or {})
    with recording() as reads:
        try:
            yield
        finally:
            try:
                runtime, lock = finished_entries(runtime, lock, list(reads), context, graded_before)
            except Exception:
                logger.warning("The reads of attempt %s of %s couldn't be recorded", attempt_epoch, instance_id,
                               exc_info=True)
            else:
                _write_unawaited(instance_id, runtime, lock)


WRITER_THREADS = 4
EXIT_WAIT_SECONDS = 10.0


class _Writer:
    """Daemon threads that write run records, apart from the event loop's default pool, which the run's result write
    and its steps' blocking work share, so a store that hangs ties up only these; ``flush`` waits for what's pending."""

    def __init__(self, threads: int) -> None:
        self._threads, self._queue = threads, queue.SimpleQueue()
        self._pending, self._started = 0, False
        self._done = threading.Condition()

    def submit(self, write: Callable[[], Any]) -> None:
        with self._done:
            self._pending += 1
            if not self._started:
                self._started = True
                for n in range(self._threads):
                    threading.Thread(target=self._work, name=f"agentenv-run-record-{n}", daemon=True).start()
        self._queue.put(write)

    def flush(self, timeout: Optional[float] = None) -> bool:
        with self._done:
            return self._done.wait_for(lambda: self._pending == 0, timeout)

    def pending(self) -> int:
        return self._pending

    def _work(self) -> None:
        while True:
            write = self._queue.get()
            try:
                write()
            except Exception:
                logger.warning("A run record couldn't be written", exc_info=True)
            finally:
                with self._done:
                    self._pending -= 1
                    self._done.notify_all()


_WRITER = _Writer(WRITER_THREADS)


def flush_run_records(timeout: Optional[float] = None) -> bool:
    """Wait for the run records still being written, ``timeout`` seconds at most; whether none is left."""
    return _WRITER.flush(timeout)


@atexit.register
def _flush_at_exit() -> None:
    if not _WRITER.flush(EXIT_WAIT_SECONDS):
        logger.warning("%s run record(s) not written before exit, %ss after it began", _WRITER.pending(),
                       EXIT_WAIT_SECONDS)


def _write_unawaited(instance_id: str, runtime: dict[str, Any], lock: dict[str, Any]) -> None:
    """Write the attempt's entries on the record writers, in the run's context, so an ``@local`` run's record goes to
    the local stores as the run's own writes do; a write that fails is logged by ``record_run_lock``."""
    _WRITER.submit(functools.partial(contextvars.copy_context().run, record_run_lock, instance_id, runtime, lock))


def _started(instance_id: str, task: "Task", steps: Sequence[TaskStep], context: TaskStepContext,
             attempt_epoch: int) -> Optional[tuple[dict[str, Any], dict[str, Any]]]:
    """The attempt's entries, made on the event loop, which reads installed metadata and the context but no store; None,
    logged, when they can't be made, so the run goes on unrecorded."""
    try:
        return runtime_entry(attempt_epoch, steps), lock_entry(task, steps, context, attempt_epoch)
    except Exception:
        logger.warning("What attempt %s of %s runs couldn't be recorded", attempt_epoch, instance_id, exc_info=True)
        return None


def _sandbox_types(context: TaskStepContext) -> dict[str, Any]:
    """The sandbox types the run deployed on, each with its provider's ``module:Class`` or class as its registry holds
    it; None for one this process doesn't register."""
    names = {d.sandbox_type for d in [*context.deployed_sandboxes, *context.deployed_agents] if d.sandbox_type}
    names |= {d.sandbox_type for d in context.deployed_envs if getattr(d, "sandbox_type", None)}
    registry = get_config().sandbox_registry()
    return {name: (registry.get(name) or {}).get("impl") for name in sorted(names)}


def _env_provider_types(context: TaskStepContext) -> dict[str, Any]:
    """The env provider types the run deployed through, each with its registered class; None for one this process
    doesn't register."""
    names = sorted({d.env_provider_type for d in context.deployed_envs if d.env_provider_type})
    registry = get_config().env_provider_registry()
    return {name: registry.get(name) for name in names}
