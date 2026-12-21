"""What each attempt of a run ran and was asked to do, recorded on its task instance by the process that runs its
steps, so two runs of a task, or a run and its resume, can be told apart and compared. The records' fields are
declared in ``agent_env.task.run_records``: ``RunRuntime``, the code that ran it, and ``RunLock``, what it was asked to
do (its intent, computed as the eval engine's plan computes its own, ``agent_env.eval.intent``) and what it resolved.

Each attempt a process starts keeps one of each, by the ``attempt_epoch`` it started under; an attempt a retry starts
within the run belongs to the records before it, since the same process runs it with the same code. They are written
``started`` when the run starts and ``finished``, with what it read, when it ends, however it ends, so a run that dies
midway keeps what it started with, unless it dies within moments of starting. A write that fails, or can't be queued,
is logged, never failing the run. Neither is awaited: both go to the record writers (``agent_env.task.record_writer``),
in the run's context, so neither holds up the run or the threads its other work shares when the store is slow, nor adds
a point where a cancel can land outside the run's own handling of one. The finished record may land just after the run
returns, and the two may land in either order: the store keeps the finished one (``record_run_records_sync``).

``Task.run`` records them through ``run_recorded``; a worker that runs a task's steps itself enters ``run_recorded``
around them the same way, once per attempt, in the process that runs all of the attempt's steps: a second block on the
same attempt replaces the first's finished records. Reads made on a thread that doesn't carry the run's context, as
the computer composer's pool, aren't listed. Its evidence is every sandbox its deployments ran on, with what was
deployed on it and its provider: every sandbox its context records when it ends, as teardown finds them, a resume's
earlier deployments and a retry's rolled-back ones among them, and those of the agents it keeps out of its context, as a
judge's own, which ``A2AAgent.deploy`` notes as it succeeds (``providers.sandbox_providers.deployed``). A part of the records that can't be made is recorded as None, logged, the
rest kept.
"""

from __future__ import annotations

import contextlib
import contextvars
import dataclasses
import functools
import hashlib
import logging
import platform
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, AsyncIterator, Iterable, Optional, Sequence

from agent_env.config import get_config
from agent_env.config.errors import ConfigError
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
from agent_env.plugins._requirements import CORE, installed
from agent_env.providers.sandbox_providers.deployed import Deployments
from agent_env.providers.sandbox_providers.deployed import recording as recording_deployments
from agent_env.providers.sandbox_providers.sandbox_provider import sandbox_defaults
from agent_env.task.record_writer import write_record
from agent_env.task.result import RESULT_RULES_VERSION
from agent_env.task.run_records import (
    ImageRecord,
    InstalledPlugin,
    ReadRecord,
    RunIntent,
    RunLock,
    RunRuntime,
    SandboxRecord,
    Stage,
    VerifierRecord,
    registry_name,
)
from agent_env.task.store import record_run_records
from agent_env.task.teardown import env_sandbox_ids, recorded_sandboxes
from agent_env.task_step.context import StepContextError, TaskStepContext, VerifierNotPassingError
from agent_env.task_step.task_step import TaskStep
from agent_env.task_step.task_steps.prompt_agent import prescribed_formats
from agent_env.task_step.task_steps.verifiers.judge_utils.judge_samples import JudgeDisagreementError
from agent_env.task_step.task_steps.verifiers.verifier import GRADES_KEY, VerifierStatus, VerifierTaskStep
from agent_env.utils.canonical import canonical_json

if TYPE_CHECKING:
    from agent_env.task import Task

logger = logging.getLogger(__name__)

# What a verifier raises once it has graded, for a verdict that fails its step: such a step ran to its end.
VERDICTS = (VerifierNotPassingError, JudgeDisagreementError)


@dataclass
class StepsRan:
    """The steps the attempt a ``run_recorded`` block records dispatched, and those whose latest dispatch reached its
    end: it returned, or raised a verdict (``VERDICTS``)."""

    dispatched: set[str] = field(default_factory=set)
    ended: set[str] = field(default_factory=set)


_STEPS_RAN: contextvars.ContextVar[Optional[StepsRan]] = contextvars.ContextVar("agentenv_steps_ran", default=None)


def step_dispatched(step_id: str) -> None:
    """Note that the attempt the running ``run_recorded`` block records dispatched ``step_id``, again for a retry. A
    worker that runs a task's steps itself calls this and ``step_ended`` around each, as ``Task.run`` does."""
    if (ran := _STEPS_RAN.get()) is not None:
        ran.dispatched.add(step_id)
        ran.ended.discard(step_id)


def step_ended(step_id: str, raised: Optional[BaseException] = None) -> None:
    """Note how ``step_id``'s dispatch ended: it reached its end unless it ``raised`` other than a verdict."""
    if (ran := _STEPS_RAN.get()) is not None and (raised is None or isinstance(raised, VERDICTS)):
        ran.ended.add(step_id)


_READ_KINDS = {"env": registry_name(ENVS), "artifact": registry_name(ARTIFACTS)}


def started_runtime(attempt_epoch: int, steps: Sequence[TaskStep]) -> RunRuntime:
    """The runtime of an attempt this process starts, with its steps' types; ``finished_records`` adds the other types
    the run used."""
    return RunRuntime(
        attempt_epoch=attempt_epoch,
        packages={name: installed(name) for name in CORE},
        python=platform.python_version(),
        plugins={name: InstalledPlugin(version, install_origin(name)) for name, version in installed_plugins().items()},
        config_selected_by=get_config().config_found_by(),
        types={registry_name(TASK_STEPS): {step.type: distribution_of(type(step)) for step in steps}},
    )


def started_lock(task: "Task", steps: Sequence[TaskStep], context: TaskStepContext, attempt_epoch: int) -> RunLock:
    """The lock of an attempt this process starts: its intent and its verifiers as they stand at the start, the run's
    scrubbed values redacted from their overrides and settings. ``steps`` are the task's steps, its seed applied;
    ``task`` the task as stored, whose content its hash names."""
    user_overrides = context.metadata.get("user_overrides") or {}
    overrides = run_overrides(user_overrides, agent_model=context.agent_model,
                              agent_artifact_id=context.agent_artifact_id)
    return RunLock(
        attempt_epoch=attempt_epoch,
        intent=RunIntent(
            task_id=task.id,
            task_version=task.version,
            content_hash=content_hash(task),
            steps_hash=steps_hash(steps),
            trajectory_formats=_prescribed(context),
            pins=checked_pins(user_overrides.get(PINS_KEY)),
            roles=role_models(overrides),
            overrides=context.scrub(recorded_overrides(overrides)),
            result_rules_version=RESULT_RULES_VERSION,
            sandbox_defaults=_asked_sandboxes(),
        ),
        verifiers={step.id: VerifierRecord(step.type, distribution_of(type(step)), distribution_version(type(step)),
                                           context.scrub(step.recorded_settings(context)))
                   for step in steps if isinstance(step, VerifierTaskStep)},
    )


def _asked_sandboxes() -> Optional[dict[str, str]]:
    """The sandbox provider specs the config asks for; None, logged, when they can't be read."""
    try:
        return sandbox_defaults()
    except Exception:
        logger.warning("The sandbox providers the config asks for couldn't be recorded", exc_info=True)
        return None


def _prescribed(context: TaskStepContext) -> Optional[list[str]]:
    """The trajectory formats the run prescribes; None when its override or config names them wrongly, which fails the
    step that prescribes them, not the record of the rest."""
    try:
        return list(prescribed_formats(context))
    except (StepContextError, ConfigError):
        return None


def steps_hash(steps: Sequence[TaskStep]) -> str:
    """A hash of the steps as this run runs them, its seed applied, beside the task's own content hash: two runs of one
    task with different seeds ask different things of their agents, which this tells apart without recording the
    seed's values."""
    return "sha256:" + hashlib.sha256(canonical_json([step.to_dict() for step in steps])).hexdigest()


def finished_records(runtime: RunRuntime, lock: RunLock, reads: Iterable[Read], context: TaskStepContext,
                     ran: Optional[StepsRan] = None, steps: Sequence[TaskStep] = (), stopped: bool = False,
                     deployments: Optional[Deployments] = None) -> tuple[RunRuntime, RunLock]:
    """The attempt's records once its run ends: in its lock, ``reads``, every entity version it read; each verifier
    whose grade graded, neither failed nor skipped, with the settings its grade records (``graded_settings``, the run's
    scrubbed values redacted), which a judge completes as it calls; and, from ``ran``, the steps it ran in the order of
    ``steps`` and whether each reached its end, which it didn't when the block was ``stopped`` (an exception other than
    a verdict, or a cancel), both left None when no step was noted and the block wasn't stopped, as for a worker that
    doesn't note its steps; and, as its evidence, the sandboxes its deployments ran on (``ran_on``), with the
    ``deployments`` it noted and didn't keep in its context and the images it noted they ran, None without them, as for
    a caller that doesn't record them. In its runtime, the types of the envs, artifacts and providers it used, every
    sandbox's provider among them."""
    reads = list(reads)
    sandboxes = None if deployments is None else _evidence(context, deployments)
    types = {group: dict(found) for group, found in runtime.types.items()}
    for read in reads:
        if (group := _READ_KINDS.get(str(read.kind))) and read.type and read.cls is not None:
            types.setdefault(group, {})[read.type] = distribution_of(read.cls)
    for group, used in ((registry_name(SANDBOX_PROVIDERS), _sandbox_types(context, sandboxes or ())),
                        (registry_name(ENV_PROVIDERS), _env_provider_types(context))):
        for name, impl in used.items():
            types.setdefault(group, {})[name] = distribution_of(impl) if impl is not None else None
    grades = context.metadata.get(GRADES_KEY) or {}
    verifiers = {step_id: (dataclasses.replace(verifier,
                                               graded_settings=context.scrub(grades[step_id].get("verifier_settings")))
                           if _graded_in(grades.get(step_id), lock.attempt_epoch) else verifier)
                 for step_id, verifier in lock.verifiers.items()}
    steps_run, completed = None, None
    if ran is not None and (ran.dispatched or stopped):
        steps_run = [step.id for step in steps if step.id in ran.dispatched]
        completed = not stopped and ran.dispatched <= ran.ended
    return (dataclasses.replace(runtime, types=types, stage=Stage.FINISHED),
            dataclasses.replace(lock, verifiers=verifiers, reads=read_records(reads), steps_run=steps_run,
                                completed=completed, sandboxes=sandboxes, stage=Stage.FINISHED))


def _graded_in(grade: Any, attempt_epoch: int) -> bool:
    """Whether ``grade`` graded and was written by the attempt that started under ``attempt_epoch`` or a retry within
    it, which runs under a later epoch; not one a resume restored from an earlier attempt, nor one that names no epoch.
    A grade that failed or was skipped records only the settings its calls had filled in, if any, by then."""
    if not isinstance(grade, dict) or grade.get("verifier_status") != VerifierStatus.GRADED.value:
        return False
    epoch = grade.get("attempt_epoch")
    return isinstance(epoch, int) and epoch >= attempt_epoch


def read_records(reads: Iterable[Read]) -> list[ReadRecord]:
    """Each read as its lock lists it, by kind, id and version. ``reads`` are distinct already
    (``entity.pins.Reads``), each carrying whether it was read at its latest or through an alias."""
    records = [ReadRecord(str(read.kind), read.id, read.version, read.type, read.asked is None, read.alias,
                          read.image_identity) for read in reads]
    return sorted(records, key=lambda record: (record.kind, record.id, record.version))


def ran_on(context: TaskStepContext, deployments: Optional[Deployments] = None) -> list[SandboxRecord]:
    """Every sandbox the deployments of a run ran on, each once: every sandbox its context records, as teardown finds
    them (``recorded_sandboxes``: its deployed sandboxes, every sandbox an env's record names, a multi env's computers
    among them, its agents', one installed into another deployment's sandbox being that deployment's, and those a retry
    rolled back), each named as the deployment its context keeps names it, None for one a retry rolled back; then the
    ``deployments`` it noted and kept out of its context; each with the images ``deployments`` noted its containers
    ran, the last noted for each container by its service, so two stacks sharing a sandbox keep one image a service.
    Without ``deployments``, as for a caller that doesn't note them, none has images."""
    names: dict[str, str] = {}
    for sandbox in context.deployed_sandboxes:
        names.setdefault(sandbox.sandbox_id, sandbox.sandbox_name)
    for env in context.deployed_envs:
        for sandbox_id, _ in env_sandbox_ids(env):
            names.setdefault(sandbox_id, env.env_id)
    for agent in context.deployed_agents:
        if agent.sandbox_id:
            names.setdefault(agent.sandbox_id, agent.agent_name)
    records = {r.sandbox_id: SandboxRecord(r.slot, names.get(r.sandbox_id), r.sandbox_id, r.sandbox_type)
               for r in recorded_sandboxes(context)}
    for d in deployments or ():
        records.setdefault(d.sandbox_id, SandboxRecord(d.kind, d.name, d.sandbox_id, d.sandbox_type))
    if deployments is None:
        return list(records.values())
    images: dict[str, dict[str, ImageRecord]] = {}
    for noted in deployments.images:
        image = noted.image
        images.setdefault(noted.sandbox_id, {})[noted.service] = ImageRecord(
            noted.service, image.reference, image.digest, image.source and str(image.source), image.identity)
    return [dataclasses.replace(record, images=tuple(images.get(record.sandbox_id, {}).values()))
            for record in records.values()]


def _evidence(context: TaskStepContext, deployments: Deployments) -> Optional[list[SandboxRecord]]:
    """``ran_on``; None, logged, when it can't be made, the rest of the attempt's records kept."""
    try:
        return ran_on(context, deployments)
    except Exception:
        logger.warning("The sandboxes an attempt ran on couldn't be recorded", exc_info=True)
        return None


@contextlib.asynccontextmanager
async def run_recorded(instance_id: Optional[str], task: "Task", steps: Sequence[TaskStep],
                       context: TaskStepContext, attempt_epoch: int) -> AsyncIterator[None]:
    """Record the attempt's start on ``instance_id``, list every entity the block reads, every sandbox it creates and
    every step it notes (``step_dispatched``, ``step_ended``), and record those when the block ends, however it ends.
    Without an instance, as when registering the run failed, the block runs unrecorded. Neither write is awaited, so the
    block's cancel and its end are the run's own."""
    started = _started(instance_id, task, steps, context, attempt_epoch) if instance_id else None
    if started is None:
        yield
        return
    runtime, lock = started
    _write(instance_id, runtime, lock)
    ran, stopped = StepsRan(), True
    token = _STEPS_RAN.set(ran)
    with recording() as reads, recording_deployments() as deployments:
        try:
            yield
            stopped = False
        except VERDICTS:
            stopped = False
            raise
        finally:
            _STEPS_RAN.reset(token)
            try:
                runtime, lock = finished_records(runtime, lock, reads, context, ran, steps, stopped, deployments)
            except Exception:
                logger.warning("What attempt %s of %s ran couldn't be recorded at its end", attempt_epoch, instance_id,
                               exc_info=True)
            else:
                _write(instance_id, runtime, lock)


def _write(instance_id: str, runtime: RunRuntime, lock: RunLock) -> None:
    """Write the attempt's records on the record writers, to the document store the run writes to, resolved now, in the
    run's context: a write may land after the run returns and its caller leaves its ``namespace_routing`` block, and an
    ``@local`` run's records must still go to the local stores. A write that fails is logged by
    ``record_run_records``, and one that can't be queued, as when no writer thread can start, here."""
    try:
        docs = get_config().get_document_store()
        write_record(functools.partial(contextvars.copy_context().run, record_run_records, instance_id, runtime, lock,
                                       docs))
    except Exception:
        logger.warning("The %s records of attempt %s of %s couldn't be queued", lock.stage, lock.attempt_epoch,
                       instance_id, exc_info=True)


def _started(instance_id: str, task: "Task", steps: Sequence[TaskStep], context: TaskStepContext,
             attempt_epoch: int) -> Optional[tuple[RunRuntime, RunLock]]:
    """The attempt's started records, made on the event loop, which reads installed metadata and the context but no
    store; None, logged, when they can't be made, so the run goes on unrecorded."""
    try:
        return started_runtime(attempt_epoch, steps), started_lock(task, steps, context, attempt_epoch)
    except Exception:
        logger.warning("What attempt %s of %s runs couldn't be recorded", attempt_epoch, instance_id, exc_info=True)
        return None


def _sandbox_types(context: TaskStepContext, ran_on: Iterable[SandboxRecord]) -> dict[str, Any]:
    """The sandbox types of the deployments its context records, as a resume's from an earlier attempt, and of every
    sandbox the run ran on, each with its provider's ``module:Class`` or class as its registry holds it; None for one
    this process doesn't register."""
    names = {d.sandbox_type for d in [*context.deployed_sandboxes, *context.deployed_agents] if d.sandbox_type}
    names |= {d.sandbox_type for d in context.deployed_envs if getattr(d, "sandbox_type", None)}
    names |= {r.type for r in ran_on if r.type}
    registry = get_config().sandbox_registry()
    return {name: (registry.get(name) or {}).get("impl") for name in sorted(names)}


def _env_provider_types(context: TaskStepContext) -> dict[str, Any]:
    """The env provider types the run deployed through, each with its registered class; None for one this process
    doesn't register."""
    names = sorted({d.env_provider_type for d in context.deployed_envs if d.env_provider_type})
    registry = get_config().env_provider_registry()
    return {name: registry.get(name) for name in names}
