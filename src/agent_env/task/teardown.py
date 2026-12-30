"""Tear down the sandboxes a finished run deployed.

``teardown_run`` takes down everything a run's context records: its bare sandboxes, its envs and its agents. It
removes compute only; the instance, its outputs and the artifacts it collected stay. What has to reach the stores goes
first: the changelogs staged on its agents (``before_teardown``), the recordings the run left open, ended with fresh
grants whatever env serves them, and what each env saves as it closes (``Env.close``); a recording still open after
that is registered from what its namespace holds. Then every sandbox is terminated by id, and a local one's work
folder goes once it's down. ``agent-env run`` and ``agent-env eval run`` call it after each run, and the
``teardown_sandboxes`` step takes down part of a run the same way (``tear_down``). ``Task.run`` never does, so a
caller that keeps a run's environment up, as the hub and the worker do, owns its teardown. What a retry rolls back is
the exception: nothing the run keeps names it, so ``Task.run``'s rollback terminates it at once
(``tear_down_rolled_back``).
"""

from __future__ import annotations

import asyncio
import logging
import time
from collections.abc import Sequence
from dataclasses import dataclass
from typing import NamedTuple, Optional

from agent_env.a2a_agent.staging import drain_all, staged_changelogs
from agent_env.env.env import DeployedEnv, DeployedSandboxEnv, Env
from agent_env.env.envs._deployment import close_deployed
from agent_env.providers.env_providers.shared_box_slot import tear_down_slot_of_box
from agent_env.providers.env_providers.stack_layout import StackLayout
from agent_env.providers.sandbox_providers.local_docker.provider import remove_local_work_dir
from agent_env.providers.sandbox_providers.sandbox_provider import (
    build_sandbox_provider,
    get_agent_sandbox_provider,
    get_env_sandbox_provider,
    get_sandbox_provider,
)
from agent_env.store.routing import run_scope
from agent_env.task.interrupts import tearing_down
from agent_env.task.store import TORN_DOWN_KEY, get_task_instance_store, record_torn_down, record_usage
from agent_env.task_step.context import TaskStepContext
from agent_env.task_step.task_steps.register_env_triggers import record_executor_usage
from agent_env.task_step.task_steps.computer_recording import end_open_recordings, register_open_recordings
from agent_env.task_step.task_steps.browser.recording import (end_open_browser_recordings,
                                                             register_open_browser_recordings)

logger = logging.getLogger(__name__)

#: How long the teardown waits for env trigger executors' calls still being read before it records them, in seconds.
TEARDOWN_WAIT_SECONDS = 60

PROVIDER_CLOSE_TIMEOUT_SECONDS = 5

TERMINATE_TIMEOUT_SECONDS = 120
#: How long a rollback waits for each sandbox it rolled back to terminate before the span runs again, in seconds.
ROLLBACK_TERMINATE_TIMEOUT_SECONDS = 30
#: How often ``record_teardown`` tries its write, backing off from the first wait, in seconds.
_RECORD_ATTEMPTS, _RECORD_BACKOFF_SECONDS = 3, 0.5

#: ``context.metadata[LEFT_UP_KEY]``: the ids of the sandboxes the run's last teardown left up, as a run keeps it on its
#: instance (``record_teardown``): those it didn't reach or terminate, and those whose local folder it couldn't remove.
LEFT_UP_KEY = "left_up_sandbox_ids"


class RecordedSlot(NamedTuple):
    """The slot of shared box ``box_id`` one deploy claimed, as ``claim``."""

    layout: StackLayout
    box_id: str
    claim: str


class RecordedSandbox(NamedTuple):
    sandbox_id: str
    sandbox_type: Optional[str]  # the backend that made it; None leaves it to the slot's configured provider
    slot: str  # "sandbox", "env" or "agent"
    shared_box_slot: Optional[RecordedSlot] = None

    @property
    def key(self) -> str:
        """What ``TORN_DOWN_KEY`` and ``LEFT_UP_KEY`` name it by: its sandbox id, or for a slot of a shared box the id,
        the slot's compose project and the deploy's claim, as a run takes down the slot, never the box another of its
        slots may still be on, and a deploy its run made into the slot again is another to take down."""
        if self.shared_box_slot is None:
            return self.sandbox_id
        return f"{self.sandbox_id}#{self.shared_box_slot.layout.compose_project}#{self.shared_box_slot.claim}"


@dataclass(frozen=True)
class TeardownReport:
    terminated: tuple[RecordedSandbox, ...] = ()
    failed: tuple[tuple[RecordedSandbox, str], ...] = ()  # each with why
    left: tuple[RecordedSandbox, ...] = ()  # not reached, because the teardown was stopped

    @property
    def still_up(self) -> tuple[RecordedSandbox, ...]:
        """What may still be running: what failed to terminate and what the teardown didn't reach."""
        return (*(sandbox for sandbox, _ in self.failed), *self.left)

    @classmethod
    def skipped(cls, context: TaskStepContext) -> TeardownReport:
        """A teardown that didn't start: everything ``context`` records that's still up is left."""
        return cls(left=_pending(context, recorded_sandboxes(context)))


def recorded_still_up(context: TaskStepContext) -> tuple[RecordedSandbox, ...]:
    """Every sandbox ``context`` records that may still be up: not torn down, or left up by its last teardown."""
    left = set(context.metadata.get(LEFT_UP_KEY) or [])
    return tuple(sandbox for sandbox in recorded_sandboxes(context)
                 if sandbox in _pending(context, [sandbox]) or sandbox.key in left)


def recorded_sandboxes(context: TaskStepContext) -> tuple[RecordedSandbox, ...]:
    """Every sandbox ``context`` records, once each, including those a retry rolled back, which only its
    ``retry_resets`` marker still names. An agent placed on another record's sandbox shares its id, so the
    sandbox is attributed to whichever made it; on a shared box, to its slots, as the run never ends the box."""
    found: dict[str, RecordedSandbox] = {}
    for sandbox in (*_deployed(context), *_rolled_back(context)):
        found.setdefault(sandbox.key, sandbox)
    boxes = {sandbox.sandbox_id for sandbox in found.values() if sandbox.shared_box_slot is not None}
    return tuple(sandbox for sandbox in found.values()
                 if sandbox.shared_box_slot is not None or sandbox.sandbox_id not in boxes)


async def tear_down_rolled_back(context: TaskStepContext) -> TeardownReport:
    """Terminate the sandboxes ``context``'s retries rolled back that aren't torn down yet, each within
    ``ROLLBACK_TERMINATE_TIMEOUT_SECONDS``, and record them as torn down on its instance, so the run's teardown and
    ``recorded_still_up`` pass them by. A runner calls it once its undo has landed, before the span runs again. Only a
    ``retry_resets`` marker still names them (never one a surviving record names: ``_rolled_back_sandboxes``), so no
    env is closed and no recording ended first. One that fails to terminate is logged and left to the run's teardown,
    and so is a local one's work folder, which that removes as it does any sandbox torn down before it, so the span waits
    only for the terminates. Never raises but on cancellation."""
    sandboxes = _pending(context, [*{sandbox.key: sandbox for sandbox in _rolled_back(context)}.values()])
    if not sandboxes:
        return TeardownReport()
    before = set(context.metadata.get(TORN_DOWN_KEY) or [])
    terminated: list[RecordedSandbox] = []
    failed: list[tuple[RecordedSandbox, str]] = []
    await _take_down(context, sandboxes, ROLLBACK_TERMINATE_TIMEOUT_SECONDS, terminated, failed, folders=False)
    if context.instance_id and (ids := [i for i in context.metadata.get(TORN_DOWN_KEY) or [] if i not in before]):
        await record_torn_down(context.instance_id, ids)
    logger.info("Rolled back sandboxes terminated: %s; left to the run's teardown: %s",
                [sandbox.key for sandbox in terminated], [sandbox.key for sandbox, _ in failed])
    return TeardownReport(tuple(terminated), tuple(failed))


def _deployed(context: TaskStepContext) -> list[RecordedSandbox]:
    """The sandboxes ``context``'s deployed sandbox, env and agent records name."""
    found = [RecordedSandbox(sandbox.sandbox_id, sandbox.sandbox_type, "sandbox")
             for sandbox in context.deployed_sandboxes]
    found += [sandbox for env in context.deployed_envs for sandbox in env_records(env)]
    found += [RecordedSandbox(agent.sandbox_id, agent.sandbox_type, "agent")
              for agent in context.deployed_agents if agent.sandbox_id]
    return found


def _rolled_back(context: TaskStepContext) -> list[RecordedSandbox]:
    """The sandboxes ``context``'s ``retry_resets`` markers name."""
    found = []
    for reset in context.metadata.get("retry_resets") or []:
        gone = reset.get("rolled_back_sandboxes") or {}
        found += [RecordedSandbox(sandbox["sandbox_id"], sandbox["sandbox_type"], "sandbox")
                  for sandbox in gone.get("deployed_sandboxes") or []]
        found += [RecordedSandbox(sandbox_id, sandbox_type, "env",
                                  env_record_slot(env) if sandbox_id == env["sandbox_id"] else None)
                  for env in gone.get("deployed_envs") or []
                  for sandbox_id, sandbox_type in _sandbox_ids_of(env["sandbox_id"], env["sandbox_type"],
                                                                  env["sandbox_ids"])]
        found += [RecordedSandbox(agent["sandbox_id"], agent["sandbox_type"], "agent")
                  for agent in gone.get("deployed_agents") or []]
    return found


def env_records(env: DeployedEnv) -> list[RecordedSandbox]:
    """The sandboxes one deployed env record names, its own sandbox as the slot it holds when that is a shared box's."""
    slot = _slot_of(env.env_id, getattr(env, "stack_layout", None), getattr(env, "slot_claim", None))
    return [RecordedSandbox(sandbox_id, sandbox_type, "env",
                            slot if sandbox_id == env.sandbox_id else None)
            for sandbox_id, sandbox_type in env_sandbox_ids(env)]


def env_record_slot(record: dict) -> Optional[RecordedSlot]:
    """The slot of a shared box a stored env record, or a rollback's copy of one, kept (``_slot_of``)."""
    return _slot_of(record.get("env_id"), record.get("stack_layout"), record.get("slot_claim"))


def _slot_of(env_id: Optional[str], stack_layout: object, slot_claim: object) -> Optional[RecordedSlot]:
    """The slot of a shared box an env record kept, or None. A damaged one, or one without its box and claim, is logged
    and read as none, so the box's terminate is refused and the sandbox reported still up rather than the teardown
    failing."""
    try:
        layout = StackLayout.from_record(stack_layout)
    except ValueError as e:
        logger.warning("teardown: env %s's recorded stack layout can't be read, so its slot isn't released: %s", env_id, e)
        return None
    if not layout.is_slot:
        return None
    box_id, claim = (slot_claim.get("box_id"), slot_claim.get("claim")) if isinstance(slot_claim, dict) else (None, None)
    if not (isinstance(box_id, str) and box_id and isinstance(claim, str) and claim):
        logger.warning("teardown: env %s's slot %s names no shared box and claim, so it isn't released: %r", env_id,
                       layout.compose_project, slot_claim)
        return None
    return RecordedSlot(layout, box_id, claim)


def sandbox_ids(record) -> list[str]:
    """The ids of the sandboxes behind one deployed env, agent or bare sandbox record."""
    if isinstance(record, DeployedEnv):
        return [sandbox_id for sandbox_id, _ in env_sandbox_ids(record)]
    return [record.sandbox_id] if record.sandbox_id else []


async def teardown_run(context: TaskStepContext, *, timeout: float = TERMINATE_TIMEOUT_SECONDS) -> TeardownReport:
    """Take down everything ``context`` records, as ``tear_down`` does, once the changelogs staged on its agents have
    reached the stores.

    Best-effort: a failure is logged and reported, never raised. A sandbox already torn down, by a
    ``teardown_sandboxes`` step or an earlier call, isn't terminated again, though a local one's folder
    still goes. Under ``Interrupts.gather`` the first signal spares it. Cancelling it stops it early: it
    returns what it reached, with the rest in ``left``, rather than raising."""
    tearing_down()
    try:
        await before_teardown(context, timeout)
    except asyncio.CancelledError:
        return TeardownReport.skipped(context)
    return await tear_down(context, recorded_sandboxes(context), context.deployed_envs, timeout=timeout)


async def _end_recordings(context: TaskStepContext, env_ids: list[str], timeout: float) -> None:
    """End the recordings the run left open on ``env_ids``, its computers' and its browsers', within ``timeout``."""
    try:
        async with asyncio.timeout(timeout):
            await end_open_recordings(context, env_ids)
            await end_open_browser_recordings(context, env_ids)
    except TimeoutError:
        logger.warning("teardown: the run's open recordings weren't all ended within %gs", timeout)


async def tear_down(context: TaskStepContext, sandboxes: Sequence[RecordedSandbox], envs: Sequence[DeployedEnv], *,
                    timeout: float) -> TeardownReport:
    """Record what ``envs``' trigger executors spent (``record_executor_usage``), waiting up to
    ``TEARDOWN_WAIT_SECONDS`` for replies still being read while it ends the recordings the run left open
    on them, its computers' and its browsers', with fresh grants, then close each
    env still up, register any recording still open from its namespace, then terminate each of ``sandboxes`` by id, all at once and each within
    ``timeout`` seconds, and remove a local one's work folder once it's down. A close that fails is logged: its env's sandboxes are terminated by id regardless, which leaves one the
    close took down as it is. Cancelling it returns what it reached, with the rest in ``left``."""
    pending = _pending(context, sandboxes)
    up = {sandbox.key for sandbox in pending}
    env_ids = [env.env_id for env in envs]
    try:
        executors, _ = await asyncio.gather(
            record_executor_usage(context, envs, wait_seconds=TEARDOWN_WAIT_SECONDS),
            _end_recordings(context, env_ids, timeout))
        if executors and context.instance_id:
            await record_usage(context.instance_id, executors)
        await asyncio.gather(*(_close(env, timeout) for env in envs
                               if any(sandbox.key in up for sandbox in env_records(env))))
        await asyncio.to_thread(register_open_recordings, context, env_ids)
        await asyncio.to_thread(register_open_browser_recordings, context, env_ids)
    except asyncio.CancelledError:
        return TeardownReport(left=pending)
    terminated: list[RecordedSandbox] = []
    failed: list[tuple[RecordedSandbox, str]] = []
    try:
        await _take_down(context, sandboxes, timeout, terminated, failed)
    except asyncio.CancelledError:
        pass
    reached = {sandbox.key for sandbox in terminated} | {sandbox.key for sandbox, _ in failed}
    return TeardownReport(tuple(terminated), tuple(failed), tuple(s for s in pending if s.key not in reached))


async def _take_down(context: TaskStepContext, sandboxes: Sequence[RecordedSandbox], timeout: float,
                     terminated: list[RecordedSandbox], failed: list[tuple[RecordedSandbox, str]], *,
                     folders: bool = True) -> None:
    """Terminate each of ``sandboxes`` not torn down yet by id, all at once and each within ``timeout`` seconds, adding
    it to ``context``'s ``TORN_DOWN_KEY``, and with ``folders`` remove a local one's work folder once it's down, one
    torn down already included. Fills ``terminated`` and ``failed``, each failure with why, so a caller that cancels it
    keeps what it reached."""
    pending = _pending(context, sandboxes)

    async def take_down(sandbox: RecordedSandbox) -> None:
        if sandbox not in pending:  # torn down already: only a local one's folder can be left
            if folders and (why := await _remove_folder(sandbox)):
                failed.append((sandbox, why))
            return
        try:
            async with asyncio.timeout(timeout):
                on_this_machine = await terminate(sandbox)
        except Exception as e:
            reason = f"timed out after {timeout:g}s" if isinstance(e, TimeoutError) else _described(e)
            logger.warning("teardown: %s (%s) was not terminated: %s", sandbox.sandbox_id, kind(sandbox), reason)
            failed.append((sandbox, reason))
            return
        context.metadata[TORN_DOWN_KEY] = [*context.metadata.get(TORN_DOWN_KEY, []), sandbox.key]
        if on_this_machine and folders and (why := await _remove_folder(sandbox)):
            failed.append((sandbox, why))
        else:
            terminated.append(sandbox)

    await asyncio.gather(*(take_down(sandbox) for sandbox in sandboxes))


def record_teardown(instance_id: str, context: TaskStepContext, report: TeardownReport, attempt_epoch: int) -> None:
    """Keep on ``instance_id``, where its run's records go, the context its teardown ended with and what that left up
    (``LEFT_UP_KEY``), so ``agent-env task teardown`` finds what's still up, unless a later attempt owns the instance
    (``record_teardown_sync``). Retried, and a write that keeps failing is logged, not raised."""
    context.metadata[LEFT_UP_KEY] = [sandbox.key for sandbox in report.still_up]
    for attempt in range(_RECORD_ATTEMPTS):
        try:
            with run_scope(instance_id):
                get_task_instance_store().record_teardown_sync(instance_id, context, attempt_epoch)
            return
        except Exception as e:  # noqa: BLE001
            if attempt + 1 == _RECORD_ATTEMPTS:
                logger.warning("teardown: what instance %s left up wasn't recorded: %s", instance_id, _described(e))
            else:
                time.sleep(_RECORD_BACKOFF_SECONDS * 2 ** attempt)


def attempt_epoch(instance_id: Optional[str]) -> Optional[int]:
    """``instance_id``'s attempt epoch now, which a teardown about to start fences ``record_teardown`` with; None,
    leaving the teardown unrecorded, when there's no instance or it can't be read, which never stops the teardown."""
    if instance_id is None:
        return None
    try:
        return get_task_instance_store().get(instance_id).attempt_epoch
    except Exception as e:  # noqa: BLE001
        logger.warning("teardown: instance %s couldn't be read, so what its teardown leaves won't be recorded: %s",
                       instance_id, _described(e))
        return None


async def before_teardown(context: TaskStepContext, within: float, agent_names: Optional[list[str]] = None) -> None:
    """Drain the changelogs staged on ``agent_names``, or on every agent when None, within ``within`` seconds each."""
    for name in [None] if agent_names is None else agent_names:
        await drain_all(staged_changelogs(context.metadata, agent_name=name), within=within)


def env_sandbox_ids(env: DeployedEnv) -> list[tuple[str, Optional[str]]]:
    """Every (sandbox_id, sandbox_type) of a deployed env: its primary sandbox plus ``sandbox_ids``.

    ``sandbox_ids`` values are an id or a ``{service: id}`` dict and inherit the env's type, unless
    the key itself names a registered backend (a sandbox on another backend than the gateway's).
    """
    if not isinstance(env, DeployedSandboxEnv):  # an env outside our sandboxes owns its own lifetime
        return []
    return _sandbox_ids_of(env.sandbox_id, env.sandbox_type, env.sandbox_ids)


async def terminate(sandbox: RecordedSandbox) -> bool:
    """Terminate ``sandbox`` and say whether it ran on this machine: by id through the backend that made it, or, for
    a record that doesn't name one, through a live handle, since "not found" from a provider that didn't make the
    sandbox doesn't mean it's gone. A shared box isn't the run's to end: its ``shared_box_slot`` is torn down instead,
    which leaves the box and the other slots running, and a box that is gone or has exited took the slot with it."""
    if sandbox.sandbox_type:
        provider = build_sandbox_provider(sandbox.sandbox_type)
        try:
            if (slot := sandbox.shared_box_slot) is not None:
                await tear_down_slot_of_box(provider, sandbox.sandbox_id, slot.box_id, slot.layout, slot.claim)
            else:
                await provider.terminate_sandbox(sandbox.sandbox_id)
            return provider.ON_THIS_MACHINE
        finally:
            try:
                async with asyncio.timeout(PROVIDER_CLOSE_TIMEOUT_SECONDS):
                    await provider.close()
            except Exception as error:
                logger.warning("Closing teardown provider %s failed: %s: %s", sandbox.sandbox_type, type(error).__name__, error)
    if (slot := sandbox.shared_box_slot) is not None:
        provider = _DEFAULT_PROVIDERS[sandbox.slot]()
        await tear_down_slot_of_box(provider, sandbox.sandbox_id, slot.box_id, slot.layout, slot.claim)
        return provider.ON_THIS_MACHINE
    handle = await _DEFAULT_PROVIDERS[sandbox.slot]().get_sandbox(sandbox.sandbox_id)
    await handle.terminate()
    return handle.ON_THIS_MACHINE


def kind(sandbox: RecordedSandbox) -> str:
    """The backend a sandbox is on, as the CLI prints it."""
    return sandbox.sandbox_type or f"the configured {sandbox.slot} provider"


async def _close(deployed: DeployedEnv, timeout: float) -> None:
    """Close one env a run deployed through its type, so it ends what it runs before its sandboxes go (a computer env,
    its recordings). A type that can't close a deployment leaves them to be terminated by id."""
    try:
        async with asyncio.timeout(timeout):
            await close_deployed(deployed, type(Env.get(deployed.env_id, deployed.env_version)))
    except NotImplementedError:
        return
    except Exception as e:
        reason = f"timed out after {timeout:g}s" if isinstance(e, TimeoutError) else _described(e)
        logger.warning("teardown: env %s wasn't closed (%s); its sandboxes are terminated by id", deployed.env_id, reason)


def _pending(context: TaskStepContext, sandboxes: Sequence[RecordedSandbox]) -> tuple[RecordedSandbox, ...]:
    torn_down = set(context.metadata.get(TORN_DOWN_KEY) or [])
    return tuple(sandbox for sandbox in sandboxes if sandbox.key not in torn_down)


async def _remove_folder(sandbox: RecordedSandbox) -> str | None:
    """Remove a local sandbox's work folder, and say why when it can't be."""
    try:
        await asyncio.to_thread(remove_local_work_dir, sandbox.sandbox_id)
    except OSError as e:
        logger.warning("teardown: %s's work folder was not removed: %s", sandbox.sandbox_id, e)
        return f"terminated, but its work folder wasn't removed: {e}"
    return None


def _sandbox_ids_of(
    sandbox_id: Optional[str], sandbox_type: Optional[str], sandbox_ids: Optional[dict],
) -> list[tuple[str, Optional[str]]]:
    backends = {key for key in sandbox_ids or {} if _is_backend(key)}
    return [(i, key if key in backends else sandbox_type) for key, _, i in env_record_ids(sandbox_id, sandbox_ids)]


def env_record_ids(
    sandbox_id: Optional[str], sandbox_ids: Optional[dict],
) -> list[tuple[Optional[str], Optional[str], str]]:
    """The ``(key, service, id)`` of each sandbox an env record names: ``(None, None, sandbox_id)``, then each
    ``sandbox_ids`` key with its id, or with each ``{service: id}`` it holds. A value of any other shape names none."""
    ids = [(None, None, sandbox_id)] if sandbox_id else []
    for key, value in (sandbox_ids or {}).items():
        if isinstance(value, str):
            ids.append((key, None, value))
        elif isinstance(value, dict):
            ids.extend((key, service, v) for service, v in value.items() if isinstance(v, str))
    return ids


def _is_backend(name: str) -> bool:
    try:
        build_sandbox_provider(name)
    except Exception:
        return False
    return True


def _described(error: Exception) -> str:
    return f"{type(error).__name__}: {error}" if str(error) else type(error).__name__


_DEFAULT_PROVIDERS = {
    "agent": get_agent_sandbox_provider,
    "env": get_env_sandbox_provider,
    "sandbox": get_sandbox_provider,
}
