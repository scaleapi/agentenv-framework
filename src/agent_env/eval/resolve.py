"""Plan-time resolution of an eval instance: before its first run, the version of every env, agent and artifact its
tasks' runs read, and the model each role asks for, recorded as its intent lock (``agent_env.eval.lock``) and handed to
each run as its pins (``agent_env.entity.pins``). Every run of the instance, every replica and every resume, then reads
the same versions, even when newer ones are published meanwhile.

A task's refs are those its steps' types declare (``entity_refs``), in the fields its runs read (``run_fields``); the
configured default agent for each agent field a step leaves unset; the agent image a run's ``agent_artifact_id`` names;
and, for a task that deploys an env, the infra envs a deploy runs on. Reading a ref loads its children, and those
reads are recorded too, so a composite entity's whole tree is in the lock, and a child stored without a version is
pinned like any other read at its latest. A ref resolves once per instance, so every task naming it reads one version.
A ref a task also writes isn't read, nor pinned, and one missing from the store is recorded as missing; an installed
bundle's alias is read but not pinned, its version being the installed bundle's.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from importlib.metadata import PackageNotFoundError, version as package_version
from typing import Any, Mapping, Optional, Sequence
from urllib.parse import urlsplit, urlunsplit

from agent_env.a2a_agent import A2AAgent
from agent_env.artifact import Artifact
from agent_env.config import gateway_env_id, get_config, run_env_ids
from agent_env.config.errors import ConfigError
from agent_env.config.model import ModelRole, endpoint_host
from agent_env.config.runtime import service_db_env_id, website_browser_env_id
from agent_env.entity.pins import PINNED_KINDS, PINS_KEY, Read, recording
from agent_env.entity.refs import EntityKind, RefRole, default_agent_refs, ref_sites
from agent_env.env.env import Env
from agent_env.eval.lock import IntentLock, LockedRead, RoleModel, TaskLock, Unread, UnreadRef
from agent_env.store.base import NotFoundError
from agent_env.store.routing import local_namespace, run_scope
from agent_env.task import Task
from agent_env.task.result import RESULT_RULES_VERSION
from agent_env.task_step.context import TaskStepContext, strip_redacted_keys
from agent_env.utils.canonical import canonical_json

PACKAGES = ("agentenv-framework", "agentenv-framework-protocol")
# The overrides naming a model endpoint, which a lock records as a host alone.
ENDPOINT_OVERRIDES = ("litellm_base_url", "judge_litellm_base_url")

_GETTERS = {EntityKind.ENV: Env.get, EntityKind.AGENT: A2AAgent.get, EntityKind.ARTIFACT: Artifact.get}

Ref = tuple[EntityKind, str, Optional[int]]


@dataclass
class Resolution:
    """An eval instance's intent lock and its tasks' locks, by ``(task_id, task_version)``."""

    intent_lock: IntentLock
    task_locks: dict[tuple[str, int], TaskLock]

    def run_overrides(self, task: Task, user_overrides: Mapping[str, Any]) -> dict[str, Any]:
        """``user_overrides`` for a run of ``task``, with its pins."""
        return {**user_overrides, PINS_KEY: self.task_locks[(task.id, task.version)].pins}


def resolve(tasks: Sequence[tuple[Task, bool]], user_overrides: Mapping[str, Any], *,
            agent_model: Optional[str] = None, agent_artifact_id: Optional[str] = None) -> Resolution:
    """Resolve each ``(task, floating)``, ``floating`` when the eval named no version for it, as its runs with
    ``user_overrides``, ``agent_model`` and ``agent_artifact_id`` would read it, and the intent they share."""
    resolver = _Resolver()
    locks = {(task.id, task.version): resolver.task_lock(task, floating, user_overrides, agent_artifact_id)
             for task, floating in tasks}
    return Resolution(intent_lock(user_overrides, agent_model=agent_model, agent_artifact_id=agent_artifact_id),
                      locks)


def content_hash(task: Task) -> str:
    """A hash of what the task runs, without its id and version, which its lock records beside it: a version that
    republishes the same content hashes the same."""
    content = {key: value for key, value in task.to_dict().items() if key not in ("id", "version")}
    return "sha256:" + hashlib.sha256(canonical_json(content)).hexdigest()


def intent_lock(user_overrides: Mapping[str, Any], *, agent_model: Optional[str] = None,
                agent_artifact_id: Optional[str] = None) -> IntentLock:
    """The intent every run shares: each role's model and endpoint host, the overrides, the result rules version and
    the package versions."""
    overrides = {key: value for key, value in user_overrides.items() if key != PINS_KEY}
    overrides.update({key: value for key, value in (("agent_model", agent_model),
                                                    ("agent_artifact_id", agent_artifact_id)) if value})
    return IntentLock(roles=_roles(overrides), overrides=_recorded_overrides(overrides),
                      result_rules_version=RESULT_RULES_VERSION, packages=_packages())


def _roles(overrides: Mapping[str, Any]) -> dict[str, RoleModel]:
    config = get_config()
    try:
        configured = config.get_litellm_base_url()
    except ConfigError:
        configured = None
    solver_base = overrides.get("litellm_base_url") or configured
    runs = {ModelRole.SOLVER: (overrides.get("agent_model"), solver_base),
            ModelRole.USER_SIMULATOR: (overrides.get("user_model"), solver_base),
            ModelRole.JUDGE: (overrides.get("judge_model"), overrides.get("judge_litellm_base_url") or solver_base)}
    roles = {}
    for role, (run, base) in runs.items():
        resolved = config.resolve_model(role, run=run)
        roles[role.value] = RoleModel(resolved.model, None if resolved.source is None else str(resolved.source),
                                      endpoint_host(base))
    return roles


def _recorded_overrides(overrides: Mapping[str, Any]) -> dict[str, Any]:
    """``overrides`` without secrets, at any depth (a step's ``step_params`` included): each endpoint override as its
    host, and no URL with a user or password in it."""
    return _without_credentials(strip_redacted_keys(dict(overrides)))


def _without_credentials(value: Any, key: Optional[str] = None) -> Any:
    if isinstance(value, Mapping):
        return {k: _without_credentials(v, k) for k, v in value.items()}
    if isinstance(value, list):
        return [_without_credentials(v) for v in value]
    if not isinstance(value, str):
        return value
    if key in ENDPOINT_OVERRIDES and (host := endpoint_host(value)):
        return host
    try:
        parts = urlsplit(value)
    except ValueError:
        return value
    if parts.scheme and "@" in parts.netloc:
        return urlunsplit(parts._replace(netloc=parts.netloc.rpartition("@")[2]))
    return value


def _packages() -> dict[str, Optional[str]]:
    versions = {}
    for name in PACKAGES:
        try:
            versions[name] = package_version(name)
        except PackageNotFoundError:
            versions[name] = None
    return versions


class _Resolver:
    """Resolves refs once per instance: the reads each made, by namespace and ref, None for a ref the store lacks.
    Every id read at its latest is pinned as its read lands, in its namespace, so every later read of it, a sibling
    child's in the same load included, reads the same version."""

    def __init__(self) -> None:
        self._resolved: dict[tuple[Optional[str], EntityKind, str, Optional[int]], Optional[list[Read]]] = {}
        self._pins: dict[Optional[str], dict[str, dict[str, int]]] = {}

    def task_lock(self, task: Task, floating: bool, user_overrides: Mapping[str, Any],
                  agent_artifact_id: Optional[str]) -> TaskLock:
        refs, written, undeclared = task_refs(task, user_overrides, agent_artifact_id)
        reads: dict[tuple[str, str, int], LockedRead] = {}
        unread: dict[tuple[str, str], UnreadRef] = {}
        namespace = local_namespace(task.id)
        pins = self._pins.setdefault(namespace, {})
        with run_scope(task.id), run_env_ids(user_overrides):
            for kind, entity_id, asked in refs:
                if (kind, entity_id) in written:
                    unread[(str(kind), entity_id)] = UnreadRef(str(kind), entity_id, Unread.WRITTEN)
                    continue
                made = self._read(namespace, kind, entity_id, asked)
                if made is None:
                    unread.setdefault((str(kind), entity_id), UnreadRef(str(kind), entity_id, Unread.MISSING))
                for read in made or []:
                    key = (str(read.kind), read.id, read.version)
                    pinned = (read.asked is None and not read.alias and (read.kind, read.id) not in written
                              and pins.get(str(read.kind), {}).get(read.id) == read.version)
                    held = reads.get(key)
                    reads[key] = LockedRead(*key, pinned=pinned or bool(held and held.pinned),
                                            alias=read.alias or bool(held and held.alias))
        return TaskLock(task.id, task.version, content_hash(task), floating,
                        reads=[reads[key] for key in sorted(reads)], unread=[unread[key] for key in sorted(unread)],
                        undeclared_steps=undeclared)

    def _read(self, namespace: Optional[str], kind: EntityKind, entity_id: str,
              asked: Optional[int]) -> Optional[list[Read]]:
        key = (namespace, kind, entity_id, asked)
        if key not in self._resolved:
            with recording(self._pins.setdefault(namespace, {})) as reads:
                try:
                    _GETTERS[kind](entity_id, asked)
                except NotFoundError:
                    reads = None
            self._resolved[key] = reads
        return self._resolved[key]


def task_refs(task: Task, user_overrides: Mapping[str, Any],
              agent_artifact_id: Optional[str] = None) -> tuple[list[Ref], set[tuple[EntityKind, str]], list[str]]:
    """The env, agent and artifact refs a run of ``task`` with ``user_overrides`` reads, in order and each once; the ids
    it writes; and the ids of its steps whose types declare no refs."""
    run = TaskStepContext(metadata={"user_overrides": dict(user_overrides)})
    refs: dict[Ref, None] = {}
    written: set[tuple[EntityKind, str]] = set()
    undeclared: list[str] = []
    deploys = False
    for step in task.steps:
        declared = type(step).entity_refs
        if declared is None:
            undeclared.append(step.id)
            continue
        data = step.run_fields(run)
        for site in ref_sites(declared, data):
            if site.ref.kind in PINNED_KINDS and isinstance(site.value, str):
                if site.ref.role is RefRole.OUTPUT:
                    written.add((site.ref.kind, site.value))
                else:
                    refs[(site.ref.kind, site.value, site.version)] = None
        if default_agent_refs(declared, data):
            refs[(EntityKind.AGENT, get_config().get_default_a2a_agent_id(), None)] = None
        deploys = deploys or step.deploys_env() is not None
    if agent_artifact_id:
        refs[(EntityKind.ARTIFACT, agent_artifact_id, None)] = None
    if deploys:
        config = get_config()
        with run_env_ids(user_overrides):
            for env_id in (gateway_env_id(config), service_db_env_id(config), website_browser_env_id(config)):
                refs[(EntityKind.ENV, env_id, None)] = None
    return list(refs), written, undeclared


def pinned_lines(resolution: Resolution) -> list[str]:
    """What a resolution pinned and what it couldn't, for a command to print before its runs start."""
    locks = resolution.task_locks.values()
    pinned = {(kind, entity_id) for lock in locks for kind, ids in lock.pins.items() for entity_id in ids}
    lines = [f"Pinned {len(pinned)} env, agent and artifact version(s) read at their latest, for every run"]
    if missing := sorted({f"{ref.kind} {ref.id}" for lock in locks for ref in lock.unread if ref.why == Unread.MISSING}):
        lines.append(f"Not in the store, so each run reads what it finds: {', '.join(missing)}")
    if undeclared := sorted({f"{lock.task_id} {step}" for lock in locks for step in lock.undeclared_steps}):
        lines.append(f"Steps whose types declare no refs, so their reads aren't pinned: {', '.join(undeclared)}")
    return lines
