"""Write a planned bundle's entities, tasks and evals, reusing each version whose inputs haven't changed.

Materializing first refuses every write this release has no writer for, so nothing is written for a bundle
that can't be written whole. It needs the CLI's namespace routing, which sends ``@local`` writes to the
``@local`` namespace's store. Holding the bundle's lock, it writes the entities in the plan's order, an image
built from an entry's Dockerfile just before the entry, as its build context alone, which each deploy builds where
it runs (a sandbox on this machine with this machine's Docker). An agent's image built from a shipped agent's sources
that agent-env publishes is registered as the published image instead, which each deploy pulls by its digest, with the
build context beside it for a sandbox that can't pull it. Then it builds and preflights every task
before writing any of them, and writes the evals last, since they name the tasks. Each write goes through the
ledger, so one whose inputs haven't changed reuses the version the bundle last wrote. A reused task keeps
whatever its steps took from config when it was first written, such as a rubrics verifier's default judge
model. A dry run takes the same path, refusals, checks and preflights included, without the lock or a single
write.
"""

from __future__ import annotations

import copy
from collections.abc import Callable, Iterator, Mapping
from contextlib import contextmanager, nullcontext
from dataclasses import dataclass, replace
from typing import Any

from agent_env.a2a_agent import A2AAgent
from agent_env.artifact import Artifact
from agent_env.artifact.artifacts.docker_image import DockerImageArtifact, push_context_image
from agent_env.artifact.registry import canonical_type, get_artifact_registry
from agent_env.entity.refs import EntityKind, EntityRef, RefRole, ref_sites
from agent_env.env import Env
from agent_env.env.envs.computer.env import ComputerEnv
from agent_env.env.envs.computer.utils import composer
from agent_env.env.envs.computer.utils.composed import BUILT, stale
from agent_env.env.envs.computer.utils.composer import Composing
from agent_env.env.registry import get_env_registry
from agent_env.eval import Eval, EvalTask
from agent_env.providers.sandbox_providers.host_images import build, build_staged
from agent_env.store.base import NotFoundError
from agent_env.store.routing import namespace_routing_enabled
from agent_env.task.task import Task
from agent_env.task_step.preflight import pinned
from agent_env.task_step.registry import get_task_step_registry
from agent_env.task_step.task_step import TaskStep
from agent_env.task_step.templates import template_problems
from agent_env.utils.docker.build import DockerBuildError

from ._fs import with_article
from .authoring import AuthoringContext, staged_build_context
from .ledger import Ledger, locked_ids, materializing
from .parse import BundleError, BundleKind
from .plan import Plan, Write, artifact_writer, env_writer, unpinned_store_refs
from .resolve import BuiltImage, BundleImage, ReferencedImage, ResolvedEntry, build_step

#: How much of each build's reason the problem naming a computer env no deploy can boot quotes: a failed build's reason
#: holds the build's error, which can run to pages.
_REASON_CHARS = 300


@dataclass(frozen=True)
class Materialized:
    """One write: the version it left in the store, or in a dry run would leave, and whether that is the one the
    bundle last wrote."""

    write: Write
    version: int
    reused: bool
    reasons: tuple[str, ...]  # why a new version was written; empty when reused


@dataclass(frozen=True)
class Materialization:
    """What materializing a plan left in the store, or in a dry run would leave, one ``Materialized`` per write."""

    plan: Plan
    writes: tuple[Materialized, ...]  # in the plan's order
    # A dry run's steps with a preflight that read what it would write first, so the store can't check them yet.
    not_preflighted: tuple[tuple[Write, TaskStep], ...] = ()
    # The computer envs reused with pairs left to compose, which a run composes and a dry run says it would.
    composing: tuple[str, ...] = ()

    def version_of(self, store: str, id: str) -> int:
        for done in self.writes:
            if (done.write.kind.store, done.write.id) == (store, id):
                return done.version
        raise KeyError(f"{store} {id!r} isn't one of this plan's writes")


def materialize(
    plan: Plan,
    *,
    dry_run: bool = False,
    on_wait: Callable[[], None] | None = None,
    on_build: Callable[[Write], None] | None = None,
    on_write: Callable[[Materialized], None] | None = None,
    build_here: frozenset[str] = frozenset(),
    ledger: Ledger | None = None,
    composing: Composing = Composing(),
    on_progress: Callable[[Write, str], None] | None = None,
    sandbox: str | None = None,
    bootable: bool = False,
) -> Materialization:
    """Write ``plan``'s entities, tasks and evals. The first write that fails stops it, and every earlier
    one stays: they're in the ledger, so the next run reuses them. ``on_wait`` is called when another run
    holds a lock this one needs, ``on_build`` before an image is built here, and ``on_write`` after each write,
    reused or not. An image the bundle builds whose id is in ``build_here``, as a deploy on this machine runs it
    (``preflight_run``), is also built with this machine's Docker, before it's written or, reused, when Docker doesn't
    hold it, so a build that fails writes nothing; its version is its build context either way. One published for its
    sources (``Plan.published``) is never built here: a deploy pulls it.

    ``dry_run`` checks and preflights what a run would, and writes nothing: no entity, ledger row or lock.
    ``sandbox``, the provider ``agent-env run --sandbox`` names, is where each step's preflight checks its deploys,
    as the run deploys them there.
    Each write gets the version it would reuse or the store's next, which another run can take first. A step
    reading what the run would write first isn't preflighted, since the store doesn't hold it yet.

    Each computer env written that the run or registration composes (``_composed_envs``) is composed as ``composing``
    says, and so is what one reused has left, as ``agent-env env build`` does; any other is written uncomposed and
    composes at its first deploy. ``on_progress``, when given, is told how each goes, a line at a time with its write.
    With ``bootable``, as a registration has it, a computer env written or reused whose compose left no build a deploy
    can boot stops it once every entity is written, before any task or eval, raising BundleError naming each such env.

    ``ledger`` keeps the rows, this run's in the ``@local`` namespace's store unless given; it also says whether each
    task and eval names the versions it reads (``Ledger.pins_references``) and whether each image the bundle builds is
    built here and pushed (``Ledger.pushes_images``), as a registration's does."""
    _refuse_unwritable(plan)
    if not namespace_routing_enabled():
        raise RuntimeError("materializing a bundle needs namespace routing, which the agent-env CLI turns on; "
                           "call it inside agent_env.store.routing.namespace_routing()")
    ledger = ledger if ledger is not None else Ledger.for_plan(plan)
    entities = [write for write in plan.writes if write.kind not in (BundleKind.TASK, BundleKind.EVAL)]
    tasks = [write for write in plan.writes if write.kind is BundleKind.TASK]
    evals = [write for write in plan.writes if write.kind is BundleKind.EVAL]
    done: dict[tuple[str, str], Materialized] = {}
    left: list[str] = []
    composed = _composed_envs(plan)

    def composes(write: Write) -> bool:
        return composed is None or write.id in composed
    unbootable: list[str] = []

    def through_ledger(write: Write, write_fn: Callable[[], int]) -> None:
        with _noted(plan, write, "checking" if dry_run else "writing"):
            check = ledger.check(write, {need: done[need].version for need in write.needs})
            if check.unchanged:
                version = check.version
                if check.adopted and not dry_run:
                    ledger.adopt(check)
            elif dry_run:
                version = check.next_version
            else:
                version = ledger.record(check, write_fn)
        done[_key(write)] = Materialized(write, version, check.unchanged, check.reasons)
        if on_write is not None:
            on_write(done[_key(write)])

    with nullcontext() if dry_run else materializing(locked_ids(plan), on_wait):
        for write in entities:
            here = write.id in build_here and not dry_run
            if ledger.pushes_images and isinstance(write.source, BuiltImage) and write.id not in plan.published:
                through_ledger(write, lambda: _write_pushed_image(plan, write, on_build))
            else:
                through_ledger(write, lambda: _write_entity(plan, write, here, on_build,
                                                            _composing(composing, on_progress, write), composes(write)))
            if here and done[_key(write)].reused:
                _build_reused(plan, write, done[_key(write)].version, on_build)
            if write.kind is BundleKind.ENV and composes(write) and done[_key(write)].reused and _compose_reused(
                    write, done[_key(write)].version, _composing(composing, on_progress, write), dry_run):
                left.append(write.id)
            if bootable and not dry_run and write.kind is BundleKind.ENV and composes(write) and (
                    why := _unbootable(plan, write, done[_key(write)].version, composing)):
                unbootable.append(why)
        if unbootable:
            raise BundleError(unbootable)
        unwritten = {_key(item.write) for item in done.values() if not item.reused} if dry_run else set()
        written = done if ledger.pins_references else None
        built, problems, unchecked = {}, [], []
        for write in tasks:
            with _noted(plan, write, "preflighting"):
                built[write.id] = _build(write, plan, written)
                found, skipped = _preflight(plan, write, built[write.id], unwritten, sandbox)
            problems.extend(f"{_path(plan, write)}: {problem}" for problem in found)
            unchecked.extend((write, step) for step in skipped)
        if problems:
            raise BundleError(problems)
        for write in tasks:
            through_ledger(write, lambda: Task.put(id=write.id, steps=built[write.id].steps,
                                                   requires=write.requires,
                                                   entity_ids=built[write.id].entity_ids,
                                                   headline_verifiers=built[write.id].headline_verifiers).version)
        for write in evals:
            through_ledger(write, lambda: _write_eval(plan, write, written))
    return Materialization(plan, tuple(done[_key(write)] for write in plan.writes), tuple(unchecked), tuple(left))


def _composing(composing: Composing, on_progress: Callable[[Write, str], None] | None, write: Write) -> Composing:
    """``composing`` for ``write``, telling ``on_progress`` its lines with it when given."""
    return composing if on_progress is None else replace(composing, on_progress=lambda line: on_progress(write, line))


def _write_entity(plan: Plan, write: Write, here: bool, on_build: Callable[[Write], None] | None,
                  composing: Composing, compose: bool = True) -> int:
    if isinstance(write.source, ReferencedImage):
        return _write_referenced_image(plan, write)
    if isinstance(write.source, BuiltImage):
        if write.id in plan.published:
            return _write_published_image(plan, write)
        return _write_build_context(plan, write, here, on_build)
    if write.kind is BundleKind.ENV:
        return _write_env(plan, write, composing, compose)
    return _WRITERS[write.kind](plan, write)


def _write_build_context(plan: Plan, write: Write, here: bool, on_build: Callable[[Write], None] | None) -> int:
    """Write the image an entry's Dockerfile describes as a docker_image artifact holding its build context alone,
    which each deploy builds where it runs, for its sandbox's platform; ``here``, built first with this machine's
    Docker, for the deploys here."""
    image = write.source
    with staged_build_context(plan.bundle_of(image.entry), image.entry, image.dockerfile) as staged:
        if here:
            sources, name = staged.identity(write.id)
            try:
                build_staged(staged.path, image.dockerfile, name, sources, _before(on_build, write))
            except DockerBuildError as e:
                raise BundleError([f"{_path(plan, write)}: {_tail(str(e))}"]) from None
        try:
            return DockerImageArtifact.put_context(
                write.id, description=_image_description(plan, write), context_path=str(staged.path),
                dockerfile_path=staged.dockerfile, platform=None,
            ).version
        except (ValueError, RuntimeError) as e:  # a context it can't write, or the object store
            raise BundleError([f"{_path(plan, write)}: {e}"]) from None


def _write_pushed_image(plan: Plan, write: Write, on_build: Callable[[Write], None] | None) -> int:
    """Register the image an entry's Dockerfile describes by its digest in the configured image store, built here and
    pushed unless the store holds it already (``push_context_image``), with its build context beside it."""
    image = write.source
    with staged_build_context(plan.bundle_of(image.entry), image.entry, image.dockerfile) as staged:
        try:
            ref, digest = push_context_image(write.id, str(staged.path), staged.dockerfile, _before(on_build, write))
            return DockerImageArtifact.put_ref(
                write.id, description=_image_description(plan, write), image_name=ref, image_digest=digest,
                context_path=str(staged.path), dockerfile_path=staged.dockerfile,
            ).version
        except DockerBuildError as e:
            raise BundleError([f"{_path(plan, write)}: {_tail(str(e))}"]) from None
        except (ValueError, RuntimeError) as e:  # the push, the registry's answer, or the object store
            raise BundleError([f"{_path(plan, write)}: {e}"]) from None


def _write_published_image(plan: Plan, write: Write) -> int:
    """Register the image published for the sources an entry's Dockerfile builds, by its digest, with its build context
    beside it, which a sandbox that can't pull the image builds it from; nothing is built here. Refused when the
    sources changed since the run planned it, so the image and its context are never of different sources."""
    image, published = write.source, plan.published[write.id]
    with staged_build_context(plan.bundle_of(image.entry), image.entry, image.dockerfile) as staged:
        try:
            if staged.identity(write.id)[0] != published.sources:
                raise ValueError(f"its files changed after the run found {published.ref} published for them; "
                                 "run it again")
            return DockerImageArtifact.put_ref(
                write.id, description=_image_description(plan, write), image_name=published.ref,
                image_digest=published.digest, context_path=str(staged.path), dockerfile_path=staged.dockerfile,
            ).version
        except (ValueError, RuntimeError) as e:  # changed sources, a context it can't write, or the object store
            raise BundleError([f"{_path(plan, write)}: {e}"]) from None


def _build_reused(plan: Plan, write: Write, version: int, on_build: Callable[[Write], None] | None) -> None:
    """Build the image the bundle wrote earlier with this machine's Docker, when Docker doesn't hold it."""
    image = DockerImageArtifact.get(write.id, version)
    if not image.context_only:
        return
    try:
        build(image, _before(on_build, write))
    except DockerBuildError as e:
        raise BundleError([f"{_path(plan, write)}: {_tail(str(e))}"]) from None


def _before(on_build: Callable[[Write], None] | None, write: Write) -> Callable[[], None] | None:
    return None if on_build is None else lambda: on_build(write)


_BUILD_OUTPUT_TAIL_LINES = 40


def _tail(message: str) -> str:
    """A failed build's message, its first line and the end of docker's output."""
    first, _, output = message.partition("\n")
    return "\n".join([first, *output.splitlines()[-_BUILD_OUTPUT_TAIL_LINES:]])


def _write_referenced_image(plan: Plan, write: Write) -> int:
    """Register the registry image an entry's image key or image folder names, its tag pinned to the digest the
    registry serves now, with the folder kept as its build context when it names a Dockerfile. Written again with the
    same ref, as for a new description, it keeps the digest it has."""
    image, entry = write.source, write.source.entry
    try:
        if image.dockerfile is None:
            return DockerImageArtifact.put_ref(
                write.id, description=_image_description(plan, write), image_name=image.ref,
                earlier_pin=_latest_pin(write.id)).version
        with staged_build_context(plan.bundle_of(entry), entry, image.dockerfile) as staged:
            return DockerImageArtifact.put_ref(
                write.id, description=_image_description(plan, write), image_name=image.ref,
                earlier_pin=_latest_pin(write.id), context_path=str(staged.path),
                dockerfile_path=staged.dockerfile).version
    except ValueError as e:  # the registry's answer, or a registry on this machine the image's store can't name
        raise BundleError([f"{_path(plan, write)}: {e}"]) from None


def _latest_pin(image_id: str) -> str | None:
    """What ``image_id``'s latest version pulls, when that version is an image: a folder can change type."""
    try:
        latest = Artifact.get(image_id)
    except NotFoundError:
        return None
    return latest.pinned_name if isinstance(latest, DockerImageArtifact) else None


def _image_description(plan: Plan, write: Write) -> str:
    """An image folder's description, else where the image comes from."""
    image = write.source
    if image.description:
        return image.description
    if isinstance(image, BuiltImage):
        return f"built from {_path(plan, write)}/{image.dockerfile}"
    return f"referenced by {_path(plan, write)}"


def _write_artifact(plan: Plan, write: Write) -> int:
    entry = write.source.entry
    cls = get_artifact_registry()[canonical_type(entry.type)]
    return cls.from_toml(_pinned(plan, write, cls.toml_refs), AuthoringContext(plan.bundle_of(entry), entry)).version


def _write_agent(plan: Plan, write: Write) -> int:
    entry = write.source.entry
    return A2AAgent.from_toml(_pinned(plan, write, A2AAgent.toml_refs),
                              AuthoringContext(plan.bundle_of(entry), entry)).version


def _compose_reused(write: Write, version: int, composing: Composing, dry_run: bool) -> bool:
    """Whether the computer env ``write`` reuses has pairs of ``composing``'s forms left to compose on its provider
    (``pending``: never started, failed, stopped, built but unprobed though it runs their arch natively, or a VM bundle
    its Mac doesn't hold) or its computer to write again; composed unless ``dry_run``, which says what it would compose."""
    env = Env.get(write.id, version)
    if not isinstance(env, ComputerEnv) or env.computer is None:
        return False
    provider = composing.provider()
    pairs = composer.pending(env, provider, composing.forms(env, provider))
    if not pairs and composer.current(env):
        return False
    if not dry_run:
        composer.compose(env, pairs, composing)
    elif composing.on_progress is not None:
        composing.on_progress(
            f"would compose {', '.join(f'{form}/{arch}' for form, arch in pairs) or 'its computer again'}")
    return True


def _unbootable(plan: Plan, write: Write, version: int, composing: Composing) -> str | None:
    """Why the computer env ``write`` left at ``version`` can't be deployed, when its compose recorded builds of
    ``composing``'s forms but none a deploy boots: each failed, was skipped, or another agent-env recorded it."""
    env = Env.get(write.id, version)
    if not isinstance(env, ComputerEnv) or env.computer is None:
        return None
    forms = composing.forms(env, composing.provider())
    records = [(f"{form}/{arch}", record) for form, by_arch in env.metadata.get("composed", {}).items() if form in forms
               for arch, record in by_arch.items()]
    if not records or any(record.get("status") in BUILT and not stale(record) for _, record in records):
        return None
    statuses = env.build_statuses()
    quoted = {pair: f" ({record['reason'][:_REASON_CHARS]})" for pair, record in records if record.get("reason")}
    builds = "; ".join(f"{pair} {statuses[pair]}{quoted.get(pair, '')}" for pair, _ in records)
    how = (", on a --sandbox that runs a skipped arch natively"
           if any(record.get("status") == "skipped" for _, record in records) else "")
    return (f"{_path(plan, write)}: {write.id} v{version} has no build a deploy can boot ({builds}), so no task was "
            f"written: register again to compose what it left, or compose it with agent-env env build --id "
            f"{write.id} --version {version}{how}, and then register again")


def _write_env(plan: Plan, write: Write, composing: Composing = Composing(), compose: bool = True) -> int:
    entry = write.source.entry
    cls = get_env_registry()[entry.type]
    return cls.from_toml(_pinned(plan, write, cls.toml_refs),
                         AuthoringContext(plan.bundle_of(entry), entry, composing=composing, compose=compose)).version


def _composed_envs(plan: Plan) -> frozenset[str] | None:
    """The envs a run or registration of ``plan`` composes: each its tasks deploy, and each those hold but not a
    computer env's own apps and driver, which run inside it; and each it pulls in from an installed bundle, whose one
    write every bundle shares. None, every env, for a plan with no tasks, which writes its envs for others to deploy,
    each alone."""
    tasks = [write.source for write in plan.writes if write.kind is BundleKind.TASK]
    if not tasks:
        return None
    envs = {write.id: write.source for write in plan.writes
            if write.kind is BundleKind.ENV and isinstance(write.source, ResolvedEntry)}
    named = [ref.id for task in tasks for ref in task.references if ref.kind is EntityKind.ENV]
    deployed: set[str] = set()
    while named:
        if (env_id := named.pop()) in deployed:
            continue
        deployed.add(env_id)
        source = envs.get(env_id)
        cls = get_env_registry().get(source.entry.type) if source is not None else None
        if source is not None and not (cls is not None and issubclass(cls, ComputerEnv)):
            named += [ref.id for ref in source.references if ref.kind is EntityKind.ENV]
    return frozenset(deployed | {env_id for env_id, source in envs.items() if source.entry in plan.origins})


def _pinned(plan: Plan, write: Write, refs: tuple[EntityRef, ...]) -> Any:
    """A copy of ``write``'s resolved toml with each store ref that names no version pinned to the version
    the plan read, which the ledger hashed (``unpinned_store_refs``)."""
    config = copy.deepcopy(write.source.config)
    pins = unpinned_store_refs(plan, write)
    for site in ref_sites(refs, config, inline_pins=True):
        planned = pins.get((site.ref.kind, site.value)) if site.version is None else None
        if planned is None:
            continue
        if site.version_key is None:
            site.owner[site.key] = {site.ref.kind.value: site.value, "version": planned}
        else:
            site.rewrite(site.value, planned)
    return config


def _write_eval(plan: Plan, write: Write, written: Mapping[tuple[str, str], Materialized] | None = None) -> int:
    """An unpinned task ref, the bundle's own or a store's, is written without a version, so the eval runs its latest;
    given what was ``written``, as a registration is, each names the version it reads."""
    tasks = [EvalTask(ref.id, ref.version if written is None or ref.version is not None
                      else _read_version(plan, written, ref.kind, ref.id, own=ref.local is not None))
             for ref in write.source.references]
    return Eval.put(id=write.id, tasks=tasks).version


def _read_version(plan: Plan, written: Mapping[tuple[str, str], Materialized], kind: EntityKind, id: str, *,
                  own: bool) -> int | None:
    """The version a reference naming none reads of ``kind`` ``id``: the one ``written`` for the bundle's ``own``
    entity, else the store's latest the plan read, or None when the plan read none."""
    return written[kind.value, id].version if own else plan.store_latest.get((kind, id))


# The writers this release has, by kind; any other kind is refused before anything is written. Tasks are
# written separately, once every one of them is preflighted, and evals after them, since they name the tasks.
_WRITERS: dict[BundleKind, Callable[[Plan, Write], int]] = {
    BundleKind.ARTIFACT: _write_artifact, BundleKind.SKILL: _write_artifact, BundleKind.AGENT: _write_agent,
    BundleKind.ENV: _write_env, BundleKind.EVAL: _write_eval,
}


def _refuse_unwritable(plan: Plan) -> None:
    problems = [f"{_path(plan, write)}: writing {what} isn't supported yet"
                for write in plan.writes if (what := _unwritable(write))]
    if problems:
        raise BundleError(problems)


def _unwritable(write: Write) -> str | None:
    """What ``write`` would write, when this release has no writer for it."""
    if isinstance(write.source, BundleImage) or write.kind is BundleKind.TASK:
        return None
    if write.kind not in _WRITERS:
        return with_article(write.kind.value.removesuffix("s"))
    type_ = write.source.entry.type
    if write.kind is BundleKind.ARTIFACT and not artifact_writer(get_artifact_registry().get(canonical_type(type_))):
        return with_article(f"{type_} artifact")
    if write.kind is BundleKind.ENV and not env_writer(get_env_registry().get(type_)):
        return with_article(f"{type_} env")
    return None


@contextmanager
def _noted(plan: Plan, write: Write, doing: str) -> Iterator[None]:
    try:
        yield
    except Exception as e:
        e.add_note(f"while {doing} {_path(plan, write)} ({write.id})")
        raise


def _build(write: Write, plan: Plan, written: Mapping[tuple[str, str], Materialized] | None) -> Task:
    """The task ``write`` puts: as resolved, or given what was ``written``, with each reference that takes a version
    naming the one it reads."""
    steps = write.source.config if written is None else pinned_steps(plan, write, written)
    return Task(id=write.id, version=None, steps=[build_step(step) for step in steps],
                entity_ids=write.source.entity_ids, headline_verifiers=write.source.entry.headline_verifiers)


def pinned_steps(plan: Plan, write: Write, written: Mapping[tuple[str, str], Materialized]) -> list[dict]:
    """A copy of the task ``write``'s steps with each reference it reads that names no version, where its field takes
    one, naming the version it reads (``_read_version``)."""
    steps = copy.deepcopy(write.source.config)
    own = {(ref.kind, ref.id) for ref in write.source.references if ref.local is not None}
    registry = get_task_step_registry()
    for step in steps:
        for site in ref_sites(registry[step["type"]].entity_refs or (), step):
            if site.ref.role is not RefRole.INPUT or site.version_key is None or site.version is not None:
                continue
            own_entity = (site.ref.kind, site.value) in own
            version = _read_version(plan, written, site.ref.kind, site.value, own=own_entity)
            if version is not None:
                site.rewrite(site.value, version)
    return steps


#: The fields a step names the provider it deploys on in, which a run's ``--sandbox`` overrides (``sandbox_overrides``).
_SANDBOX_FIELDS = ("sandbox_type", "judge_sandbox_type")


def _preflight(plan: Plan, write: Write, task: Task, unwritten: set[tuple[str, str]],
               sandbox: str | None = None) -> tuple[list[str], list[TaskStep]]:
    """``task``'s preflight problems, and the steps with a preflight left unchecked because they read a
    (store, id) in ``unwritten``, which a dry run would write first; an artifact and an agent can share an id.
    A step reading one of the task's own outputs is skipped too, and not listed: the output only exists once the
    task runs. A step the solver deploys or installs at is checked for the agent the run gives it (``Plan.agent``), and
    a step that deploys on a provider for the run's ``sandbox``, which overrides it."""
    outputs = {output.id for output in write.source.outputs}
    solver = plan.agent.steps.get(write.id, ()) if plan.agent is not None else ()
    problems, unchecked, versions = [], [], {}
    for config, step in zip(write.source.config, task.steps):
        before = dict(versions)
        if (deployed := step.deploys_env()) is not None:
            versions.setdefault(*deployed)
        overrides = {key: sandbox for key in _SANDBOX_FIELDS if sandbox is not None and hasattr(step, key)}
        if step.id in solver:
            overrides |= {"a2a_agent_id": plan.agent.agent_id, "a2a_agent_version": plan.agent.version}
        if overrides:
            config = {**config, **overrides}
            step = build_step(config)
        problems.extend(template_problems(step))
        problems.extend(step.config_problems())
        reads = _reads(config)
        if any(id in outputs for _, id in reads):
            continue
        if reads & unwritten:
            if type(step).preflight is not TaskStep.preflight:
                unchecked.append(step)
            continue
        with pinned(before):
            problems.extend(step.preflight())
    return problems, unchecked


def _reads(step: dict) -> set[tuple[str, str]]:
    """The (store, id) of each entity ``step`` reads."""
    refs = get_task_step_registry()[step["type"]].entity_refs or ()
    return {(site.ref.kind.value, site.value) for site in ref_sites(refs, step) if site.ref.role is RefRole.INPUT}


def _key(write: Write) -> tuple[str, str]:
    return (write.kind.store, write.id)


def _path(plan: Plan, write: Write) -> str:
    return plan.path(write.source.entry)
