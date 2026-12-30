"""Which differences between two attempts' run records (``agent_env.task.run_records``) matter, by the lock table: a row
per thing a run records, each with its class (``Drift``). ``hard``: the two ran different things, so a resume or a rerun
across them isn't like for like; a change of the result rules or of a verifier's settings is also ``regrade``, as their
grades can't be compared until one is regraded under the other's rules. ``soft``: the code that ran differed in a way
meant to change under a run, as an upgraded package, which only warns. ``never``: recorded, and never drift, as how a
version was asked for. Every field of the records is in a row or in ``NOT_COMPARED``.

An image's identity, not its artifact's version, says whether it changed: an image read at another version with the same
identity is the same image, so its version's change is ``never``. A row that reports a thing added or removed, a
verifier, a role, a plugin or an entity read, is the only one that does; the rows of that thing's other fields compare
it only where both attempts have it. An entity only one attempt read, or a type only one used, is a difference only when
both ran the same steps (``RunLock.steps_run``) and completed them (``RunLock.completed``): a resume runs only the rest,
which read less, and a run that failed stopped short of what the other read. A step that reads only on some data, as a
user simulator's judge that skips with no graded turns doesn't read its agent, is the limit of that rule.

An override is compared by what it changes: one naming a secret, as an API key's reference, is never drift; one of where
a run's sandboxes run, and an endpoint, are soft, as a role's endpoint host is, which the role rows compare as it
resolves; any other is hard, a role's model among them, which the role rows can't tell from a step's own.

The providers of the sandboxes each deployment of an attempt ran on are evidence of where it ran, never drift; so is a
sandbox provider only one attempt used, when both record what their config asked for: a fallback chain's next link
serving a deploy changes where it ran, not what ran. Against an attempt recorded before that, it's soft. What asked for
another provider is soft: an override, by the override row, and the specs the config asks for (``sandbox default``).
The digests of the images each deployment's containers ran are evidence too. A digest's change is never drift where what
ran is fixed by what another row compares, an artifact's identity the same in both attempts or a pinned reference, as an
unchanged context built again ran the same thing; it's soft where nothing fixes it, as a tag that moved. Digests from
different sources, a Docker daemon's id and Modal's, or two Docker image stores', don't compare, nor does a deployment's
image one attempt noted none for, as a resume doesn't for what the attempt it resumed deployed. A deployment a retry
rolled back is the sandboxes row's alone.

What a row can't compare it says why in the comparison's ``not_compared``.

A verifier's settings record how its grading went beside what it graded with: which trajectory formats its judge read,
the host its calls reached and which settings a run's overrides changed, and where its judge ran. Those aren't settings:
each has a row of its own, the formats a judge read soft, as a copy that failed is read natively, while the formats the
run prescribed are hard. Settings its grade records are compared where both attempts started with the same; where they
started otherwise, the starting settings' row says so.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum
from functools import cached_property
from typing import Any, Callable, Mapping, Optional

from agent_env.config.model import RUN_ENDPOINT_OVERRIDES
from agent_env.plugins import SANDBOX_PROVIDERS, TASK_STEPS
from agent_env.providers.sandbox_providers.images import asked
from agent_env.task.run_records import ImageRecord, RunLock, RunRuntime, Stage, registry_name
from agent_env.task.store import TaskInstance
from agent_env.task_step.context import SANDBOX_OVERRIDE_KEYS, redacted_key
from agent_env.task_step.task_steps.verifiers.verifier import (
    GRADING_EVIDENCE_SETTINGS,
    JUDGE_ENDPOINT_HOST_SETTING,
    OVERRIDDEN_SETTING,
    PLACEMENT_SETTINGS,
    TRAJECTORY_FORMATS_READ_SETTING,
    TRAJECTORY_SOURCES_SETTING,
    trajectory_formats_read,
)

Key = tuple[str, ...]

# The override that holds each step's own, by step id (``TaskStep.step_param_overrides``).
_STEP_PARAMS = "step_params"
# The override of the trajectory formats a run prescribes, which the intent's own row compares as resolved.
_TRAJECTORY_FORMATS = "trajectory_formats"
# What a verifier's settings record that isn't what it graded with, each compared by a row of its own.
_NOT_GRADING_SETTINGS = GRADING_EVIDENCE_SETTINGS | PLACEMENT_SETTINGS
# The registry of the types an attempt records from its start, its steps'; the others it records once it finishes.
_STEP_TYPES = registry_name(TASK_STEPS)
_SANDBOX_PROVIDERS = registry_name(SANDBOX_PROVIDERS)
# What a type's package compares as when its attempt couldn't name it.
_UNKNOWN_PACKAGE = "unknown"
_READ_FIELDS = ("version", "type", "image_identity", "latest", "alias")


class Drift(StrEnum):
    HARD = "hard"
    SOFT = "soft"
    NEVER = "never"


@dataclass(frozen=True)
class Records:
    """One attempt's records: the runtime and the lock it keeps on its instance, by its ``attempt_epoch``. Compared as
    they stand when first compared, as what it read is indexed then."""

    instance_id: str
    runtime: RunRuntime
    lock: RunLock

    @property
    def attempt_epoch(self) -> int:
        return self.lock.attempt_epoch

    @staticmethod
    def epochs(instance: TaskInstance) -> list[int]:
        """The attempts of ``instance`` that recorded both a runtime and a lock, oldest first."""
        runtimes = {runtime.attempt_epoch for runtime in instance.runtimes}
        return sorted(runtimes & {lock.attempt_epoch for lock in instance.run_locks})

    @classmethod
    def of(cls, instance: TaskInstance, attempt_epoch: Optional[int] = None) -> Records:
        """The records of ``instance``'s attempt that started under ``attempt_epoch``, its latest by default."""
        epochs = cls.epochs(instance)
        if not epochs:
            raise LookupError(f"instance {instance.instance_id} has no run records")
        epoch = epochs[-1] if attempt_epoch is None else attempt_epoch
        if epoch not in epochs:
            raise LookupError(f"instance {instance.instance_id} has no records of attempt {epoch}; it has {epochs}")
        runtime = next(r for r in instance.runtimes if r.attempt_epoch == epoch)
        lock = next(lock for lock in instance.run_locks if lock.attempt_epoch == epoch)
        return cls(instance.instance_id, runtime, lock)

    @property
    def finished(self) -> bool:
        return self.lock.finished and self.runtime.stage == Stage.FINISHED

    @cached_property
    def by_entity(self) -> Optional[dict[str, dict[Key, Any]]]:
        """Each field of what the attempt read (``_READ_FIELDS``), by the entity's kind and id: the value, or the values
        in order across the versions of it it read, an unknown image identity left out; None when its reads aren't
        recorded."""
        if self.lock.reads is None:
            return None
        found: dict[str, dict[Key, set]] = {name: {} for name in _READ_FIELDS}
        for read in self.lock.reads:
            for name in _READ_FIELDS:
                value = getattr(read, name)
                if name != "image_identity" or value is not None:
                    found[name].setdefault((read.kind, read.id), set()).add(value)
        return {name: {key: values.pop() if len(values) == 1 else tuple(sorted(values, key=lambda v: (v is None, v)))
                       for key, values in by_key.items()}
                for name, by_key in found.items()}

    @cached_property
    def images(self) -> Optional[dict[Key, tuple[ImageRecord, ...]]]:
        """The images each deployment's containers ran, by its kind, name and container, as one container may run on
        several sandboxes, as a judge's agent does once a sample; not a deployment a retry rolled back, whose sandboxes
        the sandboxes row reports. None when the attempt doesn't record them, as one recorded before images were."""
        sandboxes = self.lock.sandboxes
        if sandboxes is None or any(sandbox.images is None for sandbox in sandboxes):
            return None
        found: dict[Key, list[ImageRecord]] = {}
        for sandbox in sandboxes:
            for image in sandbox.images if sandbox.name is not None else ():
                found.setdefault((sandbox.kind, sandbox.name, image.service), []).append(image)
        return {key: tuple(images) for key, images in found.items()}

    @cached_property
    def unnoted(self) -> frozenset[Key]:
        """The deployments, by kind and name, with a sandbox the attempt noted no image on."""
        return frozenset((sandbox.kind, sandbox.name) for sandbox in self.lock.sandboxes or ()
                         if sandbox.name is not None and sandbox.images == ())

    @cached_property
    def formats_read(self) -> dict[str, tuple[str, ...]]:
        """The formats each verifier that graded read its turns as (``trajectory_formats_read``), none for one that read
        no trajectory; a verifier whose record keeps only the hash of its per-turn list, and no summary, as one written
        before the summary was, isn't here."""
        found = {}
        for step, verifier in self.lock.verifiers.items():
            settings = verifier.graded_settings
            if settings is None:
                continue
            summary, sources = settings.get(TRAJECTORY_FORMATS_READ_SETTING), settings.get(TRAJECTORY_SOURCES_SETTING)
            if isinstance(summary, list):
                found[step] = tuple(sorted(summary))
            elif sources is None:
                found[step] = ()
            elif isinstance(sources, list) and all(isinstance(source, Mapping) for source in sources):
                found[step] = tuple(trajectory_formats_read(sources))
        return found

    @cached_property
    def prescribed_formats(self) -> Optional[tuple[str, ...]]:
        """The trajectory formats the attempt prescribed, or, for one recorded before they were, its own override of
        them; None when it records neither, or names them by an override that isn't a list of them."""
        intent = self.lock.intent
        formats = intent.trajectory_formats if intent.trajectory_formats is not None else intent.overrides.get(
            _TRAJECTORY_FORMATS)
        return tuple(formats) if isinstance(formats, list) else None

    @property
    def where(self) -> str:
        return f"attempt {self.attempt_epoch} of {self.instance_id}"

    @cached_property
    def entities(self) -> frozenset[Key]:
        """Each entity the attempt read, by kind and id; none when its reads aren't recorded."""
        return frozenset((self.by_entity or {}).get("version", {}))

    def to_dict(self) -> dict:
        return {"instance_id": self.instance_id, "attempt_epoch": self.attempt_epoch, "stage": str(self.lock.stage)}


@dataclass(frozen=True)
class Difference:
    """One difference between two attempts' records: the lock-table ``row`` it's in, the ``key`` within the row that
    differs (empty for a row of one value), the first attempt's value and the second's, None where one has none, its
    class, and ``regrade`` for a hard difference in the result rules or a verifier's settings."""

    row: str
    key: Key
    old: Any
    new: Any
    drift: Drift
    regrade: bool = False

    def to_dict(self) -> dict:
        return {"row": self.row, "key": list(self.key), "old": self.old, "new": self.new, "drift": str(self.drift),
                "regrade": self.regrade}


@dataclass(frozen=True)
class Comparison:
    """Every difference between attempts ``a`` and ``b``, in lock-table order, and what couldn't be compared and why,
    as what an attempt that didn't finish read."""

    a: Records
    b: Records
    differences: list[Difference]
    not_compared: list[str]

    def of(self, drift: Drift) -> list[Difference]:
        return [d for d in self.differences if d.drift is drift]

    @property
    def like_for_like(self) -> bool:
        """Whether the two ran the same thing: no hard difference."""
        return not self.of(Drift.HARD)

    @property
    def regrade(self) -> bool:
        """Whether their grades are under different rules, which a regrade would put on one."""
        return any(d.regrade for d in self.differences)

    def to_dict(self) -> dict:
        return {"a": self.a.to_dict(), "b": self.b.to_dict(), "like_for_like": self.like_for_like,
                "regrade": self.regrade, "differences": [d.to_dict() for d in self.differences],
                "not_compared": list(self.not_compared)}


@dataclass(frozen=True)
class _Row:
    """A lock-table row: the record ``fields`` it covers, as ``Class.field``, none for a row of part of a field another
    row covers, as how a verifier's grading went; its class; its values in an attempt's records by key, None when the
    attempt didn't record them; and, for a row whose class or reach depends on the key, ``classify``, ``compared``, for
    a key it leaves to another row, and ``unknown``, why a key can't be compared, which the comparison says."""

    name: str
    fields: tuple[str, ...]
    drift: Drift
    values: Callable[[Records], Optional[Mapping[Key, Any]]]
    regrade: bool = False
    classify: Optional[Callable[[Key, Records, Records], Drift]] = None
    compared: Optional[Callable[[Key, Records, Records], bool]] = None
    unknown: Optional[Callable[[Key, Records, Records], Optional[str]]] = None


def compare(a: Records, b: Records) -> Comparison:
    """Every difference between the records of attempts ``a`` and ``b``, each classed by its lock-table row, and each
    key a row couldn't compare, by why."""
    differences: list[Difference] = []
    unknown: dict[tuple[str, str], list[Key]] = {}
    for row in ROWS:
        old, new = row.values(a), row.values(b)
        if old is None or new is None:
            continue
        for key in sorted(old.keys() | new.keys()):
            if row.unknown is not None and (why := row.unknown(key, a, b)):
                unknown.setdefault((row.name, why), []).append(key)
                continue
            if row.compared is not None and not row.compared(key, a, b):
                continue
            before, after = old.get(key), new.get(key)
            if before == after:
                continue
            drift = row.classify(key, a, b) if row.classify is not None else row.drift
            differences.append(Difference(row.name, key, before, after, drift, row.regrade and drift is Drift.HARD))
    not_compared = [f"{r.where} didn't finish, so what it read, the sandboxes it ran on and the types it used beyond "
                    "its steps' aren't recorded" for r in (a, b) if r.lock.reads is None]
    not_compared += [f"{r.where} was recorded before runs recorded the sandbox providers their config asks for and the "
                     "sandboxes they ran on" for r in (a, b) if r.lock.intent.sandbox_defaults is None]
    not_compared += [f"{r.where} was recorded before runs recorded the images their sandboxes ran" for r in (a, b)
                     if r.lock.sandboxes is not None and r.images is None]
    not_compared += [f"{row}{_listed(keys)}: {why}" for (row, why), keys in unknown.items()]
    return Comparison(a, b, differences, not_compared)


def _listed(keys: list[Key]) -> str:
    shown = [" ".join(key) for key in keys if key]
    if not shown:
        return ""
    more = f" and {len(shown) - 3} more" if len(shown) > 3 else ""
    return f" of {', '.join(shown[:3])}{more}"


def _same_steps(a: Records, b: Records) -> bool:
    """Whether both attempts ran the same steps, and each completed them."""
    return (a.lock.steps_run is not None and a.lock.steps_run == b.lock.steps_run
            and a.lock.completed is True and b.lock.completed is True)


def _ran(records: Records) -> str:
    steps = records.lock.steps_run
    if steps is None:
        return f"{records.where} doesn't record which steps it ran"
    ran = f"{records.where} ran {len(steps)} step{'s' * (len(steps) != 1)}"
    return f"{ran} and completed them" if records.lock.completed else f"{ran} and didn't complete them"


def _one_sided(read: str) -> Callable[[Key, Records, Records], Optional[str]]:
    """Why a key only one attempt has, as an entity it read, isn't compared: they didn't both run and complete the same
    steps, so one may not have reached what read it."""
    def why(key: Key, a: Records, b: Records) -> Optional[str]:
        if (key in _has(read, a)) == (key in _has(read, b)) or _same_steps(a, b):
            return None
        return (f"only one of them {read} it, and they didn't both run and complete the same steps: {_ran(a)}, and "
                f"{_ran(b)}")
    return why


def _has(read: str, records: Records) -> Any:
    return records.entities if read == "read" else _types(records)


def _read_by_both(key: Key, a: Records, b: Records) -> bool:
    """Another row of what an attempt read than its version compares an entity both read; the version's row reports
    one only one read."""
    return key in a.entities and key in b.entities


def _one(value: Any) -> dict[Key, Any]:
    return {(): value}


def _by_entity(records: Records, field_name: str) -> Optional[dict[Key, Any]]:
    return None if records.by_entity is None else records.by_entity[field_name]


def _version_drift(key: Key, a: Records, b: Records) -> Drift:
    identities = [(_by_entity(records, "image_identity") or {}).get(key) for records in (a, b)]
    return Drift.NEVER if identities[0] and identities[0] == identities[1] else Drift.HARD


def _types(records: Records) -> dict[Key, Any]:
    """The package of each type the attempt used, by its registry and name; ``_UNKNOWN_PACKAGE`` for one it used whose
    package it couldn't name, as a class configuration registers, which is still one only it used."""
    return {(group, name): _UNKNOWN_PACKAGE if found is None else found
            for group, types in records.runtime.types.items() for name, found in types.items()}


def _types_recorded(key: Key, a: Records, b: Records) -> bool:
    """A step type is recorded from an attempt's start, any other type once it finishes, which an attempt that didn't
    finish says it hasn't."""
    return key[0] == _STEP_TYPES or (a.finished and b.finished)


def _types_one_sided(key: Key, a: Records, b: Records) -> Optional[str]:
    if key[0] in (_STEP_TYPES, _SANDBOX_PROVIDERS) or not (a.finished and b.finished):
        return None
    return _one_sided("used")(key, a, b)


def _type_drift(key: Key, a: Records, b: Records) -> Drift:
    """A sandbox provider only one attempt used is where it ran, never drift, when both record what their config asked
    for, which the ``sandbox default`` row compares; else it's the only sign the config asked for another provider, so
    soft, as is any other change of a type's package."""
    one_sided = key not in _types(a) or key not in _types(b)
    asked = a.lock.intent.sandbox_defaults is not None and b.lock.intent.sandbox_defaults is not None
    return Drift.NEVER if key[0] == _SANDBOX_PROVIDERS and one_sided and asked else Drift.SOFT


def _sandboxes(records: Records) -> Optional[dict[Key, Any]]:
    """The providers of the sandboxes the attempt's deployments ran on, by each deployment's kind and name, those a
    retry rolled back by their kind alone, sorted, as a gateway's containers come up in any order; None when the
    attempt doesn't record them."""
    if records.lock.sandboxes is None:
        return None
    found: dict[Key, list[str]] = {}
    for sandbox in records.lock.sandboxes:
        found.setdefault((sandbox.kind, sandbox.name or "rolled back"), []).append(sandbox.type or "-")
    return {key: tuple(sorted(types)) for key, types in found.items()}


def _images(records: Records) -> Optional[dict[Key, Any]]:
    """The digests of the images each deployment's containers ran (``Records.images``), each once, sorted: how many
    sandboxes ran one is the sandboxes row's to report."""
    if records.images is None:
        return None
    return {key: tuple(sorted({image.digest or "-" for image in images})) for key, images in records.images.items()}


def _images_unknown(key: Key, a: Records, b: Records) -> Optional[str]:
    """Why a deployment's image isn't compared: only one attempt has it, and the other noted none on that deployment's
    sandbox; or they name its digest from different sources."""
    ran = [(records.images or {}).get(key) for records in (a, b)]
    if (ran[0] is None) != (ran[1] is None):
        other = a if ran[0] is None else b
        if key[:2] in other.unnoted:
            return (f"{other.where} noted no image on a sandbox of that deployment, as a resume doesn't on what the "
                    "attempt it resumed deployed, nor a deploy path that notes none")
        return None
    if ran[0] and ran[1] and _sources(ran[0]) != _sources(ran[1]):
        return ("the attempts name its digest from different sources (a Docker daemon's id from one image store or "
                "the other, a pinned reference's digest, a container provider's id, or none), which don't compare")
    return None


def _sources(images: tuple[ImageRecord, ...]) -> tuple[str, ...]:
    return tuple(sorted({image.source or "none" for image in images}))


def _image_drift(key: Key, a: Records, b: Records) -> Drift:
    """A digest's change is never drift when what both attempts ran is fixed alike by what another row compares, each
    image's identity, else the digest its reference is pinned to; soft when anything isn't, as a tag that moved. An
    image only one attempt ran, a deployment's or a container's, is never drift: what added it, the steps or an env's
    version, is another row's to report."""
    ran = [(records.images or {}).get(key) for records in (a, b)]
    if ran[0] is None or ran[1] is None:
        return Drift.NEVER
    fixed = [{image.identity or asked(image.reference).digest for image in images} for images in ran]
    return Drift.NEVER if None not in fixed[0] and fixed[0] == fixed[1] else Drift.SOFT


def _both_recorded(of: Callable[[RunLock], Any]) -> Callable[[Key, Records, Records], bool]:
    return lambda key, a, b: of(a.lock) is not None and of(b.lock) is not None


def _overrides(records: Records) -> dict[Key, Any]:
    """The run's overrides by name, each of a step's ``step_params`` by the step's id and its name, but those another
    row compares as they resolve: an endpoint, by the role rows, and the trajectory formats."""
    values: dict[Key, Any] = {}
    for name, value in records.lock.intent.overrides.items():
        if name == _TRAJECTORY_FORMATS or name in RUN_ENDPOINT_OVERRIDES:
            continue
        if name == _STEP_PARAMS and isinstance(value, Mapping):
            for step, params in value.items():
                if isinstance(params, Mapping):
                    values.update({(name, str(step), str(param)): set_to for param, set_to in params.items()})
                else:
                    values[(name, str(step))] = params
        else:
            values[(name,)] = value
    return values


def _override_drift(key: Key, a: Records, b: Records) -> Drift:
    """A secret's reference is never drift; where a run's sandboxes run, and an endpoint a step names, are soft; and
    anything else an override changes is hard."""
    in_step, name = key[0] == _STEP_PARAMS and len(key) == 3, key[-1]
    if redacted_key(name):
        return Drift.NEVER
    if (name in RUN_ENDPOINT_OVERRIDES) if in_step else (name in SANDBOX_OVERRIDE_KEYS):
        return Drift.SOFT
    return Drift.HARD


def _in_both(of: Callable[[Records], Mapping[str, Any]]) -> Callable[[Key, Records, Records], bool]:
    """Compare a key only where both attempts have the thing its first part names."""
    return lambda key, a, b: key[0] in of(a) and key[0] in of(b)


def _verifiers(records: Records) -> Mapping[str, Any]:
    return records.lock.verifiers


def _graded(records: Records) -> Mapping[str, Any]:
    return {step: v for step, v in records.lock.verifiers.items() if v.graded_settings is not None}


def _roles(records: Records) -> Mapping[str, Any]:
    return records.lock.intent.roles


def _plugins(records: Records) -> Mapping[str, Any]:
    return records.runtime.plugins


def _settings(records: Records) -> dict[Key, Any]:
    return {(step, name): value for step, verifier in records.lock.verifiers.items()
            for name, value in verifier.settings.items() if name not in _NOT_GRADING_SETTINGS}


def _as_graded(records: Records) -> dict[Key, Any]:
    return {(step, name): value for step, verifier in _graded(records).items()
            for name, value in verifier.graded_settings.items() if name not in _NOT_GRADING_SETTINGS}


def _started_alike(key: Key, a: Records, b: Records) -> bool:
    """A setting a grade records is compared where both verifiers graded and started with the same value of it, as
    a judge's model it resolves as it calls; one they started with otherwise is the starting settings' row's."""
    step, name = key
    if step not in _graded(a) or step not in _graded(b):
        return False
    return a.lock.verifiers[step].settings.get(name) == b.lock.verifiers[step].settings.get(name)


def _placement(records: Records) -> dict[Key, Any]:
    return {(step, name): verifier.settings[name] for step, verifier in records.lock.verifiers.items()
            for name in sorted(PLACEMENT_SETTINGS) if name in verifier.settings}


def _pins(records: Records) -> dict[Key, Any]:
    return {(kind, entity_id): version for kind, ids in records.lock.intent.pins.items()
            for entity_id, version in ids.items()}


def _either_unread(key: Key, a: Records, b: Records) -> bool:
    """Pins are compared where an attempt's reads, which show what it read, aren't recorded."""
    return a.lock.reads is None or b.lock.reads is None


def _prescription_unknown(key: Key, a: Records, b: Records) -> Optional[str]:
    whys = [f"{r.where} " + ("names them by an override that isn't a list of formats"
                             if r.lock.intent.overrides.get(_TRAJECTORY_FORMATS) is not None
                             else "records neither them nor an override of them")
            for r in (a, b) if r.prescribed_formats is None]
    return "; ".join(whys) or None


def _formats_unknown(key: Key, a: Records, b: Records) -> Optional[str]:
    step = key[0]
    if step not in _graded(a) or step not in _graded(b):
        return None
    whys = [f"{r.where} keeps only a hash of them" for r in (a, b) if step not in r.formats_read]
    return "; ".join(whys) or None


ROWS: tuple[_Row, ...] = (
    _Row("task id", ("RunIntent.task_id",), Drift.HARD, lambda r: _one(r.lock.intent.task_id)),
    _Row("task version", ("RunIntent.task_version",), Drift.HARD, lambda r: _one(r.lock.intent.task_version)),
    _Row("task content", ("RunIntent.content_hash",), Drift.HARD, lambda r: _one(r.lock.intent.content_hash)),
    _Row("steps as run", ("RunIntent.steps_hash",), Drift.HARD, lambda r: _one(r.lock.intent.steps_hash)),
    _Row("steps it ran", ("RunLock.steps_run",), Drift.NEVER,
         lambda r: _one(None if r.lock.steps_run is None else tuple(r.lock.steps_run)),
         compared=_both_recorded(lambda lock: lock.steps_run)),
    _Row("completed its steps", ("RunLock.completed",), Drift.NEVER, lambda r: _one(r.lock.completed),
         compared=_both_recorded(lambda lock: lock.completed)),
    _Row("trajectory formats prescribed", ("RunIntent.trajectory_formats",), Drift.HARD,
         lambda r: _one(r.prescribed_formats), unknown=_prescription_unknown),
    _Row("pins", ("RunIntent.pins",), Drift.HARD, _pins, compared=_either_unread),
    _Row("entity version", ("ReadRecord.kind", "ReadRecord.id", "ReadRecord.version"), Drift.HARD,
         lambda r: _by_entity(r, "version"), classify=_version_drift, unknown=_one_sided("read")),
    _Row("entity type", ("ReadRecord.type",), Drift.HARD, lambda r: _by_entity(r, "type"), compared=_read_by_both),
    _Row("image identity", ("ReadRecord.image_identity",), Drift.HARD, lambda r: _by_entity(r, "image_identity"),
         compared=_read_by_both),
    _Row("read at its latest", ("ReadRecord.latest",), Drift.NEVER, lambda r: _by_entity(r, "latest"),
         compared=_read_by_both),
    _Row("read through an alias", ("ReadRecord.alias",), Drift.NEVER, lambda r: _by_entity(r, "alias"),
         compared=_read_by_both),
    _Row("role model", ("RoleModel.model",), Drift.HARD,
         lambda r: {(name,): role.model for name, role in r.lock.intent.roles.items()}),
    _Row("role endpoint host", ("RoleModel.endpoint_host",), Drift.SOFT,
         lambda r: {(name,): role.endpoint_host for name, role in r.lock.intent.roles.items()},
         compared=_in_both(_roles)),
    _Row("role model's source", ("RoleModel.source",), Drift.NEVER,
         lambda r: {(name,): role.source for name, role in r.lock.intent.roles.items()}, compared=_in_both(_roles)),
    _Row("override", ("RunIntent.overrides",), Drift.HARD, _overrides, classify=_override_drift),
    _Row("result rules", ("RunIntent.result_rules_version",), Drift.HARD,
         lambda r: _one(r.lock.intent.result_rules_version), regrade=True),
    _Row("verifier", ("VerifierRecord.type",), Drift.HARD,
         lambda r: {(step,): v.type for step, v in r.lock.verifiers.items()}),
    _Row("verifier settings", ("VerifierRecord.settings",), Drift.HARD, _settings, regrade=True,
         compared=_in_both(_verifiers)),
    _Row("verifier settings as graded", ("VerifierRecord.graded_settings",), Drift.HARD, _as_graded, regrade=True,
         compared=_started_alike),
    _Row("where a verifier's judge ran", (), Drift.SOFT, _placement, compared=_in_both(_verifiers)),
    _Row("trajectory formats a judge read", (), Drift.SOFT,
         lambda r: {(step,): r.formats_read.get(step) for step in _graded(r)},
         compared=_in_both(lambda r: r.formats_read), unknown=_formats_unknown),
    _Row("judge endpoint host", (), Drift.SOFT,
         lambda r: {(step,): v.graded_settings.get(JUDGE_ENDPOINT_HOST_SETTING) for step, v in _graded(r).items()},
         compared=_in_both(_graded)),
    _Row("verifier settings overridden", (), Drift.NEVER,
         lambda r: {(step,): tuple(v.settings.get(OVERRIDDEN_SETTING) or ()) for step, v in r.lock.verifiers.items()},
         compared=_in_both(_verifiers)),
    _Row("verifier package", ("VerifierRecord.distribution",), Drift.SOFT,
         lambda r: {(step,): v.distribution for step, v in r.lock.verifiers.items()}, compared=_in_both(_verifiers)),
    _Row("verifier package version", ("VerifierRecord.version",), Drift.SOFT,
         lambda r: {(step,): v.version for step, v in r.lock.verifiers.items()}, compared=_in_both(_verifiers)),
    _Row("core package", ("RunRuntime.packages",), Drift.SOFT,
         lambda r: {(name,): version for name, version in r.runtime.packages.items()}),
    _Row("python", ("RunRuntime.python",), Drift.SOFT, lambda r: _one(r.runtime.python)),
    _Row("plugin", ("InstalledPlugin.version",), Drift.SOFT,
         lambda r: {(name,): plugin.version for name, plugin in r.runtime.plugins.items()}),
    _Row("plugin install", ("InstalledPlugin.origin",), Drift.SOFT,
         lambda r: {(name,): plugin.origin for name, plugin in r.runtime.plugins.items()},
         compared=_in_both(_plugins)),
    _Row("type's package", ("RunRuntime.types",), Drift.SOFT, _types, classify=_type_drift,
         compared=_types_recorded, unknown=_types_one_sided),
    _Row("config found by", ("RunRuntime.config_selected_by",), Drift.NEVER,
         lambda r: _one(r.runtime.config_selected_by)),
    _Row("sandbox default", ("RunIntent.sandbox_defaults",), Drift.SOFT,
         lambda r: None if r.lock.intent.sandbox_defaults is None else {
             (name,): spec for name, spec in r.lock.intent.sandbox_defaults.items()}),
    _Row("sandboxes ran on", ("SandboxRecord.kind", "SandboxRecord.name", "SandboxRecord.type"), Drift.NEVER,
         _sandboxes),
    _Row("images ran", ("ImageRecord.service", "ImageRecord.digest"), Drift.NEVER, _images, classify=_image_drift,
         unknown=_images_unknown),
)

# The record fields no row compares, and why.
NOT_COMPARED: Mapping[str, str] = {
    "RunRuntime.attempt_epoch": "it names the attempt",
    "RunLock.attempt_epoch": "it names the attempt",
    "RunRuntime.stage": "whether the attempt finished says what was recorded, not what ran",
    "RunLock.stage": "whether the attempt finished says what was recorded, not what ran",
    "RunRuntime.record_version": "the shape the record was written in",
    "RunLock.record_version": "the shape the record was written in",
    "RunRuntime.plugins": "compared by each plugin's fields",
    "RunLock.intent": "compared by its fields",
    "RunIntent.roles": "compared by each role's fields",
    "RunLock.verifiers": "compared by each verifier's fields",
    "RunLock.reads": "compared by each read's fields",
    "RunLock.sandboxes": "compared by each step's sandboxes",
    "SandboxRecord.sandbox_id": "it names the sandbox, which each attempt deploys anew",
    "SandboxRecord.images": "compared by each image's fields",
    "ImageRecord.reference": "the name it ran by, compared where the step or entity that names it is; the digest it's "
                             "pinned to, if any, classes a change of the digest that ran",
    "ImageRecord.source": "decides whether two digests compare: from different sources they don't",
    "ImageRecord.identity": "classes a change of the digest that ran; compared itself where its artifact was read",
}
