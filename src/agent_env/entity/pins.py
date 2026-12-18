"""A run's pinned entity versions: the version at which a run reads each env, agent and artifact id it would otherwise
read at its latest. An eval instance resolves them once, before its first run (``agent_env.eval.resolve``), so every
run of it reads the same versions however long it lasts and whatever is published meanwhile.

A run carries them in ``user_overrides["pins"]``, ``{"env" | "agent" | "artifact": {id: version}}``. ``Task.run`` sets
them for the run (``run_pins``), and ``Env.get``, ``A2AAgent.get`` and ``Artifact.get`` read them whenever they are
asked for no version (``pinned_version``), so a version given explicitly, by the task or by an override, wins. A worker
that runs a task's steps itself, rather than through ``Task.run``, sets them the same way.

``recording`` lists every read those getters make in a block, the reads an entity makes as it loads its children
included, which is how resolution follows a composite entity's children without knowing its document's shape.
"""

from __future__ import annotations

from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from contextvars import ContextVar
import threading
from dataclasses import dataclass, field, replace
from typing import Any, Optional

from agent_env.entity.refs import EntityKind

PINS_KEY = "pins"
PINNED_KINDS = (EntityKind.ENV, EntityKind.AGENT, EntityKind.ARTIFACT)

Pins = Mapping[str, Mapping[str, int]]

_PINS: ContextVar[Pins] = ContextVar("agent_env_run_pins", default={})
_RECORDING: ContextVar[Optional["_Recording"]] = ContextVar("agent_env_entity_reads", default=None)


@dataclass(frozen=True)
class Read:
    """One read of an entity: ``asked`` is the version asked for, None for the latest, and ``version`` the one read.
    ``alias`` marks an id that named an installed bundle's entity rather than one of the store's, which takes no
    pin: its version is the installed bundle's. ``type`` is the entity's type and ``cls`` its class, which says the
    distribution that supplied it; ``image_identity`` is an image's (``DockerImageArtifact.image_identity``)."""

    kind: EntityKind
    id: str
    asked: Optional[int]
    version: int
    alias: bool = False
    type: Optional[str] = None
    cls: Optional[type] = field(default=None, compare=False)
    image_identity: Optional[str] = None


def checked_pins(value: Any) -> dict[str, dict[str, int]]:
    """``value`` as a pin map, refused with ValueError unless it maps a kind of ``PINNED_KINDS`` to ids and versions
    of at least 1. None is no pins."""
    if value is None:
        return {}
    kinds = {str(kind) for kind in PINNED_KINDS}
    if not isinstance(value, Mapping) or not set(value) <= kinds:
        raise ValueError(f"pins map {', '.join(sorted(kinds))} to ids and versions, not {value!r}")
    for kind, versions in value.items():
        if not isinstance(versions, Mapping) or not all(
                isinstance(entity_id, str) and type(version) is int and version >= 1
                for entity_id, version in versions.items()):
            raise ValueError(f"pins for {kind} map ids to versions of at least 1, not {versions!r}")
    return {kind: dict(versions) for kind, versions in value.items()}


@contextmanager
def run_pins(user_overrides: Mapping[str, Any]) -> Iterator[None]:
    """For the length of the block, the pins in a run's ``user_overrides`` stand for the version of each id they name
    that is read at its latest, in whichever process runs it."""
    with pinning(checked_pins(user_overrides.get(PINS_KEY))):
        yield


@contextmanager
def pinning(pins: Pins) -> Iterator[None]:
    """For the length of the block, ``pins`` stand for the version of each id they name that is read at its latest,
    as they stand at each read, so a resolver that adds to them as it reads gets one version of each id."""
    token = _PINS.set(pins)
    try:
        yield
    finally:
        _PINS.reset(token)


def pinned_version(kind: EntityKind, entity_id: str, version: Optional[int]) -> Optional[int]:
    """``version`` when given; else the run's pin for ``entity_id``, None when it has none."""
    if version is not None:
        return version
    return _PINS.get().get(str(kind), {}).get(entity_id)


class Reads:
    """The distinct reads a ``recording`` block made, each entity version once, in the order first read: a read of one
    already listed adds only what it says, that it was read at its latest or through an alias, so a long run that reads
    one env over and over keeps one entry. Reads made on several threads at once are kept whole."""

    def __init__(self) -> None:
        self._by_version: dict[tuple[str, str, int], Read] = {}
        self._lock = threading.Lock()

    def add(self, read: Read) -> None:
        key = (str(read.kind), read.id, read.version)
        with self._lock:
            held = self._by_version.get(key)
            if held is None:
                self._by_version[key] = read
            elif (read.asked is None and held.asked is not None) or (read.alias and not held.alias):
                self._by_version[key] = replace(held, asked=None if read.asked is None else held.asked,
                                                alias=held.alias or read.alias)

    def __iter__(self) -> Iterator[Read]:
        with self._lock:
            return iter(list(self._by_version.values()))

    def __len__(self) -> int:
        return len(self._by_version)


@dataclass
class _Recording:
    reads: Reads
    pins: Optional[dict[str, dict[str, int]]]


@contextmanager
def recording(pins: Optional[dict[str, dict[str, int]]] = None) -> Iterator[Reads]:
    """The distinct reads the getters make in the block (``Reads``), each loaded child's before its parent's. With
    ``pins``, the block reads through them, and each read at its latest, not through an alias, adds its version to them
    as it lands, so every later read of that id, a sibling child's in the same load included, reads the same version."""
    record = _Recording(Reads(), pins)
    token = _RECORDING.set(record)
    try:
        if pins is None:
            yield record.reads
        else:
            with pinning(pins):
                yield record.reads
    finally:
        _RECORDING.reset(token)


def reads_so_far() -> list[Read]:
    """The reads the enclosing ``recording`` block has listed so far; [] outside one."""
    record = _RECORDING.get()
    return list(record.reads) if record is not None else []


def note_read(kind: EntityKind, entity_id: str, asked: Optional[int], entity: Any, *, alias: bool = False) -> None:
    """Add the read of ``entity`` to the block ``recording`` is listing, if any, pinning it there when it was read at
    its latest."""
    if (record := _RECORDING.get()) is None:
        return
    record.reads.add(Read(kind, entity_id, asked, entity.version, alias, getattr(entity, "type", None),
                          type(entity), getattr(entity, "image_identity", None)))
    if record.pins is not None and asked is None and not alias:
        record.pins.setdefault(str(kind), {}).setdefault(entity_id, entity.version)
