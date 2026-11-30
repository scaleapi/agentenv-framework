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
from dataclasses import dataclass
from typing import Any, Optional

from agent_env.entity.refs import EntityKind

PINS_KEY = "pins"
PINNED_KINDS = (EntityKind.ENV, EntityKind.AGENT, EntityKind.ARTIFACT)

Pins = Mapping[str, Mapping[str, int]]

_PINS: ContextVar[Pins] = ContextVar("agent_env_run_pins", default={})
_READS: ContextVar[Optional[list["Read"]]] = ContextVar("agent_env_entity_reads", default=None)


@dataclass(frozen=True)
class Read:
    """One read of an entity: ``asked`` is the version asked for, None for the latest, and ``version`` the one read.
    ``alias`` marks an id that named an installed bundle's entity rather than one of the store's, which takes no
    pin: its version is the installed bundle's."""

    kind: EntityKind
    id: str
    asked: Optional[int]
    version: int
    alias: bool = False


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


@contextmanager
def recording() -> Iterator[list[Read]]:
    """The reads the getters make in the block, in order, each loaded child's before its parent's."""
    reads: list[Read] = []
    token = _READS.set(reads)
    try:
        yield reads
    finally:
        _READS.reset(token)


def note_read(kind: EntityKind, entity_id: str, asked: Optional[int], version: int, *, alias: bool = False) -> None:
    """Add a read to the block ``recording`` is listing, if any."""
    if (reads := _READS.get()) is not None:
        reads.append(Read(kind, entity_id, asked, version, alias))
