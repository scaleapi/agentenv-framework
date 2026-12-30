"""What an eval instance's runs were planned to read, recorded before its first run, so that a resume runs the same
thing and a comparison of two instances can name what differed.

The instance carries an ``IntentLock``: the model each role asks for and the host of the endpoint its calls go to, the
run's overrides, the result rules version and the package versions. Each slot carries its task's ``TaskLock``: the
task's content hash and every entity version its runs read, so that the instance's own document stays bounded however
many tasks it runs. ``agent_env.eval.resolve`` makes both.

Reading is lenient: a key this version doesn't know is ignored and one it lacks takes its default, since a newer version
may have written the record to a store several versions share.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import StrEnum
from typing import Any, Optional

LOCK_VERSION = 1


class Unread(StrEnum):
    """Why a ref a task names wasn't read when its runs were planned, so it has no pin: ``written`` by the task
    itself, whose runs read what they wrote, or ``missing`` from the store, whose runs read what they find."""

    WRITTEN = "written"
    MISSING = "missing"


@dataclass(frozen=True)
class LockedRead:
    """One entity version a task's runs read. ``pinned`` when the task reads it at its latest, which its runs read
    at ``version``; ``alias`` when ``id`` named an installed bundle's entity, whose version is the installed bundle's
    and takes no pin."""

    kind: str
    id: str
    version: int
    pinned: bool = False
    alias: bool = False

    def to_dict(self) -> dict:
        return {"kind": self.kind, "id": self.id, "version": self.version, "pinned": self.pinned,
                "alias": self.alias}

    @classmethod
    def from_dict(cls, data: dict) -> LockedRead:
        return cls(kind=data["kind"], id=data["id"], version=data["version"], pinned=bool(data.get("pinned")),
                   alias=bool(data.get("alias")))


@dataclass(frozen=True)
class UnreadRef:
    kind: str
    id: str
    why: Unread | str

    def to_dict(self) -> dict:
        return {"kind": self.kind, "id": self.id, "why": str(self.why)}

    @classmethod
    def from_dict(cls, data: dict) -> UnreadRef:
        return cls(kind=data["kind"], id=data["id"], why=data["why"])


@dataclass
class TaskLock:
    """One task's part of the intent: its version, ``floating`` when the eval named none and this one was its latest
    when planned; the ``sha256:`` hash of its content without its id and version; ``reads``, every entity version its refs reach, the children a
    composite entity loads included; ``unread``, the refs it names that weren't read; and ``undeclared_steps``, the
    steps whose types declare no refs, whose reads aren't known."""

    task_id: str
    task_version: int
    content_hash: str
    floating: bool = False
    reads: list[LockedRead] = field(default_factory=list)
    unread: list[UnreadRef] = field(default_factory=list)
    undeclared_steps: list[str] = field(default_factory=list)

    @property
    def pins(self) -> dict[str, dict[str, int]]:
        """What the task's runs receive as ``user_overrides["pins"]``: the version of each id it reads at its
        latest."""
        pins: dict[str, dict[str, int]] = {}
        for read in self.reads:
            if read.pinned:
                pins.setdefault(read.kind, {})[read.id] = read.version
        return pins

    def to_dict(self) -> dict:
        return {
            "task_id": self.task_id,
            "task_version": self.task_version,
            "content_hash": self.content_hash,
            "floating": self.floating,
            "reads": [read.to_dict() for read in self.reads],
            "unread": [ref.to_dict() for ref in self.unread],
            "undeclared_steps": list(self.undeclared_steps),
        }

    @classmethod
    def from_dict(cls, data: dict) -> TaskLock:
        return cls(
            task_id=data["task_id"],
            task_version=data["task_version"],
            content_hash=data["content_hash"],
            floating=bool(data.get("floating")),
            reads=[LockedRead.from_dict(read) for read in data.get("reads") or []],
            unread=[UnreadRef.from_dict(ref) for ref in data.get("unread") or []],
            undeclared_steps=list(data.get("undeclared_steps") or []),
        )


@dataclass(frozen=True)
class RoleModel:
    """The model a role asks for where no step or agent names one, and the layer it came from
    (``agent_env.config.model.ModelSource``); and the host, never a key or a URL's userinfo, of the endpoint its calls
    go to, None for a model routed natively. A step's own model is part of its task's content, so the task's hash
    covers it."""

    model: Optional[str]
    source: Optional[str]
    endpoint_host: Optional[str]

    def to_dict(self) -> dict:
        return {"model": self.model, "source": self.source, "endpoint_host": self.endpoint_host}

    @classmethod
    def from_dict(cls, data: dict) -> RoleModel:
        return cls(model=data.get("model"), source=data.get("source"), endpoint_host=data.get("endpoint_host"))


@dataclass
class IntentLock:
    """What every run of an eval instance was planned with, beside its tasks' locks: each role's ``RoleModel`` by the
    role's name (``agent_env.config.model.ModelRole``); the runs' ``overrides``, without secrets, with an endpoint
    override as its host alone; the result rules version its runs record their results under; the versions of
    the agent-env packages it was planned with, by distribution name; and how its summary scores the runs
    (``scoring``: the ``grade`` picked in place of each task's headline and the ``min_passing_score``, those set),
    saved only when set."""

    roles: dict[str, RoleModel]
    overrides: dict[str, Any]
    result_rules_version: int
    packages: dict[str, Optional[str]]
    lock_version: int = LOCK_VERSION
    scoring: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict:
        return {
            "lock_version": self.lock_version,
            "roles": {name: role.to_dict() for name, role in self.roles.items()},
            "overrides": self.overrides,
            "result_rules_version": self.result_rules_version,
            "packages": dict(self.packages),
            **({"scoring": dict(self.scoring)} if self.scoring else {}),
        }

    @classmethod
    def from_dict(cls, data: dict) -> IntentLock:
        return cls(
            roles={name: RoleModel.from_dict(role) for name, role in (data.get("roles") or {}).items()},
            overrides=data.get("overrides") or {},
            result_rules_version=data["result_rules_version"],
            packages=data.get("packages") or {},
            lock_version=data.get("lock_version", LOCK_VERSION),
            scoring=data.get("scoring") or {},
        )
