"""The records each attempt of a run keeps on its task instance (``agent_env.task.run_lock`` makes them): ``RunRuntime``,
the code that ran it, and ``RunLock``, what it was asked to do, what it read and, as evidence, the sandboxes it ran on.
Every field is declared here, so a comparison of two runs can name each one it reads.

Each record is written twice by the process that runs the attempt, ``started`` and then ``finished`` (``Stage``), and
names the ``attempt_epoch`` it started under. Reading is lenient, since a newer version may have written the record to a
store several versions share: a key this version doesn't know is ignored, an optional one it lacks takes its default,
and a stage it doesn't know is kept as stored. A record that lacks a key every version writes, as its
``attempt_epoch`` or a lock's ``intent``, can't be read: its instance leaves it out (``TaskInstance``) and the store
keeps it as stored.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import StrEnum
from typing import Any, Optional

from agent_env.eval.lock import RoleModel

RUN_RECORD_VERSION = 1


def registry_name(entry_point_group: str) -> str:
    """A registry's name in a record: its entry-point group's without the ``agent_env.`` prefix (``task_steps``)."""
    return entry_point_group.removeprefix("agent_env.")


class Stage(StrEnum):
    """``started`` when the attempt began; ``finished`` once it ended, however it ended, with what it read."""

    STARTED = "started"
    FINISHED = "finished"


def _stage(value: Any) -> Stage | str:
    try:
        return Stage(value)
    except ValueError:
        return value


@dataclass
class InstalledPlugin:
    """An installed agent-env plugin's version, and how it was installed: ``index``, ``vcs@<commit>``, ``editable`` or
    ``local``; never a path."""

    version: Optional[str]
    origin: Optional[str]

    def to_dict(self) -> dict:
        return {"version": self.version, "origin": self.origin}

    @classmethod
    def from_dict(cls, data: dict) -> InstalledPlugin:
        return cls(version=data.get("version"), origin=data.get("origin"))


@dataclass
class RunRuntime:
    """The code that ran an attempt: the core's and protocol's versions by distribution name (``packages``, as an eval
    plan's ``IntentLock`` holds them), the Python version, each installed agent-env plugin, how the config file was
    found (``environment``, ``discovered`` or ``none``), and, by registry (``task_steps``, ``envs``, ``artifacts``,
    ``sandbox_providers``, ``env_providers``), the distribution that supplied each type the run used: its steps' from
    the start, the rest once it finished."""

    attempt_epoch: int
    packages: dict[str, Optional[str]]
    python: str
    plugins: dict[str, InstalledPlugin] = field(default_factory=dict)
    config_selected_by: Optional[str] = None
    types: dict[str, dict[str, Optional[str]]] = field(default_factory=dict)
    stage: Stage | str = Stage.STARTED
    record_version: int = RUN_RECORD_VERSION

    def to_dict(self) -> dict:
        return {
            "attempt_epoch": self.attempt_epoch,
            "record_version": self.record_version,
            "stage": str(self.stage),
            "packages": dict(self.packages),
            "python": self.python,
            "plugins": {name: plugin.to_dict() for name, plugin in self.plugins.items()},
            "config": {"selected_by": self.config_selected_by},
            "types": {group: dict(found) for group, found in self.types.items()},
        }

    @classmethod
    def from_dict(cls, data: dict) -> RunRuntime:
        return cls(
            attempt_epoch=data["attempt_epoch"],
            packages=dict(data.get("packages") or {}),
            python=data.get("python", ""),
            plugins={name: InstalledPlugin.from_dict(plugin) for name, plugin in (data.get("plugins") or {}).items()},
            config_selected_by=(data.get("config") or {}).get("selected_by"),
            types={group: dict(found) for group, found in (data.get("types") or {}).items()},
            stage=_stage(data.get("stage", Stage.STARTED)),
            record_version=data.get("record_version", RUN_RECORD_VERSION),
        )


@dataclass
class RunIntent:
    """What an attempt was asked to do, computed as an eval plan computes its own (``agent_env.eval.intent``): the task's
    id, version and content hash; ``steps_hash``, of its steps as this run runs them, its seed applied;
    ``trajectory_formats``, the formats beside native it prescribes to the agents whose trajectories its judges read,
    from its overrides or else the config, None for a record that predates it or when the value names them wrongly;
    its pins;
    each role's model and endpoint host as this process's config resolves them; its overrides without secrets; the
    result rules version; and ``sandbox_defaults``, the provider specs its config asks for where neither a step nor an
    override names one (``sandbox_provider.sandbox_defaults``), None for a record that predates them."""

    task_id: str
    task_version: int
    content_hash: str
    steps_hash: str
    pins: dict[str, dict[str, int]] = field(default_factory=dict)
    roles: dict[str, RoleModel] = field(default_factory=dict)
    overrides: dict[str, Any] = field(default_factory=dict)
    result_rules_version: int = 0
    trajectory_formats: Optional[list[str]] = None
    sandbox_defaults: Optional[dict[str, str]] = None

    def to_dict(self) -> dict:
        return {
            "task_id": self.task_id,
            "task_version": self.task_version,
            "content_hash": self.content_hash,
            "steps_hash": self.steps_hash,
            "trajectory_formats": None if self.trajectory_formats is None else list(self.trajectory_formats),
            "pins": self.pins,
            "roles": {name: role.to_dict() for name, role in self.roles.items()},
            "overrides": self.overrides,
            "result_rules_version": self.result_rules_version,
            "sandbox_defaults": None if self.sandbox_defaults is None else dict(self.sandbox_defaults),
        }

    @classmethod
    def from_dict(cls, data: dict) -> RunIntent:
        return cls(
            task_id=data["task_id"],
            task_version=data["task_version"],
            content_hash=data["content_hash"],
            steps_hash=data.get("steps_hash", ""),
            trajectory_formats=None if data.get("trajectory_formats") is None else list(data["trajectory_formats"]),
            pins=data.get("pins") or {},
            roles={name: RoleModel.from_dict(role) for name, role in (data.get("roles") or {}).items()},
            overrides=data.get("overrides") or {},
            result_rules_version=data.get("result_rules_version", 0),
            sandbox_defaults=None if data.get("sandbox_defaults") is None else dict(data["sandbox_defaults"]),
        )


@dataclass
class VerifierRecord:
    """A verifier step's type, the distribution and version that supplied it, its settings at the attempt's start, and
    ``graded_settings``, those its grade records, which a judge completes as it calls; None until this attempt grades."""

    type: str
    distribution: Optional[str]
    version: Optional[str]
    settings: dict[str, Any] = field(default_factory=dict)
    graded_settings: Optional[dict[str, Any]] = None

    def to_dict(self) -> dict:
        return {"type": self.type, "distribution": self.distribution, "version": self.version,
                "settings": self.settings, "graded_settings": self.graded_settings}

    @classmethod
    def from_dict(cls, data: dict) -> VerifierRecord:
        return cls(type=data["type"], distribution=data.get("distribution"), version=data.get("version"),
                   settings=data.get("settings") or {}, graded_settings=data.get("graded_settings"))


@dataclass(frozen=True)
class ReadRecord:
    """One entity version an attempt read: its kind, id, version and type; ``latest`` when the run asked for its
    latest, which its pins answer when they name it; ``alias`` when it came through an installed bundle's alias; and an
    image's identity (``DockerImageArtifact.image_identity``)."""

    kind: str
    id: str
    version: int
    type: Optional[str] = None
    latest: bool = False
    alias: bool = False
    image_identity: Optional[str] = None

    def to_dict(self) -> dict:
        return {"kind": self.kind, "id": self.id, "version": self.version, "type": self.type, "latest": self.latest,
                "alias": self.alias, "image_identity": self.image_identity}

    @classmethod
    def from_dict(cls, data: dict) -> ReadRecord:
        return cls(kind=data["kind"], id=data["id"], version=data["version"], type=data.get("type"),
                   latest=bool(data.get("latest")), alias=bool(data.get("alias")),
                   image_identity=data.get("image_identity"))


@dataclass(frozen=True)
class ImageRecord:
    """An image a sandbox ran: the container ``service`` that ran it, the ``reference`` it ran as, its ``digest`` and
    where that came from (``source``, an ``ImageSource``), None both when nothing names one; and its ``identity``, what
    the image is whichever build of it ran, when the deploy took it from an artifact."""

    service: str
    reference: str
    digest: Optional[str] = None
    source: Optional[str] = None
    identity: Optional[str] = None

    def to_dict(self) -> dict:
        return {"service": self.service, "reference": self.reference, "digest": self.digest, "source": self.source,
                "identity": self.identity}

    @classmethod
    def from_dict(cls, data: dict) -> ImageRecord:
        return cls(service=data["service"], reference=data["reference"], digest=data.get("digest"),
                   source=data.get("source"), identity=data.get("identity"))


@dataclass(frozen=True)
class SandboxRecord:
    """A sandbox an attempt ran on: the deployment that ran on it, its ``kind`` (``env``, ``agent`` or ``sandbox``) and
    ``name`` (the env's id, the agent's name in the run, or the agent's id for one the run keeps out of its context, as a
    judge's own; the sandbox's name; None for a deployment a retry rolled back, whose record keeps no name), its id, its
    provider's type, and the ``images`` its containers ran, as the attempt noted them, none on a sandbox it noted none
    on (one a resume lists that the attempt it resumed deployed, say), None for an attempt recorded before images
    were."""

    kind: str
    name: Optional[str]
    sandbox_id: str
    type: Optional[str] = None
    images: Optional[tuple[ImageRecord, ...]] = None

    def to_dict(self) -> dict:
        return {"kind": self.kind, "name": self.name, "sandbox_id": self.sandbox_id, "type": self.type,
                "images": None if self.images is None else [image.to_dict() for image in self.images]}

    @classmethod
    def from_dict(cls, data: dict) -> SandboxRecord:
        images = data.get("images")
        return cls(kind=data["kind"], name=data.get("name"), sandbox_id=data["sandbox_id"], type=data.get("type"),
                   images=None if images is None else tuple(ImageRecord.from_dict(image) for image in images))


@dataclass
class RunLock:
    """What an attempt was asked to do (``intent``) and what it resolved: each verifier's record by step id, and, once
    ``finished``, every entity version it read (``reads``), children included; the ids of the steps it ran
    (``steps_run``), in the task's order, a retry's included, as a resume runs only the rest; and whether it
    ``completed`` them, each reaching its end, a verdict that fails its step included; each None while ``started``,
    and the last two for a record without them. Its evidence, once ``finished``, is every sandbox its deployments ran on
    (``sandboxes``), each once; None while ``started`` and for a record without it."""

    attempt_epoch: int
    intent: RunIntent
    verifiers: dict[str, VerifierRecord] = field(default_factory=dict)
    reads: Optional[list[ReadRecord]] = None
    steps_run: Optional[list[str]] = None
    completed: Optional[bool] = None
    sandboxes: Optional[list[SandboxRecord]] = None
    stage: Stage | str = Stage.STARTED
    record_version: int = RUN_RECORD_VERSION

    @property
    def finished(self) -> bool:
        return self.stage == Stage.FINISHED

    def to_dict(self) -> dict:
        return {
            "attempt_epoch": self.attempt_epoch,
            "record_version": self.record_version,
            "stage": str(self.stage),
            "intent": self.intent.to_dict(),
            "resolved": {
                "verifiers": {step_id: verifier.to_dict() for step_id, verifier in self.verifiers.items()},
                "reads": None if self.reads is None else [read.to_dict() for read in self.reads],
                "steps_run": None if self.steps_run is None else list(self.steps_run),
                "completed": self.completed,
            },
            "evidence": {
                "sandboxes": None if self.sandboxes is None else [sandbox.to_dict() for sandbox in self.sandboxes],
            },
        }

    @classmethod
    def from_dict(cls, data: dict) -> RunLock:
        resolved = data.get("resolved") or {}
        reads = resolved.get("reads")
        sandboxes = (data.get("evidence") or {}).get("sandboxes")
        return cls(
            attempt_epoch=data["attempt_epoch"],
            intent=RunIntent.from_dict(data["intent"]),
            verifiers={step_id: VerifierRecord.from_dict(verifier)
                       for step_id, verifier in (resolved.get("verifiers") or {}).items()},
            reads=None if reads is None else [ReadRecord.from_dict(read) for read in reads],
            steps_run=None if resolved.get("steps_run") is None else list(resolved["steps_run"]),
            completed=resolved.get("completed"),
            sandboxes=None if sandboxes is None else [SandboxRecord.from_dict(sandbox) for sandbox in sandboxes],
            stage=_stage(data.get("stage", Stage.STARTED)),
            record_version=data.get("record_version", RUN_RECORD_VERSION),
        )
