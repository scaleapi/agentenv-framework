"""Record a computer env's display. ``start_computer_recording`` starts a recording on a deployed env whose card, or
whose child env's card (``environment_name``), declares computer-recording/v1, with a grant to upload its segments
under a namespace of its own;
``end_computer_recording`` ends it and registers its segments and manifest as one FileArtifactUniverse. Teardown ends
what a run left open, with fresh grants, before any env closes (``end_open_recordings``), and registers from its
namespace one it didn't end in time (``register_open_recordings``); a computer env also ends its own as it closes or
resets."""
from __future__ import annotations

import json
import logging
import uuid
from typing import ClassVar, Optional

from agentenv_protocol.computer.annotate import AnnotateOptions, options_problem
from agentenv_protocol.computer.card import COMPUTER_RECORDING
from agentenv_protocol.computer.manifest import ManifestSegment, RecordingManifest
from agentenv_protocol.computer.recording import MANIFEST
from agentenv_protocol.client import find_extension
from pydantic import ValidationError

from agent_env.artifact import FileArtifact
from agent_env.artifact.artifacts.file_artifact_universe import FileArtifactUniverse
from agent_env.artifact.store import get_artifact_store
from agent_env.config import get_config
from agent_env.entity.refs import EntityRef
from agent_env.env.env import EnvCapabilityUnsupported
from agent_env.store.ids import derive_id, is_local_id, validate_local_id
from agent_env.task_step.context import TaskStepContext
from agent_env.task_step.task_step import TaskStep, TaskStepDependency
from agent_env.task_step.task_steps.recordings import (
    ERROR_CHARS,
    end_open,
    off_loop,
    recording_grant,
    recording_namespace,
    refuse_no_network,
    register_open,
    register_off_loop,
    why,
)

logger = logging.getLogger(__name__)

#: ``context.metadata[RECORDINGS_KEY][name]``: each recording a run started, open or ended.
RECORDINGS_KEY = "computer_recordings"
_KEY_PREFIX = "agentenv-recordings"
_MAX_SEGMENT_BYTES = 5 << 30
#: The segments a grant takes: a recording also rolls over early, on a size change or after a gap.
MAX_SEGMENTS = 10_000
MAX_RECORDING_BYTES = 64 << 30


class AnnotationSettings(AnnotateOptions):
    """``start_computer_recording``'s ``annotation_settings``: whether the recording draws its inputs, as it does
    unless ``is_enabled`` is false, and the options its driver's ``annotate`` takes, which the step passes on."""

    is_enabled: bool = True


class StartComputerRecordingTaskStep(TaskStep):
    """Start recording a deployed env's display, or its child env ``environment_name``'s, under ``name``, its driver
    drawing each input over the frames unless ``annotation_settings`` says ``is_enabled: false``; a driver that
    can't, as one composed before agent-env drew inputs, records it plain. Best effort by default."""

    type: ClassVar[str] = "start_computer_recording"
    entity_refs = (EntityRef.env("env_id"),)

    def __init__(self, id: str, version: Optional[int], env_id: str, name: str, fps: Optional[int] = None,
                 max_edge: Optional[int] = None, cursor: bool = True, environment_name: Optional[str] = None,
                 annotation_settings: Optional[dict] = None, depends_on: Optional[list[TaskStepDependency]] = None,
                 fail_task_on_error: bool = False):
        super().__init__(id, version, depends_on=depends_on, fail_task_on_error=fail_task_on_error)
        if not env_id or not name:
            raise ValueError("start_computer_recording needs an env_id and a name for the recording")
        self.env_id, self.name, self.fps, self.max_edge, self.cursor = env_id, name, fps, max_edge, cursor
        self.environment_name = environment_name
        self.annotation_settings = annotation_settings
        try:
            self.annotation = AnnotationSettings.model_validate({} if annotation_settings is None else
                                                                annotation_settings)
        except ValidationError as e:
            raise ValueError(f"start_computer_recording's annotation_settings: "
                             f"{options_problem(e, AnnotationSettings)}") from None

    @property
    def annotates(self) -> bool:
        """Whether the recording draws each input, as it does unless its settings turn it off."""
        return self.annotation.is_enabled

    def to_dict(self) -> dict:
        data = {**super().to_dict(), "env_id": self.env_id, "name": self.name, "fps": self.fps,
                "max_edge": self.max_edge, "cursor": self.cursor}
        if self.environment_name is not None:  # left out otherwise, so a step without one serializes as before
            data["environment_name"] = self.environment_name
        if self.annotation_settings is not None:  # left out otherwise, so a step without them serializes as before
            data["annotation_settings"] = self.annotation_settings
        return data

    @classmethod
    def from_dict(cls, data: dict) -> StartComputerRecordingTaskStep:
        base = cls._base_from_dict(data)
        base["fail_task_on_error"] = data.get("fail_task_on_error", False)
        return cls(**base, env_id=data["env_id"], name=data["name"], fps=data.get("fps"),
                   max_edge=data.get("max_edge"), cursor=data.get("cursor", True),
                   environment_name=data.get("environment_name"),
                   annotation_settings=data.get("annotation_settings"))

    async def execute(self, context: TaskStepContext) -> TaskStepContext:
        recordings = context.metadata.setdefault(RECORDINGS_KEY, {})
        if (recordings.get(self.name) or {}).get("state") == "open":
            error = RuntimeError(f"a recording named {self.name!r} is already open in this run; give this one "
                                 "another name")
            logger.warning("start_computer_recording: %s", error)
            if self.fail_task_on_error:
                raise error
            return context
        # A retried step joins its first attempt's recording, so it keeps that attempt's namespace too.
        request_id = f"{context.instance_id}:{self.id}" if context.instance_id else uuid.uuid4().hex
        try:
            deployed = _deployed(context, self.env_id)
            refuse_no_network(deployed)
            namespace = recording_namespace(request_id, _KEY_PREFIX)
            grant = _grant(deployed, namespace, self.environment_name)
            annotated = self.annotates and _annotates(deployed, self.environment_name)
            if self.annotates and not annotated:
                logger.warning("start_computer_recording %s on %s: its driver can't draw inputs, its card listing no "
                               "annotate, as a computer composed before agent-env drew them; recording it plain",
                               self.name, self.env_id)
            options = self.annotation.model_dump(exclude={"is_enabled"}, exclude_unset=True)
            started = await deployed.invoke(COMPUTER_RECORDING, "start", {
                "request_id": request_id, "fps": self.fps, "max_edge": self.max_edge, "cursor": self.cursor,
                "upload": grant, **({"annotate": options} if annotated else {})},
                environment_name=self.environment_name)
        except Exception as e:
            recordings[self.name] = {"env_id": self.env_id, "state": "failed", "error": why(e)}
            logger.warning("start_computer_recording %s on %s: %s", self.name, self.env_id, e)
            if self.fail_task_on_error:
                raise
            return context
        recordings[self.name] = {
            "env_id": self.env_id, "recording_id": started["recording_id"], "started_at": started["started_at"],
            "namespace": namespace, "state": "open", "annotated": annotated}
        if self.environment_name is not None:
            recordings[self.name]["environment_name"] = self.environment_name
        logger.info("start_computer_recording %s on %s: %s", self.name, self.env_id, started["recording_id"])
        return context


class EndComputerRecordingTaskStep(TaskStep):
    """End the recording ``name`` and register it. Best effort by default."""

    type: ClassVar[str] = "end_computer_recording"
    entity_refs = ()

    def __init__(self, id: str, version: Optional[int], name: str,
                 depends_on: Optional[list[TaskStepDependency]] = None, fail_task_on_error: bool = False):
        super().__init__(id, version, depends_on=depends_on, fail_task_on_error=fail_task_on_error)
        if not name:
            raise ValueError("end_computer_recording needs the name its start_computer_recording gave")
        self.name = name

    def to_dict(self) -> dict:
        return {**super().to_dict(), "name": self.name}

    @classmethod
    def from_dict(cls, data: dict) -> EndComputerRecordingTaskStep:
        base = cls._base_from_dict(data)
        base["fail_task_on_error"] = data.get("fail_task_on_error", False)
        return cls(**base, name=data["name"])

    async def execute(self, context: TaskStepContext) -> TaskStepContext:
        entry = (context.metadata.get(RECORDINGS_KEY) or {}).get(self.name)
        if entry is None:
            error = RuntimeError(f"no recording named {self.name!r} was started in this run")
            logger.warning("end_computer_recording: %s", error)
            if self.fail_task_on_error:
                raise error
            return context
        await end_recording(context, self.name, "end")
        if self.fail_task_on_error and entry["state"] != "ended":
            raise RuntimeError(f"recording {self.name!r} didn't end: {entry.get('error')}")
        return context


async def end_open_recordings(context: TaskStepContext, env_ids: Optional[list[str]] = None) -> None:
    """End and register every recording still open in ``context`` (of ``env_ids`` only, when given), each with a fresh
    grant, before its computer is torn down, whatever env serves it; ``end_recording`` says what happened to each."""
    await end_open(context, RECORDINGS_KEY, env_ids, end_recording)


def register_open_recordings(context: TaskStepContext, env_ids: Optional[list[str]] = None) -> None:
    """Register every recording still open in ``context`` (of ``env_ids`` only, when given) from what its namespace
    holds: the manifest its driver uploaded when its env ended it, or else the segments alone. Teardown calls it once
    the envs have closed, for one ``end_open_recordings`` didn't end in time. Never raises: each entry says what
    happened."""
    register_open(context, RECORDINGS_KEY, env_ids, _from_namespace, _registered, "recording")


async def end_recording(context: TaskStepContext, name: str, reason: str) -> None:
    """End the open recording ``name`` with a fresh grant and register it. When the driver no longer knows it, as after
    a restart or once its env ended it, what its namespace holds is registered instead. Never raises: the entry says
    what happened."""
    entry = context.metadata[RECORDINGS_KEY][name]
    if entry.get("state") != "open":
        return
    try:
        deployed, environment_name = _deployed(context, entry["env_id"]), entry.get("environment_name")
        manifest = RecordingManifest.model_validate(await deployed.invoke(COMPUTER_RECORDING, "end", {
            "recording_id": entry["recording_id"], "upload": _grant(deployed, entry["namespace"], environment_name, "end"),
            "reason": reason}, environment_name=environment_name))
    except Exception as e:
        logger.warning("end_computer_recording %s: %s; registering what its namespace holds", name, e)
        entry["error"] = why(e)
        try:
            manifest = await off_loop(_from_namespace, entry)
        except Exception as listing:
            logger.warning("end_computer_recording %s: listing its namespace failed: %s", name, listing)
            entry["state"], entry["error"] = "failed", f"{entry['error']}; then {why(listing)}"[:ERROR_CHARS]
            return
    await register_off_loop(_registered, context, name, entry, manifest)


def _registered(context: TaskStepContext, name: str, entry: dict, manifest: RecordingManifest) -> None:
    """Register the recording ``name`` as ``manifest`` says it went, and its entry as ended, or as failed."""
    try:
        entry["artifact"] = _register(context, name, entry["namespace"], manifest)
    except Exception as e:
        logger.warning("recording %s: registering it failed: %s", name, e)
        entry["state"], entry["error"] = "failed", why(e)
        return
    uploaded = [s for s in manifest.segments if s.uploaded]
    entry.update(state="ended", ended_by=manifest.ended_by, segments=len(uploaded),
                 missing_segments=len(manifest.segments) - len(uploaded))
    if manifest.source is not None:  # the driver's own says whether it drew; one rebuilt from segments can't
        entry["annotated"] = manifest.annotate is not None
    logger.info("recording %s: %d segments, ended by %s", name, len(uploaded), manifest.ended_by)


def _deployed(context: TaskStepContext, env_id: str):
    deployed = next((d for d in context.deployed_envs if d.env_id == env_id), None)
    if deployed is None:
        raise RuntimeError(f"env {env_id!r} isn't deployed in this run")
    return deployed


def _grant(deployed, namespace: str, environment_name: Optional[str] = None, method: str = "start") -> dict:
    """A grant for a computer recording's segments and manifest. EnvCapabilityUnsupported when the env's card, or its
    child's, declares no recording."""
    extension = _recording_extension(deployed, environment_name)
    if extension is None:
        raise EnvCapabilityUnsupported(COMPUTER_RECORDING, method, deployed.env_id,
                                       getattr(deployed, "instance_id", None), environment_name)
    return recording_grant(deployed, extension.get("params") or {}, namespace, MAX_SEGMENTS + 1, _MAX_SEGMENT_BYTES,
                           MAX_RECORDING_BYTES)


def _recording_extension(deployed, environment_name: Optional[str]) -> Optional[dict]:
    card = deployed.environment_card if environment_name is None else deployed.get_child_env_card(environment_name)
    return find_extension(card or {}, COMPUTER_RECORDING)


def _annotates(deployed, environment_name: Optional[str]) -> bool:
    """Whether the env's driver, or its child's, draws inputs over a recording's frames: its card lists annotate."""
    return "annotate" in ((_recording_extension(deployed, environment_name) or {}).get("params") or {})


def _from_namespace(entry: dict) -> RecordingManifest:
    """What the recording's namespace holds, for a recording its driver didn't end for the run: the manifest the driver
    uploaded beside the segments when it ended it, or else one of the segments there."""
    store = get_config().get_object_store()
    root = entry["namespace"].rstrip("/") + "/"
    urls = store.list_at(root)
    if (uploaded := f"{root}{entry.get('recording_id')}/{MANIFEST}") in urls:
        return RecordingManifest.model_validate(json.loads(store.get(uploaded)))
    paths = sorted(url[len(root):] for url in urls if url.endswith(".mp4"))
    return RecordingManifest(recording_id=entry.get("recording_id"), ended_by="error", error=entry.get("error"),
                             segments=[ManifestSegment(index=i, path=path, uploaded=True)
                                       for i, path in enumerate(paths)])


def _register(context: TaskStepContext, name: str, namespace: str, manifest: RecordingManifest) -> dict:
    """The uploaded segments and the manifest as FileArtifacts, pointing at the objects, in one universe."""
    universe_id = derive_id(context.instance_id or "run", f"recording-{name}")
    if is_local_id(universe_id):
        validate_local_id(universe_id)
    objects, documents = get_config().get_object_store(), get_artifact_store()
    root = namespace.rstrip("/")
    manifest_url = objects.put(objects.get_object_key(f"{root}/manifest.json"),
                               json.dumps(manifest.wire(), indent=1).encode(), content_type="application/json",
                               allow_overwrite=True)
    files = {"manifest.json": (manifest_url, "application/json")}
    for segment in manifest.segments:
        if segment.uploaded:
            files[segment.path.replace("/", "-")] = (f"{root}/{segment.path}", "video/mp4")
    stored = {filename: documents.put_document(FileArtifact(
        id=derive_id(universe_id, filename), filename=filename, content_type=content_type, object_url=url,
        description=f"Recording {name!r} of task instance {context.instance_id}"))
        for filename, (url, content_type) in files.items()}
    universe = FileArtifactUniverse.put(id=universe_id, file_artifacts=stored)
    return {"id": universe.id, "version": universe.version}
