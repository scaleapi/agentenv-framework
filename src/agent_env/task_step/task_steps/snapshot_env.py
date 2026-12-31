"""Snapshot a deployed env's live service state into a new EnvironmentUniverseArtifact: through its gateway, or without
one through the card its deployment recorded."""
from __future__ import annotations

import asyncio
import base64
import json
import logging
import mimetypes
import os
import tempfile
import uuid
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import PurePosixPath
from typing import TYPE_CHECKING, ClassVar, Optional
from urllib.parse import urlparse

import httpx

from agentenv_protocol import DATA_OBJECTS_EXTENSION_URI, METHOD_GET, FilePart, uploaded_object, uploaded_object_path
from agentenv_protocol import client as protocol_v1
from agentenv_protocol.client import GetDataResponse, find_extension, find_extension_method, intake_declaration, write_kinds
from agentenv_protocol.transfers import HttpPartsPutGrant, Uploaded, WriteNamespaceGrant, WriteObject, part_ranges
from agentenv_protocol.types import FileWithBytes

from agent_env.a2a_agent.object_transfer import ObjectLimits, namespace_grant
from agent_env.env.gateway.constants import CHANGES_PAGE_MAX, EXT_CHANGES_URI, EXT_TRAJECTORY_URI
from agent_env.store import get_config
from agent_env.store.base import GrantUnavailableError
from agent_env.store.ids import derive_id, derive_path_id, is_local_id, validate_local_id
from agent_env.store.object_store import MIN_GRANT_LIFETIME_SECONDS, ObjectStore
from agent_env.store.object_store.object_store import issues_grants_to
from agent_env.store.routing import in_local_run
from agent_env.task_step.context import TaskStepContext
from agent_env.task_step.snapshot_utils import drive_contents
from agent_env.entity.refs import EntityRef, RefRole
from agent_env.entity.scopes import FieldScope
from agent_env.task_step.task_step import StepRole, TaskStep, TaskStepDependency

if TYPE_CHECKING:
    from agent_env.env.legacy_protocol import BackingServer

logger = logging.getLogger(__name__)

DEFAULT_EXPORT_TIMEOUT_SECONDS = 600
DEFAULT_EXPORT_CONCURRENCY = 3
_CONNECT_TIMEOUT_SECONDS = 30

_TRAJECTORY_CAPTURE_BUDGET_SECONDS = 300
_CHANGES_CAPTURE_BUDGET_SECONDS = 300

# Must match the S3 credentials extension URI the server-side credentials mixin advertises.
_S3_CREDENTIALS_EXTENSION_URI = "urn:agentenv:add-s3-credentials/v1"

# What a service may upload through its snapshot grant: one bundle, as large as one upload to the
# store can be up to this.
ENV_SNAPSHOT_LIMITS = ObjectLimits(max_objects=1, max_object_bytes=50 * 1024**3, max_total_bytes=50 * 1024**3)
# What an environment whose data/get returns a file tree, a computer, may upload through its grant: each of its files,
# each as large as one upload to the store can be, up to this in all.
FILE_TREE_LIMITS = ObjectLimits(max_objects=100_000, max_object_bytes=50 * 1024**3, max_total_bytes=50 * 1024**3)
# How many of a file tree's files are written to the store at once.
_WRITES_IN_FLIGHT = 8
_SNAPSHOT_KEY_PREFIX = "agentenv-snapshots"
# The part size of a bundle uploaded in parts: the largest bundle allowed takes 400 presigned URLs.
_PART_BYTES = 128 * 1024**2


@dataclass(frozen=True)
class _SnapshotUpload:
    """Where one service may upload its snapshot bundle, and the grant it uploads with."""

    store: ObjectStore
    grant: WriteNamespaceGrant

    def object_url(self, path: str) -> str:
        return self.store.object_url(f"{self.grant.root_path}/{path}")


def _snapshot_upload(card: dict, timeout_seconds: float, sandbox_type: Optional[str],
                     limits: ObjectLimits = ENV_SNAPSHOT_LIMITS) -> Optional[_SnapshotUpload]:
    """A grant for a service advertising the data-objects form to upload its bundle with, or the files ``limits``
    allows, under a namespace of its own; None when it does not advertise the form, or the object store issues no
    grant that reaches the service's sandbox, of ``sandbox_type`` (None: unknown) and lasts the export."""
    if find_extension(card, DATA_OBJECTS_EXTENSION_URI) is None:
        return None
    config = get_config()
    store = config.get_object_store()
    if not issues_grants_to(store, sandbox_type):
        return None
    cap = store.max_single_upload_bytes or limits.max_object_bytes
    limits = ObjectLimits(
        max_objects=limits.max_objects,
        max_object_bytes=min(limits.max_object_bytes, cap),
        max_total_bytes=min(limits.max_total_bytes, cap),
    )
    namespace_url = store.object_url(f"{config.get_artifact_key_prefix()}{_SNAPSHOT_KEY_PREFIX}/{uuid.uuid4().hex}")
    try:
        grant = namespace_grant(
            store, namespace_url, limits=limits, expires_in=max(int(timeout_seconds), MIN_GRANT_LIFETIME_SECONDS)
        )
    except GrantUnavailableError as exc:
        logger.info("snapshot_env: the object store issues no snapshot upload grant (%s)", exc)
        return None
    return _SnapshotUpload(store, grant)


@dataclass(frozen=True)
class _PartsUpload:
    """A multipart upload one service may fill with its snapshot bundle, and the grant it fills it through. The
    object exists once ``complete`` accepts what the service says it sent."""

    store: ObjectStore
    object_url: str
    upload_id: str
    grant: WriteObject

    def complete(self, uploaded: Uploaded) -> str:
        """Assemble the object and return its url; ValueError when the store holds other than what was reported, or
        refuses, whose own error is only logged."""
        if uploaded.size_bytes > self.grant.max_bytes:
            raise ValueError(f"{uploaded.size_bytes} bytes were reported uploaded to {self.object_url}, over its limit")
        try:
            return self._assemble(uploaded)
        except ValueError:
            raise
        except Exception as e:  # a provider's own error type
            logger.warning("snapshot_env: could not complete the upload to %s (%s)", self.object_url, e)
            raise ValueError(f"the upload to {self.object_url} could not be completed ({type(e).__name__})") from e

    def _assemble(self, uploaded: Uploaded) -> str:
        parts = self.store.uploaded_parts(self.object_url, self.upload_id)
        reported = [length for _, length in part_ranges(uploaded.size_bytes, self.grant.write.part_bytes)]
        if [(p.number, p.size) for p in parts] != list(enumerate(reported, 1)):
            raise ValueError(f"the parts uploaded to {self.object_url} are not the {uploaded.size_bytes} bytes reported")
        return self.store.complete_multipart_upload(self.object_url, self.upload_id, [p.etag for p in parts])

    def abort(self) -> None:
        """Discard the upload. A failure is logged, not raised: the export has its result by now, or its own error."""
        try:
            self.store.abort_multipart_upload(self.object_url, self.upload_id)
        except Exception as e:
            logger.warning("snapshot_env: could not abort the upload to %s (%s)", self.object_url, type(e).__name__)


def _parts_upload(environment_name: str, timeout_seconds: float, sandbox_type: Optional[str]) -> Optional[_PartsUpload]:
    """An upload of ``environment_name``'s bundle in parts, which holds one past what a single upload to the store
    can; None when the store presigns no parts that reach the service's sandbox, of ``sandbox_type`` (None: unknown),
    or can't finish such an upload."""
    config = get_config()
    store = config.get_object_store()
    if not issues_grants_to(store, sandbox_type):
        return None
    object_url = store.object_url(
        f"{config.get_artifact_key_prefix()}{_SNAPSHOT_KEY_PREFIX}/{uuid.uuid4().hex}/{environment_name}.zip"
    )
    max_bytes = ENV_SNAPSHOT_LIMITS.max_object_bytes
    expires_in = max(int(timeout_seconds), MIN_GRANT_LIFETIME_SECONDS)
    upload_id = None
    try:
        upload_id = store.start_multipart_upload(object_url, "application/zip")
        if upload_id is None:
            return None
        # complete() lists the parts, which can take a permission that starting an upload doesn't: find out now,
        # while the service can still export another way.
        store.uploaded_parts(object_url, upload_id)
        # The part URLs end with the credentials that sign them, which a write grant's expiry accounts for. It is
        # issued before them: credentials renewed while they are signed last longer than it says, not shorter.
        expires_at = store.issue_write_grant(
            object_url, media_type="application/zip", max_bytes=max_bytes, expires_in=expires_in).expires_at
        urls = [store.signed_upload_part_url(object_url, upload_id, number, expires_in)
                for number, _ in enumerate(part_ranges(max_bytes, _PART_BYTES), 1)]
        grant = WriteObject(
            media_type="application/zip",
            max_bytes=max_bytes,
            write=HttpPartsPutGrant(kind="http-put-parts", part_bytes=_PART_BYTES, urls=urls, expires_at=expires_at),
        )
    except Exception as e:  # a provider's own error type
        logger.warning("snapshot_env: the object store takes no upload in parts for %s (%s: %s)",
                       environment_name, type(e).__name__, e)
        if upload_id is not None:
            _PartsUpload(store, object_url, upload_id, None).abort()
        return None
    return _PartsUpload(store, object_url, upload_id, grant)


async def _finish_in_thread(fn, *args):
    """``asyncio.to_thread(fn, *args)``, except that a caller cancelled meanwhile first waits for ``fn`` to return and
    aborts an upload it started, so neither an upload nor its completion outlives the caller's cleanup."""
    task = asyncio.ensure_future(asyncio.to_thread(fn, *args))
    try:
        return await asyncio.shield(task)
    except asyncio.CancelledError:
        await asyncio.wait([task])
        if task.exception() is None and isinstance(task.result(), _PartsUpload):
            await asyncio.to_thread(task.result().abort)
        raise


async def _push_s3_credentials(base_url: str, card: dict, timeout_seconds: float,
                               headers: Optional[dict[str, str]]) -> None:
    """Best-effort: push the object store's shared AWS creds + bucket to a service
    advertising add_s3_credentials, if the store shares any. Never raises (get_data falls back).
    An @local run's snapshots land in the local stores, so it hands a service no credentials to
    upload one to S3 with; the service returns it instead."""
    from agentenv_protocol import client as protocol_v1

    if protocol_v1.find_extension(card, _S3_CREDENTIALS_EXTENSION_URI) is None or in_local_run():
        return
    try:
        from agent_env.store.object_store import S3ObjectStore
    except ModuleNotFoundError:  # the aws extra: without it no object store is an S3ObjectStore
        return
    try:
        store = get_config().get_object_store()
        if not isinstance(store, S3ObjectStore):
            return
        env = await asyncio.to_thread(store.shared_credentials_env)
        if "AWS_ACCESS_KEY_ID" not in env:
            return
        params = {
            "aws_access_key_id": env["AWS_ACCESS_KEY_ID"],
            "aws_secret_access_key": env["AWS_SECRET_ACCESS_KEY"],
            "aws_session_token": env.get("AWS_SESSION_TOKEN"),
            "region_name": env.get("AWS_DEFAULT_REGION"),
            "bucket": store.bucket,
        }
        await protocol_v1.invoke_extension(
            base_url,
            card,
            _S3_CREDENTIALS_EXTENSION_URI,
            params,
            timeout=int(timeout_seconds),
            headers=headers,
        )
        logger.info("snapshot_env: pushed S3 creds to %s", base_url)
    except Exception:
        logger.warning(
            "snapshot_env: failed to push S3 creds to %s (get_data will fall back)",
            base_url,
            exc_info=True,
        )


@dataclass
class EnvSnapshotResult:
    environment_universe_artifact_id: str
    environment_universe_artifact_version: int
    environments_snapshotted: list[str]
    total: int


#: Where a run resumed mid-conversation names the checkpoint it goes on from (``task run --resume-from``), with the
#: changelog files its envs held before it (conversation_checkpoint.py).
RESUME_KEY = "conversation_resume"


def joined_changes(metadata: dict, env_id: str) -> list[dict]:
    """The changelog files a resumed run's envs held before it, oldest first, which its record of the run's changes
    puts first; [] for a run that wasn't resumed."""
    out: list[dict] = []
    for key, files in ((metadata.get(RESUME_KEY) or {}).get("env_changes") or {}).items():
        if key.split("@", 1)[0] == env_id:
            out.extend(files)
    return out


def segment_of(metadata: dict) -> int:
    """This run's segment: 0 for a run that wasn't resumed, else one more than the run it was resumed from."""
    return int((metadata.get(RESUME_KEY) or {}).get("segment") or 0)


class SnapshotEnvTaskStep(TaskStep):
    """Snapshot a deployed env's current service state into a new
    ``EnvironmentUniverseArtifact``.

    Picks the env from ``context.deployed_envs`` by ``env_instance_id``, else
    ``env_id``, else the context's single env; ``env_step_id`` narrows that to
    one ``deploy_env`` step's deployment when an env is deployed more than once.
    ``gateway_url``, ``snapshot_id`` and ``original_universe_artifact_id`` are
    optional overrides; universe metadata carries over from that id, else the
    loaded universe. The generated snapshot id is stable across
    retries of a run, so retries bump versions instead of minting
    duplicate universes.

    Output: ``context.metadata["env_snapshotted_universes"][self.id]`` =
    ``{"id", "version"}``. Fails the step if any service fails to export.
    Websites are snapshotted through their v1 data plane; a website serving
    none is left out, and one sharing its name with an MCP server is left to
    the MCP server, as a MultiEnv loads that name's artifact into it.
    A gdrive export that comes back as JSON takes its files' bytes from the source universe's data zip (``drive_contents``).

    ``include_env_changes`` also stores who changed what (urn:agentenv:changes/v1) under ``metadata["env_changes"]``.

    An env deployed without a gateway is reached through the card its deployment recorded, its environments the
    card's children, and itself first when it exports beside them, as a computer fronting its apps does, or itself
    alone. An
    environment whose data/get returns a file tree, a computer's, is kept file by file, each by its path, in its
    environment artifact.
    """

    type: ClassVar[str] = "snapshot_env"
    step_role = StepRole.EVIDENCE
    entity_refs = (
        EntityRef.env("env_id"),
        EntityRef.artifact("snapshot_id", role=RefRole.OUTPUT, artifact_type="environment_universe"),
        EntityRef.artifact("original_universe_artifact_id", artifact_type="environment_universe"),
    )
    # gateway_url stays the task's: with no deployed env, it's how the step finds the gateway to snapshot.
    field_scopes = {**TaskStep.field_scopes, "env_instance_id": FieldScope.USER}
    DEFAULT_EXPORT_TIMEOUT_SECONDS: ClassVar[int] = DEFAULT_EXPORT_TIMEOUT_SECONDS

    def __init__(
        self,
        id: str,
        version: Optional[int],
        env_id: Optional[str] = None,
        env_instance_id: Optional[str] = None,
        env_step_id: Optional[str] = None,
        gateway_url: Optional[str] = None,
        snapshot_id: Optional[str] = None,
        original_universe_artifact_id: Optional[str] = None,
        export_timeout_seconds: int = DEFAULT_EXPORT_TIMEOUT_SECONDS,
        include_env_trajectory: bool = False,
        include_env_changes: bool = False,
        depends_on: Optional[list[TaskStepDependency]] = None,
        fail_task_on_error: bool = True,
    ):
        super().__init__(id, version, depends_on=depends_on, fail_task_on_error=fail_task_on_error)
        self.env_id = env_id
        self.env_instance_id = env_instance_id
        self.env_step_id = env_step_id
        self.gateway_url = gateway_url
        self.snapshot_id = snapshot_id
        self.original_universe_artifact_id = original_universe_artifact_id
        self.export_timeout_seconds = export_timeout_seconds
        self.include_env_trajectory = include_env_trajectory
        self.include_env_changes = include_env_changes

    def to_dict(self) -> dict:
        base = super().to_dict()
        base["env_id"] = self.env_id
        base["env_instance_id"] = self.env_instance_id
        base["env_step_id"] = self.env_step_id
        base["gateway_url"] = self.gateway_url
        base["snapshot_id"] = self.snapshot_id
        base["original_universe_artifact_id"] = self.original_universe_artifact_id
        base["export_timeout_seconds"] = self.export_timeout_seconds
        base["include_env_trajectory"] = self.include_env_trajectory
        base["include_env_changes"] = self.include_env_changes
        return base

    @classmethod
    def from_dict(cls, data: dict) -> SnapshotEnvTaskStep:
        return cls(
            **cls._base_from_dict(data),
            env_id=data.get("env_id"),
            env_instance_id=data.get("env_instance_id"),
            env_step_id=data.get("env_step_id"),
            gateway_url=data.get("gateway_url"),
            snapshot_id=data.get("snapshot_id"),
            original_universe_artifact_id=data.get("original_universe_artifact_id"),
            export_timeout_seconds=data.get(
                "export_timeout_seconds", cls.DEFAULT_EXPORT_TIMEOUT_SECONDS
            ),
            include_env_trajectory=data.get("include_env_trajectory", False),
            include_env_changes=data.get("include_env_changes", False),
        )

    async def execute(self, context: TaskStepContext) -> TaskStepContext:
        from agent_env.env.env import Env, gateway_url_of

        snapshot_id = self._derive_snapshot_id(context)
        # Refused before any export: past here a write that fails only skips its service.
        if is_local_id(snapshot_id):
            validate_local_id(snapshot_id)
        deployed = self._resolve_deployed_env(context)
        env_id = self.env_id or (deployed.env_id if deployed else None)
        if not env_id:
            raise RuntimeError("snapshot_env could not resolve an env_id")
        gateway_url = self.gateway_url or gateway_url_of(deployed)
        if not gateway_url and not (deployed is not None and deployed.environment_card):
            raise RuntimeError(
                f"Deployed env '{env_id}' has no gateway_url, no recorded card to reach it through, and no override "
                "was provided"
            )

        if self.include_env_trajectory:
            entry: dict = {"captured_at_utc": datetime.now(timezone.utc).isoformat(), "capture_step_id": self.id}
            try:
                await asyncio.wait_for(self._capture_env_trajectory(entry, context, env_id, deployed), timeout=_TRAJECTORY_CAPTURE_BUDGET_SECONDS)
            except Exception as e:
                detail = f"{type(e).__name__}: {str(e)[:200]}"
                logger.warning(f"snapshot_env: env trajectory capture aborted (continuing): {detail}")
                entry["error"] = detail
            context.metadata.setdefault("env_trajectory", {})[env_id] = entry

        if self.include_env_changes:
            entry = {"captured_at_utc": datetime.now(timezone.utc).isoformat(), "capture_step_id": self.id}
            try:
                await asyncio.wait_for(self._capture_env_changes(entry, context, env_id, deployed),
                                       timeout=_CHANGES_CAPTURE_BUDGET_SECONDS)
            except Exception as e:
                detail = f"{type(e).__name__}: {str(e)[:200]}"
                logger.warning(f"snapshot_env: env changes capture aborted (continuing): {detail}")
                entry["error"] = detail
            context.metadata.setdefault("env_changes", {})[env_id] = entry

        # Pin the env version the sandbox actually runs, so service enumeration
        # can't drift if the env was re-registered since this sandbox deployed.
        env_version = deployed.env_version if deployed else None
        env = await asyncio.to_thread(Env.get, env_id, env_version)

        result = await self.snapshot_env_state(
            env=env,
            gateway_url=gateway_url,
            snapshot_id=snapshot_id,
            deployed=deployed,
            original_universe_artifact_id=self.original_universe_artifact_id,
            export_timeout_seconds=self.export_timeout_seconds,
        )

        logger.info(
            f"snapshot_env: {env_id} -> {result.environment_universe_artifact_id} "
            f"v{result.environment_universe_artifact_version} "
            f"({len(result.environments_snapshotted)}/{result.total} services)"
        )
        # Identifiers only — the context is heartbeated into task_instances.
        context.metadata.setdefault("env_snapshotted_universes", {})[self.id] = {
            "id": result.environment_universe_artifact_id,
            "version": result.environment_universe_artifact_version,
        }
        return context

    # ── internals ────────────────────────────────────────────────────────────

    @staticmethod
    def _deploy_step_of(deployed_env) -> Optional[str]:
        return (deployed_env.metadata or {}).get("deploy_step_id")

    def _select_by_step_id(self, candidates: list) -> list:
        """The candidates ``env_step_id`` names; all of them when it isn't set."""
        if self.env_step_id is None:
            return candidates
        # A filter, not a hint: an unmatched id is an error, never a substitute.
        # Empty candidates are left to the callers' own not-deployed handling.
        named = [d for d in candidates if self._deploy_step_of(d) == self.env_step_id]
        if candidates and not named:
            raise RuntimeError(
                f"snapshot_env '{self.id}': env_step_id '{self.env_step_id}' names no deployment of "
                f"{self._env_label} (deployed by: {[self._deploy_step_of(d) for d in candidates]})"
            )
        return named

    @property
    def _env_label(self) -> str:
        return f"env '{self.env_id}'" if self.env_id else "any deployed env"

    def _resolve_deployed_env(self, context: TaskStepContext):
        """The DeployedEnv this step targets, or None in pure-override mode."""
        if self.env_instance_id:
            deployed = next(
                (d for d in context.deployed_envs if d.instance_id == self.env_instance_id),
                None,
            )
            if deployed is None:
                raise RuntimeError(
                    f"No deployed env with instance_id '{self.env_instance_id}' in context "
                    f"(have: {[d.instance_id for d in context.deployed_envs]})"
                )
            return deployed
        if self.env_id:
            matches = self._select_by_step_id(
                [d for d in context.deployed_envs if d.env_id == self.env_id]
            )
            if len(matches) > 1:
                raise RuntimeError(
                    f"snapshot_env '{self.id}': {len(matches)} deployments of env '{self.env_id}' "
                    f"(deployed by: {[self._deploy_step_of(d) for d in matches]}). Set env_step_id "
                    "to the deploy_env step this snapshot should target."
                )
            deployed = matches[0] if matches else None
            if deployed is None and self.gateway_url:
                return None  # pure-override mode: env_id + gateway_url suffice
            if deployed is None:
                raise RuntimeError(
                    f"No deployed env with env_id '{self.env_id}' in context "
                    f"(have: {[d.env_id for d in context.deployed_envs]}) and no "
                    "gateway_url override was provided"
                )
            return deployed
        # `env_step_id` alone also names one of k, so it answers this ambiguity.
        candidates = self._select_by_step_id(context.deployed_envs)
        if len(candidates) == 1:
            return candidates[0]
        raise RuntimeError(
            "snapshot_env needs env_id, env_instance_id or env_step_id when the context has "
            f"{len(context.deployed_envs)} deployed envs "
            f"(have: {[d.env_id for d in context.deployed_envs]})"
        )

    async def _capture_env_trajectory(self, entry: dict, context: TaskStepContext, env_id: str, deployed) -> None:
        """Stream the trajectory to a temp file, upload it verbatim (no envelope), and fill ``entry``."""
        method, url = _trajectory_route(deployed, self.gateway_url)
        headers = deployed.control_headers_for(url) if deployed is not None else None
        store = get_config().get_object_store()
        event_count = 0
        timeout = httpx.Timeout(_TRAJECTORY_CAPTURE_BUDGET_SECONDS, connect=_CONNECT_TIMEOUT_SECONDS)
        tmp = tempfile.NamedTemporaryFile(suffix=".jsonl", delete=False)
        try:
            async with httpx.AsyncClient(timeout=timeout) as client:
                async with client.stream(method, url, headers=headers) as response:
                    response.raise_for_status()
                    async for chunk in response.aiter_bytes():
                        tmp.write(chunk)
                        event_count += chunk.count(b"\n")
            tmp.close()
            instance_key = context.instance_id or f"adhoc-{uuid.uuid4().hex[:12]}"
            key = (
                f"{get_config().get_artifact_key_prefix()}env_trajectory/"
                f"instance_id={instance_key}/{env_id}-{uuid.uuid4().hex[:8]}.jsonl"
            )
            object_url = await asyncio.to_thread(store.put_file, key, tmp.name, "application/jsonl")
        finally:
            tmp.close()
            os.unlink(tmp.name)
        entry["object_url"] = object_url
        entry["event_count"] = event_count

    async def _capture_env_changes(self, entry: dict, context: TaskStepContext, env_id: str, deployed) -> None:
        """Page the gateway's changes into a JSONL upload; fill ``entry`` with its url and attribution counts.

        In a run resumed from a conversation checkpoint, the env this run deployed holds only the changes since the
        resume, so the changes the runs it went on from made before their checkpoints go first, as recorded at each
        checkpoint, and every row says which run it came from (``run_segment``: 0 the first, 1 its first resume ...)."""
        method, url = _changes_route(deployed, self.gateway_url)
        headers = deployed.control_headers_for(url) if deployed is not None else None
        counts = {"change_count": 0, "attributed_count": 0, "ambiguous_count": 0}
        timeout = httpx.Timeout(_CHANGES_CAPTURE_BUDGET_SECONDS, connect=_CONNECT_TIMEOUT_SECONDS)
        earlier = joined_changes(context.metadata, env_id)
        segment = segment_of(context.metadata) if earlier or context.metadata.get(RESUME_KEY) else None
        tmp = tempfile.NamedTemporaryFile(suffix=".jsonl", delete=False)
        try:
            for part in earlier:
                data = await asyncio.to_thread(lambda u=part["object_url"]: get_config().get_object_store_at(u).get(u))
                for line in data.decode().splitlines():
                    if not line.strip():
                        continue
                    change = {**json.loads(line), "run_segment": part.get("segment", 0)}
                    tmp.write((json.dumps(change, default=str) + "\n").encode())
                    counts["change_count"] += 1
                    counts["attributed_count"] += len(change.get("actors") or []) == 1
                    counts["ambiguous_count"] += len(change.get("actors") or []) > 1
            if earlier:
                entry["joined_from_checkpoints"] = counts["change_count"]
            after_id, has_more = 0, True
            async with httpx.AsyncClient(timeout=timeout) as client:
                while has_more:
                    response = await client.request(method, url, params={"after_id": after_id, "limit": CHANGES_PAGE_MAX},
                                                    headers=headers)
                    response.raise_for_status()
                    page = response.json()
                    for change in page["changes"]:
                        row = change if segment is None else {**change, "run_segment": segment}
                        tmp.write((json.dumps(row, default=str) + "\n").encode())
                        counts["change_count"] += 1
                        counts["attributed_count"] += len(change["actors"]) == 1
                        counts["ambiguous_count"] += len(change["actors"]) > 1
                        after_id = change["id"]
                    has_more = page["has_more"]
            tmp.close()
            instance_key = context.instance_id or f"adhoc-{uuid.uuid4().hex[:12]}"
            key = (
                f"{get_config().get_artifact_key_prefix()}env_changes/"
                f"instance_id={instance_key}/{env_id}-{uuid.uuid4().hex[:8]}.jsonl"
            )
            object_url = await asyncio.to_thread(get_config().get_object_store().put_file, key, tmp.name,
                                                 "application/jsonl")
        finally:
            tmp.close()
            os.unlink(tmp.name)
        entry["object_url"] = object_url
        entry.update(counts)

    def _derive_snapshot_id(self, context: TaskStepContext) -> str:
        if self.snapshot_id:
            return self.snapshot_id
        instance_id = context.instance_id or context.metadata.get("instance_id")
        if instance_id:
            # Stable per run instance: activity retries re-put the same ids.
            return derive_id(instance_id, f"snapshot-{self.id}")
        generated = derive_id(f"adhoc-{uuid.uuid4().hex[:12]}", f"snapshot-{self.id}")
        logger.warning(
            f"snapshot_env: no instance_id in context; using random snapshot_id "
            f"{generated} (retries will not be idempotent)"
        )
        return generated

    @staticmethod
    def _resolve_loaded_universe_ref(deployed) -> Optional[tuple[str, Optional[int]]]:
        """(id, version) of the universe this instance recorded loading, or None (best-effort)."""
        instance_id = getattr(deployed, "instance_id", None) if deployed else None
        if not instance_id:
            return None
        try:
            from agent_env.env.store import get_env_instance_store

            su = get_env_instance_store().get_environment_universe(instance_id)
        except Exception:
            logger.warning("snapshot_env: could not read loaded universe for %s", instance_id, exc_info=True)
            return None
        return (su["id"], su.get("version")) if su and su.get("id") else None

    @staticmethod
    def _snapshot_servers(servers: list[BackingServer], env) -> list[BackingServer]:
        """The servers to snapshot of ``servers`` (``legacy_protocol.backing_servers``), one per environment_name: a
        universe names each environment by it, and a load hands an environment of a name an MCP server and a website
        share to the MCP server, so a server whose name one kept earlier holds (the env itself, else an MCP server) is
        left out, and logged."""
        if not servers:
            raise RuntimeError(
                f"Env '{env.id}' v{env.version} has no MCP services or websites to snapshot "
                "(its card lists no child envs, and its definition names no mcp_server_envs, website_envs or environment_name)"
            )
        if not all(server.environment_name for server in servers):
            raise RuntimeError(f"Env '{env.id}' v{env.version} has a card naming no environment to snapshot")
        kept: dict[str, BackingServer] = {}
        for server in sorted(servers, key=lambda s: not s.mcp):
            if (holder := kept.get(server.environment_name)) is not None:
                logger.warning(f"snapshot_env: {'website' if not server.mcp else 'server'} {server.environment_name!r} "
                               f"of {env.id} is not snapshotted: it shares its name with the {'MCP server' if holder.mcp else 'website'} "
                               "kept, and a universe names an environment by its name")
                continue
            kept[server.environment_name] = server
        return list(kept.values())

    @staticmethod
    async def _export_environment_to_file(
        gateway_url: Optional[str], environment_name: str, tmp_path: str, timeout_seconds: float, deployed=None,
        data_get_params: Optional[dict] = None, mcp: bool = True, server: Optional[BackingServer] = None,
    ) -> Optional[str | tuple[GetDataResponse, Optional[_SnapshotUpload]]]:
        """Export one service, an MCP server or with ``mcp=False`` a website; return the
        suffix written (".json"/".zip") to ``tmp_path``, or the object url a FilePart names
        when the service uploaded the bundle itself (nothing written to ``tmp_path`` then —
        export_one registers it), or, for an environment whose card declares a file tree, its
        data/get answer and the upload it answered under, which export_one keeps file by file,
        or None for a service serving no v1 data plane: a website with no card, or a service whose card declares
        operations without data/get. ``data_get_params`` go to its data/get. ``server`` is the service as the env's
        card lists it (``legacy_protocol.backing_servers``), its card and route; without it, the service is looked up
        by name on ``deployed``'s stored card, or probed live at its gateway path.

        v1 ``get_data``, handed a parts grant when the service takes one, else a namespace grant when
        it takes the data-objects form: an upload through either → its object url; ``DataPart`` → json; ``FilePart`` →
        object url (no download) / base64 ``bytes`` / streamed relative-or-same-origin ``uri`` →
        ".zip"; else legacy ``GET /export-state`` streamed to disk with a first-byte JSON
        guard. Errors are caught by the caller (fails just this service)."""
        from agent_env.env import legacy_protocol

        if server is not None:
            mcp = server.mcp
            base_url = await legacy_protocol.server_v1_base_url(server, gateway_url)
        else:
            base_url = await legacy_protocol.v1_base_url(deployed, gateway_url, environment_name, mcp=mcp)
        card_base, card = None, None
        if base_url is not None:
            card_base, card = (await legacy_protocol.server_card(server, gateway_url) if server is not None else
                               await legacy_protocol.child_env_card(deployed, gateway_url, environment_name, mcp=mcp))
            if card is not None and protocol_v1.serves(card, METHOD_GET) is False:
                logger.info(f"snapshot_env: {environment_name}'s card declares {protocol_v1.operations(card)}, no {METHOD_GET}")
                return None
        if base_url is None and not mcp:
            return None
        if base_url is not None:
            headers = deployed.control_headers_or_grant(base_url) if deployed is not None else None
            if returns_file_tree(card or {}):
                upload = await asyncio.to_thread(_snapshot_upload, card or {}, timeout_seconds,
                                                 getattr(deployed, "sandbox_type", None), FILE_TREE_LIMITS)
                return await get_data(base_url, environment_name, timeout_seconds, upload, headers=headers,
                                      **(data_get_params or {}))
            sandbox_type = getattr(deployed, "sandbox_type", None)
            parts_upload = None
            if "http-put-parts" in write_kinds(card or {}):
                parts_upload = await _finish_in_thread(_parts_upload, environment_name, timeout_seconds, sandbox_type)
            completed = False
            try:
                upload = parts_upload or await asyncio.to_thread(_snapshot_upload, card or {}, timeout_seconds, sandbox_type)
                # Push S3 creds (no-op unless the service advertises the extension), with a grant too: a
                # bundle the grant cannot hold can still be uploaded with them.
                await _push_s3_credentials(card_base, card or {}, timeout_seconds, headers)
                resp, upload = await get_data(base_url, environment_name, timeout_seconds, upload, headers=headers,
                                              **(data_get_params or {}))
                part = resp.parts[0] if resp.parts else None
                if isinstance(upload, _PartsUpload):
                    if (uploaded := uploaded_object(part)) is not None:
                        object_url = await _finish_in_thread(upload.complete, uploaded)
                        completed = True
                        return object_url
                    upload = None
            finally:
                if parts_upload is not None and not completed:
                    await asyncio.to_thread(parts_upload.abort)
            if upload is not None and (path := uploaded_object_path(part)) is not None:
                return upload.object_url(path)
            if isinstance(part, FilePart):
                raw = getattr(part.file, "bytes", None)
                if raw is not None:
                    with open(tmp_path, "wb") as f:
                        f.write(base64.b64decode(raw))
                else:
                    uri = getattr(part.file, "uri", None)
                    if not uri:
                        # ValueError, not TypeError, so export_one catches it and
                        # fails only this service — not the whole snapshot.
                        raise ValueError(
                            f"FilePart for '{environment_name}' has neither bytes nor uri"
                        )
                    # Any url but http(s) is an object the service uploaded itself — hand
                    # it back as-is; export_one registers it directly (no download). Its
                    # last segment carries the shape (e.g. gdrive.zip).
                    scheme = urlparse(uri).scheme
                    if scheme and scheme not in ("http", "https"):
                        return uri
                    # A relative uri (e.g. "export-snapshot") means "stream it from
                    # my service endpoint" — resolve against the service base_url so
                    # multi-GB bundles never ride inline in the JSON-RPC response. An
                    # absolute one must be on that same origin: this process fetches it.
                    if not scheme:
                        uri = f"{base_url.rstrip('/')}/{uri.lstrip('/')}"
                    elif urlparse(uri)[:2] != urlparse(base_url)[:2]:
                        raise ValueError(
                            f"FilePart for '{environment_name}' names {uri!r}, which is not on its service's address {base_url}"
                        )
                    # The service names this url, so it gets the token only where it resolves under the service.
                    uri_headers = protocol_v1.granted_headers(uri, {base_url: protocol_v1.request_headers(base_url, headers)})
                    async with httpx.AsyncClient() as client:
                        async with client.stream(
                            "GET",
                            uri,
                            timeout=httpx.Timeout(
                                timeout_seconds, connect=_CONNECT_TIMEOUT_SECONDS
                            ),
                            headers=uri_headers,
                        ) as resp_file:
                            resp_file.raise_for_status()
                            with open(tmp_path, "wb") as f:
                                async for chunk in resp_file.aiter_bytes():
                                    f.write(chunk)
                return os.path.splitext(getattr(part.file, "name", "") or "")[1] or ".zip"
            state = part.data if part is not None else {}
            with open(tmp_path, "w") as f:
                json.dump(state, f, default=str)
            return ".json"

        legacy_url = f"{legacy_protocol.environment_base_url(gateway_url, environment_name, mcp=True)}/export-state"
        legacy_headers = deployed.control_headers_or_grant(legacy_url) if deployed is not None else None
        async with httpx.AsyncClient() as client:
            async with client.stream(
                "GET",
                legacy_url,
                timeout=httpx.Timeout(timeout_seconds, connect=_CONNECT_TIMEOUT_SECONDS),
                headers=protocol_v1.request_headers(legacy_url, legacy_headers),
            ) as resp:
                resp.raise_for_status()
                seen_first_bytes = False
                with open(tmp_path, "wb") as f:
                    async for chunk in resp.aiter_bytes():
                        if not seen_first_bytes and chunk:
                            lead = chunk.lstrip()[:1]
                            if lead not in (b"{", b"["):
                                raise ValueError(
                                    f"export-state returned non-JSON body (starts with {lead!r})"
                                )
                            seen_first_bytes = True
                        f.write(chunk)
        return ".json"

    @classmethod
    async def snapshot_env_state(
        cls,
        *,
        env,
        gateway_url: Optional[str],
        snapshot_id: str,
        deployed=None,
        original_universe_artifact_id: Optional[str] = None,
        export_timeout_seconds: int = DEFAULT_EXPORT_TIMEOUT_SECONDS,
        concurrency: int = DEFAULT_EXPORT_CONCURRENCY,
        data_get_params: Optional[dict[str, dict]] = None,
        only: Optional[set[str]] = None,
        reuse: Optional[list] = None,
    ) -> EnvSnapshotResult:
        """Export all services via the gateway, or without one (``gateway_url`` None) through
        ``deployed``'s recorded card, into a new EnvironmentUniverseArtifact ``snapshot_id``,
        handing each service's data/get its ``data_get_params``, by its name.
        All-or-nothing; the raised error carries public per-service summaries (verbose details
        go to the log). A file tree with no files, an app that keeps nothing yet, is left out,
        unless every environment's is.

        ``only`` exports just the services it names, and the universe takes each other service's EnvironmentArtifact
        from ``reuse`` (by its environment_name) instead: a conversation checkpoint exports again only the services it
        can't take unchanged from its last export. A service in neither is left out of the universe.

        A classmethod so callers that have no step instance can reuse it."""
        from agent_env.artifact import FileArtifact, EnvironmentArtifact, EnvironmentUniverseArtifact
        from agent_env.env import legacy_protocol
        from agent_env.env.env import gateway_url_of

        gateway = gateway_url.rstrip("/") if gateway_url else None
        servers = cls._snapshot_servers(await legacy_protocol.backing_servers(deployed, gateway, env), env)
        reused = []
        if only is not None:
            reused = [a for a in reuse or [] if a.environment_name not in only
                      and a.environment_name in {server.environment_name for server in servers}]
            servers = [server for server in servers if server.environment_name in only]
        services = [server.environment_name for server in servers]
        # `gateway` identifies which deployment was exported: env= alone doesn't when one env_id has several.
        logger.info(
            f"snapshot_env: env={env.id} v{env.version} snapshot_id={snapshot_id} "
            f"gateway={gateway or 'none, through its recorded card'} services={services}"
        )

        # Carry the source universe's metadata into the snapshot: explicit
        # original id (fail-fast), else the loaded universe (best-effort).
        snapshot_metadata = None
        source = None
        source_id = original_universe_artifact_id
        explicit = source_id is not None
        source_version: Optional[int] = None
        if not explicit:
            source_id, source_version = cls._resolve_loaded_universe_ref(deployed) or (None, None)
        if source_id:
            try:
                source = await asyncio.to_thread(
                    EnvironmentUniverseArtifact.get, source_id, version=source_version
                )
                snapshot_metadata = await asyncio.to_thread(source.get_metadata) or None
                if not snapshot_metadata:
                    logger.warning("snapshot_env: source universe %s has no metadata to carry", source_id)
            except Exception:
                if explicit:
                    raise  # caller named this id — surface a bad one
                logger.warning("snapshot_env: failed to carry metadata from %s", source_id, exc_info=True)

        # The stored card describes the deployment's own gateway; an override pointing elsewhere keeps the live probe.
        card_record = deployed if deployed is not None and (gateway is None or (gateway_url_of(deployed) or "").rstrip("/") == gateway) else None
        sem = asyncio.Semaphore(concurrency)
        no_data_plane: set[str] = set()

        async def source_environment(environment_name: str):
            """The source universe's environment of this name, or None."""
            if source is None:
                return None
            try:
                environments = await asyncio.to_thread(source.get_environment_artifacts)
            except Exception:
                logger.warning("snapshot_env: could not read the environments of %s", source_id, exc_info=True)
                return None
            return next((e for e in environments if e.environment_name == environment_name), None)

        async def export_one(server: BackingServer):
            """Returns EnvironmentArtifact on success, (public_err, log_err) on failure, None for a service serving no data plane."""
            environment_name = server.environment_name
            website = {} if server.mcp else {"mcp": False}
            async with sem:
                # Suffix (.json/.zip) is reported by _export_environment_to_file.
                fd, tmp_path = tempfile.mkstemp(prefix=f"{environment_name}-")
                os.close(fd)
                cleanup_paths = [tmp_path]
                artifact_path = tmp_path
                try:
                    try:
                        result = await cls._export_environment_to_file(
                            gateway, environment_name, tmp_path, export_timeout_seconds,
                            deployed=server.owner(card_record),
                            data_get_params=(data_get_params or {}).get(environment_name), server=server, **website,
                        )
                    except httpx.HTTPStatusError as e:
                        body_snippet = ""
                        try:
                            body_snippet = (await e.response.aread())[:500].decode(errors="replace")
                        except Exception:
                            pass
                        public = f"export-state returned HTTP {e.response.status_code}"
                        return public, f"{public} from {environment_name}: {body_snippet!r}"
                    except httpx.RequestError as e:
                        public = f"export-state request failed ({type(e).__name__})"
                        return public, f"{public}: {e}"
                    except ValueError as e:
                        return str(e), str(e)
                    if result is None:
                        no_data_plane.add(environment_name)
                        return None

                    if isinstance(result, tuple):
                        try:
                            files = await _file_tree_files(*result, environment_name, f"{snapshot_id}-{environment_name}",
                                                           f"state snapshot of {environment_name} from env {env.id}")
                            if not files:
                                return None
                            return await asyncio.to_thread(
                                EnvironmentArtifact.put, id=f"{snapshot_id}-{environment_name}",
                                environment_name=environment_name, file_artifacts=files)
                        except ValueError as e:
                            return str(e), str(e)
                        except Exception as e:
                            public = f"failed to create artifacts ({type(e).__name__})"
                            return public, f"{public}: {e}"

                    # Service uploaded the bundle itself — register a FileArtifact
                    # pointing at it directly (no download). Derive filename/content_type
                    # from the url's last segment (the extension drives load-time parsing),
                    # like FileArtifact.put.
                    if urlparse(result).scheme:
                        object_url = result
                        filename = object_url.rsplit("/", 1)[-1] or f"{environment_name}.zip"
                        content_type = mimetypes.guess_type(filename)[0] or "application/zip"

                        def _register_uploaded_bundle():
                            fa = registered_upload(
                                object_url, f"{snapshot_id}-{environment_name}-file", filename, content_type,
                                f"State snapshot of {environment_name} from env {env.id}",
                            )
                            return EnvironmentArtifact.put(
                                id=f"{snapshot_id}-{environment_name}",
                                environment_name=environment_name,
                                file_artifact=fa,
                            )

                        try:
                            return await asyncio.to_thread(_register_uploaded_bundle)
                        except Exception as e:
                            public = f"failed to register the uploaded bundle ({type(e).__name__})"
                            return public, f"{public} for {environment_name}: {e}"

                    # Otherwise `result` is the written suffix (.json/.zip).
                    # FileArtifact.filename = basename(path); a .zip name routes the
                    # load side to reset_data() (lossless).
                    if result and not tmp_path.endswith(result):
                        artifact_path = tmp_path + result
                        os.rename(tmp_path, artifact_path)
                        cleanup_paths.append(artifact_path)

                    description = f"State snapshot of {environment_name} from env {env.id}"
                    if result == ".json" and drive_contents.carries_contents(environment_name):
                        cleanup_paths.append(bundle_path := tmp_path + ".zip")
                        try:
                            carried = await asyncio.to_thread(drive_contents.carry_into, environment_name, artifact_path,
                                                              await source_environment(environment_name), bundle_path)
                        except Exception as e:
                            public = f"failed to carry its file contents ({type(e).__name__})"
                            return public, f"{public} for {environment_name}: {e}"
                        if carried is not None:
                            artifact_path = bundle_path if carried.bundled else artifact_path
                            description += carried.describe()

                    try:
                        file_artifact = await asyncio.to_thread(
                            FileArtifact.put,
                            id=f"{snapshot_id}-{environment_name}-file",
                            description=description,
                            file_path=artifact_path,
                        )
                        return await asyncio.to_thread(
                            EnvironmentArtifact.put,
                            id=f"{snapshot_id}-{environment_name}",
                            environment_name=environment_name,
                            file_artifact=file_artifact,
                        )
                    except Exception as e:
                        public = f"failed to create artifacts ({type(e).__name__})"
                        return public, f"{public}: {e}"
                finally:
                    for path in cleanup_paths:
                        try:
                            os.unlink(path)
                        except OSError:
                            pass

        results = await asyncio.gather(*(export_one(server) for server in servers))

        environment_artifacts = []
        skipped: dict[str, tuple[str, str]] = {}
        for name, result in zip(services, results):
            if isinstance(result, tuple):
                skipped[name] = result
            elif result is not None:
                environment_artifacts.append(result)

        if skipped:
            details = "; ".join(f"{name}: {log}" for name, (_, log) in skipped.items())
            logger.error(
                f"snapshot_env: skipped {len(skipped)}/{len(services)} services for "
                f"{env.id} (snapshot_id={snapshot_id}): {details}"
            )
            public_summary = "; ".join(
                f"{name}: {public}" for name, (public, _) in skipped.items()
            )
            raise RuntimeError(
                f"{len(skipped)}/{len(services)} services were not exported "
                f"(missing={sorted(skipped)}): {public_summary}"
            )
        without_data_plane = [name for name in services if name in no_data_plane]
        if without_data_plane:
            logger.warning(
                f"snapshot_env: {without_data_plane} of {env.id} serve no v1 data plane; "
                "their state is not in the snapshot"
            )
        empty = [name for name, result in zip(services, results) if result is None and name not in no_data_plane]
        environment_artifacts += reused
        if not environment_artifacts:
            reasons = [f"{without_data_plane} serve no v1 data plane"] if without_data_plane else []
            reasons += [f"{', '.join(map(repr, empty))} returned no files to snapshot"] if empty else []
            raise RuntimeError(f"Env '{env.id}' v{env.version} exported no state: {'; '.join(reasons)}")
        if empty:
            logger.info(f"snapshot_env: {empty} returned no files to keep, so {snapshot_id} leaves them out")

        universe = await asyncio.to_thread(
            EnvironmentUniverseArtifact.put,
            id=snapshot_id,
            environment_artifacts=environment_artifacts,
            metadata=snapshot_metadata,
        )
        logger.info(
            f"snapshot_env: created {universe.id} v{universe.version} "
            f"({len(environment_artifacts)} services)"
        )
        return EnvSnapshotResult(
            environment_universe_artifact_id=universe.id,
            environment_universe_artifact_version=universe.version,
            environments_snapshotted=[sa.environment_name for sa in environment_artifacts],
            total=len(services) + len(reused),
        )


def returns_file_tree(card: dict) -> bool:
    """Whether ``card`` declares its data/get returns a file tree: its files, each a part by its path."""
    return any(returned.get("format") == "file-tree" for returned in (intake_declaration(card) or {}).get("get") or [])


async def get_data(base_url: str, environment_name: str, timeout_seconds: float,
                   upload: Optional[_SnapshotUpload | _PartsUpload],
                   **params) -> tuple[GetDataResponse, Optional[_SnapshotUpload | _PartsUpload]]:
    """``data/get`` of the environment at ``base_url`` with ``params``, handed ``upload``'s grant when there is one,
    and what it answered with the upload it answered under: asked again without the grant when it fails under it, as
    an env that can't reach the store does, a computer whose network is closed say, or when a server on the way
    refuses a request of the grant's size, hundreds of KB for one in parts."""
    if upload is not None:
        field = "write_object" if isinstance(upload, _PartsUpload) else "write_namespace"
        try:
            return await protocol_v1.get_data(base_url, timeout=int(timeout_seconds), **{field: upload.grant},
                                              **params), upload
        except (RuntimeError, httpx.HTTPStatusError) as e:
            if isinstance(e, httpx.HTTPStatusError) and e.response.status_code != 413:
                raise
            logger.info("snapshot_env: %s's data/get failed under the upload grant (%s); asking again without one",
                        environment_name, e)
    return await protocol_v1.get_data(base_url, timeout=int(timeout_seconds), **params), None


async def _file_tree_files(resp: GetDataResponse, upload: Optional[_SnapshotUpload], environment_name: str,
                           files_id: str, description: str) -> dict:
    """Each file ``environment_name``'s file tree returned, by its path, written to the store as ``derive_path_id(
    files_id, path)``: an upload under the grant in place, with no download, else from its inline bytes."""
    from agent_env.artifact import FileArtifact

    writing = asyncio.Semaphore(_WRITES_IN_FLIGHT)

    async def written(part) -> tuple[str, FileArtifact]:
        path = uploaded_object_path(part)
        if path is None:
            raise ValueError(f"'{environment_name}' returned a {part.kind} part naming no path in its file tree")
        file_id, filename = derive_path_id(files_id, path), PurePosixPath(path).name
        content_type, about = part.file.mimeType or "application/octet-stream", f"{path} of the {description}"
        async with writing:
            if isinstance(part.file, FileWithBytes):
                return path, await asyncio.to_thread(FileArtifact.put_bytes, file_id, description=about, filename=filename,
                                                     content=base64.b64decode(part.file.bytes), content_type=content_type)
            if upload is None:
                raise ValueError(f"'{environment_name}' returned {path} neither inline nor uploaded")
            return path, await asyncio.to_thread(registered_upload, upload.object_url(path), file_id, filename,
                                                 content_type, about)

    return dict(await asyncio.gather(*(written(part) for part in resp.parts)))


def registered_upload(object_url: str, file_id: str, filename: str, content_type: str, description: str):
    """A file artifact ``file_id`` over ``object_url``, an object a service uploaded itself, written without
    downloading it; refused when the store holds no object there."""
    from agent_env.artifact import FileArtifact
    from agent_env.artifact.store import get_artifact_store

    if get_config().get_object_store().get_object_metadata_at(object_url) is None:
        raise FileNotFoundError(f"snapshot bundle not found at {object_url}")
    get_config().check_object_url(file_id, object_url)
    return get_artifact_store().put_document(FileArtifact(
        id=file_id, description=description, filename=filename, content_type=content_type, object_url=object_url))


def _changes_route(deployed, override_url: Optional[str]) -> tuple[str, str]:
    """The verb and URL of the env's changes: an override keeps `{override}/changes`, else the stored card names them."""
    if override_url:
        return "GET", f"{override_url.rstrip('/')}/changes"
    deployed.require(EXT_CHANGES_URI, "get")
    op = find_extension_method(deployed.environment_card, EXT_CHANGES_URI, "get")
    return op["method"], f"{deployed.environment_url}{op['endpoint']}"


def _trajectory_route(deployed, override_url: Optional[str]) -> tuple[str, str]:
    """The verb and URL of the env trajectory: an override keeps `{override}/trajectory`, else the stored card names them."""
    if override_url:
        return "GET", f"{override_url.rstrip('/')}/trajectory"
    from agentenv_protocol import client as protocol_v1

    deployed.require(EXT_TRAJECTORY_URI, "get")
    op = protocol_v1.find_extension_method(deployed.environment_card, EXT_TRAJECTORY_URI, "get")
    return op["method"], f"{deployed.environment_url}{op['endpoint']}"
