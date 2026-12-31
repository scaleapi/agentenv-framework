"""Collect artifact files from an agent's sandbox VM and upload to S3.

Reads file paths from the VM, uploads each to S3 via the artifact store,
and stores the resulting S3 URIs in context.metadata["artifacts"].

File-access modes:
  - Default (no `env_id`): read files via `docker exec` into the deployed
    agent's container on a VM-mode sandbox.
  - VM host (`sandbox_name` alone): read straight off the VM, for a host-mode agent.
  - CUA (`env_id` set): read files via the CUA controller's `cua_get_file`
    over the gateway's step/v1, as the deployed env's stored card declares it.
    Required for CUA tasks, where deliverables live on the desktop VM (e.g.
    /home/docker/Desktop) which is NOT mounted into the a2a `agent-api`
    container — so the docker-exec path reports "File not found".
  - Computer (`env_id` names a `computer` env, one whose card serves computer-exec/v1
    ``run``): the same reads, run inside the computer as its session user through
    computer-exec, in ranges that fit the card's ``max_output_bytes``.

Artifact paths come from one of these sources (in priority order):
  1. Manifest (`manifest_step_id`): a prior prompt step's declared artifacts from
     that step's PromptResponse.structured_output["artifacts"] (logical name -> abs path);
     collected files are keyed by logical name, its separators and dot segments dropped.
  2. Seed data: context.metadata["seed"][artifacts_key] — a comma-separated
     list of filenames (e.g., "Dockerfile,run.sh,codebase.patch")
  3. Static fallback: artifact_paths list in the step definition

Each entry may be relative (joined to base_path) OR absolute (a leading '/',
read verbatim). Absolute entries let a task collect deliverables that aren't
under a single base_path — outputs aren't guaranteed to live on the desktop /
in /app — without assuming a common directory. base_path only applies to
relative entries and to the no-list enumeration fallback.

Only regular files are read, and a link is not one.

This allows the same step definition to collect different artifacts per seed.

Files of DIRECT_UPLOAD_THRESHOLD_BYTES or more go straight from the sandbox to the object store as
a presigned multipart upload, each part read with `dd` and PUT with `curl`, so the bytes never
cross the exec channel. Smaller files, stores that can't presign (local, dev), sandboxes
without curl or bash, and sandboxes that can't reach the store (no part goes through, as under an
egress allowlist) use the base64-over-exec read. The object key and the returned URL are the
same either way.

Usage in task JSON:
    {
        "id": "collect",
        "type": "collect_artifacts",
        "agent_name": "solver",
        "base_path": "/app/artifact",
        "artifacts_key": "expected_artifacts"
    }

With seed CSV:
    name,expected_artifacts
    example-task,"Dockerfile,run.sh,solution.patch,report.md"

Or with static fallback (no seed data needed):
    {
        "id": "collect",
        "type": "collect_artifacts",
        "agent_name": "solver",
        "base_path": "/app/artifact",
        "artifact_paths": ["Dockerfile", "run.sh", "codebase.patch"]
    }

CUA task (read from the desktop VM via the controller, absolute paths so no
base directory is assumed):
    {
        "id": "collect-artifacts",
        "type": "collect_artifacts",
        "env_id": "ubuntu-cua",
        "artifact_paths": [
            "/home/docker/Desktop/report.pdf",
            "/tmp/output/summary.docx"
        ]
    }
"""

from __future__ import annotations

import asyncio
import contextlib
import functools
import logging
import os
import json
import posixpath
import re
import shlex
import stat
import tempfile
import time
from typing import ClassVar, Optional

from agentenv_protocol.computer import COMPUTER_EXEC

from agent_env.config import get_config
from agent_env.env.gateway.constants import EXT_STEP_URI
from agent_env.store.ids import derive_path_id, is_local_id, validate_local_id
from agent_env.task_step.context import StepContextError, TaskStepContext
from agent_env.entity.refs import EntityRef
from agent_env.task_step.task_step import StepRole, TaskStep, TaskStepDependency
from agent_env.task_step.task_steps.sandbox_utils.sandbox_utils import find_agent_container
from agent_env.task_step.thread_work import finish_on_thread

logger = logging.getLogger(__name__)

# Stamped into DeployedEnv.metadata only by a desktop-VM env's deploy — used to confirm
# a step's `env_id` resolved to a CUA env before issuing cua_* controller calls.
_CUA_ENV_METADATA_MARKER = "cua_vm_sandbox_id"

# cua_get_file returns a file's whole base64 body in one gateway response. That buffer-and-return
# can't carry a large file within one request — a ~500MB deliverable blew past the step's 600s
# controller timeout (and could exceed the gateway body limit) and was silently dropped. Files at
# or under this size take that single-shot path; larger ones stream in fixed byte ranges via
# cua_bash so no single call has to move the whole file.
_CUA_SINGLE_SHOT_MAX = 16 * 1024 * 1024  # 16 MB
_CUA_CHUNK_BYTES = 8 * 1024 * 1024       # 8 MB per ranged read
# How long one command inside a computer may run when collect reads a file through computer-exec.
_COMPUTER_EXEC_TIMEOUT_S = 600

# At this size and up a file goes sandbox -> object store directly; an exec-channel stream of
# tens of GB stalls and fails after tens of minutes.
DIRECT_UPLOAD_THRESHOLD_BYTES = 1024**3
_MIB = 1024**2
_PART_SIZE_BYTES = 512 * _MIB
_MAX_PARTS = 10_000
_MAX_PART_SIZE_BYTES = 5 * 1024**3
_PART_CONCURRENCY = 4
_PART_ATTEMPTS = 3
_PART_MAX_SECONDS = 1800
_PART_CONNECT_SECONDS = 30
_PART_ERROR_CHARS = 300
_ETAG_LINE = re.compile(r"^etag:\s*(\S+)\s*$", re.IGNORECASE | re.MULTILINE)
_STATUS_LINE = re.compile(r"^(HTTP/\S+ \d{3}[^\r\n]*)", re.MULTILINE)

# artifact_paths entries with a URL scheme are not VM files — they're gold/source
# URLs that downstream consumers (evaluator, artifact previewer) fetch directly.
# Collect skips them rather than joining them to base_path (which would mangle
# them to `/app/artifact/https://…` and fail the VM read).
_URL_ENTRY = re.compile(r"^[A-Za-z][A-Za-z0-9+.-]*://")


class _PartFailed(RuntimeError):
    """A part failed every attempt."""


def _is_url_entry(entry: str) -> bool:
    return isinstance(entry, str) and _URL_ENTRY.match(entry) is not None

_CONTENT_TYPES = {
    ".json": "application/json",
    ".md": "text/markdown",
    ".sh": "text/x-shellscript",
    ".patch": "text/x-diff",
    ".diff": "text/x-diff",
    ".txt": "text/plain",
    ".csv": "text/csv",
    ".pdf": "application/pdf",
    ".png": "image/png",
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
    ".gif": "image/gif",
    ".webp": "image/webp",
    ".bmp": "image/bmp",
    ".mp3": "audio/mpeg",
    ".wav": "audio/wav",
    ".m4a": "audio/mp4",
    ".ogg": "audio/ogg",
    ".aac": "audio/aac",
    ".flac": "audio/flac",
    ".mp4": "video/mp4",
    ".webm": "video/webm",
    ".mov": "video/quicktime",
    ".xlsx": "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
    ".xls": "application/vnd.ms-excel",
    ".docx": "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
    ".doc": "application/msword",
    ".pptx": "application/vnd.openxmlformats-officedocument.presentationml.presentation",
    ".ppt": "application/vnd.ms-powerpoint",
    ".ics": "text/calendar",
    ".eml": "message/rfc822",
}


def _exec_args(sandbox, container: Optional[str], cmd: tuple) -> tuple:
    """Wrap a command for where it has to run: inside the container, on the VM host as root, or as-is."""
    from agent_env.providers.sandbox_providers.sandbox_provider import SANDBOX_MODE_VM
    if sandbox.mode != SANDBOX_MODE_VM:
        return cmd  # container-mode sandboxes are the runtime and already root
    if container is not None:
        # As root, like the steps that write into the container: a non-root image user can't read their files.
        return ("sudo", "docker", "exec", "-u", "0", container, *cmd)
    return ("sudo", *cmd)  # host-mode agents write as uid 0, so read them back as root


def _cua_bash_stdout(text: str) -> str:
    """Unwrap `cua_bash`'s JSON envelope down to the command's stdout.

    The CUA MCP tools do NOT share a return shape: `cua_get_file` answers with a
    bare base64 body, but `cua_bash` answers with
    `{"output": ..., "error": ..., "returncode": ..., "status": ...}`. Treating
    the latter like the former makes the whole JSON blob look like a single
    filename, and collection then tries to read
    `<base_path>/{"error": "", "output": "report.pdf\\n", ...}` and 404s — with
    the real filename visible inside the path it failed on.

    Tolerates a plain-stdout response so a controller that stops wrapping does
    not break this in the other direction.
    """
    try:
        payload = json.loads(text)
    except (TypeError, ValueError):
        return text
    if not isinstance(payload, dict) or "output" not in payload:
        return text
    return payload.get("output") or ""


def _cua_bash_error(text: str) -> str:
    """The `error`/stderr field of a `cua_bash` envelope, or "" if absent/unwrapped.
    Used to tell a genuinely-missing file from a size-probe that failed for another
    reason — the former is a lenient skip, the latter a dropped deliverable."""
    try:
        payload = json.loads(text)
    except (TypeError, ValueError):
        return ""
    if not isinstance(payload, dict):
        return ""
    return str(payload.get("error") or "")


def _is_computer(deployed_env) -> bool:
    """Whether a deployed env is a computer collect reads through computer-exec/v1 ``run``, not a CUA desktop VM: no
    CUA marker in its metadata, and a card that serves ``run``."""
    if _CUA_ENV_METADATA_MARKER in (deployed_env.metadata or {}):
        return False
    supports = getattr(deployed_env, "supports", None)
    return bool(supports and supports(COMPUTER_EXEC, "run"))


def _looks_absent(stderr: str) -> bool:
    """Whether a stat/wc failure message means the file simply isn't there. Match the
    missing-file text specifically — a permission or I/O error also says 'cannot stat',
    and treating that as absent would skip an existing deliverable."""
    return "No such file" in stderr

def _part_plan(size: int) -> tuple[int, int]:
    """``(part_size, part_count)`` for a multipart upload of ``size`` bytes: parts of
    _PART_SIZE_BYTES, grown in whole MiB when that would need more than _MAX_PARTS. Whole MiB so
    ``dd bs=1MiB`` can address every part."""
    part_size = max(_PART_SIZE_BYTES, -(-size // _MAX_PARTS))
    part_size = -(-part_size // _MIB) * _MIB
    if part_size > _MAX_PART_SIZE_BYTES:
        raise ValueError(f"{size} bytes is more than one multipart upload can hold")
    return part_size, max(1, -(-size // part_size))


def _part_command(read_cmd: tuple, length: int, url: str) -> tuple:
    """The command that streams one part into curl with an exact Content-Length (a presigned part
    PUT refuses chunked encoding) and prints the response headers, which carry the part's ETag.

    A ``sudo`` the read needs leads the command as its own argument, where the providers that run
    as root drop it, and the script starts with the read, so the local provider still sees a
    ``docker exec`` and leaves the container's paths alone."""
    prefix, read = (("sudo",), read_cmd[1:]) if read_cmd[:1] == ("sudo",) else ((), read_cmd)
    script = (
        f"{shlex.join(read)} | curl -fsS --connect-timeout {_PART_CONNECT_SECONDS} --max-time {_PART_MAX_SECONDS} "
        f"-X PUT -T - -H {shlex.quote(f'Content-Length: {length}')} -H 'Transfer-Encoding:' "
        f"-D - -o /dev/null {shlex.quote(url)}; "
        's=("${PIPESTATUS[@]}"); exit $(( s[1] ? s[1] : s[0] ))'
    )
    return (*prefix, "bash", "-c", script)


def _remove(path: str) -> None:
    try:
        os.unlink(path)
    except FileNotFoundError:
        pass


def _upload_file(store, file_path: str, artifact_id: str, version: int, object_name: str, content_type: str) -> str:
    """Upload an already-staged local file as a collected artifact and remove it."""
    try:
        return store.put_object_file(
            artifact_type="collected_artifacts",
            id=artifact_id,
            version=version,
            object_name=object_name,
            file_path=file_path,
            content_type=content_type,
        )
    finally:
        _remove(file_path)


class CollectArtifactsTaskStep(TaskStep):
    type: ClassVar[str] = "collect_artifacts"
    step_role = StepRole.EVIDENCE
    entity_refs = (EntityRef.env("env_id"),)

    def __init__(
        self,
        id: str,
        version: Optional[int],
        agent_name: Optional[str] = None,
        base_path: str = "/app/artifact",
        artifacts_key: str = "expected_artifacts",
        artifact_paths: Optional[list[str]] = None,
        env_id: Optional[str] = None,
        manifest_step_id: Optional[str] = None,
        exclude_basenames: Optional[list[str]] = None,
        sandbox_name: Optional[str] = None,
        container_name: Optional[str] = None,
        universe_id_suffix: Optional[str] = None,
        depends_on: Optional[list[TaskStepDependency]] = None,
        fail_task_on_error: bool = True,
    ):
        # Three mutually exclusive collection modes: `agent_name` (agent container), `env_id` (CUA
        # controller) and `container_name` (a plain container started by run_docker_container on a
        # deploy_sandbox sandbox). A defaulted agent_name is tolerated: older serialized CUA steps
        # persist DEFAULT_AGENT_NAME alongside env_id.
        explicit_agent = agent_name not in (None, TaskStep.DEFAULT_AGENT_NAME)
        if env_id is not None and explicit_agent:
            raise ValueError(
                "collect_artifacts: set either `agent_name` (agent-container path) "
                "or `env_id` (CUA controller path), not both"
            )
        if sandbox_name is not None and container_name is None and (env_id is not None or explicit_agent):
            raise ValueError(
                "collect_artifacts: `sandbox_name` alone (VM-host path) is exclusive with "
                "`agent_name` and `env_id`"
            )
        if container_name is not None:
            if env_id is not None or explicit_agent:
                raise ValueError(
                    "collect_artifacts: `container_name` (sandbox-container path) is exclusive with "
                    "`agent_name` and `env_id`"
                )
            if not sandbox_name:
                # The lookup key in `deployed_docker_containers` is the pair, and a container name
                # alone is not unique across sandboxes.
                raise ValueError(
                    "collect_artifacts: `container_name` requires `sandbox_name`"
                )
        super().__init__(id, version, depends_on=depends_on, fail_task_on_error=fail_task_on_error)
        # Appended to the run's artifact id so two collect steps in one run produce two
        # named artifacts instead of two versions of one. A suffix rather than an absolute
        # id because the latter would be identical across every seed in a batch.
        self.universe_id_suffix = universe_id_suffix
        self.agent_name = agent_name or TaskStep.DEFAULT_AGENT_NAME
        self.base_path = base_path.rstrip("/")
        self.artifacts_key = artifacts_key
        self.artifact_paths = artifact_paths or []
        self.env_id = env_id
        self.manifest_step_id = manifest_step_id
        self.exclude_basenames = set(exclude_basenames or [])
        self.sandbox_name = sandbox_name
        self.container_name = container_name

    def to_dict(self) -> dict:
        base = super().to_dict()
        base["agent_name"] = self.agent_name
        base["base_path"] = self.base_path
        base["artifacts_key"] = self.artifacts_key
        base["artifact_paths"] = self.artifact_paths
        base["env_id"] = self.env_id
        base["manifest_step_id"] = self.manifest_step_id
        base["exclude_basenames"] = sorted(self.exclude_basenames)
        base["sandbox_name"] = self.sandbox_name
        base["container_name"] = self.container_name
        base["universe_id_suffix"] = self.universe_id_suffix
        return base

    @classmethod
    def from_dict(cls, data: dict) -> CollectArtifactsTaskStep:
        return cls(
            **cls._base_from_dict(data),
            agent_name=data.get("agent_name"),
            base_path=data.get("base_path", "/app/artifact"),
            artifacts_key=data.get("artifacts_key", "expected_artifacts"),
            artifact_paths=data.get("artifact_paths"),
            env_id=data.get("env_id"),
            manifest_step_id=data.get("manifest_step_id"),
            exclude_basenames=data.get("exclude_basenames"),
            sandbox_name=data.get("sandbox_name"),
            container_name=data.get("container_name"),
            universe_id_suffix=data.get("universe_id_suffix"),
        )

    def _resolve_filenames(self, context: TaskStepContext) -> list[str]:
        """Determine which filenames to collect, from seed data or static config."""
        seed = context.metadata.get("seed", {})
        seed_value = seed.get(self.artifacts_key, "")
        if seed_value:
            return [f.strip() for f in str(seed_value).split(",") if f.strip()]
        return self.artifact_paths

    def _configured_entries(self, context: TaskStepContext) -> list[str]:
        """The artifact_paths entries in effect: a re-run override wins over seed data and
        static config."""
        override = self.step_param_overrides(context)
        if "artifact_paths" in override:
            raw = override["artifact_paths"]
            return [raw] if isinstance(raw, str) else [str(p) for p in raw]
        return self._resolve_filenames(context)

    def _resolve_items(self, context: TaskStepContext) -> list[tuple[str, str, str]]:
        """``(key, source_path, object_name)`` triples to collect — keyed by logical name in
        manifest mode, by the artifact_paths entry otherwise."""
        # A re-run-from-step can override artifact_paths via step_overrides on
        # the run; it wins over manifest/seed/static so a corrected path actually takes effect.
        if "artifact_paths" in self.step_param_overrides(context):
            paths = self._configured_entries(context)
            logger.info(f"collect '{self.id}': using {len(paths)} overridden artifact_path(s)")
            return self._items_from_entries(paths)
        if self.manifest_step_id:
            # reversed: if the step re-ran (retry/resume), the latest response wins.
            response = next(
                (r for r in reversed(context.prompt_responses) if r.step_id == self.manifest_step_id), None
            )
            structured = response.structured_output if response else None
            if structured is None:
                # Transitional: pre-DataPart-worker tasks carry it in the old metadata channel.
                structured = (context.metadata.get("structured_outputs") or {}).get(self.manifest_step_id)
            manifest = (structured.get("artifacts") if isinstance(structured, dict) else None) or {}
            items: list[tuple[str, str, str]] = []
            skipped_nonfile: list[str] = []
            base = posixpath.join(posixpath.normpath(self.base_path or "/"), "")
            keys: set[str] = set()
            for name, path in manifest.items():
                if not (isinstance(path, str) and path.startswith("/")):
                    skipped_nonfile.append(name)  # literal value (e.g. coverage_state) or relative path
                    continue
                if "*" in path:
                    continue  # unresolved glob (e.g. per-iteration debug logs) — can't fetch a literal *
                path = posixpath.normpath(path)
                if os.path.basename(path) in self.exclude_basenames:
                    continue
                key = _unused(_manifest_key(name, path), keys)
                keys.add(key)
                items.append((key, path, path[len(base):] if path.startswith(base) else posixpath.basename(path)))
            if skipped_nonfile:
                logger.debug(
                    "collect(manifest=%s): skipped non-absolute manifest entries "
                    "(literal values or relative paths, not collected): %s",
                    self.manifest_step_id, skipped_nonfile,
                )
            return items
        return self._items_from_entries(self._configured_entries(context))

    def _items_from_entries(self, entries: list[str]) -> list[tuple[str, str, str]]:
        """Resolve raw artifact_paths entries into (key, source_path, object_name)
        triples, skipping URL-scheme entries (gold/source URLs fetched directly by
        consumers, not collected from the VM)."""
        items: list[tuple[str, str, str]] = []
        skipped_urls: list[str] = []
        for entry in entries:
            if _is_url_entry(entry):
                skipped_urls.append(entry)
                continue
            items.append((entry, *self._resolve_paths(entry)))
        if skipped_urls:
            logger.info(
                "collect '%s': skipping %d URL entr%s (not VM files; fetched from source by "
                "downstream consumers): %s",
                self.id, len(skipped_urls), "y" if len(skipped_urls) == 1 else "ies", skipped_urls,
            )
        return items

    def _drop_excluded(self, names: list[str]) -> list[str]:
        """Drop names whose basename is in exclude_basenames."""
        if not self.exclude_basenames:
            return names
        return [f for f in names if os.path.basename(f) not in self.exclude_basenames]

    async def _list_base_directory(self, sandbox, container: Optional[str]) -> list[str]:
        """Recursively enumerate regular files under base_path.
        Returns paths relative to base_path (e.g. ``"sub/file.txt"``).
        Used as the fallback when no explicit filename list was configured.

        Branches on `sandbox.mode`: VM-mode sandboxes wrap `find` in
        `docker exec <container>`; container-mode sandboxes (Modal, for one)
        ARE the agent runtime so we run `find` directly."""
        args = _exec_args(sandbox, container,
                          ("find", self.base_path, "-type", "f", "-printf", "%P\n"))
        exit_code, stdout, stderr = await sandbox.exec_with_output(*args)
        if exit_code != 0:
            logger.warning(f"Failed to enumerate {self.base_path}: {stderr[:300]}")
            return []
        return [f.strip() for f in stdout.splitlines() if f.strip()]

    async def _list_top_level(self, sandbox, container: Optional[str]) -> list[str]:
        """Bounded top-level listing of base_path for the 'what was produced' hint on a failed collect."""
        args = _exec_args(sandbox, container,
                          ("find", self.base_path, "-mindepth", "1", "-maxdepth", "1", "-printf", "%P\\n"))
        exit_code, stdout, _ = await sandbox.exec_with_output(*args)
        if exit_code != 0:
            return []
        return sorted(f.strip() for f in stdout.splitlines() if f.strip())[:100]

    async def _resolve_live_sandbox(self, provider, sandbox_id: str):
        """Resolve the sandbox and confirm it's reachable. A re-run-from-step can target one already
        reaped past its TTL, so fail with a clear "expired" message rather than a raw provider error."""
        err: Optional[Exception] = None
        try:
            sandbox = await provider.get_sandbox(sandbox_id)
            exit_code, _, _ = await sandbox.exec_with_output("echo", "ok")
            if exit_code == 0:
                return sandbox
        except Exception as e:
            err = e
        # Log the real error — TTL expiry is the common cause but not the only one (auth, quota, network).
        logger.warning(f"collect: sandbox {sandbox_id!r} unreachable{f' ({err})' if err else ''}")
        await provider.close()
        raise RuntimeError(
            f"collect: agent sandbox {sandbox_id!r} is unreachable (likely expired past its TTL) — "
            f"a re-run-from-step needs the original live sandbox; re-run the full task."
        ) from err

    async def _get_file_size(self, sandbox, container: Optional[str], source_path: str) -> int:
        """Size of the regular file at ``source_path`` on the agent's filesystem. Returns -1 only if the file is
        genuinely absent; a `stat` that fails for any other reason RAISES so a failed size check is a hard failure
        rather than a silent 'missing' skip that drops an existing deliverable, and so does anything but a regular
        file (a link, a device, a FIFO or a directory), which could stream without end.
        VM-mode wraps in `docker exec <container>`; container-mode runs `stat` directly."""
        args = _exec_args(sandbox, container, ("stat", "-c", "%f:%s", source_path))
        exit_code, stdout, stderr = await sandbox.exec_with_output(*args)
        if exit_code != 0:
            if _looks_absent(stderr):
                return -1
            raise RuntimeError(f"could not size {source_path} (stat exit {exit_code}): {stderr[:200]}")
        mode, _, size = stdout.strip().rpartition(":")
        if not stat.S_ISREG(int(mode, 16)):
            raise RuntimeError(f"{source_path} is not a regular file ({stat.filemode(int(mode, 16))}); refusing to read it")
        return int(size)

    async def _collect_file(
        self, sandbox, container: Optional[str], source_path: str, object_name: str, store, artifact_id: str,
        version: int, content_type: str,
    ) -> str:
        """Read a file out of the sandbox and upload it to S3 — one path, any size.

        base64-encode in the sandbox (raw binary over a websocket exec transport is
        silently dropped; ASCII survives), stream stdout + decode incrementally to
        a temp file (bounds memory), then multipart-upload. stderr is drained in
        parallel so the shared output pump can't backpressure-stall."""
        import base64
        bash_cmd = f"base64 < {shlex.quote(source_path)}"
        args = _exec_args(sandbox, container, ("bash", "-c", bash_cmd))

        local_path = None
        handed_off = False
        try:
            with tempfile.NamedTemporaryFile(delete=False, suffix=f"-{object_name.replace('/', '_')}") as tmp:
                local_path = tmp.name

            process = await sandbox.exec(*args)
            stderr_task = asyncio.create_task(process.stderr.read())
            stdout = process.stdout
            with open(local_path, "wb") as fh:
                if hasattr(stdout, "__aiter__"):
                    # Async-iterable stdout (websocket exec, Modal): stream, decoding 4-char-aligned base64.
                    pending = bytearray()
                    async for chunk in stdout:
                        pending += chunk.translate(None, b"\r\n")  # strip 76-col wrap
                        n = (len(pending) // 4) * 4
                        if n:
                            fh.write(base64.b64decode(pending[:n]))
                            del pending[:n]
                    if pending:
                        fh.write(base64.b64decode(pending))
                else:
                    # A stdout with read() but no __aiter__: read all, decode once.
                    data = (await stdout.read()).translate(None, b"\r\n")
                    fh.write(base64.b64decode(data))
            exit_code = await process.wait()
            try:
                await stderr_task
            except Exception:
                pass
            if exit_code != 0:
                raise RuntimeError(f"base64 read failed for {source_path} (exit {exit_code})")

            # Integrity check: base64-over-exec can silently truncate large streams on a
            # websocket exec transport under load. Fail loudly on a size mismatch rather than upload a
            # truncated artifact (retryable failure > undetectable short file).
            src_size = await self._get_file_size(sandbox, container, source_path)
            got_size = os.path.getsize(local_path)
            if src_size >= 0 and got_size != src_size:
                raise RuntimeError(
                    f"collect integrity check failed for {source_path}: decoded {got_size} bytes but "
                    f"source is {src_size} (exec-channel truncation) — refusing to upload a corrupt artifact"
                )

            path = local_path

            def upload() -> str:
                try:
                    return store.put_object_file(
                        artifact_type="collected_artifacts",
                        id=artifact_id,
                        version=version,
                        object_name=object_name,
                        file_path=path,
                        content_type=content_type,
                    )
                finally:
                    _remove(path)

            # The upload owns the file from here: a cancel must not remove it under the upload.
            handed_off = True
            return await finish_on_thread(
                upload, f"Uploading collected {source_path}", if_never_run=lambda: _remove(path)
            )
        finally:
            if local_path and not handed_off:
                _remove(local_path)

    async def _upload_direct(
        self, sandbox, container: Optional[str], source_path: str, size: int, object_name: str, store,
        artifact_id: str, version: int, content_type: str,
    ) -> Optional[str]:
        """Upload ``source_path`` from the sandbox to the object store as a presigned multipart
        upload and return the object_url ``put_object_file`` would have. None when this sandbox or
        store can't, or when every part failed before any went through, so the caller reads it over
        exec instead.

        curl runs where commands land (the VM host, or a container-mode sandbox itself) and the
        file is read through ``_exec_args``, so in a VM it leaves the agent container over a local
        ``docker exec`` pipe. Any other failure aborts the upload and raises."""
        exit_code, _, _ = await sandbox.exec_with_output("sh", "-c", "command -v curl && command -v bash")
        if exit_code != 0:
            logger.info(f"collect: no curl/bash in sandbox {sandbox.sandbox_id}; reading {source_path} over exec")
            return None
        part_size, part_count = _part_plan(size)
        object_store, object_url = store.object_destination("collected_artifacts", artifact_id, version, object_name)
        starting = asyncio.ensure_future(asyncio.to_thread(object_store.start_multipart_upload, object_url, content_type))
        try:
            upload_id = await asyncio.shield(starting)
        except asyncio.CancelledError:
            # The thread goes on creating the upload: wait for its id so the upload doesn't outlive the cancel.
            with contextlib.suppress(Exception):
                if (late_id := await starting) is not None:
                    await asyncio.to_thread(object_store.abort_multipart_upload, object_url, late_id)
            raise
        if upload_id is None:
            logger.info(f"collect: {type(object_store).__name__} can't presign parts; reading {source_path} over exec")
            return None

        logger.info(
            f"collect: uploading {source_path} ({size / 1024**3:.2f} GiB) to {object_url} directly from the "
            f"sandbox in {part_count} part(s) of {part_size // _MIB} MiB"
        )
        started = time.monotonic()
        slots = asyncio.Semaphore(_PART_CONCURRENCY)
        sent = 0

        async def send(number: int) -> str:
            nonlocal sent
            async with slots:
                offset = (number - 1) * part_size
                etag = await self._upload_part(
                    sandbox, container, source_path, object_store, object_url, upload_id, number,
                    offset, min(part_size, size - offset), part_size,
                )
                sent += 1
                return etag

        try:
            async with asyncio.TaskGroup() as group:
                tasks = [group.create_task(send(n)) for n in range(1, part_count + 1)]
            etags = [t.result() for t in tasks]
            now = await self._get_file_size(sandbox, container, source_path)
            if now != size:
                raise RuntimeError(f"collect: {source_path} changed from {size} to {now} bytes while it was uploaded")
            await asyncio.to_thread(object_store.complete_multipart_upload, object_url, upload_id, etags)
        except BaseException as e:
            try:
                await asyncio.to_thread(object_store.abort_multipart_upload, object_url, upload_id)
            except Exception as abort_err:
                logger.warning(f"collect: aborting the upload of {source_path} failed: {abort_err}")
            if isinstance(e, BaseExceptionGroup):
                if not sent and all(isinstance(x, _PartFailed) for x in e.exceptions):
                    logger.warning(
                        f"collect: no part of {source_path} reached the store from sandbox {sandbox.sandbox_id} "
                        f"({e.exceptions[0]}); reading it over exec"
                    )
                    return None
                raise e.exceptions[0] from None
            raise

        metadata = await asyncio.to_thread(object_store.get_object_metadata_at, object_url)
        stored = metadata.size if metadata else None
        if stored != size:
            raise RuntimeError(
                f"collect: {object_url} holds {stored} bytes after the upload but {source_path} is {size}"
            )
        logger.info(f"collect: uploaded {source_path} directly in {time.monotonic() - started:.0f}s")
        return object_url

    async def _upload_part(
        self, sandbox, container: Optional[str], source_path: str, object_store, object_url: str, upload_id: str,
        number: int, offset: int, length: int, part_size: int,
    ) -> str:
        """PUT one part from the sandbox and return its ETag, retrying with a fresh URL."""
        read_cmd = _exec_args(
            sandbox, container,
            ("dd", f"if={source_path}", f"bs={_MIB}", f"skip={offset // _MIB}", f"count={part_size // _MIB}"),
        )
        error = ""
        for attempt in range(1, _PART_ATTEMPTS + 1):
            url = await asyncio.to_thread(object_store.signed_upload_part_url, object_url, upload_id, number)
            exit_code, stdout, stderr = await sandbox.exec_with_output(*_part_command(read_cmd, length, url))
            etags = _ETAG_LINE.findall(stdout)
            if exit_code == 0 and etags:
                return etags[-1]
            status = _STATUS_LINE.findall(stdout)
            detail = stderr.strip()[-_PART_ERROR_CHARS:] or f"no ETag in the response ({status[-1] if status else 'no response'})"
            error = f"exit {exit_code}: {detail}"
            logger.warning(f"collect: part {number} of {source_path} failed (attempt {attempt}/{_PART_ATTEMPTS}, {error})")
            if attempt < _PART_ATTEMPTS:
                await asyncio.sleep(2 ** attempt)
        raise _PartFailed(f"collect: part {number} of {source_path} failed after {_PART_ATTEMPTS} attempts ({error})")

    async def _controller_call(self, deployed_env, tool_name: str, arguments: dict) -> str:
        """Call a CUA MCP tool through the gateway's step/v1, as the env card declares it. Returns the text content.
        On a computer env, ``cua_bash`` and ``cua_get_file`` run inside the computer instead (``_computer_call``)."""
        if _is_computer(deployed_env):
            return await self._computer_call(deployed_env, tool_name, arguments)
        data = await deployed_env.invoke(
            EXT_STEP_URI, "step", {"action": "call_tool", "tool_name": tool_name, "arguments": arguments}, timeout=600,
        )
        if data.get("isError"):
            raise RuntimeError(f"{tool_name} failed: {data}")
        content = data.get("content")
        if not content:
            raise RuntimeError(f"{tool_name} returned no content: {data}")
        return content[0].get("text", "")

    async def _computer_call(self, deployed_env, tool_name: str, arguments: dict) -> str:
        """``cua_bash`` or ``cua_get_file`` answered as the CUA MCP server answers them, by a command run inside a
        computer through computer-exec/v1 ``run``: ``cua_bash`` as its JSON envelope, ``cua_get_file`` as the file's
        bare base64. Output computer-exec cut short raises rather than handing back a partial file or listing."""
        from agent_env.env.envs.computer.utils.inside import run

        if tool_name == "cua_bash":
            script = arguments["script"]
        elif tool_name == "cua_get_file":
            script = f"base64 < {shlex.quote(arguments['path'])} | tr -d '\\n'"
        else:
            raise RuntimeError(f"env '{self.env_id}' is a computer: collect has no {tool_name} there")
        answer = await run(deployed_env, ["/bin/sh", "-c", script], timeout_s=_COMPUTER_EXEC_TIMEOUT_S)
        if answer.get("truncated") or answer.get("timed_out"):
            raise RuntimeError(f"{tool_name} on computer env '{self.env_id}' was cut short "
                               f"({'timed out' if answer.get('timed_out') else 'output truncated'})")
        if tool_name == "cua_get_file":
            if answer.get("exit_code"):
                raise RuntimeError(f"cua_get_file failed on computer env '{self.env_id}': "
                                   f"{answer.get('stderr', '')[:300]}")
            return answer.get("stdout", "")
        return json.dumps({"output": answer.get("stdout", ""), "error": answer.get("stderr", ""),
                           "returncode": answer.get("exit_code")})

    def _read_limits(self, deployed_env) -> tuple[int, int]:
        """The largest file read in one call, and the bytes each ranged read moves: on a computer, both fit the base64
        of a range in the output its card's computer-exec/v1 returns whole."""
        if not _is_computer(deployed_env):
            return _CUA_SINGLE_SHOT_MAX, _CUA_CHUNK_BYTES
        from agent_env.env.envs.computer.utils.inside import max_output_bytes

        # base64 is 4 bytes out per 3 in, and GNU base64 wraps a ranged read's lines at 76 columns.
        chunk = max(3, (max_output_bytes(deployed_env) * 3 // 4) * 76 // 77 // 3 * 3)
        return chunk, chunk

    async def _controller_file_size(self, deployed_env, path: str) -> int:
        """Size of ``path`` on the CUA VM in bytes, or -1 only if the file is genuinely
        absent. A controller/transport error (e.g. a ``wc`` timeout) RAISES rather than
        returning -1, so a failed size check becomes a hard failure instead of masquerading
        as a missing file and silently dropping an existing deliverable. ``wc -c`` is
        portable across the Ubuntu and macOS desktop VMs; ``stat``'s flags are not. A
        transport exception from ``_controller_call`` propagates unchanged."""
        quoted = shlex.quote(path)
        script = f'[ ! -e {quoted} ] || [ -f {quoted} ] || {{ echo "not a regular file" >&2; exit 1; }}; wc -c < {quoted}'
        out = await self._controller_call(deployed_env, "cua_bash", {"script": script})
        # A present file (even 0 bytes) prints its size to stdout; empty stdout means wc failed.
        text = _cua_bash_stdout(out).strip()
        if text:
            try:
                return int(text.split()[0])
            except (ValueError, IndexError):
                raise RuntimeError(f"unexpected `wc -c` output sizing {path}: {text!r}")
        err = _cua_bash_error(out)
        if _looks_absent(err):
            return -1
        raise RuntimeError(f"could not size {path} on the CUA VM (`wc -c` failed: {err or 'no output'})")

    async def _controller_get_file(self, deployed_env, path: str) -> str:
        """Download a CUA VM file to a local temp file and return its path. The caller owns
        the returned file (uploads then removes it).

        Raises ``FileNotFoundError`` when the file is absent (the caller treats that as a
        lenient skip). Small files come back in one ``cua_get_file`` call; large ones stream
        in byte ranges straight to disk, so neither the transfer nor this process ever holds
        the whole file in memory."""
        import base64

        size = await self._controller_file_size(deployed_env, path)
        if size < 0:
            raise FileNotFoundError(f"file not found on CUA VM: {path}")
        with tempfile.NamedTemporaryFile(delete=False, suffix=f"-{os.path.basename(path)}") as tmp:
            local_path = tmp.name
        try:
            single_shot_max, _ = self._read_limits(deployed_env)
            if size > single_shot_max:
                await self._controller_stream_to_file(deployed_env, path, size, local_path)
            else:
                b64 = await self._controller_call(deployed_env, "cua_get_file", {"path": path})
                with open(local_path, "wb") as fh:
                    fh.write(base64.b64decode(b64))
            return local_path
        except BaseException:
            _remove(local_path)  # nothing downstream owns it yet, so it's ours to clean up
            raise

    async def _controller_stream_to_file(self, deployed_env, path: str, size: int, local_path: str) -> None:
        """Stream ``path`` off the CUA VM into ``local_path`` in ``_CUA_CHUNK_BYTES`` ranges.

        ``tail -c +N | head -c M | base64`` is portable (no GNU ``dd iflag``) and seeks rather
        than scans. Each range is decoded and written straight to the file so memory stays
        bounded to one chunk. base64 may wrap, so whitespace is stripped before decoding. A
        short read fails loudly rather than leaving a truncated artifact."""
        import base64

        _, chunk_bytes = self._read_limits(deployed_env)
        logger.info(
            f"Streaming {path} ({size} bytes) off the CUA VM in {chunk_bytes}-byte chunks"
        )
        quoted = shlex.quote(path)
        written = 0
        with open(local_path, "wb") as fh:
            while written < size:
                script = f"tail -c +{written + 1} {quoted} | head -c {chunk_bytes} | base64"
                out = await self._controller_call(deployed_env, "cua_bash", {"script": script})
                chunk = base64.b64decode(_cua_bash_stdout(out).encode().translate(None, b"\r\n\t "))
                if not chunk:
                    break  # no forward progress — stop rather than loop forever
                fh.write(chunk)
                written += len(chunk)
        if written != size:
            raise RuntimeError(
                f"streamed {written} of {size} bytes for {path} (chunked read stalled or "
                f"truncated) — refusing to upload a partial artifact"
            )

    async def _controller_list_dir(self, deployed_env) -> list[str]:
        """Recursively enumerate regular files under base_path via cua_bash.
        Returns paths relative to base_path. Fallback when no explicit list
        was configured."""
        # Portable across GNU and BSD find (macOS computers): BSD find has no -printf.
        script = f"cd {shlex.quote(self.base_path)} && find . -type f | sed 's|^\\./||'"
        try:
            out = await self._controller_call(deployed_env, "cua_bash", {"script": script})
        except Exception as e:
            logger.warning(f"Failed to enumerate {self.base_path} via controller: {e}")
            return []
        return [f.strip() for f in _cua_bash_stdout(out).splitlines() if f.strip()]

    def _resolve_cua_env(self, context):
        """Resolve self.env_id to a deployed CUA env or computer env, refusing any other env.

        cua_get_file / cua_bash are CUA-controller tools; firing them at an
        arbitrary env's gateway would hang or error confusingly. A desktop-VM env's
        deploy is the only path that stamps `cua_vm_sandbox_id` into the
        DeployedEnv metadata, so its presence authoritatively marks a CUA env."""
        deployed_env = next((d for d in context.deployed_envs if d.env_id == self.env_id), None)
        if deployed_env is None:
            raise StepContextError(
                f"Env '{self.env_id}' not found in context.deployed_envs — cannot collect artifacts via controller"
            )
        if _CUA_ENV_METADATA_MARKER not in (deployed_env.metadata or {}) and _is_computer(deployed_env):
            return deployed_env
        if _CUA_ENV_METADATA_MARKER not in (deployed_env.metadata or {}):
            raise RuntimeError(
                f"Env '{self.env_id}' is not a CUA environment "
                f"(no '{_CUA_ENV_METADATA_MARKER}' in its deployed metadata) — refusing to issue "
                f"cua_* controller calls against a non-CUA gateway. collect_artifacts with `env_id` "
                f"set is only valid for CUA envs and computer envs serving {COMPUTER_EXEC} run; omit `env_id` to use "
                f"the agent-container path."
            )
        # Up front: enumeration swallows errors into [], so a missing step/v1 would become a silent empty collect.
        deployed_env.require(EXT_STEP_URI, "step")
        return deployed_env

    def _resolve_paths(self, entry: str) -> tuple[str, str]:
        """Map an artifact_paths entry to (source_path_on_vm, s3_object_name).
        Absolute entries are read verbatim (base_path ignored) and stored under
        their full path; relative entries keep the legacy base_path join."""
        if entry.startswith("/"):
            return entry, entry.lstrip("/")
        return f"{self.base_path}/{entry}", entry

    async def _collect_via_controller(self, context, store, artifact_id, version):
        """Collect artifacts from a CUA env's desktop VM through the controller."""
        from agent_env.artifact import FileArtifact

        deployed_env = self._resolve_cua_env(context)
        # Read files via the CUA MCP server (cua_get_file / cua_bash) over the
        # gateway's step/v1. These are MCP tools registered on the gateway on both
        # Ubuntu and macOS — NOT endpoints on the macOS controller sidecar, whose
        # /step only accepts a computer-use action and 500s on a call_tool payload.
        via = "computer-exec" if _is_computer(deployed_env) else "CUA MCP server"
        logger.info(f"Collecting artifacts via {via} (env_id={self.env_id}, gateway={deployed_env.environment_url})")

        items = self._resolve_items(context)
        if not items:
            if self.manifest_step_id:
                raise RuntimeError(
                    f"collect(manifest): step '{self.manifest_step_id}' declared no collectable "
                    f"artifacts in its structured output — did it run and emit StructuredOutput.artifacts?"
                )
            if self._configured_entries(context):
                logger.info(f"collect '{self.id}': every configured entry is a URL; nothing to read from the VM")
                return {}, {}, []
            enumerated = self._drop_excluded(await self._controller_list_dir(deployed_env))
            if not enumerated:
                logger.warning(
                    f"No artifact filenames resolved and {self.base_path} is empty — nothing to collect"
                )
                return {}, {}, []
            items = [(f, f"{self.base_path}/{f}", f) for f in enumerated]
            logger.info(
                f"No manifest/artifacts_key/artifact_paths configured; enumerated "
                f"{len(items)} file(s) under {self.base_path}"
            )
        else:
            logger.info(f"Collecting {len(items)} artifacts from {self.base_path} via controller")

        collected: dict[str, str] = {}
        file_artifacts: dict[str, FileArtifact] = {}
        hard_failures: list[str] = []
        for key, source_path, object_name in items:
            try:
                local_path = await self._controller_get_file(deployed_env, source_path)
            except FileNotFoundError:
                # The file isn't on the VM — a listed-but-not-produced artifact. Stay lenient:
                # only a file that EXISTS but we failed to move counts as a hard failure.
                logger.warning(f"File not found on the VM, skipping: {source_path}")
                continue
            except Exception as e:
                logger.warning(f"Failed to read {source_path} via controller: {e}")
                hard_failures.append(source_path)
                continue

            ext = os.path.splitext(object_name)[1]
            content_type = _CONTENT_TYPES.get(ext, "application/octet-stream")
            size = os.path.getsize(local_path)

            try:
                # The upload owns the file from here: a cancel must not remove it under the upload.
                object_url = await finish_on_thread(
                    functools.partial(
                        _upload_file, store, local_path, artifact_id, version, object_name, content_type,
                    ),
                    f"Uploading collected {source_path}",
                    if_never_run=functools.partial(_remove, local_path),
                )

                collected[key] = object_url
                self._register_file_artifact(
                    store, file_artifacts, artifact_id, key, object_name, content_type, object_url, context,
                )
                logger.info(f"Collected {source_path} -> {object_url} ({size} bytes) via controller")
            except Exception as e:
                logger.warning(f"Failed to collect {source_path} via controller: {e}")
                hard_failures.append(source_path)

        logger.info(f"Collected {len(collected)}/{len(items)} artifacts via controller")
        return collected, file_artifacts, hard_failures

    async def _collect_via_agent_container(self, context, store, artifact_id, version):
        from agent_env.providers.sandbox_providers.sandbox_provider import (
            SANDBOX_MODE_VM,
            build_sandbox_provider,
            get_agent_sandbox_provider,
        )

        agent = next((a for a in context.deployed_agents if a.agent_name == self.agent_name), None)
        if agent is None:
            raise StepContextError(f"Agent '{self.agent_name}' not found in context.deployed_agents")
        if not agent.sandbox_id:
            raise RuntimeError(f"Agent '{self.agent_name}' has no sandbox_id — cannot collect artifacts")

        items = self._resolve_items(context)
        if not items and self.manifest_step_id:
            raise RuntimeError(
                f"collect(manifest): step '{self.manifest_step_id}' declared no collectable "
                f"artifacts in its structured output — did it run and emit StructuredOutput.artifacts?"
            )

        provider = (
            build_sandbox_provider(agent.sandbox_type)
            if agent.sandbox_type
            else get_agent_sandbox_provider()
        )
        sandbox = await self._resolve_live_sandbox(provider, agent.sandbox_id)
        logger.info(f"Connected to sandbox {agent.sandbox_id} (mode={sandbox.mode})")

        # An agent installed on a VM's host has no container: its files are on the host. One installed into a
        # container works in that one.
        container = (
            agent.installed_container or await find_agent_container(sandbox)
            if sandbox.mode == SANDBOX_MODE_VM and not agent.on_host
            else None
        )
        if container:
            logger.info(f"Using agent container: {container}")

        return await self._collect_items(
            provider, sandbox, container, items, context, store, artifact_id, version,
        )

    async def _collect_via_vm_host(self, context, store, artifact_id, version):
        """Collect off a deploy_sandbox sandbox: a VM's own filesystem, or a container-mode sandbox's container."""
        from agent_env.providers.sandbox_providers.sandbox import VmSandbox
        from agent_env.providers.sandbox_providers.sandbox_provider import (
            SANDBOX_MODE_VM,
            build_sandbox_provider,
            get_sandbox_provider,
        )

        ds = next(
            (sb for sb in context.deployed_sandboxes if sb.sandbox_name == self.sandbox_name), None
        )
        if ds is None:
            raise StepContextError(
                f"Sandbox '{self.sandbox_name}' not found in context.deployed_sandboxes"
            )

        items = self._resolve_items(context)
        if not items and self.manifest_step_id:
            raise RuntimeError(
                f"collect(manifest): step '{self.manifest_step_id}' declared no collectable "
                f"artifacts in its structured output — did it run and emit StructuredOutput.artifacts?"
            )

        provider = build_sandbox_provider(ds.sandbox_type) if ds.sandbox_type else get_sandbox_provider()
        sandbox = await self._resolve_live_sandbox(provider, ds.sandbox_id)
        # A container-mode sandbox on a VM-backed provider runs its image beside the host: read from the container.
        container = (
            sandbox.container_name
            if ds.sandbox_mode != SANDBOX_MODE_VM and isinstance(sandbox, VmSandbox)
            else None
        )
        logger.info(
            f"Collecting from sandbox '{self.sandbox_name}' ({ds.sandbox_id}, {container or ds.sandbox_mode})"
        )

        return await self._collect_items(
            provider, sandbox, container, items, context, store, artifact_id, version,
        )

    async def _collect_via_sandbox_container(self, context, store, artifact_id, version):
        """Collect from a plain container started by ``run_docker_container``.

        The agent path finds its container by discovery, and ``find_agent_container`` only accepts
        ``agent-api`` / ``a2a-agent-*`` names — so a task that deploys a sandbox and runs an ordinary
        image had no way to get its files out. Here the (sandbox, container) pair is named
        explicitly and resolved exactly as ``load_artifact`` resolves it.
        """
        from agent_env.providers.sandbox_providers.sandbox_provider import (
            build_sandbox_provider,
            get_sandbox_provider,
        )

        containers = context.metadata.get("deployed_docker_containers", [])
        entry = next(
            (
                c for c in containers
                if c.get("container_name") == self.container_name
                and c.get("sandbox_name") == self.sandbox_name
            ),
            None,
        )
        if entry is None:
            raise RuntimeError(
                f"Container '{self.container_name}' not found on sandbox '{self.sandbox_name}' in "
                f"context.metadata['deployed_docker_containers']"
            )
        deployed = next(
            (s for s in context.deployed_sandboxes if s.sandbox_name == self.sandbox_name), None
        )
        if deployed is None:
            raise StepContextError(
                f"Sandbox '{self.sandbox_name}' not found in context.deployed_sandboxes"
            )

        items = self._resolve_items(context)
        if not items and self.manifest_step_id:
            raise RuntimeError(
                f"collect(manifest): step '{self.manifest_step_id}' declared no collectable "
                f"artifacts in its structured output — did it run and emit StructuredOutput.artifacts?"
            )

        provider = (
            build_sandbox_provider(deployed.sandbox_type)
            if deployed.sandbox_type
            else get_sandbox_provider()
        )
        sandbox = await self._resolve_live_sandbox(provider, deployed.sandbox_id)
        logger.info(
            f"Connected to sandbox {deployed.sandbox_id} (mode={sandbox.mode}), "
            f"container={self.container_name}"
        )
        return await self._collect_items(
            provider, sandbox, sandbox.scoped_name(self.container_name), items, context, store, artifact_id, version,
        )

    async def _collect_items(self, provider, sandbox, container, items, context, store,
                             artifact_id, version):
        """Pull ``items`` out of ``container`` (or the VM itself when None) and register them.

        Shared by the agent-container and sandbox-container paths — everything from here down
        needs only a reachable sandbox plus an optional container name.
        """
        from agent_env.artifact import FileArtifact

        if not items:
            if self._configured_entries(context):
                logger.info(f"collect '{self.id}': every configured entry is a URL; nothing to read from the VM")
                await provider.close()
                return {}, {}, []
            # Neither seed-driven nor static list was configured. Fall back
            # to enumerating base_path on the VM — useful when the agent's
            # output set is dynamic (e.g. "everything the solver wrote to
            # /app/artifact"). Recursive; returns paths relative to base_path.
            enumerated = self._drop_excluded(await self._list_base_directory(sandbox, container))
            if not enumerated:
                logger.warning(
                    f"No artifact filenames resolved and {self.base_path} is empty — nothing to collect"
                )
                await provider.close()
                return {}, {}, []
            items = [(f, f"{self.base_path}/{f}", f) for f in enumerated]
            logger.info(
                f"No manifest/artifacts_key/artifact_paths configured; enumerated "
                f"{len(items)} file(s) under {self.base_path}"
            )
        else:
            logger.info(f"Collecting {len(items)} artifacts from {self.base_path}")

        collected: dict[str, str] = {}
        file_artifacts: dict[str, FileArtifact] = {}
        hard_failures: list[str] = []
        for key, source_path, object_name in items:
            # In the guarded block so a size-probe error is caught as a hard failure (not a
            # silent skip) and provider.close() below still runs; only a genuinely-absent
            # file (size -1) is the lenient skip.
            try:
                file_size = await self._get_file_size(sandbox, container, source_path)
                if file_size < 0:
                    logger.warning(f"File not found: {source_path}")
                    continue

                ext = os.path.splitext(object_name)[1]
                content_type = _CONTENT_TYPES.get(ext, "application/octet-stream")

                object_url = None
                if file_size >= DIRECT_UPLOAD_THRESHOLD_BYTES:
                    object_url = await self._upload_direct(
                        sandbox, container, source_path, file_size, object_name, store, artifact_id, version,
                        content_type,
                    )
                if object_url is None:
                    object_url = await self._collect_file(
                        sandbox, container, source_path, object_name, store, artifact_id, version, content_type,
                    )

                collected[key] = object_url
                self._register_file_artifact(
                    store, file_artifacts, artifact_id, key, object_name, content_type, object_url, context,
                )
                logger.info(f"Collected {source_path} -> {object_url} ({file_size} bytes)")

            except Exception as e:
                logger.warning(f"Failed to collect {source_path}: {e}")
                hard_failures.append(source_path)

        if not collected and items:
            # Surface what the agent actually left in base_path so a re-collect is a pick, not a guess.
            context.metadata["collect_produced_files"] = {
                "step_id": self.id,
                "base_path": self.base_path,
                "files": await self._list_top_level(sandbox, container),
            }
        logger.info(f"Collected {len(collected)}/{len(items)} artifacts")
        await provider.close()
        return collected, file_artifacts, hard_failures

    def _register_file_artifact(self, store, file_artifacts, artifact_id, key, object_name, content_type, object_url, context):
        """Register a FileArtifact document pointing at the already-uploaded S3
        object. We do NOT re-upload the bytes — FileArtifact.object_url is just a URL
        reference, and the object is already in S3 under the collected_artifacts
        path. `key` is the original artifact_paths entry (an absolute path when
        the file lives outside base_path); `object_name` is the S3 key. The
        FileArtifact filename is the basename for clean downloads."""
        from agent_env.artifact import FileArtifact

        fa_id = derive_path_id(artifact_id, object_name)
        fa = FileArtifact(
            id=fa_id,
            description=f"Collected artifact '{object_name}' from task instance {context.instance_id or artifact_id}",
            filename=object_name.split("/")[-1],
            content_type=content_type,
            object_url=object_url,
        )
        try:
            file_artifacts[key] = store.put_document(fa)
        except Exception as doc_err:
            # Don't fail the whole collection if the document write fails.
            logger.warning(f"Failed to register FileArtifact for {key}: {doc_err}")

    async def execute(self, context: TaskStepContext) -> TaskStepContext:
        from agent_env.artifact import FileArtifactUniverse
        from agent_env.artifact.store import get_artifact_store

        store = get_artifact_store()
        artifact_id = (
            context.metadata.get("universe_id")
            or context.instance_id
            or "unknown"
        ) + (self.universe_id_suffix or "")
        # Refused before the sandbox is read: past here a write that fails is only logged.
        if is_local_id(artifact_id):
            validate_local_id(artifact_id)
        get_config().check_local_run_write(artifact_id)
        version = int(time.time())

        if self.env_id:
            collected, file_artifacts, hard_failures = await self._collect_via_controller(context, store, artifact_id, version)
        elif self.container_name:
            collected, file_artifacts, hard_failures = await self._collect_via_sandbox_container(context, store, artifact_id, version)
        elif self.sandbox_name:
            collected, file_artifacts, hard_failures = await self._collect_via_vm_host(context, store, artifact_id, version)
        else:
            collected, file_artifacts, hard_failures = await self._collect_via_agent_container(context, store, artifact_id, version)

        # `artifacts` and `file_artifact_universe` (set below) are legacy flat keys
        # that mirror the latest collect step; they can be removed once all
        # consumers read `collected_artifacts[<step_id>]` instead.
        context.metadata["artifacts"] = collected
        collected_entry: dict = {"artifacts": collected, "file_artifact_universe": None}
        context.metadata.setdefault("collected_artifacts", {})[self.id] = collected_entry

        if file_artifacts:
            try:
                universe = FileArtifactUniverse.put(
                    id=artifact_id,
                    file_artifacts=file_artifacts,
                )
                universe_ref = {"id": universe.id, "version": universe.version}
                context.metadata["file_artifact_universe"] = universe_ref
                collected_entry["file_artifact_universe"] = universe_ref
                logger.info(
                    f"Created FileArtifactUniverse id={universe.id} v{universe.version} "
                    f"with {len(file_artifacts)} file(s)"
                )
            except Exception as u_err:
                logger.warning(f"Failed to create FileArtifactUniverse: {u_err}")

        # After the metadata write, so tolerant (fail_task_on_error=False) dependents still see
        # present-but-empty. Enumeration fallback resolves to empty, so it stays lenient.
        # A file that EXISTS on the VM but could not be collected (read or upload failure) fails
        # the step even when others succeeded — a partial collect used to drop such files with only
        # a warning, silently losing a deliverable. Absent files stay lenient (not in hard_failures).
        if hard_failures:
            raise RuntimeError(
                f"collect: {len(hard_failures)} artifact(s) exist on the VM but could not be collected "
                f"(see per-file warnings for the cause): {hard_failures}"
            )
        expected = self._resolve_items(context)
        if expected and collected_entry["file_artifact_universe"] is None:
            raise RuntimeError(
                f"collect: resolved {len(expected)} artifact path(s) but produced no file_artifact_universe "
                f"(see per-file warnings for the cause): {[src for _, src, _ in expected]}"
            )

        return context


def _manifest_key(name: str, path: str) -> str:
    """The agent's name for a manifest entry as a key no reader takes for a path: its separators and dot segments
    dropped, else the file's own name. Consumers write files under these keys, a zip of them among them."""
    parts = [part for part in re.split(r"[\\/]+", name) if part not in ("", ".", "..")]
    return "_".join(parts) or posixpath.basename(path)


def _unused(key: str, keys: set[str]) -> str:
    """``key``, or the first ``key (n)`` not in ``keys``: two manifest names can clean to the same key."""
    n = 1
    unused = key
    while unused in keys:
        n += 1
        unused = f"{key} ({n})"
    return unused
