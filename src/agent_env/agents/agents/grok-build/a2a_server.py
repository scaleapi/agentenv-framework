"""A2A agent wrapping xAI's Grok Build CLI.

Built on agentenv-protocol's `AgentEnvAgent`: the framework serves the Agent Card, the A2A task lifecycle and the
SDK-owned extensions (agent-config, mcp-config, skill listing, task trajectories, peer agents, triggers). Each turn is one
headless `grok` run, whose `streaming-json` events are appended to the framework's trajectory log as the CLI prints
them. A context's session id is minted before its first turn, which creates the session under it; later turns resume
it with `-r`.
"""
from __future__ import annotations

import asyncio
import base64
import binascii
import json
import logging
import mimetypes
import os
import re
import shutil
import subprocess
import tempfile
import time
import uuid
from collections.abc import Iterator, Mapping
from contextlib import asynccontextmanager, contextmanager
from contextvars import ContextVar
from pathlib import Path
from typing import Any
from urllib.parse import urlparse
from weakref import WeakValueDictionary

import httpx
from a2a.types import AgentSkill
from agentenv_protocol.a2a_agent import (
    ATTRIBUTION_PROBE_V1,
    INSTALL_V1,
    MCP_CONFIG_V1,
    PEER_AGENTS_V1,
    SKILL_CONFIG_V1,
    SNAPSHOT_V1,
    TRAJECTORY_V1,
    TRIGGERS_V1,
    AgentConfig,
    AgentEnvAgent,
    AgentIdentity,
    AttributionProbeResponse,
    BundleSkillRequest,
    DataPart,
    FilePart,
    InlineSkillRequest,
    NamespaceChangelogEnableRequest,
    NamespaceUploader,
    ObjectChangelogApplyRequest,
    ObjectSnapshotLoadRequest,
    ObjectSnapshotSaveRequest,
    SkillAddResponse,
    TaskRequest,
    TaskResult,
    TextPart,
    WriteOnly,
    Usage,
    a2a_agent,
    download,
    enable,
    extension,
    upload,
)
from pydantic import Field, field_validator
from starlette.applications import Starlette
from starlette.exceptions import HTTPException

from grok_bridge import (
    MEMORY_STATE,
    ERROR_MESSAGE_LIMIT,
    WORKSPACE_DIR as _WORKSPACE,
    RESERVED_MODEL_KEYS,
    GrokTools,
    context_home,
    env_memory_dir,
    env_model_settings,
    get_last_attribution_snapshot,
    kill_running_clis,
    run_grok,
    sampling_from_params,
    validate_output_format,
)
from grok_build_atif import GrokBuildAtif
from grok_kit import DurableSessionRefs, install_skill, json_error_bodies

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# The skills folder the CLI always scans, whatever GROK_HOME a context runs with.
SKILLS_DIR = Path.home() / ".agents" / "skills"
WORKSPACE_DIR = Path(_WORKSPACE)
INPUTS_DIR = WORKSPACE_DIR / "inputs"
# One per port, since agents installed on one host listen on their own.
_CHANGELOG_DIR = Path(tempfile.gettempdir()) / f"grok-changelog-{os.environ.get('A2A_PORT') or 'default'}"
_CHANGELOG_SNAR = _CHANGELOG_DIR / "state.snar"
# Each increment's record of the roots it saw removed, in a directory of its own beside the changelog, which captures
# exclude, and outside its roots: tar dumps a directory it hasn't seen whole, so the record goes in however soon after
# the last capture it is written.
_META_DIR_SUFFIX = ".changelog-meta"
_META_NAME = "grok-changelog-meta.json"
_CHANGELOG_META_DIR = _CHANGELOG_DIR.parent / f"{_CHANGELOG_DIR.name}{_META_DIR_SUFFIX}"
# A record in an increment: _META_NAME in a sequence's directory under a directory named with _META_DIR_SUFFIX,
# wherever the capturing agent kept it; a file of that name anywhere else is a file of the layer.
_META_MEMBER = re.compile(rf"(?:^|/)[^/]+{re.escape(_META_DIR_SUFFIX)}/\d+/{re.escape(_META_NAME)}\Z")
# Never removed on replay, whatever an increment's record says.
_SYSTEM_DIRS = frozenset({"/", "/bin", "/boot", "/dev", "/etc", "/home", "/lib", "/lib32", "/lib64", "/libx32",
                          "/media", "/mnt", "/opt", "/proc", "/root", "/run", "/sbin", "/srv", "/sys", "/tmp", "/usr",
                          "/var"})
_TAR_VERSION_TIMEOUT_S = 10
_FILE_DOWNLOAD_TIMEOUT_S = 60
_PDF_RENDER_TIMEOUT_S = 60
_PDF_RENDER_DPI = 150
_SAFE_NAME_RE = re.compile(r"[^A-Za-z0-9._-]")
# A FilePart URI may be presigned, so its userinfo and query are credentials: httpx's log of a download names its origin.
_LOGGED_URL_RE = re.compile(r"(?i)\b(?P<scheme>https?)://(?:[^/?#@\s]*@)?(?P<host>[^/?#\s]+)\S*")
_REDACT_LOGGED_URLS: ContextVar[bool] = ContextVar("grok_build_filepart_download", default=False)
# The versioned format of the `grok --output-format streaming-json` events this agent appends to its trajectory.
TRAJECTORY_FORMAT = "grok-streaming-json/1"


def _backup_exclusions() -> list[str]:
    if not WORKSPACE_DIR.exists():
        return []
    return [
        f"--exclude=./{path.name}"
        for path in WORKSPACE_DIR.iterdir()
        if path.is_dir()
        and path.name.startswith(".grok-backup-")
        and (path / "saved").is_dir()
    ]


def _changelog_backup_exclusions() -> list[str]:
    root = WORKSPACE_DIR.relative_to("/")
    exclusions = _backup_exclusions()
    return exclusions + [
        f"--exclude={root / option.removeprefix('--exclude=./')}"
        for option in exclusions
    ]


class _RedactDownloadUrls(logging.Filter):
    """httpx logs each request's full URL; while a FilePart downloads, only its origin."""

    def filter(self, record: logging.LogRecord) -> bool:
        if _REDACT_LOGGED_URLS.get():
            record.msg = _LOGGED_URL_RE.sub(r"\g<scheme>://\g<host>/<redacted>", record.getMessage())
            record.args = None
        return True


logging.getLogger("httpx").addFilter(_RedactDownloadUrls())


@contextmanager
def _redacting_logged_urls() -> Iterator[None]:
    token = _REDACT_LOGGED_URLS.set(True)
    try:
        yield
    finally:
        _REDACT_LOGGED_URLS.reset(token)


class GrokBuildConfig(AgentConfig):
    model: str | None = None
    effort: str | None = None
    system_prompt: str | None = None
    output_format: dict[str, Any] | None = None
    project_id: str | None = None
    task_id: str | None = None
    timeout_seconds: int = Field(default=1800, gt=0)
    max_turns: int | None = Field(default=None, gt=0)
    # Which of the CLI's own tools it may use. With any selection, the tools of the MCP servers agent-env gives it stay.
    builtin_tools: GrokTools | None = None
    # False: the CLI's own web tools, web_search and x_search, are off whatever builtin_tools selects.
    web_tools: bool = True
    # Sampling for the task's model, as the CLI's ``[model."<key>"]`` temperature and top_p.
    temperature: float | None = Field(default=None, ge=0, le=2)
    top_p: float | None = Field(default=None, gt=0, le=1)
    # Laid over the model's ``[model."<key>"]`` table, for a model the CLI doesn't know (context_window,
    # reasoning_efforts, system_prompt_label, auto_compact_threshold_percent...). Routing keys can't be overridden.
    model_settings: dict[str, Any] | None = None
    # The step's model_params, the one per-task channel for sampling: temperature, top_p and max_completion_tokens
    # go on the model's table (a top-level temperature or top_p wins over them).
    model_params: WriteOnly[dict[str, Any] | None] = None
    # Cross-session memory, off unless asked for. ``memory_dir`` is a folder on this machine (an artifact the task loads
    # to a path) whose Markdown files become the global scope's topics, which turns memory on; ``memory`` alone turns
    # it on with none.
    memory: bool = False
    memory_dir: str | None = None

    @field_validator("model_settings")
    @classmethod
    def check_model_settings(cls, value: dict[str, Any] | None) -> dict[str, Any] | None:
        if value is not None and (reserved := sorted(set(value) & RESERVED_MODEL_KEYS)):
            raise ValueError(f"model_settings can't set {reserved}: the agent routes the model")
        return value

    @field_validator("output_format")
    @classmethod
    def check_output_format(cls, value: dict[str, Any] | None) -> dict[str, Any] | None:
        if value is not None:
            validate_output_format(value)
        return value


class FilePartMaterializeError(Exception):
    """A supplied file cannot be passed to Grok Build."""


def _safe_name(candidate: str | None, fallback_ext: str = "") -> str:
    if candidate:
        candidate = _SAFE_NAME_RE.sub("_", Path(candidate).name)
    return candidate or f"{uuid.uuid4().hex}{fallback_ext}"


def _download_uri_to(uri: str, target: Path) -> None:
    parsed = urlparse(uri)
    if parsed.scheme in ("http", "https"):
        try:
            with _redacting_logged_urls(), httpx.Client(timeout=_FILE_DOWNLOAD_TIMEOUT_S, follow_redirects=True) as client:
                response = client.get(uri)
                response.raise_for_status()
                target.write_bytes(response.content)
        except httpx.HTTPError as exc:
            raise FilePartMaterializeError("HTTP file download failed") from exc
    else:
        raise FilePartMaterializeError(f"unsupported file URI scheme {parsed.scheme!r}")


def _materialize_and_render(part: FilePart, task_id: str) -> list[str]:
    """The paths a supplied file reaches the CLI as: an image as itself, which goes to the model as an image block, a
    PDF as its pages' images, which the model reads as it reads any image, and anything else as the file, which the
    prompt names for the model to read."""
    directory = INPUTS_DIR / task_id
    directory.mkdir(parents=True, exist_ok=True)
    # The declared type names the file's extension where its name gives none, so an image goes as an image.
    extension = mimetypes.guess_extension((part.mime_type or "").split(";")[0].strip().lower()) or ""
    name = _safe_name(part.name, extension)
    if not Path(name).suffix:
        name += extension
    target = directory / name
    if target.exists():
        target = directory / f"{uuid.uuid4().hex[:8]}-{name}"
    if part.bytes is not None:
        try:
            target.write_bytes(base64.b64decode(part.bytes, validate=True))
        except (binascii.Error, ValueError, OSError) as exc:
            raise FilePartMaterializeError(f"invalid file attachment {name!r}") from exc
    else:
        _download_uri_to(part.uri, target)
    if (part.mime_type or "").lower() != "application/pdf" and target.suffix.lower() != ".pdf":
        return [str(target)]
    prefix = str(target.with_suffix("")) + "_page"
    try:
        subprocess.run(
            ["pdftoppm", "-png", "-r", str(_PDF_RENDER_DPI), str(target), prefix],
            check=True, capture_output=True, timeout=_PDF_RENDER_TIMEOUT_S,
        )
    except (subprocess.CalledProcessError, FileNotFoundError, subprocess.TimeoutExpired):
        logger.warning("PDF rendering failed for %s; passing the PDF's path", target)
        return [str(target)]
    pages = sorted(directory.glob(f"{Path(prefix).name}*.png"))
    return [str(page) for page in pages] or [str(target)]


class _WorkspaceBarrier:
    """Turns share the workspace and snapshots take it alone, so a snapshot's session and files come from a point no
    turn is writing at, while turns of different contexts run at once. A waiting snapshot holds new turns back, so
    it is never starved."""

    def __init__(self) -> None:
        self._condition = asyncio.Condition()
        self._readers = 0
        self._writer = False
        self._waiting_writers = 0

    @asynccontextmanager
    async def shared(self):
        async with self._condition:
            await self._condition.wait_for(lambda: not self._writer and self._waiting_writers == 0)
            self._readers += 1
        try:
            yield
        finally:
            async with self._condition:
                self._readers -= 1
                if self._readers == 0:
                    self._condition.notify_all()

    @asynccontextmanager
    async def exclusive(self):
        async with self._condition:
            self._waiting_writers += 1
            try:
                await self._condition.wait_for(lambda: not self._writer and self._readers == 0)
                self._writer = True
            finally:
                self._waiting_writers -= 1
                if not self._writer:
                    self._condition.notify_all()
        try:
            yield
        finally:
            async with self._condition:
                self._writer = False
                self._condition.notify_all()


@asynccontextmanager
async def lifespan(app: Starlette):
    """As the server stops, the CLIs of turns still running are killed, which would otherwise go on in the workspace
    after it."""
    try:
        yield
    finally:
        if stopped := kill_running_clis():
            logger.info(f"Killed {stopped} grok CLI(s) still running a turn as the agent shut down")


# install.sh, from the build context install_agent unpacks, brings the Grok CLI and a Python of the agent's own; the
# endpoint reaches it as environment, never as arguments.
_UNPACK = "mkdir -p {work_dir}/agent && tar -xzf {agent_ctx_tar} -C {work_dir}/agent"
_ENDPOINT = ("LITELLM_API_KEY={litellm_api_key} LITELLM_BASE_URL={litellm_base_url} "
             "LITELLM_EXTRA_HEADERS={litellm_extra_headers} AGENT_TRUST_ENV={trust_env} ")
_ENDPOINT_PARAMS = ["litellm_api_key", "litellm_base_url", "litellm_extra_headers", "trust_env"]
_INSTALL_COMMANDS = [_UNPACK, _ENDPOINT + "bash {work_dir}/agent/install.sh container {container} {a2a_port}"]
_HOST_WORKDIR = "/app"
_INSTALL_COMMANDS_HOST = [_UNPACK, _ENDPOINT + f"bash {{work_dir}}/agent/install.sh host {{agent_name}} {{a2a_port}} {_HOST_WORKDIR}"]


# A `grok` run, a static binary, stays well under this, and the server, its bridge and the OS need about 1 GB more;
# turns past the cap wait rather than have the kernel kill one.
TURN_MEMORY_MB, RESERVED_MEMORY_MB = 600, 1024


def max_concurrent_turns(environ: Mapping[str, str] = os.environ) -> int:
    """How many `grok` runs may run at once: GROK_MAX_CONCURRENT_TURNS, else as many as memory fits."""
    if configured := environ.get("GROK_MAX_CONCURRENT_TURNS"):
        return max(1, int(configured))
    return max(1, (memory_mb() - RESERVED_MEMORY_MB) // TURN_MEMORY_MB)


def memory_mb(cgroup_limit: Path = Path("/sys/fs/cgroup/memory.max")) -> int:
    """The memory this server's processes may use: the machine's, or its cgroup's limit when that's lower."""
    total = os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES")
    try:
        limit = cgroup_limit.read_text().strip()
    except OSError:
        limit = "max"
    if limit.isdigit():
        total = min(total, int(limit))
    return total // 2**20


@a2a_agent(
    identity=AgentIdentity(
        name="Grok Build",
        description="A2A-compliant wrapper around xAI's Grok Build CLI.",
        version="1.0.0",
        input_modes=("text", "image/png", "image/jpeg", "image/gif", "image/webp", "application/pdf"),
        output_modes=("text",),
        skills=(AgentSkill(
            id="grok-build", name="grok-build",
            description="Runs xAI's Grok Build CLI with full tool access (terminal, file edits, search, subagents).",
            tags=["coding", "agent"],
        ),),
    ),
    config=GrokBuildConfig,
    extensions=(
        MCP_CONFIG_V1,
        enable(TRAJECTORY_V1, live=True, native=TRAJECTORY_FORMAT, atif=GrokBuildAtif),
        enable(ATTRIBUTION_PROBE_V1),
        enable(
            INSTALL_V1,
            install_commands=_INSTALL_COMMANDS,
            # Port the agent's A2A server listens on inside the container.
            a2a_port=8000,
            # Every placeholder referenced in install_commands must be in this list.
            optional_params=["control_token"],
            required_params=["container", "work_dir", "agent_ctx_tar", "a2a_port", *_ENDPOINT_PARAMS],
            install_commands_host=_INSTALL_COMMANDS_HOST,
            optional_params_host=["control_token"],
            required_params_host=["work_dir", "agent_ctx_tar", "a2a_port", "agent_name", *_ENDPOINT_PARAMS],
            workdir_host=_HOST_WORKDIR,
            user_host="root",
        ),
        # SDK default: the CLI reaches the task's other agents through the SDK's peer_agents MCP tools.
        PEER_AGENTS_V1,
        enable(TRIGGERS_V1, description=(
            "Register a typed trigger script and decide the stakeholder reply per turn "
            "(step / env_trigger / conversational / all / any conditions -> say / end actions).")),
    ),
    lifespan=lifespan,
    workspace=str(WORKSPACE_DIR),
)
class GrokBuildAgent(DurableSessionRefs, AgentEnvAgent):
    """Bridges A2A tasks onto headless `grok` runs."""

    def __init__(self) -> None:
        self._turn_slots = asyncio.Semaphore(max_concurrent_turns())
        self._turn_locks: WeakValueDictionary[str, asyncio.Lock] = WeakValueDictionary()
        self._changelog: dict[str, Any] | None = None
        self._changelog_lock = asyncio.Lock()
        self._workspace = _WorkspaceBarrier()

    def _turn_lock(self, context_id: str) -> asyncio.Lock:
        return self._turn_locks.setdefault(context_id, asyncio.Lock())

    @staticmethod
    def _cli_settings(config: GrokBuildConfig) -> dict[str, Any]:
        """Temperature, model settings and memory for the CLI: the config's own fields, else what the task's
        model_params and the deploy's environment (GROK_BUILD_MEMORY_DIR, GROK_BUILD_MODEL_SETTINGS) give."""
        sampling = sampling_from_params(config.model_params)
        temperature = config.temperature if config.temperature is not None else sampling.pop("temperature", None)
        top_p = config.top_p if config.top_p is not None else sampling.pop("top_p", None)
        settings = {**env_model_settings(config.model), **(config.model_settings or {}),
                    **{k: v for k, v in sampling.items() if k not in ("temperature", "top_p")}}
        return {"temperature": temperature, "top_p": top_p, "model_settings": settings or None,
                "memory": config.memory, "memory_dir": config.memory_dir or env_memory_dir()}

    async def run(self, request: TaskRequest[GrokBuildConfig]) -> TaskResult:
        # The CLI's events, appended as it prints them, are the turn's trajectory: readable while it runs, and its
        # final record once it ends.
        request.trajectory.set_format(TRAJECTORY_FORMAT)
        prompt = "\n".join(part.text for part in request.parts if isinstance(part, TextPart) and part.text)
        context_id = request.context_id
        # The task's time runs from here, so a turn that waited for its context, a snapshot or a slot gets what's left.
        deadline = time.monotonic() + request.config.timeout_seconds
        async with self._workspace.shared(), self._turn_lock(context_id):
            # Read under the lock rather than from the request: a snapshot load that held it may have just bound this
            # context to an imported session. A first turn's id is bound before the CLI starts, so a cancel can't
            # lose it; the CLI creates the session under it.
            session_id = self.session_ref_for_context(context_id)
            if session_id is None:
                session_id = str(uuid.uuid4())
                self.set_session_ref_for_context(context_id, session_id)
            try:
                attachments = []
                for part in request.parts:
                    if isinstance(part, FilePart):
                        attachments.extend(await asyncio.to_thread(_materialize_and_render, part, request.task_id))
            except FilePartMaterializeError as exc:
                return TaskResult.failure("filepart_error", str(exc), error_type="infra_error")
            try:
                async with self._turn_slots:
                    remaining = round(deadline - time.monotonic())
                    if remaining <= 0:
                        return TaskResult.failure(
                            "timeout", f"the task's {request.config.timeout_seconds}s ran out before Grok Build "
                            "could start", error_type="infra_error")
                    result = await run_grok(
                        prompt=prompt,
                        context_id=context_id,
                        session_id=session_id,
                        model=request.config.model,
                        effort=request.config.effort,
                        mcp_servers=dict(request.mcp_servers),
                        system_prompt=request.config.system_prompt,
                        output_format=request.config.output_format,
                        timeout_s=remaining,
                        project_id=request.config.project_id,
                        task_id=request.config.task_id,
                        role=request.config.role,
                        attachment_paths=attachments,
                        builtin_tools=request.config.builtin_tools,
                        web_tools=request.config.web_tools,
                        event_callback=request.trajectory.append,
                        aux_callback=request.trajectory.aux if request.trajectory.builds_atif else None,
                        workspace=str(WORKSPACE_DIR),
                        max_turns=request.config.max_turns,
                        **self._cli_settings(request.config),
                    )
            except Exception:
                logger.exception("Grok Build invocation failed")
                return TaskResult.failure(
                    "grok_invocation_error", "Grok Build invocation failed", error_type="infra_error"
                )
            await self._capture_changelog()

        parts = [TextPart(text=result.response or result.error or "")]
        usage = result.usage or Usage(tool_call_count=result.tool_call_count)
        if result.error:
            details = {"error_type": "cli_error", "error_message": result.error[:ERROR_MESSAGE_LIMIT]}
            if result.error_code:
                details["error_code"] = result.error_code
            parts.append(DataPart(data=details))
            return (
                TaskResult.builder()
                .failed(result.error_code or "grok_cli_error", result.error[:ERROR_MESSAGE_LIMIT])
                .parts(parts)
                .session_ref(session_id)
                .usage(usage)
                .build()
            )
        response = TaskResult.builder().succeeded().parts(parts).session_ref(session_id).usage(usage)
        if request.config.output_format is not None:
            response.add_structured_output(result.structured_output)
        return response.build()

    @extension(SKILL_CONFIG_V1.add.inline)
    async def add_inline_skill(self, request: InlineSkillRequest) -> SkillAddResponse:
        return await install_skill(request, SKILLS_DIR)

    @extension(SKILL_CONFIG_V1.add.bundle)
    async def add_bundle_skill(self, request: BundleSkillRequest) -> SkillAddResponse:
        return await install_skill(request, SKILLS_DIR)

    @extension(ATTRIBUTION_PROBE_V1.probe)
    async def probe_attribution(self) -> AttributionProbeResponse:
        """The LiteLLM attribution the last CLI run sent with its model calls."""
        snapshot = get_last_attribution_snapshot()
        return AttributionProbeResponse(
            last_seen_attribution={
                key: value for key, value in snapshot.items() if key != "last_seen_at_utc" and isinstance(value, str)
            },
            last_seen_at_utc=snapshot.get("last_seen_at_utc"),
        )

    @extension(SNAPSHOT_V1.save)
    async def save_snapshot(self, request: ObjectSnapshotSaveRequest) -> dict[str, Any]:
        """The context's sessions, the whole of its GROK_HOME's sessions folder (each session's history and the
        CLI's index of them), as the trajectory object, and the workspace when asked for."""
        with tempfile.TemporaryDirectory(prefix="grok-snapshot-") as directory:
            sessions = Path(directory) / "sessions.tgz"
            workspace = Path(directory) / "workspace.tgz"
            async with self._workspace.exclusive(), self._turn_lock(request.context_id):
                # Read once no turn runs: a context's first turn, or a load into it, may be about to bind it.
                session_id = self.session_ref_for_context(request.context_id)
                root = context_home(request.context_id) / "sessions"
                if not session_id or not root.is_dir():
                    raise HTTPException(status_code=404, detail="No active session for context_id")
                # The context's memory rides in the same archive, beside the sessions' folders.
                home = context_home(request.context_id)
                memory = [name for name in MEMORY_STATE if (home / name).exists()]
                await asyncio.to_thread(
                    subprocess.run,
                    ["tar", "-czf", str(sessions), "-C", str(root), ".", *(a for n in memory for a in ("-C", str(home), n))],
                    check=True, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE,
                )
                if request.objects.workspace is not None:
                    await asyncio.to_thread(
                        subprocess.run,
                        ["tar", *_backup_exclusions(), "-czf", str(workspace), "-C", str(WORKSPACE_DIR), "."],
                        check=True, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE,
                    )
            objects = {"trajectory": (await upload(request.objects.trajectory, sessions)).model_dump(mode="json")}
            if request.objects.workspace is not None:
                objects["workspace"] = (await upload(request.objects.workspace, workspace)).model_dump(mode="json")
        return {"context_id": request.context_id, "objects": objects}

    @extension(SNAPSHOT_V1.load)
    async def load_snapshot(self, request: ObjectSnapshotLoadRequest) -> dict[str, Any]:
        target_context_id = request.target_context_id or uuid.uuid4().hex
        with tempfile.TemporaryDirectory(prefix="grok-restore-") as directory:
            archive = Path(directory) / "sessions.tgz"
            staged_sessions = Path(directory) / "sessions"
            staged_sessions.mkdir()
            await download(request.objects.trajectory, archive)
            await asyncio.to_thread(
                subprocess.run, ["tar", "-xzf", str(archive), "-C", str(staged_sessions)],
                check=True, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE,
            )
            # Memory comes out of the sessions' folder; an older snapshot has none.
            staged_memory = {name: staged_sessions / name for name in MEMORY_STATE if (staged_sessions / name).exists()}
            for name, path in staged_memory.items():
                path.rename(Path(directory) / f"memory-{name}")
            session_id = _latest_session(staged_sessions)
            if session_id is None:
                raise HTTPException(status_code=400, detail="The snapshot holds no Grok Build session")
            staged = None
            if request.objects.workspace is not None:
                workspace_archive = Path(directory) / "workspace.tgz"
                staged = Path(directory) / "workspace"
                staged.mkdir()
                await download(request.objects.workspace, workspace_archive)
                await asyncio.to_thread(
                    subprocess.run, ["tar", "-xzf", str(workspace_archive), "-C", str(staged)],
                    check=True, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE,
                )
            async with self._workspace.exclusive(), self._turn_lock(target_context_id):
                target = context_home(target_context_id) / "sessions"
                await asyncio.to_thread(shutil.rmtree, target, True)
                target.parent.mkdir(parents=True, exist_ok=True)
                await asyncio.to_thread(shutil.move, str(staged_sessions), str(target))
                # The target's memory is replaced by the snapshot's, or cleared when the snapshot (an older one, or a
                # context that ran without memory) has none: the restored context is the saved one.
                home = context_home(target_context_id)
                for name in MEMORY_STATE:
                    await asyncio.to_thread(shutil.rmtree, home / name, True)
                    (home / name).unlink(missing_ok=True)
                for name in staged_memory:
                    await asyncio.to_thread(shutil.move, str(Path(directory) / f"memory-{name}"), str(home / name))
                if staged is not None:
                    await asyncio.to_thread(_replace_workspace, staged)
                self.set_session_ref_for_context(target_context_id, session_id)
        return {"context_id": target_context_id}

    async def _capture_changelog(self) -> None:
        """One incremental tar of the changelog's roots, uploaded after each turn, with the roots removed since the
        last; the baseline advances only once the upload succeeds, so a failed capture's changes, and its removals, go
        with the next."""
        async with self._changelog_lock:
            config = self._changelog
            if config is None:
                return
            roots = [root for root in config["roots"] if Path(root).exists()]
            removed = [root for root in config["present"] if root not in roots]
            if not roots and not removed:
                return
            sequence = config["sequence"]
            _CHANGELOG_DIR.mkdir(parents=True, exist_ok=True)
            archive = _CHANGELOG_DIR / f"{sequence:06d}.tgz"
            pending_snar = _CHANGELOG_DIR / "pending.snar"
            record = _CHANGELOG_META_DIR / f"{sequence:06d}"
            try:
                await asyncio.to_thread(shutil.rmtree, record, True)
                record.mkdir(parents=True)
                (record / _META_NAME).write_text(json.dumps({"sequence": sequence, "removed": removed}))
                await asyncio.to_thread(shutil.copyfile, _CHANGELOG_SNAR, pending_snar)
                await asyncio.to_thread(
                    subprocess.run,
                    ["tar", "--ignore-failed-read", f"--listed-incremental={pending_snar}",
                     *_changelog_backup_exclusions(),
                     f"--exclude={_CHANGELOG_DIR}", "-czf", str(archive), *roots, str(record)],
                    check=True, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, env=_real_time_env(),
                )
                await config["uploader"].upload(f"{sequence:06d}.tgz", archive)
                pending_snar.replace(_CHANGELOG_SNAR)
                config["present"] = roots
                config["sequence"] += 1
            except Exception:
                logger.exception("Grok Build changelog capture failed")
            finally:
                archive.unlink(missing_ok=True)
                pending_snar.unlink(missing_ok=True)
                await asyncio.to_thread(shutil.rmtree, record, True)


class GrokBuildChangelogAgent(GrokBuildAgent):
    """With snapshot/v1's changelog, which needs GNU tar's incremental archives. The CLI has no hook this agent runs
    after each tool call, so an increment is a completed turn's changes; conversation state lives outside the captured
    roots, so apply restores files only."""

    @extension(SNAPSHOT_V1.changelog.enable)
    async def enable_changelog(self, request: NamespaceChangelogEnableRequest) -> dict[str, Any]:
        roots = request.roots or [str(WORKSPACE_DIR)]
        async with self._workspace.exclusive(), self._changelog_lock:
            await asyncio.to_thread(_baseline_changelog, roots)
            self._changelog = {"roots": roots, "sequence": 0, "present": [root for root in roots if Path(root).exists()],
                               "uploader": NamespaceUploader(request.write_namespace)}
        return {"roots": roots}

    @extension(SNAPSHOT_V1.changelog.apply)
    async def apply_changelog(self, request: ObjectChangelogApplyRequest) -> dict[str, Any]:
        async with self._workspace.exclusive():
            with tempfile.TemporaryDirectory(prefix="grok-changelog-apply-") as directory:
                for increment in request.increments:
                    archive = Path(directory) / f"{increment.sequence:06d}.tgz"
                    await download(increment.object, archive)
                    await asyncio.to_thread(_apply_increment, archive, increment.sequence)
        return {"count": len(request.increments), "context_id": request.target_context_id}


def _latest_session(sessions: Path) -> str | None:
    """The session a restored sessions folder resumes: its most recently written one."""
    found = [path for path in sessions.glob("*/*") if path.is_dir() and (path / "chat_history.jsonl").exists()]
    return max(found, key=lambda path: (path / "chat_history.jsonl").stat().st_mtime).name if found else None


def _replace_workspace(staged: Path) -> None:
    WORKSPACE_DIR.mkdir(parents=True, exist_ok=True)
    backup = Path(tempfile.mkdtemp(prefix=".grok-backup-", dir=WORKSPACE_DIR))
    saved = backup / "saved"
    saved.mkdir()
    committed = False
    try:
        try:
            for child in WORKSPACE_DIR.iterdir():
                if child != backup:
                    child.rename(saved / child.name)
        except Exception:
            for child in saved.iterdir():
                child.rename(WORKSPACE_DIR / child.name)
            raise
        try:
            for child in staged.iterdir():
                shutil.move(str(child), str(WORKSPACE_DIR / child.name))
            committed = True
        except Exception:
            for child in WORKSPACE_DIR.iterdir():
                if child == backup:
                    continue
                if child.is_dir() and not child.is_symlink():
                    shutil.rmtree(child)
                else:
                    child.unlink()
            for child in saved.iterdir():
                child.rename(WORKSPACE_DIR / child.name)
            raise
    finally:
        if committed:
            try:
                shutil.rmtree(backup)
            except OSError:
                logger.warning("Could not remove snapshot backup %s", backup, exc_info=True)
        elif not any(saved.iterdir()):
            saved.rmdir()
            backup.rmdir()


def _apply_increment(archive: Path, sequence: int) -> None:
    """Extract an increment over /, all but its record, then remove the roots its record names."""
    listing = subprocess.run(["tar", "--incremental", "-tzf", str(archive)], check=True, stdout=subprocess.PIPE,
                             stderr=subprocess.PIPE).stdout.decode(errors="replace").splitlines()
    records = [member for member in listing if _META_MEMBER.search(member)]
    # The record's directory is the capture's, not part of the layer it restores.
    excluded = {member.rsplit("/", 1)[0] for member in records}
    subprocess.run(
        ["tar", "--incremental", "--no-wildcards", *(f"--exclude={member}" for member in sorted(excluded)),
         "-xzf", str(archive), "-C", "/"],
        check=True, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE,
    )
    for member in records:
        record = subprocess.run(["tar", "-xzOf", str(archive), member], check=True, stdout=subprocess.PIPE,
                                stderr=subprocess.PIPE).stdout
        try:
            removed = json.loads(record).get("removed")
        except (ValueError, AttributeError):
            logger.warning(f"changelog increment {sequence:06d}: unreadable record {member}")
            continue
        for path in removed if isinstance(removed, list) else []:
            if not _removable(path):
                logger.warning(f"changelog increment {sequence:06d}: not removing {path!r}")
                continue
            if os.path.isdir(path) and not os.path.islink(path):
                shutil.rmtree(path)
            else:
                os.unlink(path)
            logger.info(f"changelog increment {sequence:06d}: removed root {path}")


def _removable(path: object) -> bool:
    """Whether a removed root a record names may be removed on replay: an absolute, normalized path that exists and
    isn't / or a top-level system directory."""
    return (isinstance(path, str) and os.path.isabs(path) and os.path.normpath(path) == path
            and path not in _SYSTEM_DIRS and os.path.lexists(path))


def _baseline_changelog(roots: list[str]) -> None:
    _CHANGELOG_DIR.mkdir(parents=True, exist_ok=True)
    _CHANGELOG_SNAR.unlink(missing_ok=True)
    present = [root for root in roots if Path(root).exists()]
    subprocess.run(
        ["tar", "--ignore-failed-read", f"--listed-incremental={_CHANGELOG_SNAR}",
         *_changelog_backup_exclusions(),
         "-cf", "/dev/null", *present],
        check=True, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, env=_real_time_env(),
    )


def _real_time_env() -> dict[str, str]:
    """This server's environment for the changelog's tar, which keeps the time it starts at as the next capture's
    baseline and archives only the files changed since, by their real mtimes, so it runs on real time: the server
    does, but libfaketime took the marker out of the server's environment, so what it starts doesn't."""
    return {**os.environ, "AGENTENV_REAL_TIME": "1"}


def gnu_tar() -> bool:
    """Whether this host's tar is GNU tar, which the changelog's incremental archives need."""
    try:
        version = subprocess.run(["tar", "--version"], capture_output=True, text=True,
                                 timeout=_TAR_VERSION_TIMEOUT_S).stdout
    except (OSError, subprocess.SubprocessError):
        return False
    return "GNU tar" in version


def agent_for_this_host() -> GrokBuildAgent:
    """The agent, with the changelog where this host's tar can make its archives."""
    return GrokBuildChangelogAgent() if gnu_tar() else GrokBuildAgent()


def build_app(agent: GrokBuildAgent) -> Starlette:
    """The agent's Starlette app, answering errors with FastAPI's `{"detail": ...}` bodies."""
    return json_error_bodies(agent.create_app())


app = build_app(agent_for_this_host())
# agent-env's install/v1 deploys find the install parameters by importing this name from the image.
AGENT_CARD = app.state.agentenv_a2a.card
