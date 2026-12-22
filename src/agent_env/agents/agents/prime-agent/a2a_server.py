"""A2A agent wrapping Prime Intellect's Prime Agent CLI.

Built on agentenv-protocol's `AgentEnvAgent`: the framework serves the Agent Card, the A2A task lifecycle and the
SDK-owned extensions (agent-config, mcp-config, skill listing, task trajectories, peer agents, triggers). Each turn is one
headless `prime-agent --mode json` run, whose events are appended to the framework's trajectory log as the CLI prints
them. A context's first turn starts a session, whose id the CLI prints first and the context is bound to at once; later
turns resume it.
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
import socket
import subprocess
import tempfile
import threading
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

from prime_agent_atif import PrimeAgentAtif
from prime_bridge import (
    ERROR_MESSAGE_LIMIT,
    IMAGE_SUFFIXES,
    LEVELS,
    WORKSPACE_DIR as _WORKSPACE,
    PrimeTools,
    agent_dir,
    get_last_attribution_snapshot,
    kill_running_clis,
    run_prime,
    validate_output_format,
)
from prime_kit import DurableSessionRefs, install_skill, json_error_bodies

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# The skills folder the CLI scans beside its agent dir's, which is the context's own.
SKILLS_DIR = Path.home() / ".agents" / "skills"
WORKSPACE_DIR = Path(_WORKSPACE)
INPUTS_DIR = WORKSPACE_DIR / "inputs"
# One per port, since agents installed on one host listen on their own.
_CHANGELOG_DIR = Path(tempfile.gettempdir()) / f"prime-changelog-{os.environ.get('A2A_PORT') or 'default'}"
_CHANGELOG_SNAR = _CHANGELOG_DIR / "state.snar"
# Each increment's record of the roots it saw removed, in a directory of its own beside the changelog, which captures
# exclude, and outside its roots: tar dumps a directory it hasn't seen whole, so the record goes in however soon after
# the last capture it is written.
_META_DIR_SUFFIX = ".changelog-meta"
_META_NAME = "prime-changelog-meta.json"
_CHANGELOG_META_DIR = _CHANGELOG_DIR.parent / f"{_CHANGELOG_DIR.name}{_META_DIR_SUFFIX}"
# A record in an increment: _META_NAME in a sequence's directory under a directory named with _META_DIR_SUFFIX,
# wherever the capturing agent kept it; a file of that name anywhere else is a file of the layer.
_META_MEMBER = re.compile(rf"(?:^|/)[^/]+{re.escape(_META_DIR_SUFFIX)}/\d+/{re.escape(_META_NAME)}\Z")
# Never removed on replay, whatever an increment's record says.
_SYSTEM_DIRS = frozenset({"/", "/bin", "/boot", "/dev", "/etc", "/home", "/lib", "/lib32", "/lib64", "/libx32",
                          "/media", "/mnt", "/opt", "/proc", "/root", "/run", "/sbin", "/srv", "/sys", "/tmp", "/usr",
                          "/var"})
# What a snapshot of a context's agent dir leaves out: what each turn writes again, and the CLI's leases on its sessions,
# which name processes of this host.
_NOT_SNAPSHOTTED = ("models.json", "settings.json", "session-leases")
_TAR_VERSION_TIMEOUT_S = 10
_FILE_DOWNLOAD_TIMEOUT_S = 60
# The least a download's connect and headers get when the task's time is nearly out.
_MIN_READ_TIMEOUT_S = 0.1
_PDF_RENDER_TIMEOUT_S = 60
# The least time a PDF's rendering gets when the task's time is nearly out.
_PDF_RENDER_MIN_TIMEOUT_S = 1
_PDF_RENDER_DPI = 150
_SAFE_NAME_RE = re.compile(r"[^A-Za-z0-9._-]")
# A FilePart URI may be presigned, so its userinfo and query are credentials: httpx's log of a download names its origin.
_LOGGED_URL_RE = re.compile(r"(?i)\b(?P<scheme>https?)://(?:[^/?#@\s]*@)?(?P<host>[^/?#\s]+)\S*")
_REDACT_LOGGED_URLS: ContextVar[bool] = ContextVar("prime_agent_filepart_download", default=False)
# The versioned format of the `prime-agent --mode json` events this agent appends to its trajectory.
TRAJECTORY_FORMAT = "prime-agent-json/1"
# An image's suffix by its type, the bridge's, so an unnamed image gets the name it goes to the model as an image by.
_IMAGE_EXTENSIONS = {media_type: suffix for suffix, media_type in IMAGE_SUFFIXES.items() if suffix != ".jpeg"}


def _backup_exclusions() -> list[str]:
    if not WORKSPACE_DIR.exists():
        return []
    return [
        f"--exclude=./{path.name}"
        for path in WORKSPACE_DIR.iterdir()
        if path.is_dir()
        and path.name.startswith(".prime-backup-")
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


class PrimeAgentConfig(AgentConfig):
    model: str | None = None
    # The CLI's thinking level (``--thinking``), ``none`` for ``off``; None leaves the CLI's default, medium, which a
    # model runs at its nearest supported level (high, for INTELLECT-4).
    effort: str | None = None
    # The window the model runs in, and the output tokens it may write a request; unset, INTELLECT-4 runs with its
    # catalog's own (prime_bridge.model_entry).
    context_window: int | None = Field(default=None, gt=0)
    max_output_tokens: int | None = Field(default=None, gt=0)
    system_prompt: str | None = None
    output_format: dict[str, Any] | None = None
    project_id: str | None = None
    task_id: str | None = None
    timeout_seconds: int = Field(default=1800, gt=0)
    max_turns: int | None = Field(default=None, gt=0)
    # Which of the CLI's bundled skills it may use. python_repl, its one native tool, and the MCP servers agent-env gives
    # it stay with any selection.
    builtin_tools: PrimeTools | None = None
    # False: the CLI's bundled web search is off whatever builtin_tools selects.
    web_tools: bool = True

    @field_validator("effort")
    @classmethod
    def check_effort(cls, value: str | None) -> str | None:
        if value is not None and value not in ("none", *LEVELS):
            raise ValueError(f"effort is one of none, {', '.join(LEVELS)}")
        return value

    @field_validator("output_format")
    @classmethod
    def check_output_format(cls, value: dict[str, Any] | None) -> dict[str, Any] | None:
        if value is not None:
            validate_output_format(value)
        return value


class FilePartMaterializeError(Exception):
    """A supplied file cannot be passed to Prime Agent."""


class _OutOfTime(Exception):
    """The task's time ran out while a supplied file was being written; what was written of it is removed."""


def _safe_name(candidate: str | None, fallback_ext: str = "") -> str:
    if candidate:
        candidate = _SAFE_NAME_RE.sub("_", Path(candidate).name)
    return candidate or f"{uuid.uuid4().hex}{fallback_ext}"


def _download_uri_to(uri: str, target: Path, deadline: float) -> None:
    """Streams ``uri`` to ``target``, stopping at ``deadline`` (``time.monotonic()``). httpx's timeout bounds each read,
    not the whole download, so a _Cutoff ends any read still pending at the deadline, the response's headers included."""
    parsed = urlparse(uri)
    if parsed.scheme not in ("http", "https"):
        raise FilePartMaterializeError(f"unsupported file URI scheme {parsed.scheme!r}")
    left = max(deadline - time.monotonic(), _MIN_READ_TIMEOUT_S)
    try:
        with _redacting_logged_urls(), _Cutoff(deadline) as cutoff, \
                httpx.Client(timeout=min(_FILE_DOWNLOAD_TIMEOUT_S, left), follow_redirects=True) as client, \
                client.stream("GET", uri, extensions={"trace": cutoff.trace}) as response:
            response.raise_for_status()
            with target.open("wb") as out:
                for chunk in response.iter_bytes():
                    if time.monotonic() > deadline:
                        raise _OutOfTime
                    out.write(chunk)
    except _OutOfTime:
        target.unlink(missing_ok=True)
        raise
    except Exception as exc:  # a read cut at the deadline surfaces as whatever the closed connection raises
        target.unlink(missing_ok=True)
        if time.monotonic() > deadline:
            raise _OutOfTime from exc
        if isinstance(exc, httpx.HTTPError):
            raise FilePartMaterializeError("HTTP file download failed") from exc
        raise


class _Cutoff:
    """Shuts down every connection a download opens once ``deadline`` (``time.monotonic()``) passes, which wakes a read
    blocked on it where closing it wouldn't. Connections join through httpcore's trace hook as they connect, so the timer
    runs from before the request: headers trickled in under the read timeout are cut too, and so is a redirect's hop.
    A TLS connection joins again with its TLS socket, which takes over the TCP one's descriptor and detaches it."""

    def __init__(self, deadline: float) -> None:
        self._lock = threading.Lock()
        self._socks: list[socket.socket] = []
        self._expired = False
        self._timer = threading.Timer(max(deadline - time.monotonic(), 0), self._expire)

    def __enter__(self) -> _Cutoff:
        self._timer.start()
        return self

    def __exit__(self, *exc_info: object) -> None:
        self._timer.cancel()

    def trace(self, event: str, info: Mapping[str, Any]) -> None:
        stream = info.get("return_value") if event.endswith((".connect_tcp.complete", ".start_tls.complete")) else None
        sock = stream.get_extra_info("socket") if stream is not None else None
        if sock is None:
            return
        with self._lock:
            self._socks.append(sock)
            expired = self._expired
        if expired:  # it connected just as the time ran out
            _shut_down(sock)

    def _expire(self) -> None:
        with self._lock:
            self._expired = True
            socks = list(self._socks)
        for sock in socks:
            _shut_down(sock)


def _shut_down(sock: socket.socket) -> None:
    try:
        # The plain socket's shutdown even for a TLS socket, whose own would also drop its TLS state under the reader.
        socket.socket.shutdown(sock, socket.SHUT_RDWR)
    except OSError:
        pass  # already closed or detached: the download ended on its own, or TLS took the descriptor over


def _materialize_and_render(part: FilePart, task_id: str, deadline: float) -> list[str]:
    """The paths a supplied file reaches the CLI as: an image as itself, which goes to a model that reads images as an
    image, a PDF as its pages' images, and anything else as the file, which the prompt names for the model to read.
    Its download and rendering stop by ``deadline`` (``time.monotonic()``), raising _OutOfTime."""
    directory = INPUTS_DIR / task_id
    directory.mkdir(parents=True, exist_ok=True)
    # The declared type names the file's extension where its name gives none, so an image goes as an image.
    media_type = (part.mime_type or "").split(";")[0].strip().lower()
    extension = _IMAGE_EXTENSIONS.get(media_type) or mimetypes.guess_extension(media_type) or ""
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
        _download_uri_to(part.uri, target, deadline)
    if (part.mime_type or "").lower() != "application/pdf" and target.suffix.lower() != ".pdf":
        return [str(target)]
    prefix = str(target.with_suffix("")) + "_page"
    try:
        subprocess.run(
            ["pdftoppm", "-png", "-r", str(_PDF_RENDER_DPI), str(target), prefix],
            check=True, capture_output=True,
            timeout=min(_PDF_RENDER_TIMEOUT_S, max(deadline - time.monotonic(), _PDF_RENDER_MIN_TIMEOUT_S)),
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
            logger.info(f"Killed {stopped} prime-agent CLI(s) still running a turn as the agent shut down")


# install.sh, from the build context install_agent unpacks, brings the Prime Agent CLI, its kernel's Python and a Python
# of the agent's own; the endpoint reaches it as environment, never as arguments.
_UNPACK = "mkdir -p {work_dir}/agent && tar -xzf {agent_ctx_tar} -C {work_dir}/agent"
_ENDPOINT = ("LITELLM_API_KEY={litellm_api_key} LITELLM_BASE_URL={litellm_base_url} "
             "LITELLM_EXTRA_HEADERS={litellm_extra_headers} AGENT_TRUST_ENV={trust_env} ")
_ENDPOINT_PARAMS = ["litellm_api_key", "litellm_base_url", "litellm_extra_headers", "trust_env"]
_INSTALL_COMMANDS = [_UNPACK, _ENDPOINT + "bash {work_dir}/agent/install.sh container {container} {a2a_port}"]
_HOST_WORKDIR = "/app"
_INSTALL_COMMANDS_HOST = [_UNPACK, _ENDPOINT + f"bash {{work_dir}}/agent/install.sh host {{agent_name}} {{a2a_port}} {_HOST_WORKDIR}"]


# A `prime-agent` run, the CLI and its Python kernel with the bundled skills pre-imported, stays under this, a subagent
# running in it with a kernel of its own; the server, its bridge and the OS need about 1 GB more. Turns past the cap wait
# rather than have the kernel kill one.
TURN_MEMORY_MB, RESERVED_MEMORY_MB = 900, 1024


def max_concurrent_turns(environ: Mapping[str, str] = os.environ) -> int:
    """How many `prime-agent` runs may run at once: PRIME_AGENT_MAX_CONCURRENT_TURNS, else as many as memory fits."""
    if configured := environ.get("PRIME_AGENT_MAX_CONCURRENT_TURNS"):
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
        name="Prime Agent",
        description="A2A-compliant wrapper around Prime Intellect's Prime Agent CLI.",
        version="1.0.0",
        input_modes=("text", "image/png", "image/jpeg", "image/gif", "image/webp", "application/pdf"),
        output_modes=("text",),
        skills=(AgentSkill(
            id="prime-agent", name="prime-agent",
            description=("Runs Prime Intellect's Prime Agent CLI, which works through a persistent Python REPL (shell, "
                         "file edits, search, subagents)."),
            tags=["coding", "agent"],
        ),),
    ),
    config=PrimeAgentConfig,
    extensions=(
        MCP_CONFIG_V1,
        enable(TRAJECTORY_V1, live=True, native=TRAJECTORY_FORMAT, atif=PrimeAgentAtif),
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
class PrimeAgent(DurableSessionRefs, AgentEnvAgent):
    """Bridges A2A tasks onto `prime-agent --mode json` runs."""

    def __init__(self) -> None:
        self._turn_slots = asyncio.Semaphore(max_concurrent_turns())
        self._turn_locks: WeakValueDictionary[str, asyncio.Lock] = WeakValueDictionary()
        self._changelog: dict[str, Any] | None = None
        self._changelog_lock = asyncio.Lock()
        self._workspace = _WorkspaceBarrier()

    def _turn_lock(self, context_id: str) -> asyncio.Lock:
        return self._turn_locks.setdefault(context_id, asyncio.Lock())

    async def run(self, request: TaskRequest[PrimeAgentConfig]) -> TaskResult:
        # The CLI's events, appended as it prints them, are the turn's trajectory: readable while it runs, and its
        # final record once it ends.
        request.trajectory.set_format(TRAJECTORY_FORMAT)
        prompt = "\n".join(part.text for part in request.parts if isinstance(part, TextPart) and part.text)
        context_id = request.context_id
        # The task's time runs from here, so a turn that waited for its context, a snapshot or a slot gets what's left.
        # Those waits are bounded by it too; once the CLI starts, run_prime enforces what's left itself.
        loop = asyncio.get_running_loop()
        deadline = loop.time() + request.config.timeout_seconds
        not_started = TaskResult.failure(
            "timeout", f"the task's {request.config.timeout_seconds}s ran out before Prime Agent could start",
            error_type="infra_error")
        try:
            async with asyncio.timeout_at(deadline) as waiting:
                async with self._workspace.shared(), self._turn_lock(context_id):
                    # Read under the lock rather than from the request: a snapshot load that held it may have just bound
                    # this context to an imported session. A new session's id is bound as soon as the CLI prints it, so
                    # a cancel after that can't lose it.
                    session_id = self.session_ref_for_context(context_id)
                    # Attachments are written in a worker thread a cancel wouldn't stop, so rather than be cancelled it
                    # stops itself at the deadline, and finishes before the workspace is let go.
                    waiting.reschedule(None)
                    files_deadline = time.monotonic() + (deadline - loop.time())
                    try:
                        attachments = []
                        for part in request.parts:
                            if isinstance(part, FilePart):
                                attachments.extend(await asyncio.to_thread(
                                    _materialize_and_render, part, request.task_id, files_deadline))
                    except _OutOfTime:
                        return not_started
                    except FilePartMaterializeError as exc:
                        return TaskResult.failure("filepart_error", str(exc), error_type="infra_error")
                    waiting.reschedule(deadline)
                    try:
                        async with self._turn_slots:
                            waiting.reschedule(None)
                            remaining = round(deadline - loop.time())
                            if remaining <= 0:
                                return not_started
                            result = await run_prime(
                                prompt,
                                context_id,
                                session_id=session_id,
                                on_session=lambda session: self.set_session_ref_for_context(context_id, session),
                                model=request.config.model,
                                effort=request.config.effort,
                                context_window=request.config.context_window,
                                max_output_tokens=request.config.max_output_tokens,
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
                            )
                    except Exception:
                        logger.exception("Prime Agent invocation failed")
                        return TaskResult.failure(
                            "prime_agent_invocation_error", "Prime Agent invocation failed", error_type="infra_error"
                        )
                    await self._capture_changelog()
        except TimeoutError:
            if not waiting.expired():
                raise
            return not_started

        session_id = result.session_id or session_id
        parts = [TextPart(text=result.response or result.error or "")]
        usage = result.usage or Usage(tool_call_count=result.tool_call_count)
        if result.error:
            details = {"error_type": "cli_error", "error_message": result.error[:ERROR_MESSAGE_LIMIT]}
            if result.error_code:
                details["error_code"] = result.error_code
            parts.append(DataPart(data=details))
            return (
                TaskResult.builder()
                .failed(result.error_code or "prime_agent_cli_error", result.error[:ERROR_MESSAGE_LIMIT])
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
        """The context's agent dir, its sessions and every subagent's, as the trajectory object, but for what each turn
        writes again (models.json, settings.json) and the CLI's leases on its sessions; and the workspace when asked
        for."""
        with tempfile.TemporaryDirectory(prefix="prime-snapshot-") as directory:
            sessions = Path(directory) / "sessions.tgz"
            workspace = Path(directory) / "workspace.tgz"
            async with self._workspace.exclusive(), self._turn_lock(request.context_id):
                # Read once no turn runs: a context's first turn, or a load into it, may be about to bind it.
                session_id = self.session_ref_for_context(request.context_id)
                root = agent_dir(request.context_id)
                if not session_id or not root.is_dir():
                    raise HTTPException(status_code=404, detail="No active session for context_id")
                await asyncio.to_thread(
                    subprocess.run, ["tar", *(f"--exclude=./{name}" for name in _NOT_SNAPSHOTTED), "-czf",
                                     str(sessions), "-C", str(root), "."],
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
        with tempfile.TemporaryDirectory(prefix="prime-restore-") as directory:
            archive = Path(directory) / "sessions.tgz"
            staged_sessions = Path(directory) / "sessions"
            staged_sessions.mkdir()
            await download(request.objects.trajectory, archive)
            await asyncio.to_thread(
                subprocess.run, ["tar", "-xzf", str(archive), "-C", str(staged_sessions)],
                check=True, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE,
            )
            session_id = _latest_session(staged_sessions)
            if session_id is None:
                raise HTTPException(status_code=400, detail="The snapshot holds no Prime Agent session")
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
                target = agent_dir(target_context_id)
                await asyncio.to_thread(shutil.rmtree, target, True)
                target.parent.mkdir(parents=True, exist_ok=True)
                await asyncio.to_thread(shutil.move, str(staged_sessions), str(target))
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
                logger.exception("Prime Agent changelog capture failed")
            finally:
                archive.unlink(missing_ok=True)
                pending_snar.unlink(missing_ok=True)
                await asyncio.to_thread(shutil.rmtree, record, True)


class PrimeAgentChangelogAgent(PrimeAgent):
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
            with tempfile.TemporaryDirectory(prefix="prime-changelog-apply-") as directory:
                for increment in request.increments:
                    archive = Path(directory) / f"{increment.sequence:06d}.tgz"
                    await download(increment.object, archive)
                    await asyncio.to_thread(_apply_increment, archive, increment.sequence)
        return {"count": len(request.increments), "context_id": request.target_context_id}


def _latest_session(folder: Path) -> str | None:
    """The session a restored agent dir resumes: the one whose log was written last, by its name, ``<id>.jsonl``."""
    found = list(folder.glob("sessions/*.jsonl"))
    return max(found, key=lambda path: path.stat().st_mtime).stem if found else None


def _replace_workspace(staged: Path) -> None:
    WORKSPACE_DIR.mkdir(parents=True, exist_ok=True)
    backup = Path(tempfile.mkdtemp(prefix=".prime-backup-", dir=WORKSPACE_DIR))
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


def agent_for_this_host() -> PrimeAgent:
    """The agent, with the changelog where this host's tar can make its archives."""
    return PrimeAgentChangelogAgent() if gnu_tar() else PrimeAgent()


def build_app(agent: PrimeAgent) -> Starlette:
    """The agent's Starlette app, answering errors with FastAPI's `{"detail": ...}` bodies."""
    return json_error_bodies(agent.create_app())


app = build_app(agent_for_this_host())
# agent-env's install/v1 deploys find the install parameters by importing this name from the image.
AGENT_CARD = app.state.agentenv_a2a.card
