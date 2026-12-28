"""Modal sandbox provider — runs agent containers as Modal sandboxes."""

from __future__ import annotations

import asyncio
import base64
import collections
import contextlib
import enum
import functools
import hashlib
import logging
import os
import re
import shlex
from typing import TYPE_CHECKING, AsyncIterator, ClassVar, Optional

import httpx
import modal

from agent_env.attribution import PIPELINE_STEP_KEY, RUN_ID_KEY, Attribution
from agent_env.config import get_config
from agent_env.providers.sandbox_providers.images import asked
from agent_env.providers.sandbox_providers.sandbox import NetworkMode, NetworkPolicy, RanImage, Sandbox
from agent_env.providers.sandbox_providers.sandbox_provider import (
    SANDBOX_MODE_CONTAINER,
    Accepts,
    SandboxProvider,
    apply_default_attribution,
)
from agent_env.providers.sandbox_providers.modal_image_build import context_image, fmt_exc

if TYPE_CHECKING:
    from agent_env.artifact.artifacts.docker_image import DockerImageArtifact
    from agent_env.providers.sandbox_providers.modal_vm_sandbox import ModalVmSandbox

logger = logging.getLogger(__name__)

DEFAULT_APP_NAME = "agent-env"
# Lets a dedicated service (e.g. the sandbox proxy service) attribute its Modal apps under its own
# base name instead of the shared default. Resolved per-construction, so it's read
# from the env at deploy time, not import time.
MODAL_APP_NAME_ENV_VAR = "AGENT_ENV_MODAL_APP_NAME"

# An env whose container env sets this to "1" gets a Modal OIDC identity token (MODAL_IDENTITY_TOKEN, refreshed in the
# file at MODAL_IDENTITY_TOKEN_FILE), which it exchanges for short-lived cloud credentials (an AWS role trusting
# oidc.modal.com, for instance) instead of holding long-lived keys. Only a provider configured with
# oidc_identity_token = true issues one: cloud roles trust a token by its workspace, so tokens are issued only from a
# provider whose workspace is reserved for the envs those roles serve. Sandboxes get no token unless they ask for one.
OIDC_IDENTITY_TOKEN_ENV_VAR = "AGENT_ENV_OIDC_IDENTITY_TOKEN"

# Public: out-of-tree Modal providers (a GPU one, for instance) import it too.
ECR_READER_SECRET_KEYS = ["AWS_ACCESS_KEY_ID", "AWS_SECRET_ACCESS_KEY", "AWS_REGION"]

_MODAL_TAG_MAX_LEN = 63
_MODAL_TAG_KEY = re.compile(r"[a-zA-Z0-9._-]{1,63}")


def _resolve_app_base_name(app_name: Optional[str]) -> str:
    return app_name or os.getenv(MODAL_APP_NAME_ENV_VAR) or DEFAULT_APP_NAME

_I6PN_RESOLVE_CMD = "getent ahostsv6 i6pn.modal.local 2>/dev/null | awk 'NR==1 {print $1}'"
# 8 MB chunks of raw bytes — base64 inflates to ~10.7 MB, comfortably under
# Modal's TASK_COMMAND_ROUTER_MAX_BUFFER_SIZE (16 MB) per write. Keep non-final
# chunks divisible by 3 so concatenated base64 has padding only at EOF (mid-stream
# '=' would make `base64 -d` truncate the file).
_STDIN_CHUNK_BYTES = 8 * 1024 * 1024 - ((8 * 1024 * 1024) % 3)
# How long a cancelled create waits for its request to Modal to end, a few seconds as a rule; past it the cancel goes
# on, and the sandbox the request creates is terminated when it ends.
_CANCELLED_CREATE_WAIT_SECONDS = 30
# Terminations started after their create's cancel had gone on, kept so they run to their end.
_LATE_TERMINATIONS: set[asyncio.Task] = set()
# How long reading what an ended sandbox's process wrote may take, and how many of the last lines of each of its
# streams it keeps.
_OUTPUT_READ_SECONDS, _OUTPUT_KEPT_LINES = 15, 1000
_LINE_BREAK = re.compile(r"\r\n|\r|\n")


async def _terminate_created(sb: modal.Sandbox) -> None:
    """Terminate ``sb``, which a cancelled create made. A failure is logged, naming it, since it runs until its
    timeout."""
    try:
        await sb.terminate.aio()
    except Exception as e:
        logger.warning(f"Could not terminate Modal sandbox {sb.object_id}, whose create was cancelled; it runs until "
                       f"its timeout: {fmt_exc(e)}")


def _terminate_when_created(creating: asyncio.Future, *, call_context: str) -> None:
    """Terminate the sandbox a create that outlasted its cancel's wait made, if it made one. A create cancelled before
    it ended, as a process that exits cancels it, may have made one all the same, which runs until its timeout, so a
    warning names the call."""
    if creating.cancelled():
        logger.warning(f"A cancelled Modal sandbox create was stopped before Modal answered; a sandbox Modal made for "
                       f"it runs until its timeout: {call_context}")
        return
    if creating.exception() is not None:
        return
    task = creating.get_loop().create_task(_terminate_created(creating.result()))
    _LATE_TERMINATIONS.add(task)
    task.add_done_callback(_LATE_TERMINATIONS.discard)


def _tunnel_url(t) -> str:
    return f"https://{t.host}" + (f":{t.port}" if t.port != 443 else "")


#: The Modal sandbox tag that marks a VM as a shared box, several tasks' slots on one VM; its value is the box's id.
SHARED_BOX_TAG = "agent_env_shared_box"
SHARED_BOX_TAG_READ_FAILED_EVENT = "agent_env.modal_shared_box_tag_read_failed"
#: The Modal sandbox tag every shared box carries with the value SHARED_BOX_MARK, so ``list_shared_boxes`` can ask Modal
#: for shared boxes alone: Modal filters sandboxes by a tag's exact value, and SHARED_BOX_TAG's differs per box.
SHARED_BOX_MARK_TAG = "agent_env_is_shared_box"
SHARED_BOX_MARK = "true"
#: The Modal sandbox tag that says a shared box's walls between its slots passed their self-test; its value is the
#: WALLS_VERSION they passed. Only ``modal_vm_sandbox._mark_walls_verified`` writes it.
WALLS_TAG = "agent_env_walls"
WALLS_VERSION = "walls-v1"
_TAG_READ_ATTEMPTS, _TAG_READ_BACKOFF_SECONDS = 3, 1.0
#: Set to 1 on every process that creates a shared box or may terminate or reattach to one. Unset, no shared box can
#: be created and no handle reads its tags to ask whether it is one, so a terminate is unconditional as it was before
#: shared boxes, and a Modal tag-API failure can't stop an ordinary sandbox from ending. Every process of a deployment
#: must have it set before any of them creates a shared box, or one without it could end a box's every slot.
SHARED_BOXES_ENV = "AGENT_ENV_SHARED_BOXES"


def shared_boxes_enabled() -> bool:
    return os.environ.get(SHARED_BOXES_ENV, "").strip().lower() in {"1", "true", "yes"}


class _Unread(enum.Enum):
    UNREAD = "unread"


#: A handle's ``shared_box_id`` before its tags are read: one this process reattached to by id.
UNREAD = _Unread.UNREAD
SharedBox = Optional[str] | _Unread


class SharedBoxTerminateRefused(Exception):
    """A terminate that would have ended a shared box, or a ``terminate_shared_box`` naming a box the sandbox isn't;
    the sandbox was left running."""

    def __init__(self, sandbox_id: str, box_id: Optional[str], ending_box: Optional[str] = None):
        self.sandbox_id, self.box_id = sandbox_id, box_id
        if ending_box is None:
            why = f"is shared box {box_id!r}, which only terminate_shared_box ends"
        else:
            why = f"is {f'shared box {box_id!r}' if box_id else 'no shared box'}, not shared box {ending_box!r}"
        super().__init__(f"Modal sandbox {sandbox_id} {why}; it was not terminated")


class SharedBoxMismatch(LookupError):
    """A sandbox reached as shared box ``expected`` is tagged as another box, or as none."""

    def __init__(self, sandbox_id: str, box_id: Optional[str], expected: str):
        self.sandbox_id, self.box_id, self.expected = sandbox_id, box_id, expected
        found = f"shared box {box_id!r}" if box_id else "no shared box"
        super().__init__(f"Modal sandbox {sandbox_id} is {found}, not shared box {expected!r}")


async def _read_tags(sb: modal.Sandbox) -> dict[str, str]:
    """``sb``'s tags, the read retried; one that keeps failing raises, and NotFoundError raises at once."""
    attempt = 1
    while True:
        try:
            return dict(await sb.get_tags.aio())
        except modal.exception.NotFoundError:
            raise
        except Exception:
            if attempt == _TAG_READ_ATTEMPTS:
                raise
        await asyncio.sleep(_TAG_READ_BACKOFF_SECONDS * 2 ** (attempt - 1))
        attempt += 1


async def _has_exited(sb: modal.Sandbox) -> bool:
    with contextlib.suppress(Exception):
        return await sb.poll.aio() is not None
    return False


async def _is_shared_box(handle: ModalSandbox | ModalVmSandbox) -> bool:
    """Whether a handle's sandbox is a shared box, its tags read once if the handle hasn't; a read that fails raises.
    With shared boxes off, an unread handle is no shared box and nothing is read."""
    if handle.shared_box_id is UNREAD and not shared_boxes_enabled():
        handle.shared_box_id = None
    if handle.shared_box_id is UNREAD:
        handle.shared_box_id = (await _read_tags(handle._sb)).get(SHARED_BOX_TAG)
    return handle.shared_box_id is not None


async def _terminate(sb: modal.Sandbox, box: SharedBox, *, ending_box: Optional[str] = None) -> None:
    """Terminate ``sb`` when it is the shared box ``ending_box``, or, with none, when it is no shared box; else raise
    SharedBoxTerminateRefused. Every Modal terminate goes through here but the cleanup of a create that failed, whose
    sandbox holds no slots yet. ``box`` is what the caller knows of ``sb``; UNREAD reads its tags, and one gone already
    counts as terminated, as does one whose tags can't be read but which has exited. Tags that can't be read on a
    sandbox still running leave it running and raise. With shared boxes off, a terminate that ends no box reads
    nothing and terminates."""
    if box is UNREAD and ending_box is None and not shared_boxes_enabled():
        box = None
    if box is UNREAD:
        try:
            box = (await _read_tags(sb)).get(SHARED_BOX_TAG)
        except modal.exception.NotFoundError:
            logger.info("Modal sandbox %s was already gone at terminate", sb.object_id)
            return
        except Exception as e:
            if await _has_exited(sb):
                logger.info("Modal sandbox %s had already exited at terminate", sb.object_id)
                return
            logger.warning(f"Modal sandbox {sb.object_id} was not terminated: its tags, which say whether it's a "
                           f"shared box, couldn't be read: {fmt_exc(e)}",
                           extra={"event": SHARED_BOX_TAG_READ_FAILED_EVENT, "modal_sandbox_id": sb.object_id})
            raise
    if box != ending_box:
        raise SharedBoxTerminateRefused(sb.object_id, box, ending_box)
    await sb.terminate.aio()


async def _terminate_by_id(client, sandbox_id: str, *, ending_box: Optional[str] = None) -> None:
    try:
        sb = await modal.Sandbox.from_id.aio(sandbox_id, client=client)
        await _terminate(sb, UNREAD, ending_box=ending_box)
    except modal.exception.NotFoundError:
        logger.info("Modal sandbox %s was already gone at terminate", sandbox_id)


async def _terminate_handle(handle: ModalSandbox | ModalVmSandbox) -> None:
    """Terminate a handle's sandbox through ``_terminate``, keeping the shared box a refusal found on the handle."""
    try:
        await _terminate(handle._sb, handle.shared_box_id)
    except SharedBoxTerminateRefused as refused:
        handle.shared_box_id = refused.box_id
        raise


def _host_within(host: str, ceiling: str) -> bool:
    """Whether every name ``host`` admits is also admitted by ``ceiling``: equal names, or a ``*.suffix`` ceiling and a
    host (or ``*.`` pattern) under that suffix."""
    host, ceiling = host.lower(), ceiling.lower()
    if ceiling.startswith("*."):
        return host.endswith(ceiling[1:])
    return host == ceiling


def _cidr_within(cidr: str, ceiling: str) -> bool:
    import ipaddress

    inner, outer = ipaddress.ip_network(cidr, strict=False), ipaddress.ip_network(ceiling, strict=False)
    return inner.version == outer.version and inner.subnet_of(outer)


def _within_ceiling(requested: NetworkPolicy, ceiling: NetworkPolicy) -> NetworkPolicy:
    """The egress a sandbox gets under a provider's ceiling: the ceiling when the deploy asks for no limit, otherwise
    the destinations the deploy asks for that the ceiling also allows. Never more than either; what the ceiling
    forbids is dropped (and logged), so a narrower request stays narrow."""
    if not ceiling.restricts_egress:
        return requested
    if not requested.restricts_egress:
        return ceiling
    hosts = tuple(h for h in requested.allow_hosts if any(_host_within(h, c) for c in ceiling.allow_hosts))
    cidrs = tuple(c for c in requested.allow_cidrs if any(_cidr_within(c, x) for x in ceiling.allow_cidrs))
    dropped = [h for h in requested.allow_hosts if h not in hosts] + [c for c in requested.allow_cidrs if c not in cidrs]
    if dropped:
        logger.warning(f"egress outside the provider's network policy dropped: {dropped}")
    return NetworkPolicy(mode=NetworkMode.ALLOWLIST, allow_hosts=hosts, allow_cidrs=cidrs)


def _modal_network_kwargs(policy: NetworkPolicy) -> dict:
    """``policy`` as Modal sandbox creation kwargs.

    ALLOW_ALL contributes nothing: passing ``outbound_domain_allowlist`` at all flips Modal
    OPEN -> ALLOWLIST and drops raw-IP egress, even for ``["*"]``.
    """
    if policy.mode is NetworkMode.ALLOW_ALL:
        return {}
    return {
        "outbound_domain_allowlist": list(policy.allow_hosts),
        "outbound_cidr_allowlist": list(policy.allow_cidrs),
    }


async def _resolve_i6pn_address(sb: modal.Sandbox) -> Optional[str]:
    try:
        p = await sb.exec.aio("sh", "-c", _I6PN_RESOLVE_CMD)
        raw = await p.stdout.read.aio()
        out = raw.decode().strip() if isinstance(raw, (bytes, bytearray)) else str(raw).strip()
        rc = await p.wait.aio()
        if rc == 0 and out and ":" in out:
            return out
        logger.warning(f"i6pn address resolution returned rc={rc} stdout={out!r}")
    except Exception as e:
        logger.warning(f"i6pn address resolution failed: {type(e).__name__}: {e}")
    return None


async def _ended_output(sb: modal.Sandbox) -> Optional[tuple[list[str], list[str]]]:
    """The last ``_OUTPUT_KEPT_LINES`` lines of each of the output and the errors of ``sb``'s process, once it has
    exited, read a chunk at a time so no more than those are held; None while it runs, as Modal hands a sandbox's
    stream only to its end. Reading that fails or takes past ``_OUTPUT_READ_SECONDS`` keeps what it read."""
    if await sb.poll.aio() is None:
        return None
    output, errors = collections.deque(maxlen=_OUTPUT_KEPT_LINES), collections.deque(maxlen=_OUTPUT_KEPT_LINES)
    try:
        async with asyncio.timeout(_OUTPUT_READ_SECONDS):
            failures = await asyncio.gather(_read_lines(sb.stdout, output), _read_lines(sb.stderr, errors),
                                            return_exceptions=True)
    except TimeoutError:
        failures = [TimeoutError(f"reading took past {_OUTPUT_READ_SECONDS} s")]
    for failure in failures:
        if failure is not None:
            logger.info(f"Couldn't read all the output of Modal sandbox {sb.object_id}: {fmt_exc(failure)}")
    return list(output), list(errors)


async def _read_lines(stream, kept: collections.deque) -> None:
    """Each line of ``stream``, a sandbox's, into ``kept``, a chunk at a time; blank ones left out."""
    partial = ""
    async for chunk in stream:
        *whole, partial = _LINE_BREAK.split(partial + chunk)
        kept.extend(line for line in whole if line)
    if partial:
        kept.append(partial)


def _last_lines(ended: Optional[tuple[list[str], list[str]]], lines: int) -> list[str]:
    """The last ``lines`` of an ended sandbox's output and errors, ``ended``, its output's then its errors'. Modal keeps
    no order between the two, so each keeps at least half of them, or all it has, and neither crowds out the other's
    last lines."""
    if ended is None:
        return []
    output, errors = ended
    from_errors = min(len(errors), max(lines // 2, lines - len(output)))
    from_output = min(len(output), lines - from_errors)
    return output[len(output) - from_output:] + errors[len(errors) - from_errors:]


class _ModalStreamAdapter:
    def __init__(self, stream):
        self._stream = stream

    async def read(self) -> bytes:
        return await self._stream.read.aio()

    async def __aiter__(self):
        # Chunks as Modal delivers them, so a caller can stream a large output (collect_artifacts
        # decoding a multi-GB file) instead of holding all of it in worker memory.
        async for chunk in self._stream:
            yield chunk


class _ModalProcessAdapter:
    def __init__(self, process):
        self._process = process
        self.stdout = _ModalStreamAdapter(process.stdout)
        self.stderr = _ModalStreamAdapter(process.stderr)

    async def wait(self) -> int:
        return await self._process.wait.aio()


class ModalSandbox(Sandbox):
    type = "modal"

    def __init__(self, sb: modal.Sandbox, tunnel_urls: dict[int, str], i6pn_address: Optional[str] = None,
                 network_policy: NetworkPolicy | None = None, shared_box_id: SharedBox = UNREAD):
        self._sb = sb
        self.shared_box_id = shared_box_id
        self.sandbox_id = sb.object_id
        self.tunnel_urls = tunnel_urls
        self.i6pn_address = i6pn_address
        self.vnc_url = None
        self.mode = SANDBOX_MODE_CONTAINER
        self.network_policy = network_policy
        self._ended: Optional[tuple[list[str], list[str]]] = None

    @property
    def private_host(self) -> str | None:
        """Its address on i6pn, Modal's private network between sandboxes, bracketed for a URL."""
        return f"[{self.i6pn_address}]" if self.i6pn_address else None

    async def terminate(self) -> None:
        await _terminate_handle(self)

    async def is_shared_box(self) -> bool:
        return await _is_shared_box(self)

    async def exit_status(self) -> Optional[int]:
        return await self._sb.poll.aio()

    async def output_tail(self, lines: int) -> list[str]:
        """The last ``lines`` lines its container wrote, once it has exited; none while it runs."""
        if self._ended is None:
            self._ended = await _ended_output(self._sb)
        return _last_lines(self._ended, lines)

    async def exec(self, *command: str):
        process = await self._sb.exec.aio(*command, text=False)
        return _ModalProcessAdapter(process)

    async def _write_stream_via_exec(
        self, stream: AsyncIterator[bytes], destination_path: str,
    ) -> None:
        # V2 has no filesystem API and our container images don't reliably ship curl —
        # bytes flow through `base64 -d` over exec stdin instead.
        parent = "/".join(destination_path.split("/")[:-1])
        mkdir = f"mkdir -p {shlex.quote(parent)} && " if parent else ""
        cmd = f"{mkdir}base64 -d > {shlex.quote(destination_path)}"
        proc = await self._sb.exec.aio("sh", "-c", cmd, text=False)
        buf = bytearray()
        async for chunk in stream:
            buf.extend(chunk)
            while len(buf) >= _STDIN_CHUNK_BYTES:
                proc.stdin.write(base64.b64encode(bytes(buf[:_STDIN_CHUNK_BYTES])))
                del buf[:_STDIN_CHUNK_BYTES]
                await proc.stdin.drain.aio()
        if buf:
            proc.stdin.write(base64.b64encode(bytes(buf)))
            await proc.stdin.drain.aio()
        proc.stdin.write_eof()
        await proc.stdin.drain.aio()
        rc = await proc.wait.aio()
        if rc != 0:
            stderr = await proc.stderr.read.aio()
            raise RuntimeError(f"write to {destination_path} failed (exit={rc}): {stderr!r}")

    async def write_file_from_object(self, object_url: str, destination_path: str) -> None:
        body = await asyncio.to_thread(get_config().get_object_store_at(object_url).open, object_url)
        with contextlib.closing(body):

            async def _aiter() -> AsyncIterator[bytes]:
                while chunk := await asyncio.to_thread(body.read, _STDIN_CHUNK_BYTES):
                    yield chunk

            await self._write_stream_via_exec(_aiter(), destination_path)

    async def write_file_from_text(self, content: str, destination_path: str) -> None:
        async def _aiter() -> AsyncIterator[bytes]:
            yield content.encode()

        await self._write_stream_via_exec(_aiter(), destination_path)

    async def write_file_from_url(self, url: str, destination_path: str) -> None:
        async with httpx.AsyncClient(follow_redirects=True, timeout=120) as client:
            async with client.stream("GET", url) as r:
                r.raise_for_status()
                await self._write_stream_via_exec(
                    r.aiter_bytes(_STDIN_CHUNK_BYTES), destination_path,
                )


class ModalSandboxProvider(SandboxProvider):
    EGRESS_HOSTS: ClassVar[tuple[str, ...]] = ("*.modal.host", "*.w.modal.host")
    # Sandbox class this provider produces. A subclass or instance registered under a different
    # ``[sandbox.providers.<name>]`` key can set it to a ``ModalSandbox`` subclass whose
    # ``type`` equals that name — the registry's type-guard requires the produced
    # sandbox's ``.type`` to match the config key.
    _sandbox_cls: type[ModalSandbox] = ModalSandbox

    # Each image in a container of its own, built first when it is only a build context (prepare_image); its
    # containers share i6pn, Modal's private network.
    CONTAINER_ACCEPTS = Accepts.NAME_OR_CONTEXT
    PRIVATE_NETWORK = True
    WEBSOCKETS = True
    # A sandbox's /dev/shm is a tmpfs as large as its host's memory, more than an app can ask for, which create_container
    # can't size: Modal's SDK has no option for it.
    SHARED_MEMORY = True

    @classmethod
    def supports_network_policy(cls, policy: NetworkPolicy) -> bool:
        return True

    def __init__(
        self,
        app_name: Optional[str] = None,
        gpu: Optional[str] = None,
        ecr_pull_secret_name: Optional[str] = None,
        environment_name: Optional[str] = None,
        idle_timeout: Optional[int] = None,
        sandbox_type: Optional[str] = None,
        token_id: Optional[str] = None,
        token_secret: Optional[str] = None,
        oidc_identity_token: bool = False,
        network_policy: Optional[dict] = None,
    ):
        """``sandbox_type``, ``token_id``/``token_secret`` (``env:``/``secret:`` references) and ``oidc_identity_token``
        let a second ``[sandbox.providers.<name>]`` table run sandboxes in another Modal workspace, e.g. one reserved
        for a restricted dataset, whose envs may request identity tokens. Without them the provider is the default
        ``modal`` one: the deployment's Modal credentials, and no identity tokens. ``network_policy`` (a NetworkPolicy
        dict, e.g. ``{"mode": "allowlist", "allow_hosts": [...]}``) is a ceiling on every sandbox the provider makes: a
        deploy gets its own narrower policy, or the ceiling when it asks for none."""
        self._app_name = _resolve_app_base_name(app_name)
        if sandbox_type and sandbox_type != self._sandbox_cls.type:
            # The registry requires a sandbox's .type to equal its provider's config key.
            self._sandbox_cls = type(f"{self._sandbox_cls.__name__}[{sandbox_type}]", (self._sandbox_cls,), {"type": sandbox_type})
        if (token_id is None) != (token_secret is None):
            raise ValueError("set both token_id and token_secret, or neither")
        self._credential_refs = (token_id, token_secret) if token_id is not None else None
        self._oidc_identity_token = oidc_identity_token
        # A ceiling on every sandbox's egress, whatever a deploy asks for: a provider whose sandboxes hold credentials
        # to restricted data (oidc_identity_token) pins where they may connect. A narrower deploy policy stays narrower.
        self._enforced_policy = NetworkPolicy.from_dict(network_policy) if network_policy else None
        self._ecr_pull_secret_name = ecr_pull_secret_name
        self._environment_name = environment_name
        self._idle_timeout = idle_timeout
        self._client: Optional[modal.Client] = None
        # GPU sandboxes use the V1 backend, which supports Docker in gVisor but not i6pn.
        self._gpu = gpu
        # Looked up on demand and cached by name.
        self._apps: dict[str, modal.App] = {}
        self._token_id = ""
        # The images prepare_image builds from their build contexts, by name, so create_container builds them rather
        # than pull.
        self._context_images: dict[str, DockerImageArtifact] = {}
        # What create_container pulls for each image prepare_image found recording a digest: its name pinned to it.
        self._pinned: dict[str, str] = {}

    async def _get_client(self) -> modal.Client:
        if self._client is None:
            from agent_env.config import get_config
            if self._credential_refs is not None:
                token_id, token_secret = (get_config().resolve_reference(ref) for ref in self._credential_refs)
            else:
                token_id, token_secret = get_config().get_modal_credentials()
            self._client = await modal.Client.from_credentials.aio(token_id, token_secret)
            self._token_id = token_id
        return self._client

    async def _get_app(self, app_name: str, app_tags: Optional[dict[str, str]] = None) -> modal.App:
        app = self._apps.get(app_name)
        if app is None:
            client = await self._get_client()
            app = await modal.App.lookup.aio(
                app_name, create_if_missing=True, client=client, environment_name=self._environment_name,
            )
            if app_tags:
                # App tags are the dimension Modal's billing report breaks down by; set them
                # once per app (cached below) rather than on every sandbox.
                try:
                    await app.set_tags.aio(app_tags)
                except Exception as e:
                    logger.warning(f"Failed to set tags on Modal app {app_name}: {type(e).__name__}: {e}")
            self._apps[app_name] = app
        return app

    async def prepare_image(self, image: DockerImageArtifact, *, attribution: Optional[Attribution] = None) -> None:
        """Build ``image`` from its build context when Modal can't run it by name: it's only a build context, its name
        is in a registry Modal can't reach, or it's built for another platform than Modal's; unless this process has
        already built its sources. One it pulls, by its digest when it has one, drops an image prepared under its name."""
        if image.buildable and (image.by_name_problem(on_this_machine=self.ON_THIS_MACHINE)
                                or image.platform_problem(self._sandbox_cls.platform)):
            self._context_images[image.image_name] = image
            await self._context_image(image)
        else:
            self._context_images.pop(image.image_name, None)
            if image.image_digest:
                self._pinned[image.image_name] = image.pinned_name
            else:
                self._pinned.pop(image.image_name, None)

    async def _context_image(self, image: DockerImageArtifact, *,
                             stale: str | None = None) -> tuple[modal.Image, str]:
        """The Modal image built from ``image``'s build context, and its id (``modal_image_build.context_image``)."""
        client = await self._get_client()
        app = await self._get_app(self._app_name, _attribution_tags({}))
        return await context_image(image, client=client, app=app, token_id=self._token_id, app_name=self._app_name,
                                   environment_name=self._environment_name,
                                   stale=stale)

    async def create_container(
        self,
        *,
        image_name: str,
        port: int,
        env: dict[str, str],
        # Modal's minimum; cpu is a burstable reservation here, not a cap.
        cpu: float = 0.125,
        memory: int = 8192,
        disk_size_gb: float = 10,
        timeout: int = 3600 * 2,
        attribution: Optional[Attribution] = None,
        network_policy: Optional[NetworkPolicy] = None,
        command: list[str] | None = None,
        expose_externally: bool = True,
        vnc_port: Optional[int] = None,
        private_network: bool = False,
        shm_mb: Optional[int] = None,
    ) -> Sandbox:
        # The private network is i6pn, Modal's network between sandboxes, in the configured region.
        i6pn = private_network
        region = get_config().modal_default_region if private_network else None
        # The GPU backend does not support private IPv6 networking.
        if self._gpu and i6pn:
            raise ValueError(
                "i6pn is unavailable on GPU sandboxes: the GPU-capable factory "
                "(modal.Sandbox.create) has no i6pn parameter."
            )
        effective = self.effective_network_policy(network_policy)
        if self._enforced_policy is not None:
            effective = _within_ceiling(effective, self._enforced_policy)
        attribution = dict(attribution or {})

        # Modal bills by App tags, and the one shared App is tagged once, so it carries only the
        # deployment's [sandbox.attribution]; the run's own attribution goes on its sandbox.
        app_tags = _attribution_tags({})
        sandbox_tags = _attribution_tags(attribution)
        app_name = self._app_name
        app = await self._get_app(app_name, app_tags)

        built_id, pulled = None, self._pinned.get(image_name, image_name)
        if (prepared := self._context_images.get(image_name)) is not None:
            image, built_id = await self._context_image(prepared)
        else:
            image = await self._registry_image(pulled)
        booted_id = built_id

        logger.info(
            f"Creating Modal sandbox from image {image_name} "
            f"(app={app_name}, tags={app_tags}, sandbox_tags={sandbox_tags}, port={port}, "
            f"cpu={cpu}, memory={memory}MB, idle_timeout={self._idle_timeout}, "
            f"gpu={self._gpu}, i6pn={i6pn}, region={region}, expose_externally={expose_externally})"
        )
        client = await self._get_client()
        ports = [port] if vnc_port is None else [port, vnc_port]
        port_kwargs = {"encrypted_ports": ports} if expose_externally else {}

        call_context = (
            f"image={image_name} port={port} cpu={cpu} memory={memory}MB "
            f"app={app_name} region={region} i6pn={i6pn}"
        )

        # Private networking requires the experimental factory; other calls use the public API.
        create_kwargs = dict(
            app=app, cpu=cpu, memory=memory, timeout=timeout, idle_timeout=self._idle_timeout,
            env=env or {}, client=client, **port_kwargs,
            tags=sandbox_tags or None,
            readiness_probe=modal.Probe.with_exec("true"),
            **_modal_network_kwargs(effective),
        )
        if region is not None:
            create_kwargs["region"] = region
        if (env or {}).get(OIDC_IDENTITY_TOKEN_ENV_VAR) == "1":
            if not self._oidc_identity_token:
                raise ValueError(
                    f"{OIDC_IDENTITY_TOKEN_ENV_VAR}=1 asks for a Modal identity token, which only a sandbox provider "
                    "configured with oidc_identity_token = true issues"
                )
            create_kwargs["include_oidc_identity_token"] = True

        async def create(image: modal.Image) -> modal.Sandbox:
            if self._gpu:
                return await modal.Sandbox.create.aio(
                    *(command or []),
                    gpu=self._gpu,
                    experimental_options={"enable_docker_in_gvisor": True},
                    image=image,
                    **create_kwargs,
                )
            if i6pn:
                return await modal.Sandbox._experimental_create.aio(
                    *(command or []), i6pn=True, image=image, **create_kwargs
                )
            return await modal.Sandbox.create.aio(*(command or []), image=image, **create_kwargs)

        async def create_rebuilding_once() -> modal.Sandbox:
            nonlocal booted_id
            try:
                return await create(image)
            except modal.exception.NotFoundError:
                if built_id is None:
                    raise
                # Modal no longer holds the image this process built from the context, so it's built again, once.
                rebuilt, booted_id = await self._context_image(prepared, stale=built_id)
                return await create(rebuilt)

        # Modal may create the sandbox even when this create is cancelled, so the request runs on, and what it creates
        # is terminated: a cancelled create leaves nothing running. The cancel waits for it a while only, so a request
        # that hangs can't hold up a chain's deadline or a Ctrl-C.
        creating = asyncio.ensure_future(create_rebuilding_once())
        try:
            sb = await asyncio.shield(creating)
        except asyncio.CancelledError:
            created = None
            try:
                created = await asyncio.wait_for(asyncio.shield(creating), _CANCELLED_CREATE_WAIT_SECONDS)
            except (Exception, asyncio.CancelledError):  # it failed, outlasted the wait, or a second cancel came
                # A create that ended just as the wait gave up runs the callback at once
                creating.add_done_callback(functools.partial(_terminate_when_created, call_context=call_context))
                if not creating.done():
                    logger.warning(f"A cancelled Modal sandbox create is still waiting on Modal; the sandbox it "
                                   f"creates, if any, is terminated when it ends: {call_context}")
            if created is not None:
                await _terminate_created(created)
            raise
        except Exception as e:
            raise RuntimeError(
                f"Modal sandbox create failed [{fmt_exc(e)}]: {call_context}"
            ) from e

        try:
            await sb.wait_until_ready.aio(timeout=150)
            if expose_externally:
                tunnels = await sb.tunnels.aio()
                tunnel_urls = {p: _tunnel_url(t) for p, t in tunnels.items()}
                if port not in tunnel_urls:
                    raise RuntimeError(f"No Modal tunnel for port {port}; got {list(tunnel_urls)}")
            else:
                tunnel_urls = {}
            i6pn_address = await _resolve_i6pn_address(sb) if i6pn else None
            endpoint = tunnel_urls.get(port, "i6pn-only" if i6pn_address else "no-tunnel")
            logger.info(
                f"Modal sandbox ready: {sb.object_id} ({endpoint})"
                + (f" i6pn={i6pn_address}" if i6pn_address else "")
            )
            await _log_sandbox_started(
                sb, app_name=app_name, sandbox_tags=sandbox_tags,
                cpu=cpu, memory=memory, gpu=self._gpu,
            )
            sandbox = self._sandbox_cls(
                sb,
                tunnel_urls,
                i6pn_address=i6pn_address,
                network_policy=effective,
                shared_box_id=None,
            )
            sandbox.booted_image = RanImage(image_name, booted_id, sandbox.type) if booted_id else asked(pulled)
            if vnc_port in tunnel_urls:
                sandbox.vnc_url = f"{tunnel_urls[vnc_port]}/vnc.html"
                logger.info(f"Modal sandbox vnc_url: {sandbox.vnc_url}")
            return sandbox
        except BaseException as e:  # a cancelled create, at a chain's deadline say, terminates its sandbox too
            try:
                await sb.terminate.aio()
            except Exception:
                pass
            if not isinstance(e, Exception):
                raise
            raise RuntimeError(
                f"Modal sandbox post-create failed [{fmt_exc(e)}]: "
                f"sb_id={sb.object_id} {call_context}"
            ) from e

    async def create_sandbox(
        self, *, image_name: str, port: int, env: dict[str, str],
        cpu: float = 0.125, memory: int = 8192, disk_size_gb: float = 10, timeout: int = 3600 * 2,
        attribution: Optional[Attribution] = None,
        network_policy: Optional[NetworkPolicy] = None,
    ) -> Sandbox:
        return await self.create_container(
            image_name=image_name, port=port, env=env,
            cpu=cpu, memory=memory, disk_size_gb=disk_size_gb, timeout=timeout,
            attribution=attribution,
            network_policy=network_policy,
        )

    async def get_sandbox(self, sandbox_id: str) -> Sandbox:
        client = await self._get_client()
        sb = await modal.Sandbox.from_id.aio(sandbox_id, client=client)
        tunnels = await sb.tunnels.aio()
        tunnel_urls = {p: _tunnel_url(t) for p, t in tunnels.items()}
        i6pn_address = await _resolve_i6pn_address(sb)
        return self._sandbox_cls(sb, tunnel_urls, i6pn_address=i6pn_address)

    async def terminate_sandbox(self, sandbox_id: str) -> None:
        await _terminate_by_id(await self._get_client(), sandbox_id)

    async def _registry_image(self, image_name: str) -> modal.Image:
        """``image_name`` pulled from its registry, with the image store's credentials for it, if any."""
        image_store = get_config().get_image_store_at(image_name)
        from agent_env.store.image_store import (
            EcrCredentials,
            OciRegistryImageStore,
            registry_host_from_ref,
        )

        uses_ecr_pull_secret = (
            self._ecr_pull_secret_name is not None
            and isinstance(image_store, OciRegistryImageStore)
            and isinstance(image_store.credentials, EcrCredentials)
            and registry_host_from_ref(image_name) == image_store.registry_host
        )
        auth = None if uses_ecr_pull_secret else await asyncio.to_thread(image_store.auth, image_name)
        if uses_ecr_pull_secret:
            return modal.Image.from_registry(image_name, secret=modal.Secret.from_name(
                self._ecr_pull_secret_name, required_keys=ECR_READER_SECRET_KEYS,
                environment_name=self._environment_name))
        if auth is not None:
            return modal.Image.from_registry(image_name, secret=modal.Secret.from_dict({
                "REGISTRY_USERNAME": auth.username,
                "REGISTRY_PASSWORD": auth.password,
            }))
        return modal.Image.from_registry(image_name)


def _attribution_tags(attribution: Attribution) -> dict[str, str]:
    """``attribution`` as Modal tags, any keys: unset ones filled from config.toml
    ``[sandbox.attribution]``, None omitted. A key Modal can't take is refused, not rewritten."""
    tags = {}
    for key, value in apply_default_attribution(attribution).items():
        if value is None:
            continue
        if not _MODAL_TAG_KEY.fullmatch(key):
            raise ValueError(f"attribution key {key!r} can't be a Modal tag: use 1-63 of a-z A-Z 0-9 . _ -")
        if key in (SHARED_BOX_TAG, SHARED_BOX_MARK_TAG):
            raise ValueError(f"attribution key {key!r} is a tag that marks a shared box; only create_shared_box sets it")
        if key == WALLS_TAG:
            raise ValueError(f"attribution key {key!r} is the tag that says a shared box's walls passed their "
                             "self-test; only that self-test sets it")
        tags[key] = _modal_tag_value(value)
    return tags


SANDBOX_STARTED_EVENT = "agent_env.modal_sandbox_started"


async def _log_sandbox_started(
    sb, *, app_name: str, sandbox_tags: dict[str, str],
    cpu: float, memory: int, gpu: Optional[str],
) -> None:
    """Log one structured line mapping Modal's container id to the sandbox and its tags.

    Modal's exported metrics carry only ``container_id`` (the ``ta-`` task id), not sandbox tags, so
    this line is the join key from a container's usage to its run and pipeline step. Never raises:
    the task id comes from a private Modal method.
    """
    try:
        container_id = await sb._get_task_id.aio()
    except Exception as e:
        logger.warning(f"Could not read the Modal container id of {sb.object_id}: {type(e).__name__}: {e}")
        container_id = None
    logger.info(
        f"Modal sandbox started: sandbox_id={sb.object_id} container_id={container_id} "
        f"app={app_name} tags={sandbox_tags}",
        extra={
            "event": SANDBOX_STARTED_EVENT,
            "modal_sandbox_id": sb.object_id,
            "modal_container_id": container_id,
            "modal_app_name": app_name,
            "modal_sandbox_tags": sandbox_tags,
            PIPELINE_STEP_KEY: sandbox_tags.get(PIPELINE_STEP_KEY),
            RUN_ID_KEY: sandbox_tags.get(RUN_ID_KEY),
            "cpu": cpu,
            "memory_mb": memory,
            "gpu": gpu,
        },
    )


def _modal_tag_value(value: str) -> str:
    """Modal rejects the whole create on an invalid tag, so ``value`` is cut to ``[a-zA-Z0-9._-]``;
    past 63 chars it keeps a prefix plus a hash of the whole, so long values stay distinct."""
    slug = re.sub(r"[^a-zA-Z0-9._-]", "-", value)
    if len(slug) > _MODAL_TAG_MAX_LEN:
        digest = hashlib.sha256(value.encode()).hexdigest()[:8]
        slug = f"{slug[:_MODAL_TAG_MAX_LEN - len(digest) - 1]}-{digest}"
    return slug
