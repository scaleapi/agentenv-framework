"""Sandbox interfaces for agent-env compute backends."""

from __future__ import annotations

import asyncio
import base64
import contextlib
import hashlib
import io
import logging
import os
import posixpath
import re
import shlex
import stat
import tempfile
import time
import uuid
import weakref
from abc import ABC, abstractmethod
from dataclasses import dataclass, replace
from enum import Enum, StrEnum
from pathlib import Path
from typing import IO, TYPE_CHECKING, Any, AsyncIterator, Callable, ClassVar, Iterable, Optional

from agent_env.config import get_config
from agent_env.store.image_store.oci_registry_credentials import RegistryAuth, registry_host_from_ref
from agent_env.utils.docker.build import DEFAULT_BUILD_PLATFORM
from agent_env.utils.paths import validate_relative_filename

if TYPE_CHECKING:
    from agent_env.providers.env_providers.stack_layout import StackLayout
    from agent_env.store.object_store import ObjectStore

logger = logging.getLogger(__name__)

# curl flags that make in-VM downloads resilient to transient DNS / network
# blips inside the sandbox VM — most notably `curl: (6) Could not resolve host`
# (exit 6), which we've seen cascade into thousands of step failures when
# per-node DNS throughput is throttled on busy worker nodes.
#
# curl does NOT retry exit 6 by default, and `--retry-connrefused` only covers
# connection-refused — neither retries a resolution failure. `--retry-all-errors`
# is required to retry on exit 6 (curl >= 7.71; the Ubuntu 22.04 containerdisk
# ships 7.81). Without it, a single transient DNS hiccup escalates straight to
# runner-level step retries instead of being absorbed locally in ~seconds.
#
# IMPORTANT: only safe for downloads written to a file via `-o`. curl cannot
# rewind data it has already streamed to stdout, so retrying a
# `curl ... | gunzip | docker load` pipeline would append a second response to
# the partial bytes already consumed, corrupting the stream. Pipe consumers must
# download to a temp file first, then read the file (see load_docker_images).
CURL_RETRY_FLAGS = "--retry 5 --retry-all-errors --retry-delay 1"
# Docker label on what a step starts on a sandbox's Docker host (containers, images, networks), valued with the
# sandbox id, so a sandbox that shares its host (the local one) can remove its own when it terminates.
SANDBOX_LABEL = "agentenv.sandbox"

# At most this many image signs in flight per event loop: each holds a worker thread, for up to a
# remote signer's whole retry window, and a connection from its session's pool.
_CONCURRENT_SIGNS = 8
_sign_slots: weakref.WeakKeyDictionary[asyncio.AbstractEventLoop, asyncio.Semaphore] = weakref.WeakKeyDictionary()

# Seconds before a VM's failed build or pull runs once more, since a registry's wrong answer, even a 404, can pass.
_REGISTRY_RETRY_SECONDS = 5.0
# How Docker's legacy builder and BuildKit report a failed RUN command, the one build failure not tried again.
_RUN_FAILED = ("returned a non-zero code", "did not complete successfully")
# How a registry that rate-limits a pull answers, and the seconds a VM waits before each pull it tries again: short,
# since a published image it can't pull it builds from its build context instead, which takes about a minute.
_RATE_LIMITED = ("toomanyrequests", "429 too many requests")
_RATE_LIMIT_WAITS_SECONDS = (10, 30)

_PULLED_DIGEST = re.compile(r"^Digest: (sha256:[0-9a-f]{64})$", re.MULTILINE)
# A docker-save tarball on stdin, written to stdout with its one image's RepoTags replaced by argv[1] and the other files
# that can name images, the legacy repositories file and the OCI layout (index.json and oci-layout), dropped, so docker
# load tags it with that tag alone. Docker's containerd image store refuses an oci-layout file without its index.json.
# A tarball listing other than one image, or writing a member through a link, which could put another manifest.json
# where docker load reads it, is refused.
_RETAG_IMAGE_TARBALL = r"""
import io, json, posixpath, sys, tarfile
tag = sys.argv[1]
source = tarfile.open(fileobj=sys.stdin.buffer, mode="r|")
target = tarfile.open(fileobj=sys.stdout.buffer, mode="w|", format=tarfile.PAX_FORMAT)
links, manifests = set(), 0
for member in source:
    name = posixpath.normpath("/" + member.name).lstrip("/")
    parts = name.split("/")
    if any("/".join(parts[:i]) in links for i in range(1, len(parts))):
        sys.exit(f"{member.name} is written through a link")
    if member.issym() or member.islnk():
        links.add(name)
    if name in ("repositories", "index.json", "oci-layout"):
        continue
    if name == "manifest.json":
        if not member.isreg():
            sys.exit("manifest.json is not a regular file")
        images = json.load(source.extractfile(member))
        if not (isinstance(images, list) and len(images) == 1 and isinstance(images[0], dict)):
            sys.exit("manifest.json must list exactly one image")
        images[0]["RepoTags"] = [tag]
        data = json.dumps(images).encode()
        member.size = len(data)
        target.addfile(member, io.BytesIO(data))
        manifests += 1
        continue
    target.addfile(member, source.extractfile(member) if member.isreg() else None)
if not manifests:
    sys.exit("the tarball has no manifest.json")
target.close()
"""

_DOCKER_CP = r"""
set -euo pipefail
src=$1 dst=$2 remove_source=$3
container=${dst%%:*} path=${dst#*:}
runtime=$(docker inspect -f '{{.HostConfig.Runtime}}' "$container" 2>/dev/null || true)
if [[ $dst == /* || $runtime != runsc ]]; then
  docker cp "$src" "$dst"
elif [[ $src == */. ]]; then
  docker exec -u 0 "$container" mkdir -p "$path"
  tar -C "${src%/.}" -cf - . | docker exec -i -u 0 "$container" tar -xof - -C "$path"
else
  stage=$(mktemp -d)
  trap 'rm -rf "$stage"' EXIT
  if docker exec -u 0 "$container" test -d "$path"; then
    name=$(basename -- "$src") into=$path
  else
    name=$(basename -- "$path") into=$(dirname -- "$path")
  fi
  ln "$src" "$stage/$name" 2>/dev/null || cp -a "$src" "$stage/$name"
  tar -C "$stage" -cf - "./$name" | docker exec -i -u 0 "$container" tar -xof - -C "$into"
fi
if [[ $remove_source == 1 ]]; then rm -f "$src"; fi
"""

# A VM file is read off its host one range per exec, whose base64 every provider's exec returns in one response. A
# provider serves each exec a fraction of its bandwidth, so many ranges are in flight.
_READ_RANGE_BYTES = 4 * 1024 * 1024
_READS_IN_FLIGHT = 16
# An object pushed onto a VM host over exec arguments goes a chunk per exec, the chunk's base64 in the script; over stdin
# it goes as segments of at least _MIN_SEGMENT_BYTES, each in pieces. An object of one chunk or one segment goes in a
# single exec. Chunks and segments start at multiples of _PUSH_BLOCK, a multiple of the 4096-byte block dd seeks in and
# of 3, so a piece's base64 is unpadded.
_PUSH_BLOCK = 3 * 4096
_STDIN_PIECE_BYTES = 16 * _PUSH_BLOCK
_MIN_SEGMENT_BYTES = 1024 * 1024 // _PUSH_BLOCK * _PUSH_BLOCK


class NetworkPolicyUnsupportedError(NotImplementedError):
    """A backend was asked to enforce a policy it cannot."""


class ExecDroppedError(RuntimeError):
    """A script whose exec ended with no exit code (-1), so it may or may not have run."""


class NetworkMode(str, Enum):
    ALLOW_ALL = "allow_all"
    ALLOWLIST = "allowlist"


@dataclass(frozen=True)
class NetworkPolicy:
    """Outbound egress intent for a sandbox; hostnames are the primary form."""

    mode: NetworkMode = NetworkMode.ALLOW_ALL
    allow_hosts: tuple[str, ...] = ()
    allow_cidrs: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        # NetworkMode subclasses str, so an uncoerced mode misreads every `is` comparison.
        object.__setattr__(self, "mode", NetworkMode(self.mode))
        for field in ("allow_hosts", "allow_cidrs"):
            value = getattr(self, field)
            if isinstance(value, (str, bytes)):
                raise ValueError(f"{field} must be a sequence of entries, not the string {value!r}")
            object.__setattr__(self, field, tuple(value))
        if "*" in self.allow_hosts:
            raise ValueError("allow_hosts cannot contain a bare '*'; use mode=allow_all instead")
        if self.mode is NetworkMode.ALLOW_ALL and (self.allow_hosts or self.allow_cidrs):
            raise ValueError("allow_all permits everything; entries would be silently ignored")

    @property
    def restricts_egress(self) -> bool:
        return self.mode is not NetworkMode.ALLOW_ALL

    @property
    def closed(self) -> bool:
        """An allowlist of nothing: no egress at all."""
        return self.mode is NetworkMode.ALLOWLIST and not self.allow_hosts and not self.allow_cidrs

    def with_hosts(self, hosts: Iterable[str]) -> "NetworkPolicy":
        """Copy with ``hosts`` unioned in; a no-op for ALLOW_ALL, which needs no list."""
        if self.mode is not NetworkMode.ALLOWLIST:
            return self
        merged = list(self.allow_hosts) + [h for h in hosts if h not in self.allow_hosts]
        return replace(self, allow_hosts=tuple(merged))

    def to_dict(self) -> dict:
        return {
            "mode": self.mode.value,
            "allow_hosts": list(self.allow_hosts),
            "allow_cidrs": list(self.allow_cidrs),
        }

    @classmethod
    def from_dict(cls, data: dict) -> "NetworkPolicy":
        if not isinstance(data, dict):
            raise ValueError(f"network policy must be a mapping, got {type(data).__name__}")
        raw = data.get("mode", NetworkMode.ALLOW_ALL.value)
        try:
            mode = NetworkMode(raw)
        except ValueError:
            raise ValueError(f"Unknown network policy mode {raw!r}; expected one of {[m.value for m in NetworkMode]}")
        # Raw, not tuple()'d: __post_init__ must see a string to reject it.
        return cls(
            mode=mode,
            allow_hosts=data.get("allow_hosts") or (),
            allow_cidrs=data.get("allow_cidrs") or (),
        )


class ImageSource(StrEnum):
    """Where agent-env read an image's digest, each a different kind of id: ``docker``, the id a Docker daemon with its
    classic image store gives the image a container runs, its config's digest; ``docker-containerd``, the id a daemon
    with the containerd image store gives it, its manifest's or index's digest; ``pinned``, the registry digest the
    reference it ran by names. A container provider that booted it names its own source, its ``type``."""

    DOCKER = "docker"
    DOCKER_CONTAINERD = "docker-containerd"
    PINNED = "pinned"


@dataclass(frozen=True)
class RanImage:
    """An image a container ran: the ``reference`` it ran by, its ``digest`` and that digest's ``source``, an
    ``ImageSource`` or the type of the provider that booted it, two digests comparing only from the same source; None
    both when nothing names one, as for a tag a provider runs by its name alone. Its ``identity`` is what the image is
    whichever build of it ran, when the deploy took it from an artifact (``DockerImageArtifact.image_identity``)."""

    reference: str
    digest: Optional[str] = None
    source: Optional[str] = None
    identity: Optional[str] = None


class Sandbox(ABC):
    """Universal sandbox contract — anything that can host a process and expose ports."""

    type: str
    mode: str  # "vm" or "container"
    sandbox_id: str
    tunnel_urls: dict[int, str]
    vnc_url: str | None
    # Effective, as applied by the backend; None when it cannot tell us.
    network_policy: NetworkPolicy | None = None
    # Host IPs published ports bind to; empty binds every interface.
    host_ips: tuple[str, ...] = ()
    # ``name:address`` entries the containers started on this sandbox add to their hosts file.
    extra_hosts: tuple[str, ...] = ()

    # Whether it runs on this machine, as a local sandbox does.
    ON_THIS_MACHINE: ClassVar[bool] = False
    # The platform of the images it runs, as an image records the one it's built for: linux/amd64, what agent-env
    # builds for, unless its provider sets another when it creates it. None runs any, unchecked, as a local sandbox
    # does, whose Docker runs this machine's platform and emulates others where it's set up.
    platform: str | None = DEFAULT_BUILD_PLATFORM
    # The host other containers on its provider's private network reach it at, ready for a URL; None when it's on none.
    private_host: str | None = None
    # The image a container-only provider booted this sandbox from, as it ran it, set as it creates it; None when it
    # doesn't say, and on a sandbox ``get_sandbox`` reattaches, which doesn't restore it.
    booted_image: RanImage | None = None

    @property
    def walls_verified(self) -> bool:
        """Whether the framework itself set up and tested the walls between slots on this sandbox, so stacks of
        different runs may share it. False here; only a Modal VM shared box whose walls passed their self-test says so."""
        return False

    async def is_shared_box(self) -> bool:
        """Whether this sandbox is a shared box, a VM whose host the slots of several runs share. False here; a Modal
        sandbox reads its tags, and raises when it can't."""
        return False

    def url_from_sandbox(self, url: str) -> str:
        """``url``, of a service this process reaches, as this sandbox reaches it."""
        return url

    def url_on_host(self, url: str) -> str:
        """``url``, of a service this sandbox publishes, as a process on its host (or in it, for a container) reaches
        it: one under a tunnel goes to the host port the tunnel's port is published on, and any other is left alone."""
        address = "127.0.0.1" if not self.host_ips or "127.0.0.1" in self.host_ips else self.host_ips[0]
        address = f"[{address}]" if ":" in address else address
        # The longest first, so a tunnel at a path under another's takes its own URLs.
        for port, tunnel in sorted(self.tunnel_urls.items(), key=lambda item: -len(item[1])):
            base = tunnel.rstrip("/")
            if url == base or url.startswith(f"{base}/"):
                return f"http://{address}:{self.host_port(port)}{url[len(base):]}"
        return url

    _VM_READY_TIMEOUT = 1200      # wait_for_vm wall-clock budget (s)
    _VM_READY_POLL_INTERVAL = 30  # sparse polling (s)

    def host_port(self, port: int) -> int:
        """The host-side port a published container port is reachable on.

        Identity for any backend that gives a deployment its own network namespace.
        Backends that share a host override this to avoid collisions between concurrent
        deployments; container ports are unaffected either way.
        """
        return port

    def scoped_name(self, name: str) -> str:
        """The name a container, network, image or temp path a step calls ``name`` takes on this sandbox's
        host: ``name`` itself on a host of its own. A backend whose sandboxes share a host overrides this."""
        return name

    @abstractmethod
    async def terminate(self) -> None:
        """Terminate the sandbox."""

    async def exit_status(self) -> Optional[int]:
        """The exit status of the process the sandbox was made to run, a computer's container or the launcher booting
        its disk, once that has exited; None while it runs, or when its provider can't tell, as by default."""
        return None

    async def output_tail(self, lines: int) -> list[str]:
        """The last ``lines`` lines that process wrote, a disk's console among them; none when its provider can't read
        them, as by default."""
        return []

    async def exec(self, *command: str) -> Any:
        """Execute a command in the sandbox. Returns a ContainerProcess-like object with stdout, stderr, wait()."""
        raise NotImplementedError(f"{self.__class__.__name__} does not support exec")

    async def exec_with_output(self, *args: str) -> tuple[int, str, str]:
        """Execute command and return (exit_code, stdout, stderr)."""
        process = await self.exec(*args)
        stdout, stderr = await asyncio.gather(process.stdout.read(), process.stderr.read())
        exit_code = await process.wait()
        return exit_code, stdout.decode(), stderr.decode()

    async def write_file_from_object(self, object_url: str, destination_path: str) -> None:
        """Write the object store's object at ``object_url`` into the agent process's filesystem at
        ``destination_path``."""
        raise NotImplementedError(f"{self.__class__.__name__} does not support write_file_from_object")

    async def write_file_from_url(self, url: str, destination_path: str) -> None:
        """Download an HTTP(S) URL into the agent process's filesystem at destination_path."""
        raise NotImplementedError(f"{self.__class__.__name__} does not support write_file_from_url")

    async def write_file_from_text(self, content: str, destination_path: str) -> None:
        """Write inline text content into the agent process's filesystem at destination_path."""
        raise NotImplementedError(f"{self.__class__.__name__} does not support write_file_from_text")


class VmSandbox(Sandbox):
    """VM-style sandbox with a Docker daemon and shell access inside."""

    _VM_READY_TIMEOUT = 180
    _VM_READY_POLL_INTERVAL = 5

    @property
    def container_name(self) -> str:
        """Docker name of the agent container this sandbox runs. Fixed ``agent-api`` by default —
        one agent per VM, so callers can find it by name. A backend that packs multiple agents onto
        one Docker host (the local sandbox) overrides this per-sandbox so they don't collide and
        teardown removes only its own container."""
        return "agent-api"

    async def exec_script(self, script: str, *, max_retries: int = 0) -> str:
        """Execute a bash script in the sandbox.

        Set ``max_retries`` > 0 only for idempotent scripts. Retries are gated
        on exit code -1, which a provider's exec client returns when the server
        closes the websocket without sending an exit frame (e.g. a control
        plane wrapping a transient port-forward 500 as a generic error). Real
        script failures (positive exit codes) raise immediately.
        """
        for attempt in range(max_retries + 1):
            exit_code, stdout, stderr = await self.exec_with_output("sudo", "bash", "-c", script)
            if exit_code == 0:
                return stdout
            if exit_code != -1 or attempt == max_retries:
                raise (ExecDroppedError if exit_code == -1 else RuntimeError)(
                    f"Script failed (exit {exit_code}):\nstdout: {stdout[-1500:]}\nstderr: {stderr[-1500:]}")
            backoff = 2 ** attempt
            logger.warning(
                f"exec_script exit -1 (transient server error), retrying in {backoff}s "
                f"(attempt {attempt + 1}/{max_retries + 1}); stderr tail: {stderr[-200:]!r}"
            )
            await asyncio.sleep(backoff)
        raise AssertionError("unreachable")

    async def setup_vm_for_gateway(self, exposed_ports: Optional[list[int]] = None) -> None:
        """Wait for VM and open firewall ports. Docker is pre-installed in the containerdisk image."""
        await self.wait_for_vm()
        if exposed_ports:
            logger.info("Configuring firewall for exposed ports...")
            for port in exposed_ports:
                await self.exec_script(f"iptables -I INPUT -p tcp --dport {port} -j ACCEPT || true")

    async def wait_for_vm(self) -> None:
        """Poll until the VM's /exec endpoint is reachable, bounded by
        ``_VM_READY_TIMEOUT`` wall-clock seconds."""
        logger.info(
            f"Waiting for VM /exec to become reachable "
            f"(budget {self._VM_READY_TIMEOUT}s wall-clock)..."
        )
        deadline = time.monotonic() + self._VM_READY_TIMEOUT
        attempts = 0
        last_err: BaseException | None = None
        while time.monotonic() < deadline:
            attempts += 1
            try:
                # Probe both bash and the Docker data dir — confirms /exec is
                # routing, the rootfs is mounted, and Docker is installed
                # before the deploy starts loading images into the daemon.
                await self.exec_script("ls /var/lib/docker > /dev/null && echo ready")
                elapsed = self._VM_READY_TIMEOUT - max(0.0, deadline - time.monotonic())
                logger.info(f"VM /exec reachable after {elapsed:.0f}s ({attempts} attempts)")
                return
            except Exception as e:
                last_err = e
            # Sleep is unconditional (every iteration); the log just throttles
            # to one line per 5 attempts so the deploy log isn't flooded.
            if attempts % 5 == 0:
                elapsed = self._VM_READY_TIMEOUT - max(0.0, deadline - time.monotonic())
                logger.info(
                    f"  Still waiting for VM /exec... ({elapsed:.0f}s elapsed, "
                    f"{attempts} attempts)"
                )
            await asyncio.sleep(self._VM_READY_POLL_INTERVAL)
        raise RuntimeError(
            f"VM {self.sandbox_id} /exec not reachable after "
            f"{self._VM_READY_TIMEOUT}s wall-clock ({attempts} attempts; "
            f"last error: {type(last_err).__name__}: {last_err}) — "
            f"platform reports Running but /exec proxy not routing to the VM"
        )

    async def load_docker_images(self, artifacts: list) -> None:
        """Put each DockerImageArtifact's image on the VM: a tar.gz is loaded, a build context built, an image with a
        digest pulled by it (``pull_published``), and the rest pulled by name; a tar.gz for another platform is built
        from its context instead. One the VM can't get or run (``load_problems``) is refused before anything loads."""
        if not artifacts:
            return
        await self._refuse_on_shared_box("load images under their own names")
        if problems := self.load_problems(artifacts):
            raise RuntimeError(f"Can't load images: {'; '.join(problems)}")
        built = [artifact for artifact in artifacts if artifact.context_only or artifact.rebuilt_for(self.platform)]
        if tarballs := [artifact for artifact in artifacts
                        if artifact.tar_gz_object_url and not artifact.rebuilt_for(self.platform)]:
            await self._load_tarballs(tarballs)
        if pulled := [artifact.image_name for artifact in artifacts
                      if not artifact.tar_gz_object_url and not artifact.context_only and not artifact.image_digest]:
            await self.pull_images(pulled)
        if built:
            await self.build_images(built)
        if published := [artifact for artifact in artifacts if artifact.image_digest]:
            await self._pull_or_build(published)

    async def _refuse_on_shared_box(self, what: str) -> None:
        """Raise if this is a shared box: only a slot's stack runs there, from images its own load tagged for it
        (``load_slot_images``), inside its walls and cgroup, never a container started beside the slots."""
        if await self.is_shared_box():
            raise RuntimeError(f"Can't {what} on shared box {self.sandbox_id}: only a slot's own stack runs there, "
                               "from the images load_slot_images tags for it")

    async def load_slot_images(self, artifacts: list, layout: StackLayout) -> dict[str, str]:
        """Put each image a slot of a shared box runs on the box, as ``load_docker_images`` does, and return each
        ``image_name``'s tag: a new one under ``layout``'s ``slot_image_prefix``, given to it alone, which nothing a
        slot supplies can name and the slot's teardown removes. A tar.gz loads under that tag only, never the names its
        manifest lists; a pulled image is tagged from its digest. Registry logins go to a Docker config of this load's
        own, removed with it, so no other slot pulls with them. An image the box would build is refused, since a
        build's RUN commands needn't run under gVisor or inside the walls. When a load fails, the others still run to
        their end before it raises, so the slot's teardown that follows finds every tag they made."""
        if not artifacts:
            return {}
        if problems := self.load_problems(artifacts):
            raise RuntimeError(f"Can't load images: {'; '.join(problems)}")
        if built := [artifact.image_name for artifact in artifacts
                     if artifact.context_only or artifact.rebuilt_for(self.platform)]:
            raise RuntimeError(f"Can't build {', '.join(built)} on shared box {self.sandbox_id}: a build's RUN commands "
                               "may run outside gVisor and the walls between slots, so a slot runs only images it can "
                               "load or pull")
        sources: dict[str, tuple] = {}
        for artifact in artifacts:
            source = (artifact.tar_gz_object_url, artifact.pinned_name)
            if sources.setdefault(artifact.image_name, source) != source:
                raise RuntimeError(f"Two images to load on shared box {self.sandbox_id} are both named "
                                   f"{artifact.image_name}")
        unique = {artifact.image_name: artifact for artifact in artifacts}
        tags = {name: f"{layout.slot_image_prefix}{uuid.uuid4().hex}:latest" for name in unique}
        async with self.secret_dir() as docker_config:
            docker = f"docker --config {shlex.quote(docker_config)}"
            registry = [artifact for artifact in unique.values() if not artifact.tar_gz_object_url]
            await self._log_in([artifact.pinned_name for artifact in registry], docker_config=docker_config)
            loads = await asyncio.gather(
                *(self._load_slot_tarball(artifact, tags[name]) for name, artifact in unique.items()
                  if artifact.tar_gz_object_url),
                *(_pull_slot_image(self, artifact, docker, tags[artifact.image_name]) for artifact in registry),
                return_exceptions=True,
            )
        if failed := next((load for load in loads if isinstance(load, BaseException)), None):
            raise failed
        return tags

    async def _load_slot_tarball(self, artifact, tag: str) -> None:
        """Load ``artifact``'s tar.gz under ``tag`` alone (``_RETAG_IMAGE_TARBALL``)."""
        tmp_tar = f"/tmp/_slot_image_{uuid.uuid4().hex}.tar.gz"
        try:
            await self._download_object_to_vm(artifact.tar_gz_object_url, tmp_tar)
            await self.exec_script(f"set -o pipefail; gunzip -c {shlex.quote(tmp_tar)} | python3 -c "
                                   f"{shlex.quote(_RETAG_IMAGE_TARBALL)} {shlex.quote(tag)} | docker load")
        finally:
            await self._remove_vm_temp_file(tmp_tar)
        exit_code, _, stderr = await self.exec_with_output("sudo", "docker", "image", "inspect", tag)
        if exit_code != 0:
            raise RuntimeError(f"{artifact.image_name}'s tarball loaded no image tagged {tag}: {stderr.strip()}")

    async def _pull_or_build(self, artifacts: list) -> None:
        """``pull_published`` each image, and build each it couldn't pull from its build context."""
        if not (unpulled := await self.pull_published(artifacts)):
            return
        try:
            await self.build_images([artifact for artifact, _ in unpulled])
        except RuntimeError as e:
            why = "; ".join(f"{artifact.pinned_name}: {reason}" for artifact, reason in unpulled)
            raise RuntimeError(f"Couldn't pull {why}. {e}") from e

    async def pull_published(self, artifacts: list) -> list[tuple[Any, str]]:
        """Pull each image by its digest, concurrently, after logging in to each registry the image store holds
        credentials for, as ``pull_images`` does, and tag it with its ``image_name``, which its containers start from;
        return each the VM couldn't pull, with why, for it to build from its build context instead. An image of a
        registry the VM couldn't log in to isn't pulled, and is returned with why."""
        refused = await self._log_in([artifact.pinned_name for artifact in artifacts], tolerate=True)
        unpulled = [(artifact, refused[host]) for artifact in artifacts
                    if (host := registry_host_from_ref(artifact.pinned_name)) in refused]
        for artifact, reason in unpulled:
            logger.warning("Couldn't pull %s on %s, so it's built from its build context: %s", artifact.pinned_name,
                           self.sandbox_id, reason)
        artifacts = [artifact for artifact in artifacts if registry_host_from_ref(artifact.pinned_name) not in refused]
        results = await asyncio.gather(*(_pull_published(self, artifact) for artifact in artifacts),
                                       return_exceptions=True)
        for artifact, result in zip(artifacts, results, strict=True):
            if isinstance(result, RuntimeError):
                reason = _last_output_line(str(result))
                logger.warning("Couldn't pull %s on %s, so it's built from its build context: %s", artifact.pinned_name,
                               self.sandbox_id, reason)
                unpulled.append((artifact, reason))
            elif isinstance(result, BaseException):
                raise result
        return unpulled

    def load_problems(self, artifacts: list) -> list[str]:
        """Why this VM can't get or run each DockerImageArtifact it can't, as ``load_docker_images`` refuses them: one
        to pull from a registry on this machine when the VM isn't on it, one with no tar.gz whose name names no
        registry, or one built for another platform than its own with no build context beside it."""
        return [problem for artifact in artifacts
                if (problem := artifact.load_problem(on_this_machine=self.ON_THIS_MACHINE, platform=self.platform))]

    async def build_images(self, artifacts: list) -> None:
        """Build each image from its build context, one build at a time, so heavy builds don't contend for one VM;
        images with the same ``source_digest`` share a build. The build pulls its base images and packages itself, so
        a network policy restricting egress must allow them; only the context's download is let through. A build that
        fails other than in a RUN command runs once more."""
        await self._refuse_on_shared_box("build images")
        builds: dict[str, list] = {}
        for artifact in artifacts:
            builds.setdefault(artifact.source_digest or artifact.build_context_object_url, []).append(artifact)
        for images in builds.values():
            await self._build_image(images)

    async def _build_image(self, images: list) -> None:
        """Download the context ``images`` share, extract it, and ``docker build`` it, tagged with each image's name,
        for the platform it records, or this VM's when it records none or its tar.gz is for another. The work folder is
        this build's own, since a host can run builds of one context at once: two of the local provider's sandboxes, or
        two deploys onto one VM."""
        first = images[0]
        names = list(dict.fromkeys(image.image_name for image in images))
        work = f"/tmp/agent-env-build-{uuid.uuid4().hex}"
        own = first.platform is None or first.rebuilt_for(self.platform)
        platform = (self.platform if own else first.platform) or DEFAULT_BUILD_PLATFORM
        tags = " ".join(f"-t {shlex.quote(name)}" for name in names)
        logger.info(f"Building {', '.join(names)} from its build context, for {platform}...")
        await self.exec_script(f"rm -rf {work} && mkdir -p {work}/context")
        try:
            await self.load_object_file(first.build_context_object_url, f"{work}/context.tar.gz")
            # At extraction times, not the stored ones: BuildKit reuses a file it sent from a folder of the same name
            # when its path, size and time match, so a changed file keeping its size would build as the old one.
            await self.exec_script(f"tar -xzmf {work}/context.tar.gz -C {work}/context")
            await _once_more(
                self,
                f"cd {work}/context && docker build --platform {shlex.quote(platform)} "
                f"-f {shlex.quote(first.dockerfile_path)} {tags} .",
                f"Building {', '.join(names)}",
                unless=_RUN_FAILED,
            )
        except RuntimeError as e:
            raise RuntimeError(f"Building {', '.join(names)} from its build context failed: {e}") from e
        finally:
            try:
                await self.exec_script(f"rm -rf {work}")
            except Exception as e:  # the VM may be gone; the folder goes with it
                logger.warning(f"Could not remove {work} on {self.sandbox_id}: {e}")

    async def _load_tarballs(self, artifacts: list) -> None:
        """Load the images of ``artifacts``, each with a tar.gz, in parallel."""
        await self._load_docker_images(artifacts, await self._signed_image_urls(artifacts))

    async def pull_images(self, image_names: list[str]) -> None:
        """``docker pull`` each of ``image_names``, concurrently, after logging in to each registry the image store
        holds credentials for: once per registry, since minting a login can be a network round trip. Each pull runs
        once more if it fails, and the first to fail again cancels the rest, since one that stalls would otherwise hold
        the failure back; the command a cancelled exec started keeps running on the VM until it ends or the VM does. A
        network policy restricting egress isn't widened for them: it must allow the registries itself."""
        await self._refuse_on_shared_box("pull images under their own names")
        image_names = list(dict.fromkeys(image_names))
        await self._log_in(image_names)
        pulls = [asyncio.ensure_future(_pull(self, image_name)) for image_name in image_names]
        try:
            await asyncio.gather(*pulls)
        except BaseException:
            for pull in pulls:
                pull.cancel()
            await asyncio.gather(*pulls, return_exceptions=True)
            raise

    async def _log_in(self, refs: list[str], *, tolerate: bool = False,
                      docker_config: str | None = None) -> dict[str, str]:
        """``docker login`` to each registry of ``refs`` the image store holds credentials for, once per registry,
        since minting a login can be a network round trip; a registry it holds none for, a public one, is left alone.
        With ``tolerate``, each registry whose login failed is returned with why rather than raised, for a caller that
        has another way to its images. The logins go to ``docker_config`` when given, else Docker's own config."""
        store = get_config().get_image_store()
        one_per_registry = {registry_host_from_ref(ref): ref for ref in reversed(refs)}
        refused = {}
        for host, ref in one_per_registry.items():
            try:
                auth = await asyncio.to_thread(store.auth, ref)
                if auth is not None:
                    await self.docker_login(auth, docker_config=docker_config)
            except Exception as e:
                if not tolerate:
                    raise
                refused[host] = f"logging in to {host} failed: {e}"
        return refused

    @staticmethod
    async def _signed_image_urls(artifacts: list) -> list[str | None]:
        """Each image tarball's signed URL, or None where the store cannot sign one. Signed
        concurrently and off the event loop, since a remote signer is a network round trip."""
        logger.info(f"Loading {len(artifacts)} Docker image(s) into the sandbox...")
        config = get_config()
        slots = _sign_slots.setdefault(asyncio.get_running_loop(), asyncio.Semaphore(_CONCURRENT_SIGNS))
        failed = False

        async def sign(artifact) -> str | None:
            nonlocal failed
            async with slots:
                if failed:
                    return None
                try:
                    store = config.get_object_store_at(artifact.tar_gz_object_url)
                    return await asyncio.to_thread(store.signed_get_url, artifact.tar_gz_object_url)
                except BaseException:
                    failed = True
                    raise

        return list(await asyncio.gather(*(sign(artifact) for artifact in artifacts)))

    async def _load_docker_images(self, artifacts: list, signed_urls: list[str | None]) -> None:
        load_commands = []
        for idx, (artifact, signed) in enumerate(zip(artifacts, signed_urls, strict=True)):
            tmp_tar = f"/tmp/_docker_image_{self.sandbox_id}_{idx}.tar.gz"
            if signed is not None:
                # Download to a file first (retry-safe with -o); a `curl | ... docker load`
                # pipe can't be retried without corrupting the stream (curl won't rewind).
                load_commands.append(
                    f"(curl -fsSL {CURL_RETRY_FLAGS} {shlex.quote(signed)} -o {shlex.quote(tmp_tar)} "
                    f"&& gunzip -c {shlex.quote(tmp_tar)} | docker load && rm -f {shlex.quote(tmp_tar)})"
                )
            else:
                await self._download_object_to_vm(artifact.tar_gz_object_url, tmp_tar)
                load_commands.append(
                    f"(gunzip -c {shlex.quote(tmp_tar)} | docker load && rm -f {shlex.quote(tmp_tar)})"
                )
            logger.info(f"  Queued: {artifact.image_name}")
        await self.exec_script(" & ".join(load_commands) + " & wait", max_retries=2)

        logger.info("Verifying Docker images...")
        exit_code, stdout, stderr = await self.exec_with_output("sudo", "docker", "images")
        if exit_code != 0:
            raise RuntimeError(f"docker images failed: {stderr}")
        for artifact in artifacts:
            base_name = artifact.image_name.split(":")[0]
            if base_name not in stdout:
                raise RuntimeError(f"{artifact.image_name} image not found. stdout: {stdout}")
        logger.info("  All images loaded successfully")

    async def load_object_file(self, object_url: str, destination_path: str) -> None:
        """Download the object store's object at ``object_url`` onto the VM host at ``destination_path``."""
        await self._download_object_to_vm(object_url, destination_path)

    async def _download_object_to_vm(self, object_url: str, vm_path: str) -> None:
        """Place object_url onto the VM host at vm_path, backend-agnostically."""
        object_store = get_config().get_object_store_at(object_url)
        signed = await asyncio.to_thread(object_store.signed_get_url, object_url)
        if signed is not None:
            await self.exec_script(f"curl -fsSL {CURL_RETRY_FLAGS} {shlex.quote(signed)} -o {shlex.quote(vm_path)}")
        else:
            await self._write_unsigned_object(object_store, object_url, vm_path)

    async def _write_unsigned_object(self, object_store: ObjectStore, object_url: str, vm_path: str) -> None:
        """Place an object the store cannot sign a URL for: pushed over exec, a chunk per exec."""
        await push_object_over_exec(self, object_store, object_url, vm_path)

    async def _exec_with_stdin(self, script: str, stdin: AsyncIterator[bytes]) -> tuple[int, str, str]:
        """Run ``script`` with bash on the VM host, its standard input the bytes ``stdin`` yields, and return (exit_code,
        stdout, stderr). A sandbox whose exec takes stdin implements it, and pushes objects with
        ``push_object_over_stdin``."""
        raise NotImplementedError(f"{self.__class__.__name__} does not take stdin on exec")

    async def _remove_vm_temp_file(self, *vm_paths: str) -> None:
        try:
            await self.exec_script(f"rm -f {' '.join(shlex.quote(p) for p in vm_paths)}")
        except Exception as e:
            logger.warning(f"Best-effort cleanup of {', '.join(vm_paths)} failed (ignored): {e}")

    async def docker_cp(self, source: str, destination: str, *, remove_source: bool = False) -> None:
        """``docker cp source destination``, one side ``container:path``. The paths go as arguments, not
        script text, so a sandbox that maps its paths (the local one maps /app) maps only the host side.
        ``remove_source`` deletes the copied host file in the same exec.

        Into a container that runs under gVisor (``runsc``, as on a shared box), the files go as a tar stream through
        ``docker exec``, extracted by the container's own ``tar`` and owned by root as ``docker cp`` leaves them:
        gVisor never sees a file ``docker cp`` writes into a running container. As ``docker cp`` does, a file whose
        destination is a directory there goes into it under its own name, and a ``dir/.`` source's contents go into
        its destination."""
        exit_code, stdout, stderr = await self.exec_with_output(
            "sudo", "bash", "-c", _DOCKER_CP, "docker-cp", source, destination, "1" if remove_source else "0"
        )
        if exit_code != 0:
            raise RuntimeError(
                f"docker cp {source} {destination} failed (exit {exit_code}):\nstdout: {stdout[-1500:]}\nstderr: {stderr[-1500:]}"
            )

    async def copy_trust_dir_into_container(self, trust_dir: Path, container: str, destination: str) -> None:
        """Install the local transfer CA's files, ``trust_dir`` on this machine, at ``destination`` in ``container`` on
        this VM's Docker: through the VM, where the container is."""
        vm_dir = self._staging_path("trust", container)
        await self.exec_script(f"mkdir -p {shlex.quote(vm_dir)}")
        try:
            for path in sorted(trust_dir.iterdir()):
                await self.write_host_file(await asyncio.to_thread(path.read_bytes), f"{vm_dir}/{path.name}")
            await self.docker_cp(f"{vm_dir}/.", f"{container}:{destination}")
        finally:
            await self.exec_script(f"rm -rf {shlex.quote(vm_dir)}")

    async def _copy_into_container(self, vm_path: str, destination_path: str, container: str | None = None) -> None:
        """Into ``container``, an agent's that install_agent put in one of its own, else the sandbox's agent container."""
        container = container or self.container_name
        parent = os.path.dirname(destination_path)
        if parent:
            await self.exec_script(f"docker exec -u 0 {shlex.quote(container)} mkdir -p {shlex.quote(parent)}")
        await self.docker_cp(vm_path, f"{container}:{destination_path}")

    @staticmethod
    def _staging_path(kind: str, destination_path: str) -> str:
        """Where one write is staged on the VM host: unique per call, since sandboxes can share a
        host's /tmp, as local ones do."""
        return f"/tmp/_{kind}_{uuid.uuid4().hex[:12]}_{destination_path.replace('/', '_').lstrip('_')}"

    async def write_file_from_object(self, object_url: str, destination_path: str, container: str | None = None) -> None:
        vm_path = self._staging_path("obj", destination_path)
        try:
            await self.load_object_file(object_url, vm_path)
            await self._copy_into_container(vm_path, destination_path, container)
        finally:
            await self._remove_vm_temp_file(vm_path)

    async def write_file_from_url(self, url: str, destination_path: str, container: str | None = None) -> None:
        vm_path = self._staging_path("url", destination_path)
        try:
            await self.exec_script(f"curl -fsSL {CURL_RETRY_FLAGS} {shlex.quote(url)} -o {shlex.quote(vm_path)}")
            await self._copy_into_container(vm_path, destination_path, container)
        finally:
            await self._remove_vm_temp_file(vm_path)

    # One exec_script is a single `bash -c <script>` arg, capped by Linux MAX_ARG_STRLEN
    # (128 KiB); 96 KiB leaves room for the printf wrapper.
    _WFT_CHUNK_BYTES = 96 * 1024
    # How many execs carry one object pushed onto the host at once, chunks or segments. A provider whose execs scale
    # differently sets its own.
    _PUSHES_IN_FLIGHT = 8

    async def _write_bytes_to_vm_path(self, data: bytes, vm_path: str) -> None:
        """Stream bytes from agent-env onto the VM host at vm_path (base64 over exec)."""
        encoded = base64.b64encode(data).decode()
        if len(encoded) <= self._WFT_CHUNK_BYTES:
            await self.exec_script(f"base64 -d <<'ENDB64' > {shlex.quote(vm_path)}\n{encoded}\nENDB64")
            return
        # Too big for one heredoc arg: append the (shell-safe) base64 in bounded chunks, then decode it from stdin,
        # since macOS's base64, a local sandbox's host's there, takes no file argument.
        vm_b64 = f"{vm_path}.b64"
        await self.exec_script(f": > {shlex.quote(vm_b64)}")
        for i in range(0, len(encoded), self._WFT_CHUNK_BYTES):
            await self.exec_script(f"printf '%s' {shlex.quote(encoded[i:i + self._WFT_CHUNK_BYTES])} >> {shlex.quote(vm_b64)}")
        await self.exec_script(f"base64 -d < {shlex.quote(vm_b64)} > {shlex.quote(vm_path)} && rm -f {shlex.quote(vm_b64)}")

    async def write_host_file(self, data: bytes, vm_path: str) -> None:
        """Write bytes to vm_path on the VM host itself, not into the agent container."""
        parent = os.path.dirname(vm_path)
        if parent:
            await self.exec_script(f"mkdir -p {shlex.quote(parent)}")
        await self._write_bytes_to_vm_path(data, vm_path)

    async def docker_login(self, auth: RegistryAuth, *, docker_config: str | None = None) -> None:
        """Sign the VM host's Docker in to ``auth``'s registry, the password read from a secret file, the login kept in
        ``docker_config`` when given."""
        config = f"--config {shlex.quote(docker_config)} " if docker_config else ""
        async with self.secret_dir() as secrets:
            await self.write_secret_file(auth.password.encode(), f"{secrets}/password")
            await self.exec_script(
                f"docker {config}login --username {shlex.quote(auth.username)} --password-stdin {shlex.quote(auth.registry)} "
                f"< {shlex.quote(f'{secrets}/password')}"
            )

    @contextlib.asynccontextmanager
    async def secret_dir(self) -> AsyncIterator[str]:
        """A directory on the VM host only its owner can open, under a name no one can guess, removed on the way out."""
        path = (await self.exec_script("mktemp -d")).strip()
        try:
            yield path
        finally:
            try:
                await self.exec_script(f"rm -rf {shlex.quote(path)}")
            except Exception as e:
                logger.warning(f"Removing {path} failed (ignored): {e}")

    async def write_secret_file(self, data: bytes, vm_path: str, *, max_retries: int = 0) -> None:
        """Write a secret to ``vm_path`` on the VM host: over the exec's stdin when this sandbox takes it, else through
        ``write_host_file``, which keeps it off the command line only where the provider writes files through an API.
        Either is written again after an exec that ended with no exit code, up to ``max_retries`` times."""
        async def once() -> AsyncIterator[bytes]:
            yield data

        for attempt in range(max_retries + 1):
            try:
                exit_code, stdout, stderr = await self._exec_with_stdin(f"cat > {shlex.quote(vm_path)}", once())
            except NotImplementedError:
                try:
                    await self.write_host_file(data, vm_path)
                    return
                except ExecDroppedError as dropped:
                    exit_code, stdout, stderr = -1, "", str(dropped)
            if exit_code == 0:
                return
            if exit_code != -1 or attempt == max_retries:
                raise RuntimeError(f"Writing {vm_path} failed (exit {exit_code}): {(stderr or stdout)[-1500:]}")
            await asyncio.sleep(2 ** attempt)

    async def write_file_from_text(self, content: str, destination_path: str, container: str | None = None) -> None:
        vm_path = self._staging_path("wft", destination_path)
        try:
            await self._write_bytes_to_vm_path(content.encode(), vm_path)
            await self._copy_into_container(vm_path, destination_path, container)
        finally:
            await self._remove_vm_temp_file(vm_path, f"{vm_path}.b64")


def port_bindings(host_ips: Iterable[str], host_port: int, container_port: int) -> list[str]:
    """Docker publish specs for one port: one per host IP, or a bare one (every interface) when there are none."""
    return [f"{ip}:{host_port}:{container_port}" for ip in host_ips] or [f"{host_port}:{container_port}"]


async def _once_more(sandbox: VmSandbox, script: str, what: str, *, unless: tuple[str, ...] = ()) -> str:
    """Run ``script``, and again after ``_REGISTRY_RETRY_SECONDS`` if it fails with an error containing none of
    ``unless``; return its output."""
    try:
        return await sandbox.exec_script(script)
    except RuntimeError as e:
        if any(marker in str(e) for marker in unless):
            raise
        logger.warning("%s on %s failed; trying once more in %ss: %s", what, sandbox.sandbox_id,
                       _REGISTRY_RETRY_SECONDS, _last_output_line(str(e)))
        await asyncio.sleep(_REGISTRY_RETRY_SECONDS)
        return await sandbox.exec_script(script)


def _last_output_line(error: str) -> str:
    """The last line of an ``exec_script`` error that says something, past its empty ``stdout:``/``stderr:`` labels."""
    lines = (line.removeprefix("stdout: ").removeprefix("stderr: ").strip() for line in reversed(error.splitlines()))
    return next((line for line in lines if line), "")


async def _pull_published(sandbox: VmSandbox, artifact, *, docker: str = "docker", tag: str | None = None) -> None:
    """``docker pull`` ``artifact``'s image by its digest and tag it with ``tag``, by default its ``image_name``. A
    registry that rate-limits the VM is asked again after each of ``_RATE_LIMIT_WAITS_SECONDS``."""
    pinned = artifact.pinned_name
    for wait in (*_RATE_LIMIT_WAITS_SECONDS, None):
        try:
            await _once_more(sandbox, f"{docker} pull {shlex.quote(pinned)}", f"Pulling {pinned}",
                             unless=("no matching manifest",))
            break
        except RuntimeError as e:
            if wait is None or not any(marker in str(e).lower() for marker in _RATE_LIMITED):
                raise
            logger.warning("%s rate-limited the pull of %s on %s; trying again in %ss", registry_host_from_ref(pinned),
                           pinned, sandbox.sandbox_id, wait)
            await asyncio.sleep(wait)
    await sandbox.exec_script(f"{docker} tag {shlex.quote(pinned)} {shlex.quote(tag or artifact.image_name)}")


async def _pull_slot_image(sandbox: VmSandbox, artifact, docker: str, tag: str) -> None:
    """Pull ``artifact``'s image with ``docker`` and tag it ``tag`` from its digest, never from a tag another slot's
    load could have moved meanwhile: the digest it records or its name pins, or, for one with neither, the one the pull
    reports."""
    if artifact.image_digest or "@" in artifact.image_name:
        await _pull_published(sandbox, artifact, docker=docker, tag=tag)
        return
    output = await _pull(sandbox, artifact.image_name, docker=docker)
    if not (digest := _PULLED_DIGEST.search(output)):
        raise RuntimeError(f"Pulling {artifact.image_name} reported no digest to tag it from: {output[-500:]}")
    await sandbox.exec_script(f"{docker} tag {shlex.quote(f'{artifact.image_name}@{digest[1]}')} {shlex.quote(tag)}")


async def _pull(sandbox: VmSandbox, image_name: str, *, docker: str = "docker") -> str:
    """``docker pull image_name``, once more if it fails, and its output. An image built for linux/amd64 only has
    nothing for an arm64 host (an Apple Silicon Mac running the local provider), so that pull falls back to the amd64
    image, which the host's Docker runs emulated."""
    try:
        return await _once_more(sandbox, f"{docker} pull {shlex.quote(image_name)}", f"Pulling {image_name}",
                                unless=("no matching manifest",))
    except RuntimeError as e:
        if "no matching manifest" not in str(e):
            raise
        logger.warning("%s has no image for this host's platform; pulling linux/amd64, which runs emulated", image_name)
        return await _once_more(sandbox, f"{docker} pull --platform linux/amd64 {shlex.quote(image_name)}",
                                f"Pulling {image_name} for linux/amd64")


def into_container(container: str | None) -> dict[str, str]:
    """A write's ``container=``: given only for an agent install_agent put in a container of its own, which only a VM
    sandbox hosts, so every other write reaches its sandbox as it always has."""
    return {"container": container} if container else {}


async def stage_files_into_container(
    sandbox: Sandbox, file_artifacts: dict[str, Any], destination: str, container: str | None = None,
    on_host: bool = False,
) -> dict[str, str]:
    """Write each object-store file into the sandbox's container under ``destination``; returns ``{name: path}``.
    A VM-backed sandbox stages through its host into ``container``, by default its ``container_name``, or, ``on_host``,
    onto the host itself, for an agent install_agent put there; a container sandbox is written directly."""
    loaded: dict[str, str] = {}
    dirs_to_make: set[str] = {destination}
    for filename in file_artifacts:
        validate_relative_filename(filename)
        dest_path = posixpath.join(destination, filename)
        dirs_to_make.add(posixpath.dirname(dest_path))
        loaded[filename] = dest_path

    for d in sorted(dirs_to_make):
        if on_host:
            await sandbox.exec_script(f"mkdir -p {shlex.quote(d)}")
        elif isinstance(sandbox, VmSandbox):
            await sandbox.exec_script(
                f"docker exec -u 0 {shlex.quote(container or sandbox.container_name)} mkdir -p {shlex.quote(d)}")
        else:
            await sandbox.exec("mkdir", "-p", d)

    # Bounded so a universe with many files doesn't serialize per-file presign + copy latency.
    sem = asyncio.Semaphore(8)

    async def _stage(filename: str, file_artifact: Any) -> None:
        async with sem:
            logger.info(f"  {file_artifact.object_url} -> {loaded[filename]}")
            if on_host:
                await sandbox.load_object_file(file_artifact.object_url, loaded[filename])
            else:
                await sandbox.write_file_from_object(
                    file_artifact.object_url, loaded[filename], **into_container(container))

    await asyncio.gather(*(_stage(fn, fa) for fn, fa in file_artifacts.items()))
    return loaded


async def read_vm_file(sandbox: VmSandbox, vm_path: str, local_path: str) -> None:
    """Copy ``vm_path`` off the VM host into ``local_path``, a range at a time, base64 over exec, so memory holds only
    the ranges in flight. A range shorter than it should be fails the copy rather than leave a truncated file."""
    quoted = shlex.quote(vm_path)
    reported = (await sandbox.exec_script(f"wc -c < {quoted}")).strip()
    if not reported.isdigit():
        raise RuntimeError(f"the VM reported {reported!r} as the size of {vm_path}; refusing to copy it")
    size = int(reported)
    gate = asyncio.Semaphore(_READS_IN_FLIGHT)
    with open(local_path, "wb") as out:
        out.truncate(size)

        async def copy(offset: int) -> None:
            length = min(_READ_RANGE_BYTES, size - offset)
            async with gate:
                encoded = await sandbox.exec_script(f"tail -c +{offset + 1} {quoted} | head -c {length} | base64")
            data = base64.b64decode(encoded)
            if len(data) != length:
                raise RuntimeError(f"read {len(data)} of {length} bytes at offset {offset} of {vm_path}; "
                                   "refusing a truncated copy")
            out.seek(offset)
            out.write(data)

        copies = [asyncio.ensure_future(copy(offset)) for offset in range(0, size, _READ_RANGE_BYTES)]
        try:
            await asyncio.gather(*copies)
        finally:
            for pending in copies:
                pending.cancel()
            await asyncio.gather(*copies, return_exceptions=True)


async def upload_vm_file(sandbox: VmSandbox, vm_path: str, store: ObjectStore, object_url: str) -> None:
    """Put ``vm_path`` from the VM host into ``store`` at ``object_url``. The VM uploads it to a presigned URL when the
    store signs one; otherwise agent-env copies it off the VM and puts it, since a sandbox can't reach a store on this
    machine."""
    put_url = await asyncio.to_thread(store.signed_put_url, object_url)
    if put_url is not None:
        await sandbox.exec_script(f"curl -fsSL -X PUT --upload-file {shlex.quote(vm_path)} {shlex.quote(put_url)}")
        return
    with tempfile.TemporaryDirectory(prefix="agentenv-vm-file-") as directory:
        local_path = os.path.join(directory, posixpath.basename(vm_path))
        await read_vm_file(sandbox, vm_path, local_path)
        await asyncio.to_thread(store.put_file_at, object_url, local_path)


async def push_object_over_exec(sandbox: VmSandbox, store: ObjectStore, object_url: str, vm_path: str) -> None:
    """Write the object at ``object_url`` to ``vm_path`` on the VM host a chunk per exec, the chunk's base64 in the
    script and written at its offset, ``sandbox._PUSHES_IN_FLIGHT`` execs at once; an object of one chunk goes in a
    single exec. The file is checked against the object's sha256."""
    chunk = _exec_chunk_bytes(sandbox)
    quoted = shlex.quote(vm_path)
    digest = hashlib.sha256()
    with contextlib.closing(await asyncio.to_thread(store.open, object_url)) as source:
        data = await asyncio.to_thread(_read_exactly, source, chunk)
        digest.update(data)
        if len(data) < chunk:
            written = await _write_in_one_exec(sandbox, quoted, data)
        else:
            await sandbox.exec_script(f": > {quoted}")
            await _push_chunks(sandbox, quoted, source, chunk, data, digest)
            written = (await sandbox.exec_script(f"sha256sum {quoted}")).split()[:1]
    _check_written(vm_path, object_url, written, digest.hexdigest())


def _exec_chunk_bytes(sandbox: VmSandbox) -> int:
    """How much of an object one exec's script carries, as base64, within the sandbox's command limit."""
    return max(_PUSH_BLOCK, sandbox._WFT_CHUNK_BYTES // 4 * 3 // _PUSH_BLOCK * _PUSH_BLOCK)


async def _write_in_one_exec(sandbox: VmSandbox, quoted: str, data: bytes) -> list[str]:
    """Write ``data`` as the whole VM file in one exec whose script carries it, and return the sha256 it reports."""
    encoded = shlex.quote(base64.b64encode(data).decode())
    reported = await sandbox.exec_script(f"printf %s {encoded} | base64 -d > {quoted} && sha256sum {quoted}",
                                         max_retries=2)
    return reported.split()[:1]


def _check_written(vm_path: str, object_url: str, written: list[str], expected: str) -> None:
    if written != [expected]:
        raise RuntimeError(f"{vm_path} on the VM doesn't match {object_url}: its sha256 is {written}, the object's "
                           f"{expected}")


async def _push_chunks(
    sandbox: VmSandbox, quoted: str, source: IO[bytes], chunk: int, data: bytes, digest: Any,
) -> None:
    """Write ``data``, the object's first chunk, and every chunk ``source`` has after it, each at its offset."""
    gate = asyncio.Semaphore(sandbox._PUSHES_IN_FLIGHT)
    failed = False

    async def write(offset: int, data: bytes) -> None:
        nonlocal failed
        try:
            encoded = shlex.quote(base64.b64encode(data).decode())
            await sandbox.exec_script(
                f"printf %s {encoded} | base64 -d | dd of={quoted} bs=4096 seek={offset // 4096} conv=notrunc",
                max_retries=2,
            )
        except BaseException:
            failed = True
            raise
        finally:
            gate.release()

    writes: list[asyncio.Future] = []
    try:
        offset = 0
        while not failed and data:
            await gate.acquire()
            if failed:
                gate.release()
                break
            writes.append(asyncio.ensure_future(write(offset, data)))
            offset += len(data)
            data = await asyncio.to_thread(_read_exactly, source, chunk)
            digest.update(data)
        await asyncio.gather(*writes)
    finally:
        for pending in writes:
            pending.cancel()
        await asyncio.gather(*writes, return_exceptions=True)


async def push_object_over_stdin(sandbox: VmSandbox, store: ObjectStore, object_url: str, vm_path: str) -> None:
    """Write the object at ``object_url`` to ``vm_path`` on the VM host over exec stdin. When the store opens it as a
    file, it goes as up to ``sandbox._PUSHES_IN_FLIGHT`` segments at once, all read from that one open file, so one
    version of it; one that fits an exec's script goes in it, since a stdin exec takes more round trips. An object of
    one segment, or any other reader, goes in a single stdin exec. Each segment is written at its offset and checked
    against its sha256 by the exec that writes it."""
    quoted = shlex.quote(vm_path)
    with contextlib.closing(await asyncio.to_thread(store.open, object_url)) as source:
        descriptor = _file_descriptor(source)
        if descriptor is None:
            await _push_segment(sandbox, quoted, lambda size: _read_exactly(source, size), 0, None, whole_file=True)
            return
        size = os.fstat(descriptor).st_size
        if size < _exec_chunk_bytes(sandbox):
            data = await asyncio.to_thread(_reader_at(descriptor, 0), size)
            if len(data) != size:
                raise RuntimeError(f"{object_url} ended {size - len(data)} bytes short; it changed during the push")
            written = await _write_in_one_exec(sandbox, quoted, data)
            _check_written(vm_path, object_url, written, hashlib.sha256(data).hexdigest())
            return
        segment = max(_MIN_SEGMENT_BYTES, -(-size // (sandbox._PUSHES_IN_FLIGHT * _PUSH_BLOCK)) * _PUSH_BLOCK)
        if size <= segment:
            await _push_segment(sandbox, quoted, _reader_at(descriptor, 0), 0, size, whole_file=True)
            return
        await sandbox.exec_script(f": > {quoted}")
        pushes = [
            asyncio.ensure_future(_push_segment(
                sandbox, quoted, _reader_at(descriptor, offset), offset, min(segment, size - offset), whole_file=False))
            for offset in range(0, size, segment)
        ]
        try:
            await asyncio.gather(*pushes)
        finally:
            for pending in pushes:
                pending.cancel()
            await asyncio.gather(*pushes, return_exceptions=True)


async def _push_segment(
    sandbox: VmSandbox, quoted: str, read: Callable[[int], bytes], offset: int, length: int | None, *, whole_file: bool,
) -> None:
    """Stream ``length`` bytes from ``read`` (all it gives when None) into the VM file at ``offset``, and check them.
    A ``whole_file`` segment creates the file, which holds nothing else."""
    digest = hashlib.sha256()

    async def pieces() -> AsyncIterator[bytes]:
        left = length
        while left is None or left > 0:
            data = await asyncio.to_thread(read, _STDIN_PIECE_BYTES if left is None else min(_STDIN_PIECE_BYTES, left))
            if not data:
                if left is not None:
                    raise RuntimeError(f"The object ended {left} bytes short of the segment at offset {offset} of "
                                       f"{quoted}; it changed during the push")
                return
            digest.update(data)
            if left is not None:
                left -= len(data)
            yield base64.b64encode(data)

    if whole_file:
        script = f"base64 -d > {quoted} && sha256sum {quoted}"
    else:
        script = (f"base64 -d | dd of={quoted} bs=4096 seek={offset // 4096} conv=notrunc && "
                  f"tail -c +{offset + 1} {quoted} | head -c {length} | sha256sum")
    code, stdout, stderr = await sandbox._exec_with_stdin(script, pieces())
    if code != 0:
        raise RuntimeError(f"Writing {quoted} at offset {offset} on the VM failed (exit {code}): {stderr[-1500:]}")
    if stdout.split()[:1] != [digest.hexdigest()]:
        raise RuntimeError(f"{quoted} on the VM doesn't match at offset {offset}: its sha256 is {stdout.split()[:1]}, "
                           f"the object's {digest.hexdigest()}")


def _file_descriptor(reader: IO[bytes]) -> int | None:
    """The descriptor of the regular file ``reader`` reads as it is, or None when it reads anything else. A reader that
    transforms what it reads, such as a decompressing one, can still name its file's descriptor, so only a plain file
    reader counts."""
    if not isinstance(reader, (io.BufferedReader, io.FileIO)):
        return None
    try:
        descriptor = reader.fileno()
    except OSError:
        return None
    return descriptor if stat.S_ISREG(os.fstat(descriptor).st_mode) else None


def _reader_at(descriptor: int, offset: int) -> Callable[[int], bytes]:
    """Reads the file ``descriptor`` names from ``offset`` on, by position, so readers of one file don't share a
    file offset."""
    position = offset

    def read(size: int) -> bytes:
        nonlocal position
        parts, got = [], 0
        while got < size and (part := os.pread(descriptor, size - got, position + got)):
            parts.append(part)
            got += len(part)
        position += got
        return b"".join(parts)

    return read


def _read_exactly(reader: IO[bytes], size: int) -> bytes:
    """``size`` bytes of ``reader``, fewer only at its end: a stream may return less than asked for."""
    parts, got = [], 0
    while got < size and (part := reader.read(size - got)):
        parts.append(part)
        got += len(part)
    return b"".join(parts)
