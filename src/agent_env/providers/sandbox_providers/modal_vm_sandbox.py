"""Modal **VM-mode** sandbox provider — runs an entire env on ONE Modal VM sandbox.

This is the Modal analogue of a KubeVirt-style one-VM provider rather than of the
container-per-service ModalSandboxProvider. It provisions a single Modal VM sandbox
(`runtime="vm"` → real Linux kernel + nested Docker),
so the gateway's VM path (`EnvironmentGatewayProvider._deploy_via_vm`) can `docker compose up`
the whole stack (postgres + N MCP servers + gateway) inside one box behind one tunnel.

Deliberately a *separate* class from ModalSandboxProvider (no shared base): the
container provider stays byte-for-byte unchanged, and because this is NOT an instance
of ModalSandboxProvider, `EnvironmentGatewayProvider._deploy_gateway` routes it to `_deploy_via_vm`
(not `_deploy_via_containers`) and the i6pn gate never fires — i6pn is a container-mode
east-west concern and is irrelevant here (one sandbox, one docker bridge).

Only the pure, stateless helpers are reused from modal_sandbox (no class coupling).

With a computer's disk form as its image, ``create_vm`` makes a VM sandbox with nested virtualization whose own image
is the QEMU launcher, with no Docker in it, booting the disk mounted at create from its export on this machine
(``local_docker.disk.exported_disk``), with a thin disk's base and guest file beside it; ``reset_vm`` boots it
afresh in the same sandbox. ``[sandbox.providers.modal_vm]`` takes ``region``, where every sandbox it makes goes, and
``idle_timeout``, in seconds, after which an idle one ends.
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
import re
import secrets
import shlex
import time
from pathlib import PurePosixPath
from typing import TYPE_CHECKING, AsyncIterator, Awaitable, Callable, ClassVar, Optional

import modal

from agent_env.providers.sandbox_providers.modal_sandbox import (
    _MODAL_TAG_KEY,
    SHARED_BOX_MARK,
    SHARED_BOX_MARK_TAG,
    SHARED_BOX_TAG,
    SHARED_BOX_TAG_READ_FAILED_EVENT,
    SHARED_BOXES_ENV,
    UNREAD,
    WALLS_TAG,
    WALLS_VERSION,
    SharedBox,
    SharedBoxMismatch,
    SharedBoxTerminateRefused,
    _ModalProcessAdapter,
    _attribution_tags,
    _ended_output,
    _is_shared_box,
    _last_lines,
    _log_sandbox_started,
    _read_tags,
    _resolve_app_base_name,
    _terminate_by_id,
    _terminate_handle,
    _tunnel_url,
    _modal_network_kwargs,
    _modal_tag_value,
    shared_boxes_enabled,
)
from agent_env.providers.sandbox_providers.modal_image_build import fmt_exc
from agent_env.artifact.artifacts.computer import DISK_BASE_FILE, DISK_FILE, DISK_GUEST_FILE
from agent_env.attribution import Attribution
from agent_env.config import get_config
from agent_env.env.published_images import LAUNCHER_IMAGE, published_digest
from agent_env.providers.sandbox_providers.disk_launcher import LAUNCH, RESET, launcher_variables, reset_input
from agent_env.providers.sandbox_providers.local_docker.disk import exported_disk
from agent_env.providers.sandbox_providers.sandbox import NetworkPolicy, Sandbox, VmSandbox, push_object_over_stdin
from agent_env.providers.sandbox_providers.sandbox_provider import (
    SANDBOX_MODE_VM,
    SHARED_BOX_DEFAULT_TIMEOUT_S,
    ListedSharedBox,
    SandboxNotFoundError,
    SandboxProvider,
)
from agent_env.providers.sandbox_providers.shared_box_walls import apply_walls_firewall
from agent_env.providers.sandbox_providers.slot_limits import SharedBoxSize, check_box_caps, slot_limits_script

if TYPE_CHECKING:
    from agent_env.providers.sandbox_providers.shared_box_selftest import ProbeResult
    from agent_env.store.object_store import ObjectStore

logger = logging.getLogger(__name__)

# Ubuntu 22.04 + Docker engine + the compose v2 plugin baked in — the Modal-native
# equivalent of a KubeVirt containerdisk image with Docker pre-installed,
# matching its OS baseline so the two backends behave alike. Modal builds/caches this
# image (no ECR push / no auth — public base). `docker.io` is the engine; the compose v2
# plugin isn't in Ubuntu's repos, so we drop the release binary into the CLI-plugins dir.
# amd64: Modal VM sandboxes run x86_64, matching the linux-x86_64 compose binary.
_COMPOSE_VERSION = "v2.29.7"
_VM_IMAGE = (
    modal.Image.from_registry("ubuntu:22.04")
    # aria2: object downloads, see _DL_*. python3: the steps that run Python on the VM host
    # (load_artifact expanding an EnvironmentArtifact, run_code on an env). unzip: run_docker_container's
    # .zip build context, unpacked with its files' modes.
    .apt_install("docker.io", "curl", "aria2", "python3", "unzip")
    .run_commands(
        "mkdir -p /usr/local/lib/docker/cli-plugins",
        f"curl -sSL https://github.com/docker/compose/releases/download/{_COMPOSE_VERSION}/"
        "docker-compose-linux-x86_64 -o /usr/local/lib/docker/cli-plugins/docker-compose",
        "chmod +x /usr/local/lib/docker/cli-plugins/docker-compose",
    )
)

# A shared box's image: the VM image, plus gVisor's runsc from a pinned release, its tarball checked against a SHA-512
# pinned here, the one gVisor publishes beside it, and a dockerd config that runs every container under runsc, in a
# user namespace, with no-new-privileges. The userland proxy is off, so a published port is reached only by DNAT
# through FORWARD, where the walls see it. Docker's own address pools include 172.16/12, where Modal's VM resolver is,
# so its networks come from 10.251/16 instead, outside the slot range.
_GVISOR_RELEASE = "20261116.0"
_GVISOR_TARBALL_SHA512 = ("c87d792d5842efb70c38ee822124cfe0821a547715e7abcf3f2b14997cd02784"
                          "edaa0b91e238ec5c27a25a1b9e00bf98113398eb62a0778d8d20d4e222f8b0e0")
_SHARED_BOX_DOCKERD_CONFIG = {
    "default-runtime": "runsc",
    "runtimes": {"runsc": {"path": "/usr/local/bin/runsc", "runtimeArgs": ["--overlay2=none"]}},
    "userns-remap": "default",
    "no-new-privileges": True,
    "userland-proxy": False,
    "default-address-pools": [{"base": "10.251.0.0/16", "size": 24}],
}
_SHARED_BOX_BUILD = (
    f"curl -fsSL https://storage.googleapis.com/gvisor/releases/release/{_GVISOR_RELEASE}/x86_64/gvisor.tar.bz2"
    " -o /tmp/gvisor.tar.bz2"
    f" && echo '{_GVISOR_TARBALL_SHA512}  /tmp/gvisor.tar.bz2' | sha512sum -c -"
    " && tar -xjf /tmp/gvisor.tar.bz2 -C /usr/local/bin && rm /tmp/gvisor.tar.bz2"
    " && /usr/local/bin/runsc --version",
    f"mkdir -p /etc/docker && printf '%s\\n' {shlex.quote(json.dumps(_SHARED_BOX_DOCKERD_CONFIG))}"
    " > /etc/docker/daemon.json",
)
_SHARED_BOX_IMAGE = _VM_IMAGE.apt_install("bzip2").run_commands(*_SHARED_BOX_BUILD)

# The sandbox MAIN process. Two decoupled parts, both for robustness:
#  1. A best-effort log forwarder run as a *child* of this process — NOT a separate `exec`.
#     Modal reaps an exec'd process tree when the exec call returns (that killed an earlier
#     nohup'd forwarder); a child of the everlasting main process is not. It polls
#     `docker ps` and, per container, streams `docker logs -f` (name-prefixed, `sed -u`
#     unbuffered) to THIS process's stdout. Because the forwarder is a child it inherits
#     that stdout, which Modal captures into the dashboard — so logs reach Modal with no
#     intermediate file. There is therefore no second on-disk copy: Docker's own json-file
#     logs (what `docker logs` reads) are the single on-disk copy, and they are size-capped
#     at dockerd start (see _ensure_dockerd_running) so they can't fill the disk. Uses
#     `docker ps -aq` (not `-q`) so containers that have already exited are also followed:
#     `docker logs` persists after exit, and `docker logs -f` on an exited container just
#     dumps its logs and returns. That keeps startup/crash logs of a short-lived or failed
#     service (often the ones you need) instead of dropping them. New containers (compose
#     services / the agent-api container) are picked up by the poll loop as they appear.
#  2. A keepalive that never exits, so liveness is fully decoupled from logging: if the
#     forwarder child dies, this loop keeps the sandbox alive — equivalent to the previous
#     `sleep infinity` main process. Logging can never take the env down.
_MAIN_SCRIPT = r'''
(
  seen=""
  while true; do
    for c in $(docker ps -aq 2>/dev/null); do
      case " $seen " in
        *" $c "*) ;;
        *)
          seen="$seen $c"
          n=$(docker inspect -f '{{.Name}}' "$c" 2>/dev/null | sed 's#^/##')
          ( docker logs -f --tail 200 --timestamps "$c" 2>&1 | sed -u "s/^/[$n] /" ) &
          ;;
      esac
    done
    sleep 3
  done
) &
while true; do sleep 3600; done
'''
_KEEPALIVE_CMD = ("sh", "-c", _MAIN_SCRIPT)
#: Where a computer's disk, compressed, a thin disk's base, compressed too, and its guest file are mounted on the
#: launcher's image: where a disk's own image holds them, as the launcher reads the guest file beside the disk. It
#: expands the disk and the base onto the sandbox's disk.
_MOUNTED_DISK, _MOUNTED_BASE, _MOUNTED_GUEST = f"/{DISK_FILE}.zst", f"/{DISK_BASE_FILE}.zst", f"/{DISK_GUEST_FILE}"
#: Where an android disk's layers are mounted, each as ``<name>.tar.zst``: beside its guest file, where launch-android
#: expands them.
_MOUNTED_FOLDER = str(PurePosixPath(_MOUNTED_GUEST).parent)
#: The platform of a disk's image in the image store, a Windows disk's too: its guest file names the OS it boots.
_DISK_IMAGE_PLATFORM = "linux/amd64"
#: The memory a disk's sandbox has beyond its VM's: QEMU's own, and the sandbox's.
_DISK_HOST_MEMORY_MB = 2048
#: How long a disk's sandbox stays up with no connection open and no command running, when the config sets no
#: ``idle_timeout``: a running QEMU isn't activity, so without one a computer nobody uses lasts its whole timeout.
_DISK_IDLE_TIMEOUT_S = 30 * 60


#: The most bytes of arguments an exec sends as argv (Modal's cap is 64 KiB); a longer one goes over stdin.
_MAX_EXEC_ARG_BYTES = 48 * 1024
#: The size of each write of that argv to stdin.
_STDIN_WRITE_BYTES = 32 * 1024
#: Reads a NUL-separated argv from stdin and runs it, with no input of its own. Linux caps one argument at 128 KiB
#: (MAX_ARG_STRLEN), so a shell's ``-c`` script goes into a file that the shell reads, removes and evals, keeping its $0
#: and $@. Another program's ``-c`` (python3, say) is left as it is.
#: The argv sits between two copies of a token, so a stream cut short fails instead of running.
_FROM_STDIN = (
    'mapfile -d "" -t _ae_argv && [ "${#_ae_argv[@]}" -ge 3 ] && [ "${_ae_argv[0]}" = "${_ae_argv[-1]}" ] || '
    '{ echo "agent-env: the argv on stdin was cut short" >&2; exit 1; }; '
    '_ae_argv=("${_ae_argv[@]:1:${#_ae_argv[@]}-2}"); '
    'if [ "${#_ae_argv[@]}" -ge 3 ] && [ "${_ae_argv[1]}" = -c ] && [ "${_ae_argv[2]:0:1}" != - ] && '
    'case "${_ae_argv[0]##*/}" in bash|sh) true;; *) false;; esac; then '
    '_ae_file=$(mktemp) || exit 1; trap \'rm -f -- "$_ae_file"\' EXIT; '
    'printf %s "${_ae_argv[2]}" > "$_ae_file" || exit 1; '
    r"""_ae_argv[2]="_ae_s=\$(cat -- ${_ae_file@Q} || echo 'exit 1'; echo x); rm -f -- ${_ae_file@Q}; """
    r"""eval \"unset _ae_s; \${_ae_s%x}\""; fi; """
    'shopt -s execfail; exec "${_ae_argv[@]}" </dev/null; _ae_rc=$?; '  # bash 5.1 skips the EXIT trap after a failed exec
    '[ -z "${_ae_file-}" ] || rm -f -- "$_ae_file"; exit "$_ae_rc"'
)


class ModalVmSandbox(VmSandbox):
    """A Modal VM sandbox (runtime="vm") presented through the VmSandbox contract.

    Subclasses VmSandbox so it inherits exec_script / load_docker_images / load_object_file /
    write_file_* unchanged — they are built on exec_with_output ->
    exec + an in-VM Docker daemon, which this class provides. Only the Modal-specific
    pieces (raw exec, terminate, dockerd startup) are implemented here.
    """

    type = "modal_vm"
    # Modal rejects an exec whose command exceeds ~48 KB, well under Linux's MAX_ARG_STRLEN.
    _WFT_CHUNK_BYTES = 32 * 1024

    def __init__(self, sb: modal.Sandbox, tunnel_urls: dict[int, str],
                 network_policy: NetworkPolicy | None = None, shared_box_id: SharedBox = UNREAD,
                 walls: Optional[str] = None):
        self._sb = sb
        self.shared_box_id = shared_box_id
        self._walls = walls
        self.sandbox_id = sb.object_id
        self.tunnel_urls = tunnel_urls
        self.vnc_url = None
        self.mode = SANDBOX_MODE_VM
        self.network_policy = network_policy
        self._download_slots = asyncio.Semaphore(max(1, _dl_setting("PARALLEL_FILES", _DL_PARALLEL_FILES)))
        self._ended: Optional[tuple[list[str], list[str]]] = None

    @property
    def walls_verified(self) -> bool:
        """Whether this is a shared box whose walls passed the self-test of the current WALLS_VERSION, as this handle
        read it: a handle from ``get_sandbox`` never says so, only one from ``create_shared_box`` or ``get_shared_box``."""
        return isinstance(self.shared_box_id, str) and self._walls == WALLS_VERSION

    async def terminate(self) -> None:
        await _terminate_handle(self)

    async def is_shared_box(self) -> bool:
        return await _is_shared_box(self)

    async def exit_status(self) -> Optional[int]:
        return await self._sb.poll.aio()

    async def output_tail(self, lines: int) -> list[str]:
        """The last ``lines`` lines its main process wrote, a disk's launcher with its guest's console, once it has
        exited; none while it runs."""
        if self._ended is None:
            self._ended = await _ended_output(self._sb)
        return _last_lines(self._ended, lines)

    async def exec(self, *command: str):
        # Modal VM sandboxes run as root and have no `sudo`; the inherited VmSandbox
        # helpers prefix commands with "sudo" (sandbox.py). Strip it, exactly like
        # LocalSandbox.exec does, so those helpers work unchanged.
        cmd = [c for c in command if c != "sudo"]
        if sum(len(c.encode()) + 1 for c in cmd) <= _MAX_EXEC_ARG_BYTES:
            process = await self._sb.exec.aio(*cmd, text=False)
            return _ModalProcessAdapter(process)
        # Past Modal's exec limit (a parallel load of many signed image URLs, say), the argv goes over stdin and the
        # sandbox reads it back, as kosa8 does through a file.
        if any("\0" in c for c in cmd):
            raise ValueError("embedded null byte")  # over stdin it would split one argument in two
        process = await self._sb.exec.aio("bash", "-c", _FROM_STDIN, text=False)
        token = secrets.token_hex(16)
        argv = b"".join(c.encode() + b"\0" for c in (token, *cmd, token))
        for i in range(0, len(argv), _STDIN_WRITE_BYTES):
            process.stdin.write(argv[i:i + _STDIN_WRITE_BYTES])
            await process.stdin.drain.aio()
        process.stdin.write_eof()
        await process.stdin.drain.aio()
        return _ModalProcessAdapter(process)

    async def _exec_with_stdin(self, script: str, stdin: AsyncIterator[bytes]) -> tuple[int, str, str]:
        process = await self._sb.exec.aio("bash", "-c", script, text=False)
        async for piece in stdin:
            process.stdin.write(piece)
            await process.stdin.drain.aio()
        process.stdin.write_eof()
        await process.stdin.drain.aio()
        exit_code = await process.wait.aio()
        stdout, stderr = await asyncio.gather(process.stdout.read.aio(), process.stderr.read.aio())
        return exit_code, stdout.decode(), stderr.decode()

    async def _write_unsigned_object(self, object_store: ObjectStore, object_url: str, vm_path: str) -> None:
        """Over stdin, which on Modal carries an object several times as fast as exec arguments do."""
        await push_object_over_stdin(self, object_store, object_url, vm_path)

    async def setup_vm_for_gateway(self, exposed_ports: Optional[list[int]] = None) -> None:
        """Make the VM ready for the gateway deploy.

        Unlike a containerdisk image that auto-starts dockerd via systemd, a Modal VM
        sandbox does not start dockerd on its own, so we start it here. No iptables step to open
        ports: they are exposed via Modal `encrypted_ports` at create time, and Modal has no
        host INPUT chain to open (contrast VmSandbox.setup_vm_for_gateway). A shared box then
        gets the firewall that walls its slots apart, which needs dockerd's DOCKER-USER chain.

        The container-log forwarder is NOT started here — it runs as a child of the
        sandbox main process (see `_MAIN_SCRIPT`) so Modal can't reap it the way it reaps
        a transient `exec`'d process when the exec call returns.
        """
        await self._ensure_dockerd_running()
        if isinstance(self.shared_box_id, str):
            await apply_walls_firewall(self)

    async def wait_for_vm(self) -> None:
        # For a Modal VM, "ready" means the Docker daemon is reachable.
        await self._ensure_dockerd_running()

    async def _ensure_dockerd_running(self) -> None:
        """Start dockerd if needed, then poll `docker info` until ready (non-blocking).

        Idempotent (safe on reconnect). Bounded by the inherited VmSandbox wall-clock
        budget; never blocks the event loop (background-launch + asyncio.sleep poll).
        """
        # Launch dockerd detached only if not already up. `nohup ... &` so it survives
        # the exec session; the `if` keeps this idempotent across reconnects. The
        # --log-driver/--log-opt daemon flags cap the json-file driver via rotation
        # (max-size 30m x max-file 3 => ~90 MB/container, oldest dropped first) so a
        # long-running env's container logs can't fill the 512 GiB rootfs. max-file>=2
        # keeps a buffer of already-written log behind the live `docker logs -f` follower,
        # so a follower briefly behind under load doesn't lose lines at a rotation. Passed
        # as daemon args (not a daemon.json file) so nothing extra is written to disk —
        # this is the single on-disk log copy (`docker logs` reads it; the forwarder
        # streams from it to stdout without a second copy).
        await self.exec_script(
            "if ! docker info >/dev/null 2>&1; then "
            "nohup dockerd "
            "--log-driver json-file --log-opt max-size=30m --log-opt max-file=3 "
            ">/var/log/dockerd.log 2>&1 & fi"
        )
        deadline = time.monotonic() + self._VM_READY_TIMEOUT
        attempts = 0
        while time.monotonic() < deadline:
            attempts += 1
            exit_code, _, _ = await self.exec_with_output("docker", "info")
            if exit_code == 0:
                elapsed = self._VM_READY_TIMEOUT - max(0.0, deadline - time.monotonic())
                logger.info(f"dockerd ready after {elapsed:.0f}s ({attempts} polls)")
                return
            await asyncio.sleep(self._VM_READY_POLL_INTERVAL)
        _, log_tail, _ = await self.exec_with_output("tail", "-n", "40", "/var/log/dockerd.log")
        raise RuntimeError(
            f"dockerd not ready in Modal VM {self.sandbox_id} after {self._VM_READY_TIMEOUT}s "
            f"({attempts} polls); /var/log/dockerd.log tail:\n{log_tail}"
        )

    async def _download_object_to_vm(self, object_url: str, vm_path: str) -> None:
        """Presigned objects go through aria2c (see _DL_*); one a store cannot presign goes over stdin."""
        store = get_config().get_object_store_at(object_url)
        signed = await asyncio.to_thread(store.signed_get_url, object_url)
        signed_at = time.monotonic()
        if signed is None:
            await self._write_unsigned_object(store, object_url, vm_path)
            return

        async def url(attempt: int) -> str:
            if attempt == 1 and time.monotonic() - signed_at < _FRESH_URL_SECONDS:
                return signed
            return await asyncio.to_thread(store.signed_get_url, object_url)

        await self._download_ranged(url, vm_path, label=object_url.rsplit("/", 1)[-1])

    async def _download_ranged(self, url_factory: Callable[[int], Awaitable[str]], vm_path: str, *, label: str) -> None:
        """Run the download script per attempt with the URL ``url_factory`` gives for it; 404 raises,
        anything else retries. The first script to run clears any stale file at ``vm_path``."""
        attempts = max(1, _dl_setting("ATTEMPTS", _DL_ATTEMPTS))
        deadline = _dl_setting("DEADLINE_S", _DL_DEADLINE_S)
        last = "no attempt made"
        ran = False
        async with self._download_slots:
            for attempt in range(1, attempts + 1):
                try:
                    url = await url_factory(attempt)
                except Exception as e:  # a failed re-sign costs this attempt, not the download
                    last = f"attempt {attempt}: signing failed: {type(e).__name__}: {str(e)[:300]}"
                    logger.warning(f"download {label}: {last}")
                    continue
                script = _render_download_script(url, vm_path, fresh=not ran)
                ran = True
                try:
                    stdout = await asyncio.wait_for(self.exec_script(script, max_retries=1), timeout=deadline + 120)
                except (asyncio.TimeoutError, RuntimeError) as e:  # host-side wait expired / exec transport failed
                    last = f"attempt {attempt}: {type(e).__name__}: {str(e)[:300]}"
                    logger.warning(f"download {label}: {last}")
                    continue
                parsed = _parse_download_summary(stdout)
                if parsed is None:
                    last = f"attempt {attempt}: no summary line; output tail {stdout[-300:]!r}"
                    logger.warning(f"download {label}: {last}")
                    continue
                rc, nbytes, seconds, msg = parsed
                if rc == 0:
                    line = (f"download result=ok bytes={nbytes} seconds={seconds} "
                            f"mib_s={nbytes / max(seconds, 1) / 1024 ** 2:.1f} attempts={attempt} label={label}")
                    logger.info(line)
                    print(line, flush=True)
                    return
                if _not_found(rc, msg):
                    raise RuntimeError(f"download {label}: object not found (aria2c rc={rc} {msg[:200]})")
                last = f"attempt {attempt}: aria2c rc={rc}; {msg[:300]}"
                logger.warning(f"download {label}: {last}")
        logger.error(f"download result=failed attempts={attempts} label={label}")
        await self._remove_vm_temp_file(vm_path)
        await self._remove_vm_temp_file(vm_path + ".aria2")
        raise RuntimeError(f"download {label} failed after {attempts} attempts: {last}")


class ModalVmSandboxProvider(SandboxProvider):
    """Provisions a single Modal VM sandbox per env (the VM-mode Modal backend), or one booting a computer's disk."""

    EGRESS_HOSTS: ClassVar[tuple[str, ...]] = ("*.modal.host", "*.w.modal.host")
    WEBSOCKETS = True

    @classmethod
    def supports_network_policy(cls, policy: NetworkPolicy) -> bool:
        return True

    @classmethod
    def disk_image_platforms(cls) -> frozenset[str]:
        """Modal's VM sandboxes are amd64, and run QEMU with KVM under nested virtualization: a Linux disk, or a Windows
        one, thin on its base; or the Android emulator, from an android disk's layers."""
        return frozenset({"linux/amd64", "windows/amd64", "android/amd64"})

    def __init__(self, app_name: Optional[str] = None, environment_name: Optional[str] = None,
                 region: Optional[str] = None, idle_timeout: Optional[int] = None):
        """``region`` places every sandbox it creates, a computer's, an agent's and a gateway's alike, there; Modal
        places them anywhere by default. ``idle_timeout`` ends each once it has been idle that many seconds."""
        self._app_name = _resolve_app_base_name(app_name)
        self._environment_name = environment_name
        self._region = region
        self._idle_timeout = idle_timeout
        self._client: Optional[modal.Client] = None
        # Per-attribution-scope Modal App, looked up on demand (billing aggregates per App).
        # Self-contained copy of ModalSandboxProvider's client/app handling — intentionally
        # NOT shared, so the container provider is untouched.
        self._apps: dict[str, modal.App] = {}

    async def _get_client(self) -> modal.Client:
        if self._client is None:
            from agent_env.config import get_config
            token_id, token_secret = get_config().get_modal_credentials()
            self._client = await modal.Client.from_credentials.aio(token_id, token_secret)
        return self._client

    async def _get_app(self, app_name: str, app_tags: Optional[dict[str, str]] = None) -> modal.App:
        app = self._apps.get(app_name)
        if app is None:
            client = await self._get_client()
            app = await modal.App.lookup.aio(
                app_name, create_if_missing=True, client=client, environment_name=self._environment_name,
            )
            if app_tags:
                try:
                    await app.set_tags.aio(app_tags)
                except Exception as e:
                    logger.warning(f"Failed to set tags on Modal app {app_name}: {type(e).__name__}: {e}")
            self._apps[app_name] = app
        return app

    async def create_vm(
        self,
        *,
        image: Optional[str] = None,
        boot_mode: Optional[str] = None,
        cpu: float = 0.5,
        memory: int = 8192,
        disk_size_gb: float = 10,
        timeout: int = 3600 * 2,
        exposed_ports: Optional[list[int]] = None,
        setup_for_gateway: bool = True,
        attribution: Optional[Attribution] = None,
        network_policy: Optional[NetworkPolicy] = None,
        env: Optional[dict[str, str]] = None,
    ) -> ModalVmSandbox:
        """A VM sandbox running Docker, or with ``image``, a computer's disk form, one whose image is the QEMU launcher,
        with nested virtualization, booting the disk, mounted at create from its export on this machine, at ``cpu``
        and ``memory`` with ``env`` in its seed. ``boot_mode`` and ``disk_size_gb`` have no effect: a VM sandbox's
        root filesystem is Modal's fixed size."""
        ports = list(exposed_ports or [])
        if image is None:
            return await self._created(_KEEPALIVE_CMD, _VM_IMAGE, cpu=cpu, memory=memory, timeout=timeout, ports=ports,
                                       attribution=attribution, network_policy=network_policy,
                                       setup_for_gateway=setup_for_gateway, idle_timeout=self._idle_timeout,
                                       runtime="vm")
        exported = await asyncio.to_thread(exported_disk, image, _DISK_IMAGE_PLATFORM)
        variables = launcher_variables(ports, env or {}, cpu, memory)
        launcher = await _launcher()
        if exported.disk is not None:
            launcher = launcher.add_local_file(exported.disk, _MOUNTED_DISK, copy=False)
            variables["VM_DISK"] = _MOUNTED_DISK
        for name, layer in exported.layers.items():
            launcher = launcher.add_local_file(layer, f"{_MOUNTED_FOLDER}/{name}.tar.zst", copy=False)
        if exported.base is not None:
            launcher = launcher.add_local_file(exported.base, _MOUNTED_BASE, copy=False)
            variables["VM_BASE"] = _MOUNTED_BASE
        if exported.guest is not None:
            launcher = launcher.add_local_file(exported.guest, _MOUNTED_GUEST, copy=False)
        return await self._created(
            (LAUNCH,), launcher, cpu=cpu,
            memory=memory + _DISK_HOST_MEMORY_MB, timeout=timeout, ports=ports, attribution=attribution,
            network_policy=network_policy, setup_for_gateway=False, runtime="vm",
            experimental_options={"enable_nested_virt": True}, secrets=[modal.Secret.from_dict(variables)],
            idle_timeout=self._idle_timeout or _DISK_IDLE_TIMEOUT_S)

    async def create_shared_box(
        self,
        box_id: str,
        size: SharedBoxSize,
        *,
        timeout: int = SHARED_BOX_DEFAULT_TIMEOUT_S,
        exposed_ports: Optional[list[int]] = None,
        setup_for_gateway: bool = True,
        attribution: Optional[Attribution] = None,
        network_policy: Optional[NetworkPolicy] = None,
    ) -> ModalVmSandbox:
        """A VM running Docker with every container under gVisor, tagged as shared box ``box_id`` at create, since a
        later ``set_tags`` would replace its attribution tags. It asks Modal for ``size``'s requests and may grow to its
        limits. Set up for a gateway, it gives each slot its capped cgroup (``slot_limits``) and walls between its
        slots, and returns only once ``verify_walls`` has verified them; a box whose caps or walls fail is ended through
        ``terminate_shared_box`` and its error raised. Its handle's terminate, and ``terminate_sandbox``, refuse to end
        it: only ``terminate_shared_box`` does. One set up for a gateway under a network policy that restricts egress is
        refused before it's created: the self-test pulls its probe image and the door's packages on the box, which an
        allowlist would block. Refused unless ``SHARED_BOXES_ENV`` is set."""
        if not shared_boxes_enabled():
            raise RuntimeError(f"shared boxes are off: set {SHARED_BOXES_ENV}=1 on every process that may end or "
                               f"reattach to one before creating shared box {box_id}")
        if not _MODAL_TAG_KEY.fullmatch(box_id):
            raise ValueError(f"shared box id {box_id!r} can't be a Modal tag: use 1-63 of a-z A-Z 0-9 . _ -")
        if setup_for_gateway and network_policy is not None and network_policy.restricts_egress:
            raise ValueError(f"shared box {box_id} can't restrict egress ({network_policy.mode.value}): its walls' "
                             f"self-test needs the probe image's registry and PyPI")
        box = await self._created(_KEEPALIVE_CMD, _SHARED_BOX_IMAGE, cpu=size.cpu_request,
                                  memory=size.memory_request_mb, limits=(size.cpu_limit, size.memory_limit_mb),
                                  timeout=timeout, ports=list(exposed_ports or []), attribution=attribution,
                                  network_policy=network_policy, setup_for_gateway=setup_for_gateway,
                                  idle_timeout=self._idle_timeout, runtime="vm", shared_box_id=box_id)
        if setup_for_gateway:
            try:
                await box.exec_script(slot_limits_script(size))
                await check_box_caps(box, size)
                await verify_walls(box)
            except BaseException:
                try:
                    await self.terminate_shared_box(box.sandbox_id, box_id)
                except Exception as e:
                    logger.warning(f"Failed to end shared box {box_id} ({box.sandbox_id}) after its walls weren't "
                                   f"verified: {type(e).__name__}: {e}")
                raise
        return box

    async def terminate_shared_box(self, sandbox_id: str, box_id: str) -> None:
        """End shared box ``box_id``, the sandbox ``sandbox_id``, and every slot on it. A sandbox tagged as another box,
        or as none, raises SharedBoxTerminateRefused, and one whose tags can't be read raises; neither is terminated."""
        await _terminate_by_id(await self._get_client(), sandbox_id, ending_box=box_id)

    async def reset_vm(self, sandbox: Sandbox, *, image: str, env: dict[str, str]) -> None:
        """The launcher in the sandbox booting its disk afresh with ``env``, at the same URLs. Refused for a shared box,
        whose reboot would end every slot on it."""
        if isinstance(getattr(sandbox, "shared_box_id", None), str):
            raise SharedBoxTerminateRefused(sandbox.sandbox_id, sandbox.shared_box_id)
        code, _, stderr = await sandbox._exec_with_stdin(shlex.join(RESET), _chunks(reset_input(env)))
        if code:
            raise RuntimeError(f"the launcher in Modal sandbox {sandbox.sandbox_id} didn't boot its disk afresh "
                               f"(exit {code}): {stderr.strip()[-500:]}")

    async def _created(self, command: tuple[str, ...], image: modal.Image, *, cpu: float, memory: int, timeout: int,
                       ports: list[int], attribution: Optional[Attribution], network_policy: Optional[NetworkPolicy],
                       setup_for_gateway: bool, idle_timeout: Optional[int], shared_box_id: Optional[str] = None,
                       limits: Optional[tuple[float, int]] = None, **create) -> ModalVmSandbox:
        """A sandbox of ``image`` running ``command``, in the configured region, its ports' tunnels up, ended once idle
        ``idle_timeout`` seconds when given, set up for a gateway when ``setup_for_gateway``, tagged as shared box
        ``shared_box_id`` when given; one that fails before it's returned is terminated. ``cpu`` and ``memory`` are
        what it asks for; given ``limits``, its CPU and memory limits, it may grow from them up to those."""
        attribution = dict(attribution or {})
        app_tags = _attribution_tags({})
        sandbox_tags = _attribution_tags(attribution)
        if shared_box_id is not None:
            sandbox_tags[SHARED_BOX_TAG] = shared_box_id
            sandbox_tags[SHARED_BOX_MARK_TAG] = SHARED_BOX_MARK
        app_name = self._app_name
        app = await self._get_app(app_name, app_tags)
        client = await self._get_client()
        effective = self.effective_network_policy(network_policy)
        logger.info(
            f"Creating Modal VM sandbox (app={app_name}, tags={app_tags}, sandbox_tags={sandbox_tags}, ports={ports}, "
            f"cpu={cpu}, memory={memory}MB, limits={limits}, timeout={timeout}s, idle_timeout={idle_timeout}, region={self._region}, "
            f"policy={effective.mode.value})"
        )

        # No retry around create: retrying a create can orphan a half-provisioned sandbox
        # (retry_transient is documented for read-only calls only). Modal's client already
        # retries RESOURCE_EXHAUSTED / queueing internally, which is the real high-load case.
        try:
            sb = await modal.Sandbox.create.aio(
                *command,
                app=app, image=image, timeout=timeout,
                cpu=cpu if limits is None else (cpu, limits[0]),
                memory=memory if limits is None else (memory, limits[1]),
                encrypted_ports=ports, client=client,
                tags=sandbox_tags or None,
                **({"region": self._region} if self._region else {}),
                **({"idle_timeout": idle_timeout} if idle_timeout else {}),
                **_modal_network_kwargs(effective),
                **create,
            )
        except Exception as e:
            raise RuntimeError(f"Modal VM sandbox create failed [{type(e).__name__}: {e}]") from e

        sandbox: ModalVmSandbox | None = None
        try:
            tunnels = await sb.tunnels.aio(timeout=150)
            tunnel_urls = {p: _tunnel_url(t) for p, t in tunnels.items()}
            for p in ports:
                if p not in tunnel_urls:
                    raise RuntimeError(f"No Modal tunnel for exposed port {p}; got {sorted(tunnel_urls)}")
            sandbox = ModalVmSandbox(sb, tunnel_urls, network_policy=effective, shared_box_id=shared_box_id)
            logger.info(f"Modal VM sandbox created: {sb.object_id} (tunnels={tunnel_urls})")
            await _log_sandbox_started(
                sb, app_name=app_name, sandbox_tags=sandbox_tags,
                cpu=cpu, memory=memory, gpu=None,
            )
            if setup_for_gateway:
                await sandbox.setup_vm_for_gateway(ports)
            return sandbox
        except BaseException:
            try:
                await sb.terminate.aio()
            except Exception as e:
                logger.warning(f"Failed to terminate Modal VM sandbox {sb.object_id} after failure: {e}")
            raise

    async def create_sandbox(
        self,
        *,
        image_name: str,
        port: int,
        env: dict[str, str],
        cpu: float = 0.5,
        memory: int = 8192,
        disk_size_gb: float = 10,
        timeout: int = 3600 * 2,
        attribution: Optional[Attribution] = None,
        network_policy: Optional[NetworkPolicy] = None,
    ) -> ModalVmSandbox:
        # Like the other VM providers' create_sandbox: return a bare VM (image_name/env are
        # ignored at create). The caller sees mode == "vm" and loads + runs the image
        # itself (A2AAgent.deploy).
        return await self.create_vm(
            exposed_ports=[port], cpu=cpu, memory=memory, disk_size_gb=disk_size_gb,
            timeout=timeout,
            attribution=attribution,
            network_policy=network_policy,
        )

    async def get_sandbox(self, sandbox_id: str) -> ModalVmSandbox:
        client = await self._get_client()
        sb = await modal.Sandbox.from_id.aio(sandbox_id, client=client)
        # dockerd is already running on a live sandbox; do not re-run setup here.
        return ModalVmSandbox(sb, await _tunnel_urls(sb))

    async def get_shared_box(self, sandbox_id: str, box_id: str) -> ModalVmSandbox:
        """The handle of shared box ``box_id``, the sandbox ``sandbox_id``, which knows from one read of its tags that it
        is that box and whether its walls are verified. One tagged as another box, or as none, raises SharedBoxMismatch;
        one that has exited, or that Modal no longer has, raises SandboxNotFoundError; tags that can't be read raise."""
        try:
            sb = await modal.Sandbox.from_id.aio(sandbox_id, client=await self._get_client())
            tags = await _read_tags(sb)
        except modal.exception.NotFoundError as e:
            raise SandboxNotFoundError(f"shared box {box_id} (Modal sandbox {sandbox_id}) is gone") from e
        if (exit_code := await sb.poll.aio()) is not None:
            raise SandboxNotFoundError(f"shared box {box_id} (Modal sandbox {sandbox_id}) exited with {exit_code}")
        if tags.get(SHARED_BOX_TAG) != box_id:
            raise SharedBoxMismatch(sandbox_id, tags.get(SHARED_BOX_TAG), box_id)
        return ModalVmSandbox(sb, await _tunnel_urls(sb), shared_box_id=box_id, walls=tags.get(WALLS_TAG))

    async def list_shared_boxes(self, tags: Optional[dict[str, str]] = None) -> list[ListedSharedBox]:
        """Every running shared box in this provider's Modal app that carries at least ``tags``, their values written
        as attribution tag values are: its sandbox id and box id. A box whose tags can't be read is left out and logged, so a caller
        that ends the boxes its records don't hold never guesses at one; one gone meanwhile is left out. A box made by
        a framework older than SHARED_BOX_MARK_TAG isn't listed."""
        client = await self._get_client()
        app = await self._get_app(self._app_name, _attribution_tags({}))
        wanted = {key: _modal_tag_value(value) for key, value in (tags or {}).items()}
        wanted[SHARED_BOX_MARK_TAG] = SHARED_BOX_MARK
        found = [sb async for sb in modal.Sandbox.list.aio(app_id=app.app_id, tags=wanted, client=client)]
        boxes = await asyncio.gather(*map(_listed_box, found))
        return [box for box in boxes if box is not None]

    async def terminate_sandbox(self, sandbox_id: str) -> None:
        await _terminate_by_id(await self._get_client(), sandbox_id)


async def _listed_box(sb: modal.Sandbox) -> Optional[ListedSharedBox]:
    try:
        box_id = (await _read_tags(sb)).get(SHARED_BOX_TAG)
    except modal.exception.NotFoundError:
        return None
    except Exception as e:
        logger.warning(f"Shared box Modal sandbox {sb.object_id} was left out of the list: its tags couldn't be read: "
                       f"{fmt_exc(e)}",
                       extra={"event": SHARED_BOX_TAG_READ_FAILED_EVENT, "modal_sandbox_id": sb.object_id})
        return None
    return ListedSharedBox(sb.object_id, box_id) if box_id is not None else None


async def _tunnel_urls(sb: modal.Sandbox) -> dict[int, str]:
    return {p: _tunnel_url(t) for p, t in (await sb.tunnels.aio()).items()}


async def verify_walls(box: ModalVmSandbox) -> list[ProbeResult]:
    """Run every probe of shared box ``box``'s walls, a new box whose dockerd is up and whose walls are applied, and
    once all have passed and their probe slots are gone, tag the box as verified: the only way the tag is written.
    Returns each probe's result; raises WallsNotVerified, tagging nothing, at the first probe that fails."""
    # Imported here: the probes tear their slots down with the gateway provider, which imports this module.
    from agent_env.providers.sandbox_providers.shared_box_selftest import run_walls_probes

    results = await run_walls_probes(box, dockerd_config=_SHARED_BOX_DOCKERD_CONFIG)
    await _mark_walls_verified(box)
    return results


async def _mark_walls_verified(box: ModalVmSandbox) -> None:
    """Tag shared box ``box`` as having walls that passed the current WALLS_VERSION's self-test, keeping its other tags,
    as ``set_tags`` replaces them all. The one writer of WALLS_TAG, for the self-test to call once its probes pass."""
    if not isinstance(box.shared_box_id, str):
        raise ValueError(f"Modal sandbox {box.sandbox_id} is no shared box this handle knows of; its walls aren't marked")
    tags = await _read_tags(box._sb)
    if tags.get(SHARED_BOX_TAG) != box.shared_box_id:
        raise SharedBoxMismatch(box.sandbox_id, tags.get(SHARED_BOX_TAG), box.shared_box_id)
    await box._sb.set_tags.aio({**tags, WALLS_TAG: WALLS_VERSION})
    box._walls = WALLS_VERSION


async def _launcher() -> modal.Image:
    """The QEMU launcher, its ENTRYPOINT cleared, as Modal runs an image's before the sandbox's command: the image
    published for the sources installed, else built by Modal from its folder."""
    if (digest := await asyncio.to_thread(published_digest, LAUNCHER_IMAGE)) is not None:
        return modal.Image.from_registry(f"{LAUNCHER_IMAGE.repository}@{digest}").entrypoint([])
    return modal.Image.from_dockerfile(str(LAUNCHER_IMAGE.dockerfile),
                                       context_dir=str(LAUNCHER_IMAGE.dockerfile.parent)).entrypoint([])


async def _chunks(text: str) -> AsyncIterator[bytes]:
    yield text.encode()


# ── Object downloads (internal) ────────────────────────────────────────────────────
# Object downloads run as one aria2c per object: a pool of HTTP range connections with small pieces,
# so a single slow TCP flow only ever holds one piece instead of the whole object; resume via the
# .aria2 control file; bounded by `timeout`. Modal-only: this class owns _VM_IMAGE, so aria2c is
# present by construction. Defaults are overridable as AGENT_ENV_MODAL_VM_DOWNLOAD_<NAME>.
_DL_CONNECTIONS = 16         # range connections per object (aria2c's cap); throughput under loss scales with it
_DL_MIN_SPLIT_MIB = 4        # piece size: a slow connection's tail is one piece
_DL_SPEED_FLOOR_KIB_S = 0    # aria2c's --lowest-speed-limit aborts the whole download, not one connection; keep off
_FRESH_URL_SECONDS = 60      # a signed URL older than this is re-signed before its first attempt
_DL_ATTEMPTS = 3             # each with a freshly minted URL, resuming
_DL_PARALLEL_FILES = 4       # concurrent downloads per VM
_DL_DEADLINE_S = 1800        # wall clock per attempt
_DL_ENV_PREFIX = "AGENT_ENV_MODAL_VM_DOWNLOAD_"
_DL_SUMMARY = "AGENTENV_DOWNLOAD"
_DL_SUMMARY_RE = re.compile(rf"^{_DL_SUMMARY} rc=(-?\d+) bytes=(\d+) seconds=(\d+)(?: msg=(.*))?$")


def _dl_setting(name: str, default):
    """`default`, or its AGENT_ENV_MODAL_VM_DOWNLOAD_<name> override coerced to the same type."""
    raw = os.environ.get(_DL_ENV_PREFIX + name)
    if raw is None or raw == "":
        return default
    try:
        return type(default)(raw)
    except ValueError as e:
        raise ValueError(f"{_DL_ENV_PREFIX}{name}={raw!r} is not a valid {type(default).__name__}") from e


def _render_download_script(url: str, vm_path: str, *, fresh: bool) -> str:
    """One `bash -c` script: aria2c under `timeout`; always exits 0 and reports through its last line."""
    connections = max(1, min(16, _dl_setting("CONNECTIONS", _DL_CONNECTIONS)))
    aria2 = (
        f"timeout -k 15 {_dl_setting('DEADLINE_S', _DL_DEADLINE_S)} aria2c --console-log-level=warn"
        " --summary-interval=0 --show-console-readout=false --download-result=hide --allow-overwrite=true --auto-file-renaming=false"
        " --continue=true --file-allocation=none --remote-time=false --async-dns=false"
        " --http-accept-gzip=false --max-file-not-found=2"
        f" --max-connection-per-server={connections} --split={connections}"
        f" --min-split-size={_dl_setting('MIN_SPLIT_MIB', _DL_MIN_SPLIT_MIB)}M"
        f" --lowest-speed-limit={_dl_setting('SPEED_FLOOR_KIB_S', _DL_SPEED_FLOOR_KIB_S) * 1024}"
        " --max-tries=8 --retry-wait=1 --timeout=60 --connect-timeout=10"
        ' --dir="$dir" --out="$name" "$url"'
    )
    return "\n".join([
        "set +e",
        "url=" + shlex.quote(url),
        "out=" + shlex.quote(vm_path),
        'dir=$(dirname "$out"); name=$(basename "$out"); log="$dir/.$name.download.log"',
        'mkdir -p "$dir"; t0=$(date +%s)',
        # The first attempt for an object must not --continue onto another object's bytes at the same path.
        *(['rm -f "$out" "$out.aria2"'] if fresh else []),
        f'{aria2} >"$log" 2>&1; rc=$?',
        'bytes=$(wc -c <"$out" 2>/dev/null | tr -d " "); [ -n "$bytes" ] || bytes=0',
        # Mask URLs and long tokens before truncating, or a tail starting mid-URL keeps a credential fragment.
        "msg=$(tr '\\n\\r' '  ' <\"$log\" 2>/dev/null | sed -E 's#https?://[^[:space:]]+#<url>#g; s#[A-Za-z0-9%+/=_-]{40,}#<token>#g' | tail -c 400)",
        'rm -f "$log"',
        f'echo "{_DL_SUMMARY} rc=$rc bytes=$bytes seconds=$(( $(date +%s) - t0 )) msg=$msg"',
        "exit 0",
    ])


def _parse_download_summary(stdout: str) -> Optional[tuple[int, int, int, str]]:
    """(rc, bytes, seconds, msg) from the script's last summary line; None if it never got there."""
    for line in reversed(stdout.splitlines()):
        if m := _DL_SUMMARY_RE.match(line.strip()):
            return int(m[1]), int(m[2]), int(m[3]), (m[4] or "").strip()
    return None


def _not_found(rc: int, msg: str) -> bool:
    """aria2c exit 3 = resource not found, 4 = --max-file-not-found reached."""
    return rc in (3, 4) or "status=404" in msg
