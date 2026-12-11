"""Floo sandbox provider.

Each sandbox is one Floo micro-VM booting a registry image, with the
configured ``command`` as its main process and a public HTTPS tunnel for its
port. Floo sandboxes have no main process of their own and no Docker daemon
agent-env can drive, so this is a container-mode backend (like Modal's), not
a VM backend: it runs an agent's image, and env deploys that need
docker-compose inside the sandbox cannot use it.
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import logging
import os
import re
from typing import TYPE_CHECKING, Any, AsyncIterator, Self

import floo_sandbox

from agent_env.attribution import Attribution
from agent_env.config.errors import ConfigError
from agent_env.providers.sandbox_providers.floo.sandbox import FlooSandbox
from agent_env.providers.sandbox_providers.sandbox import NetworkMode, NetworkPolicy
from agent_env.providers.sandbox_providers.sandbox_provider import (
    SandboxNotFoundError,
    SandboxProvider,
    apply_default_attribution,
    refuse_unenforceable_policy,
)

if TYPE_CHECKING:
    from agent_env.artifact.artifacts.docker_image import DockerImageArtifact
    from agent_env.providers.sandbox_providers.sandbox import Sandbox

logger = logging.getLogger(__name__)

DEFAULT_APP_NAME = "agent-env"
DEFAULT_API_URL = "https://api.getfloo.com"
_SECTION = "[sandbox.providers.floo.config]"
_CONFIG_KEYS = frozenset({"api_key", "org_id", "api_url", "app_name", "command", "image_digest"})

# Floo's fixed sandbox sizes, (vCPU, MiB of memory, GiB of disk), smallest
# first. A request gets the smallest size that covers all three; one beyond
# the largest is refused, not shrunk.
SIZES = ((1, 512, 4), (2, 2048, 8), (4, 4096, 16))

# The applied network policy is stored in the sandbox's tags so a reconnect
# can restore it: the SDK cannot read a sandbox's policy back. Tag values
# hold 256 characters and a sandbox 32 tags, so the policy JSON is chunked
# under this prefix and attribution tags share what is left.
_POLICY_TAG_PREFIX = "agentenv_network_policy_"
_TAG_VALUE_MAX = 256
_TAGS_MAX = 32

_DIGEST = re.compile(r"sha256:[0-9a-f]{64}")

# The SDK reads its key, org and API URL only from the environment, at the
# calls that build a client (App.lookup, Sandbox.from_id); a sandbox handle
# then carries its client. The configured values are set for those calls
# only and restored, as the Sail provider does for its SDK, and a lock keeps
# two providers' windows from interleaving.
_sdk_env_lock = asyncio.Lock()


def sandbox_size(cpu: float, memory_mb: int, disk_size_gb: float) -> tuple[int, int, int]:
    """The smallest Floo size covering the request, or ``ValueError`` past the largest."""
    if cpu > 0 and memory_mb > 0 and disk_size_gb > 0:
        for size in SIZES:
            if cpu <= size[0] and memory_mb <= size[1] and disk_size_gb <= size[2]:
                return size
    vcpu, memory, disk = SIZES[-1]
    raise ValueError(
        f"Floo cannot size a sandbox for cpu={cpu}, memory={memory_mb}MB, disk={disk_size_gb}GB "
        f"(at most {vcpu} vCPU, {memory} MiB memory, {disk} GiB disk)"
    )


def _network_kwargs(policy: NetworkPolicy) -> dict[str, Any]:
    """``policy`` as Floo sandbox creation kwargs."""
    if policy.mode is NetworkMode.ALLOW_ALL:
        return {}
    if policy.closed:
        return {"block_network": True}
    return {
        "outbound_domain_allowlist": list(policy.allow_hosts),
        "outbound_cidr_allowlist": list(policy.allow_cidrs),
    }


def _policy_tags(policy: NetworkPolicy) -> dict[str, str]:
    text = json.dumps(policy.to_dict(), separators=(",", ":"), sort_keys=True)
    return {
        f"{_POLICY_TAG_PREFIX}{index}": text[start:start + _TAG_VALUE_MAX]
        for index, start in enumerate(range(0, len(text), _TAG_VALUE_MAX))
    }


def _policy_from_tags(tags: dict[str, str]) -> NetworkPolicy | None:
    chunks = sorted(
        (key, value) for key, value in tags.items() if key.startswith(_POLICY_TAG_PREFIX)
    )
    if not chunks:
        return None
    try:
        return NetworkPolicy.from_dict(json.loads("".join(value for _, value in chunks)))
    except (ValueError, TypeError):
        logger.warning("Floo sandbox tags hold an unreadable network policy; reporting none")
        return None


class FlooSandboxProvider(SandboxProvider):
    """Run an agent image on Floo, started by the configured ``command``.

    ``api_key`` comes from resolved provider config, never from the process
    environment: configure it with an ``env:`` or ``secret:`` reference in
    ``[sandbox.providers.floo.config]``. ``org_id`` names the org a person's
    key acts in; an org key needs none. ``command`` is required because a
    Floo sandbox runs no image entrypoint by itself: it is the argument list
    that starts the image's server on the exposed port.
    """

    def __init__(
        self,
        *,
        api_key: str,
        command: list[str],
        org_id: str | None = None,
        api_url: str = DEFAULT_API_URL,
        app_name: str = DEFAULT_APP_NAME,
        image_digest: str | None = None,
        sdk: Any = floo_sandbox,
    ):
        if not isinstance(api_key, str) or not api_key.strip():
            raise ValueError("Floo api_key must be a non-empty resolved secret")
        if (
            not isinstance(command, list)
            or not command
            or not all(isinstance(arg, str) and arg for arg in command)
        ):
            raise ValueError("Floo command must be a non-empty list of arguments")
        if image_digest is not None and not _DIGEST.fullmatch(image_digest):
            raise ValueError("Floo image_digest must be a sha256:<64 hex> digest")
        self._api_key = api_key
        self._command = list(command)
        self._org_id = org_id
        self._api_url = api_url.rstrip("/")
        self._app_name = app_name
        self._image_digest = image_digest
        # Injectable so unit tests never build an SDK client.
        self._sdk = sdk
        self._app: Any = None

    @classmethod
    def from_config(cls, **config: Any) -> Self:
        unknown = set(config) - _CONFIG_KEYS
        if unknown:
            raise ConfigError(f"{_SECTION} has unknown key(s): {sorted(unknown)}")
        if not config.get("api_key"):
            raise ConfigError(f"{_SECTION} requires a non-empty 'api_key'")
        if not config.get("command"):
            raise ConfigError(
                f"{_SECTION} requires 'command', the argument list that starts the "
                "image's server (a Floo sandbox runs no entrypoint by itself)"
            )
        for key in _CONFIG_KEYS - {"command"}:
            value = config.get(key)
            if value is not None and (not isinstance(value, str) or not value.strip()):
                raise ConfigError(f"{_SECTION} '{key}' must be a non-empty string")
        try:
            return cls(**config)
        except ValueError as exc:
            raise ConfigError(f"{_SECTION}: {exc}") from exc

    @classmethod
    def supports_network_policy(cls, policy: NetworkPolicy) -> bool:
        """Allow-all, fully blocked, or a domain/CIDR allowlist: Floo enforces all three."""
        return True

    @contextlib.asynccontextmanager
    async def _sdk_env(self) -> AsyncIterator[None]:
        """The SDK's environment, set from config for one client-building call."""
        overrides = {"FLOO_API_KEY": self._api_key, "FLOO_API_URL": self._api_url}
        if self._org_id:
            overrides["FLOO_ORG_ID"] = self._org_id
        async with _sdk_env_lock:
            previous = {name: os.environ.get(name) for name in overrides}
            os.environ.update(overrides)
            try:
                yield
            finally:
                for name, value in previous.items():
                    if value is None:
                        os.environ.pop(name, None)
                    else:
                        os.environ[name] = value

    async def _get_app(self) -> Any:
        if self._app is None:
            async with self._sdk_env():
                self._app = await self._sdk.App.lookup.aio(
                    self._app_name, create_if_missing=True
                )
        return self._app

    async def prepare_image(
        self, image: DockerImageArtifact, *, attribution: Attribution | None = None
    ) -> None:
        """Refuse an image the configured digest pin does not name; Floo pulls by name."""
        if self._image_digest is not None and image.image_digest != self._image_digest:
            raise ValueError(
                f"Floo is configured for image digest {self._image_digest}, "
                f"not {image.image_name} ({image.image_digest or 'no digest recorded'})"
            )

    def _image_ref(self, image_name: str) -> str:
        if self._image_digest and "@" not in image_name:
            return f"{image_name}@{self._image_digest}"
        return image_name

    async def create_sandbox(
        self,
        *,
        image_name: str,
        port: int,
        env: dict[str, str],
        cpu: float = 1.0,
        memory: int = 2048,
        disk_size_gb: float = 8,
        timeout: int = 3600 * 2,
        attribution: Attribution | None = None,
        network_policy: NetworkPolicy | None = None,
    ) -> FlooSandbox:
        refuse_unenforceable_policy(self, network_policy)
        if not 0 < port <= 65535:
            raise ValueError(f"Floo port must be 1-65535, got {port}")
        if timeout <= 0:
            raise ValueError(f"Floo timeout must be positive seconds, got {timeout}")
        vcpu, memory_mb, disk_gb = sandbox_size(cpu, memory, disk_size_gb)
        effective = self.effective_network_policy(network_policy)
        resolved_attribution = {
            key: str(value)
            for key, value in apply_default_attribution(dict(attribution or {})).items()
            if value is not None and not key.startswith(_POLICY_TAG_PREFIX)
        }
        app = await self._get_app()
        creating = asyncio.ensure_future(
            self._sdk.Sandbox.create.aio(
                *self._command,
                app=app,
                image=self._sdk.Image.from_registry(self._image_ref(image_name)),
                env=env or {},
                cpu=vcpu,
                memory=memory_mb,
                timeout=timeout,
                encrypted_ports=[port],
                **_network_kwargs(effective),
            )
        )
        try:
            sb = await asyncio.shield(creating)
        except asyncio.CancelledError:
            # The create may still land; terminate what it makes when it answers.
            def _cleanup(task: asyncio.Task) -> None:
                if not task.cancelled() and task.exception() is None:
                    asyncio.ensure_future(self._terminate(task.result()))

            creating.add_done_callback(_cleanup)
            raise
        try:
            tunnels = await sb.tunnels.aio()
            if port not in tunnels:
                raise RuntimeError(f"Floo sandbox {sb.object_id} has no tunnel for port {port}")
            tags = {**resolved_attribution, **_policy_tags(effective)}
            if len(tags) > _TAGS_MAX:
                logger.warning(
                    "Floo sandbox %s: %d attribution/policy tags exceed the %d-tag limit; "
                    "keeping the policy and dropping attribution",
                    sb.object_id, len(tags), _TAGS_MAX,
                )
                tags = _policy_tags(effective)
            await sb.set_tags.aio(tags)
            logger.info(
                "Floo sandbox started: sandbox_id=%s image=%s port=%s vcpu=%s memory=%sMB "
                "disk=%sGB attribution=%s",
                sb.object_id, image_name, port, vcpu, memory_mb, disk_gb, resolved_attribution,
            )
            return FlooSandbox(
                sb,
                {port: tunnels[port].url},
                effective,
                not_found_error=self._sdk.exception.NotFoundError,
            )
        except BaseException:
            await self._terminate(sb)
            raise

    async def create_container(
        self,
        *,
        image_name: str,
        port: int,
        env: dict[str, str],
        cpu: float = 1.0,
        memory: int = 2048,
        disk_size_gb: float = 8,
        timeout: int = 3600 * 2,
        attribution: Attribution | None = None,
        network_policy: NetworkPolicy | None = None,
        private_network: bool = False,
        shm_mb: int | None = None,
    ) -> Sandbox:
        if private_network:
            raise ValueError("Floo sandboxes share no private network")
        if shm_mb is not None:
            logger.warning("Ignoring shm_mb=%s: Floo cannot size a sandbox's /dev/shm", shm_mb)
        return await self.create_sandbox(
            image_name=image_name, port=port, env=env, cpu=cpu, memory=memory,
            disk_size_gb=disk_size_gb, timeout=timeout, attribution=attribution,
            network_policy=network_policy,
        )

    async def get_sandbox(self, sandbox_id: str) -> FlooSandbox:
        """Reconnect, restoring the exposed ports and the applied policy from tags."""
        async with self._sdk_env():
            try:
                sb = await self._sdk.Sandbox.from_id.aio(sandbox_id)
            except self._sdk.exception.NotFoundError as exc:
                raise SandboxNotFoundError(f"Floo sandbox {sandbox_id!r} was not found") from exc
        if await sb.poll.aio() is not None:
            raise SandboxNotFoundError(f"Floo sandbox {sandbox_id!r} has finished")
        tunnels = await sb.tunnels.aio()
        return FlooSandbox(
            sb,
            {port: tunnel.url for port, tunnel in tunnels.items()},
            _policy_from_tags(await sb.get_tags.aio()),
            not_found_error=self._sdk.exception.NotFoundError,
        )

    async def _terminate(self, sb: Any) -> None:
        try:
            await sb.terminate.aio()
        except Exception as exc:  # noqa: BLE001 - cleanup must not mask the create's error
            logger.warning("Could not terminate Floo sandbox %s: %s", sb.object_id, exc)

    async def terminate_sandbox(self, sandbox_id: str) -> None:
        async with self._sdk_env():
            try:
                sb = await self._sdk.Sandbox.from_id.aio(sandbox_id)
            except self._sdk.exception.NotFoundError:
                return
        await self._terminate(sb)
