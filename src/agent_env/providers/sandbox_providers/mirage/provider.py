"""Mirage workspace sandbox provider.

Each sandbox is a Mirage virtual terminal: a workspace on a Mirage daemon, with a virtual shell, filesystem, CLIs and
machines. A workspace serves no ports, so it holds no env's gateway and no agent.
"""

from __future__ import annotations

import asyncio
import logging
import uuid
from typing import Any, Self

import httpx

from agent_env.attribution import Attribution
from agent_env.config.errors import ConfigError
from agent_env.providers.sandbox_providers.mirage.sandbox import (
    DEFAULT_URL,
    MirageApi,
    MirageError,
    MirageSandbox,
)
from agent_env.providers.sandbox_providers.sandbox import NetworkPolicy, Sandbox
from agent_env.providers.sandbox_providers.sandbox_provider import (
    SandboxProvider,
    apply_default_attribution,
    refuse_unenforceable_policy,
)

logger = logging.getLogger(__name__)

NAME_PREFIX = "agentenv"
_SECTION = "[sandbox.providers.mirage.config]"
_CONFIG_KEYS = frozenset({"url", "token", "workspace"})
_cleanups: set[asyncio.Task] = set()


def workspace_id() -> str:
    return f"{NAME_PREFIX}-{uuid.uuid4().hex[:16]}"


def network_setting(policy: NetworkPolicy) -> bool | dict[str, list[str]]:
    if not policy.restricts_egress:
        return True
    if policy.closed:
        return False
    return {"allowed_domains": [*policy.allow_hosts, *policy.allow_cidrs]}


async def _settle(cleanup: Any) -> None:
    """Run ``cleanup`` to its end, also while the caller is being cancelled: ``asyncio.run`` waits for the task it
    cancels, so it waits for the cleanup too. A second cancellation leaves the cleanup running on its own."""
    task = asyncio.ensure_future(cleanup)
    _cleanups.add(task)
    task.add_done_callback(_cleanups.discard)
    await asyncio.shield(task)


class MirageSandboxProvider(SandboxProvider):
    """Workspaces on a Mirage daemon, the Python or the TypeScript one, each a sandbox of its own.

    ``token`` comes from resolved provider config, never from the process environment: configure it with an ``env:`` or
    ``secret:`` reference in ``[sandbox.providers.mirage.config]``. Workloads never see it, nor the credentials of the
    mounts ``workspace`` configures, which stay in the daemon.
    """

    def __init__(
        self,
        *,
        url: str = DEFAULT_URL,
        token: str | None = None,
        workspace: dict[str, Any] | None = None,
        transport: httpx.AsyncBaseTransport | None = None,
    ):
        workspace = workspace or {}
        # Mirage cuts `cat` at 2,000 lines and a line at 600 s by default, which breaks agent-env's file reads.
        self._workspace = {
            "command_limits": {"@all": {"max_lines": None, "max_bytes": None}, "@line": {"timeout_seconds": None}},
            **workspace,
            "mounts": {"/": {"vfs": "ram", "mode": "exec"}, **workspace.get("mounts", {})},
        }
        self._api = MirageApi(url, token=token, transport=transport)

    @classmethod
    def from_config(cls, **config: Any) -> Self:
        unknown = set(config) - _CONFIG_KEYS
        if unknown:
            raise ConfigError(f"{_SECTION} has unknown key(s): {sorted(unknown)}")
        for key in ("url", "token"):
            value = config.get(key)
            if value is not None and (not isinstance(value, str) or not value.strip()):
                raise ConfigError(f"{_SECTION} '{key}' must be a non-empty string")
        workspace = config.get("workspace")
        if workspace is not None:
            if not isinstance(workspace, dict):
                raise ConfigError(f"{_SECTION} 'workspace' must be a table: a Mirage workspace config")
            if taken := sorted({"network", "max_memory", "workspace_id"} & set(workspace)):
                raise ConfigError(f"{_SECTION} 'workspace' sets {taken}, which each sandbox's step sets")
            if not isinstance(workspace.get("mounts", {}), dict):
                raise ConfigError(f"{_SECTION} 'workspace.mounts' must be a table of mounts by path")
        return cls(**config)

    @classmethod
    def supports_network_policy(cls, policy: NetworkPolicy) -> bool:
        """Mirage holds a workspace's shell and mounts to hostnames, ``*.`` wildcards, addresses and ranges."""
        return True

    async def close(self) -> None:
        """Close this event loop's client; a sandbox this provider made reopens its connection if it is used again."""
        await self._api.close()

    async def create_vm(
        self,
        *,
        image: str | None = None,
        boot_mode: str | None = None,
        cpu: float = 1.0,
        memory: int = 8192,
        disk_size_gb: float = 10,
        timeout: int = 3600 * 2,
        exposed_ports: list[int] | None = None,
        setup_for_gateway: bool = True,
        attribution: Attribution | None = None,
        network_policy: NetworkPolicy | None = None,
        env: dict[str, str] | None = None,
    ) -> MirageSandbox:
        """A workspace boots no image and serves no port, so ``image`` and ``exposed_ports`` are refused; it has no
        CPU, disk or lifetime limit, so ``cpu``, ``disk_size_gb`` and ``timeout`` are ignored."""
        if image is not None:
            raise ValueError("a Mirage workspace boots no image; a per-call image is unsupported")
        if exposed_ports:
            raise ValueError(f"a Mirage workspace serves no ports, so it can't expose {exposed_ports}")
        if boot_mode is not None:
            logger.warning("Ignoring boot_mode=%s: Mirage workspaces have no boot modes", boot_mode)
        if env:
            logger.warning("Ignoring env for a Mirage workspace: it boots no disk image to seed")
        refuse_unenforceable_policy(self, network_policy)
        effective_policy = self.effective_network_policy(network_policy)
        resolved_attribution = {
            key: str(value)
            for key, value in apply_default_attribution(dict(attribution or {})).items()
            if value is not None
        }
        config = {**self._workspace, "network": network_setting(effective_policy), "max_memory": memory * 1024 * 1024}
        sandbox = MirageSandbox(self._api, workspace_id(), network_policy=effective_policy)
        made = False
        try:
            await self._api.create_workspace(sandbox.sandbox_id, config)
            made = True
            await sandbox.exec_script("mkdir -p /tmp")  # where agent-env stages files; a RAM root starts empty
        except BaseException as exc:
            # A lost answer may still have made the workspace; a refusal or no daemon didn't.
            if made or not isinstance(exc, (MirageError, httpx.ConnectError)):
                await _settle(self._delete_quietly(sandbox.sandbox_id))
            raise
        logger.info(
            "Mirage workspace started: id=%s daemon=%s memory=%sMiB network=%s attribution=%s",
            sandbox.sandbox_id, self._api.url, memory, config["network"], resolved_attribution,
        )
        return sandbox

    async def _delete_quietly(self, sandbox_id: str) -> None:
        try:
            await self._api.delete_workspace(sandbox_id)
        except Exception as exc:  # noqa: BLE001 - logged; the caller's own error is the one raised
            logger.error("Mirage workspace %s from a failed create is still on the daemon: %s", sandbox_id, exc)

    async def create_container(
        self,
        *,
        image_name: str,
        port: int,
        env: dict[str, str],
        cpu: float = 1.0,
        memory: int = 8192,
        disk_size_gb: float = 10,
        timeout: int = 3600 * 2,
        attribution: Attribution | None = None,
        network_policy: NetworkPolicy | None = None,
        private_network: bool = False,
        shm_mb: int | None = None,
    ) -> Sandbox:
        raise ValueError(f"a Mirage workspace runs no images, so it can't run {image_name}")

    async def get_sandbox(self, sandbox_id: str) -> MirageSandbox:
        """Reconnect. The daemon doesn't report a workspace's network setting, so the applied policy reads as unknown
        (None)."""
        await self._api.get_workspace(sandbox_id)
        return MirageSandbox(self._api, sandbox_id, network_policy=None)

    async def terminate_sandbox(self, sandbox_id: str) -> None:
        await self._api.delete_workspace(sandbox_id)
