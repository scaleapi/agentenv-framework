"""CoreWeave Sandbox provider.

Each sandbox is one CoreWeave Sandbox. A container (``create_container``, ``create_sandbox``) runs the workload's image
itself. A VM (``create_vm``) is a privileged container in a Kata VM, booted from a Docker host image, where the gateway's
compose, and the containers steps start, run under Docker through the inherited ``VmSandbox`` helpers.
"""

from __future__ import annotations

import asyncio
import contextlib
import logging
import math
import re
import uuid
from collections.abc import Awaitable, Callable
from typing import Any, ClassVar, Self
from urllib.parse import urlparse

import cwsandbox
from cwsandbox import (
    AuthHeaders,
    Container,
    Endpoint,
    EndpointAuth,
    EndpointKind,
    PlacementSpillover,
    ResourceOptions,
    SecurityContext,
    Service,
    ServiceVisibility,
)

from agent_env.artifact.artifacts.docker_image import DockerImageArtifact
from agent_env.attribution import PIPELINE_STEP_KEY, Attribution
from agent_env.config import get_config
from agent_env.config.errors import ConfigError
from agent_env.providers.sandbox_providers.coreweave.sandbox import (
    DOCKER_STORAGE_LOOP,
    DOCKER_STORAGE_MEMORY,
    GONE_STATUSES,
    Client,
    CoreWeaveContainerSandbox,
    CoreWeaveSandbox,
    host_setup_script,
    network_options,
    policy_from_egress,
    runs_docker_host,
)
from agent_env.providers.sandbox_providers.sandbox import NetworkPolicy, NetworkPolicyUnsupportedError
from agent_env.providers.sandbox_providers.sandbox_provider import (
    Accepts,
    SandboxNotFoundError,
    SandboxProvider,
    apply_default_attribution,
)

logger = logging.getLogger(__name__)

DEFAULT_IMAGE = "public.ecr.aws/docker/library/docker:dind"
DEFAULT_RUNTIME_CLASS = "kata-qemu"
SANDBOX_TAG = "agentenv"
_SECTION = "[sandbox.providers.coreweave.config]"
_STRING_KEYS = ("api_key", "wandb_api_key", "wandb_entity", "wandb_project", "base_url", "image", "runtime_class",
                "placement_mode", "placement_spillover")
_CONFIG_KEYS = frozenset({*_STRING_KEYS, "docker_storage", "runner_ids", "create_retry_budget_seconds", "agent_gpu",
                          "container_gpu"})
_GPU_KEYS = frozenset({"count", "type"})
# Legacy placement refusals can report unavailable rather than capacity exhausted.
_NO_RUNNER = "CWSANDBOX_RUNNER_UNAVAILABLE"

# Docker keeps both the compressed and the extracted layers, so 10 GB runs out once a gateway and a few MCP server
# images are on the sandbox. A loop-mounted disk is a sparse file, so only what Docker writes is used.
MIN_DOCKER_DISK_GB = 20
# The platform closes an HTTPS request to an exposed port after this many seconds, its maximum; the default, 15, is
# shorter than an agent's turn.
ENDPOINT_REQUEST_TIMEOUT_SEC = 900
# A sandbox reconnected to has no lifetime agent-env can read, so its commands get this budget.
_RECONNECT_COMMAND_TIMEOUT_SEC = 2 * 3600
_MAX_TAG_LENGTH = 59
_REAP_ATTEMPTS = 3
_PURGE_TIMEOUT_SEC = 10
# How long a failed or cancelled create waits for its start request to answer, so it learns the sandbox's id, before it
# looks for the sandbox by its tag instead.
_START_SETTLE_SEC = 30

_MAX_ENDPOINT_PARENTS = 16


def resources(cpu: float, memory_mb: int, gpu: dict[str, Any] | None = None) -> ResourceOptions:
    """Requests and equal limits, so the sandbox gets exactly ``cpu`` (in millicores, rounded up) and ``memory_mb``, and
    ``gpu``, an SDK GPU request, when given."""
    if isinstance(cpu, bool) or not isinstance(cpu, (int, float)) or not math.isfinite(cpu) or cpu <= 0:
        raise ValueError("cpu must be a finite number greater than zero")
    if isinstance(memory_mb, bool) or not isinstance(memory_mb, int) or memory_mb <= 0:
        raise ValueError("memory must be a positive integer number of MB")
    shape = {"cpu": f"{math.ceil(cpu * 1000)}m", "memory": f"{memory_mb}Mi"}
    return ResourceOptions(requests=shape, limits=dict(shape), gpu=gpu)


def _is_gpu(value: Any) -> bool:
    """Whether ``value`` is a GPU request: an integer ``count`` of at least 1 and, optionally, a ``type``."""
    if not isinstance(value, dict) or not set(value) <= _GPU_KEYS:
        return False
    count = value.get("count")
    if isinstance(count, bool) or not isinstance(count, int) or count < 1:
        return False
    return "type" not in value or (isinstance(value["type"], str) and bool(value["type"].strip()))


def docker_disk_gb(disk_size_gb: float) -> int:
    if (isinstance(disk_size_gb, bool) or not isinstance(disk_size_gb, (int, float))
            or not math.isfinite(disk_size_gb) or disk_size_gb <= 0):
        raise ValueError("disk_size_gb must be a finite number greater than zero")
    return max(MIN_DOCKER_DISK_GB, math.ceil(disk_size_gb))


def _tag(text: str) -> str:
    """``text`` as a CoreWeave tag: letters, digits, ``.``, ``_`` and ``-``, at most 59, ending with a letter or digit."""
    return re.sub(r"[^A-Za-z0-9._-]+", "-", text)[:_MAX_TAG_LENGTH].rstrip("._-")


def sandbox_tags(attribution: Attribution, create_tag: str) -> list[str]:
    """``agentenv``, the create's unique tag, and one ``key.value`` tag per attribution entry."""
    tags = [SANDBOX_TAG, create_tag]
    tags += [tag for key in sorted(attribution) if (tag := _tag(f"{key}.{attribution[key]}"))]
    return list(dict.fromkeys(tags))


def sandbox_display_name(mode: str, attribution: Attribution, suffix: str, image: str | None = None) -> str:
    """The sandbox's name in the console: its mode; the pipeline step that made it, else the short name of the
    ``image`` it runs, without registry, tag or digest; and the create's unique suffix, since the Sandbox API refuses a
    name another active sandbox holds."""
    what = _tag(attribution.get(PIPELINE_STEP_KEY, "").rpartition("/")[2])
    if not what and image:
        what = _tag(image.partition("@")[0].rpartition("/")[2].partition(":")[0])
    return "-".join(part for part in (SANDBOX_TAG, mode, what, suffix) if part)


def services(ports: list[int]) -> list[Service]:
    endpoint = Endpoint(kind=EndpointKind.HTTPS, auth=EndpointAuth.OPEN,
                        request_timeout_seconds=ENDPOINT_REQUEST_TIMEOUT_SEC)
    return [Service(port=port, visibility=ServiceVisibility.PUBLIC, endpoint=endpoint) for port in ports]


def tunnel_urls(raw: Any) -> dict[int, str]:
    urls = {endpoint.port: endpoint.url for endpoint in raw.service_endpoints if endpoint.url}
    for url in urls.values():
        if parent := (urlparse(url).hostname or "").partition(".")[2]:
            _remember_egress_host(f"*.{parent}")
    return urls


def auth_headers(config: dict[str, Any]) -> AuthHeaders:
    """The headers the Sandbox API authenticates: a CoreWeave API key, or a W&B API key with an optional entity and
    project. Built here rather than by the SDK, which would read the process environment or W&B's settings files."""
    if config.get("api_key"):
        return AuthHeaders(headers={"Authorization": f"Bearer {config['api_key']}"}, strategy="api_key")
    headers = {"x-wandb-api-key": config["wandb_api_key"]}
    if config.get("wandb_entity"):
        headers["x-entity-id"] = config["wandb_entity"]
    if config.get("wandb_project"):
        headers["x-project-name"] = config["wandb_project"]
    return AuthHeaders(headers=headers, strategy="wandb_api_key")


async def _finish(cleanup: Any) -> None:
    """Run ``cleanup`` to its end in a task of its own though this one is cancelled meanwhile, and then honor the
    cancellation. ``asyncio.run`` cancels every task left when it ends and closes the loop once they are done, so
    cleanup left to a later callback would not run before the loop closed."""
    task = asyncio.ensure_future(cleanup)
    cancelled = False
    while not task.done():
        try:
            await asyncio.shield(task)
        except asyncio.CancelledError:
            cancelled = True
    if cancelled:
        raise asyncio.CancelledError


async def _purge_create(client: Client, create_tag: str) -> bool:
    """Ask the control plane to stop this create if the SDK offers tag-based purge (1.29+)."""
    purge = getattr(client.sandbox_cls, "purge", None)
    if purge is None:
        return False
    try:
        result = await purge(tags=[create_tag], auth=client.auth, base_url=client.base_url,
                             timeout_seconds=_PURGE_TIMEOUT_SEC)
    except Exception as exc:  # noqa: BLE001 - preserve the create failure
        logger.warning("Purging CoreWeave create %s failed: %s", create_tag, exc)
        return False
    if result.failed_sandbox_ids:
        logger.warning("CoreWeave could not stop sandboxes %s for create %s", result.failed_sandbox_ids, create_tag)
        return False
    if result.purge_count:
        logger.info("CoreWeave accepted a stop for %s sandbox(es) tagged %s", result.purge_count, create_tag)
    return result.purge_count > 0


async def _reap(client: Client, sandbox_id: str, create_tag: str) -> None:
    """Delete ``sandbox_id``, retrying."""
    for attempt in range(_REAP_ATTEMPTS):
        try:
            await client.delete(sandbox_id)
            logger.info("Deleted CoreWeave sandbox %s after its create failed or was cancelled", sandbox_id)
            return
        except Exception as exc:  # noqa: BLE001 - retried, then logged
            logger.warning("Deleting CoreWeave sandbox %s failed (attempt %s): %s", sandbox_id, attempt + 1, exc)
            if attempt + 1 < _REAP_ATTEMPTS:
                await asyncio.sleep(2**attempt)
    if await _purge_create(client, create_tag):
        return
    logger.error("CoreWeave sandbox %s from a failed create may still be running; it stops at its max lifetime",
                 sandbox_id)


async def _reclaim(client: Client, raw: Any, create_tag: str, starting: asyncio.Future) -> None:
    """Delete the sandbox a failed or cancelled create made, or may have made with its response lost: the one with the
    id its start request answered, or else the one tagged with the create's unique tag."""
    if not starting.done():
        await asyncio.wait({starting}, timeout=_START_SETTLE_SEC)
    if not starting.done():
        logger.warning("A cancelled CoreWeave create's start request is still unanswered after %ss; looking for its "
                       "sandbox by its tag %s", _START_SETTLE_SEC, create_tag)
        starting.add_done_callback(lambda done: _reap_late_start(client, raw, create_tag, done))
    elif not starting.cancelled():
        starting.exception()
    await _reap_created(client, raw, create_tag)


class CoreWeaveSandboxProvider(SandboxProvider):
    """Provision CoreWeave Sandboxes: containers that run a workload's image, and Docker-capable VMs.

    Credentials come from resolved provider config, never from the process environment: ``api_key`` (a CoreWeave
    Sandbox API key) or ``wandb_api_key``, each an ``env:`` or ``secret:`` reference in
    ``[sandbox.providers.coreweave.config]``. Workloads never see them. ``image``, ``docker_storage`` and
    ``runtime_class`` configure the VM's Docker host only. ``agent_gpu`` is the GPU every agent sandbox gets and
    ``container_gpu`` the one every other container gets; a VM gets none, since its Docker has no GPU runtime.
    """

    # The platform pulls a container's image by its name; only a VM loads a tarball or builds a context.
    CONTAINER_ACCEPTS = Accepts.NAME
    SANDBOX_ACCEPTS = Accepts.NAME
    WEBSOCKETS = True
    # An exposed port's URL is <port>-<sandbox id>.<runner label>.<domain>, and a CoreWeave wildcard covers exactly one
    # label, so no one entry covers every runner. Each parent seen on an exposed port is added here, and every
    # provider's allowlists include it, so a restricted agent on any provider reaches environments served there.
    EGRESS_HOSTS: ClassVar[tuple[str, ...]] = ()

    def __init__(
        self,
        *,
        api_key: str | None = None,
        wandb_api_key: str | None = None,
        wandb_entity: str | None = None,
        wandb_project: str | None = None,
        base_url: str | None = None,
        image: str = DEFAULT_IMAGE,
        docker_storage: str = DOCKER_STORAGE_LOOP,
        runtime_class: str = DEFAULT_RUNTIME_CLASS,
        placement_mode: str | None = None,
        placement_spillover: str | None = None,
        runner_ids: list[str] | None = None,
        create_retry_budget_seconds: float | None = None,
        agent_gpu: dict[str, Any] | None = None,
        container_gpu: dict[str, Any] | None = None,
        sandbox_cls: Any = cwsandbox.Sandbox,
    ):
        if bool(api_key) == bool(wandb_api_key):
            raise ValueError("Pass exactly one of api_key and wandb_api_key")
        self._image = image
        self._docker_storage = docker_storage
        self._runtime_class = runtime_class
        self._placement_mode = placement_mode
        self._placement_spillover = placement_spillover
        self._runner_ids = runner_ids
        self._create_retry_budget_seconds = create_retry_budget_seconds
        self._agent_gpu = agent_gpu
        self._container_gpu = container_gpu
        self._pinned_images: dict[str, str] = {}
        # sandbox_cls is injectable so unit tests never reach the Sandbox API.
        self._client = Client(
            sandbox_cls=sandbox_cls,
            auth=auth_headers({"api_key": api_key, "wandb_api_key": wandb_api_key, "wandb_entity": wandb_entity,
                               "wandb_project": wandb_project}),
            base_url=base_url,
        )
        # The SDK's SIGINT/SIGTERM handlers would stop sandboxes a later run reconnects to; agent-env tears down its own.
        # Raises only when another user of the SDK in this process installed them first.
        with contextlib.suppress(RuntimeError):
            cwsandbox.disable_signal_handlers()

    @classmethod
    def from_config(cls, **config: Any) -> Self:
        unknown = set(config) - _CONFIG_KEYS
        if unknown:
            raise ConfigError(f"{_SECTION} has unknown key(s): {sorted(unknown)}")
        for key in _STRING_KEYS:
            value = config.get(key)
            if value is not None and (not isinstance(value, str) or not value.strip()):
                raise ConfigError(f"{_SECTION} '{key}' must be a non-empty string")
        if bool(config.get("api_key")) == bool(config.get("wandb_api_key")):
            raise ConfigError(f"{_SECTION} requires exactly one of 'api_key' and 'wandb_api_key'")
        if config.get("api_key") and (config.get("wandb_entity") or config.get("wandb_project")):
            raise ConfigError(f"{_SECTION} takes 'wandb_entity' and 'wandb_project' only with 'wandb_api_key'")
        if config.get("docker_storage", DOCKER_STORAGE_LOOP) not in (DOCKER_STORAGE_LOOP, DOCKER_STORAGE_MEMORY):
            raise ConfigError(f"{_SECTION} 'docker_storage' must be {DOCKER_STORAGE_LOOP!r} or "
                              f"{DOCKER_STORAGE_MEMORY!r}")
        runner_ids = config.get("runner_ids")
        if runner_ids is not None and (not isinstance(runner_ids, list) or not runner_ids or not all(
                isinstance(runner, str) and runner.strip() for runner in runner_ids)):
            raise ConfigError(f"{_SECTION} 'runner_ids' must be a non-empty list of non-empty strings")
        budget = config.get("create_retry_budget_seconds")
        if budget is not None and (isinstance(budget, bool) or not isinstance(budget, (int, float))
                                   or not math.isfinite(budget) or budget < 0):
            raise ConfigError(f"{_SECTION} 'create_retry_budget_seconds' must be a finite number of seconds, 0 or more")
        if (spillover := config.get("placement_spillover")) is not None:
            try:
                spillover = PlacementSpillover(spillover.lower())
            except ValueError:
                raise ConfigError(f"{_SECTION} 'placement_spillover' must be one of "
                                  f"{[choice.value for choice in PlacementSpillover]}") from None
            # The SDK's own rules, checked here so a bad pair fails when the config loads rather than at a create.
            mode = (config.get("placement_mode") or "").lower()
            if spillover is PlacementSpillover.CKS_THEN_SERVERLESS and mode == "serverless":
                raise ConfigError(f"{_SECTION} 'placement_spillover' = 'cks_then_serverless' requires "
                                  "'placement_mode' = 'cks' or unset")
            if spillover is PlacementSpillover.SERVERLESS_THEN_CKS and mode == "cks":
                raise ConfigError(f"{_SECTION} 'placement_spillover' = 'serverless_then_cks' requires "
                                  "'placement_mode' = 'serverless' or unset")
            if spillover is PlacementSpillover.SERVERLESS_THEN_CKS and runner_ids:
                raise ConfigError(f"{_SECTION} 'placement_spillover' = 'serverless_then_cks' can't be combined with "
                                  "'runner_ids': serverless placement takes no runner pins")
        for key in ("agent_gpu", "container_gpu"):
            if (gpu := config.get(key)) is not None and not _is_gpu(gpu):
                raise ConfigError(f"{_SECTION} '{key}' must be a table of an integer 'count' of at least 1 and an "
                                  "optional non-empty string 'type', such as "
                                  '{ count = 1, type = "H100_NVLINK_80GB" }')
        return cls(**config)

    async def prepare_image(self, image: DockerImageArtifact, *, attribution: Attribution | None = None) -> None:
        """Remember the artifact's digest so native containers pull that version rather than its mutable tag."""
        if image.image_digest:
            self._pinned_images[image.image_name] = image.pinned_name
        else:
            self._pinned_images.pop(image.image_name, None)

    @classmethod
    def supports_network_policy(cls, policy: NetworkPolicy) -> bool:
        """Allow-all, or an allowlist of hostnames, IP addresses and CIDRs. A hostname entry allows HTTPS on port 443
        only. The runner's policy may still refuse hostname rules, or ranges outside the public internet, when the
        sandbox is created."""
        try:
            network_options(policy)
        except ValueError:
            return False
        return True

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
    ) -> CoreWeaveSandbox:
        """Create a CoreWeave Sandbox that is a Docker host and expose ``exposed_ports`` as public HTTPS endpoints.
        ``timeout`` is the sandbox's hard maximum lifetime. It boots the configured image, so a per-call ``image`` is
        refused rather than ignored; ``boot_mode`` has no CoreWeave equivalent and is ignored."""
        if image is not None:
            raise ValueError(
                "CoreWeave sandboxes boot the image in [sandbox.providers.coreweave.config]; a per-call image is "
                "unsupported"
            )
        if boot_mode is not None:
            logger.warning("Ignoring boot_mode=%s: CoreWeave sandboxes have no boot modes", boot_mode)
        ports = list(dict.fromkeys(exposed_ports or []))
        return await self._launch(
            CoreWeaveSandbox,
            ports=ports,
            timeout=timeout,
            attribution=attribution,
            network_policy=network_policy,
            ready=(lambda sandbox: sandbox.setup_vm_for_gateway(ports)) if setup_for_gateway else None,
            command="/bin/sh",
            args=["-c", host_setup_script(self._docker_storage, docker_disk_gb(disk_size_gb))],
            container_image=self._image,
            resources=resources(cpu, memory),
            runtime_class=self._runtime_class,
            security_context=SecurityContext(privileged=True),
        )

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
    ) -> CoreWeaveContainerSandbox:
        """A native container (``_create_native``) with ``container_gpu``."""
        if private_network:
            raise ValueError("CoreWeave sandboxes share no private network, so containers can't be put on one")
        return await self._create_native(
            image_name=image_name, port=port, env=env, cpu=cpu, memory=memory, disk_size_gb=disk_size_gb,
            timeout=timeout, attribution=attribution, network_policy=network_policy, gpu=self._container_gpu,
        )

    async def create_sandbox(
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
    ) -> CoreWeaveContainerSandbox:
        """An agent's native container (``_create_native``) with ``agent_gpu``."""
        return await self._create_native(
            image_name=image_name, port=port, env=env, cpu=cpu, memory=memory, disk_size_gb=disk_size_gb,
            timeout=timeout, attribution=attribution, network_policy=network_policy, gpu=self._agent_gpu,
        )

    async def _create_native(
        self,
        *,
        image_name: str,
        port: int,
        env: dict[str, str],
        cpu: float,
        memory: int,
        disk_size_gb: float,
        timeout: int,
        attribution: Attribution | None,
        network_policy: NetworkPolicy | None,
        gpu: dict[str, Any] | None,
    ) -> CoreWeaveContainerSandbox:
        """Create a CoreWeave Sandbox that runs ``image_name`` itself, unprivileged, with its own entrypoint and
        command, ``env`` and ``gpu``, and expose ``port`` as a public HTTPS endpoint. ``timeout`` is its hard maximum
        lifetime; ``disk_size_gb`` has no CoreWeave equivalent and is logged as ignored. The platform pulls the image
        without the image store's credentials, so an image in a registry they are for is refused."""
        # Every caller passes a size, so this is info rather than a warning on each deploy.
        logger.info("Ignoring disk_size_gb=%s: a CoreWeave container sandbox has no disk size to set", disk_size_gb)
        # Chosen before any await, so another deploy preparing this tag at another digest meanwhile can't swap it.
        image = self._pinned_images.get(image_name, image_name)
        store = get_config().get_image_store_at(image_name)
        if (auth := await asyncio.to_thread(store.auth, image_name)) is not None:
            raise ValueError(
                f"CoreWeave pulls {image_name} itself, without the credentials agent-env's image store holds for "
                f"{auth.registry}; run it from a registry CoreWeave can pull from without them"
            )
        return await self._launch(
            CoreWeaveContainerSandbox,
            ports=[port],
            timeout=timeout,
            attribution=attribution,
            network_policy=network_policy,
            image=image,
            gpu=gpu,
            # A single container's spec, not the SDK's single-container arguments, which would replace an unset command
            # with its own default: the image's entrypoint and command must run.
            containers=[Container(image=image, environment_variables=dict(env), resources=resources(cpu, memory, gpu))],
        )

    async def _launch(
        self,
        adapter: Any,
        *,
        ports: list[int],
        timeout: int,
        attribution: Attribution | None,
        network_policy: NetworkPolicy | None,
        ready: Callable[[Any], Awaitable[None]] | None = None,
        image: str | None = None,
        gpu: dict[str, Any] | None = None,
        **spec: Any,
    ) -> Any:
        """Create a sandbox from ``spec``, wait for it to run and for ``ready``, and wrap it in ``adapter``; one whose
        create fails or is cancelled is deleted before this ends. ``image``, the one a container runs, names it, and
        ``gpu``, the GPU its spec asks for, is named when the create is refused for want of a runner to take it."""
        if isinstance(timeout, bool) or not isinstance(timeout, int) or timeout <= 0:
            raise ValueError("timeout must be a positive integer number of seconds")
        effective_policy = self.effective_network_policy(network_policy)
        if not self.supports_network_policy(effective_policy):
            raise NetworkPolicyUnsupportedError(
                f"CoreWeave enforces allow-all or an allowlist of hostnames, IP addresses and CIDRs, not "
                f"{effective_policy.to_dict()}"
            )
        metadata = {
            key: str(value)
            for key, value in apply_default_attribution(dict(attribution or {})).items()
            if value is not None
        }
        suffix = uuid.uuid4().hex[:12]
        create_tag = f"{SANDBOX_TAG}-{suffix}"
        raw = self._client.sandbox_cls(
            auth=self._client.auth,
            base_url=self._client.base_url,
            max_lifetime_seconds=timeout,
            tags=sandbox_tags(metadata, create_tag),
            display_name=sandbox_display_name(adapter.mode, metadata, suffix, image),
            runner_ids=self._runner_ids,
            placement_mode=self._placement_mode,
            placement_spillover=self._placement_spillover,
            create_retry_budget_seconds=self._create_retry_budget_seconds,
            network=network_options(effective_policy),
            services=services(ports),
            **spec,
        )
        try:
            await self._start(raw, create_tag)
        except (cwsandbox.SandboxResourceExhaustedError, cwsandbox.SandboxUnavailableError) as exc:
            if gpu is None or (isinstance(exc, cwsandbox.SandboxUnavailableError) and exc.reason != _NO_RUNNER):
                raise
            raise type(exc)(
                f"{exc}; requested GPU {gpu}; check runner GPU type support and available capacity",
                reason=exc.reason, metadata=exc.metadata, retry_delay=exc.retry_delay,
            ) from exc
        applied = policy_from_egress(raw.effective_egress, raw.effective_dns_egress)
        if applied is None:
            logger.warning("CoreWeave sandbox %s reports egress rules agent-env can't represent; its network policy "
                           "is recorded as unknown", raw.sandbox_id)
        sandbox = adapter(raw, client=self._client, tunnel_urls=tunnel_urls(raw), network_policy=applied,
                          command_timeout=timeout)
        try:
            if effective_policy.closed and applied != effective_policy:
                raise NetworkPolicyUnsupportedError(
                    f"CoreWeave sandbox {raw.sandbox_id} did not confirm a closed network including DNS"
                )
            if missing := [port for port in ports if port not in sandbox.tunnel_urls]:
                raise RuntimeError(f"CoreWeave sandbox {sandbox.sandbox_id} has no endpoint for port(s) {missing}")
            logger.info("CoreWeave sandbox started: sandbox_id=%s mode=%s runner=%s ports=%s attribution=%s",
                        sandbox.sandbox_id, sandbox.mode, raw.runner_id, ports, metadata)
            if ready is not None:
                await ready(sandbox)
            return sandbox
        except BaseException:
            await _finish(_reap(self._client, sandbox.sandbox_id, create_tag))
            raise

    async def _start(self, raw: Any, create_tag: str) -> None:
        """Start ``raw`` and wait for it to run. The SDK runs the create on its own event loop, so cancelling this task
        doesn't stop a create the server has taken; a sandbox that would otherwise run with no handle until its max
        lifetime is deleted before this ends: the one a failed or cancelled create makes, and the one it may have made
        with its response lost."""
        starting = asyncio.ensure_future(raw.start())
        try:
            await asyncio.shield(starting)
            await raw
        except BaseException:
            await _finish(_reclaim(self._client, raw, create_tag, starting))
            raise

    async def get_sandbox(self, sandbox_id: str) -> CoreWeaveContainerSandbox | CoreWeaveSandbox:
        """Reconnect, restoring the mode, the exposed ports and the applied egress policy. The mode is read from the
        sandbox's own spec: a VM is the one started by the Docker host's setup script."""
        try:
            raw = await self._client.get(sandbox_id)
        except cwsandbox.SandboxNotFoundError as exc:
            raise SandboxNotFoundError(f"CoreWeave sandbox {sandbox_id!r} was not found") from exc
        if raw.status in GONE_STATUSES:
            raise SandboxNotFoundError(f"CoreWeave sandbox {sandbox_id!r} has ended ({raw.status})")
        docker_host = runs_docker_host(raw)
        if docker_host is None:
            raise RuntimeError(f"CoreWeave sandbox {sandbox_id!r} reports no container spec, so whether it is a "
                               "container or a VM is unknown")
        adapter = CoreWeaveSandbox if docker_host else CoreWeaveContainerSandbox
        return adapter(
            raw,
            client=self._client,
            tunnel_urls=tunnel_urls(raw),
            network_policy=policy_from_egress(raw.effective_egress, raw.effective_dns_egress),
            command_timeout=_RECONNECT_COMMAND_TIMEOUT_SEC,
        )

    async def terminate_sandbox(self, sandbox_id: str) -> None:
        await self._client.delete(sandbox_id)


def _remember_egress_host(host: str) -> None:
    known = CoreWeaveSandboxProvider.EGRESS_HOSTS
    if host not in known and len(known) < _MAX_ENDPOINT_PARENTS:
        CoreWeaveSandboxProvider.EGRESS_HOSTS = (*known, host)


# Deletes of sandboxes a create made after its cleanup stopped waiting, held so they aren't collected mid-run.
_late_reaps: set[asyncio.Task] = set()


def _reap_late_start(client: Client, raw: Any, create_tag: str, starting: asyncio.Future) -> None:
    """Delete the sandbox a start request made after its create's cleanup stopped waiting for it, whether the request
    answered with its id or failed with its response lost. This runs only while the event loop does; a sandbox made
    after it closes stops at its max lifetime."""
    if starting.cancelled():
        return
    starting.exception()
    task = asyncio.ensure_future(_reap_created(client, raw, create_tag))
    _late_reaps.add(task)
    task.add_done_callback(_late_reaps.discard)


async def _reap_created(client: Client, raw: Any, create_tag: str) -> None:
    """Delete the sandbox a create made: the one with the id its start request answered, or else the one tagged with
    the create's unique tag."""
    if raw.sandbox_id:
        await _reap(client, raw.sandbox_id, create_tag)
        return
    try:
        found = await client.list([create_tag])
    except Exception as exc:  # noqa: BLE001 - best effort; the sandbox still stops at its max lifetime
        logger.warning("Could not look for a CoreWeave sandbox tagged %s left by a failed create: %s", create_tag, exc)
        await _purge_create(client, create_tag)
        return
    for sandbox in found:
        await _reap(client, sandbox.sandbox_id, create_tag)
