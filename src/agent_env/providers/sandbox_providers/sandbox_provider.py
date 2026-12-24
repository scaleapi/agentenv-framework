"""Pluggable sandbox provider — the compute backend behind every env and agent sandbox."""

from __future__ import annotations

import logging
import os
import shlex
from abc import ABC
from enum import Enum
from typing import TYPE_CHECKING, Any, ClassVar, Optional, Self
from urllib.parse import urlparse

from agent_env.plugins import _registration
from agent_env.attribution import Attribution
from agent_env.config import runtime
from agent_env.config import ENV_REF_PREFIX
from agent_env.config.errors import ConfigError
from agent_env.utils.docker.build import DEFAULT_BUILD_PLATFORM
from agent_env.providers.sandbox_providers.sandbox import (
    NetworkPolicy,
    NetworkPolicyUnsupportedError,
    Sandbox,
    VmSandbox,
    port_bindings,
)

if TYPE_CHECKING:
    from agent_env.artifact.artifacts.docker_image import DockerImageArtifact
    from agent_env.config.runtime import Config

logger = logging.getLogger(__name__)

SANDBOX_MODE_VM = "vm"
SANDBOX_MODE_CONTAINER = "container"
SHARED_BOX_DEFAULT_TIMEOUT_S = 2 * 3600


class SandboxProviderTypeError(ConfigError):
    """A config-registered provider produced a Sandbox whose ``.type`` != its ``[sandbox.providers.<name>]`` key."""


class SandboxBackendNotListed(ValueError):
    """A registered backend that ``[sandbox] backends`` leaves out."""


class SandboxNotFoundError(LookupError):
    """The requested sandbox no longer exists; cleanup may treat it as already done."""


class Accepts(Enum):
    """The images a sandbox provider can run, by the form the store keeps an image in."""

    LOADABLE = "loadable"  # any a VM can get: a tar.gz it loads, a registry name it pulls, a build context it builds
    NAME = "name"  # one it starts by its name, which an image that is only a build context gets only from a build
    NAME_OR_CONTEXT = "name_or_context"  # one it starts by its name, or builds first from its build context (prepare_image)

    def problem(self, image: DockerImageArtifact, *, on_this_machine: bool) -> str | None:
        """Why a provider that accepts these, whose sandboxes run ``on_this_machine`` or elsewhere, can't run ``image``,
        or None when it can: one elsewhere can't pull from a registry on this machine."""
        if self is Accepts.LOADABLE:
            return image.load_problem(on_this_machine=on_this_machine)
        if self is Accepts.NAME_OR_CONTEXT and image.buildable:
            return None  # the provider builds what it can't pull
        return image.by_name_problem(on_this_machine=on_this_machine)


class SandboxProvider(ABC):
    """Compute backend that provisions sandboxes. Selected via [sandbox] default / build_sandbox_provider(); swap via set_sandbox_provider()."""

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
        attribution: Optional[Attribution] = None,
        network_policy: Optional[NetworkPolicy] = None,
    ) -> Sandbox:
        raise NotImplementedError(f"{type(self).__name__} does not support create_sandbox")

    async def create_vm(
        self,
        *,
        image: Optional[str] = None,
        boot_mode: Optional[str] = None,
        cpu: float = 1.0,
        memory: int = 8192,
        disk_size_gb: float = 10,
        timeout: int = 3600 * 2,
        exposed_ports: Optional[list[int]] = None,
        setup_for_gateway: bool = True,
        attribution: Optional[Attribution] = None,
        network_policy: Optional[NetworkPolicy] = None,
        env: Optional[dict[str, str]] = None,
    ) -> VmSandbox:
        """A VM. A provider whose ``disk_image_platforms`` names a platform boots a computer's disk form, ``image``, an
        image holding ``computer.DISK_FILE``, for it, its ``env`` in the disk's NoCloud seed; such a sandbox has no exec
        channel."""
        raise NotImplementedError(f"{type(self).__name__} does not support create_vm")

    async def create_shared_box(
        self,
        box_id: str,
        *,
        cpu: float = 1.0,
        memory: int = 8192,
        timeout: int = SHARED_BOX_DEFAULT_TIMEOUT_S,
        exposed_ports: Optional[list[int]] = None,
        setup_for_gateway: bool = True,
        attribution: Optional[Attribution] = None,
        network_policy: Optional[NetworkPolicy] = None,
    ) -> VmSandbox:
        """A VM for several tasks' slots, shared box ``box_id``, which no single task's terminate ends."""
        raise NotImplementedError(f"{type(self).__name__} does not support shared boxes")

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
        attribution: Optional[Attribution] = None,
        network_policy: Optional[NetworkPolicy] = None,
        private_network: bool = False,
        shm_mb: Optional[int] = None,
    ) -> Sandbox:
        """Provision a sandbox with the registry image already running as a container.

        On return, ``tunnel_urls[port]`` is populated and the container listens on ``port``.
        Caller still owns readiness polling for the container's own endpoints. ``private_network`` puts it on a
        network this provider's other such containers share, at its ``private_host``. ``shm_mb`` is the MiB the
        container's ``/dev/shm`` holds, which a deploy passes only to a provider whose SHARED_MEMORY says it gives them.

        Default implementation: a container-only backend uses create_sandbox; a VM backend creates
        a VM, pulls the image, and starts it. Backends that bake the image in at creation override.
        """
        if private_network:
            raise ValueError(f"{type(self).__name__} runs each container in a VM of its own, so it can't put "
                             "containers on a private network they share")
        if (type(self).create_vm is SandboxProvider.create_vm
                and type(self).create_sandbox is not SandboxProvider.create_sandbox):
            return await self.create_sandbox(
                image_name=image_name, port=port, env=env, cpu=cpu, memory=memory,
                disk_size_gb=disk_size_gb, timeout=timeout, attribution=attribution,
                network_policy=network_policy,
            )
        sandbox = await self.create_vm(
            cpu=cpu, memory=memory, disk_size_gb=disk_size_gb,
            exposed_ports=[port], timeout=timeout,
            attribution=attribution,
            network_policy=network_policy,
        )
        try:
            await sandbox.pull_images([image_name])
            await self._start_container(sandbox, image_name=image_name, port=port, env=env, shm_mb=shm_mb)
            sandbox.mode = SANDBOX_MODE_CONTAINER
            return sandbox
        except BaseException:
            try:
                await sandbox.terminate()
            except Exception:
                pass
            raise

    async def reset_container(self, sandbox: Sandbox, *, image_name: str, port: int, env: dict[str, str],
                              shm_mb: Optional[int] = None) -> None:
        """Reset the container create_container ran on ``sandbox`` to a fresh one of ``image_name`` with ``env`` and
        ``shm_mb``, reached on ``port`` as before: the sandbox, its id and its URLs stay. A backend whose sandbox is the
        container itself can't reset it in place."""
        if not isinstance(sandbox, VmSandbox):
            raise NotImplementedError(f"{type(self).__name__}'s sandbox is the container itself, so it can't be reset "
                                      "in place")
        await sandbox.exec_script(f"docker rm -f {shlex.quote(sandbox.container_name)} > /dev/null")
        await self._start_container(sandbox, image_name=image_name, port=port, env=env, shm_mb=shm_mb)

    async def reset_vm(self, sandbox: Sandbox, *, image: str, env: dict[str, str]) -> None:
        """Boot the disk create_vm booted on ``sandbox`` afresh, from ``image`` with ``env``, reached on its ports as
        before: the sandbox, its id and its URLs stay."""
        raise NotImplementedError(f"{type(self).__name__} can't boot a disk afresh in place")

    async def prepare_image(self, image: DockerImageArtifact, *, attribution: Optional[Attribution] = None) -> None:
        """Get ready to run ``image`` by its name, before create_sandbox or create_container is asked for it and outside
        any deadline on creating one, for the deploy ``attribution`` describes, as it describes the sandbox. Does
        nothing here; a provider that builds a context-only image itself builds it."""

    async def _start_container(self, sandbox: VmSandbox, *, image_name: str, port: int, env: dict[str, str],
                               shm_mb: Optional[int] = None) -> None:
        """Run the pulled ``image_name`` as the sandbox's container, publishing ``port``, with ``shm_mb`` MiB of
        ``/dev/shm``."""
        args = self._container_args(sandbox, image_name=image_name, port=port, env=env, shm_mb=shm_mb)
        await sandbox.exec_script(f"docker run -d {args} > /dev/null")

    def _container_args(self, sandbox: VmSandbox, *, image_name: str, port: int, env: dict[str, str],
                        shm_mb: Optional[int] = None) -> str:
        """The ``docker run`` / ``docker create`` arguments for the sandbox's container."""
        env_flags = " \\\n    ".join(f"-e {shlex.quote(k)}={shlex.quote(v)}" for k, v in env.items())
        extra_args = f"{self.EXTRA_CONTAINER_RUN_ARGS} " if self.EXTRA_CONTAINER_RUN_ARGS else ""
        shm_args = f"--shm-size {int(shm_mb)}m " if shm_mb else ""
        return (
            f"--name {shlex.quote(sandbox.container_name)} {self._publish_args(sandbox, port)} {extra_args}{shm_args}"
            f"\\\n    {env_flags} \\\n    {shlex.quote(image_name)}"
        )

    def _publish_args(self, sandbox: VmSandbox, port: int) -> str:
        """How the sandbox's container is reached on ``port``: published on the sandbox's host."""
        return " ".join(f"-p {spec}" for spec in port_bindings(sandbox.host_ips, sandbox.host_port(port), port))

    async def get_sandbox(self, sandbox_id: str) -> Sandbox:
        raise NotImplementedError(f"{type(self).__name__} does not support get_sandbox")

    async def terminate_sandbox(self, sandbox_id: str) -> None:
        """Terminate a sandbox this provider made, by id; one that has already finished or is gone is terminated.
        A backend that can terminate without a live handle overrides this, so teardown doesn't need one."""
        try:
            sandbox = await self.get_sandbox(sandbox_id)
        except SandboxNotFoundError:
            return
        await sandbox.terminate()

    async def close(self) -> None:
        pass

    @classmethod
    def from_config(cls, **config: Any) -> Self:
        """Construct from a resolved config table; backends that need custom wiring override this."""
        return cls(**config)

    # Internal→external host rewrites for URLs issued on this platform ({} = none).
    URL_REWRITES: ClassVar[dict[str, str]] = {}

    # What it declares, which nothing outside the providers reads any other way. A provider that declares nothing has
    # its sandboxes off this machine, runs its containers' images by name on no private network, and gives an agent's
    # sandbox the images that follow from what it implements (SANDBOX_ACCEPTS).
    #
    # Whether its sandboxes run on this machine: an image only this machine holds (in a registry or object store on
    # it) reaches them, they reach this machine's loopback as ``host.docker.internal`` (resolved by Docker, or by the
    # provider's ``extra_hosts``), they trust the local transfer CA, and a gateway's infra envs are built here for
    # them. They are containers on this machine's Docker, or VMs here (``REACHES_HOST_AT``).
    ON_THIS_MACHINE: ClassVar[bool] = False
    # For a provider on this machine, the address its sandboxes' requests to this machine's names arrive at: None for
    # containers on this machine's Docker, which arrive at the address ``host.docker.internal`` maps to, where the
    # local grant server listens by default; for a VM here whose networking forwards this machine's names to an
    # address of its own, that address: ``127.0.0.1``, which the server serves as well by default, or another the
    # server is bound to. From such a VM, this machine's addresses by number aren't reached.
    REACHES_HOST_AT: ClassVar[str | None] = None
    # The sandbox modes it creates, derived for each provider class from what it implements (``__init_subclass__``):
    # SANDBOX_MODE_CONTAINER when it implements create_sandbox, SANDBOX_MODE_VM when it implements create_vm.
    SUPPORTED_SANDBOX_MODES: ClassVar[frozenset[str]] = frozenset()
    # The images create_container runs.
    CONTAINER_ACCEPTS: ClassVar[Accepts] = Accepts.NAME
    # The images create_sandbox, an agent's sandbox, runs; derived for a provider class that doesn't declare them
    # (``__init_subclass__``): those a VM loads when it implements create_vm, since its create_sandbox gives a bare VM
    # the deploy loads the image into, and else CONTAINER_ACCEPTS, since its create_sandbox is one of its containers.
    # One whose create_sandbox differs declares them, as the local provider does, and its subclasses keep them.
    SANDBOX_ACCEPTS: ClassVar[Accepts] = Accepts.NAME
    _DECLARES_SANDBOX_ACCEPTS: ClassVar[bool] = False
    # Whether create_container(private_network=True) puts containers on a network they share.
    PRIVATE_NETWORK: ClassVar[bool] = False
    # Whether its sandboxes' exposed ports carry WebSockets both ways, as a website browser's CDP address needs: on
    # where our own tests or its tunnel's documentation say so.
    WEBSOCKETS: ClassVar[bool] = False
    # Whether the container create_container or reset_container runs has the /dev/shm their shm_mb asks for, or more:
    # sized to it, as the default VM path's docker run does, or larger by default. A deploy passes shm_mb to no other
    # provider. Derived for a provider class that doesn't declare it (``__init_subclass__``): on for the default VM
    # path, off for a container-only backend and for a class that overrides either method.
    SHARED_MEMORY: ClassVar[bool] = False

    def __init_subclass__(cls, **kwargs: Any) -> None:
        super().__init_subclass__(**kwargs)
        cls.SUPPORTED_SANDBOX_MODES = frozenset(
            mode for mode, method in ((SANDBOX_MODE_CONTAINER, "create_sandbox"), (SANDBOX_MODE_VM, "create_vm"))
            if getattr(cls, method) is not getattr(SandboxProvider, method))
        if "SANDBOX_ACCEPTS" in cls.__dict__:
            cls._DECLARES_SANDBOX_ACCEPTS = True
        elif not cls._DECLARES_SANDBOX_ACCEPTS:
            cls.SANDBOX_ACCEPTS = (Accepts.LOADABLE if SANDBOX_MODE_VM in cls.SUPPORTED_SANDBOX_MODES
                                   else cls.CONTAINER_ACCEPTS)
        if "SHARED_MEMORY" not in cls.__dict__:
            if {"create_container", "reset_container"} & cls.__dict__.keys():
                cls.SHARED_MEMORY = False
            elif cls.create_container is SandboxProvider.create_container:
                cls.SHARED_MEMORY = SANDBOX_MODE_VM in cls.SUPPORTED_SANDBOX_MODES

    @property
    def links(self) -> tuple[SandboxProvider, ...]:
        """The providers a deploy on this one may run on, in the order it tries them: itself, or a chain's."""
        return (self,)

    def sandbox_problem(self, sandbox: Sandbox, image: DockerImageArtifact) -> str | None:
        """Why ``sandbox``, which create_sandbox gave to run ``image``, can't run it, or None when it can: a VM that
        can't load it, or a container from a provider whose SANDBOX_ACCEPTS takes images as a VM loads them, which runs
        only the images its containers do (CONTAINER_ACCEPTS). One that declares other images is taken at its word."""
        name = type(self).__name__
        if sandbox.mode == SANDBOX_MODE_VM:
            problems = sandbox.load_problems([image]) if isinstance(sandbox, VmSandbox) else []
            return f"{name} gave a VM that can't load the image: {'; '.join(problems)}" if problems else None
        if self.SANDBOX_ACCEPTS is not Accepts.LOADABLE:
            return None
        if (problem := self.CONTAINER_ACCEPTS.problem(image, on_this_machine=sandbox.ON_THIS_MACHINE)) is None:
            return None
        return (f"{name} gave a container, which can't run the image: {problem}; its SANDBOX_ACCEPTS is LOADABLE, the "
                "default for a provider that implements create_vm, so declare the images its containers run instead: "
                f"SANDBOX_ACCEPTS = Accepts.{self.CONTAINER_ACCEPTS.name}")

    def url_from_sandbox(self, url: str) -> str:
        """``url``, of a service this process reaches, as its sandboxes reach it."""
        return url

    # Extra flags spliced into the agent container's `docker run` in create_container ("" = none).
    # Backends set this for host-specific needs (e.g. local Linux needs --add-host so the
    # externalized host.docker.internal endpoint resolves inside the container).
    EXTRA_CONTAINER_RUN_ARGS: ClassVar[str] = ""

    @classmethod
    def get_external_url(cls, url: str) -> str:
        """Rewrite a platform-issued URL to its externally reachable form.

        Applies ``URL_REWRITES`` longest-key-first (keys may nest); identity
        when nothing matches.
        """
        for host in sorted(cls.URL_REWRITES, key=len, reverse=True):
            if host in url:
                return url.replace(host, cls.URL_REWRITES[host])
        return url

    @classmethod
    def shares_network_with(cls, sandbox_type: Optional[str]) -> bool:
        """Whether a workload on ``sandbox_type`` can reach this platform's internal URLs.

        Default: sandboxes of the same provider share a network. Override to widen
        (multi-type platform families) or narrow (isolated tenancy).
        """
        if sandbox_type is None:
            return False
        try:
            return _sandbox_provider_class(sandbox_type) is cls
        except Exception:
            return False

    # Env vars workloads need to reach this platform's URLs: name -> env:/secret: ref or literal.
    CONTAINER_ENV: ClassVar[dict[str, str]] = {}

    # Headers for this platform's URLs: host pattern ("*.suffix" or exact) -> header -> env:NAME
    # (a CONTAINER_ENV entry) or literal.
    REQUEST_HEADERS: ClassVar[dict[str, dict[str, str]]] = {}

    # Hosts on this platform a restricted workload must still reach.
    EGRESS_HOSTS: ClassVar[tuple[str, ...]] = ()

    @classmethod
    def supports_network_policy(cls, policy: NetworkPolicy) -> bool:
        """Whether this backend can enforce ``policy``. Default: unrestricted only."""
        return not policy.restricts_egress

    @classmethod
    def native_platforms(cls) -> frozenset[str]:
        """The platforms its containers run without emulation."""
        return frozenset({DEFAULT_BUILD_PLATFORM})

    @classmethod
    def disk_image_platforms(cls) -> frozenset[str]:
        """The platforms whose disk images (a computer's disk form) its create_vm boots without emulation: none here."""
        return frozenset()

    @classmethod
    def vm_bundle_platforms(cls) -> frozenset[str]:
        """The platforms whose VM bundles (a computer's vm_bundle form) its create_vm boots, as ``<os>/<arch>``: none
        here."""
        return frozenset()

    @classmethod
    def effective_network_policy(cls, policy: Optional[NetworkPolicy]) -> NetworkPolicy:
        """``policy`` with every contributing platform's hosts and this one's own unioned in; identity unless it
        allowlists."""
        if policy is None:
            return NetworkPolicy()
        return policy.with_hosts(dict.fromkeys((*all_sandbox_egress_hosts(), *_egress_hosts_of([cls]))))


# --- Provider registry: built-ins + config.toml [sandbox.providers] ---

_DEFAULT_SANDBOX_SPEC = "local"
_DEFAULT_AGENT_SANDBOX_SPEC = "local"

_BUILTIN_SANDBOX_PROVIDERS: dict[str, str] = {
    "modal": "agent_env.providers.sandbox_providers.modal_sandbox:ModalSandboxProvider",
    "modal_vm": "agent_env.providers.sandbox_providers.modal_vm_sandbox:ModalVmSandboxProvider",
    "e2b": "agent_env.providers.sandbox_providers.e2b:E2BSandboxProvider",
    "sail_vm": "agent_env.providers.sandbox_providers.sail_vm.provider:SailVmSandboxProvider",
    "smol_vm": "agent_env.providers.sandbox_providers.smol_vm.provider:SmolVmSandboxProvider",
    "tensorlake": "agent_env.providers.sandbox_providers.tensorlake.provider:TensorlakeSandboxProvider",
    "vercel": "agent_env.providers.sandbox_providers.vercel.provider:VercelSandboxProvider",
    "tenki": "agent_env.providers.sandbox_providers.tenki.provider:TenkiSandboxProvider",
    "boxd": "agent_env.providers.sandbox_providers.boxd.provider:BoxdSandboxProvider",
    "daytona": "agent_env.providers.sandbox_providers.daytona.provider:DaytonaSandboxProvider",
    "boat": "agent_env.providers.sandbox_providers.boat.provider:BoatSandboxProvider",
    "coreweave": "agent_env.providers.sandbox_providers.coreweave.provider:CoreWeaveSandboxProvider",
    "agent37": "agent_env.providers.sandbox_providers.agent37.provider:Agent37SandboxProvider",
    "kosa8": "agent_env.providers.sandbox_providers.kosa8.provider:Kosa8SandboxProvider",
    "local": "agent_env.providers.sandbox_providers.local_docker.provider:LocalSandboxProvider",
    "lume": "agent_env.providers.sandbox_providers.lume.provider:LumeSandboxProvider",
}



def _sandbox_config(source: Config | None = None) -> dict:
    

    return (source or runtime.get_config()).section("sandbox")


def apply_default_attribution(attribution: Attribution) -> Attribution:
    """``attribution`` with every dimension the caller left unset (absent or None) filled
    from config.toml ``[sandbox.attribution]``. Values take ``env:NAME?default`` references."""
    from agent_env.config import interpolate

    resolved = dict(attribution)
    for name, value in interpolate(_sandbox_config().get("attribution", {})).items():
        if resolved.get(name) is None:
            resolved[name] = value
    return resolved


def _default_sandbox_spec() -> str:
    return _sandbox_config().get("default", _DEFAULT_SANDBOX_SPEC)


def _agent_sandbox_spec() -> str:
    return _sandbox_config().get("agent_default", _DEFAULT_AGENT_SANDBOX_SPEC)


def sandbox_defaults() -> dict[str, str]:
    """The provider specs the config asks for, for env and agent sandboxes alike (``default``) and for agents
    (``agent_default``): what a deploy that names none, with no override, runs on, a fallback chain's links in order,
    written as ``build_sandbox_provider`` reads them (``spec_links``), so specs that build the same chain are equal."""
    return {name: ",".join(spec_links(str(spec)))
            for name, spec in (("default", _default_sandbox_spec()), ("agent_default", _agent_sandbox_spec()))}


def spec_links(spec: str) -> list[str]:
    """The provider names a sandbox spec names, a fallback chain's in the order it tries them."""
    return [name.strip() for name in spec.split(",") if name.strip()]


def _build_registry(source: Config | None = None) -> dict[str, dict]:
    """Built-ins, then ``agent_env.sandbox_providers`` plugins, then config.toml
    ``[sandbox.providers]`` declared in ``source``."""
    registry: dict[str, dict] = {name: {"impl": impl} for name, impl in _BUILTIN_SANDBOX_PROVIDERS.items()}
    from_plugins = _registration.merge(
        registry,
        _registration.SANDBOX_PROVIDERS,
        _validate_plugin,
        source=source,
        entry=lambda cls: {"impl": cls},
    )
    _merge_config_toml_sandbox_providers(registry, source=source, from_plugins=from_plugins)
    return registry


def _validate_plugin(name: str, loaded: Any) -> type[SandboxProvider]:
    cls = _registration.require_subclass(loaded, SandboxProvider)
    if problem := _unimplemented(cls):
        raise TypeError(problem)
    return cls


def _unimplemented(cls: type[SandboxProvider]) -> str | None:
    """What ``cls`` still has to implement to work as a sandbox provider, if anything: a sandbox mode at least,
    create_sandbox or create_vm."""
    return _registration.unimplemented(cls, SandboxProvider) or (
        None if cls.SUPPORTED_SANDBOX_MODES else f"{cls.__qualname__} must implement create_sandbox or create_vm")


def _get_sandbox_registry() -> dict[str, dict]:
    from agent_env.config import runtime

    return runtime.get_config().sandbox_registry()


def _merge_config_toml_sandbox_providers(
    registry: dict[str, dict],
    *,
    source: Config | None = None,
    from_plugins: _registration.Registrations | None = None,
) -> None:
    """Register ``[sandbox.providers]`` entries (a ``module:Class`` string or a table with ``impl`` +
    optional ``config``) under their name. A table for a BUILT-IN name may carry ``config`` only —
    a built-in's impl cannot be replaced from config. A table for a PLUGIN's name may carry
    ``config`` only, or an ``impl`` that replaces the plugin's with a warning. Other collisions
    and bad impls fail loud."""
    from agent_env.config import ConfigError, load_impl

    from_plugins = from_plugins if from_plugins is not None else _registration.Registrations.empty()
    for name, entry in _sandbox_config(source).get("providers", {}).items():
        where = f"[sandbox.providers.{name}]"
        plugin = from_plugins.plugin(name)
        config_only = isinstance(entry, dict) and "impl" not in entry
        if config_only and name not in registry and from_plugins.failed(name):
            if not from_plugins.refuse(name, where):
                logger.warning("%s configures a plugin that failed to load; skipped", where)
            continue
        if name in registry and (config_only or plugin is None):
            if not config_only:
                raise ConfigError(
                    f"config.toml sandbox provider {name!r} collides with a built-in backend: "
                    "a built-in's impl cannot be replaced; supply a config-only table instead"
                )
            owner = "a built-in backend" if plugin is None else f"plugin {plugin}"
            unknown = sorted(set(entry) - {"config"})
            if unknown:
                raise ConfigError(
                    f"[sandbox.providers.{name}] configures {owner} and accepts "
                    f"only a 'config' table; got {unknown}"
                )
            config = entry.get("config", {})
            if not isinstance(config, dict):
                raise ConfigError(f"[sandbox.providers.{name}].config must be a table, got {type(config).__name__}")
            registry[name] = {**registry[name], "config": dict(config)}
            continue
        section = {"impl": entry} if isinstance(entry, str) else dict(entry)
        impl = section.get("impl")
        if not impl:
            raise ConfigError(f"config.toml sandbox provider {name!r} is missing an 'impl' dotted path")
        cls = load_impl(impl, SandboxProvider)
        if problem := _unimplemented(cls):
            raise ConfigError(f"{where} impl {impl!r}: {problem}")
        if from_plugins.refuse(name, where):
            continue
        from_plugins.release(name, f"sandbox.providers.{name}", impl, cls)
        registry[name] = section


def _sandbox_provider_class(sandbox_type: str) -> type[SandboxProvider]:
    """The provider class registered for a single sandbox type (no instantiation)."""
    from agent_env.config import load_impl

    registry = _get_sandbox_registry()
    if sandbox_type not in registry:
        raise ValueError(
            f"Unknown sandbox type {sandbox_type!r}{_registration.failure_note(_registration.SANDBOX_PROVIDERS, sandbox_type)}; "
            f"known: {sorted(registry)}"
        )
    return load_impl(registry[sandbox_type]["impl"], SandboxProvider)


def reachable_url(url: str, *, from_sandbox_type: Optional[str], to_sandbox_type: Optional[str]) -> str:
    """``url``, issued on ``from_sandbox_type``, in the form reachable by a
    workload on ``to_sandbox_type``.

    Internal URLs are kept when both sides share a network. Unknown platforms
    leave the URL unchanged; ``from_sandbox_type=None`` resolves to the default
    spec's primary provider.
    """
    from_type = (from_sandbox_type or _default_sandbox_spec()).split(",")[0].strip()
    try:
        provider_cls = _sandbox_provider_class(from_type)
    except ValueError:
        return url
    if provider_cls.shares_network_with(to_sandbox_type):
        return url
    return provider_cls.get_external_url(url)


def on_this_machine_provider(sandbox_type: Optional[str]) -> Optional[type[SandboxProvider]]:
    """The provider class registered for ``sandbox_type`` when its sandboxes run on this machine (``ON_THIS_MACHINE``),
    else None: for no type, an unknown one, or one whose provider can't be loaded here, which reaches nothing of
    this machine's."""
    if not sandbox_type:
        return None
    try:
        cls = _sandbox_provider_class(sandbox_type)
    except (ValueError, ConfigError):
        return None
    return cls if cls.ON_THIS_MACHINE else None


def registered_sandbox_provider_classes() -> list[type[SandboxProvider]]:
    """Every registered provider class, de-duplicated, in registry order.

    Best-effort: an unbuildable registry or an unloadable provider is skipped
    rather than raised, so a provider nobody is deploying to cannot fail a deploy. Genuine
    config errors still fail loud wherever a provider is actually built.
    """
    try:
        names = list(_get_sandbox_registry())
    except Exception:
        logger.warning("Sandbox registry unavailable; no provider reachability contributions", exc_info=True)
        return []
    return _provider_classes(names)


def contributing_sandbox_provider_classes() -> list[type[SandboxProvider]]:
    """The registered provider classes whose env, headers, hosts and rewrites reach a workload: those of the
    backends this host builds (``[sandbox] backends``; absent, every one), and none when that list cannot be read."""
    try:
        allowed = listed_sandbox_backends()
        names = [name for name in _get_sandbox_registry() if allowed is None or name in allowed]
    except Exception:
        logger.warning("Sandbox registry or [sandbox] backends unreadable; no provider reachability contributions",
                       exc_info=True)
        return []
    return _provider_classes(names)


def _provider_classes(names: list[str]) -> list[type[SandboxProvider]]:
    classes: list[type[SandboxProvider]] = []
    for name in names:
        try:
            cls = _sandbox_provider_class(name)
        except Exception:
            logger.debug("Skipping reachability contributions for unloadable sandbox provider %r", name)
            continue
        if cls not in classes:
            classes.append(cls)
    return classes


def all_sandbox_url_rewrites() -> dict[str, str]:
    """Union of every contributing provider's ``URL_REWRITES``."""
    rewrites: dict[str, str] = {}
    for cls in contributing_sandbox_provider_classes():
        rewrites.update(cls.URL_REWRITES)
    return rewrites


def all_sandbox_container_env() -> dict[str, str]:
    """Union of every contributing provider's resolved ``CONTAINER_ENV``.

    Deliberately provider-agnostic: a workload gets the credentials for every
    platform this host builds, because at injection time we do not know which
    platform's URLs it will be handed.
    """
    env: dict[str, str] = {}
    for cls in contributing_sandbox_provider_classes():
        try:
            env.update(_resolve_container_env(cls))
        except Exception:
            logger.warning("Provider %s failed to contribute container env; skipping", cls.__name__, exc_info=True)
    return env


def all_sandbox_egress_hosts() -> tuple[str, ...]:
    """Every contributing platform's own hosts, so a restricted workload can still reach its env.

    Provider-agnostic like ``all_sandbox_container_env``: at deploy time we do not know
    which platform's URLs the workload will be handed.
    """
    return _egress_hosts_of(contributing_sandbox_provider_classes())


def _egress_hosts_of(classes: list[type[SandboxProvider]]) -> tuple[str, ...]:
    hosts: list[str] = []
    for cls in classes:
        hosts += [*cls.URL_REWRITES, *cls.URL_REWRITES.values(), *cls.EGRESS_HOSTS]
    kept: dict[str, None] = {}
    for host in hosts:
        if host == "*":
            logger.warning("Dropping a bare '*' egress host; it would defeat the allowlist")
        elif host:
            kept.setdefault(host, None)
    return tuple(kept)


def sandbox_request_headers_for_url(url: str) -> dict[str, str]:
    """Union of every contributing provider's headers for ``url``.

    Each provider's host patterns gate it, so a URL only collects headers
    from the platform that issued it.
    """
    headers: dict[str, str] = {}
    for cls in contributing_sandbox_provider_classes():
        try:
            if not cls.REQUEST_HEADERS:
                continue
            host = urlparse(url).hostname or ""
            wanted = {
                header: value
                for pattern, entries in cls.REQUEST_HEADERS.items()
                if (host.endswith(pattern[1:]) if pattern.startswith("*.") else host == pattern)
                for header, value in entries.items()
            }
            if not wanted:
                continue
            needs_env = any(v.startswith(ENV_REF_PREFIX) for v in wanted.values())
            env = _resolve_container_env(cls) if needs_env else {}
            if needs_env and not env:
                if not cls.CONTAINER_ENV:
                    logger.warning("%s REQUEST_HEADERS reference env vars but CONTAINER_ENV is empty", cls.__name__)
                continue
            headers.update({
                header: env[value[len(ENV_REF_PREFIX):]] if value.startswith(ENV_REF_PREFIX) else value
                for header, value in wanted.items()
            })
        except Exception:
            logger.warning("Provider %s failed to contribute request headers; skipping", cls.__name__, exc_info=True)
    return headers


def sandbox_request_header_names() -> tuple[str, ...]:
    """The names of every header any registered provider attaches to requests for its URLs
    (``sandbox_request_headers_for_url``), lower-cased and sorted: what a gateway takes off the requests it forwards,
    so no service behind it reads a provider's credentials. Names only, so no credential is resolved."""
    names = {header.lower() for cls in registered_sandbox_provider_classes()
             for entries in (cls.REQUEST_HEADERS or {}).values() for header in entries}
    return tuple(sorted(names))


def _resolve_container_env(provider_cls: type[SandboxProvider]) -> dict[str, str]:
    """``provider_cls.CONTAINER_ENV`` resolved to values.

    A process env var named like the entry wins over its reference. All-or-nothing:
    when any entry is unresolvable the provider contributes nothing, so a
    half-configured platform cannot inject half its credentials.
    """
    from agent_env.config import get_config, interpolate

    env: dict[str, str] = {}
    for name, ref in provider_cls.CONTAINER_ENV.items():
        value = os.environ.get(name)
        if not value:
            try:
                value = interpolate(ref, secret_resolver=lambda key: get_config().get_secret_store().get(key))
            except Exception:
                logger.warning(
                    "%s container env unresolvable (%s); workloads off its network may not reach its URLs",
                    provider_cls.__name__, name,
                )
                return {}
        env[name] = value
    return env


def refuse_unenforceable_policy(provider: SandboxProvider, policy: Optional[NetworkPolicy]) -> None:
    """Fail before provisioning rather than return a sandbox that ignores ``policy``."""
    if policy is not None and not provider.supports_network_policy(policy):
        raise NetworkPolicyUnsupportedError(
            f"{type(provider).__name__} cannot enforce network policy mode {policy.mode.value!r}"
        )


def _install_sandbox_type_guard(provider: SandboxProvider, name: str) -> SandboxProvider:
    """Wrap the provider's ``create_*`` so every sandbox it makes has ``.type == name``; on mismatch,
    terminate it and raise. Decorated in place to preserve provider identity."""
    import functools

    def _guarded(method):
        @functools.wraps(method)
        async def wrapper(*args, **kwargs):
            sandbox = await method(*args, **kwargs)
            if sandbox is not None and sandbox.type != name:
                actual = sandbox.type
                try:
                    await sandbox.terminate()
                except Exception as e:
                    logger.warning(f"Failed to terminate mis-typed sandbox from [sandbox.providers.{name}]: {e}")
                raise SandboxProviderTypeError(
                    f"[sandbox.providers.{name}] produced a sandbox with .type={actual!r}; the config name "
                    f"must equal the produced Sandbox.type. Rename the key to {actual!r} or set the type to {name!r}."
                )
            return sandbox

        return wrapper

    for method_name in ("create_sandbox", "create_vm", "create_container"):
        try:
            setattr(provider, method_name, _guarded(getattr(provider, method_name)))
        except AttributeError as e:
            raise ConfigError(
                f"Cannot install the deploy-time type guard on sandbox provider {name!r} "
                f"({type(provider).__name__}): its instances don't allow attribute assignment "
                f"(e.g. __slots__ without __dict__)."
            ) from e
    return provider


def _build_sandbox_provider_from_section(name: str, section: dict) -> SandboxProvider:
    from agent_env.config import interpolate, load_impl
    from agent_env.config import get_config

    cls = load_impl(section["impl"], SandboxProvider)
    config = interpolate(
        section.get("config", {}), secret_resolver=lambda key: get_config().get_secret_store().get(key)
    )
    provider = cls.from_config(**config)
    if name in _BUILTIN_SANDBOX_PROVIDERS:
        return provider
    return _install_sandbox_type_guard(provider, name)


def listed_sandbox_backends() -> Optional[list[str]]:
    """``[sandbox] backends``, or None when the host lists none; ConfigError for a value that is no list of names."""
    return runtime.validated_sandbox_section(_sandbox_config()).get("backends")


def build_sandbox_provider(spec: str, *, to_terminate: bool = False) -> SandboxProvider:
    """Build a provider (or a comma-separated fallback chain) from backend names,
    resolved through the open registry (built-ins + config.toml [sandbox.providers]).
    ``to_terminate`` builds one ``[sandbox] backends`` leaves out, to take down a sandbox it made earlier."""
    registry = _get_sandbox_registry()
    allowed = listed_sandbox_backends()
    names = spec_links(spec)
    if not names:
        raise ValueError("sandbox spec must include at least one backend")
    for n in names:
        if n not in registry:
            raise ValueError(
                f"Unknown sandbox backend: {n!r}{_registration.failure_note(_registration.SANDBOX_PROVIDERS, n)} "
                f"(expected one of {sorted(registry)})"
            )
    for n in names:
        if allowed is not None and n not in allowed and not to_terminate:
            raise SandboxBackendNotListed(
                f"Sandbox backend {n!r} is not in [sandbox] backends, the ones this host runs"
            )
    providers = [_build_sandbox_provider_from_section(n, registry[n]) for n in names]
    if len(providers) == 1:
        return providers[0]
    from agent_env.providers.sandbox_providers.chained_sandbox_provider import ChainedSandboxProvider

    return ChainedSandboxProvider(providers)


# --- Default sandbox provider (envs, agent provider, CLI, task steps) ---

_sandbox_provider: Optional[SandboxProvider] = None


def get_sandbox_provider() -> SandboxProvider:
    global _sandbox_provider
    if _sandbox_provider is None:
        _sandbox_provider = build_sandbox_provider(_default_sandbox_spec())
    return _sandbox_provider


def set_sandbox_provider(provider: SandboxProvider) -> None:
    global _sandbox_provider
    _sandbox_provider = provider


def reset_sandbox_provider() -> None:
    global _sandbox_provider
    _sandbox_provider = None


_env_sandbox_provider: Optional[SandboxProvider] = None


def get_env_sandbox_provider() -> SandboxProvider:
    global _env_sandbox_provider
    if _env_sandbox_provider is None:
        _env_sandbox_provider = build_sandbox_provider(_default_sandbox_spec())
    return _env_sandbox_provider


def set_env_sandbox_provider(provider: SandboxProvider) -> None:
    global _env_sandbox_provider
    _env_sandbox_provider = provider


def reset_env_sandbox_provider() -> None:
    global _env_sandbox_provider
    _env_sandbox_provider = None


_agent_sandbox_provider: Optional[SandboxProvider] = None


def get_agent_sandbox_provider() -> SandboxProvider:
    global _agent_sandbox_provider
    if _agent_sandbox_provider is None:
        _agent_sandbox_provider = build_sandbox_provider(_agent_sandbox_spec())
    return _agent_sandbox_provider


def set_agent_sandbox_provider(provider: SandboxProvider) -> None:
    global _agent_sandbox_provider
    _agent_sandbox_provider = provider


def reset_agent_sandbox_provider() -> None:
    global _agent_sandbox_provider
    _agent_sandbox_provider = None
