"""The composer: a computer env's base, driver and apps built into one image for each form and arch, on a builder the
put's sandbox provider gives (``builder``), tagged in the env's image store by a key of everything that goes into it, so
an image of that key, built for any env and on any builder, is reused. An app agent-env's release published composed,
chromium, is pulled from where it published it instead: its wheel records the lock it composed from and the key it
took, so a build of the same inputs finds it, without resolving or building (``_released``). A disk form is made from
its arch's container once that has built: its root filesystem as the disk's, on the base disk's EFI system partition,
by a build that runs only on the builder's own platform. A VM bundle, macOS's, is composed on a Mac: its base's
booted, given each layer over ssh and kept on that Mac by a name of its key (``vm_bundle``).
Each result is recorded in the env's metadata as it finishes (``composed``), and the arches that built are written as
the env's computer, a ``computer`` artifact over an index of their images."""

from __future__ import annotations

import asyncio
import base64
import contextlib
import hashlib
import importlib.metadata
import json
import math
import logging
import shlex
import shutil
import subprocess
import tempfile
import threading
import time
import urllib.parse
from concurrent.futures import Future, ThreadPoolExecutor, as_completed
from dataclasses import dataclass, replace
from pathlib import Path, PurePosixPath, PureWindowsPath
from collections.abc import Callable, Iterator
from typing import TYPE_CHECKING, Any, Literal

from agentenv_protocol.computer.apps import apps_folder
from agentenv_protocol.computer.app import BUILD_SETTINGS, SOCKET
from agentenv_protocol.computer.platform import PLATFORM_ENV, applies, entry_for
from packaging.requirements import InvalidRequirement, Requirement
from packaging.utils import canonicalize_name

from agent_env.artifact.artifacts.computer import LOCAL_IMAGE_PREFIX, ComputerArtifact
from agent_env.artifact.artifacts.docker_image import DockerImageArtifact
from agent_env.artifact.artifacts.file_artifact_universe import FileArtifactUniverse
from agent_env.config import get_config
from agent_env.entity.export import Unwritable, checked_path
from agent_env.env.envs.computer.utils import (
    android_emulator,
    boot,
    builder,
    clashes,
    gate,
    macos_vm_bundle,
    omarchy_disk,
    packages,
    probing,
    thin_disk,
    windows_disk,
)
from agent_env.env.envs.computer.utils.composed import BUILT, REPOSITORY, Record, failed, mirror_tag, now, stale
from agent_env.env.envs.computer.utils.install import Install, for_os, platform_of
from agent_env.env.published_images import (
    DISK, DISK_TOOLS_IMAGE, published_disk, published_pinned, released_image, released_index, released_lock)
from agent_env.providers.sandbox_providers.host_images import platform_tag
from agent_env.store.ids import derive_id
from agent_env.store.image_store.image_contents import image_config, labels
from agent_env.store.image_store.oci_registry_credentials import names_registry
from agent_env.store.image_store.image_store import ImageStore
from agent_env.store.image_store.registry_api import copy_image, pin_digest, pin_if_served, write_index
from agent_env.providers.sandbox_providers.local_docker.disk import launcher
from agent_env.env.envs.computer.utils.pinned import fetched as pinned_fetched
from agent_env.store.local_state import holding_locks
from agent_env.utils.docker.build import DockerBuildError

if TYPE_CHECKING:

    from agent_env.providers.sandbox_providers.sandbox_provider import SandboxProvider
    from agent_env.env.envs.computer.env import ComputerEnv
    from agent_env.env.envs.computer.app_env import ComputerAppEnv
    from agent_env.env.envs.computer.driver_env import ComputerDriverEnv

logger = logging.getLogger(__name__)

#: What the composer and its builders make of a build's inputs beyond what its key shows of them (the base, the
#: Dockerfile, the build files with their executable bits, the lock): raise it with a change that alters what an image
#: holds some other way, its labels or how it's built, and leave it for any other, so images aren't built again for
#: nothing.
FORMAT = 1
#: Where a driver's files go in a composed computer, in a folder named for the driver; an app's go under its OS's apps
#: folder (``apps_folder``).
DRIVERS = "/opt/agentenv/drivers"
KEY_LABEL = "dev.agentenv.computer-key"
# What a build installed and whether it was emulated, kept on its image for an env that reuses it.
INSTALLED_LABEL, EMULATED_LABEL = "dev.agentenv.installed", "dev.agentenv.emulated"
#: How often a compose says a pair is still at a stage, which can take most of an hour under emulation.
HEARTBEAT_S = 600
_PROTOCOL = "agentenv-framework-protocol"
# What building the protocol from its source reads, beside src/.
_PROTOCOL_FILES = ("pyproject.toml", "README.md", "LICENSE", "NOTICE", "THIRD_PARTY_NOTICES.md")
#: How many of the files two parts wrote differently a progress line names.
_SHOWN = 10


@dataclass(frozen=True)
class Composing:
    """How a put composes a computer env: on ``sandbox_provider``, by default the env's; emulating an arch no link runs
    natively unless ``emulate`` is False; each pair's stages told to ``on_progress``; the forms of the base, or for a
    run (``for_run``) those its deploys boot (``forms_of``) on ``deploys_on``, by default the provider it composes on."""

    sandbox_provider: SandboxProvider | None = None
    emulate: bool = True
    on_progress: Callable[[str], None] | None = None
    forms_of: Literal["base", "deploys"] = "base"
    deploys_on: SandboxProvider | None = None

    @classmethod
    def for_run(cls, sandbox_provider: SandboxProvider | None, emulate: bool = True) -> Composing:
        """How a run whose deploys are on ``sandbox_provider``, by default the env's, composes: on the env's, this
        machine unless the config names another, the forms its deploys boot."""
        return cls(None, emulate, forms_of="deploys", deploys_on=sandbox_provider)

    def provider(self) -> SandboxProvider:
        """``sandbox_provider``, else the env's default, looked up by each compose that needs it, once: a run with no
        computer env never builds a default it may not load."""
        from agent_env.providers import get_env_sandbox_provider

        return self.sandbox_provider or get_env_sandbox_provider()

    def forms(self, env: ComputerEnv, provider: SandboxProvider) -> list[str]:
        """The forms of ``env``'s base this compose on ``provider``, its ``provider()``, builds."""
        return gate.forms(env.computer) if self.forms_of == "base" else booted_forms(env, self.deploys_on or provider)


def compose(env: ComputerEnv, pairs: list[tuple[str, str]] | None = None,
            composing: Composing = Composing()) -> dict[tuple[str, str], dict]:
    """Build each of ``pairs``, by default each of ``composing``'s forms in each arch the env composes, and the container
    each disk among them is made from unless it's built, in parallel, as ``composing`` says, and probe each one its
    provider runs natively (gate 3), recording each as it starts and finishes, then write the env's computer over every
    pair built so far. Each pair's stages and how it ended go to the log too (``_Progress``). What each pair came to,
    which the record keeps unless the one it holds got further, as a ready one does over a rebuild that failed."""
    base, driver, provider = env.computer, env.driver, composing.provider()
    builds = builder.Builds(provider, env.stored_id, REPOSITORY, composing.emulate)
    pairs = _with_containers(env, pairs if pairs is not None else [
        (form, arch) for form in composing.forms(env, provider) for arch in env.composed_arches()])
    record, results = Record(env), {}
    record.started(pairs)
    with _Progress(env, composing.on_progress) as progress, ThreadPoolExecutor(max_workers=max(len(pairs), 1)) as pool:
        progress.say(f"composing {', '.join(f'{form}/{arch}' for form, arch in pairs)} on "
                     f"{' or '.join(type(link).__name__ for link in provider.links)}")
        containers = {arch: pool.submit(_composed, env, base, driver, form, arch, builds, progress)
                      for form, arch in pairs if form == "container"}
        futures = {future: ("container", arch) for arch, future in containers.items()}
        built_from = {"windows": _composed_windows_disk, "linux/omarchy": _composed_omarchy_disk}.get(platform_of(base.os))
        futures |= {pool.submit(_composed_disk, env, base, driver, arch, containers.get(arch), builds, progress):
                    ("disk", arch) for form, arch in pairs if form == "disk" and built_from is None}
        futures |= {pool.submit(built_from, env, base, driver, arch, provider, progress): ("disk", arch)
                    for form, arch in pairs if form == "disk" and built_from is not None}
        futures |= {pool.submit(_composed_vm_bundle, env, base, driver, arch, provider, progress): ("vm_bundle", arch)
                    for form, arch in pairs if form == "vm_bundle"}
        futures |= {pool.submit(_composed_emulator, env, base, driver, arch, provider, progress): ("emulator", arch)
                    for form, arch in pairs if form == "emulator"}
        for future in as_completed(futures):
            form, arch = futures[future]
            results[form, arch] = result = future.result()
            progress.ended(f"{form}/{arch}", result)
            record.finished(form, arch, result)
    record.computer(_computer(env, base, record.built(), record.built("disk"), record.built("vm_bundle"),
                              record.built("emulator")))
    return results


def current(env: ComputerEnv) -> bool:
    """Whether the env's computer was written over every pair built, as a put or env build that failed writing it
    leaves it not."""
    computer, record = env.metadata.get("computer"), Record(env)
    return computer is not None and computer.get("images") == record.built() and computer.get(
        "disks", {}) == record.built("disk") and computer.get("vm_bundles", {}) == record.built("vm_bundle") and computer.get(
        "emulators", {}) == record.built("emulator")


def pending(env: ComputerEnv, sandbox_provider: SandboxProvider | None = None,
            forms: list[str] | None = None) -> list[tuple[str, str]]:
    """The pairs of ``forms``, by default every form of the base, left to compose in ``env``: never started, failed,
    left building by a put that stopped, recorded by an agent-env that composes differently, built but unprobed though
    ``sandbox_provider``, by default the env's, runs the arch natively, or a VM bundle the Mac it would compose on
    doesn't hold, which this agent-env composes and records there, as one that composes differently names it."""
    from agent_env.providers import get_env_sandbox_provider

    provider = sandbox_provider or get_env_sandbox_provider()

    def left(form: str, arch: str, record: dict | None) -> bool:
        status = (record or {}).get("status")
        if status not in BUILT or stale(record):
            return True
        if status == "unverified":
            return bool(boot.native_links(provider, arch, form, env.stored_id, env.computer.os.type))
        if form == "disk" and env.computer.os.type == "windows":
            return windows_disk.expiring(record.get("expires"))
        if form != "vm_bundle":
            return False
        links = boot.native_links(provider, arch, form, env.stored_id)
        return bool(links) and not asyncio.run(links[0].has_vm_bundle(record["image"]))

    return _pairs(env, gate.forms(env.computer) if forms is None else forms, left)


def unstarted(env: ComputerEnv, sandbox_provider: SandboxProvider, form: str | None = None) -> list[tuple[str, str]]:
    """The pairs a deploy on ``sandbox_provider`` boots that no compose has started, as a run for another sandbox
    leaves them, that an agent-env that composes differently recorded, or that are ``unprobed`` there."""
    return _pairs(env, booted_forms(env, sandbox_provider, form), lambda form, arch, record: (
        record is None or stale(record) or _unprobed(env, sandbox_provider, form, arch, record)))


def unstarted_or_building(env: ComputerEnv, sandbox_provider: SandboxProvider,
                          form: str | None = None) -> list[tuple[str, str]]:
    """Those, and the ones a compose is building now, which a deploy waits for."""
    return _pairs(env, booted_forms(env, sandbox_provider, form), lambda form, arch, record: (
        record is None or stale(record) or record.get("status") == "building"
        or _unprobed(env, sandbox_provider, form, arch, record)))


def unprobed(env: ComputerEnv, sandbox_provider: SandboxProvider,
             form: str | None = None) -> list[tuple[str, str, dict]]:
    """Each container a deploy on ``sandbox_provider`` boots that was built but not probed though the deploy runs it
    natively, as (form, arch, record): one whose probe couldn't boot it for a setting that didn't resolve, say. A deploy
    composes it again first, which reuses its image and probes it, since a container deploys only once ready."""
    composed = env.metadata.get("composed", {})
    return [(name, arch, composed[name][arch]) for name, arch in _pairs(
        env, booted_forms(env, sandbox_provider, form),
        lambda form, arch, record: _unprobed(env, sandbox_provider, form, arch, record))]


def _unprobed(env: ComputerEnv, sandbox_provider: SandboxProvider, form: str, arch: str, record: dict | None) -> bool:
    # A disk or VM bundle left unverified deploys already, its first boot probing it (probing.probe_first_boot).
    return (form == "container" and record is not None and record.get("status") == "unverified" and not stale(record)
            and bool(boot.native_links(sandbox_provider, arch, form, env.stored_id, env.computer.os.type)))


def booted_forms(env: ComputerEnv, sandbox_provider: SandboxProvider, form: str | None = None) -> list[str]:
    """The forms deploys on ``sandbox_provider`` boot, ``form``'s when a deploy names it, in the base's order: on each
    link, the one ``boot.first_native`` picks, as the deploy does."""
    forms = gate.forms(env.computer)
    booted = {picked[0] for link in sandbox_provider.links if (picked := boot.first_native(
        link, [(name, arch) for name in ([form] if form else forms) for arch in env.composed_arches()], env.stored_id,
        env.computer.os.type))}
    return [name for name in forms if name in booted]


def _pairs(env: ComputerEnv, forms: list[str], left: Callable[[str, str, dict | None], bool]) -> list[tuple[str, str]]:
    """The pairs of ``forms`` in the arches the env composes whose record, None when there's none, is ``left``."""
    composed = env.metadata.get("composed", {})
    return [(form, arch) for form in forms for arch in env.composed_arches()
            if left(form, arch, composed.get(form, {}).get(arch))]


def _with_containers(env: ComputerEnv, pairs: list[tuple[str, str]]) -> list[tuple[str, str]]:
    """``pairs`` and the container each disk among them is made from, unless it's built by this agent-env's composer, in
    the base's order."""
    containers = env.metadata.get("composed", {}).get("container", {})
    wanted = {*pairs, *(("container", arch) for form, arch in pairs if form == "disk"
                        and (containers.get(arch, {}).get("status") not in BUILT or stale(containers.get(arch))))}
    return [(form, arch) for form in gate.forms(env.computer) for arch in env.composed_arches() if (form, arch) in wanted]


def _composed(env: ComputerEnv, base: ComputerArtifact, driver: ComputerDriverEnv, form: str, arch: str,
              builds: builder.Builds, progress: _Progress) -> dict:
    """``form`` and ``arch`` built or reused, then probed when it built (gate 3). An image a release published that the
    record holds unprobed is probed as it is, never built again: no other release's composer makes it."""
    result = _unprobed_published(env, form, arch) or _built(env, base, driver, form, arch, builds, progress)
    if result["status"] != "unverified":
        return result
    return _probed(env, driver, form, arch, result, builds.provider, progress)


def _unprobed_published(env: ComputerEnv, form: str, arch: str) -> dict | None:
    """The pair's record, when it's an image a release published that's built but not probed yet."""
    record = env.metadata.get("composed", {}).get(form, {}).get(arch) or {}
    return dict(record) if record.get("published") and record.get("status") == "unverified" else None


def _composed_disk(env: ComputerEnv, base: ComputerArtifact, driver: ComputerDriverEnv, arch: str,
                   container: Future | None, builds: builder.Builds, progress: _Progress) -> dict:
    """The disk form of ``arch``, once its container, composed now or before, has built: built or reused, then probed
    when it built (gate 3)."""
    built = container.result() if container is not None else env.metadata.get("composed", {}).get(
        "container", {}).get(arch, {})
    if built.get("status") not in BUILT:
        return {"status": "skipped", "reason": f"its container form didn't build ({built.get('status', 'never')})",
                "skipped_at": now()}
    result = _built_disk(env, base, arch, built, builds, progress)
    if result["status"] != "unverified":
        return result
    return _probed(env, driver, "disk", arch, result, builds.provider, progress)


def held_or_composed_here(env: ComputerEnv, arch: str, link: SandboxProvider,
                          on_progress: Callable[[str], None] | None = None) -> None:
    """The VM bundle of ``arch`` the env's record names, on ``link``, the Mac a deploy boots it on: held there, or
    composed there first, from the same inputs and so under the same name, and probed at full (gate 3), since one
    composed on another Mac isn't checked by its probe. Looked for holding the lock its compose and probe hold, so a
    deploy waits for one under way and boots none before its probe passed. Refused, composing nothing, when this
    agent-env would compose it under another name."""
    recorded = env.metadata["composed"]["vm_bundle"][arch]["image"]
    with _Progress(env, on_progress) as progress, holding_locks([_bundle_lock(recorded)], lambda: progress.say(
            f"vm_bundle/{arch}: waiting for the compose or probe of {recorded} under way on this Mac")):
        if asyncio.run(link.has_vm_bundle(recorded)):
            return
        progress.say(f"vm_bundle/{arch}: {type(link).__name__} doesn't hold {recorded}; composing it there first")
        result = _composed_vm_bundle(env, env.computer, env.driver, arch, link, progress, held=recorded)
    if result["status"] != "ready":
        raise RuntimeError(f"{env.id}'s vm_bundle/{arch} couldn't be composed and probed on this Mac: "
                           f"{result.get('reason')}")


def _composed_emulator(env: ComputerEnv, base: ComputerArtifact, driver: ComputerDriverEnv, arch: str,
                       provider: SandboxProvider, progress: _Progress) -> dict:
    """The Android emulator of ``arch``: its keys computed from what it's made of, without booting; one of its key held
    by the env's image store or the computer image mirror, reused, from any machine; else composed on this one, which
    needs KVM."""
    with (_attempting(env, "emulator", arch) as attempt,
          tempfile.TemporaryDirectory(prefix="agentenv-compose-") as work):
        emulator = base.forms.emulator
        base_key = _key(recipe=_digest(android_emulator.RECIPE), sdk=emulator.sdk.model_dump(),
                        form="android-base", format=FORMAT)
        context = Path(work) / "build" / "context"
        context.mkdir(parents=True)
        protocol = _stage_protocol(context)
        layer = _stage_driver(context, driver, base, {})
        for app in env.composed_apps():
            _stage_app(context, app, base, {})
        settings = _build_settings_with_defaults(env, base)
        downloads = [download for download in layer.install.downloads or [] if download.arch in (None, arch)]
        cpus, memory_mb = boot.DISK_SIZES["android"]
        # A driver whose requirements pin the protocol, as a release's do, gets that one, never this checkout's too.
        checkout = protocol and _pinned_protocol(context / layer.folder, layer.install) is None
        venv_protocol = context / "protocol" if checkout else None
        inputs = _android_inputs(context / layer.folder, layer.install.python, venv_protocol, base_key, arch)
        key = attempt.key = _key(base=base_key, context=_digest(context), build_settings=settings,
                                 install=layer.install.model_dump(mode="json"),
                                 emulator=emulator.model_dump(exclude={"sdk"}),
                                 prepare=builder.sha256_of(android_emulator.PREPARE),
                                 signing=builder.sha256_of(android_emulator.SIGNING),
                                 lock=inputs,
                                 size=[cpus, memory_mb], layout=android_emulator.LAYOUT_VERSION, form="emulator",
                                 arch=arch, format=FORMAT)
        _, _, pinned = _stored(env, key)
        if pinned is not None:
            result = {"status": "unverified", "key": key, "image": pinned, "reused": True, "built_at": now()}
            return _probed(env, driver, "emulator", arch, result, provider, progress)
        if not boot.native_links(provider, arch, "emulator", env.stored_id, "android"):
            raise builder.Unbuildable(f"no link of {' or '.join(type(link).__name__ for link in provider.links)} boots "
                                      f"android/{arch} emulators, so it can't be composed here: compose it on a Linux "
                                      "machine with KVM, with the local sandbox provider")
        pair, launcher_image = f"emulator/{arch}", launcher()
        registry = thin_disk.Registry(_image_store(env), REPOSITORY)

        def say(line: str) -> None:
            progress.say(f"{pair}: {line}")

        attempt.stage = "base"
        base_tag, base_folder = base_key.removeprefix("sha256:"), None
        with holding_locks([f"android-base:{base_tag}"], lambda: progress.at(
                pair, "waiting", "waiting for the compose of the same base under way on this machine")):
            if (base_image := registry.served(base_tag)) is None:
                progress.at(pair, "composing", "laying out the SDK, the emulator's libraries and the driver's Python")
                android_emulator.check_stable(emulator.sdk, say)
                base_root = Path(work) / "base"
                base_folder = android_emulator.base_layer(emulator.sdk, base.os.api, base_root, launcher_image, say)
                base_image = registry.push(android_emulator.built(
                    base_root, android_emulator.BASE_DOCKERFILE, f"agentenv-android-base:{base_tag[:16]}",
                    {KEY_LABEL: base_key}), base_tag)
        attempt.stage = "build"
        progress.at(pair, "composing", "composing the device and the driver beside it")
        registry.pull(base_image)
        root, name, install = Path(work) / "composed", f"driver-{gate.driver_folder(driver)}", layer.install
        config = android_emulator.avd_config(emulator.device, base.os.api,
                                             android_emulator.image_tag(emulator.sdk.system_image.url),
                                             settings.get("resolution"), settings.get("density"))
        android_emulator.composed_layer(root, config, {
            name: (context / layer.folder, [service.command for service in install.services])})
        url, sha256 = android_emulator.python()
        python_folder = android_emulator.unpack_python(
            pinned_fetched(url, sha256, android_emulator.python_path(sha256), say), Path(work) / "python")
        android_emulator.downloaded(root / "composed" / "beside" / name, downloads, say)
        wheels = None
        if inputs is not None:
            lock = _android_lock(env, inputs, context / layer.folder, layer.install.python, venv_protocol, arch, pair,
                                 progress)
            packages.stage_wheels(lock, Path(work), env.stored_id)
            wheels = Path(work) / packages.staged_wheels(Path(layer.folder).name)
        android_emulator.install_packages(root / "composed" / "beside" / name, wheels, python_folder, launcher_image)
        attempt.stage = "prepare"
        progress.at(pair, "composing", "booting the device once to ready it, its settings applied and its apps in"
                    + (", and to save the snapshot deploys boot from" if emulator.snapshot else ""))
        if base_folder is None:
            base_folder = android_emulator.exported_base(base_image, Path(work) / "base")
        android_emulator.prepared(
            root / "composed" / "avd", base_folder,
            [context / layer.folder / apk.path for apk in install.apks or []], Path(work) / "apks", launcher_image,
            signing=android_emulator.signing_tools(say), gpu=emulator.gpu, cpus=math.ceil(cpus), memory_mb=memory_mb, animations=settings.get("animations"),
            locale=settings.get("locale"), snapshot=android_emulator.SNAPSHOT if emulator.snapshot else None)
        attempt.stage = "push"
        image = registry.push(android_emulator.built(
            root, android_emulator.composed_dockerfile(base_image), f"agentenv-android:{key[7:23]}", {KEY_LABEL: key}),
            key.removeprefix("sha256:"))
        result = {"status": "unverified", "key": key, "image": image, "reused": False,
                  "builder": "LocalSandboxProvider", "built_at": now()}
        return _probed(env, driver, "emulator", arch, result, provider, progress)
    return attempt.result


def _composed_vm_bundle(env: ComputerEnv, base: ComputerArtifact, driver: ComputerDriverEnv, arch: str,
                        provider: SandboxProvider, progress: _Progress, held: str | None = None) -> dict:
    """The VM bundle of ``arch`` composed on the first link of ``provider`` that boots macOS VM bundles: its base's
    cloned and booted with a build folder of everything that goes into it (``macos_vm_bundle``), given each layer over
    ssh, shut down and kept on that Mac by a name of its key; or one of that key reused, kept there already. Then probed
    at full (gate 3), and deleted from that Mac when it fails, so no deploy there boots it, though a record of another
    of its name says ready. All of it holds a lock of its name on that Mac, which a deploy takes to look for it, and
    which keeps two composes of one name from breaking each other, as a builder of a name deletes an earlier one: the
    other waits, then reuses it. ``held`` names the VM bundle whose lock the caller holds, composed only under that
    name."""
    pair = f"vm_bundle/{arch}"
    with (_attempting(env, "vm_bundle", arch) as attempt,
          tempfile.TemporaryDirectory(prefix="agentenv-compose-") as work):
        if not (links := boot.native_links(provider, arch, "vm_bundle", env.stored_id)):
            raise builder.Unbuildable(f"no link of {' or '.join(type(link).__name__ for link in provider.links)} "
                                      f"boots macos/{arch} VM bundles, so it can't be composed here: compose it on a Mac "
                                      "with the lume provider")
        link, build = links[0], Path(work) / macos_vm_bundle.BUILD_FOLDER
        context = build / "context"
        context.mkdir(parents=True)
        protocol = _stage_protocol(context)
        layer = _stage_driver(context, driver, base, {})
        apps = [(app, _stage_app(context, app, base, {})) for app in env.composed_apps()]
        parts = [_part(layer, _services(f"driver-{gate.driver_folder(driver)}", layer.install),
                       {"MCP_PORT": driver.port}, protocol, False, context)]
        parts += [_part(staged, dict(zip(gate.programs(app, platform_of(base.os)), [
            f"venv/bin/python -m agentenv_protocol.computer.serve_app {shlex.quote(staged.served)}",
            *(service.command for service in staged.install.services)])), {"ENVIRONMENT_NAME": app.environment_name},
            protocol, True, context) for app, staged in apps]
        if (lock := _vm_bundle_lock(env, base, link, parts, context, arch, progress)) is not None:
            packages.stage_wheels(lock, build, env.stored_id)
            parts = [replace(part, wheels=tuple(wheel.file for wheel in lock.wheels.get(part.folder, [])))
                     for part in parts]
        settings = _build_settings_with_defaults(env, base)
        script = macos_vm_bundle.write(build, base, parts, link.ssh_password, settings)
        key = attempt.key = _key(base=base.forms.vm_bundle.image, provision=script, context=_digest(context),
                                 agents=_digest(build / "agents"), prepare=_digest(macos_vm_bundle.PREPARE),
                                 lock=lock.digest() if lock is not None else None, build_settings=settings,
                                 form="vm_bundle", arch=arch, format=FORMAT)
        image = f"{LOCAL_IMAGE_PREFIX}agentenv-computer-{key[7:23]}"
        if held is not None and image != held:
            raise RuntimeError(f"this agent-env composes it as {image}, not the {held} its record names, as another "
                               "agent-env composed it; compose it on this Mac with agent-env run or agent-env env "
                               "build, which record what this one composes")
        with contextlib.nullcontext() if held else holding_locks([_bundle_lock(image)], lambda: progress.at(
                pair, "waiting", f"waiting for the compose or probe of {image} under way on this Mac")):
            if asyncio.run(link.has_vm_bundle(image)):
                progress.at(pair, "reusing", "reusing the VM bundle of the same key, composed on this Mac earlier")
                result = {"status": "unverified", "key": key, "image": image, "reused": True, "built_at": now()}
            else:
                progress.at(pair, "composing", f"composing on {type(link).__name__}")
                asyncio.run(_provisioned(link, base.forms.vm_bundle.image, image.removeprefix(LOCAL_IMAGE_PREFIX),
                                         build))
                result = {"status": "unverified", "key": key, "image": image, "reused": False,
                          "builder": type(link).__name__, "built_at": now()}
            probed = _probed(env, driver, "vm_bundle", arch, result, link, progress)
            if probed["status"] == "failed":
                asyncio.run(link.delete_vm_bundle(image))
            return probed
    return attempt.result

def _build_settings_with_defaults(env: ComputerEnv, base: ComputerArtifact) -> dict[str, Any]:
    """The base's build-phase settings, the env's value or else the default: a disk or VM bundle base bakes none in,
    as a Linux base's image does its defaults."""
    values = env.computer_values()
    return {name: values.get(name, setting.default) for name, setting in base.config.items()
            if setting.phase == "build"}


def _require_disk_link(env: ComputerEnv, provider: SandboxProvider, arch: str, os_type: str) -> None:
    """Refuse a disk compose that no link of ``provider`` can boot, before any work."""
    if not boot.native_links(provider, arch, "disk", env.stored_id, os_type):
        raise builder.Unbuildable(f"no link of {' or '.join(type(link).__name__ for link in provider.links)} boots "
                                  f"{os_type}/{arch} disks, so it can't be composed here: compose it on a Linux "
                                  "machine with KVM, with the local sandbox provider")


def _reuse_or_compose_disk(env: ComputerEnv, driver: ComputerDriverEnv, arch: str, provider: SandboxProvider,
                           progress: _Progress, *, guest: thin_disk.Guest, lock: str, key: str, made: thin_disk.Base,
                           build: Path, registry: thin_disk.Registry, say: Callable[[str], None],
                           labels: dict[str, str] | None = None, extra: dict[str, Any] | None = None) -> dict:
    """The thin disk of ``key`` on ``made``: the store's, reused, else composed on this machine's Docker and pushed
    under it, with ``labels``; then probed at full (gate 3), its result carrying ``extra``. It holds a lock of its key,
    so a second compose of one key on this machine waits for the first, then reuses it."""
    pair, extra = f"disk/{arch}", extra or {}
    with holding_locks([f"{lock}:{key}"], lambda: progress.at(
            pair, "waiting", "waiting for the compose of the same disk under way on this machine")):
        if (pinned := registry.served(thin_disk.disk_names(guest, key).tag)) is not None:
            progress.at(pair, "reusing", "reusing the disk of the same key, composed earlier")
            result = {"status": "unverified", "key": key, "image": pinned, "reused": True, **extra, "built_at": now()}
        else:
            progress.at(pair, "composing", "composing on this machine's Docker")
            pinned = thin_disk.compose(guest, made, build, key, {KEY_LABEL: key, **(labels or {})}, say, registry)
            result = {"status": "unverified", "key": key, "image": pinned, "reused": False,
                      "builder": "LocalSandboxProvider", **extra, "built_at": now()}
        return _probed(env, driver, "disk", arch, result, provider, progress)


def _composed_windows_disk(env: ComputerEnv, base: ComputerArtifact, driver: ComputerDriverEnv, arch: str,
                           provider: SandboxProvider, progress: _Progress) -> dict:
    """The Windows disk of ``arch``: one of its key the env's image store holds, reused; else composed with this
    machine's Docker and KVM (``windows_disk``), on its base, this machine's, the store's or installed from Microsoft's
    media, the driver and each app installed over ssh as a layer on it, packed and pushed to the store under its key,
    as Linux disks are. Then probed at full (gate 3). All of it holds a lock of its key, which keeps two composes of one
    key on this machine from breaking each other: the other waits, then reuses it."""
    pair = f"disk/{arch}"
    with (_attempting(env, "disk", arch) as attempt,
          tempfile.TemporaryDirectory(prefix="agentenv-compose-") as work):
        _require_disk_link(env, provider, arch, "windows")
        build = Path(work) / "build"
        context = build / "context"
        context.mkdir(parents=True)
        protocol = _stage_protocol(context)
        layer, name = _stage_driver(context, driver, base, {}), gate.driver_folder(driver)
        driver_prefix = windows_disk.DRIVERS / name
        parts = [_windows_part(layer, driver_prefix, {
            program: windows_disk.argv(command, driver_prefix)
            for program, command in _services(f"driver-{name}", layer.install).items()}, {"MCP_PORT": driver.port},
            protocol, context)]
        for app in env.composed_apps():
            staged = _stage_app(context, app, base, {})
            prefix = PureWindowsPath(staged.prefix)
            server = [str(prefix / "venv" / "Scripts" / "python.exe"), "-m", "agentenv_protocol.computer.serve_app",
                      staged.served]
            commands = [server, *(windows_disk.argv(service.command, prefix) for service in staged.install.services)]
            parts.append(_windows_part(staged, prefix, dict(zip(gate.programs(app, platform_of(base.os)), commands)),
                                       {"ENVIRONMENT_NAME": app.environment_name}, protocol, context))
        settings = _build_settings_with_defaults(env, base)

        def say(line: str) -> None:
            progress.say(f"{pair}: {line}")

        attempt.stage = "base"
        registry = thin_disk.Registry(_image_store(env), REPOSITORY)
        disk_gb, user = base.forms.disk.min_disk_gb, base.session.user
        made = windows_disk.base(_key(recipe=_digest(windows_disk.RECIPE), disk_gb=disk_gb, user=user,
                                      form="windows-base", format=FORMAT),
                                 lambda: windows_disk.media(say), disk_gb, user, say, registry)
        script = windows_disk.write(build, parts, user=user, build_settings=settings,
                                    image={"base": made.image, "layers": [part.folder for part in parts]})
        expires = made.labels[windows_disk.EXPIRES_LABEL]
        key = attempt.key = _key(base=made.image, base_expires=expires, provision=script, context=_digest(context),
                                 build_settings=settings, form="disk", arch=arch, format=FORMAT)
        attempt.stage = "build"
        return _reuse_or_compose_disk(env, driver, arch, provider, progress, guest=windows_disk.GUEST,
                                      lock="windows-disk", key=key, made=made, build=build, registry=registry, say=say,
                                      labels={windows_disk.EXPIRES_LABEL: expires}, extra={"expires": expires})
    return attempt.result


def _android_inputs(folder: Path, requirements: str | None, protocol: Path | None, base_key: str,
                    arch: str) -> str | None:
    """The digest of what the Android driver's venv is resolved from, its requirements in the staged layer ``folder``
    and the protocol's source ``protocol`` when a checkout's is installed, which keys its image: known without
    resolving, so an image a store or mirror holds is found on a machine that couldn't resolve it. None when the venv
    adds nothing."""
    venv = {} if requirements is None and protocol is None else {
        folder.name: builder.sha256_of(folder / requirements) if requirements else None}
    return packages.vm_bundle_inputs(shlex.join(android_emulator.RESOLVE), android_emulator.python()[1], venv,
                                     protocol, base_key, arch, os_type="android")


def _android_lock(env: ComputerEnv, inputs: str, folder: Path, requirements: str | None, protocol: Path | None,
                  arch: str, pair: str, progress: _Progress) -> packages.Lock:
    """The lock of the Android driver's venv of ``inputs`` (``_android_inputs``): the one stored for them, or one
    resolved first, its wheels built in the launcher's container by the CPython the venv runs on. One resolve of given
    inputs runs on a machine at once; another waits, then takes its lock."""
    with holding_locks([f"android-resolve:{inputs}"], lambda: progress.at(
            pair, "waiting", "waiting for the resolve of the same wheels under way on this machine")):
        if (lock := packages.stored(inputs, env.stored_id)) is not None:
            return lock
        progress.at(pair, "resolving", "resolving the driver's Python packages")
        url, sha256 = android_emulator.python()
        with tempfile.TemporaryDirectory(prefix="agentenv-resolve-") as work:
            python_folder = android_emulator.unpack_python(pinned_fetched(
                url, sha256, android_emulator.python_path(sha256), lambda line: progress.say(f"{pair}: {line}")),
                Path(work) / "python")
            wheels = Path(work) / "wheels"
            android_emulator.resolve_wheels(folder, requirements, protocol, python_folder, launcher(), wheels)
            return packages.store_resolved(inputs, arch, {folder.name: wheels}, env.stored_id)


def _vm_bundle_lock(env: ComputerEnv, base: ComputerArtifact, link: SandboxProvider, parts: list[macos_vm_bundle.Part],
                    context: Path, arch: str, progress: _Progress) -> packages.Lock | None:
    """The lock of ``parts``' venvs' wheels, their folders staged in ``context``: the one stored for their inputs, or
    one resolved first in a VM of the base on ``link``, which installs the pinned Python they run on and builds their
    wheels into the folder it shares, then is deleted. One resolve of given inputs runs on a Mac at once; another waits,
    then takes its lock. None when no layer has a venv."""
    resolver = macos_vm_bundle.resolver(parts)
    requirements = {part.folder: builder.sha256_of(context / part.folder / part.install.python)
                    if part.install.python else None for part in parts if part.venv}
    protocol = context / "protocol"
    inputs = packages.vm_bundle_inputs(resolver, _digest(macos_vm_bundle.PREPARE), requirements,
                                       protocol if protocol.is_dir() else None, base.forms.vm_bundle.image, arch)
    if inputs is None:
        return None
    pair = f"vm_bundle/{arch}"
    with holding_locks([f"vm-bundle-resolve:{inputs}"], lambda: progress.at(
            pair, "waiting", "waiting for the resolve of the same wheels under way on this Mac")):
        if (lock := packages.stored(inputs, env.stored_id)) is not None:
            return lock
        progress.at(pair, "resolving", f"resolving its venvs' wheels on {type(link).__name__}")
        with tempfile.TemporaryDirectory(prefix="agentenv-resolve-") as work:
            folder = Path(work) / macos_vm_bundle.BUILD_FOLDER
            shutil.copytree(context, folder / "context")
            shutil.copytree(macos_vm_bundle.PREPARE, folder / "prepare")
            (folder / "resolve.sh").write_text(resolver)
            secret = folder / ".password"
            secret.write_text(link.ssh_password + "\n")
            secret.chmod(0o600)
            asyncio.run(_resolved(link, base.forms.vm_bundle.image, f"agentenv-resolve-{inputs[7:23]}", folder))
            return packages.store_resolved(inputs, arch, {part.folder: folder / packages.staged_wheels(part.folder)
                                                          for part in parts if part.venv}, env.stored_id)


def _bundle_lock(image: str) -> str:
    return f"vm-bundle:{image}"


async def _resolved(link: SandboxProvider, source: str, name: str, folder: Path) -> None:
    """``folder``'s ``resolve.sh`` run in a VM of ``source`` on ``link``, named ``name``, which is deleted after; its
    output in the error when it fails."""
    vm = await link.open_builder(source, name, folder)
    try:
        code, stdout, stderr = await vm.exec_with_output(
            "bash", f"{macos_vm_bundle.SHARED_FILES}/{macos_vm_bundle.BUILD_FOLDER}/resolve.sh")
        if code != 0:
            raise builder.ResolveError(f"resolving exited {code}: {(stderr or stdout).strip()[-2000:]}",
                                       log=stdout + stderr)
    finally:
        await vm.terminate()


async def _provisioned(link: SandboxProvider, source: str, name: str, build: Path) -> None:
    """``name`` composed from ``source`` on ``link``: its builder booted with ``build`` shared, ``provision.sh`` run in it,
    and kept; a builder whose provisioning failed, its output in the error, or that couldn't be kept, deleted."""
    builder_vm = await link.open_builder(source, name, build)
    try:
        code, stdout, stderr = await builder_vm.exec_with_output(
            "bash", f"{macos_vm_bundle.SHARED_FILES}/{macos_vm_bundle.BUILD_FOLDER}/provision.sh")
        if code != 0:
            raise RuntimeError(f"provisioning exited {code}: {(stderr or stdout).strip()[-2000:]}")
        await link.keep_builder(builder_vm)
    except BaseException:
        await builder_vm.terminate()
        raise


def _part(layer: _Layer, programs: dict[str, str], environment: dict[str, Any], protocol: bool,
          app: bool, context: Path) -> macos_vm_bundle.Part:
    """``layer`` as a VM bundle installs it: its programs, each run directly with its own variables when its service
    says so, and a venv's protocol as on Linux (``_protocol_spec``)."""
    direct = {service.command: service.environment or {} for service in layer.install.services if service.direct}
    spec = _protocol_spec(layer, context, '"$build/context/protocol{extra}"' if protocol else None, app)
    return macos_vm_bundle.Part(layer.folder, layer.prefix, layer.install,
                          {name: (command, direct.get(command)) for name, command in programs.items()},
                          environment, _venv(layer), spec if _venv(layer) else None, layer.served, layer.steps)


def _composed_omarchy_disk(env: ComputerEnv, base: ComputerArtifact, driver: ComputerDriverEnv, arch: str,
                           provider: SandboxProvider, progress: _Progress) -> dict:
    """The Omarchy disk of ``arch``: one of its key the env's image store holds, reused; else composed with this
    machine's Docker and KVM (``omarchy_disk``), on its base, this machine's, the store's or built from Omarchy's own
    image, the driver and each app installed over ssh as a layer on it, packed and pushed to the store under its key,
    as Linux disks are. Then probed at full (gate 3). All of it holds a lock of its key, as a Windows disk's compose
    does."""
    pair = f"disk/{arch}"
    with (_attempting(env, "disk", arch) as attempt,
          tempfile.TemporaryDirectory(prefix="agentenv-compose-") as work):
        _require_disk_link(env, provider, arch, base.os.type)
        build = Path(work) / "build"
        context = build / "context"
        context.mkdir(parents=True)
        protocol = _stage_protocol(context)
        layer, name = _stage_driver(context, driver, base, {}), gate.driver_folder(driver)
        prefix = omarchy_disk.DRIVERS / name
        parts = [_omarchy_part(layer, prefix, {
            program: omarchy_disk.argv(command, prefix)
            for program, command in _services(f"driver-{name}", layer.install).items()}, {"MCP_PORT": driver.port},
            protocol, context)]
        for app in env.composed_apps():
            staged = _stage_app(context, app, base, {})
            prefix = PurePosixPath(staged.prefix)
            server = [str(prefix / "venv" / "bin" / "python"), "-m", "agentenv_protocol.computer.serve_app",
                      staged.served]
            commands = [server, *(omarchy_disk.argv(service.command, prefix) for service in staged.install.services)]
            environment = {"ENVIRONMENT_NAME": app.environment_name,
                           **({PLATFORM_ENV: staged.platform} if staged.platform else {})}
            parts.append(_omarchy_part(staged, prefix, dict(zip(gate.programs(app, platform_of(base.os)), commands)),
                                       environment, protocol, context))
        settings = _build_settings_with_defaults(env, base)

        def say(line: str) -> None:
            progress.say(f"{pair}: {line}")

        attempt.stage = "base"
        registry = thin_disk.Registry(_image_store(env), REPOSITORY)
        source, user = base.forms.disk.source, base.session.user
        made = omarchy_disk.base(
            _key(recipe=_digest(omarchy_disk.RECIPE), seed=hashlib.sha256(omarchy_disk.SEED_ENV.read_bytes()).hexdigest(),
                 source=source.sha256, user=user, os=base.os.model_dump(), form="omarchy-base", format=FORMAT),
            lambda: omarchy_disk.source(source, say), user, base.os.distribution, base.os.version, say, registry)
        script = omarchy_disk.write(build, parts, user=user, build_settings=settings,
                                    image={"base": made.image, "layers": [part.folder for part in parts]})
        key = attempt.key = _key(base=made.image, provision=script, context=_digest(context), build_settings=settings,
                                 form="disk", arch=arch, format=FORMAT)
        attempt.stage = "build"
        return _reuse_or_compose_disk(env, driver, arch, provider, progress, guest=omarchy_disk.GUEST,
                                      lock="omarchy-disk", key=key, made=made, build=build, registry=registry, say=say)
    return attempt.result


def _windows_part(layer: _Layer, prefix: PureWindowsPath, services: dict[str, list[str]],
                  environment: dict[str, Any], protocol: bool, context: Path) -> windows_disk.Part:
    """``layer`` as a Windows disk installs it under ``prefix``: its ``services``' argv by name, with ``environment``,
    and a venv's protocol as on Linux (``_protocol_spec``)."""
    spec = _protocol_spec(layer, context, f"{windows_disk.BUILD}\\context\\protocol{{extra}}" if protocol else None,
                          layer.app)
    return windows_disk.Part(layer.folder, prefix, layer.install, services, environment, (spec,) if spec else (),
                             layer.served, tuple(step for step, _ in layer.steps))


def _omarchy_part(layer: _Layer, prefix: PurePosixPath, services: dict[str, list[str]], environment: dict[str, Any],
                  protocol: bool, context: Path) -> omarchy_disk.Part:
    """``layer`` as an Omarchy disk installs it under ``prefix``: its ``services``' argv by name, with ``environment``,
    an app's own server, install steps and platform, and a venv's protocol as on Linux (``_protocol_spec``)."""
    spec = _protocol_spec(layer, context, f"{omarchy_disk.BUILD}/context/protocol{{extra}}" if protocol else None,
                          layer.app)
    return omarchy_disk.Part(layer.folder, prefix, layer.install, services, environment, (spec,) if spec else (),
                             layer.served, layer.steps, layer.platform)


def _probed(env: ComputerEnv, driver: ComputerDriverEnv, form: str, arch: str, result: dict,
            sandbox_provider: SandboxProvider, progress: _Progress) -> dict:
    """Gate 3: the build of ``result`` booted on the first link of ``sandbox_provider`` that runs ``arch``'s ``form``
    natively, and probed at ``full`` (``probing.checked``). Still unverified, saying why, when no link does."""
    if not (links := boot.native_links(sandbox_provider, arch, form, env.stored_id, env.computer.os.type)):
        how = {"disk": f"boots {env.computer.os.type}/{arch} disks", "vm_bundle": f"boots macos/{arch} VM bundles"}.get(
            form, f"runs linux/{arch}")
        return {**result, "reason": f"no link of the sandbox provider {how} natively to probe it"}
    progress.at(f"{form}/{arch}", "probing", f"probing on {type(links[0]).__name__}")
    return asyncio.run(probing.checked(links, env, driver, form, arch, result))


def _built(env: ComputerEnv, base: ComputerArtifact, driver: ComputerDriverEnv, form: str, arch: str,
           builds: builder.Builds, progress: _Progress) -> dict:
    """The status of ``form`` and ``arch`` once built and pushed, or reused, or the stage that failed and why, each
    stage reported to ``progress``. A builder from ``builds`` resolves and builds it, opened when first needed."""
    pair = f"{form}/{arch}"
    with (_attempting(env, form, arch) as attempt, tempfile.TemporaryDirectory(prefix="agentenv-compose-") as work,
          contextlib.ExitStack() as opened):
        context, fetched, from_store = Path(work) / builder.CONTEXT, {}, {}
        context.mkdir()
        source, base_identity = _base(base, arch)
        layer = _stage_driver(context, driver, base, from_store)
        apps = [_stage_app(context, app, base, from_store) for app in env.composed_apps()]
        layers = [layer, *apps]
        wants = _wants(layers, _stage_protocol(context), context)
        platform, held = f"linux/{arch}", []

        def on() -> builder.Builder:
            if not held:
                link = builds.link(platform, base.image())
                native = platform in link.native_platforms()
                progress.at(pair, "starting its builder", f"building natively {builder.where(link)}" if native else
                            f"building emulated, which is slow, {builder.where(link)}; "
                            f"{builder.instead_of_emulating(builds.provider, platform)}")
                held.append(opened.enter_context(builds.open(link, platform, Path(work), base.image(), from_store)))
            return held[0]

        inputs = packages.inputs_digest(wants, context, base_identity, arch)
        settings, context_digest = _build_settings(env, base), _digest(context)

        def keyed(lock: packages.Lock | None) -> tuple[str, str]:
            dockerfile = _dockerfile(source, layers, base, settings, lock)
            return dockerfile, _key(base=base_identity, dockerfile=dockerfile, context=context_digest,
                                    lock=lock.digest() if lock is not None else None, form=form, arch=arch,
                                    format=FORMAT)

        if inputs is not None and (published := _released(inputs, keyed, arch, pair, progress)) is not None:
            attempt.key = published["key"]
            return published
        lock = packages.stored(inputs, env.stored_id) if inputs is not None else None
        if inputs is not None and lock is None:
            attempt.stage = "resolve"
            resolving = on()
            progress.at(pair, "resolving packages")
            lock, fetched = packages.resolve(inputs, wants, resolving, source, arch, env.stored_id)
            progress.at(pair, "resolved", f"resolved {len(fetched)} files and stored them")
            attempt.stage = "build"
        dockerfile, key = keyed(lock)
        attempt.key = key
        store, ref, pinned = _stored(env, key)
        if pinned is not None:
            progress.at(pair, "reusing", "reusing the image of the same key, built earlier")
            kept = labels(pinned, arch, store.auth(pinned))
            return {"status": "unverified", "key": key, "image": pinned, "reused": True,
                    "emulated": kept.get(EMULATED_LABEL) == "true", "lock": inputs,
                    "installed": json.loads(kept.get(INSTALLED_LABEL, "{}")), "built_at": now()}
        building_on = on()
        progress.at(pair, "building the image")
        if lock is not None:
            packages.stage(lock, building_on, env.stored_id, fetched)
        local, emulated = f"agentenv-computer:{key[7:23]}-{arch}", platform != building_on.platform
        building_on.build(f"{dockerfile}LABEL {KEY_LABEL}={key}\n", local, platform, {KEY_LABEL: key})
        if reason := _compare(building_on, local, layers, pair, progress):
            return failed(env, form, arch, attempt.stage, key, reason)
        installed = building_on.installed(local, layer.prefix)
        building_on.build(f"FROM {local}\n", local, platform, {
            INSTALLED_LABEL: json.dumps(installed, sort_keys=True), EMULATED_LABEL: "true" if emulated else "false",
        }, context="label")
        attempt.stage = "push"
        progress.at(pair, "pushing the image")
        building_on.push(local, ref, store)
        return {"status": "unverified", "key": key, "image": pin_digest(ref, store.auth(ref)), "reused": False,
                "emulated": emulated, "builder": building_on.name, "lock": inputs, "installed": installed,
                "built_at": now()}
    return attempt.result


def _built_disk(env: ComputerEnv, base: ComputerArtifact, arch: str, container: dict, builds: builder.Builds,
                progress: _Progress) -> dict:
    """The status of the disk form of ``arch`` once built from ``container``, its container's result, and pushed, or
    reused, or the stage that failed and why. Its key is of the container's key, the base disk and the disk recipe;
    the base disk is the base's own or the one published for it, whose EFI system partition and size the disk keeps,
    or else the base's container and size, the disk then taking the recipe's own partition at that size, all a base
    disk made from them would give it. Its build runs no program of ``arch``'s but that recipe's. Two composes of one
    disk on this machine take turns, so the second reuses the first's: built again, its tag would move off the image
    the first pinned, which a boot mounts by that name and Docker doesn't pull for a mount."""
    pair, platform = f"disk/{arch}", f"linux/{arch}"
    with (_attempting(env, "disk", arch) as attempt,
          tempfile.TemporaryDirectory(prefix="agentenv-compose-") as work, contextlib.ExitStack() as opened):
        context = Path(work) / builder.CONTEXT
        shutil.copytree(DISK / "boot", context)
        shutil.copytree(DISK / "tools", context / "tools")
        base_disk, base_identity, recipe = *_base_disk(base, arch), _digest(context)
        key = attempt.key = _key(container=container["key"], base_disk=base_identity, recipe=recipe, form="disk",
                                 arch=arch, format=FORMAT)
        with holding_locks([f"linux-disk:{key}"], lambda: progress.at(
                pair, "waiting", "waiting for the compose of the same disk under way on this machine")):
            store, ref, pinned = _stored(env, key)
            if pinned is not None:
                progress.at(pair, "reusing", "reusing the disk of the same key, made earlier")
                return {"status": "unverified", "key": key, "image": pinned, "reused": True, "built_at": now()}
            link = builds.link(platform, base.image())
            progress.at(pair, "starting its builder", f"making the disk {builder.where(link)}")
            on = opened.enter_context(builds.open(link, platform, Path(work), base.image(), {}))
            on.login(store.auth(container["image"]))
            if base_disk is not None:
                on.login(get_config().get_image_store().auth(base_disk))
            if (tools := published_pinned(DISK_TOOLS_IMAGE)) is None:
                tools = f"agentenv-disk-tools:{DISK_TOOLS_IMAGE.tag()}"
                on.build((context / "tools" / "Dockerfile").read_text(), tools, on.platform, {},
                         context=f"{builder.CONTEXT}/tools")
            progress.at(pair, "making the disk")
            local = f"agentenv-computer:{key[7:23]}-disk-{arch}"
            on.build((context / "Dockerfile").read_text(), local, platform, {KEY_LABEL: key}, build_args={
                "ROOTFS": container["image"], "ROOTFS_CONFIG": _encoded(_config(on, container["image"], arch)),
                "TOOLS": tools, **({"ESP": base_disk} if base_disk is not None
                                   else {"SIZE_GB": str(base.forms.disk.min_disk_gb)})})
            attempt.stage = "push"
            progress.at(pair, "pushing the disk")
            on.push(local, ref, store)
            return {"status": "unverified", "key": key, "image": pin_digest(ref, store.auth(ref)), "reused": False,
                    "builder": on.name, "built_at": now()}
    return attempt.result


@dataclass
class _Attempt:
    """How far a pair's build got, its stage and key, and, when it failed, its result (``_attempting``)."""

    stage: str = "build"
    key: str | None = None
    result: dict | None = None


@contextlib.contextmanager
def _attempting(env: ComputerEnv, form: str, arch: str) -> Iterator[_Attempt]:
    """A pair's build, whose failure becomes its result: skipped, or failed at the stage it reached, saying why."""
    attempt = _Attempt()
    try:
        yield attempt
    except builder.Skipped as e:
        attempt.result = {"status": "skipped", "reason": str(e), "skipped_at": now()}
    except builder.Unbuildable as e:
        attempt.result = failed(env, form, arch, attempt.stage, attempt.key, str(e))
    except builder.ResolveError as e:
        attempt.result = failed(env, form, arch, "resolve", None, str(e), log=e.log or None)
    except DockerBuildError as e:
        # Docker can list a platform it has lost the emulation for, until it restarts; the build says so.
        unemulated = "exec format error" in str(e)
        attempt.result = failed(env, form, arch, attempt.stage, attempt.key,
                                 f"the builder can't run linux/{arch} programs: its Docker has no emulation for it"
                                 if unemulated else "the build failed", log=str(e))
    except subprocess.CalledProcessError as e:
        attempt.result = failed(env, form, arch, attempt.stage, attempt.key,
                                 f"{' '.join(e.cmd[:2])} failed: {(e.stderr or '').strip()}")
    except (RuntimeError, ValueError, OSError) as e:
        attempt.result = failed(env, form, arch, attempt.stage, attempt.key, f"{type(e).__name__}: {e}")


def _key(**inputs: Any) -> str:
    """A build's key: a digest of everything that goes into it."""
    return "sha256:" + hashlib.sha256(json.dumps(inputs, sort_keys=True).encode()).hexdigest()


def _stored(env: ComputerEnv, key: str) -> tuple[ImageStore, str, str | None]:
    """The env's image store, the ref there of the image of ``key``, and that ref pinned when the store serves one
    already, for any env that built it, or once it's copied there from the configured computer image mirror."""
    store = _image_store(env)
    tag = key.removeprefix("sha256:")
    ref = store.image_ref(REPOSITORY, tag)
    if (pinned := pin_if_served(ref, store.auth(ref))) is not None or not (mirror := get_config().computer_image_mirror):
        return store, ref, pinned
    try:
        if (mirrored := pin_if_served(f"{mirror}:{mirror_tag(tag)}", None)) is None:
            return store, ref, None
        copy_image(mirrored, ref, None, store.auth(ref))
    except (ValueError, KeyError, OSError) as e:
        logger.warning(f"the computer image mirror {mirror} couldn't give {tag}, so it's built: {e}")
        return store, ref, None
    logger.info(f"copied {tag} from the computer image mirror {mirror}")
    return store, ref, pin_if_served(ref, store.auth(ref))


def _released(inputs: str, keyed: Callable[[packages.Lock], tuple[str, str]], arch: str, pair: str,
              progress: _Progress) -> dict | None:
    """The image agent-env's release published of a build of ``inputs``, which it resolved to the lock its wheel
    records: found by the key ``keyed`` gives a build under that lock, so it's what this build would make, and recorded
    there by its digest, which a sandbox pulls anonymously. None when the release published none, a build here differs,
    or the registry won't give it, so it's composed as before."""
    if (shipped := released_lock(inputs)) is None:
        return None
    _, key = keyed(packages.Lock.model_validate(shipped))
    if (image := released_image(key)) is None:
        logger.info(f"{pair}: agent-env's release resolved these packages, but a build here differs from its build, "
                    "so it's composed")
        return None
    try:
        kept = labels(image, arch, None)
    except (ValueError, OSError) as e:
        logger.warning(f"{pair}: agent-env's release published it as {image}, which can't be pulled, so it's composed: "
                       f"{e}")
        return None
    progress.at(pair, "reusing", f"reusing the image agent-env's release published, {image}")
    return {"status": "unverified", "key": key, "image": image, "reused": True, "published": True,
            "emulated": kept.get(EMULATED_LABEL) == "true", "lock": inputs,
            "installed": json.loads(kept.get(INSTALLED_LABEL, "{}")), "built_at": now()}


def _image_store(env: ComputerEnv) -> ImageStore:
    """The env's image store, with the repository its computers' images are kept in."""
    store = get_config().get_image_store_for(env.stored_id)
    store.ensure_repository(REPOSITORY)
    return store


def _base_disk(base: ComputerArtifact, arch: str) -> tuple[str | None, str]:
    """The base's disk for ``arch``, pinned to its digest, and its part of a disk's key: the base's disk form's image,
    or the one published for the base's container sources; else None, and the base's container and disk size, which a
    disk is made from with the boot recipe, the key's recipe."""
    if (image := base.disk_image()) is not None:
        store = get_config().get_image_store()
        pinned = image.pinned_name if "@" in image.pinned_name else pin_digest(image.pinned_name,
                                                                              store.auth(image.pinned_name))
        return pinned, pinned
    if (published := published_disk(base.image().source_digest or "")) is not None:
        return published, published
    return None, f"made from {_base(base, arch)[1]} at {base.forms.disk.min_disk_gb} GB"


def _config(on: builder.Builder, image: str, arch: str) -> dict:
    """The config object of ``image``'s ``arch`` image: from its registry, or from the builder's Docker for one only it
    holds."""
    if names_registry(image):
        return image_config(image, arch, get_config().get_image_store().auth(image))
    return on.image_config(image)


def _encoded(config: dict) -> str:
    return base64.b64encode(json.dumps(config, sort_keys=True).encode()).decode()


def _compare(building_on: builder.Builder, tag: str, layers: list[_Layer], pair: str,
             progress: _Progress) -> str | None:
    """Why ``tag`` is refused: a part's run scripts or install steps certainly undoing what an earlier part's installed
    (``clashes``); None, with any other file two parts wrote differently said to ``progress``. Read only when two or
    more parts have such steps, the only ones that write outside a part's folder."""
    runs = {layer.env_id: _runs(layer) for layer in layers if _runs(layer)}
    if len(runs) < 2:
        return None
    progress.at(pair, "comparing the files its parts' run scripts and install steps wrote")
    written = building_on.written(tag, [command for commands in runs.values() for _, command in commands])
    lost, differ = clashes.compare(list(zip([env_id for env_id, commands in runs.items() for _ in commands], written)))
    if lost:
        return "a part undoes what an earlier one installed: " + "; ".join(lost)
    if differ:
        progress.at(pair, "compared", "not refused, as each may keep the earlier part's change: two parts wrote "
                    f"{', '.join(differ[:_SHOWN])}" + (f" and {len(differ) - _SHOWN} more" if len(differ) > _SHOWN
                                                       else ""))
    return None


def _base(base: ComputerArtifact, arch: str) -> tuple[str, str]:
    """What the composed image is built ``FROM`` for ``arch``, and the base's part of the key, found without building
    anything: a registry image pinned to its digest, or the tag a build of the base's stored build context for that
    arch gets, the same on every machine."""
    image = base.image()
    if names_registry(image.image_name):
        store = get_config().get_image_store()
        pinned = image.pinned_name if "@" in image.pinned_name else pin_digest(image.pinned_name, store.auth(image.pinned_name))
        return pinned, pinned
    return platform_tag(image, f"linux/{arch}"), f"sources:{image.source_digest}"


@dataclass(frozen=True)
class _Layer:
    """A driver's or an app's part of a build: its folder in the build context, its prefix in the image, what it
    installs, the file of its supervisord programs, and the id of its env. An app's venv also has the protocol's ``app``
    extra, for the app's own server, which listens in a folder of the app's the session user owns; ``served`` is the
    ``<file>:<Class>`` it serves, and ``steps`` its install steps, by name and scope."""

    folder: str
    prefix: str
    install: Install
    conf: str
    env_id: str
    app: bool = False
    served: str | None = None
    steps: tuple[tuple[str, str], ...] = ()
    platform: str | None = None


def _stage_driver(context: Path, driver: ComputerDriverEnv, base: ComputerArtifact,
                  from_store: dict[str, tuple[str, str]]) -> _Layer:
    """Write the driver's install files under ``context/driver/`` and its supervisord programs beside them, served on
    its port, its folder under ``DRIVERS`` named for the name its class declares (``gate.driver_folder``), its programs and their file under ``driver-``
    as an app's are under ``app-``, so neither ever takes the other's."""
    install, name = for_os(driver.install, base.os), gate.driver_folder(driver)
    layer = _Layer("driver", f"{DRIVERS}/{name}", install, f"agentenv-driver-{name}.conf", driver.id)
    _stage(context, layer, f"driver {driver.id}", driver.files, _services(f"driver-{name}", install),
           {"MCP_PORT": driver.port}, from_store)
    return layer


def _platform_environment(app: ComputerAppEnv, base: ComputerArtifact) -> dict[str, str]:
    """The platform the app is composed for (``PLATFORM_ENV``), for an app that declares an install, an install step or
    a ready check for a distribution, so its server and install steps act on the install its image holds whatever its
    os-release says; nothing for one that doesn't, which reads the same either way, so its image stays as it was."""
    declaration = app.declaration
    scoped = [key for part in [*declaration.install_steps, *declaration.ready_checks] for key in part.os or []]
    return {PLATFORM_ENV: platform_of(base.os)} if any("/" in key for key in [*declaration.os, *scoped]) else {}


def _stage_app(context: Path, app: ComputerAppEnv, base: ComputerArtifact,
               from_store: dict[str, tuple[str, str]]) -> _Layer:
    """Write the app's install files under ``context/apps/<name>/``, with the values of its build settings the env
    fixes, and its supervisord programs beside them, run under its name: its services and its own server, which serves
    its class from its venv and launches the app. Its folder under its OS's apps folder is named for its environment
    name."""
    platform, composed_for = platform_of(base.os), _platform_environment(app, base)
    install, name = entry_for(app.install, platform), gate.app_folder(app)
    file, _, cls = app.module.partition(":")
    served = f"{PurePosixPath(file).relative_to(install.files)}:{cls}"
    layer = _Layer(f"apps/{name}", str(apps_folder(base.os.type) / name), install, f"agentenv-app-{name}.conf", app.id,
                   app=True, served=served,
                   steps=tuple((step.name, step.scope) for step in app.declaration.install_steps
                               if applies(step.os, platform)), platform=composed_for.get(PLATFORM_ENV))
    programs = dict(zip(gate.programs(app, platform), [
        f"venv/bin/python -m agentenv_protocol.computer.serve_app {shlex.quote(served)}",
        *(service.command for service in install.services)]))
    _stage(context, layer, f"app {app.id}", app.files, programs,
           {"ENVIRONMENT_NAME": app.environment_name, **composed_for}, from_store)
    if app.build_settings:
        (context / layer.folder / BUILD_SETTINGS).parent.mkdir(exist_ok=True)
        (context / layer.folder / BUILD_SETTINGS).write_text(json.dumps(app.build_settings, sort_keys=True))
        # Inline, over any the app's files hold, as an app stored before that folder was refused can.
        from_store.pop(f"{layer.folder}/{BUILD_SETTINGS.as_posix()}", None)
    return layer


def _services(name: str, install: Install) -> dict[str, str]:
    """The commands of ``install``'s services by their programs' names, each named for ``name``."""
    return {f"{name}-{service.name}": service.command for service in install.services}


def _stage(context: Path, layer: _Layer, what: str, files: FileArtifactUniverse, programs: dict[str, str],
           environment: dict[str, Any], from_store: dict[str, tuple[str, str]]) -> None:
    """Write the ``files`` of ``what``'s folder its install names to ``layer``'s folder, a script, a binary or a file its
    install runs executable, each added to ``from_store`` by its path with its object URL and sha256, for a builder to
    fetch; and ``programs``, commands by name, as its supervisord programs, with ``environment``."""
    folder = PurePosixPath(layer.install.files)
    runs = {PurePosixPath(run.script) for run in layer.install.run or []}
    for name, artifact in files.get_file_artifacts().items():
        try:
            path = PurePosixPath(checked_path(name))
        except Unwritable as e:
            raise ValueError(f"{what}: {e}") from None
        if folder == PurePosixPath(".") or path.is_relative_to(folder):
            target = context / layer.folder / path.relative_to(folder)
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(data := artifact.load())
            from_store[target.relative_to(context).as_posix()] = (artifact.object_url, hashlib.sha256(data).hexdigest())
            if data.startswith(builder.RUN_ONLY) or path.relative_to(folder) in runs:
                target.chmod(builder.EXECUTABLE)
    (context / layer.folder).mkdir(parents=True, exist_ok=True)
    (context / layer.conf).write_text(_programs(programs, layer.prefix, environment))


#: agent-env's own servers in a computer, the driver's (whose recorder runs in it) and an app's: the only programs on
#: real time, through the clock library's marker, which it takes out of their environment so what they start is on the
#: universe's, as every other program a driver or app runs is.
REAL_TIME_MODULES = ("agentenv_protocol.computer.serve", "agentenv_protocol.computer.serve_app")
REAL_TIME_MARKER = {"AGENTENV_REAL_TIME": "1"}


def _real_time(command: str) -> bool:
    argv = shlex.split(command)
    return any(argv[i] == "-m" and argv[i + 1] in REAL_TIME_MODULES for i in range(len(argv) - 1))


def _programs(commands: dict[str, str], prefix: str, environment: dict[str, Any]) -> str:
    programs = []
    for name, command in commands.items():
        own = {**environment, **(REAL_TIME_MARKER if _real_time(command) else {})}
        variables = ",".join(f'{key}="{value}"' for key, value in own.items())
        program, _, rest = command.partition(" ")
        if "/" in program and not program.startswith("/"):
            program = f"{prefix}/{program}"
        programs.append(f"[program:{name}]\ncommand={program} {rest}".rstrip() + "\n"
                        f"directory={prefix}\nenvironment={variables}\nautorestart=true\nredirect_stderr=true\n"
                        f"stdout_logfile=/var/log/agentenv/{name}.log\n")
    return "\n".join(programs)


def _stage_protocol(context: Path) -> bool:
    """Copy the protocol's source to ``context/protocol/`` when this install runs it from one, as a checkout does;
    False when it's installed from an index, as a release is, and the driver's requirements name it."""
    if (source := _protocol_source()) is None:
        return False
    shutil.copytree(source / "src", context / "protocol" / "src", ignore=shutil.ignore_patterns("__pycache__"))
    for name in _PROTOCOL_FILES:
        if (source / name).is_file():
            shutil.copy(source / name, context / "protocol" / name)
    return True


def _protocol_source() -> Path | None:
    direct = importlib.metadata.distribution(_PROTOCOL).read_text("direct_url.json")
    url = json.loads(direct).get("url", "") if direct else ""
    if not url.startswith("file://"):
        return None
    folder = Path(urllib.parse.unquote(urllib.parse.urlparse(url).path))
    return folder if (folder / "pyproject.toml").is_file() else None


def _build_settings(env: ComputerEnv, base: ComputerArtifact) -> dict[str, Any]:
    """The env's values of the base's build-phase settings, which the composed image fixes."""
    values = env.computer_values()
    return {name: values[name] for name, setting in base.config.items() if setting.phase == "build" and name in values}


def _dockerfile(source: str, layers: list[_Layer], base: ComputerArtifact, build_settings: dict,
                lock: packages.Lock | None) -> str:
    """The composed image's Dockerfile but its key's label, which the key is a digest of: the build-phase settings, the
    lock's .debs, mounted into the RUN that installs them, then each layer's files under its prefix, its venv beside
    them from the lock's wheels, mounted the same way, its run scripts
    and an app's install steps, each run as root or the session user, every install with the network closed; then its
    programs, and an app's server's folder owned by the session user. It starts as the base's container form says: as
    the session user, or as root, whose init starts the session as its user."""
    user = base.session.user
    lines = [f"FROM {source}", "USER root",
             *(f"ENV AGENTENV_SETTING_{name.upper()}={json.dumps(str(value))}" for name, value in build_settings.items())]
    if lock is not None and lock.apt:
        debs = f"/tmp/agentenv-{packages.STAGED_APT}"
        lines.append(f"RUN --network=none {_mounted(packages.STAGED_APT, debs)} apt-get install -y "
                     f"--no-install-recommends {debs}/*.deb")
    for layer in layers:
        prefix = layer.prefix
        lines.append(f"COPY {layer.folder}/ {prefix}/")
        if _venv(layer):
            staged = packages.staged_wheels(layer.folder)
            wheels = f"/tmp/agentenv-{staged}"
            if lock is not None and lock.wheels.get(layer.folder):
                lines.append(f"RUN --network=none {_mounted(staged, wheels)} python3 -m venv {prefix}/venv && "
                             f"{prefix}/venv/bin/pip install --no-index --no-deps {wheels}/*.whl && {prefix}/venv/bin/pip "
                             f"list --format=json > {prefix}/installed.json")
            else:
                lines.append(f"RUN --network=none python3 -m venv {prefix}/venv && {prefix}/venv/bin/pip list "
                             f"--format=json > {prefix}/installed.json")
        if layer.app:
            lines.append(f"RUN mkdir -p {prefix}/{SOCKET.parent} && chown {user} {prefix}/{SOCKET.parent}")
        for scope, command in _runs(layer):
            lines += _as(scope, user, f"RUN --network=none {command}")
        lines.append(f"COPY {layer.conf} /etc/supervisor/conf.d/{layer.conf}")
        checks = [f"test -d {prefix}", f"test -f /etc/supervisor/conf.d/{layer.conf}"]
        if _venv(layer):
            checks.append(f"test -x {prefix}/venv/bin/python")
        lines.append(f"RUN {' && '.join(checks)}")
    container = base.forms.container
    lines.append("USER root" if container is not None and container.start_as == "root" else f"USER {user}")
    return "\n".join(lines) + "\n"


def _mounted(source: str, target: str) -> str:
    """A RUN's mount of the build context's ``source`` at ``target``, read-only, so files an install reads once never
    stay in a layer of the image, as a COPY's would after the next RUN removed them."""
    return f"--mount=type=bind,source={source},target={target}"


def _runs(layer: _Layer) -> list[tuple[str, str]]:
    """The commands of ``layer``'s run scripts and its install steps, each with the scope it runs as: the only steps of
    a build that write outside the layer's folder."""
    platform = f"{PLATFORM_ENV}={shlex.quote(layer.platform)} " if layer.platform else ""
    return [*((run.scope, f"cd {layer.prefix} && {shlex.quote('./' + run.script)}") for run in layer.install.run or []),
            *((scope, f"cd {layer.prefix} && {platform}venv/bin/python -m agentenv_protocol.computer.run_install_step "
                      f"{shlex.quote(layer.served)} {step}") for step, scope in layer.steps)]


def _as(scope: str, user: str, run: str) -> list[str]:
    """``run`` as root, or for ``session``, as ``user``."""
    return [run] if scope == "system" else [f"USER {user}", run, "USER root"]


def _venv(layer: _Layer) -> bool:
    """Whether ``layer`` has a venv: its requirements, or an app's own server."""
    return layer.install.python is not None or layer.app


def _wants(layers: list[_Layer], protocol: bool, context: Path) -> list[packages.Want]:
    """What each layer asks a lock for; a venv adds the protocol as ``_protocol_spec`` says, from this checkout's
    source when ``protocol``."""
    wants = []
    for layer in layers:
        spec = _protocol_spec(layer, context, "/ctx/protocol{extra}" if protocol else None, layer.app)
        wants.append(packages.Want(layer.folder, layer.install, _venv(layer), (spec,) if spec and _venv(layer) else ()))
    return wants


def _protocol_spec(layer: _Layer, context: Path, source: str | None, app: bool) -> str | None:
    """What ``layer``'s venv, staged in ``context``, adds for the protocol, an app's with its ``app`` extra: the version
    its requirements pin exactly, as each env a release ships pins its release's, so an env one release shipped
    composes under another; else this checkout's ``source`` (``{extra}`` where the extra goes), when it runs from one;
    else, for an app, this release's. A driver's requirements name the protocol themselves."""
    extra = "[app]" if app else ""
    if (pinned := _pinned_protocol(context / layer.folder, layer.install)) is not None:
        return f"{_PROTOCOL}{extra}=={pinned}" if app else None
    if source is not None:
        return source.format(extra=extra)
    return f"{_PROTOCOL}{extra}=={importlib.metadata.version(_PROTOCOL)}" if app else None


def _pinned_protocol(folder: Path, install: Install) -> str | None:
    """The one version the requirements ``install`` names in ``folder`` pin the protocol to (``==`` or ``===``, no
    wildcard), on no condition: a requirement with a marker may not apply where the venv is built, so it pins nothing."""
    if install.python is None or not (requirements := folder / install.python).is_file():
        return None
    for line in requirements.read_text().splitlines():
        line = line.split("#", 1)[0].strip()
        if not line or line.startswith("-"):
            continue
        try:
            requirement = Requirement(line)
        except InvalidRequirement:
            continue
        if canonicalize_name(requirement.name) != _PROTOCOL or requirement.marker is not None:
            continue
        for spec in requirement.specifier:
            if spec.operator in ("==", "===") and "*" not in spec.version:
                return spec.version
    return None


def _computer(env: ComputerEnv, base: ComputerArtifact, built: dict[str, str], disks: dict[str, str],
              bundles: dict[str, str], emulators: dict[str, str]) -> dict | None:
    """Write the env's computer over the images ``built``, by arch, joined into one index in the env's image store, signed
    in to it: its arches those, its OS and session the base's, its settings the base's with the env's values as their
    defaults; with a disk form over ``disks`` when there's one for each of those arches; for a base that's a disk alone,
    Windows or Omarchy, over its disks alone; for a macOS base, over its VM bundles alone; for an Android base, over
    its emulator images alone. None when nothing built."""
    config = {name: setting.model_dump() for name, setting in base.config.items()}
    for name, value in env.computer_values().items():
        config[name]["default"] = value
    if base.forms.container is None and base.forms.disk is not None:
        if not disks:
            return None
        return _written(env, base, [arch for arch in base.arch if arch in disks], config,
                        {"disk": base.forms.disk.model_dump(exclude={"image"})})
    if base.forms.vm_bundle is not None:
        if not bundles:
            return None
        arches = [arch for arch in base.arch if arch in bundles]
        forms = {"vm_bundle": {**base.forms.vm_bundle.model_dump(), "image": bundles[arches[0]]}}
        return _written(env, base, arches, config, forms)
    if base.forms.emulator is not None:
        if not emulators:
            return None
        return _written(env, base, [arch for arch in base.arch if arch in emulators], config,
                        {"emulator": base.forms.emulator.model_dump()})
    if not built:
        return None
    arches = [arch for arch in base.arch if arch in built]
    image = _joined(env, "computer_image", "composed computer", built, arches)
    forms = {"container": {**base.forms.container.model_dump(exclude={"image"}),
                           "image": {"id": image.id, "version": image.version}}}
    if base.forms.disk is not None and all(arch in disks for arch in arches):
        disk = _joined(env, "computer_disk", "composed computer's disk", disks, arches)
        forms["disk"] = {**base.forms.disk.model_dump(exclude={"image"}), "image": {"id": disk.id, "version": disk.version}}
    return _written(env, base, arches, config, forms)


def _written(env: ComputerEnv, base: ComputerArtifact, arches: list[str], config: dict, forms: dict) -> dict:
    """The env's computer of ``forms``, written, with what each form's probe found as its ``validated_boot``."""
    computer = ComputerArtifact.put(
        id=derive_id(env.stored_id, "computer"), description=f"{base.id} composed with {env.driver.id} for {env.stored_id}",
        arch=arches, os=base.os.model_dump(), session=base.session.model_dump(), config=config, forms=forms)
    composed = env.metadata.get("composed", {})
    if probes := {form: by_arch for form in forms if (by_arch := {
            arch: composed[form][arch]["probe"] for arch in arches if "probe" in composed.get(form, {}).get(arch, {})})}:
        computer.merge_metadata({"validated_boot": probes})
    return {"id": computer.id, "version": computer.version}


def _joined(env: ComputerEnv, name: str, what: str, images: dict[str, str], arches: list[str]) -> DockerImageArtifact:
    """``images`` of ``arches`` joined into one index in the env's image store, signed in to it, as an image artifact:
    the index agent-env's release published when those are the images it published, and an image of it among others
    copied into the store first, since an index names images in its own repository."""
    if (released := released_index({arch: images[arch] for arch in arches})) is not None:
        try:
            return DockerImageArtifact.put_ref(derive_id(env.stored_id, name),
                                               description=f"{env.stored_id}'s {what}", image_name=released)
        except (ValueError, OSError) as e:
            logger.warning(f"{env.stored_id}: agent-env's release published its index as {released}, which can't be "
                           f"read, so one is joined in its store: {e}")
    store = get_config().get_image_store_for(env.stored_id)
    images = {arch: _in_store(store, images[arch]) for arch in arches}
    index = store.image_ref(REPOSITORY, "index-" + hashlib.sha256(
        ",".join(images[arch] for arch in arches).encode()).hexdigest())
    write_index(index, {f"linux/{arch}": images[arch] for arch in arches}, store.auth(index))
    return DockerImageArtifact.put_ref(derive_id(env.stored_id, name), description=f"{env.stored_id}'s {what}",
                                       image_name=index)


def _in_store(store: ImageStore, image: str) -> str:
    """``image``, pinned, as the store holds it: itself when it's in the store's repository, else copied there under a
    tag of its digest, which the copy keeps."""
    digest = image.rpartition("@")[2]
    ref = store.image_ref(REPOSITORY, f"released-{digest.removeprefix('sha256:')}")
    if _repository(image) == _repository(ref):
        return image
    if pin_if_served(ref, store.auth(ref)) is None:
        copy_image(image, ref, None, store.auth(ref))
    return f"{ref}@{digest}"


def _repository(ref: str) -> str:
    """``ref``'s registry and repository, without its tag or digest; a registry's port isn't a tag."""
    name = ref.partition("@")[0]
    return name[:name.rfind(":")] if name.rfind(":") > name.rfind("/") else name


def _digest(folder: Path) -> str:
    """A digest of the files under ``folder``, by their paths, bytes and whether each is executable, which the composer
    alone decides (umask never sets it)."""
    hashed = hashlib.sha256()
    for path in sorted(p for p in folder.rglob("*") if p.is_file()):
        hashed.update(path.relative_to(folder).as_posix().encode() + b"\0" + hashlib.sha256(path.read_bytes()).digest()
                      + (b"x" if path.stat().st_mode & 0o100 else b"-"))
    return "sha256:" + hashed.hexdigest()


class _Progress:
    """What a compose reports as it goes, to ``on_progress`` and the log: a line as each pair reaches a stage, one each
    ``HEARTBEAT_S`` a stage goes on, and how each pair ended, with the time since the compose began."""

    def __init__(self, env: ComputerEnv, on_progress: Callable[[str], None] | None):
        self.env, self.on_progress, self.lock = env, on_progress, threading.Lock()
        self.began, self.stages, self.stopped = time.monotonic(), {}, threading.Event()

    def __enter__(self) -> _Progress:
        self.beating = threading.Thread(target=self._beat, daemon=True)
        self.beating.start()
        return self

    def __exit__(self, *_exc) -> None:
        self.stopped.set()
        self.beating.join()

    def say(self, line: str, failed: bool = False) -> None:
        """``line`` to ``on_progress``, and the log; a failure as a warning when nothing else shows it."""
        logger.log(logging.WARNING if failed and self.on_progress is None else logging.INFO,
                   f"{self.env.stored_id}: {line}")
        if self.on_progress is not None:
            with self.lock:
                self.on_progress(line)

    def at(self, pair: str, stage: str, line: str | None = None) -> None:
        now = time.monotonic()
        with self.lock:
            self.stages[pair] = (stage, now, now)
        self.say(f"{pair}: {line or stage}")

    def ended(self, pair: str, result: dict) -> None:
        with self.lock:
            self.stages.pop(pair, None)
        status = f"failed at {result['stage']}" if result["status"] == "failed" else result["status"]
        reason = f": {result['reason']}" if result.get("reason") else ""
        self.say(f"{pair}: {'reused, ' if result.get('reused') else ''}{status}{reason} "
                 f"({took(time.monotonic() - self.began)})", failed=result["status"] == "failed")

    def _beat(self) -> None:
        while not self.stopped.wait(HEARTBEAT_S / 10):
            now = time.monotonic()
            with self.lock:
                due = [(pair, stage, since) for pair, (stage, since, said) in self.stages.items()
                       if now - said >= HEARTBEAT_S]
                for pair, stage, since in due:
                    self.stages[pair] = (stage, since, now)
            for pair, stage, since in due:
                self.say(f"{pair}: still {stage} ({took(now - since)})")


def took(seconds: float) -> str:
    minutes, seconds = divmod(round(seconds), 60)
    return f"{minutes} min {seconds} s" if minutes else f"{seconds} s"
