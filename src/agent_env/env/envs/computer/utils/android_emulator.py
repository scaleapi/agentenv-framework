"""An Android emulator computer, composed on this machine: Google's SDK packages it's made from, fetched by the sha256
the artifact pins them to."""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import stat
import subprocess
import tarfile
import tomllib
import uuid
import urllib.request
import xml.etree.ElementTree as ET
import zipfile
from collections.abc import Callable
from pathlib import Path

from agentenv_protocol.computer.app import Download

from agent_env.artifact.artifacts.computer import EmulatorSdk
from agent_env.config.paths import cache_root
from agent_env.env.envs.computer.utils.pinned import fetched

#: The recipe an emulator computer's base layer is laid out by: the libraries the emulator opens and the driver's
#: CPython, pinned (``base.toml``).
RECIPE = Path(__file__).resolve().parents[4] / "computers" / "emulator" / "android"
#: The snapshot an emulator image boots from, when its form composes one.
SNAPSHOT = "clean"
#: The script that boots the device once in the launcher and readies it for every deploy (``prepared``).
PREPARE = RECIPE.parent / "prepare-android"
#: How long reading one of Google's SDK manifests may take (``check_stable``).
MANIFEST_TIMEOUT_S = 60
#: The tools prepare-android signs a driver's APKs with, pinned (``signing_tools``).
SIGNING = RECIPE.parent / "signing.toml"


def exported_base(image: str, into: Path) -> Path:
    """The base layer of the emulator image ``image``, pulled already, copied out of it to ``into``: ``into/base``."""
    container = f"agentenv-android-base-{uuid.uuid4().hex}"
    subprocess.run(["docker", "create", "--name", container, image, "disk"], check=True, capture_output=True, text=True)
    try:
        into.mkdir(parents=True, exist_ok=True)
        subprocess.run(["docker", "cp", f"{container}:/disk/base", str(into)], check=True, capture_output=True,
                       text=True)
    finally:
        subprocess.run(["docker", "rm", "-f", container], capture_output=True)
    return into / "base"


def prepared(avd: Path, base: Path, apks: list[Path], staging: Path, launcher: str, *, signing: Path, gpu: str,
             cpus: int, memory_mb: int, animations: bool | None, locale: str | None, snapshot: str | None) -> None:
    """The AVD folder ``avd`` given the user data every deploy boots on: the device booted once in ``launcher``'s image,
    on this machine's KVM, from ``base``, at ``gpu``, ``cpus`` and ``memory_mb``, as a deploy boots it; ``animations``
    and ``locale`` set, when given; ``apks`` installed in their order, staged in ``staging``, an unsigned one signed
    first with the tools at ``signing`` (``signing_tools``); then saved as its snapshot ``snapshot``, when given
    (``prepare-android``)."""
    staging.mkdir(parents=True, exist_ok=True)
    for index, apk in enumerate(apks):
        shutil.copy(apk, staging / f"{index:03d}-{apk.name}")
    settings = {"GPU": gpu, "CPUS": str(cpus), "MEMORY_MB": str(memory_mb),
                "ANIMATIONS": "" if animations is None else str(animations).lower(), "LOCALE": locale or "",
                "SNAPSHOT": snapshot or ""}
    subprocess.run(["docker", "run", "--rm", "--platform", "linux/amd64", "--device", "/dev/kvm",
                    "--user", f"{os.getuid()}:{os.getgid()}", "--group-add", str(os.stat("/dev/kvm").st_gid),
                    "-v", f"{base}:/base:ro", "-v", f"{avd}:/work/avd", "-v", f"{staging}:/work/apks:ro",
                    "-v", f"{PREPARE}:/prepare-android:ro", "-v", f"{signing}:/signing:ro",
                    *(arg for name, value in settings.items() for arg in ("-e", f"{name}={value}")),
                    "--entrypoint", "/bin/bash", launcher, "/prepare-android"],
                   check=True, capture_output=True, text=True)


def signing_tools(say: Callable[[str], None]) -> Path:
    """The tools ``SIGNING`` pins, laid out in this machine's cache once: ``build-tools/``, holding apksigner, and
    ``java/``, the JRE it runs on, with keytool; each fetched first, refused unless it comes with its sha256."""
    pins = tomllib.loads(SIGNING.read_text())
    cache = cache_root() / "android" / "signing"
    folder = cache / hashlib.sha256(SIGNING.read_bytes()).hexdigest()[:16]
    if folder.is_dir():
        return folder
    work = cache / f"{folder.name}.{uuid.uuid4().hex}.part"
    try:
        build_tools, java = pins["build_tools"], pins["java"]
        unzip(fetched(build_tools["url"], build_tools["sha256"], cache / f"{build_tools['sha256']}.zip", say),
              work / "unpacked")
        with tarfile.open(fetched(java["url"], java["sha256"], cache / f"{java['sha256']}.tar.gz", say)) as tar:
            tar.extractall(work / "unpacked", filter="data")
        # Each archive holds one folder, named for its release.
        for name, top in (("build-tools", "android-"), ("java", "jdk-")):
            (only,) = (path for path in (work / "unpacked").iterdir() if path.name.startswith(top))
            only.rename(work / name)
        shutil.rmtree(work / "unpacked")
        try:
            work.rename(folder)
        except OSError:
            # Another compose on this machine laid them out first.
            if not folder.is_dir():
                raise
    finally:
        shutil.rmtree(work, ignore_errors=True)
    return folder


def downloaded(layer: Path, downloads: list[Download], say: Callable[[str], None]) -> None:
    """Each of ``downloads`` fetched into this machine's cache, refused unless it comes with its sha256, and copied to
    its ``to`` in ``layer``."""
    for download in downloads:
        cached = fetched(download.url, download.sha256, cache_root() / "android" / "downloads" / download.sha256, say)
        to = layer / download.to
        to.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(cached, to)


def sdk_path(sha256: str) -> Path:
    """Where this machine's cache keeps the SDK package of ``sha256``."""
    return cache_root() / "android" / "sdk" / f"{sha256}.zip"


def sdk(pins: EmulatorSdk, say: Callable[[str], None]) -> dict[str, Path]:
    """Each of ``pins``' packages, by its name (``emulator``, ``system_image``, ``platform_tools``), in this machine's
    cache: fetched first when it isn't there, refused unless it comes with its sha256."""
    paths = {}
    for name in type(pins).model_fields:
        pin = getattr(pins, name)
        paths[name] = fetched(pin.url, pin.sha256, sdk_path(pin.sha256), say)
    return paths


def laid_out(packages: dict[str, Path], system_image_url: str, api: int, root: Path) -> Path:
    """``root`` made the SDK the emulator runs from, of ``packages`` as ``sdk`` gives them: the emulator and
    platform-tools at its top, each in the folder its archive holds, and the system image under
    ``system-images/android-<api>/<tag>/``, its tag the one ``image_tag`` reads from ``system_image_url``."""
    unzip(packages["emulator"], root)
    unzip(packages["platform_tools"], root)
    unzip(packages["system_image"], root / "system-images" / f"android-{api}" / image_tag(system_image_url))
    return root


def image_tag(system_image_url: str) -> str:
    """A system image's tag (``google_apis``): the folder its url is in."""
    return system_image_url.rsplit("/", 2)[1]


def base_layer(pins: EmulatorSdk, api: int, root: Path, launcher: str, say: Callable[[str], None]) -> Path:
    """``root``'s ``base/``, the layer launch-android boots the emulator from: ``sdk/`` of ``pins``, ``lib/`` of the
    libraries the emulator opens, unpacked with ``launcher``'s dpkg-deb, and ``python/``, the driver's CPython; each
    fetched into this machine's cache first, by its sha256."""
    base = root / "base"
    laid_out(sdk(pins, say), pins.system_image.url, api, base / "sdk")
    for url, sha256 in libraries():
        unpack_deb(fetched(url, sha256, library_path(sha256), say), base / "lib", launcher)
    url, sha256 = python()
    unpack_python(fetched(url, sha256, python_path(sha256), say), base)
    return base


#: A layer's ``venv/bin/python``: base/python, found from the SDK the launcher exports, with the layer's packages, in
#: ``venv/lib``, on its path. A venv's own python names its base by an absolute path, which a layer unpacked anywhere
#: the launcher puts it can't hold.
PYTHON_WRAPPER = """\
#!/bin/sh
venv=$(cd "$(dirname "$0")/.." && pwd)
PYTHONPATH="$venv/lib${PYTHONPATH:+:$PYTHONPATH}" exec "$ANDROID_SDK_ROOT/../python/bin/python3" "$@"
"""


def avd_config(device: str, api: int, tag: str, resolution: str | None, density: int | None) -> str:
    """The AVD's ``config.ini``: ``device``'s profile, at ``resolution`` (``<width>x<height>``) and ``density`` where
    given, else the profile's own, on the x86_64 system image of ``api`` and ``tag``, which the launcher's SDK holds
    under ``system-images/``."""
    lines = ["AvdId=agentenv", "avd.ini.displayname=agentenv", "abi.type=x86_64", "hw.cpu.arch=x86_64",
             f"hw.device.name={device}", "hw.keyboard=yes", "hw.ramSize=4096", "disk.dataPartition.size=6G",
             f"image.sysdir.1=system-images/android-{api}/{tag}/x86_64/", f"tag.id={tag}", "PlayStore.enabled=false"]
    if resolution is not None:
        width, _, height = resolution.partition("x")
        lines += [f"hw.lcd.width={width}", f"hw.lcd.height={height}"]
    if density is not None:
        lines.append(f"hw.lcd.density={density}")
    return "".join(f"{line}\n" for line in lines)


#: The version of the layout an emulator image holds, which launch-android checks before it boots one: raised with any
#: change to what ``layout()`` describes, as the launcher that boots the new layout can't boot the old.
LAYOUT_VERSION = 1


def layout() -> dict:
    """What ``composed/layout.json`` says of the image's layout: its version, where launch-android finds each part
    under ``VM_STATE/android/ro``, the services file, the snapshot it boots and the guest file."""
    return {"version": LAYOUT_VERSION,
            "ro": {"sdk": "base/sdk", "lib": "base/lib", "python": "base/python", "avd": "composed/avd",
                   "beside": "composed/beside"},
            "services": "composed/beside/services", "snapshot": SNAPSHOT, "guest": "guest"}


def composed_layer(root: Path, config: str, layers: dict[str, tuple[Path, list[str]]]) -> Path:
    """``root``'s ``composed/``, the layer launch-android boots the device and its services from: ``avd/config.ini``
    of ``config``, and under ``beside/`` each of ``layers``, a folder its name gives, copied from the staged folder it
    names, with a ``venv/bin/python`` that runs base's CPython; its commands, each run from its folder, listed in
    ``beside/services``, as the launcher runs them, split on spaces with no shell."""
    composed = root / "composed"
    (composed / "avd").mkdir(parents=True)
    (composed / "avd" / "config.ini").write_text(config)
    beside, services = composed / "beside", []
    for name, (staged, commands) in layers.items():
        shutil.copytree(staged, beside / name)
        wrapper = beside / name / "venv" / "bin" / "python"
        wrapper.parent.mkdir(parents=True, exist_ok=True)
        wrapper.write_text(PYTHON_WRAPPER)
        wrapper.chmod(0o755)
        services += [f"env -C {name} {command}" for command in commands]
    (beside / "services").write_text("".join(f"{line}\n" for line in services))
    (composed / "layout.json").write_text(json.dumps(layout(), indent=2) + "\n")
    (root / "guest").write_text("android")
    return composed


#: The base layer's image: ``base/`` at /disk/base, as launch-android finds it beside the disk's guest file.
BASE_DOCKERFILE = "FROM scratch\nCOPY base /disk/base\n"


def composed_dockerfile(base_image: str) -> str:
    """The emulator's image: ``composed/`` and the guest file over ``base_image``, so every emulator on one base shares
    its layer."""
    return f"FROM {base_image}\nCOPY composed /disk/composed\nCOPY guest /disk/guest\n"


def built(root: Path, dockerfile: str, tag: str, labels: dict[str, str]) -> str:
    """``dockerfile`` built from ``root`` as ``tag`` in this machine's Docker, for linux/amd64, with ``labels``."""
    subprocess.run(["docker", "build", "--platform", "linux/amd64", "-q", "-t", tag,
                    *(f"--label={name}={value}" for name, value in labels.items()), "-f", "-", str(root)],
                   input=dockerfile, check=True, capture_output=True, text=True)
    return tag


def unzip(archive: Path, into: Path) -> None:
    """``archive``'s files under ``into``, each with the permissions the archive gives it, and its symlinks as
    symlinks, both of which ``extractall`` drops: the emulator's programs must stay executable. A symlink that would
    point outside ``into`` is refused."""
    with zipfile.ZipFile(archive) as zip_ref:
        zip_ref.extractall(into)
        for info in zip_ref.infolist():
            mode, target = info.external_attr >> 16, into / info.filename
            if stat.S_ISLNK(mode):
                link = zip_ref.read(info).decode()
                if os.path.isabs(link) or not (target.parent / link).resolve().is_relative_to(into.resolve()):
                    raise ValueError(f"{archive.name}: {info.filename} links to {link!r}, outside what it unpacks")
                target.unlink()
                target.symlink_to(link)
            elif mode != 0:
                target.chmod(mode & 0o777)


def _base_pins() -> dict:
    return tomllib.loads((RECIPE / "base.toml").read_text())


def libraries() -> list[tuple[str, str]]:
    """The shared libraries the emulator opens, as the recipe pins them: each ``.deb``'s url and sha256."""
    return [(pin["url"], pin["sha256"]) for pin in _base_pins()["library"]]


def python() -> tuple[str, str]:
    """The CPython the driver's venv runs on, as the recipe pins it: its tarball's url and sha256."""
    pin = _base_pins()["python"]
    return pin["url"], pin["sha256"]


def python_path(sha256: str) -> Path:
    """Where this machine's cache keeps the CPython tarball of ``sha256``."""
    return cache_root() / "android" / "python" / f"{sha256}.tar.gz"


def unpack_python(tarball: Path, into: Path) -> Path:
    """``tarball``, python-build-standalone's install, unpacked under ``into``: its ``python/`` folder, by tarfile's data
    filter, which refuses a member outside ``into`` and keeps its programs executable. Its terminal database, for curses,
    which nothing beside the device runs, is left out: names in it differ only by case, which collide on a filesystem
    that ignores it, as a Mac's does."""
    into.mkdir(parents=True, exist_ok=True)

    def kept(member: tarfile.TarInfo, path: str) -> tarfile.TarInfo | None:
        return None if member.name.startswith("python/share/terminfo/") else tarfile.data_filter(member, path)

    with tarfile.open(tarball) as tar:
        tar.extractall(into, filter=kept)
    return into / "python"


#: How the driver venv's wheels are resolved; part of its lock's inputs, so a change resolves them again.
RESOLVE = ["-m", "pip", "wheel", "--no-cache-dir", "--disable-pip-version-check", "--wheel-dir", "/wheels"]


def resolve_wheels(layer: Path, requirements: str | None, protocol: Path | None, python_folder: Path, launcher: str,
                   wheels: Path) -> None:
    """The wheels of the layer folder ``layer``'s ``requirements`` file, and of the protocol from its source folder
    ``protocol`` when it's staged, with all they depend on, built into ``wheels`` by base's CPython at
    ``python_folder`` in ``launcher``'s image: linux/amd64, as the launcher that installs and runs them is. This is the
    one step that reaches the package index; builds install from these wheels, by the lock that lists them."""
    wants = ([] if requirements is None else ["-r", f"/layer/{requirements}"]) + (
        [] if protocol is None else ["/protocol[computer,android]"])
    if not wants:
        return
    wheels.mkdir(parents=True, exist_ok=True)
    mounts = ["-v", f"{python_folder}:/python:ro", "-v", f"{layer}:/layer:ro", "-v", f"{wheels}:/wheels"] + (
        [] if protocol is None else ["-v", f"{protocol}:/protocol"])
    subprocess.run(["docker", "run", "--rm", "--platform", "linux/amd64", "--user", f"{os.getuid()}:{os.getgid()}",
                    "-e", "HOME=/tmp", *mounts, "--entrypoint", "/python/bin/python3", launcher, *RESOLVE, *wants],
                   check=True, capture_output=True, text=True)


def install_packages(layer: Path, wheels: Path | None, python_folder: Path, launcher: str) -> None:
    """The wheels in ``wheels``, the driver venv's lock staged, installed into the layer folder ``layer``'s
    ``venv/lib`` by base's CPython at ``python_folder``, in ``launcher``'s image: linux/amd64, as the launcher that
    runs them is, whatever this machine is. The network is closed and nothing beyond the lock's wheels is installed."""
    files = [f"/wheels/{wheel.name}" for wheel in sorted(wheels.iterdir())] if wheels is not None else []
    if not files:
        return
    subprocess.run(["docker", "run", "--rm", "--network=none", "--platform", "linux/amd64",
                    "--user", f"{os.getuid()}:{os.getgid()}", "-e", "HOME=/tmp",
                    "-v", f"{python_folder}:/python:ro", "-v", f"{layer}:/layer", "-v", f"{wheels}:/wheels:ro",
                    "--entrypoint", "/python/bin/python3", launcher, "-m", "pip", "install", "--no-cache-dir",
                    "--disable-pip-version-check", "--no-index", "--no-deps", "--target", "/layer/venv/lib", *files],
                   check=True, capture_output=True, text=True)


def library_path(sha256: str) -> Path:
    """Where this machine's cache keeps the ``.deb`` of ``sha256``."""
    return cache_root() / "android" / "debs" / f"{sha256}.deb"


def unpack_deb(deb: Path, lib: Path, launcher: str) -> None:
    """``deb``'s shared libraries, its usr/lib/x86_64-linux-gnu, copied into ``lib`` by ``launcher``'s dpkg-deb, which
    this machine may not have."""
    lib.mkdir(parents=True, exist_ok=True)
    subprocess.run(["docker", "run", "--rm", "--user", f"{os.getuid()}:{os.getgid()}",
                    "-v", f"{deb.parent}:/debs:ro", "-v", f"{lib}:/lib-out", "--entrypoint", "sh", launcher, "-c",
                    f'd=$(mktemp -d) && dpkg-deb -x "/debs/{deb.name}" "$d" && cp -a "$d"/usr/lib/x86_64-linux-gnu/. '
                    "/lib-out/"],
                   check=True, capture_output=True, text=True)


def channel(manifest: bytes, file_name: str) -> str | None:
    """The channel (``stable``, ``beta``, ``dev`` or ``canary``) Google's SDK ``manifest``, a repository XML, lists the
    archive ``file_name`` in, or None when it lists it in none."""
    root = ET.fromstring(manifest)
    channels = {listed.get("id"): listed.text for listed in root.iter("channel")}
    for package in root.iter("remotePackage"):
        if any(archive.findtext("complete/url") == file_name for archive in package.iter("archive")):
            ref = package.find("channelRef")
            return channels.get(ref.get("ref")) if ref is not None else None
    return None


def manifest_url(pin_url: str) -> str:
    """The manifest that lists the package at ``pin_url``: a system image's, beside it under ``sys-img/``, else the SDK
    repository's."""
    folder, _, _ = pin_url.rpartition("/")
    return f"{folder}/{'sys-img2-3.xml' if '/sys-img/' in pin_url else 'repository2-3.xml'}"


def check_stable(pins: EmulatorSdk, say: Callable[[str], None]) -> None:
    """Refuse ``pins`` when Google's manifest lists one of them in a channel but stable. A pin it no longer lists, as an
    old release drops out, passes: its sha256 already fixes the file it was checked as."""
    manifests: dict[str, bytes] = {}
    for name in type(pins).model_fields:
        pin = getattr(pins, name)
        url = manifest_url(pin.url)
        if url not in manifests:
            with urllib.request.urlopen(url, timeout=MANIFEST_TIMEOUT_S) as response:
                manifests[url] = response.read()
        file_name = pin.url.rpartition("/")[2]
        listed = channel(manifests[url], file_name)
        if listed is None:
            say(f"android: {url} no longer lists {file_name}; its sha256 pins it")
        elif listed != "stable":
            raise ValueError(f"forms.emulator.sdk.{name}: {file_name} is in Google's {listed} channel, not stable: "
                             "pin a stable release")

