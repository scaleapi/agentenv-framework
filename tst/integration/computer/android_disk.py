"""An android guest's disk folder packed by hand, as the composer will pack it: base/ with the SDK's emulator,
platform-tools and an API 33 system image, and the libraries the launcher image lacks for the emulator; composed/
with a Pixel-6-sized AVD and a stand-in service beside it, which writes its environment to its home and sleeps. Downloads are pinned by sha256 and cached under the agentenv cache, the folder too, so it's packed once."""

import fcntl
import hashlib
import http.client
import json
import os
import shutil
import stat
import subprocess
import tarfile
import tempfile
import time
import urllib.error
import urllib.request
import zipfile
from pathlib import Path

from agent_env.config.paths import cache_root
from agent_env.providers.sandbox_providers.host_images import SOURCES_LABEL

SDK = "https://dl.google.com/android/repository/"
DEBS = "https://snapshot.ubuntu.com/ubuntu/20261201T000000Z/pool/main/"
UBUNTU = "public.ecr.aws/docker/library/ubuntu:24.04@sha256:24737cef17f4e22b1977df7d9a05e77c4e28b7da5b8911f8d8ccda136bf3573c"
UV = "ghcr.io/astral-sh/uv:0.13.1@sha256:4a1f3666816dafadd20ceb71eac9a7d56d7ef30279f7d64048519ab901ada336"
PROTOCOL = Path(__file__).resolve().parents[3] / "packages" / "agentenv-protocol"
#: Tries of each download; a 5xx or a dropped connection is tried again after the wait, doubling each time.
DOWNLOAD_TRIES = 4
DOWNLOAD_FIRST_WAIT_SECONDS = 5

#: (url, sha256, where it unpacks under base/sdk).
ZIPS = [
    (f"{SDK}emulator-linux_x64-16970787.zip",
     "a4405349d8a9c52136ab7861e5331dc40e85574bd91cb8889a298a2ff4c52e26", ""),
    (f"{SDK}platform-tools_r37.0.3-linux.zip",
     "214548146cadb2ca3508143d8a1d4be4c59de5bb837253e3ede89ed74cf450d1", ""),
    (f"{SDK}sys-img/google_apis/x86_64-33_r17.zip",
     "0455f853dcaf23e89b44f810e4b6391e8ef356326ec0e6c25b7f3f9de9ff5659", "system-images/android-33/google_apis"),
]

#: libX11, libX11-xcb, which the emulator opens as it starts, and what they need beyond the launcher image.
LIBRARIES = [
    (f"{DEBS}libx/libx11/libx11-6_1.8.7-1ubuntu0.1_amd64.deb",
     "9102f73477081a9a57994c80587ca9760341f644ed51bdfa46f2248083d418b3"),
    (f"{DEBS}libx/libx11/libx11-xcb1_1.8.7-1ubuntu0.1_amd64.deb",
     "5ce7093e58aaaf753ed0904351a4e07f209e0c282ee8ef4f5f7988d0b40dccc1"),
    (f"{DEBS}libx/libxcb/libxcb1_1.15-1ubuntu2_amd64.deb",
     "e1c6611d11ad7398326f1bf028afc34c3b14c51d917a3426b966ed4b9687fa58"),
    (f"{DEBS}libx/libxau/libxau6_1.0.9-1build6_amd64.deb",
     "e40d29f1d1a62393bacaedebe0da3d9006084152a9f7e5e029293f08ce1c5c80"),
    (f"{DEBS}libx/libxdmcp/libxdmcp6_1.1.3-0ubuntu6_amd64.deb",
     "bcd336fce11ce2a45f34d0f95e6980af22529f22147e8f98c156e5cee8ee42bb"),
    (f"{DEBS}libb/libbsd/libbsd0_0.12.1-1build1.1_amd64.deb",
     "f3857b0863ac5cfd4263e9bf6cfb1d4be88d5321e4070d5bc2b62b0949e6c86f"),
]

AVD_CONFIG = """\
AvdId=agentenv
avd.ini.displayname=agentenv
abi.type=x86_64
hw.cpu.arch=x86_64
hw.device.name=pixel_6
hw.lcd.width=1080
hw.lcd.height=2400
hw.lcd.density=420
hw.keyboard=yes
hw.ramSize=4096
disk.dataPartition.size=6G
image.sysdir.1=system-images/android-33/google_apis/x86_64/
tag.id=google_apis
PlayStore.enabled=false
"""

#: Where, in the launcher's state, the stand-in service writes its environment and its pid: its home, which it can
#: write as nobody too. It ignores SIGTERM, as a stuck service would, so every reset has to kill it.
STAND_IN_OUT, STAND_IN_PID = "android/home/stand-in.env", "android/home/stand-in.pid"

STAND_IN = """\
#!/bin/sh
trap '' TERM
env > "$HOME/stand-in.env.part"
echo $$ > "$HOME/stand-in.pid"
mv "$HOME/stand-in.env.part" "$HOME/stand-in.env"
exec sleep infinity
"""

DRIVER = "from agentenv_protocol.computer import AndroidDriver\n"
DRIVER_SERVICE = "../../base/python/bin/python3 -m agentenv_protocol.computer.serve driver.py:AndroidDriver\n"

PYTHON_BUILD = f"""\
FROM {UV} AS uv
FROM {UBUNTU} AS build
COPY --from=uv /uv /usr/local/bin/uv
COPY requirements.txt /requirements.txt
ENV UV_PYTHON_INSTALL_DIR=/opt/py
RUN uv python install 3.12 && found=$(uv python find --managed-python 3.12) \\
    && cp -a "$(dirname "$(dirname "$(readlink -f "$found")")")" /python \\
    && uv pip install --python /python/bin/python3 --break-system-packages --no-deps -r /requirements.txt
RUN --mount=from=protocol,target=/protocol,rw uv pip install --python /python/bin/python3 --break-system-packages \\
    --no-deps /protocol
"""


def android_disk(launcher: str) -> Path:
    """The packed folder, its libraries unpacked with ``launcher``'s dpkg-deb."""
    key = hashlib.sha256(json.dumps([ZIPS, LIBRARIES, AVD_CONFIG, STAND_IN]).encode()).hexdigest()[:16]
    root = cache_root() / "android-disk"
    disk = root / key
    root.mkdir(parents=True, exist_ok=True)
    with (root / ".lock").open("w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if disk.exists():
            return disk
        work = root / f"{key}.part"
        shutil.rmtree(work, ignore_errors=True)
        sdk, lib = work / "base" / "sdk", work / "base" / "lib"
        for url, sha256, under in ZIPS:
            _unzip(_download(url, sha256, root / "downloads"), sdk / under)
        for url, sha256 in LIBRARIES:
            _unpack_deb(_download(url, sha256, root / "downloads"), lib, launcher)
        (work / "composed" / "avd").mkdir(parents=True)
        (work / "composed" / "avd" / "config.ini").write_text(AVD_CONFIG)
        beside = work / "composed" / "beside"
        beside.mkdir()
        (beside / "stand-in").write_text(STAND_IN)
        (beside / "stand-in").chmod(0o755)
        (beside / "services").write_text("./stand-in\n")
        (work / "guest").write_text("android")
        os.replace(work, disk)
        return disk


def android_disk_image(launcher: str, driver: bool = False) -> str:
    """The packed folder as a computer's disk form, an image holding it at /disk, built for amd64 unless held; with
    ``driver``, a layer over it puts AndroidDriver beside the emulator in place of the stand-in."""
    disk = android_disk(launcher)
    tag = _imported(f"agentenv-android-disk:{disk.name}", disk)
    if not driver:
        return tag
    requirements = _requirements()
    dockerfile = (f"{PYTHON_BUILD}FROM {tag}\nCOPY --from=build /python /disk/base/python\n"
                  "COPY driver.py services /disk/composed/beside/\n")
    key = hashlib.sha256(json.dumps([dockerfile, DRIVER, DRIVER_SERVICE, requirements, _protocol_digest()]).encode())
    with tempfile.TemporaryDirectory() as context:
        (Path(context) / "requirements.txt").write_text(requirements)
        (Path(context) / "driver.py").write_text(DRIVER)
        (Path(context) / "services").write_text(DRIVER_SERVICE)
        return _image(f"agentenv-android-disk:driver-{key.hexdigest()[:16]}", dockerfile, Path(context),
                      "--build-context", f"protocol={PROTOCOL}")


def _imported(tag: str, disk: Path) -> str:
    if subprocess.run(["docker", "image", "inspect", tag], capture_output=True).returncode:
        importing = subprocess.Popen(["docker", "import", "--platform", "linux/amd64", "--change",
                                      f"LABEL {SOURCES_LABEL}={tag}", "-", tag],
                                     stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
        assert importing.stdin and importing.stderr
        try:
            with tarfile.open(fileobj=importing.stdin, mode="w|") as tar:
                tar.add(disk, arcname="disk", filter=_as_root)
            importing.stdin.close()
        except BrokenPipeError:
            pass
        except BaseException:
            importing.kill()
            importing.wait()
            raise
        if importing.wait():
            raise RuntimeError(f"importing {tag} failed:\n{importing.stderr.read().decode()}")
    return tag


def _as_root(member: tarfile.TarInfo) -> tarfile.TarInfo:
    member.uid = member.gid = 0
    member.uname = member.gname = "root"
    return member


def _image(tag: str, dockerfile: str, context: Path, *args: str) -> str:
    if subprocess.run(["docker", "image", "inspect", tag], capture_output=True).returncode:
        built = subprocess.run(["docker", "build", "--platform", "linux/amd64", "-q", "-t", tag, "--label",
                                f"{SOURCES_LABEL}={tag}", *args, "-f", "-", str(context)],
                               input=dockerfile, text=True, capture_output=True)
        if built.returncode:
            raise RuntimeError(f"building {tag} failed:\n{built.stderr}")
    return tag


def _requirements() -> str:
    return subprocess.run(["uv", "export", "--frozen", "--package", "agentenv-framework-protocol", "--extra", "computer",
                           "--extra", "android", "--no-emit-project", "--no-hashes", "--no-header"],
                          cwd=PROTOCOL.parents[1], check=True, capture_output=True, text=True).stdout


def _protocol_digest() -> str:
    digest = hashlib.sha256()
    for path in sorted([PROTOCOL / "pyproject.toml", *(PROTOCOL / "src").rglob("*")]):
        if path.is_file() and "__pycache__" not in path.parts:
            digest.update(str(path.relative_to(PROTOCOL)).encode())
            digest.update(path.read_bytes())
    return digest.hexdigest()


def _download(url: str, sha256: str, folder: Path) -> Path:
    path = folder / f"{sha256[:16]}-{url.rsplit('/', 1)[1]}"
    if path.exists():
        return path
    folder.mkdir(parents=True, exist_ok=True)
    part = path.with_name(f"{path.name}.part")
    for attempt in range(DOWNLOAD_TRIES):
        try:
            got = _fetch(url, part)
            break
        except (OSError, http.client.HTTPException) as e:
            if attempt == DOWNLOAD_TRIES - 1 or isinstance(e, urllib.error.HTTPError) and e.code < 500:
                raise
            time.sleep(DOWNLOAD_FIRST_WAIT_SECONDS * 2 ** attempt)
    if got != sha256:
        part.unlink()
        raise RuntimeError(f"{url} has sha256 {got}, not the pinned {sha256}")
    os.replace(part, path)
    return path


def _fetch(url: str, part: Path) -> str:
    """``url`` written to ``part``, over anything an earlier try left there; its sha256. A body cut short raises, as
    ``read`` alone returns what came."""
    digest = hashlib.sha256()
    with urllib.request.urlopen(url, timeout=60) as response, part.open("wb") as out:
        while chunk := response.read(1 << 20):
            digest.update(chunk)
            out.write(chunk)
        if response.length:
            raise ConnectionError(f"{url} ended {response.length} bytes short of its Content-Length")
    return digest.hexdigest()


def _unzip(archive: Path, into: Path) -> None:
    """``archive`` unzipped into ``into``, keeping its files' modes and symlinks, which zipfile alone drops."""
    with zipfile.ZipFile(archive) as zipped:
        for member in zipped.infolist():
            target = into / member.filename
            mode = member.external_attr >> 16
            if member.is_dir():
                target.mkdir(parents=True, exist_ok=True)
            elif stat.S_ISLNK(mode):
                target.parent.mkdir(parents=True, exist_ok=True)
                target.symlink_to(zipped.read(member).decode())
            else:
                zipped.extract(member, into)
                if mode & 0o777:
                    target.chmod(mode & 0o777)


def _unpack_deb(deb: Path, lib: Path, launcher: str) -> None:
    """``deb``'s shared libraries, in its usr/lib/x86_64-linux-gnu, copied into ``lib``."""
    lib.mkdir(parents=True, exist_ok=True)
    subprocess.run(["docker", "run", "--rm", "--user", f"{os.getuid()}:{os.getgid()}",
                    "-v", f"{deb.parent}:/debs:ro", "-v", f"{lib}:/lib-out", "--entrypoint", "sh", launcher, "-c",
                    f'd=$(mktemp -d) && dpkg-deb -x "/debs/{deb.name}" "$d" && cp -a "$d"/usr/lib/x86_64-linux-gnu/. /lib-out/'],
                   check=True, capture_output=True, text=True)
