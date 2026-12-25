"""An android guest's disk folder packed by hand, as the composer will pack it: base/ with the SDK's emulator,
platform-tools and an API 33 system image, and the libraries the launcher image lacks for the emulator; composed/
with a Pixel-6-sized AVD and a stand-in service beside it, which writes its environment to its home and sleeps. Downloads are pinned by sha256 and cached under the agentenv cache, the folder too, so it's packed once."""

import fcntl
import hashlib
import json
import os
import shutil
import subprocess
import tarfile
import tempfile
from pathlib import Path

from agent_env.config.paths import cache_root
from agent_env.env.envs.computer.utils.android_emulator import (layout, libraries, library_path, sdk_path, signing_tools,
                                                                unpack_deb, unzip)
from agent_env.env.envs.computer.utils.pinned import fetched
from agent_env.providers.sandbox_providers.host_images import SOURCES_LABEL
from tst.util.docker_cli import docker_cli

SDK = "https://dl.google.com/android/repository/"
UBUNTU = "public.ecr.aws/docker/library/ubuntu:24.04@sha256:24737cef17f4e22b1977df7d9a05e77c4e28b7da5b8911f8d8ccda136bf3573c"
UV = "ghcr.io/astral-sh/uv:0.13.1@sha256:4a1f3666816dafadd20ceb71eac9a7d56d7ef30279f7d64048519ab901ada336"
PROTOCOL = Path(__file__).resolve().parents[3] / "packages" / "agentenv-protocol"

#: (url, sha256, where it unpacks under base/sdk).
ZIPS = [
    (f"{SDK}emulator-linux_x64-16970787.zip",
     "a4405349d8a9c52136ab7861e5331dc40e85574bd91cb8889a298a2ff4c52e26", ""),
    (f"{SDK}platform-tools_r37.0.3-linux.zip",
     "214548146cadb2ca3508143d8a1d4be4c59de5bb837253e3ede89ed74cf450d1", ""),
    (f"{SDK}sys-img/google_apis/x86_64-33_r17.zip",
     "0455f853dcaf23e89b44f810e4b6391e8ef356326ec0e6c25b7f3f9de9ff5659", "system-images/android-33/google_apis"),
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
DRIVER_SERVICE = "./driver-up\n"
#: The driver's service: the helper keyboard installed and selected, as prepare-android leaves a composed phone (this
#: disk's Android is Google's own, and each reset starts it afresh), then the driver.
DRIVER_UP = """\
#!/bin/sh
set -e
"$AGENTENV_ADB" install -r -g helper.apk >/dev/null
for _ in $(seq 50); do
    "$AGENTENV_ADB" shell ime list -a -s | tr -d '\\r' | grep -qx dev.agentenv.helper/.HelperIme && break
    sleep 0.2
done
"$AGENTENV_ADB" shell ime enable dev.agentenv.helper/.HelperIme >/dev/null
"$AGENTENV_ADB" shell ime set dev.agentenv.helper/.HelperIme >/dev/null
exec ../../base/python/bin/python3 -m agentenv_protocol.computer.serve driver.py:AndroidDriver
"""
HELPER_APK = Path(__file__).resolve().parents[3] / "src" / "agent_env" / "drivers" / "envs" / "android" / "helper" / \
    "helper.apk"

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

#: The helper APK, committed unsigned, signed with a key made for this image alone, in the amd64 Linux the pinned
#: signing tools run on (``signing_tools``, as prepare-android signs it), whatever this host is: Android installs only
#: signed APKs.
SIGN_HELPER = f"""\
FROM {UBUNTU} AS signed
COPY helper.apk /helper.apk
RUN --mount=from=signing,target=/signing export JAVA_HOME=/signing/java PATH=/signing/java/bin:$PATH \\
    && keytool -genkeypair -storetype PKCS12 -keystore /key -storepass android -alias agentenv -keyalg RSA \\
        -keysize 2048 -validity 10000 -dname CN=agentenv -noprompt \\
    && /signing/build-tools/apksigner sign --ks /key --ks-pass pass:android --out /signed.apk /helper.apk
"""


def android_disk(launcher: str) -> Path:
    """The packed folder, its libraries unpacked with ``launcher``'s dpkg-deb."""
    key = hashlib.sha256(json.dumps([ZIPS, libraries(), AVD_CONFIG, STAND_IN, layout()]).encode()).hexdigest()[:16]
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
            unzip(fetched(url, sha256, sdk_path(sha256), print), sdk / under)
        for url, sha256 in libraries():
            unpack_deb(fetched(url, sha256, library_path(sha256), print), lib, launcher)
        (work / "composed" / "avd").mkdir(parents=True)
        (work / "composed" / "avd" / "config.ini").write_text(AVD_CONFIG)
        beside = work / "composed" / "beside"
        beside.mkdir()
        (beside / "stand-in").write_text(STAND_IN)
        (beside / "stand-in").chmod(0o755)
        (beside / "services").write_text("./stand-in\n")
        (work / "composed" / "layout.json").write_text(json.dumps(layout()))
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
    dockerfile = (f"{PYTHON_BUILD}{SIGN_HELPER}FROM {tag}\nCOPY --from=build /python /disk/base/python\n"
                  "COPY --from=signed /signed.apk /disk/composed/beside/helper.apk\n"
                  "COPY driver.py driver-up services /disk/composed/beside/\n")
    key = hashlib.sha256(json.dumps([dockerfile, DRIVER, DRIVER_SERVICE, DRIVER_UP, requirements, _protocol_digest(),
                                     hashlib.sha256(HELPER_APK.read_bytes()).hexdigest()]).encode())
    with tempfile.TemporaryDirectory() as context:
        (Path(context) / "requirements.txt").write_text(requirements)
        (Path(context) / "driver.py").write_text(DRIVER)
        (Path(context) / "driver-up").write_text(DRIVER_UP)
        (Path(context) / "driver-up").chmod(0o755)
        shutil.copy(HELPER_APK, Path(context) / "helper.apk")
        (Path(context) / "services").write_text(DRIVER_SERVICE)
        return _image(f"agentenv-android-disk:driver-{key.hexdigest()[:16]}", dockerfile, Path(context),
                      "--build-context", f"protocol={PROTOCOL}", "--build-context", f"signing={signing_tools(print)}")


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
        built = docker_cli("build", "--platform", "linux/amd64", "-q", "-t", tag, "--label",
                           f"{SOURCES_LABEL}={tag}", *args, "-f", "-", str(context), input=dockerfile)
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
