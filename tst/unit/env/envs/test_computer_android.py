"""An Android computer: the android-13 artifact as shipped, and the gate's rules for a driver on it."""

import hashlib
import io
import json
import os
import re
import shlex
import subprocess
import sys
import tarfile
import tomllib
import zipfile
from pathlib import Path
from importlib.resources import files
from types import SimpleNamespace

import pytest
from pydantic import ValidationError

from agentenv_protocol.computer import DriverDeclaration
from agentenv_protocol.computer.app import Download

import agent_env
from agent_env.artifact.artifacts.computer import ComputerArtifact, EmulatorSdk
from agent_env.artifact.artifacts.file_artifact_universe import FileArtifactUniverse
from agent_env.env.env import Env
from agent_env.env.envs.computer.driver_env import ComputerDriverEnv
from agent_env.env.envs.computer.env import ComputerEnv
from agent_env.env.envs.computer.utils import android_emulator, composer, gate, pinned
from agent_env.env.envs.computer.utils.composer import Composing
from agent_env.env.envs.computer.utils.install import (APP_INSTALLS, AndroidInstall, AndroidService, Apk,
                                                       folder_problems, installs)
from agent_env.providers.sandbox_providers.sandbox_provider import SandboxProvider

DECLARATION = DriverDeclaration.model_validate({
    "name": "phone", "supports": [{"os": {"type": "android", "display": ["surfaceflinger"]}, "arch": ["amd64"]}],
    "platforms": [{"platform": {"os": "android", "arch": "amd64", "display": "surfaceflinger"}, "provides": [],
                   "tools": ["computer_screenshot"], "features": {}}]})


class FakeKvm(SandboxProvider):
    """A Linux machine with KVM, which boots android/amd64 emulators."""

    @classmethod
    def native_platforms(cls):
        return frozenset({"linux/amd64"})

    def disk_image_platforms(self):
        return frozenset({"linux/amd64", "android/amd64"})


def _android_13(**changes) -> ComputerArtifact:
    raw = tomllib.loads((files("agent_env") / "computers/artifacts/android-13/artifact.toml").read_text())
    raw.pop("type")
    return ComputerArtifact.model_validate({"id": "@local/~/kit/android-13", **raw, **changes})


def _sha256(path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _driver(placement: str) -> SimpleNamespace:
    install = AndroidInstall(services=[AndroidService(name="driver", command="venv/bin/python driver.py")])
    return SimpleNamespace(id="@local/~/kit/phone", declaration=DECLARATION, install={"android": install},
                           placement=placement)


def test_the_shipped_android_13_artifact_is_an_amd64_emulator_and_refuses_arm64():
    base = _android_13()

    assert (base.os.type, base.forms.emulator is not None, base.arch) == ("android", True, ["amd64"])
    with pytest.raises(ValidationError, match="Google's x86_64 system image, amd64 alone"):
        _android_13(arch=["arm64"])


@pytest.mark.parametrize("placement, problems", [
    ("beside", []),
    ("inside", ["driver: @local/~/kit/phone runs inside the computer, and an Android phone can't run it; its driver "
                "runs beside the phone, in the launcher: set placement = \"beside\" in its env.toml"]),
])
def test_an_android_driver_runs_beside_the_phone_and_one_placed_inside_it_is_refused(placement, problems):
    assert gate._platform(_android_13(), _driver(placement)) == problems


@pytest.mark.parametrize("entries, problem", [
    (["classes.dex"], None),
    (["lib/", "lib/arm64-v8a/", "lib/arm64-v8a/libgame.so", "lib/x86_64/libgame.so"], None),
    (["lib/", "lib/arm64-v8a/", "lib/arm64-v8a/libgame.so"], "has native code for arm64-v8a alone"),
    (["lib/x86/libgame.so", "lib/armeabi-v7a/libgame.so"], "has native code for armeabi-v7a, x86 alone"),
], ids=["pure-java", "x86_64-among-others", "arm64-alone", "32-bit-x86-alone"])
def test_an_apk_with_native_code_needs_x86_64_which_the_emulator_runs_alone(tmp_path, entries, problem):
    apk = tmp_path / "app.apk"
    with zipfile.ZipFile(apk, "w") as zipped:
        for entry in entries:
            zipped.writestr(entry, b"")
    install = AndroidInstall(services=[AndroidService(name="driver", command="x")],
                             apks=[Apk(path="app.apk", sha256=_sha256(apk))])

    problems = folder_problems("android", install, {"app.apk": apk})

    assert [problem in found for found in problems] == ([] if problem is None else [True])


def test_an_apk_the_folder_doesnt_hold_that_isnt_what_it_declares_or_isnt_a_zip_is_refused(tmp_path):
    broken, other = tmp_path / "broken.apk", tmp_path / "other.apk"
    broken.write_bytes(b"not a zip")
    other.write_bytes(b"another build")
    install = AndroidInstall(services=[AndroidService(name="driver", command="x")],
                             apks=[Apk(path="gone.apk", sha256="ab" * 32), Apk(path="other.apk", sha256="ab" * 32),
                                   Apk(path="broken.apk", sha256=_sha256(broken))])

    assert folder_problems("android", install, {"broken.apk": broken, "other.apk": other}) == [
        "install.android.apks: 'gone.apk' isn't in this folder",
        f"install.android.apks: 'other.apk' has sha256 {_sha256(other)}, not the {'ab' * 32} it declares",
        "install.android.apks: 'broken.apk' isn't an APK: it's no zip"]


def test_an_app_install_for_android_is_refused_as_unsupported_rather_than_crashed_on():
    assert installs({"android": {"services": []}}, APP_INSTALLS) == (
        {}, ["install.android: this layer can't install on android yet"])


class FakeNoKvm(FakeKvm):
    """A machine without KVM, such as a Mac, which boots no Android emulator."""

    def disk_image_platforms(self):
        return frozenset({"linux/amd64"})


def _composed(tmp_path, monkeypatch, provider: SandboxProvider, held: dict[str, str] | None = None,
              driver_code: str = "class Phone: ...\n", downloads: list[Download] | None = None,
              python: str | None = None, resolved: list[Path] | None = None) -> tuple[Env, list[str]]:
    """The env of the shipped android-13 and a phone driver of ``driver_code``, its amd64 emulator composed on
    ``provider``, with an image store holding ``held``'s images by key, and its venv's wheels resolved without docker,
    each resolve's folder of requirements added to ``resolved``; and the keys it looked up."""
    looked_up: list[str] = []

    def resolve_wheels(folder, requirements, protocol, python_folder, launcher, wheels):
        (resolved if resolved is not None else []).append(folder)
        wheels.mkdir(parents=True)
        (wheels / "phone_deps-1.0-py3-none-any.whl").write_bytes(b"wheel")

    monkeypatch.setattr(android_emulator, "resolve_wheels", resolve_wheels)
    monkeypatch.setattr(android_emulator, "unpack_python", lambda tarball, into: into)
    monkeypatch.setattr(composer, "pinned_fetched", lambda url, sha256, path, say: path)
    monkeypatch.setattr(composer, "launcher", lambda: "launcher")

    def stored(env, key):
        looked_up.append(key)
        return None, None, (held or {}).get(key)

    monkeypatch.setattr(composer, "_stored", stored)
    (tmp_path / "driver.py").write_text(driver_code)
    for name in ("one.txt", "two.txt"):
        (tmp_path / name).write_text(f"# {name}\n")
    bundle = FileArtifactUniverse.put_bundled("@local/~/kit/phone__files", files={
        name: tmp_path / name for name in ("driver.py", "one.txt", "two.txt")})
    install = AndroidInstall(services=[AndroidService(name="driver", command="venv/bin/python driver.py")],
                             downloads=downloads, python=python)
    put = ComputerDriverEnv.put(id="@local/~/kit/phone", module="driver.py:Phone", files=bundle, port=18765,
                                install={"android": install}, placement="beside", declaration=DECLARATION)
    base = ComputerArtifact.put(**_android_13().model_dump(exclude_none=True))
    env = ComputerEnv.put(id="@local/~/kit/phone-env", computer=base, driver=Env.get(put.id, put.version),
                          environment_name="phone", composing=Composing(sandbox_provider=provider))
    return Env.get(env.id, env.version), looked_up


def test_an_emulator_its_store_holds_is_reused_on_a_machine_without_kvm(local_stores, cli_routing, tmp_path,
                                                                         monkeypatch):
    _, (key,) = _composed(tmp_path, monkeypatch, FakeNoKvm())

    # Found by what its venv is resolved from, so a machine that couldn't resolve it still finds it.
    resolved: list[Path] = []
    env, _ = _composed(tmp_path, monkeypatch, FakeNoKvm(), held={key: f"registry.example/phone@{key}"},
                       resolved=resolved)
    assert resolved == []

    result = env.metadata["composed"]["emulator"]["amd64"]
    assert (result["status"], result["reused"], result["image"]) == ("unverified", True, f"registry.example/phone@{key}")
    assert env.metadata["computer"]["emulators"] == {"amd64": result["image"]}
    assert env.computer_artifact().forms.emulator == env.computer.forms.emulator


def test_an_emulator_no_store_holds_is_refused_on_a_machine_without_kvm_saying_where_to_compose_it(
        local_stores, cli_routing, tmp_path, monkeypatch):
    env, _ = _composed(tmp_path, monkeypatch, FakeNoKvm())

    result = env.metadata["composed"]["emulator"]["amd64"]
    assert result["status"] == "failed"
    assert "compose it on a Linux machine with KVM" in result["reason"]


def test_an_emulators_key_is_the_same_for_the_same_inputs_and_new_when_its_driver_changes(
        local_stores, cli_routing, tmp_path, monkeypatch):
    _, first = _composed(tmp_path, monkeypatch, FakeNoKvm())
    _, again = _composed(tmp_path, monkeypatch, FakeNoKvm())
    _, changed = _composed(tmp_path, monkeypatch, FakeNoKvm(), driver_code="class Phone:\n    tapped = True\n")
    _, downloading = _composed(tmp_path, monkeypatch, FakeNoKvm(), downloads=[
        Download(url="https://example.com/tool", sha256="ab" * 32, to="bin/tool")])

    _, one = _composed(tmp_path, monkeypatch, FakeNoKvm(), python="one.txt")
    _, two = _composed(tmp_path, monkeypatch, FakeNoKvm(), python="two.txt")

    assert first == again != changed
    assert len({*first, *changed, *downloading, *one, *two}) == 5


def test_an_emulators_venv_is_resolved_once_for_the_same_inputs_and_again_when_they_change(
        local_stores, cli_routing, tmp_path, monkeypatch):
    resolved: list[Path] = []
    env, _ = _composed(tmp_path, monkeypatch, FakeNoKvm(), resolved=resolved)
    quiet = SimpleNamespace(at=lambda *args: None, say=lambda line: None)
    folder = tmp_path / "layer"
    folder.mkdir()

    def lock(requirements: str) -> None:
        (folder / "requirements.txt").write_text(requirements)
        inputs = composer._android_inputs(folder, "requirements.txt", None, "sha256:base", "amd64")
        composer._android_lock(env, inputs, folder, "requirements.txt", None, "amd64", "emulator/amd64", quiet)

    lock("adbutils==2.8.0\n")
    lock("adbutils==2.8.0\n")
    assert len(resolved) == 1
    lock("adbutils==2.9.0\n")
    assert len(resolved) == 2


def test_a_drivers_downloads_are_fetched_by_sha256_and_put_at_their_place_in_its_folder(monkeypatch, tmp_path):
    fetched = []

    def fetching(url, sha256, path, say):
        fetched.append((url, sha256))
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(url.encode())
        return path

    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "cache"))
    monkeypatch.setattr(android_emulator, "fetched", fetching)
    downloads = [Download(url="https://example.com/tool", sha256="ab" * 32, to="bin/tool"),
                 Download(url="https://example.com/model", sha256="cd" * 32, to="model.bin")]

    android_emulator.downloaded(tmp_path / "layer", downloads, lambda line: None)

    assert fetched == [("https://example.com/tool", "ab" * 32), ("https://example.com/model", "cd" * 32)]
    assert (tmp_path / "layer" / "bin" / "tool").read_bytes() == b"https://example.com/tool"
    assert (tmp_path / "layer" / "model.bin").read_bytes() == b"https://example.com/model"


def test_the_sdk_packages_are_fetched_into_the_cache_by_name_once(monkeypatch, tmp_path):
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path))
    bodies = {f"https://dl.google.com/android/repository/{name}.zip": name.encode()
              for name in ("emulator", "system_image", "platform_tools")}
    fetched = []

    def urlopen(url, timeout):
        fetched.append(url)
        return io.BytesIO(bodies[url])

    monkeypatch.setattr(pinned.urllib.request, "urlopen", urlopen)
    pins = EmulatorSdk.model_validate({url.rsplit("/", 1)[1][:-4]: {"url": url, "sha256": hashlib.sha256(body).hexdigest()}
                                       for url, body in bodies.items()})

    paths = android_emulator.sdk(pins, lambda line: None)
    android_emulator.sdk(pins, lambda line: None)

    assert {name: path.read_bytes() for name, path in paths.items()} == {
        "emulator": b"emulator", "system_image": b"system_image", "platform_tools": b"platform_tools"}
    assert all(path.is_relative_to(tmp_path) and path.parent.parts[-2:] == ("android", "sdk")
               for path in paths.values())
    assert sorted(fetched) == sorted(bodies)


def test_the_signing_tools_are_laid_out_once_by_their_pins_with_apksigner_executable(monkeypatch, tmp_path):
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "cache"))
    build_tools, java = io.BytesIO(), io.BytesIO()
    with zipfile.ZipFile(build_tools, "w") as archive:
        info = zipfile.ZipInfo("android-37.0/apksigner")
        info.external_attr = 0o100755 << 16
        archive.writestr(info, "#!/bin/sh\n")
    with tarfile.open(fileobj=java, mode="w:gz") as archive:
        info = tarfile.TarInfo("jdk-17.0.13+11-jre/bin/keytool")
        info.size, info.mode = 3, 0o755
        archive.addfile(info, io.BytesIO(b"key"))
    bodies = {"https://example.test/build-tools.zip": build_tools.getvalue(),
              "https://example.test/jre.tar.gz": java.getvalue()}
    (tmp_path / "signing.toml").write_text("".join(
        f'[{name}]\nurl = "{url}"\nsha256 = "{hashlib.sha256(body).hexdigest()}"\n'
        for name, (url, body) in zip(("build_tools", "java"), bodies.items())))
    monkeypatch.setattr(android_emulator, "SIGNING", tmp_path / "signing.toml")
    fetched = []
    monkeypatch.setattr(pinned.urllib.request, "urlopen",
                        lambda url, timeout: fetched.append(url) or io.BytesIO(bodies[url]))

    folder = android_emulator.signing_tools(lambda line: None)

    assert android_emulator.signing_tools(lambda line: None) == folder
    assert sorted(fetched) == sorted(bodies)
    assert sorted(path.name for path in folder.iterdir()) == ["build-tools", "java"]
    assert os.access(folder / "build-tools" / "apksigner", os.X_OK)
    assert (folder / "java" / "bin" / "keytool").read_bytes() == b"key"


SDK = "https://dl.google.com/android/repository"


def _zip(path, files: dict[str, int]):
    """A zip at ``path`` holding each of ``files``, a name and its unix mode, as Google's SDK archives record them."""
    with zipfile.ZipFile(path, "w") as zipped:
        for name, mode in files.items():
            info = zipfile.ZipInfo(name)
            info.external_attr = (0o100000 | mode) << 16
            zipped.writestr(info, name)
    return path


def _with_link(path, name: str, target: str):
    """A zip at ``path`` holding one symlink, ``name`` to ``target``, as zip records one."""
    with zipfile.ZipFile(path, "w") as zipped:
        info = zipfile.ZipInfo(name)
        info.external_attr = (0o120777) << 16
        zipped.writestr(info, target)
    return path


def test_a_symlink_is_unpacked_as_one_and_one_pointing_outside_what_it_unpacks_is_refused(tmp_path):
    android_emulator.unzip(_with_link(tmp_path / "in.zip", "lib/libfoo.so", "libfoo.so.1"), tmp_path / "in")
    assert (tmp_path / "in" / "lib" / "libfoo.so").readlink() == Path("libfoo.so.1")

    with pytest.raises(ValueError, match=r"out.zip: lib/evil links to '../../etc/passwd', outside what it unpacks"):
        android_emulator.unzip(_with_link(tmp_path / "out.zip", "lib/evil", "../../etc/passwd"), tmp_path / "out")


def test_the_recipe_pins_each_library_the_emulator_opens_and_the_drivers_cpython_by_sha256():
    pins = android_emulator.libraries()
    python_url, python_sha256 = android_emulator.python()

    assert len(pins) == 6 and all(url.startswith("https://snapshot.ubuntu.com/") and url.endswith("_amd64.deb")
                                  and len(sha256) == 64 for url, sha256 in pins)
    assert "x86_64-unknown-linux-gnu-install_only" in python_url and len(python_sha256) == 64


def _tarball(path, members: dict[str, int]):
    """A tar.gz at ``path`` holding each of ``members``, a name and its mode."""
    with tarfile.open(path, "w:gz") as tar:
        for name, mode in members.items():
            info = tarfile.TarInfo(name)
            info.mode, info.size = mode, len(name)
            tar.addfile(info, io.BytesIO(name.encode()))
    return path


def test_cpython_is_unpacked_with_its_programs_executable_and_a_member_outside_its_folder_refused(tmp_path):
    python = android_emulator.unpack_python(
        _tarball(tmp_path / "py.tar.gz", {"python/bin/python3": 0o755, "python/lib/os.py": 0o644}), tmp_path / "base")

    assert python == tmp_path / "base" / "python"
    assert oct((python / "bin" / "python3").stat().st_mode & 0o777) == "0o755"
    with pytest.raises(tarfile.OutsideDestinationError):
        android_emulator.unpack_python(_tarball(tmp_path / "evil.tar.gz", {"../escaped": 0o644}), tmp_path / "safe")
    assert not (tmp_path / "escaped").exists()


def test_the_sdk_is_laid_out_where_the_emulator_looks_its_programs_still_executable(tmp_path):
    packages = {"emulator": _zip(tmp_path / "e.zip", {"emulator/emulator": 0o755, "emulator/NOTICE": 0o644}),
                "platform_tools": _zip(tmp_path / "p.zip", {"platform-tools/adb": 0o755}),
                "system_image": _zip(tmp_path / "s.zip", {"x86_64/system.img": 0o644})}

    root = android_emulator.laid_out(packages, f"{SDK}/sys-img/google_apis/x86_64-33_r17.zip", 33, tmp_path / "sdk")

    assert {path.relative_to(root).as_posix(): oct(path.stat().st_mode & 0o777)
            for path in root.rglob("*") if path.is_file()} == {
        "emulator/emulator": "0o755", "emulator/NOTICE": "0o644", "platform-tools/adb": "0o755",
        "system-images/android-33/google_apis/x86_64/system.img": "0o644"}


def _manifest(*listed: tuple[str, str]) -> bytes:
    """A repository XML listing each archive of ``listed`` in its channel: ``(file name, channel id)``."""
    packages = "".join(f'<remotePackage path="p{i}"><channelRef ref="{ref}"/><archives><archive><complete>'
                       f'<url>{name}</url></complete></archive></archives></remotePackage>'
                       for i, (name, ref) in enumerate(listed))
    return (f'<sdk:repository xmlns:sdk="http://schemas.android.com/repository/android/common/02">'
            f'<channel id="channel-0">stable</channel><channel id="channel-1">beta</channel>{packages}'
            f'</sdk:repository>').encode()


def test_the_channel_a_manifest_lists_an_archive_in_is_read_by_its_file_name():
    manifest = _manifest(("emulator-1.zip", "channel-0"), ("emulator-2.zip", "channel-1"))

    assert [android_emulator.channel(manifest, name) for name in ("emulator-1.zip", "emulator-2.zip", "gone.zip")] == [
        "stable", "beta", None]


def test_a_system_images_manifest_is_its_own_beside_it_and_the_rest_are_the_repositorys():
    assert android_emulator.manifest_url(f"{SDK}/sys-img/google_apis/x86_64-33_r17.zip") == (
        f"{SDK}/sys-img/google_apis/sys-img2-3.xml")
    assert android_emulator.manifest_url(f"{SDK}/emulator-linux_x64-1.zip") == f"{SDK}/repository2-3.xml"


@pytest.mark.parametrize("emulator_channel, refused", [("channel-0", None), ("channel-1", "beta channel, not stable")],
                         ids=["stable", "beta"])
def test_a_pin_google_lists_in_a_channel_but_stable_is_refused_and_one_it_no_longer_lists_passes_with_a_note(
        monkeypatch, emulator_channel, refused):
    manifests = {f"{SDK}/repository2-3.xml": _manifest(("emulator.zip", emulator_channel), ("tools.zip", "channel-0")),
                 f"{SDK}/sys-img/google_apis/sys-img2-3.xml": _manifest()}
    opened, said = [], []

    def urlopen(url, timeout):
        opened.append(url)
        return io.BytesIO(manifests[url])

    monkeypatch.setattr(android_emulator.urllib.request, "urlopen", urlopen)
    pins = EmulatorSdk.model_validate({
        "emulator": {"url": f"{SDK}/emulator.zip", "sha256": "a" * 64},
        "system_image": {"url": f"{SDK}/sys-img/google_apis/image.zip", "sha256": "b" * 64},
        "platform_tools": {"url": f"{SDK}/tools.zip", "sha256": "c" * 64}})

    if refused:
        with pytest.raises(ValueError, match=f"forms.emulator.sdk.emulator: emulator.zip is in Google's {refused}"):
            android_emulator.check_stable(pins, said.append)
        return
    android_emulator.check_stable(pins, said.append)

    assert said == [f"android: {SDK}/sys-img/google_apis/sys-img2-3.xml no longer lists image.zip; its sha256 pins it"]
    assert sorted(opened) == sorted(manifests)


def test_a_layers_venv_python_runs_bases_cpython_with_its_packages_wherever_the_launcher_unpacks_them(tmp_path):
    staged = tmp_path / "staged"
    staged.mkdir()
    (staged / "driver.py").write_text("")
    composed = android_emulator.composed_layer(tmp_path / "ro", "config", {"driver-phone": (staged, ["x"])})
    (composed / "beside" / "driver-phone" / "venv" / "lib").mkdir()
    (composed / "beside" / "driver-phone" / "venv" / "lib" / "packaged.py").write_text("WHERE = 'venv/lib'\n")
    (tmp_path / "ro" / "base" / "python" / "bin").mkdir(parents=True)
    (tmp_path / "ro" / "base" / "sdk").mkdir()
    (tmp_path / "ro" / "base" / "python" / "bin" / "python3").symlink_to(sys.executable)
    moved = tmp_path / "elsewhere"
    (tmp_path / "ro").rename(moved)

    ran = subprocess.run(["venv/bin/python", "-c", "import packaged; print(packaged.WHERE)"],
                         cwd=moved / "composed" / "beside" / "driver-phone", capture_output=True, text=True,
                         env={"ANDROID_SDK_ROOT": str(moved / "base" / "sdk"), "PATH": os.environ["PATH"]})

    assert (ran.returncode, ran.stdout, ran.stderr) == (0, "venv/lib\n", "")


def test_the_composed_layer_holds_the_avd_and_each_layer_beside_run_from_its_own_folder(tmp_path):
    staged = tmp_path / "staged"
    staged.mkdir()
    (staged / "driver.py").write_text("class Phone: ...\n")
    config = android_emulator.avd_config("pixel_6", 33, "google_apis", "1080x2400", 420)

    composed = android_emulator.composed_layer(tmp_path / "disk", config, {
        "driver-phone": (staged, ["venv/bin/python -m agentenv_protocol.computer.serve driver.py:Phone"])})

    assert {"hw.lcd.width=1080", "hw.lcd.height=2400", "hw.lcd.density=420", "hw.device.name=pixel_6",
            "image.sysdir.1=system-images/android-33/google_apis/x86_64/"} <= set(config.splitlines())
    assert (composed / "avd" / "config.ini").read_text() == config
    assert (composed / "beside" / "services").read_text() == (
        "env -C driver-phone venv/bin/python -m agentenv_protocol.computer.serve driver.py:Phone\n")
    assert (composed / "beside" / "driver-phone" / "driver.py").read_text() == "class Phone: ...\n"
    assert (tmp_path / "disk" / "guest").read_text() == "android"
    assert json.loads((composed / "layout.json").read_text())["version"] == android_emulator.LAYOUT_VERSION


def test_the_device_is_readied_with_its_build_settings_and_its_apks_in_their_order(monkeypatch, tmp_path):
    runs = []
    monkeypatch.setattr(android_emulator.subprocess, "run", lambda args, **kwargs: runs.append(args))
    real_stat = os.stat
    monkeypatch.setattr(android_emulator.os, "stat", lambda path, **kwargs: SimpleNamespace(st_gid=108)
                        if path == "/dev/kvm" else real_stat(path, **kwargs))
    apks = []
    for name in ("keyboard.apk", "app.apk"):
        (tmp_path / name).write_bytes(name.encode())
        apks.append(tmp_path / name)

    android_emulator.prepared(tmp_path / "avd", tmp_path / "base", apks, tmp_path / "staged", "launcher:1",
                              signing=tmp_path / "signing", gpu="swiftshader_indirect", cpus=4, memory_mb=4096,
                              animations=False, locale="fr-FR", snapshot="clean")

    (args,) = runs
    assert f"{tmp_path / 'signing'}:/signing:ro" in args
    variables = dict(args[i + 1].split("=", 1) for i, arg in enumerate(args) if arg == "-e")
    assert variables == {"GPU": "swiftshader_indirect", "CPUS": "4", "MEMORY_MB": "4096", "ANIMATIONS": "false",
                         "LOCALE": "fr-FR", "SNAPSHOT": "clean"}
    assert ["--device", "/dev/kvm"] == args[args.index("--device"):args.index("--device") + 2]
    assert sorted(path.read_bytes() for path in (tmp_path / "staged").iterdir()) == [b"app.apk", b"keyboard.apk"]
    assert sorted(path.name for path in (tmp_path / "staged").iterdir()) == ["000-keyboard.apk", "001-app.apk"]


LAUNCH_ANDROID = Path(agent_env.__file__).parent / "computers" / "disk" / "linux" / "launcher" / "launch-android"


def _launched(folder: Path, state: Path) -> subprocess.CompletedProcess:
    """launch-android sourced as launch sources it, for the guest whose disk is in ``folder``, on a machine whose KVM
    check passes, whatever this one has: ``[`` answers its ``-w /dev/kvm`` true and the rest as bash's builtin does."""
    script = ('[() { builtin [ "$*" = "! -w /dev/kvm ]" ] && return 1; builtin [ "$@"; }\n'
              f'disk={folder}/disk state={state}\n'
              f'source {LAUNCH_ANDROID}\n')
    return subprocess.run(["bash", "-c", script], capture_output=True, text=True, timeout=30)


def test_the_launcher_refuses_an_image_of_another_layout_naming_the_one_it_boots(tmp_path):
    folder = tmp_path / "guest"
    (folder / "base").mkdir(parents=True)
    (folder / "composed").mkdir()
    (folder / "composed" / "layout.json").write_text(json.dumps({"version": android_emulator.LAYOUT_VERSION + 1}))

    ran = _launched(folder, tmp_path / "run")

    assert ran.returncode == 2
    assert f"this launcher boots v{android_emulator.LAYOUT_VERSION}:" in ran.stderr


def _start_device(tmp_path: Path, log: str, boots_after_s: int) -> subprocess.CompletedProcess:
    """launch-android's ``start_device snapshot 1``, its cold time 10 s, on a stand-in emulator that writes ``log`` and
    whose Android finishes booting ``boots_after_s`` seconds after it starts; the emulator's port taken as listening."""
    source = LAUNCH_ANDROID.read_text()
    functions = "".join(re.search(rf"^{name}\(\) {{\n.*?^}}\n", source, re.M | re.S)[0]
                        for name in ("booted", "start_device", "cold_booting"))
    functions = re.sub(r"\(exec 3<>\S+\) 2>/dev/null", "true", functions)
    (tmp_path / "sdk" / "emulator").mkdir(parents=True)
    emulator = tmp_path / "sdk" / "emulator" / "emulator"
    emulator.write_text(f"#!/bin/sh\nprintf '%s\\n' {shlex.quote(log)}\n"
                        f"sleep {boots_after_s}; touch {tmp_path}/booted; exec sleep 60\n")
    emulator.chmod(0o755)
    adb = tmp_path / "adb"
    adb.write_text(f'#!/bin/sh\ncase "$*" in\n'
                   f'  *boot_completed*) [ -e {tmp_path}/booted ] && echo 1;;\n  *bootanim*) echo stopped;;\nesac\n')
    adb.chmod(0o755)
    for folder in ("run", "control"):
        (tmp_path / folder).mkdir()
    script = (f"sdk={tmp_path}/sdk adb={adb} run={tmp_path}/run control={tmp_path}/control serial=emulator-5554\n"
              "as=() cpus=1 memory=1024 snapshot=clean cold_wait_s=10\n"
              f"{functions}start_device snapshot 1; status=$?\n"
              'kill "$(cat "$control/qemu.pid")" 2>/dev/null; exit "$status"\n')
    return subprocess.run(["bash", "-c", script], capture_output=True, text=True, timeout=30)


@pytest.mark.parametrize("log, status", [
    ("INFO | The emulator is performing a cold boot because the saved state could not be loaded. Reason: x", 0),
    ("INFO | Loading snapshot 'clean'", 2)])
def test_a_snapshot_boot_the_emulator_turned_cold_is_given_the_cold_time_and_one_still_loading_is_not(
        tmp_path, log, status):
    assert _start_device(tmp_path, log, boots_after_s=3).returncode == status


PREPARE_ANDROID = Path(agent_env.__file__).parent / "computers" / "emulator" / "prepare-android"


@pytest.mark.parametrize("new_pid_after, services_after, back", [(3, 6, True), (3, 10**6, False), (10**6, 0, False)])
def test_the_framework_counts_as_restarted_only_under_a_new_system_server_whose_services_answer(
        tmp_path, new_pid_after, services_after, back):
    """``restarted`` after a zygote restart, which leaves sys.boot_completed at 1, under prepare-android's shell flags:
    system_server is gone for the first two adb calls (pidof fails), then runs under its old pid until
    ``new_pid_after`` calls, then a new one; the package and activity services answer after ``services_after``."""
    source = PREPARE_ANDROID.read_text()
    restarted = re.search(r"^restarted\(\) {\n.*?^}\n", source, re.M | re.S)[0]
    adb = tmp_path / "adb"
    adb.write_text(f'#!/bin/sh\nn=$(($(cat {tmp_path}/calls 2>/dev/null || echo 0) + 1)); echo $n > {tmp_path}/calls\n'
                   'case "$*" in\n'
                   f'  *pidof*) [ $n -le 2 ] && exit 1; [ $n -gt {new_pid_after} ] && echo 200 || echo 100;;\n'
                   f'  *"service check"*) [ $n -gt {services_after} ] && echo "Service ${{5}}: found" || '
                   'echo "Service ${5}: not found";;\nesac\n')
    adb.chmod(0o755)
    script = (f"set -euo pipefail\nadb={adb} serial=emulator-5554 boot_wait_s=1\nsleep 60 >/dev/null 2>&1 & emulator=$!\n"
              f"trap 'kill $emulator' EXIT\n{restarted}restarted 100\n")
    ran = subprocess.run(["bash", "-c", script], capture_output=True, text=True, timeout=30)
    assert (ran.returncode == 0) == back
    if not back:
        assert "didn't come back within 1 s of its restart" in ran.stderr


def test_the_android_drivers_helper_pin_is_the_built_helpers_sha256():
    """build.sh --write records the helper's sha256 in apks.sha256 and the pin in the driver's env.toml: a rebuild that
    moved one and not the other would pass its own check and fail the driver's."""
    root = Path(agent_env.__file__).parents[2]
    driver = root / "src" / "agent_env" / "drivers" / "envs" / "android"
    [pin] = [apk for apk in tomllib.loads((driver / "env.toml").read_text())["install"]["android"]["apks"]
             if apk["path"] == "helper/helper.apk"]
    recorded = dict(line.split()[::-1] for line in (root / "scripts" / "android" / "apks.sha256").read_text().splitlines())
    built = hashlib.sha256((driver / "helper" / "helper.apk").read_bytes()).hexdigest()
    assert pin["sha256"] == recorded["src/agent_env/drivers/envs/android/helper/helper.apk"] == built
