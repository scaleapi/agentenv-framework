"""An Android computer: the android-13 artifact as shipped, and the gate's rules for a driver on it."""

import hashlib
import tomllib
import zipfile
from importlib.resources import files
from types import SimpleNamespace

import pytest
from pydantic import ValidationError

from agentenv_protocol.computer import DriverDeclaration

from agent_env.artifact.artifacts.computer import ComputerArtifact
from agent_env.artifact.artifacts.file_artifact_universe import FileArtifactUniverse
from agent_env.env.env import Env
from agent_env.env.envs.computer.driver_env import ComputerDriverEnv
from agent_env.env.envs.computer.env import ComputerEnv
from agent_env.env.envs.computer.utils import gate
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


def test_an_emulator_build_fails_at_once_saying_its_unsupported_rather_than_staying_building(
        local_stores, cli_routing, tmp_path):
    (tmp_path / "driver.py").write_text("class Phone: ...\n")
    bundle = FileArtifactUniverse.put_bundled("@local/~/kit/phone__files", files={"driver.py": tmp_path / "driver.py"})
    install = AndroidInstall(services=[AndroidService(name="driver", command="venv/bin/python driver.py")])
    put = ComputerDriverEnv.put(id="@local/~/kit/phone", module="driver.py:Phone", files=bundle, port=18765,
                                install={"android": install}, placement="beside", declaration=DECLARATION)
    base = ComputerArtifact.put(**_android_13().model_dump(exclude_none=True))
    env = ComputerEnv.put(id="@local/~/kit/phone-env", computer=base, driver=Env.get(put.id, put.version),
                          environment_name="phone", composing=Composing(sandbox_provider=FakeKvm()))

    result = Env.get(env.id, env.version).metadata["composed"]["emulator"]["amd64"]

    assert (result["status"], result["reason"]) == ("failed", "composing an Android emulator isn't supported yet")
