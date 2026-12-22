"""The shipped android driver env: its folder is written as a driver that runs beside the device, declares Android on
SurfaceFlinger and amd64, as the android-13 computer is, and installs as an Android layer."""
from __future__ import annotations

import json
import shutil
from pathlib import Path

import pytest

import agent_env
from agent_env.bundle.materialize import materialize
from agent_env.env import Env
from agent_env.env.envs.computer.driver_env import ComputerDriverEnv
from agent_env.env.envs.computer.utils.install import AndroidInstall
from tst.unit.bundle._support import layout, plan_of

FOLDER = Path(agent_env.__file__).parent / "drivers" / "envs" / "android"


@pytest.fixture
def bundle_dir(tmp_path, monkeypatch, local_stores, cli_routing):
    monkeypatch.setenv("HOME", str(tmp_path))
    root = tmp_path / "phones"
    layout(root, {"tasks/t.json": json.dumps([{"id": "agent", "type": "deploy_agent", "env_ids": ["android"]}])})
    # The whole folder, as the bundle ships it: its APKs, in their own folder, are binary.
    shutil.copytree(FOLDER, root / "envs" / "android", ignore=shutil.ignore_patterns("__pycache__"))
    return root


def test_the_android_driver_runs_beside_the_device_and_declares_what_android_13_is(bundle_dir):
    materialize(plan_of(bundle_dir))
    env = Env.get("@local/~/phones/android")

    assert isinstance(env, ComputerDriverEnv) and env.placement == "beside"
    assert env.declaration.name == "android" and env.declaration.supports == [
        {"os": {"type": "android", "display": ["surfaceflinger"]}, "arch": ["amd64"]}]
    assert isinstance(env.install["android"], AndroidInstall)
