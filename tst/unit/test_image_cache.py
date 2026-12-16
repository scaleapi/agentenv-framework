"""tst/util/image_cache.py: each build of a test image has a local tag of its own, so parallel workers building the
same tag can't move or drop it under one another between the build and the push."""
import subprocess
import types

import pytest

from agent_env.store.base import ObjectAlreadyExistsError
from tst.util import image_cache


@pytest.fixture
def docker(monkeypatch, tmp_path):
    """The docker commands build_or_reuse runs and the image names it puts, with no artifact stored yet."""
    commands, puts = [], []
    monkeypatch.setattr(subprocess, "run", lambda cmd, **kw: commands.append(cmd) or types.SimpleNamespace(
        returncode=0, stdout="", stderr=""))
    monkeypatch.setattr(image_cache, "_try_get", lambda artifact_id: None)
    (tmp_path / "Dockerfile").write_text("FROM scratch\n")
    return commands, puts, tmp_path


def build(context, artifact_id="echo"):
    return image_cache.build_or_reuse(artifact_id=artifact_id, description="d", dockerfile=context / "Dockerfile",
                                      context=context, tag="agentenv-echo-agent")


def test_two_builds_of_one_tag_use_local_tags_of_their_own_and_remove_them(docker, monkeypatch):
    commands, puts, context = docker
    monkeypatch.setattr(image_cache.DockerImageArtifact, "put",
                        classmethod(lambda cls, **kw: puts.append(kw["image_name"]) or kw["id"]))

    build(context), build(context)

    built = [cmd[cmd.index("-t") + 1] for cmd in commands if cmd[:2] == ["docker", "build"]]
    removed = [cmd[-1] for cmd in commands if cmd[:3] == ["docker", "image", "rm"]]
    assert len(set(built)) == 2 and all(tag.startswith("agentenv-echo-agent:") for tag in built)
    assert puts == built == removed


def test_a_build_a_concurrent_run_beat_to_the_store_still_removes_its_local_tag(docker, monkeypatch):
    commands, _, context = docker

    def lost(cls, **kw):
        raise ObjectAlreadyExistsError("taken")

    monkeypatch.setattr(image_cache.DockerImageArtifact, "put", classmethod(lost))
    monkeypatch.setattr(image_cache, "_adopt_concurrent_build", lambda artifact_id: f"adopted {artifact_id}")

    assert build(context).startswith("adopted echo-")
    built = [cmd[cmd.index("-t") + 1] for cmd in commands if cmd[:2] == ["docker", "build"]]
    assert [cmd[-1] for cmd in commands if cmd[:3] == ["docker", "image", "rm"]] == built
