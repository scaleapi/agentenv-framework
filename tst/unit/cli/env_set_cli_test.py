"""CLI attachment pins existing artifacts and changes only the env's metadata."""

import pytest
from click.testing import CliRunner

from agent_env.artifact import CliArtifact, DockerImageArtifact
from agent_env.artifact.store import get_artifact_store
from agent_env.cli import cli
from agent_env.env import Env, MCPServerEnv, MultiEnv
from agent_env.store.routing import namespace_routing


@pytest.fixture
def saved(local_stores, tmp_path):
    image = get_artifact_store().put_document(DockerImageArtifact(id="image", description="server",
                                                                 image_name="registry.example/server:1"))
    server = MCPServerEnv.put(id="server", docker_image_artifact=image, environment_name="hello", metadata={"keep": "value"})
    multi = MultiEnv.put(id="suite", mcp_server_envs=[server], metadata={"keep": "value"})
    (tmp_path / "hello").write_text("#!/bin/sh\n")
    first = CliArtifact.put("hello-cli", command_name="hello", entrypoint="hello", cli_dir=tmp_path)
    second = CliArtifact.put("hello-cli", command_name="hello", entrypoint="hello", cli_dir=tmp_path)
    other = CliArtifact.put("other-cli", command_name="other", entrypoint="hello", cli_dir=tmp_path)
    return server, multi, first, second, other


def _run(group, env_id, *refs):
    args = ["env", group, "set-cli", "--id", env_id]
    for ref in refs:
        args += ["--cli-artifact", ref]
    return CliRunner().invoke(cli, args, catch_exceptions=False)


@pytest.mark.parametrize("pinned", [False, True])
def test_mcp_server_set_cli_pins_the_existing_artifact_and_preserves_metadata(saved, pinned):
    server, _, first, second, _ = saved
    selected = first if pinned else second
    ref = f"{first.id}@{first.version}" if pinned else first.id
    result = _run("mcp-server", server.id, ref)

    assert result.exit_code == 0, result.output
    restored = Env.get(server.id)
    assert restored.version == server.version
    assert restored.metadata["keep"] == "value"
    assert restored.metadata["cli_artifact"] == {"id": selected.id, "version": selected.version}
    assert restored.docker_image_artifact.id == server.docker_image_artifact.id


def test_multi_set_cli_replaces_its_list_with_all_resolved_versions(saved):
    _, multi, first, _, other = saved
    multi.update_metadata({**multi.metadata, "cli_artifacts": [{"id": "old", "version": 1}]})
    result = _run("multi", multi.id, f"{first.id}@{first.version}", other.id)

    assert result.exit_code == 0, result.output
    restored = Env.get(multi.id)
    assert restored.version == multi.version
    assert restored.metadata["keep"] == "value"
    assert restored.metadata["cli_artifacts"] == [
        {"id": first.id, "version": first.version}, {"id": other.id, "version": other.version}]
    assert [env.id for env in restored.mcp_server_envs] == ["server"]
    assert _run("multi", multi.id, f"{other.id}@{other.version}").exit_code == 0
    assert Env.get(multi.id).metadata["cli_artifacts"] == [{"id": other.id, "version": other.version}]


@pytest.mark.parametrize("pinned", [False, True])
def test_set_cli_accepts_namespaced_artifact_ids(local_stores, tmp_path, pinned):
    (tmp_path / "hello").write_text("#!/bin/sh\n")
    with namespace_routing():
        artifact = CliArtifact.put("@local/tools/hello", command_name="hello", entrypoint="hello", cli_dir=tmp_path)
        env = MultiEnv.put(id="@local/tools/suite", mcp_server_envs=[])
    ref = f"{artifact.id}@{artifact.version}" if pinned else artifact.id

    result = _run("multi", env.id, ref)

    assert result.exit_code == 0, result.output
    with namespace_routing():
        assert Env.get(env.id).metadata["cli_artifacts"] == [{"id": artifact.id, "version": artifact.version}]


@pytest.mark.parametrize("group, env_id", [("mcp-server", "server"), ("multi", "suite")])
@pytest.mark.parametrize("ref", ["missing", "hello-cli@99", "image", "hello-cli@", "hello-cli@0", "hello-cli@-1",
                               "hello-cli@abc", "hello-cli@1.5", "hello-cli@1@2", ""])
def test_set_cli_refuses_bad_or_missing_artifacts_without_updating_the_env(saved, group, env_id, ref):
    before = Env.get(env_id).metadata.copy()
    result = _run(group, env_id, ref)

    assert result.exit_code != 0
    assert Env.get(env_id).metadata == before


def test_multi_set_cli_resolves_every_artifact_before_writing(saved):
    _, multi, first, _, _ = saved
    result = _run("multi", multi.id, first.id, "missing")

    assert result.exit_code != 0
    assert Env.get(multi.id).metadata == {"keep": "value"}


@pytest.mark.parametrize("group, env_id, message", [
    ("mcp-server", "suite", "expected 'mcp_server'"), ("multi", "server", "expected 'multi'"),
    ("mcp-server", "missing", "not found"), ("multi", "missing", "not found"),
])
def test_set_cli_refuses_missing_or_wrong_type_envs(saved, group, env_id, message):
    result = _run(group, env_id, "hello-cli")

    assert result.exit_code != 0
    assert message in result.output


@pytest.mark.parametrize("group,env_index", [("mcp-server", 0), ("multi", 1)])
def test_a_lost_metadata_race_asks_to_run_again(saved, monkeypatch, group, env_index):
    from agent_env.store.base import ConcurrentModificationError

    env, first = saved[env_index], saved[2]

    def lose(self, metadata):
        raise ConcurrentModificationError("metadata changed")

    monkeypatch.setattr(type(env), "update_metadata", lose)
    result = CliRunner().invoke(cli, ["env", group, "set-cli", "--id", env.id, "--cli-artifact", first.id])

    assert result.exit_code == 1
    assert "changed while setting" in result.output and "run it again" in result.output
