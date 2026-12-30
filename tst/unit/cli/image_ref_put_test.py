"""`env mcp-server put --image-ref` and `a2a-agent put --image-ref` register an env or agent over an image already in a
registry, through `DockerImageArtifact.put_ref`, on the local stores; the registry API is patched out."""

from types import SimpleNamespace

import pytest
from click.testing import CliRunner

from agent_env.a2a_agent import A2AAgent
from agent_env.artifact.artifacts import docker_image
from agent_env.artifact.artifacts.docker_image import DockerImageArtifact
from agent_env.cli import cli
from agent_env.env import Env

DIGEST = "sha256:" + "d" * 64
REF = "ghcr.io/org/server:v1"


@pytest.fixture
def pinned(monkeypatch):
    monkeypatch.setattr(docker_image, "pin_digest", lambda ref, auth: f"{ref}@{DIGEST}")


def _run(*args):
    return CliRunner().invoke(cli, list(args), catch_exceptions=False)


def test_an_mcp_server_is_registered_over_an_image_in_a_registry(local_stores, pinned):
    result = _run("env", "mcp-server", "put", "--id", "server", "--image-ref", REF, "--environment-name", "items")

    assert result.exit_code == 0, result.output
    env = Env.get("server")
    image = env.docker_image_artifact
    assert (env.environment_name, image.id, image.image_name, image.tar_gz_object_url) == (
        "items", "server__env_image", f"{REF}@{DIGEST}", None)
    assert f"Registered image: id=server__env_image version=1 image={REF}@{DIGEST}" in result.output


def test_an_mcp_server_over_an_image_ref_needs_its_environment_name(local_stores, pinned):
    result = _run("env", "mcp-server", "put", "--id", "server", "--image-ref", REF)

    assert result.exit_code == 1
    assert "--image-ref needs --environment-name" in result.output


@pytest.mark.parametrize("extra, message", [
    (["--dockerfile", "Dockerfile"], "--dockerfile and --image-ref are mutually exclusive"),
    (["--dockerfile-github-url", "https://github.com/o/r/tree/main/Dockerfile"],
     "--dockerfile-github-url and --image-ref are mutually exclusive"),
    (["--context", "."], "--context needs --dockerfile"),
])
def test_an_mcp_server_takes_one_image_source(local_stores, pinned, tmp_path, extra, message):
    (tmp_path / "Dockerfile").write_text("FROM scratch\n")

    result = _run("env", "mcp-server", "put", "--id", "server", "--image-ref", REF, "--environment-name", "items", *extra)

    assert result.exit_code == 1 and message in result.output


def test_an_agent_is_registered_over_an_image_in_a_registry(local_stores, pinned):
    result = _run("a2a-agent", "put", "--id", "solver", "--image-ref", REF, "--default-model", "claude-sonnet-4-6",
                  "--skip-validation")

    assert result.exit_code == 0, result.output
    agent = A2AAgent.get("solver")
    assert (agent.docker_image_artifact.id, agent.docker_image_artifact.image_name) == ("solver__agent_image",
                                                                                        f"{REF}@{DIGEST}")
    assert agent.metadata == {"default_model": "claude-sonnet-4-6"}


@pytest.mark.parametrize("extra, message", [
    ([], "exactly one of --dockerfile and --image-ref is required"),
    (["--image-ref", REF, "--dockerfile", "Dockerfile"], "exactly one of --dockerfile and --image-ref is required"),
    (["--image-ref", REF, "--context", "."], "--context needs --dockerfile"),
])
def test_an_agent_takes_one_image_source(local_stores, pinned, tmp_path, extra, message):
    (tmp_path / "Dockerfile").write_text("FROM scratch\n")

    result = _run("a2a-agent", "put", "--id", "solver", "--skip-validation", *extra)

    assert result.exit_code == 1 and message in result.output


def test_an_mcp_server_is_registered_with_its_settings_as_given(local_stores, pinned):
    result = _run("env", "mcp-server", "put", "--id", "server", "--image-ref", REF, "--environment-name", "items",
                  "--setting", "ITEMS_API_KEY=secret:items-api-key", "--setting", "ITEMS_REGION=eu-1=west",
                  "--secret-setting", "ITEMS_API_KEY")

    assert result.exit_code == 0, result.output
    env = Env.get("server")
    assert (env.settings, env.secret_settings) == (
        {"ITEMS_API_KEY": "secret:items-api-key", "ITEMS_REGION": "eu-1=west"}, ["ITEMS_API_KEY"])


def test_an_mcp_server_built_from_github_is_registered_with_its_settings_as_given(local_stores, pinned, monkeypatch):
    async def built_on_a_vm(cls, id, dockerfile_github_url, **kwargs):
        return SimpleNamespace(artifact=DockerImageArtifact.put_ref(id, description="d", image_name=REF),
                               dockerfile_github_url=dockerfile_github_url, docker_context_github_url=None,
                               github_owner="org", github_repo="server", github_ref="main", github_commit="c" * 40)

    monkeypatch.setattr(DockerImageArtifact, "put_from_github", classmethod(built_on_a_vm))

    result = _run("env", "mcp-server", "put", "--id", "server", "--environment-name", "items",
                  "--dockerfile-github-url", "https://github.com/org/server/blob/main/Dockerfile",
                  "--setting", "ITEMS_API_KEY=secret:items-api-key", "--secret-setting", "ITEMS_API_KEY")

    assert result.exit_code == 0, result.output
    env = Env.get("server")
    assert (env.settings, env.secret_settings) == ({"ITEMS_API_KEY": "secret:items-api-key"}, ["ITEMS_API_KEY"])


@pytest.mark.parametrize("extra, message", [
    (["--setting", "ITEMS_API_KEY=tk-q7w3zx", "--secret-setting", "ITEMS_API_KEY"], "settings.ITEMS_API_KEY is a secret"),
    (["--setting", "tk-q7w3zx"], "each --setting is KEY=VALUE"),
])
def test_an_mcp_server_put_refuses_a_setting_it_cant_hand_its_server_before_any_image_and_never_repeats_it(
        local_stores, monkeypatch, extra, message):
    monkeypatch.setattr(docker_image, "pin_digest", lambda ref, auth: pytest.fail("pinned an image"))

    result = _run("env", "mcp-server", "put", "--id", "server", "--image-ref", REF, "--environment-name", "items", *extra)

    assert result.exit_code == 1 and message in result.output
    assert "q7w3zx" not in result.output
