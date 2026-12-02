"""Installed CLI skills use their version's SKILL.md inline, falling back to discovery instructions."""

from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from agent_env.a2a_agent import A2AAgent
from agent_env.a2a_agent import store as agent_store
from agent_env.artifact import CliArtifact
from agent_env.artifact.artifacts.skill import parse_skill_md
from agent_env.env.env import DeployedGatewayEnv
from agent_env.task_step.context import DeployedAgent, TaskStepContext
from agent_env.task_step.task_steps.add_skills import AddSkillsTaskStep, _build_skill_for_installed_cli
from agent_env.task_step.task_steps.load_artifact import LoadArtifactTaskStep


@pytest.mark.asyncio
async def test_an_authored_cli_skill_registers_only_its_skill_md_inline(local_stores, tmp_path, monkeypatch):
    (tmp_path / "hello").write_text("#!/bin/sh\n")
    text = ('---\nname: greeting-workflow\ndescription: "Greeting: use hello."\nlicense: MIT\n'
            'compatibility: "Requires: a shell"\nmetadata:\n  example: \'say "hello"\'\n'
            'allowed-tools: Bash\nuser-invocable: false  # kept as written\n---\nRun /opt/cli/hello/hello.\n')
    (tmp_path / "SKILL.md").write_text(text)
    (tmp_path / "references.md").write_text("Greeting examples.")
    artifact = CliArtifact.put("hello-cli", command_name="hello", entrypoint="hello", cli_dir=tmp_path)
    skill = _build_skill_for_installed_cli(artifact.id, {"version": artifact.version, "command_name": "hello",
                                                     "install_path": "/opt/cli/hello/hello"})
    register = AsyncMock(return_value={"ok": True})
    monkeypatch.setattr(A2AAgent, "register_skill", register)
    monkeypatch.setattr(A2AAgent, "_skill_extension", lambda deployed: {})
    deployed = SimpleNamespace()

    await A2AAgent.add_skill(deployed, skill)

    assert (skill.name, skill.description) == ("greeting-workflow", "Greeting: use hello.")
    register.assert_awaited_once_with(deployed, name="greeting-workflow", description="Greeting: use hello.",
                                      skill_md=text)
    assert skill.object_url is None
    assert artifact.get_skill_md() == text
    assert "references.md" in artifact.get_cli_files().get_file_artifacts()


def _hello_cli(tmp_path, skill_md=None):
    (tmp_path / "hello").write_text("#!/bin/sh\n")
    if skill_md is not None:
        (tmp_path / "SKILL.md").write_text(skill_md)
    return CliArtifact.put("hello-cli", command_name="hello", entrypoint="hello", cli_dir=tmp_path)


def _entry(artifact, **overrides):
    return {"version": artifact.version, "command_name": "hello", "install_path": "/opt/cli/hello/hello", **overrides}


@pytest.mark.asyncio
async def test_an_authored_cli_skill_with_no_body_is_installed_as_written(local_stores, tmp_path, monkeypatch):
    text = "---\nname: greeting-workflow\ndescription: Greeting\n---\n"
    artifact = _hello_cli(tmp_path, text)
    register = AsyncMock(return_value={"ok": True})
    monkeypatch.setattr(A2AAgent, "register_skill", register)
    monkeypatch.setattr(A2AAgent, "_skill_extension", lambda deployed: {})

    await A2AAgent.add_skill(SimpleNamespace(), _build_skill_for_installed_cli(artifact.id, _entry(artifact)))

    assert register.await_args.kwargs["skill_md"] == text


def test_an_install_record_without_a_version_gets_the_generated_skill(local_stores, tmp_path):
    artifact = _hello_cli(tmp_path, "---\nname: greeting-workflow\ndescription: Greeting\n---\nRun hello.\n")

    skill = _build_skill_for_installed_cli(artifact.id, _entry(artifact, version=None))

    assert skill.name == "hello-cli" and skill.skill_md is None


def test_inline_metadata_renders_as_strings_and_long_values_stay_on_one_line():
    from agent_env.task_step.task_steps.add_skills import Skill

    skill = Skill(name="greeting", description="Greeting: " + "word " * 40, body="Run hello.",
                  metadata={"version": 1, "beta": True})

    skill.validate()
    frontmatter, _ = parse_skill_md(skill.to_skill_md().encode())
    assert frontmatter["metadata"] == {"version": "1", "beta": "True"}
    lines = skill.to_skill_md().splitlines()
    assert lines[lines.index(next(line for line in lines if line.startswith("description:"))) + 1] == "metadata:"


@pytest.mark.parametrize("authored_first", [True, False])
@pytest.mark.parametrize("pinned", [True, False])
@pytest.mark.asyncio
async def test_load_artifact_records_the_version_used_by_add_skills(local_stores, tmp_path, monkeypatch,
                                                                  authored_first, pinned):
    (tmp_path / "hello").write_text("#!/bin/sh\n")
    skill_path = tmp_path / "SKILL.md"
    text = "---\nname: greeting-workflow\ndescription: Greeting\n---\nRun hello.\n"
    if authored_first:
        skill_path.write_text(text)
    first = CliArtifact.put("hello-cli", command_name="hello", entrypoint="hello", cli_dir=tmp_path)
    deployed = SimpleNamespace()
    monkeypatch.setattr(agent_store, "get_a2a_agent_instance_store", lambda: SimpleNamespace(get=lambda id: deployed))
    install = AsyncMock(return_value="/opt/cli/hello/hello")
    monkeypatch.setattr(A2AAgent, "install_cli", install)
    register = AsyncMock(return_value={"ok": True})
    monkeypatch.setattr(A2AAgent, "register_skill", register)
    monkeypatch.setattr(A2AAgent, "_skill_extension", lambda deployed: {})
    context = TaskStepContext(
        deployed_envs=[DeployedGatewayEnv(env_id="env", env_version=1, gateway_url="https://gateway", mcp_url="",
                                          sandbox_id="env-sandbox")],
        deployed_agents=[DeployedAgent(agent_name="solver", api_url="https://agent", instance_id="instance")],
    )
    await LoadArtifactTaskStep(id="load", version=None, env_id="env", artifact_id=first.id,
                               artifact_version=first.version if pinned else None, agent_name="solver").execute(context)

    entry = context.metadata["installed_clis"]["solver"][first.id]
    assert entry == {"version": first.version, "command_name": "hello", "install_path": "/opt/cli/hello/hello"}
    assert install.await_args.args[1].version == first.version
    if authored_first:
        skill_path.unlink()
    else:
        skill_path.write_text(text)
    CliArtifact.put("hello-cli", command_name="hello", entrypoint="hello", cli_dir=tmp_path)

    await AddSkillsTaskStep(id="skills", version=None, cli_artifact_ids=[first.id], agent_name="solver").execute(context)

    register.assert_awaited_once()
    sent = register.await_args.kwargs
    assert set(sent) == {"name", "description", "skill_md"}
    assert sent["name"] == ("greeting-workflow" if authored_first else "hello-cli")
    _, body = parse_skill_md(sent["skill_md"].encode())
    if authored_first:
        assert body == "Run hello.\n"
    else:
        assert "/opt/cli/hello/hello --help" in body
