"""An MCP server env's settings: environment variables its server's container is handed, each of its secret settings a
``secret:`` or ``env:`` reference, so the env stores no secret. The record and env.toml keep the references; a gateway on
a VM resolves them only as it writes the compose file, and no error or log holds a secret or a line of the compose."""

from __future__ import annotations

import json
import logging
import re
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
import yaml

from agent_env.artifact import Artifact, DockerImageArtifact
from agent_env.config import get_config
from agent_env.config.errors import ConfigError
from agent_env.env.env import Env
from agent_env.env.envs.mcp_server import MCPServerEnv
from agent_env.env.envs.multi_env import MultiEnv
from agent_env.env.gateway import GatewayMode
from agent_env.providers.env_providers.env_gateway_provider import EnvironmentGatewayProvider, _gateway_topology
from agent_env.providers.env_state import DatabaseStateProvider
from agent_env.providers.sandbox_providers.local_docker import provider as local_docker
from agent_env.providers.sandbox_providers.local_docker.provider import LocalSandbox, LocalSandboxProvider
from agent_env.store.secret_store import LocalSecretStore

MARK = "q7w3zx"
SECRET = f'tk-it\'s-{MARK}-a$b"c\nline2 ${{HOME}}'
SETTINGS = {"TICKETS_API_KEY": "secret:tickets-api-key", "TICKETS_REGION": "env:TICKETS_REGION", "TICKETS_PAGE_SIZE": 50,
            "TICKETS_DRY_RUN": True}
IMAGE = DockerImageArtifact(id="tickets-image", description="d", image_name="tickets-server",
                            tar_gz_object_url="s3://bucket/image.tar.gz")
BROWSER_IMAGE = DockerImageArtifact(id="browser-image", description="d", image_name="browser-server",
                                    tar_gz_object_url="s3://bucket/browser.tar.gz")


def _tickets(**overrides) -> MCPServerEnv:
    fields = dict(id="tickets", version=1, docker_image_artifact=IMAGE, environment_name="tickets", settings=SETTINGS,
                  secret_settings=["TICKETS_API_KEY"])
    return MCPServerEnv(**{**fields, **overrides})


def _without_settings(name: str) -> MCPServerEnv:
    image = DockerImageArtifact(id=f"{name}-image", description="d", image_name=f"{name}-server",
                                tar_gz_object_url=f"s3://bucket/{name}.tar.gz")
    return MCPServerEnv(id=name, version=1, docker_image_artifact=image, environment_name=name)


def _suite(*servers: MCPServerEnv) -> MultiEnv:
    return MultiEnv(id="suite", version=1, mcp_server_envs=list(servers))


def test_an_mcp_server_env_keeps_its_settings_as_references_in_its_record_and_its_env_toml(monkeypatch):
    env = _tickets()
    monkeypatch.setattr(Artifact, "get", classmethod(lambda cls, id, version=None: IMAGE))
    monkeypatch.setattr(MCPServerEnv, "provider_toml", lambda self, out, provider_type: {})

    back = MCPServerEnv.from_dict(env.to_dict())
    toml = env.to_toml(MagicMock())

    assert (back.settings, back.secret_settings) == (SETTINGS, ["TICKETS_API_KEY"])
    assert (toml["settings"], toml["secret_settings"]) == (SETTINGS, ["TICKETS_API_KEY"])
    bare = _tickets(settings=None, secret_settings=None)
    assert not {"settings", "secret_settings"} & {*bare.to_dict(), *bare.to_toml(MagicMock())}


@pytest.mark.parametrize(("overrides", "problem"), [
    ({"settings": {"TICKETS_API_KEY": SECRET}}, "settings.TICKETS_API_KEY is a secret, so it's a secret:KEY or env:NAME "
                                                "reference with no ?default, never its value"),
    ({"settings": {"TICKETS_API_KEY": f"env:KEY?{SECRET}"}}, "settings.TICKETS_API_KEY is a secret"),
    ({"settings": {"TICKETS_API_KEY": {"type": "key", "private": SECRET}}}, "settings.TICKETS_API_KEY is a secret"),
    ({"settings": {**SETTINGS, "1PAGE": "a"}}, "settings: '1PAGE' isn't a setting's name"),
    ({"settings": {**SETTINGS, "PAGE-SIZE": "a"}}, "settings: 'PAGE-SIZE' isn't a setting's name"),
    ({"settings": {**SETTINGS, "A B": "a"}}, "settings: 'A B' isn't a setting's name"),
    ({"settings": {**SETTINGS, "TICKETS_QUEUES": ["a"]}}, "settings.TICKETS_QUEUES is a string, number or boolean"),
    ({"secret_settings": ["TICKETS_API_KEY", "TICKETS_TOKEN"]}, "secret_settings: 'TICKETS_TOKEN' names none of its settings"),
    ({"settings": {**SETTINGS, "DATABASE_URL": "env:DB"}}, "settings.DATABASE_URL is a variable the deploy sets"),
    ({"secret_settings": []}, "settings.TICKETS_API_KEY is a secret: reference, so name it in secret_settings"),
    ({"secret_settings": "TICKETS_API_KEY"}, "secret_settings is a list of the names of its secret settings"),
    ({"secret_settings": [["TICKETS_API_KEY"]]}, "secret_settings is a list of the names of its secret settings"),
    ({"secret_settings": ["TICKETS_API_KEY", None]}, "secret_settings is a list of the names of its secret settings"),
    ({"settings": [("TICKETS_API_KEY", "secret:k")]}, "settings is a table of a setting's value by its name, not a list"),
], ids=["plain-secret", "fallback-secret", "secret-table", "bad-name", "dashed-name", "spaced-name", "list-setting",
        "unknown-secret", "deploy-variable", "unlisted-secret-ref", "secret-settings-not-a-list",
        "secret-settings-holding-a-list", "secret-settings-holding-a-non-name", "settings-not-a-table"])
def test_an_mcp_server_env_refuses_settings_it_cant_hand_its_server_and_never_repeats_a_secret(overrides, problem):
    with pytest.raises(ValueError, match=re.escape(problem)) as refused:
        _tickets(**overrides)

    assert MARK not in str(refused.value)


def test_an_env_toml_takes_settings_and_refuses_a_secrets_value():
    def refuse(problems):
        raise ValueError(problems)

    ctx = SimpleNamespace(config_problem=lambda problem: f"env.toml: {problem}", refuse=refuse,
                          accept_env=lambda data, cls, named_by: dict(data))
    data = {"image": "tickets-image", "environment_name": "tickets", "settings": SETTINGS,
            "secret_settings": ["TICKETS_API_KEY"]}

    assert MCPServerEnv.accept_toml(data, ctx) == data
    with pytest.raises(ValueError, match="env.toml: settings.TICKETS_API_KEY is a secret") as refused:
        MCPServerEnv.accept_toml({**data, "settings": {"TICKETS_API_KEY": SECRET}}, ctx)
    assert MARK not in str(refused.value)


class _Stop(Exception):
    """Ends the deploy at compose up: its compose file is written by then."""


@pytest.fixture
def local_vm(monkeypatch, tmp_path):
    """A real local sandbox on ``tmp_path``, its Docker left out, recording the argv of every command it runs."""
    sandbox = LocalSandbox(work_dir=tmp_path)
    sandbox.load_docker_images = AsyncMock()
    monkeypatch.setattr(local_docker, "_host_ips", lambda: ("127.0.0.1",))
    spawn, argvs = local_docker.asyncio.create_subprocess_exec, []

    async def recording_spawn(*argv, **kwargs):
        argvs.append(argv)
        return await spawn(*argv, **kwargs)

    monkeypatch.setattr(local_docker.asyncio, "create_subprocess_exec", recording_spawn)
    return SimpleNamespace(sandbox=sandbox, argvs=argvs, compose=tmp_path / "docker-compose.yml")


async def _deploy_on_a_vm(env: Env, sandbox: LocalSandbox, website_browser: MCPServerEnv | None = None) -> None:
    """The gateway's VM deploy of ``env`` on ``sandbox``, up to compose up."""
    gp = EnvironmentGatewayProvider()
    gp._state_provider = MagicMock(spec=DatabaseStateProvider, prepare=AsyncMock())
    gp._state_instance = MagicMock()
    topology = _gateway_topology(env)
    with patch("agent_env.env.env.Env.get", return_value=MagicMock(docker_image_artifact=IMAGE)), \
         patch("agent_env.config.get_config", return_value=MagicMock(default_gateway_env_id="gw-id")), \
         patch.object(gp, "_compose_up", side_effect=_Stop):
        with pytest.raises(_Stop):
            await gp._deploy_via_vm(
                sandbox_provider=MagicMock(create_vm=AsyncMock(return_value=sandbox)),
                mcp_servers=topology.mcp_servers, mcp_server_images=topology.mcp_server_images, gateway_port=18765,
                website_configs=None, website_images=None, gateway_mode=GatewayMode.PERFORMANCE, ttl_seconds=60,
                disk_size_gb=10, website_browser=website_browser)


@pytest.mark.parametrize(("deployed", "servers"), [
    (_tickets, {"tickets"}),
    (lambda: _suite(_tickets(), _without_settings("notes")), {"tickets", "notes"}),
    (lambda: _suite(_without_settings("notes"), _tickets(), _without_settings("files")), {"notes", "tickets", "files"}),
    (lambda: _suite(_without_settings("notes"), _tickets()), {"notes", "tickets"}),
], ids=["mcp-server", "multi-env-first", "multi-env-middle", "multi-env-last"])
@pytest.mark.asyncio
async def test_a_vm_gateway_writes_each_setting_resolved_into_its_servers_environment_and_logs_no_secret(
        monkeypatch, caplog, local_vm, deployed, servers):
    get_config().set_secret_store(LocalSecretStore({"tickets-api-key": SECRET}, use_env=False))
    monkeypatch.setenv("TICKETS_REGION", f"eu-{MARK}")
    caplog.set_level(logging.DEBUG)

    await _deploy_on_a_vm(deployed(), local_vm.sandbox)

    services = yaml.safe_load(local_vm.compose.read_text())["services"]
    assert servers <= set(services)
    environment = dict(item.split("=", 1) for item in services["tickets"]["environment"])
    # Compose reads $$ as a $ and interpolates no other.
    assert {name: environment[name].replace("$$", "$") for name in SETTINGS} == {
        "TICKETS_API_KEY": SECRET, "TICKETS_REGION": f"eu-{MARK}", "TICKETS_PAGE_SIZE": "50", "TICKETS_DRY_RUN": "true"}
    assert "$" not in environment["TICKETS_API_KEY"].replace("$$", "")
    dumped = {name: json.dumps(service) for name, service in services.items() if name != "tickets"}
    assert not [name for name, text in dumped.items() if "TICKETS_" in text or MARK in text]
    assert "TICKETS_" not in caplog.text and MARK not in caplog.text and "LocalSandbox exec" in caplog.text
    assert local_vm.argvs and not any(MARK in arg for argv in local_vm.argvs for arg in argv)


@pytest.mark.asyncio
async def test_a_vm_gateway_hands_its_website_browser_its_settings_resolved_and_logs_no_secret(caplog, local_vm):
    get_config().set_secret_store(LocalSecretStore({"tickets-api-key": "k", "browser-token": SECRET}, use_env=False))
    caplog.set_level(logging.DEBUG)
    browser = MCPServerEnv(id="browser", version=1, docker_image_artifact=BROWSER_IMAGE, environment_name="browser",
                           settings={"BROWSER_TOKEN": "secret:browser-token", "BROWSER_HEADLESS": True},
                           secret_settings=["BROWSER_TOKEN"])

    await _deploy_on_a_vm(_tickets(settings={"TICKETS_API_KEY": "secret:tickets-api-key"}), local_vm.sandbox,
                          website_browser=browser)

    services = yaml.safe_load(local_vm.compose.read_text())["services"]
    environment = dict(item.split("=", 1) for item in services["browser"]["environment"])
    assert (environment["BROWSER_TOKEN"].replace("$$", "$"), environment["BROWSER_HEADLESS"]) == (SECRET, "true")
    assert "BROWSER_" not in caplog.text and MARK not in caplog.text


@pytest.mark.asyncio
async def test_a_vm_gateway_logs_its_composes_services_and_no_line_of_the_compose_at_any_level(
        monkeypatch, caplog, local_vm):
    get_config().set_secret_store(LocalSecretStore({"tickets-api-key": SECRET}, use_env=False))
    monkeypatch.setenv("TICKETS_REGION", f"eu-{MARK}")
    caplog.set_level(1, logger="agent_env")
    assert logging.getLogger(EnvironmentGatewayProvider.__module__).isEnabledFor(1)

    await _deploy_on_a_vm(_tickets(), local_vm.sandbox)

    compose = local_vm.compose.read_text()
    services = list(yaml.safe_load(compose)["services"])
    names = f"Generated docker-compose.yml with {len(services)} services: {', '.join(services)}"
    records = [(record.levelno, record.getMessage()) for record in caplog.records]
    lines = {line.strip() for line in compose.splitlines() if line.strip()}
    assert (logging.INFO, names) in records and any(MARK in line for line in lines)
    assert not [line for line in lines for _, message in records if message != names and line in message]


@pytest.mark.asyncio
async def test_a_secret_setting_that_doesnt_resolve_stops_the_deploy_before_its_compose_is_written(caplog, local_vm):
    get_config().set_secret_store(LocalSecretStore({}, use_env=False))
    caplog.set_level(logging.DEBUG)

    with pytest.raises(ConfigError, match=re.escape("Unresolved secret:tickets-api-key reference")):
        await _deploy_on_a_vm(_tickets(settings={"TICKETS_API_KEY": "secret:tickets-api-key"}), local_vm.sandbox)

    assert not local_vm.compose.exists() and "docker-compose.yml" not in caplog.text


@pytest.mark.asyncio
async def test_a_local_container_is_handed_its_environment_with_no_value_in_the_exec_log(caplog, local_vm, monkeypatch):
    monkeypatch.setattr(local_docker, "local_grant_trust", lambda: None)
    caplog.set_level(logging.DEBUG)
    spawn = local_docker.asyncio.create_subprocess_exec

    async def no_docker(*argv, **kwargs):
        return await spawn(*(("true",) if "docker run" in " ".join(argv) else argv), **kwargs)

    monkeypatch.setattr(local_docker.asyncio, "create_subprocess_exec", no_docker)

    await LocalSandboxProvider()._start_container(local_vm.sandbox, image_name="tickets-server", port=8000,
                                                  env={"TICKETS_API_KEY": SECRET, "TICKETS_MODE": f"it's {MARK}",
                                                       "TICKETS_TOKEN": f"tk-{MARK}"})

    assert "-e TICKETS_API_KEY=*** " in caplog.text and "-e TICKETS_MODE=*** " in caplog.text
    assert "-e TICKETS_TOKEN=*** " in caplog.text
    assert MARK not in caplog.text
