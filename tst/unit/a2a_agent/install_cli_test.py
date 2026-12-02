"""Extra CLI environment variables are staged verbatim beside the entrypoint on each installation target."""

from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest

from agent_env.a2a_agent import A2AAgent
from agent_env.providers.sandbox_providers import sandbox_provider
from agent_env.providers.sandbox_providers.sandbox import VmSandbox


@pytest.fixture
def cli():
    file = SimpleNamespace(object_url="s3://bucket/hello")
    return SimpleNamespace(id="hello-cli", version=1, command_name="hello", entrypoint="bin/hello",
                           get_cli_files=lambda: SimpleNamespace(get_file_artifacts=lambda: {"bin/hello": file}))


@pytest.mark.asyncio
@pytest.mark.parametrize("target", ["container", "vm-container", "host"])
@pytest.mark.parametrize("env_vars", [None, {}, {"SERVICE_NAME": "hello", "_TOKEN2": "a=b # c", "EMPTY": ""}])
async def test_extra_env_vars_share_the_gateway_env_file(monkeypatch, cli, target, env_vars):
    sandbox = Mock(spec=VmSandbox) if target == "vm-container" else SimpleNamespace()
    for method in ("write_file_from_text", "write_file_from_object", "write_host_file", "load_object_file", "exec_script", "exec"):
        setattr(sandbox, method, AsyncMock())
    provider = SimpleNamespace(get_sandbox=AsyncMock(return_value=sandbox))
    monkeypatch.setattr(sandbox_provider, "get_agent_sandbox_provider", lambda: provider)
    deployed = SimpleNamespace(sandbox_type=None, sandbox_id="sandbox")

    path = await A2AAgent.install_cli(deployed, cli, "https://gateway", container="task" if target == "vm-container" else None,
                                      on_host=target == "host", env_vars=env_vars)

    assert path == "/opt/cli/hello/bin/hello"
    expected = "AGENT_ENV_GATEWAY_URL=https://gateway\n"
    if env_vars:
        expected += "SERVICE_NAME=hello\n_TOKEN2=a=b # c\nEMPTY=\n"
    if target == "host":
        sandbox.write_host_file.assert_awaited_once_with(expected.encode(), "/opt/cli/hello/bin/.env")
        sandbox.load_object_file.assert_awaited_once_with("s3://bucket/hello", path)
    else:
        placement = {"container": "task"} if target == "vm-container" else {}
        sandbox.write_file_from_text.assert_awaited_once_with(expected, "/opt/cli/hello/bin/.env", **placement)
        sandbox.write_file_from_object.assert_awaited_once_with("s3://bucket/hello", path, **placement)


@pytest.mark.asyncio
@pytest.mark.parametrize("env_vars", [
    {"": "x"}, {"1NAME": "x"}, {"A-B": "x"}, {"A=B": "x"}, {"A B": "x"}, {"Å": "x"},
    {"NAME\n": "x"}, {"NAME": "x\ny"}, {"NAME": "x\ry"}, {"NAME": "x\r\ny"},
    {"NAME": " x"}, {"NAME": "x\t"}, {"NAME": "'secret'"}, {"NAME": '"secret"'}, {"NAME": "secret'"},
])
async def test_invalid_env_vars_are_refused_before_sandbox_access(monkeypatch, cli, env_vars):
    provider = AsyncMock()
    monkeypatch.setattr(sandbox_provider, "get_agent_sandbox_provider", provider)
    with pytest.raises(ValueError, match="Invalid environment variable name|must not contain newlines|"
                                         "must not start or end with whitespace or quotes"):
        await A2AAgent.install_cli(SimpleNamespace(), cli, "https://gateway", env_vars=env_vars)

    provider.assert_not_called()
