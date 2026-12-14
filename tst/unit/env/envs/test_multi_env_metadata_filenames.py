"""A universe's metadata file is staged on the env's host under its own name, inside the folder made for it: a name that
would reach outside that folder is refused before anything is staged."""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from agent_env.env.envs.multi_env import MultiEnv
from agent_env.providers.env_providers import EnvironmentGatewayProvider
from agent_env.providers.env_state import LocalPostgresStateProvider


def _env() -> MultiEnv:
    env = MultiEnv(id="env-1", version=1, mcp_server_envs=[])
    env._instance_id = None
    gp = EnvironmentGatewayProvider()
    gp._state_provider = LocalPostgresStateProvider()
    env._env_provider = gp
    env._sandbox = MagicMock(mode="vm", exec_script=AsyncMock(return_value=""), load_object_file=AsyncMock())
    return env


def _universe(*filenames: str):
    metadata = {f"m{i}": SimpleNamespace(filename=name, object_url=f"s3://bucket/m{i}") for i, name in enumerate(filenames)}
    return MagicMock(id="uni", version=1, **{"get_metadata.return_value": metadata,
                                             "get_environment_artifacts.return_value": []})


async def _load(env: MultiEnv, universe):
    with patch("agent_env.env.snapshot_store.get_env_snapshot_store", return_value=MagicMock(**{"get_clean.return_value": None})), \
         patch("agent_env.env.snapshot_store._check_changelog_empty", AsyncMock(return_value=True)):
        return await env.load_environment_universe_artifact(universe, snapshot_after_load=False)


@pytest.mark.asyncio
@pytest.mark.parametrize("bad", ["../../root/.ssh/authorized_keys", "/etc/cron.d/x", "..", "a\x00b", "sub/x.json"])
async def test_a_metadata_filename_that_leaves_its_folder_is_refused_before_anything_is_staged(bad):
    env = _env()

    with pytest.raises(ValueError, match="single file name"):
        await _load(env, _universe("ok.json", bad))

    env._sandbox.load_object_file.assert_not_awaited()
    assert not any("metadata" in call.args[0] for call in env._sandbox.exec_script.await_args_list)


@pytest.mark.asyncio
async def test_a_plain_metadata_filename_is_staged_in_the_folder_made_for_it():
    env = _env()

    result = await _load(env, _universe("config.json"))

    [(url, path)] = [call.args for call in env._sandbox.load_object_file.await_args_list]
    assert url == "s3://bucket/m0" and path.startswith("/tmp/metadata-") and path.endswith("/config.json")
    assert result.metadata_filepaths == {"m0": path}
