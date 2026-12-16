"""An env asks for a Modal OIDC identity token with AGENT_ENV_OIDC_IDENTITY_TOKEN=1; other sandboxes get none."""

from __future__ import annotations

from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from agent_env.providers.sandbox_providers.modal_sandbox import OIDC_IDENTITY_TOKEN_ENV_VAR, ModalSandboxProvider

MODULE = "agent_env.providers.sandbox_providers.modal_sandbox.modal.Sandbox"


class _StopAfterCreate(Exception):
    pass


@pytest.fixture(autouse=True)
def _local_image_store():
    from agent_env.config import get_config
    from tst.unit.store.fakes import FakeImageStore

    get_config().set_image_store(FakeImageStore())
    yield


def _provider() -> ModalSandboxProvider:
    provider = ModalSandboxProvider(app_name="agent-env-test")
    provider._get_app = AsyncMock(return_value=MagicMock())  # type: ignore[method-assign]
    provider._get_client = AsyncMock(return_value=MagicMock())  # type: ignore[method-assign]
    return provider


async def _create_kwargs(env: dict[str, str], *, private_network: bool = False) -> dict:
    factory = "_experimental_create" if private_network else "create"
    with patch(f"{MODULE}.{factory}") as create:
        create.aio = AsyncMock(side_effect=_StopAfterCreate())
        with pytest.raises(RuntimeError):
            await _provider().create_container(image_name="img:latest", port=8000, env=env, private_network=private_network)
    return create.aio.call_args.kwargs


@pytest.mark.asyncio
@pytest.mark.parametrize("private_network", [False, True])
async def test_opted_in_env_gets_an_identity_token(private_network):
    kwargs = await _create_kwargs({OIDC_IDENTITY_TOKEN_ENV_VAR: "1"}, private_network=private_network)
    assert kwargs["include_oidc_identity_token"] is True


@pytest.mark.asyncio
@pytest.mark.parametrize("env", [{}, {OIDC_IDENTITY_TOKEN_ENV_VAR: "0"}, {OIDC_IDENTITY_TOKEN_ENV_VAR: "true"}])
async def test_other_envs_get_no_identity_token(env):
    assert "include_oidc_identity_token" not in await _create_kwargs(env)
