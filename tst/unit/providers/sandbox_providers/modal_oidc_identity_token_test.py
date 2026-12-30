"""Modal OIDC identity tokens: an env asks with AGENT_ENV_OIDC_IDENTITY_TOKEN=1, and only a provider configured with
oidc_identity_token issues one (its own workspace, through its own credentials and sandbox type)."""

from __future__ import annotations

from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from agent_env.providers.sandbox_providers.sandbox import NetworkMode, NetworkPolicy
from agent_env.providers.sandbox_providers.modal_sandbox import OIDC_IDENTITY_TOKEN_ENV_VAR, ModalSandbox, ModalSandboxProvider

MODULE = "agent_env.providers.sandbox_providers.modal_sandbox.modal.Sandbox"


class _StopAfterCreate(Exception):
    pass


@pytest.fixture(autouse=True)
def _local_image_store():
    from agent_env.config import get_config
    from tst.unit.store.fakes import FakeImageStore

    get_config().set_image_store(FakeImageStore())
    yield


def _provider(**kwargs) -> ModalSandboxProvider:
    provider = ModalSandboxProvider(app_name="agent-env-test", **kwargs)
    provider._get_app = AsyncMock(return_value=MagicMock())  # type: ignore[method-assign]
    provider._get_client = AsyncMock(return_value=MagicMock())  # type: ignore[method-assign]
    return provider


async def _create_kwargs(provider: ModalSandboxProvider, env: dict[str, str], *, private_network: bool = False) -> dict:
    factory = "_experimental_create" if private_network else "create"
    with patch(f"{MODULE}.{factory}") as create:
        create.aio = AsyncMock(side_effect=_StopAfterCreate())
        with pytest.raises(RuntimeError):
            await provider.create_container(image_name="img:latest", port=8000, env=env, private_network=private_network)
    return create.aio.call_args.kwargs


@pytest.mark.asyncio
@pytest.mark.parametrize("private_network", [False, True])
async def test_a_provider_that_issues_tokens_gives_one_to_an_env_that_asks(private_network):
    kwargs = await _create_kwargs(_provider(oidc_identity_token=True), {OIDC_IDENTITY_TOKEN_ENV_VAR: "1"},
                                  private_network=private_network)
    assert kwargs["include_oidc_identity_token"] is True


@pytest.mark.asyncio
@pytest.mark.parametrize("env", [{}, {OIDC_IDENTITY_TOKEN_ENV_VAR: "0"}, {OIDC_IDENTITY_TOKEN_ENV_VAR: "true"}])
async def test_envs_that_do_not_ask_get_no_token(env):
    assert "include_oidc_identity_token" not in await _create_kwargs(_provider(oidc_identity_token=True), env)


@pytest.mark.asyncio
async def test_the_default_provider_refuses_an_env_that_asks_for_a_token():
    with patch(f"{MODULE}.create") as create:
        create.aio = AsyncMock(side_effect=_StopAfterCreate())
        with pytest.raises(ValueError, match="oidc_identity_token"):
            await _provider().create_container(image_name="img:latest", port=8000, env={OIDC_IDENTITY_TOKEN_ENV_VAR: "1"})
    create.aio.assert_not_called()


def test_a_named_provider_makes_sandboxes_of_its_own_type():
    provider = ModalSandboxProvider(app_name="agent-env-test", sandbox_type="modal-hv")
    assert provider._sandbox_cls.type == "modal-hv"
    assert issubclass(provider._sandbox_cls, ModalSandbox)
    assert ModalSandboxProvider(app_name="agent-env-test")._sandbox_cls is ModalSandbox


@pytest.mark.asyncio
async def test_a_provider_with_its_own_credentials_uses_them(monkeypatch):
    monkeypatch.setenv("HV_MODAL_TOKEN_ID", "ak-hv")
    monkeypatch.setenv("HV_MODAL_TOKEN_SECRET", "as-hv")
    provider = ModalSandboxProvider(app_name="agent-env-test", token_id="env:HV_MODAL_TOKEN_ID",
                                    token_secret="env:HV_MODAL_TOKEN_SECRET")
    with patch("agent_env.providers.sandbox_providers.modal_sandbox.modal.Client.from_credentials") as from_credentials:
        from_credentials.aio = AsyncMock(return_value=MagicMock())
        await provider._get_client()
    from_credentials.aio.assert_awaited_once_with("ak-hv", "as-hv")


def test_credentials_come_in_pairs():
    with pytest.raises(ValueError, match="both"):
        ModalSandboxProvider(app_name="agent-env-test", token_id="env:ONLY_ONE")


_HV_EGRESS = {"mode": "allowlist", "allow_hosts": ["sts.us-west-2.amazonaws.com", "*.s3.us-west-2.amazonaws.com"],
              "allow_cidrs": ["10.0.0.0/8"]}


async def _egress(provider_policy: dict | None, asked) -> dict:
    with patch(f"{MODULE}.create") as create:
        create.aio = AsyncMock(side_effect=_StopAfterCreate())
        with pytest.raises(RuntimeError):
            await _provider(oidc_identity_token=True, network_policy=provider_policy).create_container(
                image_name="img:latest", port=8000, env={OIDC_IDENTITY_TOKEN_ENV_VAR: "1"}, network_policy=asked)
    return create.aio.call_args.kwargs


@pytest.mark.asyncio
@pytest.mark.parametrize("asked", [None, NetworkPolicy(mode=NetworkMode.ALLOW_ALL)])
async def test_a_deploy_without_limits_gets_the_provider_ceiling(asked):
    kwargs = await _egress(_HV_EGRESS, asked)
    assert kwargs["outbound_domain_allowlist"] == _HV_EGRESS["allow_hosts"]
    assert kwargs["outbound_cidr_allowlist"] == _HV_EGRESS["allow_cidrs"]
    assert kwargs["include_oidc_identity_token"] is True


@pytest.mark.asyncio
async def test_a_narrower_deploy_policy_stays_narrower():
    kwargs = await _egress(_HV_EGRESS, NetworkPolicy(mode=NetworkMode.ALLOWLIST, allow_hosts=("sts.us-west-2.amazonaws.com",)))
    assert kwargs["outbound_domain_allowlist"] == ["sts.us-west-2.amazonaws.com"]
    assert kwargs["outbound_cidr_allowlist"] == []


@pytest.mark.asyncio
async def test_destinations_outside_the_ceiling_are_dropped_and_inside_ones_kept():
    asked = NetworkPolicy(mode=NetworkMode.ALLOWLIST,
                          allow_hosts=("bucket.s3.us-west-2.amazonaws.com", "*.s3.us-west-2.amazonaws.com", "evil.example.com",
                                       "s3.us-east-1.amazonaws.com"),
                          allow_cidrs=("10.1.0.0/16", "192.168.0.0/16"))
    kwargs = await _egress(_HV_EGRESS, asked)
    assert kwargs["outbound_domain_allowlist"] == ["bucket.s3.us-west-2.amazonaws.com", "*.s3.us-west-2.amazonaws.com"]
    assert kwargs["outbound_cidr_allowlist"] == ["10.1.0.0/16"]


@pytest.mark.asyncio
async def test_platform_hosts_need_the_ceiling_too():
    # A deploy's allowlist gets the platform's own hosts unioned in; under a ceiling they pass only if it lists them.
    kwargs = await _egress(_HV_EGRESS, NetworkPolicy(mode=NetworkMode.ALLOWLIST, allow_hosts=("sts.us-west-2.amazonaws.com",)))
    assert not any("modal.host" in h for h in kwargs["outbound_domain_allowlist"])


@pytest.mark.asyncio
async def test_an_unrestricted_ceiling_leaves_a_deploy_allowlist_as_it_is():
    asked = NetworkPolicy(mode=NetworkMode.ALLOWLIST, allow_hosts=("pypi.org",), allow_cidrs=("10.0.0.0/8",))
    kwargs = await _egress({"mode": "allow_all"}, asked)
    assert "pypi.org" in kwargs["outbound_domain_allowlist"]
    assert kwargs["outbound_cidr_allowlist"] == ["10.0.0.0/8"]


@pytest.mark.asyncio
async def test_an_unrestricted_ceiling_with_no_deploy_limit_stays_open():
    assert "outbound_domain_allowlist" not in await _egress({"mode": "allow_all"}, None)


@pytest.mark.asyncio
async def test_without_a_provider_policy_the_deploy_policy_applies():
    assert "outbound_domain_allowlist" not in await _create_kwargs(_provider(), {})
