"""Every successful create must stamp the effective policy on the sandbox it returns.

`Sandbox.network_policy = None` means "the backend cannot tell us", which is only a useful
signal if the *only* way to get it is a reconnect via get_sandbox. A create path that
forgets to stamp makes None ambiguous and lands a null on the deploy record.

The factory table is keyed off _BUILTIN_SANDBOX_PROVIDERS, so a new backend fails
test_every_builtin_backend_is_covered until someone drives it here.
"""

from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from agent_env.providers.sandbox_providers.agent37.provider import Agent37SandboxProvider
from agent_env.providers.sandbox_providers.boat.provider import BoatSandboxProvider
from agent_env.providers.sandbox_providers.boxd.provider import BoxdSandboxProvider
from agent_env.providers.sandbox_providers.coreweave.provider import CoreWeaveSandboxProvider
from agent_env.providers.sandbox_providers.daytona.config import Settings as DaytonaSettings
from agent_env.providers.sandbox_providers.daytona.provider import DaytonaSandboxProvider
from agent_env.providers.sandbox_providers.e2b.provider import E2BSandboxProvider
from agent_env.providers.sandbox_providers.kosa8.provider import Kosa8SandboxProvider
from agent_env.providers.sandbox_providers.local_docker.provider import LocalSandboxProvider
from agent_env.providers.sandbox_providers.lume.provider import LumeSandboxProvider
from agent_env.providers.sandbox_providers.mirage.provider import MirageSandboxProvider
from agent_env.providers.sandbox_providers.modal_sandbox import ModalSandboxProvider
from agent_env.providers.sandbox_providers.modal_vm_sandbox import ModalVmSandboxProvider
from agent_env.providers.sandbox_providers.sail_vm import _sdk as sail_sdk
from agent_env.providers.sandbox_providers.sail_vm.provider import SailVmSandboxProvider
from agent_env.providers.sandbox_providers.sandbox import Sandbox
from agent_env.providers.sandbox_providers.sandbox_provider import _BUILTIN_SANDBOX_PROVIDERS
from agent_env.providers.sandbox_providers.tenki.provider import TenkiSandboxProvider
from agent_env.providers.sandbox_providers.tensorlake.provider import TensorlakeSandboxProvider
from agent_env.providers.sandbox_providers.vercel.provider import VercelSandboxProvider
from tst.unit.providers.sandbox_providers.coreweave_fakes import fake_sandbox_cls
from tst.unit.providers.sandbox_providers.mirage_fakes import URL as MIRAGE_URL
from tst.unit.providers.sandbox_providers.mirage_fakes import FakeMirage


def _modal_provider(cls):
    provider = cls()
    provider._get_app = AsyncMock(return_value=MagicMock())
    provider._get_client = AsyncMock(return_value=MagicMock())
    return provider


def _modal_sb():
    sb = MagicMock()
    sb.object_id = "sb-test"
    sb.tunnels.aio = AsyncMock(return_value={})
    sb.wait_until_ready.aio = AsyncMock()
    return sb


def _patched_create(sb):
    create = MagicMock()
    create.aio = AsyncMock(return_value=sb)
    return patch("modal.Sandbox.create", create)


async def _modal_vm() -> Sandbox:
    with _patched_create(_modal_sb()):
        return await _modal_provider(ModalVmSandboxProvider).create_vm(
            exposed_ports=[], setup_for_gateway=False
        )


async def _modal() -> Sandbox:
    with _patched_create(_modal_sb()):
        return await _modal_provider(ModalSandboxProvider).create_container(
            image_name="public.ecr.aws/x/y:1", port=8000, env={}, expose_externally=False
        )


async def _local() -> Sandbox:
    return await LocalSandboxProvider().create_vm()


async def _e2b() -> Sandbox:
    resolver = MagicMock()
    resolver.resolve = AsyncMock(return_value="agent-env-docker-base-v1-1c-8192m")
    sdk = MagicMock()
    sdk.create = AsyncMock(return_value=MagicMock(sandbox_id="e2b-test"))
    provider = E2BSandboxProvider(
        api_key="test-key",
        base_template="agent-env-docker-base-v1",
        template_resolver=resolver,
        sandbox_cls=sdk,
    )
    return await provider.create_vm(exposed_ports=[], setup_for_gateway=False)


async def _sail() -> Sandbox:
    sailbox = MagicMock(sailbox_id="sb_test", status="running")
    sailbox.listeners.aio = AsyncMock(return_value=[])
    sdk = MagicMock()
    sdk.Sailbox.create.aio = AsyncMock(return_value=sailbox)
    with patch.object(sail_sdk, "connect", return_value=(sdk, SimpleNamespace(id="app_test"))):
        provider = SailVmSandboxProvider(api_key="test-key", sdk=sdk)
        return await provider.create_vm(exposed_ports=[], setup_for_gateway=False)


async def _vercel() -> Sandbox:
    raw = MagicMock(name="vercel-test")
    raw.name = "vercel-test"
    raw.routes = ()
    raw.network_policy = SimpleNamespace(mode="allow-all", allow={})
    client = MagicMock()
    client.create_sandbox = AsyncMock(return_value=raw)
    provider = VercelSandboxProvider(client_factory=lambda: client)
    sandbox = await provider.create_vm(exposed_ports=[], setup_for_gateway=False)
    assert sandbox._client is client
    return sandbox


async def _tensorlake() -> Sandbox:
    sdk = MagicMock()
    pending = MagicMock(sandbox_id="tl-test")
    pending.ready = AsyncMock(return_value=MagicMock(sandbox_id="tl-test"))
    sdk.create = AsyncMock(return_value=pending)
    provider = TensorlakeSandboxProvider(
        api_key="test-key", sandbox_cls=sdk, client_cls=MagicMock(),
    )
    return await provider.create_vm(exposed_ports=[], setup_for_gateway=False)


async def _tenki() -> Sandbox:
    session = MagicMock(id="tenki-test")
    session.wait_ready = AsyncMock()
    session.info.timeout_at = None
    client = MagicMock()
    client.create = AsyncMock(return_value=session)
    provider = TenkiSandboxProvider(api_key="test-key", client_cls=MagicMock(return_value=client))
    return await provider.create_vm(exposed_ports=[], setup_for_gateway=False)


async def _boxd() -> Sandbox:
    client = MagicMock()
    client.machines.create = AsyncMock(return_value=MagicMock(id="boxd-test"))
    client.machines.proxies.list = AsyncMock(return_value=[])
    client.machines.wait_until_ready = AsyncMock()
    provider = BoxdSandboxProvider(api_key="test-key", client_cls=MagicMock(return_value=client))
    return await provider.create_vm(exposed_ports=[], setup_for_gateway=False)


async def _coreweave() -> Sandbox:
    provider = CoreWeaveSandboxProvider(api_key="test-key", sandbox_cls=fake_sandbox_cls())
    return await provider.create_vm(exposed_ports=[], setup_for_gateway=False)


async def _daytona() -> Sandbox:
    client = MagicMock()
    client.create = AsyncMock(return_value=MagicMock(id="daytona-test"))
    provider = DaytonaSandboxProvider(DaytonaSettings(api_key="test-key"), client_factory=lambda settings: client)
    return await provider.create_vm(exposed_ports=[], setup_for_gateway=False)


async def _boat() -> Sandbox:
    from tst.unit.providers.sandbox_providers.boat_fakes import SETTINGS, FakeBoatApi
    provider = BoatSandboxProvider(SETTINGS, api_factory=lambda settings: FakeBoatApi())
    return await provider.create_vm(exposed_ports=[], setup_for_gateway=False)


async def _agent37() -> Sandbox:
    from tst.unit.providers.sandbox_providers.agent37_fakes import API_KEY, FakeAgent37
    provider = Agent37SandboxProvider(api_key=API_KEY, transport=FakeAgent37().transport())
    return await provider.create_vm(exposed_ports=[], setup_for_gateway=False)


async def _kosa8() -> Sandbox:
    from tst.unit.providers.sandbox_providers.kosa8_fakes import API_KEY, FakeKosa8
    provider = Kosa8SandboxProvider(api_key=API_KEY, transport=FakeKosa8().transport())
    return await provider.create_vm(exposed_ports=[], setup_for_gateway=False)


async def _mirage() -> Sandbox:
    provider = MirageSandboxProvider(url=MIRAGE_URL, transport=FakeMirage().transport())
    return await provider.create_vm(exposed_ports=[], setup_for_gateway=False)


async def _smol_vm() -> Sandbox:
    pytest.importorskip("smol")
    from agent_env.providers.sandbox_providers.smol_vm import provider as smol_module
    from agent_env.providers.sandbox_providers.smol_vm.provider import SmolVmSandboxProvider
    machine = MagicMock(id="agentenv-test")
    machine.exec.return_value = SimpleNamespace(exit_code=0, stdout="x86_64\n", stderr="")
    with (
        patch.object(smol_module, "Machine", SimpleNamespace(create=lambda config, conn: machine)),
        patch.object(smol_module, "_host_port", return_value=44112),
        patch.object(SmolVmSandboxProvider, "_setup_docker", new_callable=AsyncMock),
        patch.object(SmolVmSandboxProvider, "_configure_host_access", new_callable=AsyncMock),
    ):
        return await SmolVmSandboxProvider().create_vm(exposed_ports=[])



async def _lume() -> Sandbox:
    provider = LumeSandboxProvider()
    with (patch.object(provider, "_source", AsyncMock(return_value="bench")),
          patch.object(provider, "_ended_past_lifetime", AsyncMock()),
          patch.object(provider, "_refuse_over_limit", AsyncMock()), patch.object(provider, "_lume", AsyncMock()),
          patch.object(provider, "_get", AsyncMock(return_value={"macAddress": "aa:00:00:00:00:01"})),
          patch.object(provider, "_save"), patch.object(provider, "_started", AsyncMock())):
        return await provider.create_vm(image="local:bench", env={})

FACTORIES = {
    "modal": _modal,
    "modal_vm": _modal_vm,
    "e2b": _e2b,
    "sail_vm": _sail,
    "tensorlake": _tensorlake,
    "vercel": _vercel,
    "tenki": _tenki,
    "boxd": _boxd,
    "coreweave": _coreweave,
    "daytona": _daytona,
    "boat": _boat,
    "agent37": _agent37,
    "kosa8": _kosa8,
    "mirage": _mirage,
    "smol_vm": _smol_vm,
    "local": _local,
    "lume": _lume,
}


def test_every_builtin_backend_is_covered():
    assert set(_BUILTIN_SANDBOX_PROVIDERS) == set(FACTORIES), (
        "a new sandbox backend must be driven here so the stamping invariant covers it"
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("name", sorted(FACTORIES))
async def test_a_successful_create_stamps_the_effective_policy(name):
    sandbox = await FACTORIES[name]()
    assert sandbox.network_policy is not None, (
        f"{name} returned a sandbox with no policy; None must mean 'reconnect', not 'forgot'"
    )
    assert sandbox.network_policy.to_dict()["mode"] == "allow_all"
