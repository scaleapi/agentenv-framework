"""A run lists every sandbox its providers create, as each is created: the step whose work created it, its provider,
and whether it served, which it didn't when a fallback, a failed deploy or a probe discarded it. Nothing outside a run,
or on a thread without its context, is listed."""

from __future__ import annotations

import asyncio
from types import SimpleNamespace

import pytest

from agent_env.artifact.artifacts.docker_image import DockerImageArtifact
from agent_env.providers.env_providers.env_provider import _SandboxEnvironmentProvider
from agent_env.providers.sandbox_providers.chained_sandbox_provider import ChainedSandboxProvider
from agent_env.providers.sandbox_providers.created import Created, in_step, probing, recording
from agent_env.providers.sandbox_providers.sandbox import Sandbox, VmSandbox
from agent_env.providers.sandbox_providers.sandbox_provider import (
    SandboxProvider,
    SandboxProviderTypeError,
    _install_sandbox_type_guard,
)

pytestmark = pytest.mark.asyncio


class _Container(Sandbox):
    type = "stub"

    def __init__(self, sandbox_id: str):
        self.sandbox_id, self.tunnel_urls, self.vnc_url, self.mode = sandbox_id, {}, None, "container"

    async def terminate(self) -> None:
        pass


class _Vm(VmSandbox):
    type = "stub-vm"

    def __init__(self, sandbox_id: str, platform: str = "linux/amd64"):
        self.sandbox_id, self.tunnel_urls, self.vnc_url, self.mode, self.platform = (
            sandbox_id, {}, None, "vm", platform)

    async def terminate(self) -> None:
        pass

    async def exec_script(self, script: str) -> str:
        return ""

    async def pull_images(self, images) -> None:
        pass


class _Containers(SandboxProvider):
    """Creates a container with each id it's given, in turn."""

    def __init__(self, *ids: str):
        self.ids = list(ids)

    async def create_sandbox(self, **kwargs) -> Sandbox:
        return _Container(self.ids.pop(0))


class _Gives(SandboxProvider):
    """Creates each sandbox it's given, in turn, as a container-only backend whose create_sandbox may give a VM."""

    def __init__(self, *sandboxes: Sandbox):
        self.sandboxes = list(sandboxes)

    async def create_sandbox(self, **kwargs) -> Sandbox:
        return self.sandboxes.pop(0)


class _Vms(SandboxProvider):
    """Creates a VM of each id and platform it's given, in turn, and runs containers on them the default way; or, with
    ``fail_start``, creates the VM and then fails to start its container."""

    def __init__(self, *vms: _Vm, fail_start: bool = False):
        self.vms, self.fail_start = list(vms), fail_start

    async def create_vm(self, **kwargs) -> VmSandbox:
        return self.vms.pop(0)

    async def _start_container(self, sandbox, **kwargs) -> None:
        if self.fail_start:
            raise RuntimeError("the container didn't start")


def _listed(created) -> list[tuple]:
    return [(c.step, c.type, c.mode, c.platform, c.sandbox_id, c.served) for c in created]


async def test_each_sandbox_created_in_a_run_is_listed_with_its_step_and_none_outside_one():
    provider = _Containers("before", "deploy-1", "outside-step", "after")
    await provider.create_sandbox()

    with recording() as created:
        in_step("deploy")
        await provider.create_sandbox()
        in_step(None)
        await provider.create_sandbox()
    await provider.create_sandbox()

    assert list(created) == [Created("deploy", "stub", "container", "linux/amd64", "deploy-1"),
                             Created(None, "stub", "container", "linux/amd64", "outside-step")]


async def test_concurrent_steps_each_have_their_own_sandboxes():
    provider = _Containers("a", "b")

    async def step(step_id: str, wait: float):
        in_step(step_id)
        await asyncio.sleep(wait)
        await provider.create_sandbox()

    with recording() as created:
        await asyncio.gather(step("first", 0.02), step("second", 0))

    assert [(c.step, c.sandbox_id) for c in created] == [("second", "a"), ("first", "b")]


async def test_a_vm_backends_container_is_listed_once_as_the_container_its_outer_create_returned():
    with recording() as created:
        in_step("deploy")
        await _Vms(_Vm("vm-1", "linux/arm64")).create_container(image_name="img:v1", port=8000, env={})

    assert _listed(created) == [("deploy", "stub-vm", "container", "linux/arm64", "vm-1", True)]


async def test_a_create_that_raises_after_a_nested_create_discards_the_sandbox_it_made():
    with recording() as created:
        with pytest.raises(RuntimeError, match="didn't start"):
            await _Vms(_Vm("vm-1"), fail_start=True).create_container(image_name="img:v1", port=8000, env={})

    assert _listed(created) == [(None, "stub-vm", "vm", "linux/amd64", "vm-1", False)]


async def test_a_chain_discards_a_links_sandbox_that_cant_run_the_image_and_lists_the_one_that_served():
    arm64 = DockerImageArtifact(id="img", version=1, description="d", image_name="img:v1", platform="linux/arm64",
                                tar_gz_object_url="s3://bucket/img.tar.gz")
    chain = ChainedSandboxProvider([_Gives(_Vm("amd", "linux/amd64")), _Gives(_Vm("arm", "linux/arm64"))])
    await chain.prepare_image(arm64)

    with recording() as created:
        served = await chain.create_sandbox(image_name="img:v1", port=8000, env={})

    assert served.sandbox_id == "arm"
    assert [(c.sandbox_id, c.platform, c.served) for c in created] == [("amd", "linux/amd64", False),
                                                                        ("arm", "linux/arm64", True)]


class _DeploysTwoSandboxes(_SandboxEnvironmentProvider):
    """Deploys a gateway and a server on each link it's given, failing after both on the first."""

    def __init__(self):
        super().__init__()
        self.attempts = 0

    async def deploy(self, env, sandbox_provider, **options):
        return await self._run(sandbox_provider, env.id, self._deploy_one)

    async def _deploy_one(self, sandbox_provider):
        self.attempts += 1
        await sandbox_provider.create_sandbox()
        await sandbox_provider.create_sandbox()
        if self.attempts == 1:
            raise RuntimeError("the gateway never answered")
        return "deployed"

    async def close(self) -> None:
        pass


async def test_an_env_deploy_that_fails_on_one_link_discards_every_sandbox_it_made_there():
    chain = ChainedSandboxProvider([_Containers("gw-1", "srv-1"), _Containers("gw-2", "srv-2")])

    with recording() as created:
        in_step("deploy-env")
        assert await _DeploysTwoSandboxes().deploy(SimpleNamespace(id="office"), chain) == "deployed"

    assert [(c.step, c.sandbox_id, c.served) for c in created] == [
        ("deploy-env", "gw-1", False), ("deploy-env", "srv-1", False), ("deploy-env", "gw-2", True),
        ("deploy-env", "srv-2", True)]


async def test_a_probes_sandboxes_are_listed_as_discarded():
    provider = _Containers("probe", "deploy")

    with recording() as created:
        with probing():
            await provider.create_sandbox()
        await provider.create_sandbox()

    assert [(c.sandbox_id, c.served) for c in created] == [("probe", False), ("deploy", True)]


async def test_a_sandbox_created_on_a_thread_is_listed_only_when_the_thread_carries_the_runs_context():
    provider = _Containers("carried", "bare")

    def create():
        return asyncio.run(provider.create_sandbox())

    with recording() as created:
        in_step("compose")
        await asyncio.to_thread(create)
        await asyncio.get_running_loop().run_in_executor(None, create)

    assert [(c.step, c.sandbox_id) for c in created] == [("compose", "carried")]


async def test_a_config_registered_provider_whose_sandbox_has_another_type_discards_it():
    provider = _install_sandbox_type_guard(_Containers("mistyped"), "acme")

    with recording() as created:
        with pytest.raises(SandboxProviderTypeError):
            await provider.create_sandbox()

    assert [(c.sandbox_id, c.served) for c in created] == [("mistyped", False)]
