"""A run deploys into one slot of a shared box and gives it back: every way its stack ends tears down that slot alone and
leaves the box, and the other slots, running."""

from __future__ import annotations

from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from agent_env.env.env import DeployedGatewayEnv
from agent_env.env.envs.mcp_server import MCPServerEnv
from agent_env.env.envs.multi_env import MultiEnv
from agent_env.providers.env_providers import env_gateway_provider
from agent_env.providers.env_providers.env_gateway_provider import EnvironmentGatewayProvider
from agent_env.providers.env_providers.shared_box_slot import SharedBoxSlot, release_slot
from agent_env.providers.env_providers.stack_layout import StackLayout
from agent_env.providers.sandbox_providers.modal_sandbox import SharedBoxMismatch
from agent_env.providers.sandbox_providers.sandbox_provider import SandboxNotFoundError
from agent_env.providers.sandbox_providers.shared_box_walls import SLOT_COUNT
from agent_env.task import teardown
from agent_env.task.teardown import RecordedSandbox
from agent_env.task_step.context import TaskStepContext
from tst.unit.providers.env_providers.stack_layout_test import _deploy, _RecordingVm, _scripts, _walled_vm

SLOT_1 = StackLayout.for_slot(1)
SLOT = SharedBoxSlot(sandbox_type="modal_vm", sandbox_id="sb-box", box_id="box-1", index=1)


def _box(*, walls_verified: bool = True) -> _RecordingVm:
    vm = _walled_vm({None, "s1"}) if walls_verified else _RecordingVm([], {"s1"})
    vm.terminate = AsyncMock()
    return vm


def _torn_down(vm: _RecordingVm) -> int:
    return _scripts(vm).count(SLOT_1.teardown_script)


def _answering(vm: _RecordingVm, answer, *, script_with: str = "", curl_without_header: bool = False) -> None:
    """Have ``vm`` answer ``answer`` to a bash script containing ``script_with``, or to a curl sent without a header."""
    plain = vm.exec_with_output

    async def exec_with_output(*args):
        if (script_with and args[:2] == ("bash", "-c") and script_with in args[2]) or \
                (curl_without_header and args[0] == "curl" and "-H" not in args):
            vm.calls.append(("exec", args))
            return answer
        return await plain(*args)

    vm.exec_with_output = exec_with_output


@pytest.mark.parametrize("asks, match", [
    ({"memory_mb": 2048}, "asks for None CPUs and 2048 MiB"), ({"cpu": 1.0}, "asks for 1.0 CPUs"),
], ids=["memory", "cpu"])
@pytest.mark.asyncio
async def test_an_env_that_asks_for_more_than_its_slots_caps_is_refused_before_the_slot_is_touched(asks, match):
    vm = _box()

    with pytest.raises(ValueError, match=match):
        await _deploy(stack_layout=SLOT_1, existing_sandbox=vm, **asks)

    assert not [c for c in vm.calls if c[0].startswith("load")]
    assert _torn_down(vm) == 0


@pytest.mark.asyncio
async def test_an_env_that_fits_its_slots_caps_deploys():
    vm = _box()

    await _deploy(stack_layout=SLOT_1, existing_sandbox=vm, cpu=0.5, memory_mb=1024)

    assert any(c[0] == "load slot" for c in vm.calls)


@pytest.mark.asyncio
async def test_a_slot_that_still_holds_anothers_stack_or_was_used_before_is_refused_and_left_as_it_is():
    vm = _box()
    _answering(vm, (1, "it still holds cid-postgres vol-pgdata\n", ""), script_with="claimed")

    with pytest.raises(RuntimeError, match="slot s1 of shared box vm-1: it still holds cid-postgres vol-pgdata"):
        await _deploy(stack_layout=SLOT_1, existing_sandbox=vm)

    assert not [c for c in vm.calls if c[0].startswith("load")]
    assert _torn_down(vm) == 0


@pytest.mark.parametrize("failure", [
    dict(answer=(1, "cid-mcp runs in cgroup /docker\n", ""), script_with="CgroupParent"),
    dict(answer=(0, "200", ""), curl_without_header=True),
], ids=["outside its cgroup", "door lets in a request without the token"])
@pytest.mark.asyncio
async def test_a_slot_whose_stack_escapes_its_caps_or_door_fails_its_deploy_and_is_torn_down(failure):
    vm = _box()
    _answering(vm, **failure)

    with pytest.raises(RuntimeError, match="isn't held by its caps|not 401"):
        await _deploy(stack_layout=SLOT_1, existing_sandbox=vm)

    assert _torn_down(vm) == 1
    vm.terminate.assert_not_awaited()


@pytest.mark.parametrize("fields", [
    {"index": -1}, {"index": SLOT_COUNT}, {"index": "1"}, {"sandbox_id": ""}, {"box_id": None}, {"sandbox_type": ""},
], ids=str)
def test_a_slot_handle_refuses_an_index_the_box_has_no_walls_for_or_a_missing_id(fields):
    with pytest.raises((ValueError, TypeError)):
        SharedBoxSlot(**{"sandbox_type": "modal_vm", "sandbox_id": "sb-box", "box_id": "box-1", "index": 1, **fields})


@pytest.mark.asyncio
async def test_a_slot_whose_cgroup_isnt_capped_is_refused_before_any_image_loads():
    vm = _box()
    vm.capped = False

    with pytest.raises(RuntimeError, match="slot 1 has no capped cgroup"):
        await _deploy(stack_layout=SLOT_1, existing_sandbox=vm)

    assert not [c for c in vm.calls if c[0].startswith("load")]
    vm.terminate.assert_not_awaited()


@pytest.mark.asyncio
async def test_a_slot_deploy_that_fails_tears_its_slot_down_and_leaves_the_box_running():
    vm = _box()
    up = vm.exec_script

    async def exec_script(script, **kwargs):
        if "compose -p s1 up" in script:
            raise RuntimeError("compose up failed")
        return await up(script, **kwargs)

    vm.exec_script = exec_script

    with pytest.raises(RuntimeError, match="compose up failed"):
        await _deploy(stack_layout=SLOT_1, existing_sandbox=vm)

    assert _torn_down(vm) == 1
    vm.terminate.assert_not_awaited()


@pytest.mark.asyncio
async def test_a_failed_slot_deploy_raises_its_own_error_when_the_teardown_fails_too():
    vm = _box()
    up = vm.exec_script

    async def exec_script(script, **kwargs):
        if "compose -p s1 up" in script:
            raise RuntimeError("compose up failed")
        if script == SLOT_1.teardown_script:
            raise RuntimeError("teardown failed")
        return await up(script, **kwargs)

    vm.exec_script = exec_script

    with pytest.raises(RuntimeError, match="compose up failed"):
        await _deploy(stack_layout=SLOT_1, existing_sandbox=vm)


@pytest.mark.asyncio
async def test_closing_a_slots_provider_tears_down_the_slot_once_and_never_ends_the_box():
    vm = _box()
    _, _, gp = await _deploy(stack_layout=SLOT_1, existing_sandbox=vm)

    await gp.close()
    await gp.close()

    assert _torn_down(vm) == 1
    vm.terminate.assert_not_awaited()


@pytest.mark.asyncio
async def test_a_slot_whose_teardown_fails_keeps_its_provider_for_another_close():
    vm = _box()
    _, _, gp = await _deploy(stack_layout=SLOT_1, existing_sandbox=vm)
    vm.exec_script = AsyncMock(side_effect=RuntimeError("teardown failed"))

    with pytest.raises(RuntimeError, match="teardown failed"):
        await gp.close()

    assert gp.sandbox is vm


def _multi() -> MultiEnv:
    return MultiEnv(id="crm-suite", version=1, mcp_server_envs=[
        MCPServerEnv(id="mcp-email", version=1, docker_image_artifact=None, environment_name="email")])


@pytest.mark.asyncio
async def test_closing_a_multi_env_in_a_slot_releases_the_slot_and_never_ends_the_box():
    vm = _box()
    _, _, gp = await _deploy(stack_layout=SLOT_1, existing_sandbox=vm)
    env = _multi()
    env._env_provider, env._sandbox = gp, vm

    await env.close()

    assert _torn_down(vm) == 1
    vm.terminate.assert_not_awaited()
    assert (env._env_provider, env._sandbox) == (None, None)


@pytest.mark.asyncio
async def test_closing_a_multi_env_on_a_vm_of_its_own_still_ends_the_vm():
    vm = _RecordingVm([], {None})
    vm.terminate = AsyncMock()
    gp = EnvironmentGatewayProvider()
    gp._sandbox = vm
    env = _multi()
    env._env_provider, env._sandbox = gp, vm

    await env.close()

    vm.terminate.assert_awaited_once()


@pytest.mark.asyncio
async def test_a_multi_env_whose_provider_cant_deploy_into_a_slot_refuses_one():
    env = _multi()
    env._env_provider = MagicMock()

    with pytest.raises(ValueError, match="can't deploy into a slot"):
        await env.deploy(slot=SLOT)


class _Backend:
    """The shared box's backend: ``get_shared_box`` hands out ``box`` for the one box it holds."""

    ON_THIS_MACHINE = False
    SUPPORTED_SANDBOX_MODES = ("vm",)

    def __init__(self, box: _RecordingVm):
        self.box = box
        self.asked: list[tuple[str, str]] = []
        self.links = (self,)
        self.closed = 0

    async def get_shared_box(self, sandbox_id: str, box_id: str):
        self.asked.append((sandbox_id, box_id))
        return self.box

    async def close(self) -> None:
        self.closed += 1


async def _deploy_into(slot: SharedBoxSlot, backend: _Backend, launched: dict | None = None):
    """``EnvironmentGatewayProvider.deploy(slot=)`` of an env with no store. Given ``launched``, the gateway's launch
    is stood in for, and what it was asked for is kept there."""
    gp = EnvironmentGatewayProvider()

    async def launch(sandbox_provider, env_id, **gateway):
        launched.update(gateway, sandbox_provider=sandbox_provider)
        gp._sandbox, gp._stack_layout = gateway["existing_sandbox"], gateway["stack_layout"]
        return MagicMock(gateway_url="https://tunnel-20000")

    if launched is not None:
        gp._launch = launch
    topology = MagicMock(mcp_servers=[], website_configs=[], names_gateway_on_vm=False)
    with patch("agent_env.providers.build_sandbox_provider", return_value=backend) as built, \
         patch.object(env_gateway_provider, "_gateway_topology", return_value=topology), \
         patch("agent_env.providers.env_state.acquire_state_for_deploy", AsyncMock(return_value=None)), \
         patch("agent_env.env.env.Env.get"), patch("agent_env.config.get_config"):
        deployed = await gp.deploy(MagicMock(id="crm", version=1), MagicMock(name="the run's own provider"), slot=slot)
    built.assert_called_once_with(slot.sandbox_type)
    return deployed


@pytest.mark.asyncio
async def test_deploying_into_a_slot_puts_the_stack_on_the_box_reattached_by_id_in_that_slots_layout():
    vm = _box()
    backend = _Backend(vm)
    launched: dict = {}

    deployed = await _deploy_into(SLOT, backend, launched)

    assert backend.asked == [("sb-box", "box-1")]
    assert (launched["sandbox_provider"], launched["existing_sandbox"], launched["stack_layout"]) == (backend, vm, SLOT_1)
    assert StackLayout.from_record(deployed.stack_layout) == SLOT_1
    assert backend.closed == 1


@pytest.mark.asyncio
async def test_a_box_whose_walls_the_framework_hasnt_verified_is_refused_before_anything_runs_on_it():
    vm = _box(walls_verified=False)

    backend = _Backend(vm)

    with pytest.raises(ValueError, match="walls between slots are verified"):
        await _deploy_into(SLOT, backend)

    assert vm.calls == []
    assert backend.closed == 1


@pytest.mark.asyncio
async def test_releasing_a_slot_tears_it_down_on_its_box_and_may_be_repeated():
    vm = _box()
    backend = _Backend(vm)

    with patch("agent_env.providers.build_sandbox_provider", return_value=backend):
        await release_slot(SLOT)
        await release_slot(SLOT)

    assert _torn_down(vm) == 2
    assert backend.asked == [("sb-box", "box-1")] * 2
    assert backend.closed == 2
    vm.terminate.assert_not_awaited()


@pytest.mark.asyncio
async def test_releasing_a_slot_of_a_box_that_is_gone_is_done():
    backend = _Backend(_box())
    backend.get_shared_box = AsyncMock(side_effect=SandboxNotFoundError("shared box box-1 is gone"))

    with patch("agent_env.providers.build_sandbox_provider", return_value=backend):
        await release_slot(SLOT)

    assert backend.closed == 1


@pytest.mark.asyncio
async def test_releasing_a_slot_of_a_sandbox_that_is_another_box_raises():
    backend = _Backend(_box())
    backend.get_shared_box = AsyncMock(side_effect=SharedBoxMismatch("sb-box", "box-2", "box-1"))

    with patch("agent_env.providers.build_sandbox_provider", return_value=backend), pytest.raises(SharedBoxMismatch):
        await release_slot(SLOT)

    assert backend.closed == 1


class _TeardownBackend:
    ON_THIS_MACHINE = False

    def __init__(self, box: _RecordingVm):
        self.box = box
        self.terminate_sandbox = AsyncMock()

    async def get_sandbox(self, sandbox_id: str):
        return self.box

    async def close(self) -> None:
        pass


def _recorded(stack_layout) -> TaskStepContext:
    context = TaskStepContext()
    context.deployed_envs.append(DeployedGatewayEnv(
        env_id="crm", env_version=1, env_provider_type="gateway", gateway_url="https://g", sandbox_id="sb-box",
        sandbox_type="modal_vm", stack_layout=stack_layout))
    return context


@pytest.mark.asyncio
async def test_a_runs_teardown_releases_its_slot_of_a_shared_box_rather_than_ending_the_box(monkeypatch):
    vm = _box()
    backend = _TeardownBackend(vm)
    monkeypatch.setattr(teardown, "build_sandbox_provider", lambda sandbox_type: backend)
    context = _recorded(SLOT_1.to_record())

    report = await teardown.tear_down(context, teardown._deployed(context), [], timeout=5)

    assert _torn_down(vm) == 1
    backend.terminate_sandbox.assert_not_awaited()
    assert [s.shared_box_slot for s in report.terminated] == [SLOT_1]


@pytest.mark.asyncio
async def test_a_damaged_slot_record_is_never_read_as_a_box_to_end_by_slot(monkeypatch, caplog):
    context = _recorded({"compose_project": "s1"})

    (recorded,) = teardown._deployed(context)

    assert recorded == RecordedSandbox("sb-box", "modal_vm", "env")
    assert "stack layout can't be read" in caplog.text


@pytest.mark.asyncio
async def test_a_runs_teardown_releases_a_slot_redeployed_into_the_same_box_after_a_rollback(monkeypatch):
    slot_2 = StackLayout.for_slot(2)
    vm = _box()
    monkeypatch.setattr(teardown, "build_sandbox_provider", lambda sandbox_type: _TeardownBackend(vm))
    context = _recorded(slot_2.to_record())
    context.metadata["retry_resets"] = [{"rolled_back_sandboxes": {"deployed_envs": [{
        "env_id": "crm", "sandbox_id": "sb-box", "sandbox_type": "modal_vm", "sandbox_ids": {},
        "stack_layout": SLOT_1.to_record()}]}}]

    await teardown.tear_down_rolled_back(context)
    report = await teardown.tear_down(context, teardown.recorded_sandboxes(context), [], timeout=5)

    assert (_torn_down(vm), _scripts(vm).count(slot_2.teardown_script)) == (1, 1)
    assert [s.shared_box_slot for s in report.terminated] == [slot_2]
    assert teardown.recorded_still_up(context) == ()
    vm.terminate.assert_not_awaited()
