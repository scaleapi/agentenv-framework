"""A run deploys into one slot of a shared box and gives it back: every way its stack ends tears down that slot alone and
leaves the box, and the other slots, running."""

from __future__ import annotations

import asyncio
import os
import re
import shutil
import signal
import sys
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from agent_env.env.env import DeployedGatewayEnv
from agent_env.env.envs.mcp_server import MCPServerEnv
from agent_env.env.envs.multi_env import MultiEnv
from agent_env.providers.env_providers import env_gateway_provider
from agent_env.providers.env_providers.env_gateway_provider import EnvironmentGatewayProvider
from agent_env.providers.env_providers.shared_box_slot import (
    ClaimRefused,
    SharedBoxSlot,
    SlotContended,
    SlotRefused,
    claim_slot,
    new_claim,
    release_slot,
    tear_down_slot,
)
from agent_env.providers.env_providers.stack_layout import CLAIMED_SLOTS_DIR, StackLayout
from agent_env.providers.sandbox_providers.modal_sandbox import SharedBoxMismatch, SharedBoxTerminateRefused
from agent_env.providers.sandbox_providers.sandbox_provider import SandboxNotFoundError
from agent_env.providers.sandbox_providers.shared_box_walls import SLOT_COUNT
from agent_env.task import teardown
from agent_env.task.task import _rolled_back_sandboxes
from agent_env.task.teardown import RecordedSandbox
from agent_env.task_step.context import TaskStepContext
from tst.unit.providers.env_providers.stack_layout_test import _deploy, _RecordingVm, _scripts, _walled_vm

SLOT_1 = StackLayout.for_slot(1)
SLOT = SharedBoxSlot(sandbox_type="modal_vm", sandbox_id="sb-box", box_id="box-1", index=1, owner="booking-1")


def _box(*, walls_verified: bool = True) -> _RecordingVm:
    vm = _walled_vm({None, "s1"}) if walls_verified else _RecordingVm([], {"s1"})
    vm.terminate = AsyncMock()
    return vm


def _is_teardown(script: str, layout: StackLayout = SLOT_1) -> bool:
    """Whether ``script`` tears down ``layout``, for whatever claim."""
    removal = layout.teardown_script.partition("\ncd /\n")[1:]
    return script.startswith("set -eu\n") and script.endswith("".join(removal))


def _torn_down(vm: _RecordingVm, layout: StackLayout = SLOT_1) -> int:
    return sum(_is_teardown(script, layout) for script in _scripts(vm))


def _teardown_claims(vm: _RecordingVm, layout: StackLayout = SLOT_1) -> list[str | None]:
    """The claim each teardown of ``layout`` ran under, in order; None for one that tears down whoever holds it."""
    by_script = {layout.teardown_script_of(claim): claim for claim in _granted_claims(vm)}
    return [by_script.get(script) for script in _scripts(vm) if _is_teardown(script, layout)]


def _granted_claims(vm: _RecordingVm) -> list[str]:
    """The claim of each claim script ``vm`` ran, in order."""
    claims = [c[1][2] for c in vm.calls if c[0] == "exec" and c[1][:2] == ("bash", "-c") and "it still holds" in c[1][2]]
    return [re.search(r"printf %s (\w+) > \S+/lease/claim", script).group(1) for script in claims]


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

    with pytest.raises(SlotRefused, match=match):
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

    with pytest.raises(ClaimRefused, match="slot s1 of shared box vm-1: it still holds cid-postgres vol-pgdata") as refused:
        await _deploy(stack_layout=SLOT_1, existing_sandbox=vm)

    assert not isinstance(refused.value, SlotContended)

    assert not [c for c in vm.calls if c[0].startswith("load")]
    assert _torn_down(vm) == 0


@pytest.mark.asyncio
async def test_a_slot_another_owner_claimed_is_contended_and_left_as_it_is():
    vm = _box()
    _answering(vm, (75, "another owner claimed it\n", ""), script_with="claimed")

    with pytest.raises(SlotContended, match="another owner claimed it"):
        await _deploy(stack_layout=SLOT_1, existing_sandbox=vm)

    assert not [c for c in vm.calls if c[0].startswith("load")]
    assert _torn_down(vm) == 0


@pytest.mark.parametrize("interruption", [asyncio.CancelledError(), ConnectionError("connection dropped")],
                         ids=["cancelled", "connection dropped"])
@pytest.mark.asyncio
async def test_a_slot_claim_interrupted_after_the_box_granted_it_is_torn_down_under_that_claim(interruption):
    vm = _box()
    plain = vm.exec_with_output
    granted: list[str] = []

    async def exec_with_output(*args):
        if args[:2] == ("bash", "-c") and "/lease/claim" in args[2]:
            vm.calls.append(("exec", args))
            granted.append(re.search(r"printf %s (\w+) > \S+/lease/claim", args[2]).group(1))
            raise interruption
        return await plain(*args)

    vm.exec_with_output = exec_with_output

    with pytest.raises(type(interruption)):
        await _deploy(stack_layout=SLOT_1, existing_sandbox=vm)

    assert [s for s in _scripts(vm) if _is_teardown(s)] == [SLOT_1.teardown_script_of(granted[0])]
    vm.terminate.assert_not_awaited()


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

    assert _teardown_claims(vm) == _granted_claims(vm) != []
    vm.terminate.assert_not_awaited()


@pytest.mark.parametrize("fields", [
    {"index": -1}, {"index": SLOT_COUNT}, {"index": "1"}, {"sandbox_id": ""}, {"box_id": None}, {"sandbox_type": ""},
    {"owner": ""}, {"owner": None}, {"owner": "run 1"}, {"owner": "x" * 129},
], ids=str)
def test_a_slot_handle_refuses_an_index_the_box_has_no_walls_for_or_a_missing_id(fields):
    with pytest.raises((ValueError, TypeError)):
        SharedBoxSlot(**{"sandbox_type": "modal_vm", "sandbox_id": "sb-box", "box_id": "box-1", "index": 1,
                         "owner": "booking-1", **fields})


@pytest.mark.asyncio
async def test_a_slot_deploy_without_an_owner_is_refused_before_the_slot_is_touched():
    vm = _box()

    with pytest.raises(ValueError, match="owner must be"):
        await _deploy(stack_layout=SLOT_1, existing_sandbox=vm, slot_owner=None)

    assert not [c for c in vm.calls if c[0].startswith("load") or c[0] == "script"]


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
        if _is_teardown(script):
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
async def test_a_slot_deploy_cancelled_while_its_tools_are_probed_tears_its_slot_down_and_leaves_the_box_running():
    vm = _box()

    with patch.object(env_gateway_provider, "_probe_tools", AsyncMock(side_effect=asyncio.CancelledError)), \
            pytest.raises(asyncio.CancelledError):
        await _deploy(stack_layout=SLOT_1, existing_sandbox=vm, launch=True)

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

    with pytest.raises(SlotRefused, match="can't deploy into a slot"):
        await env.deploy(slot=SLOT)


@pytest.mark.parametrize("asks, match", [
    ({"sandbox_type": "modal_vm"}, "asks for sandbox type 'modal_vm'"),
    ({"disk_size_gb": 50}, "asks for a 50 GB disk"),
], ids=["sandbox-type", "disk"])
@pytest.mark.asyncio
async def test_a_multi_env_refuses_a_slot_that_would_ignore_its_sandbox_type_or_disk(asks, match):
    env = _multi()

    with patch("agent_env.env.envs.multi_env.deploy_through_provider") as deploy, \
            pytest.raises(SlotRefused, match=match):
        await env.deploy(slot=SLOT, **asks)
    deploy.assert_not_called()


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


async def _deploy_into(slot: SharedBoxSlot, backend: _Backend, launched: dict | None = None, **deploy):
    """``EnvironmentGatewayProvider.deploy(slot=)`` of an env with no store. Given ``launched``, the gateway's launch
    is stood in for, and what it was asked for is kept there."""
    gp = EnvironmentGatewayProvider()

    async def launch(sandbox_provider, env_id, **gateway):
        launched.update(gateway, sandbox_provider=sandbox_provider)
        gp._sandbox, gp._stack_layout = gateway["existing_sandbox"], gateway["stack_layout"]
        gp._slot_claim = "claim-1"
        return MagicMock(gateway_url="https://tunnel-20000")

    if launched is not None:
        gp._launch = launch
    fronted = MagicMock(mcp_servers=[], website_configs=[], names_gateway_on_vm=False, segments=None,
                        browser_apart=False)
    with patch("agent_env.providers.build_sandbox_provider", return_value=backend) as built, \
         patch.object(env_gateway_provider, "_fronted", return_value=fronted), \
         patch("agent_env.providers.env_state.acquire_state_for_deploy", AsyncMock(return_value=None)), \
         patch("agent_env.env.env.Env.get"), patch("agent_env.config.get_config"):
        deployed = await gp.deploy(MagicMock(id="crm", version=1), MagicMock(name="the run's own provider"), slot=slot,
                                   **deploy)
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
    assert launched["slot_owner"] == "booking-1"
    assert StackLayout.from_record(deployed.stack_layout) == SLOT_1
    assert deployed.slot_claim == {"box_id": "box-1", "claim": "claim-1"}
    assert backend.closed == 1


@pytest.mark.asyncio
async def test_a_slot_deploy_asking_for_a_disk_the_box_doesnt_give_is_refused_before_the_box_is_reached():
    backend = _Backend(_box())

    fronted = MagicMock(mcp_servers=[], website_configs=[], segments=None)
    with patch("agent_env.providers.build_sandbox_provider", return_value=backend) as built, \
            patch.object(env_gateway_provider, "_fronted", return_value=fronted), \
            pytest.raises(SlotRefused, match="50 GB disk"):
        await EnvironmentGatewayProvider().deploy(MagicMock(id="crm", version=1), MagicMock(), slot=SLOT,
                                                  disk_size_gb=50)
    built.assert_not_called()
    assert backend.asked == []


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
    """The box's backend as a run's teardown reaches it: ``get_shared_box`` hands out ``box``, or raises ``fails``."""

    ON_THIS_MACHINE = False

    def __init__(self, box: _RecordingVm, fails: Exception | None = None):
        self.box, self.fails = box, fails
        self.asked: list[tuple[str, str]] = []
        self.terminate_sandbox = AsyncMock()

    async def get_sandbox(self, sandbox_id: str):
        return self.box

    async def get_shared_box(self, sandbox_id: str, box_id: str):
        self.asked.append((sandbox_id, box_id))
        if self.fails is not None:
            raise self.fails
        return self.box

    async def close(self) -> None:
        pass


def _slot_env(stack_layout, slot_claim=None, env_id: str = "crm") -> DeployedGatewayEnv:
    return DeployedGatewayEnv(
        env_id=env_id, env_version=1, env_provider_type="gateway", gateway_url="https://g", sandbox_id="sb-box",
        sandbox_type="modal_vm", stack_layout=stack_layout,
        slot_claim={"box_id": "box-1", "claim": "c1"} if slot_claim is None else slot_claim)


def _recorded(stack_layout, slot_claim=None) -> TaskStepContext:
    return TaskStepContext(deployed_envs=[_slot_env(stack_layout, slot_claim)])


def _after_rollback(before: TaskStepContext, after: TaskStepContext) -> TaskStepContext:
    """``after``, marked as a retry's undo marks it when it rolls ``before`` back to it."""
    after.metadata["retry_resets"] = [{"rolled_back_sandboxes": _rolled_back_sandboxes(before.to_dict(),
                                                                                       after.to_dict(), {})}]
    return after


def _rolled_back(context: TaskStepContext, layout: StackLayout, claim: str) -> None:
    """Have ``context`` record that a retry rolled back the deploy into ``layout`` that claimed it as ``claim``."""
    context.metadata["retry_resets"] = [{"rolled_back_sandboxes": {"deployed_envs": [{
        "env_id": "crm", "sandbox_id": "sb-box", "sandbox_type": "modal_vm", "sandbox_ids": {},
        "stack_layout": layout.to_record(), "slot_claim": {"box_id": "box-1", "claim": claim}}]}}]


@pytest.mark.asyncio
async def test_a_runs_teardown_releases_its_slot_of_a_shared_box_rather_than_ending_the_box(monkeypatch):
    vm = _box()
    backend = _TeardownBackend(vm)
    monkeypatch.setattr(teardown, "build_sandbox_provider", lambda sandbox_type: backend)
    context = _recorded(SLOT_1.to_record())

    report = await teardown.tear_down(context, teardown._deployed(context), [], timeout=5)

    assert _torn_down(vm) == 1
    assert backend.asked == [("sb-box", "box-1")]
    backend.terminate_sandbox.assert_not_awaited()
    assert [s.shared_box_slot.layout for s in report.terminated] == [SLOT_1]


@pytest.mark.parametrize("why", ["is gone", "exited with 137"])
@pytest.mark.asyncio
async def test_a_runs_teardown_counts_a_slot_released_when_its_box_is_gone_or_has_exited(monkeypatch, why):
    vm = _box()
    vm.exec_script = AsyncMock(side_effect=RuntimeError("the sandbox has finished"))
    backend = _TeardownBackend(vm, SandboxNotFoundError(f"shared box box-1 (Modal sandbox sb-box) {why}"))
    monkeypatch.setattr(teardown, "build_sandbox_provider", lambda sandbox_type: backend)
    context = _recorded(SLOT_1.to_record())

    report = await teardown.tear_down(context, teardown._deployed(context), [], timeout=5)

    assert ([s.key for s in report.terminated], report.still_up) == (["sb-box#s1#c1"], ())
    assert teardown.recorded_still_up(context) == ()
    vm.exec_script.assert_not_awaited()


@pytest.mark.asyncio
async def test_a_runs_teardown_never_releases_a_slot_on_a_sandbox_that_is_another_box(monkeypatch):
    vm = _box()
    backend = _TeardownBackend(vm, SharedBoxMismatch("sb-box", "box-2", "box-1"))
    monkeypatch.setattr(teardown, "build_sandbox_provider", lambda sandbox_type: backend)
    context = _recorded(SLOT_1.to_record())

    report = await teardown.tear_down(context, teardown._deployed(context), [], timeout=5)

    assert [(s.key, "box-2" in why) for s, why in report.failed] == [("sb-box#s1#c1", True)]
    assert _torn_down(vm) == 0
    assert [s.key for s in teardown.recorded_still_up(context)] == ["sb-box#s1#c1"]


@pytest.mark.parametrize("stack_layout, slot_claim, logged", [
    ({"compose_project": "s1"}, {"box_id": "box-1", "claim": "c1"}, "stack layout can't be read"),
    (SLOT_1.to_record(), {}, "names no shared box and claim"),
    (SLOT_1.to_record(), {"box_id": "box-1", "claim": ""}, "names no shared box and claim"),
], ids=["damaged layout", "no claim", "empty claim"])
@pytest.mark.asyncio
async def test_a_damaged_slot_record_is_never_read_as_a_box_to_end_by_slot(monkeypatch, caplog, stack_layout,
                                                                          slot_claim, logged):
    context = _recorded(stack_layout, slot_claim)

    (recorded,) = teardown._deployed(context)

    assert recorded == RecordedSandbox("sb-box", "modal_vm", "env")
    assert logged in caplog.text


@pytest.mark.asyncio
async def test_a_runs_teardown_releases_a_slot_redeployed_into_the_same_box_after_a_rollback(monkeypatch):
    slot_2 = StackLayout.for_slot(2)
    vm = _box()
    monkeypatch.setattr(teardown, "build_sandbox_provider", lambda sandbox_type: _TeardownBackend(vm))
    context = _recorded(slot_2.to_record(), {"box_id": "box-1", "claim": "c2"})
    _rolled_back(context, SLOT_1, "c1")

    await teardown.tear_down_rolled_back(context)
    report = await teardown.tear_down(context, teardown.recorded_sandboxes(context), [], timeout=5)

    assert (_torn_down(vm), _torn_down(vm, slot_2)) == (1, 1)
    assert [s.shared_box_slot.layout for s in report.terminated] == [slot_2]
    assert teardown.recorded_still_up(context) == ()
    vm.terminate.assert_not_awaited()


@pytest.mark.asyncio
async def test_a_runs_teardown_releases_its_redeploy_into_the_slot_a_rollback_already_released(monkeypatch):
    vm = _box()
    monkeypatch.setattr(teardown, "build_sandbox_provider", lambda sandbox_type: _TeardownBackend(vm))
    context = _recorded(SLOT_1.to_record(), {"box_id": "box-1", "claim": "c2"})
    _rolled_back(context, SLOT_1, "c1")

    rolled_back = await teardown.tear_down_rolled_back(context)
    report = await teardown.tear_down(context, teardown.recorded_sandboxes(context), [], timeout=5)

    assert [s.key for s in rolled_back.terminated] == ["sb-box#s1#c1"]
    assert [s.key for s in report.terminated] == ["sb-box#s1#c2"]
    assert _torn_down(vm) == 2
    assert teardown.recorded_still_up(context) == ()


@pytest.mark.parametrize("survivors", [[], [_slot_env(StackLayout.for_slot(2).to_record(),
                                                         {"box_id": "box-1", "claim": "c2"}, "erp")]],
                         ids=["its only slot on the box", "another of its slots stays on the box"])
@pytest.mark.asyncio
async def test_a_retry_that_rolls_back_a_slot_deploy_releases_that_slot_and_never_ends_the_box(monkeypatch, survivors):
    vm = _box()
    backend = _TeardownBackend(vm)
    backend.terminate_sandbox.side_effect = SharedBoxTerminateRefused("sb-box", "box-1")
    monkeypatch.setattr(teardown, "build_sandbox_provider", lambda sandbox_type: backend)
    before = TaskStepContext(deployed_envs=[_slot_env(SLOT_1.to_record()), *survivors])
    context = _after_rollback(before, TaskStepContext(deployed_envs=list(survivors)))

    report = await teardown.tear_down_rolled_back(context)

    assert ([s.key for s in report.terminated], report.still_up) == (["sb-box#s1#c1"], ())
    assert (_torn_down(vm), _torn_down(vm, StackLayout.for_slot(2))) == (1, 0)
    backend.terminate_sandbox.assert_not_awaited()


_SCRIPT_TIMEOUT_S = 30

_CLAIM_DOCKER = """#!/bin/sh
echo "$*" >> "$DOCKER_LOG"
[ "$1 $2" = "ps -aq" ] && [ -n "$LEFT" ] && echo "$LEFT"
exit 0
"""


_FLOCK = f"""#!{sys.executable}
import fcntl, sys
fcntl.flock(int(sys.argv[-1]), fcntl.LOCK_EX)
"""

_PAUSING_DOCKER = """#!/bin/sh
echo "$*" >> "$DOCKER_LOG"
if [ "$1 $2" = "ps -aq" ]; then
  if mv "$ROOT/pause" "$ROOT/paused" 2>/dev/null; then
    while [ ! -e "$ROOT/go" ]; do sleep 0.02; done
  fi
  cat "$ROOT/left" 2>/dev/null
fi
exit 0
"""


class _LocalBox:
    """A shared box whose claim and teardown scripts run in a local bash under ``root``, standing in for the box's
    /var/lib, /app and /tmp, with a docker that lists ``left`` as the only thing carrying a slot's compose project."""

    sandbox_id = "vm-1"
    mode = "vm"

    def __init__(self, root, docker: str = _CLAIM_DOCKER):
        self.root, self.left = root, ""
        bin_dir = root / "bin"
        bin_dir.mkdir()
        tools = {"docker": docker}
        if shutil.which("flock") is None:
            tools["flock"] = _FLOCK
        for name, body in tools.items():
            (bin_dir / name).write_text(body)
            (bin_dir / name).chmod(0o755)
        self.path = f"{bin_dir}:{os.environ['PATH']}"
        self.log = str(root / "docker.log")

    def removed(self, container: str) -> bool:
        return os.path.exists(self.log) and f"rm -f -v {container}" in open(self.log).read()

    async def exec_with_output(self, *args: str) -> tuple[int, str, str]:
        assert args[:2] == ("bash", "-c")
        rooted = (args[2].replace(CLAIMED_SLOTS_DIR, "{root}/claimed")
                  .replace(" /app/", " {root}/app/").replace(" /tmp/", " {root}/tmp/"))
        assert not any(path in rooted for path in (" /app", " /tmp", "/var/lib")), rooted
        script = rooted.replace("{root}", str(self.root))
        ran = await asyncio.create_subprocess_exec("bash", "-c", script,
                                                   env={"PATH": self.path, "LEFT": self.left, "DOCKER_LOG": self.log,
                                                        "ROOT": str(self.root)},
                                                   stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE,
                                                   start_new_session=True)
        try:
            async with asyncio.timeout(_SCRIPT_TIMEOUT_S):
                stdout, stderr = await ran.communicate()
        except TimeoutError:
            os.killpg(ran.pid, signal.SIGKILL)
            await ran.wait()
            raise
        return ran.returncode, stdout.decode(), stderr.decode()

    async def exec_script(self, script: str, *, max_retries: int = 0) -> str:
        code, stdout, stderr = await self.exec_with_output("bash", "-c", script)
        if code:
            raise RuntimeError(f"script failed ({code}): {stderr}")
        return stdout


async def _claims(box: _LocalBox, *owners: str) -> list[str | None]:
    """Each of ``owners``' claims on slot 1 of ``box``, made at once: its id, or None where it was refused."""
    async def claim(owner: str) -> str | None:
        try:
            return await claim_slot(box, SLOT_1, owner, new_claim())
        except RuntimeError:
            return None
    return list(await asyncio.gather(*(claim(owner) for owner in owners)))


@pytest.mark.parametrize("owners", [[f"booking-{i}" for i in range(8)], ["booking-1"] * 8],
                         ids=["different owners", "one owner"])
@pytest.mark.asyncio
async def test_of_deploys_racing_for_a_slot_exactly_one_claims_it(tmp_path, owners):
    claims = await _claims(_LocalBox(tmp_path), *owners)

    assert len([claim for claim in claims if claim is not None]) == 1


@pytest.mark.asyncio
async def test_a_slot_is_its_first_owners_for_the_boxs_life_who_may_claim_it_again_once_torn_down(tmp_path):
    box = _LocalBox(tmp_path)
    (first,) = await _claims(box, "booking-1")

    assert await _claims(box, "booking-1", "booking-2") == [None, None]
    await tear_down_slot(box, SLOT_1)
    box.left = "cid-postgres"
    with pytest.raises(ClaimRefused, match="it still holds cid-postgres") as refused:
        await claim_slot(box, SLOT_1, "booking-1", new_claim())
    assert not isinstance(refused.value, SlotContended)
    box.left = ""
    other, again = await _claims(box, "booking-2"), await _claims(box, "booking-1")

    assert other == [None]
    assert again[0] is not None and again[0] != first
    with pytest.raises(SlotContended, match="another deploy holds it"):
        await claim_slot(box, SLOT_1, "booking-2", new_claim())
    with pytest.raises(SlotContended, match="another deploy holds it"):
        await claim_slot(box, SLOT_1, "booking-1", new_claim())
    await tear_down_slot(box, SLOT_1, again[0])
    with pytest.raises(SlotContended, match="another owner claimed it"):
        await claim_slot(box, SLOT_1, "booking-2", new_claim())


@pytest.mark.asyncio
async def test_a_slot_deploy_a_retry_rolled_back_leaves_the_slot_for_its_owners_rebuild(monkeypatch, tmp_path):
    box = _LocalBox(tmp_path)
    claim = await claim_slot(box, SLOT_1, "booking-1", new_claim())
    backend = _TeardownBackend(box)
    backend.terminate_sandbox.side_effect = SharedBoxTerminateRefused("sb-box", "box-1")
    monkeypatch.setattr(teardown, "build_sandbox_provider", lambda sandbox_type: backend)
    before = TaskStepContext(deployed_envs=[_slot_env(SLOT_1.to_record(), {"box_id": "box-1", "claim": claim})])
    context = _after_rollback(before, TaskStepContext())

    report = await teardown.tear_down_rolled_back(context)
    again = await claim_slot(box, SLOT_1, "booking-1", new_claim())

    assert report.still_up == ()
    assert again != claim


@pytest.mark.asyncio
async def test_a_stale_teardown_of_a_slot_its_owner_claimed_again_leaves_the_new_stack_running(tmp_path):
    box = _LocalBox(tmp_path)
    first = await claim_slot(box, SLOT_1, "booking-1", new_claim())
    await tear_down_slot(box, SLOT_1, first)
    second = await claim_slot(box, SLOT_1, "booking-1", new_claim())
    box.left = "cid-second"

    await tear_down_slot(box, SLOT_1, first)

    assert not box.removed("cid-second")
    box.left = ""
    with pytest.raises(SlotContended, match="another deploy holds it"):
        await claim_slot(box, SLOT_1, "booking-1", new_claim())
    box.left = "cid-second"
    await tear_down_slot(box, SLOT_1, second)
    assert box.removed("cid-second")


@pytest.mark.asyncio
async def test_a_slot_stays_held_until_every_teardown_of_its_claim_has_finished(tmp_path):
    box = _LocalBox(tmp_path, docker=_PAUSING_DOCKER)
    first = await claim_slot(box, SLOT_1, "booking-1", new_claim())
    (tmp_path / "left").write_text("cid-first")
    (tmp_path / "pause").touch()
    slow = asyncio.create_task(tear_down_slot(box, SLOT_1, first))
    repeat = claim = None
    try:
        async with asyncio.timeout(_SCRIPT_TIMEOUT_S):
            while not (tmp_path / "paused").exists() and not slow.done():
                await asyncio.sleep(0.01)
        assert not slow.done()
        repeat = asyncio.create_task(tear_down_slot(box, SLOT_1, first))
        (tmp_path / "left").write_text("")
        claim = asyncio.create_task(claim_slot(box, SLOT_1, "booking-1", new_claim()))
        await asyncio.wait({repeat, claim}, timeout=1)
        assert not repeat.done() and not claim.done()
    finally:
        (tmp_path / "go").touch()
        await asyncio.gather(slow, *[task for task in (repeat, claim) if task is not None])

    assert claim.result() != first
    with pytest.raises(SlotContended, match="another deploy holds it"):
        await claim_slot(box, SLOT_1, "booking-1", new_claim())


@pytest.mark.asyncio
async def test_a_claim_that_reaches_the_box_after_its_own_teardown_is_never_granted(tmp_path):
    box = _LocalBox(tmp_path)
    late = new_claim()
    await tear_down_slot(box, SLOT_1, late)

    with pytest.raises(SlotContended, match="revoked this claim"):
        await claim_slot(box, SLOT_1, "booking-1", late)

    assert await claim_slot(box, SLOT_1, "booking-1", new_claim()) != late


@pytest.mark.asyncio
async def test_a_slot_another_deploy_holds_is_contended_even_while_its_stack_is_up(tmp_path):
    box = _LocalBox(tmp_path)
    await claim_slot(box, SLOT_1, "booking-1", new_claim())
    box.left = "cid-mcp"

    with pytest.raises(SlotContended, match="another deploy holds it"):
        await claim_slot(box, SLOT_1, "booking-1", new_claim())


@pytest.mark.asyncio
async def test_a_claim_the_box_granted_is_granted_again_when_asked_again(tmp_path):
    box = _LocalBox(tmp_path)
    claim = await claim_slot(box, SLOT_1, "booking-1", new_claim())
    box.left = "cid-mcp"

    assert await claim_slot(box, SLOT_1, "booking-1", claim) == claim


@pytest.mark.parametrize("recorded_claim", [True, False], ids=["its claim", "no claim"])
@pytest.mark.asyncio
async def test_closing_a_handle_reattached_from_an_earlier_deploy_leaves_the_owners_next_stack_running(
        tmp_path, recorded_claim):
    box = _LocalBox(tmp_path)
    first = await claim_slot(box, SLOT_1, "booking-1", new_claim())
    record = _slot_env(SLOT_1.to_record(), {"box_id": "box-1", **({"claim": first} if recorded_claim else {})})
    await tear_down_slot(box, SLOT_1, first)
    await claim_slot(box, SLOT_1, "booking-1", new_claim())
    box.left = "cid-second"
    gp = EnvironmentGatewayProvider()
    with patch("agent_env.providers.build_sandbox_provider",
               return_value=MagicMock(get_sandbox=AsyncMock(return_value=box))):
        await gp._reattach(_multi(), record)

    await gp.close()

    assert not box.removed("cid-second")
    assert gp.sandbox is None


@pytest.mark.asyncio
async def test_a_claim_whose_owner_cant_be_recorded_is_refused_as_that_not_as_another_owners(tmp_path):
    box = _LocalBox(tmp_path)
    (tmp_path / "claimed" / "s1").mkdir(parents=True)
    os.symlink(tmp_path / "nowhere", tmp_path / "claimed" / "s1" / "owner")

    with pytest.raises(ClaimRefused, match="its owner could not be recorded") as refused:
        await claim_slot(box, SLOT_1, "booking-1", new_claim())

    assert not isinstance(refused.value, SlotContended)


@pytest.mark.skipif(not os.path.isdir("/proc/self"), reason="the teardown finds the slot's processes through /proc")
@pytest.mark.asyncio
async def test_a_teardown_kills_a_compose_up_of_the_slot_still_running_on_the_box(tmp_path):
    box = _LocalBox(tmp_path)
    claim = await claim_slot(box, SLOT_1, "booking-1", new_claim())
    app_dir = tmp_path / SLOT_1.app_dir.lstrip("/")
    app_dir.mkdir(parents=True)
    other_dir = tmp_path / SLOT_1.app_dir.lstrip("/")
    other_dir = other_dir.with_name(other_dir.name + "0")
    other_dir.mkdir()
    still_up = await asyncio.create_subprocess_exec("sleep", "300", cwd=app_dir)
    beside = await asyncio.create_subprocess_exec("sleep", "300", cwd=other_dir)
    try:
        await tear_down_slot(box, SLOT_1, claim)

        assert await asyncio.wait_for(still_up.wait(), 5) == -signal.SIGKILL
        assert beside.returncode is None
    finally:
        for proc in (still_up, beside):
            if proc.returncode is None:
                proc.kill()
                await proc.wait()
