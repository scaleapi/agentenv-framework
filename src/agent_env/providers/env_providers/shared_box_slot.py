"""One slot of a shared box: where a run deploys an env, and how it gives the slot back.

A caller that booked slot ``index`` of a box made by ``create_shared_box`` deploys into it with
``MultiEnv.deploy(slot=SharedBoxSlot(...))`` and releases it with ``release_slot``. The framework reattaches the box by its
id and refuses one whose walls it hasn't verified itself (``walls_verified``), and one whose slot has no capped cgroup.
"""

from __future__ import annotations

from dataclasses import dataclass

from agent_env.providers.env_providers.stack_layout import StackLayout
from agent_env.providers.sandbox_providers.sandbox import Sandbox, VmSandbox
from agent_env.providers.sandbox_providers.sandbox_provider import SANDBOX_MODE_VM, SandboxProvider
from agent_env.providers.sandbox_providers.shared_box_walls import slot_networks

TEARDOWN_RETRIES = 2


@dataclass(frozen=True)
class SharedBoxSlot:
    """Slot ``index`` of shared box ``box_id``, the sandbox ``sandbox_id`` that backend ``sandbox_type`` made."""

    sandbox_type: str
    sandbox_id: str
    box_id: str
    index: int

    def __post_init__(self) -> None:
        for field, value in (("sandbox_type", self.sandbox_type), ("sandbox_id", self.sandbox_id),
                             ("box_id", self.box_id)):
            if not isinstance(value, str) or not value:
                raise ValueError(f"a shared box slot's {field} must be a non-empty string, got {value!r}")
        slot_networks(self.index)

    @property
    def layout(self) -> StackLayout:
        return StackLayout.for_slot(self.index)

    async def box(self, provider: SandboxProvider) -> VmSandbox:
        """The box, reattached by its id through ``provider``, a ``sandbox_type`` backend: a handle that read for
        itself whether its walls are verified."""
        return await provider.get_shared_box(self.sandbox_id, self.box_id)


async def release_slot(slot: SharedBoxSlot) -> None:
    """Tear down ``slot``'s stack, leaving its box and the other slots running. Idempotent."""
    from agent_env.providers import build_sandbox_provider

    provider = build_sandbox_provider(slot.sandbox_type)
    try:
        await tear_down_slot(await slot.box(provider), slot.layout)
    finally:
        await provider.close()


async def tear_down_slot(sandbox: Sandbox, layout: StackLayout) -> None:
    """End one slot's stack on a VM other slots share, leaving the VM and every other slot running. Idempotent, so a
    retry after a dropped connection is safe. Raises for the default stack, or for a sandbox that is not a VM, since
    only a VM holds slots; raises too if the script fails, so the caller never counts a slot gone that isn't.

    The caller must first cancel or await the slot's own deploy: a ``compose up`` still running can create containers
    after the script has listed them, and the slot would be counted gone while it still holds its ports."""
    if not layout.is_slot:
        raise ValueError("tear_down_slot ends one slot of a shared VM; the default stack ends with its VM")
    if sandbox.mode != SANDBOX_MODE_VM:
        raise ValueError(f"slot {layout.compose_project} can only be on a VM, not a {sandbox.mode} sandbox")
    await sandbox.exec_script(layout.teardown_script, max_retries=TEARDOWN_RETRIES)
