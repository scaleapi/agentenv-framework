"""One slot of a shared box: where a run deploys an env, and how it gives the slot back.

A caller that booked slot ``index`` of a box made by ``create_shared_box`` deploys into it with
``MultiEnv.deploy(slot=SharedBoxSlot(...))`` and releases it with ``release_slot``. The framework reattaches the box by its
id and refuses one whose walls it hasn't verified itself (``walls_verified``), one whose slot has no capped cgroup, and a
slot that was ever deployed into before (``claim_slot``).
"""

from __future__ import annotations

import shlex
from dataclasses import dataclass

from agent_env.providers.env_providers.stack_layout import StackLayout
from agent_env.providers.sandbox_providers.sandbox import Sandbox, VmSandbox
from agent_env.providers.sandbox_providers.sandbox_provider import SANDBOX_MODE_VM, SandboxNotFoundError, SandboxProvider
from agent_env.providers.sandbox_providers.shared_box_walls import slot_networks
from agent_env.providers.sandbox_providers.slot_limits import slot_cgroup

TEARDOWN_RETRIES = 2
#: Where a box keeps one directory per slot ever deployed into.
CLAIMED_SLOTS_DIR = "/var/lib/agentenv-slots/claimed"


@dataclass(frozen=True)
class SharedBoxSlot:
    """Slot ``index`` of shared box ``box_id``, the sandbox ``sandbox_id`` that backend ``sandbox_type`` made.

    An index takes one deploy for the box's whole life, a failed one included: the next deploy, a retry's too, books
    another (``claim_slot``)."""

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
    """Tear down ``slot``'s stack, leaving its box and the other slots running. Idempotent: a box that is gone took
    the slot with it. A sandbox that isn't ``slot``'s box raises."""
    from agent_env.providers import build_sandbox_provider

    provider = build_sandbox_provider(slot.sandbox_type)
    try:
        try:
            box = await slot.box(provider)
        except SandboxNotFoundError:
            return
        await tear_down_slot(box, slot.layout)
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


async def claim_slot(sandbox: VmSandbox, layout: StackLayout) -> None:
    """Take slot ``layout`` of shared box ``sandbox`` for one deploy, or raise, leaving the slot as it is: when any
    container, volume or network still carries its compose project, which a deploy would adopt (another run's database
    volume, say), or when the slot was ever claimed before. The claim is a directory made at once, so of two deploys
    racing for a slot only one gets it."""
    project = layout.compose_project
    label = shlex.quote(f"label=com.docker.compose.project={project}")
    claim = shlex.quote(f"{CLAIMED_SLOTS_DIR}/{project}")
    script = "\n".join([
        "set -eu",
        f"left=$(docker ps -aq --filter {label}; docker volume ls -q --filter {label}; "
        f"docker network ls -q --filter {label})",
        '[ -z "$left" ] || { echo "it still holds" $left; exit 1; }',
        f"mkdir -p {shlex.quote(CLAIMED_SLOTS_DIR)}",
        f'mkdir {claim} 2>/dev/null || {{ echo "it was deployed into before"; exit 1; }}',
    ])
    code, stdout, stderr = await sandbox.exec_with_output("bash", "-c", script)
    if code:
        raise RuntimeError(f"Can't deploy into slot {project} of shared box {sandbox.sandbox_id}: "
                           f"{(stdout.strip() or stderr.strip())[-300:]}")


async def check_slot_placement(sandbox: VmSandbox, layout: StackLayout) -> None:
    """Raise unless every container of slot ``layout`` on ``sandbox`` has the slot's cgroup as its parent and each one
    running has processes in its cgroup there, so the slot's caps bind what it runs. Run once its stack is up."""
    cgroup = slot_cgroup(layout.slot_index)
    label = shlex.quote(f"label=com.docker.compose.project={layout.compose_project}")
    script = "\n".join([
        "set -eu",
        f"all=$(docker ps -aq --no-trunc --filter {label})",
        f"running=$(docker ps -q --no-trunc --filter {label})",
        '[ -n "$running" ] || { echo "none of its containers is running"; exit 1; }',
        "for id in $all; do",
        "  parent=$(docker inspect -f '{{.HostConfig.CgroupParent}}' \"$id\")",
        f'  [ "$parent" = {shlex.quote(cgroup)} ] || {{ echo "$id runs in cgroup $parent"; exit 1; }}',
        "done",
        "for id in $running; do",
        f'  [ -n "$(cat /sys/fs/cgroup{cgroup}/$id/cgroup.procs 2>/dev/null)" ] || '
        f'{{ echo "$id has no process in {cgroup}"; exit 1; }}',
        "done",
    ])
    code, stdout, stderr = await sandbox.exec_with_output("bash", "-c", script)
    if code:
        raise RuntimeError(f"Slot {layout.compose_project} on {sandbox.sandbox_id} isn't held by its caps: "
                           f"{(stdout.strip() or stderr.strip())[-300:]}")
