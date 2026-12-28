"""One slot of a shared box: where a run deploys an env, and how it gives the slot back.

A caller that booked slot ``index`` of a box made by ``create_shared_box`` deploys into it with
``MultiEnv.deploy(slot=SharedBoxSlot(...))`` and releases it with ``release_slot``. The framework reattaches the box by its
id and refuses one whose walls it hasn't verified itself (``walls_verified``), one whose slot has no capped cgroup, and a
slot that another owner claimed or that still holds a stack (``claim_slot``).

A deploy into a slot that raises tells its caller what to do by the error's type. Each leaves the env free to deploy
on a sandbox of its own:

- ``SlotRefused``: refused before the slot was touched, so there is nothing to tear down.
- ``SlotContended``, a ``ClaimRefused``: another owner claimed the slot, another deploy holds it, or a teardown
  already revoked this deploy's claim. The box is sound, and the slot is the other deploy's to tear down.
- Any other error, another ``ClaimRefused`` included: the deploy may have left a stack in the slot, and the box may be
  what failed. Tear the slot down under the deploy's claim (``tear_down_slot_of_box``). A teardown under a claim leaves
  a slot another deploy holds as it is, so it never ends that deploy's stack.

A claim is only known to the process that made it until ``deploy`` returns and its caller records it. If that process
dies first (a worker crash, or a timeout that abandons it), no teardown under a claim can clear the slot: a teardown
under any other claim leaves a held lease as it is. ``release_slot``, or ``tear_down_slot_of_box`` with no claim, which
tear down whoever holds the slot, are then the only way to free it, so whoever books slots must call one when it takes
a slot back from a booking that recorded no claim, and before it books that slot again.
"""

from __future__ import annotations

import re
import secrets
import shlex
from dataclasses import dataclass

from agent_env.providers.env_providers.stack_layout import StackLayout, check_claim
from agent_env.providers.sandbox_providers.sandbox import Sandbox, VmSandbox
from agent_env.providers.sandbox_providers.sandbox_provider import SANDBOX_MODE_VM, SandboxNotFoundError, SandboxProvider
from agent_env.providers.sandbox_providers.shared_box_walls import slot_networks
from agent_env.providers.sandbox_providers.slot_limits import slot_cgroup

TEARDOWN_RETRIES = 2
SLOT_DISK_SIZE_GB = 10
_CLAIM_ID_BYTES = 8
_ERROR_TAIL_CHARS = 300
_OWNER = re.compile(r"[A-Za-z0-9._:-]{1,128}")
_CONTENDED_EXIT = 75


class SlotRefused(ValueError):
    """A deploy into a slot of a shared box, refused because the slot would not honour something the deploy asks for.
    The same deploy may still run on a sandbox of its own. A slot has no disk of its own, so a deploy into one takes
    only ``SLOT_DISK_SIZE_GB``, the deploy default."""


class ClaimRefused(RuntimeError):
    """A slot's claim, refused by its box (``claim_slot``): the box answered, and the slot was left as it is. Unless it
    is a ``SlotContended``, the slot still holds something that a teardown clears: a stack, or an owner the box
    could not record."""


class SlotContended(ClaimRefused):
    """A slot's claim, refused because another owner claimed the slot or another deploy holds its lease. The box
    worked as it should."""


@dataclass(frozen=True)
class SharedBoxSlot:
    """Slot ``index`` of shared box ``box_id``, the sandbox ``sandbox_id`` that backend ``sandbox_type`` made, booked
    by ``owner``, an opaque id of the booking.

    The first claim of an index gives it to its owner for the box's whole life: no other owner ever deploys into it.
    The owner may deploy into it again, a retry rebuilding its stack, once its previous stack there is torn down
    (``claim_slot``)."""

    sandbox_type: str
    sandbox_id: str
    box_id: str
    index: int
    owner: str

    def __post_init__(self) -> None:
        for field, value in (("sandbox_type", self.sandbox_type), ("sandbox_id", self.sandbox_id),
                             ("box_id", self.box_id)):
            if not isinstance(value, str) or not value:
                raise ValueError(f"a shared box slot's {field} must be a non-empty string, got {value!r}")
        check_owner(self.owner)
        slot_networks(self.index)

    @property
    def layout(self) -> StackLayout:
        return StackLayout.for_slot(self.index)

    async def box(self, provider: SandboxProvider) -> VmSandbox:
        """The box, reattached by its id through ``provider``, a ``sandbox_type`` backend: a handle that read for
        itself whether its walls are verified."""
        return await provider.get_shared_box(self.sandbox_id, self.box_id)


def check_owner(owner: object) -> None:
    """Raise unless ``owner`` is an id a slot's claim can keep: 1 to 128 letters, digits, '.', '_', ':' or '-'."""
    if not isinstance(owner, str) or not _OWNER.fullmatch(owner):
        raise ValueError(f"a shared box slot's owner must be 1 to 128 letters, digits, '.', '_', ':' or '-', got {owner!r}")


async def release_slot(slot: SharedBoxSlot) -> None:
    """Tear down ``slot``'s stack, leaving its box and the other slots running. Idempotent: a box that is gone took
    the slot with it. A sandbox that isn't ``slot``'s box raises."""
    from agent_env.providers import build_sandbox_provider

    provider = build_sandbox_provider(slot.sandbox_type)
    try:
        await tear_down_slot_of_box(provider, slot.sandbox_id, slot.box_id, slot.layout)
    finally:
        await provider.close()


async def tear_down_slot_of_box(provider: SandboxProvider, sandbox_id: str, box_id: str, layout: StackLayout,
                                claim: str | None = None) -> None:
    """Tear down slot ``layout`` of shared box ``box_id``, the sandbox ``sandbox_id``, reattached through ``provider``,
    as ``tear_down_slot`` does. A box that is gone or has exited took the slot with it, so that is done; a sandbox that
    isn't that box raises."""
    try:
        box = await provider.get_shared_box(sandbox_id, box_id)
    except SandboxNotFoundError:
        return
    await tear_down_slot(box, layout, claim)


async def tear_down_slot(sandbox: Sandbox, layout: StackLayout, claim: str | None = None) -> None:
    """End one slot's stack on a VM other slots share, leaving the VM and every other slot running. Idempotent, so a
    retry after a dropped connection is safe. Raises for the default stack, or for a sandbox that is not a VM, since
    only a VM holds slots; raises too if the script fails, so the caller never counts a slot gone that isn't. With the
    ``claim`` of the deploy whose stack it ends, a slot another claim now holds is left as it is and counts as done
    (``StackLayout.teardown_script_of``).

    A ``compose up`` of the slot still running on the box, such as one whose local caller was cancelled, is killed
    before anything is listed, so it can't add containers after the script has removed them."""
    if not layout.is_slot:
        raise ValueError("tear_down_slot ends one slot of a shared VM; the default stack ends with its VM")
    if sandbox.mode != SANDBOX_MODE_VM:
        raise ValueError(f"slot {layout.compose_project} can only be on a VM, not a {sandbox.mode} sandbox")
    await sandbox.exec_script(layout.teardown_script_of(claim), max_retries=TEARDOWN_RETRIES)


def new_claim() -> str:
    """A claim's id, made up for one deploy before it claims its slot."""
    return secrets.token_hex(_CLAIM_ID_BYTES)


async def claim_slot(sandbox: VmSandbox, layout: StackLayout, owner: str, claim: str) -> str:
    """Take slot ``layout`` of shared box ``sandbox`` for one deploy by ``owner`` under ``claim`` (``new_claim``) and
    return it; or raise ``ClaimRefused``, leaving the slot as it is: when any container, volume or network still
    carries its compose project, which a deploy would adopt (another run's database volume, say), or, as
    ``SlotContended``, when another owner claimed the slot first or another deploy holds its lease. The owner is
    linked into place whole and only once, and the lease is a directory made at once, so of deploys racing for a slot
    only one gets it, whoever owns them; the lease goes only with the slot's teardown
    (``StackLayout.teardown_script``). It holds the slot's claim lock throughout, as a teardown under a claim does, and
    a claim that teardown revoked is refused, so a claim that reaches the box after its own teardown (its caller
    cancelled) is never granted. A claim the box already granted, asked for again, is granted again. The lease is
    checked before any leftover stack, so a slot another deploy holds is always ``SlotContended``. Any other error
    leaves it unknown whether the box granted the claim; a teardown under ``claim`` ends it either way."""
    check_owner(owner)
    check_claim(claim)
    project = layout.compose_project
    label = shlex.quote(f"label=com.docker.compose.project={project}")
    claim_dir = shlex.quote(layout.claim_dir)
    lease = shlex.quote(f"{layout.claim_dir}/lease")
    script = "\n".join([
        "set -eu",
        f"mkdir -p {claim_dir}",
        f"exec 9>{shlex.quote(layout.claim_lock)}",
        "flock 9",
        f'[ ! -e {shlex.quote(layout.revoked_path(claim))} ] || '
        f'{{ echo "a teardown revoked this claim before the box granted it"; exit {_CONTENDED_EXIT}; }}',
        f'if [ -e {lease} ]; then [ "$(cat {lease}/claim 2>/dev/null)" = {shlex.quote(claim)} ] && exit 0; '
        f'echo "another deploy holds it"; exit {_CONTENDED_EXIT}; fi',
        f"left=$(docker ps -aq --filter {label}; docker volume ls -q --filter {label}; "
        f"docker network ls -q --filter {label})",
        '[ -z "$left" ] || { echo "it still holds" $left; exit 1; }',
        f"offer=$(mktemp {claim_dir}/.owner.XXXXXX)",
        f'printf %s {shlex.quote(owner)} > "$offer"',
        f'linked=$(ln "$offer" {claim_dir}/owner 2>&1) || [ -e {claim_dir}/owner ] || '
        '{ rm -f "$offer"; echo "its owner could not be recorded:" $linked; exit 1; }',
        'rm -f "$offer"',
        f"current=$(cat {claim_dir}/owner)",
        f'[ "$current" = {shlex.quote(owner)} ] || {{ echo "another owner claimed it"; exit {_CONTENDED_EXIT}; }}',
        f'mkdir {lease} 2>/dev/null || {{ echo "another deploy holds it"; exit {_CONTENDED_EXIT}; }}',
        f"printf %s {shlex.quote(claim)} > {lease}/claim",
    ])
    code, stdout, stderr = await sandbox.exec_with_output("bash", "-c", script)
    if code:
        refused = SlotContended if code == _CONTENDED_EXIT else ClaimRefused
        raise refused(f"Can't deploy into slot {project} of shared box {sandbox.sandbox_id}: "
                      f"{(stdout.strip() or stderr.strip())[-_ERROR_TAIL_CHARS:]}")
    return claim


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
                           f"{(stdout.strip() or stderr.strip())[-_ERROR_TAIL_CHARS:]}")
