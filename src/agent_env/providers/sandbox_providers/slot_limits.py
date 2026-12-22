"""How big a shared box is, and the hard caps each of its slots runs under.

A box holds ``SharedBoxSize.slots`` slots. Every container of slot ``n`` runs in the cgroup ``slot_cgroup(n)``, which
caps the slot as a whole at the box's ``SlotLimits``: a slot past its memory is OOM-killed inside its own cgroup, and
one past its CPUs is held there, so no slot takes another's memory or CPU. Under gVisor, ``pids.max`` counts the
runsc sandbox's own host threads, not the processes inside the slot, so it is a coarse bound; the memory cap is what
stops a fork bomb. Disk space and disk I/O
are not capped: one slot can still fill the box's disk or slow the others' reads and writes. The box asks Modal for
little and may grow to its limit, every slot's memory plus a host reserve for dockerd and the kernel, so the slots can
never overcommit it.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

from agent_env.providers.sandbox_providers.sandbox import VmSandbox
from agent_env.providers.sandbox_providers.shared_box_walls import SLOT_COUNT, slot_networks

#: The smallest CPU request Modal takes for a sandbox.
MIN_CPU_REQUEST = 0.125
_CGROUP_FS = "/sys/fs/cgroup"
#: The cgroup every slot's own cgroup sits under, as Docker's cgroupfs driver names it.
SLOTS_CGROUP = "/agentenv-slots"
_SLOTS_DIR = f"{_CGROUP_FS}{SLOTS_CGROUP}"
_CPU_PERIOD_US = 100_000
_MIN_CPU_QUOTA_US = 1_000
_CONTROLLERS = "+cpu +memory +pids"


def _positive_int(field: str, value: object) -> None:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ValueError(f"{field} must be a positive int, got {value!r}")


def _positive_number(field: str, value: object) -> None:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value <= 0:
        raise ValueError(f"{field} must be a positive finite number, got {value!r}")


@dataclass(frozen=True)
class SlotLimits:
    """One slot's hard caps, for all its containers together: memory in MiB, CPUs, and processes."""

    memory_mb: int
    cpus: float
    pids: int

    def __post_init__(self) -> None:
        _positive_int("a slot's memory_mb", self.memory_mb)
        _positive_number("a slot's cpus", self.cpus)
        _positive_int("a slot's pids", self.pids)
        if self.cpu_quota_us < _MIN_CPU_QUOTA_US:
            raise ValueError(f"a slot's cpus must be at least {_MIN_CPU_QUOTA_US / _CPU_PERIOD_US}, got {self.cpus}")

    @property
    def cpu_quota_us(self) -> int:
        """The microseconds of CPU the slot may use in each ``_CPU_PERIOD_US``, as cgroup v2's ``cpu.max`` takes them."""
        return round(self.cpus * _CPU_PERIOD_US)


@dataclass(frozen=True)
class SharedBoxSize:
    """A shared box's slots, their caps, and what the box asks Modal for. Its limits follow from the slots, so the
    slots' caps and the host reserve always fit in the box: ``slots x memory_mb + host_reserve_mb`` is its memory
    limit and ``slots x cpus`` its CPU limit, and the requests may be any amount from Modal's minimum up to them."""

    slots: int
    slot_limits: SlotLimits
    host_reserve_mb: int
    memory_request_mb: int
    cpu_request: float = MIN_CPU_REQUEST

    def __post_init__(self) -> None:
        _positive_int("a box's slots", self.slots)
        if not 2 <= self.slots <= SLOT_COUNT:
            raise ValueError(f"a shared box holds 2 to {SLOT_COUNT} slots, got {self.slots}")
        if not isinstance(self.slot_limits, SlotLimits):
            raise ValueError(f"a box's slot_limits must be SlotLimits, got {self.slot_limits!r}")
        _positive_int("a box's host_reserve_mb", self.host_reserve_mb)
        _positive_int("a box's memory_request_mb", self.memory_request_mb)
        _positive_number("a box's cpu_request", self.cpu_request)
        if self.memory_request_mb > self.memory_limit_mb:
            raise ValueError(f"a box's memory request {self.memory_request_mb} MiB is above its limit "
                             f"{self.memory_limit_mb} MiB")
        if not MIN_CPU_REQUEST <= self.cpu_request <= self.cpu_limit:
            raise ValueError(f"a box's cpu request {self.cpu_request} must be from {MIN_CPU_REQUEST} to its limit "
                             f"{self.cpu_limit}")

    @property
    def memory_limit_mb(self) -> int:
        return self.slots * self.slot_limits.memory_mb + self.host_reserve_mb

    @property
    def cpu_limit(self) -> float:
        return self.slots * self.slot_limits.cpus


def slot_cgroup(index: int) -> str:
    """The cgroup every container of slot ``index`` runs in, as Docker's ``cgroup_parent`` takes it."""
    slot_networks(index)
    return f"{SLOTS_CGROUP}/s{index}"


def slot_limits_script(size: SharedBoxSize) -> str:
    """A root shell script that gives each of ``size``'s slots its cgroup, capped at ``size.slot_limits``, under one
    parent capped at all of them together, so a cgroup Docker makes for any other slot is held by the parent too. It
    fails unless the box runs cgroup v2 and Docker's cgroupfs driver, under which ``slot_cgroup`` is a path. Idempotent."""
    limits = size.slot_limits
    caps = {"memory.max": limits.memory_mb * 2**20, "pids.max": limits.pids,
            "cpu.max": f"{limits.cpu_quota_us} {_CPU_PERIOD_US}"}
    total = {"memory.max": size.slots * limits.memory_mb * 2**20, "pids.max": size.slots * limits.pids,
             "cpu.max": f"{size.slots * limits.cpu_quota_us} {_CPU_PERIOD_US}"}
    lines = [
        "set -eu",
        f'[ "$(stat -fc %T {_CGROUP_FS})" = cgroup2fs ] || {{ echo "the box does not run cgroup v2" >&2; exit 1; }}',
        'driver=$(docker info --format "{{.CgroupDriver}}")',
        '[ "$driver" = cgroupfs ] || { echo "dockerd uses the $driver cgroup driver, not cgroupfs" >&2; exit 1; }',
        f"echo '{_CONTROLLERS}' > {_CGROUP_FS}/cgroup.subtree_control",
        f"mkdir -p {_SLOTS_DIR}",
        *(f"echo '{value}' > {_SLOTS_DIR}/{knob}" for knob, value in total.items()),
        f"echo '{_CONTROLLERS}' > {_SLOTS_DIR}/cgroup.subtree_control",
    ]
    for index in range(size.slots):
        cgroup = f"{_SLOTS_DIR}/s{index}"
        lines += [f"mkdir -p {cgroup}", *(f"echo '{value}' > {cgroup}/{knob}" for knob, value in caps.items()),
                  f"[ ! -e {cgroup}/memory.swap.max ] || echo 0 > {cgroup}/memory.swap.max"]
    return "\n".join(lines)


def parse_slot_limits(memory_max: str, cpu_max: str, pids_max: str) -> SlotLimits:
    """The caps a slot's cgroup holds, from its ``memory.max``, ``cpu.max`` and ``pids.max``; raises if any is
    unlimited or unreadable, as a slot must never run uncapped."""
    memory, (quota, _, period), pids = memory_max.strip(), cpu_max.strip().partition(" "), pids_max.strip()
    if "max" in (memory, quota, pids):
        raise ValueError(f"a slot's cgroup is uncapped: memory.max={memory} cpu.max={cpu_max.strip()} pids.max={pids}")
    try:
        return SlotLimits(memory_mb=int(memory) // 2**20, cpus=int(quota) / int(period), pids=int(pids))
    except ValueError as e:
        raise ValueError(f"a slot's cgroup caps can't be read: memory.max={memory!r} cpu.max={cpu_max.strip()!r} "
                         f"pids.max={pids!r}: {e}") from e


async def read_slot_limits(sandbox: VmSandbox, index: int) -> SlotLimits:
    """The caps slot ``index``'s cgroup on ``sandbox`` holds; raises if it has none or any is unlimited."""
    cgroup = f"{_CGROUP_FS}{slot_cgroup(index)}"
    code, stdout, stderr = await sandbox.exec_with_output(
        "cat", f"{cgroup}/memory.max", f"{cgroup}/cpu.max", f"{cgroup}/pids.max")
    if code:
        raise RuntimeError(f"slot {index} has no capped cgroup on {sandbox.sandbox_id}: {stderr.strip()}")
    lines = stdout.splitlines()
    if len(lines) != 3:
        raise RuntimeError(f"slot {index}'s cgroup caps on {sandbox.sandbox_id} read as {stdout!r}")
    try:
        return parse_slot_limits(*lines)
    except ValueError as e:
        raise RuntimeError(f"slot {index} on {sandbox.sandbox_id}: {e}") from e


async def check_box_caps(box: VmSandbox, size: SharedBoxSize) -> None:
    """Raise unless ``box`` has ``size``'s caps as ``slot_limits_script`` wrote them, every slot's and their parent's
    memory, and has at least the CPUs the slots' caps add up to online. Its memory isn't checked against the box's
    limit: a Modal VM's guest starts below it and grows toward it as it's used."""
    code, stdout, stderr = await box.exec_with_output("bash", "-c", f"getconf _NPROCESSORS_ONLN; cat {_SLOTS_DIR}/memory.max")
    online, _, parent_memory = stdout.strip().partition("\n")
    if code or not online.isdigit():
        raise RuntimeError(f"shared box {box.sandbox_id}'s CPUs and caps couldn't be read: {stderr.strip() or stdout!r}")
    if int(online) < math.ceil(size.cpu_limit):
        raise RuntimeError(f"shared box {box.sandbox_id} has {online} CPUs online, fewer than its slots' {size.cpu_limit}")
    if parent_memory.strip() != str(size.slots * size.slot_limits.memory_mb * 2**20):
        raise RuntimeError(f"shared box {box.sandbox_id}'s slots together are capped at {parent_memory.strip()!r} bytes "
                           f"of memory, not {size.slots} x {size.slot_limits.memory_mb} MiB")
    want = size.slot_limits
    for index in range(size.slots):
        have = await read_slot_limits(box, index)
        if (have.memory_mb, have.cpu_quota_us, have.pids) != (want.memory_mb, want.cpu_quota_us, want.pids):
            raise RuntimeError(f"slot {index} of shared box {box.sandbox_id} is capped at {have}, not {want}")
