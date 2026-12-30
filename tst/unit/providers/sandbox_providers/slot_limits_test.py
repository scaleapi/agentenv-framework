"""A shared box's size never lets its slots overcommit it, and each slot runs under the caps its cgroup holds."""

from __future__ import annotations

import subprocess
from pathlib import Path

import pytest

from agent_env.providers.sandbox_providers import slot_limits
from agent_env.providers.sandbox_providers.shared_box_walls import SLOT_COUNT
from agent_env.providers.sandbox_providers.slot_limits import (
    SharedBoxSize,
    SlotLimits,
    check_box_caps,
    parse_slot_limits,
    read_slot_limits,
    slot_cgroup,
    slot_limits_script,
)

LIMITS = SlotLimits(memory_mb=1024, cpus=0.5, pids=512)


def test_a_boxs_limits_are_its_slots_caps_plus_the_host_reserve():
    size = SharedBoxSize(slots=4, slot_limits=LIMITS, host_reserve_mb=768, memory_request_mb=1024)
    assert (size.memory_limit_mb, size.cpu_limit, size.cpu_request) == (4 * 1024 + 768, 2.0, 0.125)


@pytest.mark.parametrize("fields", [
    {"memory_mb": 0}, {"memory_mb": 1.5}, {"memory_mb": True}, {"cpus": 0}, {"cpus": float("inf")}, {"cpus": 0.001},
    {"pids": -1}, {"pids": "512"},
], ids=str)
def test_slot_limits_refuse_a_cap_that_isnt_a_positive_amount(fields):
    with pytest.raises(ValueError):
        SlotLimits(**{"memory_mb": 1024, "cpus": 0.5, "pids": 512, **fields})


@pytest.mark.parametrize("fields, match", [
    ({"slots": 1}, "2 to"), ({"slots": SLOT_COUNT + 1}, "2 to"), ({"host_reserve_mb": 0}, "host_reserve_mb"),
    ({"memory_request_mb": 2 * 1024 + 513}, "above its limit"), ({"cpu_request": 0.1}, "cpu request"),
    ({"cpu_request": 1.5}, "cpu request"), ({"slot_limits": {"memory_mb": 1024}}, "SlotLimits"),
], ids=str)
def test_a_box_size_refuses_requests_past_its_limits_and_slot_counts_its_walls_cant_hold(fields, match):
    with pytest.raises(ValueError, match=match):
        SharedBoxSize(**{"slots": 2, "slot_limits": LIMITS, "host_reserve_mb": 512, "memory_request_mb": 512, **fields})


def test_a_box_may_ask_for_all_of_its_limits():
    size = SharedBoxSize(slots=2, slot_limits=LIMITS, host_reserve_mb=512, memory_request_mb=2560, cpu_request=1.0)
    assert (size.memory_request_mb, size.cpu_request) == (size.memory_limit_mb, size.cpu_limit)


def test_slot_cgroup_refuses_an_index_the_walls_have_no_slot_for():
    assert slot_cgroup(0) == "/agentenv-slots/s0"
    with pytest.raises(ValueError):
        slot_cgroup(SLOT_COUNT)


@pytest.mark.parametrize("files", [
    ("max\n", "50000 100000\n", "512\n"), ("1073741824\n", "max 100000\n", "512\n"), ("1073741824\n", "50000 100000\n", "max\n"),
    ("lots\n", "50000 100000\n", "512\n"),
], ids=["memory", "cpu", "pids", "unreadable"])
def test_a_slot_with_any_cap_unlimited_or_unreadable_is_refused(files):
    with pytest.raises(ValueError, match="uncapped|can't be read"):
        parse_slot_limits(*files)


def _run_on_fake_box(tmp_path: Path, monkeypatch, script_of, *, fs: str = "cgroup2fs", driver: str = "cgroupfs"):
    """Run the script ``script_of()`` builds against a cgroup tree under ``tmp_path``, with ``stat`` and ``docker``
    answering as a box with filesystem ``fs`` and cgroup driver ``driver`` would."""
    root = tmp_path / "cgroup"
    root.mkdir()
    monkeypatch.setattr(slot_limits, "_CGROUP_FS", str(root))
    monkeypatch.setattr(slot_limits, "_SLOTS_DIR", f"{root}{slot_limits.SLOTS_CGROUP}")
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    for name, out in (("stat", fs), ("docker", driver)):
        (bin_dir / name).write_text(f"#!/bin/sh\necho {out}\n")
        (bin_dir / name).chmod(0o755)
    ran = subprocess.run(["bash", "-c", script_of()], env={"PATH": f"{bin_dir}:/usr/bin:/bin"}, capture_output=True,
                         text=True)
    return ran, root / "agentenv-slots"


def test_the_caps_script_caps_each_booked_slot_and_all_of_them_together(tmp_path, monkeypatch):
    size = SharedBoxSize(slots=3, slot_limits=LIMITS, host_reserve_mb=512, memory_request_mb=512)
    ran, slots = _run_on_fake_box(tmp_path, monkeypatch, lambda: slot_limits_script(size))

    assert ran.returncode == 0, ran.stderr
    read = lambda d, knob: (d / knob).read_text().strip()  # noqa: E731
    assert sorted(p.name for p in slots.iterdir() if p.is_dir()) == ["s0", "s1", "s2"]
    for index in range(3):
        caps = parse_slot_limits(*(read(slots / f"s{index}", k) for k in ("memory.max", "cpu.max", "pids.max")))
        assert caps == LIMITS
    assert parse_slot_limits(*(read(slots, k) for k in ("memory.max", "cpu.max", "pids.max"))) == SlotLimits(
        memory_mb=3 * 1024, cpus=1.5, pids=3 * 512)


@pytest.mark.parametrize("box, match", [
    ({"fs": "tmpfs"}, "cgroup v2"), ({"driver": "systemd"}, "systemd cgroup driver"),
], ids=["cgroup v1", "systemd driver"])
def test_the_caps_script_fails_on_a_box_where_a_slot_cgroup_isnt_a_cgroupfs_path(tmp_path, monkeypatch, box, match):
    size = SharedBoxSize(slots=2, slot_limits=LIMITS, host_reserve_mb=512, memory_request_mb=512)
    ran, slots = _run_on_fake_box(tmp_path, monkeypatch, lambda: slot_limits_script(size), **box)

    assert ran.returncode != 0
    assert match in ran.stderr
    assert not slots.exists()


class _Box:
    sandbox_id = "box"

    def __init__(self, answer):
        self.answer = answer
        self.asked = []

    async def exec_with_output(self, *args):
        self.asked.append(args)
        return self.answer


@pytest.mark.asyncio
async def test_reading_a_slots_caps_reads_its_own_cgroup():
    box = _Box((0, "1073741824\n50000 100000\n512\n", ""))
    assert await read_slot_limits(box, 5) == LIMITS
    assert box.asked == [("cat", "/sys/fs/cgroup/agentenv-slots/s5/memory.max", "/sys/fs/cgroup/agentenv-slots/s5/cpu.max",
                          "/sys/fs/cgroup/agentenv-slots/s5/pids.max")]


@pytest.mark.parametrize("answer", [
    (1, "", "cat: No such file or directory"), (0, "1073741824\n", ""), (0, "max\n50000 100000\n512\n", ""),
], ids=["no cgroup", "short read", "uncapped"])
@pytest.mark.asyncio
async def test_a_slot_with_no_capped_cgroup_reads_as_an_error(answer):
    with pytest.raises(RuntimeError, match="slot 5"):
        await read_slot_limits(_Box(answer), 5)


class _CappedBox:
    """A box with ``online`` CPUs whose slots' parent and slots hold ``parent`` and ``slot`` as their caps."""

    sandbox_id = "box"

    def __init__(self, online: str = "2", parent: str = str(2 * 1024 * 2**20), slot: str = "1073741824\n50000 100000\n512\n"):
        self.online, self.parent, self.slot = online, parent, slot

    async def exec_with_output(self, *args):
        if args[0] == "cat":
            return 0, self.slot, ""
        return 0, f"{self.online}\n{self.parent}\n", ""


BOX_SIZE = SharedBoxSize(slots=2, slot_limits=LIMITS, host_reserve_mb=512, memory_request_mb=512)


@pytest.mark.asyncio
async def test_a_box_with_its_caps_and_enough_cpus_online_checks_out():
    await check_box_caps(_CappedBox(online="1"), BOX_SIZE)


@pytest.mark.parametrize("box, match", [
    (_CappedBox(online="0"), "0 CPUs online"),
    (_CappedBox(parent="max"), "slots together are capped at 'max'"),
    (_CappedBox(slot="2147483648\n50000 100000\n512\n"), "slot 0 of shared box box is capped at"),
    (_CappedBox(online="getconf: error"), "couldn't be read"),
], ids=["too few cpus", "parent uncapped", "slot cap differs", "unreadable"])
@pytest.mark.asyncio
async def test_a_box_whose_caps_or_cpus_fall_short_of_its_size_raises(box, match):
    with pytest.raises(RuntimeError, match=match):
        await check_box_caps(box, BOX_SIZE)
