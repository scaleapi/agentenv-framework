"""``drive``, the blocking entry point: Ctrl-C and SIGTERM sent to the process cancel and tear down the runs in flight
and leave the instance interrupted, a second signal stops the waiting, and an unconfigured LocalRunner runs as many
attempts at once as the eval asks."""

import asyncio
import json
import signal
import subprocess
import sys
import time

import pytest

from agent_env.config.runtime import Config
from agent_env.eval.engine import EvalDriver, drive, plan_eval
from agent_env.eval.instance import ENDED_STATES, EvalInstanceStatus
from agent_env.eval.instance_store import get_eval_instance, get_slots, list_eval_instances
from agent_env.runner.local_runner import LocalRunner
from agent_env.task.task import Task
from agent_env.task_step.task_step import TaskStep
from tst.runner.conformance import child_env
from tst.unit.eval.engine.helpers import Check, FakeRunner, request, task

STARTED_WITHIN_S = 60
OVERLAP = {"now": 0, "peak": 0}


class Overlap(TaskStep):
    """Naps, counting the runs napping at once."""

    type = "engine_test_overlap"
    entity_refs = ()

    @classmethod
    def from_dict(cls, data):
        return cls(**cls._base_from_dict(data))

    async def execute(self, context):
        OVERLAP["now"] += 1
        OVERLAP["peak"] = max(OVERLAP["peak"], OVERLAP["now"])
        await asyncio.sleep(0.3)
        OVERLAP["now"] -= 1
        return context


def _driven(tmp_path, ignore_cancel: bool) -> subprocess.Popen:
    return subprocess.Popen([sys.executable, "-m", "tst.unit.eval.engine.drive_process", str(tmp_path),
                             "1" if ignore_cancel else "0"], cwd=tmp_path, env=child_env(), stdout=subprocess.PIPE,
                            stderr=subprocess.PIPE, text=True)


def _until_marked(child: subprocess.Popen, marker) -> None:
    deadline = time.monotonic() + STARTED_WITHIN_S
    while not marker.exists():
        assert child.poll() is None, child.communicate()[1][-2000:]
        assert time.monotonic() < deadline, f"no {marker.name} within {STARTED_WITHIN_S} s"
        time.sleep(0.05)


def _ended(child: subprocess.Popen) -> dict:
    out, err = child.communicate(timeout=STARTED_WITHIN_S)
    assert child.returncode == 0, err[-2000:]
    return json.loads(out.strip().splitlines()[-1])


@pytest.mark.parametrize("signum", [signal.SIGINT, signal.SIGTERM], ids=["SIGINT", "SIGTERM"])
def test_a_signal_cancels_and_tears_down_the_runs_in_flight_and_leaves_the_instance_interrupted(
        local_stores, tmp_path, signum):
    child = _driven(tmp_path, ignore_cancel=False)
    _until_marked(child, tmp_path / "started")
    child.send_signal(signum)
    ended = _ended(child)

    assert (ended["status"], ended["signum"], ended["stopped"]) == ("interrupted", signum, True)
    assert sorted(ended["cancelled"]) == sorted(ended["torn_down"]) == ["fake-1", "fake-2"]
    stored = get_eval_instance(ended["instance_id"])
    assert (stored.status, stored.driver) == (EvalInstanceStatus.INTERRUPTED, None)
    assert [str(slot.state) for slot in get_slots(ended["instance_id"])] == [
        "cancelled", "cancelled", "planned", "planned"]
    assert stored.final_summary["runs"]["not_run_by_reason"] == {"cancelled": 2, "interrupted": 2}


def test_a_second_signal_stops_waiting_for_runs_that_ignore_the_cancel(local_stores, tmp_path):
    child = _driven(tmp_path, ignore_cancel=True)
    _until_marked(child, tmp_path / "started")
    child.send_signal(signal.SIGINT)
    _until_marked(child, tmp_path / "cancelling")
    time.sleep(0.2)
    assert child.poll() is None
    child.send_signal(signal.SIGINT)
    ended = _ended(child)

    assert (ended["status"], ended["torn_down"], ended["stopped"]) == ("interrupted", [], False)
    slots = get_slots(ended["instance_id"])
    assert [(str(slot.state), slot.result) for slot in slots[:2]] == [("cancelled", None), ("cancelled", None)]
    assert get_eval_instance(ended["instance_id"]).status == EvalInstanceStatus.INTERRUPTED


def test_a_signal_as_the_runner_stops_after_the_release_stopped_nothing(local_stores, monkeypatch, sigint_handled):
    class SignalledAsItStops(FakeRunner):
        async def stop(self):
            signal.raise_signal(signal.SIGINT)
            await asyncio.sleep(0.05)
            await super().stop()

    monkeypatch.setattr(EvalDriver, "POLL_SECONDS", 0.01)
    runner = SignalledAsItStops()
    run = drive(request(task("tasks/a")), runner)

    assert (run.status, run.signum, runner.stopped) == (EvalInstanceStatus.FINISHED, None, True)
    assert get_eval_instance(run.instance_id).status == EvalInstanceStatus.FINISHED


def test_an_unconfigured_local_runner_runs_as_many_attempts_at_once_as_the_eval_asks(local_stores, monkeypatch):
    steps = {**Config().task_step_registry(), Overlap.type: Overlap, Check.type: Check}
    monkeypatch.setattr(Config, "task_step_registry", lambda self: steps)
    monkeypatch.setattr(EvalDriver, "POLL_SECONDS", 0.05)
    tasks = [Task.put(id=f"tasks/overlap-{i}", steps=[Overlap("work", None), Check("check")]) for i in range(4)]
    runner = LocalRunner()

    run = drive(request(*tasks, max_concurrency=4), runner)

    assert (OVERLAP["peak"], runner.workers, run.status) == (4, 4, EvalInstanceStatus.FINISHED)
    slots = get_slots(run.instance_id)
    assert len(slots) == 4 and all(slot.state in ENDED_STATES for slot in slots)


def test_a_configured_local_runner_refuses_more_than_its_workers_before_anything_is_written(local_stores):
    with pytest.raises(ValueError, match="at most 2 runs at once"):
        drive(request(Task.put(id="tasks/one", steps=[]), max_concurrency=3), LocalRunner(workers=2))
    assert list_eval_instances() == []


def test_drive_raises_what_stopped_the_driver_after_releasing_the_instance_interrupted(local_stores, monkeypatch):
    class RefusesTheSecond(FakeRunner):
        async def submit(self, task_id, task_version=None, **kwargs):
            if self.runs:
                raise RuntimeError("the runner is down")
            return await super().submit(task_id, task_version, **kwargs)

    monkeypatch.setattr(EvalDriver, "POLL_SECONDS", 0.01)
    runner = RefusesTheSecond(polls=None)
    with pytest.raises(RuntimeError, match="the runner is down"):
        drive(request(task("tasks/a"), task("tasks/b")), runner)
    [instance] = list_eval_instances()
    assert (instance.status, instance.driver, runner.cancelled, runner.stopped) == (
        EvalInstanceStatus.INTERRUPTED, None, ["fake-1"], True)


@pytest.mark.asyncio
async def test_an_eval_after_one_whose_drive_stopped_the_runner_can_be_cancelled(local_stores, monkeypatch):
    """A process that runs one eval after another stops its runner after each, as drive does; the next eval's cancel
    still reaches its runs and ends its attempts."""

    async def naps(self, context):
        await asyncio.sleep(30)
        return context

    steps = {**Config().task_step_registry(), Overlap.type: Overlap}
    monkeypatch.setattr(Config, "task_step_registry", lambda self: steps)
    monkeypatch.setattr(Overlap, "execute", naps)
    monkeypatch.setattr(EvalDriver, "POLL_SECONDS", 0.05)
    runner = LocalRunner()
    await runner.stop()
    driver = EvalDriver(plan_eval(request(Task.put(id="tasks/naps", steps=[Overlap("work", None)])), runner), runner)
    running = asyncio.ensure_future(driver.run())
    await asyncio.sleep(0.5)
    running.cancel()
    with pytest.raises(asyncio.CancelledError):
        await asyncio.wait_for(running, 10)
    await runner.stop()
    assert [str(slot.state) for slot in get_slots(driver.instance_id)] == ["cancelled"]
