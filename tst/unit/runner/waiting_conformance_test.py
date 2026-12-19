"""The waiting conformance kit (``tst/runner/waiting_conformance.py``) against both kinds of runner: ``LocalRunner``,
whose reviews wait in the run's own process, and a runner that saves waiting runs, whose every pass is a process of its
own that calls ``execute_run(record, suspend_on_wait=True)`` and exits, so each continue plays the run afresh from
what the stores hold."""

import asyncio
import subprocess
import sys
import uuid

import pytest

from agent_env.config.runtime import Config
from agent_env.runner import RunHandle, RunRecord, Runner, RunStatus, cancel_waiting_run, execute_run
from agent_env.runner import store as run_store
from agent_env.runner.local_runner import LocalRunner
from agent_env.task.store import new_instance_id
from tst.runner import conformance, waiting_conformance


class SavingRunner(Runner):
    """Plays each pass of a run in a process of its own, which saves the run when its review waits and exits; a
    continue is a new process for the same run id. Cancels only a waiting run, which no process plays."""

    type = "saving"
    runs_outlive_submitter = True
    saves_waiting_runs = True

    def __init__(self) -> None:
        self.passes: list[subprocess.Popen] = []

    async def submit(self, task_id, task_version=None, *, metadata=None, instance_id=None, **_) -> RunHandle:
        record = run_store.insert_run(RunRecord(
            run_id=f"saving-{uuid.uuid4().hex}", runner=self.type, task_id=task_id, task_version=task_version,
            instance_id=instance_id or new_instance_id(task_id), overrides={"metadata": metadata or {}}))
        self._play(record.run_id)
        return RunHandle(run_id=record.run_id, instance_id=record.instance_id)

    async def status(self, run_id):
        return run_store.get_run(run_id)

    async def cancel(self, run_id):
        return await cancel_waiting_run(run_id)

    async def continue_run(self, run_id):
        record = run_store.get_run(run_id)
        if record is None or record.status is not RunStatus.WAITING:
            return False
        self._play(run_id)
        return True

    def _play(self, run_id: str) -> None:
        self.passes.append(subprocess.Popen(
            [sys.executable, "-m", __name__, run_id], env=conformance.child_env(), start_new_session=True,
            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL))

    def wait_for_passes(self) -> None:
        for process in self.passes:
            try:
                process.wait(timeout=30)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()


def _pass(run_id: str) -> None:
    waiting_conformance.register_steps()
    record = asyncio.run(execute_run(run_store.get_run(run_id), runner_type=SavingRunner.type, suspend_on_wait=True))
    print(f"run {run_id} is {record.status}", flush=True)


@pytest.fixture
def steps(local_stores, monkeypatch):
    registry = {**Config().task_step_registry(), waiting_conformance.Counted.type: waiting_conformance.Counted}
    monkeypatch.setattr(Config, "task_step_registry", lambda self: registry)
    run_store.ensure_indexes()
    return local_stores


@pytest.mark.asyncio
@pytest.mark.parametrize("case", waiting_conformance.CASES, ids=lambda case: case.__name__)
async def test_a_runner_that_saves_waiting_runs_passes_the_waiting_cases(case, steps):
    runner = SavingRunner()
    try:
        await case(runner)
    finally:
        runner.wait_for_passes()


@pytest.mark.asyncio
@pytest.mark.parametrize("case", waiting_conformance.CASES, ids=lambda case: case.__name__)
async def test_the_local_runner_passes_the_waiting_cases(case, steps):
    runner = LocalRunner()
    try:
        await case(runner)
    finally:
        await runner.stop()


if __name__ == "__main__":
    _pass(sys.argv[1])
