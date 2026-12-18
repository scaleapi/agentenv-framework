"""Backend-neutral Runner conformance: what ``task run``, ``eval run`` and the explorer rely on from any ``[runner]``.

Each case is ``await case(runner)`` on a runner the caller never started, as the CLI holds one, and stops after.
The cases store their tasks with ``Task.put`` and read the run index and the task instances, so the runner's worker
must share the caller's stores, have ``Step`` in its task-step registry and ``Provider`` in its sandbox registry under
``Provider.type``, as ``register_step`` puts them. A run's teardown terminates the sandboxes ``Step`` records through
``Provider``, which records each id in the stores. One case submits from a second process,
``python -m tst.runner.conformance``, which builds the configured ``[runner]`` and exits as soon as its run starts, so
the runner under test must be the configured one. Every runner must pass every case in ``CASES``.
"""

import asyncio
import os
import sys
import time
import uuid
from pathlib import Path

from agent_env.config import get_config
from agent_env.config.runtime import Config
from agent_env.providers.sandbox_providers.sandbox_provider import SANDBOX_MODE_CONTAINER, SandboxProvider
from agent_env.runner import store as run_store
from agent_env.runner.runner import KEEP_KEY, RunStatus
from agent_env.store import Filter
from agent_env.task import Task
from agent_env.task.store import find_task_instance
from agent_env.task_step.context import DeployedSandbox
from agent_env.task_step.task_step import TaskStep

ENDED_WITHIN_SECONDS = 60
POLL_SECONDS = 0.05
# How long the step a submitter stops under naps, and so how long a run that outlives it takes to end.
OUTLIVED_NAP_SECONDS = 1
# How long after a kept run ends a case waits for a teardown that must not come.
KEPT_WAIT_SECONDS = 1
ATTEMPTS_COLLECTION = "runner_conformance_attempts"
SANDBOXES_COLLECTION = "runner_conformance_sandboxes"
_RUN_ID = "run_id="
_REPO = Path(__file__).resolve().parents[2]


class Provider(SandboxProvider):
    """The provider of ``Step``'s sandboxes: terminating one records its id, so a case sees a teardown without a real
    sandbox."""

    type = "runner_conformance"

    async def terminate_sandbox(self, sandbox_id):
        _record(terminated=sandbox_id)


class Step(TaskStep):
    """Naps ``nap`` seconds, fails unless the run's metadata sets each key in ``needs``, and records that it ran
    under its id. With ``flaky`` set it records each attempt under that marker, and its first attempt fails as an
    infrastructure failure does, with a ConnectionError. With ``sandbox`` set it first deploys a ``Provider`` sandbox
    of that id."""

    type = "runner_conformance"
    entity_refs = ()

    def __init__(self, nap=0, needs=(), flaky=None, sandbox=None, **base):
        super().__init__(**base)
        self.nap, self.needs, self.flaky, self.sandbox = nap, list(needs), flaky, sandbox

    @classmethod
    def from_dict(cls, data):
        return cls(**cls._base_from_dict(data), nap=data.get("nap", 0), needs=data.get("needs", []),
                   flaky=data.get("flaky"), sandbox=data.get("sandbox"))

    def to_dict(self):
        return {**super().to_dict(), "nap": self.nap, "needs": self.needs, "flaky": self.flaky, "sandbox": self.sandbox}

    async def execute(self, context):
        if self.sandbox:
            context.deployed_sandboxes.append(DeployedSandbox(
                sandbox_name=self.id, sandbox_id=self.sandbox, sandbox_mode=SANDBOX_MODE_CONTAINER,
                sandbox_type=Provider.type))
            _record(deployed=self.sandbox)
        if self.flaky:
            get_config().get_document_store().insert(ATTEMPTS_COLLECTION, {"flaky": self.flaky})
            if _attempts(self.flaky) == 1:
                raise ConnectionError("the conformance step's first attempt lost its connection")
        await asyncio.sleep(self.nap)
        if missing := [key for key in self.needs if not context.metadata.get(key)]:
            raise RuntimeError(f"conformance step needs {missing}")
        context.metadata[self.id] = True
        return context


async def a_run_completes_and_is_recorded_under_its_handle(runner):
    task = _put(Step(id="a", version=None))
    handle = await runner.submit(task.id, task.version, metadata={"carried": "yes"})
    record = await _until_ended(runner, handle.run_id)
    saved = run_store.get_run(handle.run_id)
    for record in (record, saved):
        assert (record.status, record.run_id, record.instance_id, record.task_id) == (
            RunStatus.COMPLETED, handle.run_id, handle.instance_id, task.id)
    metadata = find_task_instance(handle.instance_id).context["metadata"]
    assert (metadata["workflow_id"], metadata["carried"], metadata["a"]) == (handle.run_id, "yes", True)


async def a_run_whose_step_fails_fails_with_its_error(runner):
    task = _put(Step(id="a", version=None, needs=["never"]))
    handle = await runner.submit(task.id, task.version)
    record = await _until_ended(runner, handle.run_id)
    saved = run_store.get_run(handle.run_id)
    for record in (record, saved):
        assert record.status is RunStatus.FAILED and "conformance step needs ['never']" in record.error


async def a_cancelled_run_ends_canceled(runner):
    task = _put(Step(id="a", version=None, nap=10 * ENDED_WITHIN_SECONDS))
    handle = await runner.submit(task.id, task.version)
    await _until(runner, handle.run_id, lambda record: record.status is not RunStatus.QUEUED)
    assert await runner.cancel(handle.run_id) is True
    assert (await _until_ended(runner, handle.run_id)).status is RunStatus.CANCELED
    assert run_store.get_run(handle.run_id).status is RunStatus.CANCELED


async def a_run_given_an_instance_continues_it_from_start_step(runner):
    task = _put(Step(id="a", version=None, needs=["first"]), Step(id="b", version=None, needs=["a", "resumed"]))
    first = await runner.submit(task.id, task.version, metadata={"first": True})
    assert (await _until_ended(runner, first.run_id)).status is RunStatus.FAILED
    handle = await runner.submit(task.id, task.version, instance_id=first.instance_id,
                                 metadata={"start_step": 1, "first": False, "resumed": True})
    assert handle.instance_id == first.instance_id
    assert (await _until_ended(runner, handle.run_id)).status is RunStatus.COMPLETED


async def a_run_it_does_not_have_or_that_ended_cannot_be_cancelled(runner):
    task = _put(Step(id="a", version=None))
    handle = await runner.submit(task.id, task.version)
    await _until_ended(runner, handle.run_id)
    assert await runner.cancel(handle.run_id) is False
    assert await runner.cancel(f"no-such-run-{uuid.uuid4().hex}") is False
    assert await runner.status(f"no-such-run-{uuid.uuid4().hex}") is None


async def a_run_outlives_its_submitter_only_when_the_runner_says_so(runner):
    """Submitted by a process that exits as soon as the run starts, as a killed eval driver does: a runner whose runs
    outlive their submitter finishes the run, so an eval resumed later reattaches to it; any other never finishes it,
    so the eval submits it again."""
    task = _put(Step(id="a", version=None, nap=OUTLIVED_NAP_SECONDS))
    run_id = await _submit_from_a_process_that_exits(task, runner)
    if runner.runs_outlive_submitter:
        assert (await _until_ended(runner, run_id)).status is RunStatus.COMPLETED
    else:
        await asyncio.sleep(2 * OUTLIVED_NAP_SECONDS)
        assert (await runner.status(run_id)).status is not RunStatus.COMPLETED


async def a_run_is_retried_after_an_infrastructure_failure_only_when_the_runner_says_so(runner):
    """A runner that retries infrastructure failures runs a run again after one, so the eval engine adds no attempt
    of its own; any other ends the run failed after one attempt, so the engine's attempt is the only one."""
    marker = uuid.uuid4().hex
    task = _put(Step(id="a", version=None, flaky=marker))
    handle = await runner.submit(task.id, task.version)
    record = await _until_ended(runner, handle.run_id)
    if runner.retries_infra:
        assert record.status is RunStatus.COMPLETED and _attempts(marker) >= 2
    else:
        assert (record.status, _attempts(marker)) == (RunStatus.FAILED, 1)
        assert "ConnectionError" in record.error


async def a_kept_run_that_ends_on_its_own_is_left_up(runner):
    """Passed or failed, a kept run is left up for whoever submitted it to tear down."""
    passed, failed = uuid.uuid4().hex, uuid.uuid4().hex
    handles = [await runner.submit(task.id, task.version, metadata={KEEP_KEY: True}) for task in (
        _put(Step(id="a", version=None, sandbox=passed)),
        _put(Step(id="a", version=None, sandbox=failed, needs=["never"])))]
    assert [(await _until_ended(runner, handle.run_id)).status for handle in handles] == [
        RunStatus.COMPLETED, RunStatus.FAILED]
    await asyncio.sleep(KEPT_WAIT_SECONDS)
    assert not any(_recorded(terminated=sandbox) for sandbox in (passed, failed))


async def a_kept_run_that_is_cancelled_is_torn_down(runner):
    sandbox = uuid.uuid4().hex
    task = _put(Step(id="a", version=None, sandbox=sandbox, nap=10 * ENDED_WITHIN_SECONDS))
    handle = await runner.submit(task.id, task.version, metadata={KEEP_KEY: True})
    await _eventually(lambda: _recorded(deployed=sandbox), f"run {handle.run_id} never deployed its sandbox")
    assert await runner.cancel(handle.run_id) is True
    assert (await _until_ended(runner, handle.run_id)).status is RunStatus.CANCELED
    await _eventually(lambda: _recorded(terminated=sandbox), f"cancelled run {handle.run_id} was never torn down")


CASES = [
    a_run_completes_and_is_recorded_under_its_handle,
    a_run_whose_step_fails_fails_with_its_error,
    a_cancelled_run_ends_canceled,
    a_run_given_an_instance_continues_it_from_start_step,
    a_run_it_does_not_have_or_that_ended_cannot_be_cancelled,
    a_run_outlives_its_submitter_only_when_the_runner_says_so,
    a_run_is_retried_after_an_infrastructure_failure_only_when_the_runner_says_so,
    a_kept_run_that_ends_on_its_own_is_left_up,
    a_kept_run_that_is_cancelled_is_torn_down,
]


def _put(*steps) -> Task:
    return Task.put(id=f"runner-conformance-{uuid.uuid4().hex[:12]}", steps=list(steps))


async def _until_ended(runner, run_id):
    return await _until(runner, run_id, lambda record: record.status.is_terminal)


async def _submit_from_a_process_that_exits(task, runner) -> str:
    """The run id a second process submitted ``task`` under, with a runner of ``runner``'s type, before it exited."""
    process = await asyncio.create_subprocess_exec(
        sys.executable, "-m", "tst.runner.conformance", type(runner).__module__, type(runner).__qualname__, task.id,
        str(task.version), stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE, env=child_env())
    out, err = await asyncio.wait_for(process.communicate(), ENDED_WITHIN_SECONDS)
    assert process.returncode == 0, err.decode()[-2000:]
    return next(line for line in out.decode().splitlines() if line.startswith(_RUN_ID)).removeprefix(_RUN_ID)


async def _submit_and_leave(module: str, qualname: str, task_id: str, task_version: int) -> None:
    """Submit with the configured runner, which must be of the class the caller named, wait until the run starts,
    then exit at once: no ``stop()``, no cleanup."""
    runner = get_config().get_runner()
    named = f"{module}:{qualname}"
    if f"{type(runner).__module__}:{type(runner).__qualname__}" != named:
        sys.exit(f"the configured [runner] is {type(runner).__qualname__}, not {named}: configure the runner under test")
    handle = await runner.submit(task_id, task_version)
    await _until(runner, handle.run_id, lambda record: record.status is not RunStatus.QUEUED)
    print(f"{_RUN_ID}{handle.run_id}", flush=True)
    os._exit(0)


def child_env() -> dict[str, str]:
    """This process's environment, with the repository on ``PYTHONPATH`` so a child can import ``tst``."""
    return {**os.environ, "PYTHONPATH": os.pathsep.join(filter(None, (str(_REPO), os.environ.get("PYTHONPATH"))))}


def register_step() -> None:
    """Put ``Step`` in this process's task-step registry and ``Provider`` in its sandbox registry."""
    steps = {**Config().task_step_registry(), Step.type: Step}
    sandboxes = {**Config().sandbox_registry(), Provider.type: {"impl": Provider}}
    Config.task_step_registry = lambda self: steps
    Config.sandbox_registry = lambda self: sandboxes


def _attempts(marker: str) -> int:
    return get_config().get_document_store().count(ATTEMPTS_COLLECTION, Filter.of(flaky=marker))


def _record(**event) -> None:
    get_config().get_document_store().insert(SANDBOXES_COLLECTION, event)


def _recorded(**event) -> bool:
    return get_config().get_document_store().count(SANDBOXES_COLLECTION, Filter.of(**event)) > 0


async def _eventually(check, failure: str) -> None:
    deadline = time.monotonic() + ENDED_WITHIN_SECONDS
    while not check():
        assert time.monotonic() < deadline, failure
        await asyncio.sleep(POLL_SECONDS)


async def _until(runner, run_id, done):
    deadline = time.monotonic() + ENDED_WITHIN_SECONDS
    while (record := await runner.status(run_id)) is None or not done(record):
        assert time.monotonic() < deadline, f"run {run_id} is still {record and record.status}"
        await asyncio.sleep(POLL_SECONDS)
    return record


if __name__ == "__main__":
    register_step()
    asyncio.run(_submit_and_leave(sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4])))
