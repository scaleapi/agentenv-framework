"""A fake runner, tasks and requests for the engine's tests: the runner runs nothing, but writes each run's task
instance, result and usage as a real run's would, so the engine reads what it always reads."""

from __future__ import annotations

import asyncio
import itertools
from dataclasses import dataclass, field
from typing import Any, Callable, Optional

from agent_env.eval.engine import EvalRequest
from agent_env.eval.instance import EvalSettings, EvalSource, SourceKind
from agent_env.eval.instance_store import get_eval_instance
from agent_env.runner.runner import RunHandle, Runner, RunRecord, RunStatus
from agent_env.task.store import EVAL_SLOT_KEY, get_task_instance_store, new_instance_id, register_task_instance
from agent_env.task.task import Task
from agent_env.task_step.task_step import TaskStep
from tst.unit.eval.summary.helpers import grade, result

EVAL_ID = "evals/smoke"


class Check(TaskStep):
    """A grade named after the step, as a verifier records one."""

    type = "engine_test_check"
    entity_refs = ()

    def __init__(self, id, version=None, **base):
        super().__init__(id, version, **base)
        self.verifier_id = id

    @classmethod
    def from_dict(cls, data):
        return cls(**cls._base_from_dict(data))

    async def execute(self, context):
        return context


def task(task_id: str, *grades: str, version: int = 1) -> Task:
    return Task(id=task_id, version=version, steps=[Check(name) for name in grades or ("check",)])


def request(*tasks: Task, eval_id: str = EVAL_ID, **settings) -> EvalRequest:
    return EvalRequest(source=EvalSource(SourceKind.EVAL, eval_id, 1), tasks=[(t, False) for t in tasks],
                       settings=EvalSettings(**settings))


def passed(run: "FakeRun") -> dict:
    return result("passed", grades={"check": grade(1.0)})


@dataclass
class FakeRun:
    run_id: str
    instance_id: str
    task_id: str
    task_version: Optional[int]
    metadata: dict
    agent_model: Optional[str]
    instance_status: str
    polls_left: Optional[int]
    status: RunStatus = RunStatus.RUNNING
    error: Optional[str] = None
    slot: dict = field(default_factory=dict)


class FakeRunner(Runner):
    """Each run lasts ``polls`` status reads (None: until cancelled), then records ``outcome(run)`` as its task
    instance's result, None recording none. A cancelled run records the cancelled result and is torn down, unless
    ``ignore_cancel``. ``submit_gate``, when set, holds every submit until it is set. ``settle`` records each ended
    run's ``teardown_usage``, as a teardown that writes after the run is marked ended does."""

    type = "fake"

    def __init__(self, outcome: Callable[[FakeRun], Optional[dict]] = passed, *, polls: Optional[int] = 1,
                 limit: Optional[int] = None, ignore_cancel: bool = False, usage: Optional[list[dict]] = None,
                 submit_gate: Optional[asyncio.Event] = None, teardown_usage: Optional[list[dict]] = None):
        self.outcome, self.polls, self.limit, self.ignore_cancel = outcome, polls, limit, ignore_cancel
        self.usage, self.submit_gate, self.teardown_usage = usage or [], submit_gate, teardown_usage or []
        self.settled: list[str] = []
        self.runs: dict[str, FakeRun] = {}
        self.peak = 0
        self.cancelled: list[str] = []
        self.torn_down: list[str] = []
        self.stopped = False
        self._ids = itertools.count(1)

    @property
    def workers_limit(self) -> Optional[int]:
        return self.limit

    @property
    def submitted(self) -> list[FakeRun]:
        return list(self.runs.values())

    async def submit(self, task_id, task_version=None, *, agent_model=None, agent_artifact_id=None, metadata=None,
                     instance_id=None) -> RunHandle:
        if self.submit_gate is not None:
            await self.submit_gate.wait()
        slot = metadata[EVAL_SLOT_KEY]
        instance_id = new_instance_id(task_id)
        register_task_instance(task_id, task_version, 1, instance_id=instance_id, eval_slot=slot)
        run = FakeRun(f"fake-{next(self._ids)}", instance_id, task_id, task_version, metadata, agent_model,
                      str(get_eval_instance(slot["eval_instance_id"]).status), self.polls, slot=slot)
        self.runs[run.run_id] = run
        self.peak = max(self.peak, sum(not r.status.is_terminal for r in self.runs.values()))
        return RunHandle(run.run_id, instance_id)

    async def status(self, run_id) -> Optional[RunRecord]:
        run = self.runs.get(run_id)
        if run is None:
            return None
        if not run.status.is_terminal and run.polls_left is not None:
            run.polls_left -= 1
            if run.polls_left <= 0:
                self._end(run, self.outcome(run), RunStatus.COMPLETED)
        return RunRecord(run.run_id, self.type, run.task_id, run.task_version, run.instance_id, run.status,
                         error=run.error)

    async def cancel(self, run_id) -> bool:
        run = self.runs.get(run_id)
        if run is None or run.status.is_terminal:
            return False
        self.cancelled.append(run_id)
        if not self.ignore_cancel:
            self._end(run, result("cancelled", cause="cancelled"), RunStatus.CANCELED)
            self.torn_down.append(run_id)
        return True

    async def stop(self) -> None:
        self.stopped = True

    async def settle(self, run_ids) -> None:
        for run_id in run_ids:
            run = self.runs[run_id]
            if run.status.is_terminal and run_id not in self.settled:
                self.settled.append(run_id)
                if self.teardown_usage:
                    get_task_instance_store().record_usage_sync(run.instance_id, [dict(e) for e in self.teardown_usage])

    def end(self, run_id: str, outcome: Optional[dict], status: RunStatus = RunStatus.COMPLETED,
            error: Optional[str] = None) -> None:
        self._end(self.runs[run_id], outcome, status, error)

    def _end(self, run: FakeRun, outcome: Optional[dict], status: RunStatus, error: Optional[str] = None) -> None:
        store = get_task_instance_store()
        if outcome is not None:
            store.record_result_sync(run.instance_id, [outcome])
        if self.usage:
            store.record_usage_sync(run.instance_id, [dict(entry) for entry in self.usage])
        run.status, run.error = status, error


def usage(role: str, model: str, cost: float) -> dict[str, Any]:
    return {"role": role, "model": model, "step_id": "solve", "attempt": 1, "input_tokens": 1000,
            "output_tokens": 100, "total_tokens": 1100, "cost_usd": cost, "cost_status": "priced",
            "cost_source": "litellm@test", "partial": False}
