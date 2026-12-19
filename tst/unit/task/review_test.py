import asyncio
import json
from concurrent.futures import ThreadPoolExecutor

import pytest

from agent_env.entity.pins import pinned_version
from agent_env.entity.refs import EntityKind
from agent_env.task import StepSuspended, Task
from agent_env.task import store
from agent_env.task.record_writer import flush_run_records
from agent_env.task_step import TaskStepContext
from agent_env.task_step.review_store import get_review_store
from agent_env.task_step.task_steps.review import ReviewAbortedError, ReviewGateBypassError, ReviewTaskStep
from tst.runner.conformance import Step

pytestmark = pytest.mark.asyncio


async def test_only_one_resume_claims_the_waiting_instance_and_old_writes_cannot_pause_it(local_stores):
    task = Task(id="task", version=1, steps=[Step(id="a", version=None), Step(id="b", version=None)])
    context = await task.run(instance_id="i", end_step=1)
    assert flush_run_records(timeout=5)
    before = Task.get_instance("i")
    context.metadata["step_usage"] = {"a": [{"attempt": 0, "role": "solver", "input_tokens": 8}]}
    info = {"kind": "review", "step_id": "b"}
    await store.record_task_waiting("i", "b", context, info, before.attempt_epoch)
    paused = Task.get_instance("i")
    assert paused.status == "waiting"
    assert paused.wait_info == info
    assert paused.waiting_step_id == "b"
    assert paused.completed_at_utc is paused.error is None
    assert paused.context["metadata"]["a"]
    assert paused.completed_steps == before.completed_steps
    assert paused.usage_total["input_tokens"] == 8
    assert paused.run_locks and paused.runtimes

    with ThreadPoolExecutor(max_workers=2) as pool:
        attempts = [pool.submit(store.resume_paused_instance, "i") for _ in range(2)]
    resumed, = [attempt.result() for attempt in attempts if attempt.exception() is None]
    assert resumed.status == "running"
    assert resumed.rev == paused.rev + 1
    assert resumed.attempt_epoch == paused.attempt_epoch + 1
    assert resumed.wait_info is resumed.waiting_step_id is None
    assert resumed.context == paused.context
    assert resumed.completed_steps == paused.completed_steps
    assert resumed.usage == paused.usage
    assert resumed.usage_total == paused.usage_total
    assert resumed.runtimes == paused.runtimes
    assert resumed.run_locks == paused.run_locks
    with pytest.raises(store.SupersededAttemptError):
        await store.record_task_waiting("i", "b", context, info, before.attempt_epoch)
    assert Task.get_instance("i") == resumed


@pytest.mark.parametrize("skip", [{"start_step": 2}, {"completed_step_ids": {"gate", "middle"}}])
@pytest.mark.parametrize("decision", [None, "awaiting", "abort", "reject", "canceled"])
async def test_skipping_a_transitive_review_requires_a_stored_decision(local_stores, skip, decision):
    task = Task("task", 1, steps=[
        ReviewTaskStep("gate", None),
        Step(id="middle", version=None, depends_on=["gate"]),
        Step(id="last", version=None, depends_on=["middle"]),
    ])
    reviews = get_review_store()
    if decision:
        reviews.put_awaiting("i", "gate")
        if decision == "canceled":
            reviews.cancel_awaiting("i", "gate")
        elif decision != "awaiting":
            reviews.record_decision("i", "gate", decision)
    context_json = '{"metadata": {"review_decisions": {"gate": {"decision": "approve"}}}}'
    context = TaskStepContext.from_dict(json.loads(context_json))
    with pytest.raises(ReviewGateBypassError, match="gate"):
        await task.run(instance_id="i", context=context, **skip)
    assert "last" not in context.metadata
    assert store.find_task_instance("i") is None


@pytest.mark.parametrize("decision", ["continue", "approve", "revise"])
async def test_stored_decision_permits_skipping_the_review(local_stores, decision):
    task = Task("task", 1, steps=[ReviewTaskStep("gate", None), Step(id="last", version=None)])
    reviews = get_review_store()
    reviews.put_awaiting("i", "gate")
    reviews.record_decision("i", "gate", decision, edits={"text": b"verified"})
    context = TaskStepContext(metadata={"review_decisions": {"gate": {"edits": {"text": "unverified"}}}})
    await task.run(instance_id="i", start_step=1, context=context)
    assert context.metadata["last"]
    assert context.metadata["review_decisions"]["gate"]["edits"][0]["path"] == "text"


async def test_a_skipped_unrelated_review_does_not_block_an_independent_step(local_stores):
    task = Task("task", 1, steps=[
        Step(id="first", version=None), ReviewTaskStep("gate", None, depends_on=[]),
        Step(id="independent", version=None, depends_on=["first"]),
    ])
    context = await task.run(instance_id="i", completed_step_ids={"gate"})
    assert context.metadata["first"] and context.metadata["independent"]
    assert Task.get_instance("i").status == "completed"


@pytest.mark.parametrize("parallel_review", [False, True])
async def test_resume_runs_only_unfinished_steps_and_passes_review_edits_to_the_join(local_stores, parallel_review):
    gate_started = asyncio.Event()
    completed = []
    seen = []

    class Branch(Step):
        async def execute(self, context):
            if self.id == "b" and parallel_review:
                await asyncio.wait_for(gate_started.wait(), timeout=5)
                await asyncio.sleep(0)
            if self.id == "c":
                assert pinned_version(EntityKind.ENV, "workspace", None) == 3
                seen.append(context.metadata["review_decisions"]["gate"])
            return await super().execute(context)

    def on_start(index, total, step, context):
        if step.id == "gate":
            gate_started.set()

    def on_complete(index, total, step, context, duration):
        completed.append(step.id)

    a = Branch(id="a", version=None, depends_on=[])
    b = Branch(id="b", version=None, depends_on=[])
    gate = ReviewTaskStep("gate", None, depends_on=["a"] if parallel_review else ["a", "b"])
    c = Branch(id="c", version=None, depends_on=["gate", "b"], needs=["a", "b"])
    task = Task("task", 1, steps=[a, gate, b, c] if parallel_review else [a, b, gate, c])
    context = TaskStepContext(metadata={
        "_suspend_on_wait": True, "user_overrides": {"pins": {"env": {"workspace": 3}}},
    })
    with pytest.raises(StepSuspended) as paused:
        await task.run(instance_id="i", context=context, on_step_start=on_start, on_step_complete=on_complete)
    instance = Task.get_instance("i")
    assert instance.status == "waiting"
    assert instance.waiting_step_id == "gate"
    assert instance.wait_info == paused.value.to_dict()
    assert instance.error is instance.completed_at_utc is None
    assert instance.result == []
    assert "failed_steps" not in instance.context["metadata"]
    assert "_suspend_on_wait" not in instance.context["metadata"]
    assert {entry.step_id for entry in instance.completed_steps} == {"a", "b"}
    assert sorted(completed) == ["a", "b"]
    assert not seen

    details = dict(comment="Change the ending", values={"score": 3}, edits={"ending": b"updated"})
    get_review_store().record_decision("i", "gate", "revise", **details)
    await task.run(instance_id="i", on_step_complete=on_complete)
    final = Task.get_instance("i")
    assert final.status == "completed"
    assert final.waiting_step_id is final.wait_info is None
    assert final.attempt_epoch == instance.attempt_epoch + 1
    assert sorted(completed) == ["a", "b", "c", "gate"]
    assert len(seen) == 1
    assert seen[0]["values"] == details["values"]
    assert seen[0]["comment"] == details["comment"]
    assert seen[0]["edits"][0]["path"] == next(iter(details["edits"]))
    assert final.context["metadata"]["review_decisions"]["gate"] == seen[0]


@pytest.mark.parametrize("decision", ["abort", "reject"])
async def test_a_halt_decision_stops_the_task_even_if_step_errors_are_tolerated(local_stores, decision):
    task = Task("task", 1, steps=[
        ReviewTaskStep("gate", None, fail_task_on_error=False), Step(id="c", version=None),
    ])
    with pytest.raises(StepSuspended):
        await task.run(instance_id="i", context=TaskStepContext(metadata={"_suspend_on_wait": True}))
    get_review_store().record_decision("i", "gate", decision)
    with pytest.raises(ReviewAbortedError):
        await task.run(instance_id="i")
    instance = Task.get_instance("i")
    assert instance.status == "failed"
    assert "c" not in instance.context["metadata"]
    assert instance.context["metadata"]["review_decisions"]["gate"]["decision"] == "abort"


async def test_a_skipped_middle_step_cannot_release_work_behind_a_pending_review(local_stores):
    task = Task("task", 1, steps=[
        ReviewTaskStep("gate", None),
        Step(id="middle", version=None, depends_on=["gate"]),
        Step(id="last", version=None, depends_on=["middle"]),
    ])
    context = TaskStepContext(metadata={"_suspend_on_wait": True})
    with pytest.raises(StepSuspended):
        await task.run(instance_id="i", context=context, completed_step_ids={"middle"})
    assert "last" not in context.metadata
    get_review_store().record_decision("i", "gate", "approve")
    resumed = await task.run(instance_id="i")
    assert resumed.metadata["last"]


async def test_parallel_reviews_keep_their_own_deadlines_and_only_release_the_join_once(local_stores):
    task = Task("task", 1, steps=[
        ReviewTaskStep("first", None, depends_on=[]), ReviewTaskStep("second", None, depends_on=[]),
        Step(id="join", version=None, depends_on=["first", "second"]),
    ])
    reviews = get_review_store()
    with pytest.raises(StepSuspended) as first:
        await task.run(instance_id="i", context=TaskStepContext(metadata={"_suspend_on_wait": True}))
    assert first.value.to_dict()["steps"] == ["first", "second"]
    deadline = reviews.get("i", "second")["deadline"]
    reviews.set_decision("i", "first", verdict="approve")
    ctx = TaskStepContext.from_dict(Task.get_instance("i").context)
    ctx.metadata["_suspend_on_wait"] = True
    with pytest.raises(StepSuspended) as second:
        await task.run(instance_id="i", context=ctx)
    assert second.value.step_id == "second"
    assert second.value.payload["deadline"] == deadline
    assert "join" not in ctx.metadata
    reviews.set_decision("i", "second", verdict="revise")
    done = await task.run(instance_id="i")
    assert done.metadata["join"]
    assert {k: v["verdict"] for k, v in done.metadata["review_decisions"].items()} == {
        "first": "approve", "second": "revise",
    }


async def test_a_tolerated_failure_is_complete_when_a_sibling_waits(local_stores):
    attempts = []

    class Checks(Step):
        async def execute(self, context):
            attempts.append(self.id)
            raise ValueError("optional check failed")

    task = Task("task", 1, steps=[
        Checks(id="check", version=None, depends_on=[], fail_task_on_error=False),
        ReviewTaskStep("gate", None, depends_on=[]), Step(id="done", version=None),
    ])
    with pytest.raises(StepSuspended):
        await task.run(instance_id="i", context=TaskStepContext(metadata={"_suspend_on_wait": True}))
    get_review_store().set_decision("i", "gate", verdict="approve")
    done = await task.run(instance_id="i")
    assert attempts == ["check"]
    assert done.metadata["done"] and done.metadata["failed_steps"][0]["step_id"] == "check"
