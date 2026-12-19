"""A review in a run that a runner saves while it waits (``play_record(suspend_on_wait=True)``), on the local stores:
the decision continues the run from its stored context, a later step of the same task and a later task read the
verdict, comment, form values and the bytes of each edited file, ``reject`` and a passed deadline end it, and no run
starts past a review whose decision the store doesn't hold."""

import uuid

import pytest

from agent_env.artifact import FileArtifactUniverse
from agent_env.config import get_config
from agent_env.config.runtime import Config
from agent_env.runner import RunRecord, RunStatus
from agent_env.runner import execution as execute_module
from agent_env.runner import store as run_store
from agent_env.store import Filter
from agent_env.task import SkipRefusedError, Task
from agent_env.task.store import find_task_instance, new_instance_id
from agent_env.task.teardown import TeardownReport
from agent_env.task_step.context import TaskStepContext
from agent_env.task_step.review_store import AWAITING, TIMED_OUT, get_review_store
from agent_env.task_step.task_step import TaskStep, TaskStepDependency
from agent_env.task_step.task_steps.load_artifact import LoadArtifactTaskStep
from agent_env.task_step.task_steps.review import ReviewTaskStep
from agent_env.task_step.task_steps.run_code import RunCodeTaskStep
from tst.unit.runner.execute_test import play_record
from tst.unit.task.waiting_test import Counted, _ran
from tst.unit.task_step.review_decision_test import FORM, _set_back

SEEN = "review_run_test_seen"


class Reads(TaskStep):
    """Reads the decision of the review ``review`` as a later step does: its entry on the context, and the bytes of
    each edited file through the universe ``load_artifact`` resolves for the review's step id."""

    type = "review_run_test_reads"
    entity_refs = ()

    def __init__(self, review="r", **base):
        super().__init__(**base)
        self.review = review

    @classmethod
    def from_dict(cls, data):
        return cls(**cls._base_from_dict(data), review=data.get("review", "r"))

    def to_dict(self):
        return {**super().to_dict(), "review": self.review}

    async def execute(self, context):
        decision = context.metadata["review_decisions"][self.review]
        ref = LoadArtifactTaskStep._resolve_step_artifact(context, self.review)
        files = FileArtifactUniverse.get(ref["id"], ref["version"]).get_file_artifacts() if ref else {}
        get_config().get_document_store().insert(SEEN, {
            "instance_id": context.instance_id, "step_id": self.id, "verdict": decision.get("verdict"),
            "comment": decision.get("comment"), "values": decision.get("values"),
            "files": {path: fa.load().decode() for path, fa in files.items()}})
        return context


@pytest.fixture(autouse=True)
def stores(local_stores, monkeypatch):
    steps = {**Config().task_step_registry(), **{s.type: s for s in (Counted, Reads)}}
    monkeypatch.setattr(Config, "task_step_registry", lambda self: steps)
    run_store.ensure_indexes()

    async def teardown_run(context):
        return TeardownReport()

    monkeypatch.setattr(execute_module, "teardown_run", teardown_run)
    return local_stores


def _seen(instance_id: str) -> list[dict]:
    return get_config().get_document_store().query(SEEN, Filter.of(instance_id=instance_id))


def _after(*ids):
    return [TaskStepDependency(task_step_id=i) for i in ids]


def _reviewed() -> Task:
    """``draft``, then the review ``r`` and, beside it and after it in the list, ``side``; ``after`` reads the
    decision."""
    return Task.put(id=f"review-run-{uuid.uuid4().hex[:12]}", steps=[
        Counted(id="draft", version=None),
        ReviewTaskStep(id="r", version=None, label="Check the draft", timeout_seconds=3600, form_schema=FORM,
                       instructions="Score it", depends_on=_after("draft")),
        Counted(id="side", version=None, nap=0.3, depends_on=_after("draft")),
        Reads(id="after", version=None, depends_on=_after("r")),
    ])


def _record(task, metadata=None) -> RunRecord:
    return run_store.insert_run(RunRecord(
        run_id=f"run-{uuid.uuid4().hex}", runner="saving", task_id=task.id, task_version=task.version,
        instance_id=new_instance_id(task.id), overrides={"metadata": metadata or {}}))


async def _waiting(task) -> RunRecord:
    record = _record(task)
    saved = await play_record(record.run_id, suspend_on_wait=True)
    assert saved.status is RunStatus.WAITING and saved.waiting["step_id"] == "r" and saved.waiting["kind"] == "review"
    review = get_review_store().get(record.instance_id, "r")
    assert (review["state"], review["form_schema"], review["run_id"]) == (AWAITING, FORM, record.run_id)
    assert saved.waiting["deadline"] == review["deadline"]
    return saved


@pytest.mark.asyncio
async def test_an_approval_continues_the_saved_run_and_a_later_step_reads_all_of_the_decision():
    saved = await _waiting(_reviewed())
    assert _ran(saved.instance_id) == {"draft": 1, "side": 1}

    get_review_store().set_decision(saved.instance_id, "r", verdict="approve", comment="ship it", values={"score": 5},
                                    edits={"report.md": b"approved copy"}, decision_id="d1", decided_by="ann",
                                    via="page")
    ended = await play_record(saved.run_id, suspend_on_wait=True)

    assert (ended.status, ended.error) == (RunStatus.COMPLETED, None)
    assert _ran(saved.instance_id) == {"draft": 1, "side": 1}  # neither ran again
    [seen] = _seen(saved.instance_id)
    assert (seen["verdict"], seen["comment"], seen["values"], seen["files"]) == (
        "approve", "ship it", {"score": 5}, {"report.md": "approved copy"})
    assert ended.decisions["r"]["verdict"] == "approve" and ended.decisions["r"]["decided_by"] == "ann"
    stored = find_task_instance(saved.instance_id).context["metadata"]["review_decisions"]["r"]
    assert (stored["comment"], stored["via"], stored["decision_id"]) == ("ship it", "page", "d1")


@pytest.mark.asyncio
async def test_the_decision_on_the_runs_context_names_the_view_its_reviewer_decided_in():
    saved = await _waiting(_reviewed())
    seen = {"ref": "report-review", "id": "report-review", "version": 2, "source": "stored"}
    get_review_store().set_decision(saved.instance_id, "r", verdict="approve", decided_by="ann", values={"score": 4}, decision_view=seen)

    ended = await play_record(saved.run_id, suspend_on_wait=True)

    assert ended.decisions["r"]["decision_view"] == seen
    assert find_task_instance(saved.instance_id).context["metadata"]["review_decisions"]["r"]["decision_view"] == seen


@pytest.mark.asyncio
async def test_a_later_task_reads_the_decision_from_the_run_record():
    saved = await _waiting(_reviewed())
    get_review_store().set_decision(saved.instance_id, "r", verdict="revise", comment="shorter", values={"score": 2},
                                    edits={"report.md": b"v2"}, decided_by="ann")
    first = await play_record(saved.run_id, suspend_on_wait=True)
    later = Task.put(id=f"review-run-later-{uuid.uuid4().hex[:8]}", steps=[Reads(id="publish", version=None)])

    record = _record(later, metadata={"review_decisions": first.decisions})
    ended = await play_record(record.run_id, suspend_on_wait=True)

    assert ended.status is RunStatus.COMPLETED
    [seen] = _seen(record.instance_id)
    assert (seen["verdict"], seen["comment"], seen["values"], seen["files"]) == (
        "revise", "shorter", {"score": 2}, {"report.md": "v2"})


@pytest.mark.asyncio
async def test_revise_continues_the_run_which_carries_its_verdict_and_comment_to_its_end():
    saved = await _waiting(_reviewed())
    get_review_store().set_decision(saved.instance_id, "r", verdict="revise", comment="add a table",
                                    values={"score": 3}, decided_by="ann")

    ended = await play_record(saved.run_id, suspend_on_wait=True)

    assert ended.status is RunStatus.COMPLETED
    assert (ended.decisions["r"]["verdict"], ended.decisions["r"]["comment"]) == ("revise", "add a table")


@pytest.mark.asyncio
async def test_a_rejection_fails_the_continued_run_and_runs_nothing_after_the_review():
    saved = await _waiting(_reviewed())
    get_review_store().set_decision(saved.instance_id, "r", verdict="reject", comment="wrong data", values={"score": 1},
                                    decided_by="ann")

    ended = await play_record(saved.run_id, suspend_on_wait=True)

    assert ended.status is RunStatus.FAILED and "ReviewAbortedError" in ended.error
    assert _seen(saved.instance_id) == []
    assert ended.decisions["r"]["verdict"] == "reject"
    assert find_task_instance(saved.instance_id).status == "failed"


@pytest.mark.asyncio
async def test_a_continue_with_no_decision_waits_again_and_one_past_the_deadline_times_out():
    saved = await _waiting(_reviewed())

    again = await play_record(saved.run_id, suspend_on_wait=True)
    assert again.status is RunStatus.WAITING and again.waiting["since"] == saved.waiting["since"]
    _set_back(saved.instance_id, "r", 3601)
    ended = await play_record(saved.run_id, suspend_on_wait=True)

    assert ended.status is RunStatus.FAILED and "TimeoutError" in ended.error and "timed out after 3600s" in ended.error
    assert get_review_store().get(saved.instance_id, "r")["state"] == TIMED_OUT
    assert _seen(saved.instance_id) == []


@pytest.mark.asyncio
async def test_a_run_starts_past_a_review_only_on_a_continue_decision_the_store_holds():
    task = Task(id=f"review-run-{uuid.uuid4().hex[:8]}", version=1, steps=[
        ReviewTaskStep(id="r", version=None), Counted(id="b", version=None)])
    instance_id = f"{task.id}-i"
    claimed = TaskStepContext(metadata={"review_decisions": {"r": {"decision": "continue", "decided_by": "me"}}})

    with pytest.raises(SkipRefusedError, match="no 'continue' decision"):
        await task.run(context=claimed, start_step=1, instance_id=instance_id)
    with pytest.raises(SkipRefusedError, match="no decision on a new run"):
        await task.run(start_step=1)
    get_review_store().put_awaiting(instance_id, "r")
    get_review_store().set_decision(instance_id, "r", verdict="reject", decided_by="ann")
    with pytest.raises(SkipRefusedError):
        await task.run(start_step=1, instance_id=instance_id)

    approved = f"{task.id}-approved"
    get_review_store().put_awaiting(approved, "r")
    get_review_store().set_decision(approved, "r", verdict="approve", decided_by="ann")
    await task.run(start_step=1, instance_id=approved)
    assert _ran(approved) == {"b": 1} and _ran(instance_id) == {}


def test_a_run_code_script_is_handed_the_runs_review_decisions():
    decisions = {"r": {"decision": "continue", "verdict": "approve", "comment": "ok", "values": {"score": 5},
                       "edits": [{"path": "report.md", "sha256": "ab", "size": 2}]}}
    step = RunCodeTaskStep(id="s", version=None, script_artifact_id="script")
    script_input = step._build_input(TaskStepContext(metadata={"review_decisions": decisions}), None)
    assert script_input["reviews"] == decisions
    assert "reviews" not in step._build_input(TaskStepContext(), None)
