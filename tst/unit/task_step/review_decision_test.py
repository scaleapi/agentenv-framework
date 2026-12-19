"""A review's record and its decision, on the real review store over the local stores: who may decide, the verdicts and
the form a decision is checked against, the edited files it stores as new objects, the key that separates attempts, the
deadline kept from the stored time, the four outcomes of ``set_decision`` (and a stale one), and how the step reads the
decision when its run, saved while it waited, runs it again."""

import asyncio
import hashlib
import threading
import uuid
from datetime import datetime, timedelta, timezone

import pytest

from agent_env.artifact import FileArtifact, FileArtifactUniverse
from agent_env.config import get_config
from agent_env.task_step.context import ATTEMPT_EPOCH, SUSPEND_ON_WAIT_KEY, TaskStepContext
from agent_env.task_step.suspend import StepSuspended
from agent_env.task_step.review_store import (
    ABORT,
    AWAITING,
    CANCELED,
    CONTINUE,
    DEFAULT_VERDICTS,
    REVIEWS_COLLECTION,
    TIMED_OUT,
    DecisionOutcome,
    InvalidDecisionError,
    ReviewStore,
    deadline_of,
    may_decide,
)
from agent_env.store import Filter, UpdateSpec
from agent_env.task_step.task_steps.review import ReviewAbortedError, ReviewTaskStep

FORM = {"type": "object", "properties": {"score": {"type": "integer", "minimum": 1, "maximum": 5}},
        "required": ["score"], "additionalProperties": False}


@pytest.fixture
def store(local_stores):
    return ReviewStore()


@pytest.fixture
def attempt():
    """The attempt epoch a step runs under in ``Task.run``, 0 for its first attempt."""
    token = ATTEMPT_EPOCH.set(0)
    yield
    ATTEMPT_EPOCH.reset(token)


def _instance() -> str:
    return f"review-test-{uuid.uuid4().hex[:8]}"


def _set_back(instance_id: str, step_id: str, seconds: float) -> None:
    """Move a review's stored times ``seconds`` into the past, as a wait that long does."""
    record = ReviewStore().get(instance_id, step_id)
    shift = timedelta(seconds=seconds)
    fields = {"awaiting_at": (datetime.fromisoformat(record["awaiting_at"]) - shift).isoformat()}
    if record.get("deadline"):
        fields["deadline"] = (datetime.fromisoformat(record["deadline"]) - shift).isoformat()
    get_config().get_document_store().update(
        REVIEWS_COLLECTION, Filter.of(instance_id=instance_id, step_id=step_id), UpdateSpec(set=fields))


# --- the record ---------------------------------------------------------------------------------------------------


def test_a_review_records_its_attempt_deadline_and_fields_and_a_second_put_keeps_its_deadline(store):
    instance_id = _instance()
    first = store.put_awaiting(instance_id, "r", label="Check", attempt_epoch=0, timeout_seconds=3600,
                               instructions="Read it", verdicts=["approve", "reject"], form_schema=FORM,
                               view="views/report", assigned_reviewers=["ann"], assigned_groups=["ops"])

    again = store.put_awaiting(instance_id, "r", label="Check", attempt_epoch=0, timeout_seconds=3600)

    assert again == store.get(instance_id, "r")
    assert (again["awaiting_at"], again["deadline"]) == (first["awaiting_at"], first["deadline"])
    assert (first["state"], first["attempt_epoch"], first["instructions"], first["verdicts"], first["form_schema"],
            first["view"], first["assigned_reviewers"], first["assigned_groups"]) == (
        AWAITING, 0, "Read it", ["approve", "reject"], FORM, "views/report", ["ann"], ["ops"])
    assert deadline_of(first) == datetime.fromisoformat(first["awaiting_at"]) + timedelta(seconds=3600)


def test_a_review_record_outlives_its_deadline(store):
    instance_id = _instance()
    store.put_awaiting(instance_id, "r", attempt_epoch=0, timeout_seconds=30 * 24 * 3600)
    stored = get_config().get_document_store().find_one(REVIEWS_COLLECTION, Filter.of(instance_id=instance_id))
    expires_at = stored["expires_at"]
    expires_at = expires_at if isinstance(expires_at, datetime) else datetime.fromisoformat(expires_at)
    assert expires_at.replace(tzinfo=expires_at.tzinfo or timezone.utc) > deadline_of(stored)


def test_a_step_run_again_after_a_rollback_asks_again_and_a_decision_for_the_older_attempt_is_stale(store):
    instance_id = _instance()
    store.put_awaiting(instance_id, "r", attempt_epoch=0, timeout_seconds=3600)
    assert store.set_decision(instance_id, "r", verdict="approve", decided_by="ann", attempt_epoch=0).outcome \
        is DecisionOutcome.RECORDED

    asked = store.put_awaiting(instance_id, "r", attempt_epoch=1, timeout_seconds=3600)

    assert (asked["state"], asked["attempt_epoch"]) == (AWAITING, 1)
    assert [(r["attempt_epoch"], r["verdict"], r["decided_by"]) for r in asked["rounds"]] == [(0, "approve", "ann")]
    stale = store.set_decision(instance_id, "r", verdict="approve", decided_by="ann", attempt_epoch=0)
    assert stale.outcome is DecisionOutcome.STALE and not stale
    assert store.set_decision(instance_id, "r", verdict="revise", decided_by="ann", attempt_epoch=1).outcome \
        is DecisionOutcome.RECORDED
    assert store.put_awaiting(instance_id, "r", attempt_epoch=0)["attempt_epoch"] == 1  # an older put changes nothing


# --- the decision -------------------------------------------------------------------------------------------------


@pytest.mark.parametrize("verdict,state", [("approve", CONTINUE), ("revise", CONTINUE), ("reject", ABORT)])
def test_each_verdict_is_stored_with_the_state_it_leads_to(store, verdict, state):
    instance_id = _instance()
    store.put_awaiting(instance_id, "r", attempt_epoch=0)

    result = store.set_decision(instance_id, "r", verdict=verdict, comment="why", decided_by="ann", via="page",
                                decision_id="d1")

    assert result.outcome is DecisionOutcome.RECORDED and result
    record = result.record
    assert (record["state"], record["verdict"], record["comment"], record["decided_by"], record["via"],
            record["decision_id"]) == (state, verdict, "why", "ann", "page", "d1")
    assert record["decided_at"] and store.get(instance_id, "r") == record
    assert tuple(DEFAULT_VERDICTS) == ("approve", "revise", "reject")


def test_a_verdict_the_review_does_not_offer_is_refused(store):
    instance_id = _instance()
    store.put_awaiting(instance_id, "r", attempt_epoch=0, verdicts=["ship", "reject"])

    with pytest.raises(InvalidDecisionError, match="approve"):
        store.set_decision(instance_id, "r", verdict="approve", decided_by="ann")
    assert store.get(instance_id, "r")["state"] == AWAITING
    assert store.set_decision(instance_id, "r", verdict="ship", decided_by="ann").record["state"] == CONTINUE


def test_form_values_are_checked_against_the_reviews_form_schema(store):
    instance_id = _instance()
    store.put_awaiting(instance_id, "r", attempt_epoch=0, form_schema=FORM)

    with pytest.raises(InvalidDecisionError, match="required"):
        store.set_decision(instance_id, "r", verdict="approve", decided_by="ann")
    with pytest.raises(InvalidDecisionError) as refused:
        store.set_decision(instance_id, "r", verdict="approve", values={"score": 9}, decided_by="ann")
    assert refused.value.errors and "9" in refused.value.errors[0]
    assert store.get(instance_id, "r")["state"] == AWAITING

    result = store.set_decision(instance_id, "r", verdict="approve", values={"score": 4}, decided_by="ann")
    assert result.record["values"] == {"score": 4}


def test_the_same_decision_sent_twice_returns_the_stored_one_and_any_other_finds_it_decided(store):
    instance_id = _instance()
    store.put_awaiting(instance_id, "r", attempt_epoch=0)
    sent = dict(verdict="approve", comment="fine", values={"a": 1}, edits={"report.md": b"v2"}, decision_id="d1",
                decided_by="ann", via="page")

    first = store.set_decision(instance_id, "r", **sent)
    second = store.set_decision(instance_id, "r", **sent)

    assert (first.outcome, second.outcome) == (DecisionOutcome.RECORDED, DecisionOutcome.REPEATED)
    assert second.record == first.record and second
    assert FileArtifactUniverse.get(first.record["edits_universe"]["id"]).version == \
        first.record["edits_universe"]["version"]  # the repeat stored no new edits
    for other in ({**sent, "comment": "changed"}, {**sent, "decision_id": "d2"}, {**sent, "decided_by": "bob"}):
        decided = store.set_decision(instance_id, "r", **other)
        assert decided.outcome is DecisionOutcome.ALREADY_DECIDED and not decided
        assert (decided.record["decided_by"], decided.record["decided_at"]) == ("ann", first.record["decided_at"])


def test_of_twenty_different_decisions_sent_together_exactly_one_is_recorded(store):
    instance_id = _instance()
    store.put_awaiting(instance_id, "r", attempt_epoch=0)
    barrier, results = threading.Barrier(20), []

    def decide(n: int) -> None:
        barrier.wait()
        results.append(store.set_decision(instance_id, "r", verdict="approve" if n % 2 else "reject",
                                          comment=f"#{n}", decision_id=f"d{n}", decided_by=f"person-{n}"))

    threads = [threading.Thread(target=decide, args=(n,)) for n in range(20)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()

    recorded = [r for r in results if r.outcome is DecisionOutcome.RECORDED]
    assert len(recorded) == 1
    assert all(r.outcome is DecisionOutcome.ALREADY_DECIDED for r in results if r is not recorded[0])
    assert store.get(instance_id, "r")["decision_id"] == recorded[0].record["decision_id"]


def test_edited_files_are_stored_as_new_objects_with_their_hashes_and_the_originals_are_untouched(store):
    original = FileArtifact.put_bytes(f"original-{uuid.uuid4().hex[:8]}", description="the draft",
                                      filename="report.md", content=b"draft")
    instance_id = _instance()
    store.put_awaiting(instance_id, "r", attempt_epoch=0)

    record = store.set_decision(instance_id, "r", verdict="approve", decided_by="ann",
                                edits={"report.md": b"approved", "tables/data.csv": b"a,b\n1,2\n"}).record

    assert [(e["path"], e["sha256"], e["size"]) for e in record["edits"]] == [
        ("report.md", hashlib.sha256(b"approved").hexdigest(), 8),
        ("tables/data.csv", hashlib.sha256(b"a,b\n1,2\n").hexdigest(), 8)]
    files = FileArtifactUniverse.get(record["edits_universe"]["id"], record["edits_universe"]["version"]) \
        .get_file_artifacts()
    assert {path: fa.load() for path, fa in files.items()} == {"report.md": b"approved",
                                                                "tables/data.csv": b"a,b\n1,2\n"}
    for edit in record["edits"]:
        assert FileArtifact.get(edit["artifact"]["id"], edit["artifact"]["version"]).sha256 == edit["sha256"]
    assert FileArtifact.get(original.id, original.version).load() == b"draft"


def test_an_edit_outside_the_review_is_refused(store):
    instance_id = _instance()
    store.put_awaiting(instance_id, "r", attempt_epoch=0)
    with pytest.raises(InvalidDecisionError, match="relative"):
        store.set_decision(instance_id, "r", verdict="approve", decided_by="ann", edits={"/etc/passwd": b"x"})
    with pytest.raises(InvalidDecisionError, match=r"\.\."):
        store.set_decision(instance_id, "r", verdict="approve", decided_by="ann", edits={"../x": b"x"})


def test_a_decision_for_a_review_that_is_not_waiting_records_nothing(store):
    missing = store.set_decision(_instance(), "r", verdict="approve", decided_by="ann")
    assert (missing.outcome, missing.record) == (DecisionOutcome.NOT_WAITING, None)

    cancelled = _instance()
    store.put_awaiting(cancelled, "r", attempt_epoch=0)
    store.cancel_for_instance(cancelled)
    result = store.set_decision(cancelled, "r", verdict="approve", decided_by="ann")
    assert (result.outcome, result.record["state"]) == (DecisionOutcome.NOT_WAITING, CANCELED)

    late = _instance()
    store.put_awaiting(late, "r", attempt_epoch=0, timeout_seconds=60)
    _set_back(late, "r", 61)
    result = store.set_decision(late, "r", verdict="approve", decided_by="ann")
    assert (result.outcome, result.record["state"]) == (DecisionOutcome.NOT_WAITING, TIMED_OUT)


def test_a_decision_keeps_the_view_its_reviewer_decided_in_and_one_without_it_stores_none(store):
    seen = {"ref": "report-review", "id": "report-review", "version": 3, "source": "stored"}
    drawn_from_a_file = _instance()
    store.put_awaiting(drawn_from_a_file, "r", attempt_epoch=0, view="report-review")

    record = store.set_decision(drawn_from_a_file, "r", verdict="approve", decided_by="ann",
                                decision_view=seen).record

    assert record["decision_view"] == seen
    assert record["view"] == "report-review"  # what the review asks to be drawn with is unchanged
    without = _instance()
    store.put_awaiting(without, "r", attempt_epoch=0)
    assert "decision_view" not in store.set_decision(without, "r", verdict="approve", decided_by="ann").record


def test_the_view_a_decision_names_does_not_make_a_resend_a_different_decision(store):
    instance_id = _instance()
    store.put_awaiting(instance_id, "r", attempt_epoch=0)
    sent = dict(verdict="approve", decision_id="d1", decided_by="ann",
                decision_view={"ref": "agentenv/review-default", "source": "built-in"})

    first = store.set_decision(instance_id, "r", **sent)
    again = store.set_decision(instance_id, "r", **{**sent, "decision_view": {"ref": "other", "source": "stored"}})

    assert (first.outcome, again.outcome) == (DecisionOutcome.RECORDED, DecisionOutcome.REPEATED)
    assert again.record["decision_view"] == {"ref": "agentenv/review-default", "source": "built-in"}


@pytest.mark.parametrize("view, problem", [
    ("report-review", "decision_view must be an object"),
    ({"source": "stored"}, "decision_view.ref"),
    ({"ref": "", "source": "stored"}, "decision_view.ref"),
    ({"ref": "v", "source": "somewhere"}, "decision_view.source"),
    ({"ref": "v", "source": "stored", "version": "3"}, "decision_view.version"),
    ({"ref": "v", "source": "stored", "id": 3}, "decision_view.id"),
    ({"ref": "v", "source": "stored", "script": "x"}, "decision_view.script"),
])
def test_a_decision_view_that_is_not_one_is_refused_before_anything_is_stored(store, view, problem):
    instance_id = _instance()
    store.put_awaiting(instance_id, "r", attempt_epoch=0)

    with pytest.raises(InvalidDecisionError, match=problem.replace(".", r"\.")):
        store.set_decision(instance_id, "r", verdict="approve", decided_by="ann", decision_view=view)

    assert store.get(instance_id, "r")["state"] == AWAITING


def test_a_decision_in_the_old_form_still_records(store):
    instance_id = _instance()
    store.put_awaiting(instance_id, "r")
    assert store.set_decision(instance_id, "r", CONTINUE, decided_by="ann")
    assert not store.set_decision(instance_id, "r", ABORT, decided_by="bob")
    assert store.get(instance_id, "r")["state"] == CONTINUE


def test_anyone_may_decide_an_unassigned_review_and_only_those_named_an_assigned_one(store):
    open_review = store.put_awaiting(_instance(), "r", attempt_epoch=0)
    assigned = store.put_awaiting(_instance(), "r", attempt_epoch=0, assigned_reviewers=["ann"],
                                  assigned_groups=["ops"])

    assert may_decide(open_review, "anyone") and may_decide(open_review, "anyone", ["any"])
    assert may_decide(assigned, "ann") and may_decide(assigned, "bob", ["ops", "x"])
    assert not may_decide(assigned, "bob") and not may_decide(assigned, "bob", ["reviewers"])


def test_the_awaiting_list_filters_by_assignee_and_group(store):
    ann = store.put_awaiting(_instance(), "r", attempt_epoch=0, assigned_reviewers=["ann"])
    ops = store.put_awaiting(_instance(), "r", attempt_epoch=0, assigned_groups=["ops"])
    store.put_awaiting(_instance(), "r", attempt_epoch=0)

    def ids(records):
        return {r["instance_id"] for r in records}

    assert ids(store.list_awaiting(assignee="ann")) == {ann["instance_id"]}
    assert ids(store.list_awaiting(groups=["ops"])) == {ops["instance_id"]}
    assert ids(store.list_awaiting(assignee="ann", groups=["ops"])) == {ann["instance_id"], ops["instance_id"]}
    assert len(store.list_awaiting()) == 3
    store.set_decision(ann["instance_id"], "r", verdict="approve", decided_by="ann")
    assert ids(store.list_reviews("continue")) == {ann["instance_id"]} and len(store.list_reviews()) == 3
    assert ids(store.list_awaiting(assignee="ann")) == set()


# --- the step -----------------------------------------------------------------------------------------------------


def test_a_review_step_with_none_of_the_new_fields_is_stored_as_before():
    old = {"id": "r", "type": "review", "version": None, "fail_task_on_error": True, "label": "Check",
           "timeout_seconds": 60, "poll_interval_seconds": 5}
    step = ReviewTaskStep.from_dict(old)
    assert step.to_dict() == old
    assert (step.verdicts, step.form_schema, step.assigned_reviewers) == (list(DEFAULT_VERDICTS), None, [])


def test_a_review_step_keeps_its_new_fields_and_checks_them():
    step = ReviewTaskStep(id="r", version=None, instructions="Read it", verdicts=["ship", "reject"], form_schema=FORM,
                          view="views/report", assigned_reviewers=["ann"], assigned_groups=["ops"])
    assert ReviewTaskStep.from_dict(step.to_dict()).to_dict() == step.to_dict()
    assert step.config_problems() == []
    assert ReviewTaskStep(id="r", version=None, verdicts=[]).config_problems()
    assert ReviewTaskStep(id="r", version=None, form_schema={"type": "nonsense"}).config_problems()


def _context(instance_id: str, **metadata) -> TaskStepContext:
    return TaskStepContext(instance_id=instance_id, metadata=metadata)


@pytest.mark.asyncio
async def test_an_undecided_review_asks_a_runner_that_saves_runs_to_save_it_with_its_deadline(store, attempt):
    instance_id = _instance()
    step = ReviewTaskStep(id="r", version=None, timeout_seconds=3600, form_schema=FORM)

    with pytest.raises(StepSuspended) as waiting:
        await step.execute(_context(instance_id, **{SUSPEND_ON_WAIT_KEY: True}))

    record = store.get(instance_id, "r")
    wait = waiting.value
    assert (wait.step_id, wait.kind, wait.payload["since"]) == ("r", "review", record["awaiting_at"])
    assert datetime.fromisoformat(wait.payload["deadline"]) == deadline_of(record)
    assert (record["state"], record["attempt_epoch"], record["form_schema"]) == (AWAITING, 0, FORM)


@pytest.mark.asyncio
async def test_a_review_run_again_reads_its_decision_on_the_first_read(store, attempt):
    instance_id = _instance()
    step = ReviewTaskStep(id="r", version=None, timeout_seconds=3600, poll_interval_seconds=3600)
    with pytest.raises(StepSuspended):
        await step.execute(_context(instance_id, **{SUSPEND_ON_WAIT_KEY: True}))
    store.set_decision(instance_id, "r", verdict="revise", comment="tighten it", values={"x": 1},
                       edits={"report.md": b"v2"}, decision_id="d1", decided_by="ann", via="page")

    context = await asyncio.wait_for(step.execute(_context(instance_id, **{SUSPEND_ON_WAIT_KEY: True})), 5)

    entry = context.metadata["review_decisions"]["r"]
    assert (entry["decision"], entry["verdict"], entry["comment"], entry["values"], entry["decided_by"],
            entry["via"], entry["decision_id"]) == (CONTINUE, "revise", "tighten it", {"x": 1}, "ann", "page", "d1")
    assert [e["path"] for e in entry["edits"]] == ["report.md"] and entry["edits_universe"]["id"]


@pytest.mark.asyncio
async def test_a_rejected_review_keeps_its_decision_and_raises(store, attempt):
    instance_id = _instance()
    store.put_awaiting(instance_id, "r", attempt_epoch=0)
    store.set_decision(instance_id, "r", verdict="reject", comment="wrong data", decided_by="ann")
    context = _context(instance_id)

    with pytest.raises(ReviewAbortedError):
        await ReviewTaskStep(id="r", version=None).execute(context)

    assert context.metadata["review_decisions"]["r"]["verdict"] == "reject"


@pytest.mark.asyncio
async def test_a_review_past_its_stored_deadline_times_out_however_late_it_runs_again(store, attempt):
    instance_id = _instance()
    step = ReviewTaskStep(id="r", version=None, timeout_seconds=60)
    with pytest.raises(StepSuspended):
        await step.execute(_context(instance_id, **{SUSPEND_ON_WAIT_KEY: True}))
    _set_back(instance_id, "r", 61)

    with pytest.raises(TimeoutError, match="timed out after 60s"):
        await step.execute(_context(instance_id, **{SUSPEND_ON_WAIT_KEY: True}))

    assert store.get(instance_id, "r")["state"] == TIMED_OUT
    assert store.set_decision(instance_id, "r", verdict="approve", decided_by="ann").outcome \
        is DecisionOutcome.NOT_WAITING


@pytest.mark.asyncio
async def test_a_review_waiting_in_process_reads_a_decision_recorded_meanwhile(store, attempt):
    instance_id = _instance()
    step = ReviewTaskStep(id="r", version=None, timeout_seconds=60, poll_interval_seconds=0.05)
    waiting = asyncio.ensure_future(step.execute(_context(instance_id)))
    await asyncio.sleep(0.2)
    assert not waiting.done() and store.get(instance_id, "r")["state"] == AWAITING

    store.set_decision(instance_id, "r", verdict="approve", decided_by="ann")
    context = await asyncio.wait_for(waiting, 5)

    assert context.metadata["review_decisions"]["r"]["verdict"] == "approve"
