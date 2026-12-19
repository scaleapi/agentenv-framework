from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
from threading import Barrier

import pytest

from agent_env.task_step import review_store as reviews


@pytest.fixture
def store(local_stores):
    return reviews.ReviewStore()


@pytest.mark.parametrize("decision", ["continue", "approve", "revise", "abort", "reject"])
def test_decision_revision_and_replay(store, decision):
    store.put_awaiting("i", "gate", label="First", attempt_epoch=0, timeout_seconds=45 * 86400)
    store.put_awaiting("i", "gate", label="Second", attempt_epoch=0)
    pending, = store.list_awaiting("i")
    assert pending["label"] == "First" and pending["rev"] == 0
    expires = pending["expires_at"]
    if isinstance(expires, str):
        expires = datetime.fromisoformat(expires)
    assert expires == reviews.deadline_of(pending) + timedelta(days=30)
    details = dict(decided_by="reviewer", via="web", comment="Checked", values={"score": 3}, decision_id="request")
    result = store.record_decision("i", "gate", decision, **details)
    assert result.outcome is reviews.DecisionOutcome.RECORDED
    assert result.record["state"] == ("abort" if decision in ("abort", "reject") else "continue")
    assert result.record["rev"] == 1
    assert details.items() <= result.record.items()
    assert store.record_decision("i", "gate", decision, **details).outcome is reviews.DecisionOutcome.REPEATED
    assert store.record_decision("i", "gate", decision, decision_id="other").outcome is reviews.DecisionOutcome.ALREADY_DECIDED
    again = store.put_awaiting("i", "gate", attempt_epoch=1)
    assert again["rev"] == 2 and "decision_id" not in again and "verdict" not in again
    assert again["rounds"][0]["decision_id"] == "request"
    assert store.cancel_awaiting("i", "gate", reason="Run ended")
    assert store.get("i", "gate")["rev"] == 3


def test_only_one_of_twenty_competing_decisions_wins(store):
    store.put_awaiting("i", "gate")
    ready = Barrier(20)

    def decide(index):
        ready.wait(timeout=10)
        return store.record_decision("i", "gate", "approve" if index % 2 else "reject", decision_id=str(index))

    with ThreadPoolExecutor(max_workers=20) as pool:
        results = list(pool.map(decide, range(20)))
    assert sum(r.outcome is reviews.DecisionOutcome.ALREADY_DECIDED for r in results) == 19
    winner, = [r.record for r in results if r.outcome is reviews.DecisionOutcome.RECORDED]
    assert winner["rev"] == 1
    assert store.get("i", "gate")["decision_id"] == winner["decision_id"]


def test_assignments_match_either_the_reviewer_or_a_group(store):
    store.put_awaiting("i", "open")
    store.put_awaiting("i", "limited", assigned_reviewers=["r1"], assigned_groups=["editors"],
                       instructions="Check the text", form_schema={"type": "object"}, view="form",
                       verdicts=["approve", "reject"])
    store.put_awaiting("other", "group", assigned_groups=["editors"])
    doc = store.get("i", "limited")
    assert doc["instructions"] == "Check the text" and doc["form_schema"] == {"type": "object"}
    assert doc["view"] == "form" and doc["verdicts"] == ["approve", "reject"]
    assert reviews.can_review(doc, "r1")
    assert reviews.can_review(doc, "r2", ["readers", "editors"])
    assert not reviews.can_review(doc, "r2", ["readers"])
    assert reviews.can_review(store.get("i", "open"), "r2")
    assert {r["step_id"] for r in store.list_awaiting(assignee="r1")} == {"limited"}
    assert {r["step_id"] for r in store.list_reviews(instance_id="i", assignee="r2", groups=["readers"])} == set()
    assert len(store.list_awaiting(groups=["editors"])) == 2
    assert len(store.list_awaiting()) == 3
    assert len(store.list_awaiting("i", assignee="r2", groups=["editors"])) == 1


def test_cancellation_closes_only_an_awaiting_review(store):
    assert not store.cancel_awaiting("i", "gate")
    store.put_awaiting("i", "gate")
    assert store.cancel_awaiting("i", "gate", reason="Run ended")
    assert not store.cancel_awaiting("i", "gate")
    assert not store.set_decision("i", "gate", "continue")
    doc, = store.list_reviews(state="canceled")
    assert doc["rev"] == 1
    assert doc["cancel_reason"] == "Run ended"
    assert datetime.fromisoformat(doc["expires_at"]) > datetime.now(timezone.utc) + timedelta(days=29)
    assert not store.list_awaiting()
    assert store.record_decision("i", "gate", "reject").outcome is reviews.DecisionOutcome.NOT_WAITING


def test_legacy_decisions_and_missing_reviews(store):
    assert store.record_decision("i", "gate", "continue").outcome is reviews.DecisionOutcome.NOT_WAITING
    assert not store.set_decision("i", "gate", "continue")
    store.put_awaiting("i", "gate")
    with pytest.raises(ValueError):
        store.record_decision("i", "gate", "unknown")
    assert store.set_decision("i", "gate", "continue", decided_by="r1")
    assert not store.set_decision("i", "gate", "continue")
    assert not store.cancel_awaiting("i", "gate")
    assert store.get("i", "gate")["decided_by"] == "r1"


def test_an_explicit_abort_verdict_halts_the_run(store):
    store.put_awaiting("i", "gate", verdicts=["approve", "abort"])
    result = store.set_decision("i", "gate", verdict="abort")
    assert result.record["state"] == "abort" and result.record["verdict"] == "abort"
