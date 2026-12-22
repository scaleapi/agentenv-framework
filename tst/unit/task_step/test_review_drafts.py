"""Private drafts for people working on the same review."""

from datetime import datetime, timedelta, timezone

import pytest
from fastapi.testclient import TestClient

from agent_env.explorer.app import create_app
from agent_env.task_step.review_store import InvalidDecisionError, ReviewStore
from tst.unit.explorer.identity_test import HeaderIdentity


@pytest.fixture
def store(local_stores):
    return ReviewStore()


def test_a_draft_can_be_incomplete_and_replaced_in_full(local_stores):
    now = datetime(2026, 1, 1, tzinfo=timezone.utc)
    store = ReviewStore(clock=lambda: now)
    assert store.save_draft("i", "gate", "alice") is None
    assert store.get_draft("i", "gate", "alice") is None
    store.put_awaiting("i", "gate", attempt_epoch=0, form_schema={"required": ["score"]})
    fields = {"values": {"notes": [{"line": 3}]}, "comment": "unfinished", "edits": {"a/b.txt": "edit"}}
    saved = store.save_draft("i", "gate", "alice", **fields)
    expected = {
        "instance_id": "i", "step_id": "gate", "reviewer_id": "alice", "attempt_epoch": 0,
        "updated_at": now.isoformat(), **fields,
    }
    assert saved == {**expected, "expires_at": now + timedelta(days=30)}
    assert ReviewStore().get_draft("i", "gate", "alice") == expected

    store.save_draft("i", "gate", "alice")
    assert store.get_draft("i", "gate", "alice") == {**expected, "values": {}, "comment": "", "edits": {}}


@pytest.mark.parametrize("fields", [
    {"reviewer_id": ""}, {"reviewer_id": "  "}, {"reviewer_id": 3},
    {"values": []}, {"comment": False}, {"edits": []}, {"edits": {"ok": b"bytes"}},
    {"edits": {42: "text"}}, {"edits": {"/abs": "text"}}, {"edits": {"sub/../escape": "text"}},
])
def test_invalid_drafts_leave_the_previous_draft_alone(store, fields):
    store.put_awaiting("i", "gate")
    store.save_draft("i", "gate", "alice", comment="keep")
    with pytest.raises(InvalidDecisionError):
        store.save_draft("i", "gate", **{"reviewer_id": "alice", **fields})
    assert store.get_draft("i", "gate", "alice")["comment"] == "keep"


def test_group_members_save_and_clear_their_own_drafts(store):
    store.put_awaiting("i", "gate", assigned_groups=["editors"])
    store.save_draft("i", "gate", "alice", comment="first")
    store.save_draft("i", "gate", "bob", comment="second")
    assert store.get_draft("i", "gate", "alice")["comment"] == "first"
    assert store.get_draft("i", "gate", "bob")["comment"] == "second"
    assert store.clear_drafts("i", "gate", "alice") == 1
    assert store.get_draft("i", "gate", "alice") is None
    assert store.get_draft("i", "gate", "bob")["comment"] == "second"
    assert store.clear_drafts("i", "gate") == 1


def test_decision_clears_everyones_draft_for_only_that_review(store):
    for step in ("gate", "other"):
        store.put_awaiting("i", step, assigned_groups=["editors"])
        for reviewer in ("alice", "bob"):
            store.save_draft("i", step, reviewer, comment=reviewer)
    assert store.set_decision("i", "gate", verdict="approve", decided_by="alice")
    assert store.get_draft("i", "gate", "bob") is None
    assert store.clear_drafts("i", "gate") == 0
    assert store.clear_drafts("i", "other") == 2


def test_asking_again_clears_old_drafts_but_retrying_the_same_attempt_keeps_them(store):
    store.put_awaiting("i", "gate", attempt_epoch=0)
    store.save_draft("i", "gate", "alice", comment="keep")
    store.put_awaiting("i", "gate", attempt_epoch=0)
    assert store.get_draft("i", "gate", "alice")["comment"] == "keep"
    store.put_awaiting("i", "gate", attempt_epoch=1)
    assert store.get_draft("i", "gate", "alice") is None
    assert store.clear_drafts("i", "gate") == 0
    store.save_draft("i", "gate", "alice", comment="late write", attempt_epoch=0)
    assert store.get_draft("i", "gate", "alice") is None


DRAFT = "/api/v1/reviews/i/gate/draft"
ALICE = {"x-test-id": "alice"}


@pytest.fixture
def client(local_stores):
    app = create_app()
    app.state.identity_resolver = HeaderIdentity()
    with TestClient(app, base_url="http://localhost") as client:
        yield client


@pytest.mark.parametrize("method", ["GET", "PUT"])
def test_draft_requires_an_identity_and_an_assigned_review(client, store, method):
    args = {"json": {}} if method == "PUT" else {}
    assert client.request(method, DRAFT, **args).status_code == 401
    assert client.request(method, DRAFT, headers=ALICE, **args).status_code == 404
    store.put_awaiting("i", "gate", assigned_reviewers=["bob"])
    assert client.request(method, DRAFT, headers=ALICE, **args).status_code == 403


def test_draft_belongs_to_the_caller_until_decided(client, store):
    store.put_awaiting("i", "gate", assigned_reviewers=["alice", "bob"], attempt_epoch=3)
    assert client.get(DRAFT, headers=ALICE).json() == {"draft": None}
    fields = {"values": {"partial": [1]}, "comment": "notes", "edits": {"dir/a.txt": "a"}}
    response = client.put(DRAFT, headers=ALICE, json={**fields, "reviewer_id": "bob"})
    assert response.status_code == 200
    saved = response.json()["draft"]
    assert saved["reviewer_id"] == "alice" and saved["attempt_epoch"] == 3
    assert fields.items() <= saved.items()
    assert client.get(DRAFT, headers=ALICE).json() == {"draft": store.get_draft("i", "gate", "alice")}
    assert client.get(DRAFT, headers={"x-test-id": "bob"}).json() == {"draft": None}

    assert client.post("/api/v1/reviews/i/gate/decision", headers=ALICE, json={"verdict": "approve"}).status_code == 200
    assert client.get(DRAFT, headers=ALICE).json() == {"draft": None}
    late = client.put(DRAFT, headers=ALICE, json=fields)
    assert late.status_code == 409
    assert late.json()["detail"] == {"error": "not_waiting", "state": "continue"}


def test_rejected_puts_leave_the_current_draft_intact(client, store):
    store.put_awaiting("i", "gate", attempt_epoch=2)
    store.save_draft("i", "gate", "alice", comment="keep")
    stale = client.put(DRAFT, headers=ALICE, json={"attempt_epoch": 0})
    assert stale.status_code == 409
    assert stale.json()["detail"] == {"error": "stale", "attempt_epoch": 2}
    invalid = client.put(DRAFT, headers=ALICE, json={"edits": {"../file": "oops"}})
    assert invalid.status_code == 422
    assert invalid.json()["detail"]["error"] == "invalid_draft"
    assert "../file" in invalid.json()["detail"]["errors"][0]
    assert client.get(DRAFT, headers=ALICE).json()["draft"]["comment"] == "keep"
