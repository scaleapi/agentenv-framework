"""The review routes over the local stores: the list and its filters, one review's packet, and the decision, which
takes its caller from the identity resolver, records through ``ReviewStore.set_decision``, and asks the configured
runner to continue the run. Each refusal leaves the review's record as it was."""

import asyncio
import base64
import hashlib
import uuid
from datetime import datetime, timedelta
from typing import Optional
from urllib.parse import quote

import httpx
import pytest

pytest.importorskip("fastapi")

from fastapi.testclient import TestClient

from agent_env.artifact import FileArtifact, FileArtifactUniverse
from agent_env.artifact.store import reset_artifact_store
from agent_env.config import configure, get_config, reset_config, set_runner
from agent_env.runner import store as run_store
from agent_env.runner.runner import RunHandle, RunRecord, Runner, RunStatus
from agent_env.store import Filter, UpdateSpec
from agent_env.task import Task
from agent_env.task_step.review_store import REVIEWS_COLLECTION, ReviewStore, reset_review_store
from agent_env.task_step.task_steps.collect_artifacts import CollectArtifactsTaskStep
from agent_env.task_step.task_steps.review import ReviewTaskStep

RESOLVER = "tst.unit.explorer.identity_test:HeaderIdentity"
FORM = {"type": "object", "properties": {"score": {"type": "integer", "minimum": 1, "maximum": 5}},
        "required": ["score"], "additionalProperties": False}
ANN = {"x-test-id": "ann"}


class ContinuingRunner(Runner):
    """A runner that saves waiting runs, whose continue takes the run as a worker would (``store.resume``) and counts
    the continues it started. ``fail`` makes the next continue raise, as a queue that can't be reached does."""

    type = "continuing"
    saves_waiting_runs = True

    def __init__(self) -> None:
        self.started: list[str] = []
        self.fail = False

    async def submit(self, task_id, task_version=None, **_) -> RunHandle:
        raise NotImplementedError

    async def status(self, run_id):
        return run_store.get_run(run_id)

    async def cancel(self, run_id):
        return False

    async def continue_run(self, run_id: str) -> bool:
        if self.fail:
            self.fail = False
            raise ConnectionError("the queue is down")
        if not run_store.resume(run_id):
            return False
        self.started.append(run_id)
        return True


class InProcessRunner(ContinuingRunner):
    """A runner whose reviews wait in the run's own process, as ``LocalRunner``'s do."""

    type = "in-process"
    saves_waiting_runs = False

    async def continue_run(self, run_id: str) -> bool:
        return False


@pytest.fixture
def explorer(tmp_path, monkeypatch):
    """The explorer over local stores, its callers named by ``HeaderIdentity``, its runner a ``ContinuingRunner``."""
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("AGENT_ENV_OBJECT_STORE", "local")
    monkeypatch.setenv("AGENT_ENV_DOCUMENT_STORE", "local")
    config = tmp_path / "config.toml"
    config.write_text(f'[explorer.identity]\nimpl = "{RESOLVER}"\n')
    monkeypatch.setenv("AGENT_ENV_CONFIG", str(config))
    reset_config()
    configure()
    reset_artifact_store()
    reset_review_store()
    run_store.ensure_indexes()
    runner = ContinuingRunner()
    set_runner(runner)

    from agent_env.explorer.app import create_app

    app = create_app()
    with TestClient(app, base_url="http://localhost") as client:
        client.runner = runner
        client.app_ = app
        yield client
    reset_config()
    reset_artifact_store()
    reset_review_store()


def _put_file(universe_id: str, path: str, content: bytes) -> FileArtifact:
    return FileArtifact.put_bytes(f"{universe_id}/{path}", description="collected", filename=path, content=content,
                                  content_type="text/markdown" if path.endswith(".md") else "text/csv")


def _collected(instance_id: str, step_id: str, files: dict[str, bytes], view: Optional[str] = None) -> dict:
    """A collect step's entry on a context, as ``collect_artifacts`` writes it, its Universe naming ``view``."""
    universe_id = f"{instance_id}{'' if step_id == 'collect' else '-' + step_id}"
    stored = {path: _put_file(universe_id, path, content) for path, content in files.items()}
    universe = FileArtifactUniverse.put(universe_id, file_artifacts=stored, view=view)
    return {"artifacts": {path: artifact.object_url for path, artifact in stored.items()},
            "file_artifact_universe": {"id": universe.id, "version": universe.version}}


def _waiting(*, task_id: str = "draft", step_id: str = "r", instance_id: Optional[str] = None,
             collected: Optional[dict] = None, sandboxes: tuple = (), run_metadata: Optional[dict] = None,
             runner: str = "continuing", timeout_seconds: float = 3600, **asks) -> tuple[str, str]:
    """A run saved WAITING at review ``step_id``, with its instance and its review: (instance id, run id)."""
    instance_id = instance_id or f"{task_id}-{uuid.uuid4().hex[:8]}"
    run_id = f"run-{uuid.uuid4().hex}"
    review = ReviewStore().put_awaiting(
        instance_id, step_id, label="Check the draft", attempt_epoch=0, timeout_seconds=timeout_seconds,
        run_id=run_id, **{"instructions": "Read the report", "view": "views/draft", **asks})
    waiting = {"step_id": step_id, "kind": "review", "since": review["awaiting_at"], "deadline": review["deadline"],
               "sandboxes": [dict(s) for s in sandboxes]}
    run_store.insert_run(RunRecord(
        run_id=run_id, runner=runner, task_id=task_id, task_version=1, instance_id=instance_id,
        status=RunStatus.WAITING, waiting=waiting, overrides={"metadata": run_metadata or {}}))
    get_config().get_document_store().insert("task_instances", {
        "instance_id": instance_id, "task_id": task_id, "task_version": 1, "status": "waiting", "current_step": 1,
        "total_steps": 3, "waiting": waiting,
        "context": {"metadata": {"workflow_id": run_id, "collected_artifacts": collected or {}}}})
    return instance_id, run_id


def _record(instance_id: str, step_id: str = "r") -> dict:
    return ReviewStore().get(instance_id, step_id)


def _path(instance_id: str, step_id: str = "r", tail: str = "") -> str:
    return f"/api/v1/reviews/{quote(instance_id, safe='')}/{quote(step_id, safe='')}{tail}"


def _decide(client, instance_id: str, headers=ANN, step_id: str = "r", **body):
    return client.post(_path(instance_id, step_id, "/decision"), json={"verdict": "approve", **body}, headers=headers)


# --- the list -----------------------------------------------------------------------------------------------------


def test_the_list_names_each_review_with_who_is_asked_since_when_its_run_and_its_page(explorer):
    instance_id, run_id = _waiting(assigned_reviewers=["ann"], assigned_groups=["ops"])
    record = _record(instance_id)

    body = explorer.get("/api/v1/reviews", headers=ANN).json()

    assert body["total"] == 1
    [entry] = body["items"]
    assert entry == {
        "instance_id": instance_id, "step_id": "r", "label": "Check the draft", "state": "awaiting",
        "assigned_reviewers": ["ann"], "assigned_groups": ["ops"], "awaiting_at": record["awaiting_at"],
        "deadline": record["deadline"], "attempt_epoch": 0, "run_id": run_id, "task_id": "draft", "task_version": 1,
        "verdict": None, "decided_by": None, "decided_at": None, "may_decide": True,
        "review_url": f"/reviews/{quote(instance_id, safe='')}/r"}


def test_the_list_filters_by_state_and_instance(explorer):
    waiting, _ = _waiting()
    decided, _ = _waiting()
    assert _decide(explorer, decided).status_code == 200

    def ids(**params):
        return {e["instance_id"] for e in explorer.get("/api/v1/reviews", params=params, headers=ANN).json()["items"]}

    assert ids() == {waiting, decided}
    assert ids(state="awaiting") == {waiting}
    assert ids(state="continue") == {decided}
    assert ids(instance_id=decided) == {decided}
    rejected, _ = _waiting()
    assert _decide(explorer, rejected, verdict="reject").status_code == 200
    canceled, _ = _waiting()
    ReviewStore().cancel_awaiting(canceled, "r")
    expired, _ = _waiting()
    ReviewStore().mark_timed_out(expired, "r")
    assert ids(state="done") == {decided, rejected, canceled, expired}
    assert ids(state="all") == {waiting, decided, rejected, canceled, expired}
    assert explorer.get("/api/v1/reviews", params={"state": "unknown"}, headers=ANN).status_code == 422


def test_the_list_filters_by_assigned_to_me_and_group(explorer):
    mine, _ = _waiting(assigned_reviewers=["ann"])
    my_group, _ = _waiting(assigned_groups=["ops"])
    other_group, _ = _waiting(assigned_groups=["legal"])
    anyone, _ = _waiting()

    def ids(headers, **params):
        listed = explorer.get("/api/v1/reviews", params=params, headers=headers).json()["items"]
        return {e["instance_id"] for e in listed}

    ann_in_ops = {"x-test-id": "ann", "x-test-groups": "ops"}
    assert ids(ann_in_ops) == {mine, my_group, other_group, anyone}
    assert ids(ann_in_ops, assigned_to_me="true") == {mine, my_group}
    assert ids({"x-test-id": "bob"}, assigned_to_me="true") == set()
    assert ids(ANN, group="legal") == {other_group}
    assert ids(ANN, group=["legal", "ops"]) == {my_group, other_group}
    assert ids(ann_in_ops, assigned_to_me="true", group="ops") == {my_group}


def test_the_list_says_which_reviews_the_caller_may_decide(explorer):
    _waiting(assigned_reviewers=["ann"])

    [entry] = explorer.get("/api/v1/reviews", headers={"x-test-id": "bob"}).json()["items"]

    assert entry["may_decide"] is False


# --- the packet ---------------------------------------------------------------------------------------------------


def test_the_packet_has_what_a_reviewers_page_needs(explorer):
    box = {"sandbox_id": "box-1", "sandbox_type": "local", "slot": "sandbox"}
    instance_id = f"draft-{uuid.uuid4().hex[:8]}"
    collected = {"collect": _collected(instance_id, "collect", {"report.md": b"# Report", "data.csv": b"a,b\n1,2\n"})}
    instance_id, run_id = _waiting(instance_id=instance_id, collected=collected, sandboxes=(box,),
                                   editable=["report.md"], verdicts=["approve", "reject"], form_schema=FORM,
                                   assigned_groups=["ops"])
    record = _record(instance_id)

    packet = explorer.get(_path(instance_id), headers=ANN).json()

    assert packet["editable"] == ["report.md"]
    assert (packet["label"], packet["instructions"], packet["verdicts"], packet["form_schema"], packet["view"]) == (
        "Check the draft", "Read the report", ["approve", "reject"], FORM, "views/draft")
    assert (packet["assigned_reviewers"], packet["assigned_groups"]) == ([], ["ops"])
    assert (packet["awaiting_at"], packet["deadline"]) == (record["awaiting_at"], record["deadline"])
    assert (packet["run_id"], packet["task_id"], packet["task_version"]) == (run_id, "draft", 1)
    assert packet["run"]["status"] == "WAITING"
    assert packet["sandboxes"] == [box]
    assert packet["review_url"] == f"/reviews/{quote(instance_id, safe='')}/r"
    assert packet["may_decide"] is False
    assert (packet["decision"], packet["earlier_decisions"], packet["earlier_rounds"]) == (None, [], [])
    files = {f["path"]: f for f in packet["files"]}
    assert set(files) == {"report.md", "data.csv"}
    assert files["report.md"]["step_id"] == "collect" and files["report.md"]["earlier"] is None
    served = explorer.get("/api/v1/objects/content", params={"object_url": files["report.md"]["object_url"]})
    assert served.content == b"# Report"


def test_each_file_in_the_packet_names_the_collected_universe_it_belongs_to_and_that_universes_view(explorer):
    instance_id = f"draft-{uuid.uuid4().hex[:8]}"
    collected = {"collect": _collected(instance_id, "collect", {"report.md": b"# Report"}),
                 "crm": _collected(instance_id, "crm", {"crm/accounts.jsonl": b'{"name": "Alder"}\n'}, view="accounts:2"),
                 "legacy": {"artifacts": {"old.txt": "file:///nowhere/old.txt"}, "file_artifact_universe": None}}
    instance_id, _ = _waiting(instance_id=instance_id, collected=collected)

    files = {f["path"]: f for f in explorer.get(_path(instance_id), headers=ANN).json()["files"]}

    crm, report = collected["crm"]["file_artifact_universe"], collected["collect"]["file_artifact_universe"]
    assert files["crm/accounts.jsonl"]["universe"] == {**crm, "view": "accounts:2"}
    assert files["report.md"]["universe"] == {**report, "view": None}
    assert files["old.txt"]["universe"] is None


def test_the_packet_shows_only_the_files_the_review_depends_on(explorer):
    task = Task.put(id=f"draft-{uuid.uuid4().hex[:8]}", steps=[
        CollectArtifactsTaskStep(id="collect", version=None, agent_name="solver", artifact_paths=["report.md"]),
        ReviewTaskStep(id="r", version=None),
        CollectArtifactsTaskStep(id="later", version=None, agent_name="solver", artifact_paths=["final.md"])])
    instance_id = f"{task.id}-{uuid.uuid4().hex[:8]}"
    collected = {"collect": _collected(instance_id, "collect", {"report.md": b"draft"}),
                 "later": _collected(instance_id, "later", {"final.md": b"final"})}
    _waiting(task_id=task.id, instance_id=instance_id, collected=collected)

    packet = explorer.get(_path(instance_id), headers=ANN).json()

    assert [(f["step_id"], f["path"]) for f in packet["files"]] == [("collect", "report.md")]


def test_the_packet_of_a_decided_review_has_its_decision_with_each_edit_the_object_route_serves(explorer):
    instance_id, _ = _waiting()
    edits = {"report.md": {"text": "# Better"}, "chart.bin": {"base64": base64.b64encode(b"\x00\x01").decode()}}
    assert _decide(explorer, instance_id, verdict="revise", comment="tighten it", edits=edits).status_code == 200

    decision = explorer.get(_path(instance_id), headers=ANN).json()["decision"]

    assert (decision["state"], decision["verdict"], decision["comment"], decision["decided_by"]) == (
        "continue", "revise", "tighten it", "ann")
    edited = {e["path"]: e for e in decision["edits"]}
    assert edited["report.md"]["sha256"] == hashlib.sha256(b"# Better").hexdigest()
    for path, content in (("report.md", b"# Better"), ("chart.bin", b"\x00\x01")):
        served = explorer.get("/api/v1/objects/content", params={"object_url": edited[path]["object_url"]})
        assert served.content == content


def test_the_packet_lists_the_decisions_of_earlier_attempts_of_the_same_review(explorer):
    instance_id, _ = _waiting()
    ReviewStore().set_decision(instance_id, "r", verdict="approve", decision_id="first", decided_by="bob",
                               attempt_epoch=0)
    ReviewStore().put_awaiting(instance_id, "r", label="Check the draft", attempt_epoch=1, timeout_seconds=3600)

    packet = explorer.get(_path(instance_id), headers=ANN).json()

    assert packet["state"] == "awaiting" and packet["attempt_epoch"] == 1
    assert [(d["decision_id"], d["decided_by"], d["attempt_epoch"], d["instance_id"])
            for d in packet["earlier_decisions"]] == [("first", "bob", 0, instance_id)]


def test_a_later_round_shows_the_earlier_rounds_files_and_decision(explorer):
    first_id = f"draft-{uuid.uuid4().hex[:8]}"
    first_files = {"collect": _collected(first_id, "collect", {"report.md": b"v1", "data.csv": b"1"})}
    first_id, first_run = _waiting(instance_id=first_id, collected=first_files)
    edits = {"report.md": {"text": "v1, edited"}}
    assert _decide(explorer, first_id, verdict="revise", comment="add a chart", edits=edits,
                   decision_id="round-1").status_code == 200
    # The decision as the review step puts it on its run's context, from which the next round's run takes it.
    decided = _record(first_id)
    carried = {"r": {"decision": "continue", **{key: decided[key] for key in (
        "decided_by", "verdict", "comment", "decision_id", "decided_at", "via", "edits", "edits_universe")}}}
    second_id = f"draft-{uuid.uuid4().hex[:8]}"
    second_files = {"collect": _collected(second_id, "collect", {"report.md": b"v2", "chart.csv": b"2"})}
    second_id, _ = _waiting(instance_id=second_id, collected=second_files,
                            run_metadata={"review_decisions": carried})

    packet = explorer.get(_path(second_id), headers=ANN).json()

    [earlier] = packet["earlier_rounds"]
    assert (earlier["instance_id"], earlier["run_id"]) == (first_id, first_run)
    assert (earlier["decision"]["verdict"], earlier["decision"]["comment"]) == ("revise", "add a chart")
    assert [d["decision_id"] for d in packet["earlier_decisions"]] == ["round-1"]
    files = {f["path"]: f for f in packet["files"]}
    read = lambda ref: explorer.get("/api/v1/objects/content", params={"object_url": ref["object_url"]}).content
    assert read(files["report.md"]) == b"v2"
    assert read(files["report.md"]["earlier"]) == b"v1"
    assert read(files["report.md"]["earlier_edit"]) == b"v1, edited"
    assert files["chart.csv"]["earlier"] is None and files["chart.csv"]["earlier_edit"] is None
    assert {f["path"] for f in earlier["files"]} == {"report.md", "data.csv"}


def test_a_decision_records_the_view_the_reviewer_decided_in_and_the_packet_shows_it(explorer):
    instance_id, _ = _waiting()
    seen = {"ref": "report-review:2", "id": "report-review", "version": 2, "source": "stored"}

    response = _decide(explorer, instance_id, decision_view=seen, decision_id="d1")

    assert response.status_code == 200 and response.json()["decision"]["decision_view"] == seen
    assert _record(instance_id)["decision_view"] == seen
    assert explorer.get(_path(instance_id), headers=ANN).json()["decision"]["decision_view"] == seen


def test_a_decision_without_a_view_records_none_and_a_view_that_is_not_one_is_422(explorer):
    plain, _ = _waiting()
    assert _decide(explorer, plain).json()["decision"]["decision_view"] is None

    refused, _ = _waiting()
    response = _decide(explorer, refused, decision_view={"ref": "v", "source": "somewhere"})
    assert response.status_code == 422 and _record(refused)["state"] == "awaiting"


def test_the_packet_of_no_such_review_is_404(explorer):
    assert explorer.get(_path("draft-nope"), headers=ANN).status_code == 404


# --- the decision -------------------------------------------------------------------------------------------------


def test_a_decision_is_recorded_as_the_resolvers_caller_and_continues_the_run(explorer):
    instance_id, run_id = _waiting(form_schema=FORM)

    response = _decide(explorer, instance_id, headers={**ANN, "x-identity": "mallory", "x-decided-by": "mallory"},
                       verdict="revise", comment="tighten", values={"score": 4}, decision_id="d1",
                       decided_by="mallory", via="mcp")

    assert response.status_code == 200
    body = response.json()
    assert body["outcome"] == "recorded"
    assert body["continue"] == {"run_id": run_id, "state": "started", "error": None}
    assert (body["decision"]["verdict"], body["decision"]["values"], body["decision"]["decided_by"],
            body["decision"]["via"]) == ("revise", {"score": 4}, "ann", "mcp")
    record = _record(instance_id)
    assert (record["decided_by"], record["decided_by_tenant"], record["decided_by_kind"]) == ("ann", "acme", "person")
    assert explorer.runner.started == [run_id]


def test_the_same_decision_sent_twice_is_200_both_times_and_starts_one_continue(explorer):
    instance_id, run_id = _waiting()

    first = _decide(explorer, instance_id, decision_id="once", comment="fine")
    again = _decide(explorer, instance_id, decision_id="once", comment="fine")

    assert (first.status_code, again.status_code) == (200, 200)
    assert (first.json()["outcome"], again.json()["outcome"]) == ("recorded", "repeated")
    assert again.json()["continue"]["state"] == "not_started"
    assert explorer.runner.started == [run_id]


def test_no_identity_is_401_and_changes_nothing(explorer):
    instance_id, _ = _waiting()
    before = _record(instance_id)

    assert _decide(explorer, instance_id, headers={"x-identity": "ann"}, decided_by="ann").status_code == 401
    assert explorer.get("/api/v1/reviews").status_code == 401
    assert explorer.get(_path(instance_id)).status_code == 401
    assert _record(instance_id) == before


def test_an_assigned_review_refuses_a_caller_it_does_not_name_and_takes_one_it_names_or_a_member_of_its_group(explorer):
    by_name, _ = _waiting(assigned_reviewers=["ann"], assigned_groups=["ops"])
    by_group, _ = _waiting(assigned_reviewers=["ann"], assigned_groups=["ops"])
    before = _record(by_name)

    refused = _decide(explorer, by_name, headers={"x-test-id": "bob", "x-test-groups": "legal"})

    assert refused.status_code == 403
    assert _record(by_name) == before
    assert _decide(explorer, by_name, headers=ANN).status_code == 200
    assert _decide(explorer, by_group, headers={"x-test-id": "bob", "x-test-groups": "legal,ops"}).status_code == 200


def test_a_review_with_no_assignment_takes_any_caller_of_the_tenant_the_runs_starter_included(explorer):
    instance_id, _ = _waiting(run_metadata={"started_by": "carol"})
    other, _ = _waiting()

    assert _decide(explorer, instance_id, headers={"x-test-id": "carol"}).status_code == 200
    assert _decide(explorer, other, headers={"x-test-id": "dave"}).status_code == 200


def test_a_service_decides_only_a_review_that_names_it_or_its_group(explorer):
    unassigned, _ = _waiting()
    names_it, _ = _waiting(assigned_reviewers=["bot"])
    service = {"x-test-id": "bot", "x-test-kind": "service"}
    before = _record(unassigned)

    assert _decide(explorer, unassigned, headers=service).status_code == 403
    assert _record(unassigned) == before
    assert _decide(explorer, names_it, headers=service).status_code == 200
    assert _record(names_it)["decided_by_kind"] == "service"


def test_a_decision_on_no_such_review_is_404(explorer):
    assert _decide(explorer, "draft-nope").status_code == 404


def test_a_different_decision_after_one_is_recorded_is_409_naming_who_and_when(explorer):
    instance_id, _ = _waiting()
    assert _decide(explorer, instance_id, decision_id="first").status_code == 200
    before = _record(instance_id)

    response = _decide(explorer, instance_id, headers={"x-test-id": "bob"}, verdict="reject", decision_id="second")

    assert response.status_code == 409
    assert response.json()["detail"] == {"error": "already_decided", "decided_by": "ann",
                                         "decided_at": before["decided_at"], "verdict": "approve"}
    assert _record(instance_id) == before


def test_a_decision_on_a_review_that_no_longer_waits_is_409_not_waiting(explorer):
    cancelled, _ = _waiting()
    ReviewStore().cancel_for_instance(cancelled)
    late, _ = _waiting(timeout_seconds=60)
    record = _record(late)
    past = {key: (datetime.fromisoformat(record[key]) - timedelta(hours=1)).isoformat()
            for key in ("awaiting_at", "deadline")}
    get_config().get_document_store().update(REVIEWS_COLLECTION, Filter.of(instance_id=late, step_id="r"),
                                             UpdateSpec(set=past))

    for instance_id, state in ((cancelled, "canceled"), (late, "timed_out")):
        before = _record(instance_id)
        response = _decide(explorer, instance_id)
        assert response.status_code == 409
        assert response.json()["detail"]["error"] == "not_waiting"
        after = _record(instance_id)
        assert after["state"] == state and after.get("verdict") is None
        if state == "canceled":
            assert after == before


def test_a_decision_for_an_earlier_attempt_is_409_stale(explorer):
    instance_id, _ = _waiting()
    ReviewStore().put_awaiting(instance_id, "r", label="Check the draft", attempt_epoch=1, timeout_seconds=3600)
    before = _record(instance_id)

    response = _decide(explorer, instance_id, attempt_epoch=0)

    assert response.status_code == 409
    assert response.json()["detail"] == {"error": "stale", "attempt_epoch": 1}
    assert _record(instance_id) == before


@pytest.mark.parametrize("body", [
    {"values": {"score": 9}},
    {"values": {"score": 3, "extra": True}},
    {"verdict": "ship it"},
    {"edits": {"report.md": {"base64": "not base64!"}}},
    {"edits": {"report.md": {"text": "a", "base64": "YQ=="}}},
    {"edits": {"report.md": {}}},
    {"edits": {"../escape.md": {"text": "a"}}},
], ids=["value-out-of-range", "value-not-in-form", "verdict-not-offered", "bad-base64", "text-and-base64",
        "no-content", "edit-outside"])
def test_a_decision_the_review_cannot_take_is_422_and_changes_nothing(explorer, body):
    instance_id, _ = _waiting(form_schema=FORM, verdicts=["approve", "reject"])
    before = _record(instance_id)

    response = _decide(explorer, instance_id, **{"values": {"score": 3}, **body})

    assert response.status_code == 422
    assert _record(instance_id) == before
    assert explorer.runner.started == []


def test_a_continue_that_fails_keeps_the_decision_says_it_is_pending_and_the_same_request_tries_again(explorer):
    instance_id, run_id = _waiting()
    explorer.runner.fail = True

    first = _decide(explorer, instance_id, decision_id="d1")

    assert first.status_code == 200
    assert first.json()["outcome"] == "recorded" and first.json()["decision"]["verdict"] == "approve"
    assert first.json()["continue"]["state"] == "pending"
    assert "the queue is down" in first.json()["continue"]["error"]
    assert _record(instance_id)["state"] == "continue"
    assert explorer.runner.started == []

    again = _decide(explorer, instance_id, decision_id="d1")

    assert again.status_code == 200 and again.json()["outcome"] == "repeated"
    assert again.json()["continue"] == {"run_id": run_id, "state": "started", "error": None}
    assert explorer.runner.started == [run_id]


def test_a_runner_whose_reviews_wait_in_process_starts_no_continue(explorer):
    set_runner(InProcessRunner())
    instance_id, run_id = _waiting(runner="in-process")

    response = _decide(explorer, instance_id)

    assert response.status_code == 200
    assert response.json()["continue"] == {"run_id": run_id, "state": "in_process", "error": None}


@pytest.mark.asyncio
async def test_of_twenty_different_decisions_sent_together_one_is_recorded_and_the_rest_are_409(explorer):
    instance_id, run_id = _waiting()
    transport = httpx.ASGITransport(app=explorer.app_)

    async with httpx.AsyncClient(transport=transport, base_url="http://localhost") as client:
        responses = await asyncio.gather(*(
            client.post(_path(instance_id, tail="/decision"), headers={"x-test-id": f"reviewer-{i}"},
                        json={"verdict": "approve" if i % 2 else "reject", "comment": f"take {i}",
                              "decision_id": f"d{i}"})
            for i in range(20)))

    codes = sorted(r.status_code for r in responses)
    assert codes == [200] + [409] * 19
    assert {r.json()["detail"]["error"] for r in responses if r.status_code == 409} == {"already_decided"}
    [winner] = [r.json() for r in responses if r.status_code == 200]
    assert _record(instance_id)["decision_id"] == winner["decision"]["decision_id"]
    assert explorer.runner.started == [run_id]


def test_a_namespaced_instance_is_addressed_as_one_encoded_segment(explorer):
    instance_id, _ = _waiting(instance_id=f"@local/demo/draft-{uuid.uuid4().hex[:8]}")

    [entry] = explorer.get("/api/v1/reviews", headers=ANN).json()["items"]

    assert entry["review_url"] == f"/reviews/{quote(instance_id, safe='')}/r"
    assert explorer.get(_path(instance_id), headers=ANN).json()["instance_id"] == instance_id
    assert _decide(explorer, instance_id).status_code == 200


def test_legacy_review_cancellation_reads_as_canceled(explorer):
    instance_id, _ = _waiting()
    get_config().get_document_store().update(
        REVIEWS_COLLECTION, Filter.of(instance_id=instance_id), UpdateSpec(set={"state": "cancelled"}))
    for spelling in ("cancelled", "canceled"):
        response = explorer.get("/api/v1/reviews", params={"state": spelling}, headers=ANN)
        assert response.status_code == 200
        assert response.json()["items"][0]["state"] == "canceled"
    assert _record(instance_id)["state"] == "canceled"
