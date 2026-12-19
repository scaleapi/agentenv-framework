"""Seed a scratch store with the view fixtures and serve the explorer over it, for the explorer's browser suite and for a
look by hand.

    python -m tst.browser.view_fixtures --static src/agent_env/explorer/ui/out [--port 8290] [--state DIR] [--as local]

It writes the two example views (``src/agent_env/examples/views``), the hostile views and trees under
``tst/data/views``, Universes that name them, and runs that wait at a review, each as a run of a stored task would
leave it: the task, its run record saved WAITING, its instance with the files its collect steps stored, its review in
the review store, and, for a later round, the earlier round's run and decision. It writes the questions two runs ask a
person, as the human A2A endpoint stores them. Then it runs the explorer on 127.0.0.1 with the review, ask and
identity routes as they are, its callers named by ``CookieIdentity`` and its runner ``FixtureRunner``, and prints one
JSON line naming the URLs once it is serving.

    python -m tst.browser.view_fixtures --state DIR --ask-again INSTANCE STEP

asks a review again for its next attempt, as a step a rollback runs again does, in the stores under ``DIR`` while the
explorer serves them.
"""

from __future__ import annotations

import argparse
import json
import mimetypes
import os
import sys
import tempfile
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, ClassVar, Optional

from agent_env.explorer.identity import Identity, IdentityResolver
from agent_env.runner.runner import RunHandle, Runner

REPO = Path(__file__).resolve().parents[2]
DATA = REPO / "tst" / "data" / "views"
DEMO = DATA / "demo"
EXAMPLES = REPO / "src" / "agent_env" / "examples" / "views" / "artifacts"
LIMITS = ("loop", "memory", "huge-tree", "deep-tree", "huge-output")

#: The cookie a browser is signed in by, naming one of ``PEOPLE``.
COOKIE = "agentenv-fixture-person"
#: Who may sign in, and the groups each is a member of. ``outsider`` may decide no review that names anyone.
PEOPLE: dict[str, tuple[str, ...]] = {
    "local": ("reviewers",),
    "another-reviewer": ("reviewers",),
    "legal-reviewer": ("legal",),
    "outsider": (),
}
#: A task whose run's first continue fails, as a queue that can't be reached does.
FLAKY_TASK = "flaky-queue"


class CookieIdentity(IdentityResolver):
    """The browser suite's people, signed in by a session cookie as a hosted explorer signs a browser in: ``COOKIE``
    names one of ``PEOPLE``. No cookie is ``default``, no one unless given, and a name that isn't one of them is no
    one: no identity, which the routes answer 401."""

    def __init__(self, default: Optional[str] = None) -> None:
        self.default = default

    async def resolve(self, request) -> Optional[Identity]:
        person = request.cookies.get(COOKIE) or self.default
        if person not in PEOPLE:
            return None
        return Identity(id=person, tenant="fixtures", groups=PEOPLE[person])


class FixtureRunner(Runner):
    """A runner that saves waiting runs, as a queue-backed runner does, with no worker behind it: a continue takes the
    run as a worker's pass would (``run_store.resume``) and plays nothing, a cancel ends a waiting run as such a runner
    must (``cancel_waiting_run``), and the first continue of a run of ``FLAKY_TASK`` fails. It starts no runs."""

    type: ClassVar[str] = "fixtures"
    saves_waiting_runs: ClassVar[bool] = True

    def __init__(self) -> None:
        self._failed: set[str] = set()

    async def submit(self, task_id, task_version=None, **_) -> RunHandle:
        raise NotImplementedError("the fixtures' runner starts no runs: its runs are seeded waiting")

    async def status(self, run_id):
        from agent_env.runner import store as run_store

        return run_store.get_run(run_id)

    async def cancel(self, run_id: str) -> bool:
        from agent_env.runner.execution import cancel_waiting_run

        return await cancel_waiting_run(run_id)

    async def continue_run(self, run_id: str) -> bool:
        from agent_env.runner import store as run_store

        record = run_store.get_run(run_id)
        if record is not None and record.task_id == FLAKY_TASK and run_id not in self._failed:
            self._failed.add(run_id)
            raise ConnectionError("the run queue did not answer")
        return run_store.resume(run_id)


def _configure(state: Path, static: Optional[Path], person: Optional[str] = None) -> None:
    """Local stores under ``state``, the fixtures' identity resolver, signing in ``person`` when a browser has no cookie,
    and their runner: set before anything resolves the config."""
    state.mkdir(parents=True, exist_ok=True)
    config = state / "config.toml"
    lines = ['[stores]', 'document = "local"', 'object = "local"', '',
             '[runner]', f'impl = "{__name__}:FixtureRunner"', '',
             '[explorer.identity]', f'impl = "{__name__}:CookieIdentity"']
    if person is not None:
        lines += ['', '[explorer.identity.config]', f'default = "{person}"']
    if static is not None:
        lines += ['', '[explorer]', f'static_dir = "{static}"']
    config.write_text("\n".join(lines) + "\n")
    os.environ["XDG_STATE_HOME"] = str(state / "state")
    os.environ["AGENT_ENV_CONFIG"] = str(config)


def _since(minutes: float) -> str:
    return (datetime.now(timezone.utc) - timedelta(minutes=minutes)).isoformat()


# --- views and Universes ------------------------------------------------------------------------------------------


def _scripted(scratch: Path, id: str, title: str, script: str, inputs: Optional[dict] = None):
    from agent_env.artifact import ViewArtifact

    folder = scratch / id
    folder.mkdir(parents=True)
    (folder / "view.json").write_text(json.dumps(
        {"format": "agentenv-view/v1", "title": title, "inputs": inputs or {}, "script": "view.js"}))
    (folder / "view.js").write_text(script)
    return ViewArtifact.put(id, view_dir=folder)


def _static(scratch: Path, id: str, title: str, ui: dict):
    from agent_env.artifact import ViewArtifact

    folder = scratch / id
    folder.mkdir(parents=True)
    (folder / "view.json").write_text(json.dumps({"format": "agentenv-view/v1", "title": title, "ui": ui}))
    return ViewArtifact.put(id, view_dir=folder)


def _files(id: str, files: dict[str, Path | bytes]) -> dict[str, Any]:
    from agent_env.artifact.artifacts.file import FileArtifact
    from agent_env.store.ids import derive_path_id

    stored = {}
    for name, source in files.items():
        if isinstance(source, bytes):
            stored[name] = FileArtifact.put_bytes(
                derive_path_id(id, name), description=f"{name} of {id}", filename=Path(name).name, content=source,
                content_type=mimetypes.guess_type(name)[0] or "application/octet-stream")
        else:
            stored[name] = FileArtifact.put(derive_path_id(id, name), description=f"{name} of {id}",
                                            file_path=str(source))
    return stored


def _universe(id: str, files: dict[str, Path | bytes], view: Optional[str] = None):
    from agent_env.artifact import FileArtifactUniverse

    return FileArtifactUniverse.put(id, file_artifacts=_files(id, files), view=view)


# --- runs waiting at a review -------------------------------------------------------------------------------------


def _task(task_id: str, collects: dict[str, list[str]], review, views: Optional[dict[str, str]] = None):
    """A stored task: a collect step per entry of ``collects`` (its id, the paths it collects, and the view ``views``
    names for its Universe, if any), then ``review``."""
    from agent_env.task import Task
    from agent_env.task_step.task_step import TaskStepDependency
    from agent_env.task_step.task_steps.collect_artifacts import CollectArtifactsTaskStep

    steps = [CollectArtifactsTaskStep(id=step_id, version=None, agent_name="writer", artifact_paths=paths,
                                      view=(views or {}).get(step_id))
             for step_id, paths in collects.items()]
    review.depends_on = [TaskStepDependency(task_step_id=step.id) for step in steps]
    return Task.put(id=task_id, steps=[*steps, review])


def _collected(instance_id: str, step_id: str, files: dict[str, Path | bytes], task=None) -> dict:
    """What a collect step leaves on its run's context: the files' objects and the Universe it stored them as, which
    names the view the step names, as the step writes it, when ``task`` holds the step."""
    step = next((s for s in task.steps if s.id == step_id), None) if task is not None else None
    universe = _universe(f"{instance_id}-{step_id}", files, view=getattr(step, "view", None))
    stored = universe.get_file_artifacts()
    return {"artifacts": {path: artifact.object_url for path, artifact in stored.items()},
            "file_artifact_universe": {"id": universe.id, "version": universe.version}}


def _waiting_run(task, instance_id: str, collected: dict[str, dict], *, waited_minutes: float = 5,
                 sandboxes: tuple[dict, ...] = (), runner: str = FixtureRunner.type,
                 carried: Optional[dict] = None) -> str:
    """A run of ``task`` saved WAITING at its review, as a runner that saves waiting runs leaves it: its run record,
    its instance with ``collected`` on its context, and its review in the review store, waiting ``waited_minutes``.
    ``carried`` is the earlier round's decision its run was started with. Its run id."""
    from agent_env.config import get_config
    from agent_env.runner import store as run_store
    from agent_env.runner.runner import RunRecord, RunStatus
    from agent_env.store import Filter, UpdateSpec
    from agent_env.task_step.context import REVIEW_DECISIONS_KEY
    from agent_env.task_step.review_store import REVIEWS_COLLECTION, ReviewStore

    review = task.steps[-1]
    run_id = f"{instance_id}-run"
    store = ReviewStore()
    store.put_awaiting(
        instance_id, review.id, label=review.label, attempt_epoch=0, timeout_seconds=review.timeout_seconds,
        run_id=run_id, instructions=review.instructions, verdicts=review.verdicts, form_schema=review.form_schema,
        view=review.view, assigned_reviewers=review.assigned_reviewers or None,
        assigned_groups=review.assigned_groups or None)
    shift = timedelta(minutes=waited_minutes)
    record = store.get(instance_id, review.id)
    moved = {key: (datetime.fromisoformat(record[key]) - shift).isoformat() for key in ("awaiting_at", "deadline")}
    docs = get_config().get_document_store()
    docs.update(REVIEWS_COLLECTION, Filter.of(instance_id=instance_id, step_id=review.id), UpdateSpec(set=moved))
    waiting = {"step_id": review.id, "kind": "review", "since": moved["awaiting_at"], "deadline": moved["deadline"],
               "sandboxes": [dict(s) for s in sandboxes]}
    metadata = {REVIEW_DECISIONS_KEY: {review.id: carried}} if carried else {}
    run_store.insert_run(RunRecord(
        run_id=run_id, runner=runner, task_id=task.id, task_version=task.version, instance_id=instance_id,
        status=RunStatus.WAITING, waiting=waiting, overrides={"metadata": metadata}))
    docs.insert("task_instances", {
        "instance_id": instance_id, "task_id": task.id, "task_version": task.version, "status": "waiting",
        "current_step": len(task.steps) - 1, "total_steps": len(task.steps), "waiting": waiting,
        "context": {"metadata": {"workflow_id": run_id, "collected_artifacts": collected,
                                 **({REVIEW_DECISIONS_KEY: metadata[REVIEW_DECISIONS_KEY]} if carried else {})}}})
    return run_id


def _decided(instance_id: str, step_id: str, decided_by: str, **decision) -> dict:
    """Decide an earlier round's review as ``decided_by`` did, and return the decision as its run carries it to the
    next round's run (``review_decisions[<step id>]``)."""
    from agent_env.runner import store as run_store
    from agent_env.runner.runner import RunStatus
    from agent_env.task_step.review_store import ReviewStore

    result = ReviewStore().set_decision(instance_id, step_id, decided_by=decided_by, via="page", **decision)
    assert result.outcome == "recorded", f"the earlier round's decision was not recorded: {result.outcome}"
    record = result.record
    run_store.mark_terminal(record["run_id"], RunStatus.COMPLETED)
    return {"decision": record["state"], **{key: record[key] for key in (
        "decided_by", "verdict", "comment", "values", "decision_id", "decided_at", "via", "edits", "edits_universe")
        if record.get(key) is not None}}


REPORT_FORM = {"type": "object", "properties": {
    "risk": {"type": "string", "enum": ["low", "medium", "high"]},
    "ranking": {"type": "array", "items": {"type": "string"}}}}
SCORE_FORM = {"type": "object", "required": ["score"], "properties": {
    "score": {"type": "integer", "title": "Score", "enum": [1, 2, 3, 4, 5]},
    "follow_up": {"type": "boolean", "title": "Needs a follow-up"},
    "tags": {"type": "array", "title": "Tags", "items": {"enum": ["accurate", "short", "unclear"]}},
    "notes": {"type": "string", "title": "Notes", "maxLength": 2000}}}
#: An HTML file a run wrote that tries to reach out, which a review shows as static HTML.
HOSTILE_HTML = DATA / "hostile_html" / "hostile_overview.html"
#: The edit the first round's reviewer made of the first round's report: the new launch day, and Support's approval.
ROUND_ONE_EDIT = (DEMO / "round1" / "report.md").read_text() \
    .replace("**Tuesday**", "**Thursday**").replace("from Design before", "from Design and Support before")


def _reviews() -> list[dict]:
    """Every run that waits at a review, and the earlier round of the first: what each is, for the suite to read."""
    from agent_env.task_step.task_steps.review import ReviewTaskStep

    report = {"report.md": DEMO / "round2" / "report.md", "data.csv": DEMO / "round2" / "data.csv",
              "reviewer_overview.html": DEMO / "round2" / "reviewer_overview.html"}
    draft = _task("draft-report", {"collect": [*report, "appendix/hostile_overview.html"],
                                   "collect-crm": ["crm/accounts.jsonl"]}, ReviewTaskStep(
        id="review", version=None, label="Review the draft report",
        instructions="Check the launch date and the plans. Rank the plans, say how risky the launch is, and fix the "
                     "report if a line is wrong.",
        timeout_seconds=6 * 3600, verdicts=["approve", "revise", "reject"], form_schema=REPORT_FORM,
        view="report-review", assigned_reviewers=["local"]), views={"collect-crm": "accounts"})
    # Round 1: the draft as first written, returned for revision with an edit of the report.
    first = "run-report-6"
    _waiting_run(draft, first, {"collect": _collected(first, "collect", {"report.md": DEMO / "round1" / "report.md"})},
                 waited_minutes=300)
    carried = _decided(first, "review", "another-reviewer", verdict="revise", decision_id="round-1",
                       comment="Support has not signed off yet.",
                       values={"risk": "medium", "ranking": ["Plan A", "Plan B", "Plan C"]},
                       edits={"report.md": ROUND_ONE_EDIT.encode()})
    # Round 2: the revised draft, started with round 1's decision.
    second = "run-report-7"
    _waiting_run(draft, second, {
        "collect": _collected(second, "collect", {**report, "appendix/hostile_overview.html": HOSTILE_HTML}, draft),
        "collect-crm": _collected(second, "collect-crm", {"crm/accounts.jsonl": DEMO / "crm" / "accounts.jsonl"}, draft),
    }, waited_minutes=42,
                 sandboxes=({"sandbox_id": "sandbox-report-7", "sandbox_type": "local", "slot": "writer"},),
                 carried=carried)

    summaries = _task("summaries", {"collect": ["report.md"]}, ReviewTaskStep(
        id="check", version=None, label="Check the generated summary",
        instructions="Score the summary and say whether it needs a follow-up.", timeout_seconds=24 * 3600,
        verdicts=["approve", "reject"], form_schema=SCORE_FORM, assigned_groups=["reviewers"]))
    for instance_id, waited in (("run-plain-3", 15), ("run-team-11", 12), ("run-team-12", 11)):
        _waiting_run(summaries, instance_id, {"collect": _collected(instance_id, "collect", {"report.md": report["report.md"]})},
                     waited_minutes=waited)

    checklists = _task("checklists", {"collect": ["report.md", "review/view.json", "review/view.js"]}, ReviewTaskStep(
        id="review", version=None, label="Checklist written by the run",
        instructions="The run wrote its own review view; use it.", verdicts=["approve", "reject"],
        view="./review/view.json", assigned_reviewers=["local"]))
    _waiting_run(checklists, "run-file-view-2", {"collect": _collected("run-file-view-2", "collect", {
        "report.md": report["report.md"], "review/view.json": DEMO / "review" / "view.json",
        "review/view.js": DEMO / "review" / "view.js"})}, waited_minutes=5,
        sandboxes=({"sandbox_id": "sandbox-fv-2", "sandbox_type": "local", "slot": "writer"},))

    contracts = _task("contracts", {"collect": ["report.md"]}, ReviewTaskStep(
        id="sign-off", version=None, label="Legal sign-off", instructions="Only the legal group decides this one.",
        timeout_seconds=3600, verdicts=["approve", "reject"], assigned_groups=["legal"]))
    _waiting_run(contracts, "run-other-9", {"collect": _collected("run-other-9", "collect", {"report.md": report["report.md"]})},
                 waited_minutes=90)
    _waiting_run(contracts, "run-other-10", {"collect": _collected("run-other-10", "collect", {"report.md": report["report.md"]})},
                 waited_minutes=80)

    flaky = _task(FLAKY_TASK, {"collect": ["report.md"]}, ReviewTaskStep(
        id="approve", version=None, label="Approve the nightly summary",
        instructions="Anyone may approve this one. Its runner's queue drops the first continue.",
        verdicts=["approve", "reject"]))
    _waiting_run(flaky, "run-flaky-4", {"collect": _collected("run-flaky-4", "collect", {"report.md": report["report.md"]})},
                 waited_minutes=30)

    handed_off = _task("handed-off", {"collect": ["report.md"]}, ReviewTaskStep(
        id="approve", version=None, label="Approve a run another runner plays",
        instructions="This run is another runner's, so this explorer starts nothing when it is decided.",
        verdicts=["approve", "reject"], assigned_reviewers=["local"]))
    _waiting_run(handed_off, "run-elsewhere-5", {"collect": _collected("run-elsewhere-5", "collect", {
        "report.md": report["report.md"]})}, waited_minutes=20, runner="another-runner")

    stale = _task("asked-again", {"collect": ["report.md"]}, ReviewTaskStep(
        id="review", version=None, label="A review its step asks again", verdicts=["approve", "reject"],
        assigned_reviewers=["local"]))
    _waiting_run(stale, "run-asked-again-8", {"collect": _collected("run-asked-again-8", "collect", {
        "report.md": report["report.md"]})}, waited_minutes=10)
    return [{"instance_id": first, "step_id": "review", "round": 1}]


def _asks() -> list[str]:
    """Two questions runs ask a person, as the human A2A endpoint stores a ``message/send``. Their ask ids."""
    from agent_env.explorer.ask_store import get_ask_store
    from agent_env.task.store import find_task_instance

    ids = []
    for instance_id, question in (("run-report-7", "Which region should the report cover first?"),
                                  ("run-plain-3", "Is a one-page limit fine?")):
        instance = find_task_instance(instance_id)
        record = get_ask_store().ask(
            {"role": "agent", "messageId": f"{instance_id}-ask", "parts": [{"kind": "text", "text": question}]},
            instance_id=instance_id, run_id=instance.context["metadata"]["workflow_id"], task_id=instance.task_id,
            asked_by="framework", asked_by_tenant="fixtures", asked_by_kind="service")
        ids.append(record["ask_id"])
    return ids


def seed(scratch: Path) -> dict[str, Any]:
    """Write every fixture to the configured stores."""
    from agent_env.artifact import ViewArtifact

    report = {"report.md": DEMO / "round2" / "report.md", "data.csv": DEMO / "round2" / "data.csv",
              "reviewer_overview.html": DEMO / "round2" / "reviewer_overview.html"}

    ViewArtifact.put("report-review", view_dir=EXAMPLES / "report-review")
    ViewArtifact.put("accounts", view_dir=EXAMPLES / "accounts")
    ViewArtifact.put("hostile", view_dir=DATA / "hostile")
    _universe("demo-accounts", {"crm/accounts.jsonl": DEMO / "crm" / "accounts.jsonl"}, view="accounts")
    _universe("demo-hostile", {"report.md": report["report.md"], "data.csv": report["data.csv"]}, view="hostile")

    trees = json.loads((DATA / "hostile_trees.json").read_text())
    tree_scope = {"report.md": report["report.md"], "reviewer_overview.html": report["reviewer_overview.html"]}
    for i, (label, tree) in enumerate(trees):
        _scripted(scratch, f"hostile-tree-{i}", label,
                  f"function init(ctx) {{ return {{}}; }}\nfunction view(state, ctx) {{ return {json.dumps(tree)}; }}\n")
        _universe(f"demo-hostile-tree-{i}", tree_scope, view=f"hostile-tree-{i}")
    markdown = json.loads((DATA / "hostile_markdown.json").read_text())
    _static(scratch, "hostile-markdown", "Markdown that points elsewhere", markdown)
    _universe("demo-hostile-markdown", tree_scope, view="hostile-markdown")
    for name in LIMITS:
        _scripted(scratch, f"limit-{name}", f"A view that breaks a limit: {name}", (DATA / "limits" / f"{name}.js").read_text())
        _universe(f"demo-limit-{name}", {"report.md": report["report.md"]}, view=f"limit-{name}")
    _static(scratch, "escape-hatch", "Static HTML that tries to reach out",
            {"type": "html", "ref": "hostile_overview.html", "title": "Hostile overview"})
    _universe("demo-escape-hatch", {"hostile_overview.html": DATA / "hostile_html" / "hostile_overview.html"},
              view="escape-hatch")

    earlier = _reviews()
    asks = _asks()
    return {"trees": [label for label, _ in trees], "limits": list(LIMITS), "asks": asks, "earlier_rounds": earlier,
            "people": {name: list(groups) for name, groups in PEOPLE.items()}, "cookie": COOKIE}


def ask_again(instance_id: str, step_id: str) -> int:
    """Ask a waiting review again for its next attempt, as a step a rollback runs again does: the attempt it asks for
    now."""
    from agent_env.task_step.review_store import ReviewStore

    store = ReviewStore()
    record = store.get(instance_id, step_id)
    attempt = (record.get("attempt_epoch") or 0) + 1
    store.put_awaiting(instance_id, step_id, label=record.get("label"), attempt_epoch=attempt,
                       timeout_seconds=record.get("timeout_seconds"), run_id=record.get("run_id"),
                       verdicts=record.get("verdicts"), assigned_reviewers=record.get("assigned_reviewers"),
                       assigned_groups=record.get("assigned_groups"))
    return attempt


def main(argv: Optional[list[str]] = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--port", type=int, default=8290)
    parser.add_argument("--static", type=Path, help="the built explorer UI (npm run build:static writes out/)")
    parser.add_argument("--state", type=Path, help="where the scratch stores go; a new folder under ~/.cache by default")
    parser.add_argument("--as", dest="person", choices=sorted(PEOPLE),
                        help="sign in a browser that has no cookie as this person, for a look by hand")
    parser.add_argument("--ask-again", nargs=2, metavar=("INSTANCE", "STEP"),
                        help="ask a review in the stores under --state again for its next attempt, and exit")
    args = parser.parse_args(argv)

    if args.ask_again:
        if not args.state:
            parser.error("--ask-again needs the --state the explorer serves")
        _configure(args.state, None)
        print(json.dumps({"attempt_epoch": ask_again(*args.ask_again)}), flush=True)
        return

    cache = Path.home() / ".cache"
    cache.mkdir(exist_ok=True)
    state = args.state or Path(tempfile.mkdtemp(prefix="agentenv-view-fixtures-", dir=cache))
    static = args.static.resolve() if args.static else None
    _configure(state, static, args.person)

    import uvicorn

    from agent_env.explorer.app import create_app

    with tempfile.TemporaryDirectory(dir=cache) as scratch:
        seeded = seed(Path(scratch))
    app = create_app(static_dir=str(static) if static else None)
    base = f"http://127.0.0.1:{args.port}"
    print(json.dumps({"serving": base, "state": str(state), **seeded,
                      "universes": f"{base}/universes", "reviews": f"{base}/reviews"}), flush=True)
    uvicorn.run(app, host="127.0.0.1", port=args.port, log_level="warning")


if __name__ == "__main__":
    sys.exit(main())
