"""``agent-env eval run`` on the eval engine, through a fake runner that writes each run's task instance and result:
the instance's id first on stdout and its summary last, ``--json`` and ``--output-dir``, the exit codes and which wins,
the refusals made before anything runs, and a Ctrl-C or SIGTERM before the eval starts or after the run has ended."""

import importlib
import json
import signal
import types

import pytest
from click.testing import CliRunner

from agent_env.cli import cli
from agent_env.cli.eval.summary_output import render_summary
from agent_env.config import set_runner
from agent_env.config.runtime import Config
from agent_env.eval import Eval
from agent_env.eval.engine import EvalDriver, EvalRun
from agent_env.eval.instance import EvalInstanceStatus
from agent_env.eval.instance_store import get_eval_instance, get_slots, list_eval_instances
from agent_env.eval.summary.load import read_summary_inputs
from agent_env.task import Task
from tst.unit.eval.engine.helpers import Check, FakeRunner
from tst.unit.eval.summary.helpers import grade, result

eval_run = importlib.import_module("agent_env.cli.eval.run")  # the package's ``run`` is the click command
pytestmark = pytest.mark.usefixtures("local_stores")
PASSED = result("passed", grades={"check": grade(1.0)})
BELOW = result("below_threshold", grades={"check": grade(0.5)})
UNGRADED = result("ungraded", cause="verifier_failed")
AGENT_TIMED_OUT = result("ungraded", cause="agent_timeout")


@pytest.fixture
def eval_of(monkeypatch):
    """Stores tasks named ``check`` graded (or as ``grades`` name) and an eval ``evals/smoke`` listing them."""
    steps = {**Config().task_step_registry(), Check.type: Check}
    monkeypatch.setattr(Config, "task_step_registry", lambda self: steps)
    monkeypatch.setattr(EvalDriver, "POLL_SECONDS", 0.001)

    def make(*tasks, unpinned=()):
        stored = [Task.put(id=f"tasks/{name}", steps=[Check(g) for g in grades or ("check",)])
                  for name, grades in tasks]
        listed = types.SimpleNamespace(id="evals/smoke", version=1, tasks=[
            types.SimpleNamespace(task_id=task.id, task_version=None if task.id in unpinned else task.version)
            for task in stored])
        monkeypatch.setattr(Eval, "get", classmethod(lambda cls, id, version=None: listed))
        return stored

    return make


def invoke(runner, *args):
    set_runner(runner)
    return CliRunner().invoke(cli, ["eval", "run", "--id", "evals/smoke", *args])


def test_the_instances_id_opens_stdout_and_its_summary_closes_it(eval_of):
    eval_of(("a", None), ("b", None))
    outcome = invoke(FakeRunner(lambda run: PASSED), "--k", "2")
    lines = outcome.stdout.splitlines()
    [instance] = list_eval_instances()
    summary = render_summary(get_eval_instance(instance.id), read_summary_inputs(instance.id).summarize().to_dict())
    assert outcome.exit_code == 0, outcome.output
    assert lines[0] == f"Eval instance {instance.id}" and lines[-len(summary):] == summary
    assert summary[0].startswith(f"evals/smoke v1 · instance {instance.id} · finished")
    assert "Fetching eval" in outcome.stderr and "Fetching eval" not in outcome.stdout
    assert [slot.state for slot in get_slots(instance.id)] == ["graded"] * 4


def test_a_run_below_its_threshold_prints_below_threshold_never_passed(eval_of):
    eval_of(("a", None))
    outcome = invoke(FakeRunner(lambda run: BELOW))
    assert "[tasks/a] below threshold" in outcome.stdout and "PASSED" not in outcome.output
    assert outcome.exit_code == 0


def test_json_is_one_document_on_stdout_and_output_dir_writes_it_inside_the_folder(eval_of, tmp_path):
    eval_of(("a", None))
    folder = tmp_path / "out"
    outcome = invoke(FakeRunner(lambda run: PASSED), "--json", "--output-dir", str(folder))
    document = json.loads(outcome.stdout)
    assert set(document) == {"eval_instance", "summary", "slots", "exit_code"} and document["exit_code"] == 0
    assert document["summary"]["form"] == "full" and len(document["slots"]) == 1
    assert [p.relative_to(folder).as_posix() for p in folder.rglob("*")] == ["eval_instance.json"]
    assert json.loads((folder / "eval_instance.json").read_text()) == document
    assert "Eval instance" in outcome.stderr


@pytest.mark.parametrize(("outcome_of", "args", "code"), [
    (lambda run: PASSED, (), 0),
    (lambda run: BELOW, ("--fail-under", "0.6"), 1),
    (lambda run: BELOW, ("--fail-under", "0.4"), 0),
    (lambda run: UNGRADED if run.task_id == "tasks/b" else PASSED, (), 2),
    (lambda run: UNGRADED if run.task_id == "tasks/b" else BELOW, ("--fail-under", "0.9"), 2),
    (lambda run: AGENT_TIMED_OUT if run.task_id == "tasks/b" else PASSED, (), 0),
    (lambda run: AGENT_TIMED_OUT if run.task_id == "tasks/b" else PASSED, ("--fail-under", "0.6"), 1),
], ids=["graded", "under-fail-under", "over-fail-under", "ungraded", "ungraded-beats-fail-under",
        "agent-failure-counts-0", "agent-failure-0-under-fail-under"])
def test_the_exit_code_says_how_the_instance_ended(eval_of, outcome_of, args, code):
    eval_of(("a", None), ("b", None))
    outcome = invoke(FakeRunner(outcome_of), *args)
    assert outcome.exit_code == code, outcome.output
    if code == 1:
        assert "The headline mean 0.5 is under --fail-under 0.6" in outcome.stdout


@pytest.mark.parametrize(("signum", "summary", "fail_under", "code"), [
    (signal.SIGINT, {"ungraded_by_cause": {"x": 1}, "mean": 0.1}, 0.9, 130),
    (signal.SIGTERM, {}, None, 143),
    (None, {"not_run_by_reason": {"budget": 1}, "mean": 0.1}, 0.9, 2),
    (None, {"mean": 0.1}, 0.9, 1),
    (None, {"mean": None}, 0.5, 1),
    (None, {"mean": 0.9}, 0.5, 0),
])
def test_a_signal_beats_an_ungraded_slot_which_beats_fail_under(signum, summary, fail_under, code):
    runs = {"ungraded_by_cause": summary.get("ungraded_by_cause", {}),
            "not_run_by_reason": summary.get("not_run_by_reason", {}), "pending": 0}
    mean = summary.get("mean")
    stats = {"runs": runs, "headline": {"mean": None if mean is None else {"value": mean}}}
    ended = EvalRun("i", EvalInstanceStatus.FINISHED, None, signum)
    assert eval_run.exit_code(ended, {"stats": stats}, fail_under) == code


def test_fail_under_with_a_task_without_one_headline_and_no_grade_is_refused_before_anything_runs(eval_of):
    eval_of(("a", None), ("b", ("check", "style")))
    runner = FakeRunner(lambda run: PASSED)
    outcome = invoke(runner, "--fail-under", "0.5")
    assert outcome.exit_code == 1 and "1 of 2 task(s) have no single headline" in outcome.stderr
    assert "tasks/b v1" in outcome.stderr and runner.submitted == [] and list_eval_instances() == []
    assert invoke(FakeRunner(lambda run: PASSED), "--fail-under", "0.5", "--grade", "check").exit_code == 0


def test_a_grade_some_task_lacks_is_refused_naming_them_before_anything_runs(eval_of):
    eval_of(("a", None), ("b", ("style",)))
    runner = FakeRunner(lambda run: PASSED)
    outcome = invoke(runner, "--grade", "check")
    assert outcome.exit_code == 1 and "1 of 2 tasks have no grade named 'check': tasks/b v1" in outcome.output
    assert runner.submitted == [] and list_eval_instances() == []


def test_the_scoring_settings_are_recorded_and_score_the_summary(eval_of):
    eval_of(("a", ("check", "style")))
    outcome = invoke(FakeRunner(lambda run: result("below_threshold", grades={"check": grade(0.5),
                                                                                "style": grade(1.0)})),
                     "--grade", "check", "--min-passing-score", "0.5", "--json")
    document = json.loads(outcome.stdout)
    stored = get_eval_instance(document["eval_instance"]["id"])
    assert (stored.settings.grade, stored.settings.min_passing_score) == ("check", 0.5)
    assert stored.intent_lock.scoring == {"grade": "check", "min_passing_score": 0.5}
    assert document["summary"]["stats"]["settings"] == {"grade": "check", "min_passing_score": 0.5}
    assert document["summary"]["stats"]["headline"]["pass_rate"]["value"] == 1.0


def test_a_task_the_eval_names_no_version_of_is_warned_of_with_the_version_it_ran(eval_of):
    eval_of(("a", None), unpinned=("tasks/a",))
    outcome = invoke(FakeRunner(lambda run: PASSED))
    assert "the eval names no version of tasks/a, so this run pins v1" in outcome.stderr


def test_more_concurrency_than_the_configured_workers_is_refused_before_anything_is_written(eval_of):
    eval_of(("a", None))
    outcome = invoke(FakeRunner(lambda run: PASSED, limit=2), "--max-concurrency", "3")
    assert outcome.exit_code == 1 and "runs at most 2 runs at once" in outcome.output
    assert list_eval_instances() == []


def test_a_failed_engine_records_its_error_prints_the_summary_and_exits_non_zero(eval_of):
    class RefusesTheSecond(FakeRunner):
        async def submit(self, task_id, task_version=None, **kwargs):
            if self.runs:
                raise RuntimeError("the runner is down")
            return await super().submit(task_id, task_version, **kwargs)

    eval_of(("a", None), ("b", None))
    outcome = invoke(RefusesTheSecond(polls=None))
    [instance] = list_eval_instances()
    assert outcome.exit_code != 0 and "The eval stopped: RuntimeError: the runner is down" in outcome.stderr
    assert (instance.status, instance.error) == ("interrupted", {"type": "RuntimeError",
                                                                  "message": "the runner is down"})
    assert "· interrupted" in outcome.output


def test_a_failed_engine_still_writes_the_instance_as_json_and_to_the_output_dir(eval_of, tmp_path):
    class RefusesTheSecond(FakeRunner):
        async def submit(self, task_id, task_version=None, **kwargs):
            if self.runs:
                raise RuntimeError("the runner is down")
            return await super().submit(task_id, task_version, **kwargs)

    eval_of(("a", None), ("b", None))
    folder = tmp_path / "out"
    outcome = invoke(RefusesTheSecond(polls=None), "--json", "--output-dir", str(folder))
    document = json.loads(outcome.stdout)
    assert outcome.exit_code == 1 and json.loads((folder / "eval_instance.json").read_text()) == document
    assert (document["exit_code"], document["eval_instance"]["status"]) == (1, "interrupted")
    assert document["eval_instance"]["error"] == {"type": "RuntimeError", "message": "the runner is down"}
    assert len(document["slots"]) == 2 and "The eval stopped" in outcome.stderr


def test_an_output_dir_that_cant_be_created_is_refused_before_anything_runs(eval_of, tmp_path):
    (tmp_path / "a-file").write_text("")
    eval_of(("a", None))
    outcome = invoke(FakeRunner(lambda run: PASSED), "--output-dir", str(tmp_path / "a-file" / "out"))
    assert outcome.exit_code == 2 and "can't create it" in outcome.output
    assert list_eval_instances() == []


@pytest.fixture
def signals_handled():
    """Ctrl-C and SIGTERM handled as a process handles them by default, for a test that sends them: a CI job started in
    the background runs with them ignored, and ``eval run`` keeps an ignore it inherits."""
    signal.signal(signal.SIGINT, signal.default_int_handler)
    signal.signal(signal.SIGTERM, signal.SIG_DFL)


@pytest.mark.parametrize("signum", [signal.SIGINT, signal.SIGTERM], ids=["SIGINT", "SIGTERM"])
def test_a_signal_after_the_run_has_ended_leaves_the_runs_own_exit_code(eval_of, monkeypatch, signals_handled, signum):
    render = eval_run.render_summary

    def interrupted_while_printing(instance, summary):
        signal.raise_signal(signum)
        return render(instance, summary)

    monkeypatch.setattr(eval_run, "render_summary", interrupted_while_printing)
    eval_of(("a", None))
    outcome = invoke(FakeRunner(lambda run: PASSED))
    assert outcome.exit_code == 0, outcome.output
    assert "Traceback" not in outcome.output and "finished" in outcome.stdout
    assert [signal.getsignal(s) for s in (signal.SIGINT, signal.SIGTERM)] == [signal.SIG_IGN, signal.SIG_IGN]


@pytest.mark.parametrize("signum", [signal.SIGINT, signal.SIGTERM], ids=["SIGINT", "SIGTERM"])
def test_a_signal_as_the_runner_stops_after_the_release_leaves_the_runs_own_exit_code(eval_of, signals_handled,
                                                                                      signum):
    class SignalledAsItStops(FakeRunner):
        async def stop(self):
            signal.raise_signal(signum)
            await super().stop()

    eval_of(("a", None))
    outcome = invoke(SignalledAsItStops(lambda run: BELOW), "--fail-under", "0.9")
    [instance] = list_eval_instances()
    assert (outcome.exit_code, instance.status) == (eval_run.EXIT_FAIL_UNDER, "finished"), outcome.output


@pytest.mark.parametrize("signum", [signal.SIGINT, signal.SIGTERM], ids=["SIGINT", "SIGTERM"])
def test_a_signal_before_the_eval_starts_exits_128_plus_it_and_writes_nothing(eval_of, monkeypatch, signals_handled,
                                                                              signum):
    monkeypatch.setattr(eval_run, "_echo_pinned", lambda plan: signal.raise_signal(signum))
    eval_of(("a", None))
    outcome = invoke(FakeRunner(lambda run: PASSED))
    assert outcome.exit_code == 128 + signum, outcome.output
    assert list_eval_instances() == [] and "Traceback" not in outcome.output
