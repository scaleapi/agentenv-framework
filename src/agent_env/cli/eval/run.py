"""``agent-env eval run``: an eval's tasks run on the eval engine (``agent_env.eval.engine``), through the configured
``[runner]``, recorded as an eval instance.

It prints the instance's id first and its summary last. What it prints before the instance exists (the eval, its
tasks, lint, what resolution pinned) goes to stderr, so stdout opens with the id; with ``--json``, stdout is one JSON
document and the progress goes to stderr too. It exits with what the instance says, the first of these that applies:
128 + the signal when a Ctrl-C or SIGTERM stopped it, ``EXIT_UNGRADED`` when a run gave the numbers no value (it
ended ungraded, but for its agent's own failure, which counts as 0, or never ran), and ``EXIT_FAIL_UNDER`` when the
headline mean, or ``--grade``'s, is under ``--fail-under``; else 0. A signal before the eval starts exits 128 + the
signal too, nothing written; one after the instance is released, as the command prints and exits, changes nothing.
When the engine fails once the instance exists, the instance is still written as ``--json`` and ``--output-dir`` ask,
its exit code 1, before the error."""

import json
import os
import signal
from typing import Any, Callable, Mapping, Optional

import click

from agent_env.cli.banner import print_banner
from agent_env.cli.eval.summary_output import render_summary
from agent_env.cli.identity import get_agent_env_client_id
from agent_env.cli.teardown_output import echo_finish_teardown, gone
from agent_env.cli.utils import judge_samples_option, min_judge_agreement_option
from agent_env.config.model import role_model_overrides
from agent_env.eval.engine import EvalEvent, EvalPlan, EvalRequest, EvalRun, EventKind, drive
from agent_env.eval.headline import TaskGrades, resolve_headline
from agent_env.eval.instance import EvalInstance, EvalSettings, EvalSource, Slot, SourceKind
from agent_env.eval.instance_store import get_eval_instance, get_slots
from agent_env.eval.resolve import pinned_lines
from agent_env.eval.summary.load import read_summary_inputs
from agent_env.task import result_line
from agent_env.task.store import find_task_instance
from agent_env.task.teardown import kind, recorded_still_up
from agent_env.task_step.context import TaskStepContext
from agent_env.task_step.task_steps.verifiers.judge_utils import judge_samples as judge_samples_rule

EVAL_INSTANCE_FILE = "eval_instance.json"
EXIT_FAIL_UNDER, EXIT_UNGRADED = 1, 2
SIGNAL_EXIT_BASE = 128


@click.command()
@click.option("--id", "eval_id", required=True, help="Eval id")
@click.option("--version", "eval_version", default=None, type=int, help="Eval version (defaults to latest)")
@click.option("--k", "k", default=1, type=int, help="Runs of each task")
@click.option("--max-concurrency", default=None, type=int,
              help="Most runs at once: 4 by default, or the configured [runner] workers when fewer; more than those "
                   "workers is refused before anything runs")
@click.option("--grade", default=None, type=str,
              help="Score the eval by this named grade in place of each task's headline; every task must have it")
@click.option("--min-passing-score", default=None, type=float,
              help="The score a run's headline (or --grade) needs to pass, over the one its grade recorded")
@click.option("--fail-under", default=None, type=float,
              help=f"Exit {EXIT_FAIL_UNDER} when the headline mean, or --grade's, is under this; refused when a task "
                   "has no single headline and no --grade names one")
@click.option("--output-dir", default=None, type=click.Path(file_okay=False),
              help=f"Write {EVAL_INSTANCE_FILE} here: the eval instance, its summary and every slot's attempts; "
                   "created before anything runs")
@click.option("--json", "as_json", is_flag=True,
              help="Print one JSON document (the instance, its summary, its slots and the exit code) on stdout")
@click.option("--agent-model", default=None, type=str, help="Override the model used by prompt_agent steps")
@click.option("--user-model", default=None, type=str, help="Override the model the user simulator runs on")
@click.option("--judge-model", default=None, type=str, help="Override the model rubrics_verifier judges grade with")
@judge_samples_option
@min_judge_agreement_option
@click.option("--agent-artifact-id", default=None, type=str, help="Override the agent image artifact for deploy_agent steps")
@click.option("--skip-lint", is_flag=True,
              help="Run tasks agent-env task lint finds errors in, saying them, as eval run did before it linted")
def run(eval_id: str, eval_version: Optional[int], k: int, max_concurrency: Optional[int], grade: Optional[str],
        min_passing_score: Optional[float], fail_under: Optional[float], output_dir: Optional[str], as_json: bool,
        agent_model: Optional[str], user_model: Optional[str], judge_model: Optional[str], judge_samples: Optional[int],
        min_judge_agreement: Optional[float], agent_artifact_id: Optional[str], skip_lint: bool):
    """Run every task of an eval k times on the eval engine, through the configured [runner], as an eval instance."""
    for name, value in (("--k", k), ("--max-concurrency", max_concurrency)):
        if value is not None and value < 1:
            raise click.BadParameter("must be at least 1", param_hint=f"'{name}'")
    if min_passing_score is not None and not 0.0 < min_passing_score <= 1.0:
        raise click.BadParameter("must be above 0 and at most 1", param_hint="'--min-passing-score'")
    if fail_under is not None and not 0.0 <= fail_under <= 1.0:
        raise click.BadParameter("must be from 0 to 1", param_hint="'--fail-under'")
    if output_dir:
        try:
            os.makedirs(output_dir, exist_ok=True)
        except OSError as e:
            raise click.BadParameter(f"can't create it: {e.strerror or e}", param_hint="'--output-dir'") from e
    signals = _Signals()

    from agent_env.eval import Eval
    from agent_env.task import Task
    from agent_env.task.lint import UNPINNED, lint, refuses, said, unpinned_summary

    click.echo(f"Fetching eval: id={eval_id} version={eval_version or 'latest'}...", err=True)
    eval_obj = Eval.get(eval_id, version=eval_version)
    click.echo(f"Found eval: id={eval_obj.id} version={eval_obj.version} tasks={len(eval_obj.tasks)}", err=True)
    tasks = []
    for entry in eval_obj.tasks:
        task = Task.get(entry.task_id, version=entry.task_version)
        click.echo(f"  Loaded task: {task.id} v{task.version} ({len(task.steps)} steps)", err=True)
        tasks.append(task)

    findings = [(f"{task.id} v{task.version}", finding) for task in tasks for finding in lint(task)]
    refused = [] if skip_lint else [(task, f) for task, f in findings if refuses(f)]
    if refused:
        click.echo(f"Task lint found {len(refused)} error(s), so no run started (--skip-lint runs anyway):", err=True)
        for task, finding in refused:
            click.echo(f"  - {task}: {finding.text}", err=True)
        raise SystemExit(1)
    for line in [*said((task, f) for task, f in findings if f.rule != UNPINNED), unpinned_summary(findings)]:
        if line is not None:
            click.echo(f"  {line}", err=True)
    if fail_under is not None and grade is None:
        _refuse_fail_under_without_one_headline(tasks)
    for task, entry in zip(tasks, eval_obj.tasks):
        if entry.task_version is None:
            click.echo(click.style(f"Warning: the eval names no version of {task.id}, so this run pins v{task.version}, "
                                   "its latest", fg="yellow"), err=True)

    overrides = role_model_overrides(user_model, judge_model)
    overrides.update(judge_samples_rule.overrides(judge_samples, min_judge_agreement))
    client_id = get_agent_env_client_id()
    request = EvalRequest(
        source=EvalSource(SourceKind.EVAL, eval_obj.id, eval_obj.version),
        tasks=[(task, entry.task_version is None) for task, entry in zip(tasks, eval_obj.tasks)],
        settings=EvalSettings(k=k, max_concurrency=max_concurrency, grade=grade, min_passing_score=min_passing_score),
        user_overrides=overrides, agent_model=agent_model, agent_artifact_id=agent_artifact_id,
        metadata={"agent_env_hub": {"caller": client_id}} if client_id else {})
    if not as_json:
        print_banner(err=True)
    progress = _Progress(tasks, k, err=as_json, on_released=signals.hold)
    try:
        result = drive(request, on_event=progress, on_plan=_echo_pinned)
    except Exception as e:
        signals.ignore()
        if progress.instance_id is not None:
            _report_failure(progress.instance_id, e, output_dir, as_json)
        raise
    signals.ignore()
    _finish(result, fail_under, output_dir, as_json)


def _echo_pinned(plan: EvalPlan) -> None:
    for line in pinned_lines(plan.resolution):
        click.echo(f"  {line}", err=True)


def _refuse_fail_under_without_one_headline(tasks) -> None:
    """``--fail-under`` compares the eval's headline mean, which needs a single headline for every task."""
    headline = resolve_headline([TaskGrades.of(task) for task in tasks])
    if headline.label is not None:
        return
    click.echo(f"--fail-under compares the eval's headline mean, but {len(headline.without)} of {headline.total} "
               "task(s) have no single headline, so no run started; pass --grade to compare one named grade:", err=True)
    for (task_id, version), why in sorted(headline.without.items()):
        click.echo(f"  - {task_id} v{version}: {why}", err=True)
    raise SystemExit(1)


class _Progress:
    """Prints the engine's events as they come: the instance's id first, then a line per attempt submitted and per
    attempt ended, its result line as ``agent-env run`` prints it."""

    def __init__(self, tasks, k: int, *, err: bool, on_released: Callable[[], None]):
        self.tasks = {(task.id, task.version): task for task in tasks}
        self.k, self.err, self.on_released = k, err, on_released
        self.instance_id: Optional[str] = None

    def __call__(self, event: EvalEvent) -> None:
        if event.kind is EventKind.RELEASED:
            self.on_released()
        elif event.kind is EventKind.CREATED:
            self.instance_id = event.instance_id
            click.echo(click.style(f"Eval instance {event.instance_id}", bold=True), err=self.err)
        elif event.kind is EventKind.SUBMITTED:
            self._echo(event.slot, f"submitted run {event.run_id}", "blue")
        elif event.kind is EventKind.ENDED:
            self._echo(event.slot, *self._ended(event.slot))
        elif event.kind is EventKind.CANCELLING:
            click.echo(click.style("Cancelling the runs in flight (Ctrl-C again to stop waiting for them)",
                                   fg="yellow"), err=self.err)
        elif event.kind is EventKind.STOPPED_WAITING:
            click.echo(click.style("Stopped waiting; what the runs deployed may still be up", fg="yellow"),
                       err=self.err)

    def _echo(self, slot: Slot, text: str, color: str) -> None:
        tag = slot.task_id if self.k == 1 else f"{slot.task_id} #{slot.replica}"
        click.echo(click.style(f"  [{tag}] {text}", fg=color), err=self.err)

    def _ended(self, slot: Slot) -> tuple[str, str]:
        attempt = slot.attempts[-1]
        run = find_task_instance(attempt.instance_id)
        line = result_line.stored(self.tasks[(slot.task_id, slot.task_version)], run) if run else None
        if line is not None:
            return line
        result = attempt.result or {}
        error = f": {result['error']}" if result.get("error") else ""
        return f"{result.get('result') or attempt.state}{error}", "red"


def _finish(result: EvalRun, fail_under: Optional[float], output_dir: Optional[str], as_json: bool) -> None:
    instance, summary = get_eval_instance(result.instance_id), result.summary.to_dict()
    code = exit_code(result, summary, fail_under)
    _show(instance, summary, code, output_dir, as_json)
    if code == EXIT_FAIL_UNDER and not as_json:
        click.echo(click.style(f"\nThe headline mean {_headline_mean(summary)} is under --fail-under {fail_under}",
                               fg="red"))
    raise SystemExit(code)


def _show(instance: EvalInstance, summary: Mapping[str, Any], code: int, output_dir: Optional[str],
          as_json: bool) -> None:
    """The instance, its summary, its slots and ``code`` written to ``output_dir``, what its runs left up, then the
    document on stdout with ``--json``, else the summary's lines."""
    document = {"eval_instance": instance.to_dict(), "summary": summary,
                "slots": [slot.to_dict() for slot in get_slots(instance.id)], "exit_code": code}
    if output_dir:
        path = os.path.join(output_dir, EVAL_INSTANCE_FILE)
        with open(path, "w") as out:
            json.dump(document, out, indent=2)
        click.echo(click.style(f"Wrote {path}", fg="blue"), err=True)
    _echo_still_up(instance.id, err=as_json)
    if as_json:
        click.echo(json.dumps(document, indent=2))
    else:
        click.echo()
        for line in render_summary(instance, summary):
            click.echo(line)


def exit_code(result: EvalRun, summary: Mapping[str, Any], fail_under: Optional[float]) -> int:
    """The command's exit code from how the instance ended: 128 + the signal that stopped it; else ``EXIT_UNGRADED``
    when a run gave the numbers no value, as the summary counts them, a run its agent failed counting as 0; else
    ``EXIT_FAIL_UNDER`` when the headline mean (or ``--grade``'s) is under ``fail_under``, or no task has one; else 0."""
    if result.signum is not None:
        return SIGNAL_EXIT_BASE + result.signum
    runs = summary["stats"]["runs"]
    if runs["ungraded_by_cause"] or runs["not_run_by_reason"] or runs["pending"]:
        return EXIT_UNGRADED
    if fail_under is not None and ((mean := _headline_mean(summary)) is None or mean < fail_under):
        return EXIT_FAIL_UNDER
    return 0


def _headline_mean(summary: Mapping[str, Any]) -> Optional[float]:
    mean = summary["stats"]["headline"].get("mean")
    return None if mean is None else mean.get("value")


def _echo_still_up(instance_id: str, *, err: bool) -> None:
    """Each sandbox a run of the instance left up, as a second Ctrl-C leaves them, and how to tear each run's down."""
    still_up: dict[str, list[str]] = {}
    for slot in get_slots(instance_id):
        for attempt in slot.attempts:
            run = find_task_instance(attempt.instance_id)
            if run is None or not run.context:
                continue
            left = [sandbox for sandbox in recorded_still_up(TaskStepContext.from_dict(run.context))
                    if not gone(sandbox)]
            if left:
                still_up[run.instance_id] = [f"{sandbox.sandbox_id}  {kind(sandbox)}" for sandbox in left]
    if still_up:
        click.echo(click.style(f"Still up, {sum(map(len, still_up.values()))} sandbox(es):", fg="yellow"), err=err)
        for lines in still_up.values():
            for line in lines:
                click.echo(f"  {line}", err=err)
        echo_finish_teardown(list(still_up), err=err)


def _report_failure(instance_id: str, error: BaseException, output_dir: Optional[str], as_json: bool) -> None:
    """What stopped the engine, and the instance as its slots stand, shown as a finished one is with exit code 1,
    before the error is raised."""
    click.echo(click.style(f"The eval stopped: {type(error).__name__}: {error}", fg="red"), err=True)
    try:
        instance = get_eval_instance(instance_id)
        summary = read_summary_inputs(instance_id).summarize().to_dict()
    except Exception as unreadable:
        click.echo(f"Its summary couldn't be read: {type(unreadable).__name__}: {unreadable}", err=True)
        return
    _show(instance, summary, 1, output_dir, as_json)


class _Signals:
    """The command's Ctrl-C and SIGTERM, which the engine takes over while it drives and hands back after: until the
    instance is released they exit 128 + the signal; from then on, for the rest of the process, they are ignored, so
    the command still exits with the run's status, never dying of a signal while it prints or shuts down."""

    def __init__(self) -> None:
        self.held = False
        for signum in (signal.SIGINT, signal.SIGTERM):
            if signal.getsignal(signum) is not signal.SIG_IGN:
                signal.signal(signum, self._on_signal)

    def hold(self) -> None:
        self.held = True

    def ignore(self) -> None:
        """Hold, with the signals ignored by the OS once the engine has handed the handlers back: the interpreter puts
        a Python handler back to the default as it shuts down, but keeps an ignore."""
        self.hold()
        for signum in (signal.SIGINT, signal.SIGTERM):
            signal.signal(signum, signal.SIG_IGN)

    def _on_signal(self, signum: int, frame) -> None:
        if not self.held:
            raise SystemExit(SIGNAL_EXIT_BASE + signum)
