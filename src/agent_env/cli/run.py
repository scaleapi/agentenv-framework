"""``agent-env run``: run the tasks and evals of a bundle, a folder, one an installed package provides or one in a
Hugging Face Hub dataset."""

from __future__ import annotations

import shlex
import time
import traceback

import click

from agent_env.bundle import (BundleError, BundleKind, BundleRun, DryRun, Outcome, RunInterrupted, TaskRun, Variant,
                              dry_run_bundle, run_bundle)
from agent_env.bundle.hub import SOURCE_KEY, HubSource
from agent_env.bundle.installed import InstalledBundle, checked, installed_bundles, locate_bundle, run_name
from agent_env.bundle.plan import NotInStore
from agent_env.bundle.requires import UnmetRequirements
from agent_env.task.result_line import describe, full_error, headline_of
from agent_env.cli.utils import judge_samples_option, min_judge_agreement_option
from agent_env.cli._install_prompt import offer_to_install
from agent_env.cli.teardown_output import echo_finish_teardown, gone
from agent_env.cli.usage_output import cost_line, sources_line
from agent_env.plugins._bundles import ALIAS_TABLES, installed_aliases
from agent_env.plugins._discovery import discovery_error
from agent_env.providers.sandbox_providers.local_docker.provider import LocalSandbox
from agent_env.task.interrupts import Interrupts
from agent_env.task.teardown import TORN_DOWN_KEY, RecordedSandbox, TeardownReport, kind, recorded_sandboxes, sandbox_ids
from agent_env.task.usage.summary import summarize
from agent_env.task_step.context import TaskStepContext

_COLORS = {Outcome.PASSED: "green", Outcome.BELOW_THRESHOLD: "yellow", Outcome.GRADED: "yellow",
           Outcome.UNSCORED: "yellow", Outcome.FAILED: "red", Outcome.CANCELLED: "yellow"}
_ENV_ENDPOINTS = (("mcp", "mcp_url"), ("gateway", "gateway_url"), ("pgweb", "db_web_gateway_url"), ("db-mcp", "db_mcp_gateway_url"),
                  ("vnc", "vnc_url"), ("expires", "expires_at_utc"))
_DRY_RUN = "Dry run: nothing is written or run."


@click.command()
@click.argument("bundle", required=False)
@click.option("--task", "tasks", multiple=True, help="Run this task, by name or id. Repeatable.")
@click.option("--eval", "evals", multiple=True, help="Run this eval's tasks, by name or id. Repeatable.")
@click.option("--model", default=None, help="The model the solver agent runs on, whatever the tasks name.")
@click.option("--user-model", default=None, help="The model the user simulator runs on, whatever the tasks name.")
@click.option("--judge-model", default=None, help="The model the judges grade with, whatever the tasks name.")
@judge_samples_option
@min_judge_agreement_option
@click.option("--agent", default=None,
              help="The agent the solver runs as, whatever the tasks name: an alias such as pi, an agent of this "
                   "bundle or an installed one, or the store's.")
@click.option("--set", "settings", multiple=True, metavar="envs/NAME.KEY=VALUE",
              help="Set a key of one of the bundle's envs for this run, as envs/NAME.KEY=VALUE, whatever its env.toml "
                   "says: VALUE is TOML or a bare word, and KEY may be dotted into a table. Repeatable. Such as "
                   "envs/desktop.driver=cua-driver or envs/desktop.tools=standard.")
@click.option("--sandbox", default=None,
              help="The sandbox provider envs, agents, sandboxes and the judge deploy on, which picks the forms "
                   "computer envs compose on this machine; comma-separated for a fallback chain.")
@click.option("--keep", is_flag=True,
              help="Keep the sandboxes up after the runs, print their endpoints, and tear them down on Ctrl-C; a "
                   "provider's idle timeout still ends one nothing is connected to.")
@click.option("--dry-run", is_flag=True,
              help="Check the bundle as the run does and show what it would write and run; write and run nothing.")
@click.option("--no-emulate", is_flag=True,
              help="Skip, rather than emulate, a computer env's arch the provider it composes on doesn't run "
                   "natively; a later run or env build builds it.")
@click.option("--skip-lint", is_flag=True,
              help="Run tasks agent-env task lint refuses for its own rules (a field no step reads, a headline or aggregate source that grades nothing, a headline that can't be the reward), saying them; a step's own config problems still refuse it.")
@click.pass_context
def run(ctx: click.Context, bundle: str | None, tasks: tuple[str, ...], evals: tuple[str, ...], model: str | None,
        user_model: str | None, judge_model: str | None, judge_samples: int | None, min_judge_agreement: float | None, agent: str | None,
        settings: tuple[str, ...],
        sandbox: str | None, keep: bool, dry_run: bool, no_emulate: bool, skip_lint: bool):
    """Run a bundle's tasks and evals, or list the installed bundles.

    BUNDLE is a folder, the name of a bundle an installed package provides (PACKAGE/NAME when several
    packages provide that name), or hf://ORG/REPO[@REVISION][/PATH], a bundle in a Hugging Face Hub dataset. Without
    BUNDLE, it lists the installed bundles.

    A Hub bundle is downloaded at the commit REVISION names (the main branch by default), PATH being its folder in the
    repo, and runs as a folder does, with its ids under @hf/ORG/REPO; the run first prints the repo, commit and bundle.
    The README's "Run a bundle from the Hub" says which bundle a run without PATH takes, where it's kept, and what the
    dataset card can say it needs.

    A bundle's bundle.toml names the plugin packages it requires, and a run refuses to start without them; in a
    terminal it offers to install them with agent-env plugin add. A folder with no bundle.toml that uses plugin
    packages is given one, which a dry run only says it would write.

    With no --task or --eval, it runs every eval or, in a bundle without evals, every task. Each task runs
    once, at most four at a time, and the run exits 1 if any of them failed. With --verbose, a run that
    raised prints its traceback. --model, --user-model and --judge-model choose the models for this run only,
    leaving the tasks as written, and the summary names the model each role ran on. --agent likewise chooses the
    agent the solver runs as: each step that deploys or installs the agent a task prompts deploys it instead,
    while its user simulator and judges keep theirs.

    --set sets a key of one of the bundle's envs for this run, as its env.toml would: --set
    envs/desktop.driver=cua-driver runs the env in envs/desktop with that driver, and --set
    envs/desktop.computer=ubuntu-24.04-browser composes it on that base. The envs it changes, the envs and tasks
    that name them and the evals that name those tasks are written under ids of their own, ending in the settings,
    such as desktop(desktop.driver cua-driver), and compose and reuse their images as any env does, leaving the
    bundle as written. A key or value the env's type refuses, or a run whose tasks deploy no env it changes, is
    refused before anything is written; a driver and computer that can't compose, as the run writes the env, before
    any task runs.

    --dry-run makes the checks the run makes before its first task, reading the stores as the run does, and
    prints what it would write and run, writing and running nothing. It exits 1 on a problem the run would
    stop at, and 0 otherwise; the models and --keep change nothing it shows, and --agent what it writes and checks
    for the solver. It takes no lock, so another run
    can write first and change what it shows.

    Each run's sandboxes are torn down as it ends; its instance and outputs stay. --keep holds them up
    until Ctrl-C instead. Ctrl-C or SIGTERM mid-run cancels the runs, tears them down, prints what ran and
    exits 130 (143 for SIGTERM); a second one stops the teardown and prints what is still up.
    """
    if bundle is None:
        if tasks or evals or model or user_model or judge_model or judge_samples or min_judge_agreement is not None \
                or agent or settings or sandbox or keep or dry_run or no_emulate or skip_lint:
            raise click.UsageError("--task, --eval, --model, --user-model, --judge-model, --judge-samples, "
                                   "--min-judge-agreement, --agent, --set, --sandbox, --keep, --dry-run, --no-emulate "
                                   "and --skip-lint need a BUNDLE to run")
        _list_installed()
        return
    verbose = ctx.find_root().params.get("verbose")
    variant = Variant(settings) if settings else None
    root = id_root = hub = None
    try:
        root, id_root, hub = locate_bundle(bundle, _installed, on_progress=click.echo)
        if dry_run:
            click.echo(_DRY_RUN)
            _report_dry_run(dry_run_bundle(root, tasks=tasks, evals=evals, sandbox=sandbox, agent=agent,
                                           on_progress=click.echo, id_root=id_root, emulate=not no_emulate,
                                           variant=variant, skip_lint=skip_lint))
            return
        result = run_bundle(root, tasks=tasks, evals=evals, model=model, user_model=user_model,
                            judge_model=judge_model, judge_samples=judge_samples,
                            min_judge_agreement=min_judge_agreement, agent=agent, sandbox=sandbox,
                            on_progress=click.echo,
                            id_root=id_root, keep=keep, emulate=not no_emulate, source=hub.source if hub else None,
                            variant=variant, skip_lint=skip_lint)
    except BundleError as e:
        if isinstance(e, NotInStore) and hub is not None and hub.setup_note:
            e.add_note(hub.setup_note)
        if isinstance(e, UnmetRequirements) and not dry_run:
            offer_to_install(e)
        raise
    except RunInterrupted as stop:
        with Interrupts():
            _summarize(stop.result, verbose)
            _report_teardown(stop.result)
        raise SystemExit(128 + stop.signum) from None
    with Interrupts() as interrupts:
        _summarize(result, verbose)
        if keep:
            result = _hold(result, interrupts)
        _report_teardown(result)
    if result.failed:
        raise SystemExit(1)



def _installed() -> tuple[InstalledBundle, ...]:
    try:
        return installed_bundles()
    except Exception as e:
        raise click.ClickException(f"the installed bundles can't be read: {discovery_error(e)}") from e


def _list_installed() -> None:
    bundles = _installed()
    if not bundles:
        click.echo("No bundles are installed. agent-env run PATH runs a folder.")
        return
    header = ("NAME", "PACKAGE", "CONTENTS", "DESCRIPTION")
    rows = [(run_name(bundle, bundles), f"{bundle.package} {bundle.version}", *_contents(bundle)) for bundle in bundles]
    widths = [max(len(row[i]) for row in (header, *rows)) for i in range(3)]

    def echo(name: str, package: str, contents: str, description: str) -> None:
        click.echo(f"{name:<{widths[0]}}  {package:<{widths[1]}}  {contents:<{widths[2]}}  {description}".rstrip())

    echo(*header)
    aliases = tuple(installed_aliases(bundles, table) for table in ALIAS_TABLES)
    for bundle, row in zip(bundles, rows):
        echo(*row)
        if bundle.root is not None:
            click.echo(f"{'':<{widths[0]}}  {bundle.root}")
        if named := [alias for table in aliases for alias in table.of(bundle)]:
            click.echo(f"{'':<{widths[0]}}  aliases: {', '.join(named)}")
    click.echo("\nRun one with agent-env run NAME. To change one, copy its folder and run the copy.")


def _contents(bundle: InstalledBundle) -> tuple[str, str]:
    """What ``bundle`` holds and its description, or why it can't run."""
    if bundle.problem:
        return "invalid", bundle.problem
    try:
        parsed = checked(bundle)
    except BundleError as e:
        return "invalid", e.summary
    counts = [_count(parsed.entries, kind, noun) for kind, noun in ((BundleKind.TASK, "task"), (BundleKind.EVAL, "eval"))]
    return ", ".join(count for count in counts if count), parsed.description or ""


def _count(entries, kind: BundleKind, noun: str) -> str:
    n = sum(entry.kind is kind for entry in entries)
    return f"{n} {noun}{'s' if n != 1 else ''}" if n else ""


def _summarize(result: BundleRun, verbose: bool) -> None:
    click.echo()
    if source := next((run.context.metadata.get(SOURCE_KEY) for run in result.runs), None):
        click.echo(f"From {HubSource.from_metadata(source).describe()}")
    click.echo("Tasks:")
    for run in result.runs:
        click.echo(click.style(f"  {_described(result, run)}", fg=_COLORS[run.outcome]))
        if models := _models(run):
            click.echo(f"    models: {models}")
        if cost := cost_line(run.usage_summary):
            click.echo(f"    {cost}")
        if run.splits:
            click.echo("    samples split: " + "; ".join(f"{step_id} on {', '.join(rows)}"
                                                        for step_id, rows in run.splits.items()))
    if result.evals:
        click.echo("Evals:")
    for eval_run in result.evals:
        passed, failed, cancelled = (sum(run.outcome is outcome for run in eval_run.runs)
                                     for outcome in (Outcome.PASSED, Outcome.FAILED, Outcome.CANCELLED))
        line = f"  {result.path(eval_run.entry)} v{eval_run.version}: {passed} of {len(eval_run.runs)} passed"
        rest = [f"{failed} failed" if failed else "", f"{cancelled} cancelled" if cancelled else ""]
        click.echo(", ".join([line, *filter(None, rest)]))
        if cost := cost_line(summarize(entry for run in eval_run.runs for entry in run.usage),
                             f"cost over {len(eval_run.runs)} runs", attempts=False):
            click.echo(f"    {cost}")
    for entry in result.skipped:
        click.echo(f"{result.path(entry)} isn't named by any eval, so it didn't run; run it with "
                   f"--task {shlex.quote(entry.name)}")
    if sources := sources_line(summarize(entry for run in result.runs for entry in run.usage)):
        click.echo(sources)
    _print_cut_errors(result)
    if verbose:
        _print_tracebacks(result)


def _report_dry_run(dry: DryRun) -> None:
    materialization = dry.materialization
    plan = materialization.plan
    click.echo()
    if plan.store_refs:
        click.echo("Store refs:")
    for ref in plan.store_refs:
        if ref.version is None:
            click.echo(f"  {ref.kind} {ref.id} v{plan.store_latest[ref.kind, ref.id]}, the latest")
        else:
            click.echo(f"  {ref.kind} {ref.id} v{ref.version}")
    if images := dry.images():
        click.echo("Images:")
    for line in images:
        click.echo(f"  {line}")
    if dry.infra:
        click.echo("Would set up first:")
    for build in dry.infra:
        click.echo(f"  {build}: {build.planned()}")
    if materialization.composing:
        click.echo("Would compose what's left of:")
    for env_id in materialization.composing:
        click.echo(f"  {env_id}")
    click.echo("Would run:")
    for entry in dry.runs:
        click.echo(f"  {dry.path(entry)} v{materialization.version_of('task', entry.id)}")
    if plan.evals:
        click.echo("Evals:")
    for entry in plan.evals:
        named = ", ".join(dry.path(ref.local) for ref in entry.references)
        click.echo(f"  {dry.path(entry.entry)} v{materialization.version_of('eval', entry.entry.id)}: {named}")
    for entry in dry.skipped:
        click.echo(f"{dry.path(entry)} isn't named by any eval, so it wouldn't run; run it with "
                   f"--task {shlex.quote(entry.name)}")
    if materialization.not_preflighted:
        click.echo("Not preflighted, since each reads what the run would write first:")
    for write, step in materialization.not_preflighted:
        click.echo(f"  {dry.path(write.source.entry)}: step {step.id!r} ({step.type})")
    click.echo(_DRY_RUN)


def _print_cut_errors(result: BundleRun) -> None:
    """The whole error behind each run whose line cut it to one line, such as a deploy's services' own output."""
    for run in result.runs:
        decision = run.decision if run.started else None
        if decision is not None and (error := full_error(decision.cause_step, run.failed_steps)):
            click.echo(f"\n{result.path(run.entry)} at step {decision.cause_step!r}:")
            click.echo(error)


def _print_tracebacks(result: BundleRun) -> None:
    for run in result.runs:
        if run.error is not None:
            click.echo(f"\n{result.path(run.entry)} raised:", err=True)
            click.echo(run.context.scrub("".join(traceback.format_exception(run.error)).rstrip()), err=True)


def _described(result: BundleRun, run: TaskRun) -> str:
    if not run.started:
        return f"{result.path(run.entry)} v{run.task.version}: didn't start"
    return (f"{result.path(run.entry)} v{run.task.version}: {_outcome(run)}, {run.duration:.1f}s, "
            f"{f'instance {run.instance_id}' if run.instance_id else 'no instance recorded'}")


def _models(run: TaskRun) -> str:
    """Each role's models in ``run``, distinct ones joined, as ``solver M; user simulator M; judge M``."""
    roles = []
    for role, by_step in run.models.items():
        names = sorted({model or "the agent's default" for model in by_step.values()})
        roles.append(f"{role} {', '.join(names)}")
    return "; ".join(roles)


def _outcome(run: TaskRun) -> str:
    decision = run.decision
    return describe(str(decision.result), decision.cause, decision.cause_step, decision.flags, run.scores,
                    run.context.metadata.get("grades") or {}, headline_of(run.task), run.failed_steps, run.error)


def _hold(result: BundleRun, interrupts: Interrupts) -> BundleRun:
    """Print what the runs keep up, wait for Ctrl-C or SIGTERM, then tear it down; another one stops that."""
    kept = [run for run in result.runs if run.torn_down is None]
    count = sum(len(TeardownReport.skipped(run.context).left) for run in kept)
    if not count:
        click.echo("\nNothing to keep up: no run left a sandbox.")
        return result
    click.echo("\nKept up:")
    for run in kept:
        lines = _kept_up(run.context)
        if lines:
            click.echo(f"  {result.path(run.entry)}")
            for line in lines:
                click.echo(f"    {line}")
    them = "it" if count == 1 else "them"
    click.echo(f"\nHolding {_sandboxes(count)} up; Ctrl-C tears {them} down.")
    while not interrupts.count:
        time.sleep(0.2)
    if interrupts.count > 1:
        return result
    click.echo(f"\nTearing down {_sandboxes(count)} (Ctrl-C again to stop now)")
    try:
        return result.teardown()
    except RunInterrupted as stopped:
        return stopped.result


def _kept_up(context: TaskStepContext) -> list[str]:
    """Each sandbox still up: the records behind it, the endpoints of those it is the sandbox of, and a local
    one's folder."""
    torn_down = set(context.metadata.get(TORN_DOWN_KEY) or [])
    records = _records(context)
    lines = []
    for sandbox in recorded_sandboxes(context):
        if sandbox.sandbox_id in torn_down:
            continue
        behind = [(label, record, endpoints) for label, record, endpoints in records
                  if sandbox.sandbox_id in sandbox_ids(record)]
        lines.append(f"{sandbox.sandbox_id}  {kind(sandbox)}  {', '.join(label for label, _, _ in behind)}")
        for _, record, endpoints in behind:
            if getattr(record, "sandbox_id", None) == sandbox.sandbox_id:
                lines.extend(f"  {label}  {value}" for label, value in endpoints if value)
        if folder := LocalSandbox.find_work_dir(sandbox.sandbox_id):
            lines.append(f"  folder  {folder}")
    return lines


def _records(context: TaskStepContext) -> list[tuple[str, object, list[tuple[str, str | None]]]]:
    """Every deployed record in ``context``, labelled, with the endpoints it records."""
    records = []
    for sandbox in context.deployed_sandboxes:
        ports = [(f"port {port}", url) for port, url in (sandbox.tunnel_urls or {}).items()]
        records.append((f"sandbox {sandbox.sandbox_name}", sandbox,
                        [*ports, ("vnc", sandbox.vnc_url), ("expires", sandbox.expires_at_utc)]))
    for env in context.deployed_envs:
        endpoints = [(label, getattr(env, field, None)) for label, field in _ENV_ENDPOINTS]
        sites = [(f"site {name}", url) for name, url in (getattr(env, "website_frontend_urls", None) or {}).items()]
        records.append((f"env {env.env_id}", env, [*endpoints, *sites]))
    for agent in context.deployed_agents:
        records.append((f"agent {agent.agent_name}", agent, [("a2a", agent.a2a_url or agent.api_url)]))
    return records


def _report_teardown(result: BundleRun) -> None:
    reports = [run.torn_down or TeardownReport.skipped(run.context) for run in result.runs]
    terminated = sum(len(report.terminated) for report in reports)
    still_up = [sandbox for report in reports for sandbox in report.still_up if not gone(sandbox)]
    if terminated or still_up:
        click.echo()
    if terminated:
        click.echo(f"Tore down {_sandboxes(terminated)}.")
    if still_up:
        click.echo(click.style(f"Still up, {_sandboxes(len(still_up))}:", fg="yellow"))
        for sandbox in still_up:
            click.echo(f"  {_still_up(sandbox)}")
        echo_finish_teardown([run.instance_id for run, report in zip(result.runs, reports)
                              if run.instance_id and any(sandbox in still_up for sandbox in report.still_up)])


def _still_up(sandbox: RecordedSandbox) -> str:
    folder = LocalSandbox.find_work_dir(sandbox.sandbox_id)
    return "  ".join([sandbox.sandbox_id, kind(sandbox), *([str(folder)] if folder else [])])


def _sandboxes(n: int) -> str:
    return f"{n} sandbox{'es' if n != 1 else ''}"
