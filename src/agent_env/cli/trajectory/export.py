"""Export a stored run's atif/1 copies in Harbor's trial layout, or as OpenTelemetry traces."""
from pathlib import Path

import click

from agent_env.store.base import NotFoundError
from agent_env.task.store import get_task_instance_store
from agent_env.task_step.context import TaskStepContext
from agent_env.task_step.snapshot_utils.atif_copies import ATIF_COPIES_KEY
from agent_env.store.routing import run_scope
from agent_env.trajectory import RUN_SECRET, export_copies, export_traces, renormalized_copies, run_secrets


@click.command("export")
@click.argument("instance_id")
@click.option("--out", type=click.Path(file_okay=False, path_type=Path), default=None,
              help="An empty or new folder to write into; by default one named after the instance, here.")
@click.option("--format", "format_", type=click.Choice(["atif", "otel"]), default="atif", show_default=True,
              help="atif: Harbor's trial layout. otel: OpenTelemetry traces, `traces.jsonl`.")
@click.option("--renormalized", "adapter_version", default=None, metavar="ADAPTER_VERSION",
              help="Export the copies `agent-env trajectory renormalize` wrote with this adapter version instead.")
@click.option("--reasoning", is_flag=True,
              help="Keep reasoning signatures and redacted reasoning data, which resume a session; left out by default.")
def export(instance_id: str, out: Path | None, format_: str, adapter_version: str | None, reasoning: bool):
    """Write the atif/1 copies a run stored (INSTANCE_ID, as `agent-env run` names it) in Harbor's trial layout: a
    folder per agent and A2A context, `<agent>__<context>/agent/trajectory.json`, its later documents after a restart
    as `trajectory.cont-<n>.json`, and the media they name in `media/`. Harbor's trajectory readers read a trial
    folder: its SFT conversion, which refuses a trajectory with images by its own rule, and Claude Code resume
    (`--load-trajectory`). `harbor traces export` also wants the job and trial files around it.

    With `--format otel`, it writes `traces.jsonl` instead, a line of OTLP JSON per agent and A2A context with
    OpenInference's attributes, as an OTel Collector's otlpjsonfile receiver reads or an OTLP/HTTP endpoint takes. ATIF
    records when each step happened, not how long it took, so a model step's and a call's spans are instants, a call
    lasting until its result arrived only when the run recorded that, and an agent's span runs from its first step to
    its last.

    The run's secrets this machine's config resolves, and credential-shaped strings, are redacted first; media files
    aren't scanned. Native trajectories are never exported. Exits 1 when a document written doesn't check as ATIF."""
    try:
        instance = get_task_instance_store().get(instance_id)
    except NotFoundError:
        raise click.ClickException(f"no task instance {instance_id!r}") from None
    context = TaskStepContext.from_dict(instance.context or {})
    metadata = context.metadata
    if adapter_version is not None:
        with run_scope(instance_id):
            copies = renormalized_copies(instance_id, context, adapter_version)
    else:
        copies = metadata.get(ATIF_COPIES_KEY)
    if not copies or not copies.get("agents"):
        raise click.ClickException(
            f"instance {instance_id} stored no atif/1 copies: a run stores them for each agent that offers atif/1 "
            "when it prescribes it ([trajectories] formats in config.toml, or the run's trajectory_formats override)")
    out = out or Path(instance_id.rsplit("/", 1)[-1])
    exported = export_traces if format_ == "otel" else export_copies
    result = exported(copies, out, known_secrets=run_secrets(metadata.get("user_overrides")), reasoning=reasoning)
    failed = False
    for trial in result.trials:
        redacted = ", ".join(f"{count} {rule}" for rule, count in sorted(trial.redacted.items(),
                                                                         key=lambda item: item[0] != RUN_SECRET))
        written = f"{trial.spans} spans" if format_ == "otel" else f"{len(trial.media)} media"
        click.echo(f"{trial.folder}: {trial.agent}, context {trial.session_id}: {len(trial.documents)} "
                   f"document{'s' if len(trial.documents) != 1 else ''}, {written}"
                   f"{f', redacted {redacted}' if redacted else ''}")
        for finding in trial.errors:
            click.echo(f"  {finding}", err=True)
        failed = failed or bool(trial.errors)
    records = [turn["atif"] for response in context.prompt_responses
               for turn in response.target_agent_per_turn_trajectories or () if turn.get("atif")]
    for record in result.unexported(records):
        click.echo(f"task {record['task_id']}'s turn isn't in the export: its atif/1 copy was never stored "
                   f"({record.get('reason')}), so its context's document ends before it", err=True)
    if failed:
        raise SystemExit(1)
