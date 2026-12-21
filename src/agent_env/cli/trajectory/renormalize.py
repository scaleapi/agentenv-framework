"""Renormalize a stored run's native trajectories through each agent's atif/1 adapter, offline."""
import asyncio

import click

from agent_env.store.base import NotFoundError
from agent_env.task.store import get_task_instance_store
from agent_env.task_step.context import TaskStepContext
from agent_env.trajectory import renormalize_run


@click.command("renormalize")
@click.argument("instance_id")
@click.option("--agent-version", type=int, default=None,
              help="The version of each agent to convert with; by default its latest, where an adapter fix lands.")
@click.option("--sandbox", "sandbox_type", default=None, help="The sandbox provider each agent is deployed on.")
def renormalize(instance_id: str, agent_version: int | None, sandbox_type: str | None):
    """Run the native trajectories a run stored (INSTANCE_ID, as `agent-env run` names it) through each agent's atif/1
    adapter again: the agent's image is deployed with no credentials, and each A2A context becomes one atif/1 document,
    however often its agent restarted. A backfill for a run that didn't prescribe atif/1: one that did keeps each
    turn's atif/1 copy instead of its native trajectory, so such a context has nothing to replay and is refused.

    Each turn's context is rebuilt from what the run recorded, which holds no times, so a document has only the times
    its native records give. Each is redacted as an export is, checked, and stored beside the run's native copies under
    `renormalized/<attempt>/`, one folder per run of this command, with every context's outcome recorded beside it;
    `agent-env trajectory export INSTANCE_ID --renormalized <attempt>`, which this prints, writes that attempt's
    documents out, and `--renormalized latest` the newest attempt's. An always_on turn's prompt, which its step kept
    with each text part cut to 4,000 characters, is whole again from the run's stored timeline; a turn the timeline
    doesn't give keeps its cut prompt, and is named. Exits 1 when a context was refused, failed or didn't check."""
    try:
        instance = get_task_instance_store().get(instance_id)
    except NotFoundError:
        raise click.ClickException(f"no task instance {instance_id!r}") from None
    context = TaskStepContext.from_dict(instance.context or {})
    done, refused = asyncio.run(renormalize_run(instance_id, context, agent_version=agent_version,
                                                sandbox_type=sandbox_type))
    for entry in done:
        redacted = ", ".join(f"{count} {rule}" for rule, count in sorted(entry.redacted.items()))
        detail = entry.reason or (f"{', '.join(entry.rules)}" if entry.rules else "")
        click.echo(f"{entry.agent}, context {entry.context_id}: {entry.turns} turn{'s' if entry.turns != 1 else ''}, "
                   f"{entry.status}{f' ({detail})' if detail else ''}"
                   f"{f', adapter {entry.adapter_version}' if entry.adapter_version else ''}"
                   f"{f', redacted {redacted}' if redacted else ''}")
        for cut in entry.prompts_cut:
            click.echo(f"  turn {cut['turn']}'s prompt is cut, as its step kept it: {cut['reason']}")
        if entry.prompts_joined:
            click.echo(f"  turn{'s' if len(entry.prompts_joined) != 1 else ''} "
                       f"{', '.join(map(str, entry.prompts_joined))}: the prompt's text is one part, as the run's "
                       "timeline keeps it")
    for entry in refused:
        click.echo(f"{entry.agent}{f', context {entry.context_id}' if entry.context_id else ''}: refused: "
                   f"{entry.reason}", err=True)
    if done:
        click.echo(f"agent-env trajectory export {instance_id} --renormalized {done[0].attempt}")
    if refused or any(entry.status != "valid" for entry in done) or not done:
        raise SystemExit(1)
