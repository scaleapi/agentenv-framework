"""Get a task definition and output its JSON."""

import json

import click


@click.command()
@click.option("--id", "task_id", required=True, help="Task id")
@click.option("--version", "task_version", default=None, type=int, help="Task version (defaults to latest)")
@click.option("--summary", is_flag=True, help="Print one line per step (index, type, id) instead of JSON")
def get(task_id: str, task_version: int | None, summary: bool):
    """Get a task and output its step definitions as JSON, as task create takes them: an object with its steps and
    headline_verifiers when it has them; with --summary, one tab-separated line per step to skim instead."""
    from agent_env.bundle.parse import task_file_body
    from agent_env.task import Task

    task = Task.get(task_id, task_version)
    if summary:
        for index, step in enumerate(task.steps):
            click.echo(f"{index}\t{step.type}\t{step.id}")
        return
    click.echo(json.dumps(task_file_body(task.to_dict()["steps"], task.headline_verifiers), indent=2))
