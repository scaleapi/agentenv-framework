"""Turn a run record into what ``Task.run()`` takes, by the rules every runner shares."""

from __future__ import annotations

from agent_env.runner.runner import RunRecord
from agent_env.task import Task
from agent_env.task.store import find_task_instance
from agent_env.task_step.context import TaskStepContext


def prepare_run(record: RunRecord) -> tuple[Task, TaskStepContext, int]:
    """The task ``record`` runs, its context and its start step. A run given a stored instance must be a run of that
    instance's task and version, and continues its context; the context carries the run's metadata and identity, the
    run id as ``workflow_id``, so a resume and every reader of the instance see one run whichever runner ran it."""
    stored = find_task_instance(record.instance_id)
    version = record.task_version if record.task_version is not None or stored is None else stored.task_version
    if stored is not None and (stored.task_id, stored.task_version) != (record.task_id, version):
        raise ValueError(f"Instance {record.instance_id} is a run of {stored.task_id} v{stored.task_version}, "
                         f"not of {record.task_id} v{version}")
    task = Task.get(record.task_id, version)
    if task is None:
        raise LookupError(f"Task {record.task_id} v{version} not found")

    context = TaskStepContext.from_dict(stored.context) if stored and stored.context else TaskStepContext()
    context.metadata.update(record.overrides.get("metadata") or {})
    context.metadata["workflow_id"] = record.run_id
    context.metadata["instance_id"] = record.instance_id
    context.metadata["runner"] = record.runner
    return task, context, int(context.metadata.get("start_step") or 0)
