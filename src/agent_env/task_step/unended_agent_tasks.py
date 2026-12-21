"""The agent task a step gave up on without ending it (``AgentUnreachableError``, or a poll's ``TimeoutError``, with
a cancel the agent never heard), kept on the run's task instance so the step's next try ends it before sending: an agent
that answers again would go on with it beside that try's. Neither runner carries a failed try's context into the next."""

from __future__ import annotations

import asyncio
import logging
from typing import Optional

from agent_env.a2a_agent import protocol
from agent_env.config import get_config
from agent_env.store.document_store import Filter, UpdateSpec, compare_and_swap

logger = logging.getLogger(__name__)

# agent_env.task.store's TASK_INSTANCES_COLLECTION and _REV, which a step can't import (agent_env.task imports the
# steps); a test keeps them equal.
TASK_INSTANCES_COLLECTION = "task_instances"
REV = "rev"
UNENDED_AGENT_TASKS_KEY = "unended_agent_tasks"


async def remember(instance_id: Optional[str], step_id: str, agent_name: str, a2a_url: str,
                   error: TimeoutError) -> None:
    """Keep the task ``error`` gave up on (its ``task_id``), unless its cancel landed (its ``canceled``); a timeout
    carrying neither is not kept. A store error is logged: the next try then sends as it would have without it."""
    task_id = getattr(error, "task_id", None)
    if not instance_id or getattr(error, "canceled", True) or not task_id:
        return
    try:
        await asyncio.to_thread(_replace, instance_id, step_id, agent_name,
                                {"a2a_url": a2a_url, "task_id": task_id})
    except Exception:
        logger.warning(f"Couldn't keep task {task_id} of step '{step_id}' to end on its next try", exc_info=True)


async def end(instance_id: Optional[str], step_id: str, agent_name: str, a2a_url: str,
              sandbox_id: Optional[str]) -> None:
    """End the task an earlier try of ``step_id`` gave up on for ``agent_name`` without ending it, then drop it.
    Raises ``AgentUnreachableError`` when the agent at ``a2a_url`` still can't be reached to cancel it, so this try
    sends nothing beside it. One kept for another deployment of the agent, at another URL, is asked to cancel but
    never fails the try."""
    if not instance_id:
        return
    try:
        task = await asyncio.to_thread(_kept, instance_id, step_id, agent_name)
    except Exception:
        logger.warning(f"Couldn't read the task an earlier try of step '{step_id}' left unended", exc_info=True)
        return
    if task is None:
        return
    task_id = task.get("task_id")
    if not await protocol.cancel_a2a_task(task["a2a_url"], task_id) and task["a2a_url"] == a2a_url:
        raise protocol.AgentUnreachableError(
            f"The agent on sandbox {sandbox_id} still can't be reached to cancel task {task_id}, which an earlier try "
            f"of step '{step_id}' gave up on; this try sends nothing beside it", task_id=task_id)
    try:
        await asyncio.to_thread(_replace, instance_id, step_id, agent_name, None)
    except Exception:
        logger.warning(f"Couldn't drop ended task {task_id} of step '{step_id}'", exc_info=True)


def _replace(instance_id: str, step_id: str, agent_name: str, task: Optional[dict]) -> None:
    def mutate(doc: dict) -> Optional[UpdateSpec]:
        stored = doc.get(UNENDED_AGENT_TASKS_KEY) or []
        kept = [e for e in stored if (e.get("step_id"), e.get("agent_name")) != (step_id, agent_name)]
        if task is not None:
            kept.append({"step_id": step_id, "agent_name": agent_name, **task})
        return None if kept == stored else UpdateSpec(set={UNENDED_AGENT_TASKS_KEY: kept})

    compare_and_swap(get_config().get_document_store(), TASK_INSTANCES_COLLECTION, Filter.of(instance_id=instance_id),
                     mutate, counter_field=REV)


def _kept(instance_id: str, step_id: str, agent_name: str) -> Optional[dict]:
    doc = get_config().get_document_store().find_one(TASK_INSTANCES_COLLECTION, Filter.of(instance_id=instance_id))
    return next((e for e in (doc or {}).get(UNENDED_AGENT_TASKS_KEY) or []
                 if (e.get("step_id"), e.get("agent_name")) == (step_id, agent_name)), None)
