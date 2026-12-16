"""What `record.summarize` reads, from the stores: an eval instance and its slots, each planned task at the version it
was planned at, the agent each task ran as its solver, and the usage ledger of every attempt's task instance."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping, Optional

from agent_env.eval.headline import TaskGrades
from agent_env.eval.instance import EvalInstance, Slot
from agent_env.eval.instance_store import get_eval_instance, get_slots
from agent_env.eval.stats import TaskKey
from agent_env.eval.stats_block.block import StatsOptions
from agent_env.eval.summary.record import EvalSummary, summarize
from agent_env.store.base import NotFoundError
from agent_env.task.store import find_task_instance
from agent_env.task.task import Task
from agent_env.task_step.task_steps.deploy_agent import DeployAgentTaskStep
from agent_env.task_step.task_steps.install_agent import InstallAgentTaskStep
from agent_env.task_step.task_steps.prompt_agent import agent_name_of, solver_agents

# The run override that deploys another agent for every solver step, as `--agent-artifact-id` and `--agent` set it.
AGENT_OVERRIDE = "a2a_agent_id"
_AGENT_STEPS = (DeployAgentTaskStep.type, InstallAgentTaskStep.type)


@dataclass(frozen=True)
class SummaryInputs:
    """Everything an eval instance's summary is built from."""

    instance: EvalInstance
    slots: list[Slot]
    tasks: list[TaskGrades]
    agents: Mapping[TaskKey, Optional[str]]
    ledgers: Mapping[str, list[Mapping[str, Any]]]

    def summarize(self, options: StatsOptions = StatsOptions()) -> EvalSummary:
        return summarize(self.instance, self.slots, self.tasks, agents=self.agents, ledgers=self.ledgers,
                         options=options)


def read_summary_inputs(eval_instance_id: str) -> SummaryInputs:
    """The instance `eval_instance_id`, its slots, its tasks and every attempt's usage, read from the configured stores.
    A task a slot names that the store no longer has is refused, naming it; an attempt whose task instance is gone
    gives no usage."""
    instance = get_eval_instance(eval_instance_id)
    if instance is None:
        raise ValueError(f"no eval instance {eval_instance_id!r}")
    slots = get_slots(eval_instance_id)
    overrides = instance.intent_lock.overrides if instance.intent_lock else {}
    tasks, agents = [], {}
    for key in sorted({(slot.task_id, slot.task_version) for slot in slots}):
        try:
            task = Task.get(*key)
        except NotFoundError as e:
            raise ValueError(f"eval instance {eval_instance_id} plans {key[0]} v{key[1]}, which the task store no "
                             f"longer has") from e
        tasks.append(TaskGrades.of(task))
        agents[key] = overrides.get(AGENT_OVERRIDE) or solver_agent(task.steps)
    ledgers = {}
    for slot in slots:
        for attempt in slot.attempts:
            run = find_task_instance(attempt.instance_id)
            ledgers[attempt.instance_id] = list(run.usage) if run else []
    return SummaryInputs(instance, slots, tasks, agents, ledgers)


def solver_agent(steps: Any) -> Optional[str]:
    """The agent a task deploys or installs for the step that prompts it as the agent under test; None when it names
    none, as when it takes the configured default."""
    solvers = solver_agents(steps)
    return next((step.a2a_agent_id for step in steps if step.type in _AGENT_STEPS and agent_name_of(step) in solvers
                 and getattr(step, "a2a_agent_id", None)), None)
