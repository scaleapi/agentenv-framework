"""What `record.summarize` reads, from the stores: an eval instance and its slots, each planned task at the version it
was planned at, the agent each task ran as its solver, and the usage ledger of every attempt's task instance.

A driver summarizes again as each slot gets a result, so it hands back what it already holds: the tasks and agents
it planned with, and a ledger cache, which keeps each ended attempt's ledger once read. A run can still add usage
after its result, as its teardown's executor spend, so a cached ledger may fall short: a progress summary may lag
that spend, and the final summary (`final=True`) reads every ledger again."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Mapping, MutableMapping, Optional, Sequence

from agent_env.entity.refs import EntityKind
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

# The run override that deploys another agent for every agent step (`user_overrides["a2a_agent_id"]`), and the one
# that does so for one step, as `agent-env run --agent` sets it (`user_overrides["step_params"][step id]`).
AGENT_OVERRIDE, STEP_PARAMS = "a2a_agent_id", "step_params"
_AGENT_STEPS = (DeployAgentTaskStep.type, InstallAgentTaskStep.type)

Ledgers = MutableMapping[str, list[Mapping[str, Any]]]


@dataclass(frozen=True)
class SummaryInputs:
    """Everything an eval instance's summary is built from."""

    instance: EvalInstance
    slots: list[Slot]
    tasks: list[TaskGrades]
    agents: Mapping[TaskKey, Optional[str]]
    ledgers: Mapping[str, list[Mapping[str, Any]]]

    def summarize(self, options: Optional[StatsOptions] = None, status: Optional[str] = None) -> EvalSummary:
        return summarize(self.instance, self.slots, self.tasks, agents=self.agents, ledgers=self.ledgers,
                         options=options, status=status)


def read_summary_inputs(eval_instance_id: str, *, tasks: Optional[Sequence[TaskGrades]] = None,
                        agents: Optional[Mapping[TaskKey, Optional[str]]] = None,
                        ledgers: Optional[Ledgers] = None, final: bool = False,
                        between_reads: Optional[Callable[[], None]] = None) -> SummaryInputs:
    """The instance `eval_instance_id`, its slots, its tasks and every attempt's usage, from the configured stores.
    `tasks` and `agents`, when given, are taken as they are; `ledgers` is a cache: an ended attempt's ledger in it is
    used, and one read is kept in it, unless the summary is `final`, which reads every ledger again and refreshes the
    cache. A task a slot names that the store no longer has is refused, naming it; an attempt whose task instance is
    gone gives no usage. `between_reads` is called before each ledger read, as a driver renewing its lease through a
    long read passes it."""
    instance = get_eval_instance(eval_instance_id)
    if instance is None:
        raise ValueError(f"no eval instance {eval_instance_id!r}")
    slots = get_slots(eval_instance_id)
    if tasks is None or agents is None:
        tasks, agents = _plan(eval_instance_id, instance, slots)
    cache: Ledgers = {} if ledgers is None else ledgers
    read: dict[str, list[Mapping[str, Any]]] = {}
    for slot in slots:
        for attempt in slot.attempts:
            ended = attempt.state is not None
            if ended and not final and attempt.instance_id in cache:
                read[attempt.instance_id] = cache[attempt.instance_id]
                continue
            if between_reads is not None:
                between_reads()
            run = find_task_instance(attempt.instance_id)
            read[attempt.instance_id] = list(run.usage) if run else []
            if ended:
                cache[attempt.instance_id] = read[attempt.instance_id]
    return SummaryInputs(instance, slots, list(tasks), agents, read)


def _plan(eval_instance_id: str, instance: EvalInstance,
          slots: Sequence[Slot]) -> tuple[list[TaskGrades], dict[TaskKey, Optional[str]]]:
    overrides = instance.intent_lock.overrides if instance.intent_lock else {}
    locks = {(slot.task_id, slot.task_version): slot.lock for slot in slots}
    tasks, agents = [], {}
    for key in sorted(locks):
        try:
            task = Task.get(*key)
        except NotFoundError as e:
            raise ValueError(f"eval instance {eval_instance_id} plans {key[0]} v{key[1]}, which the task store no "
                             f"longer has") from e
        tasks.append(TaskGrades.of(task))
        agents[key] = solver_agent(task.steps, overrides, locks[key])
    return tasks, agents


def solver_agent(steps: Any, overrides: Mapping[str, Any], lock: Any = None) -> Optional[str]:
    """The agent a task ran as the agent under test: its solver step's agent as the run overrode it for that step,
    else for every step, else as the step names it; else, for a step that takes the configured default, the one agent
    its lock read, when it read only one. None when nothing says."""
    solvers = solver_agents(steps)
    step = next((step for step in steps if step.type in _AGENT_STEPS and agent_name_of(step) in solvers), None)
    if step is not None:
        per_step = (overrides.get(STEP_PARAMS) or {}).get(step.id) or {}
        if named := per_step.get(AGENT_OVERRIDE) or overrides.get(AGENT_OVERRIDE) or getattr(step, "a2a_agent_id", None):
            return named
    read = {entry.id for entry in (getattr(lock, "reads", None) or []) if entry.kind == EntityKind.AGENT}
    return read.pop() if len(read) == 1 else None
