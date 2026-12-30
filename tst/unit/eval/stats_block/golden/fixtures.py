"""The golden stats blocks' inputs as JSON: each fixture's plan, runs (one per slot) and options, read back as the types
stats_block takes. `instance_a` is also one side of eval compare's tests."""

import json
from pathlib import Path
from typing import Any

from agent_env.eval.stats_block.block import StatsOptions
from agent_env.eval.headline import TaskGrades
from agent_env.eval.stats import GradeStatus, GradeValue, RunState, RunValue

GOLDEN = Path(__file__).parent
NAMES = ("instance_a", "multi_reward", "single_task", "budget_stopped")


def inputs_path(name: str) -> Path:
    return GOLDEN / f"{name}.input.json"


def block_path(name: str) -> Path:
    return GOLDEN / f"{name}.block.json"


def text_path(name: str) -> Path:
    return GOLDEN / f"{name}.txt"


def load(name: str) -> tuple[list[RunValue], list[TaskGrades], StatsOptions]:
    data = json.loads(inputs_path(name).read_text())
    plan = [TaskGrades(task["task_id"], task["task_version"], task["grades"],
                       tuple(task["headline_verifiers"]) if task["headline_verifiers"] else None)
            for task in data["plan"]]
    runs = [RunValue(run["task_id"], run["task_version"], RunState(run["state"]),
                     {name: GradeValue(GradeStatus(g["status"]), g["score"], g["passed"], g["min_passing_score"])
                      for name, g in run["grades"].items()},
                     run["cause"], run["passed"], run["agent_failed"], run["replica"], run["run_id"], run["agent"],
                     run["models"])
            for run in data["runs"]]
    return runs, plan, StatsOptions(**data["options"])


def dump(name: str, runs: list[RunValue], plan: list[TaskGrades], options: StatsOptions) -> None:
    data: dict[str, Any] = {
        "plan": [{"task_id": t.task_id, "task_version": t.task_version, "grades": dict(t.grades),
                  "headline_verifiers": list(t.headline_verifiers) if t.headline_verifiers else None} for t in plan],
        "runs": [{"task_id": r.task_id, "task_version": r.task_version, "state": str(r.state),
                  "grades": {name: {"status": str(g.status), "score": g.score, "passed": g.passed,
                                    "min_passing_score": g.min_passing_score} for name, g in r.grades.items()},
                  "cause": r.cause, "passed": r.passed, "agent_failed": r.agent_failed, "replica": r.replica,
                  "run_id": r.run_id, "agent": r.agent, "models": dict(r.models)} for r in runs],
        "options": {"grade": options.grade, "min_passing_score": options.min_passing_score, "view": options.view},
    }
    inputs_path(name).write_text(json.dumps(data, indent=1) + "\n")
