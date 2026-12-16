"""Writes the golden stats blocks: each fixture's inputs from a seeded generator, then the block stats_block builds from
them and its rendered text. Run this only to change a fixture, from the repository root, and review the diff: a block
that changes without a new STATS_VERSION is a bug.

    python -m tst.unit.eval.stats_block.golden.generate_stats_blocks
"""

import itertools
import json
import random

from agent_env.eval.stats_block.block import StatsOptions, stats_block
from agent_env.eval.headline import TaskGrades
from agent_env.eval.stats_block.render import render_stats
from agent_env.eval.stats import GradeStatus, GradeValue, RunState, RunValue
from tst.unit.eval.stats_block.golden.fixtures import NAMES, block_path, dump, load, text_path

SOLVER_AND_JUDGE = {"solver": "claude-opus-5-5", "judge": "claude-sonnet-5-5"}
VERBS = ("reply", "forward", "archive", "schedule", "label", "summarize", "draft", "flag", "search", "merge")
NOUNS = ("thread", "invoice", "meeting", "newsletter", "receipt")


def graded(score, minimum=1.0):
    return GradeValue(GradeStatus.GRADED, score, score >= minimum, minimum)


def run(task, replica, state, grades=None, cause=None, passed=None, agent="pi", models=SOLVER_AND_JUDGE,
        agent_failed=False):
    return RunValue(task.task_id, task.task_version, state, grades or {}, cause, passed, agent_failed, replica,
                    f"run-{task.task_id}-{replica}", agent, models)


def instance_a():
    """50 mail tasks x 3 runs graded by a partial-credit judge, each task resolving at its own chance and scoring a
    quarter step below 1 otherwise, shaped like the design doc's eval show example: one task whose verifier failed
    every run, one task error, two slots the budget stopped, one agent failure scored 0."""
    rng = random.Random("instance-a")
    pairs = list(itertools.product(VERBS, NOUNS))
    rng.shuffle(pairs)
    plan = [TaskGrades(f"{verb}-{noun}-{i:02d}", rng.randint(1, 4), {"resolved": True, "user-check": False},
                       ("resolved",) if i % 7 == 0 else None) for i, (verb, noun) in enumerate(pairs, 1)]
    runs = []
    for index, task in enumerate(plan):
        chance = rng.uniform(0.05, 0.98)
        for replica in range(3):
            if index == 6:
                runs.append(run(task, replica, RunState.UNGRADED, cause="verifier_failed"))
            elif (index, replica) == (11, 2):
                runs.append(run(task, replica, RunState.UNGRADED, cause="task_error"))
            elif (index, replica) in ((48, 2), (49, 2)):
                runs.append(run(task, replica, RunState.NOT_RUN, cause="budget"))
            elif (index, replica) == (20, 1):
                runs.append(run(task, replica, RunState.GRADED,
                                {"resolved": GradeValue(GradeStatus.SKIPPED), "user-check": graded(1.0)},
                                passed=False, agent_failed=True))
            else:
                score = 1.0 if rng.random() < chance else rng.choice((0.0, 0.25, 0.5, 0.75))
                runs.append(run(task, replica, RunState.GRADED,
                                {"resolved": graded(score), "user-check": graded(float(rng.random() < 0.9))},
                                passed=score >= 1.0))
    return runs, plan, StatsOptions()


def multi_reward():
    """12 tasks recording two grades each and naming no headline, so the eval has no single headline: one row per
    grade. One task records only one grade, and one run's style judge failed."""
    rng = random.Random("multi-reward")
    plan = [TaskGrades(f"qa-{i:02d}", 1, {"correct": True} if i == 12 else {"correct": True, "style": True})
            for i in range(1, 13)]
    runs = []
    for task in plan:
        for replica in range(2):
            grades = {"correct": graded(float(rng.random() < 0.7))}
            if "style" in task.grades:
                grades["style"] = (GradeValue(GradeStatus.FAILED) if (task.task_id, replica) == ("qa-03", 1)
                                   else graded(round(rng.uniform(0.4, 1.0), 2), 0.8))
            runs.append(run(task, replica, RunState.GRADED, grades, passed=None))
    return runs, plan, StatsOptions()


def single_task():
    """One task run 5 times with a partial score: its intervals are over its runs, and the curve gives a value with no
    interval above k = 1."""
    task = TaskGrades("fix-flaky-test", 3, {"tests": True})
    scores = (1.0, 0.8, 1.0, 0.6, 0.9)
    runs = [run(task, replica, RunState.GRADED, {"tests": graded(score)}, passed=score >= 1.0)
            for replica, score in enumerate(scores)]
    return runs, [task], StatsOptions()


def budget_stopped():
    """10 tasks x 3 slots stopped by the budget after 19, in slot order, with a minimum passing score set on the run:
    tasks with 2 graded runs or fewer, so pass@2 leaves some out, and two agents."""
    rng = random.Random("budget-stopped")
    plan = [TaskGrades(f"b-{i:02d}", 2, {"check": True}) for i in range(1, 11)]
    runs = []
    for slot, (replica, task) in enumerate(itertools.product(range(3), plan)):
        agent = "pi" if int(task.task_id[2:]) % 2 else "codex"
        if slot >= 19:
            runs.append(run(task, replica, RunState.NOT_RUN, cause="budget", agent=agent))
        elif slot == 7:
            runs.append(run(task, replica, RunState.UNGRADED, cause="agent_error", agent=agent))
        else:
            score = round(rng.uniform(0.3, 1.0), 2)
            runs.append(run(task, replica, RunState.GRADED, {"check": graded(score)}, passed=score >= 1.0,
                            agent=agent))
    return runs, plan, StatsOptions(min_passing_score=0.8)


def main():
    for name in NAMES:
        dump(name, *globals()[name]())
        block = stats_block(*load(name))
        block_path(name).write_text(json.dumps(block.to_dict(), indent=1, sort_keys=True, ensure_ascii=False) + "\n")
        text_path(name).write_text("\n".join(render_stats(block.to_dict())) + "\n")
        print(f"wrote {name}")


if __name__ == "__main__":
    main()
