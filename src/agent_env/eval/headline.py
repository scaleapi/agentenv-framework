"""Which grade is each task's headline, and the eval's, decided from the tasks alone, before any run: the one rule an
eval's headline, `--grade`, `--fail-under` and an RL reward share. Standard library only, so the hub can call it."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping, Optional, Sequence, Tuple

from agent_env.eval.stats import TaskKey

HEADLINE = "headline"


@dataclass(frozen=True)
class TaskGrades:
    """A task as the headline rule reads it: each step that records a score, by step id, with whether its score can be
    a reward (a user simulator's judge checks the run instead), and the task's `headline_verifiers`."""

    task_id: str
    task_version: Optional[int]
    grades: Mapping[str, bool]
    headline_verifiers: Optional[Tuple[str, ...]] = None

    @classmethod
    def of(cls, task: Any) -> TaskGrades:
        """`task`'s grades: a step records a score when it has a `verifier_id`, and its class's `can_be_reward` says
        whether that score can be a reward."""
        return cls.of_steps(task.steps, task.headline_verifiers, task.id, task.version)

    @classmethod
    def of_steps(cls, steps: Sequence[Any], headline_verifiers: Optional[Sequence[str]], task_id: str = "",
                 task_version: Optional[int] = None) -> TaskGrades:
        grades = {step.id: bool(getattr(step, "can_be_reward", True))
                  for step in steps if getattr(step, "verifier_id", None)}
        return cls(task_id, task_version, grades, tuple(headline_verifiers) if headline_verifiers else None)

    @property
    def key(self) -> Tuple[str, Optional[int]]:
        return self.task_id, self.task_version


@dataclass(frozen=True)
class TaskHeadline:
    """A task's headline grade, or None with why it has no single headline and how its author gives it one (`fix`),
    which a caller may follow with its own way round, as `--grade`."""

    grade: Optional[str]
    why: Optional[str] = None
    fix: Optional[str] = None


def task_headline(task: TaskGrades) -> TaskHeadline:
    """The grade `headline_verifiers` names when it names one that can be a reward; with none named, the task's only
    grade that can be a reward. Several named, or several eligible with none named, is a multi-reward."""
    eligible = [name for name, can_be_reward in task.grades.items() if can_be_reward]
    if task.headline_verifiers:
        if len(task.headline_verifiers) > 1:
            return TaskHeadline(None, f"names {len(task.headline_verifiers)} headlines in headline_verifiers "
                                      f"({', '.join(task.headline_verifiers)})",
                                "keep only one of them in headline_verifiers")
        (name,) = task.headline_verifiers
        if name not in task.grades:
            return TaskHeadline(None, f"names {name!r} in headline_verifiers, which records no score",
                                _instead(eligible))
        if not task.grades[name]:
            return TaskHeadline(None, f"names {name!r} in headline_verifiers, a score that checks the run and can't "
                                      "be its reward", _instead(eligible))
        return TaskHeadline(name)
    if len(eligible) == 1:
        return TaskHeadline(eligible[0])
    if not eligible:
        return TaskHeadline(None, "records no score that can be a reward", _ADD_A_VERIFIER)
    return TaskHeadline(None, f"records a score at each of {', '.join(eligible)}",
                        "name its headline in headline_verifiers")


_ADD_A_VERIFIER = "add a verifier that grades the agent"


def _instead(eligible: Sequence[str]) -> str:
    if not eligible:
        return _ADD_A_VERIFIER
    named = repr(eligible[0]) if len(eligible) == 1 else f"one of {', '.join(eligible)}"
    return f"name {named} in headline_verifiers instead"


@dataclass(frozen=True)
class EvalHeadline:
    """The grade each task leads with: its headline, or the grade `--grade` picked (`picked`). `label` names the row:
    the grade when every task's is the same, "headline" when they differ, None when some task has no single headline,
    so the eval has none. `without` says why each other task has none, and how its author gives it one;
    `len(grades)` of `total` have one."""

    grades: Mapping[TaskKey, str]
    label: Optional[str]
    without: Mapping[TaskKey, str]
    total: int
    picked: Optional[str] = None


def resolve_headline(tasks: Sequence[TaskGrades], grade: Optional[str] = None, *, strict: bool = False) -> EvalHeadline:
    """Each task's headline, or `grade` in its place. A `grade` no task has is refused, naming the grades there are;
    with `strict`, as `eval run` sets it, so is one that some tasks lack, naming them."""
    total = len(tasks)
    if grade is None:
        decided = {task.key: task_headline(task) for task in tasks}
        grades = {key: d.grade for key, d in decided.items() if d.grade is not None}
        without = {key: f"{d.why}; {d.fix}" for key, d in decided.items() if d.grade is None}
        names = set(grades.values())
        label = None if without or not grades else names.pop() if len(names) == 1 else HEADLINE
        return EvalHeadline(grades, label, without, total)
    names = sorted({name for task in tasks for name in task.grades})
    if grade not in names:
        raise ValueError(f"no task has a grade named {grade!r}; the grades are {names}")
    lacking = [task.key for task in tasks if grade not in task.grades]
    if strict and lacking:
        listed = ", ".join(f"{task_id} v{version}" for task_id, version in lacking)
        raise ValueError(f"{len(lacking)} of {total} tasks have no grade named {grade!r}: {listed}")
    grades = {task.key: grade for task in tasks if grade in task.grades}
    return EvalHeadline(grades, grade, {key: f"has no grade named {grade!r}" for key in lacking}, total, grade)
