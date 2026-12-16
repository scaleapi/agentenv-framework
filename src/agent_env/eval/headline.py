"""Which grade is each task's headline, and the eval's, decided from the tasks alone, before any run: the one rule an
eval's headline, `--grade`, `--fail-under` and an RL reward share. Standard library only, so the hub can call it."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import StrEnum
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


class HeadlineReason(StrEnum):
    """Why a task has no headline grade: what a stored record keeps, so a reworded sentence changes no record."""

    SEVERAL_NAMED = "several_named"
    NAMED_RECORDS_NO_SCORE = "named_records_no_score"
    NAMED_CANNOT_BE_REWARD = "named_cannot_be_reward"
    NO_REWARD_GRADE = "no_reward_grade"
    SEVERAL_REWARD_GRADES = "several_reward_grades"
    LACKS_PICKED_GRADE = "lacks_picked_grade"


@dataclass(frozen=True)
class TaskHeadline:
    """A task's headline grade, or None with why it has no single headline and how its author gives it one (`fix`),
    which a caller may follow with its own way round, as `--grade`. `reason`, with the grades it names and those that
    can be a reward (`eligible`), is the same answer as data; `worded` makes the sentences from it."""

    grade: Optional[str]
    why: Optional[str] = None
    fix: Optional[str] = None
    reason: Optional[HeadlineReason] = field(default=None, compare=False)
    grades: Tuple[str, ...] = field(default=(), compare=False)
    eligible: Tuple[str, ...] = field(default=(), compare=False)

    @classmethod
    def worded(cls, reason: HeadlineReason, grades: Sequence[str], eligible: Sequence[str]) -> TaskHeadline:
        """No headline for `reason`, with its sentences: `grades` are the ones it names (headline_verifiers' names,
        the reward-capable grades, or the picked grade)."""
        grades, eligible = tuple(grades), tuple(eligible)
        reason = HeadlineReason(reason)
        if reason is HeadlineReason.SEVERAL_NAMED:
            why = f"names {len(grades)} headlines in headline_verifiers ({', '.join(grades)})"
            fix: Optional[str] = "keep only one of them in headline_verifiers"
        elif reason is HeadlineReason.NAMED_RECORDS_NO_SCORE:
            why, fix = f"names {grades[0]!r} in headline_verifiers, which records no score", _instead(eligible)
        elif reason is HeadlineReason.NAMED_CANNOT_BE_REWARD:
            why = f"names {grades[0]!r} in headline_verifiers, a score that checks the run and can't be its reward"
            fix = _instead(eligible)
        elif reason is HeadlineReason.NO_REWARD_GRADE:
            why, fix = "records no score that can be a reward", _ADD_A_VERIFIER
        elif reason is HeadlineReason.SEVERAL_REWARD_GRADES:
            why, fix = f"records a score at each of {', '.join(grades)}", "name its headline in headline_verifiers"
        else:
            why, fix = f"has no grade named {grades[0]!r}", None
        return cls(None, why, fix, reason, grades, eligible)

    @property
    def sentence(self) -> Optional[str]:
        """Why, then how to fix it where there's a fix."""
        return None if self.why is None else self.why + (f"; {self.fix}" if self.fix else "")


def task_headline(task: TaskGrades) -> TaskHeadline:
    """The grade `headline_verifiers` names when it names one that can be a reward; with none named, the task's only
    grade that can be a reward. Several named, or several eligible with none named, is a multi-reward."""
    eligible = [name for name, can_be_reward in task.grades.items() if can_be_reward]
    if task.headline_verifiers:
        if len(task.headline_verifiers) > 1:
            return TaskHeadline.worded(HeadlineReason.SEVERAL_NAMED, task.headline_verifiers, eligible)
        (name,) = task.headline_verifiers
        if name not in task.grades:
            return TaskHeadline.worded(HeadlineReason.NAMED_RECORDS_NO_SCORE, [name], eligible)
        if not task.grades[name]:
            return TaskHeadline.worded(HeadlineReason.NAMED_CANNOT_BE_REWARD, [name], eligible)
        return TaskHeadline(name)
    if len(eligible) == 1:
        return TaskHeadline(eligible[0])
    if not eligible:
        return TaskHeadline.worded(HeadlineReason.NO_REWARD_GRADE, [], eligible)
    return TaskHeadline.worded(HeadlineReason.SEVERAL_REWARD_GRADES, eligible, eligible)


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
    so the eval has none. `without` says why each other task has none, and how its author gives it one, and
    `undecided` is the same as each task's `TaskHeadline`; `len(grades)` of `total` have one."""

    grades: Mapping[TaskKey, str]
    label: Optional[str]
    without: Mapping[TaskKey, str]
    total: int
    picked: Optional[str] = None
    undecided: Mapping[TaskKey, TaskHeadline] = field(default_factory=dict)


def resolve_headline(tasks: Sequence[TaskGrades], grade: Optional[str] = None, *, strict: bool = False) -> EvalHeadline:
    """Each task's headline, or `grade` in its place. A `grade` no task has is refused, naming the grades there are;
    with `strict`, as `eval run` sets it, so is one that some tasks lack, naming them."""
    total = len(tasks)
    if grade is None:
        decided = {task.key: task_headline(task) for task in tasks}
        grades = {key: d.grade for key, d in decided.items() if d.grade is not None}
        undecided = {key: d for key, d in decided.items() if d.grade is None}
        names = set(grades.values())
        label = None if undecided or not grades else names.pop() if len(names) == 1 else HEADLINE
        return EvalHeadline(grades, label, {key: d.sentence for key, d in undecided.items()}, total,
                            undecided=undecided)
    names = sorted({name for task in tasks for name in task.grades})
    if grade not in names:
        raise ValueError(f"no task has a grade named {grade!r}; the grades are {names}")
    lacking = [task.key for task in tasks if grade not in task.grades]
    if strict and lacking:
        listed = ", ".join(f"{task_id} v{version}" for task_id, version in lacking)
        raise ValueError(f"{len(lacking)} of {total} tasks have no grade named {grade!r}: {listed}")
    grades = {task.key: grade for task in tasks if grade in task.grades}
    eligible = {task.key: tuple(name for name, ok in task.grades.items() if ok) for task in tasks}
    undecided = {key: TaskHeadline.worded(HeadlineReason.LACKS_PICKED_GRADE, [grade], eligible[key]) for key in lacking}
    return EvalHeadline(grades, grade, {key: d.sentence for key, d in undecided.items()}, total, grade, undecided)
