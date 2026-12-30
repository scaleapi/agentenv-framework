"""``reward_of``: which recorded score is a task's reward. A step whose class says its score can't be the reward (it
checks the run, as a user sim judge does) is never picked and is refused as ``reward=``."""

from typing import ClassVar

import pytest

from agent_env.eval.headline import TaskGrades, task_headline
from agent_env.openenv.reward import reward_of
from agent_env.task import Task
from agent_env.task_step.task_steps.verifiers.rubrics_verifier import RubricsVerifierTaskStep


class _RunCheck(RubricsVerifierTaskStep):
    can_be_reward: ClassVar[bool] = False


def _rubric(cls: type[RubricsVerifierTaskStep] = RubricsVerifierTaskStep, *, id: str) -> RubricsVerifierTaskStep:
    return cls(id=id, version=None, criteria=[], prompt_id="p1", use_agent_judge=False, verifier_id=f"{id}-v")


def _task(*steps: RubricsVerifierTaskStep) -> Task:
    return Task(id="t", version=None, steps=list(steps))


def test_a_rubric_beside_a_run_check_is_the_reward_without_naming_it():
    of, why = reward_of(_task(_rubric(id="grade"), _rubric(_RunCheck, id="user-sim")), None)

    assert why is None
    assert of({"grade": 0.75, "user-sim": 0.0}) == 0.75


def test_a_task_whose_only_score_is_a_run_check_is_unscored():
    of, why = reward_of(_task(_rubric(_RunCheck, id="user-sim")), None)

    assert why is None
    assert of({"user-sim": 1.0}) is None


def test_a_run_check_named_as_the_reward_is_refused():
    of, why = reward_of(_task(_rubric(id="grade"), _rubric(_RunCheck, id="user-sim")), "user-sim")

    assert of is None
    assert why == ("task 't''s step 'user-sim' (rubrics_verifier) records a score that checks the run and can't be "
                   "its reward; the scores that can are at ['grade']")


def test_two_rubrics_still_need_one_named():
    task = _task(_rubric(id="grade"), _rubric(id="again"), _rubric(_RunCheck, id="user-sim"))

    assert reward_of(task, None) == (None, "task 't' records a score at each of grade, again; name its headline in "
                                           "headline_verifiers, or pass reward=<step id>")
    of, why = reward_of(task, "again")
    assert why is None and of({"grade": 0.0, "again": 1.0, "user-sim": 0.0}) == 1.0


def test_a_step_that_records_no_score_is_refused_as_before():
    assert reward_of(_task(_rubric(id="grade")), "nowhere") == (
        None, "task 't' records no score at step 'nowhere'; it records them at ['grade']")


def test_a_task_that_names_its_headline_has_that_score_as_its_reward():
    task = Task(id="t", version=None, steps=[_rubric(id="grade"), _rubric(id="again")], headline_verifiers=["again"])
    of, why = reward_of(task, None)
    assert why is None and of({"grade": 0.0, "again": 0.5}) == 0.5


def test_a_task_that_names_several_headlines_still_needs_one_named():
    task = Task(id="t", version=None, steps=[_rubric(id="grade"), _rubric(id="again")],
                headline_verifiers=["grade", "again"])
    assert reward_of(task, None) == (None, "task 't' names 2 headlines in headline_verifiers (grade, again); keep "
                                           "only one of them in headline_verifiers, or pass reward=<step id>")


def test_a_headline_that_checks_the_run_is_refused_as_a_reward():
    task = Task(id="t", version=None, steps=[_rubric(id="grade"), _rubric(_RunCheck, id="user-sim")],
                headline_verifiers=["user-sim"])
    assert reward_of(task, None) == (None, "task 't' names 'user-sim' in headline_verifiers, a score that checks the "
                                           "run and can't be its reward; name 'grade' in headline_verifiers instead, "
                                           "or pass reward=<step id>")
    only = Task(id="t", version=None, steps=[_rubric(_RunCheck, id="user-sim")], headline_verifiers=["user-sim"])
    assert reward_of(only, None)[1].endswith("can't be its reward; add a verifier that grades the agent")


@pytest.mark.parametrize("steps,headlines", [
    ([("grade", True)], None),
    ([("grade", True), ("user-sim", False)], None),
    ([("user-sim", False)], None),
    ([("grade", True), ("again", True)], None),
    ([("grade", True), ("again", True)], ["again"]),
    ([("grade", True), ("again", True)], ["grade", "again"]),
    ([("grade", True), ("user-sim", False)], ["user-sim"]),
])
def test_the_reward_is_the_eval_headline_of_the_same_task(steps, headlines):
    task = Task(id="t", version=None, steps=[_rubric(RubricsVerifierTaskStep if ok else _RunCheck, id=name)
                                             for name, ok in steps], headline_verifiers=headlines)
    headline = task_headline(TaskGrades.of(task)).grade
    of, why = reward_of(task, None)
    scores = {name: float(i) / 10 for i, (name, _) in enumerate(steps)}
    picked = of(scores) if of is not None else None
    assert picked == (scores[headline] if headline else None)
    assert (why is None) == (headline is not None or not any(ok for _, ok in steps) and not headlines)
