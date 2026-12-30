"""agent_env.eval.headline: each task's headline and the eval's, decided from the tasks alone."""
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from agent_env.eval.headline import HEADLINE, TaskGrades, TaskHeadline, resolve_headline, task_headline


def task(task_id, *grades, headlines=None, checks=(), version=1):
    """A task recording `grades`, which can be rewards, and `checks`, which can't."""
    return TaskGrades(task_id, version, {**dict.fromkeys(grades, True), **dict.fromkeys(checks, False)},
                      tuple(headlines) if headlines else None)


def test_a_task_with_one_grade_and_no_headline_named_leads_with_that_grade():
    assert task_headline(task("a", "check")).grade == "check"


def test_a_run_check_never_counts_toward_only_and_is_never_the_headline():
    assert task_headline(task("a", "check", checks=["user-sim"])).grade == "check"
    assert task_headline(task("a", checks=["user-sim"])).grade is None
    named = task_headline(task("a", "check", checks=["user-sim"], headlines=["user-sim"]))
    assert named.grade is None and "can't be its reward" in named.why


def test_headline_verifiers_names_the_headline_among_several_grades():
    assert task_headline(task("a", "rubric", "tests", headlines=["tests"])).grade == "tests"


@pytest.mark.parametrize("graded,why,fix", [
    (task("a", "rubric", "tests"), "records a score at each of rubric, tests",
     "name its headline in headline_verifiers"),
    (task("a", "rubric", "tests", headlines=["rubric", "tests"]),
     "names 2 headlines in headline_verifiers (rubric, tests)", "keep only one of them in headline_verifiers"),
    (task("a", "rubric", headlines=["setup"]), "names 'setup' in headline_verifiers, which records no score",
     "name 'rubric' in headline_verifiers instead"),
    (task("a", "rubric", "tests", checks=["user-sim"], headlines=["user-sim"]),
     "names 'user-sim' in headline_verifiers, a score that checks the run and can't be its reward",
     "name one of rubric, tests in headline_verifiers instead"),
    (task("a", checks=["user-sim"], headlines=["user-sim"]),
     "names 'user-sim' in headline_verifiers, a score that checks the run and can't be its reward",
     "add a verifier that grades the agent"),
    (task("a", checks=["user-sim"]), "records no score that can be a reward", "add a verifier that grades the agent"),
])
def test_a_task_with_no_single_headline_says_why_and_how_its_author_gives_it_one(graded, why, fix):
    assert task_headline(graded) == TaskHeadline(None, why, fix)


def test_tasks_that_lead_with_the_same_grade_name_the_row_after_it():
    headline = resolve_headline([task("a", "check"), task("b", "check", checks=["user-sim"])])
    assert headline.label == "check" and headline.grades == {("a", 1): "check", ("b", 1): "check"}


def test_tasks_whose_headlines_differ_still_make_one_eval_headline_labelled_headline():
    headline = resolve_headline([task("a", "rubric"), task("b", "tests"), task("c", "x", "y", headlines=["y"])])
    assert headline.label == HEADLINE and headline.without == {}
    assert headline.grades == {("a", 1): "rubric", ("b", 1): "tests", ("c", 1): "y"}


def test_one_multi_reward_task_leaves_the_eval_without_a_headline():
    headline = resolve_headline([task("a", "check"), task("b", "check"), task("c", "rubric", "tests")])
    assert headline.label is None and (len(headline.grades), headline.total) == (2, 3)
    assert headline.without == {("c", 1): "records a score at each of rubric, tests; name its headline in "
                                          "headline_verifiers"}


def test_grade_picks_a_named_grade_over_the_tasks_that_have_it():
    tasks = [task("a", "rubric", "tests"), task("b", "rubric"), task("c", "tests")]
    picked = resolve_headline(tasks, "tests")
    assert (picked.label, picked.picked, picked.grades) == ("tests", "tests", {("a", 1): "tests", ("c", 1): "tests"})
    assert picked.without == {("b", 1): "has no grade named 'tests'"}


def test_eval_run_refuses_a_grade_some_tasks_lack_and_names_them():
    tasks = [task("a", "rubric", "tests"), task("b", "rubric"), task("c", "rubric", version=3)]
    with pytest.raises(ValueError, match=r"2 of 3 tasks have no grade named 'tests': b v1, c v3"):
        resolve_headline(tasks, "tests", strict=True)
    assert resolve_headline(tasks, "rubric", strict=True).label == "rubric"


@pytest.mark.parametrize("strict", [False, True])
def test_a_grade_no_task_has_is_refused_everywhere_naming_the_grades_there_are(strict):
    tasks = [task("a", "rubric", "tests"), task("b", "rubric", checks=["user-sim"])]
    names = r"\['rubric', 'tests', 'user-sim'\]"
    with pytest.raises(ValueError, match=rf"no task has a grade named 'test'; the grades are {names}"):
        resolve_headline(tasks, "test", strict=strict)


def test_the_headline_comes_from_the_tasks_alone():
    assert resolve_headline([]).label is None and resolve_headline([]).total == 0


names = st.sampled_from(["rubric", "tests", "blend", "user-sim", "judge"])
task_shapes = st.builds(
    lambda grades, headlines: TaskGrades("t", 1, grades, tuple(headlines) or None),
    st.dictionaries(names, st.booleans(), max_size=5),
    st.lists(names, unique=True, max_size=3),
)


@settings(max_examples=500, deadline=None)
@given(task_shapes)
def test_every_task_has_a_headline_that_can_be_a_reward_or_says_why_and_a_fix_naming_only_grades_that_can(shape):
    decided = task_headline(shape)
    eligible = [name for name, ok in shape.grades.items() if ok]
    if decided.grade is not None:
        assert shape.grades[decided.grade] and (decided.why, decided.fix) == (None, None)
        assert decided.grade in (shape.headline_verifiers or eligible)
        return
    assert decided.why and decided.fix
    for name in shape.grades:
        if not shape.grades[name] and name not in (shape.headline_verifiers or ()):
            assert repr(name) not in decided.fix and f" {name}" not in decided.fix
    if decided.fix.endswith("instead"):
        named = decided.fix.removeprefix("name ").removesuffix(" in headline_verifiers instead")
        listed = named.removeprefix("one of ").split(", ") if named.startswith("one of ") else [named.strip("'")]
        assert listed == eligible
