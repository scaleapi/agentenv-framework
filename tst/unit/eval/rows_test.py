"""agent_env.eval.rows: the leading row, a row per named grade, and the leading row per agent or per model."""
import dataclasses

import pytest

from agent_env.eval import stats
from agent_env.eval.headline import HEADLINE, TaskGrades, resolve_headline
from agent_env.eval.rows import JUDGE, SOLVER, breakdown, by_agent, by_model, grade_rows, leading_row
from agent_env.eval.stats import Basis, GradeStatus, GradeValue, Method, RunState, RunValue


def task(task_id, *grades, headlines=None, checks=()):
    return TaskGrades(task_id, 1, {**dict.fromkeys(grades, True), **dict.fromkeys(checks, False)},
                      tuple(headlines) if headlines else None)


def run(task_id, passed=None, **scores):
    """A graded run with each named grade at its score, passing at 1.0 unless given as (score, threshold)."""
    grades = {}
    for name, value in scores.items():
        score, threshold = value if isinstance(value, tuple) else (value, 1.0)
        grades[name.replace("_", "-")] = GradeValue(GradeStatus.GRADED, score, score >= threshold, threshold)
    return RunValue(task_id, 1, RunState.GRADED, grades, passed=passed)


def test_a_single_headline_eval_gives_one_headline_estimate():
    tasks = [task("a", "check"), task("b", "check")]
    runs = [run("a", check=1.0), run("a", check=0.0), run("b", check=1.0), run("b", check=1.0)]
    row = leading_row(runs, resolve_headline(tasks))
    assert row.name == "check" and row.mean.value == (0.5 + 1.0) / 2 and row.mean.basis is Basis.TASKS
    assert row.pass_rate.method is Method.T and row.values.counts.values == 4


def test_tasks_with_different_headlines_make_one_row_labelled_headline():
    tasks = [task("a", "rubric"), task("b", "tests"), task("c", "x", "y", headlines=["y"])]
    runs = [run("a", rubric=0.5), run("b", tests=1.0), run("c", x=0.0, y=1.0)]
    row = leading_row(runs, resolve_headline(tasks))
    assert row.name == HEADLINE and [t.scores for t in row.values.tasks] == [(0.5,), (1.0,), (1.0,)]


def test_one_multi_reward_task_gives_per_grade_rows_and_no_eval_headline():
    tasks = [task("a", "check"), task("b", "check"), task("c", "check", "tests")]
    runs = [run("a", check=1.0), run("b", check=0.0), run("c", check=1.0, tests=0.5)]
    headline = resolve_headline(tasks)
    rows = grade_rows(runs, tasks, headline, k=1)
    assert leading_row(runs, headline) is None and (len(headline.grades), headline.total) == (2, 3)
    assert [(r.name, len(r.values.tasks)) for r in rows] == [("check", 3), ("tests", 1)]
    assert rows[1].values.tasks[0].task_id == "c" and rows[0].pass_k.covered == 3


def test_a_task_with_no_graded_run_is_left_out_of_the_headline_and_named():
    tasks = [task("a", "check"), task("b", "check")]
    runs = [run("a", check=1.0), RunValue("b", 1, RunState.UNGRADED, cause="infra_environment")]
    row = leading_row(runs, resolve_headline(tasks))
    assert [t.task_id for t in row.values.tasks] == ["a"] and row.values.no_value == (("b", 1),)


def test_a_picked_grade_is_computed_over_the_tasks_that_have_it():
    tasks = [task("a", "rubric", "tests"), task("b", "rubric")]
    runs = [run("a", rubric=1.0, tests=0.25), run("b", rubric=0.0)]
    row = leading_row(runs, resolve_headline(tasks, "tests"))
    assert row.name == "tests" and [t.task_id for t in row.values.tasks] == ["a"] and row.mean.value == 0.25


def test_the_headline_pass_is_the_runs_own_result_and_a_grade_row_keeps_the_grades():
    tasks = [task("a", "check", checks=["user-sim"])]
    runs = [run("a", passed=False, check=1.0, user_sim=0.0), run("a", passed=True, check=1.0, user_sim=1.0)]
    rows = grade_rows(runs, tasks, resolve_headline(tasks))
    assert rows[0].values.tasks[0].passes == (False, True)
    assert [r.name for r in rows] == ["check", "check", "user-sim"] and rows[1].values.tasks[0].passes == (True, True)


def test_a_run_without_its_own_result_passes_by_its_headline_grade():
    row = leading_row([run("a", check=1.0), run("a", check=0.4)], resolve_headline([task("a", "check")]))
    assert row.values.tasks[0].passes == (False, True)


def test_min_passing_score_re_derives_only_the_targeted_grade():
    tasks = [task("a", "check", checks=["user-sim"]), task("b", "check", checks=["user-sim"])]
    runs = [run("a", check=0.6, user_sim=0.6), run("a", check=0.4, user_sim=0.4), run("b", check=0.7, user_sim=1.0),
            run("b", check=1.0, user_sim=0.7)]
    headline = resolve_headline(tasks)
    stored = {r.name: r for r in grade_rows(runs, tasks, headline, k=2)[1:]}
    viewed = {r.name: r for r in grade_rows(runs, tasks, headline, k=2, min_passing_score=0.5)[1:]}
    assert viewed["check"].mean == stored["check"].mean
    assert (stored["check"].pass_rate.value, viewed["check"].pass_rate.value) == (0.25, 0.75)
    assert (stored["check"].pass_k.pass_at.value, viewed["check"].pass_k.pass_at.value) == (0.5, 1.0)
    assert (stored["check"].pass_k.pass_hat.value, viewed["check"].pass_k.pass_hat.value) == (0.0, 0.5)
    assert viewed["user-sim"] == stored["user-sim"]
    assert viewed["check"].thresholds == (0.5,) and stored["check"].thresholds == (1.0,)
    assert [g.passed for r in runs for g in r.grades.values()] == [False, False, False, False, False, True, True, False]
    lead = leading_row(runs, headline, min_passing_score=0.5)
    assert lead.pass_rate.value == viewed["check"].pass_rate.value and lead.mean == stored["check"].mean


def test_differing_thresholds_are_listed_so_the_row_can_say_per_task_thresholds():
    tasks = [task("a", "check"), task("b", "check")]
    row = leading_row([run("a", check=(0.8, 0.8)), run("b", check=(0.8, 0.9))], resolve_headline(tasks))
    assert row.thresholds == (0.8, 0.9) and [t.passes for t in row.values.tasks] == [(True,), (False,)]


def test_rows_and_groups_follow_the_mean_s_interval_rules():
    tasks = [task(f"t{i}", "check") for i in range(20)]
    binary = leading_row([run(f"t{i}", check=1.0) for i in range(20)], resolve_headline(tasks))
    assert binary.mean.method is Method.WILSON
    assert (binary.mean.lo, binary.mean.hi) == pytest.approx((0.8389, 1.0), abs=5e-5)
    one = leading_row([run("a", check=s) for s in (1.0, 1.0, 1.0, 0.0, 0.0)], resolve_headline([task("a", "check")]))
    assert one.mean.basis is Basis.RUNS and (one.mean.lo, one.mean.hi) == pytest.approx((0.2307, 0.8824), abs=5e-5)


def test_a_mixed_agent_eval_breaks_down_by_agent_and_by_model_per_role():
    tasks = [task(f"t{i}", "check") for i in range(4)]
    runs = []
    for agent, solver, scores in (("claude-code", "opus", (1.0, 1.0, 0.5, 1.0)),
                                  ("codex", "gpt", (0.0, 0.5, 1.0, 0.0))):
        for i, score in enumerate(scores):
            grades = {"check": GradeValue(GradeStatus.GRADED, score, score >= 1.0)}
            for _ in range(2):
                runs.append(RunValue(f"t{i}", 1, RunState.GRADED, grades, agent=agent,
                                     models={SOLVER: solver, JUDGE: "sonnet"}))
    headline = resolve_headline(tasks)
    agents = breakdown(runs, headline, by_agent)
    assert [(g.value, g.row.mean.value, g.row.mean.n) for g in agents] == [("claude-code", 0.875, 4),
                                                                            ("codex", 0.375, 4)]
    assert all(g.row.mean.lo is not None and g.row.mean.method is Method.T for g in agents)
    assert [g.value for g in breakdown(runs, headline, by_model(SOLVER))] == ["gpt", "opus"]
    judges = breakdown(runs, headline, by_model(JUDGE))
    assert len(judges) == 1 and judges[0].row.mean == leading_row(runs, headline).mean
    assert breakdown(runs, headline, by_model("user simulator"))[0].value is None


def test_a_group_of_one_task_gets_its_interval_over_that_task_s_runs():
    runs = [RunValue("a", 1, RunState.GRADED, {"check": GradeValue(GradeStatus.GRADED, s, s >= 1.0)}, agent="solo")
            for s in (1.0, 1.0, 1.0, 0.0, 0.0)]
    (group,) = breakdown(runs, resolve_headline([task("a", "check")]), by_agent)
    assert group.row.mean.basis is Basis.RUNS and group.row.mean.n == 5


def test_runs_of_a_task_with_no_single_headline_never_make_an_eval_headline():
    tasks = [task("a", "check"), task("b", "rubric", "tests")]
    runs = [run("a", passed=True, check=1.0), run("b", passed=None, rubric=1.0, tests=1.0)]
    headline = resolve_headline(tasks)
    assert leading_row(runs, headline) is None and breakdown(runs, headline, by_agent) == ()
    assert [r.name for r in grade_rows(runs, tasks, headline)] == ["check", "rubric", "tests"]


def test_override_by_task_reaches_only_those_tasks():
    runs = [run("a", check=0.6), run("b", check=0.6)]
    values = stats.per_task_values(runs, "check", min_passing_score={("a", 1): 0.5})
    assert [t.passes for t in values.tasks] == [(True,), (False,)]
    with pytest.raises(ValueError, match="min_passing_score"):
        stats.per_task_values(runs, "check", min_passing_score={("a", 1): 1.5})


def test_thresholds_come_only_from_the_grades_the_row_counts():
    tasks = [task("a", "check")]
    left_out = [RunValue("a", 1, RunState.UNGRADED, {"check": GradeValue(GradeStatus.GRADED, 1.0, True, 0.7)}),
                RunValue("a", 1, RunState.GRADED, {"check": GradeValue(GradeStatus.GRADED, 1.5, True, 0.6)}),
                RunValue("a", 1, RunState.GRADED, {"check": GradeValue(GradeStatus.FAILED, None, False, 0.5)})]
    row = leading_row([run("a", check=(0.9, 0.8))] + left_out, resolve_headline(tasks))
    assert row.thresholds == (0.8,) and row.values.counts.values == 1


def test_a_breakdown_groups_only_the_runs_of_the_tasks_the_headline_covers():
    runs = [dataclasses.replace(run("a", check=1.0), agent="A"), run("b", check=0.0), run("c", rubric=1.0, tests=0.0)]
    tasks = [task("a", "check"), task("b", "check")]
    groups = breakdown(runs, resolve_headline(tasks), by_agent)
    assert [(g.value, len(g.row.values.tasks)) for g in groups] == [("A", 1), (None, 1)]
    assert breakdown(runs, resolve_headline(tasks + [task("c", "rubric", "tests")]), by_agent) == ()
