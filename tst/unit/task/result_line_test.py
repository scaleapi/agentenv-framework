"""The line agent-env run, task run and eval run print for how a run ended, from its result."""
import types

from agent_env.task.result_line import describe, full_error, headline_of, shown, stood, stored
from agent_env.eval.headline import TaskHeadline
from agent_env.task import Task
from agent_env.task_step.task_steps.verifiers.verifier import Verification, VerifierTaskStep

TESTS = TaskHeadline("tests")
NONE = TaskHeadline(None, "records a score at each of rubric, tests", "name its headline in headline_verifiers")


def rows(*outcomes):
    return {"verifier_criteria": [{"id": name, "passed": passed, "skipped": False} for name, passed in outcomes]}


def failure(step, error="boom", error_type="RuntimeError"):
    return {"step_id": step, "error": error, "error_type": error_type}


def test_a_single_score_reads_as_it_always_has():
    assert describe("passed", "none", None, [], {"check": 1.0}, {}, TaskHeadline("check"), []) == "passed (check: 1)"


def test_several_scores_lead_with_the_headline_and_name_it():
    line = describe("passed", "none", None, [], {"rubric": 0.5, "tests": 1.0}, {}, TESTS, [])
    assert line == "passed (tests: 1 (headline), rubric: 0.5)"


def test_a_headline_below_its_threshold_names_the_criteria_it_missed():
    grades = {"tests": rows(("coin lands heads", False), ("greets", True), ("a", False), ("b", False), ("c", False))}
    line = describe("below_threshold", "none", None, [], {"tests": 0.2}, grades, TESTS, [])
    assert line == "below threshold (tests: 0.2); failed: coin lands heads, a, b (+1 more)"
    needed = {"tests": {"min_passing_score": 0.9}}
    assert describe("below_threshold", "none", None, [], {"tests": 0.85}, needed, TaskHeadline("tests"), []) == (
        "below threshold (tests: 0.85, needs 0.9)")
    assert describe("below_threshold", "none", None, [], {"tests": 0.85, "rubric": 1.0}, needed, TESTS, []) == (
        "below threshold (tests: 0.85 (headline, needs 0.9), rubric: 1)")


def test_a_task_with_no_single_headline_says_how_to_give_it_one():
    line = describe("graded", "none", None, [], {"rubric": 0.5, "tests": 1.0}, {}, NONE, [])
    assert line == "graded, no single headline (rubric: 0.5, tests: 1); name its headline in headline_verifiers"


def test_an_ungraded_run_names_its_cause_and_the_failure_at_the_step_that_gave_it():
    line = describe("ungraded", "task_error", "seed", [], {}, {}, TESTS, [failure("seed")])
    assert line == "ungraded: task_error (the task's own step failed; fix the task) at step 'seed': RuntimeError: boom"
    flagged = describe("ungraded", "verifier_failed", "tests", [{"step_id": "seed", "cause": "task_error"}], {}, {},
                       TESTS, [failure("seed"), failure("tests", "the judge ran out of retries")])
    assert flagged == ("ungraded: verifier_failed (the grader failed, so the agent wasn't scored) at step 'tests': "
                       "RuntimeError: the judge ran out of retries; flagged: seed (task_error)")
    assert describe("ungraded", "unclassified", None, [], {}, {}, TESTS, [failure("seed")], RuntimeError("lost")) == (
        "ungraded: unclassified (no step recorded why): RuntimeError: lost")


def test_a_failed_grade_that_raised_nothing_is_named_with_its_reason():
    grades = {"tests": {"verifier_status": "failed", "verifier_error_reasoning": "the test command timed out"}}
    assert describe("ungraded", "verifier_failed", "tests", [], {}, grades, TESTS, []) == (
        "ungraded: verifier_failed (the grader failed, so the agent wasn't scored) at step 'tests': the test command "
        "timed out")
    assert describe("ungraded", "infra_task_step", "judge", [], {}, {}, TESTS, []) == (
        "ungraded: infra_task_step (transient, or the run doesn't count; rerun it) at step 'judge'")


def test_a_run_of_a_task_no_step_grades_is_unscored():
    assert describe("ungraded", "none", None, [], {}, {}, TaskHeadline(None), []) == "unscored: no step grades this task"


def test_a_graded_run_an_agent_failure_shaped_says_so_and_lists_its_flags():
    line = describe("below_threshold", "agent_timeout", "solve", [{"step_id": "snapshot", "cause": "infra_task_step"}],
                    {"check": 0.0}, {}, TaskHeadline("check"),
                    [failure("snapshot"), failure("solve", "", "TimeoutError")])
    assert line == ("below threshold (check: 0); agent_timeout at step 'solve': TimeoutError: ; "
                    "flagged: snapshot (infra_task_step)")


def test_a_cancelled_run_is_cancelled():
    assert describe("cancelled", "cancelled", None, [], {"check": 1.0}, {}, TESTS, []) == "cancelled"


class _Grader(VerifierTaskStep):
    type = "result_line_grader"
    entity_refs = ()

    def __init__(self, id):
        super().__init__(id, None, verifier_id=id)

    async def verify(self, context):
        return Verification(score=1.0)


def test_a_stored_result_gives_the_line_and_its_colour():
    task = Task(id="t", version=1, steps=[_Grader("check")])
    instance = types.SimpleNamespace(
        result=[{"result": "below_threshold", "cause": "none", "cause_step": None, "flags": [], "scores": {"check": 0.5}}],
        context={"metadata": {"grades": {"check": rows(("greets", False))}, "failed_steps": []}})
    assert stored(task, instance) == ("below threshold (check: 0.5); failed: greets", "yellow")
    assert stored(task, types.SimpleNamespace(result=[], context=None)) is None
    unscored = types.SimpleNamespace(result=[{"result": "ungraded", "cause": "none"}], context={})
    assert stored(Task(id="t", version=1, steps=[]), unscored) == ("unscored: no step grades this task", "yellow")


def test_a_run_stands_by_its_result_and_without_one_by_whether_it_completed():
    def instance(result, cause="none"):
        return types.SimpleNamespace(result=[{"result": result, "cause": cause}])
    assert stood(instance("passed"), completed=False) and stood(instance("below_threshold"), completed=False)
    assert stood(instance("graded"), False) and stood(instance("ungraded", "none"), False)
    assert not stood(instance("ungraded", "task_error"), True) and not stood(instance("cancelled", "cancelled"), True)
    assert stood(types.SimpleNamespace(result=[]), True) and not stood(None, False)


def test_a_missed_criterion_is_named_by_its_text_where_its_row_has_it():
    grades = {"check": {"verifier_criteria": [{"id": "0", "criterion": "says goodbye", "passed": False}]}}
    assert describe("below_threshold", "none", None, [], {"check": 0.0}, grades, TaskHeadline("check"), []) == (
        "below threshold (check: 0); failed: says goodbye")


def test_the_line_names_the_cause_step_not_the_first_failure():
    verdict = {**failure("check", "not passing", "VerifierNotPassingError"), "cause": "verdict"}
    line = describe("ungraded", "infra_environment", "box", [], {}, {}, TaskHeadline("check"),
                    [verdict, failure("box", "no image", "ValueError")])
    assert line == "ungraded: infra_environment (the environment didn't deploy) at step 'box': ValueError: no image"


def test_a_task_that_names_several_headlines_is_asked_for_no_fix():
    several = Task(id="t", version=1, steps=[_Grader("rubric"), _Grader("tests")], headline_verifiers=["rubric", "tests"])
    unnamed = Task(id="t", version=1, steps=[_Grader("rubric"), _Grader("tests")])
    assert headline_of(several).fix is None and headline_of(unnamed).fix == "name its headline in headline_verifiers"
    assert describe("graded", "none", None, [], {"rubric": 0.5, "tests": 1.0}, {}, headline_of(several), []) == (
        "graded, no single headline (rubric: 0.5, tests: 1)")


def test_an_error_over_several_lines_reads_as_its_first_and_last():
    traceback = ("run_code 'seed': exited 1: Traceback (most recent call last):\n  File \"runner.py\", line 216, in <module>\n"
                 "    _result = run(_input)\nValueError: the setup script found no fixtures\n")
    line = describe("ungraded", "task_error", "seed", [], {}, {}, TESTS, [failure("seed", traceback, "RunCodeExecutionError")])
    assert line == ("ungraded: task_error (the task's own step failed; fix the task) at step 'seed': RunCodeExecutionError: "
                    "run_code 'seed': exited 1: … ValueError: the setup script found no fixtures")
    long = describe("ungraded", "task_error", "seed", [], {}, {}, TESTS, [failure("seed", "x" * 1000)])
    assert "\n" not in line and long.endswith("x…") and len(long) < 450


def test_each_ungraded_cause_says_what_it_asks_of_the_reader():
    for cause in ("infra_environment", "infra_agent_setup", "infra_model_provider", "infra_task_step", "task_error",
                  "verifier_failed", "unclassified"):
        assert describe("ungraded", cause, None, [], {}, {}, TESTS, []).startswith(f"ungraded: {cause} (")
    assert describe("below_threshold", "agent_error", "solve", [], {"check": 0.0}, {}, TaskHeadline("check"),
                    [failure("solve")]) == "below threshold (check: 0); agent_error at step 'solve': RuntimeError: boom"


def test_the_whole_error_is_kept_for_a_line_that_cut_it():
    long = "The env's services didn't start:\nitems exited (1):\n    ModuleNotFoundError: No module named 'psycopg'"
    assert full_error("env", [failure("env", "earlier", "RuntimeError"), failure("env", long)]) == long
    assert full_error("env", [failure("env", "one line")]) is None and full_error(None, [failure("env", long)]) is None


def test_a_result_stored_under_rules_0_reads_in_rules_0s_words():
    task = Task(id="t", version=1, steps=[_Grader("check")])
    failed = {"metadata": {"failed_steps": [{**failure("box", "no image", "ValueError"), "retried": True},
                                            failure("box", "no image\nat line 2", "ValueError")]}}

    def line(result, scores=None, context=None):
        entry = {"result_rules_version": 0, "result": result, "cause": None, "scores": scores or {}}
        return stored(task, types.SimpleNamespace(result=[entry], context=context or {}))

    assert line("passed", {"check": 1.0}) == ("passed (check: 1)", "green")
    assert line("below_threshold", {"check": 0.5, "other": 1.0}) == ("scored below 1 (check: 0.5, other: 1)", "yellow")
    assert line("graded") == ("unscored", "yellow")
    assert line("ungraded", context=failed) == ("failed at step 'box': ValueError: no image … at line 2", "red")
    assert line("ungraded") == ("failed", "red") and line("cancelled") == ("cancelled", "yellow")
    v0 = [{"result_rules_version": 0, "result": "passed", "cause": None, "scores": {"check": 1.0}}]
    assert shown(task, v0, {}) == {"text": "passed (check: 1)", "color": "green", "result": "passed", "score": 1.0}

