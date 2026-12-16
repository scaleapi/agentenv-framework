"""An eval instance's slots as the statistics read them (eval.summary.adapter.run_value)."""

import pytest

from agent_env.eval.instance import Driver, EvalInstanceStatus, SlotState
from agent_env.eval.stats import GradeStatus, GradeValue, RunState
from agent_env.eval.summary.adapter import models_of, run_value
from tst.unit.eval.summary.helpers import grade, graded, instance, result, slot


def test_a_graded_slot_gives_its_grades_by_step_id_its_own_pass_its_replica_and_its_run():
    run = run_value(slot("t1", 3, 2, graded(0.75)), instance(), agent="pi",
                    ledger=[{"role": "solver", "model": "claude-opus-5-5"}, {"role": "judge", "model": "sonnet"}])
    assert (run.task_id, run.task_version, run.replica, run.run_id, run.state) == ("t1", 3, 2, "run-t1-2-1",
                                                                                   RunState.GRADED)
    assert run.grades == {"check": GradeValue(GradeStatus.GRADED, 0.75, False, 1.0)}
    assert run.passed is False and not run.agent_failed and run.cause is None
    assert run.agent == "pi" and run.models == {"judge": "sonnet", "solver": "claude-opus-5-5"}


def test_the_runs_own_pass_is_its_result_under_rules_v1_and_none_otherwise():
    passed = run_value(slot("t", 1, 1, (SlotState.GRADED, result("passed"))), instance())
    several = run_value(slot("t", 1, 1, (SlotState.GRADED, result("graded"))), instance())
    v0 = run_value(slot("t", 1, 1, (SlotState.GRADED, result("passed", rules=0))), instance())
    assert (passed.passed, several.passed, v0.passed) == (True, None, None)


def test_a_grade_a_judge_skipped_or_failed_has_no_score_so_it_never_reads_as_a_graded_zero():
    grades = {"judge": grade(0.0, status="skipped", passed=False), "env": grade(None, status="failed"),
              "odd": grade(0.5, status="exploded")}
    run = run_value(slot("t", 1, 1, (SlotState.GRADED, result("below_threshold", grades=grades))), instance())
    assert run.grades["judge"] == GradeValue(GradeStatus.SKIPPED, None, False, 1.0)
    assert run.grades["env"].status is GradeStatus.FAILED and run.grades["env"].score is None
    assert run.grades["odd"].status is GradeStatus.FAILED and run.grades["odd"].score is None


@pytest.mark.parametrize("cause, failed", [("agent_error", True), ("agent_timeout", True), ("agent_stopped", True),
                                           ("verdict", False), (None, False)])
def test_an_agent_cause_marks_the_run_agent_failed_so_a_skipped_grade_counts_zero(cause, failed):
    run = run_value(slot("t", 1, 1, (SlotState.GRADED, result("below_threshold", cause=cause))), instance())
    assert run.agent_failed is failed


def test_how_a_slot_ended_maps_to_the_statistics_states_with_its_cause():
    def of(state, outcome=None, status=EvalInstanceStatus.FINISHED, attempts=True):
        made = slot("t", 1, 1, (state, outcome)) if attempts else slot("t", 1, 1)
        return run_value(made, instance(status=status))

    ungraded = of(SlotState.UNGRADED, result("ungraded", cause="infra_environment"))
    assert (ungraded.state, ungraded.cause) == (RunState.UNGRADED, "infra_environment")
    assert (of(SlotState.UNGRADED, result("ungraded")).cause) == "unclassified"
    interrupted = of(SlotState.INTERRUPTED)
    assert (interrupted.state, interrupted.cause) == (RunState.UNGRADED, "interrupted")
    cancelled = of(SlotState.CANCELLED, result("cancelled", cause="cancelled"))
    assert (cancelled.state, cancelled.cause) == (RunState.NOT_RUN, "cancelled")
    assert of(None, status=EvalInstanceStatus.RUNNING).state is RunState.PENDING
    assert of(None, attempts=False, status=EvalInstanceStatus.RUNNING).state is RunState.PENDING
    budget = of(None, attempts=False, status=EvalInstanceStatus.STOPPED_BUDGET)
    assert (budget.state, budget.cause) == (RunState.NOT_RUN, "budget")
    stopped = of(None, attempts=False, status=EvalInstanceStatus.INTERRUPTED)
    assert (stopped.state, stopped.cause) == (RunState.NOT_RUN, "interrupted")
    newer = of("quarantined", result("quarantined"))
    assert (newer.state, newer.cause) == (RunState.UNGRADED, "unclassified")


def test_only_the_last_attempt_counts_so_a_retried_infra_failure_counts_once():
    retried = slot("t", 1, 1, (SlotState.UNGRADED, result("ungraded", cause="infra_environment")), graded(1.0))
    run = run_value(retried, instance())
    assert run.state is RunState.GRADED and run.run_id == "run-t-1-2" and run.cause is None


def test_a_running_slot_of_an_instance_a_driver_holds_is_pending():
    held = instance(status=EvalInstanceStatus.RUNNING, driver=Driver("me", "2026-12-16T10:00:00+00:00"))
    assert run_value(slot("t", 1, 1, (None, None)), held).state is RunState.PENDING


def test_models_name_every_model_a_role_ran_on_per_model_rows_included():
    ledger = [{"role": "solver", "model": "b"}, {"role": "solver", "model": "a"},
              {"role": "user_simulator", "model": "u"}, {"role": "judge", "model": None,
                                                         "models": [{"model": "j1"}, {"model": "j2"}]},
              {"role": "executor", "model": None}]
    assert models_of(ledger) == {"judge": "j1, j2", "solver": "a, b", "user simulator": "u"}
