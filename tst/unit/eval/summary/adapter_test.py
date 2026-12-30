"""An eval instance's slots as the statistics read them (eval.summary.adapter.run_value)."""

import pytest

from agent_env.eval.headline import TaskGrades
from agent_env.eval.instance import EvalInstanceStatus, SlotState
from agent_env.eval.stats import GradeStatus, GradeValue, RunState
from agent_env.eval.summary.adapter import models_of, run_value
from agent_env.eval.summary.record import summarize
from tst.unit.eval.summary.helpers import agent_failure, decided, grade, graded, instance, result, slot

FINISHED, RUNNING = str(EvalInstanceStatus.FINISHED), str(EvalInstanceStatus.RUNNING)


def test_a_graded_slot_gives_its_grades_by_step_id_its_own_pass_its_replica_and_its_run():
    run = run_value(slot("t1", 3, 2, graded(0.75)), FINISHED, agent="pi",
                    ledger=[{"role": "solver", "model": "claude-opus-5-5"}, {"role": "judge", "model": "sonnet"}])
    assert (run.task_id, run.task_version, run.replica, run.run_id, run.state) == ("t1", 3, 2, "run-t1-2-1",
                                                                                   RunState.GRADED)
    assert run.grades == {"check": GradeValue(GradeStatus.GRADED, 0.75, False, 1.0)}
    assert run.passed is False and not run.agent_failed
    assert run.agent == "pi" and run.models == {"judge": "sonnet", "solver": "claude-opus-5-5"}


def test_the_runs_own_pass_is_its_result_under_rules_v1_on_and_none_otherwise():
    def passed(outcome, rules=1):
        return run_value(slot("t", 1, 1, (SlotState.GRADED, result(outcome, rules=rules))), FINISHED).passed

    assert (passed("passed"), passed("below_threshold"), passed("graded")) == (True, False, None)
    assert (passed("passed", rules=0), passed("passed", rules=2), passed("passed", rules=None)) == (None, True, None)


def test_a_grade_a_judge_skipped_or_failed_has_no_score_so_it_never_reads_as_a_graded_zero():
    grades = {"judge": grade(0.0, status="skipped", passed=False), "env": grade(None, status="failed"),
              "odd": grade(0.5, status="exploded")}
    run = run_value(slot("t", 1, 1, (SlotState.GRADED, result("below_threshold", grades=grades))), FINISHED)
    assert run.grades["judge"] == GradeValue(GradeStatus.SKIPPED, None, False, 1.0) and not run.agent_failed
    assert run.grades["env"].status is GradeStatus.FAILED and run.grades["env"].score is None
    assert run.grades["odd"].status is GradeStatus.FAILED and run.grades["odd"].score is None


@pytest.mark.parametrize("cause, failed", [("agent_error", True), ("agent_timeout", True), ("agent_stopped", True),
                                           ("none", False), (None, False)])
def test_an_agent_cause_marks_a_graded_run_agent_failed(cause, failed):
    run = run_value(slot("t", 1, 1, (SlotState.GRADED, result("below_threshold", cause=cause))), FINISHED)
    assert run.agent_failed is failed


def test_a_run_its_agent_failed_counts_zero_where_rules_v1_record_it_ungraded():
    """Rules v1 record a run whose agent failed and whose judge skipped, or never graded, as ungraded with the agent's
    cause; the statistics count it as 0 (Results D2), never leave it out."""
    skipped = decided({"check": grade(None, status="skipped", passed=False)}, agent_failure())
    never = decided(None, agent_failure(error="TimeoutError"))
    assert (skipped["result"], skipped["cause"], never["result"], never["cause"]) == (
        "ungraded", "agent_error", "ungraded", "agent_timeout")
    for stored in (skipped, never):
        run = run_value(slot("t", 1, 1, (SlotState.UNGRADED, stored)), FINISHED, grades=("check",))
        assert run.state is RunState.GRADED and run.agent_failed and run.passed is None
        assert run.grades["check"].status is GradeStatus.SKIPPED
    plan = [TaskGrades("a", 1, {"check": True}), TaskGrades("b", 1, {"check": True})]
    slots = [slot("a", 1, 1, (SlotState.UNGRADED, skipped)),
             slot("b", 1, 1, (SlotState.GRADED, decided({"check": grade(1.0)})))]
    headline = summarize(instance(k=1), slots, plan).to_dict()["stats"]["headline"]
    assert headline["mean"]["value"] == 0.5 and headline["counts"]["zero_after_agent_failure"] == 1


def test_a_failure_that_isnt_the_agents_leaves_the_run_ungraded_with_its_cause():
    failed = decided({"check": grade(None, status="failed")})
    run = run_value(slot("t", 1, 1, (SlotState.UNGRADED, failed)), FINISHED, grades=("check",))
    assert (run.state, run.cause) == (RunState.UNGRADED, "verifier_failed")


def test_how_a_slot_ended_maps_to_the_statistics_states_by_its_instances_status():
    def of(state, outcome=None, status=FINISHED, attempts=True):
        return run_value(slot("t", 1, 1, (state, outcome)) if attempts else slot("t", 1, 1), status)

    ungraded = of(SlotState.UNGRADED, result("ungraded", cause="infra_environment"))
    assert (ungraded.state, ungraded.cause) == (RunState.UNGRADED, "infra_environment")
    assert of(SlotState.UNGRADED, result("ungraded")).cause == "unclassified"
    assert (of(SlotState.INTERRUPTED).state, of(SlotState.INTERRUPTED).cause) == (RunState.UNGRADED, "interrupted")
    cancelled = of(SlotState.CANCELLED, result("cancelled", cause="cancelled"))
    assert (cancelled.state, cancelled.cause) == (RunState.NOT_RUN, "cancelled")
    assert of(None, status=RUNNING).state is RunState.PENDING
    assert of(None, attempts=False, status=RUNNING).state is RunState.PENDING
    for status, cause in (("stopped_budget", "budget"), ("cancelled", "cancelled"), ("interrupted", "interrupted"),
                          ("finished", "not_submitted")):
        planned = of(None, attempts=False, status=status)
        assert (planned.state, planned.cause) == (RunState.NOT_RUN, cause)
        running = of(None, status=status)
        assert (running.state, running.cause) == (RunState.UNGRADED, "interrupted")
    newer = of("quarantined", result("quarantined"))
    assert (newer.state, newer.cause) == (RunState.UNGRADED, "unclassified")


def test_only_the_last_attempt_counts_so_a_retried_infra_failure_counts_once():
    retried = slot("t", 1, 1, (SlotState.UNGRADED, result("ungraded", cause="infra_environment")), graded(1.0))
    run = run_value(retried, FINISHED)
    assert run.state is RunState.GRADED and run.run_id == "run-t-1-2"


def test_models_name_every_model_a_role_ran_on_as_the_usage_summary_splits_them():
    ledger = [{"role": "solver", "model": "b"}, {"role": "solver", "model": "a"},
              {"role": "user_simulator", "model": "u"}, {"role": "judge", "model": None,
                                                         "models": [{"model": "j1"}, {"model": "j2"}]},
              {"role": "solver", "model": "c", "models": [{"model": None}]}, {"role": "executor", "model": None}]
    assert models_of(ledger) == {"judge": "j1, j2", "solver": "a, b, c", "user simulator": "u"}
