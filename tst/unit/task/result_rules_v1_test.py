"""Result rules 1: the task's headline decides the run's result, and the Grades design's causes say why."""
from typing import ClassVar

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from agent_env.eval.headline import TaskGrades, task_headline
from agent_env.task.result import Cause, Decision, RunResult, rules_v1
from agent_env.task_step.context import PromptResponse, TaskStepContext
from agent_env.task_step.task_step import TaskStep
from agent_env.task_step.task_steps.always_on_ends import ALWAYS_ON_KEY
from agent_env.task_step.task_steps.verifiers.aggregate_verifiers import AggregateVerifiersTaskStep
from agent_env.task_step.task_steps.verifiers.verifier import Verification, VerifierTaskStep

PASSED, BELOW, GRADED, UNGRADED = RunResult.PASSED, RunResult.BELOW_THRESHOLD, RunResult.GRADED, RunResult.UNGRADED


class _Grader(VerifierTaskStep):
    type: ClassVar[str] = "rules_v1_grader"
    entity_refs = ()

    def __init__(self, id, **kwargs):
        super().__init__(id, None, verifier_id=id, **kwargs)

    async def verify(self, context):
        return Verification(score=1.0)


class _RunCheck(_Grader):
    can_be_reward: ClassVar[bool] = False


class _Plain(TaskStep):
    type: ClassVar[str] = "rules_v1_plain"
    entity_refs = ()

    def __init__(self, id):
        super().__init__(id, None)

    async def execute(self, context):
        return context


def graded(score, passed=None, threshold=1.0):
    return {"verifier_status": "graded", "score": score, "passed": score >= threshold if passed is None else passed,
            "min_passing_score": threshold}


SKIPPED = {"verifier_status": "skipped", "score": None, "passed": False}
FAILED = {"verifier_status": "failed", "score": None, "passed": False}


def failure(step_id, step_type="rules_v1_plain", role="other", cause="unknown", error="boom", error_type="RuntimeError",
            fatal=True):
    return {"step_id": step_id, "step_type": step_type, "step_role": role, "cause": cause, "error": error,
            "error_type": error_type, "is_fatal": fatal}


def decide(steps, grades=None, failed=(), headlines=None, error=None, cancelled=False, **metadata):
    context = TaskStepContext()
    context.metadata.update(grades=grades or {}, failed_steps=list(failed), **metadata)
    return rules_v1(steps, context, error, cancelled, headlines)


def test_a_single_headline_passes_or_falls_below_by_its_own_threshold():
    assert decide([_Grader("check")], {"check": graded(1.0)}) == Decision(PASSED, Cause.NONE)
    assert decide([_Grader("check")], {"check": graded(0.85, threshold=0.8)}).result is PASSED
    assert decide([_Grader("check")], {"check": graded(0.5)}) == Decision(BELOW, Cause.NONE)


def test_the_named_headline_decides_and_the_other_grades_dont():
    steps = [_Grader("rubric"), _Grader("tests")]
    grades = {"rubric": graded(0.5), "tests": graded(1.0)}
    assert decide(steps, grades, headlines=["tests"]).result is PASSED
    assert decide(steps, grades, headlines=["rubric"]).result is BELOW


def test_a_run_check_never_decides_beside_the_one_grader():
    steps = [_Grader("grade"), _RunCheck("judge")]
    assert decide(steps, {"grade": graded(1.0), "judge": graded(0.0)}).result is PASSED


def test_a_task_with_no_single_headline_is_graded():
    steps = [_Grader("rubric"), _Grader("tests")]
    assert decide(steps, {"rubric": graded(0.5), "tests": graded(1.0)}) == Decision(GRADED, Cause.NONE)
    assert decide(steps, {"rubric": graded(0.5), "tests": graded(1.0)}, headlines=["rubric", "tests"]).result is GRADED


def test_a_failed_headline_is_verifier_failed_and_another_failed_grade_is_only_flagged():
    steps = [_Grader("rubric"), _Grader("tests")]
    headline_failed = decide(steps, {"rubric": graded(1.0), "tests": FAILED},
                             [failure("tests", role="grader", fatal=False)], headlines=["tests"])
    assert headline_failed == Decision(UNGRADED, Cause.VERIFIER_FAILED)
    other_failed = decide(steps, {"rubric": FAILED, "tests": graded(1.0)},
                          [failure("rubric", role="grader", fatal=False)], headlines=["tests"])
    assert other_failed == Decision(PASSED, Cause.NONE, ({"step": "rubric", "cause": "verifier_failed"},))


def test_with_no_single_headline_any_failed_grade_is_verifier_failed():
    steps = [_Grader("rubric"), _Grader("tests")]
    assert decide(steps, {"rubric": FAILED, "tests": graded(1.0)}).cause is Cause.VERIFIER_FAILED


def test_a_failed_source_or_gate_of_the_headline_aggregate_is_verifier_failed():
    blend = AggregateVerifiersTaskStep("blend", None, verifier_id="blend", sources=["rubric"], gates=["safety"],
                                       combine="weighted_mean")
    steps = [_Grader("rubric"), _Grader("safety"), _Grader("tests"), blend]
    grades = {"rubric": graded(1.0), "safety": FAILED, "tests": graded(1.0), "blend": graded(1.0)}
    assert decide(steps, grades, headlines=["blend"]).cause is Cause.VERIFIER_FAILED
    assert decide(steps, {**grades, "safety": graded(1.0), "tests": FAILED}, headlines=["blend"]).result is PASSED


@pytest.mark.parametrize("failed,cause", [
    (failure("env", step_type="deploy_env"), Cause.INFRA_ENVIRONMENT),
    (failure("box", step_type="deploy_sandbox"), Cause.INFRA_ENVIRONMENT),
    (failure("agent", step_type="deploy_agent"), Cause.INFRA_AGENT_SETUP),
    (failure("agent", step_type="install_agent"), Cause.INFRA_AGENT_SETUP),
    (failure("solve", role="agent", cause="key_budget"), Cause.INFRA_MODEL_PROVIDER),
    (failure("setup", cause="key_auth"), Cause.INFRA_AGENT_SETUP),
    (failure("solve", role="agent", error_type="TimeoutError", cause="transient"), Cause.AGENT_TIMEOUT),
    (failure("solve", role="agent", error="A2A task failed (error_type=agent_error)"), Cause.AGENT_ERROR),
    (failure("solve", role="agent", error_type="AgentTurnInfraError", cause="transient"), Cause.INFRA_MODEL_PROVIDER),
    (failure("solve", role="agent", error="user_sim_gate: the user simulator broke character"), Cause.TASK_ERROR),
    (failure("seed", cause="transient", error_type="ConnectionError"), Cause.INFRA_TASK_STEP),
    (failure("seed"), Cause.TASK_ERROR),
])
def test_a_failure_that_stopped_the_run_before_its_headline_says_why(failed, cause):
    assert decide([_Plain(failed["step_id"]), _Grader("check")], {}, [failed]) == Decision(UNGRADED, cause)


def test_an_agent_turn_the_agent_said_was_infra_is_the_model_providers():
    context_responses = [PromptResponse(prompt_id="p", response="", step_id="solve", error_type="infra_error")]
    decision = decide([_Plain("solve"), _Grader("check")], {}, [failure("solve", role="agent")],
                      prompt_responses=[])
    assert decision.cause is Cause.AGENT_ERROR
    context = TaskStepContext()
    context.metadata.update(grades={}, failed_steps=[failure("solve", role="agent")])
    context.prompt_responses = context_responses
    assert rules_v1([_Plain("solve"), _Grader("check")], context, None, False).cause is Cause.INFRA_MODEL_PROVIDER


def test_a_tolerated_agent_failure_is_the_cause_of_the_grade_it_left():
    decision = decide([_Plain("solve"), _Grader("check")], {"check": graded(0.0)},
                      [failure("solve", role="agent", fatal=False)])
    assert decision == Decision(BELOW, Cause.AGENT_ERROR)


def test_an_always_on_run_the_agents_failure_ended_is_graded_with_that_cause():
    record = {"solve": {"end_reason": "agent_turn_timeout"}}
    assert decide([_Grader("check")], {"check": graded(0.0)}, **{ALWAYS_ON_KEY: record}) == Decision(
        BELOW, Cause.AGENT_TIMEOUT)


def test_a_tolerated_infra_failure_of_the_environment_or_the_agents_model_leaves_the_run_ungraded():
    for failed, cause in ((failure("env", step_type="deploy_env", fatal=False), Cause.INFRA_ENVIRONMENT),
                          (failure("solve", role="agent", cause="key_budget", fatal=False), Cause.INFRA_MODEL_PROVIDER)):
        assert decide([_Plain(failed["step_id"]), _Grader("check")], {"check": graded(0.0)}, [failed]) == Decision(
            UNGRADED, cause)


def test_a_skipped_headline_is_ungraded_with_the_cause_that_made_it_skip():
    decision = decide([_Plain("solve"), _Grader("check")], {"check": SKIPPED},
                      [failure("solve", role="agent", error_type="AgentTurnInfraError", cause="transient")])
    assert decision == Decision(UNGRADED, Cause.INFRA_MODEL_PROVIDER)


def test_a_headline_that_writes_only_a_legacy_entry_passes_at_a_score_of_one():
    assert decide([_Grader("cua")], {}, verifications={"cua": {"score": 1.0}}).result is PASSED
    assert decide([_Grader("cua")], {}, verifications={"cua": {"score": 0.6}}).result is BELOW


def test_a_task_no_step_grades_is_ungraded_for_no_failure_and_a_silent_grader_is_unclassified():
    assert decide([_Plain("a")], {}) == Decision(UNGRADED, Cause.NONE)
    assert decide([_Grader("check")], {}) == Decision(UNGRADED, Cause.UNCLASSIFIED)


def test_a_run_that_raised_with_no_failed_step_is_unclassified():
    assert decide([_Grader("check")], {}, error=RuntimeError("boom")) == Decision(UNGRADED, Cause.UNCLASSIFIED)


def test_a_cancelled_run_is_cancelled_whatever_it_graded():
    assert decide([_Grader("check")], {"check": graded(1.0)}, cancelled=True) == Decision(
        RunResult.CANCELLED, Cause.CANCELLED)


def test_flags_list_every_failure_but_the_one_that_gave_the_cause():
    failed = [failure("seed", fatal=False), failure("solve", role="agent", fatal=False),
              failure("snapshot", cause="transient", fatal=False)]
    decision = decide([_Plain("seed"), _Plain("solve"), _Plain("snapshot"), _Grader("check")], {"check": graded(1.0)},
                      failed)
    assert decision == Decision(PASSED, Cause.AGENT_ERROR, ({"step": "seed", "cause": "task_error"},
                                                             {"step": "snapshot", "cause": "infra_task_step"}))


def test_a_retried_failure_is_no_failure():
    retried = {**failure("seed"), "retried": True}
    assert decide([_Plain("seed"), _Grader("check")], {"check": graded(1.0)}, [retried]) == Decision(PASSED, Cause.NONE)


names = st.sampled_from(["a", "b", "c"])
grade_values = st.one_of(st.builds(lambda s, p: graded(s, p), st.floats(0, 1), st.booleans()), st.just(SKIPPED),
                         st.just(FAILED))
failures = st.builds(lambda step, step_type, role, cause, fatal: failure(step, step_type, role, cause, fatal=fatal),
                     names, st.sampled_from(["rules_v1_plain", "deploy_env", "deploy_agent"]),
                     st.sampled_from(["other", "agent", "grader", "evidence"]),
                     st.sampled_from(["unknown", "transient", "key_budget", "key_auth"]), st.booleans())


@settings(max_examples=400, deadline=None)
@given(st.dictionaries(names, grade_values), st.lists(failures, max_size=4),
       st.one_of(st.none(), st.lists(names, min_size=1, max_size=2, unique=True)), st.booleans(), st.booleans())
def test_every_run_gets_one_result_a_cause_and_flags_that_never_repeat_the_cause(grades, failed, headlines, raised,
                                                                                   checks):
    steps = [(_RunCheck if checks and name == "c" else _Grader)(name) for name in ("a", "b", "c")]
    decision = decide(steps, grades, failed, headlines, error=RuntimeError("x") if raised else None)
    assert isinstance(decision.result, RunResult) and isinstance(decision.cause, Cause)
    assert len(decision.flags) <= len(failed) + 1
    headline = task_headline(TaskGrades.of_steps(steps, headlines)).grade
    status = (grades.get(headline) or {}).get("verifier_status")
    if decision.result in (PASSED, BELOW):
        assert status == "graded"
        assert decision.cause in (Cause.NONE, Cause.AGENT_ERROR, Cause.AGENT_TIMEOUT, Cause.AGENT_STOPPED)
    if headline and status == "failed":
        assert decision == Decision(UNGRADED, Cause.VERIFIER_FAILED, decision.flags)
    if decision.result is GRADED:
        assert headline is None


def test_a_grader_that_raises_on_its_own_failing_verdict_leaves_that_verdict_as_the_result():
    verdict = failure("check", role="grader", cause="verdict", error_type="VerifierNotPassingError")
    decision = decide([_Grader("check")], {"check": graded(0.4)}, [verdict], error=RuntimeError("not passing"))
    assert decision == Decision(BELOW, Cause.NONE)


def test_a_failed_source_of_one_of_several_named_headlines_is_verifier_failed():
    blend = AggregateVerifiersTaskStep("blend", None, verifier_id="blend", sources=["source"], combine="weighted_mean")
    steps = [_Grader("other"), _Grader("source"), blend]
    decision = decide(steps, {"other": graded(1.0), "source": FAILED}, [failure("source", role="grader")],
                      headlines=["other", "blend"])
    assert decision.cause is Cause.VERIFIER_FAILED
