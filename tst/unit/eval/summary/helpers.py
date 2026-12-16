"""Eval instances, slots and stored results as the summary's tests build them."""

from typing import Any, Optional

from agent_env.eval.instance import (
    Attempt,
    Driver,
    EvalInstance,
    EvalInstanceStatus,
    EvalSettings,
    EvalSource,
    RunnerDeclarations,
    Slot,
    SlotState,
    SourceKind,
)

CREATED = "2026-12-16T10:00:00+00:00"


def instance(status=EvalInstanceStatus.FINISHED, k=2, driver: Optional[Driver] = None, eval_id="evals/mail",
             eval_version=4, intent=None) -> EvalInstance:
    return EvalInstance(id=f"{eval_id}-abcd1234", source=EvalSource(SourceKind.EVAL, eval_id, eval_version),
                        settings=EvalSettings(k=k), runner=RunnerDeclarations("local"), created_at=CREATED,
                        status=status, driver=driver, intent_lock=intent)


def grade(score: Optional[float], status="graded", minimum=1.0, passed: Optional[bool] = None) -> dict[str, Any]:
    return {"score": score, "min_passing_score": minimum,
            "passed": passed if passed is not None else (score is not None and score >= minimum),
            "verifier_status": status, "verifier_type": "rubrics_verifier", "verifier_version": 1,
            "verifier_settings": {}}


def result(outcome="passed", cause=None, grades=None, rules=1, at="2026-12-16T10:05:00+00:00") -> dict[str, Any]:
    return {"result_rules_version": rules, "result": outcome, "cause": cause, "cause_step": None, "flags": [],
            "scores": {}, "grades": grades or {}, "at": at}


def slot(task="t1", version=1, replica=1, *attempts: tuple, eval_instance_id="evals/mail-abcd1234") -> Slot:
    """A slot whose attempts are (state, result) pairs, oldest first; a state None is still running."""
    return Slot(eval_instance_id, task, version, replica,
                attempts=[Attempt(f"run-{task}-{replica}-{n}", f"inst-{task}-{replica}-{n}", state, outcome)
                          for n, (state, outcome) in enumerate(attempts, 1)])


def graded(score: float, name="check", **kwargs) -> tuple:
    return SlotState.GRADED, result("passed" if score >= 1 else "below_threshold", grades={name: grade(score)},
                                    **kwargs)
