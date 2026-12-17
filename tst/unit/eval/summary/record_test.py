"""An eval instance's summary (eval.summary.record): R5's stats block over its slots, its slot counts, rules, who
ran, wall time and spend, and the compact view an instance stores."""

import json
import random
from datetime import datetime, timezone

import jsonschema
import pytest

from agent_env.cli.eval.summary_output import render_summary
from agent_env.eval.headline import TaskGrades
from agent_env.eval.instance import EvalInstanceStatus, SlotState
from agent_env.eval.stats_block.block import SCHEMA, StatsOptions
from agent_env.eval.summary.record import FULL, STORED, summarize
from agent_env.task.usage.summary import summarize as summarize_usage
from tst.unit.eval.summary.helpers import grade, graded, instance, result, slot

NOW = datetime(2026, 12, 16, 11, 0, tzinfo=timezone.utc)
VALIDATOR = jsonschema.Draft202012Validator(json.loads(SCHEMA.read_text()))
PLAN = [TaskGrades(f"t{i}", 1, {"check": True}) for i in range(4)] + [TaskGrades("never", 1, {"check": True})]


def usage(role, model, cost, attempt=1):
    return {"role": role, "model": model, "attempt": attempt, "input_tokens": 1000, "output_tokens": 100,
            "cost_usd": cost, "cost_source": "litellm@1.80.0", "partial": False}


def eval_slots():
    """Four tasks of two replicas: t0's first replica retried after an infra failure, t3's second ungraded, and a
    planned task that never ran."""
    slots = [slot("t0", 1, 1, (SlotState.UNGRADED, result("ungraded", cause="infra_environment",
                                                         at="2026-12-16T10:01:00+00:00")), graded(1.0)),
             slot("t0", 1, 2, graded(0.5)), slot("t1", 1, 1, graded(1.0)), slot("t1", 1, 2, graded(1.0)),
             slot("t2", 1, 1, graded(0.0, at="2026-12-16T10:09:30+00:00")), slot("t2", 1, 2, graded(0.25)),
             slot("t3", 1, 1, graded(0.75)),
             slot("t3", 1, 2, (SlotState.UNGRADED, result("ungraded", cause="verifier_failed"))),
             slot("never", 1, 1), slot("never", 1, 2)]
    ledgers = {attempt.instance_id: [usage("solver", "opus", 0.5, n), usage("judge", "sonnet", 0.1, n)]
               for s in slots for n, attempt in enumerate(s.attempts, 1)}
    return slots, ledgers


def test_the_stats_are_over_each_slots_last_attempt():
    """t0 scores 1.0 and 0.5 (its retried replica's ungraded first try left out), t1 1.0 and 1.0, t2 0.0 and 0.25,
    t3 0.75 (its second replica ungraded): a mean of per-task means 0.65625 and a pass rate 0.375, over 4 tasks."""
    slots, ledgers = eval_slots()
    record = summarize(instance(), slots, PLAN, agents={("t0", 1): "pi"}, ledgers=ledgers, now=NOW).to_dict()
    headline = record["stats"]["headline"]
    assert (headline["tasks"], headline["mean"]["value"], headline["pass_rate"]["value"]) == (4, 0.65625, 0.375)
    assert record["stats"]["runs"] == {"slots": 10, "graded": 7, "ungraded_by_cause": {"verifier_failed": 1},
                                       "not_run_by_reason": {"not_submitted": 2}, "pending": 0}
    assert record["stats"]["coverage"]["no_graded_run"] == [{"task_id": "never", "version": 1}]
    assert [(t["task_id"], t["graded"], t["passed"]) for t in record["stats"]["per_task"]] == [
        ("t0", 2, 1), ("t1", 2, 2), ("t2", 2, 0), ("t3", 1, 0)]


def test_the_counts_rules_wall_time_and_spend_cover_every_attempt_retried_ones_included():
    slots, ledgers = eval_slots()
    record = summarize(instance(), slots, PLAN, ledgers=ledgers, now=NOW).to_dict()
    assert record["slots"] == {"graded": 7, "planned": 2, "ungraded": 1}
    assert record["result_rules"] == {"1": 9}
    assert record["wall_time_s"] == 570.0
    everything = [entry for s in slots for attempt in s.attempts for entry in ledgers[attempt.instance_id]]
    assert record["usage"] == summarize_usage(everything).to_dict(attempts=False)
    assert record["usage"]["cost_usd"] == pytest.approx(9 * 0.6)
    assert summarize(instance(), [], [], now=NOW).to_dict()["usage"] is None
    unversioned = [slot("t0", 1, 1, (SlotState.GRADED, {**result("passed"), "result_rules_version": None}))]
    assert summarize(instance(k=1), unversioned, PLAN[:1], now=NOW).to_dict()["result_rules"] == {}


def test_a_summary_for_the_status_its_driver_releases_the_instance_with():
    """A driver summarizes as it releases the instance, before the status it releases it with is written."""
    running = instance(status=EvalInstanceStatus.RUNNING)
    slots = [slot("t0", 1, 1, graded(1.0)), slot("t0", 1, 2, (None, None)), slot("t1", 1, 1), slot("t1", 1, 2)]
    record = summarize(running, slots, PLAN[:2], status=EvalInstanceStatus.STOPPED_BUDGET, now=NOW).to_dict()
    assert record["status"] == "stopped_budget" and not record["stats"]["partial"]
    assert record["stats"]["runs"]["not_run_by_reason"] == {"budget": 2}
    assert record["stats"]["runs"]["ungraded_by_cause"] == {"interrupted": 1}


def test_the_stored_record_is_a_compact_view_and_the_full_one_validates():
    slots, ledgers = eval_slots()
    summary = summarize(instance(), slots, PLAN, ledgers=ledgers, now=NOW)
    full, stored = summary.to_dict(), summary.stored()
    assert (full["form"], stored["form"]) == (FULL, STORED) and "stats" not in stored
    VALIDATOR.validate(full["stats"])
    assert stored["headline"] == full["stats"]["headline"] and stored["runs"] == full["stats"]["runs"]
    assert stored["variance_split"] == full["stats"]["variance_split"] and stored["stats_version"] == 1
    assert stored["coverage"] == {"total_tasks": 5, "graded_tasks": 4, "headline_tasks": 5}
    assert {key: full[key] for key in full if key not in ("form", "stats")} == {
        key: stored[key] for key in full if key not in ("form", "stats")}
    assert json.loads(json.dumps(stored)) == stored


def test_a_view_built_with_a_show_time_override_is_never_stored():
    slots, _ = eval_slots()
    view = summarize(instance(), slots, PLAN, options=StatsOptions(min_passing_score=0.5, view=True), now=NOW)
    with pytest.raises(ValueError, match="a view, never an instance's record"):
        view.stored()


def test_the_stored_record_stays_bounded_however_many_tasks_and_grade_names_the_eval_has():
    """An instance document must stay well under DynamoDB's 400 KB item, even when every task names its own grade."""
    plan = [TaskGrades(f"task-number-{i:05d}", 1, {f"verify-{i:05d}": True}) for i in range(2000)]
    slots = [slot(task.task_id, 1, 1, graded(0.25 * (i % 5), name=f"verify-{i:05d}")) for i, task in enumerate(plan)]
    summary = summarize(instance(k=1), slots, plan, now=NOW)
    full, stored = json.dumps(summary.to_dict()), json.dumps(summary.stored())
    assert len(full) > 1_000_000 and len(stored) < 10_000


def test_rebuilding_from_the_slots_in_any_order_gives_the_stored_record():
    slots, ledgers = eval_slots()
    stored = summarize(instance(), slots, PLAN, ledgers=ledgers, now=NOW).stored()
    rng = random.Random(5953)
    for _ in range(20):
        shuffled = rng.sample(slots, len(slots))
        assert summarize(instance(), shuffled, rng.sample(PLAN, len(PLAN)), ledgers=ledgers, now=NOW).stored() == stored


def test_no_headline_unless_every_task_has_one():
    plan = [TaskGrades("a", 1, {"check": True}), TaskGrades("b", 1, {"check": True, "style": True})]
    slots = [slot("a", 1, 1, graded(1.0)),
             slot("b", 1, 1, (SlotState.GRADED, result("graded", grades={"check": grade(1.0), "style": grade(0.5)})))]
    record = summarize(instance(k=1), slots, plan, now=NOW).to_dict()
    headline = record["stats"]["headline"]
    assert not headline["single"] and headline["mean"] is None and record["stats"]["coverage"]["headline_tasks"] == 1
    assert [row["grade"] for row in record["stats"]["grades"]] == ["check", "style"]


def test_settings_reach_the_stats_block():
    slots, _ = eval_slots()
    record = summarize(instance(), slots, PLAN, options=StatsOptions(min_passing_score=0.5), now=NOW).to_dict()
    assert record["stats"]["settings"]["min_passing_score"] == 0.5 and not record["stats"]["view"]
    assert record["stats"]["headline"]["pass_rate"]["value"] == 0.75


def test_a_summary_taken_mid_run_is_partial():
    running = instance(status=EvalInstanceStatus.RUNNING)
    slots = [slot("t0", 1, 1, graded(1.0)), slot("t0", 1, 2, (None, None)), slot("t1", 1, 1), slot("t1", 1, 2)]
    record = summarize(running, slots, PLAN[:2], now=NOW).to_dict()
    assert record["stats"]["partial"] and record["stats"]["runs"]["pending"] == 3
    assert record["slots"] == {"graded": 1, "planned": 2, "running": 1} and record["status"] == "running"


def test_who_ran_is_named_with_or_without_a_headline_by_the_stats_blocks_role_names():
    """The breakdowns follow the headline, so a multi-reward eval has none; the summary names who ran itself."""
    plan = [TaskGrades("a", 1, {"check": True, "style": True}), TaskGrades("b", 1, {"check": True, "style": True})]
    both = {"check": grade(1.0), "style": grade(0.5)}
    slots = [slot("a", 1, 1, (SlotState.GRADED, result("graded", grades=both))),
             slot("b", 1, 1, (SlotState.GRADED, result("graded", grades=both)))]
    ledgers = {"inst-a-1-1": [usage("solver", "opus", 0.1), usage("judge", "sonnet", 0.01),
                              usage("user_simulator", "haiku", 0.01)],
               "inst-b-1-1": [usage("solver", "gpt", 0.1)]}
    record = summarize(instance(k=1), slots, plan, agents={("a", 1): "pi", ("b", 1): "codex"}, ledgers=ledgers,
                       now=NOW).to_dict()
    assert not record["stats"]["headline"]["single"] and record["stats"]["breakdowns"]["agent"] == []
    assert record["ran"] == {"agents": ["codex", "pi"], "models": {"judge": ["sonnet"], "solver": ["gpt", "opus"],
                                                                   "user_simulator": ["haiku"]}}
    assert render_summary(instance(k=1), record)[1] == (
        "agent codex, pi on gpt, opus · judge sonnet · stats v1, tasks independent · result rules 1")


def test_who_ran_names_only_the_agents_of_slots_that_started():
    slots = [slot("t0", 1, 1, graded(1.0)), slot("t1", 1, 1)]
    record = summarize(instance(k=1, status=EvalInstanceStatus.STOPPED_BUDGET), slots, PLAN[:2],
                       agents={("t0", 1): "pi", ("t1", 1): "codex"}, now=NOW).to_dict()
    assert record["ran"]["agents"] == ["pi"] and record["stats"]["runs"]["not_run_by_reason"] == {"budget": 1}
