"""An eval instance's summary (eval.summary.record): R5's stats block over its slots, its slot counts, rules, wall
time and spend, and the bounded record an instance stores."""

import json
import random
from datetime import datetime, timezone

import jsonschema
import pytest

from agent_env.cli.eval.summary_output import render_summary
from agent_env.eval.headline import TaskGrades
from agent_env.eval.instance import EvalInstanceStatus, SlotState
from agent_env.eval.stats_block.block import SCHEMA, StatsOptions, stats_block
from agent_env.eval.summary.adapter import run_value
from agent_env.eval.summary.record import LISTS_FROM_SLOTS, LISTS_HERE, summarize, without_lists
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
             slot("t3", 1, 1, graded(0.75)), slot("t3", 1, 2, (SlotState.UNGRADED, result("ungraded", cause="verdict"))),
             slot("never", 1, 1), slot("never", 1, 2)]
    ledgers = {attempt.instance_id: [usage("solver", "opus", 0.5, n), usage("judge", "sonnet", 0.1, n)]
               for s in slots for n, attempt in enumerate(s.attempts, 1)}
    return slots, ledgers


def test_the_stats_are_r5s_block_over_each_slots_last_attempt():
    slots, ledgers = eval_slots()
    done = instance(status=EvalInstanceStatus.FINISHED)
    summary = summarize(done, slots, PLAN, agents={("t0", 1): "pi"}, ledgers=ledgers, now=NOW)
    runs = [run_value(s, done, agent="pi" if s.task_id == "t0" else None, ledger=ledgers.get(s.attempts[-1].instance_id)
                      if s.attempts else None) for s in sorted(slots, key=lambda s: (s.task_id, s.replica))]
    assert summary.stats == stats_block(runs, PLAN)
    record = summary.to_dict()
    assert record["stats"]["runs"] == {"slots": 10, "graded": 7, "ungraded_by_cause": {"verdict": 1},
                                       "not_run_by_reason": {"finished": 2}, "pending": 0}
    assert record["stats"]["coverage"]["no_graded_run"] == [{"task_id": "never", "version": 1}]
    assert record["stats"]["headline"]["tasks"] == 4 and record["stats"]["headline"]["single"]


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


def test_the_stored_record_leaves_out_the_lists_that_grow_with_the_tasks_and_still_validates():
    slots, ledgers = eval_slots()
    summary = summarize(instance(), slots, PLAN, ledgers=ledgers, now=NOW)
    full, stored = summary.to_dict(), summary.stored()
    assert full["lists"] == LISTS_HERE and stored["lists"] == LISTS_FROM_SLOTS
    assert stored["stats"]["per_task"] == [] and full["stats"]["per_task"]
    assert stored["stats"]["coverage"]["no_graded_run"] == stored["stats"]["coverage"]["without_headline"] == []
    assert stored["stats"]["coverage"]["total_tasks"] == full["stats"]["coverage"]["total_tasks"] == 5
    assert {**stored, "stats": None, "lists": None} == {**full, "stats": None, "lists": None}
    VALIDATOR.validate(full["stats"])
    VALIDATOR.validate(stored["stats"])
    assert without_lists(full) == stored and json.loads(json.dumps(stored)) == stored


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


def test_the_stored_record_stays_bounded_however_many_tasks_the_eval_has():
    """An instance document must stay well under DynamoDB's 400 KB item: the stored record grows with grades, agents
    and models, never with tasks."""
    plan = [TaskGrades(f"task-number-{i:05d}", 1, {"check": True}) for i in range(5000)]
    slots = [slot(task.task_id, 1, 1, graded(0.25 * (i % 5))) for i, task in enumerate(plan)]
    summary = summarize(instance(k=1), slots, plan, now=NOW)
    full, stored = json.dumps(summary.to_dict()), json.dumps(summary.stored())
    assert len(full) > 400_000 > 20 * len(stored)


def test_who_ran_is_named_with_or_without_a_headline():
    """The breakdowns follow the headline, so a multi-reward eval has none; the summary names who ran itself."""
    plan = [TaskGrades("a", 1, {"check": True, "style": True}), TaskGrades("b", 1, {"check": True, "style": True})]
    both = {"check": grade(1.0), "style": grade(0.5)}
    slots = [slot("a", 1, 1, (SlotState.GRADED, result("graded", grades=both))),
             slot("b", 1, 1, (SlotState.GRADED, result("graded", grades=both)))]
    ledgers = {"inst-a-1-1": [usage("solver", "opus", 0.1), usage("judge", "sonnet", 0.01)],
               "inst-b-1-1": [usage("solver", "gpt", 0.1)]}
    record = summarize(instance(k=1), slots, plan, agents={("a", 1): "pi", ("b", 1): "codex"}, ledgers=ledgers,
                       now=NOW).to_dict()
    assert not record["stats"]["headline"]["single"] and record["stats"]["breakdowns"]["agent"] == []
    assert record["ran"] == {"agents": ["codex", "pi"], "models": {"judge": ["sonnet"], "solver": ["gpt", "opus"]}}
    assert render_summary(instance(k=1), record)[1] == (
        "agent codex, pi on gpt, opus · judge sonnet · stats v1, tasks independent · result rules 1")
