"""An eval's stats block (eval.block.stats_block), its schema and its text (eval.render.render_stats)."""
import dataclasses
import json
import math
import os
import random
import subprocess
import sys

import jsonschema
import pytest

from agent_env.eval import block as block_module
from agent_env.eval import stats as stats_module
from agent_env.eval.block import (
    DECIMALS,
    PER_TASK,
    SCHEMA,
    STATS_LABEL,
    StatsOptions,
    is_current,
    stats_block,
)
from agent_env.eval.headline import TaskGrades
from agent_env.eval.render import render_stats
from agent_env.eval.stats import (
    STATS_VERSION,
    GradeStatus,
    GradeValue,
    NoSplit,
    NoSplitReason,
    RunState,
    RunValue,
    SplitOf,
    per_task_values,
)
from agent_env.utils.canonical import canonical_json
from tst.unit.eval.golden.fixtures import NAMES, block_path, load, text_path

VALIDATOR = jsonschema.Draft202012Validator(json.loads(SCHEMA.read_text()))


def graded(score, minimum=1.0):
    return GradeValue(GradeStatus.GRADED, score, score >= minimum, minimum)


def runs_of(task, *scores, grade="check", minimum=1.0):
    return [RunValue(task.task_id, task.task_version, RunState.GRADED, {grade: graded(score, minimum)})
            for score in scores]


@pytest.mark.parametrize("name", NAMES)
def test_each_golden_block_is_its_inputs_block_valid_against_the_schema_and_rendered_as_its_text(name):
    block = stats_block(*load(name))
    golden = json.loads(block_path(name).read_text())
    assert block.to_dict() == golden
    assert block.to_json() == canonical_json(golden)
    VALIDATOR.validate(golden)
    assert render_stats(golden) == text_path(name).read_text().splitlines()


def test_instance_a_is_shaped_like_the_design_example():
    record = stats_block(*load("instance_a")).to_dict()
    assert record["runs"] == {"slots": 150, "graded": 144, "ungraded_by_cause": {"task_error": 1, "verifier_failed": 3},
                              "not_run_by_reason": {"budget": 2}, "pending": 0}
    coverage = record["coverage"]
    assert (coverage["graded_tasks"], coverage["total_tasks"], coverage["headline_tasks"]) == (49, 50, 50)
    assert len(coverage["no_graded_run"]) == 1 and record["headline"]["tasks"] == 49
    assert record["headline"]["grade"] == "resolved" and record["headline"]["single"]
    assert [row["grade"] for row in record["grades"]] == ["resolved", "user-check"]


def test_the_same_runs_in_any_order_give_the_same_bytes():
    runs, plan, options = load("instance_a")
    first = stats_block(runs, plan, options).to_json()
    assert stats_block(runs, plan, options).to_json() == first
    rng = random.Random(6003)
    for _ in range(50):
        shuffled = list(runs)
        rng.shuffle(shuffled)
        assert stats_block(shuffled, list(reversed(plan)), options).to_json() == first



def test_processes_with_different_string_hashing_give_the_same_bytes():
    """A stored block is rebuilt in another process, where sets of task ids iterate in another order."""
    script = ("import sys\nfrom agent_env.eval.block import stats_block\n"
              "from tst.unit.eval.golden.fixtures import NAMES, load\n"
              "sys.stdout.buffer.write(b'\\n'.join(stats_block(*load(name)).to_json() for name in NAMES))\n")
    outputs = {subprocess.run([sys.executable, "-c", script], check=True, capture_output=True,
                              env={**os.environ, "PYTHONHASHSEED": seed}).stdout for seed in ("1", "2", "3")}
    assert outputs == {b"\n".join(canonical_json(json.loads(block_path(name).read_text())) for name in NAMES)}



@pytest.mark.parametrize("name", NAMES)
def test_a_t_quantile_a_bit_off_as_another_platforms_libm_gives_it_writes_the_same_bytes(name, monkeypatch):
    """Linux's and macOS's libm round the t quantile's lgamma, log and exp differently in the last bit; the record's
    floats are rounded to DECIMALS places so that a block rebuilt on either gives the same bytes."""
    runs, plan, options = load(name)
    here = stats_block(runs, plan, options).to_json()
    quantile = stats_module.t_quantile
    for direction in (math.inf, -math.inf):
        monkeypatch.setattr(stats_module, "t_quantile", lambda p, df: math.nextafter(quantile(p, df), direction))
        assert stats_block(runs, plan, options).to_json() == here
    floats = [x for x in _numbers(json.loads(here)) if isinstance(x, float)]
    assert floats and all(x == round(x, DECIMALS) for x in floats)


def _numbers(node):
    if isinstance(node, dict):
        for value in node.values():
            yield from _numbers(value)
    elif isinstance(node, list):
        for value in node:
            yield from _numbers(value)
    elif not isinstance(node, (bool, str)) and node is not None:
        yield node

@pytest.mark.parametrize("name", NAMES)
def test_every_row_has_pass_at_k_and_pass_hat_k_at_every_k_from_one_to_the_most_values_a_task_has(name):
    runs, plan, options = load(name)
    block = stats_block(runs, plan, options)
    rows = [block.headline.row, *block.grades] if block.headline.single else list(block.grades)
    for row in rows:
        most = max((task.graded for task in block.per_task), default=0) if row is block.headline.row else max(
            (task.n for task in per_task_values(runs, row.grade).tasks), default=0)
        assert [r.k for r in row.pass_curve] == list(range(1, most + 1)) and most >= 1
        record = block.to_dict()
        entries = record["headline"] if row is block.headline.row else record["grades"][block.grades.index(row)]
        assert set(entries["pass_at_k"]) == set(entries["pass_hat_k"]) == {str(k) for k in range(1, most + 1)}


def test_an_estimate_with_no_graded_task_is_null_never_zero():
    plan = [TaskGrades(f"t{i}", 1, {"check": True}) for i in range(3)]
    runs = [RunValue(task.task_id, 1, RunState.UNGRADED, cause="verifier_failed") for task in plan]
    record = stats_block(runs, plan).to_dict()
    VALIDATOR.validate(record)
    for row in (record["headline"], record["grades"][0]):
        assert (row["mean"], row["pass_rate"], row["pass_at_k"], row["pass_hat_k"], row["tasks"]) == (
            None, None, {}, {}, 0)
        assert row["min_passing_score"] is None
    assert record["per_task"] == [] and record["coverage"]["graded_tasks"] == 0
    assert record["variance_split"]["mean"] == {"of": "mean", "reason": "too_few_tasks", "tasks": 0}
    assert render_stats(record)[0] == "Headline: check, no graded value yet"


def test_settings_carry_no_view_flag_and_a_show_time_override_does():
    plan = [TaskGrades("t", 1, {"check": True, "style": True}, ("check",))]
    runs = runs_of(plan[0], 0.6, 0.9)
    stored = stats_block(runs, plan, StatsOptions(grade="style", min_passing_score=0.5)).to_dict()
    assert stored["view"] is False and stored["settings"] == {"grade": "style", "min_passing_score": 0.5}
    assert stored["headline"]["picked"] and stored["headline"]["grade"] == "style"
    shown = stats_block(runs, plan, StatsOptions(min_passing_score=0.5, view=True)).to_dict()
    assert shown["view"] is True and shown["headline"]["min_passing_score"] == 0.5
    assert shown["headline"]["pass_rate"]["value"] == 1.0
    assert stats_block(runs, plan).to_dict()["headline"]["pass_rate"]["value"] == 0.0
    assert stats_block(runs, plan, StatsOptions(min_passing_score=1)).to_dict()["settings"]["min_passing_score"] == 1.0
    for threshold in (1e-15, 0.5000000000000004):
        record = stats_block(runs, plan, StatsOptions(min_passing_score=threshold)).to_dict()
        assert record["settings"]["min_passing_score"] == record["headline"]["min_passing_score"] == threshold
        VALIDATOR.validate(record)


def test_a_stats_version_bump_rebuilds_the_block_from_its_runs_alone(monkeypatch):
    """A stored v1 block isn't current under v2, and both versions rebuild it from the runs: v2 by its own rules and
    v1 byte for byte, as a missing summary is rebuilt under its stored version."""
    runs, plan, options = load("instance_a")
    stored = json.loads(block_path("instance_a").read_text())
    assert is_current(stored) and STATS_VERSION == 1
    v1 = block_module._BUILDERS[1]
    monkeypatch.setattr(block_module, "STATS_VERSION", 2)
    monkeypatch.setitem(block_module._BUILDERS, 2,
                        lambda *args: dataclasses.replace(v1(*args), stats_version=2))
    assert not is_current(stored)
    rebuilt = stats_block(runs, plan, options).to_dict()
    assert rebuilt["stats_version"] == 2 and {**rebuilt, "stats_version": 1} == stored
    assert stats_block(runs, plan, options, version=stored["stats_version"]).to_json() == canonical_json(stored)


def test_building_and_rendering_a_block_loads_no_judge_verifier_agent_or_environment_code():
    """No such call can happen when none of their modules is even imported."""
    script = (
        "import json, sys\n"
        "from agent_env.eval.block import stats_block\n"
        "from agent_env.eval.render import render_stats\n"
        "from tst.unit.eval.golden.fixtures import load\n"
        "render_stats(stats_block(*load('instance_a')).to_dict())\n"
        "print(json.dumps(sorted(sys.modules)))\n")
    loaded = json.loads(subprocess.run([sys.executable, "-c", script], check=True, capture_output=True,
                                       text=True).stdout)
    forbidden = ("agent_env.task", "agent_env.task_step", "agent_env.a2a_agent", "agent_env.config.model_call",
                 "agent_env.env", "agent_env.providers", "agent_env.verifiers", "litellm", "a2a", "mcp")
    assert [name for name in loaded if name.split(".")[0] in forbidden or name.startswith(
        tuple(f"{prefix}." for prefix in forbidden)) or name in forbidden] == []


def test_runs_outside_the_plan_an_unknown_version_and_a_threshold_out_of_range_are_refused():
    plan = [TaskGrades("t", 1, {"check": True})]
    with pytest.raises(ValueError, match="1 task\\(s\\) have runs but aren't in the plan: u v1"):
        stats_block(runs_of(TaskGrades("u", 1, {}), 1.0), plan)
    with pytest.raises(ValueError, match="no stats version 7; this agent-env builds versions \\[1\\]"):
        stats_block([], plan, version=7)
    multi = [TaskGrades("t", 1, {"check": True, "style": True})]
    for threshold in (0, 1.5):
        with pytest.raises(ValueError, match="min_passing_score must be above 0 and at most 1"):
            stats_block(runs_of(multi[0], 1.0), multi, StatsOptions(min_passing_score=threshold))


def test_differing_task_thresholds_read_per_task():
    plan = [TaskGrades("a", 1, {"check": True}), TaskGrades("b", 1, {"check": True})]
    runs = runs_of(plan[0], 0.9, 1.0) + runs_of(plan[1], 0.7, 0.8, minimum=0.75)
    record = stats_block(runs, plan).to_dict()
    assert record["headline"]["min_passing_score"] == PER_TASK
    assert render_stats(record)[0] == "Headline: check (min passing score per task), 2 tasks"


def test_a_picked_grade_leads_and_coverage_names_the_tasks_without_it():
    plan = [TaskGrades("a", 1, {"check": True, "style": True}, ("check",)), TaskGrades("b", 2, {"check": True})]
    runs = runs_of(plan[0], 0.5, 1.0, grade="style") + runs_of(plan[1], 1.0, 1.0)
    record = stats_block(runs, plan, StatsOptions(grade="style")).to_dict()
    assert record["headline"]["single"] and record["coverage"]["headline_tasks"] == 1
    assert record["coverage"]["without_headline"] == [{"task_id": "b", "version": 2,
                                                       "why": "has no grade named 'style'"}]
    lines = render_stats(record)
    assert lines[0] == "Headline: style, picked with --grade (min passing score 1.0), 1 task"
    assert "Coverage: 2 of 2 tasks graded; headline for 1 of 2 tasks" in lines
    assert lines[lines.index("Without a headline:") + 1] == "  b: has no grade named 'style'"


def test_pending_runs_mark_the_block_partial():
    plan = [TaskGrades("t", 1, {"check": True})]
    runs = runs_of(plan[0], 1.0) + [RunValue("t", 1, RunState.PENDING)]
    record = stats_block(runs, plan).to_dict()
    assert record["partial"] and record["runs"]["pending"] == 1
    assert "Runs: 2 slots · 1 graded · 1 pending, so these results are partial" in render_stats(record)
    assert not stats_block(runs[:1], plan).to_dict()["partial"]


def test_the_split_and_breakdowns_follow_the_headline():
    runs, plan, options = load("budget_stopped")
    block = stats_block(runs, plan, options)
    assert block.variance_split.mean == NoSplit(SplitOf.MEAN, NoSplitReason.TOO_FEW_TASKS, 10)
    assert [group.value for group in block.by_agent] == ["codex", "pi"]
    assert sum(group.tasks for group in block.by_agent) == 10
    assert [group.value for group in block.by_model["solver"]] == ["claude-opus-5-5"]
    assert [group.value for group in block.by_model["user_simulator"]] == [None]
    multi = stats_block(*load("multi_reward"))
    assert not multi.headline.single and multi.variance_split is None
    assert multi.per_task == () and multi.by_agent == () and multi.by_model["solver"] == ()


def test_every_interval_in_the_schema_is_its_bounds():
    schema = json.loads(SCHEMA.read_text())
    assert {"lo", "hi"} <= set(schema["$defs"]["estimate_fields"]["required"])

    def names(node):
        if isinstance(node, dict):
            for key, value in node.items():
                if key == "properties":
                    yield from value
                yield from names(value)
        elif isinstance(node, list):
            for item in node:
                yield from names(item)

    assert not [name for name in names(schema) if any(word in name for word in ("half", "width", "ci", "margin"))]


def test_the_schema_is_a_valid_2020_12_schema_beside_the_module_and_the_label_names_its_version():
    jsonschema.Draft202012Validator.check_schema(json.loads(SCHEMA.read_text()))
    assert SCHEMA.parent == block_module.SCHEMA.parent and SCHEMA.name == "stats_block_v1.schema.json"
    assert STATS_LABEL == "stats v1, tasks independent"


def test_the_text_shows_as_many_of_the_lowest_tasks_as_asked_and_none_for_zero():
    record = json.loads(block_path("budget_stopped").read_text())
    title = "Tasks, lowest first"
    assert not any(line.startswith(title) for line in render_stats(record, lowest=0))
    lines = render_stats(record, lowest=2)
    table = lines[next(i for i, line in enumerate(lines) if line.startswith(title)):]
    assert [line.split()[0] for line in table[1:]] == ["b-07", "b-02", "..."] and table[-1].endswith("(8 more)")
    assert render_stats(record, lowest=99)[-1].split()[0] == "b-10" and "more)" not in render_stats(record, lowest=99)[-1]
    with pytest.raises(ValueError, match="lowest must be 0 or more, got -1"):
        render_stats(record, lowest=-1)
