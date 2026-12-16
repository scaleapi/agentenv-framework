"""Running a bundle: which tasks run and at which versions, what each run keeps, what is refused before
any write, and what ``agent-env run`` prints and exits with."""

import asyncio
import json
import logging
import re

import pytest
from agentenv_protocol.a2a_agent import Usage
from click.testing import CliRunner

import agent_env.bundle.run as run_module
from agent_env.providers.sandbox_providers import host_images
from agent_env.artifact.artifacts.docker_image import DockerImageArtifact
from agent_env.artifact.artifacts.file import FileArtifact
from agent_env.artifact.store import get_artifact_store
from agent_env.bundle import BundleError, Outcome, TaskRun, dry_run_bundle, parse_bundle, prepare_bundle, run_bundle
from agent_env.bundle.preflight import Preflight
from agent_env.bundle.materialize import materialize
from agent_env.bundle.plan import plan_bundle
from agent_env.bundle.resolve import resolve_bundle
from agent_env.cli import cli
from agent_env.config.runtime import Config
from agent_env.entity.refs import EntityRef
from agent_env.store import Filter
from agent_env.store.routing import namespace_routing
from agent_env.a2a_agent.protocol import TerminalResponse
from agent_env.config.model import ModelRole
from agent_env.config.model_pricing import ModelPrice, PriceTable
from agent_env.task import Task
from agent_env.task_step.context import TaskStepContext
from agent_env.task_step.task_step import TaskStep
from agent_env.task_step import usage as usage_module
from agent_env.task_step.usage import StepUsage
from tst.unit.bundle._support import fake_plugins, layout, local_store, plan_of

ROOT = "@local/~/triage"
DRY_RUN = "Dry run: nothing is written or run.\n"


class _Scored(TaskStep):
    """Records ``score`` for its verifier after a moment, counting how many runs overlap."""

    type = "scored_run_test"
    entity_refs = ()
    active = 0
    peak = 0
    seen: list[TaskStepContext] = []

    def __init__(self, score=1.0, verifier_id=None, **base):
        super().__init__(**base)
        self.score, self.verifier_id = score, verifier_id

    @classmethod
    def from_dict(cls, data):
        return cls(**cls._base_from_dict(data), score=data.get("score"), verifier_id=data.get("verifier_id"))

    def to_dict(self):
        return {**super().to_dict(), "score": self.score, "verifier_id": self.verifier_id}

    async def execute(self, context):
        _Scored.seen.append(context)
        _Scored.active += 1
        _Scored.peak = max(_Scored.peak, _Scored.active)
        try:
            await asyncio.sleep(0.05)
        finally:
            _Scored.active -= 1
        if self.verifier_id is not None:
            context.metadata.setdefault("verifications", {})[self.verifier_id] = {"score": self.score}
        return context


class _Failing(_Scored):
    type = "failing_run_test"

    async def execute(self, context):
        raise RuntimeError("boom")


class _FailsAtLength(_Scored):
    type = "fails_at_length_run_test"

    async def execute(self, context):
        raise RuntimeError("The env's services didn't start:\nitems exited (1):\n    ModuleNotFoundError: No module named 'x'")


class _Cancelled(_Scored):
    type = "cancelled_run_test"

    async def execute(self, context):
        raise asyncio.CancelledError


class _Spends(_Scored):
    """Records a solver turn of 1,000 input and 10 output tokens on gpt-4.1-mini and a judge call of 500 and 20 on
    judge-1, as a prompt step and a judge record theirs."""

    type = "spends_run_test"

    async def execute(self, context):
        usage = StepUsage(context, self.id)
        usage.start(ModelRole.SOLVER, "gpt-4.1-mini", None)
        usage.turn(ModelRole.SOLVER, TerminalResponse(response_text="", usage=Usage(
            input_tokens=1000, output_tokens=10, input_includes_cache=True)))
        usage.call(ModelRole.JUDGE, Usage(input_tokens=500, output_tokens=20, input_includes_cache=True),
                   model="judge-1", endpoint_host=None)
        return context


class _ReadsCache(_Scored):
    """Records a solver turn of 1,000 input tokens, 600 of them read from the cache, on gpt-4.1-mini, whose price here
    gives no cache read rate."""

    type = "reads_cache_run_test"

    async def execute(self, context):
        usage = StepUsage(context, self.id)
        usage.start(ModelRole.SOLVER, "gpt-4.1-mini", None)
        usage.turn(ModelRole.SOLVER, TerminalResponse(response_text="", usage=Usage(
            input_tokens=1000, output_tokens=10, cache_read_tokens=600, input_includes_cache=True)))
        return context


class _RecordsModels(_Scored):
    """Records the models its solver, user simulator and judge ask for, as the real steps do."""

    type = "records_models_run_test"

    async def execute(self, context):
        overrides = context.metadata.get("user_overrides", {})
        context.record_model("solver", self.id, context.agent_model)
        context.record_model("user simulator", self.id, overrides.get("user_model"))
        context.record_model("judge", self.id, overrides.get("judge_model"))
        return context


class _SplitGrade(_Scored):
    """Records a grade whose judge took 3 samples and they split on one criterion, as a sampled rubrics judge does."""

    type = "split_grade_run_test"

    async def execute(self, context):
        samples = [{"score": 1.0, "passed": True}, {"score": 1.0, "passed": True}, {"score": 0.0, "passed": False}]
        context.metadata.setdefault("grades", {})[self.id] = {
            "verifier_status": "graded", "score": 1.0,
            "verifier_criteria": [{"id": "c1", "score": 1.0, "agreement": 1.0, "samples": [samples[0]] * 3},
                                  {"id": "c2", "score": 1.0, "agreement": 0.67, "samples": samples}]}
        return await super().execute(context)


class _NamesAgent(_Scored):
    """Names an agent, so the agent and its image are written, without deploying it."""

    type = "names_agent_run_test"
    entity_refs = (EntityRef.agent("a2a_agent_id"),)

    def __init__(self, a2a_agent_id=None, **base):
        super().__init__(**base)
        self.a2a_agent_id = a2a_agent_id

    @classmethod
    def from_dict(cls, data):
        return cls(**cls._base_from_dict(data), a2a_agent_id=data.get("a2a_agent_id"))

    def to_dict(self):
        return {**super().to_dict(), "a2a_agent_id": self.a2a_agent_id}


# The hint a run gives for the step types these tests register through configuration, as a config file would.
CONFIGURED = ("this bundle uses the step type 'scored_run_test' and the step type 'failing_run_test' (tasks/a.json: "
              "step 'check', and 3 more), which this machine's configuration registers; whoever runs it needs that "
              "configuration too")
CONFIGURED_WITH_AGENT = ("this bundle uses the step type 'scored_run_test', the step type 'names_agent_run_test' and "
                         "the step type 'failing_run_test' (tasks/a.json: step 'check', and 4 more), which this "
                         "machine's configuration registers; whoever runs it needs that configuration too")


def _scored(score):
    return json.dumps([{"id": "check", "type": "scored_run_test", "verifier_id": "v", "score": score}])


LAYOUT = {
    "tasks/a.json": _scored(1.0),
    "tasks/b.json": _scored(0.5),
    "tasks/c.json": json.dumps([{"id": "boom", "type": "failing_run_test"}]),
    "tasks/unnamed.json": _scored(1.0),
    "evals/full.toml": 'tasks = ["a", "c"]\n',
    "evals/smoke.toml": 'tasks = ["a", "b"]\n',
}


@pytest.fixture(autouse=True)
def registries(monkeypatch):
    steps = {**Config().task_step_registry(),
             **{cls.type: cls for cls in (_Scored, _Failing, _FailsAtLength, _Cancelled, _NamesAgent, _RecordsModels,
                                                         _Spends, _ReadsCache, _SplitGrade)}}
    monkeypatch.setattr(Config, "task_step_registry", lambda self: steps)
    fake_plugins(monkeypatch)  # no installed package ships these classes
    monkeypatch.setattr(_Scored, "seen", [])
    monkeypatch.setattr(_Scored, "peak", 0)


@pytest.fixture
def bundle_dir(tmp_path, monkeypatch, local_stores):
    monkeypatch.setenv("HOME", str(tmp_path))
    return layout(tmp_path / "triage", LAYOUT)


BUILT_AGENT = {
    "agents/solver/Dockerfile": "FROM scratch\n",
    "tasks/agent.json": json.dumps([{"id": "agent", "type": "names_agent_run_test", "a2a_agent_id": "solver"}]),
}


@pytest.fixture
def docker(monkeypatch):
    """Stands in for this machine's Docker: each build's tag is recorded, and Docker then holds it."""
    builds, held = [], {}

    def build(dockerfile, context, tag, *, platform, labels=None):
        builds.append(tag)
        held[tag] = (labels or {}).get(host_images.SOURCES_LABEL)

    monkeypatch.setattr(host_images, "build_image", build)
    monkeypatch.setattr(host_images, "_built_from", held.get)
    return builds


def _names(runs):
    return [run.entry.name for run in runs]


def test_every_eval_runs_its_tasks_once_and_the_tasks_no_eval_names_are_skipped(bundle_dir):
    result = run_bundle(bundle_dir)

    assert _names(result.runs) == ["a", "b", "c"]
    assert {eval_run.entry.name: _names(eval_run.runs) for eval_run in result.evals} == {
        "full": ["a", "c"], "smoke": ["a", "b"]}
    assert result.evals[0].runs[0] is result.evals[1].runs[0]
    assert len(_Scored.seen) == 2
    assert [result.path(entry) for entry in result.skipped] == ["tasks/unnamed.json"]


def test_each_run_keeps_its_outcome_scores_and_context_and_a_failure_doesnt_stop_the_others(bundle_dir):
    result = run_bundle(bundle_dir)
    a, b, c = result.runs

    assert [run.outcome for run in result.runs] == [Outcome.PASSED, Outcome.BELOW_THRESHOLD, Outcome.FAILED]
    assert result.failed
    assert (a.scores, b.scores, c.scores) == ({"check": 1.0}, {"check": 0.5}, {})
    assert isinstance(c.error, RuntimeError)
    assert [failure["step_id"] for failure in c.failed_steps] == ["boom"]
    assert c.instance_id.startswith(f"{ROOT}/c-")
    with namespace_routing():
        assert Task.get_instance(c.instance_id).status == "failed"
        assert Task.get_instance(a.instance_id).status == "completed"


def test_selected_tasks_and_evals_run_their_tasks_once_and_skip_nothing(bundle_dir):
    result = run_bundle(bundle_dir, tasks=["unnamed", "a"], evals=["smoke"])

    assert _names(result.runs) == ["a", "b", "unnamed"]
    assert _names(result.evals[0].runs) == ["a", "b"]
    assert result.skipped == ()
    assert not result.failed


def test_a_bundle_without_evals_runs_every_task(bundle_dir):
    for name in ("full", "smoke"):
        (bundle_dir / f"evals/{name}.toml").unlink()

    result = run_bundle(bundle_dir)

    assert _names(result.runs) == ["a", "b", "c", "unnamed"]
    assert (result.evals, result.skipped) == ((), ())


def test_each_task_runs_at_the_version_materializing_left(bundle_dir, monkeypatch):
    run_bundle(bundle_dir, evals=["smoke"])
    (bundle_dir / "tasks/a.json").write_text(_scored(0.0))
    write = run_module.materialize

    def and_then_another_version(plan, **hooks):
        done = write(plan, **hooks)
        Task.put(id=f"{ROOT}/a", steps=[_Failing(id="late", version=None)])
        return done

    monkeypatch.setattr(run_module, "materialize", and_then_another_version)
    result = run_bundle(bundle_dir, evals=["smoke"])

    assert [(run.entry.name, run.task.version, run.outcome) for run in result.runs] == [
        ("a", 2, Outcome.BELOW_THRESHOLD), ("b", 1, Outcome.BELOW_THRESHOLD)]
    assert result.evals[0].version == 1  # it names its tasks without a version, so it is reused


def test_at_most_four_tasks_run_at_once(bundle_dir):
    for index in range(7):
        (bundle_dir / f"tasks/t{index}.json").write_text(_scored(1.0))

    run_bundle(bundle_dir, tasks=[f"t{index}" for index in range(7)])

    assert _Scored.peak == 4


def test_the_model_and_sandbox_reach_each_run_and_one_invocation_shares_a_run_group(bundle_dir):
    run_bundle(bundle_dir, tasks=["a", "b"], model="m", sandbox="local")
    first = list(_Scored.seen)
    run_bundle(bundle_dir, tasks=["a"])

    assert [context.agent_model for context in first] == ["m", "m"]
    assert [context.metadata["user_overrides"] for context in first] == [
        {"env_sandbox": "local", "agent_sandbox": "local", "sandbox": "local"}] * 2
    assert [context.metadata["task_id"] for context in first] == [f"{ROOT}/a", f"{ROOT}/b"]
    assert first[0].metadata["run_group_id"] == first[1].metadata["run_group_id"]
    assert _Scored.seen[2].metadata["run_group_id"] != first[0].metadata["run_group_id"]
    assert "user_overrides" not in _Scored.seen[2].metadata


PLAYED = [
    {"id": "agent", "type": "deploy_agent", "agent_name": "policy", "a2a_agent_id": "nobody"},
    {"id": "play", "type": "prompt_agent", "agent_name": "policy", "prompt_id": "play", "prompt": "Add a crate."},
    {"id": "check", "type": "scored_run_test", "verifier_id": "v", "score": 1.0},
]


def test_preparing_for_a_caller_that_plays_the_agent_needs_only_that_agent_to_exist_no_more(bundle_dir):
    layout(bundle_dir, {"tasks/play.json": json.dumps(PLAYED)})
    helper = {"id": "helper", "type": "deploy_agent", "agent_name": "helper", "a2a_agent_id": "nobody-else"}

    with namespace_routing():
        with pytest.raises(BundleError, match="'nobody'"):
            prepare_bundle(bundle_dir, tasks=["play"])
        prepared = prepare_bundle(bundle_dir, tasks=["play"], played=True)
        layout(bundle_dir, {"tasks/play.json": json.dumps([*PLAYED, helper])})
        with pytest.raises(BundleError) as refused:
            prepare_bundle(bundle_dir, tasks=["play"], played=True)

    [(entry, task)] = prepared.tasks
    assert (entry.name, [step.type for step in task.steps]) == (
        "play", ["deploy_agent", "prompt_agent", "scored_run_test"])
    assert "'nobody-else'" in str(refused.value) and "'nobody'" not in str(refused.value)


def test_the_user_and_judge_models_reach_each_run_as_overrides_beside_the_sandbox(bundle_dir):
    run_bundle(bundle_dir, tasks=["a"], user_model="u", judge_model="j")
    run_bundle(bundle_dir, tasks=["a"], user_model="u", sandbox="local")

    assert [context.metadata["user_overrides"] for context in _Scored.seen] == [
        {"user_model": "u", "judge_model": "j"},
        {"env_sandbox": "local", "agent_sandbox": "local", "sandbox": "local", "user_model": "u"}]


def test_an_eval_naming_a_store_task_is_refused_before_anything_is_written(bundle_dir):
    with namespace_routing():
        Task.put(id="shared-task", steps=[_Scored(id="check", version=None)])
    layout(bundle_dir, {"evals/full.toml": 'tasks = ["a", { task = "shared-task", version = 1 }]\n',
                        "evals/other.toml": 'tasks = ["shared-task"]\n'})

    with pytest.raises(BundleError) as caught:
        run_bundle(bundle_dir)

    refused = "is a store task, and a bundle's evals run only the bundle's own tasks for now; run it on its own with"
    assert caught.value.problems == (
        f"evals/full.toml: tasks[1]: 'shared-task' {refused} agent-env task run --id shared-task --version 1",
        f"evals/other.toml: tasks[0]: 'shared-task' {refused} agent-env task run --id shared-task",
    )
    assert not local_store().path.exists()
    assert _Scored.seen == []


def test_an_eval_naming_another_bundles_task_is_refused_as_a_store_task(bundle_dir):
    run_bundle(layout(bundle_dir.parent / "other", {"tasks/shared.json": _scored(1.0)}))
    layout(bundle_dir, {"evals/other.toml": 'tasks = ["@local/~/other/shared"]\n'})

    with pytest.raises(BundleError) as caught:
        run_bundle(bundle_dir, evals=["other"])

    assert caught.value.problems == (
        "evals/other.toml: tasks[0]: '@local/~/other/shared' is a store task, and a bundle's evals run only the "
        "bundle's own tasks for now; run it on its own with agent-env task run --id '@local/~/other/shared'",
    )
    assert local_store().find_one("evals", Filter.of(id=f"{ROOT}/other")) is None


def test_an_eval_that_isnt_selected_isnt_refused(bundle_dir):
    with namespace_routing():
        Task.put(id="shared-task", steps=[_Scored(id="check", version=None)])
    layout(bundle_dir, {"evals/other.toml": 'tasks = ["shared-task"]\n'})

    assert _names(run_bundle(bundle_dir, evals=["smoke"]).runs) == ["a", "b"]


def test_progress_is_reported_and_a_progress_callback_that_raises_stops_without_failing_a_run(bundle_dir):
    lines = []
    run_bundle(bundle_dir, tasks=["a"], on_progress=lines.append)

    assert [re.sub(r"\d+\.\ds", "<t>", line) for line in lines] == [
        CONFIGURED,
        "tasks/a.json: v1 (new)",
        "[tasks/a.json] step 1/1 check (scored_run_test)",
        "[tasks/a.json] step 1/1 check done in <t>",
        "[tasks/a.json] passed in <t>",
    ]

    calls = []

    def broken(line):
        calls.append(line)
        raise BrokenPipeError

    assert run_bundle(bundle_dir, tasks=["a"], on_progress=broken).runs[0].outcome is Outcome.PASSED
    assert calls == [CONFIGURED]


def test_a_run_says_before_it_builds_an_image_and_names_the_image_apart_from_its_agent(bundle_dir, docker,
                                                                                      monkeypatch):
    """As it does for an image a deploy on this machine runs, which preflight names."""
    monkeypatch.setattr(run_module, "preflight_run", lambda plan, tasks, sandbox, played, solver_endpoint: Preflight(
        frozenset(), (), frozenset({f"{ROOT}/solver__agent_image"})))
    layout(bundle_dir, BUILT_AGENT)
    lines = []

    run_bundle(bundle_dir, tasks=["agent"], on_progress=lines.append)

    assert lines[:5] == [
        CONFIGURED_WITH_AGENT,
        "agents/solver (Dockerfile image): building with docker, which can take minutes",
        "agents/solver (Dockerfile image): v1 (new)",
        "agents/solver: v1 (new)",
        "tasks/agent.json: v1 (new)",
    ]
    assert len(docker) == 1


def test_a_cancelled_run_raises_rather_than_being_kept_as_a_failure(bundle_dir):
    (bundle_dir / "tasks/c.json").write_text(json.dumps([{"id": "stop", "type": "cancelled_run_test"}]))

    with pytest.raises(asyncio.CancelledError):
        run_bundle(bundle_dir, tasks=["a", "c"])


@pytest.mark.parametrize("metadata, outcome", [
    ({}, Outcome.FAILED),
    ({"verifications": {"v": {"score": 1}}}, Outcome.PASSED),
    ({"verifications": {"v": {"score": 0.9}}}, Outcome.BELOW_THRESHOLD),
    ({"verifications": {"v": {"score": "n/a"}}}, Outcome.FAILED),
    ({"verifications": {"v": {"score": 1}, "v-trajectory-mistakes": {"score": 0.4}}}, Outcome.PASSED),
    ({"verifications": {"v": {"score": 1}}, "failed_steps": [{"step_id": "check"}]}, Outcome.FAILED),
    ({"verifications": {"v": {"score": 1}}, "failed_steps": [{"step_id": "check", "retried": True}]}, Outcome.PASSED),
], ids=["grader-recorded-nothing", "passed", "below-threshold", "not-a-number", "only-the-headline-decides",
        "headline-step-failed", "retried-failure"])
def test_an_outcome_is_its_headlines_unless_a_failure_leaves_it_ungraded(bundle_dir, metadata, outcome):
    task = Task(id="t", version=1, steps=[_Scored(id="check", version=None, verifier_id="v")])
    entry = plan_of(bundle_dir).bundle.entries[0].entry

    assert TaskRun(entry, task, TaskStepContext(metadata=metadata), None, 0.0).outcome is outcome


def test_a_runs_outcome_reads_its_tasks_named_headline(bundle_dir):
    steps = [_Scored(id="check", version=None, verifier_id="v"), _Scored(id="other", version=None, verifier_id="w")]
    entry = plan_of(bundle_dir).bundle.entries[0].entry
    context = TaskStepContext(metadata={"verifications": {"v": {"score": 1}, "w": {"score": 0.2}}})

    named = Task(id="t", version=1, steps=steps, headline_verifiers=["check"])
    assert TaskRun(entry, named, context, None, 0.0).outcome is Outcome.PASSED
    assert TaskRun(entry, Task(id="t", version=1, steps=steps), context, None, 0.0).outcome is Outcome.GRADED
    assert Outcome.BELOW_ONE is Outcome.BELOW_THRESHOLD


@pytest.fixture
def quiet_logs():
    """pytest's live logging swaps its own stdout back in to print a record, so CliRunner loses whatever is
    echoed after the first one."""
    logging.disable(logging.CRITICAL)
    yield
    logging.disable(logging.NOTSET)


def test_a_score_is_labelled_by_its_step_or_else_by_its_key(bundle_dir):
    task = Task(id="t", version=1, steps=[_Scored(id="check", version=None, verifier_id="v")])
    entry = plan_of(bundle_dir).bundle.entries[0].entry
    context = TaskStepContext(metadata={"verifications": {"v": {"score": 1}, "v-trajectory-mistakes": {"score": 0.4}}})

    assert TaskRun(entry, task, context, None, 0.0).scores == {"check": 1.0, "v-trajectory-mistakes": 0.4}


def test_a_call_from_a_running_event_loop_is_refused_before_anything_is_written(bundle_dir):
    async def from_async_code():
        return run_bundle(bundle_dir)

    with pytest.raises(RuntimeError, match=r"await asyncio.to_thread\(run_bundle, root\)"):
        asyncio.run(from_async_code())

    assert not local_store().path.exists()


def test_an_unknown_sandbox_is_refused_before_anything_is_written(bundle_dir):
    with pytest.raises(ValueError, match="Unknown sandbox backend: 'nowhere'"):
        run_bundle(bundle_dir, sandbox="nowhere")

    assert not local_store().path.exists()


def _normalized(output):
    output = re.sub(r"\d+\.\ds", "<t>", output)
    return re.sub(rf"instance {re.escape(ROOT)}/(\w+)-\w+", r"instance \1-<id>", output)


def test_the_cli_prints_every_run_and_eval_and_exits_1_when_a_run_failed(bundle_dir, quiet_logs):
    result = CliRunner().invoke(cli, ["run", str(bundle_dir)])

    assert result.exit_code == 1, result.output
    summary = _normalized(result.output).split("\n\n", 1)[1]
    assert summary == (
        "Tasks:\n"
        "  tasks/a.json v1: passed (check: 1), <t>, instance a-<id>\n"
        "  tasks/b.json v1: below threshold (check: 0.5), <t>, instance b-<id>\n"
        "  tasks/c.json v1: ungraded: task_error (the task's own step failed; fix the task) at step 'boom': "
        "RuntimeError: boom, <t>, instance c-<id>\n"
        "Evals:\n"
        "  evals/full.toml v1: 1 of 2 passed, 1 failed\n"
        "  evals/smoke.toml v1: 1 of 2 passed\n"
        "tasks/unnamed.json isn't named by any eval, so it didn't run; run it with --task unnamed\n"
    )


def test_the_cli_prints_a_raised_runs_traceback_only_with_verbose(bundle_dir, quiet_logs):
    quiet = CliRunner().invoke(cli, ["run", str(bundle_dir)])
    verbose = CliRunner().invoke(cli, ["--verbose", "run", str(bundle_dir)])

    assert (quiet.exit_code, verbose.exit_code) == (1, 1)
    assert quiet.stderr == ""
    assert verbose.stderr.startswith("\ntasks/c.json raised:\nTraceback (most recent call last):")
    assert verbose.stderr.rstrip().endswith("RuntimeError: boom")
    assert _normalized(verbose.stdout).split("\n\n", 1)[1] == _normalized(quiet.stdout).split("\n\n", 1)[1]


def test_the_cli_runs_each_role_on_its_model_names_them_and_a_rerun_on_others_writes_nothing(bundle_dir, quiet_logs):
    layout(bundle_dir, {"tasks/models.json": json.dumps([{"id": "roles", "type": "records_models_run_test"}])})
    written = (bundle_dir / "tasks" / "models.json").read_text()

    first = CliRunner().invoke(cli, ["run", str(bundle_dir), "--task", "models", "--model", "m", "--user-model", "u",
                                     "--judge-model", "j"])
    second = CliRunner().invoke(cli, ["run", str(bundle_dir), "--task", "models", "--judge-model", "k"])

    assert first.exit_code == 0 and second.exit_code == 0, first.output + second.output
    assert "    models: solver m; user simulator u; judge j" in first.output.splitlines()
    assert "tasks/models.json: v1, unchanged" in second.output
    assert ("    models: solver the agent's default; user simulator the agent's default; judge k"
            in second.output.splitlines())
    assert (bundle_dir / "tasks" / "models.json").read_text() == written


def test_the_cli_names_the_criteria_a_sampled_judges_samples_split_on_in_a_grade_that_stood(bundle_dir, quiet_logs):
    layout(bundle_dir, {"tasks/split.json": json.dumps([{"id": "judge", "type": "split_grade_run_test"}])})

    result = CliRunner().invoke(cli, ["run", str(bundle_dir), "--task", "split"])

    assert result.exit_code == 0, result.output
    assert "    samples split: judge on c2 (2 of 3 pass)" in result.output.splitlines()


@pytest.fixture
def prices(monkeypatch):
    """gpt-4.1-mini at $0.40 and $1.60 per million input and output tokens, judge-1 at $3 and $15."""
    monkeypatch.setattr(usage_module, "configured_prices", lambda: PriceTable({
        "gpt-4.1-mini": ModelPrice(input=0.4, output=1.6), "judge-1": ModelPrice(input=3.0, output=15.0)},
        "litellm@test"))


def test_a_runs_usage_is_its_ledger_split_by_role_and_model(bundle_dir, prices):
    layout(bundle_dir, {"tasks/spends.json": json.dumps([{"id": "spend", "type": "spends_run_test"}])})

    (run,) = run_bundle(bundle_dir, tasks=["spends"]).runs

    assert {(entry["role"], entry["model"]) for entry in run.usage} == {
        ("solver", "gpt-4.1-mini"), ("judge", "judge-1")}
    summary = run.usage_summary
    assert [(share.role, share.model, share.input_tokens, share.output_tokens) for share in summary.shares] == [
        ("solver", "gpt-4.1-mini", 1000, 10), ("judge", "judge-1", 500, 20)]
    assert summary.cost_usd == pytest.approx(0.000416 + 0.0018) and not summary.lower_bound
    assert summary.sources == ("litellm@test",)


def test_a_usage_read_that_fails_leaves_the_run_and_its_result_without_a_cost(bundle_dir, prices, monkeypatch):
    layout(bundle_dir, {"tasks/spends.json": json.dumps([{"id": "spend", "type": "spends_run_test"}])})
    monkeypatch.setattr(run_module, "find_task_instance", lambda instance_id: (_ for _ in ()).throw(
        ConnectionError("store unreachable")))

    (run,) = run_bundle(bundle_dir, tasks=["spends"]).runs

    assert run.error is None and not run.cancelled and run.usage == () and run.usage_summary is None


def test_the_cli_prints_a_cost_priced_on_an_assumed_cache_rate_as_at_most(bundle_dir, prices, quiet_logs):
    layout(bundle_dir, {"tasks/cached.json": json.dumps([{"id": "read", "type": "reads_cache_run_test"}])})

    result = CliRunner().invoke(cli, ["run", str(bundle_dir), "--task", "cached"])

    assert result.exit_code == 0, result.output
    lines = result.output.splitlines()
    assert "    cost: at most $0.0004 (solver gpt-4.1-mini at most $0.0004, 1.0k in, 10 out)" in lines


def test_the_cli_prints_each_runs_cost_by_role_and_model_and_an_evals_total(bundle_dir, prices, quiet_logs):
    layout(bundle_dir, {"tasks/spends.json": json.dumps([{"id": "spend", "type": "spends_run_test"}]),
                        "evals/spending.toml": 'tasks = ["spends", "a"]\n'})

    result = CliRunner().invoke(cli, ["run", str(bundle_dir), "--eval", "spending"])

    assert result.exit_code == 0, result.output
    lines = result.output.splitlines()
    cost = ("cost: $0.0022 (solver gpt-4.1-mini $0.0004, 1.0k in, 10 out; judge judge-1 $0.0018, 500 in, 20 out)")
    assert f"    {cost}" in lines
    assert f"    {cost.replace('cost:', 'cost over 2 runs:')}" in lines
    assert lines[-1] == "Costs priced from LiteLLM's price map, litellm@test."


def test_the_cli_exits_0_when_no_run_failed_even_if_one_scored_below_1(bundle_dir, quiet_logs):
    result = CliRunner().invoke(cli, ["run", str(bundle_dir), "--eval", "smoke"])

    assert result.exit_code == 0, result.output
    assert "tasks/b.json v1: below threshold" in result.output


def test_the_cli_keeps_each_run_to_one_line_and_prints_an_error_it_cut_after_the_summary(bundle_dir, quiet_logs):
    (bundle_dir / "tasks/loud.json").write_text(json.dumps([{"id": "env", "type": "fails_at_length_run_test"}]))

    result = CliRunner().invoke(cli, ["run", str(bundle_dir), "--task", "loud"])

    line = next(line for line in result.output.splitlines() if line.startswith("  tasks/loud.json v1: "))
    assert ("ungraded: task_error (the task's own step failed; fix the task) at step 'env': RuntimeError: The env's "
            "services didn't start: … ModuleNotFoundError: No module named 'x'") in line
    assert result.output.endswith("tasks/loud.json at step 'env':\nThe env's services didn't start:\nitems exited (1):\n"
                                  "    ModuleNotFoundError: No module named 'x'\n"), result.output


def test_the_cli_prints_an_unknown_sandbox_as_one_line(bundle_dir, quiet_logs):
    result = CliRunner().invoke(cli, ["run", str(bundle_dir), "--sandbox", "nowhere"])

    assert result.exit_code == 1
    assert result.output.startswith("Error: Unknown sandbox backend: 'nowhere'")


def test_the_cli_prints_a_bundle_problem_as_the_answer_it_is(bundle_dir, quiet_logs):
    result = CliRunner().invoke(cli, ["run", str(bundle_dir), "--task", "nope"])

    assert result.exit_code == 1
    assert result.output.startswith("Error: --task 'nope': this bundle has no task with that name or id")


def _put_image(id):
    get_artifact_store().put_document(DockerImageArtifact(
        id=id, description=id, image_name="solver:v1", tar_gz_s3_url="file:///solver.tar.gz"))


def test_a_dry_run_selects_what_a_run_would_and_runs_nothing(bundle_dir):
    every = dry_run_bundle(bundle_dir)
    selected = dry_run_bundle(bundle_dir, tasks=["unnamed", "a"], evals=["smoke"])

    assert [entry.name for entry in every.runs] == ["a", "b", "c"]
    assert [every.path(entry) for entry in every.skipped] == ["tasks/unnamed.json"]
    assert ([entry.name for entry in selected.runs], selected.skipped) == (["a", "b", "unnamed"], ())
    assert _Scored.seen == []
    assert not local_store().path.exists()


def test_a_dry_run_refuses_what_a_run_refuses_before_anything_is_written(bundle_dir):
    with namespace_routing():
        Task.put(id="shared-task", steps=[_Scored(id="check", version=None)])
    layout(bundle_dir, {"evals/other.toml": 'tasks = ["shared-task"]\n'})

    with pytest.raises(BundleError, match="evals/other.toml: tasks\\[0\\]: 'shared-task' is a store task"):
        dry_run_bundle(bundle_dir)
    with pytest.raises(ValueError, match="Unknown sandbox backend: 'nowhere'"):
        dry_run_bundle(bundle_dir, evals=["smoke"], sandbox="nowhere")
    with pytest.raises(BundleError, match="--task 'nope': this bundle has no task with that name or id"):
        dry_run_bundle(bundle_dir, tasks=["nope"])
    assert not local_store().path.exists()


def test_the_cli_dry_run_prints_what_the_run_would_write_and_run_and_exits_0(bundle_dir, quiet_logs):
    with namespace_routing():
        FileArtifact.put_bytes("shared-notes", description="notes", filename="notes.txt", content=b"notes")
    layout(bundle_dir, {
        "artifacts/script/run.py": "print(1)\n",
        "artifacts/script/lib.py": "x = 1\n",
        "tasks/code.json": json.dumps([
            {"id": "code", "type": "run_code", "script_artifact_id": "script", "script_file": "run.py"},
            {"id": "notes", "type": "load_artifact", "sandbox_name": "box", "artifact_id": "shared-notes"},
        ]),
        "evals/smoke.toml": 'tasks = ["a", "b", "code"]\n',
    })

    result = CliRunner().invoke(cli, ["run", str(bundle_dir), "--dry-run"])

    assert result.exit_code == 0, result.output
    assert result.output == (
        DRY_RUN
        + f"{CONFIGURED}\n"
        "tasks/code.json: warning: no step grades this task, so a run has no score\n"
        "artifacts/script: v1 (new)\n"
        "tasks/a.json: v1 (new)\n"
        "tasks/b.json: v1 (new)\n"
        "tasks/c.json: v1 (new)\n"
        "tasks/code.json: v1 (new)\n"
        "evals/full.toml: v1 (new)\n"
        "evals/smoke.toml: v1 (new)\n"
        "\n"
        "Store refs:\n"
        "  artifact shared-notes v1, the latest\n"
        "Would run:\n"
        "  tasks/a.json v1\n"
        "  tasks/b.json v1\n"
        "  tasks/c.json v1\n"
        "  tasks/code.json v1\n"
        "Evals:\n"
        "  evals/full.toml v1: tasks/a.json, tasks/c.json\n"
        "  evals/smoke.toml v1: tasks/a.json, tasks/b.json, tasks/code.json\n"
        "tasks/unnamed.json isn't named by any eval, so it wouldn't run; run it with --task unnamed\n"
        "Not preflighted, since each reads what the run would write first:\n"
        "  tasks/code.json: step 'code' (run_code)\n"
        + DRY_RUN
    )
    assert not local_store().path.exists()
    assert _Scored.seen == []


def test_the_cli_dry_run_reads_another_bundles_entity_and_says_why_an_agent_pinning_it_would_be_rewritten(
        bundle_dir, quiet_logs):
    image = "@local/~/other/solver-image"
    layout(bundle_dir, {"agents/solver/agent.toml": f'image = "{image}"\n', "tasks/agent.json": json.dumps(
        [{"id": "agent", "type": "deploy_agent", "env_ids": [], "a2a_agent_id": "solver"}])})
    with namespace_routing():
        _put_image(image)
        materialize(plan_bundle(resolve_bundle(parse_bundle(bundle_dir)), tasks=["agent"]))
        _put_image(image)

    result = CliRunner().invoke(cli, ["run", str(bundle_dir), "--task", "agent", "--dry-run"])

    assert result.exit_code == 0, result.output
    assert result.output.startswith(
        DRY_RUN
        + f"{CONFIGURED}\n"
        "tasks/agent.json: warning: no step grades this task, so a run has no score\n"
        f"agents/solver: v2 (artifact {image} has a new version in the store (v1 → v2))\n"
        "tasks/agent.json: v1, unchanged\n"
        "\n"
        "Store refs:\n"
        f"  artifact {image} v2, the latest\n"
        "Would run:\n"
        "  tasks/agent.json v1\n"
    )


def test_the_cli_dry_run_lists_an_image_it_would_write_and_builds_nothing(bundle_dir, docker, quiet_logs):
    layout(bundle_dir, BUILT_AGENT)

    result = CliRunner().invoke(cli, ["run", str(bundle_dir), "--task", "agent", "--dry-run"])

    assert result.exit_code == 0, result.output
    assert result.output == (
        DRY_RUN
        + f"{CONFIGURED_WITH_AGENT}\n"
        "agents/solver (Dockerfile image): v1 (new)\n"
        "agents/solver: v1 (new)\n"
        "tasks/agent.json: v1 (new)\n"
        "\n"
        "Images:\n"
        "  agents/solver (Dockerfile image) v1: a build context, which each deploy builds where it runs, for its "
        "sandbox's platform\n"
        "Would run:\n"
        "  tasks/agent.json v1\n"
        + DRY_RUN
    )
    assert docker == []
    assert not local_store().path.exists()


def test_the_cli_dry_run_prints_a_problem_as_one_line_and_exits_1(bundle_dir, quiet_logs):
    result = CliRunner().invoke(cli, ["run", str(bundle_dir), "--task", "nope", "--dry-run"])

    assert result.exit_code == 1
    assert result.output.startswith(f"{DRY_RUN}Error: --task 'nope': this bundle has no task with that name or id")
    assert "Traceback" not in result.output


def test_the_cli_dry_run_accepts_keep_and_model_and_ignores_them(bundle_dir, quiet_logs):
    plain = CliRunner().invoke(cli, ["run", str(bundle_dir), "--eval", "smoke", "--dry-run"])
    ignoring = CliRunner().invoke(cli, ["run", str(bundle_dir), "--eval", "smoke", "--dry-run", "--keep", "--model", "m"])

    assert (plain.exit_code, ignoring.exit_code) == (0, 0)
    assert ignoring.output == plain.output
    assert _Scored.seen == []
