"""Each attempt of a run records, on its task instance and from the process that runs its steps, the code that ran it
(``runtimes``) and what it was asked to do and read (``run_locks``): written started, then finished however it ends, a
record per attempt, never a path, and never in the way of the run, the instance's other writes or its reads."""

import asyncio
import dataclasses
import json
import threading
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

import pytest

from agent_env.a2a_agent import A2AAgent
from agent_env.artifact import Artifact
from agent_env.config import get_config, reset_config
from agent_env.config.runtime import Config
from agent_env.entity.pins import recording
from agent_env.entity.refs import EntityRef
from agent_env.env.env import DeployedGatewayEnv, Env
from agent_env.eval.intent import content_hash
from agent_env.eval.lock import RoleModel
from agent_env.plugins import _provenance
from agent_env.plugins._requirements import installed
from agent_env.providers.sandbox_providers import sandbox_provider
from agent_env.providers.sandbox_providers.deployed import deployed_on, ran_image
from agent_env.providers.sandbox_providers.sandbox import ImageSource, RanImage
from agent_env.store.document_store import UpdateSpec, compare_and_swap
from agent_env.store.query import Filter
from agent_env.store.routing import namespace_routing
from agent_env.task import Task, record_writer, run_lock
from agent_env.task.result import RESULT_RULES_VERSION
from agent_env.task.run_records import (
    ImageRecord,
    InstalledPlugin,
    ReadRecord,
    RunIntent,
    RunLock,
    RunRuntime,
    SandboxRecord,
    Stage,
    VerifierRecord,
)
from agent_env.task.store import (
    TASK_INSTANCES_COLLECTION,
    TaskInstance,
    find_task_instance,
    get_task_instance_store,
)
from agent_env.task_step.context import DeployedAgent, DeployedSandbox, TaskStepContext, VerifierNotPassingError
from agent_env.task_step.task_step import RetryConfig, TaskStep
from agent_env.task_step.task_steps.verifiers.aggregate_verifiers import AggregateVerifiersTaskStep
from agent_env.task_step.task_steps.verifiers.verifier import Verification, VerifierTaskStep
from tst.util import entities

FRAMEWORK = installed("agentenv-framework")
SOURCE, DIGEST = "sha256:" + "a" * 64, "sha256:" + "b" * 64


class _Reads(TaskStep):
    """Reads its env, agent and artifact at their latest, as a deploy does; fails when ``fail``, or waits when ``hang``."""

    type = "run_lock_test_reads"
    entity_refs = (EntityRef.env("env_id"), EntityRef.agent("a2a_agent_id"), EntityRef.artifact("artifact_id"))
    started = None

    def __init__(self, *, env_id="office", a2a_agent_id="solver", artifact_id="data", fail=False, hang=False,
                 **kwargs):
        super().__init__(**kwargs)
        self.env_id, self.a2a_agent_id, self.artifact_id, self.fail, self.hang = (
            env_id, a2a_agent_id, artifact_id, fail, hang)

    @classmethod
    def from_dict(cls, data):
        return cls(**cls._base_from_dict(data))

    async def execute(self, context):
        await asyncio.to_thread(lambda: (Env.get(self.env_id), A2AAgent.get(self.a2a_agent_id),
                                         Artifact.get(self.artifact_id)))
        if self.hang:
            _Reads.started.set()
            await asyncio.Event().wait()
        if self.fail:
            raise RuntimeError("the step fails")
        return context


class _Flaky(TaskStep):
    """Fails ``fails`` times, then passes; a failure retries from ``retry_from``, itself by default, as a step whose
    ``retry_config`` names it does, or, without ``retries``, is the end of the run, or is tolerated by the task."""

    type = "run_lock_test_flaky"
    entity_refs = ()

    def __init__(self, *, fails=0, retry_from=None, retries=True, **kwargs):
        retry = RetryConfig(retry_from_step_id=retry_from or kwargs["id"]) if retries else None
        super().__init__(**kwargs, retry_config=retry)
        self.fails = fails

    @classmethod
    def from_dict(cls, data):
        return cls(**{k: v for k, v in cls._base_from_dict(data).items() if k != "retry_config"})

    async def execute(self, context):
        if self.fails:
            self.fails -= 1
            raise RuntimeError("the step fails this time")
        return context


class _Score(VerifierTaskStep):
    type = "run_lock_test_score"
    entity_refs = ()

    def __init__(self, *, threshold=0.5, note="", verdict=False, **kwargs):
        super().__init__(**kwargs)
        self.threshold, self.note, self.verdict = threshold, note, verdict

    def to_dict(self):
        return {**super().to_dict(), "threshold": self.threshold, "note": self.note}

    @classmethod
    def from_dict(cls, data):
        return cls(**cls._base_from_dict(data), threshold=data.get("threshold", 0.5), note=data.get("note", ""))

    async def verify(self, context):
        if self.verdict:
            return Verification(score=0.0, raise_after=VerifierNotPassingError(f"{self.id} didn't pass"))
        return Verification(score=1.0)


class _Deploys(TaskStep):
    """Keeps in the context what a run's deploy steps keep: an env whose gateway runs on one provider and a computer of
    it on another, an agent on a sandbox of its own and one installed into the env's, and a ``deploy_sandbox`` sandbox."""

    type = "run_lock_test_deploys"
    entity_refs = ()

    @classmethod
    def from_dict(cls, data):
        return cls(**cls._base_from_dict(data))

    async def execute(self, context):
        context.deployed_envs.append(DeployedGatewayEnv(
            env_id="office", env_version=1, gateway_url="https://gw.example", sandbox_id="gw", sandbox_type="local",
            sandbox_ids={"gateway_server": "gw", "modal_vm": {"desktop": "sb-desktop"}},
            environment_card_url="https://gw.example/card", mcp_url="https://gw.example/mcp"))
        context.deployed_agents += [DeployedAgent("solver", "http://solver", sandbox_id="sb-solver", sandbox_type="modal"),
                                    DeployedAgent("installed", "http://installed", sandbox_id="gw", sandbox_type="local")]
        context.deployed_sandboxes.append(DeployedSandbox("box", "sb-box", "vm", sandbox_type="local"))
        return context


class _DeploysABox(TaskStep):
    """Deploys a sandbox of its own each time it runs, as a ``deploy_sandbox`` step a retry runs again does."""

    type = "run_lock_test_deploys_a_box"
    entity_refs = ()
    deployed = 0

    @classmethod
    def from_dict(cls, data):
        return cls(**cls._base_from_dict(data))

    async def execute(self, context):
        _DeploysABox.deployed += 1
        context.deployed_sandboxes.append(DeployedSandbox("box", f"sb-box-{_DeploysABox.deployed}", "vm",
                                                          sandbox_type="local"))
        return context


class _JudgesWithAnAgentOfItsOwn(VerifierTaskStep):
    """Grades with an agent it deploys and keeps out of the context, as an agent judge does, noting the images the
    run's sandboxes ran as their deploys would, one on a sandbox no deployment kept."""

    type = "run_lock_test_judges"
    entity_refs = ()

    async def verify(self, context):
        deployed_on("agent", "judge-agent", "sb-judge", "local")
        ran_image("sb-judge", "agent", RanImage("claude-code:v1", "sha256:judge", ImageSource.DOCKER))
        ran_image("gw", "gateway", RanImage("gw:v1", "sha256:old", ImageSource.DOCKER))
        ran_image("gw", "gateway", RanImage("gw:v1", "sha256:gw", ImageSource.DOCKER, "source:sha256:g"))
        ran_image("gw", "email", RanImage("mail:v1", "sha256:mail", ImageSource.DOCKER))
        ran_image("sb-desktop", "computer", RanImage("desk@sha256:d", "sha256:d", ImageSource.PINNED, "composed:k"))
        ran_image("sb-failed", "agent", RanImage("solver:v1", "sha256:failed", ImageSource.DOCKER))
        return Verification(score=1.0)


@pytest.fixture(autouse=True)
def registries(monkeypatch, local_stores):
    steps = {**Config().task_step_registry(), _Reads.type: _Reads, _Score.type: _Score, _Flaky.type: _Flaky,
             _Deploys.type: _Deploys, _JudgesWithAnAgentOfItsOwn.type: _JudgesWithAnAgentOfItsOwn,
             _DeploysABox.type: _DeploysABox}
    monkeypatch.setattr(Config, "task_step_registry", lambda self: steps)
    entities.office(source_digest=SOURCE, agent_id=None)
    entities.agent("solver", image_digest=DIGEST)
    entities.image("data")


def _task(*steps):
    return Task(id="t", version=1, steps=list(steps or [_Reads(id="reads", version=None),
                                                      _Score(id="score", version=None, verifier_id="score")]))


def _run(task, overrides=None, **kwargs):
    context = TaskStepContext(metadata={"user_overrides": overrides or {}})
    result = asyncio.run(task.run(context=context, **kwargs))
    assert record_writer.flush_run_records(10)
    return result, context


def test_a_run_records_what_ran_it_and_what_it_was_asked_and_read():
    task = _task()
    _, context = _run(task, {"pins": {"env": {"office": 1}}, "judge_model": "j", "litellm_api_key": "sk-x",
                             "step_params": {"score": {"threshold": 0.9}}}, agent_model="solver-model")
    instance = find_task_instance(context.instance_id)

    [runtime], [lock] = instance.runtimes, instance.run_locks
    assert (runtime.attempt_epoch, runtime.packages["agentenv-framework"], runtime.config_selected_by, runtime.stage) == (
        0, FRAMEWORK, "none", Stage.FINISHED)
    assert runtime.types["task_steps"] == {"run_lock_test_reads": None, "run_lock_test_score": None}
    assert runtime.types["envs"] == {"multi": "agentenv-framework", "mcp_server": "agentenv-framework"}
    assert runtime.types["artifacts"] == {"docker_image": "agentenv-framework"}
    assert lock.finished and lock.completed is True
    intent = lock.intent
    assert (intent.task_id, intent.task_version, intent.content_hash, intent.result_rules_version) == (
        "t", 1, content_hash(task), RESULT_RULES_VERSION)
    assert intent.pins == {"env": {"office": 1}}
    assert intent.overrides == {"judge_model": "j", "step_params": {"score": {"threshold": 0.9}},
                                "agent_model": "solver-model"}
    assert (intent.roles["solver"].model, intent.roles["judge"].model) == ("solver-model", "j")
    verifier = lock.verifiers["score"]
    assert (verifier.type, verifier.distribution, verifier.settings["scoring_rules"]) == ("run_lock_test_score", None, 1)
    assert {(r.kind, r.id, r.version, r.latest) for r in lock.reads} == {
        ("env", "office", 1, True), ("env", "crm", 1, False), ("env", "desk", 1, False),
        ("artifact", "crm-image", 1, False), ("artifact", "desk-image", 1, False),
        ("agent", "solver", 1, True), ("artifact", "solver-image", 1, False), ("artifact", "data", 1, True)}
    assert {r.id: r.image_identity for r in lock.reads if r.kind == "artifact"} == {
        "crm-image": f"source:{SOURCE}", "desk-image": f"source:{SOURCE}", "solver-image": f"registry:{DIGEST}",
        "data": None}


def test_an_attempt_records_each_sandbox_its_deployments_ran_on_once_a_judges_own_agent_included():
    _, context = _run(_task(_Deploys(id="deploy", version=None),
                            _JudgesWithAnAgentOfItsOwn(id="judge", version=None, verifier_id="judge")))
    instance = find_task_instance(context.instance_id)

    [runtime], [lock] = instance.runtimes, instance.run_locks
    assert [(s.kind, s.name, s.sandbox_id, s.type) for s in lock.sandboxes] == [
        ("sandbox", "box", "sb-box", "local"), ("env", "office", "gw", "local"),
        ("env", "office", "sb-desktop", "modal_vm"), ("agent", "solver", "sb-solver", "modal"),
        ("agent", "judge-agent", "sb-judge", "local")]
    assert set(runtime.types["sandbox_providers"]) == {"local", "modal", "modal_vm"}
    images = {s.sandbox_id: [(i.service, i.digest, i.source, i.identity) for i in s.images] for s in lock.sandboxes}
    assert images == {"sb-box": [], "gw": [("gateway", "sha256:gw", "docker", "source:sha256:g"),
                                           ("email", "sha256:mail", "docker", None)],
                      "sb-desktop": [("computer", "sha256:d", "pinned", "composed:k")], "sb-solver": [],
                      "sb-judge": [("agent", "sha256:judge", "docker", None)]}
    assert type(lock.sandboxes[1].images[0].source) is str


def test_a_deployment_a_retry_rolled_back_is_listed_with_the_one_it_redeployed():
    """The rollback takes the first deployment out of the context, and only its marker still names it."""
    task = _task(_DeploysABox(id="deploy", version=None), _Flaky(id="flaky", version=None, fails=1, retry_from="deploy"))
    _, context = _run(task)

    [lock] = find_task_instance(context.instance_id).run_locks
    assert [(s.kind, s.name, s.type) for s in lock.sandboxes] == [("sandbox", "box", "local"), ("sandbox", None, "local")]
    assert len({s.sandbox_id for s in lock.sandboxes}) == 2


def test_a_resume_lists_the_deployments_it_carries_on_from_its_earlier_attempt():
    task = _task(_Deploys(id="deploy", version=None), _Score(id="score", version=None, verifier_id="score"))
    _, first = _run(task)
    restored = TaskStepContext.from_dict(find_task_instance(first.instance_id).context)
    asyncio.run(task.run(context=restored, instance_id=first.instance_id, start_step=1))
    assert record_writer.flush_run_records(10)

    earlier, resumed = find_task_instance(first.instance_id).run_locks
    assert resumed.steps_run == ["score"] and resumed.sandboxes == earlier.sandboxes


def test_an_attempt_records_the_sandbox_providers_its_config_asks_for_written_as_a_chain_is_read(monkeypatch):
    monkeypatch.setattr(sandbox_provider, "_sandbox_config", lambda source=None: {"default": " modal , local "})
    _, context = _run(_task())

    [lock] = find_task_instance(context.instance_id).run_locks
    assert lock.intent.sandbox_defaults == {"default": "modal,local", "agent_default": "local"}


def test_a_part_of_the_records_that_cant_be_made_is_none_and_the_rest_is_kept(monkeypatch, caplog):
    def broken(*args):
        raise RuntimeError("can't be made")

    monkeypatch.setattr(run_lock, "sandbox_defaults", broken)
    monkeypatch.setattr(run_lock, "ran_on", broken)
    _, context = _run(_task(_Deploys(id="deploy", version=None), _Score(id="score", version=None, verifier_id="score")))

    [lock] = find_task_instance(context.instance_id).run_locks
    assert lock.finished and lock.completed and lock.steps_run == ["deploy", "score"]
    assert (lock.intent.sandbox_defaults, lock.sandboxes) == (None, None)
    assert "the config asks for couldn't be recorded" in caplog.text and "ran on couldn't be recorded" in caplog.text


@pytest.mark.parametrize("overrides, formats", [({}, []), ({"trajectory_formats": ["atif/1"]}, ["atif/1"]),
                                               ({"trajectory_formats": "atif/1"}, None)],
                         ids=["the config's", "the run's", "named wrongly, the rest recorded"])
def test_a_run_records_the_trajectory_formats_it_prescribes(overrides, formats):
    _, context = _run(_task(), overrides)
    assert find_task_instance(context.instance_id).run_locks[0].intent.trajectory_formats == formats


def test_the_grades_verifier_version_and_settings_are_the_locks():
    task = _task(_Score(id="score", version=None, verifier_id="score"),
                 AggregateVerifiersTaskStep(id="total", version=None, sources=["score"]))
    _, context = _run(task)
    locked = find_task_instance(context.instance_id).run_locks[0].verifiers["total"]

    grade = context.metadata["grades"]["total"]
    assert grade["verifier_settings"] == locked.settings == locked.graded_settings
    assert grade["verifier_version"] == locked.version == FRAMEWORK is not None


def test_the_lock_and_the_result_keep_a_value_the_run_scrubs_redacted(monkeypatch):
    secret = "sk-lock-0123456789"
    monkeypatch.setattr(_Score, "verifier_settings", lambda self, context: {"said": f"say {secret}"})
    context = TaskStepContext(metadata={"user_overrides": {"step_params": {"score": {"note": secret}}}})
    context.scrub_registry.add(secret, "API_TOKEN")

    asyncio.run(_task(_Score(id="score", version=None, verifier_id="score")).run(context=context))
    assert record_writer.flush_run_records(10)

    stored = get_config().get_document_store().find_one(TASK_INSTANCES_COLLECTION,
                                                         Filter.of(instance_id=context.instance_id))
    assert secret not in json.dumps(stored, default=str)
    lock = find_task_instance(context.instance_id).run_locks[0]
    verifier = lock.verifiers["score"]
    assert verifier.settings["said"] == verifier.graded_settings["said"] == "say [redacted:18]"
    assert lock.intent.overrides["step_params"]["score"]["note"] == "[redacted:18]"
    assert stored["result"][0]["grades"]["score"]["verifier_settings"]["said"] == "say [redacted:18]"
    assert context.metadata["grades"]["score"]["verifier_settings"]["said"] == f"say {secret}"


def test_settings_a_verifier_completes_as_it_grades_are_in_the_lock_beside_those_it_started_with(monkeypatch):
    def settings(self, context):
        return {"threshold": self.threshold, **({"temperature": 0.3} if context.metadata.get("grading") else {})}

    async def verify(self, context):
        context.metadata["grading"] = True
        return Verification(score=1.0)

    monkeypatch.setattr(_Score, "verifier_settings", settings)
    monkeypatch.setattr(_Score, "verify", verify)
    _, context = _run(_task())

    locked = find_task_instance(context.instance_id).run_locks[0].verifiers["score"]
    assert "temperature" not in locked.settings and locked.graded_settings["temperature"] == 0.3


def test_two_runs_with_different_seeds_ask_different_things_and_say_so():
    task = _task(_Score(id="score", version=None, verifier_id="score", note="grade it as <who> would"))
    contexts = [asyncio.run(task.run(context=TaskStepContext(metadata={"seed": {"who": who}}))) for who in ("a", "b")]
    assert record_writer.flush_run_records(10)
    intents = [find_task_instance(context.instance_id).run_locks[0].intent for context in contexts]

    assert intents[0].content_hash == intents[1].content_hash
    assert intents[0].steps_hash != intents[1].steps_hash
    assert "grade it as a" not in json.dumps([intent.to_dict() for intent in intents])


def test_a_resume_in_another_process_adds_its_own_records_and_keeps_the_first():
    task = _task()
    _, first = _run(task)
    _run(task, instance_id=first.instance_id, start_step=1)
    instance = find_task_instance(first.instance_id)

    assert [r.attempt_epoch for r in instance.runtimes] == [r.attempt_epoch for r in instance.run_locks] == [0, 1]
    assert instance.run_locks[0].reads and instance.run_locks[1].reads == []
    assert [lock.steps_run for lock in instance.run_locks] == [["reads", "score"], ["score"]]


def test_a_resume_names_the_settings_only_of_the_verifiers_it_graded_though_a_retry_rebuilds_its_context():
    flaky = _Flaky(id="flaky", version=None)
    task = _task(_Score(id="early", version=None, verifier_id="early"), flaky,
                 _Score(id="late", version=None, verifier_id="late"))
    _, first = _run(task)
    flaky.fails = 1  # the resume rolls the step back once, rebuilding its context from the store
    restored = TaskStepContext.from_dict(find_task_instance(first.instance_id).context)
    asyncio.run(task.run(context=restored, instance_id=first.instance_id, start_step=1))
    assert record_writer.flush_run_records(10)

    first_run, resumed = (lock.verifiers for lock in find_task_instance(first.instance_id).run_locks)
    assert first_run["early"].graded_settings is not None and first_run["late"].graded_settings is not None
    assert resumed["early"].graded_settings is None and resumed["late"].graded_settings is not None


def test_a_run_that_fails_records_what_it_read():
    context = TaskStepContext()
    with pytest.raises(RuntimeError, match="the step fails"):
        asyncio.run(_task(_Reads(id="reads", version=None, fail=True)).run(context=context))
    assert record_writer.flush_run_records(10)

    [lock] = find_task_instance(context.instance_id).run_locks
    assert lock.finished and lock.completed is False and {r.id for r in lock.reads} >= {"office", "solver", "data"}


def test_a_cancelled_run_records_what_it_read_before_the_cancel():
    async def cancelled():
        _Reads.started = asyncio.Event()
        context = TaskStepContext()
        running = asyncio.ensure_future(_task(_Reads(id="reads", version=None, hang=True)).run(context=context))
        await _Reads.started.wait()
        running.cancel()
        with pytest.raises(asyncio.CancelledError):
            await running
        return context

    context = asyncio.run(cancelled())
    assert record_writer.flush_run_records(10)  # the record's write runs on past the cancel
    [lock] = find_task_instance(context.instance_id).run_locks
    assert {r.id for r in lock.reads} >= {"office", "solver", "data"}
    assert (lock.steps_run, lock.completed) == (["reads"], False)


def _completed(*steps, **kwargs):
    """What the one attempt of a run of ``steps`` records of the steps it ran and whether it completed them."""
    context = TaskStepContext()
    try:
        asyncio.run(_task(*steps).run(context=context, **kwargs))
    except (RuntimeError, VerifierNotPassingError):
        pass
    assert record_writer.flush_run_records(10)
    [lock] = find_task_instance(context.instance_id).run_locks
    return lock.steps_run, lock.completed


@pytest.mark.parametrize("steps, ran, completed", [
    (lambda: [_Score(id="score", version=None, verifier_id="score")], ["score"], True),
    (lambda: [_Flaky(id="flaky", version=None, fails=1, retries=False), _Score(id="score", version=None,
                                                                               verifier_id="score")], ["flaky"], False),
    (lambda: [_Flaky(id="flaky", version=None, fails=1, retries=False, fail_task_on_error=False),
              _Score(id="score", version=None, verifier_id="score")], ["flaky", "score"], False),
    (lambda: [_Flaky(id="flaky", version=None, fails=1), _Score(id="score", version=None, verifier_id="score")],
     ["flaky", "score"], True),
    (lambda: [_Score(id="score", version=None, verifier_id="score", verdict=True)], ["score"], True),
], ids=["every step passing", "a step failing the run", "a step's failure tolerated", "a step retried, then passing",
        "a verifier's verdict failing the run, as it graded"])
def test_an_attempt_records_the_steps_it_ran_and_whether_each_reached_its_end(steps, ran, completed):
    assert _completed(*steps()) == (ran, completed)


def test_a_retry_within_a_resume_that_reruns_an_earlier_step_records_it_as_run():
    flaky = _Flaky(id="flaky", version=None, retry_from="early")
    task = _task(_Score(id="early", version=None, verifier_id="early"), flaky)
    _, first = _run(task)
    flaky.fails = 1
    restored = TaskStepContext.from_dict(find_task_instance(first.instance_id).context)
    asyncio.run(task.run(context=restored, instance_id=first.instance_id, start_step=1))
    assert record_writer.flush_run_records(10)

    resumed = find_task_instance(first.instance_id).run_locks[1]
    assert (resumed.steps_run, resumed.completed) == (["early", "flaky"], True)


@pytest.mark.parametrize("verdict, status", [
    (RuntimeError("the judge couldn't be reached"), "failed"),
    (Verification(skipped="its wake failed for infrastructure"), "skipped"),
], ids=["failed", "skipped"])
def test_a_grade_that_didnt_grade_records_no_settings_it_graded_with(monkeypatch, verdict, status):
    """Its calls hadn't filled in what they fill in, if they were made, so its settings aren't those a grade that graded
    has."""
    async def verify(self, context):
        if isinstance(verdict, Exception):
            raise verdict
        return verdict

    monkeypatch.setattr(_Score, "verify", verify)
    _, context = _run(_task(_Score(id="score", version=None, verifier_id="score", fail_task_on_error=False)))

    [lock] = find_task_instance(context.instance_id).run_locks
    assert context.metadata["grades"]["score"]["verifier_status"] == status
    assert lock.verifiers["score"].graded_settings is None


def test_a_run_whose_records_cant_be_made_runs_unrecorded(monkeypatch):
    def broken(*args, **kwargs):
        raise RuntimeError("no record")

    monkeypatch.setattr(run_lock, "started_lock", broken)
    _, context = _run(_task())
    instance = find_task_instance(context.instance_id)

    assert (instance.status, instance.runtimes, instance.run_locks) == ("completed", [], [])


def test_no_path_is_recorded_whatever_the_plugin_or_config(monkeypatch, tmp_path):
    config = tmp_path / "private-config-dir" / "config.toml"
    config.parent.mkdir()
    config.write_text("")
    monkeypatch.setenv("AGENT_ENV_CONFIG", str(config))
    monkeypatch.setattr(run_lock, "installed_plugins", lambda: {"acme-steps": "1.2.0"})
    monkeypatch.setattr(run_lock, "install_origin", lambda name: _provenance._origin(_Editable()))
    reset_config()  # the next get_config reads the file AGENT_ENV_CONFIG names

    _, context = _run(_task())
    [runtime] = find_task_instance(context.instance_id).runtimes

    assert runtime.plugins == {"acme-steps": InstalledPlugin("1.2.0", "editable")}
    assert runtime.config_selected_by == "environment"
    stored = json.dumps(runtime.to_dict())
    assert str(tmp_path) not in stored and "/home/someone" not in stored


class _Editable:
    def read_text(self, name):
        return json.dumps({"url": "file:///home/someone/acme-steps", "dir_info": {"editable": True}})


def _records(epoch, stage=Stage.STARTED, python="3"):
    intent = RunIntent(task_id="t", task_version=1, content_hash="sha256:c", steps_hash="sha256:s")
    return (RunRuntime(attempt_epoch=epoch, packages={"agentenv-framework": "1"}, python=python, stage=stage),
            RunLock(attempt_epoch=epoch, intent=intent, stage=stage,
                    reads=[] if stage == Stage.FINISHED else None))


def test_an_attempts_records_written_again_replace_its_own_and_keep_the_others():
    _, context = _run(_task())
    store = get_task_instance_store()
    store.record_run_records_sync(context.instance_id, *_records(3, python="first"))
    store.record_run_records_sync(context.instance_id, *_records(3, python="second"))

    instance = find_task_instance(context.instance_id)
    assert [(r.attempt_epoch, r.python) for r in instance.runtimes][1:] == [(3, "second")]
    assert [r.attempt_epoch for r in instance.run_locks] == [0, 3]


def test_a_started_record_landing_after_its_attempts_finished_one_keeps_the_finished():
    _, context = _run(_task())
    finished = find_task_instance(context.instance_id)
    started = dataclasses.replace(finished.run_locks[0], reads=None, stage=Stage.STARTED)

    assert not get_task_instance_store().record_run_records_sync(context.instance_id, finished.runtimes[0], started)
    assert find_task_instance(context.instance_id).run_locks == finished.run_locks


def test_a_record_write_leaves_the_instances_own_counter_to_its_other_writers():
    _, context = _run(_task())
    docs, key = get_config().get_document_store(), Filter.of(instance_id=context.instance_id)
    before = docs.find_one(TASK_INSTANCES_COLLECTION, key)

    get_task_instance_store().record_run_records_sync(context.instance_id, *_records(5, Stage.FINISHED))
    after = docs.find_one(TASK_INSTANCES_COLLECTION, key)

    assert after["rev"] == before["rev"]  # a writer that read before the record write still lands
    assert after.get("run_records_rev", 0) > before.get("run_records_rev", 0)


def test_an_instance_stored_before_the_records_loads_without_them():
    instance = TaskInstance.from_dict({"instance_id": "i", "task_id": "t", "task_version": 1, "status": "running",
                                       "current_step": 0, "total_steps": 1})
    assert (instance.runtimes, instance.run_locks) == ([], [])


def test_a_record_this_version_cant_read_leaves_its_instance_readable_and_resumable(caplog):
    task = _task()
    _, first = _run(task)
    docs, key = get_config().get_document_store(), Filter.of(instance_id=first.instance_id)
    newer = {"attempt_epoch": 7, "record_version": 2, "stage": "finished", "plan": {}}
    compare_and_swap(docs, TASK_INSTANCES_COLLECTION, key, lambda doc: UpdateSpec(set={
        "run_locks": [*doc["run_locks"], newer], "runtimes": [*doc["runtimes"], {"record_version": 2}]}),
        counter_field="run_records_rev")

    assert [lock.attempt_epoch for lock in find_task_instance(first.instance_id).run_locks] == [0]
    assert "run_locks entry this version can't read" in caplog.text
    _run(task, instance_id=first.instance_id, start_step=1)  # its re-register reads the instance back

    assert [lock.attempt_epoch for lock in find_task_instance(first.instance_id).run_locks] == [0, 1]
    assert newer in docs.find_one(TASK_INSTANCES_COLLECTION, key)["run_locks"]


def test_a_run_whose_record_writers_cant_start_completes_and_later_records_are_written(monkeypatch, caplog):
    class _Refused:
        def __init__(self, **kwargs):
            pass

        def start(self):
            raise RuntimeError("can't start new thread")

    monkeypatch.setattr(record_writer, "_WRITER", record_writer._Writer(1))
    with monkeypatch.context() as patched:
        patched.setattr(record_writer, "threading", SimpleNamespace(Thread=_Refused))
        _, refused = _run(_task())
    _, later = _run(_task())

    assert refused.metadata["grades"]["score"]["passed"] and "couldn't be queued" in caplog.text
    assert find_task_instance(refused.instance_id).run_locks == []
    assert find_task_instance(later.instance_id).run_locks[0].finished


def test_every_field_of_the_records_survives_a_round_trip():
    """The records' to_dict and from_dict are written by hand, so each sample sets every field away from its default
    and must come back equal: a field either one leaves out fails here."""
    plugin = InstalledPlugin(version="1.2.0", origin="editable")
    runtime = RunRuntime(attempt_epoch=2, packages={"agentenv-framework": "9.9"}, python="3.12.4",
                         plugins={"acme-steps": plugin}, config_selected_by="environment",
                         types={"task_steps": {"grade": "acme-steps"}}, stage=Stage.FINISHED, record_version=7)
    intent = RunIntent(task_id="t", task_version=3, content_hash="sha256:c", steps_hash="sha256:s",
                       trajectory_formats=["atif/1"], pins={"env": {"office": 2}},
                       roles={"judge": RoleModel("j", "run", "models.example")},
                       overrides={"judge_model": "j"}, result_rules_version=4,
                       sandbox_defaults={"default": "modal,local", "agent_default": "local"})
    verifier = VerifierRecord(type="score", distribution="acme-steps", version="1.2.0", settings={"a": 1},
                              graded_settings={"a": 2})
    read = ReadRecord(kind="env", id="office", version=2, type="multi", latest=True, alias=True,
                      image_identity="source:sha256:x")
    image = ImageRecord(service="agent", reference="solver:v3", digest="im-1", source="modal", identity="source:sha256:s")
    sandbox = SandboxRecord(kind="agent", name="solver", sandbox_id="sb-1", type="modal", images=(image,))
    lock = RunLock(attempt_epoch=2, intent=intent, verifiers={"score": verifier}, reads=[read],
                   steps_run=["reads", "score"], completed=True, sandboxes=[sandbox], stage=Stage.FINISHED,
                   record_version=7)
    for sample in (plugin, runtime, intent, verifier, read, image, sandbox, lock):
        for f in dataclasses.fields(sample):
            default = f.default_factory() if f.default_factory is not dataclasses.MISSING else f.default
            assert default is dataclasses.MISSING or getattr(sample, f.name) != default, (type(sample), f.name)
        assert type(sample).from_dict(json.loads(json.dumps(sample.to_dict()))) == sample
    assert RunLock.from_dict({**lock.to_dict(), "stage": "from-a-newer-version"}).stage == "from-a-newer-version"
    assert RunLock.from_dict({k: v for k, v in lock.to_dict().items() if k != "evidence"}).sandboxes is None


def test_a_store_that_hangs_holds_up_neither_the_run_nor_its_loop(monkeypatch):
    release, written = threading.Event(), []

    def hanging(instance_id, runtime, lock, docs=None):
        release.wait(10)
        written.append(lock.finished)
        return True

    monkeypatch.setattr(run_lock, "record_run_records", hanging)

    async def main():
        ticks = 0

        async def tick():
            nonlocal ticks
            while True:
                ticks += 1
                await asyncio.sleep(0.001)

        ticker = asyncio.ensure_future(tick())
        await _task().run(context=TaskStepContext())
        ticker.cancel()
        done = (written[:], ticks)
        release.set()
        return done

    before_release, ticks = asyncio.run(main())
    assert record_writer.flush_run_records(10)
    assert before_release == [] and ticks > 0 and sorted(written) == [False, True]


def test_a_hanging_record_write_ties_up_none_of_the_threads_a_runs_other_work_shares(monkeypatch):
    release = threading.Event()
    monkeypatch.setattr(run_lock, "record_run_records", lambda *args: release.wait(10))

    async def main():
        asyncio.get_running_loop().set_default_executor(ThreadPoolExecutor(max_workers=1))
        try:  # _Reads reads on asyncio.to_thread, the run's one default worker
            return await asyncio.wait_for(_task().run(context=TaskStepContext()), 20)
        finally:
            release.set()

    context = asyncio.run(main())
    assert record_writer.flush_run_records(10)
    assert context.metadata["grades"]["score"]["passed"]


def test_exiting_waits_for_pending_records_only_so_long_and_says_how_many_it_dropped(monkeypatch, caplog):
    release, writer = threading.Event(), record_writer._Writer(1)
    monkeypatch.setattr(record_writer, "_WRITER", writer)
    monkeypatch.setattr(record_writer, "EXIT_WAIT_SECONDS", 0.2)
    writer.submit(lambda: release.wait(10))
    writer.submit(lambda: None)
    try:
        record_writer._flush_at_exit()
        assert "2 run record(s) not written before exit" in caplog.text
    finally:
        release.set()
    assert writer.flush(5)


def test_a_run_that_reads_one_env_over_and_over_keeps_one_record_per_entity_version():
    with recording() as reads:
        for _ in range(500):
            Env.get("office")
        A2AAgent.get("solver", 1)
        A2AAgent.get("solver")

    assert len(reads) == 7  # office, crm, desk, their two images, solver and its image
    [solver] = [read for read in reads if read.id == "solver"]
    assert solver.asked is None  # read at its latest once, which the record keeps
    assert [(r.id, r.latest) for r in run_lock.read_records(reads) if r.id == "solver"] == [("solver", True)]


def test_a_local_runs_records_reach_the_local_stores_when_they_land_after_routing_ends(monkeypatch):
    held = []
    monkeypatch.setattr(run_lock, "write_record", held.append)  # the writes land only once the routing block is left
    task = Task(id="@local/t", version=1, steps=[_Score(id="score", version=None, verifier_id="score")])
    with namespace_routing():
        context = asyncio.run(task.run(context=TaskStepContext()))
    for write in held:
        write()

    assert find_task_instance(context.instance_id) is None  # nothing reached the configured store
    with namespace_routing():
        [lock] = find_task_instance(context.instance_id).run_locks
    assert lock.finished and lock.intent.task_id == "@local/t"
