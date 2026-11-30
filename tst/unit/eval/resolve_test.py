"""Plan-time resolution: an eval instance's tasks resolve every env, agent and artifact their runs read at its latest
once, with the children those load, and each run reads the versions resolved, whatever is published meanwhile."""

import pytest

from agent_env.a2a_agent import A2AAgent
from agent_env.a2a_agent import a2a_agent as a2a_agent_module
from agent_env.artifact import Artifact
from agent_env.artifact.artifacts.docker_image import DockerImageArtifact
from agent_env.artifact.store import ArtifactStore, get_artifact_store
from agent_env.config import configure, get_config
from agent_env.config.runtime import Config
from agent_env.entity.pins import PINS_KEY, checked_pins, pinned_version, run_pins
from agent_env.entity.refs import EntityKind, EntityRef
from agent_env.env.env import Env
from agent_env.env.envs.mcp_server import MCPServerEnv
from agent_env.env.envs.multi_env import MultiEnv
from agent_env.env.store import ENVS_COLLECTION, get_env_store
from agent_env.eval.instance import EvalInstance, EvalSettings, EvalSource, RunnerDeclarations, planned_slots
from agent_env.eval.instance_store import create_eval_instance, get_eval_instance, get_slots
from agent_env.eval.lock import IntentLock, LockedRead, TaskLock, Unread, UnreadRef
from agent_env.eval.resolve import _Resolver, content_hash, intent_lock, pinned_lines, resolve, task_refs
from agent_env.plugins._bundles import ALIASES_FILE, InstalledBundle, installed_aliases
from agent_env.store.query import Filter
from agent_env.task import Task
from agent_env.task.result import RESULT_RULES_VERSION
from agent_env.task_step.context import TaskStepContext
from agent_env.task_step.task_step import TaskStep
from agent_env.task_step.task_steps.deploy_agent import DeployAgentTaskStep
from agent_env.task_step.task_steps.deploy_env import DeployEnvTaskStep
from agent_env.task_step.task_steps.install_agent import InstallAgentTaskStep
from agent_env.task_step.task_steps.load_artifact import LoadArtifactTaskStep
from agent_env.task_step.task_steps.snapshot_env import SnapshotEnvTaskStep

INFRA = ("default", "default-db", "playwright-mcp")


class _Reads(TaskStep):
    """Reads its env and agent at their latest, as a deploy does, and records the versions it got, the env's children
    included."""

    type = "resolve_test_reads"
    entity_refs = (EntityRef.env("env_id"), EntityRef.agent("a2a_agent_id"))
    seen: list[dict] = []

    def __init__(self, *, env_id, a2a_agent_id, **kwargs):
        super().__init__(**kwargs)
        self.env_id, self.a2a_agent_id = env_id, a2a_agent_id

    def to_dict(self):
        return {**super().to_dict(), "env_id": self.env_id, "a2a_agent_id": self.a2a_agent_id}

    @classmethod
    def from_dict(cls, data):
        return cls(env_id=data["env_id"], a2a_agent_id=data["a2a_agent_id"], **cls._base_from_dict(data))

    async def execute(self, context):
        env, agent = Env.get(self.env_id), A2AAgent.get(self.a2a_agent_id)
        _Reads.seen.append({"env": env.version, "children": {c.id: c.version for c in env.mcp_server_envs},
                            "agent": agent.version, "image": agent.docker_image_artifact.version})
        return context


@pytest.fixture(autouse=True)
def registries(monkeypatch):
    steps = {**Config().task_step_registry(), _Reads.type: _Reads}
    monkeypatch.setattr(Config, "task_step_registry", lambda self: steps)
    monkeypatch.setattr(_Reads, "seen", [])


def _image(image_id):
    return get_artifact_store().put_document(DockerImageArtifact(
        id=image_id, description=image_id, image_name=f"registry.example/{image_id}:v1",
        tar_gz_s3_url=f"s3://bucket/{image_id}.tar.gz"))


def _server(env_id):
    return MCPServerEnv.put(id=env_id, docker_image_artifact=_image(f"{env_id}-image"), environment_name=env_id)


def _agent(agent_id):
    return A2AAgent.put(id=agent_id, docker_image_artifact=_image(f"{agent_id}-image"))


def _office():
    """``office``, a multi env holding ``crm`` and ``inbox``, and the agent ``solver``."""
    MultiEnv.put(id="office", mcp_server_envs=[_server("crm"), _server("inbox")])
    _agent("solver")


def _task(task_id="t", *steps):
    return Task(id=task_id, version=1, steps=list(steps or [
        DeployEnvTaskStep(id="env", version=None, env_id="office"),
        DeployAgentTaskStep(id="agent", version=None, env_ids=["office"], a2a_agent_id="solver")]))


def _pins(task, user_overrides=None, **kwargs):
    return resolve([(task, False)], user_overrides or {}, **kwargs).task_locks[(task.id, task.version)]


def test_a_pin_stands_for_the_latest_and_an_explicit_version_wins(local_stores):
    _server("crm")
    _server("crm")

    with run_pins({PINS_KEY: {"env": {"crm": 1}}}):
        assert Env.get("crm").version == 1
        assert Env.get("crm", 2).version == 2
    assert Env.get("crm").version == 2
    assert pinned_version(EntityKind.ENV, "crm", None) is None


def test_each_getter_reads_its_kinds_pins(local_stores):
    _agent("solver")
    _agent("solver")
    _image("data")
    _image("data")

    with run_pins({PINS_KEY: {"agent": {"solver": 1}, "artifact": {"data": 1}}}):
        assert A2AAgent.get("solver").version == 1
        assert Artifact.get("data").version == 1
        assert DockerImageArtifact.get("data").version == 1
    assert A2AAgent.get("solver").version == 2
    assert Artifact.get("data").version == 2


@pytest.mark.parametrize("pins", [{"envs": {}}, {"env": {"x": 0}}, {"env": {"x": True}}, {"env": {"x": "1"}},
                                  {"env": ["x"]}, ["env"]])
def test_a_malformed_pin_map_is_refused(pins):
    with pytest.raises(ValueError):
        checked_pins(pins)


def test_a_task_pins_what_it_reads_at_its_latest_and_records_the_children_those_load(local_stores):
    _office()

    lock = _pins(_task())

    assert lock.pins == {"env": {"office": 1}, "agent": {"solver": 1}}
    assert {(read.kind, read.id, read.version, read.pinned) for read in lock.reads} == {
        ("env", "office", 1, True), ("env", "crm", 1, False), ("env", "inbox", 1, False),
        ("artifact", "crm-image", 1, False), ("artifact", "inbox-image", 1, False),
        ("agent", "solver", 1, True), ("artifact", "solver-image", 1, False)}
    assert lock.unread == [UnreadRef("env", env_id, Unread.MISSING) for env_id in sorted(INFRA)]
    assert lock.content_hash == content_hash(_task()) and lock.content_hash.startswith("sha256:")


def test_the_content_hash_names_what_a_task_runs_not_its_id_or_version():
    task = _task()
    republished = Task(id="other", version=7, steps=task.steps)
    changed = _task("t", DeployEnvTaskStep(id="env", version=None, env_id="office"))

    assert content_hash(task) == content_hash(republished) != content_hash(changed)


def test_a_child_stored_without_a_version_is_pinned_and_read_at_its_pin(local_stores):
    _office()
    docs = get_config().get_document_store()
    legacy = docs.find_one(ENVS_COLLECTION, Filter.of(id="office"))
    legacy.pop("_id", None)
    legacy["id"] = "legacy"
    legacy["mcp_server_envs"][0]["version"] = None  # crm, read at its latest as the env loads
    docs.insert(ENVS_COLLECTION, legacy)

    lock = _pins(_task("t", DeployEnvTaskStep(id="env", version=None, env_id="legacy")))
    _server("crm")

    assert lock.pins == {"env": {"legacy": 1, "crm": 1}}
    with run_pins({PINS_KEY: lock.pins}):
        assert [child.version for child in Env.get("legacy").mcp_server_envs] == [1, 1]
    assert [child.version for child in Env.get("legacy").mcp_server_envs] == [2, 1]


def test_an_agent_field_left_unset_pins_the_default_agent(local_stores):
    _office()
    _agent("house")
    configure(default_a2a_agent_id="house")

    lock = _pins(_task("t", DeployAgentTaskStep(id="agent", version=None, env_ids=["office"])))

    assert lock.pins == {"env": {"office": 1}, "agent": {"house": 1}}


def test_refs_resolve_as_the_runs_step_params_and_agent_image_override_read_them(local_stores):
    _office()
    _agent("other")
    _image("custom-image")

    lock = _pins(_task(), {"step_params": {"agent": {"a2a_agent_id": "other"}}}, agent_artifact_id="custom-image")

    assert lock.pins == {"env": {"office": 1}, "agent": {"other": 1}, "artifact": {"custom-image": 1}}


@pytest.mark.parametrize("step_type", [DeployAgentTaskStep, InstallAgentTaskStep])
def test_an_agent_overridden_without_a_version_is_pinned_as_its_step_reads_it(local_stores, step_type):
    _office()
    _agent("other")
    _agent("other")
    _agent("run-wide")
    _agent("run-wide")
    step = step_type(id="agent", version=None, a2a_agent_id="solver", a2a_agent_version=1,
                     **({"env_ids": []} if step_type is DeployAgentTaskStep else {"sandbox_name": "box"}))
    task = _task("t", step)

    assert _pins(task, {"step_params": {"agent": {"a2a_agent_id": "other"}}}).pins == {"agent": {"other": 2}}
    assert _pins(task, {"a2a_agent_id": "run-wide"}).pins == {"agent": {"run-wide": 2}}  # another agent never takes the step's pin
    run_wide = _pins(task, {"a2a_agent_id": "run-wide", "a2a_agent_version": 1})
    assert run_wide.pins == {} and run_wide.reads[0] == LockedRead("agent", "run-wide", 1)
    step.a2a_agent_version = None
    assert _pins(task, {"a2a_agent_id": "run-wide"}).pins == {"agent": {"run-wide": 2}}


def test_a_run_wide_agent_version_is_read_as_given_and_not_pinned(local_stores):
    _office()
    _agent("solver")

    lock = _pins(_task(), {"a2a_agent_version": 1})

    assert lock.pins == {"env": {"office": 1}}
    assert LockedRead("agent", "solver", 1) in lock.reads


def test_a_deploys_env_version_override_is_read_as_given(local_stores):
    _office()
    MultiEnv.put(id="office", mcp_server_envs=[_server("crm")])

    lock = _pins(_task(), {"step_params": {"env": {"env_version": 1}}})

    assert lock.pins == {"env": {"office": 2}, "agent": {"solver": 1}}
    assert LockedRead("env", "office", 1) in lock.reads


def test_siblings_sharing_a_floating_child_read_one_version_when_one_is_published_between(local_stores, monkeypatch):
    docs = get_config().get_document_store()
    _image("shared")
    for env_id in ("left", "right"):  # two servers stored with their image at its latest
        _server(env_id)
        doc = docs.find_one(ENVS_COLLECTION, Filter.of(id=env_id))
        doc.pop("_id", None)
        doc.update(id=f"{env_id}-floating", docker_image_artifact={**doc["docker_image_artifact"], "id": "shared",
                                                                   "version": None})
        docs.insert(ENVS_COLLECTION, doc)
    pair = MultiEnv(id="pair", version=None, mcp_server_envs=[Env.get("left-floating"), Env.get("right-floating")])
    get_env_store().put_document(pair)
    original, published = ArtifactStore.get, []

    def publishing(self, artifact_id, version=None):
        got = original(self, artifact_id, version)
        if artifact_id == "shared" and not published:
            published.append(_image("shared"))
        return got

    monkeypatch.setattr(ArtifactStore, "get", publishing)
    resolver = _Resolver()
    first = resolver.task_lock(_task("a", DeployEnvTaskStep(id="env", version=None, env_id="pair")), False, {}, None)
    second = resolver.task_lock(_task("b", DeployEnvTaskStep(id="env", version=None, env_id="pair")), False, {}, None)

    assert published and published[0].version == 2
    assert first.pins["artifact"] == second.pins["artifact"] == {"shared": 1}
    assert [read for read in first.reads if read.id == "shared"] == [LockedRead("artifact", "shared", 1, pinned=True)]


def test_an_id_the_task_writes_is_not_read_or_pinned(local_stores):
    _office()
    _image("snap")

    lock = _pins(_task("t", DeployEnvTaskStep(id="env", version=None, env_id="office"),
                       SnapshotEnvTaskStep(id="snapshot", version=None, env_step_id="env", snapshot_id="snap"),
                       LoadArtifactTaskStep(id="load", version=None, env_id="office", artifact_id="snap")))

    assert "artifact" not in lock.pins
    assert UnreadRef("artifact", "snap", Unread.WRITTEN) in lock.unread


def test_an_installed_alias_is_read_but_not_pinned(local_stores, cli_routing, tmp_path, monkeypatch):
    root = tmp_path / "agentenv-framework" / "agents"
    root.mkdir(parents=True)
    (root / ALIASES_FILE).write_text('[agents]\nclaude-code = ["claude-code"]\n')
    bundle = InstalledBundle("agents", "agentenv-framework", "1.0", "agentenv-framework", root, None, None)
    monkeypatch.setattr(a2a_agent_module, "installed_aliases", lambda: installed_aliases([bundle]))
    _agent("@local/agentenv-framework/agents/claude-code")
    _office()

    lock = _pins(_task("t", DeployAgentTaskStep(id="agent", version=None, a2a_agent_id="claude-code")))

    assert LockedRead("agent", "claude-code", 1, pinned=False, alias=True) in lock.reads
    assert lock.pins == {}


def test_a_ref_resolves_once_so_every_task_reads_one_version(local_stores):
    _office()
    resolver = _Resolver()

    first = resolver.task_lock(_task("a"), False, {}, None)
    MultiEnv.put(id="office", mcp_server_envs=[_server("crm")])
    _agent("solver")
    second = resolver.task_lock(_task("b"), False, {}, None)

    assert first.pins == second.pins == {"env": {"office": 1}, "agent": {"solver": 1}}


@pytest.mark.asyncio
async def test_every_replica_runs_the_planned_versions_when_newer_ones_are_published_meanwhile(local_stores):
    _office()
    task = Task(id="t", version=1, steps=[_Reads(id="reads", version=None, env_id="office", a2a_agent_id="solver")])
    resolution = resolve([(task, True)], {})

    for _ in range(3):
        await task.run(context=TaskStepContext(metadata={"user_overrides": resolution.run_overrides(task, {})}))
        MultiEnv.put(id="office", mcp_server_envs=[_server("crm"), _server("inbox")])
        _agent("solver")

    planned = {"env": 1, "children": {"crm": 1, "inbox": 1}, "agent": 1, "image": 1}
    assert _Reads.seen == [planned] * 3
    await task.run(context=TaskStepContext())
    assert _Reads.seen[-1] == {"env": 4, "children": {"crm": 4, "inbox": 4}, "agent": 4, "image": 4}


def test_task_refs_name_the_infra_a_deploy_runs_on_with_the_runs_overrides(local_stores):
    refs, written, undeclared = task_refs(_task(), {"gateway_env_id": "my-gateway"})

    assert [(kind, entity_id) for kind, entity_id, _ in refs] == [
        (EntityKind.ENV, "office"), (EntityKind.AGENT, "solver"),
        (EntityKind.ENV, "my-gateway"), (EntityKind.ENV, "default-db"), (EntityKind.ENV, "playwright-mcp")]
    assert written == set() and undeclared == []


def test_the_intent_names_each_roles_model_and_endpoint_host_and_no_secret(local_stores, monkeypatch):
    monkeypatch.setenv("LITELLM_BASE_URL", "https://user:pw@models.example:8443/v1")

    lock = intent_lock({"judge_model": "judge-x", "litellm_api_key": "sk-secret", "pins": {"env": {"x": 1}},
                        "judge_litellm_base_url": "https://u:p@judges.example/v1",
                        "step_params": {"deploy": {"litellm_base_url": "https://u:p@step.example/v1",
                                                   "env_vars": {"HOOK": "https://bot:tok@hooks.example/x"}}}},
                       agent_model="solver-y")

    assert {name: (role.model, role.source, role.endpoint_host) for name, role in lock.roles.items()} == {
        "solver": ("solver-y", "run", "models.example:8443"),
        "user_simulator": (None, None, "models.example:8443"),
        "judge": ("judge-x", "run", "judges.example")}
    assert lock.overrides == {"judge_model": "judge-x", "judge_litellm_base_url": "judges.example",
                              "step_params": {"deploy": {"litellm_base_url": "step.example",
                                                         "env_vars": {"HOOK": "https://hooks.example/x"}}},
                              "agent_model": "solver-y"}
    assert lock.result_rules_version == RESULT_RULES_VERSION
    assert set(lock.packages) == {"agentenv-framework", "agentenv-framework-protocol"}
    assert IntentLock.from_dict(lock.to_dict()) == lock


def test_the_locks_are_recorded_on_the_instance_and_its_slots(local_stores):
    _office()
    task = _task()
    resolution = resolve([(task, True)], {})
    instance = EvalInstance(id="ev-1", source=EvalSource("tasks"), settings=EvalSettings(k=2),
                            runner=RunnerDeclarations("local"), created_at="2026-11-29T00:00:00+00:00",
                            intent_lock=resolution.intent_lock)

    create_eval_instance(instance, planned_slots(instance.id, [(task.id, task.version)], 2, resolution.task_locks))

    assert get_eval_instance("ev-1").intent_lock == resolution.intent_lock
    locks = [slot.lock for slot in get_slots("ev-1")]
    assert locks == [resolution.task_locks[("t", 1)]] * 2 and locks[0].floating
    assert TaskLock.from_dict(locks[0].to_dict()) == locks[0]


def test_slots_refuse_a_task_with_no_lock():
    with pytest.raises(ValueError, match="no lock was resolved for t@2"):
        planned_slots("ev-1", [("t", 2)], 1, {})


def test_the_summary_says_what_was_pinned_and_what_was_not(local_stores):
    _office()

    assert pinned_lines(resolve([(_task(), False)], {})) == [
        "Pinned 2 env, agent and artifact version(s) read at their latest, for every run",
        "Not in the store, so each run reads what it finds: env default, env default-db, env playwright-mcp"]
