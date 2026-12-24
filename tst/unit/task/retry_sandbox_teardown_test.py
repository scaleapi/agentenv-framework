from __future__ import annotations

import asyncio
import logging
import threading
import time

import pytest

from agent_env.config import set_document_store
from agent_env.providers.sandbox_providers import sandbox_provider
from agent_env.providers.sandbox_providers.sandbox import NetworkPolicy
from agent_env.store import LocalSqliteDocumentStore
from agent_env.task import teardown
from agent_env.task.store import TaskInstanceStore, record_torn_down, set_task_instance_store, undo_steps
from agent_env.task.task import Task, _rolled_back_sandboxes
from agent_env.task.teardown import TORN_DOWN_KEY, RecordedSandbox, recorded_still_up, tear_down_rolled_back, teardown_run
from agent_env.task_step.context import DeployedAgent, TaskStepContext
from agent_env.task_step.context_ops import ContextUpdateOps
from agent_env.task_step.task_step import RetryConfig, TaskStep
from agent_env.task_step.task_steps.deploy_sandbox import DeploySandboxTaskStep


@pytest.fixture
def store(tmp_path):
    set_document_store(LocalSqliteDocumentStore(str(tmp_path / "instances.db")))
    s = TaskInstanceStore()
    set_task_instance_store(s)
    try:
        yield s
    finally:
        set_task_instance_store(None)


class _Sandbox:
    mode, type, tunnel_urls, vnc_url, network_policy = "vm", "fake", {}, None, NetworkPolicy()

    def __init__(self, sandbox_id: str):
        self.sandbox_id = sandbox_id


class _Provider:
    ON_THIS_MACHINE = False

    def __init__(self):
        self.created: list[str] = []
        self.terminated: list[str] = []
        self.events: list[tuple[str, str]] = []
        self.fail_once: set[str] = set()
        self.hang: set[str] = set()

    async def create_vm(self, **_):
        self.created.append(f"sb-{len(self.created) + 1}")
        self.events.append(("create", self.created[-1]))
        return _Sandbox(self.created[-1])

    async def terminate_sandbox(self, sandbox_id: str):
        if sandbox_id in self.hang:
            await asyncio.Event().wait()
        if sandbox_id in self.fail_once:
            self.fail_once.discard(sandbox_id)
            raise RuntimeError("terminate refused")
        self.terminated.append(sandbox_id)
        self.events.append(("terminate", sandbox_id))

    async def close(self):
        pass


class _FailsFirstAttemptOnceReady(TaskStep):
    type = "flaky"

    def __init__(self, *args, ready: asyncio.Event, **kwargs):
        super().__init__(*args, **kwargs)
        self.ready, self.attempts = ready, 0

    async def execute(self, context):
        self.attempts += 1
        if self.attempts == 1:
            await self.ready.wait()
            raise RuntimeError("flaky")
        return context


@pytest.mark.asyncio
async def test_a_sibling_cancelled_during_its_completion_write_is_still_torn_down(store, monkeypatch):
    provider = _Provider()
    monkeypatch.setattr(sandbox_provider, "get_sandbox_provider", lambda: provider)
    monkeypatch.setattr(teardown, "build_sandbox_provider", lambda _, **__: provider)
    loop = asyncio.get_running_loop()
    deploy_writing = asyncio.Event()
    undo_landed, deploy_write_done = threading.Event(), threading.Event()
    real_complete, real_undo = store.record_step_complete_sync, store.undo_steps_sync
    held = []

    def complete_after_the_undo(instance_id, entry, *args):
        if entry["step_id"] != "deploy" or held:
            return real_complete(instance_id, entry, *args)
        held.append(entry)
        loop.call_soon_threadsafe(deploy_writing.set)
        undo_landed.wait(10)
        try:
            return real_complete(instance_id, entry, *args)
        finally:
            deploy_write_done.set()

    def undo_then_release(*args, **kwargs):
        try:
            return real_undo(*args, **kwargs)
        finally:
            undo_landed.set()

    monkeypatch.setattr(store, "record_step_complete_sync", complete_after_the_undo)
    monkeypatch.setattr(store, "undo_steps_sync", undo_then_release)
    flaky = _FailsFirstAttemptOnceReady("flaky", 1, depends_on=["a"], ready=deploy_writing,
                            retry_config=RetryConfig(retry_from_step_id="flaky"))
    survivor = DeploySandboxTaskStep(id="a", version=1, sandbox_name="base", sandbox_mode="vm")
    deploy = DeploySandboxTaskStep(id="deploy", version=1, sandbox_name="box", sandbox_mode="vm", depends_on=["a"])

    context = await Task(id="t", version=1, steps=[survivor, flaky, deploy]).run(context=TaskStepContext())
    assert deploy_write_done.wait(10)

    assert (flaky.attempts, provider.created) == (2, ["sb-1", "sb-2", "sb-3"])
    [reset] = context.metadata["retry_resets"]
    assert reset["rolled_back_sandboxes"] == {
        "deployed_envs": [], "deployed_agents": [], "deployed_sandboxes": [{"sandbox_id": "sb-2", "sandbox_type": "fake"}],
    }
    report = await teardown_run(context)
    assert sorted(provider.terminated) == ["sb-1", "sb-2", "sb-3"]
    assert report.still_up == ()


class _Fails(TaskStep):
    type = "fails"

    def __init__(self, *args, times: int = 1, **kwargs):
        super().__init__(*args, **kwargs)
        self.times, self.attempts = times, 0

    async def execute(self, context):
        self.attempts += 1
        if self.attempts <= self.times:
            raise RuntimeError("flaky")
        return context


class _PlacesAgentOnBase(TaskStep):
    """Records an agent on the surviving ``base`` sandbox, as ``install_agent`` does on an env's."""
    type = "places_agent"

    async def execute(self, context):
        base = next(s for s in context.deployed_sandboxes if s.sandbox_name == "base")
        context.deployed_agents.append(DeployedAgent("solver", "http://solver", sandbox_id=base.sandbox_id,
                                                     sandbox_type=base.sandbox_type))
        return context


def _stored_metadata(store, context) -> dict:
    return store.get(context.instance_id).context["metadata"]


@pytest.fixture
def provider(store, monkeypatch):
    provider = _Provider()
    monkeypatch.setattr(sandbox_provider, "get_sandbox_provider", lambda: provider)
    monkeypatch.setattr(teardown, "build_sandbox_provider", lambda _, **__: provider)
    return provider


def _retried_from_deploy(times: int = 1) -> tuple[Task, _Fails]:
    deploy = DeploySandboxTaskStep(id="deploy", version=1, sandbox_name="box", sandbox_mode="vm")
    flaky = _Fails("flaky", 1, depends_on=["deploy"], times=times,
                   retry_config=RetryConfig(retry_from_step_id="deploy", max_retries=times))
    return Task(id="t", version=1, steps=[deploy, flaky]), flaky


@pytest.mark.asyncio
async def test_a_rollback_terminates_the_sandbox_it_rolled_back_before_the_span_deploys_again(store, provider):
    task, flaky = _retried_from_deploy()

    context = await task.run(context=TaskStepContext())

    assert flaky.attempts == 2
    assert provider.events == [("create", "sb-1"), ("terminate", "sb-1"), ("create", "sb-2")]
    assert context.metadata[TORN_DOWN_KEY] == _stored_metadata(store, context)[TORN_DOWN_KEY] == ["sb-1"]
    assert recorded_still_up(context) == (RecordedSandbox("sb-2", "fake", "sandbox"),)
    report = await teardown_run(context)
    assert (provider.terminated, report.still_up) == (["sb-1", "sb-2"], ())


@pytest.mark.asyncio
async def test_a_later_rollback_keeps_the_sandboxes_an_earlier_one_terminated(store, provider):
    task, flaky = _retried_from_deploy(times=2)

    context = await task.run(context=TaskStepContext())

    assert flaky.attempts == 3
    assert provider.events == [("create", "sb-1"), ("terminate", "sb-1"), ("create", "sb-2"),
                               ("terminate", "sb-2"), ("create", "sb-3")]
    assert _stored_metadata(store, context)[TORN_DOWN_KEY] == ["sb-1", "sb-2"]
    await teardown_run(context)
    assert provider.terminated == ["sb-1", "sb-2", "sb-3"]


@pytest.mark.asyncio
async def test_a_rolled_back_sandbox_whose_record_failed_is_written_by_the_next_rollback_and_not_terminated_again(
        store, provider, monkeypatch, caplog):
    written = TaskInstanceStore.record_torn_down_sync
    calls = []

    def fails_first(self, instance_id, sandbox_ids):
        calls.append(sandbox_ids)
        if len(calls) == 1:
            raise RuntimeError("store down")
        written(self, instance_id, sandbox_ids)

    monkeypatch.setattr(TaskInstanceStore, "record_torn_down_sync", fails_first)
    task, flaky = _retried_from_deploy(times=2)

    with caplog.at_level(logging.WARNING, logger="agent_env.task.store"):
        context = await task.run(context=TaskStepContext())

    assert "Failed to record torn-down sandboxes ['sb-1']" in caplog.text
    assert provider.terminated == ["sb-1", "sb-2"]
    assert _stored_metadata(store, context)[TORN_DOWN_KEY] == ["sb-1", "sb-2"]
    await teardown_run(context)
    assert provider.terminated == ["sb-1", "sb-2", "sb-3"]


@pytest.mark.asyncio
async def test_the_rollback_leaves_a_local_sandboxs_folder_to_the_runs_teardown(store, provider, monkeypatch):
    monkeypatch.setattr(provider, "ON_THIS_MACHINE", True)
    monkeypatch.setattr(teardown, "remove_local_work_dir", lambda sandbox_id: provider.events.append(("remove", sandbox_id)))
    task, _ = _retried_from_deploy()

    context = await task.run(context=TaskStepContext())

    assert provider.events == [("create", "sb-1"), ("terminate", "sb-1"), ("create", "sb-2")]
    await teardown_run(context)
    assert set(provider.events[3:]) == {("remove", "sb-1"), ("terminate", "sb-2"), ("remove", "sb-2")}
    assert provider.terminated == ["sb-1", "sb-2"]


@pytest.mark.asyncio
async def test_a_sandbox_a_surviving_record_names_is_kept(store, provider):
    base = DeploySandboxTaskStep(id="base", version=1, sandbox_name="base", sandbox_mode="vm")
    place = _PlacesAgentOnBase("place", 1, depends_on=["base"])
    flaky = _Fails("flaky", 1, depends_on=["place"], retry_config=RetryConfig(retry_from_step_id="place"))

    context = await Task(id="t", version=1, steps=[base, place, flaky]).run(context=TaskStepContext())

    assert (flaky.attempts, provider.created, provider.terminated) == (2, ["sb-1"], [])
    assert not context.metadata.get(TORN_DOWN_KEY)


@pytest.mark.asyncio
async def test_a_sandbox_the_rollback_fails_to_terminate_is_left_to_the_runs_teardown(store, provider, caplog):
    provider.fail_once.add("sb-1")
    task, flaky = _retried_from_deploy()

    with caplog.at_level(logging.WARNING, logger=teardown.__name__):
        context = await task.run(context=TaskStepContext())

    assert (flaky.attempts, provider.created, provider.terminated) == (2, ["sb-1", "sb-2"], [])
    assert "sb-1 (fake) was not terminated: RuntimeError: terminate refused" in caplog.text
    assert not _stored_metadata(store, context).get(TORN_DOWN_KEY)
    assert {s.sandbox_id for s in recorded_still_up(context)} == {"sb-1", "sb-2"}
    await teardown_run(context)
    assert sorted(provider.terminated) == ["sb-1", "sb-2"]


@pytest.mark.asyncio
async def test_a_terminate_that_hangs_holds_the_span_back_no_longer_than_the_rollback_timeout(store, provider,
                                                                                              monkeypatch):
    provider.hang.add("sb-1")
    monkeypatch.setattr(teardown, "ROLLBACK_TERMINATE_TIMEOUT_SECONDS", 0.2)
    task, flaky = _retried_from_deploy()

    started = time.monotonic()
    context = await task.run(context=TaskStepContext())

    assert time.monotonic() - started < 5
    assert (flaky.attempts, provider.created) == (2, ["sb-1", "sb-2"])
    assert {s.sandbox_id for s in recorded_still_up(context)} == {"sb-1", "sb-2"}


@pytest.mark.asyncio
async def test_a_runner_that_undoes_a_span_itself_terminates_what_it_rolled_back_from_the_stored_context(store,
                                                                                                         provider):
    deploy = DeploySandboxTaskStep(id="deploy", version=1, sandbox_name="box", sandbox_mode="vm")
    context = await Task(id="t", version=1, steps=[deploy]).run(context=TaskStepContext())
    await record_torn_down(context.instance_id, ["sb-0"])

    def audit(before: dict, after: dict) -> ContextUpdateOps:
        reset = {"step_id": "deploy", "rolled_back_sandboxes": _rolled_back_sandboxes(before, after, {})}
        return ContextUpdateOps(sets={"context.metadata.retry_resets": [reset]})

    doc = await undo_steps(context.instance_id, {"deploy"}, extra_ops=audit, bump_epoch=True)
    report = await tear_down_rolled_back(TaskStepContext.from_dict(doc["context"]))

    assert (provider.terminated, report.terminated) == (["sb-1"], (RecordedSandbox("sb-1", "fake", "sandbox"),))
    assert _stored_metadata(store, context)[TORN_DOWN_KEY] == ["sb-0", "sb-1"]
