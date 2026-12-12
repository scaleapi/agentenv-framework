"""``teardown_run``: which sandboxes a finished run's context gives it, through which provider, what it does
when a terminate fails, hangs or is cancelled, and which local work folders it removes."""

from __future__ import annotations

import asyncio
import os
import tempfile
import time

from unittest.mock import AsyncMock, MagicMock

import modal
import pytest

from agent_env.env.env import DeployedEnv, DeployedGatewayEnv
from agent_env.providers.sandbox_providers.modal_sandbox import ModalSandboxProvider
from agent_env.providers.sandbox_providers.local_docker.provider import LocalSandbox, remove_local_work_dir
from agent_env.task import teardown
from agent_env.task.task import _rolled_back_sandboxes
from agent_env.task.teardown import (TORN_DOWN_KEY, RecordedSandbox, TeardownReport, recorded_sandboxes, teardown_added,
                                     teardown_run)
from agent_env.task_step.context import DeployedAgent, DeployedSandbox, TaskStepContext


class _FakeSandbox:
    ON_THIS_MACHINE = False

    def __init__(self, provider, sandbox_id):
        self.provider, self.sandbox_id = provider, sandbox_id

    async def terminate(self):
        behavior = self.provider.log.behaviors.get(self.sandbox_id)
        if behavior == "raise":
            raise RuntimeError("boom")
        if behavior == "hang":
            await asyncio.Event().wait()
        self.provider.log.append((self.provider.name, self.sandbox_id))


class _FakeProvider:
    ON_THIS_MACHINE = False

    def __init__(self, name, log):
        self.name, self.log = name, log

    async def get_sandbox(self, sandbox_id):
        if self.log.behaviors.get(sandbox_id) == "gone":
            raise RuntimeError(f"no sandbox {sandbox_id}")
        return _FakeSandbox(self, sandbox_id)

    async def terminate_sandbox(self, sandbox_id):
        await (await self.get_sandbox(sandbox_id)).terminate()

    async def close(self):
        pass


class _Log(list):
    """The (provider, sandbox_id) terminate log, and how given sandboxes misbehave."""

    def __init__(self):
        super().__init__()
        self.behaviors: dict[str, str] = {}


@pytest.mark.asyncio
@pytest.mark.parametrize("failure", [False, True])
@pytest.mark.parametrize("close_failure", [False, True, "stall"])
async def test_owned_teardown_provider_is_closed(monkeypatch, failure, close_failure):
    provider = MagicMock(ON_THIS_MACHINE=False)
    provider.terminate_sandbox = AsyncMock(side_effect=RuntimeError("denied") if failure else None)
    async def stalled_close():
        await asyncio.Event().wait()

    provider.close = AsyncMock(side_effect=(stalled_close if close_failure == "stall" else
                               RuntimeError("client close failed") if close_failure else None))
    monkeypatch.setattr(teardown, "build_sandbox_provider", lambda _: provider)
    monkeypatch.setattr(teardown, "PROVIDER_CLOSE_TIMEOUT_SECONDS", 0.01)
    operation = teardown.terminate(RecordedSandbox("box", "vercel", "env"))
    if failure:
        with pytest.raises(RuntimeError, match="denied"):
            await asyncio.wait_for(operation, 0.5)
    else:
        await asyncio.wait_for(operation, 0.5)
    provider.close.assert_awaited_once()


@pytest.fixture
def terminated(monkeypatch):
    log = _Log()

    def build(name):
        if name not in {"modal", "modal_vm"}:
            raise ValueError(f"unknown backend {name}")
        return _FakeProvider(name, log)

    monkeypatch.setattr(teardown, "build_sandbox_provider", build)
    monkeypatch.setattr(teardown, "_DEFAULT_PROVIDERS", {
        slot: (lambda slot=slot: _FakeProvider(f"default-{slot}", log)) for slot in ("agent", "env", "sandbox")
    })
    return log


def _context() -> TaskStepContext:
    return TaskStepContext(
        deployed_sandboxes=[DeployedSandbox(sandbox_name="box", sandbox_id="sb-box", sandbox_mode="vm")],
        deployed_envs=[
            DeployedGatewayEnv(
                env_id="shop", env_version=1, gateway_url="http://g", mcp_url="http://m", sandbox_id="sb-gw",
                sandbox_type="modal", sandbox_ids={"service_db": {"orders": "sb-db"}, "modal_vm": "sb-vm"},
            ),
            DeployedEnv(env_id="hosted", env_version=1, mcp_url="http://hosted"),
        ],
        deployed_agents=[
            DeployedAgent(agent_name="solver", api_url="http://a", sandbox_id="sb-solver", sandbox_type="modal"),
            DeployedAgent(agent_name="on-box", api_url="http://b", sandbox_id="sb-box", sandbox_type="modal"),
            DeployedAgent(agent_name="human", api_url="http://h"),
        ],
    )


def _run(context, **kwargs) -> TeardownReport:
    return asyncio.run(teardown_run(context, **kwargs))


def test_every_recorded_sandbox_is_found_once_and_attributed_to_what_made_it():
    assert recorded_sandboxes(_context()) == (
        RecordedSandbox("sb-box", None, "sandbox"),
        RecordedSandbox("sb-gw", "modal", "env"),
        RecordedSandbox("sb-db", "modal", "env"),
        RecordedSandbox("sb-vm", "modal_vm", "env"),
        RecordedSandbox("sb-solver", "modal", "agent"),
    )


def test_the_sandboxes_a_retry_rolled_back_are_found_like_live_ones():
    gone = _rolled_back_sandboxes(_context().to_dict(), TaskStepContext().to_dict(), {})
    rolled_back = TaskStepContext(metadata={"retry_resets": [{"rolled_back_sandboxes": gone}]})
    assert recorded_sandboxes(rolled_back) == recorded_sandboxes(_context())


def _gateway(env_id: str, sandbox_ids: dict) -> DeployedGatewayEnv:
    return DeployedGatewayEnv(env_id=env_id, env_version=1, gateway_url="http://g", sandbox_id="sb-gw",
                              sandbox_type="modal", sandbox_ids=sandbox_ids)


def test_a_rolled_back_env_record_that_shares_a_survivors_sandboxes_names_only_its_own():
    # A gateway names its sandbox and every MCP server deployed so far, so a later env's record holds an earlier one's.
    survivor = _gateway("first", {"gateway": "sb-gw", "mcp_server": {"a": "sb-a"}, "modal_vm": "sb-vm-kept"})
    later = _gateway("later", {"gateway": "sb-gw", "mcp_server": {"a": "sb-a", "b": "sb-b"},
                               "modal_vm": "sb-vm", "service_db": {"orders": "sb-db"}})
    before = TaskStepContext(deployed_envs=[survivor, later]).to_dict()
    after = TaskStepContext(deployed_envs=[survivor]).to_dict()

    gone = _rolled_back_sandboxes(before, after, {})

    rolled_back = TaskStepContext(metadata={"retry_resets": [{"rolled_back_sandboxes": gone}]})
    assert recorded_sandboxes(rolled_back) == (
        RecordedSandbox("sb-b", "modal", "env"),
        RecordedSandbox("sb-vm", "modal_vm", "env"),
        RecordedSandbox("sb-db", "modal", "env"),
    )


def test_an_env_record_whose_sandbox_ids_hold_a_value_of_another_shape_still_yields_its_sandboxes():
    env = _gateway("odd", {"gateway": None, "legacy": ["sb-listed"], "mcp_server": {"a": "sb-a", "b": None}})
    context = TaskStepContext(deployed_envs=[env])
    expected = (RecordedSandbox("sb-gw", "modal", "env"), RecordedSandbox("sb-a", "modal", "env"))

    gone = _rolled_back_sandboxes(context.to_dict(), TaskStepContext().to_dict(), {})

    rolled_back = TaskStepContext(metadata={"retry_resets": [{"rolled_back_sandboxes": gone}]})
    assert recorded_sandboxes(rolled_back) == recorded_sandboxes(context) == expected


def test_each_sandbox_is_terminated_through_its_backend_and_recorded_so_a_second_call_does_nothing(terminated):
    context = _context()

    report = _run(context)

    assert sorted(terminated) == [("default-sandbox", "sb-box"), ("modal", "sb-db"), ("modal", "sb-gw"),
                                  ("modal", "sb-solver"), ("modal_vm", "sb-vm")]
    assert {sandbox.sandbox_id for sandbox in report.terminated} == {"sb-box", "sb-db", "sb-gw", "sb-solver", "sb-vm"}
    assert report.still_up == ()
    assert sorted(context.metadata[TORN_DOWN_KEY]) == ["sb-box", "sb-db", "sb-gw", "sb-solver", "sb-vm"]

    terminated.clear()
    assert _run(context) == TeardownReport()
    assert terminated == []


def test_a_sandbox_a_step_already_tore_down_is_not_terminated_again(terminated):
    context = _context()
    context.metadata[TORN_DOWN_KEY] = ["sb-gw", "sb-db", "sb-vm"]

    report = _run(context)

    assert sorted(sandbox_id for _, sandbox_id in terminated) == ["sb-box", "sb-solver"]
    assert len(report.terminated) == 2


class _Shop:
    pass


@pytest.mark.parametrize("close, logged", [
    ("closes", None),
    ("raises", "env shop wasn't closed (RuntimeError: its driver is gone); its sandboxes are terminated by id"),
    ("hangs", "env shop wasn't closed (timed out after 0.05s)"),
    ("can't", None),
])
def test_the_runs_open_recordings_end_then_each_env_still_up_closes_then_what_stayed_open_registers_then_its_sandboxes_go_by_id(
        terminated, monkeypatch, caplog, close, logged):
    steps = []

    async def close_deployed(deployed, env_class):
        steps.append(("close", deployed.env_id, env_class, list(terminated)))
        if close == "raises":
            raise RuntimeError("its driver is gone")
        if close == "hangs":
            await asyncio.Event().wait()
        if close == "can't":
            raise NotImplementedError

    async def end_open_recordings(context, env_ids):
        steps.append(("end", env_ids, list(terminated)))

    monkeypatch.setattr(teardown, "end_open_recordings", end_open_recordings)
    monkeypatch.setattr(teardown, "close_deployed", close_deployed)
    monkeypatch.setattr(teardown.Env, "get", lambda env_id, version: _Shop())
    monkeypatch.setattr(teardown, "register_open_recordings",
                        lambda context, env_ids: steps.append(("register", env_ids, list(terminated))))
    context = _context()

    report = _run(context, timeout=0.05)

    assert steps == [
        ("end", ["shop", "hosted"], []), ("close", "shop", _Shop, []), ("register", ["shop", "hosted"], []),
    ]
    assert {sandbox.sandbox_id for sandbox in report.terminated} == {"sb-box", "sb-db", "sb-gw", "sb-solver", "sb-vm"}
    assert (logged in caplog.text) if logged else "wasn't closed" not in caplog.text


def test_an_env_class_of_a_plugins_own_closes_itself_and_its_sandboxes_still_go_by_id(terminated, monkeypatch):
    closed = []

    class _Own:
        @classmethod
        async def from_deployed_env(cls, deployed):
            return cls()

        async def close(self):
            closed.append("closed")

    monkeypatch.setattr(teardown.Env, "get", lambda env_id, version: _Own())

    report = _run(_context())

    assert closed == ["closed"]
    assert {sandbox.sandbox_id for sandbox in report.terminated} == {"sb-box", "sb-db", "sb-gw", "sb-solver", "sb-vm"}


def test_an_env_a_step_already_tore_down_is_not_closed_again(terminated, monkeypatch):
    close_deployed = AsyncMock()
    monkeypatch.setattr(teardown, "close_deployed", close_deployed)
    context = _context()
    context.metadata[TORN_DOWN_KEY] = ["sb-gw", "sb-db", "sb-vm"]

    _run(context)

    close_deployed.assert_not_awaited()


@pytest.mark.parametrize("behavior, why", [
    ("raise", "RuntimeError: boom"),
    ("gone", "RuntimeError: no sandbox sb-gw"),
    ("hang", "timed out after 0.05s"),
])
def test_a_terminate_that_fails_is_reported_not_raised_and_the_others_still_go(terminated, behavior, why):
    terminated.behaviors["sb-gw"] = behavior
    context = _context()

    report = _run(context, timeout=0.05)

    assert report.failed == ((RecordedSandbox("sb-gw", "modal", "env"), why),)
    assert report.still_up == (RecordedSandbox("sb-gw", "modal", "env"),)
    assert len(report.terminated) == 4
    assert "sb-gw" not in context.metadata[TORN_DOWN_KEY]


def test_a_record_that_names_its_backend_is_terminated_by_id_and_one_that_doesnt_through_a_handle(
    terminated, monkeypatch,
):
    by_id = []

    async def terminate_sandbox(self, sandbox_id):
        by_id.append((self.name, sandbox_id))

    monkeypatch.setattr(_FakeProvider, "terminate_sandbox", terminate_sandbox)
    context = TaskStepContext(deployed_sandboxes=[
        DeployedSandbox(sandbox_name="named", sandbox_id="sb-named", sandbox_mode="vm", sandbox_type="modal"),
        DeployedSandbox(sandbox_name="unnamed", sandbox_id="sb-unnamed", sandbox_mode="vm"),
    ])

    report = _run(context)

    assert by_id == [("modal", "sb-named")]
    assert terminated == [("default-sandbox", "sb-unnamed")]
    assert {sandbox.sandbox_id for sandbox in report.terminated} == {"sb-named", "sb-unnamed"}


def test_a_modal_sandbox_that_already_finished_is_counted_down_not_reported_up(monkeypatch):
    sb = MagicMock()
    sb.tunnels.aio = AsyncMock(side_effect=modal.exception.ConflictError("Sandbox has already finished with status terminated"))
    sb.terminate.aio = AsyncMock()
    monkeypatch.setattr(modal.Sandbox, "from_id", MagicMock(aio=AsyncMock(return_value=sb)))
    monkeypatch.setattr(ModalSandboxProvider, "_get_client", AsyncMock(return_value=MagicMock()))
    context = TaskStepContext(deployed_sandboxes=[
        DeployedSandbox(sandbox_name="box", sandbox_id="sb-finished", sandbox_mode="container", sandbox_type="modal")])

    report = _run(context)

    assert report.terminated == (RecordedSandbox("sb-finished", "modal", "sandbox"),)
    assert report.still_up == ()
    assert context.metadata[TORN_DOWN_KEY] == ["sb-finished"]
    sb.tunnels.aio.assert_not_called()


def test_cancelling_it_returns_what_it_reached_and_leaves_the_rest(terminated):
    terminated.behaviors["sb-gw"] = "hang"
    context = _context()

    async def cancelled_mid_teardown():
        running = asyncio.ensure_future(teardown_run(context))
        while len(terminated) < 4:
            await asyncio.sleep(0.01)
        running.cancel()
        return await running

    report = asyncio.run(cancelled_mid_teardown())

    assert report.left == (RecordedSandbox("sb-gw", "modal", "env"),)
    assert len(report.terminated) == 4
    assert TeardownReport.skipped(context).left == report.left


def test_a_skipped_teardown_leaves_everything_not_yet_torn_down():
    context = _context()
    context.metadata[TORN_DOWN_KEY] = ["sb-gw"]

    assert [sandbox.sandbox_id for sandbox in TeardownReport.skipped(context).left] == [
        "sb-box", "sb-db", "sb-vm", "sb-solver"]


def _added(before, after) -> TeardownReport:
    return asyncio.run(teardown_added(before, after))


@pytest.fixture
def drained(monkeypatch):
    staging_urls = []

    async def drain_all(namespaces, *, within):
        staging_urls.extend(namespace.staging_url for namespace in namespaces)
        return []

    monkeypatch.setattr(teardown, "drain_all", drain_all)
    return staging_urls


def _changelog(agent_name: str) -> dict:
    return {"agent_name": agent_name, "object_url": f"file:///changelog/{agent_name}",
            "staging_url": f"http://{agent_name}/staging"}


def test_a_steps_teardown_terminates_the_sandbox_it_added_and_leaves_one_from_before_up(terminated):
    box = DeployedSandbox(sandbox_name="box", sandbox_id="sb-box", sandbox_mode="vm", sandbox_type="modal")
    before = TaskStepContext(deployed_sandboxes=[box])
    after = TaskStepContext(
        deployed_sandboxes=[box, DeployedSandbox(sandbox_name="new", sandbox_id="sb-new", sandbox_mode="vm",
                                                 sandbox_type="modal")],
        deployed_agents=[DeployedAgent(agent_name="on-box", api_url="http://b", sandbox_id="sb-box", sandbox_type="modal")],
    )

    report = _added(before, after)

    assert terminated == [("modal", "sb-new")]
    assert report == TeardownReport(terminated=(RecordedSandbox("sb-new", "modal", "sandbox"),))
    assert after.metadata[TORN_DOWN_KEY] == ["sb-new"]


def test_a_steps_teardown_drains_closes_and_ends_recordings_only_for_the_env_and_agent_it_added(
        terminated, drained, monkeypatch):
    steps = []

    async def close_deployed(deployed, env_class):
        steps.append(("close", deployed.env_id))

    async def end_open_recordings(context, env_ids):
        steps.append(("end", env_ids))

    monkeypatch.setattr(teardown, "close_deployed", close_deployed)
    monkeypatch.setattr(teardown, "end_open_recordings", end_open_recordings)
    monkeypatch.setattr(teardown, "register_open_recordings", lambda context, env_ids: steps.append(("register", env_ids)))
    monkeypatch.setattr(teardown.Env, "get", lambda env_id, version: _Shop())
    before = TaskStepContext(
        deployed_envs=[_gateway("old", {})],
        deployed_agents=[DeployedAgent(agent_name="old", api_url="http://old", sandbox_id="sb-old", sandbox_type="modal")],
        metadata={"agent_changelog": [_changelog("old")]},
    )
    after = TaskStepContext.from_dict(before.to_dict())
    after.deployed_envs.append(DeployedGatewayEnv(env_id="new", env_version=1, gateway_url="http://g2",
                                                  sandbox_id="sb-gw2", sandbox_type="modal"))
    after.deployed_agents.append(DeployedAgent(agent_name="new", api_url="http://new", sandbox_id="sb-new",
                                               sandbox_type="modal"))
    after.metadata["agent_changelog"].append(_changelog("new"))

    report = _added(before, after)

    assert drained == ["http://new/staging"]
    assert steps == [("end", ["new"]), ("close", "new"), ("register", ["new"])]
    assert sorted(terminated) == [("modal", "sb-gw2"), ("modal", "sb-new")]
    assert report.still_up == ()


def test_a_steps_teardown_with_nothing_added_takes_nothing_down(terminated, drained, monkeypatch):
    close_deployed = AsyncMock()
    monkeypatch.setattr(teardown, "close_deployed", close_deployed)
    before = _context()
    before.metadata["agent_changelog"] = [_changelog("solver")]

    report = _added(before, TaskStepContext.from_dict(before.to_dict()))

    assert report == TeardownReport()
    assert terminated == [] and drained == []
    close_deployed.assert_not_awaited()


def test_cancelling_a_steps_teardown_while_it_drains_leaves_only_what_the_step_added(terminated, monkeypatch):
    draining = asyncio.Event()

    async def drain_all(namespaces, *, within):
        draining.set()
        await asyncio.Event().wait()

    monkeypatch.setattr(teardown, "drain_all", drain_all)
    box = DeployedSandbox(sandbox_name="box", sandbox_id="sb-box", sandbox_mode="vm", sandbox_type="modal")
    before = TaskStepContext(deployed_sandboxes=[box])
    after = TaskStepContext(deployed_sandboxes=[
        box, DeployedSandbox(sandbox_name="new", sandbox_id="sb-new", sandbox_mode="vm", sandbox_type="modal")])

    async def cancelled_while_draining():
        running = asyncio.ensure_future(teardown_added(before, after))
        await draining.wait()
        running.cancel()
        return await running

    report = asyncio.run(cancelled_while_draining())

    assert report == TeardownReport(left=(RecordedSandbox("sb-new", "modal", "sandbox"),))
    assert terminated == []


def test_a_steps_teardown_does_not_close_an_env_it_added_on_a_gateway_from_before(terminated, monkeypatch):
    close_deployed = AsyncMock()
    monkeypatch.setattr(teardown, "close_deployed", close_deployed)
    monkeypatch.setattr(teardown.Env, "get", lambda env_id, version: _Shop())
    first = _gateway("first", {"gateway": "sb-gw", "mcp_server": {"a": "sb-a"}})
    later = _gateway("later", {"gateway": "sb-gw", "mcp_server": {"a": "sb-a", "b": "sb-b"}})

    report = _added(TaskStepContext(deployed_envs=[first]), TaskStepContext(deployed_envs=[first, later]))

    close_deployed.assert_not_awaited()
    assert terminated == [("modal", "sb-b")]
    assert report.terminated == (RecordedSandbox("sb-b", "modal", "env"),)


@pytest.fixture
def sandbox_root(tmp_path, monkeypatch):
    root = tmp_path / "sandboxes"
    monkeypatch.setenv("AGENT_ENV_LOCAL_SANDBOX_DIR", str(root))
    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path / "tmp"))
    (tmp_path / "tmp").mkdir()
    return root


def test_a_local_sandbox_is_brought_down_and_its_work_folder_removed(sandbox_root):
    sandbox = LocalSandbox()
    (sandbox.work_dir / "greeting").mkdir()
    (sandbox.work_dir / "greeting/hello.txt").write_text("hello")
    context = TaskStepContext(deployed_sandboxes=[
        DeployedSandbox(sandbox_name="box", sandbox_id=sandbox.sandbox_id, sandbox_mode="vm", sandbox_type="local")])

    report = _run(context)

    assert report.terminated == (RecordedSandbox(sandbox.sandbox_id, "local", "sandbox"),)
    assert list(sandbox_root.iterdir()) == []


def test_a_reattached_local_agent_has_its_container_and_work_folder_removed(sandbox_root, monkeypatch):
    agent = LocalSandbox()
    (agent.work_dir / ".agent-container-mode").write_text(agent.container_name)
    scripts = []

    async def record(self, script, *, max_retries=0):
        scripts.append(script)
        return ""

    monkeypatch.setattr(LocalSandbox, "exec_script", record)
    async def listed(self, *args):
        return (0, self.container_name, "")
    monkeypatch.setattr(LocalSandbox, "exec_with_output", listed)
    context = TaskStepContext(deployed_agents=[
        DeployedAgent(agent_name="solver", api_url="http://agent", sandbox_id=agent.sandbox_id, sandbox_type="local")])

    report = _run(context)

    assert report.terminated == (RecordedSandbox(agent.sandbox_id, "local", "agent"),)
    assert scripts == [f"docker rm -f {agent.container_name} >/dev/null"]
    assert list(sandbox_root.iterdir()) == []


@pytest.mark.parametrize("failure", ["list", "remove", "network"])
def test_local_docker_refusal_retains_folder_and_retry_removes_it(sandbox_root, tmp_path, monkeypatch, failure):
    agent = LocalSandbox()
    (agent.work_dir / ".agent-container-mode").write_text(agent.container_name)
    if failure == "network":
        (agent.work_dir / ".closed-network").write_text("closed-owned")
    bindir = tmp_path / "bin"
    bindir.mkdir()
    docker = bindir / "docker"
    permit, alive = tmp_path / "permit", tmp_path / "alive"
    alive.touch()
    docker.write_text(
        f"#!/bin/sh\n"
        f"if [ ! -f '{permit}' ] && [ \"$1\" = '{'rm' if failure == 'remove' else 'network' if failure == 'network' else 'ps'}' ]; then "
        "echo 'daemon unavailable' >&2; exit 1; fi\n"
        f"if [ \"$1\" = ps ] && [ -f '{alive}' ]; then echo owned-container; fi\n"
        f"if [ \"$1\" = rm ]; then rm -f '{alive}'; fi\n"
        "exit 0\n"
    )
    docker.chmod(0o755)
    monkeypatch.setenv("PATH", f"{bindir}:{os.environ['PATH']}")
    context = TaskStepContext(deployed_agents=[
        DeployedAgent(agent_name="solver", api_url="http://agent", sandbox_id=agent.sandbox_id, sandbox_type="local")])

    failed = _run(context)

    assert agent.work_dir.is_dir()
    assert alive.exists() is (failure != "network")
    assert [entry.sandbox_id for entry in failed.still_up] == [agent.sandbox_id]
    assert agent.sandbox_id not in context.metadata.get(TORN_DOWN_KEY, [])
    permit.touch()
    retried = _run(context)
    assert retried.terminated == (RecordedSandbox(agent.sandbox_id, "local", "agent"),)
    assert not agent.work_dir.exists() and not alive.exists()


def test_a_slow_folder_removal_does_not_count_against_the_terminate_timeout(sandbox_root, monkeypatch):
    sandbox = LocalSandbox()
    context = TaskStepContext(deployed_sandboxes=[
        DeployedSandbox(sandbox_name="box", sandbox_id=sandbox.sandbox_id, sandbox_mode="vm", sandbox_type="local")])
    removed = []

    def slow_remove(sandbox_id):
        time.sleep(0.3)
        removed.append(sandbox_id)

    async def terminate(self):
        pass

    monkeypatch.setattr(LocalSandbox, "terminate", terminate)
    monkeypatch.setattr(teardown, "remove_local_work_dir", slow_remove)

    report = _run(context, timeout=0.1)

    assert report.terminated == (RecordedSandbox(sandbox.sandbox_id, "local", "sandbox"),)
    assert removed == [sandbox.sandbox_id]


def test_a_local_sandbox_a_step_already_tore_down_still_has_its_folder_removed(sandbox_root):
    sandbox = LocalSandbox()
    context = TaskStepContext(
        deployed_sandboxes=[DeployedSandbox(sandbox_name="box", sandbox_id=sandbox.sandbox_id, sandbox_mode="vm",
                                            sandbox_type="local")],
        metadata={TORN_DOWN_KEY: [sandbox.sandbox_id]},
    )

    assert _run(context) == TeardownReport()
    assert list(sandbox_root.iterdir()) == []


def test_only_a_real_folder_directly_under_the_sandbox_root_is_removed(sandbox_root, tmp_path):
    kept = LocalSandbox()
    legacy = tmp_path / "tmp" / "agent-env-local-legacy1-abc"
    legacy.mkdir()
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    (elsewhere / "precious.txt").write_text("keep me")
    os.symlink(elsewhere, sandbox_root / "agent-env-local-linked1-abc")

    assert remove_local_work_dir("local-legacy1") is None
    assert remove_local_work_dir("local-linked1") is None
    assert remove_local_work_dir("local-missing") is None
    assert legacy.is_dir()
    assert (elsewhere / "precious.txt").read_text() == "keep me"
    assert remove_local_work_dir(kept.sandbox_id) == kept.work_dir
    assert not kept.work_dir.exists()


def test_a_work_folder_that_cant_be_removed_is_reported_not_swallowed(sandbox_root, monkeypatch):
    sandbox = LocalSandbox()
    context = TaskStepContext(deployed_sandboxes=[
        DeployedSandbox(sandbox_name="box", sandbox_id=sandbox.sandbox_id, sandbox_mode="vm", sandbox_type="local")])

    def refuse(sandbox_id):
        raise PermissionError("owned by root")

    monkeypatch.setattr(teardown, "remove_local_work_dir", refuse)

    report = _run(context)

    assert report.terminated == ()
    assert report.failed == ((RecordedSandbox(sandbox.sandbox_id, "local", "sandbox"),
                              "terminated, but its work folder wasn't removed: owned by root"),)
    assert context.metadata[TORN_DOWN_KEY] == [sandbox.sandbox_id]
