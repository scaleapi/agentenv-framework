"""Unit tests for RunDockerContainerTaskStep: its fields, its build context, and an image it runs as it is."""

from __future__ import annotations

import asyncio
import hashlib
import io
import json
import zipfile
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from agent_env.artifact.artifacts.docker_image import DockerImageArtifact
from agent_env.config import set_object_store
from agent_env.providers.sandbox_providers import sandbox_provider
from agent_env.providers.sandbox_providers.deployed import SandboxImage, recording
from agent_env.providers.sandbox_providers.local_docker.provider import LocalSandbox
from agent_env.providers.sandbox_providers.sandbox import ImageSource, RanImage, VmSandbox
from agent_env.task_step.context import DeployedSandbox, TaskStepContext
from agent_env.task_step.task_steps import run_docker_container
from agent_env.task_step.task_steps.run_docker_container import (
    RunDockerContainerTaskStep as Step,
)
from tst.unit.store.fakes import FakeObjectStore


def _step(**kw):
    base = dict(
        id="s", version=None, sandbox_name="h",
        docker_context_artifact_id="u", docker_context_artifact_version=1,
        container_name="c",
    )
    base.update(kw)
    return Step(**base)


def test_keep_alive_and_command_override_mutually_exclusive():
    with pytest.raises(ValueError, match="not both"):
        _step(command_override="sleep infinity", keep_alive_with_base_command=True)


def test_keep_alive_roundtrips():
    step = _step(keep_alive_with_base_command=True)
    restored = Step.from_dict(step.to_dict())
    assert restored.keep_alive_with_base_command is True


def test_default_keep_alive_false():
    assert _step().keep_alive_with_base_command is False


@pytest.mark.parametrize("entrypoint,cmd,expected", [
    (["/bin/sh", "-c"], ["postgres -D /data"], ["/bin/sh", "-c", "postgres -D /data"]),
    (None, ["node", "server.js"], ["node", "server.js"]),
    (["/entry.sh"], None, ["/entry.sh"]),
    (None, None, []),
])
@pytest.mark.asyncio
async def test_inspect_base_command_combines_entrypoint_and_cmd(entrypoint, cmd, expected):
    import json

    class _FakeSandbox:
        async def exec_script(self, _script):
            ep = json.dumps(entrypoint) if entrypoint is not None else "null"
            cm = json.dumps(cmd) if cmd is not None else "null"
            return f"{ep}|{cm}\n"

    got = await _step()._inspect_base_command(_FakeSandbox(), "img:latest")
    assert got == expected


def test_network_and_ready_command_roundtrip():
    step = Step(
        id="s", version=None, sandbox_name="vm", docker_context_artifact_id="ctx",
        container_name="pg", network="task-net", ready_command="pg_isready -U agentenv",
    )
    restored = Step.from_dict(step.to_dict())
    assert restored.network == "task-net"
    assert restored.ready_command == "pg_isready -U agentenv"


def test_network_defaults_none():
    step = Step(
        id="s", version=None, sandbox_name="vm", docker_context_artifact_id="ctx",
    )
    assert step.network is None and step.ready_command is None
    assert Step.from_dict(step.to_dict()).network is None


def test_extra_networks_roundtrip():
    step = _step(network="dmz", extra_networks=["corp", "restricted"])
    restored = Step.from_dict(step.to_dict())
    assert restored.network == "dmz"
    assert restored.extra_networks == ["corp", "restricted"]


def test_extra_networks_defaults_empty():
    step = _step()
    assert step.extra_networks == []
    # None is normalized to an empty list on the way in and back out
    assert Step.from_dict(_step(extra_networks=None).to_dict()).extra_networks == []


def test_extra_networks_rejects_netns_modes():
    # host / none / container:<name> can't be attached with `docker network connect`
    for bad in ("host", "none", "container:estate"):
        with pytest.raises(ValueError, match="extra_networks"):
            _step(extra_networks=[bad])


def test_extra_networks_allows_bridge_and_user_bridges():
    step = _step(extra_networks=["dmz", "bridge"])
    assert step.extra_networks == ["dmz", "bridge"]


def test_device_and_cap_fields_roundtrip():
    step = _step(devices=["/dev/kvm", "/dev/net/tun"], cap_add=["NET_ADMIN"],
                 privileged=True, volumes=["/data:/storage"], shm_size="2g")
    restored = Step.from_dict(step.to_dict())
    assert restored.devices == ["/dev/kvm", "/dev/net/tun"]
    assert restored.cap_add == ["NET_ADMIN"]
    assert restored.privileged is True
    assert restored.volumes == ["/data:/storage"]
    assert restored.shm_size == "2g"


def test_device_fields_default_empty():
    step = _step()
    assert step.devices == [] and step.cap_add == [] and step.volumes == []
    assert step.privileged is False and step.shm_size is None
    # None normalizes to empty lists through a to_dict/from_dict roundtrip
    restored = Step.from_dict(_step(devices=None, cap_add=None, volumes=None).to_dict())
    assert restored.devices == [] and restored.cap_add == [] and restored.volumes == []


class _StagingSandbox:
    def __init__(self):
        self.loaded: list[tuple[str, str]] = []
        self.scripts: list[str] = []

    async def load_object_file(self, url, destination_path):
        self.loaded.append((url, destination_path))

    async def exec_script(self, script):
        self.scripts.append(script)
        return ""


@pytest.fixture
def fake_store():
    store = FakeObjectStore()
    set_object_store(store)
    return store


@pytest.mark.asyncio
async def test_a_context_zip_in_the_configured_store_loads_through_the_store(fake_store):
    """Recognised by the store, not by an s3:// prefix; a '#' in the key is kept."""
    url = fake_store.object_url("contexts/build#2.zip")
    sandbox = _StagingSandbox()

    await Step._stage_zip_from_url(sandbox, url, "/work")

    assert sandbox.loaded == [(url, "/work/_context.zip")]
    assert len(sandbox.scripts) == 1 and sandbox.scripts[0].startswith("unzip ")


@pytest.mark.asyncio
async def test_a_context_zip_from_a_non_s3_store_unpacks_in_a_real_local_sandbox(fake_store, tmp_path):
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as archive:
        archive.writestr("Dockerfile", "FROM scratch\n")
    url = fake_store.put("contexts/build#2.zip", buffer.getvalue())

    await Step._stage_zip_from_url(LocalSandbox(work_dir=tmp_path / "work"), url, "/app/ctx")

    assert (tmp_path / "work" / "ctx" / "Dockerfile").read_text() == "FROM scratch\n"
    assert not (tmp_path / "work" / "ctx" / "_context.zip").exists()


@pytest.mark.asyncio
async def test_an_https_context_zip_is_fetched_with_curl(fake_store):
    sandbox = _StagingSandbox()

    await Step._stage_zip_from_url(sandbox, "https://example.test/ctx.zip?sig=1", "/work")

    assert sandbox.loaded == []
    assert sandbox.scripts[0].startswith("curl ") and "https://example.test/ctx.zip?sig=1" in sandbox.scripts[0]


@pytest.mark.asyncio
async def test_a_context_url_outside_the_stores_own_root_is_still_read_through_the_store(fake_store):
    """The store reaches whatever its backend can, another bucket say; callers don't pre-filter."""
    sandbox = _StagingSandbox()

    await Step._stage_zip_from_url(sandbox, "fake://shared/ctx.zip", "/work")

    assert sandbox.loaded == [("fake://shared/ctx.zip", "/work/_context.zip")]


@pytest.mark.asyncio
async def test_a_context_url_without_a_scheme_is_refused(fake_store):
    sandbox = _StagingSandbox()

    with pytest.raises(ValueError, match="must be an object store url or an http"):
        await Step._stage_zip_from_url(sandbox, "contexts/ctx.zip", "/work")
    assert sandbox.loaded == [] and sandbox.scripts == []


@pytest.mark.asyncio
async def test_a_store_context_that_is_not_a_zip_is_refused(fake_store):
    sandbox = _StagingSandbox()

    with pytest.raises(NotImplementedError, match="tar archives"):
        await Step._stage_zip_from_url(sandbox, fake_store.object_url("ctx.tar.gz"), "/work")
    with pytest.raises(ValueError, match="Unsupported archive format"):
        await Step._stage_zip_from_url(sandbox, fake_store.object_url("ctx.bin"), "/work")
    assert sandbox.loaded == []


class _RunSandbox:
    sandbox_id = "local-1"

    def scoped_name(self, name):
        return name

    def host_port(self, port):
        return port

    def __init__(self, extra_hosts: tuple[str, ...] = ()):
        self.scripts: list[str] = []
        self.extra_hosts = extra_hosts

    async def exec_script(self, script):
        self.scripts.append(script)
        return ""


@pytest.mark.asyncio
async def test_what_it_starts_is_labeled_with_its_sandbox(monkeypatch):
    """A local sandbox shares the laptop's Docker, so it finds what to remove at teardown by this label."""
    sandbox = _RunSandbox()
    monkeypatch.setattr(sandbox_provider, "build_sandbox_provider",
                        lambda _type: SimpleNamespace(get_sandbox=AsyncMock(return_value=sandbox)))
    monkeypatch.setattr(Step, "_stage_from_universe", AsyncMock(return_value=SimpleNamespace(id="u", version=1)))
    context = TaskStepContext(deployed_sandboxes=[
        DeployedSandbox(sandbox_name="h", sandbox_id="local-1", sandbox_mode="vm", sandbox_type="local"),
    ])

    await _step(network="task-net").execute(context)

    for command in ("docker build", "docker run -d", "docker network create"):
        (script,) = [s for s in sandbox.scripts if command in s]
        assert "--label agentenv.sandbox=local-1" in script, command


@pytest.mark.asyncio
@pytest.mark.parametrize("extra_hosts", [(), ("host.docker.internal:host-gateway",)])
async def test_what_it_starts_maps_the_sandboxs_extra_hosts(monkeypatch, extra_hosts):
    """On Linux a local sandbox maps host.docker.internal, so the container reaches URLs on this machine."""
    sandbox = _RunSandbox(extra_hosts)
    monkeypatch.setattr(sandbox_provider, "build_sandbox_provider",
                        lambda _type: SimpleNamespace(get_sandbox=AsyncMock(return_value=sandbox)))
    monkeypatch.setattr(Step, "_stage_from_universe", AsyncMock(return_value=SimpleNamespace(id="u", version=1)))
    context = TaskStepContext(deployed_sandboxes=[
        DeployedSandbox(sandbox_name="h", sandbox_id="local-1", sandbox_mode="vm", sandbox_type="local"),
    ])

    await _step().execute(context)

    (run,) = [s for s in sandbox.scripts if "docker run -d" in s]
    assert ("--add-host host.docker.internal:host-gateway" in run) is bool(extra_hosts)


_BUILT = "build:sha256:" + hashlib.sha256(json.dumps(["u", 1, "Dockerfile", {}], sort_keys=True).encode()).hexdigest()


class _RunVm(VmSandbox):
    """A VM sandbox whose Docker daemon names the image of each container it's asked about ``image`` at ``sha256:ran``."""

    type, sandbox_id, tunnel_urls, vnc_url, mode = "local", "local-1", {}, None, "vm"

    def __init__(self, image: str):
        self.image, self.scripts, self.inspected = image, [], []

    async def exec_script(self, script):
        self.scripts.append(script)
        return ""

    async def exec_with_output(self, *args):
        self.inspected.append(args[-1] if args[2] == "inspect" else args[1])
        if args[2] == "info":
            return 0, '[["Backing Filesystem","extfs"]]\n', ""
        return 0, f"/{args[-1]}\t\t{self.image}\tsha256:ran\n", ""

    async def terminate(self):
        pass


@pytest.mark.asyncio
async def test_an_image_built_from_a_context_url_has_no_identity_as_nothing_fixes_what_it_holds(monkeypatch):
    sandbox = _RunVm("c:latest")
    monkeypatch.setattr(sandbox_provider, "build_sandbox_provider",
                        lambda _type: SimpleNamespace(get_sandbox=AsyncMock(return_value=sandbox)))
    monkeypatch.setattr(Step, "_stage_zip_from_url", AsyncMock())
    context = TaskStepContext(deployed_sandboxes=[
        DeployedSandbox(sandbox_name="h", sandbox_id="local-1", sandbox_mode="vm", sandbox_type="local"),
    ])

    with recording() as noted:
        await _step(docker_context_artifact_id=None, docker_context_url="https://example.com/ctx.zip").execute(context)

    assert noted.images == [SandboxImage("local-1", "c", RanImage("c:latest", "sha256:ran", ImageSource.DOCKER))]


@pytest.mark.asyncio
@pytest.mark.parametrize("artifact", [None, DockerImageArtifact(id="img", description="d", image_name="img:v1",
                                                                source_digest="sha256:src")], ids=["built", "artifact"])
async def test_the_image_its_container_runs_is_noted_by_its_container_with_its_artifacts_identity(monkeypatch, artifact):
    sandbox = _RunVm(artifact.image_name if artifact else "c:latest")
    monkeypatch.setattr(sandbox_provider, "build_sandbox_provider",
                        lambda _type: SimpleNamespace(get_sandbox=AsyncMock(return_value=sandbox)))
    monkeypatch.setattr(Step, "_stage_from_universe", AsyncMock(return_value=SimpleNamespace(id="u", version=1)))
    monkeypatch.setattr(Step, "_load_image", AsyncMock(return_value=artifact))
    step = _step(**({"docker_context_artifact_id": None, "image_artifact_id": "img"} if artifact else {}))
    context = TaskStepContext(deployed_sandboxes=[
        DeployedSandbox(sandbox_name="h", sandbox_id="local-1", sandbox_mode="vm", sandbox_type="local"),
    ])

    with recording() as noted:
        await step.execute(context)

    identity = artifact.image_identity if artifact else _BUILT
    assert sandbox.inspected == ["docker", "c"]
    assert noted.images == [SandboxImage("local-1", "c", RanImage(sandbox.image, "sha256:ran", ImageSource.DOCKER, identity))]


def test_an_image_artifact_roundtrips_in_place_of_a_build_context():
    step = Step(id="s", version=None, sandbox_name="h", image_artifact_id="ota-task-7", image_artifact_version=3)

    restored = Step.from_dict(step.to_dict())

    assert (restored.image_artifact_id, restored.image_artifact_version) == ("ota-task-7", 3)
    assert restored.config_problems() == []


@pytest.mark.parametrize("sources", [
    {"image_artifact_id": "img", "docker_context_artifact_id": "u"},
    {"image_artifact_id": "img", "docker_context_url": "https://example.com/ctx.zip"},
    {"docker_context_artifact_id": "u", "docker_context_url": "https://example.com/ctx.zip"},
], ids=["image-and-context", "image-and-url", "context-and-url"])
def test_a_step_naming_two_sources_is_refused(sources):
    with pytest.raises(ValueError, match="Pass one of `image_artifact_id`, `docker_context_artifact_id` and"):
        Step(id="s", version=None, sandbox_name="h", **sources)


@pytest.mark.parametrize(("build_only", "named"), [
    ({"image_tag": "task:latest"}, "image_tag"),
    ({"build_args": {"PY": "3.12"}}, "build_args"),
    ({"image_tag": "task:latest", "build_args": {"PY": "3.12"}}, "image_tag and build_args"),
    ({"build_timeout_sec": 600}, "build_timeout_sec"),
])
def test_build_options_beside_an_image_artifact_are_a_config_problem(build_only, named):
    step = Step(id="s", version=None, sandbox_name="h", image_artifact_id="img", **build_only)

    assert step.config_problems() == [f"run_docker_container 's': {named} only apply to a build, and "
                                      "image_artifact_id names an image it runs as it is"]


class _ImageSandbox(_RunSandbox):
    def __init__(self):
        super().__init__()
        self.loaded_images: list = []

    async def load_docker_images(self, artifacts):
        self.loaded_images.extend(artifacts)


@pytest.mark.asyncio
async def test_an_image_artifact_is_put_on_the_sandbox_and_run_with_nothing_staged_or_built(monkeypatch):
    sandbox, image, got = _ImageSandbox(), SimpleNamespace(image_name="ota/task-7:base", image_identity=None), []
    monkeypatch.setattr(run_docker_container, "DockerImageArtifact",
                        SimpleNamespace(get=lambda id, version: got.append((id, version)) or image))
    monkeypatch.setattr(sandbox_provider, "build_sandbox_provider",
                        lambda _type: SimpleNamespace(get_sandbox=AsyncMock(return_value=sandbox)))
    context = TaskStepContext(deployed_sandboxes=[
        DeployedSandbox(sandbox_name="h", sandbox_id="local-1", sandbox_mode="vm", sandbox_type="local"),
    ])

    await Step(id="s", version=None, sandbox_name="h", image_artifact_id="ota-task-7", image_artifact_version=3,
               container_name="task", command_override="sleep infinity").execute(context)

    assert got == [("ota-task-7", 3)] and sandbox.loaded_images == [image]
    assert not [s for s in sandbox.scripts if "docker build" in s or "docker-context" in s]
    (run,) = [s for s in sandbox.scripts if "docker run -d" in s]
    assert run.endswith(" ota/task-7:base sleep infinity")
    assert context.metadata["deployed_docker_containers"][0]["image_tag"] == "ota/task-7:base"


def test_a_build_timeout_roundtrips_and_a_step_without_one_writes_none():
    assert Step.from_dict(_step(build_timeout_sec=1800).to_dict()).build_timeout_sec == 1800
    assert "build_timeout_sec" not in _step().to_dict()
    assert Step.from_dict(_step().to_dict()).build_timeout_sec is None


@pytest.mark.parametrize("source", [{}, {"docker_context_artifact_id": None, "image_artifact_id": "img"}],
                         ids=["build", "image-artifact"])
@pytest.mark.parametrize("value", [0, -1, True, False, "", "600", float("inf"), float("nan")])
def test_a_build_timeout_that_isnt_a_positive_number_of_seconds_is_a_config_problem(value, source):
    step = Step.from_dict(_step(build_timeout_sec=value, **source).to_dict())

    assert (f"run_docker_container 's': build_timeout_sec must be a positive number of seconds, not {value!r}"
            in step.config_problems())


class _BuildSandbox(_RunSandbox):
    """Each ``docker build`` takes the next of ``builds``: seconds it runs, or an error it fails with."""

    def __init__(self, *builds):
        super().__init__()
        self.builds, self.cancelled = list(builds), 0

    async def exec_script(self, script):
        self.scripts.append(script)
        if "docker build" in script:
            build = self.builds.pop(0)
            if isinstance(build, Exception):
                raise build
            try:
                await asyncio.sleep(build)
            except asyncio.CancelledError:
                self.cancelled += 1
                raise
        return ""


def _on(monkeypatch, sandbox) -> TaskStepContext:
    monkeypatch.setattr(sandbox_provider, "build_sandbox_provider",
                        lambda _type: SimpleNamespace(get_sandbox=AsyncMock(return_value=sandbox)))
    monkeypatch.setattr(Step, "_stage_from_universe", AsyncMock(return_value=SimpleNamespace(id="u", version=1)))
    return TaskStepContext(deployed_sandboxes=[
        DeployedSandbox(sandbox_name="h", sandbox_id="local-1", sandbox_mode="vm", sandbox_type="local"),
    ])


@pytest.mark.asyncio
@pytest.mark.parametrize("builds", [(30,), (RuntimeError("no match for platform in manifest"), 30)],
                         ids=["build", "amd64-fallback"])
async def test_a_build_past_its_timeout_is_cancelled_and_fails_the_step_naming_the_build_and_the_limit(monkeypatch,
                                                                                                    builds):
    sandbox = _BuildSandbox(*builds)
    context = _on(monkeypatch, sandbox)

    with pytest.raises(TimeoutError, match=r"^run_docker_container 's': building 'c:latest' from Dockerfile ran past "
                                           r"build_timeout_sec, 0\.05s$"):
        await _step(build_timeout_sec=0.05).execute(context)

    assert sandbox.cancelled == 1
    assert not [s for s in sandbox.scripts if "docker run" in s] and "deployed_docker_containers" not in context.metadata


@pytest.mark.asyncio
async def test_a_step_with_a_build_timeout_it_cant_use_is_refused_before_it_builds(monkeypatch):
    sandbox = _BuildSandbox(0.01)

    with pytest.raises(ValueError, match="build_timeout_sec must be a positive number of seconds, not -1$"):
        await _step(build_timeout_sec=-1).execute(_on(monkeypatch, sandbox))

    assert not sandbox.scripts


@pytest.mark.asyncio
@pytest.mark.parametrize("build_timeout_sec", [None, 5])
async def test_a_build_within_its_timeout_or_with_none_runs_the_container(monkeypatch, build_timeout_sec):
    sandbox = _BuildSandbox(0.01)

    await _step(build_timeout_sec=build_timeout_sec).execute(_on(monkeypatch, sandbox))

    assert [s for s in sandbox.scripts if "docker run -d" in s] and sandbox.cancelled == 0


@pytest.mark.asyncio
@pytest.mark.parametrize("build_timeout_sec", [None, 60])
async def test_a_timeout_the_build_raises_itself_is_not_reported_as_the_steps_limit(monkeypatch, build_timeout_sec):
    sandbox = _BuildSandbox(TimeoutError("the provider's exec timed out"))

    with pytest.raises(TimeoutError, match="^the provider's exec timed out$"):
        await _step(build_timeout_sec=build_timeout_sec).execute(_on(monkeypatch, sandbox))
