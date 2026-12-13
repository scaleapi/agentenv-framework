"""The images a sandbox's containers run are noted for the run that deploys them: as a VM sandbox's Docker daemon names
them, else as its provider booted them, else as the deploy asked for them, each keeping the identity its artifact gives
it. Nothing is looked up outside a run, and a lookup that fails never fails the deploy: it notes what was asked for."""

import asyncio

import pytest

from agent_env.artifact.artifacts.docker_image import DockerImageArtifact
from agent_env.providers.sandbox_providers import images
from agent_env.providers.sandbox_providers.deployed import SandboxImage, recording
from agent_env.providers.sandbox_providers.images import asked, note_compose_images, note_image, of_artifact
from agent_env.providers.sandbox_providers.sandbox import ImageSource, RanImage, Sandbox, VmSandbox

pytestmark = pytest.mark.asyncio

PINNED = "registry.example/solver@sha256:" + "a" * 64
DOCKER = ImageSource.DOCKER


class _Vm(VmSandbox):
    """A VM sandbox whose Docker host answers each command with the next of ``answers``, keeping the commands."""

    type = "vm"

    def __init__(self, *answers):
        self.sandbox_id, self.tunnel_urls, self.vnc_url, self.mode = "vm-1", {}, None, "vm"
        self.answers, self.commands = list(answers), []

    async def exec_with_output(self, *args):
        self.commands.append(args)
        answer = self.answers.pop(0)
        if isinstance(answer, BaseException):
            raise answer
        return answer

    async def terminate(self):
        pass


class _Container(Sandbox):
    type = "container"

    def __init__(self, booted=None):
        self.sandbox_id, self.tunnel_urls, self.vnc_url, self.mode = "c-1", {}, None, "container"
        self.booted_image = booted

    async def terminate(self):
        pass


def test_a_reference_names_a_digest_only_when_its_pinned():
    assert asked(PINNED, "source:s") == RanImage(PINNED, "sha256:" + "a" * 64, ImageSource.PINNED, "source:s")
    assert asked("registry.example/solver:v3") == RanImage("registry.example/solver:v3")


def test_an_artifacts_image_is_asked_for_by_its_name_with_its_identity():
    built = DockerImageArtifact(id="solver", description="d", image_name="solver:v3", source_digest="sha256:src")
    published = built.model_copy(update={"source_digest": None, "image_digest": "sha256:" + "b" * 64})

    assert of_artifact(built) == RanImage("solver:v3", identity="source:sha256:src")
    assert of_artifact(published) == RanImage("solver:v3", identity="registry:sha256:" + "b" * 64)


async def test_nothing_is_looked_up_outside_a_run():
    sandbox = _Vm()

    await note_image(sandbox, "agent", asked(PINNED))
    await note_compose_images(sandbox, ["docker", "compose"], {"gateway": asked("gw:v1")})

    assert sandbox.commands == []


async def test_a_vm_sandboxs_container_is_noted_as_its_docker_daemon_names_its_image_with_its_identity():
    sandbox = _Vm((0, "/agent-api\t\tsolver:v3\tsha256:built\n", ""))

    with recording() as noted:
        await note_image(sandbox, "agent", asked("solver:v3", "source:s"))

    assert sandbox.commands[0][-1] == "agent-api"
    assert noted.images == [SandboxImage("vm-1", "agent", RanImage("solver:v3", "sha256:built", DOCKER, "source:s"))]


async def test_a_container_of_its_own_name_on_a_vm_sandbox_is_the_one_looked_up():
    sandbox = _Vm((0, "/task-box\t\tbox:latest\tsha256:box\n", ""))

    with recording() as noted:
        await note_image(sandbox, "task", asked("box:latest"), container="task-box")

    assert sandbox.commands[0][-1] == "task-box"
    assert noted.images == [SandboxImage("vm-1", "task", RanImage("box:latest", "sha256:box", DOCKER))]


async def test_each_service_of_a_compose_stack_is_noted_by_its_service_name_with_the_identity_it_was_asked_with():
    sandbox = _Vm((0, "c1\nc2\n", ""), (0, "/stack-gateway-1\tgateway\tgw:v1\tsha256:g\n/stack-email-1\temail\tmail:v1\tsha256:e\n", ""))

    with recording() as noted:
        await note_compose_images(sandbox, ["docker", "compose", "-p", "stack"],
                                  {"gateway": asked("gw:v1", "source:gw"), "email": asked("mail:v1")})

    assert sandbox.commands[0] == ("sudo", "docker", "compose", "-p", "stack", "ps", "-a", "-q")
    assert sandbox.commands[1][-2:] == ("c1", "c2")
    assert [(i.service, i.image) for i in noted.images] == [
        ("gateway", RanImage("gw:v1", "sha256:g", DOCKER, "source:gw")), ("email", RanImage("mail:v1", "sha256:e", DOCKER))]


async def test_a_service_gone_before_its_inspect_is_noted_as_asked_for_and_the_rest_as_found():
    sandbox = _Vm((0, "c1\nc2\n", ""), (1, "/stack-gateway-1\tgateway\tgw:v1\tsha256:g\n", "Error: No such object: c2"))

    with recording() as noted:
        await note_compose_images(sandbox, ["docker", "compose"], {"gateway": asked("gw:v1"), "email": asked("mail:v1")})

    assert [(i.service, i.image) for i in noted.images] == [
        ("gateway", RanImage("gw:v1", "sha256:g", DOCKER)), ("email", RanImage("mail:v1"))]


@pytest.mark.parametrize("answer", [(1, "", "no such container"), RuntimeError("exec dropped")],
                         ids=["inspect fails", "exec fails"])
async def test_a_lookup_that_fails_notes_what_was_asked_for_with_a_warning(answer, caplog):
    with recording() as noted:
        await note_image(_Vm(answer), "agent", asked(PINNED, "source:s"))

    assert noted.images == [SandboxImage("vm-1", "agent", asked(PINNED, "source:s"))]
    assert "couldn't be read" in caplog.text


async def test_a_compose_lookup_that_fails_notes_every_service_as_asked_for_with_a_warning(caplog):
    with recording() as noted:
        await note_compose_images(_Vm((1, "", "no such project")), ["docker", "compose"],
                                  {"gateway": asked("gw:v1", "source:gw"), "email": asked("mail:v1")})

    assert [(i.service, i.image) for i in noted.images] == [
        ("gateway", asked("gw:v1", "source:gw")), ("email", asked("mail:v1"))]
    assert "noted as asked for" in caplog.text


async def test_a_lookup_that_outlasts_its_time_notes_what_was_asked_for(monkeypatch):
    class _Hangs(_Vm):
        async def exec_with_output(self, *args):
            await asyncio.Event().wait()

    monkeypatch.setattr(images, "_LOOKUP_TIMEOUT_S", 0.01)
    with recording() as noted:
        await note_image(_Hangs(), "agent", asked("solver:v3"))
        await note_compose_images(_Hangs(), ["docker", "compose"], {"gateway": asked("gw:v1")})

    assert [i.image for i in noted.images] == [RanImage("solver:v3"), RanImage("gw:v1")]


async def test_a_cancel_during_a_lookup_is_never_swallowed():
    started = asyncio.Event()

    class _Hangs(_Vm):
        async def exec_with_output(self, *args):
            started.set()
            await asyncio.Event().wait()

    with recording() as noted:
        lookup = asyncio.create_task(note_image(_Hangs(), "agent", asked("solver:v3")))
        await started.wait()
        lookup.cancel()
        with pytest.raises(asyncio.CancelledError):
            await lookup

    assert noted.images == []


async def test_a_container_providers_sandbox_is_noted_as_it_booted_else_as_asked_each_with_its_identity():
    booted = RanImage("solver:v3", "im-123", ImageSource.MODAL)

    with recording() as noted:
        await note_image(_Container(booted), "agent", asked("solver:v3", "source:s"))
        await note_image(_Container(), "server", asked(PINNED))

    assert [i.image for i in noted.images] == [RanImage("solver:v3", "im-123", ImageSource.MODAL, "source:s"),
                                              asked(PINNED)]
