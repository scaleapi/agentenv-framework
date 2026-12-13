"""The images a sandbox's containers run are noted for the run that deploys them: as a VM sandbox's Docker daemon names
them, from its classic or its containerd image store, else as its provider booted them, else as the deploy asked for
them, each keeping the identity its artifact gives it when it ran the reference asked for. Nothing is looked up outside
a run, and a lookup that fails never fails the deploy: it notes what was asked for."""

import asyncio

import pytest

from agent_env.artifact.artifacts.docker_image import DockerImageArtifact
from agent_env.providers.sandbox_providers import images
from agent_env.providers.sandbox_providers.deployed import SandboxImage, recording
from agent_env.providers.sandbox_providers.images import (
    asked,
    identities,
    identity_of,
    note_compose_images,
    note_image,
    of_artifact,
)
from agent_env.providers.sandbox_providers.sandbox import ImageSource, RanImage, Sandbox, VmSandbox

pytestmark = pytest.mark.asyncio

PINNED = "registry.example/solver@sha256:" + "a" * 64
DOCKER = ImageSource.DOCKER
CLASSIC = (0, '[["Backing Filesystem","extfs"],["Supports d_type","true"]]\n', "")
CONTAINERD = (0, '[["driver-type","io.containerd.snapshotter.v1"]]\n', "")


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
    tarball = DockerImageArtifact(id="data", description="d", image_name="data:v1")
    by_ref = DockerImageArtifact(id="ref", description="d", image_name=PINNED)

    assert of_artifact(built) == RanImage("solver:v3", identity="source:sha256:src")
    assert of_artifact(published) == RanImage("solver:v3", identity="registry:sha256:" + "b" * 64)
    assert identities([built, tarball, by_ref]) == {"solver:v3": "source:sha256:src", PINNED: "registry:sha256:" + "a" * 64}


@pytest.mark.parametrize("by_name, reference, identity", [
    ({"srv:v1@sha256:a": "A"}, "srv:v1@sha256:a", "A"),
    ({"srv:v1": "T"}, "srv:v1@sha256:a", "T"),
    ({"srv:v1@sha256:a": "A"}, "srv:v1", "A"),
    ({"srv:v1@sha256:a": "A"}, "srv:v1@sha256:b", None),
    ({"srv:v1@sha256:a": "A", "srv:v1@sha256:b": "B"}, "srv:v1", None),
    ({"srv:v1@sha256:a": "A", "srv:v1@sha256:b": "B"}, "srv:v1@sha256:b", "B"),
    ({"srv:v1": "T", "srv:v1@sha256:a": "A"}, "srv:v1", "T"),
    ({"srv:v1": "T"}, "srv:v2", None),
], ids=["exact pin", "pinned run of a tag", "tag run of one pin", "another pin", "a tag of two pins", "one of two pins",
        "a tag named exactly", "another tag"])
def test_an_image_takes_the_identity_of_the_one_artifact_it_is(by_name, reference, identity):
    assert identity_of(by_name, reference) == identity


async def test_nothing_is_looked_up_outside_a_run():
    sandbox = _Vm()

    await note_image(sandbox, "agent", asked(PINNED))
    await note_compose_images(sandbox, ["docker", "compose"], {"gateway": "gw:v1"}, {})

    assert sandbox.commands == []


@pytest.mark.parametrize("store, source", [(CLASSIC, ImageSource.DOCKER), (CONTAINERD, ImageSource.DOCKER_CONTAINERD)],
                         ids=["classic store", "containerd store"])
async def test_a_vm_sandboxs_container_is_noted_as_its_docker_daemon_names_its_image_from_its_store(store, source):
    sandbox = _Vm(store, (0, "/agent-api\t\tsolver:v3\tsha256:built\n", ""))

    with recording() as noted:
        await note_image(sandbox, "agent", asked("solver:v3", "source:s"))

    assert sandbox.commands[0][:3] == ("sudo", "docker", "info")
    assert sandbox.commands[1][:5] == ("sudo", "docker", "inspect", "--type", "container")
    assert sandbox.commands[1][-1] == "agent-api"
    assert noted.images == [SandboxImage("vm-1", "agent", RanImage("solver:v3", "sha256:built", source, "source:s"))]


async def test_a_container_of_its_own_name_on_a_vm_sandbox_is_the_one_looked_up():
    sandbox = _Vm(CLASSIC, (0, "/task-box\t\tbox:latest\tsha256:box\n", ""))

    with recording() as noted:
        await note_image(sandbox, "task", asked("box:latest"), container="task-box")

    assert sandbox.commands[1][-1] == "task-box"
    assert noted.images == [SandboxImage("vm-1", "task", RanImage("box:latest", "sha256:box", DOCKER))]


async def test_an_image_that_isnt_the_reference_asked_for_doesnt_take_its_identity():
    sandbox = _Vm(CLASSIC, (0, "/agent-api\t\tsomething-else:v1\tsha256:other\n", ""))

    with recording() as noted:
        await note_image(sandbox, "agent", asked("solver:v3", "source:s"))

    assert noted.images == [SandboxImage("vm-1", "agent", RanImage("something-else:v1", "sha256:other", DOCKER))]


async def test_each_service_of_a_compose_stack_asked_for_is_noted_with_the_identity_of_the_image_it_ran():
    sandbox = _Vm((0, "c1\nc2\n", ""), CLASSIC,
                  (0, "/stack-gateway-1\tgateway\tgw:v1\tsha256:g\n/stack-email-1\temail\tmail:v1\tsha256:e\n", ""))

    with recording() as noted:
        await note_compose_images(sandbox, ["docker", "compose", "-p", "stack"], {"gateway": "gw:v1", "email": "mail:v1"},
                                  {"gw:v1": "source:gw"})

    assert sandbox.commands[0] == ("sudo", "docker", "compose", "-p", "stack", "ps", "-a", "-q", "gateway", "email")
    assert sandbox.commands[2][-2:] == ("c1", "c2")
    assert [(i.service, i.image) for i in noted.images] == [
        ("gateway", RanImage("gw:v1", "sha256:g", DOCKER, "source:gw")), ("email", RanImage("mail:v1", "sha256:e", DOCKER))]


async def test_a_service_gone_before_its_inspect_is_noted_as_asked_for_and_the_rest_as_found():
    sandbox = _Vm((0, "c1\nc2\n", ""), CLASSIC,
                  (1, "/stack-gateway-1\tgateway\tgw:v1\tsha256:g\n", "Error: No such container: c2"))

    with recording() as noted:
        await note_compose_images(sandbox, ["docker", "compose"], {"gateway": "gw:v1", "email": "mail:v1"},
                                  {"mail:v1": "source:mail"})

    assert [(i.service, i.image) for i in noted.images] == [
        ("gateway", RanImage("gw:v1", "sha256:g", DOCKER)), ("email", RanImage("mail:v1", identity="source:mail"))]


@pytest.mark.parametrize("answers", [[CLASSIC, (1, "", "no such container")], [CLASSIC, RuntimeError("exec dropped")],
                                     [(1, "", "Cannot connect to the Docker daemon")]],
                         ids=["inspect fails", "exec fails", "info fails"])
async def test_a_lookup_that_fails_notes_what_was_asked_for_with_a_warning(answers, caplog):
    with recording() as noted:
        await note_image(_Vm(*answers), "agent", asked(PINNED, "source:s"))

    assert noted.images == [SandboxImage("vm-1", "agent", asked(PINNED, "source:s"))]
    assert "couldn't be read" in caplog.text


async def test_a_vm_whose_lookup_fails_notes_what_was_asked_for_not_what_a_provider_booted():
    sandbox = _Vm(RuntimeError("exec dropped"))
    sandbox.booted_image = RanImage("stale:v0", "im-0", "modal")

    with recording() as noted:
        await note_image(sandbox, "agent", asked("solver:v3"))

    assert noted.images == [SandboxImage("vm-1", "agent", RanImage("solver:v3"))]


async def test_a_compose_lookup_that_fails_notes_every_service_as_asked_for_with_a_warning(caplog):
    with recording() as noted:
        await note_compose_images(_Vm((1, "", "no such project")), ["docker", "compose"],
                                  {"gateway": "gw:v1", "email": PINNED}, {"gw:v1": "source:gw"})

    assert [(i.service, i.image) for i in noted.images] == [
        ("gateway", asked("gw:v1", "source:gw")), ("email", asked(PINNED))]
    assert "noted as asked for" in caplog.text


async def test_services_of_one_name_pinned_apart_each_keep_their_own_artifacts_identity():
    """An image a registry reference was written by keeps its name pinned, so two such may share a name."""
    a, b = f"srv:v1@sha256:{'a' * 64}", f"srv:v1@sha256:{'b' * 64}"
    artifacts = [DockerImageArtifact(id=key, description="d", image_name=name) for key, name in (("a", a), ("b", b))]

    with recording() as noted:
        await note_compose_images(_Vm((1, "", "no such project")), ["docker", "compose"], {"one": a, "two": b},
                                  identities(artifacts))

    assert [i.image.identity for i in noted.images] == [f"registry:sha256:{'a' * 64}", f"registry:sha256:{'b' * 64}"]


async def test_a_container_that_ran_another_pin_of_the_name_asked_for_doesnt_take_its_identity():
    sandbox = _Vm(CLASSIC, (0, f"/agent-api\t\tsolver:v3@sha256:{'b' * 64}\tsha256:other\n", ""))

    with recording() as noted:
        await note_image(sandbox, "agent", asked(f"solver:v3@sha256:{'a' * 64}", "registry:a"))

    assert noted.images[0].image.identity is None


async def test_a_lookup_that_outlasts_its_time_notes_what_was_asked_for(monkeypatch):
    class _Hangs(_Vm):
        async def exec_with_output(self, *args):
            await asyncio.Event().wait()

    monkeypatch.setattr(images, "_LOOKUP_TIMEOUT_S", 0.01)
    with recording() as noted:
        await note_image(_Hangs(), "agent", asked("solver:v3"))
        await note_compose_images(_Hangs(), ["docker", "compose"], {"gateway": "gw:v1"}, {})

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
    booted = RanImage("solver:v3", "im-123", "modal")
    pinned = RanImage(f"solver:v3@sha256:{'c' * 64}", f"sha256:{'c' * 64}", ImageSource.PINNED)

    with recording() as noted:
        await note_image(_Container(booted), "agent", asked("solver:v3", "source:s"))
        await note_image(_Container(pinned), "agent", asked("solver:v3", "source:s"))
        await note_image(_Container(), "server", asked(PINNED))

    assert [i.image for i in noted.images] == [RanImage("solver:v3", "im-123", "modal", "source:s"),
                                              RanImage(pinned.reference, pinned.digest, ImageSource.PINNED, "source:s"),
                                              asked(PINNED)]
