"""The images a sandbox's containers run are noted for the run that deploys them: as a VM sandbox's Docker daemon names
them, else as its provider booted them, else as the deploy asked for them. Nothing is looked up outside a run, and a
lookup that fails never fails the deploy."""

import asyncio

import pytest

from agent_env.providers.sandbox_providers import images
from agent_env.providers.sandbox_providers.deployed import RanImage, SandboxImage, recording
from agent_env.providers.sandbox_providers.images import asked, note_compose_images, note_images
from agent_env.providers.sandbox_providers.sandbox import Sandbox, VmSandbox

pytestmark = pytest.mark.asyncio

PINNED = "registry.example/solver@sha256:" + "a" * 64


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
    assert asked(PINNED) == RanImage(PINNED, "sha256:" + "a" * 64, "pinned")
    assert asked("registry.example/solver:v3") == RanImage("registry.example/solver:v3")


async def test_nothing_is_looked_up_outside_a_run():
    sandbox = _Vm()

    await note_images(sandbox, "agent", PINNED)
    await note_compose_images(sandbox, ["docker", "compose"])

    assert sandbox.commands == []


async def test_a_vm_sandboxs_container_is_noted_as_its_docker_daemon_names_its_image():
    sandbox = _Vm((0, "/agent-api\t\tsolver:v3\tsha256:built\n", ""))

    with recording() as noted:
        await note_images(sandbox, "agent", PINNED)

    assert sandbox.commands[0][-1] == "agent-api"
    assert noted.images == [SandboxImage("vm-1", "agent", RanImage("solver:v3", "sha256:built", "docker"))]


async def test_each_service_of_a_compose_stack_is_noted_by_its_service_name():
    sandbox = _Vm((0, "c1\nc2\n", ""), (0, "/stack-gateway-1\tgateway\tgw:v1\tsha256:g\n/stack-email-1\temail\tmail:v1\tsha256:e\n", ""))

    with recording() as noted:
        await note_compose_images(sandbox, ["docker", "compose", "-p", "stack"])

    assert sandbox.commands[0] == ("sudo", "docker", "compose", "-p", "stack", "ps", "-q")
    assert sandbox.commands[1][-2:] == ("c1", "c2")
    assert [(i.service, i.image.digest) for i in noted.images] == [("gateway", "sha256:g"), ("email", "sha256:e")]


@pytest.mark.parametrize("answer", [(1, "", "no such container"), RuntimeError("exec dropped")],
                         ids=["inspect fails", "exec fails"])
async def test_a_lookup_that_fails_notes_what_was_asked_for_with_a_warning(answer, caplog):
    with recording() as noted:
        await note_images(_Vm(answer), "agent", PINNED)

    assert noted.images == [SandboxImage("vm-1", "agent", asked(PINNED))]
    assert "couldn't be read" in caplog.text


async def test_a_lookup_that_outlasts_its_time_notes_what_was_asked_for(monkeypatch):
    class _Hangs(_Vm):
        async def exec_with_output(self, *args):
            await asyncio.Event().wait()

    monkeypatch.setattr(images, "_LOOKUP_TIMEOUT_S", 0.01)
    with recording() as noted:
        await note_images(_Hangs(), "agent", "solver:v3")

    assert noted.images == [SandboxImage("vm-1", "agent", RanImage("solver:v3"))]


async def test_a_container_providers_sandbox_is_noted_as_it_booted_else_as_asked():
    booted = RanImage("solver:v3", "im-123", "modal")

    with recording() as noted:
        await note_images(_Container(booted), "agent", "solver:v3")
        await note_images(_Container(), "server", PINNED)

    assert [i.image for i in noted.images] == [booted, asked(PINNED)]
