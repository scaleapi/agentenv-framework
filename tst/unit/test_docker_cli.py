"""The integration tests' docker helper (tst/util/docker_cli.py): a registry command that fails transiently runs again
after each pause, anything else fails the first time, and a checked failure carries docker's error."""

import subprocess

import pytest

from tst.util import docker_cli as module
from tst.util.docker_cli import RETRY_PAUSES_S, docker_cli

RATE_LIMITED = ("ERROR: failed to copy: httpReadSeeker: failed open: unexpected status from GET request to "
                "https://mirror.gcr.io/v2/library/python/blobs/sha256:9cbf: 429 Too Many Requests\ntoomanyrequests: "
                "Quota exceeded")
NO_ADDRESS = "docker: Error response from daemon: Get \"https://registry-1.docker.io/v2/\": dial tcp: lookup " \
             "registry-1.docker.io: no such host."
BROKEN = "ERROR: failed to solve: process \"/bin/sh -c pip install nothing-by-this-name\" did not complete: exit code: 1"


@pytest.fixture
def docker(monkeypatch):
    """Each call answers with the next (returncode, stderr), and the pauses slept are kept, not slept."""
    answers, calls, slept = [], [], []

    def run(command, **kwargs):
        calls.append(command)
        code, stderr = answers.pop(0)
        return subprocess.CompletedProcess(command, code, "out", stderr)

    monkeypatch.setattr(module.subprocess, "run", run)
    monkeypatch.setattr(module.time, "sleep", slept.append)
    return answers, calls, slept


@pytest.mark.parametrize("failure", [RATE_LIMITED, NO_ADDRESS])
def test_a_registry_command_that_fails_transiently_runs_again_after_each_pause(docker, failure):
    answers, calls, slept = docker
    answers += [(1, failure), (0, "")]
    assert docker_cli("build", "-t", "x", ".").returncode == 0
    assert (len(calls), slept) == (2, [RETRY_PAUSES_S[0]])


def test_a_transient_failure_that_outlasts_every_pause_is_returned_or_raised_with_dockers_error(docker):
    answers, calls, slept = docker
    answers += [(1, RATE_LIMITED)] * (len(RETRY_PAUSES_S) + 1)
    with pytest.raises(subprocess.CalledProcessError) as raised:
        docker_cli("pull", "image", check=True)
    assert (len(calls), slept) == (len(RETRY_PAUSES_S) + 1, list(RETRY_PAUSES_S))
    assert any("toomanyrequests" in note for note in raised.value.__notes__)


@pytest.mark.parametrize(("args", "stderr"), [(("build", "."), BROKEN), (("logs", "box"), RATE_LIMITED),
                                             (("run", "--rm", "python", "post.py"), "ConnectionResetError: [Errno 104] "
                                              "Connection reset by peer")])
def test_a_real_failure_a_command_that_reaches_no_registry_or_a_containers_own_failure_fails_the_first_time(
        docker, args, stderr):
    answers, calls, slept = docker
    answers += [(1, stderr)]
    assert docker_cli(*args).returncode == 1
    assert (len(calls), slept) == (1, [])


def test_a_run_whose_pull_docker_failed_runs_again(docker):
    answers, calls, slept = docker
    answers += [(125, NO_ADDRESS), (0, "")]
    assert docker_cli("run", "-d", "--name", "box", "registry:2").returncode == 0
    assert (len(calls), slept) == (2, [RETRY_PAUSES_S[0]])
