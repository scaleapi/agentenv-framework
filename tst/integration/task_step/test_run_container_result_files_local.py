"""run_container_unit_tests_verifier reads its result and reward files in the container on a local sandbox: a regular
file as it is, and a link the agent or the tests planted at one of those paths, pointing at a file of the sandbox's host
or nowhere, not at all. A copy of the link read on the host would have followed it there. Its reward files are cleared
before the tests run and read by Harbor's rules after. Needs Docker and a pull of a small public image."""

import contextlib
import shutil
import subprocess
import uuid

import pytest

from agent_env.artifact.store import reset_artifact_store
from agent_env.config import configure, reset_config
from agent_env.providers.sandbox_providers.local_docker.provider import LocalSandboxProvider
from agent_env.task_step.context import DeployedSandbox, TaskStepContext
from agent_env.task_step.task_steps.verifiers.run_container_unit_tests_verifier import (
    RunContainerUnitTestsVerifierTaskStep,
)
from tst.util.capabilities import missing_capability_reason

pytestmark = pytest.mark.integration

IMAGE = "mirror.gcr.io/library/debian:bookworm-slim"
REWARD_JSON, REWARD_TXT = "/logs/verifier/reward.json", "/logs/verifier/reward.txt"


@pytest.fixture
def local_backends(monkeypatch, tmp_path):
    if shutil.which("docker") is None or subprocess.run(["docker", "info"], capture_output=True).returncode != 0:
        pytest.skip(missing_capability_reason("docker_daemon"))
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("AGENT_ENV_DOCUMENT_STORE", "local")
    monkeypatch.setenv("AGENT_ENV_OBJECT_STORE", "local")
    monkeypatch.setenv("AGENT_ENV_LOCAL_SANDBOX_DIR", str(tmp_path / "sandboxes"))
    configure()
    reset_artifact_store()
    try:
        yield tmp_path
    finally:
        reset_artifact_store()
        reset_config()


@contextlib.asynccontextmanager
async def _container(before=None):
    """A running container on a local sandbox, after ``before`` ran in it: the context a step there runs in, and the
    container's name as a step names it."""
    sandbox = await LocalSandboxProvider().create_vm()
    container = sandbox.scoped_name(f"tests-{uuid.uuid4().hex[:8]}")
    name = container.removesuffix(f"-{sandbox.sandbox_id}")
    try:
        subprocess.run(["docker", "run", "-d", "--name", container, IMAGE, "sleep", "infinity"], check=True,
                       capture_output=True)
        if before:
            subprocess.run(["docker", "exec", container, "sh", "-c", before], check=True, capture_output=True)
        yield TaskStepContext(
            deployed_sandboxes=[DeployedSandbox(sandbox_name="box", sandbox_id=sandbox.sandbox_id, sandbox_mode="vm",
                                                sandbox_type="local")],
            metadata={"deployed_docker_containers": [{"container_name": name, "sandbox_name": "box"}]}), name
    finally:
        subprocess.run(["docker", "rm", "-f", container], capture_output=True)
        await sandbox.terminate()


def _tests(name, command, **fields):
    return RunContainerUnitTestsVerifierTaskStep(id="tests", version=None, sandbox_name="box", container_name=name,
                                                 verifier_id="tests", command=command, **fields)


def _harbor_tests(name, command, **fields):
    return _tests(name, f"mkdir -p /logs/verifier && {command}", reward_paths=[REWARD_JSON, REWARD_TXT], **fields)


def _rows(grade):
    return [(row["id"], row["score"], row["passed"]) for row in grade["verifier_criteria"]]


@pytest.mark.asyncio
async def test_a_result_file_is_read_in_the_container_and_a_link_to_a_host_file_is_refused(local_backends):
    secret = local_backends / "host-secret.txt"
    secret.write_text(f"host-only-{uuid.uuid4().hex}")
    async with _container(f"mkdir -p /logs && ln -s {secret} /logs/link.json") as (context, name):
        await _tests(name, "echo '{\"n\": 1}' > /logs/result.json",
                     result_paths=["/logs/result.json", "/logs/link.json"]).execute(context)

        extracted = context.metadata["verifications"]["tests"]["extracted_files"]
        assert extracted == {"/logs/result.json": {"n": 1}, "/logs/link.json": None}


@pytest.mark.asyncio
async def test_a_reward_json_map_is_read_before_reward_txt_as_a_row_per_key_graded_by_their_mean(local_backends):
    async with _container() as (context, name):
        await _harbor_tests(name, f"echo '{{\"a\": 1, \"b\": 0.5}}' > {REWARD_JSON} && echo 0 > {REWARD_TXT}",
                            ).execute(context)

        grade = context.metadata["grades"]["tests"]
        assert _rows(grade) == [("a", 1.0, True), ("b", 0.5, False)]
        assert (grade["verifier_status"], grade["score"]) == ("graded", 0.75)
        assert context.metadata["verifications"]["tests"]["extracted_files"] == {REWARD_JSON: {"a": 1, "b": 0.5}}


@pytest.mark.asyncio
async def test_every_reward_file_is_cleared_before_the_tests_so_a_stale_one_is_never_read(local_backends):
    stale = f"mkdir -p /logs/verifier && echo '{{\"a\": 1}}' > {REWARD_JSON} && echo 1 > {REWARD_TXT}"
    async with _container(stale) as (context, name):
        await _harbor_tests(
            name, f"test ! -e {REWARD_JSON} && test ! -e {REWARD_TXT} && echo 0.25 > {REWARD_TXT}").execute(context)

        grade = context.metadata["grades"]["tests"]
        assert _rows(grade) == [("reward", 0.25, False)] and grade["score"] == 0.25


@pytest.mark.asyncio
@pytest.mark.parametrize("target", ["/etc/hostname", "/nowhere"], ids=["to-a-file", "dangling"])
async def test_under_fail_a_link_at_a_reward_path_fails_the_grade_and_a_later_file_never_stands_in(
        local_backends, target):
    async with _container() as (context, name):
        await _harbor_tests(name, f"ln -s {target} {REWARD_JSON} && echo 1 > {REWARD_TXT}",
                            on_invalid_reward="fail").execute(context)

        grade = context.metadata["grades"]["tests"]
        assert (grade["verifier_status"], grade["score"]) == ("failed", None)
        assert f"reward file '{REWARD_JSON}' couldn't be read" in grade["verifier_error_reasoning"]
        assert context.metadata["verifications"]["tests"]["score"] is None


@pytest.mark.asyncio
async def test_under_fail_no_reward_file_fails_the_grade_naming_every_path(local_backends):
    async with _container() as (context, name):
        await _harbor_tests(name, "true", on_invalid_reward="fail").execute(context)

        grade = context.metadata["grades"]["tests"]
        assert grade["verifier_status"] == "failed"
        assert f"no reward file at {REWARD_JSON} or {REWARD_TXT}" in grade["verifier_error_reasoning"]
