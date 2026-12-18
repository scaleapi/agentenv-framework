import asyncio
import hashlib
import io
import re
import subprocess
import threading
import time
from concurrent.futures import ThreadPoolExecutor

import pytest

from agent_env.artifact.artifacts.docker_image import DockerImageArtifact
from agent_env.providers.sandbox_providers import sandbox as sandbox_module
from agent_env.providers.sandbox_providers.sandbox import VmSandbox
from agent_env.store import ImageStore, RegistryAuth, set_object_store
from agent_env.config import get_config, reset_config
from tst.unit.store.fakes import ConfiguredObjectStore
from tst.util.exec_scripts import run_with_stubs, script_run


def _image(tar_gz_object_url: str | None, image_name: str = "img:1") -> DockerImageArtifact:
    return DockerImageArtifact(id="img", description="", image_name=image_name, tar_gz_object_url=tar_gz_object_url)


class _SigningStore:
    """Fake object store that 'signs' any url into a fake https URL (the VM-curl path)."""

    def signed_get_url(self, object_url, expires_in=3600):
        return f"https://signed/{object_url.rsplit('/', 1)[-1]}"

    def get(self, object_url):
        return b"IMG"


@pytest.fixture
def signing_store():
    set_object_store(_SigningStore())
    yield
    reset_config()


@pytest.fixture
def no_pause(monkeypatch):
    monkeypatch.setattr(sandbox_module, "_REGISTRY_RETRY_SECONDS", 0)


class _RecordingVmSandbox(VmSandbox):
    """Concrete VmSandbox that records executed scripts instead of touching a VM."""

    def __init__(self, images_stdout: str = ""):
        self.sandbox_id = "vm-test"
        self.scripts: list[str] = []
        self._images_stdout = images_stdout

    async def terminate(self) -> None:  # pragma: no cover - not exercised
        pass

    async def exec(self, *command):  # pragma: no cover - not exercised
        return None

    async def exec_with_output(self, *args):
        # load_docker_images runs `sudo docker images` to verify; everything
        # else flows through exec_script as `sudo bash -c <script>`.
        if args[:2] == ("sudo", "docker") and "images" in args:
            return 0, self._images_stdout, ""
        if args[:2] == ("sudo", "bash"):
            self.scripts.append(script_run(args))
        return 0, "", ""

    async def write_file_from_text(self, content, destination_path):  # pragma: no cover
        pass


class _PushTargetVmSandbox(_RecordingVmSandbox):
    """Answers a push's sha256 check with the digest of ``pushed``, as a VM that received all of it would."""

    def __init__(self, pushed: bytes, images_stdout: str = ""):
        super().__init__(images_stdout)
        self._digest = hashlib.sha256(pushed).hexdigest()

    async def exec_with_output(self, *args):
        if args[:2] == ("sudo", "bash") and "sha256sum " in script_run(args):
            self.scripts.append(script_run(args))
            return 0, f"{self._digest}  pushed\n", ""
        return await super().exec_with_output(*args)


@pytest.mark.asyncio
async def test_load_docker_images_downloads_to_file_before_load(signing_store):
    """The docker-load path must download to a temp file before `gunzip | docker load`.

    Retrying `curl ... | gunzip | docker load` directly corrupts the stream
    because curl can't rewind bytes already piped to stdout, so the retry flags
    must only apply to a `-o file` download.
    """
    sandbox = _RecordingVmSandbox(images_stdout="myimage\n")
    artifact = _image("s3://bucket/img.tar.gz", "myimage:latest")

    await sandbox.load_docker_images([artifact])

    load_script = next(s for s in sandbox.scripts if "docker load" in s)
    # Download is retry-safe: the retry flags apply to a `-o file` curl.
    assert "--retry-all-errors" in load_script
    assert "-o " in load_script
    # The retried curl must NOT pipe straight into gunzip/docker load — the
    # download (everything up to `-o <file>`) contains no pipe into gunzip.
    assert "| gunzip" not in load_script.split("-o")[0]
    # gunzip reads from the downloaded file, not curl's stdout.
    assert "gunzip -c" in load_script


@pytest.mark.asyncio
async def test_load_docker_images_uses_unique_tmp_per_artifact(signing_store):
    sandbox = _RecordingVmSandbox(images_stdout="a\nb\n")
    artifacts = [
        _image("s3://bucket/a.tar.gz", "a:1"),
        _image("s3://bucket/b.tar.gz", "b:1"),
    ]

    await sandbox.load_docker_images(artifacts)

    load_script = next(s for s in sandbox.scripts if "docker load" in s)
    assert "/tmp/_docker_image_vm-test_0.tar.gz" in load_script
    assert "/tmp/_docker_image_vm-test_1.tar.gz" in load_script


@pytest.mark.asyncio
async def test_a_load_of_tarballs_runs_the_script_it_always_has(signing_store):
    sandbox = _RecordingVmSandbox(images_stdout="a\nb\n")

    await sandbox.load_docker_images([_image("s3://bucket/a.tar.gz", "a:1"), _image("s3://bucket/b.tar.gz", "b:1")])

    flags = "--retry 5 --retry-all-errors --retry-delay 1"
    assert sandbox.scripts == [
        f"(curl -fsSL {flags} https://signed/a.tar.gz -o /tmp/_docker_image_vm-test_0.tar.gz "
        "&& gunzip -c /tmp/_docker_image_vm-test_0.tar.gz | docker load && rm -f /tmp/_docker_image_vm-test_0.tar.gz) & "
        f"(curl -fsSL {flags} https://signed/b.tar.gz -o /tmp/_docker_image_vm-test_1.tar.gz "
        "&& gunzip -c /tmp/_docker_image_vm-test_1.tar.gz | docker load && rm -f /tmp/_docker_image_vm-test_1.tar.gz) & wait"
    ]


@pytest.mark.asyncio
async def test_a_signed_url_with_shell_syntax_reaches_curl_as_it_is(signing_store, tmp_path):
    name = "a$(touch pwned)`touch pwned`;touch pwned;&.tar.gz"
    sandbox = _RecordingVmSandbox(images_stdout="a\n")

    await sandbox.load_docker_images([_image(f"s3://bucket/{name}", "a:1")])

    curl, = run_with_stubs(sandbox.scripts[0], tmp_path, "curl", "gunzip", "docker")["curl"]
    assert curl[-3:] == [f"https://signed/{name}", "-o", "/tmp/_docker_image_vm-test_0.tar.gz"]
    assert not (tmp_path / "pwned").exists()


class _Registry(ImageStore):
    """Holds credentials for registry.example only."""

    def image_ref(self, repository, tag):
        return f"registry.example/{repository}:{tag}"

    def auth(self, ref):
        return RegistryAuth("registry.example", "user", "token") if ref.startswith("registry.example/") else None


@pytest.fixture
def registry():
    get_config().set_image_store(_Registry())
    yield
    reset_config()


PRIVATE = "registry.example/team/app@sha256:" + "0" * 64
PUBLIC = "ghcr.io/team/tool:v1"


class _StdinVm(_RecordingVmSandbox):
    """Takes stdin on exec, as the local and Modal VM sandboxes do."""

    def __init__(self):
        super().__init__()
        self.stdin: dict[str, bytes] = {}

    async def exec_with_output(self, *args):
        if args[:4] == ("sudo", "bash", "-c", "mktemp -d"):
            self.scripts.append("mktemp -d")
            return 0, "/tmp/tmp.Xq3\n", ""
        return await super().exec_with_output(*args)

    async def _exec_with_stdin(self, script, stdin):
        self.stdin[script] = b"".join([piece async for piece in stdin])
        return 0, "", ""


@pytest.mark.asyncio
async def test_an_image_with_no_tarball_is_pulled_after_logging_in_to_the_registry_the_store_holds(registry):
    sandbox = _StdinVm()

    await sandbox.load_docker_images([_image(None, PRIVATE), _image(None, PUBLIC), _image(None, PRIVATE)])

    *login, pull, other_pull = sandbox.scripts
    assert login == [
        "mktemp -d",
        "docker login --username user --password-stdin registry.example < /tmp/tmp.Xq3/password",
        "rm -rf /tmp/tmp.Xq3",
    ]
    assert sandbox.stdin == {"cat > /tmp/tmp.Xq3/password": b"token"}
    assert sorted([pull, other_pull]) == sorted([f"docker pull {PRIVATE}", f"docker pull {PUBLIC}"])


class _DroppingVm(_StdinVm):
    """Its exec ends with no exit frame (-1) the first ``drops`` times, then exits ``then``."""

    def __init__(self, drops: int, then: int = 0):
        super().__init__()
        self.exits = [-1] * drops + [then]

    async def _exec_with_stdin(self, script, stdin):
        await super()._exec_with_stdin(script, stdin)
        return self.exits.pop(0), "", "closed"


@pytest.mark.asyncio
async def test_a_secret_file_is_written_again_after_an_exec_that_ended_with_no_exit(monkeypatch):
    monkeypatch.setattr(asyncio, "sleep", lambda seconds: _no_wait())
    sandbox = _DroppingVm(drops=2)

    await sandbox.write_secret_file(b"token", "/app/docker-compose.yml", max_retries=2)

    assert sandbox.stdin == {"cat > /app/docker-compose.yml": b"token"} and sandbox.exits == []


@pytest.mark.asyncio
@pytest.mark.parametrize("drops, then, retries", [(0, 1, 2), (1, 0, 0)], ids=["script-failed", "no-retries"])
async def test_a_secret_file_write_that_fails_otherwise_or_past_its_retries_is_raised(monkeypatch, drops, then, retries):
    monkeypatch.setattr(asyncio, "sleep", lambda seconds: _no_wait())

    with pytest.raises(RuntimeError, match="Writing /app/docker-compose.yml failed"):
        await _DroppingVm(drops, then).write_secret_file(b"token", "/app/docker-compose.yml", max_retries=retries)


async def _no_wait() -> None:
    return None


class _ExitingVm(_RecordingVmSandbox):
    """Each of its scripts exits ``exit_code``."""

    def __init__(self, exit_code: int):
        super().__init__()
        self.exit_code = exit_code

    async def exec_with_output(self, *args):
        await super().exec_with_output(*args)
        return self.exit_code, "", "failed"


@pytest.mark.asyncio
@pytest.mark.parametrize("exit_code, error", [(1, RuntimeError), (-1, sandbox_module.ExecDroppedError)],
                         ids=["failed", "dropped"])
async def test_a_failed_script_is_told_apart_from_one_whose_exec_ended_with_no_exit(exit_code, error):
    with pytest.raises(RuntimeError, match=rf"Script failed \(exit {exit_code}\)") as raised:
        await _ExitingVm(exit_code).exec_script("true")

    assert type(raised.value) is error


class _FileApiVm(_RecordingVmSandbox):
    """Writes VM files through its own API, as sail_vm, daytona, tensorlake and vercel do."""

    def __init__(self):
        super().__init__()
        self.written: dict[str, bytes] = {}

    async def _write_bytes_to_vm_path(self, data, vm_path):
        self.written[vm_path] = data


@pytest.mark.asyncio
async def test_a_secret_goes_through_the_file_api_of_a_sandbox_that_takes_no_stdin():
    sandbox = _FileApiVm()

    await sandbox.write_secret_file(b"token", "/tmp/tmp.Xq3/password")

    assert sandbox.written == {"/tmp/tmp.Xq3/password": b"token"}
    assert not any("token" in script for script in sandbox.scripts)


@pytest.mark.asyncio
async def test_tarballs_are_loaded_and_the_rest_pulled(signing_store, registry):
    sandbox = _RecordingVmSandbox(images_stdout="a\n")

    await sandbox.load_docker_images([_image(None, PUBLIC), _image("s3://bucket/a.tar.gz", "a:1")])

    load, pull = sandbox.scripts
    assert " https://signed/a.tar.gz " in load and PUBLIC not in load
    assert pull == f"docker pull {PUBLIC}"


@pytest.mark.asyncio
async def test_an_image_no_sandbox_can_get_is_refused_before_anything_is_loaded(signing_store):
    sandbox = _RecordingVmSandbox(images_stdout="a\n")

    with pytest.raises(RuntimeError, match="Can't load images: 'img' v0 has no tar.gz, and its image name 'img:v1' doesn't name"):
        await sandbox.load_docker_images([_image("s3://bucket/a.tar.gz", "a:1"), _image(None, "img:v1")])

    assert sandbox.scripts == []


class _VmOnThisMachine(_RecordingVmSandbox):
    """A VM sandbox on this machine, as the local provider's are."""

    ON_THIS_MACHINE = True


@pytest.mark.asyncio
async def test_a_vm_elsewhere_refuses_an_image_to_pull_from_this_machines_registry_before_anything_is_loaded(
        signing_store):
    sandbox = _RecordingVmSandbox(images_stdout="a\n")

    with pytest.raises(RuntimeError, match="Can't load images: localhost:5000/local/img:v1 is in a registry on this "
                                           "machine, which a sandbox elsewhere can't pull from"):
        await sandbox.load_docker_images([_image("s3://bucket/a.tar.gz", "a:1"),
                                          _image(None, "localhost:5000/local/img:v1")])

    assert sandbox.scripts == []


@pytest.mark.asyncio
async def test_a_vm_on_this_machine_pulls_from_its_registry_and_one_elsewhere_loads_a_tar_gz_named_for_it(signing_store):
    here = _VmOnThisMachine(images_stdout="localhost:5000/local/img\n")
    await here.load_docker_images([_image(None, "localhost:5000/local/img:v1")])
    assert here.scripts == ["docker pull localhost:5000/local/img:v1"]

    elsewhere = _RecordingVmSandbox(images_stdout="localhost:5000/local/img\n")
    await elsewhere.load_docker_images([_image("s3://bucket/a.tar.gz", "localhost:5000/local/img:v1")])
    assert "docker load" in elsewhere.scripts[0] and "docker pull" not in elsewhere.scripts[0]


class _AnyPlatformVm(_RecordingVmSandbox):
    """A VM sandbox that runs any platform, as the local provider's do."""

    platform = None


@pytest.mark.asyncio
async def test_a_vm_refuses_a_tar_gz_for_a_platform_it_doesnt_run_before_anything_is_loaded(signing_store):
    """A VM runs linux/amd64 unless its provider set another when it created it, as it sets its mode."""
    arm64 = DockerImageArtifact(id="img", version=1, description="d", image_name="img:v1", platform="linux/arm64",
                                tar_gz_object_url="s3://bucket/img.tar.gz")

    amd = _RecordingVmSandbox()
    with pytest.raises(RuntimeError, match="Can't load images: 'img' v1 is a linux/arm64 image, and the sandbox runs "
                                           "linux/amd64; rebuild it for linux/amd64"):
        await amd.load_docker_images([arm64])
    assert amd.platform == "linux/amd64" and amd.scripts == []

    arm = _RecordingVmSandbox(images_stdout="img\n")
    arm.platform = "linux/arm64"
    await arm.load_docker_images([arm64])
    assert "docker load" in arm.scripts[0]

    anything = _AnyPlatformVm(images_stdout="img\n")
    await anything.load_docker_images([arm64])
    assert "docker load" in anything.scripts[0]


@pytest.mark.asyncio
async def test_a_vm_builds_an_image_from_the_build_context_beside_a_tar_gz_for_another_platform(signing_store):
    """As the infra bootstrap writes its images on Apple silicon: built for the VM's platform, the image runs, though
    not byte for byte the one stored; a VM of the tar.gz's platform loads the tar.gz."""
    arm64 = DockerImageArtifact(id="gw", version=1, description="d", image_name="localhost:5000/gw:v1",
                                platform="linux/arm64", tar_gz_object_url="s3://bucket/gw.tar.gz",
                                build_context_object_url="s3://bucket/gw/build-context.tar.gz",
                                dockerfile_path="Dockerfile", source_digest="sha256:" + "3" * 64)

    amd = _RecordingVmSandbox()
    await amd.load_docker_images([arm64])
    assert not any("docker load" in script for script in amd.scripts)
    assert any("docker build --platform linux/amd64 -f Dockerfile -t localhost:5000/gw:v1 ." in script
               for script in amd.scripts)

    arm = _RecordingVmSandbox(images_stdout="localhost:5000/gw:v1\n")
    arm.platform = "linux/arm64"
    await arm.load_docker_images([arm64])
    assert "docker load" in arm.scripts[0] and not any("docker build" in script for script in arm.scripts)


@pytest.mark.asyncio
async def test_a_login_is_minted_once_per_registry():
    minted = []

    class _Counting(_Registry):
        def auth(self, ref):
            minted.append(ref)
            return super().auth(ref)

    get_config().set_image_store(_Counting())
    try:
        sandbox = _RecordingVmSandbox()
        await sandbox.pull_images([PRIVATE, "registry.example/team/other:v1", PUBLIC, "ghcr.io/team/more:v2"])
    finally:
        reset_config()

    assert len(minted) == 2  # registry.example's and ghcr.io's
    assert sum("docker login" in script for script in sandbox.scripts) == 1
    assert sum(script.startswith("docker pull") for script in sandbox.scripts) == 4


class _OnePullFailsVm(_RecordingVmSandbox):
    """``docker pull`` of BAD fails; every other pull stalls until it's cancelled."""

    BAD = "ghcr.io/team/bad:v1"

    def __init__(self):
        super().__init__()
        self.cancelled: list[str] = []

    async def exec_script(self, script, *, max_retries=0):
        if script == f"docker pull {self.BAD}":
            await asyncio.sleep(0)
            raise RuntimeError("Script failed (exit 1):\nstderr: manifest unknown")
        if script.startswith("docker pull"):
            try:
                await asyncio.Event().wait()
            except asyncio.CancelledError:
                self.cancelled.append(script)
                raise
        return ""


@pytest.mark.asyncio
async def test_the_first_pull_to_fail_cancels_the_rest_so_a_stalled_one_cant_hold_it_back(registry, no_pause):
    sandbox = _OnePullFailsVm()

    with pytest.raises(RuntimeError, match="manifest unknown"):
        await sandbox.pull_images([PUBLIC, _OnePullFailsVm.BAD, PRIVATE])

    assert sorted(sandbox.cancelled) == sorted([f"docker pull {PUBLIC}", f"docker pull {PRIVATE}"])


_GATEWAY = "ghcr.io/team/gateway:src-" + "6" * 64
_GATEWAY_DIGEST = "sha256:" + "7" * 64
_PINNED = f"{_GATEWAY}@{_GATEWAY_DIGEST}"


def _published() -> DockerImageArtifact:
    return DockerImageArtifact(id="gw", version=1, description="d", image_name=_GATEWAY, image_digest=_GATEWAY_DIGEST,
                               build_context_object_url="s3://bucket/gw/build-context.tar.gz", dockerfile_path="Dockerfile",
                               source_digest="sha256:" + "6" * 64)


_PRIVATE = "registry.example/team/items:src-" + "1" * 64


def _private() -> DockerImageArtifact:
    """A bundle's image as ``bundle register`` writes it: pushed to the store's own registry, by its digest, with its
    build context beside it."""
    return DockerImageArtifact(id="items", version=1, description="d", image_name=_PRIVATE, image_digest=_GATEWAY_DIGEST,
                               build_context_object_url="s3://bucket/items/build-context.tar.gz",
                               dockerfile_path="Dockerfile", source_digest="sha256:" + "1" * 64)


class _PinnedPullFailsVm(_RecordingVmSandbox):
    """Fails the first ``fails`` pulls by digest with ``error``, and every build when ``build_fails``."""

    def __init__(self, error: str, fails: int = 1_000, build_fails: bool = False):
        super().__init__()
        self.error, self.fails, self.build_fails = error, fails, build_fails

    async def exec_script(self, script, *, max_retries=0):
        self.scripts.append(script)
        if script == f"docker pull {_PINNED}" and self.fails:
            self.fails -= 1
            raise RuntimeError(f"Script failed (exit 1):\nstderr: {self.error}")
        if "docker build" in script and self.build_fails:
            raise RuntimeError("Script failed (exit 1):\nstderr: The command '/bin/sh -c pip install' returned a non-zero code: 1")
        return ""


@pytest.fixture
def no_waits(monkeypatch, no_pause):
    monkeypatch.setattr(sandbox_module, "_RATE_LIMIT_WAITS_SECONDS", (0, 0))


@pytest.mark.asyncio
async def test_a_published_image_is_pulled_by_its_digest_and_tagged_with_the_name_its_containers_start_from(registry):
    sandbox = _RecordingVmSandbox()

    await sandbox.load_docker_images([_published(), _image(None, PUBLIC)])

    assert sandbox.scripts == [f"docker pull {PUBLIC}", f"docker pull {_PINNED}", f"docker tag {_PINNED} {_GATEWAY}"]


@pytest.mark.asyncio
async def test_an_image_in_a_registry_the_store_holds_is_pulled_by_its_digest_after_logging_in_to_it(registry):
    """A bundle's image, registered by its digest in a private image store, pulls rather than being rebuilt on the VM;
    the published one beside it, on a registry the store holds nothing for, logs in nowhere."""
    sandbox = _StdinVm()
    pinned = f"{_PRIVATE}@{_GATEWAY_DIGEST}"

    await sandbox.load_docker_images([_private(), _published()])

    assert sandbox.scripts[:3] == [
        "mktemp -d",
        "docker login --username user --password-stdin registry.example < /tmp/tmp.Xq3/password",
        "rm -rf /tmp/tmp.Xq3",
    ]
    assert sorted(sandbox.scripts[3:]) == sorted([f"docker pull {pinned}", f"docker tag {pinned} {_PRIVATE}",
                                                  f"docker pull {_PINNED}", f"docker tag {_PINNED} {_GATEWAY}"])


class _RefusingRegistry(_Registry):
    """Holds credentials for registry.example, which can't be minted."""

    def auth(self, ref):
        if ref.startswith("registry.example/"):
            raise RuntimeError("the registry's credentials couldn't be minted")
        return None


@pytest.mark.asyncio
async def test_an_image_whose_registry_cant_be_logged_in_to_is_built_from_its_build_context(signing_store):
    """A pull by digest that fails falls back to building the image, so a login that fails does too, rather than
    failing the deploy; the published image beside it is pulled as before."""
    get_config().set_image_store(_RefusingRegistry())
    sandbox = _RecordingVmSandbox()

    await sandbox.load_docker_images([_private(), _published()])

    assert not any(script.startswith(f"docker pull {_PRIVATE}") for script in sandbox.scripts)
    assert any(f"docker build --platform linux/amd64 -f Dockerfile -t {_PRIVATE} ." in script
               for script in sandbox.scripts)
    assert f"docker pull {_PINNED}" in sandbox.scripts and f"docker tag {_PINNED} {_GATEWAY}" in sandbox.scripts

@pytest.mark.asyncio
async def test_a_published_image_the_vm_cant_pull_is_built_from_its_build_context_under_its_name(signing_store,
                                                                                                no_waits):
    sandbox = _PinnedPullFailsVm("manifest unknown")

    await sandbox.load_docker_images([_published()])

    assert sandbox.scripts.count(f"docker pull {_PINNED}") == 2  # tried once more, then built
    assert not any(script.startswith("docker tag") for script in sandbox.scripts)
    assert any(f"docker build --platform linux/amd64 -f Dockerfile -t {_GATEWAY} ." in script
               for script in sandbox.scripts)


@pytest.mark.asyncio
async def test_a_registry_that_rate_limits_the_pull_is_asked_again_before_the_image_is_built(signing_store, no_waits):
    passes = _PinnedPullFailsVm("toomanyrequests: retry-after: 30", fails=4)
    await passes.load_docker_images([_published()])
    assert passes.scripts.count(f"docker pull {_PINNED}") == 5 and passes.scripts[-1] == f"docker tag {_PINNED} {_GATEWAY}"

    limited = _PinnedPullFailsVm("429 Too Many Requests")
    await limited.load_docker_images([_published()])
    assert limited.scripts.count(f"docker pull {_PINNED}") == 6
    assert any("docker build" in script for script in limited.scripts)


@pytest.mark.asyncio
async def test_a_published_image_neither_pulled_nor_built_says_why_each_failed(signing_store, no_waits):
    sandbox = _PinnedPullFailsVm("manifest unknown", build_fails=True)

    with pytest.raises(RuntimeError) as e:
        await sandbox.load_docker_images([_published()])

    assert str(e.value).startswith(f"Couldn't pull {_PINNED}: manifest unknown. Building {_GATEWAY} from its build "
                                   "context failed: ")


class _ScriptRecorder(VmSandbox):
    """Records exec_script invocations, running the real write_file_from_text."""

    def __init__(self):
        self.scripts: list[str] = []

    async def terminate(self) -> None:  # pragma: no cover
        pass

    async def exec(self, *command):  # pragma: no cover
        return None

    async def exec_with_output(self, *args):
        if args[:3] == ("sudo", "bash", "-c"):
            self.scripts.append(script_run(args))
        return 0, "", ""


def _b64_from_chunk_scripts(scripts: list[str], b64_path: str) -> str:
    """Reconstruct the .b64 file's contents from the recorded `printf '%s' <chunk> >> path` appends."""
    out = []
    for s in scripts:
        if s.startswith("printf '%s' ") and s.endswith(f">> {b64_path}"):
            chunk = s[len("printf '%s' "):].rsplit(">>", 1)[0].strip()
            if chunk.startswith("'") and chunk.endswith("'"):  # base64 has no quotes to escape
                chunk = chunk[1:-1]
            out.append(chunk)
    return "".join(out)


@pytest.mark.asyncio
async def test_write_file_from_text_small_uses_single_heredoc():
    """Content <= the chunk bound takes the unchanged fast path: one base64 heredoc, no chunking."""
    import base64

    sandbox = _ScriptRecorder()
    content = "hello world"
    await sandbox.write_file_from_text(content, "/work/out.txt")

    heredocs = [s for s in sandbox.scripts if "base64 -d <<'ENDB64'" in s]
    assert len(heredocs) == 1
    assert base64.b64encode(content.encode()).decode() in heredocs[0]
    # Fast path doesn't build the chunked .b64 staging file.
    assert not any("printf '%s'" in s for s in sandbox.scripts)


@pytest.mark.asyncio
async def test_write_file_from_text_large_chunks_reconstruct_exactly():
    """Content > the chunk bound is appended in bounded chunks that reconstruct the exact base64
    (the >128 KiB MAX_ARG_STRLEN E2BIG path that broke writing large trajectories into a sandbox)."""
    import base64

    sandbox = _ScriptRecorder()
    # 200 KiB of content → base64 ~273 KiB, forcing several chunk appends.
    content = "x" * (200 * 1024)
    expected_b64 = base64.b64encode(content.encode()).decode()
    await sandbox.write_file_from_text(content, "/work/big.json")

    # No single heredoc (would overflow one bash -c arg); a chunked staging file instead.
    assert not any("base64 -d <<'ENDB64'" in s for s in sandbox.scripts)
    b64_path = next(s.removeprefix(": > ") for s in sandbox.scripts if s.startswith(": > "))
    assert b64_path.startswith("/tmp/_wft_") and b64_path.endswith("_work_big.json.b64")
    appends = [s for s in sandbox.scripts if s.startswith("printf '%s' ")]
    expected_chunks = -(-len(expected_b64) // VmSandbox._WFT_CHUNK_BYTES)  # ceil
    assert len(appends) == expected_chunks
    # The reconstructed base64 must equal the original, byte-for-byte.
    assert _b64_from_chunk_scripts(sandbox.scripts, b64_path) == expected_b64
    # And it's decoded into the real path before the docker cp.
    assert any(f"base64 -d < {b64_path} > " in s for s in sandbox.scripts)


class _CleanupFailingSandbox(VmSandbox):
    """Sandbox whose exec API blips (exit -1) only on the trailing `rm -f` cleanup."""

    def __init__(self, fail_on: str = "rm -f"):
        self.scripts: list[str] = []
        self._fail_on = fail_on

    async def terminate(self) -> None:  # pragma: no cover
        pass

    async def exec(self, *command):  # pragma: no cover
        return None

    async def exec_with_output(self, *args):
        if args[:3] == ("sudo", "bash", "-c"):
            script = script_run(args)
            self.scripts.append(script)
            if script.startswith(self._fail_on):
                return -1, "", ""
        return 0, "", ""


@pytest.mark.asyncio
async def test_write_file_from_object_survives_cleanup_blip(signing_store):
    """A transient exec failure on the trailing `rm -f` must not fail the write —
    the file is already delivered into the container."""
    sandbox = _CleanupFailingSandbox()
    await sandbox.write_file_from_object("s3://bucket/data.json", "/work/data.json")
    # Delivery happened, and the cleanup was attempted despite the blip.
    assert any("docker cp" in s for s in sandbox.scripts)
    assert any(s.startswith("rm -f") for s in sandbox.scripts)


@pytest.mark.asyncio
async def test_write_file_from_url_survives_cleanup_blip():
    sandbox = _CleanupFailingSandbox()
    await sandbox.write_file_from_url("https://example.com/a.pdf", "/work/a.pdf")
    assert any("docker cp" in s for s in sandbox.scripts)
    assert any(s.startswith("rm -f") for s in sandbox.scripts)


@pytest.mark.asyncio
async def test_write_file_from_text_survives_cleanup_blip():
    sandbox = _CleanupFailingSandbox()
    await sandbox.write_file_from_text("hello", "/work/note.txt")
    assert any("docker cp" in s for s in sandbox.scripts)
    assert any(s.startswith("rm -f") for s in sandbox.scripts)


@pytest.mark.asyncio
async def test_write_file_from_object_still_fails_on_delivery_error(signing_store):
    """Failures on the actual delivery (docker cp) must still raise."""
    sandbox = _CleanupFailingSandbox(fail_on="docker cp")
    with pytest.raises(RuntimeError):
        await sandbox.write_file_from_object("s3://bucket/data.json", "/work/data.json")


@pytest.mark.asyncio
async def test_load_docker_images_streams_through_when_unsigned():
    """A non-signable backend (signed_get_url -> None, e.g. local FS) streams the bytes
    through agent-env — base64 push, no presigned curl."""

    class _LocalStore:
        def signed_get_url(self, object_url, expires_in=3600):
            return None

        def open(self, object_url):
            return io.BytesIO(b"IMGBYTES")

    set_object_store(_LocalStore())
    try:
        sandbox = _PushTargetVmSandbox(b"IMGBYTES", images_stdout="myimage\n")
        artifact = _image("file:///store/img.tar.gz", "myimage:latest")
        await sandbox.load_docker_images([artifact])
    finally:
        reset_config()

    assert not any("curl" in s for s in sandbox.scripts)      # no presigned download
    assert any("base64 -d" in s for s in sandbox.scripts)     # bytes streamed via base64
    assert any("docker load" in s for s in sandbox.scripts)


class _LoopCheckingStore:
    """Records, for each call, whether it ran on the event loop's thread."""

    def __init__(self, signs: bool) -> None:
        self.signs = signs
        self.on_loop: list[bool] = []

    def _record(self) -> None:
        try:
            asyncio.get_running_loop()
            self.on_loop.append(True)
        except RuntimeError:
            self.on_loop.append(False)

    def signed_get_url(self, object_url, expires_in=3600):
        self._record()
        return f"https://signed/{object_url.rsplit('/', 1)[-1]}" if self.signs else None

    def open(self, object_url):
        self._record()
        return io.BytesIO(b"IMG")


@pytest.mark.asyncio
@pytest.mark.parametrize("signs", [True, False], ids=["signing", "not-signing"])
async def test_the_store_is_called_off_the_event_loop(signs):
    """A remote store signs, and reads, over the network."""
    store = _LoopCheckingStore(signs)
    set_object_store(store)
    try:
        sandbox = _PushTargetVmSandbox(b"IMG", images_stdout="a\nb\n")
        artifacts = [_image(f"s3://bucket/{n}.tar.gz", f"{n}:1") for n in "ab"]
        await sandbox.load_docker_images(artifacts)
        await sandbox.load_object_file("s3://bucket/data.json", "/tmp/data.json")
    finally:
        reset_config()
    assert store.on_loop and not any(store.on_loop)


_WRITES = {
    "text": lambda sandbox, dest, **into: sandbox.write_file_from_text("body", dest, **into),
    "object": lambda sandbox, dest, **into: sandbox.write_file_from_object("s3://bucket/body.json", dest, **into),
    "url": lambda sandbox, dest, **into: sandbox.write_file_from_url("https://example.com/body.json", dest, **into),
}


def _unstaged(scripts: list[str]) -> list[str]:
    """``scripts`` with each write's staging path, unique per call, as one name."""
    return [re.sub(r"/tmp/_(\w+?)_[0-9a-f]{12}_", r"/tmp/_\1_", script) for script in scripts]


@pytest.mark.asyncio
@pytest.mark.parametrize("write", _WRITES.values(), ids=_WRITES.keys())
async def test_a_write_into_an_agent_installed_in_the_sandboxs_own_container_runs_what_it_always_has(
        signing_store, write):
    unnamed, named = _ScriptRecorder(), _ScriptRecorder()
    await write(unnamed, "/work/out.json")
    await write(named, "/work/out.json", container="agent-api")
    assert _unstaged(named.scripts) == _unstaged(unnamed.scripts)


@pytest.mark.asyncio
@pytest.mark.parametrize("write", _WRITES.values(), ids=_WRITES.keys())
async def test_a_write_into_an_agent_installed_in_a_container_of_its_own_reaches_that_one(signing_store, write):
    sandbox = _ScriptRecorder()
    await write(sandbox, "/work/out.json", container="task")
    assert "docker exec -u 0 task mkdir -p /work" in sandbox.scripts
    assert [s.split(" ")[3] for s in sandbox.scripts if s.startswith("docker cp ")] == ["task:/work/out.json"]


@pytest.mark.asyncio
@pytest.mark.parametrize("write", _WRITES.values(), ids=_WRITES.keys())
async def test_writes_to_one_destination_stage_at_different_host_paths(signing_store, write):
    """Local sandboxes share the host's /tmp, so concurrent writes of the same path must not meet."""
    sandbox = _ScriptRecorder()
    await asyncio.gather(*(write(sandbox, "/tmp/prompt_trajectory.json") for _ in range(2)))
    staged = {s.split(" ")[2] for s in sandbox.scripts if s.startswith("docker cp ")}
    assert len(staged) == 2


@pytest.mark.asyncio
@pytest.mark.parametrize("write", _WRITES.values(), ids=_WRITES.keys())
async def test_a_failed_write_removes_what_it_staged(signing_store, write):
    sandbox = _CleanupFailingSandbox(fail_on="docker cp")
    with pytest.raises(RuntimeError):
        await write(sandbox, "/work/out.json")
    staged = next(s.split(" ")[2] for s in sandbox.scripts if s.startswith("docker cp "))
    assert any(s.startswith("rm -f ") and staged in s for s in sandbox.scripts)


class _FailingSigner:
    def __init__(self) -> None:
        self.calls = 0

    def signed_get_url(self, object_url, expires_in=3600):
        self.calls += 1
        time.sleep(0.02)
        raise ConnectionError("signer unreachable")


@pytest.mark.asyncio
async def test_a_failed_sign_stops_the_signs_still_waiting():
    """Each waiting sign would otherwise take a worker thread for a whole retry window."""
    store = _FailingSigner()
    set_object_store(store)
    try:
        artifacts = [_image(f"s3://bucket/{n}.tar.gz", f"{n}:1") for n in range(20)]
        with pytest.raises(ConnectionError):
            await _RecordingVmSandbox().load_docker_images(artifacts)
        await asyncio.sleep(0.2)
    finally:
        reset_config()
    assert store.calls <= sandbox_module._CONCURRENT_SIGNS


class _CountingStore:
    """Signs slowly, recording how many signs run at once."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self.running = self.most = 0

    def signed_get_url(self, object_url, expires_in=3600):
        with self._lock:
            self.running += 1
            self.most = max(self.most, self.running)
        time.sleep(0.02)
        with self._lock:
            self.running -= 1
        return f"https://signed/{object_url.rsplit('/', 1)[-1]}"


@pytest.mark.asyncio
async def test_a_load_bounds_how_many_signs_run_at_once():
    """Each sign holds a worker thread, for a remote signer's whole retry window when it is down."""
    store = _CountingStore()
    set_object_store(store)
    asyncio.get_running_loop().set_default_executor(ThreadPoolExecutor(max_workers=32))
    try:
        names = [f"i{n}" for n in range(20)]
        sandbox = _RecordingVmSandbox(images_stdout="\n".join(names))
        await sandbox.load_docker_images(
            [_image(f"s3://bucket/{n}.tar.gz", f"{n}:1") for n in names]
        )
    finally:
        reset_config()
    assert 1 < store.most <= sandbox_module._CONCURRENT_SIGNS


@pytest.mark.asyncio
async def test_a_file_written_on_the_host_in_chunks_decodes_with_this_machines_own_base64(tmp_path):
    """The scripts a chunked write runs, run here: a local sandbox's host is this machine, whose base64 may be macOS's,
    which takes no file argument."""
    sandbox = _ScriptRecorder()
    data = bytes(range(256)) * 1024
    target = tmp_path / "input.bin"
    await sandbox.write_host_file(data, str(target))

    for script in sandbox.scripts:
        ran = subprocess.run(["bash", "-c", script], capture_output=True, text=True)
        assert ran.returncode == 0, (script[:80], ran.stderr)

    assert target.read_bytes() == data and not (tmp_path / "input.bin.b64").exists()


@pytest.mark.asyncio
async def test_write_host_file_writes_on_the_host_in_bounded_chunks():
    import base64

    sandbox = _ScriptRecorder()
    data = b"y" * (200 * 1024)
    await sandbox.write_host_file(data, "/tmp/agentenv_run_code/input.json")

    assert sandbox.scripts[0] == "mkdir -p /tmp/agentenv_run_code"
    assert not any("docker" in s for s in sandbox.scripts)
    b64_path = "/tmp/agentenv_run_code/input.json.b64"
    assert _b64_from_chunk_scripts(sandbox.scripts, b64_path) == base64.b64encode(data).decode()
    assert sandbox.scripts[-1] == f"base64 -d < {b64_path} > /tmp/agentenv_run_code/input.json && rm -f {b64_path}"


class _ArgsRecorder(VmSandbox):
    def __init__(self, exit_code: int = 0):
        self.calls: list[tuple[str, ...]] = []
        self._exit_code = exit_code

    async def terminate(self) -> None:  # pragma: no cover
        pass

    async def exec(self, *command):  # pragma: no cover
        return None

    async def exec_with_output(self, *args):
        self.calls.append(args)
        return self._exit_code, "", "no such container"


_FAKE_DOCKER = """#!/bin/sh
case "$1" in
  inspect) echo "$RUNTIME" ;;
  cp) shift; printf '%s\\n' "$@" >> "$CP_LOG" ;;
  exec)
    shift; [ "$1" = -i ] && shift; shift 3
    case "$1" in
      mkdir) mkdir -p "$ROOT$3" ;;
      tar) tar -xof - -C "$ROOT$5" ;;
      test) [ -d "$ROOT$3" ] ;;
      *) exit 99 ;;
    esac ;;
esac
"""


class _RunsDockerCp(_ArgsRecorder):
    """Runs ``docker_cp``'s script under bash, its ``docker`` a fake: the container's root is ``root``, and the
    runtime it reports ``runtime``."""

    def __init__(self, tmp_path, runtime: str):
        super().__init__()
        self.root = tmp_path / "container"
        self.root.mkdir()
        bin_dir = tmp_path / "bin"
        bin_dir.mkdir()
        (bin_dir / "docker").write_text(_FAKE_DOCKER)
        (bin_dir / "docker").chmod(0o755)
        self.cp_log = tmp_path / "cp.log"
        self.env = {"PATH": f"{bin_dir}:/usr/bin:/bin", "RUNTIME": runtime, "ROOT": str(self.root),
                    "CP_LOG": str(self.cp_log)}

    async def exec_with_output(self, *args):
        assert args[:3] == ("sudo", "bash", "-c")
        ran = subprocess.run(["bash", "-c", *args[3:]], capture_output=True, text=True, env=self.env)
        return ran.returncode, ran.stdout, ran.stderr


@pytest.mark.asyncio
@pytest.mark.parametrize("remove_source, name", [(False, "f1.bin"), (True, "f1.bin"), (False, "-seed.json")])
async def test_a_file_copied_into_a_gvisor_container_lands_at_its_path(tmp_path, remove_source, name):
    sandbox = _RunsDockerCp(tmp_path, "runsc")
    (sandbox.root / "data docs").mkdir()
    source = tmp_path / "staged file"
    source.write_bytes(b"one\x00two")

    await sandbox.docker_cp(str(source), f"box:/data docs/{name}", remove_source=remove_source)

    assert (sandbox.root / "data docs" / name).read_bytes() == b"one\x00two"
    assert source.exists() is not remove_source
    assert not sandbox.cp_log.exists()


@pytest.mark.asyncio
async def test_a_file_copied_onto_a_gvisor_containers_folder_lands_in_it_under_its_own_name(tmp_path):
    sandbox = _RunsDockerCp(tmp_path, "runsc")
    (sandbox.root / "data").mkdir()
    source = tmp_path / "seed.json"
    source.write_text("{}")

    await sandbox.docker_cp(str(source), "box:/data")

    assert (sandbox.root / "data" / "seed.json").read_text() == "{}"
    assert (sandbox.root / "data").is_dir()


@pytest.mark.asyncio
async def test_a_folders_contents_copied_into_a_gvisor_container_land_in_its_destination(tmp_path):
    sandbox = _RunsDockerCp(tmp_path, "runsc")
    staged = tmp_path / "stage"
    (staged / "sub").mkdir(parents=True)
    (staged / "a.txt").write_text("a")
    (staged / "sub" / "b.txt").write_text("b")

    await sandbox.docker_cp(f"{staged}/.", "box:/etc/agentenv")

    assert (sandbox.root / "etc/agentenv/a.txt").read_text() == "a"
    assert (sandbox.root / "etc/agentenv/sub/b.txt").read_text() == "b"


@pytest.mark.asyncio
async def test_a_copy_into_a_gvisor_container_whose_folder_is_missing_fails(tmp_path):
    sandbox = _RunsDockerCp(tmp_path, "runsc")
    source = tmp_path / "f"
    source.write_text("x")

    with pytest.raises(RuntimeError, match="docker cp"):
        await sandbox.docker_cp(str(source), "box:/missing/f", remove_source=True)
    assert source.exists()


@pytest.mark.asyncio
@pytest.mark.parametrize("runtime, source, destination", [
    ("runc", "/tmp/a b", "box:/app/x"),
    ("", "/tmp/a b", "gone:/app/x"),
    ("runsc", "box:/app/out.txt", "/tmp/out.txt"),
])
async def test_any_other_copy_is_a_plain_docker_cp(tmp_path, runtime, source, destination):
    sandbox = _RunsDockerCp(tmp_path, runtime)

    await sandbox.docker_cp(source, destination)

    assert sandbox.cp_log.read_text().splitlines() == [source, destination]


@pytest.mark.asyncio
async def test_a_failed_docker_cp_raises_with_its_stderr():
    with pytest.raises(RuntimeError, match="(?s)exit 1.*no such container"):
        await _ArgsRecorder(exit_code=1).docker_cp("/tmp/a", "c:/x")


@pytest.mark.asyncio
async def test_a_url_the_local_store_holds_is_read_from_it_not_the_configured_store(cli_routing, monkeypatch):
    """Under namespace routing, outside an @local run, the configured store owns only its own urls."""
    set_object_store(ConfiguredObjectStore())
    local = get_config().get_object_store_for("@local/~/t")
    data = local.put("objects/data.json", b"LOCAL-DATA")
    image = local.put("images/img.tar.gz", b"LOCAL-IMAGE")
    pushed = []

    async def push(sandbox, store, object_url, vm_path):
        pushed.append((store, object_url))

    monkeypatch.setattr(sandbox_module, "push_object_over_exec", push)
    sandbox = _RecordingVmSandbox(images_stdout="myimage\n")

    await sandbox.load_object_file(data, "/tmp/data.json")
    await sandbox.load_docker_images([_image(image, "myimage:latest")])

    assert pushed == [(local, data), (local, image)]


@pytest.mark.asyncio
async def test_a_build_context_the_local_store_holds_is_pushed_over_exec_and_built(cli_routing, monkeypatch, tmp_path):
    """A bundle run writes an @local image's context to this machine's store, which signs no url."""
    set_object_store(ConfiguredObjectStore())
    (tmp_path / "Dockerfile").write_text("FROM scratch\n")
    image = DockerImageArtifact.put_context("@local/~/t/img", description="", context_path=str(tmp_path),
                                            dockerfile_path=str(tmp_path / "Dockerfile"))
    pushed = []

    async def push(sandbox, store, object_url, vm_path):
        pushed.append((object_url, vm_path))

    monkeypatch.setattr(sandbox_module, "push_object_over_exec", push)
    sandbox = _RecordingVmSandbox()

    await sandbox.load_docker_images([image])

    (work,) = _works(sandbox)
    assert image.build_context_object_url.startswith("file://")
    assert pushed == [(image.build_context_object_url, f"{work}/context.tar.gz")]
    assert f"docker build --platform linux/amd64 -f Dockerfile -t {image.image_name} ." in sandbox.scripts[-2]


def _context_image(id: str, digest: str | None, *, platform: str | None = "linux/amd64",
                   dockerfile: str | None = "Dockerfile") -> DockerImageArtifact:
    return DockerImageArtifact(id=id, version=1, description="", image_name=f"local/{id}-0123456789ab:v1",
                               build_context_object_url=f"s3://bucket/{id}/build-context.tar.gz", dockerfile_path=dockerfile,
                               platform=platform, source_digest=digest)


def _works(sandbox: _RecordingVmSandbox) -> list[str]:
    """The work folder of each build ``sandbox`` ran, in order."""
    return [match[1] for script in sandbox.scripts
            if (match := re.fullmatch(r"rm -rf (/tmp/agent-env-build-[0-9a-f]{32}) && mkdir -p \1/context", script))]


@pytest.mark.asyncio
async def test_a_context_only_image_is_built_in_the_vm_from_its_context(signing_store):
    sandbox, digest = _RecordingVmSandbox(), "sha256:" + "1" * 64

    await sandbox.load_docker_images([_context_image("a", digest)])

    (work,) = _works(sandbox)
    assert sandbox.scripts == [
        f"rm -rf {work} && mkdir -p {work}/context",
        f"curl -fsSL {sandbox_module.CURL_RETRY_FLAGS} https://signed/build-context.tar.gz -o {work}/context.tar.gz",
        f"tar -xzmf {work}/context.tar.gz -C {work}/context",
        f"cd {work}/context && docker build --platform linux/amd64 -f Dockerfile -t local/a-0123456789ab:v1 .",
        f"rm -rf {work}",
    ]


@pytest.mark.asyncio
async def test_images_with_one_source_share_a_build_and_builds_run_one_at_a_time(signing_store):
    sandbox, shared, other = _RecordingVmSandbox(), "sha256:" + "1" * 64, "sha256:" + "2" * 64

    await sandbox.load_docker_images([_context_image("a", shared), _context_image("b", other),
                                      _context_image("c", shared)])

    builds = [script for script in sandbox.scripts if "docker build" in script]
    assert len(builds) == 2
    assert builds[0].endswith("-t local/a-0123456789ab:v1 -t local/c-0123456789ab:v1 .")
    assert builds[1].endswith("-t local/b-0123456789ab:v1 .")
    first, second = _works(sandbox)
    assert sandbox.scripts.index(f"rm -rf {first}") < sandbox.scripts.index(f"rm -rf {second} && mkdir -p {second}/context")


@pytest.mark.asyncio
async def test_two_builds_of_one_context_on_one_host_each_have_a_work_folder_of_their_own(signing_store):
    """Two of the local provider's sandboxes share this machine's /tmp, and two deploys can build on one VM: a folder
    named after the context alone let one build's cleanup delete the other's context mid-build."""
    sandbox, digest = _RecordingVmSandbox(), "sha256:" + "1" * 64

    await sandbox.load_docker_images([_context_image("a", digest)])
    await sandbox.load_docker_images([_context_image("a", digest)])

    first, second = _works(sandbox)
    assert first != second


@pytest.mark.asyncio
async def test_a_build_takes_the_recorded_dockerfile_and_platform_else_linux_amd64(signing_store):
    sandbox = _AnyPlatformVm()

    await sandbox.load_docker_images([_context_image("a", "sha256:" + "1" * 64, platform=None,
                                                     dockerfile="docker/app.Dockerfile"),
                                      _context_image("b", "sha256:" + "2" * 64, platform="linux/arm64")])

    builds = [script for script in sandbox.scripts if "docker build" in script]
    assert "docker build --platform linux/amd64 -f docker/app.Dockerfile -t local/a-0123456789ab:v1 ." in builds[0]
    assert "docker build --platform linux/arm64 -f Dockerfile -t local/b-0123456789ab:v1 ." in builds[1]


@pytest.mark.asyncio
async def test_a_context_recording_no_platform_is_built_for_the_vms_own(signing_store):
    """As a bundle writes its images: a VM of any platform runs one, built for its own."""
    image = _context_image("a", "sha256:" + "1" * 64, platform=None)
    arm = _RecordingVmSandbox()
    arm.platform = "linux/arm64"

    assert arm.load_problems([image]) == []
    await arm.load_docker_images([image])

    assert any("docker build --platform linux/arm64 -f Dockerfile -t local/a-0123456789ab:v1 ." in script
               for script in arm.scripts)


class _BuildFailsVm(_RecordingVmSandbox):
    async def exec_with_output(self, *args):
        if args[:2] == ("sudo", "bash") and "docker build" in script_run(args):
            self.scripts.append(script_run(args))
            return 1, "", "failed to solve: python:3.12: not found"
        return await super().exec_with_output(*args)


@pytest.mark.asyncio
async def test_a_failed_build_names_its_image_and_still_removes_its_folder(signing_store, no_pause):
    sandbox, digest = _BuildFailsVm(), "sha256:" + "1" * 64

    with pytest.raises(RuntimeError, match="(?s)Building local/a-0123456789ab:v1 from its build context failed: .*not found"):
        await sandbox.load_docker_images([_context_image("a", digest)])

    (work,) = _works(sandbox)
    assert sandbox.scripts[-1] == f"rm -rf {work}"


class _FlakyBuildVm(_RecordingVmSandbox):
    """Its first ``docker build`` fails with ``stderr`` (or ``stdout``); any later one succeeds."""

    def __init__(self, stderr: str, stdout: str = ""):
        super().__init__()
        self._stderr, self._stdout = stderr, stdout

    async def exec_with_output(self, *args):
        if args[:2] == ("sudo", "bash") and "docker build" in script_run(args):
            self.scripts.append(script_run(args))
            first = sum("docker build" in script for script in self.scripts) == 1
            return (1, self._stdout, self._stderr) if first else (0, "", "")
        return await super().exec_with_output(*args)


# A base image's blob the registry answered 404 for, as mirror.gcr.io once did, in each builder's words.
_BASE_IMAGE_404 = {
    "legacy": "Step 1/10 : FROM mirror.gcr.io/library/python:3.12-slim\nfailed to copy: httpReadSeeker: failed "
              "open: could not fetch content descriptor sha256:9cbf (application/vnd.oci.image.config.v1+json) "
              "from remote: not found",
    "buildkit": "#4 [1/5] FROM mirror.gcr.io/library/python:3.12-slim\n#4 ERROR: failed to copy: httpReadSeeker: "
                "failed open: not found\nERROR: failed to build: failed to solve: failed to copy: httpReadSeeker: "
                "not found",
}
_RUN_FAILED = {
    "legacy": "Step 4/10 : RUN pytest\nThe command '/bin/sh -c pytest' returned a non-zero code: 1",
    "buildkit": "#7 [4/5] RUN pytest\nERROR: failed to build: failed to solve: process \"/bin/sh -c pytest\" did not "
                "complete successfully: exit code: 1",
}


@pytest.mark.asyncio
@pytest.mark.parametrize("stderr", _BASE_IMAGE_404.values(), ids=_BASE_IMAGE_404)
async def test_a_build_that_fails_fetching_an_image_runs_once_more(signing_store, no_pause, stderr):
    sandbox = _FlakyBuildVm(stderr)

    await sandbox.load_docker_images([_context_image("a", "sha256:" + "1" * 64)])

    builds = [script for script in sandbox.scripts if "docker build" in script]
    assert len(builds) == 2 and builds[0] == builds[1]
    assert sum(script.startswith("tar -xzmf") for script in sandbox.scripts) == 1


@pytest.mark.asyncio
async def test_a_retried_builds_warning_names_the_error_where_docker_wrote_it_to_stdout(signing_store, no_pause,
                                                                                      caplog):
    sandbox = _FlakyBuildVm("", stdout=_BASE_IMAGE_404["legacy"])

    with caplog.at_level("WARNING", logger=sandbox_module.__name__):
        await sandbox.load_docker_images([_context_image("a", "sha256:" + "1" * 64)])

    assert caplog.messages[-1].endswith("from remote: not found")


@pytest.mark.asyncio
@pytest.mark.parametrize("stderr", _RUN_FAILED.values(), ids=_RUN_FAILED)
async def test_a_build_whose_run_command_fails_fails_once_with_its_output(signing_store, no_pause, stderr):
    sandbox = _FlakyBuildVm(stderr)

    with pytest.raises(RuntimeError, match=re.escape(stderr.rsplit("\n", 1)[-1])):
        await sandbox.load_docker_images([_context_image("a", "sha256:" + "1" * 64)])

    assert sum("docker build" in script for script in sandbox.scripts) == 1


@pytest.mark.asyncio
async def test_tarballs_are_loaded_registry_images_pulled_and_contexts_built(signing_store, registry):
    sandbox = _RecordingVmSandbox(images_stdout="a\n")

    await sandbox.load_docker_images([_image("s3://bucket/a.tar.gz", "a:1"), _image(None, PUBLIC),
                                      _context_image("c", "sha256:" + "3" * 64)])

    assert " https://signed/a.tar.gz " in sandbox.scripts[0]
    assert sandbox.scripts[1] == f"docker pull {PUBLIC}"
    assert not any("local/c-0123456789ab" in script for script in sandbox.scripts if script.startswith("docker pull"))
    assert sandbox.scripts[-2].endswith("-t local/c-0123456789ab:v1 .")


@pytest.mark.asyncio
async def test_a_vm_installs_the_trust_dir_in_its_container_through_itself_and_cleans_up(tmp_path):
    """The container is on the VM's Docker, not this machine's: the files go into the VM, then ``docker cp`` there."""
    (tmp_path / "ca.pem").write_bytes(b"ca")
    (tmp_path / "ca-bundle.pem").write_bytes(b"bundle")
    vm = _RecordingVmSandbox()

    await vm.copy_trust_dir_into_container(tmp_path, "agent-x", "/etc/agentenv")

    scripts = vm.scripts
    staged = next(s for s in scripts if s.startswith("mkdir -p ")).removeprefix("mkdir -p ")
    assert staged.startswith("/tmp/_trust_") and "agent-x" in staged
    assert sum("base64" in s for s in scripts) == 2  # one write per file
    assert any(s.startswith(f"docker cp {staged}/. agent-x:/etc/agentenv") for s in scripts)
    assert scripts[-1] == f"rm -rf {staged}"


@pytest.mark.asyncio
async def test_start_trusting_a_container_on_a_vm_never_runs_docker_on_this_machine(tmp_path, monkeypatch):
    import agent_env.providers.sandbox_providers.local_docker.provider as ls

    monkeypatch.setattr(ls, "_copy_into_container", lambda *args: pytest.fail("docker cp ran on this machine"))
    (tmp_path / "ca.pem").write_bytes(b"ca")
    vm = _RecordingVmSandbox()

    await ls.start_trusting(vm, "agent-x", tmp_path)

    assert any(s.startswith("docker cp ") and s.endswith("agent-x:/etc/agentenv") for s in vm.scripts)
    assert vm.scripts[-1] == "docker start agent-x > /dev/null"
