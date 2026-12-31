"""Unit tests for the VM-mode Modal backend (ModalVmSandbox / ModalVmSandboxProvider).

Offline: the real Modal sandbox is mocked. These cover the Modal-specific behavior the
inherited VmSandbox contract depends on — sudo stripping (Modal runs as root), dockerd
startup + readiness polling (Modal doesn't auto-start it), and that no iptables/firewall
step runs (ports are exposed via Modal encrypted_ports)."""

from __future__ import annotations

from unittest.mock import AsyncMock, MagicMock, patch

import modal
import pytest

from agent_env.providers.sandbox_providers.modal_vm_sandbox import ModalVmSandbox, ModalVmSandboxProvider
from agent_env.providers.sandbox_providers.sandbox import VmSandbox
from agent_env.providers.sandbox_providers.sandbox_provider import SANDBOX_MODE_VM


def _sandbox(sb: MagicMock | None = None) -> ModalVmSandbox:
    sb = sb or MagicMock()
    sb.object_id = "sb-test"
    return ModalVmSandbox(sb, {18765: "https://x.modal.host"})


def test_is_vm_sandbox_in_vm_mode():
    s = _sandbox()
    assert isinstance(s, VmSandbox)
    assert s.type == "modal_vm"
    assert s.mode == SANDBOX_MODE_VM
    assert s.sandbox_id == "sb-test"
    assert s.tunnel_urls == {18765: "https://x.modal.host"}


@pytest.mark.asyncio
async def test_exec_strips_sudo():
    # The inherited VmSandbox helpers call exec("sudo", "bash", "-c", ...) / exec("sudo",
    # "docker", "images"); Modal VM has no sudo (runs as root), so it must be stripped.
    sb = MagicMock()
    sb.object_id = "sb-test"
    captured: dict = {}

    async def fake_exec(*cmd, text=False):
        captured["cmd"] = cmd
        return MagicMock()

    sb.exec.aio = fake_exec
    s = ModalVmSandbox(sb, {})
    await s.exec("sudo", "bash", "-c", "echo hi")
    assert captured["cmd"] == ("bash", "-c", "echo hi")

    await s.exec("sudo", "docker", "images")
    assert captured["cmd"] == ("docker", "images")


@pytest.mark.asyncio
async def test_exec_past_modals_arg_limit_sends_the_argv_over_stdin():
    # A parallel load of many signed image URLs runs past Modal's exec limit; the argv goes over stdin instead.
    sb = MagicMock()
    sb.object_id = "sb-test"
    captured: dict = {}
    process = MagicMock()
    process.stdin.drain.aio = AsyncMock()

    async def fake_exec(*cmd, text=False):
        captured["cmd"] = cmd
        return process

    sb.exec.aio = fake_exec
    script = " & ".join(f"(curl -fsSL 'https://b/img{i}?{'x' * 2400}' | docker load)" for i in range(36)) + " & wait"
    await ModalVmSandbox(sb, {}).exec("sudo", "bash", "-c", script)

    assert captured["cmd"] == ("bash", "-c", mvs._FROM_STDIN)
    sent = b"".join(call.args[0] for call in process.stdin.write.call_args_list)
    token, *argv, end = sent[:-1].split(b"\0")  # the argv sits between two copies of a per-exec token
    assert sent.endswith(b"\0") and end == token and argv == [b"bash", b"-c", script.encode()]
    assert all(len(call.args[0]) <= mvs._STDIN_WRITE_BYTES for call in process.stdin.write.call_args_list)
    process.stdin.write_eof.assert_called_once()


def _sent_over_stdin(argv: list[str]) -> bytes:
    """What ModalVmSandbox.exec writes to the wrapper's stdin for argv, with the threshold at 0 so any argv goes."""
    import asyncio

    process = MagicMock()
    process.stdin.drain.aio = AsyncMock()
    sb = MagicMock()
    sb.exec.aio = AsyncMock(return_value=process)
    with patch.object(mvs, "_MAX_EXEC_ARG_BYTES", 0):
        asyncio.run(ModalVmSandbox(sb, {}).exec(*argv))
    return b"".join(call.args[0] for call in process.stdin.write.call_args_list)


def test_each_exec_over_stdin_has_its_own_token():
    first, second = (_sent_over_stdin(["echo", "x"]).split(b"\0")[0] for _ in range(2))
    assert first != second


@pytest.mark.asyncio
async def test_exec_over_stdin_rejects_an_argument_with_a_nul_before_sending_anything():
    # Over stdin a NUL would silently split one argument in two; subprocess refuses it, and so does this.
    sb = MagicMock()
    sb.object_id = "sb-test"
    sb.exec.aio = AsyncMock()
    vm = ModalVmSandbox(sb, {})

    with pytest.raises(ValueError, match="null"):
        await vm.exec("bash", "-c", "x" * mvs._MAX_EXEC_ARG_BYTES, "a\0b")
    sb.exec.aio.assert_not_called()

    await vm.exec("echo", "a\0b")  # under the threshold nothing changes: it goes to Modal as it always did
    sb.exec.aio.assert_awaited_once_with("echo", "a\0b", text=False)


@pytest.mark.asyncio
async def test_exec_a_full_file_write_chunk_stays_plain_argv():
    # A 32 KiB chunk of a file write (`_write_bytes_to_vm_path`) is under Modal's cap, so it goes as argv, not stdin.
    sb = MagicMock()
    sb.object_id = "sb-test"
    captured: dict = {}

    async def fake_exec(*cmd, text=False):
        captured["cmd"] = cmd
        return MagicMock()

    sb.exec.aio = fake_exec
    script = f"printf '%s' '{'A' * ModalVmSandbox._WFT_CHUNK_BYTES}' >> /tmp/f.b64"
    await ModalVmSandbox(sb, {}).exec("bash", "-c", script)

    assert captured["cmd"] == ("bash", "-c", script)


@pytest.mark.asyncio
async def test_exec_switches_to_stdin_just_past_the_argv_limit():
    sb = MagicMock()
    sb.object_id = "sb-test"
    seen: list = []
    process = MagicMock()
    process.stdin.drain.aio = AsyncMock()

    async def fake_exec(*cmd, text=False):
        seen.append(cmd)
        return process

    sb.exec.aio = fake_exec
    fixed = len(b"bash") + len(b"-c") + 2  # the two other args and their NULs/separators
    at_limit = "x" * (mvs._MAX_EXEC_ARG_BYTES - fixed - 1)
    await ModalVmSandbox(sb, {}).exec("bash", "-c", at_limit)
    await ModalVmSandbox(sb, {}).exec("bash", "-c", at_limit + "xx")

    assert seen[0] == ("bash", "-c", at_limit)
    assert seen[1] == ("bash", "-c", mvs._FROM_STDIN)


def _bash_has_mapfile_d() -> bool:
    import subprocess

    return subprocess.run(["bash", "-c", 'mapfile -d "" a </dev/null'], capture_output=True).returncode == 0


@pytest.mark.skipif(not _bash_has_mapfile_d(), reason="needs bash 4.4+ (mapfile -d), as the VM has")
def test_from_stdin_runs_a_nul_separated_argv():
    # The wrapper reads the argv back intact: quotes, spaces, newlines and all.
    import subprocess

    argv = ["bash", "-c", 'printf "%s|" "$@"', "_", "a b", "it's", "x\ny"]
    out = subprocess.run(["bash", "-c", mvs._FROM_STDIN], input=_sent_over_stdin(argv),
                         capture_output=True, check=True)
    assert out.stdout == b"a b|it's|x\ny|"


@pytest.mark.skipif(not _bash_has_mapfile_d(), reason="needs bash 4.4+ (mapfile -d), as the VM has")
def test_from_stdin_runs_a_script_past_linuxs_128_kib_argument_limit(tmp_path):
    # One argument past MAX_ARG_STRLEN can't be exec'd; the -c script runs from a file, with its $0 and $@, and the
    # file is gone after.
    import os
    import subprocess

    script = "# " + "x" * (200 * 1024) + '\nprintf "%s|" "$0" "$@"'
    argv = ["bash", "-c", script, "name", "a b", "c"]
    out = subprocess.run(["bash", "-c", mvs._FROM_STDIN], input=_sent_over_stdin(argv),
                         capture_output=True, check=True, env={**os.environ, "TMPDIR": str(tmp_path)})
    assert out.stdout == b"name|a b|c|"
    assert list(tmp_path.iterdir()) == []


@pytest.mark.skipif(not _bash_has_mapfile_d(), reason="needs bash 4.4+ (mapfile -d), as the VM has")
def test_from_stdin_leaves_another_programs_dash_c_as_it_is(tmp_path):
    # Only a shell's -c is a shell script; python3 -c gets its own source, not the eval.
    import os
    import shutil
    import subprocess

    python = shutil.which("python3")
    source = "# " + "x" * (40 * 1024) + "\nimport sys; print(sys.argv[1:])"
    argv = [python, "-c", source, "a b"]
    out = subprocess.run(["bash", "-c", mvs._FROM_STDIN], input=_sent_over_stdin(argv),
                         capture_output=True, check=True, env={**os.environ, "TMPDIR": str(tmp_path)})
    assert out.stdout == b"['a b']\n"
    assert list(tmp_path.iterdir()) == []


def _wrapper(stream: bytes, env: dict | None = None):
    import os
    import subprocess

    return subprocess.run(["bash", "-c", mvs._FROM_STDIN], input=stream, capture_output=True,
                          env={**os.environ, **(env or {})})


@pytest.mark.skipif(not _bash_has_mapfile_d(), reason="needs bash 4.4+ (mapfile -d), as the VM has")
def test_from_stdin_quotes_its_temp_path_so_a_tmpdir_with_a_space_still_runs_the_script(tmp_path):
    tmp = tmp_path / "a dir"
    tmp.mkdir()
    out = _wrapper(_sent_over_stdin(["bash", "-c", 'printf "%s|" "$0" "$@"', "name", "a b"]), {"TMPDIR": str(tmp)})
    assert (out.returncode, out.stdout) == (0, b"name|a b|")
    assert list(tmp.iterdir()) == []


@pytest.mark.skipif(not _bash_has_mapfile_d(), reason="needs bash 4.4+ (mapfile -d), as the VM has")
def test_from_stdin_fails_with_one_line_on_stderr_when_the_script_file_is_gone_before_it_is_read(tmp_path):
    # A shell that clears the temp dir before it starts stands in for a file removed between its write and its read.
    import shutil

    shim = tmp_path / "bash"
    shim.write_text(f'#!/bin/sh\nrm -f "$TMPDIR"/tmp.*\nexec {shutil.which("bash")} "$@"\n')
    shim.chmod(0o755)
    tmp = tmp_path / "tmp"
    tmp.mkdir()
    out = _wrapper(_sent_over_stdin([str(shim), "-c", "echo SCRIPT-RAN"]), {"TMPDIR": str(tmp)})
    assert out.returncode != 0
    assert b"SCRIPT-RAN" not in out.stdout
    assert len(out.stderr.splitlines()) == 1


@pytest.mark.skipif(not _bash_has_mapfile_d(), reason="needs bash 4.4+ (mapfile -d), as the VM has")
def test_from_stdin_fails_with_one_line_on_stderr_when_it_cannot_create_the_script_file(tmp_path):
    out = _wrapper(_sent_over_stdin(["bash", "-c", "echo SCRIPT-RAN"]), {"TMPDIR": str(tmp_path / "missing")})
    assert out.returncode != 0
    assert b"SCRIPT-RAN" not in out.stdout
    assert len(out.stderr.splitlines()) == 1


@pytest.mark.skipif(not _bash_has_mapfile_d(), reason="needs bash 4.4+ (mapfile -d), as the VM has")
def test_from_stdin_leaves_the_environment_as_a_direct_run_sees_it():
    # The caller's variables named like the wrapper's own scratch ones (a, f) reach the script untouched, and nothing
    # of the wrapper is left set beside them.
    import os
    import subprocess

    script = 'printf "a=[%s] f=[%s]\\n" "$a" "$f"; compgen -v | grep -c "^_ae_"; true'
    env = {**os.environ, "a": "ENVA", "f": "ENVF"}
    direct = subprocess.run(["bash", "-c", script], capture_output=True, env=env)
    out = _wrapper(_sent_over_stdin(["bash", "-c", script]), env)
    assert direct.stdout == b"a=[ENVA] f=[ENVF]\n0\n"
    assert out.stdout == direct.stdout


@pytest.mark.skipif(not _bash_has_mapfile_d(), reason="needs bash 4.4+ (mapfile -d), as the VM has")
@pytest.mark.parametrize("argv, code", [
    (["/nonexistent/bash", "-c", "echo hi"], 127),
    (["bash", "-c", "echo hi", "name", "x" * (200 * 1024)], 126),  # one argument past Linux's 128 KiB cap
], ids=["program missing", "argument too long"])
def test_from_stdin_removes_its_temp_file_when_the_exec_fails(tmp_path, argv, code):
    out = _wrapper(_sent_over_stdin(argv), {"TMPDIR": str(tmp_path)})
    assert out.returncode == code
    assert list(tmp_path.iterdir()) == []


@pytest.mark.skipif(not _bash_has_mapfile_d(), reason="needs bash 4.4+ (mapfile -d), as the VM has")
def test_from_stdin_runs_nothing_from_a_truncated_stream(tmp_path):
    # However short the stream is cut (empty, inside an argument, at an argument's end), nothing runs and it fails;
    # only the full stream, or one missing just its last NUL, does.
    work, tmp = tmp_path / "work", tmp_path / "tmp"
    work.mkdir()
    tmp.mkdir()
    full = _sent_over_stdin(["bash", "-c", f"cd {work} && touch ran-first && touch ran-second", "name", "a b"])
    for cut in range(len(full) - 1):
        out = _wrapper(full[:cut], {"TMPDIR": str(tmp)})
        assert out.returncode != 0, cut
        assert list(work.iterdir()) == [], cut
        assert list(tmp.iterdir()) == [], cut
    assert _wrapper(full, {"TMPDIR": str(tmp)}).returncode == 0
    assert sorted(p.name for p in work.iterdir()) == ["ran-first", "ran-second"]


@pytest.mark.skipif(not _bash_has_mapfile_d(), reason="needs bash 4.4+ (mapfile -d), as the VM has")
@pytest.mark.parametrize("shell", ["bash", "sh"])
@pytest.mark.parametrize("script", [
    "echo a \\\n",  # a line continuation at the very end
    "cat <<EOF\nbody\n\n",  # a here-document that never ends: its trailing newlines are part of its body
    "echo before\nif true; then\necho in",  # a syntax error still runs what came before and fails
    "-foo",  # not a script at all: bash/sh read it as options
    "echo ok\n\n\n",
    "echo $LINENO\n\necho $LINENO",  # the script's first line is line 1
], ids=["line continuation", "here-document never ends", "syntax error", "leading dash", "trailing newlines", "LINENO"])
def test_from_stdin_runs_a_script_the_way_bash_c_runs_it(shell, script):
    import subprocess

    argv = [shell, "-c", script, "name", "a b"]
    direct = subprocess.run(argv, capture_output=True, stdin=subprocess.DEVNULL)
    out = _wrapper(_sent_over_stdin(argv))
    assert (out.returncode, out.stdout) == (direct.returncode, direct.stdout)


@pytest.mark.asyncio
async def test_setup_starts_dockerd_polls_until_ready_and_skips_iptables():
    s = _sandbox()
    s._VM_READY_POLL_INTERVAL = 0  # don't actually sleep between polls
    s.exec_script = AsyncMock(return_value="")
    # `docker info`: down once, then ready.
    s.exec_with_output = AsyncMock(side_effect=[(1, "", "Cannot connect"), (0, "ok", "")])

    await s.setup_vm_for_gateway([18765])

    # One exec_script call: start dockerd. (The log forwarder is NOT started here — it
    # runs as a child of the sandbox main process; see test_main_script_* below.)
    assert s.exec_script.await_count == 1
    launch_script = s.exec_script.await_args_list[0].args[0]
    assert "dockerd" in launch_script
    assert "iptables" not in launch_script  # Modal exposes ports via encrypted_ports
    assert "modal_vm_log_forwarder" not in launch_script  # forwarder is in the main process
    # dockerd starts with json-file log rotation (daemon flags, no file written) so
    # container logs can't fill the rootfs.
    assert "--log-opt" in launch_script
    assert "max-size" in launch_script
    assert "max-file" in launch_script
    assert "daemon.json" not in launch_script  # passed as flags, not a written config file
    # polled `docker info` until it returned 0.
    assert s.exec_with_output.await_count == 2
    assert s.exec_with_output.await_args_list[0].args == ("docker", "info")


def test_main_script_streams_logs_to_stdout_and_is_a_bulletproof_keepalive():
    # The sandbox main process surfaces container logs in the Modal dashboard AND keeps the
    # VM alive. Two decoupled parts:
    from agent_env.providers.sandbox_providers.modal_vm_sandbox import _KEEPALIVE_CMD, _MAIN_SCRIPT

    assert _KEEPALIVE_CMD[:2] == ("sh", "-c")
    assert _KEEPALIVE_CMD[2] == _MAIN_SCRIPT
    # (1) a forwarder (backgrounded child of this process) that streams each container's
    #     logs, name-prefixed + unbuffered, to THIS process's stdout — which Modal captures.
    #     No spool file: nothing is written to disk, so no second on-disk copy and nothing
    #     to clean up.
    assert "docker logs -f" in _MAIN_SCRIPT
    assert "docker ps -aq" in _MAIN_SCRIPT  # -aq (not -q): also dump the logs of containers that already exited
    assert "docker events" in _MAIN_SCRIPT  # every container start is followed, not each id once
    assert "sed -u" in _MAIN_SCRIPT  # unbuffered -> lines flush immediately
    assert ") </dev/null &" in _MAIN_SCRIPT  # forwarder backgrounded -> keepalive is the foreground
    assert "/var/log/agg.log" not in _MAIN_SCRIPT  # no spool file -> no extra disk copy
    assert "tail -F" not in _MAIN_SCRIPT  # not tailing a file anymore
    # (2) a keepalive that never exits, so a forwarder crash can't take the env down
    #     (equivalent to the old `sleep infinity` main process).
    assert "while true" in _MAIN_SCRIPT
    assert "sleep 3600" in _MAIN_SCRIPT


_FAKE_DOCKER = r"""#!/bin/sh
# docker stand-in. `info` fails until $W/ready exists. `ps -aq` lists $W/ids (created or running). `logs -f <id>`, like
# docker's, ends at once for a container that isn't running (it has no logs yet) and otherwise prints a line and
# follows. `events` streams $W/events, one start per line: "<id> <unix time> <name>".
case "$1" in
  info) [ -f "$W/ready" ] ;;
  ps) cat "$W/ids" 2>/dev/null ;;
  inspect) echo "/name-$4" ;;
  logs) for a; do last=$a; done
        grep -qx "$last" "$W/running" 2>/dev/null || exit 0
        echo "line from $last"; exec sleep 600 ;;
  events) touch "$W/events"; exec tail -n +1 -f "$W/events" ;;
esac
"""


def test_main_script_forwarder_follows_every_container_start(tmp_path):
    # FD-7164: compose creates every service before it starts them, so at boot the earlier forwarder (one follower per
    # container id, the first time `docker ps -a` listed it) followed containers that weren't running yet; those
    # followers ended at once and were never retried, and only the servicedb's logs reached Modal. The forwarder now
    # waits for dockerd, follows what exists, then follows each container *start*: services started later and
    # containers that restart are followed too, and a replayed start for one it already follows isn't doubled.
    import os
    import shutil
    import signal
    import subprocess
    import time

    from agent_env.providers.sandbox_providers.modal_vm_sandbox import _MAIN_SCRIPT

    if not shutil.which("timeout"):
        pytest.skip("needs coreutils `timeout` (the sandbox VM has it)")
    (tmp_path / "docker").write_text(_FAKE_DOCKER)
    (tmp_path / "docker").chmod(0o755)
    env = dict(os.environ, PATH=f"{tmp_path}:{os.environ['PATH']}", W=str(tmp_path))
    out = open(tmp_path / "out.txt", "w")
    proc = subprocess.Popen(["sh", "-c", _MAIN_SCRIPT], env=env, stdout=out, stderr=subprocess.STDOUT,
                            start_new_session=True)

    def start(c):
        with open(tmp_path / "running", "a") as f:
            f.write(f"{c}\n")
        with open(tmp_path / "events", "a") as f:
            f.write(f"{c} {int(time.time()) + 5} name-{c}\n")

    def wait_for(counts):
        deadline, text = time.time() + 20, ""
        while time.time() < deadline:
            text = (tmp_path / "out.txt").read_text()
            if all(text.count(f"[name-{c}] line from {c}") >= n for c, n in counts.items()):
                break
            time.sleep(0.3)
        return text

    try:
        # compose has created three services and started only the servicedb; dockerd isn't up yet
        (tmp_path / "ids").write_text("servicedb\ngateway\npennyfold\n")
        (tmp_path / "running").write_text("servicedb\n")
        (tmp_path / "events").write_text("servicedb 0 name-servicedb\n")  # its start, replayed by `docker events`
        time.sleep(2)
        assert "line from" not in (tmp_path / "out.txt").read_text()
        (tmp_path / "ready").touch()
        wait_for({"servicedb": 1})
        start("gateway")
        start("pennyfold")
        wait_for({"gateway": 1, "pennyfold": 1})
        start("gateway")  # a restart: its follower ended with the old run, so the new run is followed again
        text = wait_for({"gateway": 2, "pennyfold": 1})
        time.sleep(1)
        text = (tmp_path / "out.txt").read_text()
        assert text.count("[name-servicedb] line from servicedb") == 1, text
        assert text.count("[name-gateway] line from gateway") == 2, text
        assert text.count("[name-pennyfold] line from pennyfold") == 1, text
    finally:
        os.killpg(proc.pid, signal.SIGKILL)
        out.close()


@pytest.mark.asyncio
async def test_setup_raises_with_dockerd_log_on_timeout():
    s = _sandbox()
    s._VM_READY_TIMEOUT = 0  # deadline already passed -> no polls, go straight to log+raise
    s._VM_READY_POLL_INTERVAL = 0
    s.exec_script = AsyncMock(return_value="")
    s.exec_with_output = AsyncMock(return_value=(0, "dockerd boom log", ""))

    with pytest.raises(RuntimeError, match="dockerd not ready"):
        await s.setup_vm_for_gateway([18765])
    # the failure surfaces the dockerd log tail for debugging
    assert s.exec_with_output.await_args.args[0] == "tail"


def test_provider_init_is_self_contained():
    # Standalone provider: constructs without touching Modal/network and is not coupled to
    # ModalSandboxProvider.
    from agent_env.providers.sandbox_providers.modal_sandbox import ModalSandboxProvider

    p = ModalVmSandboxProvider()
    assert not isinstance(p, ModalSandboxProvider)
    assert p._client is None and p._apps == {}


# ── object downloads: the aria2c range pool ───────────────────────────────────────

from agent_env.config import get_config, reset_config  # noqa: E402
from agent_env.providers.sandbox_providers import modal_vm_sandbox as mvs  # noqa: E402
from agent_env.store import set_object_store  # noqa: E402
from tst.unit.store.fakes import ConfiguredObjectStore  # noqa: E402

URL = "https://bucket.s3.amazonaws.com/artifacts/file/x/1/x.zip?X-Amz-Signature=abc&X-Amz-Expires=3600"


def _summary(rc=0, nbytes=3, seconds=1, msg=""):
    return f"{mvs._DL_SUMMARY} rc={rc} bytes={nbytes} seconds={seconds} msg={msg}\n"


class _ScriptedVm(ModalVmSandbox):
    """Download scripts answer with the scripted summary lines in order; an int output is a transport drop."""

    def __init__(self, outputs):
        sb = MagicMock()
        sb.object_id = "sb-dl"
        super().__init__(sb, {})
        self.scripts: list[str] = []
        self._outputs = list(outputs)

    async def exec_with_output(self, *args):
        script = args[-1]
        self.scripts.append(script)
        if mvs._DL_SUMMARY in script:
            out = self._outputs.pop(0)
            return (out, "", "") if isinstance(out, int) else (0, out, "")
        return 0, "", ""

    def downloads(self):
        return [s for s in self.scripts if mvs._DL_SUMMARY in s]


class _Store:
    """Signs any object url and counts the URLs minted."""

    def __init__(self):
        self.minted = 0

    def signed_get_url(self, object_url, expires_in=3600):
        self.minted += 1
        return f"https://signed/{object_url.rsplit('/', 1)[-1]}?n={self.minted}"

    def get(self, object_url):  # pragma: no cover
        raise AssertionError("a signing store must not stream bytes through agent-env")


@pytest.fixture
def store():
    s = _Store()
    set_object_store(s)
    yield s
    reset_config()


def test_dl_settings_default_and_env_override(monkeypatch):
    assert mvs._dl_setting("CONNECTIONS", mvs._DL_CONNECTIONS) == 16
    monkeypatch.setenv("AGENT_ENV_MODAL_VM_DOWNLOAD_CONNECTIONS", "4")
    monkeypatch.setenv("AGENT_ENV_MODAL_VM_DOWNLOAD_ATTEMPTS", "")
    assert mvs._dl_setting("CONNECTIONS", mvs._DL_CONNECTIONS) == 4
    assert mvs._dl_setting("ATTEMPTS", mvs._DL_ATTEMPTS) == 3  # empty = unset
    monkeypatch.setenv("AGENT_ENV_MODAL_VM_DOWNLOAD_CONNECTIONS", "eight")
    with pytest.raises(ValueError, match="AGENT_ENV_MODAL_VM_DOWNLOAD_CONNECTIONS"):
        mvs._dl_setting("CONNECTIONS", mvs._DL_CONNECTIONS)


def test_download_script_shape(monkeypatch):
    script = mvs._render_download_script(URL, "/app/_artifact_staging/x.zip", fresh=False)
    assert script.count(URL) == 1 and "url=" in script and '"$url"' in script
    assert "timeout -k 15 1800 aria2c" in script
    assert "--max-connection-per-server=16 --split=16 --min-split-size=4M --lowest-speed-limit=0" in script
    assert "--show-console-readout=false" in script
    assert "--continue=true" in script and "--max-tries=8" in script and "curl" not in script
    assert script.rstrip().endswith("exit 0")
    assert f'echo "{mvs._DL_SUMMARY} rc=$rc bytes=$bytes' in script
    # URLs and long tokens are masked before the tail is taken
    assert "sed -E 's#https?://[^[:space:]]+#<url>#g; s#[A-Za-z0-9%+/=_-]{40,}#<token>#g' | tail -c 400" in script
    monkeypatch.setenv("AGENT_ENV_MODAL_VM_DOWNLOAD_CONNECTIONS", "40")  # clamped to aria2c's cap
    monkeypatch.setenv("AGENT_ENV_MODAL_VM_DOWNLOAD_DEADLINE_S", "900")
    script = mvs._render_download_script(URL, "/tmp/x", fresh=True)
    assert "timeout -k 15 900 aria2c" in script and "--max-connection-per-server=16 --split=16" in script


def test_first_attempt_clears_stale_state_and_later_attempts_resume():
    fresh = mvs._render_download_script(URL, "/tmp/_s3_x", fresh=True)
    resume = mvs._render_download_script(URL, "/tmp/_s3_x", fresh=False)
    assert 'rm -f "$out" "$out.aria2"' in fresh and fresh.index('rm -f "$out"') < fresh.index("aria2c")
    assert 'rm -f "$out" "$out.aria2"' not in resume and "--continue=true" in resume


def test_parse_download_summary():
    assert mvs._parse_download_summary("noise\n" + _summary(rc=22, nbytes=12, seconds=7, msg="status=403 <url>")) == (22, 12, 7, "status=403 <url>")
    assert mvs._parse_download_summary("nothing here\n") is None
    assert mvs._not_found(3, "") and mvs._not_found(4, "") and mvs._not_found(22, "status=404") and not mvs._not_found(22, "status=403")


@pytest.mark.asyncio
async def test_download_first_attempt_ok(store):
    """The URL signed to pick the path is the first attempt's."""
    vm = _ScriptedVm([_summary()])
    await vm.load_object_file("s3://b/x.zip", "/app/x.zip")
    assert len(vm.downloads()) == 1
    assert store.minted == 1


@pytest.mark.asyncio
async def test_download_retries_with_a_fresh_url(store):
    vm = _ScriptedVm([_summary(rc=22, msg="status=403 <url>"), _summary()])
    await vm.load_object_file("s3://b/x.zip", "/app/x.zip")
    first, second = vm.downloads()
    assert "?n=1" in first and "?n=2" in second
    assert 'rm -f "$out" "$out.aria2"' in first and 'rm -f "$out"' not in second  # attempt 2 resumes


@pytest.mark.asyncio
async def test_a_stale_probe_url_is_re_signed(store, monkeypatch):
    """A download that queued for a slot can outlive the URL signed to pick its path."""
    monkeypatch.setattr(mvs, "_FRESH_URL_SECONDS", -1)
    vm = _ScriptedVm([_summary()])
    await vm.load_object_file("s3://b/x.zip", "/app/x.zip")
    assert "?n=2" in vm.downloads()[0]


@pytest.mark.asyncio
async def test_the_first_script_to_run_clears_stale_state_even_after_a_failed_sign(store, monkeypatch):
    """The path may hold another object's bytes, which a resumed download would splice onto."""
    monkeypatch.setattr(mvs, "_FRESH_URL_SECONDS", -1)
    signs = iter([store.signed_get_url, _refuse, store.signed_get_url])
    monkeypatch.setattr(store, "signed_get_url", lambda url, expires_in=3600: next(signs)(url))
    vm = _ScriptedVm([_summary()])
    await vm.load_object_file("s3://b/x.zip", "/app/x.zip")
    [first] = vm.downloads()
    assert 'rm -f "$out" "$out.aria2"' in first


@pytest.mark.asyncio
async def test_a_failed_re_sign_costs_one_attempt(store, monkeypatch):
    signs = iter([store.signed_get_url, _refuse, store.signed_get_url])
    monkeypatch.setattr(store, "signed_get_url", lambda url, expires_in=3600: next(signs)(url))
    vm = _ScriptedVm([_summary(rc=1, msg="recv failure"), _summary()])
    await vm.load_object_file("s3://b/x.zip", "/app/x.zip")
    assert len(vm.downloads()) == 2


def _refuse(url):
    raise ConnectionError("signer unreachable")


@pytest.mark.asyncio
async def test_download_not_found_raises_immediately(store):
    vm = _ScriptedVm([_summary(rc=3, msg="Resource not found"), _summary()])
    with pytest.raises(RuntimeError, match="not found"):
        await vm.load_object_file("s3://b/missing.zip", "/app/missing.zip")
    assert len(vm.downloads()) == 1


@pytest.mark.asyncio
async def test_download_transport_drop_then_deadline_then_ok(store):
    vm = _ScriptedVm([-1, -1, _summary(rc=124, nbytes=1000), _summary()])  # exec_script retries -1 once itself
    await vm.load_object_file("s3://b/x.zip", "/app/x.zip")
    assert len(vm.downloads()) == 4


@pytest.mark.asyncio
async def test_download_attempts_exhausted_cleans_up_and_raises(store, monkeypatch):
    monkeypatch.setenv("AGENT_ENV_MODAL_VM_DOWNLOAD_ATTEMPTS", "2")
    vm = _ScriptedVm([_summary(rc=1, msg="recv failure"), _summary(rc=1, msg="recv failure again")])
    with pytest.raises(RuntimeError, match="failed after 2 attempts.*recv failure again"):
        await vm.load_object_file("s3://b/x.zip", "/app/x.zip")
    assert any(s.startswith("rm -f /app/x.zip") for s in vm.scripts)
    assert any(s.startswith("rm -f /app/x.zip.aria2") for s in vm.scripts)


@pytest.mark.asyncio
async def test_an_object_the_store_cannot_sign_goes_over_stdin(monkeypatch):
    class _Local:
        def signed_get_url(self, object_url, expires_in=3600):
            return None

    pushed = []

    async def push(sandbox, store, object_url, vm_path):
        pushed.append((sandbox, store, object_url, vm_path))

    monkeypatch.setattr(mvs, "push_object_over_stdin", push)
    store = _Local()
    set_object_store(store)
    try:
        vm = _ScriptedVm([])
        await vm.load_object_file("file:///store/x", "/app/x")
    finally:
        reset_config()
    assert pushed == [(vm, store, "file:///store/x", "/app/x")]
    assert not vm.downloads()


@pytest.mark.asyncio
async def test_a_stdin_exec_feeds_the_script_and_returns_what_it_printed():
    process = MagicMock()
    process.stdin.drain.aio = AsyncMock()
    process.wait.aio = AsyncMock(return_value=0)
    process.stdout.read.aio = AsyncMock(return_value=b"abc123  -\n")
    process.stderr.read.aio = AsyncMock(return_value=b"2+0 records in\n")
    sb = MagicMock()
    sb.exec.aio = AsyncMock(return_value=process)

    async def pieces():
        yield b"QUJD"
        yield b"REVG"

    result = await _sandbox(sb)._exec_with_stdin("base64 -d | dd of=/tmp/x && sha256sum /tmp/x", pieces())

    assert result == (0, "abc123  -\n", "2+0 records in\n")
    sb.exec.aio.assert_awaited_once_with("bash", "-c", "base64 -d | dd of=/tmp/x && sha256sum /tmp/x", text=False)
    assert [c.args for c in process.stdin.write.call_args_list] == [(b"QUJD",), (b"REVG",)]
    process.stdin.write_eof.assert_called_once()


@pytest.mark.asyncio
async def test_a_url_the_local_store_holds_is_read_from_it_not_the_configured_store(cli_routing, monkeypatch):
    set_object_store(ConfiguredObjectStore())
    local = get_config().get_object_store_for("@local/~/t")
    url = local.put("objects/x.zip", b"LOCAL")
    pushed = []

    async def push(sandbox, store, object_url, vm_path):
        pushed.append((store, object_url))

    monkeypatch.setattr(mvs, "push_object_over_stdin", push)
    vm = _ScriptedVm([])
    await vm.load_object_file(url, "/app/x.zip")
    assert pushed == [(local, url)] and not vm.downloads()


@pytest.mark.asyncio
async def test_host_file_writes_stay_under_modals_exec_command_limit():
    import base64

    s = _sandbox()
    commands: list[tuple[str, ...]] = []

    async def record(*args):
        commands.append(args)
        return 0, "", ""

    s.exec_with_output = record
    data = b"z" * (300 * 1024)
    await s.write_host_file(data, "/tmp/run/input.json")

    assert max(sum(len(a) for a in c) for c in commands) < 48 * 1024
    appended = "".join(
        c[-1].split(" ", 2)[2].rsplit(" >> ", 1)[0].strip("'") for c in commands if c[-1].startswith("printf '%s' ")
    )
    assert appended == base64.b64encode(data).decode()


@pytest.mark.asyncio
async def test_apps_are_looked_up_in_the_configured_environment():
    provider = ModalVmSandboxProvider(environment_name="rl-prod")
    provider._get_client = AsyncMock(return_value=MagicMock())  # type: ignore[method-assign]
    with patch("agent_env.providers.sandbox_providers.modal_vm_sandbox.modal.App.lookup") as lookup:
        lookup.aio = AsyncMock(return_value=MagicMock())
        await provider._get_app("agent-env-p")
    assert lookup.aio.call_args.kwargs["environment_name"] == "rl-prod"


@pytest.mark.parametrize("found", [True, False], ids=["live or finished", "gone"])
@pytest.mark.asyncio
async def test_terminate_sandbox_terminates_a_vm_by_id_and_counts_one_modal_no_longer_knows_as_gone(found):
    provider = ModalVmSandboxProvider()
    provider._get_client = AsyncMock(return_value=MagicMock())  # type: ignore[method-assign]
    sb = MagicMock()
    sb.get_tags.aio = AsyncMock(return_value={})
    sb.terminate.aio = AsyncMock()
    with patch("agent_env.providers.sandbox_providers.modal_sandbox.modal.Sandbox.from_id") as from_id:
        from_id.aio = (AsyncMock(return_value=sb) if found
                       else AsyncMock(side_effect=modal.exception.NotFoundError("Sandbox not found")))
        await provider.terminate_sandbox("sb-vm")

    assert sb.terminate.aio.await_count == (1 if found else 0)
    sb.tunnels.aio.assert_not_called()


# ── a computer's disk form: the launcher as the sandbox's image, under nested virtualization ──

import shlex  # noqa: E402
from pathlib import Path  # noqa: E402
from types import SimpleNamespace  # noqa: E402

from agent_env.providers.sandbox_providers.disk_launcher import RESET, launcher_variables  # noqa: E402
from agent_env.providers.sandbox_providers.local_docker.disk import Exported  # noqa: E402

DISK_IMAGE = "localhost:5000/agentenv-computers:" + "1" * 64 + "@sha256:" + "a" * 64


@pytest.fixture
def modal_fake(monkeypatch):
    """Modal's create, with each call's command and arguments, a sandbox's tunnel, the disk's export and the launcher's
    image recorded; and each secret's variables."""
    made = SimpleNamespace(creates=[], secrets=[], exported=[], launcher=MagicMock(name="launcher"),
                           export=Exported(Path("/cache/disk.img.zst")))

    async def create(*command, **kwargs):
        made.creates.append((command, kwargs))
        sb = MagicMock()
        sb.object_id = f"sb-{len(made.creates)}"
        sb.tunnels.aio = AsyncMock(return_value={port: SimpleNamespace(host=f"{sb.object_id}-{port}.w.modal.host",
                                                                       port=443) for port in kwargs["encrypted_ports"]})
        sb.exec.aio = AsyncMock(side_effect=AssertionError("a disk's sandbox runs nothing at create"))
        return sb

    monkeypatch.setattr(mvs.modal.Sandbox, "create", SimpleNamespace(aio=create))
    monkeypatch.setattr(mvs.modal.Secret, "from_dict", lambda variables: made.secrets.append(variables) or variables)
    monkeypatch.setattr(mvs, "exported_disk", lambda image, platform: made.exported.append((image, platform))
                        or made.export)
    monkeypatch.setattr(mvs, "_launcher", AsyncMock(return_value=made.launcher))
    monkeypatch.setattr(mvs, "_log_sandbox_started", AsyncMock())
    return made


def _vm_provider(**config) -> ModalVmSandboxProvider:
    provider = ModalVmSandboxProvider(app_name="agent-env-test", **config)
    provider._get_app = AsyncMock(return_value=MagicMock())  # type: ignore[method-assign]
    provider._get_client = AsyncMock(return_value=MagicMock())  # type: ignore[method-assign]
    return provider


def test_modal_vm_boots_amd64_disks_linux_windows_and_android():
    assert ModalVmSandboxProvider.disk_image_platforms() == frozenset({"linux/amd64", "windows/amd64",
                                                                       "android/amd64"})


@pytest.mark.asyncio
async def test_a_disk_boots_in_a_vm_sandbox_whose_image_is_the_launcher_with_the_disk_mounted_at_create(modal_fake):
    """No Docker in it, nested virtualization, KVM required, the seed and the driver's port handed to the launcher, and
    the VM's size plus the launcher's own memory."""
    sandbox = await _vm_provider().create_vm(image=DISK_IMAGE, env={"ENVIRONMENT_NAME": "desk"}, exposed_ports=[18765],
                                             cpu=2, memory=4096, timeout=3600)

    ((command, kwargs),) = modal_fake.creates
    assert modal_fake.exported == [(DISK_IMAGE, "linux/amd64")]
    modal_fake.launcher.add_local_file.assert_called_once_with(Path("/cache/disk.img.zst"), "/disk/disk.img.zst",
                                                               copy=False)
    assert command == ("/usr/local/bin/launch",) and kwargs["image"] is modal_fake.launcher.add_local_file.return_value
    assert {key: kwargs[key] for key in ("runtime", "experimental_options", "cpu", "memory", "timeout", "idle_timeout",
                                         "encrypted_ports")} == {
        "runtime": "vm", "experimental_options": {"enable_nested_virt": True}, "cpu": 2, "memory": 6144,
        "timeout": 3600, "idle_timeout": 1800, "encrypted_ports": [18765]}
    assert "region" not in kwargs and kwargs["secrets"] == modal_fake.secrets
    assert modal_fake.secrets == [{**launcher_variables([18765], {"ENVIRONMENT_NAME": "desk"}, 2, 4096),
                                   "VM_DISK": "/disk/disk.img.zst"}]
    assert modal_fake.secrets[0]["VM_REQUIRE_KVM"] == "1" and modal_fake.secrets[0]["VM_PORTS"] == "18765"
    assert sandbox.tunnel_urls == {18765: "https://sb-1-18765.w.modal.host"} and sandbox.type == "modal_vm"


@pytest.mark.asyncio
async def test_a_thin_disk_boots_with_its_base_and_guest_file_mounted_beside_it_and_its_base_expanded_there(modal_fake):
    modal_fake.export = Exported(Path("/cache/disk.img.zst"), Path("/cache/base-1.img.zst"),
                                 Path("/cache/disk.img.zst.guest"))

    await _vm_provider().create_vm(image=DISK_IMAGE, env={}, exposed_ports=[18765], cpu=2, memory=4096)

    ((_, kwargs),) = modal_fake.creates
    disk = modal_fake.launcher.add_local_file
    base = disk.return_value.add_local_file
    guest = base.return_value.add_local_file
    assert [mount.call_args for mount in (disk, base, guest)] == [
        ((Path("/cache/disk.img.zst"), "/disk/disk.img.zst"), {"copy": False}),
        ((Path("/cache/base-1.img.zst"), "/disk/base.img.zst"), {"copy": False}),
        ((Path("/cache/disk.img.zst.guest"), "/disk/guest"), {"copy": False})]
    assert kwargs["image"] is guest.return_value
    assert modal_fake.secrets == [{**launcher_variables([18765], {}, 2, 4096), "VM_DISK": "/disk/disk.img.zst",
                                   "VM_BASE": "/disk/base.img.zst"}]


@pytest.mark.asyncio
async def test_an_android_disk_boots_with_its_guest_file_and_layers_mounted_where_launch_android_expands_them(
        modal_fake):
    """No disk image to name: the launcher finds the guest file and the layers beside it in its default disk folder."""
    modal_fake.export = Exported(None, guest=Path("/cache/a.img.zst.guest"),
                                 layers={"base": Path("/cache/a.img.zst.base.tar.zst"),
                                         "composed": Path("/cache/a.img.zst.composed.tar.zst")})

    await _vm_provider().create_vm(image=DISK_IMAGE, env={}, exposed_ports=[18765], cpu=4, memory=4096)

    ((_, kwargs),) = modal_fake.creates
    base = modal_fake.launcher.add_local_file
    composed = base.return_value.add_local_file
    guest = composed.return_value.add_local_file
    assert [mount.call_args for mount in (base, composed, guest)] == [
        ((Path("/cache/a.img.zst.base.tar.zst"), "/disk/base.tar.zst"), {"copy": False}),
        ((Path("/cache/a.img.zst.composed.tar.zst"), "/disk/composed.tar.zst"), {"copy": False}),
        ((Path("/cache/a.img.zst.guest"), "/disk/guest"), {"copy": False})]
    assert kwargs["image"] is guest.return_value
    assert modal_fake.secrets == [launcher_variables([18765], {}, 4, 4096)]


@pytest.mark.asyncio
async def test_a_configured_region_and_idle_timeout_hold_for_every_sandbox_the_provider_makes(modal_fake):
    """A computer's, an agent's and a gateway's alike, so they land together; neither is passed by default."""
    provider = _vm_provider(region="us-west", idle_timeout=600)

    with patch.object(ModalVmSandbox, "setup_vm_for_gateway", AsyncMock()):
        await provider.create_vm(image=DISK_IMAGE, env={}, exposed_ports=[18765])
        await provider.create_sandbox(image_name="agent:1", port=8000, env={})
        await provider.create_vm(exposed_ports=[8080])
        await _vm_provider().create_vm(exposed_ports=[8080])

    (_, disk), (_, agent), (_, gateway), (_, default) = modal_fake.creates
    assert [(kwargs.get("region"), kwargs.get("idle_timeout")) for kwargs in (disk, agent, gateway, default)] == [
        ("us-west", 600), ("us-west", 600), ("us-west", 600), (None, None)]
    assert agent["runtime"] == gateway["runtime"] == "vm"


@pytest.mark.asyncio
async def test_a_reset_runs_the_launchers_reset_in_the_sandbox_with_the_new_environment_on_its_stdin():
    sandbox = _sandbox()
    sent = []

    async def with_stdin(script, stdin):
        sent.append((script, b"".join([piece async for piece in stdin])))
        return 0, "", ""

    sandbox._exec_with_stdin = with_stdin
    await ModalVmSandboxProvider().reset_vm(sandbox, image=DISK_IMAGE, env={"ENVIRONMENT_NAME": "again"})
    sandbox._exec_with_stdin = AsyncMock(return_value=(1, "", "launch reset: no computer is running here\n"))

    assert sent == [(shlex.join(RESET), b"VM_ENV_ENVIRONMENT_NAME=YWdhaW4=\n")]
    with pytest.raises(RuntimeError, match="didn't boot its disk afresh .exit 1.: launch reset: no computer is running"):
        await ModalVmSandboxProvider().reset_vm(sandbox, image=DISK_IMAGE, env={})


@pytest.mark.asyncio
@pytest.mark.parametrize("digest", ["sha256:" + "b" * 64, None], ids=["published", "unpublished"])
async def test_the_launcher_is_the_published_image_when_its_sources_are_published_else_built_from_its_folder(
        monkeypatch, digest):
    monkeypatch.setattr(mvs, "published_digest", lambda image: digest)
    from_registry, from_dockerfile = MagicMock(), MagicMock()
    monkeypatch.setattr(mvs.modal.Image, "from_registry", from_registry)
    monkeypatch.setattr(mvs.modal.Image, "from_dockerfile", from_dockerfile)

    image = await mvs._launcher()

    if digest:
        from_registry.assert_called_once_with(f"{mvs.LAUNCHER_IMAGE.repository}@{digest}")
    else:
        from_dockerfile.assert_called_once_with(str(mvs.LAUNCHER_IMAGE.dockerfile),
                                                context_dir=str(mvs.LAUNCHER_IMAGE.dockerfile.parent))
    built = (from_registry if digest else from_dockerfile).return_value
    built.entrypoint.assert_called_once_with([])
    assert image is built.entrypoint.return_value and (from_dockerfile if digest else from_registry).called is False
