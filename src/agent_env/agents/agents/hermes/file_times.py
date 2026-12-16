"""Hermes tuned's file times on the env's clock (``HermesConfig.native_transports``), as the neutral harness's shell has
them: what Hermes' commands read through stat (ls, stat, find -newermt, Python's os.stat and pathlib) is on the env's
clock, the times they set (touch, touch -d, cp -p, os.utime) go back to real time, and a file's time on disk stays a
real one. The image's libfaketime does that (built with ``--file-times``) for a process started with ``FILE_TIMES_ENV``,
which the bridge gives Hermes on a tuned turn on an armed clock; Hermes itself stays on real time and its commands
inherit it. The library moves each time by the clock's offset as it is when read, to the nanosecond (``offset_now``),
so it follows every change of the clock and a new file reads the clock's time as it was made.

A file keeps the time it showed when the offset changes. As the neutral harness re-stamps its work folder when its
clock's offset changes, a tuned turn whose offset isn't the workspace's re-stamps the workspace first (``restamp_to``):
every file, folder and link in it (a link's own times, never its target's), the workspace's own included, moved by the
offset it had less the new one, so each reads as it did. The workspace's offset is kept outside it, in Hermes' home
(``RECORD_NAME``), replaced in one step. With none, the times on disk are real and nothing ever moved them: the first
turn on an armed clock takes its offset as the workspace's and moves nothing, as the neutral harness's first wake does,
so what is in the workspace then reads on the env's clock like every other file. An offset is recorded once a re-stamp
ends, and a re-stamp says where it is going before it moves anything, so one a restart cut short is finished, never
applied twice: a file it moved has a change time (ctime, which no one can set) after the mark it recorded as it
started, and is left as it is. Then ``check`` runs what the neutral harness checks before a wake's first command: date,
Python's time and datetime, and a new file's time by stat and by Python, against the env's time.

A snapshot's workspace holds the times it showed, on disk (``restamp_to`` with ``None`` before it is saved), so a
restored one is at offset 0 (``restored``) and keeps them on the clock its next turn reads.
"""

from __future__ import annotations

import contextlib
import json
import os
import stat
import subprocess
import tempfile
import threading
import time
from collections.abc import Iterable, Mapping
from pathlib import Path

import clockpage

FILE_TIMES_ENV = "AGENTENV_FILE_TIMES"
# The workspace's record, in Hermes' home (a2a_server's FILE_TIMES_RECORD), outside the workspace and its snapshots.
RECORD_NAME = "agentenv-file-times.json"
_NS = 1_000_000_000
# neutral_patch.py: _PSI_SHELL_DEPTH_MAX (a folder deeper keeps its contents' times), _PSI_SHELL_CHECK_TIMEOUT_S and
# _PSI_SHELL_CLOCK_SLACK_S (the check's bound, and how far from the env's time each reading may be).
DEPTH_MAX = 64
CHECK_TIMEOUT_S = 5
CHECK_SLACK_S = CHECK_TIMEOUT_S + 1
# How long a re-stamp waits after its mark before it moves anything: file change times come from the kernel's coarse
# clock, which lags the real time the mark is read from by at most a tick (10 ms at HZ=100), so every time a re-stamp
# sets is past the mark.
_MARK_SETTLE_S = 0.05
_READ_TRIES, _RETRY_S = 50, 0.001
_lock = threading.Lock()   # one re-stamp at a time
CHECK_KEYS = ("date", "stat", "python_time", "python_datetime", "python_stat")
_CHECK_SCRIPT = r'''set -e
f="$1/.agentenv-clock-check"
: > "$f"
echo "date $(date -u +%s)"
echo "stat $(stat -c %Y "$f")"
shift
for py in "$@"; do
"$py" -I - "$f" <<'PY'
import datetime, os, sys, time
print("python_time", int(time.time()))
print("python_datetime", int(datetime.datetime.now(datetime.timezone.utc).timestamp()))
print("python_stat", int(os.stat(sys.argv[1]).st_mtime))
PY
done
rm -f "$f"
'''


class WorkspaceError(Exception):
    """The workspace can't be re-stamped: it can't be opened. Nothing was moved or recorded."""


def offset_now(page_path: str | None = None) -> int | None:
    """The env clock's offset now, as the library reads it: its realtime less the real one, in nanoseconds; None (the
    library's 0) with no page, an unarmed one, or one torn through every retry."""
    try:
        with open(page_path or clockpage.PAGE, "rb") as page:
            for _ in range(_READ_TRIES):
                page.seek(0)
                raw = page.read(clockpage.LAYOUT.size)
                if len(raw) < clockpage.LAYOUT.size:
                    return None
                magic, version, seq, universe, anchor, rate, armed, _, generation, checked, mono_u, mono_a = \
                    clockpage.LAYOUT.unpack(raw)
                if (magic, version) != (clockpage.MAGIC, clockpage.VERSION):
                    return None
                if seq % 2 == 0 and checked == clockpage.check(seq, universe, anchor, rate, armed, generation, mono_u,
                                                               mono_a):
                    break
                time.sleep(_RETRY_S)
            else:
                return None
    except OSError:
        return None
    if not armed:
        return None
    real = time.time_ns()
    # agentenv_clock_waits.c's ft_page_rt, as the library computes it
    if rate == 0 or real <= anchor:
        now = universe
    elif rate == 1.0:
        now = universe + (real - anchor)
    else:
        now = universe + int((real - anchor) * rate)
    return now - real


def applied(record: Path) -> dict | None:
    """The workspace's state: ``offset`` (nanoseconds) and, while a re-stamp runs or after one a restart cut short,
    ``moving_to`` and ``mark_ns``. None with no record: the times on disk are real, and nothing ever moved them."""
    try:
        state = json.loads(record.read_text())
    except FileNotFoundError:
        return None
    if not isinstance(state, dict) or not isinstance(state.get("offset"), int):
        raise ValueError(f"{record} isn't a file-times record: {state!r}")
    return state


def _write(record: Path, state: dict) -> None:
    """``state`` as the record, replacing it in one step, on disk before this returns."""
    record.parent.mkdir(parents=True, exist_ok=True)
    fd, part = tempfile.mkstemp(prefix=record.name + ".", suffix=".part", dir=record.parent)
    try:
        with os.fdopen(fd, "w") as f:
            json.dump(state, f)
            f.flush()
            os.fsync(f.fileno())
        os.replace(part, record)
    except BaseException:
        with contextlib.suppress(OSError):
            os.unlink(part)
        raise
    dir_fd = os.open(record.parent, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(dir_fd)
    finally:
        os.close(dir_fd)


def restamp_to(workspace: str | os.PathLike, offset: int | None, record: Path) -> int:
    """The workspace re-stamped from its recorded offset to ``offset`` (nanoseconds; None: real time, an unarmed clock's),
    finishing first one a restart cut short; the number of entries moved. With no record, an offset is taken as the
    workspace's and nothing moves, and None leaves it unrecorded. Raises WorkspaceError, having moved and recorded
    nothing, when the workspace can't be opened. One at a time; call it while nothing else writes in the workspace."""
    with _lock:
        state = applied(record)
        if state is None:
            if offset is not None:
                _write(record, {"offset": offset})
            return 0
        offset = offset or 0
        moved = 0
        if state.get("moving_to") is not None:
            moved += _move(workspace, state["offset"] - state["moving_to"], state["mark_ns"])
            state = {"offset": state["moving_to"]}
            _write(record, state)
        if state["offset"] == offset:
            return moved
        top = _open_workspace(workspace)   # before anything is recorded: fails closed
        os.close(top)
        mark = time.time_ns()
        _write(record, {"offset": state["offset"], "moving_to": offset, "mark_ns": mark})
        time.sleep(_MARK_SETTLE_S)
        moved += _move(workspace, state["offset"] - offset, mark)
        _write(record, {"offset": offset})
        return moved


def restored(record: Path) -> None:
    """A snapshot's workspace replaced the workspace: its times on disk are the ones it showed (``restamp_to`` with
    None as it was saved), so its offset is 0."""
    with _lock:
        _write(record, {"offset": 0})


def _open_workspace(workspace: str | os.PathLike) -> int:
    try:
        return os.open(workspace, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
    except OSError as exc:
        raise WorkspaceError(f"the workspace {workspace} can't be opened ({exc.strerror or type(exc).__name__}), so its "
                             "files' times can't follow the env's clock") from exc


def _move(workspace: str | os.PathLike, delta: int, mark_ns: int) -> int:
    """Every entry of the workspace, and the workspace itself, its access and modification times moved by ``delta``
    nanoseconds, never through a link (a link's own times), unless its change time is past ``mark_ns``: this re-stamp
    moved it already (a file with several links, met again) or the one a restart cut short did. A folder that can't be
    read, or deeper than DEPTH_MAX, keeps its contents' times. Only the folders along the walk's path are open."""
    top = _open_workspace(workspace)
    moved = 0

    def shift(name: str | None, dir_fd: int, st: os.stat_result) -> int:
        if st.st_ctime_ns > mark_ns:
            return 0
        try:
            times = (st.st_atime_ns + delta, st.st_mtime_ns + delta)
            if name is None:
                os.utime(dir_fd, ns=times)
            else:
                os.utime(name, ns=times, dir_fd=dir_fd, follow_symlinks=False)
        except (OSError, NotImplementedError, ValueError):
            return 0
        return 1

    stack: list[tuple[int, Iterable[os.DirEntry], int]] = []
    try:
        moved += shift(None, top, os.fstat(top))
        try:
            stack.append((top, iter(os.scandir(top)), 0))
        except OSError:
            os.close(top)
        top = -1
        while stack:
            fd, entries, depth = stack[-1]
            entry = next(entries, None)
            if entry is None:
                stack.pop()
                os.close(fd)
                continue
            try:
                st = os.stat(entry.name, dir_fd=fd, follow_symlinks=False)
            except OSError:
                continue
            moved += shift(entry.name, fd, st)
            if stat.S_ISDIR(st.st_mode) and depth < DEPTH_MAX:
                try:
                    child = os.open(entry.name, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW, dir_fd=fd)
                except OSError:
                    continue
                try:
                    stack.append((child, iter(os.scandir(child)), depth + 1))
                except OSError:
                    os.close(child)
    finally:
        if top >= 0:
            os.close(top)
        for fd, _, _ in stack:
            os.close(fd)
    return moved


def check(offset: int, pythons: Iterable[str], environ: Mapping[str, str]) -> dict:
    """What the neutral harness checks before a wake's first command, as Hermes' commands run: date, Python's time and
    datetime, and a new file's time by stat and by each of ``pythons``, in a process started with ``FILE_TIMES_ENV``;
    ``ok`` when each is within CHECK_SLACK_S of the env's time (the real time plus ``offset``, in nanoseconds)."""
    expected = time.time() + offset / _NS
    env = {**environ, FILE_TIMES_ENV: "1"}
    with tempfile.TemporaryDirectory(prefix="agentenv-clock-check-") as folder:
        try:
            run = subprocess.run(["/bin/sh", "-c", _CHECK_SCRIPT, "check", folder, *pythons], env=env,
                                 capture_output=True, text=True, timeout=CHECK_TIMEOUT_S)
        except (OSError, subprocess.TimeoutExpired) as exc:
            return {"ok": False, "expected": int(expected), "error": f"{type(exc).__name__}: {exc}"[:500]}
    values: dict[str, list[int]] = {}
    for line in run.stdout.splitlines():
        parts = line.split()
        if len(parts) == 2 and parts[0] in CHECK_KEYS and parts[1].lstrip("-").isdigit():
            values.setdefault(parts[0], []).append(int(parts[1]))
    wrong = [k for k in CHECK_KEYS if not values.get(k) or any(abs(v - expected) > CHECK_SLACK_S for v in values[k])]
    out = {"ok": run.returncode == 0 and not wrong, "expected": int(expected), "values": values, "wrong": wrong}
    if not out["ok"]:
        out["output"] = (run.stdout + run.stderr)[-500:]
    return out
