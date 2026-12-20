"""Hermes tuned's file times on the env's clock (``HermesConfig.native_transports``), as the neutral harness's shell has
them: what Hermes' commands read through stat (ls, stat, find -newermt, Python's os.stat and pathlib) is on the env's
clock, the times they set (touch, touch -d, cp -p, os.utime) go back to real time, and a file's time on disk stays a
real one. The image's libfaketime does that (built with ``--file-times``) for a process started with ``FILE_TIMES_ENV``,
which the bridge gives Hermes on a tuned turn on an armed clock; Hermes itself stays on real time and its commands
inherit it. The library moves each time by the clock's offset as it is when read, to the nanosecond (``offset_now``),
so it follows every change of the clock and a new file reads the clock's time as it was made.

A file keeps the time it showed when the clock is set. As the neutral harness re-stamps its work folder when its
wake's offset changes, a tuned turn on a clock set since the workspace was last re-stamped re-stamps it first
(``restamp_to``): every file, folder and link in it (a link's own times, never its target's), the workspace's own
included, moved by the offset it shows its times at less the new one, so each reads as it did (``_shown``): the
offset the workspace was last put on, or for an entry written since, the offset the clock had as it was written (on the
setting the workspace was put on), so a file made on a frozen clock, or one at another rate, keeps the time it read as
it was made. The workspace's offset, the clock's setting it was taken on
(universe time, anchor, rate: ``reading``) and when it was put on them are kept outside it, in Hermes' home
(``RECORD_NAME``), replaced in one step. Only a new setting calls for a re-stamp (``stale``): a running clock at rate 1
keeps its offset until it is set again, while a frozen one's, or one's at another rate, changes with every read, and
re-stamping for that would take the workspace from every turn running for each turn that starts; until the clock is set
again a file reads its time on disk plus the offset as it is read, as the library computes it. With no record, the
times on disk are real and nothing ever moved them: the first turn on an armed clock takes its offset as the
workspace's and moves nothing, as the neutral harness's first wake does, so what is in the workspace then reads on the
env's clock like every other file. An offset is recorded once a re-stamp ends, and a re-stamp says where it is going
before it moves anything, so one a restart cut short is finished, never applied twice: a file it moved has a change
time after the mark it recorded as it started (no one can set a change time), and is left as it is. Then ``check``
runs what the neutral harness checks before a wake's first command: date, Python's time and datetime, and a new file's
time by stat and by Python, against the env's time as it runs.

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
from typing import NamedTuple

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


class Reading(NamedTuple):
    """The env's clock as read once: its offset (its realtime less the real one, in nanoseconds), and the setting it
    follows (``[universe, anchor, rate]``, the page's), which only setting the clock changes."""

    offset: int
    setting: list


def _read(page_path: str | None) -> tuple[int, int, list] | None:
    """The env clock's realtime, the real time it was read at (both in nanoseconds) and its setting; None (the
    library's real time) with no page, an unarmed one, or one torn through every retry."""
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
    real, setting = time.time_ns(), [universe, anchor, rate]
    return real + _offset_at(setting, real), real, setting


def _offset_at(setting: list, real: int) -> int:
    """The offset a clock on ``setting`` has at the real time ``real``, in nanoseconds: agentenv_clock_waits.c's
    ft_page_rt, as the library computes it, less the real time."""
    universe, anchor, rate = setting
    if rate == 0 or real <= anchor:
        now = universe
    elif rate == 1.0:
        now = universe + (real - anchor)
    else:
        now = universe + int((real - anchor) * rate)
    return now - real


def reading(page_path: str | None = None) -> Reading | None:
    """The env's clock now (``Reading``), as the library reads it; None (the library's offset 0) with no page, an
    unarmed one, or one torn through every retry."""
    read = _read(page_path)
    return None if read is None else Reading(read[0] - read[1], read[2])


def offset_now(page_path: str | None = None) -> int | None:
    """The env clock's offset now, as the library reads it: its realtime less the real one, in nanoseconds; None (the
    library's 0) with no page, an unarmed one, or one torn through every retry."""
    read = _read(page_path)
    return None if read is None else read[0] - read[1]


def env_now_ns(page_path: str | None = None) -> int:
    """The env's time now, in nanoseconds: the clock's realtime, or the real time where no clock is set."""
    read = _read(page_path)
    return time.time_ns() if read is None else read[0]


def applied(record: Path) -> dict | None:
    """The workspace's state: ``offset`` (nanoseconds), the clock's ``setting`` it was taken on and ``since_ns``, the
    real time the workspace was put on them (neither for real time, or after a snapshot), and, while a re-stamp runs or
    after one a restart cut short, ``moving_to``, ``moving_setting`` and ``mark_ns``. None with no record: the times on
    disk are real, and nothing ever moved them."""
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


def stale(state: dict | None, now: Reading | None) -> bool:
    """Whether a turn re-stamps the workspace before its commands run, from its state (``applied``) and the clock
    (``reading``): when a re-stamp a restart cut short is pending, the workspace was never put on an armed clock, the
    clock was set since it was (a new setting), or the clock was unarmed with the workspace off real time. Never for
    an unchanged setting, whatever its offset does meanwhile (a frozen clock's, or one's at another rate, moves with
    every read)."""
    if state is None:
        return now is not None
    if state.get("moving_to") is not None:
        return True
    if now is None:
        return state["offset"] != 0
    return state.get("setting") != list(now.setting)


def _put(state: dict) -> dict:
    """``state`` as the workspace is put on it now: ``since_ns`` stamped when it has a setting."""
    return {**state, "since_ns": time.time_ns()} if "setting" in state else state


def _shown(state: dict):
    """The offset an entry of a workspace in ``state`` shows its times at, from its stat: the clock's offset as it was
    written, on the recorded setting, for one written since the workspace was put on it (a write stamps the real time,
    so its time on disk is past ``since_ns`` and not past its change time), else the recorded offset: one unchanged
    since, or whose permissions, owner or name alone changed, or whose time was set (touch -d, cp -p, os.utime: on a
    frozen clock, or one at another rate, it then reads off by what the clock's offset moved since the workspace was put
    on it). A frozen clock's offset, or one's at another rate, moves on as real time passes, so a file made on it reads
    as it did then. A record without a setting (real time, a snapshot's) has every entry at its offset."""
    offset, setting, since = state["offset"], state.get("setting"), state.get("since_ns")
    if setting is None or since is None:
        return lambda st: offset
    return lambda st: _offset_at(setting, st.st_mtime_ns) if since < st.st_mtime_ns <= st.st_ctime_ns else offset


def restamp_to(workspace: str | os.PathLike, offset: int | None, record: Path, setting: list | None = None) -> int:
    """The workspace re-stamped from the offsets its entries show their times at (``_shown``) to ``offset``
    (nanoseconds; None: real time, an unarmed clock's), finishing first one a restart cut short, and recorded with the
    clock's ``setting`` it was read on; the number of entries moved. With no record, an offset is taken as the
    workspace's and nothing moves, and None leaves it unrecorded. Raises WorkspaceError, having moved and recorded
    nothing, when the workspace can't be opened. One at a time; call it while nothing else writes in the workspace."""
    with _lock:
        state = applied(record)
        target: dict = {"offset": offset or 0}
        if offset is not None and setting is not None:
            target["setting"] = list(setting)
        if state is None:
            if offset is not None:
                _write(record, _put(target))
            return 0
        moved = 0
        if state.get("moving_to") is not None:
            moved += _move(workspace, _shown(state), state["moving_to"], state["mark_ns"])
            done = {"offset": state["moving_to"]}
            if state.get("moving_setting") is not None:
                done["setting"] = state["moving_setting"]
            state = _put(done)
            _write(record, state)
        if state["offset"] == target["offset"] and (state.get("setting") == target.get("setting") or
                                                    "setting" not in state or "since_ns" not in state):
            if {k: v for k, v in state.items() if k != "since_ns"} != target:
                _write(record, _put(target))   # each entry shows its times at the offset already
            return moved
        top = _open_workspace(workspace)   # before anything is recorded: fails closed
        os.close(top)
        mark = time.time_ns()
        _write(record, {**state, "moving_to": target["offset"], "moving_setting": target.get("setting"),
                        "mark_ns": mark})
        time.sleep(_MARK_SETTLE_S)
        moved += _move(workspace, _shown(state), target["offset"], mark)
        _write(record, _put(target))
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


def _move(workspace: str | os.PathLike, shown, offset: int, mark_ns: int) -> int:
    """Every entry of the workspace, and the workspace itself, its access and modification times moved by the offset it
    shows them at (``shown``, from its stat) less ``offset``, in nanoseconds, never through a link (a link's own
    times), unless its change time is past ``mark_ns``: this re-stamp moved it already (a file with several links, met
    again) or the one a restart cut short did. A folder that can't be read, or deeper than DEPTH_MAX, keeps its
    contents' times. Only the folders along the walk's path are open."""
    top = _open_workspace(workspace)
    moved = 0

    def shift(name: str | None, dir_fd: int, st: os.stat_result) -> int:
        if st.st_ctime_ns > mark_ns:
            return 0
        delta = shown(st) - offset
        if not delta:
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


def check(pythons: Iterable[str], environ: Mapping[str, str], page_path: str | None = None) -> dict:
    """What the neutral harness checks before a wake's first command, as Hermes' commands run: date, Python's time and
    datetime, and a new file's time by stat and by each of ``pythons``, in a process started with ``FILE_TIMES_ENV``;
    ``ok`` when each is within CHECK_SLACK_S of the env's time over the check, from the clock's time as it starts to
    its time as it ends (``expected``, in seconds): a clock at a high rate runs on by more than the slack in the
    milliseconds the check takes."""
    first = env_now_ns(page_path)
    env = {**environ, FILE_TIMES_ENV: "1"}
    with tempfile.TemporaryDirectory(prefix="agentenv-clock-check-") as folder:
        try:
            run = subprocess.run(["/bin/sh", "-c", _CHECK_SCRIPT, "check", folder, *pythons], env=env,
                                 capture_output=True, text=True, timeout=CHECK_TIMEOUT_S)
        except (OSError, subprocess.TimeoutExpired) as exc:
            return {"ok": False, "expected": [first // _NS, env_now_ns(page_path) // _NS],
                    "error": f"{type(exc).__name__}: {exc}"[:500]}
    last = env_now_ns(page_path)
    low, high = first / _NS - CHECK_SLACK_S, last / _NS + CHECK_SLACK_S
    values: dict[str, list[int]] = {}
    for line in run.stdout.splitlines():
        parts = line.split()
        if len(parts) == 2 and parts[0] in CHECK_KEYS and parts[1].lstrip("-").isdigit():
            values.setdefault(parts[0], []).append(int(parts[1]))
    wrong = [k for k in CHECK_KEYS if not values.get(k) or any(not low <= v <= high for v in values[k])]
    out = {"ok": run.returncode == 0 and not wrong, "expected": [first // _NS, last // _NS], "values": values,
           "wrong": wrong}
    if not out["ok"]:
        out["output"] = (run.stdout + run.stderr)[-500:]
    return out
