"""Hermes tuned's file times on the env's clock (file_times.py): the clock's offset as the image's libfaketime reads it,
the workspace re-stamped when the offset changes so each file reads as it did (a link's own times, a file with several
links once, an unreadable or too-deep folder's contents left alone, nothing moved when the workspace can't be opened),
the first offset taken as the workspace's, a re-stamp a restart cut short finished once, a snapshot's times kept on the
clock across a save and a load, the check run before a tuned turn's first command, and the turns it does this for:
Hermes tuned's, never Hermes as shipped's. What the library itself does is proved in a container (agentenv_file_times.c,
whose header says how)."""

from __future__ import annotations

import json
import os
import shutil
import sys
import time

import pytest
from agentenv_protocol.a2a_agent import Uploaded

from tst.unit.agents.hermes.agent import a2a_server, file_times, hermes_bridge
from tst.unit.agents.hermes.conftest import result

clockpage = file_times.clockpage
NS = 1_000_000_000
DAY = 86_400 * NS
T0 = 1_700_000_000 * NS + 123_456_789   # each entry's time on disk as a test starts, in nanoseconds
# Mon 2025-03-03 10:00 and Thu 2025-03-06 09:00 UTC against one real time: two wakes' offsets, in nanoseconds, off
# whole seconds as a clock's offset is
REAL = 1_797_000_000 * NS + 650_000_000
MON, THU = 1_740_996_000 * NS - REAL, 1_741_251_600 * NS - REAL


class Restart(BaseException):
    """The process stopped mid-re-stamp: nothing in file_times catches it."""


def _page(path, universe_ns: int, anchor_ns: int, rate: float = 1.0, armed: int = 1, seq: int = 2) -> str:
    path.write_bytes(clockpage.encode(seq, universe_ns, anchor_ns, rate, armed, 1, 0, 0))
    return str(path)


def _stamp(path, t: int = T0) -> None:
    os.utime(path, ns=(t, t), follow_symlinks=False)


def _mtime(path) -> int:
    return os.lstat(path).st_mtime_ns


def _atime(path) -> int:
    return os.lstat(path).st_atime_ns


@pytest.fixture
def record(tmp_path):
    return tmp_path / "hermes" / file_times.RECORD_NAME


@pytest.fixture
def tree(tmp_path):
    """A workspace with a file, a folder, a link to a file outside it, and a file with two links, each at T0 on disk."""
    ws = tmp_path / "ws"
    (ws / "sub").mkdir(parents=True)
    (ws / "a.txt").write_text("a")
    (ws / "sub" / "b.txt").write_text("b")
    outside = tmp_path / "outside.txt"
    outside.write_text("outside")
    (ws / "link").symlink_to(outside)
    (ws / "hard1").write_text("h")
    os.link(ws / "hard1", ws / "sub" / "hard2")
    for path in (outside, ws / "a.txt", ws / "sub" / "b.txt", ws / "link", ws / "hard1", ws / "sub", ws):
        _stamp(path)
    return ws


ENTRIES = ("a.txt", "sub", "sub/b.txt", "link", "hard1", "sub/hard2", ".")


def _times(ws) -> dict[str, int]:
    return {name: _mtime(ws / name) for name in ENTRIES}


# ---- the clock's offset ------------------------------------------------------------------------------------------------
def test_the_offset_is_the_clocks_realtime_less_the_real_one_to_the_nanosecond(tmp_path):
    """As the library computes it (agentenv_file_times.c, ft_files_offset), so a new file reads the clock's time as it
    was made."""
    now = time.time_ns()
    page = _page(tmp_path / "page", now - 10 * NS - 3 * DAY + NS // 2, now - 10 * NS)

    assert file_times.offset_now(page) == -3 * DAY + NS // 2


def test_a_frozen_clock_or_one_not_yet_at_its_anchor_reads_its_universe_time(tmp_path):
    now, universe = time.time_ns(), 1_740_996_000 * NS
    frozen = _page(tmp_path / "frozen", universe, now - 100 * NS, rate=0.0)
    later = _page(tmp_path / "later", universe, now + 100 * NS)

    for page in (frozen, later):
        assert abs(file_times.offset_now(page) - (universe - now)) <= NS


def test_a_running_clock_at_another_rate_follows_it(tmp_path):
    now, universe = time.time_ns(), 1_740_996_000 * NS
    page = _page(tmp_path / "page", universe, now - 100 * NS, rate=2.0)

    assert abs(file_times.offset_now(page) - (universe + 200 * NS - now)) <= NS


def test_no_page_an_unarmed_one_a_foreign_one_or_one_torn_through_every_read_has_no_offset(monkeypatch, tmp_path):
    """None, the library's 0: the times are real."""
    now = time.time_ns()
    monkeypatch.setattr(file_times, "_READ_TRIES", 3)
    (tmp_path / "foreign").write_bytes(b"\0" * clockpage.LAYOUT.size)
    (tmp_path / "short").write_bytes(b"\0" * 8)
    pages = [str(tmp_path / "missing"), _page(tmp_path / "unarmed", now - DAY, now, armed=0),
             str(tmp_path / "foreign"), str(tmp_path / "short"), _page(tmp_path / "torn", now - DAY, now, seq=3)]

    assert [file_times.offset_now(page) for page in pages] == [None] * 5


# ---- the record ----------------------------------------------------------------------------------------------------------
def test_with_no_record_nothing_ever_moved_the_workspaces_times(record):
    assert file_times.applied(record) is None


@pytest.mark.parametrize("text", ["not json", "[0]", '{"offset": "0"}', "{}"])
def test_a_record_that_isnt_one_is_an_error_rather_than_a_guess(record, text):
    record.parent.mkdir(parents=True)
    record.write_text(text)

    with pytest.raises(ValueError):
        file_times.applied(record)


def test_the_record_is_replaced_in_one_step_and_leaves_nothing_beside_it(record):
    file_times._write(record, {"offset": MON})
    file_times._write(record, {"offset": THU})

    assert json.loads(record.read_text()) == {"offset": THU}
    assert os.listdir(record.parent) == [record.name]


# ---- the re-stamp --------------------------------------------------------------------------------------------------------
def test_the_first_offset_is_taken_as_the_workspaces_and_moves_nothing(tree, record):
    """As the neutral harness's first wake: what is in the workspace then reads on the env's clock like any other file."""
    assert file_times.restamp_to(tree, MON, record) == 0

    assert json.loads(record.read_text()) == {"offset": MON}
    assert set(_times(tree).values()) == {T0}


def test_real_time_with_no_record_records_nothing(tree, record):
    """An unarmed clock's turn, or a snapshot of a workspace no tuned turn put on the clock, leaves it as it is."""
    assert file_times.restamp_to(tree, None, record) == 0

    assert not record.exists()
    assert set(_times(tree).values()) == {T0}


def test_a_new_offset_moves_every_entry_so_each_reads_as_it_did(tree, record, tmp_path):
    """Mon 10:00 to Thu 09:00: each time on disk moves back by the jump, so on the clock (disk + offset) it reads as on
    Monday. A link's own times move, never its target's; a file with two links moves once; the workspace's own moves."""
    file_times.restamp_to(tree, MON, record)

    moved = file_times.restamp_to(tree, THU, record)

    assert moved == len(ENTRIES) - 1   # hard2 is hard1's file
    assert _times(tree) == dict.fromkeys(ENTRIES, T0 + MON - THU)
    assert {name: _mtime(tree / name) + THU for name in ENTRIES} == dict.fromkeys(ENTRIES, T0 + MON)
    assert _atime(tree / "a.txt") == T0 + MON - THU
    assert _mtime(tmp_path / "outside.txt") == T0
    assert json.loads(record.read_text()) == {"offset": THU}


def test_the_same_offset_again_moves_nothing(tree, record):
    file_times._write(record, {"offset": MON})

    assert file_times.restamp_to(tree, MON, record) == 0
    assert set(_times(tree).values()) == {T0}


def test_real_time_puts_a_reestamped_workspace_back_on_disk_as_it_read(tree, record):
    """Before a snapshot: on disk, each time it read on the clock."""
    file_times._write(record, {"offset": MON})

    file_times.restamp_to(tree, None, record)

    assert _times(tree) == dict.fromkeys(ENTRIES, T0 + MON)
    assert json.loads(record.read_text()) == {"offset": 0}


@pytest.mark.skipif(os.geteuid() == 0, reason="root reads any folder")
def test_a_folder_that_cant_be_read_keeps_its_contents_times(tree, record):
    file_times._write(record, {"offset": 0})
    (tree / "sub").chmod(0)
    try:
        file_times.restamp_to(tree, -DAY, record)
    finally:
        (tree / "sub").chmod(0o755)

    assert _mtime(tree / "sub") == _mtime(tree / "a.txt") == T0 + DAY
    assert _mtime(tree / "sub" / "b.txt") == T0


def test_a_folder_past_the_depth_keeps_its_contents_times(monkeypatch, tree, record):
    monkeypatch.setattr(file_times, "DEPTH_MAX", 2)
    deep = tree / "d1" / "d2" / "d3"
    deep.mkdir(parents=True)
    (deep / "f").write_text("f")
    for path in (deep / "f", deep, deep.parent, deep.parent.parent, tree):
        _stamp(path)
    file_times._write(record, {"offset": 0})

    file_times.restamp_to(tree, -DAY, record)

    assert [_mtime(path) for path in (deep.parent.parent, deep.parent, deep, deep / "f")] == [T0 + DAY] * 3 + [T0]


def test_a_workspace_that_cant_be_opened_moves_and_records_nothing(tmp_path, record):
    """Fails closed: the turn doesn't run (test_a_tuned_turn_whose_files_cant_follow_the_clock_doesnt_run)."""
    file_times._write(record, {"offset": MON})

    with pytest.raises(file_times.WorkspaceError):
        file_times.restamp_to(tmp_path / "gone", THU, record)
    assert json.loads(record.read_text()) == {"offset": MON}


def _cut_short(monkeypatch, tree, record, after: int) -> None:
    """A Mon-to-Thu re-stamp stopped, as by a restart, after it moved ``after`` entries."""
    utime, calls = os.utime, []

    def dying(*args, **kwargs):
        if len(calls) == after:
            raise Restart
        calls.append(args)
        utime(*args, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(file_times.os, "utime", dying)
        with pytest.raises(Restart):
            file_times.restamp_to(tree, THU, record)


@pytest.mark.parametrize("after", [0, 1, 3, 5])
def test_a_restamp_a_restart_cut_short_is_finished_once(monkeypatch, tree, record, after):
    """Recorded when the move ends, as the neutral harness records its: until then the record holds the offset the
    files had and where they were going, so the next turn finishes the move (each entry moved once, the ones moved
    before the restart left as they are by their change times) and only then records the new offset."""
    file_times._write(record, {"offset": MON})
    _cut_short(monkeypatch, tree, record, after)

    state = json.loads(record.read_text())
    assert (state["offset"], state["moving_to"]) == (MON, THU) and isinstance(state["mark_ns"], int)
    moved = {os.lstat(tree / name).st_ino for name, t in _times(tree).items() if t == T0 + MON - THU}
    assert len(moved) == after   # files: hard1 and hard2 are one

    file_times.restamp_to(tree, THU, record)

    assert _times(tree) == dict.fromkeys(ENTRIES, T0 + MON - THU)
    assert json.loads(record.read_text()) == {"offset": THU}


def test_a_restamp_cut_short_is_finished_before_a_clock_that_moved_on_is_followed(monkeypatch, tree, record):
    file_times._write(record, {"offset": MON})
    _cut_short(monkeypatch, tree, record, 2)

    file_times.restamp_to(tree, THU + DAY, record)

    assert _times(tree) == dict.fromkeys(ENTRIES, T0 + MON - THU - DAY)
    assert json.loads(record.read_text()) == {"offset": THU + DAY}


def test_a_restored_workspace_is_at_offset_0_whatever_was_recorded(record):
    file_times.restored(record)
    assert json.loads(record.read_text()) == {"offset": 0}

    file_times._write(record, {"offset": MON, "moving_to": THU, "mark_ns": 1})
    file_times.restored(record)
    assert json.loads(record.read_text()) == {"offset": 0}


# ---- the check -----------------------------------------------------------------------------------------------------------
def _script(monkeypatch, values: dict[str, int], exit_code: int = 0) -> None:
    """The check's script replaced by one that prints ``values`` for each Python as the real one prints its readings."""
    lines = [f'echo "{key} {values[key]}"' for key in ("date", "stat") if key in values]
    per_python = [f'echo "{key} {values[key]}"' for key in file_times.CHECK_KEYS[2:] if key in values]
    script = "\n".join([*lines, "shift", "for py in \"$@\"; do", *per_python, ":", "done", f"exit {exit_code}"])
    monkeypatch.setattr(file_times, "_CHECK_SCRIPT", script)


def _expected(offset: int) -> int:
    return int(time.time() + offset / NS)


def test_the_check_passes_when_every_reading_is_the_envs_time(monkeypatch):
    expected = _expected(MON)
    _script(monkeypatch, dict.fromkeys(file_times.CHECK_KEYS, expected))

    checked = file_times.check(MON, ["python3", "hermes-python"], {})

    assert checked["ok"] and checked["wrong"] == []
    assert checked["values"]["python_stat"] == [expected, expected]


def test_the_check_names_each_reading_off_the_envs_time_or_missing(monkeypatch):
    expected = _expected(MON)
    _script(monkeypatch, {**dict.fromkeys(("date", "python_time", "python_datetime"), expected),
                          "stat": expected - DAY // NS})

    checked = file_times.check(MON, ["python3"], {})

    assert not checked["ok"] and checked["wrong"] == ["stat", "python_stat"]


def test_the_check_fails_on_its_scripts_failure_or_its_timeout(monkeypatch):
    expected = _expected(MON)
    _script(monkeypatch, dict.fromkeys(file_times.CHECK_KEYS, expected), exit_code=1)
    assert not file_times.check(MON, ["python3"], {})["ok"]

    monkeypatch.setattr(file_times, "CHECK_TIMEOUT_S", 0.2)
    monkeypatch.setattr(file_times, "_CHECK_SCRIPT", "sleep 5")
    checked = file_times.check(MON, ["python3"], {})
    assert not checked["ok"] and "TimeoutExpired" in checked["error"]


@pytest.mark.skipif(not sys.platform.startswith("linux"), reason="the image's stat (GNU coreutils)")
def test_the_check_reads_real_time_where_no_clock_is_set():
    checked = file_times.check(0, [sys.executable], {"PATH": os.environ.get("PATH", "/usr/bin:/bin")})

    assert checked["ok"], checked


# ---- the turns it runs for -----------------------------------------------------------------------------------------------
class Clock:
    """The env's clock and the check as a turn finds them: ``offset`` None when unarmed."""

    def __init__(self, monkeypatch, offset: int | None = None) -> None:
        self.offset, self.checks, self.ok = offset, [], True
        monkeypatch.setattr(file_times, "offset_now", lambda page_path=None: self.offset)
        monkeypatch.setattr(a2a_server, "clock_armed", lambda: self.offset is not None)
        monkeypatch.setattr(file_times, "check", self.check)

    def check(self, offset, pythons, environ):
        self.checks.append((offset, list(pythons), dict(environ)))
        return {"ok": self.ok, "wrong": [] if self.ok else ["stat"]}


@pytest.fixture
def turns(monkeypatch):
    calls = []

    async def stand_in(**kwargs):
        calls.append(kwargs)
        return result(session_id=kwargs["session_id"] or f"s-{kwargs['context_id']}")

    monkeypatch.setattr(a2a_server, "run_hermes", stand_in)
    return calls


async def _tuned(client, hermes, text="go", context_id="ctx-1") -> dict:
    assert (await client.post("/ext/agent-config", json={"native_transports": True})).status_code == 200
    return await hermes.send(client, text, context_id)


def _record() -> dict | None:
    return file_times.applied(a2a_server.FILE_TIMES_RECORD)


@pytest.mark.asyncio
async def test_hermes_as_shipped_neither_reads_the_clock_for_its_files_nor_moves_them(monkeypatch, hermes, turns, folders):
    clock = Clock(monkeypatch, MON)
    (folders / "old.txt").write_text("old")
    _stamp(folders / "old.txt")
    async with hermes.client() as client:
        clock.offset = MON
        await hermes.send(client, "one")
        clock.offset = THU
        await hermes.send(client, "two")

    assert _record() is None and clock.checks == [] and _mtime(folders / "old.txt") == T0
    assert [call["native_transports"] for call in turns] == [False, False]


@pytest.mark.asyncio
async def test_a_tuned_turn_on_an_unarmed_clock_leaves_the_workspace_unrecorded_and_unchecked(monkeypatch, hermes, turns):
    clock = Clock(monkeypatch, None)
    async with hermes.client() as client:
        task = await _tuned(client, hermes)

    assert task["status"]["state"] == "completed"
    assert _record() is None and clock.checks == []


@pytest.mark.asyncio
async def test_tuned_turns_keep_each_files_time_on_the_clock_as_it_jumps(monkeypatch, hermes, turns, folders):
    """Mon 10:00, then Thu 09:00: a file from before the first turn reads on the clock as every other file does, and
    still reads so after the jump, and each turn's commands start only once the check passed."""
    clock = Clock(monkeypatch, MON)
    (folders / "old.txt").write_text("old")
    _stamp(folders / "old.txt")
    async with hermes.client() as client:
        first = await _tuned(client, hermes, "monday")
        on_monday = _mtime(folders / "old.txt") + MON
        clock.offset = THU
        second = await hermes.send(client, "thursday")

    assert [first["status"]["state"], second["status"]["state"]] == ["completed", "completed"]
    assert on_monday == T0 + MON == _mtime(folders / "old.txt") + THU
    assert _record() == {"offset": THU}
    assert [offset for offset, _, _ in clock.checks] == [MON, THU]
    assert clock.checks[0][1][0] == "python3"
    assert "LITELLM_API_KEY" not in clock.checks[0][2]


@pytest.mark.asyncio
async def test_a_tuned_turn_whose_files_cant_follow_the_clock_doesnt_run(monkeypatch, hermes, turns, folders):
    clock = Clock(monkeypatch, MON)
    clock.ok = False
    async with hermes.client() as client:
        unchecked = await _tuned(client, hermes, "one")
        clock.ok = True
        file_times._write(a2a_server.FILE_TIMES_RECORD, {"offset": MON})
        monkeypatch.setattr(a2a_server, "WORKSPACE_DIR", folders.parent / "gone")
        clock.offset = THU
        unopened = await hermes.send(client, "two")

    assert [unchecked["status"]["state"], unopened["status"]["state"]] == ["failed", "failed"]
    assert "stat wrong" in str(unchecked["status"]["message"])
    assert "can't be opened" in str(unopened["status"]["message"])
    assert turns == [] and _record() == {"offset": MON}


_GRANT = {"expires_at": "2099-01-01T00:00:00Z", "url": "https://objects.example/o"}
_WRITE = {"media_type": "application/octet-stream", "max_bytes": 2**20, "write": {"kind": "http-put", **_GRANT}}
_READ = {"media_type": "application/octet-stream", "max_bytes": 2**20, "size_bytes": 1,
         "read": {"kind": "http-get", **_GRANT}}


@pytest.mark.asyncio
async def test_a_snapshots_files_keep_the_times_they_read_on_the_clock_through_a_save_and_a_load(
        monkeypatch, hermes, turns, folders, tmp_path):
    """Saved on Thursday from a workspace re-stamped since Monday: on disk the snapshot holds the times its files read
    on the clock. Loaded, the workspace is at offset 0, and a turn at another offset re-stamps it so each reads them
    still."""
    clock = Clock(monkeypatch, MON)
    objects = tmp_path / "objects"
    objects.mkdir()

    async def upload(target, source):
        name = "workspace" if "workspace" in str(source) else "trajectory"
        shutil.copyfile(source, objects / name)
        return Uploaded(size_bytes=(objects / name).stat().st_size)

    async def download(source, destination):
        shutil.copyfile(objects / ("workspace" if "workspace" in str(destination) else "trajectory"), destination)

    monkeypatch.setattr(a2a_server, "upload", upload)
    monkeypatch.setattr(a2a_server, "download", download)
    (folders / "old.txt").write_text("old")
    _stamp(folders / "old.txt")
    async with hermes.client() as client:
        await _tuned(client, hermes, "monday", "ctx-src")
        clock.offset = THU
        await hermes.send(client, "thursday", "ctx-src")
        profile = hermes_bridge.profile_dir("ctx-src")
        profile.mkdir(parents=True)
        (profile / "state.db").write_bytes(b"the conversation")
        saved = await client.post("/ext/snapshot", json={"context_id": "ctx-src", "objects": {
            "trajectory": _WRITE, "workspace": _WRITE}})
        on_disk_when_saved = _mtime(folders / "old.txt")
        record_when_saved = _record()
        file_times._write(a2a_server.FILE_TIMES_RECORD, {"offset": THU})   # a turn ran since
        loaded = await client.put("/ext/snapshot", json={"target_context_id": "ctx-dst", "objects": {
            "trajectory": _READ, "workspace": _READ}})
        record_when_loaded = _record()
        clock.offset = THU + 2 * DAY
        await hermes.send(client, "saturday", "ctx-dst")

    assert (saved.status_code, loaded.status_code) == (200, 200), (saved.text, loaded.text)
    assert on_disk_when_saved == T0 + MON and record_when_saved == {"offset": 0}
    assert record_when_loaded == {"offset": 0}
    # the tar it is saved in keeps whole seconds
    assert (_mtime(folders / "old.txt") + THU + 2 * DAY) // NS == (T0 + MON) // NS
    assert _record() == {"offset": THU + 2 * DAY}


# ---- what the bridge gives Hermes ----------------------------------------------------------------------------------------
@pytest.mark.parametrize("file_times_on", [False, True])
def test_the_turns_environment_has_the_marker_only_when_asked_and_never_one_inherited(file_times_on):
    env = hermes_bridge.cli_env({file_times.FILE_TIMES_ENV: "1", "PATH": "/bin"}, a2a_server.WORKSPACE_DIR,
                                file_times=file_times_on)

    assert (file_times.FILE_TIMES_ENV in env) is file_times_on


@pytest.mark.parametrize("armed, native, passed", [(True, True, True), (True, False, False), (False, True, False)])
def test_execute_codes_scripts_get_the_marker_on_an_armed_clock_on_tuned_turns_alone(tmp_path, armed, native, passed):
    config = hermes_bridge.build_config("openai/gpt-6.2-astra", {}, {}, "solver", tmp_path, {}, web_tools=False,
                                        armed=armed, native_transports=native)

    assert (file_times.FILE_TIMES_ENV in config.get("terminal", {}).get("env_passthrough", [])) is passed
