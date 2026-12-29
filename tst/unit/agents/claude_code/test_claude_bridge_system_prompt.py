import asyncio
import json
import stat
import tempfile
from pathlib import Path

import pytest

from tst.unit.agents.claude_code.agent import claude_bridge
from tst.unit.agents.claude_code.support import FakeCLI

_RESULT = {"type": "result", "subtype": "success", "result": "done", "session_id": "sess-1"}
_INIT = json.dumps({"type": "system", "subtype": "init", "session_id": "sess-1"}) + "\n"
SYSTEM_PROMPT = "You are kestrel, a careful agent.\nNever touch /srv/kestrel-data.\n\tÜnïcode stays as written.\n"


@pytest.fixture
def temp_dir(monkeypatch, tmp_path):
    path = tmp_path / "tmp"
    path.mkdir()
    monkeypatch.setattr(tempfile, "tempdir", str(path))
    return path


@pytest.fixture
def seen(monkeypatch):
    record: dict = {"proc": lambda: FakeCLI((json.dumps(_RESULT) + "\n").encode())}

    async def _exec(*cmd, **kwargs):
        record["cmd"] = list(cmd)
        if "--system-prompt-file" in cmd:
            path = Path(cmd[cmd.index("--system-prompt-file") + 1])
            record.update(path=path, bytes=path.read_bytes(), mode=stat.S_IMODE(path.stat().st_mode))
            record.setdefault("paths", []).append(path)
        return record["proc"]()

    monkeypatch.setattr(asyncio, "create_subprocess_exec", _exec)
    return record


def _run(**kwargs):
    return asyncio.run(claude_bridge.run_claude(prompt="p", session_id="sess-1", resume=False,
                                                system_prompt=SYSTEM_PROMPT, web_tools=True, **kwargs))


def test_the_system_prompt_reaches_the_cli_in_a_private_file_and_never_on_argv(seen, temp_dir):
    result = _run()

    lines = [line.strip() for line in SYSTEM_PROMPT.splitlines()]
    assert not any("kestrel" in arg or any(line in arg for line in lines) for arg in seen["cmd"])
    assert "--system-prompt" not in seen["cmd"]
    assert seen["bytes"] == SYSTEM_PROMPT.encode()
    assert seen["mode"] == 0o600
    assert seen["path"].parent == temp_dir
    assert not seen["path"].exists() and not any(temp_dir.iterdir())
    assert result.error is None and result.response == "done"


def test_the_file_is_removed_when_the_cli_times_out(seen, temp_dir):
    seen["proc"] = lambda: FakeCLI(hang=True)

    result = _run(timeout_s=0)

    assert "timed out" in result.error
    assert seen["bytes"] == SYSTEM_PROMPT.encode() and not any(temp_dir.iterdir())


def test_the_file_is_removed_when_the_cli_cannot_start(seen, temp_dir):
    def _fail():
        raise FileNotFoundError("claude")

    seen["proc"] = _fail

    with pytest.raises(FileNotFoundError):
        _run()

    assert seen["bytes"] == SYSTEM_PROMPT.encode() and not any(temp_dir.iterdir())


def _prompt_files(temp_dir: Path) -> list[Path]:
    return list(temp_dir.glob("claude-system-prompt-*"))


def test_the_file_exists_while_the_cli_output_is_read(seen, temp_dir):
    seen["proc"] = lambda: FakeCLI((_INIT + json.dumps(_RESULT) + "\n").encode())
    exists: dict[str, bool] = {}

    # The trailing `result` reaches the callback only after the attempt has ended, so the `init` line is the probe.
    result = _run(event_callback=lambda event: exists.setdefault(event["type"], seen["path"].exists()))

    assert exists["system"] is True
    assert result.error is None and not _prompt_files(temp_dir)


def test_the_file_is_removed_when_the_turn_is_cancelled_mid_stream(seen, temp_dir):
    seen["proc"] = lambda: FakeCLI(_INIT.encode(), hang=True)

    async def _cancel_mid_stream():
        reading = asyncio.Event()
        task = asyncio.create_task(claude_bridge.run_claude(
            prompt="p", session_id="sess-1", resume=False, system_prompt=SYSTEM_PROMPT, web_tools=True,
            event_callback=lambda event: reading.set()))
        await reading.wait()
        assert seen["path"].exists()
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task

    asyncio.run(_cancel_mid_stream())

    assert not _prompt_files(temp_dir)


def test_the_file_is_removed_when_an_event_callback_raises(seen, temp_dir):
    seen["proc"] = lambda: FakeCLI((_INIT + json.dumps(_RESULT) + "\n").encode())

    def _raise(event):
        raise RuntimeError("callback failed")

    with pytest.raises(RuntimeError, match="callback failed"):
        _run(event_callback=_raise)

    assert seen["bytes"] == SYSTEM_PROMPT.encode() and not _prompt_files(temp_dir)


def test_each_attempt_gets_its_own_file_and_both_are_removed(seen, temp_dir, monkeypatch):
    transcript = claude_bridge.session_jsonl_path("sess-1")
    transcript.parent.mkdir(parents=True, exist_ok=True)
    transcript.write_text('{"type":"assistant"}\n')
    monkeypatch.setattr(claude_bridge, "_RETRY_BACKOFF_S", (0, 0))
    monkeypatch.delenv("CLAUDE_API_ERROR_RETRIES", raising=False)
    stalled = {"type": "result", "subtype": "success", "is_error": True, "session_id": "sess-1",
               "result": "API Error: The operation timed out."}
    procs = iter([lambda: FakeCLI((_INIT + json.dumps(stalled) + "\n").encode(), 1),
                  lambda: FakeCLI((json.dumps(_RESULT) + "\n").encode())])
    seen["proc"] = lambda: next(procs)()

    result = _run()

    assert result.attempts == 2 and result.error is None
    first, second = seen["paths"]
    assert first != second
    assert not first.exists() and not second.exists() and not _prompt_files(temp_dir)


def test_no_system_prompt_writes_no_file(seen, temp_dir):
    asyncio.run(claude_bridge.run_claude(prompt="p", session_id="sess-1", resume=False, web_tools=True))

    assert "--system-prompt-file" not in seen["cmd"] and "--system-prompt" not in seen["cmd"]
    assert not any(temp_dir.iterdir())
