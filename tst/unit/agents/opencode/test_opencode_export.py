"""`opencode export` returns the whole session even when the CLI exits before its output is drained, as it does."""
from __future__ import annotations

import json
import os
import stat
import sys

import pytest

from tst.unit.agents.opencode.agent import opencode_bridge

SESSION = {"info": {"id": "ses_1"}, "messages": [{"info": {"role": "user"}, "parts": [{"text": "x" * 200_000}]}]}

# Like Node and Bun: one non-blocking write, then exit without waiting for it to drain.
CLI = f"""#!{sys.executable}
import os
data = {json.dumps(json.dumps(SESSION))}.encode()
os.set_blocking(1, False)
try:
    os.write(1, data)
except BlockingIOError:
    pass
os._exit(0)
"""


@pytest.fixture
def exits_without_draining(tmp_path, monkeypatch):
    cli = tmp_path / "bin" / "opencode"
    cli.parent.mkdir()
    cli.write_text(CLI)
    cli.chmod(cli.stat().st_mode | stat.S_IXUSR)
    monkeypatch.setenv("PATH", f"{cli.parent}{os.pathsep}{os.environ['PATH']}")


@pytest.mark.asyncio
async def test_an_export_larger_than_a_pipe_buffer_is_returned_whole(exits_without_draining):
    exported = await opencode_bridge.export_session("ctx-1", "ses_1")

    assert json.loads(exported) == SESSION
