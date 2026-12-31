"""The helper keyboard in the device, which types any text into the focused field (src/agent_env/drivers/envs/android/
helper, protocol in scripts/android/README.md), reached from beside it through an adb forward.

The forward is from a unix socket, never a TCP port: an app in the phone reaches the host's loopback as 10.0.2.2, and
through a TCP forward its text would arrive as adb's shell user, which the helper trusts."""
from __future__ import annotations

import asyncio
import contextlib
import os
import shutil
import struct
import subprocess
import tempfile
import weakref

from .errors import DeliveryFailed, DeviceUnavailable

#: The helper's abstract socket in the device.
HELPER_SOCKET = "agentenv-helper"
#: The most text, in UTF-8 bytes, the helper takes in one request.
MAX_TEXT_BYTES = 1 << 20
#: How long the forward may take to set up.
FORWARD_TIMEOUT_S = 10.0
#: How long the helper may take to answer, beyond the time its holds and delays add up to.
ANSWER_SLACK_S = 10.0
#: The most keys the helper presses for one character: the key, and at most two modifiers (Shift, Alt) it holds as long.
MOST_KEY_DOWNS_PER_CHARACTER = 3


def adb_path() -> str:
    """The adb a beside driver uses: ``AGENTENV_ADB``, else the one on PATH."""
    return os.environ.get("AGENTENV_ADB") or shutil.which("adb") or "adb"


def encode_request(text: str, hold_ms: int, delay_ms: int) -> bytes:
    """One request to the helper: ``hold_ms``, ``delay_ms`` and the length of ``text`` in UTF-8, each a big-endian
    int32, then ``text`` in UTF-8."""
    text_bytes = text.encode()
    return struct.pack(">iii", hold_ms, delay_ms, len(text_bytes)) + text_bytes


def decode_reply(reply: bytes) -> bool:
    """The helper's 4-byte reply: True when it typed the text, False when it found no editable field with focus,
    before typing or part way through."""
    (status,) = struct.unpack(">i", reply)
    return status == 0


def _unforward(path: str) -> None:
    """The forward to ``path`` removed from the adb server, which outlives this process, and its folder deleted."""
    with contextlib.suppress(OSError, subprocess.SubprocessError):
        subprocess.run([adb_path(), "forward", "--remove", f"localfilesystem:{path}"], capture_output=True,
                       timeout=FORWARD_TIMEOUT_S, check=False)
    shutil.rmtree(os.path.dirname(path), ignore_errors=True)


class HelperKeyboard:
    """The helper keyboard, forwarded once to a unix socket in a folder of this driver's own; the forward and the
    folder are removed when the keyboard is closed, collected, or this process exits."""

    def __init__(self) -> None:
        self._path: str | None = None
        self._unforwarding: weakref.finalize | None = None

    def close(self) -> None:
        """Remove the forward and its folder; the next request sets them up again."""
        if self._unforwarding is not None:
            self._unforwarding()
        self._path = self._unforwarding = None

    async def _forwarded(self) -> str:
        """The unix socket the helper is forwarded to, set up on first use."""
        if self._path is None:
            folder = tempfile.mkdtemp(prefix="agentenv-helper-")
            path = os.path.join(folder, "helper.sock")
            adb: asyncio.subprocess.Process | None = None
            try:
                adb = await asyncio.create_subprocess_exec(
                    adb_path(), "forward", f"localfilesystem:{path}", f"localabstract:{HELPER_SOCKET}",
                    stdout=asyncio.subprocess.DEVNULL, stderr=asyncio.subprocess.PIPE)
                _, err = await asyncio.wait_for(adb.communicate(), FORWARD_TIMEOUT_S)
                if adb.returncode:
                    raise DeviceUnavailable(f"adb couldn't forward the helper keyboard: {err.decode().strip()}")
            except BaseException as e:
                # A forward that failed, timed out or was cancelled leaves no adb running and no folder behind.
                if adb is not None and adb.returncode is None:
                    with contextlib.suppress(ProcessLookupError):
                        adb.kill()
                    with contextlib.suppress(BaseException):
                        await adb.wait()
                shutil.rmtree(folder, ignore_errors=True)
                if isinstance(e, (OSError, asyncio.TimeoutError)):
                    raise DeviceUnavailable(f"can't forward the helper keyboard through adb: "
                                            f"{type(e).__name__}") from None
                raise
            self._path = path
            self._unforwarding = weakref.finalize(self, _unforward, path)
        return self._path

    async def type(self, text: str, hold_ms: int, delay_ms: int) -> bool:
        """``text`` typed into the focused field, each character held ``hold_ms`` and ``delay_ms`` apart; False when
        no editable field had focus, before the first character or, if the field lost it, part way through. Nothing is
        sent again once the request may have reached the helper."""
        request = encode_request(text, hold_ms, delay_ms)
        path = await self._forwarded()
        try:
            reader, writer = await asyncio.open_unix_connection(path)
        except OSError as e:
            # Nothing was sent: drop the forward (adb restarted, or it was removed) so the next request sets it up
            # again.
            self.close()
            raise DeviceUnavailable(f"can't reach the helper keyboard: {type(e).__name__}: {e}") from None
        try:
            writer.write(request)
            await writer.drain()
            # Each modifier a character needs, such as Shift for a capital, is held as long as its key.
            typing_s = len(text) * (MOST_KEY_DOWNS_PER_CHARACTER * hold_ms + delay_ms) / 1000
            reply = asyncio.ensure_future(asyncio.wait_for(reader.readexactly(4), typing_s + ANSWER_SLACK_S))
            try:
                return decode_reply(await asyncio.shield(reply))
            except asyncio.CancelledError:
                # The helper types the whole request whatever becomes of the socket: the caller, and the input queue
                # it holds, wait until it has stopped, so no later input lands in the middle of the text. A cancel
                # repeated while waiting changes nothing: it's raised once the helper has answered.
                while not reply.done():
                    with contextlib.suppress(asyncio.CancelledError):
                        await asyncio.wait({reply})
                raise
        except (OSError, asyncio.IncompleteReadError, asyncio.TimeoutError) as e:
            raise DeliveryFailed(f"the helper keyboard didn't answer: {type(e).__name__}") from None
        finally:
            writer.close()
