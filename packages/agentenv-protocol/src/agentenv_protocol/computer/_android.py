"""The computer/v1 operations on an Android Emulator, from beside it, through the emulator's gRPC API.

The driver reaches gRPC at ``AGENTENV_EMULATOR_GRPC`` with the emulator's ``-grpc-use-token`` token in
``AGENTENV_EMULATOR_GRPC_TOKEN``, kept out of the settings, which the card reports. Commands and files go through adb,
as the base class's Android defaults do."""
from __future__ import annotations

import asyncio
import os
import shutil
import subprocess
from typing import Any

import grpc
from google.protobuf import empty_pb2
from pydantic import Field

from ._desktop import CLICK_GAP_S, drag_steps
from ._emulator import emulator_controller_pb2 as pb
from ._emulator import emulator_controller_pb2_grpc as pb_grpc
from .driver import ComputerDriverEnvironment
from .errors import DeviceUnavailable, Unsupported
from .operations import Display, Image, ReadyCheck, capture, click, display, drag, press, scroll, type_text
from .platform import Platform
from .settings import ComputerSettings

GRPC_ENV = "AGENTENV_EMULATOR_GRPC"
GRPC_TOKEN_ENV = "AGENTENV_EMULATOR_GRPC_TOKEN"
DEFAULT_GRPC = "127.0.0.1:8554"
#: A raw 1080x2400 frame is over gRPC's default 4 MB limit.
MAX_MESSAGE_BYTES = 32 << 20
CALL_TIMEOUT_S = 10.0
GETPROP_TIMEOUT_S = 30.0
#: A scroll is a swipe the other way, slow enough not to fling.
SCROLL_STEP_PX = 200
SCROLL_SWIPE_MS = 300
#: The emulator warns that more than about 1 KB of text at once can overrun the keyboard's buffer.
TEXT_CHUNK = 256
_ABI_ARCH = {"x86_64": "amd64", "arm64-v8a": "arm64"}


class AndroidSettings(ComputerSettings):
    #: The width of a captured frame; its height keeps the screen's aspect.
    frame_width: int = Field(default=720, ge=1, le=4096)


def device_platform() -> Platform:
    """The device's platform from ``getprop``, through adb (``AGENTENV_ADB``, else the one on PATH): a beside driver
    can't take it from the machine it runs on."""
    adb = os.environ.get("AGENTENV_ADB") or shutil.which("adb") or "adb"
    try:
        out = subprocess.run([adb, "shell", "getprop ro.build.version.release && getprop ro.product.cpu.abi"],
                             capture_output=True, text=True, timeout=GETPROP_TIMEOUT_S, check=True).stdout.split()
    except (OSError, subprocess.SubprocessError) as e:
        raise DeviceUnavailable(f"can't read the device's platform through adb: {type(e).__name__}: {e}") from None
    if len(out) != 2:
        raise DeviceUnavailable(f"getprop answered {out!r}, not a release and an ABI")
    release, abi = out
    return Platform(os="android", version=release, arch=_ABI_ARCH.get(abi, abi), display="none")


class AndroidDriver(ComputerDriverEnvironment):
    """The computer/v1 operations on an Android Emulator's touch screen, beside the device."""

    placement = "beside"
    screen_kind = "touch"
    buttons = ("left",)
    keys = ("Enter", "Backspace", "Tab", "Escape", "Delete", "ArrowUp", "ArrowDown", "ArrowLeft", "ArrowRight",
            "Home", "End", "PageUp", "PageDown")
    Settings = AndroidSettings

    def __init__(self, settings: ComputerSettings | None = None, platform: Platform | None = None) -> None:
        super().__init__(settings, platform if platform is not None else device_platform())
        self._address = os.environ.get(GRPC_ENV) or DEFAULT_GRPC
        token = os.environ.get(GRPC_TOKEN_ENV)
        self._metadata = (("authorization", f"Bearer {token}"),) if token else ()
        self._stub: pb_grpc.EmulatorControllerStub | None = None
        self._screen: tuple[int, int] | None = None

    async def _call(self, rpc: str, request: Any) -> Any:
        """One call to the emulator, on a channel opened on first use; a failed one raises DeviceUnavailable."""
        if self._stub is None:
            options = [("grpc.max_receive_message_length", MAX_MESSAGE_BYTES)]
            self._stub = pb_grpc.EmulatorControllerStub(grpc.aio.insecure_channel(self._address, options=options))
        try:
            return await getattr(self._stub, rpc)(request, metadata=self._metadata, timeout=CALL_TIMEOUT_S)
        except grpc.aio.AioRpcError as e:
            raise DeviceUnavailable(f"the emulator's {rpc} failed: {e.code().name}: {e.details()}") from None

    async def _screenshot(self, width: int = 0, height: int = 0) -> Any:
        """A raw RGB frame at ``width`` x ``height``, or at the screen's size when they are 0."""
        return await self._call("getScreenshot", pb.ImageFormat(format=pb.ImageFormat.RGB888, width=width,
                                                                height=height))

    async def _screen_size(self) -> tuple[int, int]:
        if self._screen is None:
            shot = await self._screenshot()
            self._screen = (shot.format.width, shot.format.height)
        return self._screen

    def _frame_size(self, screen: tuple[int, int]) -> tuple[int, int]:
        width = min(self.settings.frame_width, screen[0])
        return width, round(screen[1] * width / screen[0])

    async def _touch(self, x: float, y: float, pressure: int) -> None:
        touch = pb.Touch(x=round(x), y=round(y), identifier=0, pressure=pressure)
        await self._call("sendTouch", pb.TouchEvent(touches=[touch]))

    @display
    async def screen(self) -> Display:
        screen = await self._screen_size()
        return Display(screen[0], screen[1], self._frame_size(screen)[0] / screen[0])

    @capture
    async def grab(self) -> Image:
        width, height = self._frame_size(await self._screen_size())
        shot = await self._screenshot(width, height)
        if len(shot.image) != width * height * 3:
            raise DeviceUnavailable(f"the emulator sent {len(shot.image)} bytes, not a {width}x{height} RGB frame")
        return Image(width, height, shot.image, "RGB")

    async def ready_checks(self) -> list[ReadyCheck]:
        try:
            status = await self._call("getStatus", empty_pb2.Empty())
        except DeviceUnavailable as e:
            return [ReadyCheck("grpc", False, e.message)]
        return [ReadyCheck("grpc", True, f"emulator {status.version}"),
                ReadyCheck("booted", status.booted, "booted" if status.booted else "still booting")]

    @click
    async def click_at(self, x, y, button, count, modifiers) -> None:
        for i in range(count):
            await self._touch(x, y, 1)
            await self._touch(x, y, 0)
            if i < count - 1:
                await asyncio.sleep(CLICK_GAP_S)

    @drag
    async def drag_along(self, path, button, duration_ms, modifiers) -> None:
        steps = drag_steps(path)
        pause = duration_ms / 1000 / len(steps)
        await self._touch(*path[0], 1)
        try:
            for x, y in steps:
                await asyncio.sleep(pause)
                await self._touch(x, y, 1)
        finally:
            await self._touch(*path[-1], 0)

    @scroll
    async def scroll_at(self, x, y, direction, amount, modifiers) -> None:
        distance = amount * SCROLL_STEP_PX
        dx, dy = {"down": (0, -1), "up": (0, 1), "right": (-1, 0), "left": (1, 0)}[direction]
        width, height = await self._screen_size()
        end = (min(max(x + dx * distance, 0), width - 1), min(max(y + dy * distance, 0), height - 1))
        await self.drag_along([(x, y), end], "left", SCROLL_SWIPE_MS, [])

    @type_text
    async def type_in(self, text) -> None:
        # The emulator types printable ASCII, newlines and tabs, and silently drops the rest.
        untypable = sorted({ch for ch in text if not (" " <= ch < "\x7f" or ch in "\n\t")})
        if untypable:
            raise Unsupported(f"this computer types printable ASCII, newlines and tabs only, not {untypable}")
        for start in range(0, len(text), TEXT_CHUNK):
            await self._call("sendKey", pb.KeyboardEvent(text=text[start:start + TEXT_CHUNK]))

    @press
    async def press_keys(self, keys) -> None:
        pressed: list[str] = []
        try:
            for key in keys:
                await self._call("sendKey", pb.KeyboardEvent(key=key, eventType=pb.KeyboardEvent.keydown))
                pressed.append(key)
            await asyncio.sleep(self.settings.tap_hold_ms / 1000)
        finally:
            for key in reversed(pressed):
                await self._call("sendKey", pb.KeyboardEvent(key=key, eventType=pb.KeyboardEvent.keyup))
