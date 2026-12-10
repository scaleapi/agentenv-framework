"""The computer/v1 operations on an Android Emulator, from beside it, through the emulator's gRPC API.

The driver reaches gRPC at ``AGENTENV_EMULATOR_GRPC`` with the emulator's ``-grpc-use-token`` token in
``AGENTENV_EMULATOR_GRPC_TOKEN``, kept out of the settings, which the card reports. Commands and files go through adb,
as the base class's Android defaults do."""
from __future__ import annotations

import asyncio
import contextlib
import io
import os
import shutil
import subprocess
from typing import Any

import grpc
from google.protobuf import empty_pb2
from PIL import Image as PILImage
from pydantic import Field

from ._desktop import drag_steps
from ._emulator import emulator_controller_pb2 as pb
from ._emulator import emulator_controller_pb2_grpc as pb_grpc
from .driver import ComputerDriverEnvironment
from .errors import ComputerError, DeliveryFailed, DeviceUnavailable, Unsupported
from .operations import Display, Effect, Image, ReadyCheck, capture, click, display, drag, press, scroll, type_text
from .platform import Platform
from .settings import ComputerSettings

GRPC_ENV = "AGENTENV_EMULATOR_GRPC"
GRPC_TOKEN_ENV = "AGENTENV_EMULATOR_GRPC_TOKEN"
DEFAULT_GRPC = "127.0.0.1:8554"
#: A raw 1080x2400 frame is over gRPC's default 4 MB limit.
MAX_MESSAGE_BYTES = 32 << 20
CALL_TIMEOUT_S = 10.0
GETPROP_TIMEOUT_S = 30.0
#: Android takes taps closer than 40 ms apart for one; the design's double tap waits twice that.
DOUBLE_TAP_GAP_S = 0.08
#: Android flings a finger that lifts within 40 ms of moving; a moved finger rests this long first.
SETTLE_S = 0.1
#: A scroll is a swipe the other way.
SCROLL_STEP_PX = 200
SCROLL_SWIPE_MS = 300
#: The emulator warns that more than about 1 KB of text at once can overrun the keyboard's buffer.
TEXT_CHUNK = 256
#: From this Android release (API 29), an AVD with hw.keyboard = no gets only the system keys.
KEYBOARD_REQUIRED_FROM = 10
_ABI_ARCH = {"x86_64": "amd64", "arm64-v8a": "arm64"}
#: Answers that mean the emulator refused a call before acting on it.
_REFUSED = {grpc.StatusCode.UNAUTHENTICATED, grpc.StatusCode.PERMISSION_DENIED, grpc.StatusCode.INVALID_ARGUMENT,
            grpc.StatusCode.UNIMPLEMENTED}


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
    max_click_count = 2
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
        self._held: tuple[float, float] | None = None

    async def _call(self, rpc: str, request: Any, failure: type[ComputerError] = DeviceUnavailable) -> Any:
        """One call to the emulator, on a channel opened on first use; a failed one raises ``failure``: an input's
        DeliveryFailed, since it may have reached the device."""
        if self._stub is None:
            options = [("grpc.max_receive_message_length", MAX_MESSAGE_BYTES)]
            self._stub = pb_grpc.EmulatorControllerStub(grpc.aio.insecure_channel(self._address, options=options))
        try:
            return await getattr(self._stub, rpc)(request, metadata=self._metadata, timeout=CALL_TIMEOUT_S)
        except grpc.aio.AioRpcError as e:
            if rpc == "getScreenshot" and e.code() == grpc.StatusCode.FAILED_PRECONDITION:
                raise _NoNewFrame from None
            refused = DeviceUnavailable if e.code() in _REFUSED else failure
            raise refused(f"the emulator's {rpc} failed: {e.code().name}: {e.details()}") from None

    async def _screenshot(self, width: int = 0, height: int = 0) -> Any:
        """A frame at ``width`` x ``height``, or at the screen's size when they are 0: raw RGB, or PNG when the screen
        hasn't changed, which the emulator refuses raw."""
        request = pb.ImageFormat(format=pb.ImageFormat.RGB888, width=width, height=height)
        try:
            shot = await self._call("getScreenshot", request)
        except _NoNewFrame:
            request.format = pb.ImageFormat.PNG
            shot = await self._call("getScreenshot", request)
        if not shot.format.width:
            raise DeviceUnavailable("the screen is off")
        if shot.format.rotation.rotation != pb.Rotation.PORTRAIT:
            raise Unsupported("the screen is rotated, and this driver works in portrait only")
        return shot

    async def _screen_size(self) -> tuple[int, int]:
        if self._screen is None:
            shot = await self._screenshot()
            self._screen = (shot.format.width, shot.format.height)
        return self._screen

    def _scale(self, screen: tuple[int, int]) -> float:
        return min(self.settings.frame_width, screen[0]) / screen[0]

    def _frame_size(self, screen: tuple[int, int]) -> tuple[int, int]:
        """The capture's size as the base class checks it: the screen's at ``_scale``."""
        scale = self._scale(screen)
        return round(screen[0] * scale), round(screen[1] * scale)

    async def _touch(self, x: float, y: float, pressure: int) -> None:
        touch = pb.Touch(x=round(x), y=round(y), identifier=0, pressure=pressure)
        await self._call("sendTouch", pb.TouchEvent(touches=[touch]), DeliveryFailed)

    async def _gesture(self, points: list, pause_s: float) -> None:
        """Press at the first point, move through the rest, and lift where the finger got to, even when a touch
        fails; a finger a failed lift left down is lifted first."""
        if self._held is not None:
            await self._touch(*self._held, 0)
            self._held = None
        at = points[0]
        try:
            self._held = at
            await self._touch(*at, 1)
            for point in points[1:]:
                await asyncio.sleep(pause_s)
                at = self._held = point
                await self._touch(*at, 1)
            if len(points) > 1:
                await asyncio.sleep(SETTLE_S)
        except BaseException:
            with contextlib.suppress(Exception):
                await self._touch(*at, 0)
                self._held = None
            raise
        await self._touch(*at, 0)
        self._held = None

    async def _key(self, key: str, event: int) -> None:
        await self._call("sendKey", pb.KeyboardEvent(key=key, eventType=event), DeliveryFailed)

    async def _release(self, keys: list[str]) -> None:
        """Release ``keys`` in reverse, each even when one before it fails."""
        failed: ComputerError | None = None
        for key in reversed(keys):
            try:
                await self._key(key, pb.KeyboardEvent.keyup)
            except ComputerError as e:
                failed = failed or e
        if failed:
            raise failed

    @display
    async def screen(self) -> Display:
        screen = await self._screen_size()
        return Display(screen[0], screen[1], self._scale(screen))

    @capture
    async def grab(self) -> Image | PILImage.Image:
        """The frame at ``_frame_size``, resized when the emulator's scaling kept the aspect to a pixel off it. Its
        raw rows come bottom first."""
        size = self._frame_size(await self._screen_size())
        shot = await self._screenshot(*size)
        got = (shot.format.width, shot.format.height)
        if shot.format.format == pb.ImageFormat.PNG:
            if got == size:
                return Image(*size, shot.image, "png")
            frame = PILImage.open(io.BytesIO(shot.image))
        else:
            try:
                frame = PILImage.frombytes("RGB", got, shot.image).transpose(PILImage.Transpose.FLIP_TOP_BOTTOM)
            except ValueError:
                raise DeviceUnavailable(f"the emulator sent {len(shot.image)} bytes, not a {got[0]}x{got[1]} RGB "
                                        "frame") from None
        return frame if frame.size == size else frame.resize(size)

    async def ready_checks(self) -> list[ReadyCheck]:
        try:
            status = await self._call("getStatus", empty_pb2.Empty())
        except DeviceUnavailable as e:
            return [ReadyCheck("grpc", False, e.message)]
        major = (self.platform.version or "").split(".")[0]
        older = major.isdigit() and int(major) < KEYBOARD_REQUIRED_FROM
        keyboard = status.platformConfig.get("hw.keyboard", "yes") != "no" or older
        return [ReadyCheck("grpc", True, f"emulator {status.version}"),
                ReadyCheck("booted", status.booted, "booted" if status.booted else "still booting"),
                ReadyCheck("keyboard", keyboard, "hw.keyboard" if keyboard else
                           "the AVD has hw.keyboard = no, so the emulator drops typed letters", final=not keyboard)]

    @click
    async def click_at(self, x, y, button, count, modifiers) -> None:
        for i in range(count):
            await self._gesture([(x, y)], 0)
            if i < count - 1:
                await asyncio.sleep(DOUBLE_TAP_GAP_S)

    @drag
    async def drag_along(self, path, button, duration_ms, modifiers) -> None:
        steps = drag_steps(path)
        await self._gesture([path[0], *steps], duration_ms / 1000 / len(steps))

    @scroll
    async def scroll_at(self, x, y, direction, amount, modifiers) -> Effect | None:
        distance = amount * SCROLL_STEP_PX
        dx, dy = {"down": (0, -1), "up": (0, 1), "right": (-1, 0), "left": (1, 0)}[direction]
        width, height = await self._screen_size()
        end = (min(max(x + dx * distance, 0), width - 1), min(max(y + dy * distance, 0), height - 1))
        if end == (x, y):
            return Effect(detail=f"no room to scroll {direction} from the screen's edge")
        await self.drag_along([(x, y), end], "left", SCROLL_SWIPE_MS, [])
        return None

    @type_text
    async def type_in(self, text) -> None:
        # The emulator types printable ASCII, newlines and tabs, and silently drops the rest.
        untypable = sorted({ch for ch in text if not (" " <= ch < "\x7f" or ch in "\n\t")})
        if untypable:
            raise Unsupported(f"this computer types printable ASCII, newlines and tabs only, not {untypable}")
        for start in range(0, len(text), TEXT_CHUNK):
            if start:
                await asyncio.sleep(TEXT_CHUNK * self.settings.type_delay_ms / 1000)
            await self._call("sendKey", pb.KeyboardEvent(text=text[start:start + TEXT_CHUNK]), DeliveryFailed)

    @press
    async def press_keys(self, keys) -> None:
        pressed: list[str] = []
        try:
            for key in keys:
                pressed.append(key)
                await self._key(key, pb.KeyboardEvent.keydown)
            await asyncio.sleep(self.settings.tap_hold_ms / 1000)
        except BaseException:
            with contextlib.suppress(Exception):
                await self._release(pressed)
            raise
        await self._release(pressed)


class _NoNewFrame(Exception):
    """The emulator refused a raw screenshot because the screen hasn't changed since its last frame."""
