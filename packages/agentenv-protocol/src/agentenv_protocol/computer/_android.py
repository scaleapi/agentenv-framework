"""The computer/v1 operations on an Android device's touch screen, from beside it: the rules here, each carried to the
device by a backend (``_android_backend``), the emulator's gRPC API unless a subclass picks another. Commands and
files go through adb, as the base class's Android defaults do."""
from __future__ import annotations

import asyncio
import contextlib
import io
import os
import shutil
import subprocess
import time

from PIL import Image as PILImage
from pydantic import Field

from ._android_backend import AndroidBackend, NoNewFrame, Shot
from ._android_grpc import GRPC_ENV, GRPC_TOKEN_ENV, GrpcBackend
from ._desktop import drag_steps
from .driver import ComputerDriverEnvironment
from .errors import ComputerError, DeviceUnavailable, Unsupported
from .operations import Display, Effect, Image, ReadyCheck, capture, click, display, drag, press, scroll, type_text
from .platform import Platform
from .settings import ComputerSettings

__all__ = ["AndroidDriver", "AndroidGrpcDriver", "AndroidSettings", "GRPC_ENV", "GRPC_TOKEN_ENV"]

GETPROP_TIMEOUT_S = 30.0
#: Android takes taps closer than 40 ms apart for one; the design's double tap waits twice that.
DOUBLE_TAP_GAP_S = 0.08
#: Android flings a finger that lifts within 40 ms of moving; a moved finger rests this long first.
SETTLE_S = 0.1
#: A scroll is a swipe the other way: the emulator drops wheel input on a phone AVD, whose only pointer is its
#: touchscreen.
SCROLL_STEP_PX = 200
SCROLL_SWIPE_MS = 300
#: The emulator warns that more than about 1 KB of text at once can overrun the keyboard's buffer.
TEXT_CHUNK = 256
#: A frame drawn before the last input can't show it: Android redraws about 66 ms after a tap (p95 68 ms, A0b), so a
#: capture asks again for this long, this often, before it settles for the newest frame it has.
FRESH_WAIT_S = 0.15
FRESH_POLL_S = 0.02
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
    return Platform(os="android", version=release, arch=_ABI_ARCH.get(abi, abi), display="surfaceflinger")


class AndroidDriver(ComputerDriverEnvironment):
    """The computer/v1 operations on an Android device's touch screen, beside it, through ``backend``'s calls."""

    placement = "beside"
    screen_kind = "touch"
    buttons = ("left",)
    max_click_count = 2
    keys = ("Enter", "Backspace", "Tab", "Escape", "Delete", "ArrowUp", "ArrowDown", "ArrowLeft", "ArrowRight",
            "Home", "End", "PageUp", "PageDown")
    Settings = AndroidSettings
    #: From this Android release (API 29), an AVD with hw.keyboard = no gets only the system keys.
    KEYBOARD_REQUIRED_FROM = 10

    def __init__(self, settings: ComputerSettings | None = None, platform: Platform | None = None) -> None:
        super().__init__(settings, platform if platform is not None else device_platform())
        self.backend = self.make_backend()
        self._screen: tuple[int, int] | None = None
        self._held: tuple[float, float] | None = None
        #: When this driver last sent the device an input, in Unix microseconds: frames drawn before it can't show it.
        self._input_us = 0
        #: The last frame ``grab`` returned, its size and when the device drew it: what an unchanged screen shows.
        self._last: tuple[tuple[int, int], Image | PILImage.Image, int] | None = None
        #: Held by each capture: one beside another waits for it, then starts from the frame it was sent.
        self._grabbing = asyncio.Lock()

    def make_backend(self) -> AndroidBackend:
        """The backend this driver's calls go through: the emulator's gRPC API."""
        return GrpcBackend()

    async def _screenshot(self, width: int = 0, height: int = 0, png: bool = False) -> Shot:
        """A frame at ``width`` x ``height``, or at the screen's size when they are 0, of a screen that's on and
        upright; raw unless ``png``, so ``NoNewFrame`` when nothing has been drawn since the last."""
        shot = await self.backend.screenshot(width, height, png)
        if not shot.width:
            raise DeviceUnavailable("the screen is off")
        if not shot.portrait:
            raise Unsupported("the screen is rotated, and this driver works in portrait only")
        return shot

    async def _screen_size(self) -> tuple[int, int]:
        if self._screen is None:
            shot = await self._screenshot(png=True)
            self._screen = (shot.width, shot.height)
        return self._screen

    def _scale(self, screen: tuple[int, int]) -> float:
        return min(self.settings.frame_width, screen[0]) / screen[0]

    def _frame_size(self, screen: tuple[int, int]) -> tuple[int, int]:
        """The capture's size as the base class checks it: the screen's at ``_scale``."""
        scale = self._scale(screen)
        return round(screen[0] * scale), round(screen[1] * scale)

    def _sending(self) -> None:
        """Note that an input is about to go to the device."""
        self._input_us = time.time_ns() // 1000

    async def _touch(self, x: float, y: float, pressure: int) -> None:
        self._sending()
        await self.backend.touch(round(x), round(y), pressure)

    async def _key(self, key: str, down: bool) -> None:
        self._sending()
        await self.backend.key(key, down)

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

    async def _release(self, keys: list[str]) -> None:
        """Release ``keys`` in reverse, each even when one before it fails."""
        failed: ComputerError | None = None
        for key in reversed(keys):
            try:
                await self._key(key, False)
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
        """The frame at ``_frame_size``: the device's newest, waiting up to ``FRESH_WAIT_S`` for one drawn after the
        last input, and the last one again when nothing has been drawn since."""
        async with self._grabbing:
            return await self._grab()

    async def _grab(self) -> Image | PILImage.Image:
        size = self._frame_size(await self._screen_size())
        deadline = time.monotonic() + FRESH_WAIT_S
        #: The newest frame the device sent while waiting: one too old to show the input still beats the last.
        shot: Shot | None = None
        while True:
            last = self._last if self._last is not None and self._last[0] == size else None
            try:
                shot = await self._screenshot(*size)
            except NoNewFrame:
                # Nothing drawn since the frame it last sent; right after an input, that can mean not drawn yet.
                pass
            drawn_us = shot.taken_us if shot is not None else last[2] if last is not None else 0
            # 0: the backend can't tell when it drew the frame, so it can't be judged stale.
            if not drawn_us or drawn_us >= self._input_us or time.monotonic() >= deadline:
                break
            await asyncio.sleep(FRESH_POLL_S)
        if shot is None:
            if last is not None:
                return last[1]
            shot = await self._screenshot(*size, png=True)
        frame = self._decoded(shot, size)
        self._last = (size, frame, shot.taken_us)
        return frame

    @staticmethod
    def _decoded(shot: Shot, size: tuple[int, int]) -> Image | PILImage.Image:
        """``shot`` as a frame at ``size``, resized when the emulator's scaling kept the aspect to a pixel off it."""
        got = (shot.width, shot.height)
        if shot.format == "png":
            if got == size:
                return Image(*size, shot.data, "png")
            frame = PILImage.open(io.BytesIO(shot.data))
        else:
            try:
                frame = PILImage.frombytes("RGB", got, shot.data)
            except ValueError:
                raise DeviceUnavailable(f"the device sent {len(shot.data)} bytes, not a {got[0]}x{got[1]} RGB "
                                        "frame") from None
        return frame if frame.size == size else frame.resize(size)

    async def ready_checks(self) -> list[ReadyCheck]:
        try:
            status = await self.backend.status()
        except DeviceUnavailable as e:
            return [ReadyCheck("grpc", False, e.message)]
        major = (self.platform.version or "").split(".")[0]
        older = major.isdigit() and int(major) < self.KEYBOARD_REQUIRED_FROM
        keyboard = status.hardware.get("hw.keyboard", "true") not in ("false", "no") or older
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
            self._sending()
            await self.backend.text(text[start:start + TEXT_CHUNK])

    @press
    async def press_keys(self, keys) -> None:
        pressed: list[str] = []
        try:
            for key in keys:
                pressed.append(key)
                await self._key(key, True)
            await asyncio.sleep(self.settings.tap_hold_ms / 1000)
        except BaseException:
            with contextlib.suppress(Exception):
                await self._release(pressed)
            raise
        await self._release(pressed)


class AndroidGrpcDriver(AndroidDriver):
    """The Android driver on the emulator's gRPC API: frames, touch, keys and text."""

    def make_backend(self) -> AndroidBackend:
        return GrpcBackend()
