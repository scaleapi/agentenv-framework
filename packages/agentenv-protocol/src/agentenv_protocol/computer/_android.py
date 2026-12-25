"""The computer/v1 operations on an Android device's touch screen, from beside it: the rules here, each carried to the
device by a backend (``_android_backend``), the emulator's gRPC API unless a subclass picks another. Commands and
files go through adb, as the base class's Android defaults do."""
from __future__ import annotations

import asyncio
import contextlib
import io
import math
import os
import re
import shlex
import subprocess
import time
import xml.etree.ElementTree as ElementTree

from PIL import Image as PILImage
from pydantic import Field

from ..agent_env_environment import tool
from ..tool_context import ToolContext

from ._android_backend import AndroidBackend, NoNewFrame, Shot
from ._android_helper import MAX_TEXT_BYTES, HelperKeyboard, adb_path
from ._android_grpc import GRPC_ENV, GRPC_TOKEN_ENV, GrpcBackend
from ._desktop import drag_steps
from .driver import ComputerDriverEnvironment
from .errors import (ComputerError, DeliveryFailed, DeviceUnavailable, LimitExceeded, TargetUnavailable,
                     Unsupported)
from .operations import (Display, Effect, Image, ReadyCheck, capture, click, display, drag, phone_button, phone_open,
                         press, scroll, set_display, type_text)
from .platform import Platform
from .settings import ComputerSettings

__all__ = ["AndroidDriver", "AndroidGrpcDriver", "AndroidSettings", "GRPC_ENV", "GRPC_TOKEN_ENV"]

GETPROP_TIMEOUT_S = 30.0
#: Android takes taps closer than 40 ms apart for one; the design's double tap waits twice that.
DOUBLE_TAP_GAP_S = 0.08
#: How long a turned phone may take to send frames turned with it.
TURN_WAIT_S = 5.0
TURN_POLL_S = 0.2
#: Android flings a finger that lifts within 40 ms of moving; a moved finger rests this long first.
SETTLE_S = 0.1
#: A scroll is a swipe the other way: the emulator drops wheel input on a phone AVD, whose only pointer is its
#: touchscreen.
SCROLL_STEP_PX = 200
SCROLL_SWIPE_MS = 300
#: A frame drawn before the last input can't show it: Android redraws about 66 ms after a tap (p95 68 ms, A0b), so a
#: capture asks again for this long, this often, before it settles for the newest frame it has.
FRESH_WAIT_S = 0.15
FRESH_POLL_S = 0.02
#: Each phone button as the emulator's key: system keys, which it delivers even to an AVD without a keyboard.
BUTTON_KEYS = {"back": "GoBack", "home": "GoHome", "recents": "AppSwitch", "power": "Power",
               "volume_up": "AudioVolumeUp", "volume_down": "AudioVolumeDown"}
#: An Android package name (com.android.settings): dot-separated Java identifiers, nothing a shell reads.
PACKAGE = re.compile(r"[A-Za-z][A-Za-z0-9_]*(\.[A-Za-z][A-Za-z0-9_]*)+")
#: Lists each launcher activity as ``package/activity``, one a line.
LAUNCHER_APPS = ("cmd package query-activities --brief -a android.intent.action.MAIN "
                 "-c android.intent.category.LAUNCHER")
#: A URL: a scheme, then no whitespace or control characters; it reaches the device's shell quoted.
URL = re.compile(r"[A-Za-z][A-Za-z0-9+.-]*:[^\s\x00-\x1f\x7f]+")
#: How long one adb shell command that opens an app may take.
OPEN_TIMEOUT_S = 30.0
#: Nanoseconds in a millisecond: `cmd alarm set-time` takes Unix milliseconds.
NS_PER_MS = 1_000_000
#: The zone a deploy gives the computer, its ``timezone`` setting, which the phone is put in once it has booted.
TIMEZONE_ENV = "AGENTENV_SETTING_TIMEZONE"
#: The helper keyboard, which typing goes through, so the phone isn't ready until it's the selected one.
HELPER_IME = "dev.agentenv.helper/.HelperIme"
#: How long the emulator's gRPC API, adb or the Android framework may stay down before a ready check says the
#: computer has failed for good; the emulator dying stops the computer itself.
DOWN_FOR_GOOD_S = 60.0
#: How many times system_server may restart under one driver before the framework counts as crash-looping.
SERVER_RESTARTS = 3
#: What the phone says of its framework and keyboard, a ``name=value`` a line; the keyboard only once it has booted,
#: since ``settings`` waits on the framework.
STATE = ('echo "boot=$(getprop sys.boot_completed)"; echo "zygote=$(getprop init.svc.zygote)"; '
         'echo "server=$(pidof system_server)"; '
         '[ "$(getprop sys.boot_completed)" = 1 ] && echo "ime=$(settings get secure default_input_method)"; true')
#: Where uiautomator writes the screen's UI tree: the shell user's scratch folder, under a name of each dump's own.
UI_DUMP_DIR = "/data/local/tmp"
#: The most elements ``get_ui_tree`` lists, so a long list can't flood the agent's context.
UI_TREE_LINES = 300
#: The most characters ``get_ui_tree``'s lines add up to, and that one element's text or description shows; past
#: either, what's left out is counted.
UI_TREE_CHARS = 30_000
UI_TEXT_CHARS = 200
#: The states an element's line names, as uiautomator's attribute says each.
UI_STATES = ("clickable", "long-clickable", "scrollable", "checkable", "checked", "focused", "selected", "password")
_BOUNDS = re.compile(r"\[(-?\d+),(-?\d+)\]\[(-?\d+),(-?\d+)\]")
_ABI_ARCH = {"x86_64": "amd64", "arm64-v8a": "arm64"}


class AndroidSettings(ComputerSettings):
    #: The width of a captured frame with the phone in portrait, its height in landscape; the other side keeps the
    #: screen's aspect.
    frame_width: int = Field(default=720, ge=1, le=4096)


def _shown_text(text: str) -> str:
    """An element's text on one line, its newlines as ``\\n``, cut at ``UI_TEXT_CHARS`` with the rest counted."""
    text = text.replace("\\", "\\\\").replace("\n", "\\n")
    return text if len(text) <= UI_TEXT_CHARS else f"{text[:UI_TEXT_CHARS]}… ({len(text) - UI_TEXT_CHARS} more chars)"


def to_panel(x: float, y: float, screen: tuple[int, int], turns: int) -> tuple[float, float]:
    """(x, y) on a ``screen`` (width, height) turned ``turns`` quarter turns, in the panel's own portrait pixels."""
    width, height = screen
    return {0: (x, y), 1: (height - 1 - y, x), 2: (width - 1 - x, height - 1 - y), 3: (y, width - 1 - x)}[turns]


def from_panel(x: float, y: float, screen: tuple[int, int], turns: int) -> tuple[float, float]:
    """``to_panel`` undone: the panel's (x, y) on a ``screen`` (width, height) turned ``turns`` quarter turns."""
    width, height = screen
    return {0: (x, y), 1: (y, height - 1 - x), 2: (width - 1 - x, height - 1 - y), 3: (width - 1 - y, x)}[turns]


def ui_tree_lines(dump: str, scale: float, limit: int = UI_TREE_LINES, chars: int = UI_TREE_CHARS,
                  screen: tuple[int, int] | None = None, turns: int = 0) -> list[str]:
    """uiautomator's ``dump`` as a line an element, indented by depth: each that says something (text, a
    description, a resource id) or that takes input, with its class, its states, and its centre and bounds in the
    frame's pixels (the screen's at ``scale``), where a tap lands on it. Layout that does neither is left out, its
    children shown at its depth. Each text is cut to ``UI_TEXT_CHARS`` on one line; past ``limit`` lines or
    ``chars`` characters, the rest are counted.

    The dump is in Android's display, turned by its ``rotation``; the frame, a ``screen`` turned ``turns``. They
    differ when the phone is turned but the app stays upright, so the bounds are turned from the one to the other."""
    lines: list[str] = []
    root = _parsed(dump)
    rotation = int(root.get("rotation", "0") or 0) % 4
    if screen is None or rotation == turns:
        def placed(x: int, y: int) -> tuple[float, float]:
            return x, y
    else:
        # Android's display, as wide and tall as the screen when the two are turned alike, else the other way.
        display = screen if (rotation - turns) % 2 == 0 else (screen[1], screen[0])

        def placed(x: int, y: int) -> tuple[float, float]:
            return from_panel(*to_panel(x, y, display, rotation), screen, turns)
    left = 0
    used = 0

    def walk(node: ElementTree.Element, depth: int) -> None:
        nonlocal left, used
        for child in node.findall("node"):
            a = child.attrib
            states = [state for state in UI_STATES if a.get(state) == "true"]
            if a.get("class", "").endswith("EditText"):
                states.insert(0, "editable")
            said = [f'"{_shown_text(a["text"])}"' if a.get("text") else "",
                    f'desc="{_shown_text(a["content-desc"])}"' if a.get("content-desc") else "",
                    f"id={a['resource-id']}" if a.get("resource-id") else ""]
            shown = any(said) or {"clickable", "editable", "scrollable", "checkable"} & set(states)
            if shown and (m := _BOUNDS.fullmatch(a.get("bounds", ""))):
                (ax, ay), (bx, by) = (placed(int(m[1]), int(m[2])), placed(int(m[3]), int(m[4])))
                x1, y1, x2, y2 = (round(v * scale) for v in (min(ax, bx), min(ay, by), max(ax, bx), max(ay, by)))
                parts = [a.get("class", "").rsplit(".", 1)[-1], *filter(None, said), *states]
                line = f"{'  ' * depth}{' '.join(parts)} at ({(x1 + x2) // 2}, {(y1 + y2) // 2}) [{x1},{y1}][{x2},{y2}]"
                if not left and len(lines) < limit and used + len(line) <= chars:
                    lines.append(line)
                    used += len(line) + 1
                else:
                    left += 1
            walk(child, depth + 1 if shown else depth)

    walk(root, 0)
    return lines + ([f"... and {left} more elements"] if left else [])


def _parsed(dump: str) -> ElementTree.Element:
    try:
        return ElementTree.fromstring(dump)
    except ElementTree.ParseError as e:
        raise DeliveryFailed(f"uiautomator's dump isn't XML: {e}") from None


def device_screen() -> tuple[int, int] | None:
    """The device's screen in portrait, from ``wm size`` through adb: its override size where it has one, else its
    physical size; None when adb or the window manager can't say."""
    try:
        out = subprocess.run([adb_path(), "shell", "wm size"], capture_output=True, text=True,
                             timeout=GETPROP_TIMEOUT_S, check=True).stdout
    except (OSError, subprocess.SubprocessError):
        return None
    sizes = dict(re.findall(r"^\s*(Physical|Override) size: (\d+x\d+)\s*$", out, re.M))
    if not (size := sizes.get("Override") or sizes.get("Physical")):
        return None
    width, height = sorted(map(int, size.split("x")))
    return width, height


def device_platform() -> Platform:
    """The device's platform from ``getprop``, through adb (``AGENTENV_ADB``, else the one on PATH): a beside driver
    can't take it from the machine it runs on."""
    adb = adb_path()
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
    #: The phone in portrait and turned to landscape, at the launcher's default screen: what the card a put records
    #: lists. A driver reading its platform from the device lists that device's own two sizes instead.
    display_modes = ((1080, 2400), (2400, 1080))
    #: From this Android release (API 29), an AVD with hw.keyboard = no gets only the system keys.
    KEYBOARD_REQUIRED_FROM = 10

    def __init__(self, settings: ComputerSettings | None = None, platform: Platform | None = None) -> None:
        super().__init__(settings, platform if platform is not None else device_platform())
        if platform is None and (upright := device_screen()) is not None:
            # The phone's own two sizes, which the card served from here lists; the class's are the default screen's.
            self.display_modes = (upright, upright[::-1])
        self.backend = self.make_backend()
        self.keyboard = HelperKeyboard()
        self._screen: tuple[int, int] | None = None
        #: How far the phone is turned, as the frame it gave ``_screen`` from said.
        self._turns = 0
        self._held: tuple[float, float] | None = None
        #: When this driver last sent the device an input, in Unix microseconds: frames drawn before it can't show it.
        self._input_us = 0
        #: The last frame ``grab`` returned, its size and when the device drew it: what an unchanged screen shows.
        self._last: tuple[tuple[int, int], Image | PILImage.Image, int] | None = None
        #: Held by each capture: one beside another waits for it, then starts from the frame it was sent.
        self._grabbing = asyncio.Lock()
        #: The zone this driver last put the phone in, with its time: None until it has.
        self._zone: str | None = None
        #: Since when each ready check that's down has been down, by its name, in ``time.monotonic`` seconds.
        self._down_since: dict[str, float] = {}
        #: The system_server processes this driver has seen, by pid: more than one is a restart.
        self._servers: set[str] = set()
        #: Whether this driver has seen Android booted: once it has, a framework that's down is restarting.
        self._was_booted = False

    def make_backend(self) -> AndroidBackend:
        """The backend this driver's calls go through: the emulator's gRPC API."""
        return GrpcBackend()

    async def _screenshot(self, width: int = 0, height: int = 0, png: bool = False) -> Shot:
        """A frame at ``width`` x ``height``, or at the screen's size when they are 0, of a screen that's on and
        turned as the driver last saw it; raw unless ``png``, so ``NoNewFrame`` when nothing has been drawn since the
        last."""
        shot = await self.backend.screenshot(width, height, png)
        if not shot.width:
            raise DeviceUnavailable("the screen is off")
        if self._screen is not None and shot.turns != self._turns:
            # Turned by something other than this driver: the screen is read afresh on the next call, and the last
            # frame, the screen as it was turned, is never shown for it (a half turn keeps its size).
            self._screen, self._last = None, None
            raise DeviceUnavailable("the phone was turned while its screen was being read: read it again")
        return shot

    async def _screen_size(self) -> tuple[int, int]:
        """The screen's size as the phone is turned now."""
        if self._screen is None:
            shot = await self._screenshot(png=True)
            self._screen, self._turns = (shot.width, shot.height), shot.turns
        return self._screen

    def _scale(self, screen: tuple[int, int]) -> float:
        """Frame pixels a screen pixel: ``frame_width`` across the screen's shorter side, however the phone is
        turned."""
        side = min(screen)
        return min(self.settings.frame_width, side) / side

    def _frame_size(self, screen: tuple[int, int]) -> tuple[int, int]:
        """The capture's size as the base class checks it: the screen's at ``_scale``."""
        scale = self._scale(screen)
        return round(screen[0] * scale), round(screen[1] * scale)

    def _sending(self) -> None:
        """Note that an input is about to go to the device."""
        self._input_us = time.time_ns() // 1000

    async def _touch(self, x: float, y: float, pressure: int) -> None:
        """The finger at (x, y) on the screen as it's turned, which the emulator takes in portrait's pixels."""
        x, y = to_panel(x, y, await self._screen_size(), self._turns)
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
        return Display(screen[0], screen[1], self._scale(screen), self._turns)

    @set_display
    async def turn(self, width, height, scale) -> Display:
        """Turn the phone to portrait or landscape, its two sizes: frames turn with it, and Android turns its UI when
        auto-rotate is on (as it is by default) and the app in front allows it."""
        screen = await self._screen_size()
        upright = (min(screen), max(screen))
        if (width, height) not in (upright, upright[::-1]):
            raise Unsupported(f"this phone's screen is {upright[0]}×{upright[1]}: it turns to that or "
                              f"{upright[1]}×{upright[0]}")
        if not math.isclose(scale, self._scale(screen)):
            raise Unsupported(f"a phone's frames are at scale {self._scale(screen):.3g}, set by its frame_width setting")
        if (width, height) != screen:
            await self.backend.turn(0 if width < height else 1)
            deadline = time.monotonic() + TURN_WAIT_S
            while True:
                self._screen, self._last = None, None
                if await self._screen_size() == (width, height):
                    break
                if time.monotonic() >= deadline:
                    raise DeliveryFailed(f"the phone didn't turn to {width}×{height} within {TURN_WAIT_S:.0f} s")
                await asyncio.sleep(TURN_POLL_S)
        await self._screen_size()
        return Display(width, height, self._scale((width, height)), self._turns)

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
        """The emulator's gRPC API and adb answering, Android booted with its framework up, the helper keyboard
        selected and the clock set. One down for ``DOWN_FOR_GOOD_S`` has failed for good, as has a framework that's
        stopped or that crash-loops."""
        try:
            status = await self.backend.status()
            checks = [self._lasting("grpc", True, f"emulator {status.version}")]
        except DeviceUnavailable as e:
            status, checks = None, [self._lasting("grpc", False, e.message)]
        if status is not None:
            major = (self.platform.version or "").split(".")[0]
            older = major.isdigit() and int(major) < self.KEYBOARD_REQUIRED_FROM
            keyboard = status.hardware.get("hw.keyboard", "true") not in ("false", "no") or older
            checks.append(ReadyCheck("keyboard", keyboard, "hw.keyboard" if keyboard else
                                     "the AVD has hw.keyboard = no, so the emulator drops typed letters",
                                     final=not keyboard))
        try:
            code, out = await self._adb_shell(STATE)
        except ComputerError as e:
            code, out = 1, e.message
        if code:
            return [*checks, self._lasting("adb", False, f"adb shell failed: {out.splitlines()[-1] if out else code}")]
        checks.append(self._lasting("adb", True, "answering"))
        state = dict(line.partition("=")[::2] for line in out.splitlines())
        booted = self._booted(state)
        checks.append(booted)
        if not booted.ok:
            return [*checks, ReadyCheck("ime", False, "waiting for Android to boot"),
                    ReadyCheck("clock", False, "waiting for Android to boot")]
        ime = state.get("ime", "")
        checks.append(ReadyCheck("ime", ime == HELPER_IME, "the helper keyboard" if ime == HELPER_IME else
                                 f"the selected keyboard is {ime or 'none'}, not the helper keyboard ({HELPER_IME})"))
        return [*checks, await self._clock()]

    def _booted(self, state: dict[str, str]) -> ReadyCheck:
        """Android booted with system_server running; failed for good when its framework is stopped, or when
        system_server has restarted more than ``SERVER_RESTARTS`` times."""
        if state.get("zygote") == "stopped":
            return self._lasting("booted", False, "the Android framework is stopped", final=True)
        if server := state.get("server", "").strip():
            self._servers.add(server)
        if (restarts := len(self._servers) - 1) > SERVER_RESTARTS:
            return self._lasting("booted", False, f"the Android framework is crash-looping: system_server has "
                                                  f"restarted {restarts} times", final=True)
        if state.get("boot") == "1" and server:
            self._was_booted = True
            return self._lasting("booted", True, "booted")
        return self._lasting("booted", False, "the Android framework is restarting" if self._was_booted else
                             "Android is still booting")

    def _lasting(self, name: str, ok: bool, detail: str, final: bool = False) -> ReadyCheck:
        """The check ``name``, failed for good when it's been down for ``DOWN_FOR_GOOD_S``, as it has been since it
        last passed."""
        if ok:
            self._down_since.pop(name, None)
            return ReadyCheck(name, True, detail)
        down_s = time.monotonic() - self._down_since.setdefault(name, time.monotonic())
        if down_s >= DOWN_FOR_GOOD_S:
            return ReadyCheck(name, False, f"{detail}, for {down_s:.0f} s", final=True)
        return ReadyCheck(name, False, detail, final=final)

    async def _clock(self) -> ReadyCheck:
        """The phone in the computer's zone (``TIMEZONE_ENV``, else UTC) and on this machine's time, set as root once
        it has booted, which a snapshot loaded at the time it was saved; once for each driver, which a reset starts
        afresh. Its automatic zone and time are off, since the emulator's modem would hand it this machine's zone; and
        the zone is read back, since Android puts a zone it doesn't know in GMT and says nothing."""
        zone = os.environ.get(TIMEZONE_ENV) or "UTC"
        if self._zone != zone:
            quoted = shlex.quote(zone)
            line = ("settings put global auto_time 0 && settings put global auto_time_zone 0 && "
                    f"cmd alarm set-timezone {quoted} && cmd alarm set-time {time.time_ns() // NS_PER_MS} && "
                    f'{{ [ "$(getprop persist.sys.timezone)" = {quoted} ] || '
                    f"{{ echo Android has no zone {quoted}; exit 1; }}; }}")
            code, out = await self._adb_shell(f"su 0 sh -c {shlex.quote(line)}")
            if code:
                said = out.splitlines()[-1] if out else f"exit {code}"
                return ReadyCheck("clock", False, f"setting the phone's zone and time failed: {said}",
                                  final=said.startswith("Android has no zone"))
            self._zone = zone
        return ReadyCheck("clock", True, zone)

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
        # The helper keyboard types any text; the emulator's own key events carry printable ASCII only.
        if len(text.encode()) > MAX_TEXT_BYTES:
            raise LimitExceeded(f"the phone's keyboard takes at most {MAX_TEXT_BYTES} bytes of text at once")
        self._sending()
        if not await self.keyboard.type(text, self.settings.tap_hold_ms, self.settings.type_delay_ms):
            # The helper says the same when no field had focus and when one lost it part way, so some of the text
            # may have arrived.
            raise DeliveryFailed("no text field has focus, or the field lost it while typing: look at the screen, "
                                 "then tap a field before typing again")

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

    @phone_button
    async def press_button(self, button) -> None:
        key = BUTTON_KEYS[button]
        try:
            await self._key(key, True)
            await asyncio.sleep(self.settings.tap_hold_ms / 1000)
        except BaseException:
            with contextlib.suppress(Exception):
                await self._key(key, False)
            raise
        await self._key(key, False)

    @phone_open
    async def open_target(self, target) -> None:
        # Only a package name or a quoted URL reaches the device's shell, which adb runs each command through.
        if PACKAGE.fullmatch(target):
            command = f"monkey -p {target} -c android.intent.category.LAUNCHER 1"
            refused = "No activities found"
        elif URL.fullmatch(target):
            command = f"am start -a android.intent.action.VIEW -d {shlex.quote(target)}"
            refused = "Error:"
        else:
            # The device's shell can't tell what an app's launcher icon says, so a label can't be matched to its app.
            apps = await self._launcher_apps()
            raise Unsupported(f"{target!r} is neither a package name (com.android.settings) nor a URL; open an app by "
                              "its package name" + (f". The phone's apps: {', '.join(apps)}" if apps else ""))
        self._sending()
        code, out = await self._adb_shell(command)
        # monkey prints its arguments before its verdict, which is its last line, as am's is.
        said = out.splitlines()[-1] if out else ""
        if refused in out:
            raise TargetUnavailable(f"nothing on the phone opens {target}: {said}")
        if code:
            raise DeliveryFailed(f"opening {target} failed: {said}")

    async def _launcher_apps(self) -> list[str]:
        """The package of every app with a launcher icon, or none when the device can't be asked."""
        try:
            code, out = await self._adb_shell(LAUNCHER_APPS)
        except (DeviceUnavailable, DeliveryFailed):
            return []
        return [] if code else sorted({line.strip().split("/")[0] for line in out.splitlines()
                                       if PACKAGE.fullmatch(line.strip().split("/")[0]) and "/" in line})

    @tool(annotations={"readOnlyHint": True, "openWorldHint": False})
    async def get_ui_tree(self, ctx: ToolContext) -> str:
        """The phone's screen as its elements, one a line, indented by nesting: class, text, description, resource
        id, states (clickable, editable, checked...), then its centre and bounds in the pixels of a full screenshot
        it takes with it and names, so tapping the centre with that frame_id taps it. Layout with nothing to say is
        left out."""
        await self._computer.ensure_ready()
        # Hold the input queue across both reads, so no input can change the screen between the tree and its frame.
        async with self._computer.queue.turn(self.settings.queue_wait_s):
            dump = await self._ui_dump()
            frame = await self._computer.capture(self.caller_identity(ctx))
        lines = ui_tree_lines(dump, frame.display.scale, screen=await self._screen_size(), turns=self._turns)
        said = "\n".join(lines) if lines else "nothing on the screen has text, a description or takes input"
        return (f"Points are in frame {frame.id}, a full screenshot ({frame.width}×{frame.height}): tap one with "
                f'frame_id={frame.id} and space="frame".\n{said}')

    async def _ui_dump(self) -> str:
        """uiautomator's XML of the screen; a dump it couldn't take is tried once more, since it fails while the
        screen is still changing."""
        # uiautomator exits 0 when it can't dump: what it says is the reason, and there's no file to cat.
        command = f"f={UI_DUMP_DIR}/agentenv-ui-$$.xml; uiautomator dump $f; cat $f 2>/dev/null; rm -f $f"
        said = ""
        for _ in range(2):
            code, out = await self._adb_shell(command)
            if (start := out.find("<?xml")) >= 0:
                return out[start:]
            said = out.splitlines()[-1] if out else f"exit {code}"
        raise DeliveryFailed(f"uiautomator couldn't read the screen: {said}")

    async def _adb_shell(self, command: str) -> tuple[int, str]:
        """``command`` run in the device's shell: its exit code, and its output and errors. Once sent, it's never sent
        again."""
        try:
            adb = await asyncio.create_subprocess_exec(adb_path(), "shell", command, stdout=asyncio.subprocess.PIPE,
                                                       stderr=asyncio.subprocess.STDOUT)
        except OSError as e:
            raise DeviceUnavailable(f"can't run adb: {type(e).__name__}: {e}") from None
        try:
            out, _ = await asyncio.wait_for(adb.communicate(), OPEN_TIMEOUT_S)
        except BaseException as e:
            # Timed out or cancelled: stop adb, so nothing it was asked finishes after the caller has moved on.
            with contextlib.suppress(ProcessLookupError):
                adb.kill()
            with contextlib.suppress(Exception):
                await adb.wait()
            if isinstance(e, asyncio.TimeoutError):
                raise DeliveryFailed(f"adb shell {command.split()[0]} didn't finish within {OPEN_TIMEOUT_S:.0f} s") \
                    from None
            raise
        return adb.returncode or 0, out.decode(errors="replace").strip()


class AndroidGrpcDriver(AndroidDriver):
    """The Android driver on the emulator's gRPC API: frames, touch and keys; text goes to the helper keyboard."""

    def make_backend(self) -> AndroidBackend:
        return GrpcBackend()
