"""AndroidDriver against a stand-in emulator: an in-process gRPC server that records the touches and keys it gets."""
from __future__ import annotations

import asyncio
import hashlib
import os
import io
import re
import struct
import tempfile
import time
from importlib.resources import files
from types import SimpleNamespace

import pytest
import pytest_asyncio

grpc = pytest.importorskip("grpc")
PIL = pytest.importorskip("PIL.Image")

from google.protobuf import empty_pb2  # noqa: E402

from agentenv_protocol.computer._android import (  # noqa: E402
    FRESH_WAIT_S, GRPC_ENV, GRPC_TOKEN_ENV, HELPER_IME, SETTLE_S, TIMEZONE_ENV, AndroidDriver)
from agentenv_protocol.computer._emulator import emulator_controller_pb2 as pb  # noqa: E402
from agentenv_protocol.computer._emulator import emulator_controller_pb2_grpc as pb_grpc  # noqa: E402

from agentenv_protocol.computer import _android as android  # noqa: E402
from agentenv_protocol.computer._android import LAUNCHER_APPS, AndroidGrpcDriver, AndroidSettings, ui_tree_lines  # noqa: E402
from agentenv_protocol.computer._android_backend import NoNewFrame  # noqa: E402
from agentenv_protocol.computer._android_grpc import GrpcBackend  # noqa: E402
from agentenv_protocol.computer import _android_helper as android_helper  # noqa: E402
from agentenv_protocol.computer._android_helper import MAX_TEXT_BYTES  # noqa: E402
from agentenv_protocol.computer.errors import (  # noqa: E402
    DeliveryFailed, DeviceUnavailable, InputBusy, LimitExceeded, TargetUnavailable, Unsupported)  # noqa: E402
from agentenv_protocol.computer.frames import to_pil  # noqa: E402
from agentenv_protocol.computer.errors import StaleFrame  # noqa: E402
from agentenv_protocol.computer.operations import ReadyCheck  # noqa: E402
from agentenv_protocol.computer.platform import Platform  # noqa: E402
from agentenv_protocol.tool_context import ToolContext  # noqa: E402

ANDROID = Platform(os="android", version="13", arch="amd64", display="surfaceflinger")
SCREEN = (1080, 2400)
TOKEN = "test-token"
TOP, BOTTOM = (255, 0, 0), (0, 0, 255)


class FakeEmulator(pb_grpc.EmulatorControllerServicer):
    """A portrait screen, red on its top half and blue below."""

    def __init__(self) -> None:
        self.booted = True
        self.keyboard = "true"
        self.screen_on = True
        self.rotation = pb.Rotation.PORTRAIT
        #: Each z rotation setPhysicalModel was asked for, in degrees; the phone stays as it is while ``stuck``.
        self.turned: list[float] = []
        self.stuck = False
        #: Refuse raw screenshots as an emulator does when the screen hasn't changed.
        self.unchanged = False
        #: Send the next raw screenshot, then refuse the rest, as an emulator does once it has sent the newest.
        self.unchanged_after_next = False
        #: When the screen was last drawn, in Unix microseconds, as getScreenshot's timestampUs; 0 when unknown.
        self.drawn_us = 0
        #: Redraw the screen, its colours swapped, this long after a finger lifts; never when None.
        self.redraw_s: float | None = None
        self.swapped = False
        #: The format of each getScreenshot asked for.
        self.formats: list[int] = []
        #: Scale a screenshot a pixel shorter than asked, as keeping the aspect can.
        self.short = False
        self.touches: list[tuple[int, int, int]] = []
        self.touched_at: list[float] = []
        self.keys: list[tuple[str, str]] = []
        #: Which inputs reach the device but fail to answer: ``failing(rpc, request)``.
        self.failing = lambda rpc, request: False

    async def _authorized(self, context) -> None:
        if dict(context.invocation_metadata()).get("authorization") != f"Bearer {TOKEN}":
            await context.abort(grpc.StatusCode.UNAUTHENTICATED, "no token")

    async def _answered(self, rpc, request, context):
        if self.failing(rpc, request):
            await context.abort(grpc.StatusCode.UNAVAILABLE, "stalled")
        return empty_pb2.Empty()

    async def getStatus(self, request, context):
        await self._authorized(context)
        keyboard = pb.EntryList(entry=[pb.Entry(key="hw.keyboard", value=self.keyboard)])
        return pb.EmulatorStatus(version="37.3.10", booted=self.booted, hardwareConfig=keyboard)

    async def getScreenshot(self, request, context):
        await self._authorized(context)
        self.formats.append(request.format)
        screen = SCREEN[::-1] if self.rotation % 2 else SCREEN
        width, height = ((request.width, request.height) if request.width else screen) if self.screen_on else (0, 0)
        height -= self.short and request.width > 0
        fmt = pb.ImageFormat(format=request.format, width=width, height=height,
                             rotation=pb.Rotation(rotation=self.rotation))
        top, bottom = (BOTTOM, TOP) if self.swapped else (TOP, BOTTOM)
        rows = [bytes(top if y < height // 2 else bottom) * width for y in range(height)]
        if not width:
            return pb.Image(format=fmt)
        if request.format == pb.ImageFormat.PNG:
            png = io.BytesIO()
            PIL.frombytes("RGB", (width, height), b"".join(rows)).save(png, "PNG")
            return pb.Image(format=fmt, image=png.getvalue(), timestampUs=self.drawn_us)
        if self.unchanged:
            await context.abort(grpc.StatusCode.FAILED_PRECONDITION, "no new frame")
        self.unchanged = self.unchanged_after_next
        return pb.Image(format=fmt, image=b"".join(rows), timestampUs=self.drawn_us)

    def _redraw(self) -> None:
        self.swapped, self.unchanged, self.drawn_us = not self.swapped, False, time.time_ns() // 1000

    async def sendTouch(self, request, context):
        await self._authorized(context)
        self.touches += [(t.x, t.y, t.pressure) for t in request.touches]
        self.touched_at.append(time.monotonic())
        if self.redraw_s is not None and any(t.pressure == 0 for t in request.touches):
            asyncio.get_running_loop().call_later(self.redraw_s, self._redraw)
        return await self._answered("sendTouch", request, context)

    async def setPhysicalModel(self, request, context):
        await self._authorized(context)
        if request.target == pb.PhysicalModelValue.ROTATION:
            z = request.value.data[2]
            self.turned.append(z)
            if not self.stuck:
                self.rotation = round(z / 90) % 4
        return await self._answered("setPhysicalModel", request, context)

    async def sendKey(self, request, context):
        await self._authorized(context)
        self.keys.append(("down" if request.eventType == pb.KeyboardEvent.keydown else "up", request.key))
        return await self._answered("sendKey", request, context)


@pytest_asyncio.fixture
async def emulator(monkeypatch):
    fake = FakeEmulator()
    server = grpc.aio.server()
    pb_grpc.add_EmulatorControllerServicer_to_server(fake, server)
    port = server.add_insecure_port("127.0.0.1:0")
    await server.start()
    monkeypatch.setenv(GRPC_ENV, f"127.0.0.1:{port}")
    monkeypatch.setenv(GRPC_TOKEN_ENV, TOKEN)
    yield fake
    await server.stop(None)


def driver(**settings) -> AndroidDriver:
    return AndroidDriver(AndroidSettings(**settings), platform=ANDROID)


async def captured(d: AndroidDriver):
    """A capture, as the base class reads and size-checks it."""
    image = to_pil(await d.grab(), await d.screen()).convert("RGB")
    return image.size, image.getpixel((0, 0)), image.getpixel((0, image.height - 1))


@pytest.mark.asyncio
async def test_the_display_is_the_screen_and_a_capture_is_a_scaled_frame_the_right_way_up(emulator):
    d = driver()
    display = await d.screen()
    assert (display.width, display.height, display.scale) == (1080, 2400, pytest.approx(2 / 3))
    assert await captured(d) == ((720, 1600), TOP, BOTTOM)


@pytest.mark.asyncio
async def test_an_unchanged_screen_is_captured_as_png_once_then_the_frame_kept_is_returned(emulator):
    emulator.unchanged = True
    d = driver()
    first = await d.grab()
    assert first.mode == "png" and await captured(d) == ((720, 1600), TOP, BOTTOM)
    assert await d.grab() is first
    assert emulator.formats.count(pb.ImageFormat.PNG) == 2  # the display's size, then the first capture


@pytest.mark.asyncio
@pytest.mark.parametrize("before_redraw", ["an old frame", "no new frame"])
async def test_a_capture_after_a_tap_waits_for_the_frame_drawn_after_it(emulator, before_redraw):
    d = driver()
    emulator.drawn_us = time.time_ns() // 1000
    assert (await captured(d))[1] == TOP
    emulator.unchanged = before_redraw == "no new frame"
    emulator.redraw_s = 0.05
    await d.click_at(540, 1200, "left", 1, [])
    assert (await captured(d))[1:] == (BOTTOM, TOP)


@pytest.mark.asyncio
async def test_a_capture_keeps_a_newer_frame_drawn_before_the_tap_over_the_last_one_it_returned(emulator):
    d = driver()
    emulator.drawn_us = time.time_ns() // 1000
    assert (await captured(d))[1] == TOP
    emulator._redraw()
    await d.click_at(540, 1200, "left", 1, [])
    emulator.unchanged_after_next = True
    assert (await captured(d))[1:] == (BOTTOM, TOP)


@pytest.mark.asyncio
async def test_two_captures_after_a_tap_both_return_the_new_frame_the_device_sent_only_one_of_them(emulator):
    d = driver()
    emulator.drawn_us = time.time_ns() // 1000
    assert (await captured(d))[1] == TOP
    emulator.unchanged = emulator.unchanged_after_next = True
    emulator.redraw_s = 0.05
    await d.click_at(540, 1200, "left", 1, [])
    started = time.monotonic()
    frames = await asyncio.gather(d.grab(), d.grab())
    display = await d.screen()
    assert [to_pil(f, display).convert("RGB").getpixel((0, 0)) for f in frames] == [BOTTOM, BOTTOM]
    assert time.monotonic() - started < FRESH_WAIT_S


@pytest.mark.asyncio
async def test_a_capture_after_a_tap_the_screen_never_redraws_for_gives_up_and_returns_the_frame_it_has(emulator):
    d = driver()
    emulator.drawn_us = time.time_ns() // 1000
    await d.grab()
    await d.click_at(540, 1200, "left", 1, [])
    started = time.monotonic()
    assert (await captured(d))[1] == TOP
    assert FRESH_WAIT_S <= time.monotonic() - started < FRESH_WAIT_S + 0.5


@pytest.mark.asyncio
@pytest.mark.parametrize("frame_width, size", [(700, (700, 1556)), (1080, (1080, 2400)), (4096, (1080, 2400))])
async def test_a_capture_is_the_size_the_base_class_expects_even_when_the_emulator_scales_a_pixel_off(
        emulator, frame_width, size):
    emulator.short = True
    assert (await captured(driver(frame_width=frame_width)))[0] == size


@pytest.mark.asyncio
async def test_a_screen_that_is_off_is_unavailable_until_it_comes_on(emulator):
    d = driver()
    emulator.screen_on = False
    with pytest.raises(DeviceUnavailable, match="the screen is off"):
        await d.screen()
    emulator.screen_on = True
    assert (await d.screen()).width == 1080


@pytest.mark.asyncio
async def test_turning_the_phone_to_landscape_and_back_turns_its_frames_at_the_same_scale(emulator):
    d = driver()
    display = await d.turn(2400, 1080, 2 / 3)
    assert (display.width, display.height, display.scale) == (2400, 1080, pytest.approx(2 / 3))
    assert emulator.turned == [90]
    assert (await d.screen()).width == 2400 and (await captured(d))[0] == (1600, 720)
    assert (await d.turn(1080, 2400, 2 / 3)).width == 1080
    assert emulator.turned == [90, 0] and (await captured(d))[0] == (720, 1600)


@pytest.mark.asyncio
async def test_turning_the_phone_the_way_it_already_is_sends_nothing(emulator):
    assert (await driver().turn(1080, 2400, 2 / 3)).height == 2400
    assert emulator.turned == []


@pytest.mark.asyncio
@pytest.mark.parametrize("size, scale, refused", [
    ((1440, 3120), 2 / 3, "this phone's screen is 1080×2400"), ((1080, 2400), 1.0, "scale 0.667")])
async def test_a_size_the_phone_doesnt_have_or_another_scale_is_refused(emulator, size, scale, refused):
    with pytest.raises(Unsupported, match=re.escape(refused)):
        await driver().turn(*size, scale)
    assert emulator.turned == []


@pytest.mark.asyncio
async def test_a_phone_that_doesnt_turn_fails_the_turn(emulator, monkeypatch):
    monkeypatch.setattr(android, "TURN_WAIT_S", 0.3)
    emulator.stuck = True
    with pytest.raises(DeliveryFailed, match="didn't turn to 2400×1080"):
        await driver().turn(2400, 1080, 2 / 3)


@pytest.mark.asyncio
@pytest.mark.parametrize("rotation, corner", [
    (pb.Rotation.PORTRAIT, (0, 0)), (pb.Rotation.LANDSCAPE, (1079, 0)),
    (pb.Rotation.REVERSE_PORTRAIT, (1079, 2399)), (pb.Rotation.REVERSE_LANDSCAPE, (0, 2399))])
async def test_a_tap_on_a_turned_phone_lands_where_the_portrait_screen_has_that_point(emulator, rotation, corner):
    emulator.rotation = rotation
    await driver().click_at(0, 0, "left", 1, [])
    assert emulator.touches == [(*corner, 1), (*corner, 0)]


@pytest.mark.asyncio
async def test_a_phone_turned_by_something_else_is_read_afresh(emulator):
    d = driver()
    await d.screen()
    emulator.rotation = pb.Rotation.LANDSCAPE
    with pytest.raises(DeviceUnavailable, match="turned while"):
        await d.grab()
    assert (await d.screen()).width == 2400 and (await captured(d))[0] == (1600, 720)


@pytest.mark.asyncio
async def test_a_phone_turned_upside_down_by_something_else_never_shows_the_frame_from_before(emulator):
    d = driver()
    before = await d.grab()
    emulator.rotation = pb.Rotation.REVERSE_PORTRAIT  # the same size, so the old frame would still fit
    emulator.unchanged_after_next = True  # the turned screen is sent once, to the capture that finds the turn
    with pytest.raises(DeviceUnavailable, match="turned while"):
        await d.grab()
    assert await d.grab() is not before


@pytest.mark.asyncio
async def test_a_frame_from_before_a_half_turn_by_something_else_is_stale_for_a_tap(emulator):
    d = driver()
    frame = await d._computer.capture("agent")
    emulator.rotation = pb.Rotation.REVERSE_PORTRAIT
    with pytest.raises(DeviceUnavailable, match="turned while"):
        await d.grab()
    with pytest.raises(StaleFrame, match="2 quarter turns"):
        d._computer.frames.check_current(frame, await d._computer.display_now())


@pytest.fixture
def phone(tmp_path, monkeypatch):
    """A stand-in adb whose ``shell`` runs its line here, as the phone's shell would, on a phone whose state is files:
    ``getprop`` reads ``prop.<name>``, ``pidof system_server`` reads ``server``, ``settings`` gets and puts
    ``setting.<namespace>.<key>``, and ``su 0`` runs its command. ``cmd alarm`` logs what it's given and sets the zone
    as Android does, a zone it doesn't know (``Nowhere/Never``) put in GMT without a word; it fails while ``cmd.fails``
    exists. Every ``settings put`` is logged too. ``uiautomator dump`` writes ``ui.xml`` where it's told, after
    failing as many times as ``ui.fails`` says, and ``rm`` logs what it removes. adb fails, as for an offline device,
    while ``offline`` exists.
    Booted, with system_server running and the helper keyboard selected, until a test says otherwise."""
    bin_ = tmp_path / "phone"
    bin_.mkdir()
    scripts = {
        "adb": (f'#!/bin/sh\n[ -e {tmp_path}/offline ] && {{ echo "error: device offline" >&2; exit 1; }}\n'
                f'[ "$1" = shell ] || exit 99\nPATH={bin_}:$PATH exec sh -c "$2"\n'),
        "su": '#!/bin/sh\n[ "$1" = 0 ] || exit 98\nshift\nexec "$@"\n',
        "getprop": f'#!/bin/sh\ncat "{tmp_path}/prop.$1" 2>/dev/null\ntrue\n',
        "pidof": f'#!/bin/sh\ncat {tmp_path}/server 2>/dev/null\ntrue\n',
        "settings": (f'#!/bin/sh\ncase "$1" in\nget) cat "{tmp_path}/setting.$2.$3" 2>/dev/null || echo null;;\n'
                     f'put) echo "settings $*" >>{tmp_path}/phone.log; echo "$4" >"{tmp_path}/setting.$2.$3";;\n'
                     'esac\n'),
        "cmd": (f'#!/bin/sh\n[ -e {tmp_path}/cmd.fails ] && {{ echo "Error: closed"; exit 1; }}\n'
                f'echo "cmd $*" >>{tmp_path}/phone.log\n'
                f'[ "$2" = set-timezone ] && {{ [ "$3" = Nowhere/Never ] && echo GMT || echo "$3"; }} '
                f'>{tmp_path}/prop.persist.sys.timezone\nexit 0\n'),
        "uiautomator": (f'#!/bin/sh\n[ "$1" = dump ] || exit 99\n'
                        f'if [ -s {tmp_path}/ui.fails ]; then\n'
                        f'  n=$(cat {tmp_path}/ui.fails); echo $((n - 1)) >{tmp_path}/ui.fails\n'
                        f'  [ "$n" -gt 0 ] && {{ echo "ERROR: could not get idle state."; exit 0; }}\nfi\n'
                        f'cp {tmp_path}/ui.xml "$2" && echo "UI hierchary dumped to: $2"\n'),
        "rm": f'#!/bin/sh\necho "rm $*" >>{tmp_path}/phone.log\nexec /bin/rm "$@"\n'}
    for name, text in scripts.items():
        (bin_ / name).write_text(text)
        (bin_ / name).chmod(0o755)
    monkeypatch.setenv("AGENTENV_ADB", str(bin_ / "adb"))
    monkeypatch.delenv(TIMEZONE_ENV, raising=False)

    def set_(name: str, value: str | None) -> None:
        path = tmp_path / name
        if value is None:
            path.unlink(missing_ok=True)
        else:
            path.write_text(value + "\n")
    phone = SimpleNamespace(set=set_, log=lambda: (tmp_path / "phone.log").read_text().splitlines()
                            if (tmp_path / "phone.log").exists() else [])
    set_("prop.sys.boot_completed", "1")
    set_("prop.init.svc.zygote", "running")
    set_("server", "100")
    set_("setting.secure.default_input_method", HELPER_IME)
    return phone


def checked(checks) -> dict[str, ReadyCheck]:
    return {check.name: check for check in checks}


@pytest.mark.asyncio
async def test_a_booted_phone_with_the_helper_keyboard_selected_is_ready(emulator, phone):
    checks = checked(await driver().ready_checks())
    assert {name: check.ok for name, check in checks.items()} == {
        "grpc": True, "keyboard": True, "adb": True, "booted": True, "ime": True, "clock": True}


@pytest.mark.asyncio
async def test_until_android_has_booted_neither_the_keyboard_nor_the_clock_is_looked_at(emulator, phone):
    phone.set("prop.sys.boot_completed", None)
    checks = checked(await driver().ready_checks())
    assert (checks["booted"].ok, checks["booted"].final, checks["booted"].detail) == (
        False, False, "Android is still booting")
    assert not checks["ime"].ok and not checks["clock"].ok and phone.log() == []


@pytest.mark.asyncio
async def test_another_keyboard_selected_isnt_ready(emulator, phone):
    phone.set("setting.secure.default_input_method", "com.android.inputmethod.latin/.LatinIME")
    check = checked(await driver().ready_checks())["ime"]
    assert (check.ok, check.final) == (False, False) and "com.android.inputmethod.latin/.LatinIME" in check.detail


@pytest.mark.asyncio
async def test_a_stopped_framework_has_failed_for_good_at_once(emulator, phone):
    d = driver()
    assert checked(await d.ready_checks())["booted"].ok

    phone.set("prop.init.svc.zygote", "stopped")
    phone.set("server", None)
    check = checked(await d.ready_checks())["booted"]
    assert (check.ok, check.final, check.detail) == (False, True, "the Android framework is stopped")


@pytest.mark.asyncio
async def test_a_framework_that_restarts_comes_back_and_one_that_crash_loops_has_failed_for_good(emulator, phone):
    d = driver()
    for pid in ("100", "", "200"):
        phone.set("server", pid)
        check = checked(await d.ready_checks())["booted"]
        assert check.ok == bool(pid) and not check.final
    for pid in ("300", "400", "500"):
        phone.set("server", pid)
        check = checked(await d.ready_checks())["booted"]
    assert (check.ok, check.final, check.detail) == (
        False, True, "the Android framework is crash-looping: system_server has restarted 4 times")


@pytest.mark.asyncio
@pytest.mark.parametrize("down, name", [("offline", "adb"), ("no token", "grpc"), ("server", "booted")])
async def test_a_check_down_for_a_minute_has_failed_for_good(emulator, phone, monkeypatch, down, name):
    now = [1000.0]
    monkeypatch.setattr(time, "monotonic", lambda: now[0])
    if down == "offline":
        phone.set("offline", "")
    elif down == "no token":
        monkeypatch.delenv(GRPC_TOKEN_ENV)
    else:
        phone.set("server", None)
    d = driver()

    assert not checked(await d.ready_checks())[name].final
    now[0] += 59
    assert not checked(await d.ready_checks())[name].final
    now[0] += 1
    check = checked(await d.ready_checks())[name]
    assert (check.ok, check.final) == (False, True) and check.detail.endswith("for 60 s")


@pytest.mark.asyncio
async def test_a_check_that_comes_back_starts_its_minute_afresh(emulator, phone, monkeypatch):
    now = [1000.0]
    monkeypatch.setattr(time, "monotonic", lambda: now[0])
    d = driver()
    phone.set("offline", "")
    await d.ready_checks()
    now[0] += 50
    phone.set("offline", None)
    assert checked(await d.ready_checks())["adb"].ok
    phone.set("offline", "")
    now[0] += 50
    assert not checked(await d.ready_checks())["adb"].final


@pytest.mark.asyncio
@pytest.mark.parametrize("version, ok", [("13", False), ("10", False), ("9", True), ("8.1.0", True), (None, False)])
async def test_an_avd_without_a_hardware_keyboard_fails_for_good_from_android_10(emulator, phone, version, ok):
    emulator.keyboard = "false"
    d = AndroidDriver(AndroidSettings(), platform=Platform(os="android", version=version, arch="amd64", display="surfaceflinger"))
    check = checked(await d.ready_checks())["keyboard"]
    assert (check.ok, check.final) == (ok, not ok)


@pytest.mark.asyncio
async def test_once_booted_the_phone_is_put_in_the_computers_zone_and_on_this_machines_time_as_root_once(
        emulator, phone, monkeypatch):
    monkeypatch.setenv(TIMEZONE_ENV, "America/Chicago")
    d = driver()
    before = time.time_ns() // 1_000_000

    check = checked(await d.ready_checks())["clock"]
    await d.ready_checks()

    assert (check.ok, check.detail) == (True, "America/Chicago")
    *told, sent = phone.log()
    assert told == ["settings put global auto_time 0", "settings put global auto_time_zone 0",
                    "cmd alarm set-timezone America/Chicago"]
    assert before <= int(sent.removeprefix("cmd alarm set-time ")) <= time.time_ns() // 1_000_000


@pytest.mark.asyncio
async def test_without_a_zone_given_the_phone_is_put_in_utc(emulator, phone):
    assert checked(await driver().ready_checks())["clock"].detail == "UTC"
    assert "cmd alarm set-timezone UTC" in phone.log()


@pytest.mark.asyncio
async def test_a_zone_android_doesnt_know_fails_the_clock_for_good(emulator, phone, monkeypatch):
    monkeypatch.setenv(TIMEZONE_ENV, "Nowhere/Never")
    check = checked(await driver().ready_checks())["clock"]
    assert (check.ok, check.final, check.detail) == (
        False, True, "setting the phone's zone and time failed: Android has no zone Nowhere/Never")


@pytest.mark.asyncio
async def test_a_clock_the_phone_fails_to_set_isnt_ready_and_is_tried_again(emulator, phone):
    d = driver()
    phone.set("cmd.fails", "")
    check = checked(await d.ready_checks())["clock"]
    assert (check.ok, check.final, check.detail) == (
        False, False, "setting the phone's zone and time failed: Error: closed")

    phone.set("cmd.fails", None)
    assert checked(await d.ready_checks())["clock"].ok and "cmd alarm set-timezone UTC" in phone.log()


#: A screen as uiautomator dumps it: a layout holding a search box (text, an id, clickable) that holds an empty
#: field, a bare layout holding an icon with only a description, and a switch that's checkable and checked.
UI_XML = """<?xml version='1.0' encoding='UTF-8' standalone='yes' ?><hierarchy rotation="0">
<node class="android.widget.FrameLayout" text="" content-desc="" resource-id="" bounds="[0,0][1080,2400]">
<node class="android.widget.TextView" text="Search settings" resource-id="com.android.settings:id/search" content-desc=""
 clickable="true" bounds="[42,200][1038,340]">
<node class="android.widget.EditText" text="" resource-id="" content-desc="" focused="true" bounds="[0,400][1080,520]"/>
</node>
<node class="android.widget.LinearLayout" text="" resource-id="" content-desc="" bounds="[0,600][1080,900]">
<node class="android.widget.ImageView" text="" resource-id="" content-desc="Wi-Fi &amp; more" bounds="[60,660][180,780]"/>
</node>
<node class="android.widget.Switch" text="" resource-id="" content-desc="" checkable="true" checked="true"
 bounds="[900,1000][1020,1080]"/>
</node></hierarchy>"""


def test_the_ui_tree_lists_what_says_something_or_takes_input_indented_in_the_frames_pixels():
    assert ui_tree_lines(UI_XML, 2 / 3) == [
        'TextView "Search settings" id=com.android.settings:id/search clickable at (360, 180) [28,133][692,227]',
        "  EditText editable focused at (360, 307) [0,267][720,347]",
        'ImageView desc="Wi-Fi & more" at (80, 480) [40,440][120,520]',
        "Switch checkable checked at (640, 693) [600,667][680,720]"]


@pytest.mark.parametrize("limits, kept", [({"limit": 2}, 2), ({"chars": 170}, 2)])
def test_a_ui_tree_past_its_lines_or_characters_counts_the_rest(limits, kept):
    lines = ui_tree_lines(UI_XML, 1, **limits)
    assert lines[kept:] == [f"... and {4 - kept} more elements"] and len(lines) == kept + 1


def test_an_elements_long_or_multiline_text_is_cut_to_one_line():
    text = "line one\nline two " + "x" * 500  # its newline shows as two characters
    dump = UI_XML.replace('text="Search settings"', f'text="{text.replace(chr(10), "&#10;")}"')
    [first] = [line for line in ui_tree_lines(dump, 1) if line.startswith("TextView")]
    shown = "line one\\nline two " + "x" * (android.UI_TEXT_CHARS - 19)
    assert first.startswith(f'TextView "{shown}… ({len(text) + 1 - android.UI_TEXT_CHARS} more chars)" id=')


@pytest.mark.parametrize("rotation, turns", [(0, 1), (0, 2), (0, 3), (1, 3), (1, 1), (3, 3)])
def test_a_ui_tree_point_on_a_turned_screen_taps_its_element_whichever_way_the_app_is_drawn(rotation, turns):
    """The app may stay upright (rotation 0) while the phone, and so the frame, is turned: a listed point, which a tap
    takes back to the panel, lands on the element's centre there."""
    natural = (1080, 2400)
    screen = natural if turns % 2 == 0 else natural[::-1]
    display = natural if rotation % 2 == 0 else natural[::-1]
    dump = UI_XML.replace('rotation="0"', f'rotation="{rotation}"')
    # Search settings, drawn where the display at ``rotation`` puts it.
    corners = [android.to_panel(x, y, display, rotation) for x, y in ((42, 200), (1037, 339))]
    [line] = [line for line in ui_tree_lines(dump, 1, screen=screen, turns=turns) if "Search settings" in line]
    x, y = map(int, re.search(r"at \((\d+), (\d+)\)", line).groups())
    px, py = android.to_panel(x, y, screen, turns)
    assert min(c[0] for c in corners) <= px <= max(c[0] for c in corners)
    assert min(c[1] for c in corners) <= py <= max(c[1] for c in corners)
    if rotation == turns:
        assert line.endswith("at (540, 270) [42,200][1038,340]")


def test_a_dump_that_isnt_xml_fails():
    with pytest.raises(DeliveryFailed, match="isn't XML"):
        ui_tree_lines("<?xml version='1.0'?><hierarchy><node", 1)


@pytest.mark.asyncio
async def test_get_ui_tree_dumps_the_screen_on_the_phone_and_leaves_no_file(emulator, phone, tmp_path, monkeypatch):
    (tmp_path / "ui.xml").write_text(UI_XML)
    (tmp_path / "scratch").mkdir()
    monkeypatch.setattr(android, "UI_DUMP_DIR", str(tmp_path / "scratch"))
    d = driver()
    tree = (await d.get_ui_tree(ToolContext())).splitlines()
    frame = d._computer.frames.latest(d.caller_identity(ToolContext()))
    assert tree[0] == (f"Points are in frame {frame.id}, a full screenshot (720×1600): tap one with "
                       f'frame_id={frame.id} and space="frame".')
    assert frame.parent_id is None and tree[1].endswith("clickable at (360, 180) [28,133][692,227]")
    assert [line for line in phone.log() if line.startswith("rm ")] and list((tmp_path / "scratch").iterdir()) == []


@pytest.mark.asyncio
async def test_get_ui_tree_waits_its_turn_behind_input_so_none_lands_between_the_tree_and_its_frame(
        emulator, phone, tmp_path):
    (tmp_path / "ui.xml").write_text(UI_XML)
    d = driver(queue_wait_s=0.2)
    await d._computer.ensure_ready()
    async with d._computer.queue.turn(1):
        with pytest.raises(InputBusy):
            await d.get_ui_tree(ToolContext())
    # Each dump removes its file, so none was taken.
    assert not [line for line in phone.log() if line.startswith("rm ")]


@pytest.mark.asyncio
async def test_a_dump_uiautomator_fails_once_is_tried_again_and_one_it_fails_twice_fails(
        emulator, phone, tmp_path, monkeypatch):
    monkeypatch.setattr(android, "UI_DUMP_DIR", str(tmp_path))
    (tmp_path / "ui.xml").write_text(UI_XML)
    (tmp_path / "ui.fails").write_text("1")
    assert "Search settings" in await driver().get_ui_tree(ToolContext())

    (tmp_path / "ui.fails").write_text("2")
    with pytest.raises(DeliveryFailed, match="couldn't read the screen: ERROR: could not get idle state"):
        await driver().get_ui_tree(ToolContext())


@pytest.mark.parametrize("said, screen", [
    ("Physical size: 1440x3120\n", (1440, 3120)),
    ("Physical size: 1080x2400\nOverride size: 720x1600\n", (720, 1600)),
    ("Physical size: 2400x1080\n", (1080, 2400)),
    ("cmd: Can't find service: window\n", None)])
def test_the_devices_screen_is_its_override_size_else_its_physical_one_in_portrait(adb, said, screen):
    (adb / "adb.out").write_text(said)
    assert android.device_screen() == screen


@pytest.mark.asyncio
async def test_a_driver_reading_the_device_turns_between_that_devices_own_two_sizes(emulator, monkeypatch):
    monkeypatch.setattr(android, "device_platform", lambda: ANDROID)
    monkeypatch.setattr(android, "device_screen", lambda: (1440, 3120))
    assert AndroidDriver(AndroidSettings()).display_modes == ((1440, 3120), (3120, 1440))
    assert driver().display_modes == ((1080, 2400), (2400, 1080))


def test_the_ui_tree_is_a_tool_of_the_drivers_own():
    assert "get_ui_tree" in {tool.name for tool in AndroidGrpcDriver.declaration(ANDROID).capabilities.tools}


@pytest.mark.asyncio
async def test_without_the_token_the_emulator_is_unavailable(emulator, phone, monkeypatch):
    monkeypatch.delenv(GRPC_TOKEN_ENV)
    check = checked(await driver().ready_checks())["grpc"]
    assert not check.ok and "UNAUTHENTICATED" in check.detail


@pytest.mark.asyncio
@pytest.mark.parametrize("count", [1, 2])
async def test_a_tap_is_a_finger_down_and_up_per_count(emulator, count):
    await driver().click_at(540, 1200, "left", count, [])
    assert emulator.touches == [(540, 1200, 1), (540, 1200, 0)] * count


@pytest.mark.asyncio
async def test_a_drag_presses_slides_in_small_steps_and_lifts(emulator):
    await driver().drag_along([(100, 2000), (100, 400)], "left", 0, [])
    *pressed, lifted = emulator.touches
    assert pressed[0] == (100, 2000, 1) and pressed[-1] == (100, 400, 1) and len(pressed) > 10
    assert all(p == 1 for _, _, p in pressed) and lifted == (100, 400, 0)
    assert emulator.touched_at[-1] - emulator.touched_at[-2] >= SETTLE_S, "a finger lifted as it moves flings"


@pytest.mark.asyncio
async def test_a_drag_that_stays_put_is_a_long_press_held_for_its_duration(emulator):
    await driver().drag_along([(540, 1200), (540, 1200)], "left", 600, [])
    assert {(x, y) for x, y, _ in emulator.touches} == {(540, 1200)}
    assert emulator.touches[0][2] == 1 and emulator.touches[-1][2] == 0
    assert emulator.touched_at[-1] - emulator.touched_at[0] >= 0.6, "Android takes a press under 500 ms for a tap"


@pytest.mark.asyncio
@pytest.mark.parametrize("fails_at", [1, 4])
async def test_a_failed_touch_may_have_landed_and_the_finger_still_lifts(emulator, fails_at):
    emulator.failing = lambda rpc, t: t.touches[0].pressure == 1 and len(emulator.touches) == fails_at
    with pytest.raises(DeliveryFailed):
        await driver().drag_along([(100, 2000), (100, 400)], "left", 0, [])
    assert emulator.touches[-1][2] == 0 and emulator.touches[-1] == emulator.touches[-2][:2] + (0,)


@pytest.mark.asyncio
async def test_a_finger_a_failed_lift_left_down_is_lifted_before_the_next_tap(emulator):
    d = driver()
    emulator.failing = lambda rpc, t: True
    with pytest.raises(DeliveryFailed):
        await d.click_at(100, 100, "left", 1, [])
    emulator.failing = lambda rpc, t: False
    emulator.touches.clear()
    await d.click_at(540, 1200, "left", 1, [])
    assert emulator.touches == [(100, 100, 0), (540, 1200, 1), (540, 1200, 0)]


@pytest.mark.asyncio
@pytest.mark.parametrize("direction, amount, end", [
    ("down", 2, (540, 800)),
    ("up", 1, (540, 1400)),
    ("right", 1, (340, 1200)),
    ("left", 1, (740, 1200)),
    ("down", 100, (540, 0)),
    ("left", 100, (1079, 1200)),
])
async def test_a_scroll_is_a_swipe_the_other_way_kept_on_the_screen(emulator, direction, amount, end):
    await driver().scroll_at(540, 1200, direction, amount, [])
    assert (emulator.touches[0], emulator.touches[-1]) == ((540, 1200, 1), (*end, 0))


@pytest.mark.asyncio
async def test_a_scroll_with_no_room_on_the_screen_touches_nothing(emulator):
    effect = await driver().scroll_at(540, 0, "down", 1, [])
    assert emulator.touches == [] and "no room" in effect.detail


class FakeHelper:
    """The helper keyboard's socket, as the forward reaches it: reads a request, records it, answers."""

    def __init__(self, path: str) -> None:
        self.path = path
        self.focused = True
        self.requests: list[tuple[int, int, str]] = []
        #: How long it takes to type, before it answers.
        self.typing_s = 0.0

    async def answer(self, reader, writer) -> None:
        hold, delay, length = struct.unpack(">iii", await reader.readexactly(12))
        self.requests.append((hold, delay, (await reader.readexactly(length)).decode()))
        await asyncio.sleep(self.typing_s)
        writer.write(struct.pack(">i", 0 if self.focused else 1))
        await writer.drain()
        writer.close()


@pytest_asyncio.fixture
async def helper():
    fake = FakeHelper(os.path.join(tempfile.mkdtemp(), "h.sock"))
    server = await asyncio.start_unix_server(fake.answer, fake.path)
    yield fake
    server.close()


def typing(helper: FakeHelper, **settings) -> AndroidDriver:
    """A driver whose helper keyboard is already forwarded, to ``helper``."""
    d = driver(**settings)
    d.keyboard._path = helper.path
    return d


@pytest.mark.asyncio
async def test_text_goes_to_the_helper_keyboard_whole_with_the_tap_hold_and_type_delay(emulator, helper):
    text = "café 日本 👋\nnext line\t" * 50
    await typing(helper, tap_hold_ms=30, type_delay_ms=5).type_in(text)
    assert helper.requests == [(30, 5, text)] and emulator.keys == []


@pytest.mark.asyncio
async def test_text_the_helper_found_no_focused_field_for_may_have_arrived_in_part(emulator, helper):
    helper.focused = False
    with pytest.raises(DeliveryFailed, match="no text field has focus, or the field lost it") as failed:
        await typing(helper).type_in("hi")
    assert failed.value.applied == "unknown"


@pytest.mark.asyncio
async def test_capitals_are_given_time_for_the_shift_the_helper_holds_with_each(emulator, helper, monkeypatch):
    monkeypatch.setattr(android_helper, "ANSWER_SLACK_S", 0.0)
    helper.typing_s = 2 * (2 * 0.1)  # Shift and the letter, each held 100 ms
    await typing(helper, tap_hold_ms=100, type_delay_ms=0).type_in("AB")
    assert helper.requests == [(100, 0, "AB")]


@pytest.mark.asyncio
async def test_a_forward_nothing_answers_on_is_removed_with_its_folder_and_set_up_again_next_time(emulator, tmp_path,
                                                                                                 monkeypatch):
    log = tmp_path / "adb.log"
    adb = tmp_path / "adb"
    adb.write_text(f'#!/bin/sh\necho "$@" >> {log}\n')  # forwards, but nothing listens: as after adb restarted
    adb.chmod(0o755)
    monkeypatch.setenv("AGENTENV_ADB", str(adb))
    d = driver()
    for _ in range(2):
        with pytest.raises(DeviceUnavailable, match="can't reach the helper keyboard"):
            await d.type_in("hi")
    calls = log.read_text().splitlines()
    first, second = calls[0].split()[1], calls[2].split()[1]
    assert calls == [f"forward {first} localabstract:agentenv-helper", f"forward --remove {first}",
                     f"forward {second} localabstract:agentenv-helper", f"forward --remove {second}"]
    assert first != second and d.keyboard._path is None
    assert not any(os.path.exists(os.path.dirname(f.removeprefix("localfilesystem:"))) for f in (first, second))


@pytest.mark.asyncio
async def test_typing_cancelled_part_way_holds_its_caller_until_the_helper_has_stopped(emulator, helper):
    helper.typing_s = 0.3
    d = typing(helper)
    started = time.monotonic()
    task = asyncio.create_task(d.type_in("hi"))
    for _ in range(2):  # a second cancel, while it waits, releases it no sooner
        await asyncio.sleep(0.05)
        task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert time.monotonic() - started >= 0.3


@pytest.mark.asyncio
async def test_an_adb_shell_cancelled_part_way_is_stopped(emulator, tmp_path, monkeypatch):
    adb = tmp_path / "adb"
    adb.write_text(f'#!/bin/sh\necho $$ > {tmp_path}/adb.pid\nexec sleep 30\n')
    adb.chmod(0o755)
    monkeypatch.setenv("AGENTENV_ADB", str(adb))
    task = asyncio.create_task(driver().open_target("com.android.settings"))
    while not (tmp_path / "adb.pid").exists():
        await asyncio.sleep(0.01)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    with pytest.raises(ProcessLookupError):
        os.kill(int((tmp_path / "adb.pid").read_text()), 0)


@pytest.mark.asyncio
async def test_text_over_the_helpers_limit_is_refused_before_anything_is_sent(emulator, helper):
    with pytest.raises(LimitExceeded):
        await typing(helper).type_in("é" * (MAX_TEXT_BYTES // 2 + 1))
    assert helper.requests == []


@pytest.mark.asyncio
async def test_the_helper_keyboard_is_forwarded_from_a_unix_socket_never_a_tcp_port(emulator, tmp_path, monkeypatch):
    """An app in the phone reaches the host's loopback, so a TCP forward would let it type as adb's shell user."""
    log = tmp_path / "adb.log"
    adb = tmp_path / "adb"
    adb.write_text(f'#!/bin/sh\necho "$@" >> {log}\n')
    adb.chmod(0o755)
    monkeypatch.setenv("AGENTENV_ADB", str(adb))
    with pytest.raises(DeviceUnavailable):  # nothing listens on the socket the fake adb "forwarded"
        await driver().type_in("hi")
    args = log.read_text().splitlines()[0]
    assert re.fullmatch(r"forward localfilesystem:/\S+ localabstract:agentenv-helper", args)


@pytest.mark.asyncio
@pytest.mark.parametrize("adb_does", ["exec sleep 30", "echo no device >&2; exit 1"])
async def test_a_forward_that_fails_or_hangs_leaves_no_adb_running_and_no_folder_behind(emulator, tmp_path, monkeypatch,
                                                                                    adb_does):
    monkeypatch.setattr(android_helper, "FORWARD_TIMEOUT_S", 0.5)
    adb = tmp_path / "adb"
    adb.write_text(f'#!/bin/sh\necho "$$ $2" > {tmp_path}/adb.log\n{adb_does}\n')
    adb.chmod(0o755)
    monkeypatch.setenv("AGENTENV_ADB", str(adb))
    d = driver()
    with pytest.raises(DeviceUnavailable):
        await d.type_in("hi")
    pid, socket = (tmp_path / "adb.log").read_text().split()
    with pytest.raises(ProcessLookupError):
        os.kill(int(pid), 0)
    assert not os.path.exists(os.path.dirname(socket.removeprefix("localfilesystem:")))
    assert d.keyboard._path is None


@pytest.mark.asyncio
async def test_a_chord_presses_in_order_and_releases_in_reverse(emulator):
    await driver().press_keys(["Escape", "Tab"])
    assert emulator.keys == [("down", "Escape"), ("down", "Tab"), ("up", "Tab"), ("up", "Escape")]


@pytest.mark.asyncio
@pytest.mark.parametrize("fails", [("down", "Tab"), ("up", "Tab")])
async def test_every_key_a_chord_may_have_pressed_is_released_when_one_fails(emulator, fails):
    emulator.failing = lambda rpc, k: emulator.keys[-1] == fails
    with pytest.raises(DeliveryFailed):
        await driver().press_keys(["Escape", "Tab"])
    assert emulator.keys[-2:] == [("up", "Tab"), ("up", "Escape")]


def test_the_vendored_proto_is_the_one_its_record_names_with_its_license_beside_it():
    api = files("agentenv_protocol.computer._emulator")
    [(name, digest)] = re.findall(r"^\| `([^`]+)` \| `([0-9a-f]{64})` \|$", api.joinpath("VENDORED.md").read_text(), re.M)
    assert hashlib.sha256(api.joinpath(name).read_bytes()).hexdigest() == digest
    assert "Apache License" in api.joinpath("LICENSE").read_text()


@pytest.mark.asyncio
@pytest.mark.parametrize("button, key", [("back", "GoBack"), ("home", "GoHome"), ("recents", "AppSwitch"),
                                         ("power", "Power"), ("volume_down", "AudioVolumeDown")])
async def test_a_phone_button_is_its_system_key_pressed_and_released(emulator, button, key):
    await driver().press_button(button)
    assert emulator.keys == [("down", key), ("up", key)]


@pytest.mark.asyncio
async def test_a_phone_button_whose_press_fails_is_still_released(emulator):
    emulator.failing = lambda rpc, request: request.eventType == pb.KeyboardEvent.keydown
    with pytest.raises(DeliveryFailed):
        await driver().press_button("home")
    assert emulator.keys == [("down", "GoHome"), ("up", "GoHome")]


@pytest.mark.asyncio
async def test_a_phone_button_whose_release_fails_says_so(emulator):
    emulator.failing = lambda rpc, request: request.eventType == pb.KeyboardEvent.keyup
    with pytest.raises(DeliveryFailed):
        await driver().press_button("home")
    assert emulator.keys == [("down", "GoHome"), ("up", "GoHome")]


@pytest.fixture
def adb(tmp_path, monkeypatch):
    """A stand-in adb that logs its arguments, one call a line, prints ``adb.out`` and exits with ``adb.code``."""
    script = tmp_path / "adb"
    script.write_text(STAND_IN_ADB.format(dir=tmp_path))
    script.chmod(0o755)
    monkeypatch.setenv("AGENTENV_ADB", str(script))
    return tmp_path


STAND_IN_ADB = """#!/bin/sh
printf '%s\\n' "$*" >> {dir}/adb.log
cat {dir}/adb.out 2>/dev/null
exit $(cat {dir}/adb.code 2>/dev/null || echo 0)
"""


def adb_calls(adb) -> list[str]:
    log = adb / "adb.log"
    return log.read_text().splitlines() if log.exists() else []


#: A URL whose query a shell would run, were it not quoted.
SHELLY_URL = "https://example.com/a?b=1&c=" + "$" + "(id)"


@pytest.mark.asyncio
@pytest.mark.parametrize("target, command", [
    ("com.android.settings", "shell monkey -p com.android.settings -c android.intent.category.LAUNCHER 1"),
    (SHELLY_URL, f"shell am start -a android.intent.action.VIEW -d '{SHELLY_URL}'")])
async def test_an_app_opens_by_package_and_a_link_by_its_url_quoted_for_the_devices_shell(emulator, adb, target,
                                                                                          command):
    await driver().open_target(target)
    assert adb_calls(adb) == [command]


@pytest.mark.asyncio
@pytest.mark.parametrize("target", ["Settings", "com.x;id", "com.x\nid", "http://a b"])
async def test_anything_but_a_package_or_a_url_is_refused_with_the_apps_the_phone_has_and_never_sent(emulator, adb,
                                                                                                    target):
    (adb / "adb.out").write_text("priority=0 preferredOrder=0 match=0x108000 specificIndex=-1 isDefault=false\n"
                                 "com.android.settings/.Settings\ncom.android.chrome/com.google.Main\n"
                                 "com.android.settings/.Other\n")
    with pytest.raises(Unsupported, match=r"The phone's apps: com\.android\.chrome, com\.android\.settings$"):
        await driver().open_target(target)
    assert adb_calls(adb) == [f"shell {LAUNCHER_APPS}"]


@pytest.mark.asyncio
@pytest.mark.parametrize("target, out", [
    ("com.not.installed", "** No activities found to run, monkey aborted."),
    ("myapp://nowhere", "Error: Activity not started, unable to resolve Intent")])
async def test_an_app_or_link_nothing_on_the_phone_opens_is_unavailable(emulator, adb, target, out):
    (adb / "adb.out").write_text(out)
    (adb / "adb.code").write_text("1")
    with pytest.raises(TargetUnavailable, match="nothing on the phone opens"):
        await driver().open_target(target)


#: Every backend, each made to reach the fake device: what AndroidBackend promises, each must keep.
BACKENDS = {"grpc": GrpcBackend}


@pytest.mark.asyncio
@pytest.mark.parametrize("backend", BACKENDS)
async def test_a_backend_sends_raw_frames_stamped_when_drawn_and_says_when_none_is_new(emulator, backend):
    b = BACKENDS[backend]()
    emulator.drawn_us = 1_700_000_000_000_000
    shot = await b.screenshot(720, 1600)
    assert (shot.width, shot.height, shot.format, shot.taken_us) == (720, 1600, "rgb", emulator.drawn_us)
    emulator.unchanged = True
    with pytest.raises(NoNewFrame):
        await b.screenshot(720, 1600)
    assert (await b.screenshot(720, 1600, png=True)).format == "png"
    emulator.screen_on = False
    assert (await b.screenshot(png=True)).width == 0


@pytest.mark.asyncio
@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("send", ["touch", "key", "turn"])
async def test_a_backend_reports_an_input_that_may_have_landed_as_not_delivered(emulator, backend, send):
    b = BACKENDS[backend]()
    emulator.failing = lambda rpc, request: True
    with pytest.raises(DeliveryFailed):
        await {"touch": lambda: b.touch(1, 1, 1), "key": lambda: b.key("a", True), "turn": lambda: b.turn(1)}[send]()
