"""AndroidDriver against a stand-in emulator: an in-process gRPC server that records the touches and keys it gets."""
from __future__ import annotations

import asyncio
import hashlib
import io
import re
import time
from importlib.resources import files

import pytest
import pytest_asyncio

grpc = pytest.importorskip("grpc")
PIL = pytest.importorskip("PIL.Image")

from google.protobuf import empty_pb2  # noqa: E402

from agentenv_protocol.computer._android import FRESH_WAIT_S, GRPC_ENV, GRPC_TOKEN_ENV, SETTLE_S, AndroidDriver  # noqa: E402
from agentenv_protocol.computer._emulator import emulator_controller_pb2 as pb  # noqa: E402
from agentenv_protocol.computer._emulator import emulator_controller_pb2_grpc as pb_grpc  # noqa: E402
from agentenv_protocol.computer._android import AndroidSettings  # noqa: E402
from agentenv_protocol.computer._android_backend import NoNewFrame  # noqa: E402
from agentenv_protocol.computer._android_grpc import GrpcBackend  # noqa: E402
from agentenv_protocol.computer.errors import DeliveryFailed, DeviceUnavailable, Unsupported  # noqa: E402
from agentenv_protocol.computer.frames import to_pil  # noqa: E402
from agentenv_protocol.computer.platform import Platform  # noqa: E402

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
        width, height = ((request.width, request.height) if request.width else SCREEN) if self.screen_on else (0, 0)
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

    async def sendKey(self, request, context):
        await self._authorized(context)
        if request.text:
            self.keys.append(("text", request.text))
        else:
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
async def test_a_rotated_screen_is_refused(emulator):
    emulator.rotation = pb.Rotation.LANDSCAPE
    with pytest.raises(Unsupported, match="portrait"):
        await driver().grab()


@pytest.mark.asyncio
async def test_ready_needs_the_device_booted(emulator):
    emulator.booted = False
    assert {c.name: c.ok for c in await driver().ready_checks()} == {"grpc": True, "booted": False, "keyboard": True}


@pytest.mark.asyncio
@pytest.mark.parametrize("version, ok", [("13", False), ("10", False), ("9", True), ("8.1.0", True), (None, False)])
async def test_an_avd_without_a_hardware_keyboard_fails_for_good_from_android_10(emulator, version, ok):
    emulator.keyboard = "false"
    d = AndroidDriver(AndroidSettings(), platform=Platform(os="android", version=version, arch="amd64", display="surfaceflinger"))
    [*_, check] = await d.ready_checks()
    assert (check.name, check.ok, check.final) == ("keyboard", ok, not ok)


@pytest.mark.asyncio
async def test_without_the_token_the_emulator_is_unavailable(emulator, monkeypatch):
    monkeypatch.delenv(GRPC_TOKEN_ENV)
    [check] = await driver().ready_checks()
    assert (check.name, check.ok) == ("grpc", False) and "UNAUTHENTICATED" in check.detail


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


@pytest.mark.asyncio
async def test_text_is_typed_in_chunks(emulator):
    text = "hello world\n" * 30
    await driver(type_delay_ms=0).type_in(text)
    assert all(kind == "text" and len(chunk) <= 256 for kind, chunk in emulator.keys)
    assert "".join(chunk for _, chunk in emulator.keys) == text


@pytest.mark.asyncio
async def test_text_the_emulator_would_drop_is_refused_before_anything_is_typed(emulator):
    with pytest.raises(Unsupported, match="printable ASCII"):
        await driver().type_in("café")
    assert emulator.keys == []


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
@pytest.mark.parametrize("send", ["touch", "key", "text"])
async def test_a_backend_reports_an_input_that_may_have_landed_as_not_delivered(emulator, backend, send):
    b = BACKENDS[backend]()
    emulator.failing = lambda rpc, request: True
    with pytest.raises(DeliveryFailed):
        await {"touch": lambda: b.touch(1, 1, 1), "key": lambda: b.key("a", True), "text": lambda: b.text("a")}[send]()
