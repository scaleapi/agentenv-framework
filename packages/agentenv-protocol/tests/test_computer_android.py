"""AndroidDriver against a stand-in emulator: an in-process gRPC server that records the touches and keys it gets."""
from __future__ import annotations

import hashlib
import re
from importlib.resources import files

import pytest
import pytest_asyncio

grpc = pytest.importorskip("grpc")

from google.protobuf import empty_pb2  # noqa: E402

from agentenv_protocol.computer._android import GRPC_ENV, GRPC_TOKEN_ENV, AndroidDriver  # noqa: E402
from agentenv_protocol.computer._emulator import emulator_controller_pb2 as pb  # noqa: E402
from agentenv_protocol.computer._emulator import emulator_controller_pb2_grpc as pb_grpc  # noqa: E402
from agentenv_protocol.computer.errors import DeviceUnavailable, Unsupported  # noqa: E402
from agentenv_protocol.computer.platform import Platform  # noqa: E402

ANDROID = Platform(os="android", version="13", arch="amd64", display="none")
SCREEN = (1080, 2400)
TOKEN = "test-token"


class FakeEmulator(pb_grpc.EmulatorControllerServicer):
    def __init__(self) -> None:
        self.booted = True
        self.touches: list[tuple[int, int, int]] = []
        self.keys: list[tuple[str, str]] = []
        #: Refuse every touch but a lift once this many have arrived, as an emulator that stalls mid-gesture.
        self.fail_after: int | None = None

    async def _authorized(self, context) -> None:
        if dict(context.invocation_metadata()).get("authorization") != f"Bearer {TOKEN}":
            await context.abort(grpc.StatusCode.UNAUTHENTICATED, "no token")

    async def getStatus(self, request, context):
        await self._authorized(context)
        return pb.EmulatorStatus(version="37.3.10", booted=self.booted)

    async def getScreenshot(self, request, context):
        await self._authorized(context)
        width, height = (request.width, request.height) if request.width else SCREEN
        fmt = pb.ImageFormat(format=request.format, width=width, height=height)
        return pb.Image(format=fmt, image=bytes([10, 20, 30]) * width * height)

    async def sendTouch(self, request, context):
        await self._authorized(context)
        lifting = all(t.pressure == 0 for t in request.touches)
        if self.fail_after is not None and len(self.touches) >= self.fail_after and not lifting:
            await context.abort(grpc.StatusCode.UNAVAILABLE, "stalled")
        self.touches += [(t.x, t.y, t.pressure) for t in request.touches]
        return empty_pb2.Empty()

    async def sendKey(self, request, context):
        await self._authorized(context)
        if request.text:
            self.keys.append(("text", request.text))
        else:
            self.keys.append(("down" if request.eventType == pb.KeyboardEvent.keydown else "up", request.key))
        return empty_pb2.Empty()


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


def driver() -> AndroidDriver:
    return AndroidDriver(platform=ANDROID)


@pytest.mark.asyncio
async def test_the_display_is_the_screen_and_a_capture_is_a_scaled_raw_frame(emulator):
    d = driver()
    display = await d.screen()
    assert (display.width, display.height, display.scale) == (1080, 2400, pytest.approx(2 / 3))
    image = await d.grab()
    assert (image.width, image.height, image.mode, image.data[:3]) == (720, 1600, "RGB", bytes([10, 20, 30]))


@pytest.mark.asyncio
async def test_ready_needs_the_device_booted(emulator):
    emulator.booted = False
    assert {c.name: c.ok for c in await driver().ready_checks()} == {"grpc": True, "booted": False}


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


@pytest.mark.asyncio
async def test_a_drag_that_fails_midway_still_lifts_the_finger(emulator):
    emulator.fail_after = 3
    with pytest.raises(DeviceUnavailable):
        await driver().drag_along([(100, 2000), (100, 400)], "left", 0, [])
    assert emulator.touches[-1] == (100, 400, 0)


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
async def test_text_is_typed_in_chunks(emulator):
    text = "hello world\n" * 30
    await driver().type_in(text)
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


def test_the_vendored_proto_is_the_one_its_record_names_with_its_license_beside_it():
    api = files("agentenv_protocol.computer._emulator")
    [(name, digest)] = re.findall(r"^\| `([^`]+)` \| `([0-9a-f]{64})` \|$", api.joinpath("VENDORED.md").read_text(), re.M)
    assert hashlib.sha256(api.joinpath(name).read_bytes()).hexdigest() == digest
    assert "Apache License" in api.joinpath("LICENSE").read_text()
