"""What an Android driver needs from the device, apart from how it gets it: frames, one finger and keys, and
the device's status. ``AndroidDriver`` keeps the rules (what a tap, a drag or a chord is, what it refuses); a backend
only carries each of these to the device, over the emulator's gRPC API or adb, and says what came back."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal, Protocol


@dataclass(frozen=True)
class Shot:
    """A screenshot as the device sent it: raw RGB rows, top down, or PNG; 0x0 when the screen is off."""

    width: int
    height: int
    format: Literal["rgb", "png"]
    data: bytes
    #: How far the phone is turned, in quarter turns counterclockwise from portrait: 1 is landscape. The frame is
    #: turned with it; a touch's point isn't (``AndroidBackend.touch``).
    turns: int = 0
    #: When the device drew it, in Unix microseconds on the host's clock; 0 when the backend can't tell.
    taken_us: int = 0


class NoNewFrame(Exception):
    """The device has drawn nothing since the last frame it sent, so it sent none."""


@dataclass(frozen=True)
class Status:
    """The device's state as far as being ready goes: who answers, whether Android finished booting, and its hardware
    config (``hw.keyboard`` and the like)."""

    version: str
    booted: bool
    hardware: dict[str, str] = field(default_factory=dict)


class AndroidBackend(Protocol):
    """How a driver reaches the device. A call that fails raises ``DeviceUnavailable``, or ``DeliveryFailed`` for an
    input, which may have reached the device all the same, so it's never sent again."""

    async def screenshot(self, width: int = 0, height: int = 0, png: bool = False) -> Shot:
        """A frame scaled to ``width`` x ``height``, or at the screen's size when they are 0: raw, which raises
        ``NoNewFrame`` when nothing has been drawn since the last frame, or ``png``, which is slower but always
        sent."""
        ...

    async def touch(self, x: int, y: int, pressure: int) -> None:
        """The one finger at (x, y) on the screen held in portrait, however it's turned, down when ``pressure`` is
        above 0, lifted at 0."""
        ...

    async def turn(self, turns: int) -> None:
        """Turn the phone ``turns`` quarter turns counterclockwise from portrait, as a person holding it would."""
        ...

    async def key(self, key: str, down: bool) -> None:
        """A W3C key value pressed, or released."""
        ...


    async def status(self) -> Status:
        ...
