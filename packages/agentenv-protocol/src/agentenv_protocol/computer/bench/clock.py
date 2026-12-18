"""The guest's clock against the host's: many short round trips that each read the guest's time, the fastest kept,
since its reading is the least uncertain. A guest time is put on the host's clock by the offset, give or take half
that round trip, its precision."""
from __future__ import annotations

import time
from collections.abc import Awaitable, Callable
from dataclasses import dataclass


@dataclass(frozen=True)
class Offset:
    """How far the guest's clock is ahead of the host's, and give or take how much, in seconds."""
    offset_s: float
    precision_s: float

    def to_host(self, guest_s: float) -> float:
        return guest_s - self.offset_s


def estimate(trips: list[tuple[float, float, float]]) -> Offset:
    """The offset from ``trips``, each the host's time it was sent, the guest's time read and the host's time it
    came back: the guest read its time somewhere in the fastest trip, taken as its middle."""
    if not trips:
        raise ValueError("an offset needs at least one round trip")
    sent, guest, received = min(trips, key=lambda trip: trip[2] - trip[0])
    return Offset(offset_s=guest - (sent + received) / 2, precision_s=(received - sent) / 2)


async def handshake(read_guest: Callable[[], Awaitable[float]], rounds: int = 50,
                    host_clock: Callable[[], float] = time.time) -> Offset:
    """The offset from ``rounds`` round trips, each awaiting ``read_guest``, the guest's time in seconds."""
    trips = []
    for _ in range(rounds):
        sent = host_clock()
        guest = await read_guest()
        trips.append((sent, guest, host_clock()))
    return estimate(trips)
