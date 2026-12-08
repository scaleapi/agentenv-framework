"""The guest's clock against the host's: the fastest round trip decides the offset, its half is the precision, and a
handshake with a guest whose clock runs ahead finds that lead within its precision."""
from __future__ import annotations

import pytest

from agentenv_protocol.computer.bench.clock import Offset, estimate, handshake


def test_the_fastest_trip_decides_and_its_middle_is_when_the_guest_read_its_clock():
    trips = [(10.0, 12.6, 10.4), (11.0, 13.52, 11.04), (12.0, 15.0, 13.0)]
    offset = estimate(trips)
    assert (offset.offset_s, offset.precision_s) == pytest.approx((2.5, 0.02))


def test_a_guest_time_goes_on_the_hosts_clock_by_the_offset():
    assert Offset(offset_s=2.5, precision_s=0.01).to_host(102.5) == 100.0


def test_no_trips_is_refused():
    with pytest.raises(ValueError, match="at least one round trip"):
        estimate([])


@pytest.mark.asyncio
async def test_a_handshake_finds_a_guests_lead_within_its_precision():
    now = [1000.0]
    delays = iter([0.030, 0.010, 0.002, 0.020] * 5)

    def host_clock() -> float:
        return now[0]

    async def read_guest() -> float:
        delay = next(delays)
        now[0] += delay / 4
        reading = now[0] + 2.5
        now[0] += delay * 3 / 4
        return reading

    offset = await handshake(read_guest, rounds=20, host_clock=host_clock)
    assert offset.precision_s == pytest.approx(0.001)
    assert abs(offset.offset_s - 2.5) <= offset.precision_s
