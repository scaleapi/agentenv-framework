"""What the backing servers are doing now (urn:agentenv:activity/v1), which the gateway adds to GET /triggers/state.

A server that advertises the extension answers its one GET operation, `state`, with
    {"running": [{"id", "label"}], "held": [{"id", "release_at": RFC 3339}]}
`running` is work under way that will end by itself (a build, a reply being written); `held` is work that waits for a
time on the gateway's clock. A server that advertises nothing is never at work. One that advertises it and doesn't
answer may be at work, so it counts as at work.

A harness that moves the clock (a post-turn hook) reads the result in the triggers state: `at_work` names what is under
way, so it can let real time pass instead of jumping past work that takes real time, and the earliest held release
counts in `next_event_at`, so a jump to the next event stops at it.
"""
from __future__ import annotations

import asyncio
import logging
from dataclasses import dataclass, field
from datetime import datetime
from typing import Mapping, Sequence

import httpx

from .clock import _iso, _parse_rfc3339
from .constants import EXT_ACTIVITY_URI
from .rest_proxy import operations, read_child_card

logger = logging.getLogger(__name__)

ACTIVITY_POLL_TIMEOUT_S = 2.0
CARD_READ_TRIES = 5  # reads of a card that fails before its server counts as advertising nothing
Endpoint = tuple[str, str, str]  # a server's name, and the verb and URL of its activity `state`


@dataclass(frozen=True)
class Activity:
    """The servers' work now: what is ``running``, the earliest time anything held is released, and the servers that
    advertise activity but didn't answer."""

    running: list[str] = field(default_factory=list)
    release_at: datetime | None = None
    unreachable: list[str] = field(default_factory=list)


class ServerActivity:
    """Reads the backing servers' activity, remembering where each one serves it once its card has been read."""

    def __init__(self) -> None:
        self._endpoints: dict[str, Endpoint | None] = {}
        self._failed_reads: dict[str, int] = {}

    async def read(self, servers: Sequence[tuple[str, str]], headers: Mapping[str, dict] | None = None) -> Activity:
        """The activity of ``servers``, (name, base URL) pairs, each asked with its ``headers`` by name (the control
        token of a server that takes one). A server whose card can't be read yet says nothing and is asked again
        next time, up to CARD_READ_TRIES times."""
        async with httpx.AsyncClient() as client:
            unknown = [(name, base) for name, base in servers if name not in self._endpoints]
            for (name, _), found in zip(unknown, await asyncio.gather(
                    *(_endpoint(client, name, base) for name, base in unknown), return_exceptions=True)):
                if isinstance(found, BaseException):  # a card that can't be read says nothing about its activity
                    logger.debug(f"activity: no card from {name} ({type(found).__name__}: {found})")
                    self._failed_reads[name] = self._failed_reads.get(name, 0) + 1
                    if self._failed_reads[name] >= CARD_READ_TRIES:  # it serves no card to read: stop asking
                        self._endpoints[name] = None
                else:
                    self._endpoints[name] = found
            return await poll_activity(client, [e for name, _ in servers if (e := self._endpoints.get(name))],
                                       headers or {})


def in_state(state: dict, activity: Activity, now: datetime | None) -> dict:
    """A GET /triggers/state body with the servers' ``activity`` in it: `at_work` lists what is under way, and a held
    release still ahead of ``now`` counts in `next_event_at`. One the clock has reached is being released, so it is
    at work until its server stops listing it; with no clock (``now`` None) a held release has no time to wait for."""
    at_work = activity.running + [f"{name}: not answering" for name in activity.unreachable]
    upcoming = _parse_rfc3339(state["next_event_at"]) if state.get("next_event_at") else None
    if activity.release_at is not None and now is not None:
        if activity.release_at <= now:
            at_work.append("held work being released")
        else:
            upcoming = activity.release_at if upcoming is None else min(upcoming, activity.release_at)
    return {**state, "at_work": at_work, "next_event_at": _iso(upcoming) if upcoming is not None else None}


async def poll_activity(client: httpx.AsyncClient, endpoints: Sequence[Endpoint],
                        headers: Mapping[str, dict]) -> Activity:
    """Each server's activity now."""
    results = await asyncio.gather(*(_poll_one(client, *endpoint, headers.get(endpoint[0])) for endpoint in endpoints))
    return Activity(
        running=[label for running, _, _ in results for label in running],
        release_at=min((at for _, held, _ in results for at in held), default=None),
        unreachable=[name for (name, _, _), (_, _, unreachable) in zip(endpoints, results) if unreachable])


async def _endpoint(client: httpx.AsyncClient, name: str, base: str) -> Endpoint | None:
    """Where the server serves its `state`, None when its card advertises no activity; raises when it can't be read."""
    card = await read_child_card(client, base)
    ext = next((e for e in ((card or {}).get("capabilities") or {}).get("extensions") or []
                if isinstance(e, dict) and e.get("uri") == EXT_ACTIVITY_URI), None)
    ops = operations(ext["params"]) if ext is not None and isinstance(ext.get("params"), dict) else []
    state = next((op for op in ops if op[0] == "state"), None)
    if state is None:
        return None
    _, _, _, verb, endpoint = state
    return name, verb, f"{base.rstrip('/')}{endpoint}"


async def _poll_one(client: httpx.AsyncClient, name: str, verb: str, url: str,
                    headers: dict | None) -> tuple[list[str], list[datetime], bool]:
    """One server's (running labels, release times, whether it didn't answer)."""
    try:
        response = await client.request(verb, url, headers=headers, timeout=ACTIVITY_POLL_TIMEOUT_S)
        response.raise_for_status()
        body = response.json()
        running = [f"{name}: {item['label']}" for item in body.get("running", [])]
        held = [_parse_rfc3339(item["release_at"]) for item in body.get("held", [])]
    except (httpx.HTTPError, ValueError, KeyError, TypeError, AttributeError) as e:
        logger.warning(f"activity: {name} advertises {EXT_ACTIVITY_URI} but didn't answer ({type(e).__name__}: {e})")
        return [], [], True
    return running, held, False
