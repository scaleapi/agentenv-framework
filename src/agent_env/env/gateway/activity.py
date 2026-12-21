"""What the backing servers are doing now (urn:agentenv:activity/v1), which the gateway reads before it lets its clock
jump and whenever GET /triggers/state is read.

A server that advertises the extension answers its GET operation, `state`, with
    {"running": [{"id", "label"}], "wakes": [{"key", "at"}]}
`running` is work under way that will end by itself (a build, a reply being written). While any server has some, the
clock refuses an advance (PUT /clock/advance), so no caller jumps past work that takes real time. `wakes` are
the times the server has something to do by itself (a build to finish, a job to end). When the clock gets to one, the
gateway POSTs its {"key", "at"} to the server's `wake` operation, and counts it in `next_event_at` until then. A wake
is the harness's call, not a tool call: it goes to no tool, past whatever the server does to its callers' calls. A
key is fixed once declared: the gateway sends it once, at the time it first read for it, whatever the server lists
later. A wake the server answers 4xx is final; any other failure is tried again, so `wake` is idempotent. A server that advertises nothing is never at work. One that advertises it and doesn't answer may be at
work, so it counts as at work.
"""
from __future__ import annotations

import asyncio
import logging
import time
from dataclasses import dataclass, field
from typing import Mapping, Sequence

import httpx

from .constants import EXT_ACTIVITY_URI
from .rest_proxy import operations, read_child_card

logger = logging.getLogger(__name__)

ACTIVITY_POLL_TIMEOUT_S = 2.0
WAKE_TIMEOUT_S = 30.0
CARD_READ_TRIES = 5  # reads of a card that fails before its server counts as advertising nothing, once they have
CARD_READ_GIVE_UP_S = 30.0  # failed for this long: a server still starting is asked again, however often it is read
Endpoint = tuple[str, str, str, str | None]  # a server's name and base URL, and the URLs of its `state` and `wake`


@dataclass(frozen=True)
class Activity:
    """The servers' work now: what is ``running``, the wakes each server declares for later (``declared``: its
    name and base URL, the URL of its `wake`, its entries), and the servers that advertise activity but didn't answer."""

    running: list[str] = field(default_factory=list)
    declared: list[tuple[str, str, str, list]] = field(default_factory=list)
    unreachable: list[str] = field(default_factory=list)

    @property
    def at_work(self) -> list[str]:
        """What keeps the clock from jumping: each piece of work under way, and each server that didn't answer."""
        return self.running + [f"{name}: not answering" for name in self.unreachable]


class ServerActivity:
    """Reads the backing servers' activity, remembering where each one serves it once its card has been read."""

    def __init__(self) -> None:
        self._endpoints: dict[str, Endpoint | None] = {}  # by base URL: two servers may go by one name
        self._failed_reads: dict[str, tuple[int, float]] = {}  # how often a card read failed, and when it first did

    async def read(self, servers: Sequence[tuple[str, str]], headers: Mapping[str, dict] | None = None) -> Activity:
        """The activity of ``servers``, (name, base URL) pairs, each asked with its ``headers`` by base URL (the control
        token of a server that takes one). A server whose card can't be read yet says nothing and is asked again
        next time, until CARD_READ_TRIES reads have failed over CARD_READ_GIVE_UP_S."""
        async with httpx.AsyncClient() as client:
            unknown = [(name, base) for name, base in servers if base not in self._endpoints]
            for (name, base), found in zip(unknown, await asyncio.gather(
                    *(_endpoint(client, name, base) for name, base in unknown), return_exceptions=True)):
                if isinstance(found, BaseException):  # a card that can't be read says nothing about its activity
                    logger.debug(f"activity: no card from {name} ({type(found).__name__}: {found})")
                    tries, since = self._failed_reads.get(base, (0, time.monotonic()))
                    self._failed_reads[base] = (tries + 1, since)
                    if tries + 1 >= CARD_READ_TRIES and time.monotonic() - since >= CARD_READ_GIVE_UP_S:
                        self._endpoints[base] = None  # it serves no card to read: stop asking
                else:
                    self._endpoints[base] = found
            return await poll_activity(client, [e for _, base in servers if (e := self._endpoints.get(base))],
                                       headers or {})


async def poll_activity(client: httpx.AsyncClient, endpoints: Sequence[Endpoint],
                        headers: Mapping[str, dict]) -> Activity:
    """Each server's activity now."""
    results = await asyncio.gather(*(_poll_one(client, *endpoint, headers.get(endpoint[1])) for endpoint in endpoints))
    names = [name for name, _, _, _ in endpoints]
    declared = []
    for (name, base, _, wake), (_, wakes, _) in zip(endpoints, results):
        if wakes and wake is None:
            logger.warning(f"activity: ignoring the wakes {name} declares: its card offers no wake operation")
        elif wakes:
            declared.append((name, base, wake, wakes))
    return Activity(running=[label for running, _, _ in results for label in running], declared=declared,
                    unreachable=[name for name, (_, _, unreachable) in zip(names, results) if unreachable])


async def _endpoint(client: httpx.AsyncClient, name: str, base: str) -> Endpoint | None:
    """Where the server serves its `state`, None when its card advertises no activity; raises when it can't be read."""
    card = await read_child_card(client, base)
    ext = next((e for e in ((card or {}).get("capabilities") or {}).get("extensions") or []
                if isinstance(e, dict) and e.get("uri") == EXT_ACTIVITY_URI), None)
    ops = operations(ext["params"]) if ext is not None and isinstance(ext.get("params"), dict) else []
    state = next((op for op in ops if op[0] == "state"), None)
    if state is None:
        return None
    urls = {}
    for op, want in (("state", "GET"), ("wake", "POST")):  # the contract: each at a path on the server itself
        _, _, _, verb, endpoint = next((o for o in ops if o[0] == op), (None, None, None, want, None))
        if endpoint is None:
            continue
        if verb != want or not str(endpoint).startswith("/"):
            logger.warning(f"activity: ignoring {name}'s {op} operation ({verb} {endpoint!r}): it must be a {want} at a path")
            continue
        urls[op] = f"{base.rstrip('/')}{endpoint}"
    return (name, base, urls["state"], urls.get("wake")) if "state" in urls else None


async def _poll_one(client: httpx.AsyncClient, name: str, _base: str, url: str, _wake: str | None,
                    headers: dict | None) -> tuple[list[str], list, bool]:
    """One server's (running labels, declared wakes, whether it didn't answer)."""
    try:
        response = await client.get(url, headers=headers, timeout=ACTIVITY_POLL_TIMEOUT_S)
        response.raise_for_status()
        body = response.json()
        running = [f"{name}: {item['label']}" for item in body.get("running", [])]
        declared = body.get("wakes", [])
        if not isinstance(declared, list):
            raise TypeError(f"wakes is {type(declared).__name__}, not a list")
    except (httpx.HTTPError, httpx.InvalidURL, ValueError, KeyError, TypeError, AttributeError) as e:
        logger.warning(f"activity: {name} advertises {EXT_ACTIVITY_URI} but didn't answer ({type(e).__name__}: {e})")
        return [], [], True
    return running, declared, False


async def send_wake(url: str, entry: dict, headers: dict | None) -> None:
    """Tell a server the clock got to a time it declared; raises when the server doesn't take it."""
    async with httpx.AsyncClient() as client:
        response = await client.post(url, json={"key": entry.get("key"), "at": entry.get("at")}, headers=headers,
                                     timeout=WAKE_TIMEOUT_S)
        response.raise_for_status()
