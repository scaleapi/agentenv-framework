"""Files a computer is composed from, fetched by URL into this machine's cache and checked by the sha256 they're pinned
to: an Omarchy image, Google's Android SDK packages."""

from __future__ import annotations

import hashlib
import http.client
import os
import time
import urllib.error
import urllib.request
from collections.abc import Callable
from pathlib import Path

from agent_env.store.local_state import holding_locks

#: How often a download is tried: a 5xx, a dropped connection or a body cut short is tried again after a wait that
#: starts at ``DOWNLOAD_FIRST_WAIT_SECONDS`` and doubles.
DOWNLOAD_TRIES = 4
DOWNLOAD_FIRST_WAIT_SECONDS = 5


def fetched(url: str, sha256: str, path: Path, say: Callable[[str], None], notice: str | None = None) -> Path:
    """``url``'s file at ``path``, downloaded first when it isn't there, saying ``notice`` as it starts, and refused
    unless its sha256 is ``sha256``: a file that isn't is never left at ``path``, nor its part."""
    with holding_locks([f"pinned:{path}"]):
        if not path.exists():
            path.parent.mkdir(parents=True, exist_ok=True)
            say(notice or f"fetching {url} into {path}, once")
            partial = path.with_suffix(".part")
            for attempt in range(DOWNLOAD_TRIES):
                try:
                    got = _fetch(url, partial)
                    break
                except (OSError, http.client.HTTPException) as e:
                    if attempt == DOWNLOAD_TRIES - 1 or isinstance(e, urllib.error.HTTPError) and e.code < 500:
                        partial.unlink(missing_ok=True)
                        raise
                    time.sleep(DOWNLOAD_FIRST_WAIT_SECONDS * 2 ** attempt)
            if got != sha256:
                partial.unlink()
                raise RuntimeError(f"{url} came with sha256 {got}, not {sha256}")
            os.replace(partial, path)
    return path


def _fetch(url: str, partial: Path) -> str:
    """``url`` written to ``partial``, over anything an earlier try left there; its sha256. A body cut short raises, as
    ``read`` alone returns what came."""
    digest = hashlib.sha256()
    with urllib.request.urlopen(url, timeout=60) as response, partial.open("wb") as out:
        while chunk := response.read(1 << 20):
            digest.update(chunk)
            out.write(chunk)
        if short := getattr(response, "length", None):
            raise ConnectionError(f"{url} ended {short} bytes short of its Content-Length")
    return digest.hexdigest()
