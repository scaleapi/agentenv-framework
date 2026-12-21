"""What a judge was sent, stored by its sha256 under ``judge-inputs/`` in the object store, so a retried request's input
or a file another run staged is stored once and a reader checks it against the key it's stored under. A judge run's
uploads run in the background, off its judging's path (``Uploads``); its record waits for them once, before its grade is
written (``JudgeUsage.settle``), when an upload that failed or hadn't finished, or a store that couldn't be had, is marked
``input_error``, which never fails the grade."""

from __future__ import annotations

import asyncio
import functools
import hashlib
import json
import logging
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Optional

from agent_env.config import get_config
from agent_env.task_step.scrub import ScrubRegistry

logger = logging.getLogger(__name__)

INPUTS_PREFIX = "judge-inputs"
#: How many judge uploads run at once in the process, and how long a grade waits for its run's still running.
UPLOAD_CONCURRENCY = 16
SETTLE_SECONDS = 120.0
#: The process's judge uploads run on threads of their own, not the event loop's default pool, so a slow store holds up
#: only other judge uploads.
_POOL = ThreadPoolExecutor(max_workers=UPLOAD_CONCURRENCY, thread_name_prefix="judge-input")


class Uploads:
    """A judge run's uploads: each distinct body put once, in the background, the run's scrubbed values (``secrets``)
    redacted from a JSON body or a staged text first."""

    def __init__(self, secrets: ScrubRegistry) -> None:
        self.secrets = secrets
        self._tasks: dict[str, asyncio.Future] = {}
        self._late: set[str] = set()

    def put(self, data: bytes, content_type: str, digest: Optional[str] = None) -> dict[str, Any]:
        """``data`` stored under ``judge-inputs/<sha256>``, in the background and once however often the run sends it:
        its reference (``object_url``, ``bytes``, ``sha256``) at once; without ``object_url`` when the store can't be
        had, which ``failed`` then says."""
        digest = digest or hashlib.sha256(data).hexdigest()
        try:
            config = get_config()
            store, key = config.get_object_store(), f"{config.get_artifact_key_prefix()}{INPUTS_PREFIX}/{digest}"
            url = store.object_url(key)
        except Exception as exc:
            self._tasks.setdefault(digest, _failed_with(exc))
            return {"bytes": len(data), "sha256": digest}
        if digest not in self._tasks:
            task = asyncio.ensure_future(asyncio.get_running_loop().run_in_executor(
                _POOL, functools.partial(_put_once, store, key, data, content_type)))
            task.add_done_callback(_logged)
            self._tasks[digest] = task
        return {"object_url": url, "bytes": len(data), "sha256": digest}

    async def stored(self, data: bytes, content_type: str) -> dict[str, Any]:
        """``put``, once it is stored, for a body a judge's sandbox fetches next; raises when it couldn't be."""
        ref = self.put(data, content_type)
        await asyncio.shield(self._tasks[ref["sha256"]])
        return ref

    async def put_json(self, body: Any) -> dict[str, Any]:
        """``body`` as JSON (``put``), encoded and hashed off the event loop, since a call's input may be tens of MB."""
        data, digest = await asyncio.to_thread(_encoded, self.secrets.scrub(body))
        return self.put(data, "application/json", digest)

    @staticmethod
    def deadline() -> float:
        """When a run that settles now stops waiting for its uploads."""
        return asyncio.get_running_loop().time() + SETTLE_SECONDS

    @staticmethod
    def left(deadline: float) -> float:
        """The seconds left until ``deadline``, none once it's passed."""
        return max(0.0, deadline - asyncio.get_running_loop().time())

    async def wait(self, deadline: float) -> None:
        """Waits for the uploads still running until ``deadline``, then cancels those that haven't finished."""
        pending = {digest: task for digest, task in self._tasks.items() if not task.done()}
        if pending:
            await asyncio.wait(pending.values(), timeout=self.left(deadline))
        for digest, task in pending.items():
            if not task.done():
                task.cancel()
                self._late.add(digest)

    def failed(self, digest: Optional[str]) -> Optional[str]:
        """Why the upload of ``digest`` didn't store it, once ``wait`` has returned; None when it did, or the run
        uploaded no such thing."""
        task = self._tasks.get(digest) if digest else None
        if task is None:
            return None
        if digest in self._late:
            return f"TimeoutError: still uploading after {SETTLE_SECONDS:.0f}s"
        if task.cancelled():
            return "CancelledError: the upload was cancelled"
        exc = task.exception()
        return f"{type(exc).__name__}: {exc}"[:300] if exc is not None else None


class StagingRecorder:
    """A judge's sandbox, every file written into it with the run's scrubbed values redacted, as every record holds
    them, and kept in its run's manifests (``manifests``, each entry the same in each): a file written as text stored by
    its sha256 too (``Uploads.put``), one copied from a stored object named by that object's URL, or by its scrubbed
    copy's when the object is text holding a scrubbed value."""

    def __init__(self, sandbox: Any, manifests: tuple[list[dict[str, Any]], ...], uploads: Uploads) -> None:
        self._sandbox, self._manifests, self._uploads = sandbox, manifests, uploads

    def __getattr__(self, name: str) -> Any:
        return getattr(self._sandbox, name)

    async def write_file_from_text(self, text: str, path: str, **kwargs: Any) -> Any:
        text = self._uploads.secrets.scrub(text)
        written = await self._sandbox.write_file_from_text(text, path, **kwargs)
        self._record({"path": path, **self._uploads.put(text.encode(), "text/plain; charset=utf-8")})
        return written

    async def write_file_from_object(self, object_url: str, path: str, **kwargs: Any) -> Any:
        entry: dict[str, Any] = {"object_url": object_url}
        if self._uploads.secrets.held and (scrubbed := await self._scrubbed_copy(object_url)) is not None:
            entry = scrubbed
        written = await self._sandbox.write_file_from_object(entry["object_url"], path, **kwargs)
        self._record({"path": path, **entry})
        return written

    async def _scrubbed_copy(self, object_url: str) -> Optional[dict[str, Any]]:
        """The stored object's scrubbed copy, stored by its sha256; None when the object isn't UTF-8 text, as a frame
        isn't, or holds no scrubbed value."""
        data = await asyncio.to_thread(lambda: get_config().get_object_store_at(object_url).get(object_url))
        try:
            text = data.decode("utf-8")
        except UnicodeDecodeError:
            return None
        scrubbed = self._uploads.secrets.scrub(text)
        return None if scrubbed == text else await self._uploads.stored(scrubbed.encode(), "text/plain; charset=utf-8")

    def _record(self, entry: dict[str, Any]) -> None:
        for manifest in self._manifests:
            manifest.append(entry)


def _encoded(body: Any) -> tuple[bytes, str]:
    data = json.dumps(body, ensure_ascii=False, sort_keys=True).encode()
    return data, hashlib.sha256(data).hexdigest()


def _put_once(store: Any, key: str, data: bytes, content_type: str) -> None:
    if not store.exists(key):
        store.put(key, data, content_type=content_type, allow_overwrite=True)


def _logged(task: asyncio.Future) -> None:
    if not task.cancelled() and (exc := task.exception()) is not None:
        logger.warning("a judge's input wasn't stored: %s: %s", type(exc).__name__, exc)


def _failed_with(exc: Exception) -> asyncio.Future:
    failed = asyncio.get_running_loop().create_future()
    failed.set_exception(exc)
    _logged(failed)
    return failed
