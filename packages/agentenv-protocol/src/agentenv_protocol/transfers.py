"""Provider-neutral object-transfer types and exact-object helpers."""

from __future__ import annotations

import asyncio
import hashlib
import logging
import math
import os
import random
import re
import io
import tempfile
from collections.abc import AsyncIterator, Awaitable, Callable, Iterator, Mapping
from contextlib import contextmanager
from contextvars import ContextVar
from datetime import datetime, timezone
from functools import partial
from pathlib import Path
from typing import Annotated, BinaryIO, Literal, TypeVar
from urllib.parse import urlsplit, urlunsplit

import httpx
from pydantic import (
    AfterValidator,
    BaseModel,
    ConfigDict,
    Field,
    StrictInt,
    model_validator,
)

_MIME_TYPE = re.compile(r"^[!#$&^_.+\-|~0-9A-Za-z]+/[!#$&^_.+\-|~0-9A-Za-z]+$")
_SHA256 = re.compile(r"^[0-9a-f]{64}$")
_CHUNK_BYTES = 64 * 1024
# How much of a part each read takes: large enough that a parallel upload spends little CPU on thread hops.
_PART_CHUNK_BYTES = 1024 * 1024
_UTC = timezone.utc  # noqa: UP017 -- datetime.UTC requires Python 3.11.
# Idle limits, not totals, of a minute, as cloud storage SDKs use: long enough for a slow uplink to drain its
# buffers before the store answers, short enough that a stalled connection is retried within
# the minutes agent-env waits for an extension call.
TRANSFER_IDLE_TIMEOUT_SECONDS = 60.0
TRANSFER_ATTEMPTS = 3
# How many parts of one parts-grant upload are in flight at once.
PARTS_IN_FLIGHT = 8
# The most parts one parts grant may name.
MAX_PARTS = 10_000
_CONNECT_TIMEOUT_SECONDS = 30.0
_RETRY_BACKOFF_SECONDS = 1.0
_TRANSFER_TIMEOUT = httpx.Timeout(
    connect=_CONNECT_TIMEOUT_SECONDS,
    read=TRANSFER_IDLE_TIMEOUT_SECONDS,
    write=TRANSFER_IDLE_TIMEOUT_SECONDS,
    pool=_CONNECT_TIMEOUT_SECONDS,
)
#: Whether this process's transfers take a proxy from the environment's settings. A computer's own servers turn it
#: off (``direct``): they run on real time and reach the object store directly, while the programs they start keep
#: the settings that send them through the computer's egress proxy.
_proxy_from_environment = True


def direct() -> None:
    """Have this process's transfers reach their objects directly, whatever proxy the environment names; the
    environment, and so every process this one starts, keeps it."""
    global _proxy_from_environment
    _proxy_from_environment = False


def client_options() -> dict:
    """The options a transfer's HTTP client takes: none, or for a ``direct`` process, no proxy from the environment
    but still its certificates (``SSL_CERT_FILE``, ``SSL_CERT_DIR``), since httpx takes both from it or neither and a
    local store's CA is trusted through them."""
    if _proxy_from_environment:
        return {}
    return {"trust_env": False, "verify": httpx.create_ssl_context(trust_env=True)}


# The longest the helpers take to give up on a request whose every connection stalls; a parts upload
# spends it per part.
TRANSFER_STALL_BUDGET_SECONDS = TRANSFER_ATTEMPTS * (
    _CONNECT_TIMEOUT_SECONDS + TRANSFER_IDLE_TIMEOUT_SECONDS
) + sum(_RETRY_BACKOFF_SECONDS * 2**attempt for attempt in range(TRANSFER_ATTEMPTS - 1))
_T = TypeVar("_T")
# A grant naming a path on its holder's own staging carries this header, whose value is that path on
# the holder's server: a sandbox can't always call its own public URL, so the helpers reach the server
# over loopback.
STAGING_PATH_HEADER = "AgentEnv-Staging-Path"
_SERVER_PORT_ENV = "A2A_PORT"
_SERVER_PORT: ContextVar[int | None] = ContextVar("agentenv_protocol_server_port", default=None)


def _https_url(value: str) -> str:
    parsed = urlsplit(value)
    if parsed.scheme != "https" or not parsed.netloc:
        raise ValueError("must be an absolute HTTPS URL")
    return value


def _utc_timestamp(value: datetime) -> datetime:
    offset = value.utcoffset()
    if offset is None:
        raise ValueError("must be an RFC 3339 UTC timestamp")
    if offset.total_seconds() != 0:
        raise ValueError("must use UTC")
    return value


def _media_type(value: str) -> str:
    if not _MIME_TYPE.fullmatch(value):
        raise ValueError("must be a concrete MIME type")
    return value


def _sha256(value: str) -> str:
    if not _SHA256.fullmatch(value):
        raise ValueError("must be 64 lowercase hexadecimal characters")
    return value


def _relative_path(value: str) -> str:
    if "\\" in value or any(part in ("", ".", "..") for part in value.split("/")):
        raise ValueError("must be a normalized relative POSIX path")
    return value


HttpsUrl = Annotated[str, AfterValidator(_https_url)]
UtcTimestamp = Annotated[datetime, AfterValidator(_utc_timestamp)]
MediaType = Annotated[str, AfterValidator(_media_type)]
Sha256 = Annotated[str, AfterValidator(_sha256)]
RelativePath = Annotated[str, AfterValidator(_relative_path)]


class TransferModel(BaseModel):
    """Closed, immutable base model for transfer wire types."""

    model_config = ConfigDict(extra="forbid", frozen=True)


class HttpGetGrant(TransferModel):
    kind: Literal["http-get"]
    url: HttpsUrl = Field(repr=False)
    expires_at: UtcTimestamp
    headers: dict[str, str] | None = Field(default=None, repr=False)


class HttpPutGrant(TransferModel):
    kind: Literal["http-put"]
    url: HttpsUrl = Field(repr=False)
    expires_at: UtcTimestamp
    headers: dict[str, str] | None = Field(default=None, repr=False)


class HttpPartsPutGrant(TransferModel):
    """One object as consecutive byte ranges: part k (from 1) is bytes ``[(k-1)*part_bytes,
    min(k*part_bytes, size))``, PUT to ``urls[k-1]``: ``part_ranges`` gives each part's offset and
    length, so an object uses the first ``len(part_ranges(size, part_bytes))`` URLs. The object
    exists once the issuer completes it."""

    kind: Literal["http-put-parts"]
    part_bytes: StrictInt = Field(gt=0)
    urls: list[HttpsUrl] = Field(min_length=1, max_length=MAX_PARTS, repr=False)
    expires_at: UtcTimestamp
    headers: dict[str, str] | None = Field(default=None, repr=False)


def part_ranges(size_bytes: int, part_bytes: int) -> list[tuple[int, int]]:
    """The ``(offset, length)`` of each part of a ``size_bytes`` object through a parts grant of
    ``part_bytes``: every part but the last is exactly ``part_bytes``, and an empty object is one
    empty part."""
    count = max(1, math.ceil(size_bytes / part_bytes))
    return [
        (offset, min(part_bytes, size_bytes - offset))
        for offset in range(0, count * part_bytes, part_bytes)
    ]


class HttpPostPolicyGrant(TransferModel):
    kind: Literal["http-post-policy"]
    url: HttpsUrl = Field(repr=False)
    fields: dict[str, str] = Field(repr=False)
    path_field: str = Field(min_length=1)
    file_field: str = Field(min_length=1)
    headers: dict[str, str] | None = Field(default=None, repr=False)


class WriteNamespaceGrant(TransferModel):
    root_path: RelativePath
    expires_at: UtcTimestamp
    max_objects: StrictInt = Field(gt=0)
    max_object_bytes: StrictInt = Field(gt=0)
    max_total_bytes: StrictInt = Field(gt=0)
    write: HttpPostPolicyGrant


class ReadObject(TransferModel):
    media_type: MediaType
    max_bytes: StrictInt = Field(gt=0)
    size_bytes: StrictInt | None = Field(default=None, ge=0)
    sha256: Sha256 | None = None
    read: HttpGetGrant

    @model_validator(mode="after")
    def _known_size_is_bounded(self) -> ReadObject:
        if self.size_bytes is not None and self.size_bytes > self.max_bytes:
            raise ValueError("size_bytes must not exceed max_bytes")
        return self


class WriteObject(TransferModel):
    media_type: MediaType
    max_bytes: StrictInt = Field(gt=0)
    write: Annotated[HttpPutGrant | HttpPartsPutGrant, Field(discriminator="kind")]

    @model_validator(mode="after")
    def _parts_hold_max_bytes(self) -> WriteObject:
        write = self.write
        if isinstance(write, HttpPartsPutGrant) and self.max_bytes > write.part_bytes * len(write.urls):
            raise ValueError("max_bytes must not exceed part_bytes times the number of part URLs")
        return self


class Uploaded(TransferModel):
    size_bytes: StrictInt = Field(ge=0)
    sha256: Sha256 | None = None


_ErrorCode = Literal[
    "invalid_transfer",
    "grant_expired",
    "transfer_too_large",
    "integrity_mismatch",
    "transfer_rejected",
    "transfer_unavailable",
    "transfer_timeout",
]
_ERROR_STATUS: dict[str, tuple[int, bool]] = {
    "invalid_transfer": (400, False),
    "grant_expired": (410, False),
    "transfer_too_large": (413, False),
    "integrity_mismatch": (422, False),
    "transfer_rejected": (502, False),
    "transfer_unavailable": (502, True),
    "transfer_timeout": (504, True),
}
_TOO_LARGE = "The transfer exceeds its configured size limit."
_UNREADABLE = "The transfer source could not be read."
_CHANGED = "The transfer source changed during upload."
_UNAVAILABLE = "The object store is temporarily unavailable."


class TransferError(RuntimeError):
    """Sanitized object-transfer failure suitable for an extension error body."""

    def __init__(
        self, code: _ErrorCode, message: str, *, retryable: bool | None = None
    ) -> None:
        super().__init__(message)
        self.code = code
        self.status_code, default_retryable = _ERROR_STATUS[code]
        self.retryable = default_retryable if retryable is None else retryable

    def body(self) -> dict[str, object]:
        return {
            "error": {
                "code": self.code,
                "message": str(self),
                "retryable": self.retryable,
            }
        }


_HTTPX_LOGGER = logging.getLogger("httpx")
_REDACT_REQUEST_URLS: ContextVar[bool] = ContextVar(
    "agentenv_protocol_redact_request_urls", default=False
)
_URL = re.compile(
    r"(?P<scheme>https?)://(?:[^/?#@\s\"']*@)?(?P<host>[^/?#\s\"']+)[^\s\"']*"
)


class _RequestUrlRedactor(logging.Filter):
    def filter(self, record: logging.LogRecord) -> bool:
        # The formatted message, not httpx's arguments: it holds however httpx logs.
        if _REDACT_REQUEST_URLS.get():
            record.msg = _URL.sub(
                r"\g<scheme>://\g<host>/<redacted>", record.getMessage()
            )
            record.args = None
        return True


_HTTPX_LOGGER.addFilter(_RequestUrlRedactor())


@contextmanager
def redacting_request_urls() -> Iterator[None]:
    """httpx logs only the origin of requests made in this scope: grant URLs carry credentials."""

    token = _REDACT_REQUEST_URLS.set(True)
    try:
        yield
    finally:
        _REDACT_REQUEST_URLS.reset(token)


@contextmanager
def _as_transfer_errors(expires_at: datetime) -> Iterator[None]:
    """Transport failures in this scope become sanitized ``TransferError``s."""

    try:
        yield
    except httpx.TimeoutException as exc:
        raise TransferError(
            "transfer_timeout",
            "The object transfer timed out.",
            retryable=datetime.now(_UTC) < expires_at,
        ) from exc
    except httpx.HTTPError as exc:
        raise TransferError("transfer_unavailable", _UNAVAILABLE) from exc


@contextmanager
def _transfer_request(expires_at: datetime) -> Iterator[None]:
    """One request made with a grant."""

    with redacting_request_urls(), _as_transfer_errors(expires_at):
        yield


def _raise_for_transfer_status(response: httpx.Response) -> None:
    if response.is_success:
        return
    if (
        response.status_code in (408, 429)
        or response.status_code >= 500
        or _is_store_request_timeout(response)
    ):
        raise TransferError("transfer_unavailable", _UNAVAILABLE)
    raise TransferError("transfer_rejected", "The object store rejected the transfer.")


# Body markers of a stalled upload that a store answers with a 400 rather than a 408.
_STALLED_UPLOAD_MARKERS = (
    b"<Code>RequestTimeout</Code>",  # S3
)


def _is_store_request_timeout(response: httpx.Response) -> bool:
    """An upload that stalled, answered with a 400 by a store that does not send a 408 for it."""
    if response.status_code != 400:
        return False
    try:
        head = response.content[:1024]
    except httpx.ResponseNotRead:
        return False
    return any(marker in head for marker in _STALLED_UPLOAD_MARKERS)


@contextmanager
def serving_on(port: int) -> Iterator[None]:
    """Transfers made in this scope serve a request the holder's own server took on ``port``, so they
    reach its staging over loopback there. The SDK's server sets it for every request it handles."""

    token = _SERVER_PORT.set(port)
    try:
        yield
    finally:
        _SERVER_PORT.reset(token)


def serving_port() -> int | None:
    """The port the holder's own server listens on: the request being served's (``serving_on``), else
    ``A2A_PORT``; None when neither names a port."""
    port = str(_SERVER_PORT.get() or os.environ.get(_SERVER_PORT_ENV, ""))
    return int(port) if port.isdigit() and 0 < int(port) < 65536 else None


def loopback_url(url: str, headers: Mapping[str, str] | None) -> str | None:
    """Where the holder's own server answers a grant's ``url`` over loopback: when the grant names a path
    on the holder's staging (an ``AgentEnv-Staging-Path`` header ending the URL's path) and the server's
    port is known (``serving_port``). None otherwise."""
    path = httpx.Headers(headers or {}).get(STAGING_PATH_HEADER)
    port = serving_port()
    if not path or not path.startswith("/") or port is None:
        return None
    parsed = urlsplit(url)
    if not parsed.path.endswith(path):
        return None
    return urlunsplit(("http", f"127.0.0.1:{port}", path, parsed.query, ""))


def _destinations(url: str, headers: Mapping[str, str] | None) -> tuple[str, ...]:
    """Where a grant's request goes: the holder's own server over loopback first when the grant names a
    path on its staging, then the grant's URL, for a server that isn't listening there."""
    loopback = loopback_url(url, headers)
    return (url,) if loopback is None else (loopback, url)


async def _send_to_first_listening(
    urls: tuple[str, ...], send: Callable[[str], Awaitable[_T]]
) -> _T:
    """``send`` to the first of ``urls`` whose server takes the connection."""
    *earlier, last = urls
    for url in earlier:
        try:
            return await send(url)
        except httpx.ConnectError:
            pass
    return await send(last)


def _send_to_first_listening_sync(urls: tuple[str, ...], send: Callable[[str], _T]) -> _T:
    """``_send_to_first_listening`` for a sync client."""
    *earlier, last = urls
    for url in earlier:
        try:
            return send(url)
        except httpx.ConnectError:
            pass
    return send(last)


def _check_unexpired(expires_at: datetime) -> None:
    if expires_at <= datetime.now(_UTC):
        raise TransferError("grant_expired", "The object-transfer grant has expired.")


async def _retrying(expires_at: datetime, attempt: Callable[[], Awaitable[_T]]) -> _T:
    """Run ``attempt``, retrying a retryable failure with jittered backoff up to
    three attempts in all, and only while the grant is unexpired."""

    attempts = 1
    while True:
        _check_unexpired(expires_at)
        try:
            return await attempt()
        except TransferError as exc:
            if (
                attempts == TRANSFER_ATTEMPTS
                or not exc.retryable
                or datetime.now(_UTC) >= expires_at
            ):
                raise
        delay = _RETRY_BACKOFF_SECONDS * 2 ** (attempts - 1)
        await asyncio.sleep(random.uniform(delay / 2, delay))
        attempts += 1


#: How much of a file each read hashes.
HASH_CHUNK_BYTES = 1 << 20


def sha256_file(path: Path) -> str:
    """The sha256 of a file's bytes, read ``HASH_CHUNK_BYTES`` at a time."""
    digest = hashlib.sha256()
    with path.open("rb") as file:
        while chunk := file.read(HASH_CHUNK_BYTES):
            digest.update(chunk)
    return digest.hexdigest()


def _check_source(source: Path | bytes, max_bytes: int) -> int:
    if isinstance(source, bytes):
        size_bytes = len(source)
    else:
        try:
            size_bytes = source.stat().st_size
        except OSError as exc:
            raise TransferError(
                "invalid_transfer", "The transfer source is unavailable."
            ) from exc
        if not source.is_file():
            raise TransferError(
                "invalid_transfer", "The transfer source must be a file."
            )
    if size_bytes > max_bytes:
        raise TransferError("transfer_too_large", _TOO_LARGE)
    return size_bytes


class _SourceStream:
    """An open upload source that counts what it sends, hashes it unless ``hashed`` is false, and fails
    unless it sends exactly the size declared for the request.

    It is the async body of a PUT and the file of a multipart POST.
    """

    def __init__(self, source: Path | bytes, size_bytes: int, *, hashed: bool = True) -> None:
        if isinstance(source, bytes):
            self._file: BinaryIO = io.BytesIO(source)
        else:
            try:
                self._file = source.open("rb")
            except OSError as exc:
                raise TransferError("invalid_transfer", _UNREADABLE) from exc
        self._declared_bytes = size_bytes
        self._hashed = hashed
        self._restart()

    def _restart(self) -> None:
        self.size_bytes = 0
        self._digest = hashlib.sha256() if self._hashed else None

    def __enter__(self) -> _SourceStream:
        return self

    def __exit__(self, *exc_info: object) -> None:
        self._file.close()

    def fileno(self) -> int:
        return self._file.fileno()

    # httpx sizes a multipart file part it cannot fstat by seeking to its end and back, and
    # rewinds it before sending; a rewind restarts the count.
    def tell(self) -> int:
        return self._file.tell()

    def seek(self, offset: int, whence: int = io.SEEK_SET) -> int:
        position = self._file.seek(offset, whence)
        if position == 0:
            self._restart()
        return position

    def read(self, size: int = -1) -> bytes:
        try:
            chunk = self._file.read(size)
        except OSError as exc:
            raise TransferError("invalid_transfer", _UNREADABLE) from exc
        self.size_bytes += len(chunk)
        if self.size_bytes > self._declared_bytes or (
            not chunk and self.size_bytes < self._declared_bytes
        ):
            raise TransferError("invalid_transfer", _CHANGED)
        if self._digest is not None:
            self._digest.update(chunk)
        return chunk

    async def __aiter__(self) -> AsyncIterator[bytes]:
        while chunk := await asyncio.to_thread(self.read, _CHUNK_BYTES):
            yield chunk

    def uploaded(self) -> Uploaded:
        sha256 = None if self._digest is None else self._digest.hexdigest()
        return Uploaded(size_bytes=self.size_bytes, sha256=sha256)


class _PartStream(_SourceStream):
    """``length`` bytes of a source from ``offset``, read a part chunk at a time: the body of one part's PUT,
    and never a file, since it reads only its range."""

    def __init__(self, source: Path | bytes, offset: int, length: int, *, hashed: bool) -> None:
        super().__init__(source, length, hashed=hashed)
        self._file.seek(offset)

    def read(self, size: int = -1) -> bytes:
        remaining = self._declared_bytes - self.size_bytes
        return super().read(remaining if size < 0 else min(size, remaining))

    async def __aiter__(self) -> AsyncIterator[bytes]:
        while chunk := await asyncio.to_thread(self.read, _PART_CHUNK_BYTES):
            yield chunk


def _still_sized(source: Path, size_bytes: int) -> bool:
    """Whether ``source`` is still the ``size_bytes`` it was sized at: a part reads only its own range, so
    bytes appended after sizing would otherwise go unsent."""
    try:
        return source.stat().st_size == size_bytes
    except OSError:
        return False


def _as_source(source: Path | str | bytes) -> Path | bytes:
    return source if isinstance(source, bytes) else Path(source)


async def _put(
    client: httpx.AsyncClient,
    urls: tuple[str, ...],
    headers: httpx.Headers,
    expires_at: datetime,
    body: Callable[[], _SourceStream],
) -> Uploaded:
    """One PUT of a fresh ``body()`` to the first of ``urls`` that is listening; what it sent."""

    with _transfer_request(expires_at):

        async def to(url: str) -> Uploaded:
            with body() as stream:
                response = await client.put(url, headers=headers, content=stream)
            _raise_for_transfer_status(response)
            return stream.uploaded()

        return await _send_to_first_listening(urls, to)


async def _upload_put(target: WriteObject, source: Path | bytes, size_bytes: int) -> Uploaded:
    grant = target.write
    headers = httpx.Headers(grant.headers or {})
    headers.setdefault("content-type", target.media_type)
    headers.setdefault("content-length", str(size_bytes))
    urls = _destinations(grant.url, grant.headers)

    async def attempt() -> Uploaded:
        async with httpx.AsyncClient(follow_redirects=False, timeout=_TRANSFER_TIMEOUT, **client_options()) as client:
            body = partial(_SourceStream, source, size_bytes)
            return await _put(client, urls, headers, grant.expires_at, body)

    return await _retrying(grant.expires_at, attempt)


async def _upload_parts(grant: HttpPartsPutGrant, source: Path | bytes, size_bytes: int) -> Uploaded:
    """Upload ``source`` as the grant's consecutive parts, ``PARTS_IN_FLIGHT`` at a time, each
    retried on its own. Only a one-part upload reports a checksum: the parts are sent out of order."""

    ranges = part_ranges(size_bytes, grant.part_bytes)
    hashed = len(ranges) == 1
    in_flight = asyncio.Semaphore(PARTS_IN_FLIGHT)

    async with httpx.AsyncClient(follow_redirects=False, timeout=_TRANSFER_TIMEOUT, **client_options()) as client:

        async def send_part(url: str, offset: int, length: int) -> Uploaded:
            headers = httpx.Headers(grant.headers or {})
            headers["content-length"] = str(length)
            body = partial(_PartStream, source, offset, length, hashed=hashed)
            urls = _destinations(url, grant.headers)
            attempt = partial(_put, client, urls, headers, grant.expires_at, body)
            async with in_flight:
                return await _retrying(grant.expires_at, attempt)

        tasks = [
            asyncio.ensure_future(send_part(url, offset, length))
            for url, (offset, length) in zip(grant.urls, ranges)
        ]
        try:
            sent = await asyncio.gather(*tasks)
        except BaseException:
            for task in tasks:
                task.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)
            raise
    if not isinstance(source, bytes) and not _still_sized(source, size_bytes):
        raise TransferError("invalid_transfer", _CHANGED)
    return Uploaded(size_bytes=size_bytes, sha256=sent[0].sha256 if hashed else None)


async def upload(target: WriteObject, source: Path | bytes) -> Uploaded:
    """Upload one file, or bytes already in memory, using an opaque exact-object grant: one PUT,
    or a parts grant's parts."""

    source = _as_source(source)
    size_bytes = _check_source(source, target.max_bytes)
    if isinstance(target.write, HttpPartsPutGrant):
        return await _upload_parts(target.write, source, size_bytes)
    return await _upload_put(target, source, size_bytes)


async def download(source: ReadObject, destination: Path) -> None:
    """Download one object atomically, checking the stored bytes against its size
    and checksum; the store is asked not to transcode them."""

    destination = Path(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    handle, filename = tempfile.mkstemp(
        dir=destination.parent,
        prefix=f".{destination.name}.",
        suffix=".part",
    )
    os.close(handle)
    temporary = Path(filename)
    headers = httpx.Headers(source.read.headers or {})
    headers["accept-encoding"] = "identity"
    urls = _destinations(source.read.url, source.read.headers)

    async def get() -> tuple[int, str]:
        size_bytes = 0
        digest = hashlib.sha256()
        with _transfer_request(source.read.expires_at):
            async with httpx.AsyncClient(
                follow_redirects=False, timeout=_TRANSFER_TIMEOUT, **client_options()
            ) as client:
                response = await _send_to_first_listening(
                    urls,
                    lambda url: client.send(
                        client.build_request("GET", url, headers=headers), stream=True
                    ),
                )
                try:
                    _raise_for_transfer_status(response)
                    stream = await asyncio.to_thread(temporary.open, "wb")
                    try:
                        async for chunk in response.aiter_raw(_CHUNK_BYTES):
                            size_bytes += len(chunk)
                            if size_bytes > source.max_bytes:
                                raise TransferError("transfer_too_large", _TOO_LARGE)
                            digest.update(chunk)
                            await asyncio.to_thread(stream.write, chunk)
                    finally:
                        await asyncio.to_thread(stream.close)
                finally:
                    await response.aclose()
        return size_bytes, digest.hexdigest()

    try:
        size_bytes, sha256 = await _retrying(source.read.expires_at, get)
        if source.size_bytes is not None and size_bytes != source.size_bytes:
            raise TransferError(
                "integrity_mismatch",
                "The downloaded object size does not match its descriptor.",
            )
        if source.sha256 is not None and sha256 != source.sha256:
            raise TransferError(
                "integrity_mismatch",
                "The downloaded object checksum does not match its descriptor.",
            )
        temporary.replace(destination)
    finally:
        temporary.unlink(missing_ok=True)


def _post_to_namespace(
    target: WriteNamespaceGrant, object_path: str, source: Path | bytes, size_bytes: int
) -> Uploaded:
    """A multipart POST through the namespace's policy. httpx encodes multipart bodies by
    reading the file synchronously, so this runs on a sync client in a worker thread rather
    than blocking the event loop."""
    grant = target.write
    fields = {**grant.fields, grant.path_field: object_path}
    fields.setdefault("Content-Type", "application/octet-stream")
    with (
        _transfer_request(target.expires_at),
        httpx.Client(follow_redirects=False, timeout=_TRANSFER_TIMEOUT, **client_options()) as client,
    ):

        def to(url: str) -> Uploaded:
            with _SourceStream(source, size_bytes) as stream:
                response = client.post(
                    url,
                    data=fields,
                    files={
                        grant.file_field: (
                            object_path.rsplit("/", 1)[-1],
                            stream,
                            "application/octet-stream",
                        )
                    },
                    headers=grant.headers,
                )
            _raise_for_transfer_status(response)
            return stream.uploaded()

        return _send_to_first_listening_sync(_destinations(grant.url, grant.headers), to)


class NamespaceUploader:
    """Uploads objects under one namespace grant within its object and byte limits.

    One instance must make every upload for the grant; it runs them one at a time.
    """

    def __init__(self, target: WriteNamespaceGrant) -> None:
        self.target = target
        self._committed: dict[str, int] = {}
        self._lock = asyncio.Lock()

    async def upload(self, relative_path: str, source: Path | bytes) -> Uploaded:
        """Upload or overwrite one relative path under the namespace root."""

        try:
            path = _relative_path(relative_path)
        except ValueError as exc:
            raise TransferError(
                "invalid_transfer", "The namespace upload path is invalid."
            ) from exc
        source = _as_source(source)
        async with self._lock:
            size_bytes = _check_source(source, self.target.max_object_bytes)
            prospective = {**self._committed, path: size_bytes}
            if len(prospective) > self.target.max_objects:
                raise TransferError(
                    "transfer_too_large",
                    "The upload exceeds the namespace object limit.",
                )
            if sum(prospective.values()) > self.target.max_total_bytes:
                raise TransferError(
                    "transfer_too_large",
                    "The upload exceeds the namespace total-byte limit.",
                )
            uploaded = await _retrying(
                self.target.expires_at,
                partial(
                    asyncio.to_thread,
                    _post_to_namespace,
                    self.target,
                    f"{self.target.root_path}/{path}",
                    source,
                    size_bytes,
                ),
            )
            self._committed[path] = uploaded.size_bytes
            return uploaded
