"""Object-store byte seam: stream any object-store blob to the browser."""

from __future__ import annotations

import mimetypes
import os
import re
import tempfile
from typing import BinaryIO, Optional
from urllib.parse import quote

from fastapi import APIRouter, Header, HTTPException, Query
from fastapi.responses import StreamingResponse

from agent_env.config import get_config

# Prefix hardcoded (not imported from app) to avoid a router->app import cycle.
router = APIRouter(prefix="/api/v1/objects", tags=["objects"])

_CONTENT_STREAM_CHUNK = 64 * 1024

# Types a browser shows without running anything. They are served inline under a policy that still runs no script;
# every other type, HTML, SVG and any XML or multipart one included, is served under CSP sandbox. An object's type and
# name come from whoever wrote it, an agent included, so only a type known to be passive escapes the sandbox.
_PASSIVE_TYPES = frozenset({"application/pdf", "text/plain", "text/csv", "application/json"})
_PASSIVE_KINDS = ("image/", "audio/", "video/")
_PASSIVE_POLICY = "script-src 'none'; frame-ancestors 'self'"
# The sandbox stops script but not requests: without default-src a framed page still loads stylesheets, fonts, images,
# frames and prefetches from any host, and so can send what it shows anywhere. It may draw inline styles and data images.
_SANDBOX_POLICY = "sandbox; default-src 'none'; style-src 'unsafe-inline'; img-src data:; frame-ancestors 'self'"
_BYTE_RANGE = re.compile(r"bytes=(\d*)-(\d*)")


def _owned_store(object_url: str):
    """The store serving ``object_url``, which must be one of its objects: the explorer reads
    nothing outside the configured store."""
    store = get_config().get_object_store_at(object_url)
    if not store.owns(object_url):
        raise HTTPException(status_code=400, detail="object_url is not in the configured object store")
    if not store.get_object_key(object_url):
        raise HTTPException(status_code=400, detail="object_url names a bucket, not an object")
    return store


def _content_disposition(filename: str) -> str:
    """``inline`` with the name for the browser to save under. Header values are Latin-1, so a
    name that is not plain ASCII goes in RFC 6266's ``filename*`` beside an ASCII fallback."""
    fallback = "".join(c if " " <= c <= "~" and c not in '"\\' else "_" for c in filename)
    if fallback == filename:
        return f'inline; filename="{filename}"'
    return f"inline; filename=\"{fallback}\"; filename*=UTF-8''{quote(filename, safe='')}"


@router.get("/content")
def object_content(object_url: str = Query(...), range_header: Optional[str] = Header(None, alias="Range")):
    """Proxy an object-store blob to the browser, resolved through the configured store, or one byte range of it."""
    store = _owned_store(object_url)
    meta = store.get_object_metadata_at(object_url)
    if meta is None:
        raise HTTPException(status_code=404, detail="no object at the given object_url")

    # Stream from a temp file to bound memory on large blobs. It is unlinked once open, so it is gone however the
    # response ends, a client that drops it unread included.
    fd, tmp = tempfile.mkstemp(prefix="agentenv-content-")
    os.close(fd)
    try:
        try:
            store.download_to_file(object_url, tmp)
        except Exception:
            # Object existed at the metadata check above, so a read failure here is an
            # upstream store error (permission/timeout/outage), not a missing object.
            raise HTTPException(status_code=502, detail="object store failed to read the object")
        fh = open(tmp, "rb")
    finally:
        os.unlink(tmp)
    try:
        return _streamed(fh, object_url, meta, range_header)
    except BaseException:
        fh.close()
        raise


def _filename(object_url: str) -> str:
    return object_url.rstrip("/").rsplit("/", 1)[-1] or "object"


def _content_type(object_url: str, meta) -> str:
    """The stored content type, else one guessed from the filename (local stores keep none)."""
    return meta.content_type or mimetypes.guess_type(_filename(object_url))[0] or "application/octet-stream"


def _byte_range(header: Optional[str], size: int) -> Optional[tuple[int, int]]:
    """The first and last byte ``header`` asks for; None for the whole object, as RFC 9110 lets a server answer a
    header it does not read or several ranges. Raises 416 for a range wholly past the end."""
    match = _BYTE_RANGE.fullmatch(header.strip()) if header else None
    if match is None or match.groups() == ("", ""):
        return None
    try:
        first, last = (int(n) if n else None for n in match.groups())
    except ValueError:  # more digits than Python reads as an int
        return None
    if first is not None:
        start = first
        end = min(last, size - 1) if last is not None else size - 1
        if last is not None and last < start:
            return None
    else:
        start, end = max(size - last, 0), size - 1
    if start >= size or end < start:
        raise HTTPException(status_code=416, detail="range not satisfiable", headers={"Content-Range": f"bytes */{size}"})
    return start, end


def _streamed(fh: BinaryIO, object_url: str, meta, range_header: Optional[str]) -> StreamingResponse:
    # A range of an encoded object would count encoded bytes the browser can't decode alone, so it is served whole.
    size = os.fstat(fh.fileno()).st_size
    byte_range = None if meta.content_encoding else _byte_range(range_header, size)
    start, end = byte_range or (0, size - 1)

    def _stream():
        with fh:
            fh.seek(start)
            remaining = end - start + 1
            while remaining > 0 and (chunk := fh.read(min(_CONTENT_STREAM_CHUNK, remaining))):
                yield chunk
                remaining -= len(chunk)

    content_type = _content_type(object_url, meta)
    headers = {
        "X-Content-Type-Options": "nosniff",  # untrusted artifact bytes must not sniff-execute
        "Content-Disposition": _content_disposition(_filename(object_url)),
    }
    headers["Content-Security-Policy"] = _PASSIVE_POLICY if _passive(content_type) else _SANDBOX_POLICY
    # Reads return the bytes as stored, so the browser needs the encoding to decode them.
    if meta.content_encoding:
        headers["Content-Encoding"] = meta.content_encoding
    else:
        headers["Accept-Ranges"] = "bytes"
    if byte_range:
        headers["Content-Range"] = f"bytes {start}-{end}/{size}"
        headers["Content-Length"] = str(end - start + 1)
    elif meta.size is not None:
        headers["Content-Length"] = str(meta.size)
    return StreamingResponse(
        _stream(),
        status_code=206 if byte_range else 200,
        media_type=content_type,
        headers=headers,
    )


@router.get("/metadata")
def object_metadata(object_url: str = Query(...)):
    """Size + content-type for an object, without transferring the bytes."""
    store = _owned_store(object_url)
    meta = store.get_object_metadata_at(object_url)
    if meta is None:
        raise HTTPException(status_code=404, detail="no object at the given object_url")
    return {"size_bytes": meta.size, "content_type": _content_type(object_url, meta)}


def _passive(content_type: str) -> bool:
    media = content_type.split(";")[0].strip().lower()
    return media in _PASSIVE_TYPES or (media.startswith(_PASSIVE_KINDS) and not media.endswith("+xml"))
