"""Object-store byte seam: stream any object-store blob to the browser."""

from __future__ import annotations

import mimetypes
import os
import re
import tempfile
from typing import Annotated, BinaryIO, Optional
from urllib.parse import quote

from fastapi import APIRouter, Header, HTTPException, Query, Request
from fastapi.responses import StreamingResponse

from agent_env.config import get_config
from agent_env.explorer.preview_policy import (
    MAX_PREVIEW_BYTES,
    RAW_DOWNLOAD_CSP,
    is_html_object,
    is_preview_frame_request,
    preview_headers,
)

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


def _object_with_metadata(object_url: str):
    store = _owned_store(object_url)
    meta = store.get_object_metadata_at(object_url)
    if meta is None:
        raise HTTPException(status_code=404, detail="no object at the given object_url")
    return store, meta


def _content_disposition(filename: str, *, download: bool) -> str:
    """The name for the browser to save under. Header values are Latin-1, so a
    name that is not plain ASCII goes in RFC 6266's ``filename*`` beside an ASCII fallback."""
    fallback = "".join(c if " " <= c <= "~" and c not in '"\\' else "_" for c in filename)
    disposition = "attachment" if download else "inline"
    value = f'{disposition}; filename="{fallback}"'
    if fallback != filename:
        value += f"; filename*=UTF-8''{quote(filename, safe='')}"
    return value


@router.get("/preview")
def object_preview(request: Request, object_url: str = Query(...)):
    """Only the Explorer's file viewer may run a stored page."""
    ancestors = request.app.state.preview_ancestors
    if not is_preview_frame_request(request.headers, allow_same_site=bool(ancestors)):
        raise HTTPException(status_code=403, detail="This file opens only inside the Explorer file viewer.")
    store, meta = _object_with_metadata(object_url)
    if not is_html_object(object_url, _content_type(object_url, meta)):
        raise HTTPException(status_code=400, detail="Only HTML files can be previewed.")
    return _serve(store, object_url, meta, "text/html; charset=utf-8", preview_headers(ancestors),
                  max_bytes=MAX_PREVIEW_BYTES)


@router.get("/download")
def object_download(object_url: str = Query(...), range_header: Optional[str] = Header(None, alias="Range")):
    """Download the original bytes as an attachment, even for a file the viewer can display."""
    return object_content(object_url, range_header, download=True)


@router.get("/content")
def object_content(object_url: str = Query(...), range_header: Optional[str] = Header(None, alias="Range"),
                   download: Annotated[bool, Query()] = False):
    """Proxy an object-store blob to the browser, resolved through the configured store, or one byte range of it."""
    store, meta = _object_with_metadata(object_url)
    content_type = _content_type(object_url, meta)
    headers = {
        "X-Content-Type-Options": "nosniff",
        "Content-Disposition": _content_disposition(_filename(object_url), download=download),
    }
    if download:
        headers["Content-Security-Policy"] = RAW_DOWNLOAD_CSP
        headers["Cache-Control"] = "private, no-store"
    else:
        headers["Content-Security-Policy"] = _PASSIVE_POLICY if _passive(content_type) else _SANDBOX_POLICY
    return _serve(store, object_url, meta, content_type, headers, range_header=range_header)


def _serve(store, object_url: str, meta, content_type: str, headers: dict[str, str], *,
           range_header: Optional[str] = None, max_bytes: Optional[int] = None) -> StreamingResponse:
    if max_bytes is not None and meta.size is not None and meta.size > max_bytes:
        raise HTTPException(status_code=413, detail="File too large to preview.")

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
        return _streamed(fh, meta, content_type, headers, range_header, max_bytes)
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


def _streamed(fh: BinaryIO, meta, content_type: str, headers: dict[str, str],
              range_header: Optional[str], max_bytes: Optional[int]) -> StreamingResponse:
    # The metadata can omit the size, or the object can change between lookup and download.
    size = os.fstat(fh.fileno()).st_size
    if max_bytes is not None and size > max_bytes:
        raise HTTPException(status_code=413, detail="File too large to preview.")
    # A range of an encoded object would count encoded bytes the browser can't decode alone, so it is served whole.
    byte_range = None if meta.content_encoding else _byte_range(range_header, size)
    start, end = byte_range or (0, size - 1)

    def _stream():
        with fh:
            fh.seek(start)
            remaining = end - start + 1
            while remaining > 0 and (chunk := fh.read(min(_CONTENT_STREAM_CHUNK, remaining))):
                yield chunk
                remaining -= len(chunk)

    # Reads return the bytes as stored, so the browser needs the encoding to decode them.
    if meta.content_encoding:
        headers["Content-Encoding"] = meta.content_encoding
    elif max_bytes is None:
        headers["Accept-Ranges"] = "bytes"
    if byte_range:
        headers["Content-Range"] = f"bytes {start}-{end}/{size}"
        headers["Content-Length"] = str(end - start + 1)
    else:
        headers["Content-Length"] = str(size)
    return StreamingResponse(
        _stream(),
        status_code=206 if byte_range else 200,
        media_type=content_type,
        headers=headers,
    )


@router.get("/metadata")
def object_metadata(object_url: str = Query(...)):
    """Size + content-type for an object, without transferring the bytes."""
    _, meta = _object_with_metadata(object_url)
    return {"size_bytes": meta.size, "content_type": _content_type(object_url, meta)}


def _passive(content_type: str) -> bool:
    media = content_type.split(";")[0].strip().lower()
    return media in _PASSIVE_TYPES or (media.startswith(_PASSIVE_KINDS) and not media.endswith("+xml"))
