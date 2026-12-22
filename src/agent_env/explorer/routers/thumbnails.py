"""Explicit or generated previews of a stored universe."""

from __future__ import annotations

import contextvars
import hashlib
import json
import logging
import os
import re
import shutil
import subprocess
import tempfile
import threading
from html import escape
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import unquote

from fastapi import APIRouter, HTTPException, Response

from agent_env.config import get_config
from agent_env.explorer.entity_ids import EntityId
from agent_env.explorer.preview_policy import MAX_PREVIEW_BYTES, preview_headers
from agent_env.explorer.routers.common import _resolve_doc, docs
from agent_env.explorer.routers.objects import _owned_store
from agent_env.explorer.routers.universes import enrich_universe, html_file
from agent_env.store.base import ObjectNotFoundError
from agent_env.store.object_store import ObjectStore
from agent_env.utils.paths import validate_file_path

router = APIRouter(prefix="/api/v1/artifacts", tags=["artifacts"])
logger = logging.getLogger(__name__)
_CAPTURE_SLOTS = threading.BoundedSemaphore(2)

_PNG = "image/png"
_SVG = "image/svg+xml"
_IMAGES = {"png": _PNG, "webp": "image/webp", "svg": _SVG}


def _response(data: bytes, media_type: str, digest: str) -> Response:
    headers = {
        "Cache-Control": "private, max-age=86400, immutable",
        "ETag": f'"{digest}"',
        "X-Content-Type-Options": "nosniff",
    }
    if media_type == _SVG:
        headers["Content-Security-Policy"] = "default-src 'none'; style-src 'unsafe-inline'; sandbox"
    return Response(data, media_type=media_type, headers=headers)


def _content_hash(doc: dict, title: str, description: str) -> str:
    files = [*doc.get("files", []), *doc.get("metadata_files", [])]
    renderers = []
    for service in doc.get("services", []):
        files.extend(service["files"])
        renderer = service.get("renderer")
        if renderer and renderer["object_url"]:
            renderers.append(renderer["object_url"])
    urls = sorted(file["object_url"] for file in files if file["object_url"])
    inputs = ("thumb/2", doc["id"], doc["version"], urls, sorted(renderers), title, description)
    return hashlib.sha256(json.dumps(inputs, separators=(",", ":")).encode()).hexdigest()[:16]


def _explicit(doc: dict, digest: str) -> Response | None:
    metadata = doc.get("metadata_files", [])
    candidates = [file for file in metadata if file["key"] == "thumbnail"]
    root = [*doc.get("files", []), *(f for f in metadata if f["key"] != "thumbnail")]
    for extension in _IMAGES:
        candidates.extend(file for file in root if file["filename"].lower() == f"thumbnail.{extension}")
    for file in candidates:
        media_type = _IMAGES.get(file["filename"].lower().rpartition(".")[2]) or file.get("content_type")
        url = file.get("object_url")
        if media_type not in _IMAGES.values() or not url:
            continue
        try:
            return _response(_owned_store(url).get(url), media_type, digest)
        except Exception:
            logger.debug("Cannot read explicit thumbnail", exc_info=True)
    return None


def _chrome() -> str | None:
    override = os.environ.get("AGENT_ENV_THUMBNAIL_CHROME", "").strip()
    if override:
        return None if override.lower() in ("none", "0") else os.path.expanduser(override)
    cache = Path.home() / "Library/Caches/ms-playwright"
    for pattern in ("chromium_headless_shell-*/chrome-headless-shell*/chrome-headless-shell",
                    "chromium-*/**/Google Chrome for Testing"):
        for binary in sorted(cache.glob(pattern), reverse=True):
            if binary.is_file() and os.access(binary, os.X_OK):
                return str(binary)
    chrome = "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"
    return shutil.which(chrome) or shutil.which("chromium") or shutil.which("google-chrome")


def _source(doc: dict) -> tuple[str, list[dict], str] | None:
    """A service renderer sees only that service's files, rooted at the service."""
    services = doc.get("services", [])
    for service in services:
        renderer = service.get("renderer")
        if renderer and renderer["kind"] == "html":
            return renderer["object_url"], service["files"], ""
    for service in services:
        for page in service["files"]:
            if page["object_url"] and page["filename"].lower().endswith((".html", ".htm")):
                return page["object_url"], service["files"], page["filename"].rpartition("/")[0]
    files = doc.get("files", [])
    if page := html_file(files, exclude_view=True):
        return page["object_url"], files, page["filename"].rpartition("/")[0]
    return None


_HARNESS = r"""<!doctype html>
<meta charset="utf-8">
<style>body{margin:0}iframe{display:block;width:100vw;height:100vh;border:0}</style>
<script>
const {files, dir} = __SCOPE__;
const byPath = new Map(files.map(f => [f.path, f]));
let requests = 0, remaining = 64 * 1024 * 1024, active = 0;
function resolve(path) {
  if (typeof path !== "string" || !path || path.length > 1024 || /[\\\p{Cc}\p{Cs}]/u.test(path)) return;
  const parts = [];
  for (const part of (path.startsWith("/") ? path : dir + "/" + path).split("/")) {
    if (!part || part === ".") continue;
    if (part === "..") { if (!parts.pop()) return; }
    else parts.push(part);
  }
  return parts.join("/");
}
addEventListener("message", async ({source, data}) => {
  if (source !== document.querySelector("iframe")?.contentWindow || !data || requests >= 500) return;
  const {agentenv, harbor, id, type} = data;
  if (!((agentenv === 1 && harbor === undefined) || (harbor === 1 && agentenv === undefined))) return;
  if (!Number.isFinite(id) && !(typeof id === "string" && id.length && id.length <= 1024)) return;
  const tag = harbor ? {harbor: 1} : {agentenv: 1};
  const reply = (payload, transfer = []) => source.postMessage({...tag, id, type, ...payload}, "*", transfer);
  requests++;
  if (type === "hello") return reply({ok: true});
  if (type === "list_files") return reply({ok: true, files});
  if (type !== "file") return;
  const path = resolve(data.path), file = byPath.get(path);
  if (!file) return reply({ok: false, error: "File unavailable"});
  if (active >= 4 || !remaining) return reply({ok: false, error: "Read limit exceeded"});
  active++;
  try {
    const res = await fetch("/file/" + encodeURIComponent(path));
    if (!res.ok) throw Error();
    const bytes = await res.arrayBuffer();
    if (bytes.byteLength > remaining) throw Error();
    remaining -= bytes.byteLength;
    reply({ok: true, path, contentType: file.contentType, bytes}, [bytes]);
  } catch {
    reply({ok: false, error: "Could not read file within the preview limits"});
  } finally {
    active--;
  }
});
</script>
<iframe src="/page.html" sandbox="allow-scripts"></iframe>"""


def _read_page(url: str) -> bytes | None:
    try:
        with _owned_store(url).open(url) as stream:
            data = stream.read(MAX_PREVIEW_BYTES + 1)
            if len(data) <= MAX_PREVIEW_BYTES:
                return data
    except Exception:
        logger.debug("Cannot read preview file", exc_info=True)
    return None


def _handler(
    page: bytes,
    files: list[dict],
    directory: str,
    context: contextvars.Context,
) -> type[BaseHTTPRequestHandler]:
    paths = {file["filename"]: file for file in files}
    scope = {"dir": directory, "files": [{"path": path, "contentType": file.get("content_type")}
                                         for path, file in paths.items()]}
    harness = _HARNESS.replace("__SCOPE__", json.dumps(scope).replace("<", r"\u003c")).encode()

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def do_GET(self):
            if self.headers.get("Host") != f"127.0.0.1:{self.server.server_port}":
                return self.send_error(403)
            if self.path == "/harness.html":
                return self.send(harness, "text/html; charset=utf-8", {
                    "Content-Security-Policy": "default-src 'none'; script-src 'unsafe-inline'; "
                                               "style-src 'unsafe-inline'; frame-src 'self'; connect-src 'self'; "
                                               "frame-ancestors 'none'",
                })
            if self.path == "/page.html":
                return self.send(page, "text/html; charset=utf-8", preview_headers())
            if self.path.startswith("/file/"):
                path = unquote(self.path.removeprefix("/file/"))
                try:
                    validate_file_path(path)
                except ValueError:
                    return self.send_error(404)
                url = paths.get(path, {}).get("object_url")
                if url and (data := context.copy().run(_read_page, url)) is not None:
                    return self.send(data, "application/octet-stream", {"X-Content-Type-Options": "nosniff"})
            self.send_error(404)

        def send(self, body: bytes, content_type: str, headers: dict[str, str]):
            self.send_response(200)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            for key, value in headers.items():
                self.send_header(key, value)
            self.end_headers()
            self.wfile.write(body)

    return Handler


def _capture(chrome: str, url: str, files: list[dict], directory: str) -> bytes | None:
    page = _read_page(url)
    if not page:
        return None
    ctx = contextvars.copy_context()
    try:
        with _CAPTURE_SLOTS, tempfile.TemporaryDirectory() as tmp, ThreadingHTTPServer(
            ("127.0.0.1", 0), _handler(page, files, directory, ctx)
        ) as server:
            thread = threading.Thread(target=server.serve_forever, args=(0.05,), daemon=True)
            thread.start()
            try:
                address = f"127.0.0.1:{server.server_port}"
                output = Path(tmp) / "preview.png"
                subprocess.run([
                    chrome, "--headless=new", "--disable-gpu", "--no-sandbox", "--hide-scrollbars",
                    "--window-size=1280,720", "--virtual-time-budget=3000", "--no-first-run",
                    "--disable-background-networking", "--disable-extensions", "--disable-sync",
                    "--force-webrtc-ip-handling-policy=disable_non_proxied_udp",
                    "--proxy-server=http://127.0.0.1:0", f"--proxy-bypass-list=<-loopback>;{address}",
                    f"--user-data-dir={tmp}/profile", f"--screenshot={output}", f"http://{address}/harness.html",
                ], timeout=10, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
                data = output.read_bytes()
                if data.startswith(b"\x89PNG"):
                    return data
            finally:
                server.shutdown()
                thread.join()
    except (OSError, subprocess.SubprocessError):
        logger.debug("Cannot capture thumbnail", exc_info=True)
    return None


def _label(value: str, limit: int) -> str:
    text = " ".join(value.split())
    text = re.sub(r"[^\x20-\ud7ff\ue000-\ufffd\U00010000-\U0010ffff]", "", text)
    return escape(text if len(text) <= limit else text[:limit - 1] + "…")


def _count(n: int, noun: str) -> str:
    return f"{n} {noun}" if n == 1 else f"{n} {noun}s"


def _card(doc: dict, title: str, description: str) -> bytes:
    services = doc.get("services", [])
    files = [f for f in doc.get("files", []) if not f["filename"].startswith("view/")]
    if "services" in doc:
        kind = "Environment"
        count = _count(len(services), "service")
        rows = [(s["service_name"], _count(len(s["files"]), "file")) for s in services[:4]]
    else:
        kind = "View" if doc.get("type") == "view" else "File universe"
        count = _count(len(files), "file")
        rows = [(f["filename"], Path(f["filename"]).suffix[1:].upper() or "FILE") for f in files[:4]]
    svg = [f"""<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 640 360" width="640" height="360">
<rect x=".5" y=".5" width="639" height="359" rx="12" fill="#fafafa" stroke="#e5e5e5"/>
<g font-family="Inter, system-ui, sans-serif" font-size="14" fill="#525252">
  <rect x="28" y="24" width="132" height="28" rx="14" fill="white" stroke="#e5e5e5"/>
  <text x="94" y="43" text-anchor="middle" font-weight="500">{kind}</text>
  <rect x="170" y="24" width="124" height="28" rx="14" fill="#efefef"/>
  <text x="232" y="43" text-anchor="middle">{count}</text>
  <text x="28" y="92" font-size="27" font-weight="600" fill="#171717">{_label(title, 36)}</text>
  <text x="28" y="120" font-size="16">{_label(description, 64)}</text>"""]
    for i, (name, detail) in enumerate(rows):
        svg.append(f"""<g transform="translate(28 {145 + i * 48})">
  <rect width="584" height="40" rx="7" fill="white" stroke="#e5e5e5"/>
  <rect x="16" y="16" width="8" height="8" rx="2" fill="#a3a3a3"/>
  <text x="36" y="26" font-size="16" fill="#262626">{_label(name, 43)}</text>
  <text x="568" y="25" text-anchor="end" fill="#737373">{_label(detail, 12)}</text>
</g>""")
    return ("".join(svg) + "</g></svg>").encode()


def _cached(store: ObjectStore, key: str) -> bytes | None:
    try:
        return store.read(key)
    except ObjectNotFoundError:
        return None
    except Exception:
        logger.debug("Cannot read cached thumbnail", exc_info=True)
        return None


@router.get("/{entity_id}/thumbnail")
def latest_thumbnail(entity_id: EntityId) -> Response:
    return _thumbnail(entity_id, None)


@router.get("/{entity_id}/versions/{version}/thumbnail")
def thumbnail(entity_id: EntityId, version: int) -> Response:
    return _thumbnail(entity_id, version)


def _thumbnail(entity_id: str, version: int | None) -> Response:
    store = docs()
    artifact = _resolve_doc(store, "artifacts", {"id": entity_id, "version": version})
    if artifact is None:
        raise HTTPException(status_code=404, detail=f"Artifact {entity_id} not found")
    doc = enrich_universe(dict(artifact), store, "artifacts")
    metadata = doc.get("metadata") or {}
    title = str(doc.get("title") or metadata.get("title") or metadata.get("label") or entity_id)
    description = str(doc.get("description") or metadata.get("description") or "")
    digest = _content_hash(doc, title, description)
    if explicit := _explicit(doc, digest):
        return explicit
    objects = get_config().get_object_store()
    safe_id = re.sub(r"[^a-zA-Z0-9_-]", "_", entity_id)[:160]
    key = f"thumbnails/{safe_id}/v{doc['version']}/{digest}"
    if png := _cached(objects, key + ".png"):
        return _response(png, _PNG, digest)
    source = _source(doc)
    chrome = _chrome() if source else None
    # A machine that gains Chromium can replace a no-browser card without retrying failed captures on every read.
    fallback = key + (".failed.svg" if chrome else ".svg")
    if svg := _cached(objects, fallback):
        return _response(svg, _SVG, digest)
    png = _capture(chrome, *source) if chrome and source else None
    data, media_type, target = (png, _PNG, key + ".png") if png else (_card(doc, title, description), _SVG, fallback)
    try:
        objects.put(target, data, content_type=media_type)
    except Exception:
        logger.debug("Cannot cache thumbnail", exc_info=True)
    return _response(data, media_type, digest)
