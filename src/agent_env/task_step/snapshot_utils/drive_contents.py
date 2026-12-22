"""File bytes for a universe built from gdrive's ``/export-state``, which names each file's contents only by sha256."""
from __future__ import annotations

import hashlib
import json
import logging
import os
import shutil
import tempfile
import zipfile
from dataclasses import dataclass, field
from pathlib import PurePosixPath
from typing import TYPE_CHECKING, Any, Optional

if TYPE_CHECKING:
    from agent_env.artifact import EnvironmentArtifact

logger = logging.getLogger(__name__)

# Environments whose JSON export names file contents without their bytes, which their data zip holds.
CARRIES_CONTENTS = frozenset({"gdrive"})
# An exported file row's lower-case hex sha256 of its stored bytes, beside its size.
HASH_KEY = "sha256"
# Set on an exported file row whose contents the built universe holds no bytes for, to the reason.
MISSING_KEY = "agentenvContentsMissing"
CHANGED = "changed since the source universe"
NEW = "not in the source universe"
NO_SOURCE = "no source universe data zip to carry it from"
SOURCE_LACKS = "the source universe holds no bytes for it"
UNREADABLE = "its bytes in the source universe's data zip are unreadable"
UNBUNDLED = "the source universe's bytes could not be written into the bundle"
_COPIES = "_agentenv_carried"
# gdrive's carried text: a header line, then a ``{"path", "mime", "crc32", "text"}`` line per text extracted from root/<path>.
_INDEX = "index/content_text.jsonl"
_CHUNK = 1 << 20


@dataclass
class Carried:
    """What ``carry_into`` wrote: a zip bundle with the source's bytes, or (no source zip it could bundle) the export
    marked."""

    bundled: bool
    source: str
    carried: int = 0
    missing: dict[str, str] = field(default_factory=dict)

    def describe(self) -> str:
        marked = f", {len(self.missing)} marked {MISSING_KEY}" if self.missing else ""
        if not self.bundled:
            return f"; no file contents carried ({self.source}){marked}"
        return f"; contents of {self.carried} files carried from {self.source}{marked}"


def carries_contents(environment_name: str) -> bool:
    return environment_name in CARRIES_CONTENTS


def carry_into(environment_name: str, json_path: str, source: Optional[EnvironmentArtifact],
               zip_path: str) -> Optional[Carried]:
    """Write ``json_path``'s Drive export as a bundle at ``zip_path`` with ``source``'s bytes; None if not a Drive export.

    A source or a bundle it can't read or write leaves the export JSON with each file that has contents marked."""
    export = _drive_export(environment_name, json_path)
    if export is None:
        return None
    rows = [row for row in export["drive_files"] if _is_file_row(row)]
    # A server that names contents by sha256 names every file it holds bytes for; an older one gives only sizes.
    by_hash = any(isinstance(row.get(HASH_KEY), str) for row in rows)
    carried, reason = None, NO_SOURCE
    with tempfile.TemporaryDirectory() as tmp:
        bundle = os.path.join(tmp, "source.zip")
        source_rows, label = _source_bundle(environment_name, source, bundle)
        if source_rows is not None:
            try:
                with zipfile.ZipFile(bundle) as src:
                    carried = Carried(True, label, *_write_bundle(export, by_hash, src, source_rows, zip_path))
            except Exception as e:  # noqa: BLE001 - a bundle that can't be written leaves the export marked, never fails the snapshot
                logger.warning(f"{environment_name}: the bundle of {label}'s bytes could not be written: {e!r}", exc_info=True)
                if os.path.isfile(zip_path):
                    os.unlink(zip_path)
                label, reason = f"{label}, whose bytes could not be bundled", UNBUNDLED
    if carried is None:
        carried = Carried(False, label, missing={row["id"]: reason for row in rows if _has_contents(row)})
        if carried.missing:
            for row in rows:
                if row["id"] in carried.missing:
                    row[MISSING_KEY] = reason
            with open(json_path, "w", encoding="utf-8") as f:
                json.dump(export, f, default=str)
    if carried.missing:
        logger.warning(f"{environment_name}: {len(carried.missing)} files have no contents in the snapshot, marked "
                       f"{MISSING_KEY}: {dict(list(carried.missing.items())[:10])}")
    return carried


def _drive_export(environment_name: str, json_path: str) -> Optional[dict[str, Any]]:
    """The export at ``json_path`` when it is a Drive export; None for any other JSON, or a body that is not JSON."""
    try:
        with open(json_path, encoding="utf-8") as f:
            export = json.load(f)
    except ValueError as e:  # not JSON, or not UTF-8: stored as it came, never fails the snapshot
        logger.warning(f"{environment_name}: the export is not JSON, so it is stored as it came: {e}")
        return None
    return export if isinstance(export, dict) and isinstance(export.get("drive_files"), list) else None


def _source_bundle(environment_name: str, source: Optional[EnvironmentArtifact],
                   dest: str) -> tuple[Optional[dict[str, dict]], str]:
    """``source``'s one data zip downloaded to ``dest`` and its ``data.json`` file rows by id, and what it is; (None,
    why) without a readable one."""
    from agent_env.store import get_config

    if source is None:
        return None, "no source universe"
    try:
        files = list(source.get_file_artifacts().values())
        if len(files) != 1 or not files[0].filename.endswith(".zip"):
            return None, f"source {source.id}, which holds no data zip"
        url = files[0].object_url
        get_config().get_object_store_at(url).download_to_file(url, dest)
        with zipfile.ZipFile(dest) as zf:
            data = json.loads(zf.read("data.json"))
        listed = (data.get("drive_files") or []) if isinstance(data, dict) else None
        if not isinstance(listed, list):
            raise ValueError("its data.json lists no drive_files")
    except Exception as e:  # noqa: BLE001 - an unreadable source leaves the export marked, never fails the snapshot
        logger.warning(f"{environment_name}: source {source.id}'s data zip is unreadable: {e!r}")
        return None, f"source {source.id}, whose data zip is unreadable"
    return {row["id"]: row for row in listed if _is_file_row(row)}, f"{files[0].id} v{files[0].version}"


def _write_bundle(export: dict[str, Any], by_hash: bool, src: zipfile.ZipFile, source_rows: dict[str, dict],
                  zip_path: str) -> tuple[int, dict[str, str]]:
    """Write ``export`` as ``data.json`` beside the ``root/`` bytes of ``src`` it matches and their carried text;
    (carried, missing by id). ``export`` itself is left as it came."""
    members = {info.filename: info for info in src.infolist() if not info.is_dir()}
    paths = {fid: row["content_path"] for fid, row in source_rows.items()
             if isinstance(row.get("content_path"), str) and f"root/{row['content_path']}" in members}
    by_size: dict[int, list[str]] = {}
    for path in sorted(set(paths.values())):
        by_size.setdefault(members[f"root/{path}"].file_size, []).append(path)
    digests: dict[str, Optional[str]] = {}

    def digest(path: str) -> Optional[str]:
        """``root/<path>``'s sha256, its bytes read through their CRC check; None when they can't be read."""
        if path not in digests:
            digests[path] = _read_through(src, members[f"root/{path}"])
        return digests[path]

    copies: dict[str, zipfile.ZipInfo] = {}
    carried, missing, written = 0, {}, []
    for row in export["drive_files"]:
        if not _is_file_row(row):
            written.append(row)
            continue
        fid, size, own, path, why = row["id"], _size(row), paths.get(row["id"]), None, None
        # A row naming no contents is kept as it is, unless its size is to be checked against the source's bytes.
        if not _has_contents(row) and (by_hash or own is None):
            written.append(row)
            continue
        sha = row[HASH_KEY].lower() if isinstance(row.get(HASH_KEY), str) else None
        if by_hash:
            # With no sha256, gdrive holds no bytes for this file: none are carried.
            if sha is not None and own is not None and digest(own) == sha:
                path = own
            elif sha is not None and (same := next((p for p in by_size.get(size, []) if digest(p) == sha), None)):
                # A copy made during the run has a new id and its original's bytes.
                path = f"{_COPIES}/{hashlib.sha256(fid.encode()).hexdigest()[:16]}/{PurePosixPath(same).name}"
                copies[f"root/{path}"] = members[f"root/{same}"]
            elif sha is not None and own is not None and digest(own) is None:
                why = UNREADABLE
        elif own is not None and size in (None, members[f"root/{own}"].file_size):
            path, why = (own, None) if digest(own) is not None else (None, UNREADABLE)
        if path is None:
            missing[fid] = why or _unmatched(fid, own, source_rows)
            written.append({**row, MISSING_KEY: missing[fid]})
            continue
        if path == own:
            copies.setdefault(f"root/{own}", members[f"root/{own}"])
        written.append({**row, "content_path": path})
        carried += 1
    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED, allowZip64=True) as out:
        out.writestr("data.json", json.dumps({**export, "drive_files": written}, default=str))
        for arcname, info in copies.items():
            _copy(src, info, out, arcname)
        index = members.get(_INDEX)
        if index is not None and _read_through(src, index) is not None:
            _copy_index(src, index, out, copies)
    return carried, missing


def _unmatched(fid: str, own: Optional[str], source_rows: dict[str, dict]) -> str:
    """Why a file with contents takes no bytes from the source: not in it, no bytes for it there, or other bytes."""
    if fid not in source_rows:
        return NEW
    if own is None and _declares_contents(source_rows[fid]):
        return SOURCE_LACKS
    return CHANGED


def _read_through(src: zipfile.ZipFile, info: zipfile.ZipInfo) -> Optional[str]:
    """The sha256 of ``info``'s bytes, read to the end so the zip checks their CRC; None when they can't be read."""
    sha = hashlib.sha256()
    try:
        with src.open(info) as f:
            while chunk := f.read(_CHUNK):
                sha.update(chunk)
    except Exception as e:  # noqa: BLE001 - damaged bytes (CRC, compression, a cut stream) leave that member out, never fail the snapshot
        logger.warning(f"{info.filename} in the source data zip is unreadable: {e!r}")
        return None
    return sha.hexdigest()


def _copy(src: zipfile.ZipFile, info: zipfile.ZipInfo, out: zipfile.ZipFile, arcname: str) -> None:
    target = zipfile.ZipInfo(arcname, date_time=info.date_time)
    target.compress_type, target.file_size, target.external_attr = info.compress_type, info.file_size, info.external_attr
    with src.open(info) as r, out.open(target, "w") as w:
        shutil.copyfileobj(r, w, _CHUNK)


def _copy_index(src: zipfile.ZipFile, info: zipfile.ZipInfo, out: zipfile.ZipFile,
                copies: dict[str, zipfile.ZipInfo]) -> None:
    """Copy the text index's header and the text of the bytes ``copies`` carries, under each path the bundle stores
    them at: a file the bundle leaves out leaves its text out too."""
    carried_as: dict[str, list[str]] = {}
    for arcname, member in copies.items():
        carried_as.setdefault(member.filename.removeprefix("root/"), []).append(arcname.removeprefix("root/"))
    target = zipfile.ZipInfo(_INDEX, date_time=info.date_time)
    target.compress_type, target.external_attr = info.compress_type, info.external_attr
    with src.open(info) as r, out.open(target, "w", force_zip64=True) as w:
        if header := r.readline():
            w.write(_line(header))
        for line in r:
            try:
                entry = json.loads(line)
                stored_at = carried_as.get(entry["path"], [])
            except (ValueError, KeyError, TypeError):
                continue  # names no path the bundle carries
            for path in stored_at:
                w.write(_line(line) if path == entry["path"] else (json.dumps({**entry, "path": path}) + "\n").encode())


def _line(line: bytes) -> bytes:
    return line if line.endswith(b"\n") else line + b"\n"


def _size(row: dict) -> Optional[int]:
    try:
        return int(row["size"])
    except (KeyError, TypeError, ValueError):
        return None


def _is_file_row(row: Any) -> bool:
    return isinstance(row, dict) and isinstance(row.get("id"), str)


def _has_contents(row: dict) -> bool:
    """An exported row names stored bytes by sha256, or a size: gdrive leaves both out for a folder and a byteless file."""
    return isinstance(row.get(HASH_KEY), str) or (_size(row) or 0) > 0


def _declares_contents(row: dict) -> bool:
    """A source row says its file has contents: a path to its bytes, a hash or size, or a mark that it lost them."""
    return bool(row.get("content_path")) or MISSING_KEY in row or _has_contents(row)
