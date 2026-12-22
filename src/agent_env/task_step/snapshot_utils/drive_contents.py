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
from typing import TYPE_CHECKING, Optional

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
_COPIES = "_agentenv_carried"
_INDEX = "index/content_text.jsonl"
_CHUNK = 1 << 20


@dataclass
class Carried:
    """What ``carry_into`` wrote: a zip bundle with the source's bytes, or (no source zip) the export marked."""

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
    """Write ``json_path``'s Drive export as a bundle at ``zip_path`` with ``source``'s bytes; None if not a Drive export."""
    with open(json_path, encoding="utf-8") as f:
        export = json.load(f)
    files = export.get("drive_files") if isinstance(export, dict) else None
    if not isinstance(files, list):
        return None
    rows = [row for row in files if isinstance(row, dict) and isinstance(row.get("id"), str)]
    # A server that names contents by sha256 names every file it holds bytes for; an older one gives only sizes.
    by_hash = any(isinstance(row.get(HASH_KEY), str) for row in rows)
    with tempfile.TemporaryDirectory() as tmp:
        bundle, label = _source_bundle(environment_name, source, os.path.join(tmp, "source.zip"))
        if bundle is None:
            carried = Carried(False, label, missing={row["id"]: NO_SOURCE for row in rows if _has_contents(row, by_hash)})
            if carried.missing:
                for row in rows:
                    if row["id"] in carried.missing:
                        row[MISSING_KEY] = NO_SOURCE
                with open(json_path, "w", encoding="utf-8") as f:
                    json.dump(export, f, default=str)
        else:
            with zipfile.ZipFile(bundle) as src:
                carried = Carried(True, label, *_write_bundle(export, rows, by_hash, src, zip_path))
    if carried.missing:
        logger.warning(f"{environment_name}: {len(carried.missing)} files have no contents in the snapshot, marked "
                       f"{MISSING_KEY}: {dict(list(carried.missing.items())[:10])}")
    return carried


def _source_bundle(environment_name: str, source: Optional[EnvironmentArtifact],
                   dest: str) -> tuple[Optional[str], str]:
    """``source``'s one data zip downloaded to ``dest``, and what it is; (None, why) without a readable one."""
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
            zf.getinfo("data.json")
    except Exception as e:  # noqa: BLE001 - an unreadable source leaves the export marked, never fails the snapshot
        logger.warning(f"{environment_name}: source {source.id}'s data zip is unreadable: {e!r}")
        return None, f"source {source.id}, whose data zip is unreadable"
    return dest, f"{files[0].id} v{files[0].version}"


def _write_bundle(export: dict, rows: list[dict], by_hash: bool, src: zipfile.ZipFile,
                  zip_path: str) -> tuple[int, dict[str, str]]:
    """Write ``export`` as ``data.json`` beside the ``root/`` bytes of ``src`` it matches; (carried, missing by id)."""
    members = {info.filename: info for info in src.infolist() if not info.is_dir()}
    source_rows = [row for row in json.loads(src.read("data.json")).get("drive_files") or [] if isinstance(row, dict)]
    paths = {row["id"]: row["content_path"] for row in source_rows
             if isinstance(row.get("content_path"), str) and f"root/{row['content_path']}" in members}
    source_ids = {row.get("id") for row in source_rows}
    by_size: dict[int, list[str]] = {}
    for path in sorted(set(paths.values())):
        by_size.setdefault(members[f"root/{path}"].file_size, []).append(path)
    digests: dict[str, str] = {}

    def digest(path: str) -> str:
        if path not in digests:
            sha = hashlib.sha256()
            with src.open(members[f"root/{path}"]) as f:
                while chunk := f.read(_CHUNK):
                    sha.update(chunk)
            digests[path] = sha.hexdigest()
        return digests[path]

    copies: dict[str, zipfile.ZipInfo] = {}
    carried, missing = 0, {}
    for row in rows:
        fid, size, path = row["id"], _size(row), paths.get(row["id"])
        if by_hash:
            sha = row.get(HASH_KEY)
            if not isinstance(sha, str):
                continue
            sha = sha.lower()
            if path is None or digest(path) != sha:
                # A copy made during the run has a new id and its original's bytes.
                same = next((p for p in by_size.get(size, []) if digest(p) == sha), None)
                path = same and f"{_COPIES}/{hashlib.sha256(fid.encode()).hexdigest()[:16]}/{PurePosixPath(same).name}"
                if path:
                    copies[f"root/{path}"] = members[f"root/{same}"]
        elif path is not None and size not in (None, members[f"root/{path}"].file_size):
            path = None
        elif path is None and (fid in source_ids or not size):
            continue
        if path is None:
            missing[fid] = row[MISSING_KEY] = NEW if fid not in source_ids else CHANGED
            continue
        row["content_path"] = path
        copies.setdefault(f"root/{path}", members.get(f"root/{path}"))
        carried += 1
    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED, allowZip64=True) as out:
        out.writestr("data.json", json.dumps(export, default=str))
        for arcname, info in copies.items():
            _copy(src, info, out, arcname)
        if _INDEX in members:
            _copy(src, members[_INDEX], out, _INDEX)
    return carried, missing


def _copy(src: zipfile.ZipFile, info: zipfile.ZipInfo, out: zipfile.ZipFile, arcname: str) -> None:
    target = zipfile.ZipInfo(arcname, date_time=info.date_time)
    target.compress_type, target.file_size, target.external_attr = info.compress_type, info.file_size, info.external_attr
    with src.open(info) as r, out.open(target, "w") as w:
        shutil.copyfileobj(r, w, _CHUNK)


def _size(row: dict) -> Optional[int]:
    try:
        return int(row["size"])
    except (KeyError, TypeError, ValueError):
        return None


def _has_contents(row: dict, by_hash: bool) -> bool:
    return isinstance(row.get(HASH_KEY), str) if by_hash else (_size(row) or 0) > 0
