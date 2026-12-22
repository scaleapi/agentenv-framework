"""Expand a Universe on the artifact detail route, keeping its optional view beside its files."""

from __future__ import annotations

import re

from agent_env.artifact.registry import canonical_type
from agent_env.explorer.routers.common import _file_entry, _ref_id_version, _resolve_doc
from agent_env.store import Filter

_UNIVERSE_FILE_TYPES = {"file_artifact_universe"}
_UNIVERSE_ENVIRONMENT_TYPES = {"environment_universe"}


def _environment_files(store, collection: str, environment: dict) -> list[dict]:
    """An environment's files at their paths within it: by path when it holds several, else its one file at its
    filename, as ``environment_universe_folder`` writes them."""
    if environment.get("file_artifact_refs") is not None:
        return [_file_entry(store, collection, path, ref) for path, ref in environment["file_artifact_refs"].items()]
    ref = environment.get("file_artifact_ref") or environment.get("file_artifact_id")
    return [_file_entry(store, collection, None, ref)] if ref else []


def html_file(files: list[dict], *, exclude_view: bool = False) -> dict | None:
    """Prefer a root index.html to the first available HTML page."""
    first = None
    for file in files:
        path = file["filename"].lower()
        if not file["object_url"] or (exclude_view and path.startswith("view/")):
            continue
        if path == "index.html":
            return file
        if first is None and path.endswith((".html", ".htm")):
            first = file
    return first


def _renderer(store, env: dict | None, files: list[dict]) -> dict | None:
    if not env:
        return None
    ref = env.get("renderer")
    if not isinstance(ref, str) or not ref.strip():
        return None
    info = {"ref": ref, "env_id": env.get("id"), "env_version": env.get("version")}
    page = next((file for file in files if file["filename"] == ref), None)
    if page is None:
        pin = re.fullmatch(r"(.+)[:@]([0-9]+)", ref)
        target = {"id": pin[1], "version": int(pin[2])} if pin else ref
        artifact = _resolve_doc(store, "artifacts", target)
        if not artifact:
            return None
        kind = canonical_type(artifact.get("type", ""))
        if kind == "view":
            return {**info, "kind": "view", "filename": None, "object_url": None}
        if kind == "file":
            page = {"filename": artifact.get("filename"),
                    "object_url": artifact.get("s3_url") or artifact.get("object_url")}
        elif kind == "file_artifact_universe":
            page = html_file(enrich_universe(dict(artifact), store, "artifacts")["files"])
    if not page or not page["object_url"]:
        return None
    return {**info, "kind": "html", "filename": page["filename"], "object_url": page["object_url"]}


def _environments_by_name(store) -> dict[str, dict]:
    names = {}
    for env in store.latest_per_id("envs", Filter({})):
        for key in ("environment_name", "service_name", "id"):
            if name := env.get(key):
                names.setdefault(name, env)
    return names


def enrich_universe(doc: dict, store, collection: str) -> dict:
    """Resolve a universe's artifact refs into the ``files``, ``services`` and ``metadata_files`` arrays the UI renders.

    Each file's ``object_url`` is the FileArtifact's seam location, served via /objects/content.
    """
    t = doc.get("type")
    if collection == "artifacts" and isinstance(t, str):
        t = canonical_type(t)
    if t in _UNIVERSE_FILE_TYPES:
        doc.setdefault("view", None)
        refs = doc.get("file_artifact_refs") or doc.get("file_artifact_ids") or {}
        doc["files"] = [_file_entry(store, collection, filename, ref) for filename, ref in refs.items()]
    elif t in _UNIVERSE_ENVIRONMENT_TYPES:
        refs = doc.get("service_artifact_refs") or doc.get("environment_artifact_refs")
        if not refs:
            refs = [{"id": sid} for sid in (doc.get("service_artifact_ids") or [])]
        services = []
        by_name = None
        for ref in refs:
            sa = _resolve_doc(store, collection, ref) or {}
            rid, ver = _ref_id_version(ref)
            name = sa.get("service_name") or sa.get("environment_name") or rid
            files = _environment_files(store, collection, sa)
            environment_ref = sa.get("environment_ref")
            env = None
            if environment_ref is not None:
                env = _resolve_doc(store, "envs", environment_ref)
            elif sa:
                if by_name is None:
                    by_name = _environments_by_name(store)
                env = by_name.get(name)
            services.append({
                "service_name": name,
                "environment_name": name,
                "environment_ref": environment_ref,
                "renderer": _renderer(store, env, files),
                "artifact_id": rid,
                "version": ver,
                "files": files,
            })
        doc["services"] = services
        metadata = doc.get("metadata_refs") or doc.get("metadata") or {}
        doc["metadata_files"] = [{"key": key, **_file_entry(store, collection, None, ref, key)}
                                 for key, ref in metadata.items()]
    return doc
