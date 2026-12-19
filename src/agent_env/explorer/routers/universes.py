"""Expand a Universe on the artifact detail route, keeping its optional view beside its files."""

from __future__ import annotations

from agent_env.artifact.registry import canonical_type
from agent_env.explorer.routers.common import _file_entry, _ref_id_version, _resolve_doc

_UNIVERSE_FILE_TYPES = {"file_artifact_universe"}
_UNIVERSE_ENVIRONMENT_TYPES = {"environment_universe"}


def _environment_files(store, collection: str, environment: dict) -> list[dict]:
    """An environment's files at their paths within it: by path when it holds several, else its one file at its
    filename, as ``environment_universe_folder`` writes them."""
    if environment.get("file_artifact_refs") is not None:
        return [_file_entry(store, collection, path, ref) for path, ref in environment["file_artifact_refs"].items()]
    ref = environment.get("file_artifact_ref") or environment.get("file_artifact_id")
    return [_file_entry(store, collection, None, ref)] if ref else []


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
        refs = doc.get("service_artifact_refs")
        if not refs:
            refs = [{"id": sid} for sid in (doc.get("service_artifact_ids") or [])]
        services = []
        for ref in refs:
            sa = _resolve_doc(store, collection, ref)
            rid, ver = _ref_id_version(ref)
            services.append({
                "service_name": (sa.get("service_name") if sa else None) or rid,
                "artifact_id": rid,
                "version": ver,
                "files": _environment_files(store, collection, sa) if sa else [],
            })
        doc["services"] = services
        metadata = doc.get("metadata_refs") or doc.get("metadata") or {}
        doc["metadata_files"] = [{"key": key, **_file_entry(store, collection, None, ref, key)}
                                 for key, ref in metadata.items()]
    return doc
