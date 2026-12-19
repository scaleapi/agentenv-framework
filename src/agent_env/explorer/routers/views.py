"""Views: a view reference resolved to the document the explorer's view host draws."""

from __future__ import annotations

from typing import Optional

from fastapi import APIRouter, HTTPException

from agent_env.artifact.artifacts.view import ViewArtifact
from agent_env.explorer.entity_ids import EntityId

# Prefix hardcoded (not imported from app) to avoid a router->app import cycle.
router = APIRouter(prefix="/api/v1/views", tags=["views"])


def split_ref(ref: str) -> tuple[str, Optional[int]]:
    """A view reference as the framework writes one: a bare id, the latest version when read, or ``id:version``."""
    head, sep, tail = ref.rpartition(":")
    if sep and head and tail.isdigit():
        return head, int(tail)
    return ref, None


@router.get("/{ref}", summary="Get a view document")
def get_view(ref: EntityId) -> dict:
    """The view ``ref`` names, at the version it pins or else its latest, with its script inlined."""
    view_id, version = split_ref(ref)
    try:
        view = ViewArtifact.get(view_id, version)
    except TypeError:
        raise HTTPException(status_code=404, detail=f"artifact {view_id!r} is not a view") from None
    return {
        "ref": ref,
        "id": view.id,
        "version": view.version,
        "title": view.title,
        "entry": view.entry,
        "document": view.document(),
    }
