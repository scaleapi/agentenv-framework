"""The caller as the explorer's identity resolver names it."""

from __future__ import annotations

from fastapi import APIRouter, Depends

from agent_env.explorer.identity import Identity, caller

# Prefix hardcoded (not imported from app) to avoid a router->app import cycle.
router = APIRouter(prefix="/api/v1", tags=["identity"])


@router.get("/me", summary="Get Caller")
async def me(identity: Identity = Depends(caller)) -> dict:
    """Who this request's caller is: ``id``, ``tenant``, ``groups`` and ``kind`` (``person`` or ``service``)."""
    return identity.to_dict()
