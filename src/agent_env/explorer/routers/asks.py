"""Human asks: the A2A endpoint a run asks a person through, and the routes a person answers them by.

``[conversations] default_human_a2a_url`` names ``/api/v1/human`` of this explorer; ``deploy_human_agent`` registers
``.../instance/{instance_id}`` under it, so each ask is the run's. Its JSON-RPC (``/a2a``, as the framework's senders
post) takes ``message/send``, which stores a working task and returns it at once, ``tasks/get`` and ``tasks/cancel``;
its card is at ``/.well-known/agent.json``. ``GET /api/v1/asks`` lists the asks that wait and ``POST
/api/v1/asks/{ask_id}/reply`` answers one. Every route takes its caller from the identity resolver; for one that needs a
credential, the framework's own requests here carry ``[conversations.default_human_a2a_headers]``.
"""

from __future__ import annotations

from typing import Any, Callable, Optional

from fastapi import APIRouter, Depends, HTTPException, Query, Request
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field

from agent_env.explorer.ask_store import COMPLETED, ReplyOutcome, get_ask_store
from agent_env.explorer.identity import Identity, caller
from agent_env.explorer.openapi_docs import package_version
from agent_env.explorer.routers.common import PaginatedResponse
from agent_env.task.store import find_task_instance

# Prefixes hardcoded (not imported from app) to avoid a router->app import cycle.
router = APIRouter(prefix="/api/v1/asks", tags=["asks"])
human_router = APIRouter(prefix="/api/v1/human", tags=["human"])

# JSON-RPC's and A2A's error codes.
PARSE_ERROR, INVALID_REQUEST, METHOD_NOT_FOUND, INVALID_PARAMS = -32700, -32600, -32601, -32602
TASK_NOT_FOUND, TASK_NOT_CANCELABLE = -32001, -32002

_ASK_FIELDS = ("ask_id", "instance_id", "run_id", "task_id", "context_id", "text", "state", "asked_at", "asked_by",
               "asked_by_tenant", "asked_by_kind", "reply", "answered_by", "answered_by_tenant", "answered_by_kind",
               "answered_at", "canceled_at")


def ask_view(record: dict) -> dict:
    """An ask as the routes give it: its fields, with the asked message's ``parts``."""
    return {**{key: record.get(key) for key in _ASK_FIELDS}, "parts": record["message"].get("parts") or []}


# --- the asks -----------------------------------------------------------------------------------------------------


@router.get("", response_model=PaginatedResponse, summary="List Asks")
def list_asks(
    instance_id: Optional[str] = Query(None, description="Only the asks of this run's instance."),
    limit: int = Query(50, ge=1, le=500),
    offset: int = Query(0, ge=0),
    identity: Identity = Depends(caller),
) -> PaginatedResponse:
    """The asks that wait for a person, newest first, each with its instance, run, text and since when."""
    records = get_ask_store().waiting(instance_id)
    page = records[offset:offset + limit]
    return PaginatedResponse(items=[ask_view(r) for r in page], total=len(records), limit=limit, offset=offset,
                             has_more=offset + len(page) < len(records))


@router.get("/{ask_id}", summary="Get Ask")
def get_ask(ask_id: str, identity: Identity = Depends(caller)) -> dict:
    """One ask in any state, with its reply once answered."""
    record = get_ask_store().get(ask_id)
    if record is None:
        raise HTTPException(status_code=404, detail=f"no ask {ask_id!r}")
    return ask_view(record)


class ReplyRequest(BaseModel):
    """A reply, as ``text`` or as A2A message ``parts``, one of them. Who answers is the caller the identity resolver
    names; any other field naming one is ignored."""

    text: Optional[str] = None
    parts: Optional[list[dict[str, Any]]] = Field(None, description="A2A message parts, such as text and data parts.")


@router.post("/{ask_id}/reply", summary="Reply To Ask")
def reply_to_ask(ask_id: str, body: ReplyRequest, identity: Identity = Depends(caller)) -> dict:
    """Answer an ask that waits, completing its A2A task: 200 with the ask; 404 for no such ask; 409
    ``already_answered`` (with who and when) or ``not_waiting`` (its asker cancelled it, as when its wait ran out);
    422 for a reply with no content or two."""
    if (body.text is None) == (body.parts is None) or body.parts == []:
        raise HTTPException(status_code=422, detail="a reply gives its content as text or as parts, one of them")
    parts = body.parts if body.parts is not None else [{"kind": "text", "text": body.text}]
    result = get_ask_store().reply(ask_id, parts, answered_by=identity.id, answered_by_tenant=identity.tenant,
                                   answered_by_kind=str(identity.kind))
    record = result.record
    if record is None:
        raise HTTPException(status_code=404, detail=f"no ask {ask_id!r}")
    if result.outcome is ReplyOutcome.ALREADY_ANSWERED:
        raise HTTPException(status_code=409, detail={"error": "already_answered", "answered_by": record["answered_by"],
                                                     "answered_at": record["answered_at"]})
    if result.outcome is ReplyOutcome.NOT_WAITING:
        raise HTTPException(status_code=409, detail={"error": "not_waiting", "state": record["state"]})
    return ask_view(record)


# --- the A2A endpoint ---------------------------------------------------------------------------------------------


def agent_card() -> dict:
    """The human's card. It names no ``url``: a peer tool joins a card's URL path to the URL it was registered at,
    which already is this endpoint's, and posts to ``/a2a`` below it without one."""
    return {
        "name": "human",
        "description": "A person who answers through the agent-env explorer's asks",
        "protocolVersion": "0.3.0",
        "version": package_version("agentenv-framework"),
        "capabilities": {"streaming": False, "pushNotifications": False},
        "defaultInputModes": ["text"],
        "defaultOutputModes": ["text"],
        "skills": [{"id": "answer", "name": "Answer", "description": "Answers a question a run asks a person",
                    "tags": ["human"]}],
    }


@human_router.get("/.well-known/agent.json", summary="Get Human Agent Card")
@human_router.get("/.well-known/agent-card.json", include_in_schema=False)
async def human_card(identity: Identity = Depends(caller)) -> dict:
    return agent_card()


@human_router.get("/instance/{instance_id:path}/.well-known/agent.json", summary="Get Human Agent Card Of A Run")
@human_router.get("/instance/{instance_id:path}/.well-known/agent-card.json", include_in_schema=False)
async def human_card_of_run(instance_id: str, identity: Identity = Depends(caller)) -> dict:
    return agent_card()


@human_router.post("/a2a", summary="Ask A Human")
async def human_rpc(request: Request, identity: Identity = Depends(caller)) -> JSONResponse:
    """A2A JSON-RPC for asks made for no run: ``message/send``, ``tasks/get``, ``tasks/cancel``."""
    return await _rpc(request, identity, None)


@human_router.post("/instance/{instance_id:path}/a2a", summary="Ask A Human For A Run")
async def human_rpc_of_run(instance_id: str, request: Request, identity: Identity = Depends(caller)) -> JSONResponse:
    """A2A JSON-RPC for the asks of run instance ``instance_id``: ``message/send`` stores a working task and returns
    it, ``tasks/get`` reads it, ``tasks/cancel`` cancels it; a task is found only under the instance that asked it."""
    return await _rpc(request, identity, instance_id)


class _RpcError(Exception):
    def __init__(self, code: int, message: str):
        super().__init__(message)
        self.code = code


async def _rpc(request: Request, identity: Identity, instance_id: Optional[str]) -> JSONResponse:
    try:
        call = await request.json()
    except ValueError:
        return _answer(None, error=_RpcError(PARSE_ERROR, "Parse error"))
    if not isinstance(call, dict) or call.get("jsonrpc") != "2.0" or not isinstance(call.get("method"), str):
        return _answer(call.get("id") if isinstance(call, dict) else None,
                       error=_RpcError(INVALID_REQUEST, "Invalid Request"))
    method = _METHODS.get(call["method"])
    params = call.get("params") or {}
    try:
        if method is None:
            raise _RpcError(METHOD_NOT_FOUND, f"Method not found: {call['method']}")
        if not isinstance(params, dict):
            raise _RpcError(INVALID_PARAMS, "params must be an object")
        result = await run_in_threadpool(method, params, identity, instance_id)
    except _RpcError as e:
        return _answer(call.get("id"), error=e)
    return _answer(call.get("id"), result=result)


def _answer(call_id: Any, *, result: Optional[dict] = None, error: Optional[_RpcError] = None) -> JSONResponse:
    body = {"jsonrpc": "2.0", "id": call_id}
    body.update({"error": {"code": error.code, "message": str(error)}} if error else {"result": result})
    return JSONResponse(body)


def _send(params: dict, identity: Identity, instance_id: Optional[str]) -> dict:
    message = params.get("message")
    if not isinstance(message, dict) or not isinstance(message.get("parts"), list) or not message["parts"]:
        raise _RpcError(INVALID_PARAMS, "params.message must be a message with parts")
    instance = find_task_instance(instance_id) if instance_id else None
    metadata = ((instance.context or {}).get("metadata") or {}) if instance is not None else {}
    record = get_ask_store().ask(
        message, instance_id=instance_id, run_id=metadata.get("workflow_id"),
        task_id=instance.task_id if instance is not None else None, asked_by=identity.id,
        asked_by_tenant=identity.tenant, asked_by_kind=str(identity.kind))
    return _task(record)


def _get(params: dict, identity: Identity, instance_id: Optional[str]) -> dict:
    return _task(_asked(params, instance_id))


def _cancel(params: dict, identity: Identity, instance_id: Optional[str]) -> dict:
    record = get_ask_store().cancel(_asked(params, instance_id)["ask_id"])
    if record["state"] == COMPLETED:
        raise _RpcError(TASK_NOT_CANCELABLE, "Task cannot be canceled: a person answered it")
    return _task(record)


def _asked(params: dict, instance_id: Optional[str]) -> dict:
    """The ask ``params.id`` names, asked under ``instance_id``."""
    if not isinstance(params.get("id"), str):
        raise _RpcError(INVALID_PARAMS, "params.id must be a task id")
    record = get_ask_store().get(params["id"])
    if record is None or record.get("instance_id") != instance_id:
        raise _RpcError(TASK_NOT_FOUND, "Task not found")
    return record


def _task(record: dict) -> dict:
    """An ask as an A2A task: working until answered, its reply then the status message."""
    status: dict[str, Any] = {"state": record["state"],
                              "timestamp": record.get("answered_at") or record.get("canceled_at") or record["asked_at"]}
    history = [record["message"]]
    if record.get("reply"):
        status["message"] = record["reply"]
        history.append(record["reply"])
    return {"kind": "task", "id": record["ask_id"], "contextId": record["context_id"], "status": status,
            "history": history}


_METHODS: dict[str, Callable[[dict, Identity, Optional[str]], dict]] = {
    "message/send": _send, "tasks/get": _get, "tasks/cancel": _cancel}
