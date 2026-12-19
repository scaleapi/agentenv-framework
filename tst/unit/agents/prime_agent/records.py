"""Prime Agent's records, shaped as the pinned CLI writes them, for the bridge's and the adapter's tests: the
``--mode json`` events it prints (crates/pa-core/src/session_engine/session_events.rs ``agent_event_json``, after the
header crates/pa-cli/src/print_runtime.rs ``session_header_json`` writes), and a session log's entries
(crates/pa-types/src/session.rs ``SessionHeader`` and ``FileEntry``), whose messages are crates/pa-types/src/ai/mod.rs's
``UserMessage``, ``AssistantMessage`` and ``ToolResultMessage``, their usage its ``Usage``."""

from __future__ import annotations

import itertools
import json
from datetime import datetime, timezone

MODEL = "PrimeIntellect/INTELLECT-4"
START = 1_797_840_000_000
_IDS = itertools.count(0x1a2b3c00)


def stamp(ms: int) -> str:
    """An entry's time as the CLI writes it: ISO-8601 to the millisecond, in UTC."""
    return f"{datetime.fromtimestamp(ms // 1000, timezone.utc):%Y-%m-%dT%H:%M:%S}.{ms % 1000:03d}Z"


def header(session_id: str, at: int = START, *, cwd: str = "/app", parent: str | None = None,
           depth: int | None = None) -> dict:
    """``SessionHeader``: a log's first line, and the first event ``--mode json`` prints."""
    return {"type": "session", "version": 3, "id": session_id, "timestamp": stamp(at), "cwd": cwd,
            **({"parentSession": parent} if parent else {}), **({"rlmDepth": depth} if depth is not None else {})}


def usage(input: int = 0, output: int = 0, cache_read: int = 0, cache_write: int = 0, *,
          rates: dict | None = None) -> dict:
    """``Usage``, its input the prompt less the cache, priced at ``rates`` (per million) as ``calculate_cost`` does."""
    rates = rates or {}
    cost = {"input": input * rates.get("input", 0) / 1e6, "output": output * rates.get("output", 0) / 1e6,
            "cacheRead": cache_read * rates.get("cacheRead", 0) / 1e6,
            "cacheWrite": cache_write * rates.get("cacheWrite", 0) / 1e6}
    return {"input": input, "output": output, "cacheRead": cache_read, "cacheWrite": cache_write,
            "totalTokens": input + output + cache_read + cache_write, "cost": {**cost, "total": sum(cost.values())}}


def text(value: str) -> dict:
    return {"type": "text", "text": value}


def thinking(value: str, signature: str | None = None) -> dict:
    return {"type": "thinking", "thinking": value, **({"thinkingSignature": signature} if signature else {})}


def tool_call(call_id: str, code: str, name: str = "python_repl") -> dict:
    return {"type": "toolCall", "id": call_id, "name": name, "arguments": {"code": code}}


def image(data: str, mime_type: str = "image/png") -> dict:
    return {"type": "image", "data": data, "mimeType": mime_type}


def user(content: str, at: int = START) -> dict:
    return {"role": "user", "content": content, "timestamp": at}


def assistant(*content: dict, at: int = START, model: str = MODEL, stop: str | None = None,
              used: dict | None = None, error: str | None = None) -> dict:
    """``AssistantMessage``, as the CLI's Chat Completions client writes it under the agentenv provider."""
    stop = stop or ("toolUse" if any(block["type"] == "toolCall" for block in content) else "stop")
    return {"role": "assistant", "content": list(content), "api": "openai-completions", "provider": "agentenv",
            "model": model, "usage": used or usage(), "stopReason": stop,
            **({"errorMessage": error} if error else {}), "timestamp": at}


def result(call_id: str, *content: dict, at: int = START, name: str = "python_repl", error: bool = False) -> dict:
    return {"role": "toolResult", "toolCallId": call_id, "toolName": name, "content": list(content),
            "isError": error, "timestamp": at}


def entry(kind: str, at: int = START, parent: str | None = None, **fields) -> dict:
    """A ``FileEntry`` after the header: its 8-hex id, its parent's and its time beside its own fields."""
    return {"type": kind, "id": f"{next(_IDS):08x}", "parentId": parent, "timestamp": stamp(at), **fields}


def message(value: dict, at: int | None = None, parent: str | None = None) -> dict:
    return entry("message", at if at is not None else value["timestamp"], parent, message=value)


def event(kind: str, **fields) -> dict:
    return {"type": kind, **fields}


def lines(*records: dict | list[dict]) -> bytes:
    flat = [item for record in records for item in (record if isinstance(record, list) else [record])]
    return "".join(json.dumps(record) + "\n" for record in flat).encode()


def run_events(session_id: str, prompt: str, *messages: dict, at: int = START) -> list[dict]:
    """A run's ``--mode json`` events: the header, then a turn per assistant message, with its tool calls' execution
    events and results, as ``agent_event_json`` prints them."""
    events = [header(session_id, at), event("agent_start"), event("turn_start"),
              event("message_start", message=user(prompt, at)), event("message_end", message=user(prompt, at))]
    turn: dict | None = None
    results: list[dict] = []
    for value in messages:
        if value["role"] == "assistant":
            if turn is not None:
                events += [event("turn_end", message=turn, toolResults=results), event("turn_start")]
            turn, results = value, []
            events += [event("message_start", message=value), event("message_end", message=value)]
            events += [event("tool_execution_start", toolCallId=block["id"], toolName=block["name"],
                             args=block["arguments"]) for block in value["content"] if block["type"] == "toolCall"]
        elif value["role"] == "toolResult":
            results.append(value)
            events += [event("tool_execution_end", toolCallId=value["toolCallId"], toolName=value["toolName"],
                             result={"content": value["content"]}, isError=value["isError"]),
                       event("message_start", message=value), event("message_end", message=value)]
    if turn is not None:
        events.append(event("turn_end", message=turn, toolResults=results))
    return [*events, event("agent_end", messages=[])]
