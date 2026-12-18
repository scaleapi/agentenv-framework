"""`muse exec --json` records shaped as the pinned CLI prints them (the session-log record envelope around each
payload), for the bridge's tests."""

from __future__ import annotations

import itertools
import json

_SEQUENCE = itertools.count(1)


def record(payload_type: str, payload: dict, *, stream: str = "session") -> dict:
    sequence = next(_SEQUENCE)
    return {"schema_version": 1, "id": f"r-{sequence}", "stream": {"kind": stream, "id": "sess"}, "sequence": sequence,
            "recorded_at": 1_795_991_036_000_000 + sequence, "record_type": "event", "durability": "durable",
            "causation_id": None, "payload_type": payload_type, "payload_schema_version": 1, "payload": payload}


def task(state: str, task_id: str, task_kind: str | None = None) -> dict:
    event = {"kind": state, "task_id": task_id, **({"task_kind": task_kind} if task_kind else {})}
    return record(f"task.lifecycle.{state}", {"event": event, "kind": "task_lifecycle", "task_id": task_id})


def model_call(task_id: str) -> list[dict]:
    return [task("proposed", task_id, "model.meta.response"), task("started", task_id), task("completed", task_id)]


def tool_call(task_id: str, name: str, *, end: str = "completed") -> list[dict]:
    return [task("proposed", task_id, f"tool.{name}"), task("started", task_id), task(end, task_id)]


def delta(text: str) -> dict:
    return record("run.output.delta", {"kind": "run_output_delta", "text": text})


def terminal(state: str = "completed", text: str | None = "done", reason: str | None = None) -> dict:
    return record(f"run.terminal.{state}", {"kind": "run_terminal", "terminal": state, "text": text, "reason": reason})


def usage() -> dict:
    return record("run.usage", {"kind": "run_usage", "calls": 1, "models": [
        {"model": "muse-spark-1.3", "calls": 1, "input_tokens": 10, "cached_tokens": 0, "output_tokens": 2,
         "reasoning_tokens": 1}]}, stream="exec.usage")


def lines(*records: dict | list[dict]) -> bytes:
    flat = [item for entry in records for item in (entry if isinstance(entry, list) else [entry])]
    return "".join(json.dumps(entry) + "\n" for entry in flat).encode()
