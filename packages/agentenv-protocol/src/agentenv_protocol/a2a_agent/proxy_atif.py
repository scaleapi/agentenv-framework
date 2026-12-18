"""The proxy's ATIF adapter: the spans the proxy records (``agentenv-proxy/v1``) as ATIF. A recorded model call, a
``chat`` span, is a step with its model, its usage, its thinking (a signed block's signature and a redacted block's
data byte for byte), its text and its calls. An action the proxy ran, an ``execute_tool`` span, is the result of the
call whose id it carries, the one with its tool and arguments where the model gave several calls that id, with what an
env's tool returned besides text, an image say, as media. An action no recorded call made, as when its driver records
none, is a step of its own with no model call. A call keeps its id, numbered (``<id>#2``) when the document already
holds it, since a model may reuse ids. A span written before the proxy kept call ids finds its call by its tool and
arguments. The turn's own ``chain`` span holds its prompt and
reply, which the document takes from the task itself.

It sits beside the proxy rather than in an agent's folder: the proxy's runtime is this package's, and an episode
serves it in process."""
from __future__ import annotations

import base64
import binascii
import json
from dataclasses import dataclass
from typing import Any

from ..atif import Adapter, Native, atif_adapter, finish, is_token_count, native

NATIVE_FORMAT = "agentenv-proxy/v1"
#: The span attribute naming the call an ``execute_tool`` span ran, as OTel's GenAI conventions name it.
CALL_ID = "gen_ai.tool.call.id"
#: The span attribute holding a recorded call's whole ``Usage``, its input counting the cache when its flag says so.
USAGE = "agentenv.usage"
#: The span attribute holding an env tool's result content whole, when any of it isn't text.
TOOL_CONTENT = "agentenv.tool.content"
_MEDIA_PARTS = ("image", "audio")


def _json(value: Any) -> Any:
    if not isinstance(value, str):
        return value
    try:
        return json.loads(value)
    except ValueError:
        return None


def _mapping(value: Any) -> dict[str, Any]:
    return value if isinstance(value, dict) else {}


def _string(value: Any) -> str | None:
    return value if isinstance(value, str) and value else None


def canonical_arguments(arguments: Any) -> str:
    """Arguments as a recorded call and the action that ran it are compared: a whole float equal to the int a driver
    may have written for it."""
    return json.dumps(_whole(arguments), sort_keys=True, separators=(",", ":"), default=str)


def _whole(value: Any) -> Any:
    if isinstance(value, float) and value.is_integer():
        return int(value)
    if isinstance(value, dict):
        return {key: _whole(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_whole(item) for item in value]
    return value


@dataclass(frozen=True)
class _Made:
    """A call waiting for its result: its id in the document, the id the model gave it, and the call as its result's
    span is compared, by its tool and arguments (``exact``) and, for ``bash``, by its command alone (``loose``), all
    the proxy's own shell records."""

    call_id: str
    native_id: str | None
    exact: tuple[Any, str]
    loose: tuple[Any, str]


def _compared(name: Any, arguments: Any) -> tuple[tuple[Any, str], tuple[Any, str]]:
    loose = {"command": arguments.get("command")} if name == "bash" and isinstance(arguments, dict) else arguments
    return (name, canonical_arguments(arguments)), (name, canonical_arguments(loose))


@atif_adapter(native_format=NATIVE_FORMAT, version="1.0.0", input_includes_cache=True)
class ProxyAtif(Adapter):
    def __init__(self, turn: Any) -> None:
        self._steps = 0
        self._written: set[str] = set()
        self._waiting: list[_Made] = []  # this task's calls without a result yet, in the order made

    @native()
    def span(self, record: Any, turn: Any) -> None:
        attributes = _mapping(record.get("attributes") if isinstance(record, dict) else None)
        operation = attributes.get("gen_ai.operation.name")
        if operation == "chat":
            self._chat(record, attributes, turn)
        elif operation == "execute_tool":
            self._result(record, attributes, turn)
        elif operation != "chain":
            # Counted by its operation, since a span carries no type of its own.
            turn.unmatched({"type": operation if isinstance(operation, str) else "span"})

    @finish
    def end(self, turn: Any) -> None:
        self._waiting.clear()

    def _chat(self, span: dict[str, Any], attributes: dict[str, Any], turn: Any) -> None:
        key, when = self._key("chat"), span.get("start_time")
        turn.step(key=key, model_name=_string(attributes.get("gen_ai.request.model")), time=when,
                  **_counts(attributes))
        for block in _mapping(_json(attributes.get("gen_ai.completion"))).get("content") or ():
            kind = block.get("type") if isinstance(block, dict) else None
            if kind == "thinking" and isinstance(block.get("thinking"), str):
                text = block["thinking"] or None
                turn.reasoning(step=key, text=text, visibility="raw" if text else "omitted",
                               signature=_string(block.get("signature")), time=when)
            elif kind == "redacted_thinking":
                turn.reasoning(step=key, visibility="redacted", data=_string(block.get("data")), time=when)
            elif kind == "text" and isinstance(block.get("text"), str) and block["text"]:
                turn.message(step=key, text=block["text"], time=when)
            elif kind == "tool_use" and isinstance(block.get("name"), str):
                arguments = block.get("input")
                call_id = self._claim(_string(block.get("id")) or "call")
                turn.tool_call(step=key, tool_call_id=call_id, function_name=block["name"], arguments=arguments,
                               time=when)
                self._waiting.append(_Made(call_id, _string(block.get("id")), *_compared(block["name"], arguments)))

    def _result(self, span: dict[str, Any], attributes: dict[str, Any], turn: Any) -> None:
        name = span.get("name")
        arguments = _mapping(_json(attributes.get("gen_ai.prompt"))).get("input")
        native_id = _string(attributes.get(CALL_ID))
        call_id = self._answered(native_id, *_compared(name, arguments))
        if call_id is None:
            key = self._key("action")
            call_id = self._claim(native_id or "action")
            turn.step(key=key, llm_call_count=0, time=span.get("start_time"))
            turn.tool_call(step=key, tool_call_id=call_id, function_name=name if isinstance(name, str) else "",
                           arguments=arguments, time=span.get("start_time"))
        completion = _mapping(_json(attributes.get("gen_ai.completion")))
        failed = _mapping(span.get("status")).get("status_code") == "ERROR"
        exit_code = completion.get("exit_code")
        status = ("timeout" if "exit_code" in completion and exit_code is None else "error") if failed else "ok"
        text = completion.get("error") if "error" in completion else completion.get("output")
        whole = _json(attributes.get(TOOL_CONTENT))
        content = _content(whole, turn) if isinstance(whole, list) else [text if isinstance(text, str) else ""]
        if not isinstance(exit_code, int) or isinstance(exit_code, bool):
            exit_code = None
        turn.tool_result(source_call_id=call_id, content=content, status=status, exit_code=exit_code,
                         time=span.get("end_time"))

    def _answered(self, native_id: str | None, exact: tuple[Any, str], loose: tuple[Any, str]) -> str | None:
        """The call a result answers, taken from those waiting in the order made: the first with its id and the same
        tool and arguments, else the first with its id and the same command for ``bash``, else the first with its id,
        since a model may give two calls one id and a call's result may end after the next call reused it. A span with
        no id, written before the proxy kept them, answers the first call alike."""
        ours = [made for made in self._waiting if native_id is None or made.native_id == native_id]
        answered = (next((made for made in ours if made.exact == exact), None)
                    or next((made for made in ours if made.loose == loose), None)
                    or (ours[0] if ours and native_id is not None else None))
        if answered is None:
            return None
        self._waiting.remove(answered)
        return answered.call_id

    def _claim(self, wanted: str) -> str:
        call_id, n = wanted, 1
        while call_id in self._written:
            n += 1
            call_id = f"{wanted}#{n}"
        self._written.add(call_id)
        return call_id

    def _key(self, kind: str) -> str:
        self._steps += 1
        return f"{kind}-{self._steps}"

    @classmethod
    def from_atif(cls, document: dict[str, Any]) -> Native:
        """Each task as the proxy's spans: a ``chat`` span per model step, its reasoning blocks as the profile keeps
        them, an ``execute_tool`` span per result, and the turn's ``chain`` span with its prompt and reply; best
        effort, no session."""
        log: list[dict[str, Any]] = []
        prompt: dict[str, Any] | None = None
        started = reply = None

        def end_turn() -> None:
            if prompt is not None:
                log.append(_span("turn", "chain", started, reply_at, prompt=prompt,
                                 completion={"content": [{"type": "text", "text": reply or ""}]}))

        reply_at = None
        for step in document.get("steps") or ():
            if not isinstance(step, dict):
                continue
            if step.get("source") == "user":
                end_turn()
                prompt, started, reply = {"prompt": _text(step.get("message")), "system_prompt": None}, \
                    step.get("timestamp"), None
                continue
            if step.get("source") != "agent":
                continue
            when = step.get("timestamp")
            reply, reply_at = _text(step.get("message")) or reply, when
            calls = [call for call in step.get("tool_calls") or () if isinstance(call, dict)]
            if step.get("llm_call_count") != 0:
                chat = _span("chat", "chat", when, when, completion={"content": [
                    *_reasoning(step), *([{"type": "text", "text": text}] if (text := _text(step.get("message")))
                                         else []),
                    *({"type": "tool_use", "id": call.get("tool_call_id"), "name": call.get("function_name"),
                       "input": call.get("arguments") or {}} for call in calls)]})
                if isinstance(step.get("model_name"), str):
                    chat["attributes"]["gen_ai.request.model"] = step["model_name"]
                metrics = _mapping(step.get("metrics"))
                for name, key in (("prompt_tokens", "gen_ai.usage.input_tokens"),
                                  ("completion_tokens", "gen_ai.usage.output_tokens")):
                    if is_token_count(metrics.get(name)):
                        chat["attributes"][key] = metrics[name]
                log.append(chat)
            made = {call.get("tool_call_id"): call for call in calls}
            for result in _mapping(step.get("observation")).get("results") or ():
                if not isinstance(result, dict) or (call := made.get(result.get("source_call_id"))) is None:
                    continue
                profile = _mapping(_mapping(result.get("extra")).get("agentenv"))
                failed = profile.get("status", "ok") != "ok"
                text = _text(result.get("content"))
                completion: dict[str, Any] = {"error" if failed else "output": text}
                if "exit_code" in profile:
                    completion["exit_code"] = profile["exit_code"]
                span = _span(call.get("function_name") or "", "execute_tool", when, when,
                             prompt={"input": call.get("arguments") or {}}, completion=completion, failed=failed)
                span["attributes"][CALL_ID] = call.get("tool_call_id")
                log.append(span)
        end_turn()
        return Native(log=log)


def _counts(attributes: dict[str, Any]) -> dict[str, int]:
    """A model step's token counts. Its input counts its cache, as the proxy records it, unless its call's usage
    doesn't say whether its input holds its cache while it has some, or says so of an input smaller than its cache, as
    a driver may report: then its prompt's size isn't known, and only its output is written."""
    usage = _mapping(_json(attributes.get(USAGE)))
    counts = {"input_tokens": attributes.get("gen_ai.usage.input_tokens"),
              "output_tokens": attributes.get("gen_ai.usage.output_tokens"),
              "cache_read_tokens": usage.get("cache_read_tokens"),
              "cache_write_tokens": usage.get("cache_write_tokens")}
    cache = sum(usage[name] for name in ("cache_read_tokens", "cache_write_tokens") if is_token_count(usage.get(name)))
    known = usage.get("input_includes_cache") is True and (not is_token_count(counts["input_tokens"])
                                                          or cache <= counts["input_tokens"])
    if cache and not known:
        counts = {"output_tokens": counts["output_tokens"]}
    return {name: value for name, value in counts.items() if is_token_count(value)}


def _content(blocks: list[Any], turn: Any) -> list[Any]:
    """An env tool's result as content: its text, each image or audio as a media file, anything else as its JSON."""
    parts: list[Any] = []
    for block in blocks:
        kind = block.get("type") if isinstance(block, dict) else None
        if kind == "text" and isinstance(block.get("text"), str):
            parts.append(block["text"])
        elif kind in _MEDIA_PARTS and (media := _decoded(block)) is not None:
            parts.append(turn.media(*media))
        else:
            parts.append(json.dumps(block, ensure_ascii=False, default=str))
    return parts or [""]


def _decoded(block: dict[str, Any]) -> tuple[bytes, str] | None:
    data, media_type = block.get("data"), block.get("mimeType")
    if not isinstance(data, str) or not isinstance(media_type, str):
        return None
    try:
        return base64.b64decode(data, validate=True), media_type
    except (binascii.Error, ValueError):
        return None


def _reasoning(step: dict[str, Any]) -> list[dict[str, Any]]:
    """A step's reasoning as the content blocks it was recorded from: each block's share of ``reasoning_content``
    (joined by a blank line), with its signature or redacted data, as the profile keeps them."""
    text = step.get("reasoning_content") if isinstance(step.get("reasoning_content"), str) else ""
    blocks = _mapping(_mapping(step.get("extra")).get("agentenv")).get("reasoning")
    if not isinstance(blocks, list):
        return [{"type": "thinking", "thinking": text}] if text else []
    out, at = [], 0
    for block in blocks:
        block = _mapping(block)
        chars = block.get("chars") if is_token_count(block.get("chars")) else 0
        if block.get("visibility") == "redacted":
            out.append({"type": "redacted_thinking", **({"data": block["data"]} if _string(block.get("data")) else {})})
        else:
            thinking = {"type": "thinking", "thinking": text[at:at + chars]}
            if _string(block.get("signature")):
                thinking["signature"] = block["signature"]
            out.append(thinking)
        at += chars + (2 if chars else 0)
    return out


def _text(content: Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "".join(part if isinstance(part, str) else part.get("text", "") for part in content
                       if isinstance(part, str) or (isinstance(part, dict) and part.get("type") == "text"))
    return ""


def _span(name: str, operation: str, started: Any, ended: Any, *, prompt: Any = None, completion: Any = None,
          failed: bool = False) -> dict[str, Any]:
    attributes: dict[str, Any] = {"gen_ai.operation.name": operation}
    if prompt is not None:
        attributes["gen_ai.prompt"] = json.dumps(prompt, default=str)
    if completion is not None:
        attributes["gen_ai.completion"] = json.dumps(completion, default=str)
    return {"name": name, "start_time": started, "end_time": ended,
            "status": {"status_code": "ERROR" if failed else "OK"}, "attributes": attributes}
