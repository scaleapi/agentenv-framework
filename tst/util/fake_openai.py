"""A fake OpenAI Chat Completions endpoint, so an agent that calls the model through LiteLLM runs with no model key:
``POST .../chat/completions`` is answered by a responder, as one JSON completion or, to a request that asks for a
stream, as server-sent chunks, a ``GET`` of one of its ``pages`` with that page's JSON, and every request is recorded.
Each answer carries the usage ``usage`` gives for its request, none when it gives None. A fault queued with ``fail_next`` replaces the next answer: an HTTP error, an
answer that stalls, or a streamed answer broken off partway."""

import json
import threading
import time
import uuid
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass, field
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Final


@dataclass(frozen=True, slots=True)
class Text:
    text: str


@dataclass(frozen=True, slots=True)
class ToolCall:
    """A call of the tool ``name``, after ``text`` when given, as a model that says something before calling it."""

    name: str
    arguments: dict
    text: str | None = None


@dataclass(frozen=True, slots=True)
class Fault:
    """``status``: answer with that HTTP error; ``stall``: send nothing for ``seconds``, then the answer;
    ``midstream``: start a streamed answer, then send an error chunk, as LiteLLM does when its upstream fails after
    the stream started; ``drop``: start a streamed answer, then close the connection."""

    kind: str
    status: int = 500
    seconds: float = 0.0


# The error a gateway sends once the upstream it was streaming from fails mid-stream.
MIDSTREAM_ERROR: Final[str] = ("Provider fake failed after the response stream started; retry the request. Provider "
                               "said: Internal server error")


@dataclass(slots=True)
class Seen:
    path: str
    headers: dict[str, str]
    body: dict


Responder = Callable[[dict], Text | ToolCall]

USAGE: Final[dict[str, int]] = {"prompt_tokens": 100, "completion_tokens": 10, "total_tokens": 110}


def answer(text: str) -> Responder:
    """Every request answered with ``text``."""
    return lambda body: Text(text)


def tool_then_answer(tool_suffix: str, arguments: dict, *, prefix: str = "") -> Responder:
    """Call the request's tool whose name ends in ``tool_suffix``, then answer with ``prefix`` and the tool result's
    text; answer ``prefix`` alone to a request that offers no such tool."""

    def respond(body: dict) -> Text | ToolCall:
        result = tool_result_text(body)
        if result is not None:
            return Text(prefix + result)
        names = [tool["function"]["name"] for tool in body.get("tools") or []]
        name = next((name for name in names if name.endswith(tool_suffix)), None)
        return ToolCall(name, arguments) if name else Text(prefix)

    return respond


def tool_result_text(body: dict) -> str | None:
    """The text of the last message when it is a tool result, else None."""
    messages = body.get("messages") or []
    if not messages or messages[-1].get("role") != "tool":
        return None
    content = messages[-1].get("content")
    if isinstance(content, list):
        return "".join(part.get("text", "") for part in content if isinstance(part, dict))
    return content or ""


@dataclass(slots=True)
class FakeOpenAI:
    host: str = "127.0.0.1"
    respond: Responder = field(default_factory=lambda: answer("ok"))
    usage: Callable[[dict], dict | None] = lambda body: USAGE
    pages: dict[str, dict] = field(default_factory=dict)
    seen: list[Seen] = field(default_factory=list)
    _faults: deque = field(default_factory=deque)
    _lock: threading.Lock = field(default_factory=threading.Lock)
    _server: ThreadingHTTPServer | None = None

    @property
    def url(self) -> str:
        return f"http://{self.host}:{self._server.server_address[1]}"

    def fail_next(self, fault: Fault, times: int = 1, when: Callable[[dict], bool] | None = None) -> None:
        """Replace the next ``times`` answers, of the requests ``when`` takes when given, with ``fault``."""
        self._faults.extend([(fault, when)] * times)

    def _take_fault(self, body: dict) -> Fault | None:
        with self._lock:
            for index, (fault, when) in enumerate(self._faults):
                if when is None or when(body):
                    del self._faults[index]
                    return fault
        return None

    def completions(self) -> list[Seen]:
        return [seen for seen in self.seen if seen.path.endswith("/chat/completions")]

    def tool_results(self) -> list[str]:
        return [text for seen in self.completions() if (text := tool_result_text(seen.body)) is not None]

    def __enter__(self) -> "FakeOpenAI":
        fake = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args) -> None:
                pass

            def do_GET(self) -> None:
                page = fake.pages.get(self.path.split("?")[0])
                if page is None:
                    self._send(404, {"error": {"message": f"no route {self.path}"}})
                else:
                    self._send(200, page)

            def do_POST(self) -> None:
                length = int(self.headers.get("content-length") or 0)
                body = json.loads(self.rfile.read(length) or b"{}")
                fake.seen.append(Seen(self.path, {k.lower(): v for k, v in self.headers.items()}, body))
                if not self.path.endswith("/chat/completions"):
                    self._send(404, {"error": {"message": f"no route {self.path}"}})
                    return
                fault = fake._take_fault(body)
                if fault is not None and fault.kind == "status":
                    self._send(fault.status, {"error": {"message": f"fake {fault.status}", "type": "fake_error"}})
                    return
                if fault is not None and fault.kind == "stall":
                    time.sleep(fault.seconds)
                completion = _completion(body, fake.respond(body), fake.usage(body))
                if fault is not None and fault.kind in ("midstream", "drop"):
                    self._broken_stream(completion, fault.kind)
                elif body.get("stream"):
                    self._stream(completion)
                else:
                    self._send(200, completion)

            def _stream(self, completion: dict) -> None:
                self.send_response(200)
                self.send_header("content-type", "text/event-stream")
                self.end_headers()
                try:
                    for chunk in _chunks(completion):
                        self.wfile.write(f"data: {json.dumps(chunk)}\n\n".encode())
                    self.wfile.write(b"data: [DONE]\n\n")
                except (BrokenPipeError, ConnectionResetError):
                    pass

            def _broken_stream(self, completion: dict, kind: str) -> None:
                self.send_response(200)
                self.send_header("content-type", "text/event-stream")
                self.end_headers()
                head = {key: completion[key] for key in ("id", "created", "model")} | {"object": "chat.completion.chunk"}
                partial = {**head, "choices": [{"index": 0, "delta": {"role": "assistant", "content": "Work"},
                                                "finish_reason": None}]}
                try:
                    self.wfile.write(f"data: {json.dumps(partial)}\n\n".encode())
                    if kind == "midstream":
                        error = {"error": {"message": MIDSTREAM_ERROR, "type": "None", "param": "None", "code": "500"}}
                        self.wfile.write(f"data: {json.dumps(error)}\n\n".encode())
                    self.wfile.flush()
                except (BrokenPipeError, ConnectionResetError):
                    pass
                self.close_connection = True

            def _send(self, status: int, payload: dict) -> None:
                data = json.dumps(payload).encode()
                self.send_response(status)
                self.send_header("content-type", "application/json")
                self.send_header("content-length", str(len(data)))
                self.end_headers()
                try:
                    self.wfile.write(data)
                except (BrokenPipeError, ConnectionResetError):
                    pass

        self._server = ThreadingHTTPServer((self.host, 0), Handler)
        self._server.daemon_threads = True
        threading.Thread(target=self._server.serve_forever, daemon=True).start()
        return self

    def __exit__(self, *exc) -> None:
        self._server.shutdown()
        self._server.server_close()


def _chunks(completion: dict) -> list[dict]:
    """``completion`` as the chunks a stream sends: its message whole as one delta, its finish, then its usage if it
    has one."""
    (choice,) = completion["choices"]
    message = choice["message"]
    delta = {"role": "assistant", "content": message["content"]}
    if "tool_calls" in message:
        delta["tool_calls"] = [{"index": index, **call} for index, call in enumerate(message["tool_calls"])]
    head = {key: completion[key] for key in ("id", "created", "model")} | {"object": "chat.completion.chunk"}
    return [
        {**head, "choices": [{"index": 0, "delta": delta, "finish_reason": None}]},
        {**head, "choices": [{"index": 0, "delta": {}, "finish_reason": choice["finish_reason"]}]},
        *([{**head, "choices": [], "usage": completion["usage"]}] if "usage" in completion else []),
    ]


def _completion(body: dict, reply: Text | ToolCall, usage: dict | None) -> dict:
    if isinstance(reply, Text):
        message, finish = {"role": "assistant", "content": reply.text}, "stop"
    else:
        message = {"role": "assistant", "content": reply.text, "tool_calls": [{
            "id": f"call_{uuid.uuid4().hex[:12]}", "type": "function",
            "function": {"name": reply.name, "arguments": json.dumps(reply.arguments)}}]}
        finish = "tool_calls"
    return {"id": f"chatcmpl-{uuid.uuid4().hex[:12]}", "object": "chat.completion", "created": int(time.time()),
            "model": body.get("model", ""), "choices": [{"index": 0, "message": message, "finish_reason": finish}],
            **({"usage": usage} if usage is not None else {})}
