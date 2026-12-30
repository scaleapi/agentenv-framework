"""The /litellm-gemini proxy the CLI's model calls go through: attribution headers from the
run's own config, which its route names, the verbatim /gemini passthrough, the chat-completions
bridge for provider-prefixed models, and its errors."""

from __future__ import annotations

import asyncio
import json

import httpx
import pytest
from agentenv_protocol.a2a_agent import AGENT_CONFIG_V1

from tst.unit.agents.gemini.agent import a2a_server, gemini_bridge
from tst.unit.agents.gemini.support import send

AGENT_CONFIG_PATH = AGENT_CONFIG_V1.endpoint
PROBE_PATH = "/ext/attribution-probe"
BASE = "https://litellm.example"
TOKEN = "t1"
PROXY = f"/litellm-gemini/{TOKEN}"
GENERATE = f"{PROXY}/v1beta/models/gemini-3.1-pro-preview:generateContent"
STREAM = f"{PROXY}/v1beta/models/gemini-3.1-pro-preview:streamGenerateContent"


def _route(agent, model=None, project_id=None, task_id=None) -> None:
    """A running turn's route, as run() registers it for its CLI."""
    agent._routes[TOKEN] = a2a_server._Route(model, project_id, task_id)


def test_the_passthrough_forwards_verbatim_with_attribution(upstream, agent, client):
    upstream.response = httpx.Response(
        207, content=b'{"candidates":[]}',
        headers={"content-type": "application/json", "x-upstream": "1", "connection": "keep-alive"},
    )
    _route(agent, model="gemini-2.5-flash", project_id="p-1", task_id="t-1")

    response = client.post(
        GENERATE + "?alt=json&key=k",
        content=b'{"contents":[]}',
        headers={"x-goog-api-key": "g", "keep-alive": "timeout=5", "content-type": "application/json"},
    )

    (request,) = upstream.requests
    assert (request.method, str(request.url)) == (
        "POST", f"{BASE}/gemini/v1beta/models/gemini-3.1-pro-preview:generateContent?alt=json&key=k")
    assert request.content == b'{"contents":[]}'
    assert request.headers["x-goog-api-key"] == "g"
    assert request.headers["x-litellm-customer-id"] == "p-1"
    assert request.headers["x-litellm-tags"] == "projectId:p-1,taskId:t-1"
    assert request.headers["host"] == "litellm.example" and "keep-alive" not in request.headers
    assert (response.status_code, response.content) == (207, b'{"candidates":[]}')
    assert response.headers["x-upstream"] == "1" and "connection" not in response.headers
    assert client.post(PROBE_PATH).json()["last_seen_attribution"] == {"project_id": "p-1", "task_id": "t-1"}


def test_the_endpoints_model_headers_are_forwarded_under_the_runs_attribution(monkeypatch, upstream, agent, client):
    headers = {"X-Route": "eu", "X-LiteLLM-Tags": "useCase:evals,taskId:own"}
    monkeypatch.setenv("LITELLM_EXTRA_HEADERS", json.dumps(headers))
    _route(agent, project_id="p-1", task_id="t-1")

    client.post(GENERATE, content=b"{}", headers={"x-route": "cli", "x-litellm-tags": "from-cli"})

    (request,) = upstream.requests
    assert request.headers.get_list("x-route") == ["eu"]
    assert request.headers.get_list("x-litellm-tags") == ["useCase:evals,taskId:own,projectId:p-1"]


@pytest.mark.parametrize("raw", ["not json", '["x-route", "eu"]'])
def test_model_headers_that_are_not_a_json_object_are_ignored(monkeypatch, upstream, agent, client, raw):
    monkeypatch.setenv("LITELLM_EXTRA_HEADERS", raw)
    _route(agent)

    assert client.post(GENERATE, content=b"{}").status_code == 200
    assert "x-route" not in upstream.requests[0].headers


@pytest.mark.parametrize("method", ["GET", "PUT", "DELETE", "PATCH"])
def test_every_method_is_forwarded(upstream, agent, client, method):
    _route(agent)
    response = client.request(method, f"{PROXY}/v1beta/models")

    assert response.status_code == 200 and upstream.requests[0].method == method


def test_nothing_to_attribute_sends_no_attribution_headers(upstream, agent, client):
    _route(agent)
    client.get(f"{PROXY}/v1beta/models")

    (request,) = upstream.requests
    assert "x-litellm-customer-id" not in request.headers and "x-litellm-tags" not in request.headers
    assert client.post(PROBE_PATH).json() == {"last_seen_attribution": {}}


def test_the_upstream_hop_verifies_tls(upstream, agent, client):
    _route(agent)
    client.get(f"{PROXY}/v1beta/models")

    assert upstream.client_options == [{"timeout": 600}]


def test_a_call_no_running_turn_named_is_a_404(upstream, agent, client):
    _route(agent)
    response = client.get("/litellm-gemini/other/v1beta/models")

    assert (response.status_code, response.json()) == (404, {"detail": "no running turn has this proxy route"})
    assert upstream.requests == []


def test_each_run_routes_its_model_calls_with_its_own_config(monkeypatch, agent, client):
    """A turn's CLI names its own route, which carries that turn's config, so turns running at once each attribute
    their own calls; the route goes once the turn ends."""
    monkeypatch.setenv("LITELLM_BASE_URL", BASE)
    seen = []

    async def fake_run_gemini(**kwargs):
        token = kwargs["env"]["GOOGLE_GEMINI_BASE_URL"].rsplit("/", 1)[1]
        seen.append((kwargs["env"]["GOOGLE_GEMINI_BASE_URL"], agent._routes[token]))
        return gemini_bridge.GeminiResult(response="ok", tool_call_count=0, session_id=None)

    monkeypatch.setattr(a2a_server, "run_gemini", fake_run_gemini)
    client.post(AGENT_CONFIG_PATH, json={"project_id": "p-1", "task_id": "t-1", "model": "vertex_ai/global/g"})
    send(client, "go")

    ((url, route),) = seen
    assert url.startswith("http://127.0.0.1:") and "/litellm-gemini/" in url
    assert route == a2a_server._Route("vertex_ai/global/g", "p-1", "t-1")
    assert agent._routes == {}


def test_an_unset_base_url_is_a_503(monkeypatch, upstream, agent, client):
    _route(agent)
    monkeypatch.delenv("LITELLM_BASE_URL")

    response = client.post(GENERATE, content=b"{}")

    assert (response.status_code, response.json()) == (
        503, {"detail": "LITELLM_BASE_URL not set; cannot forward gemini model calls"})
    assert upstream.requests == []


def test_an_unreachable_upstream_is_a_502(upstream, agent, client):
    _route(agent)
    upstream.response = httpx.ConnectError("All connection attempts failed")

    response = client.post(GENERATE, content=b"{}")

    assert (response.status_code, response.json()) == (
        502, {"detail": "gemini upstream request failed: ConnectError: All connection attempts failed"})


def test_an_exception_with_no_message_is_named_in_the_502_and_the_log(caplog, upstream, agent, client):
    _route(agent)
    upstream.response = httpx.ReadTimeout("")

    response = client.post(GENERATE, content=b"{}")

    assert response.status_code == 502
    assert response.json() == {"detail": "gemini upstream request failed: ReadTimeout('')"}
    (record,) = [r for r in caplog.records if getattr(r, "event", None) == "litellm_upstream_transport_error"]
    assert (record.proxy, record.error_type) == ("gemini", "ReadTimeout")
    assert "ReadTimeout" in record.getMessage()
    assert "event=litellm_upstream_transport_error" in record.getMessage()


def test_an_unreachable_bridge_upstream_names_the_exception(vertex, client):
    vertex.response = httpx.RemoteProtocolError("")

    response = client.post(GENERATE, json=_GREQ)

    assert response.json() == {"detail": "vertex bridge upstream failed: RemoteProtocolError('')"}


@pytest.mark.parametrize("path", ["passthrough", "bridge"])
def test_an_error_response_logs_the_litellm_routing_headers_that_are_present(caplog, upstream, agent, client, path):
    _route(agent, model="vertex_ai/global/g" if path == "bridge" else None)
    upstream.response = httpx.Response(
        429, json={"error": "slow down"},
        headers={"x-litellm-model-id": "dep-1", "x-litellm-model-group": "grp", "x-litellm-response-cost": "0.1"},
    )

    response = client.post(GENERATE, json=_GREQ)

    assert response.status_code == 429
    (record,) = [r for r in caplog.records if getattr(r, "event", None) == "litellm_upstream_error_response"]
    assert record.upstream_status == 429
    message = record.getMessage()
    assert "event=litellm_upstream_error_response" in message
    assert "x-litellm-model-id=dep-1" in message and "x-litellm-model-group=grp" in message
    assert "x-litellm-model-api-base" not in message and "x-litellm-response-cost" not in message


# ── provider-prefixed models: the chat-completions bridge ────────────────────────


@pytest.fixture
def vertex(upstream, agent):
    _route(agent, model="vertex_ai/global/gemini-3.1-pro-preview", project_id="p-1")
    upstream.response = httpx.Response(200, json={
        "model": "gemini-3.1-pro-preview",
        "choices": [{"message": {"content": "hi"}, "finish_reason": "stop"}],
        "usage": {"prompt_tokens": 3, "completion_tokens": 1, "total_tokens": 4},
    })
    return upstream


_GREQ = {"contents": [{"role": "user", "parts": [{"text": "hello"}]}], "generationConfig": {"temperature": 0.1}}


def test_a_generate_call_is_bridged_to_chat_completions(vertex, client):
    response = client.post(GENERATE, json=_GREQ)

    (request,) = vertex.requests
    assert (request.method, str(request.url)) == ("POST", f"{BASE}/v1/chat/completions")
    assert request.headers["authorization"] == "Bearer sk-FAKEfake0000fake0000fak"
    assert request.headers["x-litellm-customer-id"] == "p-1" and request.headers["x-litellm-tags"] == "projectId:p-1"
    assert json.loads(request.content) == gemini_bridge.gemini_request_to_openai(_GREQ, "vertex_ai/global/gemini-3.1-pro-preview")
    assert response.headers["content-type"] == "application/json"
    assert response.json() == gemini_bridge.openai_response_to_gemini(json.loads(vertex.response.content))


def test_the_bridge_forwards_the_endpoints_model_headers_under_the_runs_attribution(monkeypatch, vertex, client):
    monkeypatch.setenv("LITELLM_EXTRA_HEADERS", json.dumps(
        {"x-route": "eu", "authorization": "Bearer gateway", "X-LiteLLM-Customer-Id": "spoofed"}))

    client.post(GENERATE, json=_GREQ)

    (request,) = vertex.requests
    assert request.headers.get_list("x-route") == ["eu"]
    assert request.headers.get_list("authorization") == ["Bearer gateway"]
    assert request.headers.get_list("x-litellm-customer-id") == ["p-1"]


def test_a_stream_call_is_answered_as_one_sse_event(vertex, client):
    response = client.post(STREAM + "?alt=sse", json=_GREQ)

    assert response.headers["content-type"].startswith("text/event-stream")
    gresp = gemini_bridge.openai_response_to_gemini(json.loads(vertex.response.content))
    assert response.content == f"data: {json.dumps(gresp)}\n\n".encode()


def test_count_tokens_keeps_the_passthrough(vertex, client):
    client.post(f"{PROXY}/v1beta/models/gemini-3.1-pro-preview:countTokens", json=_GREQ)

    assert str(vertex.requests[0].url) == f"{BASE}/gemini/v1beta/models/gemini-3.1-pro-preview:countTokens"


def test_bridge_upstream_errors(vertex, client):
    vertex.response = httpx.Response(429, content=b'{"error":"slow down"}', headers={"content-type": "application/json"})
    limited = client.post(GENERATE, json=_GREQ)
    vertex.response = httpx.Response(200, content=b"<html>", headers={"content-type": "text/html"})
    garbled = client.post(GENERATE, json=_GREQ)
    vertex.response = httpx.ConnectError("refused")
    unreachable = client.post(GENERATE, json=_GREQ)

    assert (limited.status_code, limited.content) == (429, b'{"error":"slow down"}')
    assert (garbled.status_code, garbled.json()) == (502, {"detail": "vertex bridge: non-JSON upstream response"})
    assert (unreachable.status_code, unreachable.json()) == (502, {"detail": "vertex bridge upstream failed: ConnectError: refused"})



def _tool_turn(*calls: tuple[str, str | None]) -> httpx.Response:
    tool_calls = [{"id": f"call_{i}", "type": "function", "function": {"name": name, "arguments": "{}"},
                   **({"provider_specific_fields": {"thought_signature": sig}} if sig else {})}
                  for i, (name, sig) in enumerate(calls)]
    return httpx.Response(200, json={"choices": [{"finish_reason": "tool_calls",
                                                  "message": {"content": None, "tool_calls": tool_calls}}]})


def test_each_tool_calls_thought_signature_survives_the_round_trip(vertex, client):
    contents = list(_GREQ["contents"])
    for reply in (_tool_turn(("get_time", "sig-1")), _tool_turn(("get_time", "sig-2"), ("get_weather", None))):
        vertex.response = reply
        model_turn = client.post(GENERATE, json={"contents": contents}).json()["candidates"][0]["content"]
        results = [{"functionResponse": {"name": p["functionCall"]["name"], "response": {}}} for p in model_turn["parts"]]
        contents += [model_turn, {"role": "user", "parts": results}]

    client.post(GENERATE, json={"contents": contents})

    assistant = [m for m in json.loads(vertex.requests[-1].content)["messages"] if m["role"] == "assistant"]
    sent = [tc.get("provider_specific_fields") for m in assistant for tc in m["tool_calls"]]
    assert sent == [{"thought_signature": "sig-1"}, {"thought_signature": "sig-2"}, None]


def test_a_message_level_signature_goes_only_to_the_first_parallel_call(vertex, client):
    vertex.response = httpx.Response(200, json={"choices": [{"finish_reason": "tool_calls", "message": {
        "content": None, "provider_specific_fields": {"thought_signatures": ["sig-a"]},
        "tool_calls": [{"id": f"call_{n}", "type": "function", "function": {"name": n, "arguments": "{}"}} for n in "ab"],
    }}]})

    parts = client.post(GENERATE, json=_GREQ).json()["candidates"][0]["content"]["parts"]

    assert [p.get("thoughtSignature") for p in parts] == ["sig-a", None]


def test_an_endpoint_ending_in_v1_gets_litellms_routes_once(upstream, agent, client, monkeypatch):
    monkeypatch.setenv("LITELLM_BASE_URL", BASE + "/v1/")
    upstream.response = httpx.Response(200, json={"candidates": []})
    _route(agent, model="gemini-2.5-flash", project_id="p-1")
    client.post(GENERATE + "?alt=json", content=b'{"contents":[]}', headers={"content-type": "application/json"})
    upstream.response = httpx.Response(200, json={
        "model": "gemini-3.1-pro-preview", "choices": [{"message": {"content": "hi"}, "finish_reason": "stop"}],
        "usage": {"prompt_tokens": 3, "completion_tokens": 1, "total_tokens": 4}})
    _route(agent, model="vertex_ai/global/gemini-3.1-pro-preview", project_id="p-1")
    client.post(GENERATE, json=_GREQ)

    assert [str(request.url) for request in upstream.requests] == [
        f"{BASE}/gemini/v1beta/models/gemini-3.1-pro-preview:generateContent?alt=json", f"{BASE}/v1/chat/completions"]


# ── a generate answer is streamed back as it arrives ─────────────────────────────


_FIRST = b'data: {"candidates":[{"content":{"parts":[{"text":"a"}]}}]}\n\n'
_LAST = (b'data: {"candidates":[{"content":{"parts":[{"text":"b"}]}}],'
         b'"usageMetadata":{"promptTokenCount":7,"candidatesTokenCount":5,"totalTokenCount":12}}\n\n')


class _HeldAnswer(httpx.AsyncByteStream):
    """An answer whose first event comes at once and whose last waits for ``release``, as a model's long answer
    does; with ``fail``, the connection breaks instead of the last event."""

    def __init__(self, fail: bool = False) -> None:
        self.release = asyncio.Event()
        self.fail = fail
        self.closed = False

    async def __aiter__(self):
        yield _FIRST
        await self.release.wait()
        if self.fail:
            raise httpx.RemoteProtocolError("peer closed connection without sending complete message body")
        yield _LAST

    async def aclose(self) -> None:
        self.closed = True


async def _call(app, path: str, query: str = "alt=sse"):
    """Drive one call through the app over ASGI, as the CLI's HTTP request reaches it, and hand back the queue of
    ASGI messages it sends, as they are sent, with the task serving it."""
    sent: asyncio.Queue = asyncio.Queue()
    body = json.dumps(_GREQ).encode()
    scope = {"type": "http", "asgi": {"version": "3.0"}, "http_version": "1.1", "method": "POST", "scheme": "http",
             "path": path, "raw_path": path.encode(), "query_string": query.encode(), "root_path": "",
             "headers": [(b"content-type", b"application/json"), (b"content-length", str(len(body)).encode())],
             "client": ("127.0.0.1", 1), "server": ("127.0.0.1", 8000)}
    messages = [{"type": "http.request", "body": body, "more_body": False}]

    async def receive():
        if messages:
            return messages.pop(0)
        await asyncio.Event().wait()

    task = asyncio.create_task(app(scope, receive, sent.put))
    return sent, task


async def _next_body(sent: asyncio.Queue) -> bytes:
    while True:
        message = await asyncio.wait_for(sent.get(), 5)
        if message["type"] == "http.response.body" and (message.get("body") or not message.get("more_body")):
            return message.get("body", b"")


@pytest.mark.asyncio
async def test_a_generate_answer_reaches_the_cli_before_the_model_has_finished_it(upstream, agent, app):
    held = _HeldAnswer()
    upstream.response = httpx.Response(200, headers={"content-type": "text/event-stream"}, stream=held)
    _route(agent, model="gemini-4-neon", project_id="p-1")
    calls = agent._routes[TOKEN].calls

    sent, task = await _call(app, STREAM)
    start = await asyncio.wait_for(sent.get(), 5)

    assert (start["type"], start["status"]) == ("http.response.start", 200)
    assert (b"content-type", b"text/event-stream") in start["headers"]
    assert await _next_body(sent) == _FIRST
    assert (calls.running, calls.records) == (1, [])

    held.release.set()
    assert await _next_body(sent) == _LAST
    await asyncio.wait_for(task, 5)

    assert calls.running == 0 and held.closed
    (record,) = calls.records
    assert (record["outcome"], record["status"], record["model"]) == ("answered", 200, "gemini-3.1-pro-preview")
    assert (record["usage"]["input_tokens"], record["usage"]["output_tokens"]) == (7, 5)


@pytest.mark.asyncio
async def test_an_answer_that_breaks_off_ends_the_stream_short_and_is_a_refused_call(upstream, agent, app):
    """The stream ends without the rest of the answer, which the CLI retries as a stream with no finish reason,
    rather than the connection being torn down, which it would not retry."""
    held = _HeldAnswer(fail=True)
    upstream.response = httpx.Response(200, headers={"content-type": "text/event-stream"}, stream=held)
    _route(agent, model="gemini-4-neon")
    calls = agent._routes[TOKEN].calls

    sent, task = await _call(app, STREAM)
    assert await _next_body(sent) == _FIRST
    held.release.set()
    assert await _next_body(sent) == b""
    await asyncio.wait_for(task, 5)

    assert calls.running == 0 and held.closed
    assert [(r["outcome"], r["status"]) for r in calls.records] == [("refused", None)]


class _QuietAnswer(httpx.AsyncByteStream):
    """An answer that sends ``first`` (or nothing), goes quiet, then sends ``rest`` once ``release`` is set, or never,
    as a model writing one long tool call does."""

    def __init__(self, first: bytes | None, rest: bytes | None = None) -> None:
        self.first, self.rest = first, rest
        self.release = asyncio.Event()
        self.closed = False

    async def __aiter__(self):
        if self.first is not None:
            yield self.first
        await self.release.wait()
        if self.rest is not None:
            yield self.rest

    async def aclose(self) -> None:
        self.closed = True


async def _bodies_until(sent: asyncio.Queue, wanted: bytes) -> list[bytes]:
    bodies: list[bytes] = []
    while not bodies or bodies[-1] != wanted:
        bodies.append(await _next_body(sent))
    return bodies


@pytest.mark.asyncio
@pytest.mark.parametrize("first", [_FIRST, None], ids=["after-an-event", "before-any-of-it"])
async def test_a_quiet_answer_sends_the_cli_newlines_so_it_keeps_waiting_and_is_still_an_answered_call(
        monkeypatch, upstream, agent, app, first):
    """The CLI tears down a body silent for 300 s and does not retry that; a newline between events resets its timer
    and its parser skips it, so the answer still arrives whole and is counted from LiteLLM's bytes alone."""
    monkeypatch.setattr(a2a_server, "_KEEPALIVE_S", 0.05)
    quiet = _QuietAnswer(first, rest=_LAST)
    upstream.response = httpx.Response(200, headers={"content-type": "text/event-stream"}, stream=quiet)
    _route(agent, model="gemini-4-neon")
    calls = agent._routes[TOKEN].calls

    sent, task = await _call(app, STREAM)
    if first is not None:
        assert await _next_body(sent) == first
    assert [await _next_body(sent) for _ in range(3)] == [b"\n"] * 3
    quiet.release.set()
    assert set((await _bodies_until(sent, _LAST))[:-1]) <= {b"\n"}
    await asyncio.wait_for(task, 5)

    assert calls.running == 0 and quiet.closed
    (record,) = calls.records
    assert (record["outcome"], record["status"]) == ("answered", 200)
    assert (record["usage"]["input_tokens"], record["usage"]["output_tokens"]) == (7, 5)


@pytest.mark.asyncio
async def test_an_answer_silent_inside_an_event_is_ended_short_with_no_newline_and_is_a_refused_call(
        monkeypatch, upstream, agent, app):
    """A newline inside a half-sent event would corrupt it, so the stream is ended short instead, which the CLI
    retries as a stream with no finish reason."""
    monkeypatch.setattr(a2a_server, "_KEEPALIVE_S", 0.05)
    monkeypatch.setattr(a2a_server, "_STALL_S", 0.2)
    half = _FIRST[:20]
    quiet = _QuietAnswer(half)
    upstream.response = httpx.Response(200, headers={"content-type": "text/event-stream"}, stream=quiet)
    _route(agent, model="gemini-4-neon")
    calls = agent._routes[TOKEN].calls

    sent, task = await _call(app, STREAM)
    assert await _next_body(sent) == half
    assert await _next_body(sent) == b""
    await asyncio.wait_for(task, 5)

    assert calls.running == 0 and quiet.closed
    assert [(r["outcome"], r["status"]) for r in calls.records] == [("refused", None)]


def test_the_cli_hears_from_a_quiet_answer_well_inside_its_300_s_silence_limit():
    assert a2a_server._KEEPALIVE_S <= 100 and a2a_server._STALL_S <= 270


@pytest.mark.asyncio
async def test_a_cli_that_hangs_up_mid_answer_closes_the_upstream_and_counts_the_call_refused(upstream, agent, app):
    held = _HeldAnswer()
    upstream.response = httpx.Response(200, headers={"content-type": "text/event-stream"}, stream=held)
    _route(agent, model="gemini-4-neon")
    calls = agent._routes[TOKEN].calls
    first_body = asyncio.Event()
    body = json.dumps(_GREQ).encode()

    async def send(message):
        if message["type"] == "http.response.body":
            first_body.set()
            await asyncio.Event().wait()

    async def receive():
        await asyncio.Event().wait()

    scope = {"type": "http", "asgi": {"version": "3.0"}, "http_version": "1.1", "method": "POST", "scheme": "http",
             "path": STREAM, "raw_path": STREAM.encode(), "query_string": b"alt=sse", "root_path": "",
             "headers": [(b"content-length", str(len(body)).encode())],
             "client": ("127.0.0.1", 1), "server": ("127.0.0.1", 8000)}
    requests = [{"type": "http.request", "body": body, "more_body": False}]

    async def first_receive():
        return requests.pop(0) if requests else await receive()

    task = asyncio.create_task(app(scope, first_receive, send))
    await asyncio.wait_for(first_body.wait(), 5)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task

    assert calls.running == 0 and held.closed
    assert [(r["outcome"], r["status"]) for r in calls.records] == [("refused", None)]


@pytest.mark.asyncio
async def test_a_turn_waits_for_a_streaming_answer_and_counts_it_once_ended(upstream, agent, app):
    held = _HeldAnswer()
    upstream.response = httpx.Response(200, headers={"content-type": "text/event-stream"}, stream=held)
    _route(agent, model="gemini-4-neon")
    calls = agent._routes[TOKEN].calls

    sent, task = await _call(app, STREAM)
    await _next_body(sent)
    settled = asyncio.create_task(a2a_server._settled(calls))
    await asyncio.sleep(0.2)
    assert not settled.done()

    held.release.set()
    await asyncio.wait_for(task, 5)
    await asyncio.wait_for(settled, 1)
    assert a2a_server._turn_usage(calls, 0, []).output_tokens == 5


def test_an_error_answer_is_passed_back_whole_and_counts_nothing(upstream, agent, client):
    upstream.response = httpx.Response(429, json={"error": "slow down"})
    _route(agent, model="gemini-4-neon")
    calls = agent._routes[TOKEN].calls

    response = client.post(STREAM + "?alt=sse", json=_GREQ)

    assert (response.status_code, response.json()) == (429, {"error": "slow down"})
    assert calls.running == 0 and [(r["outcome"], r["status"]) for r in calls.records] == [("refused", 429)]


@pytest.mark.asyncio
async def test_a_cli_gone_before_the_answer_starts_still_closes_the_upstream_and_counts_the_call(upstream, agent, app):
    """Sending the response's start fails when the CLI already hung up, before the relay's first chunk is read."""
    held = _HeldAnswer()
    upstream.response = httpx.Response(200, headers={"content-type": "text/event-stream"}, stream=held)
    _route(agent, model="gemini-4-neon")
    calls = agent._routes[TOKEN].calls
    body = json.dumps(_GREQ).encode()
    requests = [{"type": "http.request", "body": body, "more_body": False}]

    async def receive():
        if requests:
            return requests.pop(0)
        await asyncio.Event().wait()

    async def send(message):
        if message["type"] == "http.response.start":
            raise OSError("client gone")

    scope = {"type": "http", "asgi": {"version": "3.0"}, "http_version": "1.1", "method": "POST", "scheme": "http",
             "path": STREAM, "raw_path": STREAM.encode(), "query_string": b"alt=sse", "root_path": "",
             "headers": [(b"content-length", str(len(body)).encode())],
             "client": ("127.0.0.1", 1), "server": ("127.0.0.1", 8000)}
    with pytest.raises(OSError):
        await asyncio.wait_for(app(scope, receive, send), 5)

    assert calls.running == 0 and held.closed
    assert [(r["outcome"], r["status"]) for r in calls.records] == [("refused", None)]


@pytest.mark.asyncio
async def test_a_cli_disconnect_mid_answer_closes_the_upstream_and_counts_the_call_refused(upstream, agent, app):
    """The ASGI server reports the hang-up as an ``http.disconnect`` while the relay waits for more of the answer."""
    held = _HeldAnswer()
    upstream.response = httpx.Response(200, headers={"content-type": "text/event-stream"}, stream=held)
    _route(agent, model="gemini-4-neon")
    calls = agent._routes[TOKEN].calls
    body = json.dumps(_GREQ).encode()
    requests = [{"type": "http.request", "body": body, "more_body": False}]
    first_body = asyncio.Event()

    async def receive():
        if requests:
            return requests.pop(0)
        await first_body.wait()
        return {"type": "http.disconnect"}

    async def send(message):
        if message["type"] == "http.response.body" and message.get("body"):
            first_body.set()

    scope = {"type": "http", "asgi": {"version": "3.0"}, "http_version": "1.1", "method": "POST", "scheme": "http",
             "path": STREAM, "raw_path": STREAM.encode(), "query_string": b"alt=sse", "root_path": "",
             "headers": [(b"content-length", str(len(body)).encode())],
             "client": ("127.0.0.1", 1), "server": ("127.0.0.1", 8000)}
    await asyncio.wait_for(app(scope, receive, send), 5)

    assert calls.running == 0 and held.closed
    assert [(r["outcome"], r["status"]) for r in calls.records] == [("refused", None)]


_BAD_SIGNATURE = {"error": {"code": 400, "message": "Corrupted thought signature.", "status": "INVALID_ARGUMENT",
                            "details": [{"reason": "INVALID_THOUGHT_SIGNATURE"}]}}
_SIGNED = {"contents": [
    {"role": "user", "parts": [{"text": "hello"}]},
    {"role": "model", "parts": [{"text": "plan", "thought": True, "thoughtSignature": "c2lnLTE="},
                                {"functionCall": {"name": "ls", "args": {}}, "thoughtSignature": "c2lnLTI="}]},
    {"role": "user", "parts": [{"functionResponse": {"name": "ls", "response": {"output": "a.txt"}}}]},
]}


def test_a_rejected_thought_signature_is_resent_once_with_googles_stand_in(upstream, agent, client):
    upstream.response = [httpx.Response(400, json=_BAD_SIGNATURE),
                         httpx.Response(200, content=b'data: {"candidates":[]}\n\n',
                                        headers={"content-type": "text/event-stream"})]
    _route(agent, model="gemini-4-neon", project_id="p-1", task_id="t-1")
    calls = agent._routes[TOKEN].calls

    response = client.post(STREAM + "?alt=sse", json=_SIGNED)

    first, second = upstream.requests
    assert json.loads(first.content) == _SIGNED
    resent = json.loads(second.content)
    assert [p.get("thoughtSignature") for p in resent["contents"][1]["parts"]] == [
        "skip_thought_signature_validator"] * 2
    assert resent["contents"][0] == _SIGNED["contents"][0] and resent["contents"][2] == _SIGNED["contents"][2]
    assert str(second.url) == str(first.url) and second.headers["x-litellm-tags"] == first.headers["x-litellm-tags"]
    assert (response.status_code, response.content) == (200, b'data: {"candidates":[]}\n\n')
    assert calls.running == 0 and [r["outcome"] for r in calls.records] == ["unreported"]


def test_a_second_rejection_is_passed_back_and_counts_one_refused_call(upstream, agent, client):
    upstream.response = [httpx.Response(400, json=_BAD_SIGNATURE), httpx.Response(400, json=_BAD_SIGNATURE)]
    _route(agent, model="gemini-4-neon")
    calls = agent._routes[TOKEN].calls

    response = client.post(STREAM + "?alt=sse", json=_SIGNED)

    assert len(upstream.requests) == 2
    assert (response.status_code, response.json()) == (400, _BAD_SIGNATURE)
    assert calls.running == 0 and [(r["outcome"], r["status"]) for r in calls.records] == [("refused", 400)]


@pytest.mark.parametrize("answer", [httpx.Response(400, json=_BAD_SIGNATURE), httpx.Response(400, json={"error": "bad"})])
def test_nothing_is_resent_without_both_a_signature_rejection_and_a_signature_to_replace(upstream, agent, client, answer):
    unsigned = {"contents": [{"role": "user", "parts": [{"text": "hello"}]}]}
    body = unsigned if b"INVALID_THOUGHT_SIGNATURE" in answer.content else _SIGNED
    upstream.response = [answer]
    _route(agent, model="gemini-4-neon")

    response = client.post(STREAM + "?alt=sse", json=body)

    assert len(upstream.requests) == 1 and response.status_code == 400
