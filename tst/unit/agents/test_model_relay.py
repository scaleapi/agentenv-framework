"""The model relay an agent's CLI calls in place of the endpoint: it forwards each call as the endpoint answered it and
counts the call from the answer's own usage. Driven on loopback against a stand-in endpoint."""

from __future__ import annotations

import asyncio
import importlib.util
import json
import sys
from pathlib import Path

import agent_env
import httpx
import pytest
from agentenv_protocol.a2a_agent import Usage
from aiohttp import web

_PATH = Path(agent_env.__file__).parent / "utils" / "model_relay" / "model_relay.py"
_spec = importlib.util.spec_from_file_location("shared_model_relay", _PATH)
model_relay = importlib.util.module_from_spec(_spec)
# Registered first: its dataclass resolves its annotations through the module's entry.
sys.modules[_spec.name] = model_relay
_spec.loader.exec_module(model_relay)

# The relay and the stand-in endpoint listen on loopback.
pytestmark = pytest.mark.usefixtures("socket_enabled")

# A Claude answer through Scale's LiteLLM proxy, streamed: its usage on the last chunk, the cache counted in
# prompt_tokens and named beside it.
CLAUDE_STREAM = (
    'data: {"choices": [{"delta": {"content": "4"}}]}\n\n'
    'data: {"choices": [{"delta": {}, "finish_reason": "stop"}]}\n\n'
    'data: {"choices": [], "usage": {"prompt_tokens": 20948, "completion_tokens": 43, "total_tokens": 20991, '
    '"prompt_tokens_details": {"cached_tokens": 10363}, "cache_read_input_tokens": 10363, '
    '"cache_creation_input_tokens": 199}}\n\n'
    "data: [DONE]\n\n"
)


class Endpoint:
    """The stand-in endpoint: answers each request with the next of ``answers`` (status, body, content type), and
    keeps what each request carried."""

    def __init__(self) -> None:
        self.answers: list[tuple[int, str, str]] = []
        self.requests: list[dict] = []
        self.hold: asyncio.Event | None = None
        self.hold_headers: asyncio.Event | None = None
        # Each answer written this many bytes at a time, when set, rather than an event at a time.
        self.write_bytes: int | None = None
        # How many requests, from the first, have their connection closed before any answer.
        self.drop = 0

    async def handle(self, request: web.Request) -> web.StreamResponse:
        self.requests.append({"method": request.method, "path": request.path_qs, "body": await request.read(),
                              "headers": {name.lower(): value for name, value in request.headers.items()}})
        if self.drop:
            self.drop -= 1
            request.transport.close()
            return web.Response()
        status, body, kind = self.answers.pop(0)
        if self.hold_headers is not None:
            await self.hold_headers.wait()
        response = web.StreamResponse(status=status, headers={"content-type": kind})
        await response.prepare(request)
        if self.write_bytes is not None:
            encoded = body.encode()
            for start in range(0, len(encoded), self.write_bytes):
                await response.write(encoded[start:start + self.write_bytes])
                await asyncio.sleep(0)
            await response.write_eof()
            return response
        chunks = body.split("\n\n")
        for index, chunk in enumerate(chunks):
            await response.write((chunk + ("\n\n" if index < len(chunks) - 1 else "")).encode())
            if self.hold is not None and index == 0:
                await self.hold.wait()
        await response.write_eof()
        return response


async def _serve(endpoint: Endpoint) -> tuple[web.AppRunner, str]:
    app = web.Application()
    app.router.add_route("*", "/{path:.*}", endpoint.handle)
    runner = web.AppRunner(app)
    await runner.setup()
    site = web.TCPSite(runner, "127.0.0.1", 0)
    await site.start()
    return runner, f"http://127.0.0.1:{site._server.sockets[0].getsockname()[1]}"


def _through_relay(answers, exercise, **relay_options):
    """Run ``exercise(client, relay_root)`` against a relay to a stand-in endpoint answering ``answers``; returns what
    it returned, the relay's calls and the endpoint."""
    endpoint, calls = Endpoint(), model_relay.Calls()
    endpoint.answers = list(answers)
    endpoint.calls = calls

    async def run():
        runner, upstream = await _serve(endpoint)
        try:
            async with model_relay.model_relay(upstream, calls, **relay_options) as root:
                async with httpx.AsyncClient(timeout=10) as client:
                    return await exercise(client, root, endpoint)
        finally:
            await runner.cleanup()

    return asyncio.run(run()), calls, endpoint


def _chat(client, root, **headers):
    return client.post(f"{root}/v1/chat/completions", json={"model": "m", "stream": True}, headers=headers)


def test_a_streamed_answer_is_forwarded_as_sent_and_counted_from_its_usage():
    async def exercise(client, root, endpoint):
        return (await _chat(client, root, authorization="Bearer sk-cli")).text

    text, calls, endpoint = _through_relay([(200, CLAUDE_STREAM, "text/event-stream")], exercise)

    assert text == CLAUDE_STREAM
    assert endpoint.requests[0]["path"] == "/v1/chat/completions"
    assert endpoint.requests[0]["headers"]["authorization"] == "Bearer sk-cli"
    assert endpoint.requests[0]["headers"]["accept-encoding"] == "identity"
    ((_, usage),) = calls.answered
    assert (usage.input_tokens, usage.output_tokens, usage.cache_read_tokens, usage.cache_write_tokens,
            usage.input_includes_cache) == (20948, 43, 10363, 199, True)


def test_each_shape_of_answer_is_read():
    responses = ('data: {"type": "response.completed", "response": {"usage": {"input_tokens": 900, '
                 '"input_tokens_details": {"cached_tokens": 512}, "output_tokens": 7}}}\n\n')
    messages = ('data: {"type": "message_start", "message": {"usage": {"input_tokens": 3, '
                '"cache_read_input_tokens": 800, "cache_creation_input_tokens": 0, "output_tokens": 1}}}\n\n'
                'data: {"type": "message_delta", "usage": {"output_tokens": 12}}\n\n')
    body = json.dumps({"choices": [], "usage": {"prompt_tokens": 50, "completion_tokens": 5}})

    async def exercise(client, root, endpoint):
        await client.post(f"{root}/v1/responses", json={})
        await client.post(f"{root}/v1/messages", json={})
        await client.post(f"{root}/v1/chat/completions", json={})

    _, calls, _ = _through_relay([(200, responses, "text/event-stream"), (200, messages, "text/event-stream"),
                                  (200, body, "application/json")], exercise)

    assert [(usage.input_tokens, usage.output_tokens, usage.cache_read_tokens) for _, usage in calls.answered] == [
        (900, 7, 512), (803, 12, 800), (50, 5, None)]


def test_each_shape_of_answer_names_its_service_level():
    chat = json.dumps({"service_tier": "priority", "choices": [], "usage": {"prompt_tokens": 50, "completion_tokens": 5}})
    chat_stream = ('data: {"service_tier": "default", "choices": [{"delta": {"content": "4"}}]}\n\n'
                   'data: {"service_tier": "default", "choices": [], "usage": {"prompt_tokens": 9, '
                   '"completion_tokens": 1}}\n\n')
    responses = ('data: {"type": "response.created", "response": {"service_tier": "auto"}}\n\n'
                 'data: {"type": "response.completed", "response": {"service_tier": "flex", "usage": '
                 '{"input_tokens": 900, "output_tokens": 7}}}\n\n')
    messages = ('data: {"type": "message_start", "message": {"usage": {"input_tokens": 3, "output_tokens": 1, '
                '"service_tier": "standard"}}}\n\n'
                'data: {"type": "message_delta", "usage": {"output_tokens": 12, "speed": "fast"}}\n\n')

    async def exercise(client, root, endpoint):
        for path in ("chat/completions", "chat/completions", "responses", "messages"):
            await client.post(f"{root}/v1/{path}", json={})

    _, calls, _ = _through_relay([(200, chat, "application/json"), (200, chat_stream, "text/event-stream"),
                                  (200, responses, "text/event-stream"), (200, messages, "text/event-stream")],
                                 exercise)

    assert [(usage.service_tier, usage.speed) for _, usage in calls.answered] == [
        ("priority", None), ("default", None), ("flex", None), ("standard", "fast")]


@pytest.mark.parametrize("levels, expected", [
    ([("default", None), ("standard", "standard")], ("default", "standard")),
    ([("priority", None), ("default", None)], ("mixed", None)),
    ([(None, None), (None, None)], (None, None)),
], ids=["agree", "disagree", "none"])
def test_a_turns_service_level_is_the_one_its_calls_agree_on(levels, expected):
    calls = model_relay.Calls()
    for tier, speed in levels:
        calls.add(200, Usage(input_tokens=10, output_tokens=1, service_tier=tier, speed=speed), "gpt-4.1-mini")

    usage = calls.usage(0)

    assert (usage.service_tier, usage.speed) == expected
    assert calls.service_level() == {name: level for name, level in zip(("service_tier", "speed"), expected) if level}
    assert all(row.to_dict().keys().isdisjoint({"service_tier", "speed"}) for row in usage.models)


def test_a_refused_call_counts_nothing_and_one_answered_without_usage_is_unknown():
    no_usage = 'data: {"choices": [{"delta": {"content": "hi"}}]}\n\n'
    zeros = json.dumps({"usage": {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}})

    async def exercise(client, root, endpoint):
        return [(await _chat(client, root)).status_code for _ in range(3)]

    statuses, calls, _ = _through_relay([(429, '{"error": "slow down"}', "application/json"),
                                         (200, no_usage, "text/event-stream"), (200, zeros, "application/json")],
                                        exercise)

    assert statuses == [429, 200, 200]
    assert (calls.answered, calls.unreported, calls.refused) == ([], 2, 1)
    assert calls.usage(3).to_dict() == {"tool_call_count": 3, "provider_details": {"model_calls": 2,
                                                                                    "unreported_calls": 2}}


def test_a_call_whose_cli_hung_up_is_read_to_its_end_and_counted():
    async def exercise(client, root, endpoint):
        endpoint.hold = asyncio.Event()
        async with client.stream("POST", f"{root}/v1/chat/completions", json={}) as answer:
            async for _ in answer.aiter_bytes():
                break
        endpoint.hold.set()

    _, calls, _ = _through_relay([(200, CLAUDE_STREAM, "text/event-stream")], exercise)

    assert [usage.input_tokens for _, usage in calls.answered] == [20948]


def test_a_sink_is_handed_each_call_as_it_ends_with_its_counts_and_times():
    records = []
    endpoint, calls = Endpoint(), model_relay.Calls(sink=records.append)
    endpoint.answers = [(200, CLAUDE_STREAM, "text/event-stream"), (503, "busy", "text/plain")]

    async def run():
        runner, upstream = await _serve(endpoint)
        try:
            async with model_relay.model_relay(upstream, calls) as root:
                async with httpx.AsyncClient(timeout=10) as client:
                    await _chat(client, root)
                    await _chat(client, root)
        finally:
            await runner.cleanup()

    asyncio.run(run())

    answered, refused = records
    assert {k: answered[k] for k in ("type", "via", "model", "status", "outcome")} == {
        "type": "agentenv.model_call", "via": "relay", "model": "m", "status": 200, "outcome": "answered"}
    assert answered["usage"] == {"input_tokens": 20948, "output_tokens": 43, "total_tokens": 20991,
                                 "cache_read_tokens": 10363, "cache_write_tokens": 199, "input_includes_cache": True}
    assert answered["started"] <= answered["timestamp"] <= refused["started"] <= refused["timestamp"]
    assert (refused["outcome"], refused["status"], "usage" in refused) == ("refused", 503, False)


def test_a_sink_that_raises_leaves_the_call_answered_and_counted():
    def broken(record):
        raise RuntimeError("the turn's trajectory went away")

    endpoint, calls = Endpoint(), model_relay.Calls(sink=broken)
    endpoint.answers = [(200, CLAUDE_STREAM, "text/event-stream")]

    async def run():
        runner, upstream = await _serve(endpoint)
        try:
            async with model_relay.model_relay(upstream, calls) as root:
                async with httpx.AsyncClient(timeout=10) as client:
                    return (await _chat(client, root)).text
        finally:
            await runner.cleanup()

    assert asyncio.run(run()) == CLAUDE_STREAM
    assert [usage.input_tokens for _, usage in calls.answered] == [20948]


def _sunk(answers, exercise, **relay_options):
    """``_through_relay`` with a sink: returns the records it was handed and the calls."""
    records = []
    endpoint, calls = Endpoint(), model_relay.Calls(sink=records.append)
    endpoint.answers = list(answers)

    async def run():
        runner, upstream = await _serve(endpoint)
        try:
            async with model_relay.model_relay(upstream, calls, **relay_options) as root:
                async with httpx.AsyncClient(timeout=10) as client:
                    await exercise(client, root)
        finally:
            await runner.cleanup()

    asyncio.run(run())
    return records, calls


def test_what_describe_says_of_each_calls_request_joins_its_record_but_never_over_its_own_fields():
    seen = []

    def describe(headers, body):
        seen.append((headers.get("X-Grok-Session-Id"), json.loads(body)["model"]))
        return {"grok": {"session": headers.get("x-grok-session-id")}, "outcome": "forged"}

    async def exercise(client, root):
        await _chat(client, root, **{"x-grok-session-id": "s1"})
        await _chat(client, root, **{"x-grok-session-id": "s2"})
        await client.get(f"{root}/v1/models")

    records, calls = _sunk([(200, CLAUDE_STREAM, "text/event-stream"), (503, "busy", "text/plain"),
                            (200, "{}", "application/json")], exercise, describe=describe,
                           headers={"authorization": "Bearer sk-relay"})

    assert seen == [("s1", "m"), ("s2", "m")]
    assert [(record["grok"], record["outcome"], record["status"]) for record in records] == [
        ({"session": "s1"}, "answered", 200), ({"session": "s2"}, "refused", 503)]
    assert records[0]["usage"]["input_tokens"] == 20948 and records[0]["type"] == "agentenv.model_call"
    assert (len(calls.answered), calls.refused) == (1, 1)


def test_a_describe_that_raises_is_logged_and_leaves_the_record_as_it_was(caplog):
    def describe(headers, body):
        raise KeyError("x-grok-session-id")

    async def exercise(client, root):
        assert (await _chat(client, root)).text == CLAUDE_STREAM

    records, calls = _sunk([(200, CLAUDE_STREAM, "text/event-stream")], exercise, describe=describe)

    (record,) = records
    assert set(record) == {"type", "via", "model", "status", "outcome", "usage", "started", "timestamp"}
    assert record["outcome"] == "answered" and [usage.input_tokens for _, usage in calls.answered] == [20948]
    assert "the model relay's describe failed" in caplog.text


def test_a_call_whose_cli_hung_up_before_the_answer_began_is_still_counted():
    """Only the wait for the answer times out, so a slow connect under load isn't taken for the hang-up, and the call
    is waited for until the relay has counted it."""
    async def exercise(client, root, endpoint):
        endpoint.hold_headers = asyncio.Event()
        with pytest.raises(httpx.ReadTimeout):
            await client.post(f"{root}/v1/chat/completions", json={}, timeout=httpx.Timeout(10, read=0.3))
        endpoint.hold_headers.set()
        async with asyncio.timeout(10):
            while not endpoint.calls.answered:
                await asyncio.sleep(0.02)

    _, calls, _ = _through_relay([(200, CLAUDE_STREAM, "text/event-stream")], exercise)

    assert [usage.input_tokens for _, usage in calls.answered] == [20948]


def test_a_long_streams_usage_is_read_however_long_it_ran():
    """The usage comes last, so it's read as the stream passes, not from a kept prefix of it."""
    chunk = 'data: {"choices": [{"delta": {"content": "%s"}}]}\n\n' % ("x" * 4000)
    reader = model_relay.AnswerReader(stream=True)
    for _ in range(20_000):
        reader.feed(chunk.encode())
    reader.feed(CLAUDE_STREAM.encode())

    assert reader.usage().input_tokens == 20948


def test_a_streams_usage_split_across_reads_is_read_whole():
    """Read 7 bytes at a time, the first read ``data: {``, and 1 byte at a time, ``d`` first."""
    encoded = CLAUDE_STREAM.encode()
    for size in (7, 1):
        reader = model_relay.AnswerReader(stream=True)
        for start in range(0, len(encoded), size):
            reader.feed(encoded[start:start + size])

        assert (reader.usage().input_tokens, reader.usage().cache_write_tokens) == (20948, 199)


def test_a_relayed_stream_written_a_byte_at_a_time_is_counted():
    """The relay judges an answer by its content type, so a stream whose first read is ``d`` is still a stream."""
    async def exercise(client, root, endpoint):
        endpoint.write_bytes = 1
        return (await _chat(client, root)).text

    text, calls, _ = _through_relay([(200, CLAUDE_STREAM, "text/event-stream")], exercise)

    assert text == CLAUDE_STREAM
    assert [usage.input_tokens for _, usage in calls.answered] == [20948]


def test_another_turns_path_reaches_nothing_and_other_routes_are_not_calls():
    async def exercise(client, root, endpoint):
        stale = await client.post(root.rsplit("/", 1)[0] + "/0123/v1/chat/completions", json={})
        models = await client.get(f"{root}/v1/models")
        return stale.status_code, models.json()

    (stale, models), calls, endpoint = _through_relay([], exercise, models=["m"])

    assert stale == 404 and models == {"object": "list", "data": [{"id": "m", "object": "model"}]}
    assert endpoint.requests == [] and (calls.answered, calls.unreported, calls.refused) == ([], 0, 0)


CATALOG = json.dumps({"models": [{"id": "muse-spark-1.3", "context_window": 1007997}]})


def test_a_root_path_is_forwarded_at_the_relays_origin_as_the_endpoint_serves_it_and_is_no_model_call():
    """Muse Code GETs its catalog root-relative (``<origin>/muse-code/models``), not under its base URL; the relay's
    own ``models`` list doesn't stand in for it."""
    async def exercise(client, root, endpoint):
        answer = await client.get(root.rsplit("/", 1)[0] + "/muse-code/models?client=exec",
                                  headers={"authorization": "Bearer placeholder"})
        return answer.status_code, answer.text

    records = []
    endpoint, calls = Endpoint(), model_relay.Calls(sink=records.append)
    endpoint.answers = [(200, CATALOG, "application/json")]

    async def run():
        runner, upstream = await _serve(endpoint)
        try:
            async with model_relay.model_relay(upstream, calls, headers={"authorization": "Bearer sk-relay"},
                                               models=["m"], root_paths=("muse-code/",)) as root:
                async with httpx.AsyncClient(timeout=10) as client:
                    return await exercise(client, root, endpoint)
        finally:
            await runner.cleanup()

    status, text = asyncio.run(run())

    assert (status, text) == (200, CATALOG)
    (request,) = endpoint.requests
    assert (request["method"], request["path"], request["headers"]["authorization"]) == (
        "GET", "/muse-code/models?client=exec", "Bearer sk-relay")
    assert records == [] and (calls.answered, calls.unreported, calls.refused) == ([], 0, 0)


@pytest.mark.parametrize("dropped, status", [(2, 200), (4, 200), (100, 502)])
def test_a_get_the_endpoint_gave_no_answer_to_is_asked_again(monkeypatch, dropped, status):
    monkeypatch.setattr(model_relay, "_GET_RETRY_S", 0)

    async def exercise(client, root, endpoint):
        endpoint.drop = dropped
        answer = await client.get(root.rsplit("/", 1)[0] + "/muse-code/models")
        return answer.status_code

    answered, calls, endpoint = _through_relay([(200, CATALOG, "application/json")], exercise,
                                               root_paths=("muse-code/",))

    assert answered == status
    assert len(endpoint.requests) == dropped + 1 if status == 200 else len(endpoint.requests) >= model_relay._GET_ATTEMPTS


def test_a_model_call_the_endpoint_gave_no_answer_to_is_never_sent_again(monkeypatch):
    monkeypatch.setattr(model_relay, "_GET_RETRY_S", 0)

    async def exercise(client, root, endpoint):
        endpoint.drop = 1
        return (await _chat(client, root)).status_code

    answered, calls, endpoint = _through_relay([(200, CLAUDE_STREAM, "text/event-stream")], exercise)

    assert answered == 502 and len(endpoint.requests) == 1 and calls.refused == 1


def test_a_page_the_relay_was_given_answers_a_get_of_it_without_the_endpoint():
    async def exercise(client, root, endpoint):
        origin = root.rsplit("/", 1)[0]
        cached = await client.get(f"{origin}/muse-code/models")
        other = await client.get(f"{origin}/muse-code/other")
        return cached.status_code, cached.json(), other.status_code

    answers = [(200, "{}", "application/json")]
    (status, body, other), calls, endpoint = _through_relay(
        answers, exercise, root_paths=("muse-code/",), pages={"muse-code/models": CATALOG.encode()})

    assert (status, body, other) == (200, json.loads(CATALOG), 200)
    assert [request["path"] for request in endpoint.requests] == ["/muse-code/other"]


def test_a_root_path_not_listed_reaches_nothing():
    async def exercise(client, root, endpoint):
        origin = root.rsplit("/", 1)[0]
        return [(await client.get(f"{origin}/{path}")).status_code
                for path in ("other/models", "muse-codex/models", "v1/responses")]

    statuses, calls, endpoint = _through_relay([], exercise, root_paths=("muse-code/",))

    assert statuses == [404, 404, 404]
    assert endpoint.requests == [] and (calls.answered, calls.unreported, calls.refused) == ([], 0, 0)


def test_a_root_path_call_route_is_described_rewritten_and_counted_as_one_under_the_root_is():
    async def rewrite(body):
        return body.replace(b'"m"', b'"meta_ai/m"')

    def describe(headers, body):
        return {"muse": {"role": headers.get("x-tbh-agent-role")}}

    async def exercise(client, root):
        origin = root.rsplit("/", 1)[0]
        await client.post(f"{origin}/muse-code/v1/responses", json={"model": "m"},
                          headers={"x-tbh-agent-role": "main"})
        await _chat(client, root, **{"x-tbh-agent-role": "main"})

    responses = ('data: {"type": "response.completed", "response": {"usage": {"input_tokens": 900, '
                 '"input_tokens_details": {"cached_tokens": 512}, "output_tokens": 7}}}\n\n')
    records, calls = _sunk([(200, responses, "text/event-stream"), (200, CLAUDE_STREAM, "text/event-stream")],
                           exercise, rewrite=rewrite, describe=describe, root_paths=("muse-code/",))

    assert [(record["model"], record["muse"], record["usage"]["input_tokens"]) for record in records] == [
        ("meta_ai/m", {"role": "main"}, 900), ("meta_ai/m", {"role": "main"}, 20948)]
    assert [model for model, _ in calls.answered] == ["meta_ai/m", "meta_ai/m"]


def test_the_routes_under_the_root_are_unchanged_beside_root_paths():
    async def exercise(client, root, endpoint):
        await _chat(client, root)
        await client.post(f"{root}/muse-code/v1/embeddings", json={"model": "m"})
        return [(await client.get(f"{root}/{path}")).json() for path in ("v1/models", "muse-code/models")]

    answers = [(200, CLAUDE_STREAM, "text/event-stream"), (200, "{}", "application/json")]
    listed, calls, endpoint = _through_relay(answers, exercise, models=["m"], root_paths=("muse-code/",))

    assert [request["path"] for request in endpoint.requests] == ["/v1/chat/completions", "/muse-code/v1/embeddings"]
    assert listed == [{"object": "list", "data": [{"id": "m", "object": "model"}]}] * 2
    assert [usage.input_tokens for _, usage in calls.answered] == [20948]


def test_the_relays_headers_replace_the_clis():
    async def exercise(client, root, endpoint):
        await _chat(client, root, authorization="Bearer placeholder", **{"x-cli": "1"})

    _, _, endpoint = _through_relay([(200, CLAUDE_STREAM, "text/event-stream")], exercise,
                                    headers={"authorization": "Bearer sk-relay", "x-litellm-tags": "taskId:t1"})

    sent = endpoint.requests[0]["headers"]
    assert (sent["authorization"], sent["x-litellm-tags"], "x-cli" in sent) == ("Bearer sk-relay", "taskId:t1", False)
    assert sent["content-type"] == "application/json"


def test_a_rewrite_changes_each_model_call_before_it_goes_and_leaves_other_routes_alone():
    async def rewrite(body):
        return body.replace(b'"m"', b'"rewritten"')

    async def exercise(client, root, endpoint):
        await _chat(client, root)
        await client.post(f"{root}/v1/embeddings", json={"model": "m"})

    _, calls, endpoint = _through_relay([(200, CLAUDE_STREAM, "text/event-stream"), (200, "{}", "application/json")],
                                        exercise, rewrite=rewrite)

    assert json.loads(endpoint.requests[0]["body"])["model"] == "rewritten"
    assert json.loads(endpoint.requests[1]["body"])["model"] == "m"
    assert len(calls.answered) == 1


def test_a_refused_call_is_answered_by_the_relay_with_its_reason_and_goes_no_further(caplog):
    async def rewrite(body):
        raise model_relay.Refusal("no date for the model")

    async def exercise(client, root, endpoint):
        answer = await _chat(client, root)
        return answer.status_code, answer.json()

    (status, answer), calls, endpoint = _through_relay([], exercise, rewrite=rewrite)

    assert status == 400 and answer["error"]["message"] == "no date for the model"
    assert endpoint.requests == [] and (calls.answered, calls.unreported, calls.refused) == ([], 0, 1)
    assert "model relay refused a call: no date for the model" in caplog.text


def test_a_rewrite_that_fails_is_answered_by_the_relay_with_the_error_rather_than_a_500_a_cli_retries():
    async def rewrite(body):
        raise ValueError("bad body")

    async def exercise(client, root, endpoint):
        answer = await _chat(client, root)
        return answer.status_code, answer.json()

    (status, answer), calls, endpoint = _through_relay([], exercise, rewrite=rewrite)

    assert status == 400 and answer["error"]["message"] == "model relay: ValueError: bad body"
    assert endpoint.requests == [] and (calls.answered, calls.unreported, calls.refused) == ([], 0, 1)


REFUSAL = '{"error": {"message": "too many"}}'


def _resend(status, body, refusal):
    return body.replace(b'"m"', b'"again"') if status == 400 and b"too many" in refusal else None


def test_a_refused_call_resend_names_is_sent_again_and_only_its_answer_reaches_the_cli_and_counts():
    async def exercise(client, root, endpoint):
        return (await _chat(client, root)).text

    text, calls, endpoint = _through_relay([(400, REFUSAL, "application/json"), (200, CLAUDE_STREAM, "text/event-stream")],
                                           exercise, resend=_resend)

    assert text == CLAUDE_STREAM
    assert [json.loads(sent["body"])["model"] for sent in endpoint.requests] == ["m", "again"]
    assert (len(calls.answered), calls.refused) == (1, 0)


def test_a_refusal_resend_leaves_reaches_the_cli_as_the_endpoint_sent_it():
    async def exercise(client, root, endpoint):
        answer = await _chat(client, root)
        return answer.status_code, answer.text

    (status, text), calls, endpoint = _through_relay([(500, REFUSAL, "application/json")], exercise, resend=_resend)

    assert (status, text) == (500, REFUSAL) and len(endpoint.requests) == 1 and calls.refused == 1


def test_a_call_refused_again_is_sent_again_up_to_the_relays_bound():
    """A model can need two changes, such as a lower output cap and then thinking within a budget."""
    async def exercise(client, root, endpoint):
        answer = await _chat(client, root)
        return answer.status_code, answer.text

    def again(status, body, refusal):
        return body.replace(b"}", b',"n":1}', 1)

    refused = [(400, REFUSAL, "application/json")] * (model_relay._RESENDS + 1)
    (status, text), calls, endpoint = _through_relay(refused, exercise, resend=again)

    assert (status, text) == (400, REFUSAL) and len(endpoint.requests) == model_relay._RESENDS + 1
    chained, calls, endpoint = _through_relay([*refused[:2], (200, CLAUDE_STREAM, "text/event-stream")], exercise,
                                              resend=again)
    assert chained == (200, CLAUDE_STREAM) and len(endpoint.requests) == 3 and len(calls.answered) == 1


def test_what_sent_says_of_the_body_that_went_joins_the_calls_record():
    records = []

    async def exercise(client, root, endpoint):
        return (await _chat(client, root)).status_code

    endpoint, calls = Endpoint(), model_relay.Calls(sink=records.append)
    endpoint.answers = [(400, REFUSAL, "application/json"), (200, CLAUDE_STREAM, "text/event-stream")]

    async def run():
        runner, upstream = await _serve(endpoint)
        try:
            async with model_relay.model_relay(upstream, calls, resend=_resend,
                                               sent=lambda body: {"sent": json.loads(body)["model"]}) as root:
                async with httpx.AsyncClient(timeout=10) as client:
                    return await exercise(client, root, endpoint)
        finally:
            await runner.cleanup()

    assert asyncio.run(run()) == 200
    ((record),) = records
    assert record["sent"] == "again" and record["outcome"] == "answered"


def test_an_unreachable_endpoint_is_a_502_and_counts_nothing():
    calls = model_relay.Calls()

    async def run():
        async with model_relay.model_relay("http://127.0.0.1:9", calls) as root:
            async with httpx.AsyncClient(timeout=10) as client:
                return (await _chat(client, root)).status_code

    assert asyncio.run(run()) == 502
    assert (calls.answered, calls.unreported, calls.refused) == ([], 0, 1)


def test_the_calls_usage_sums_them_with_the_cache_in_the_input():
    calls = model_relay.Calls()
    calls.add(200, model_relay.answer_usage(CLAUDE_STREAM.encode()))
    calls.add(200, model_relay.answer_usage(json.dumps({"usage": {"prompt_tokens": 1000, "completion_tokens": 10,
                                                                  "prompt_tokens_details": {"cached_tokens": 900}}})
                                            .encode()))
    calls.add(200, model_relay.answer_usage(b'data: {"choices": []}\n\n'))

    assert calls.usage(2).to_dict() == {
        "tool_call_count": 2, "input_tokens": 21948, "output_tokens": 53, "total_tokens": 22001,
        "cache_read_tokens": 11263, "cache_write_tokens": 199, "input_includes_cache": True,
        "provider_details": {"model_calls": 3, "unreported_calls": 1}}


# Mistral 5's reasoning models give a message's content as a list of parts: the thinking first, then the text, a
# chunk's delta as much as a whole answer's message (seen on mistral-5-0-flash and mistral-5-0-nano through SMIG).
MISTRAL_STREAM = (
    'data: {"object": "chat.completion.chunk", "model": "mistral-5-0-flash", "choices": [{"index": 0, "delta": '
    '{"role": "assistant", "content": [{"type": "thinking", "thinking": [{"type": "text", "text": "Plan: "}]}]}}]}\n\n'
    'data: {"object": "chat.completion.chunk", "model": "mistral-5-0-flash", "choices": [{"index": 0, "delta": '
    '{"content": [{"type": "thinking", "thinking": [{"type": "text", "text": "list the files."}]}]}}]}\n\n'
    'data: {"object": "chat.completion.chunk", "model": "mistral-5-0-flash", "choices": [{"index": 0, "delta": '
    '{"content": [{"type": "text", "text": "Listing them."}]}}]}\n\n'
    'data: {"object": "chat.completion.chunk", "model": "mistral-5-0-flash", "choices": [{"index": 0, "delta": '
    '{"content": "", "tool_calls": [{"index": 0, "id": "c1", "type": "function", "function": {"name": "ls", '
    '"arguments": "{}"}}]}, "finish_reason": "tool_calls"}]}\n\n'
    'data: {"object": "chat.completion.chunk", "choices": [], "usage": {"prompt_tokens": 120, '
    '"completion_tokens": 30}}\n\n'
    "data: [DONE]\n\n"
)


def _events(text):
    return [json.loads(line[5:]) for line in text.split("\n") if line.startswith("data:") and "[DONE]" not in line]


@pytest.mark.parametrize("write_bytes", [None, 7], ids=["by-event", "split-mid-line"])
def test_a_flattened_stream_gives_list_content_as_text_and_its_thinking_as_reasoning(write_bytes):
    async def exercise(client, root, endpoint):
        endpoint.write_bytes = write_bytes
        return (await _chat(client, root)).text

    text, calls, _ = _through_relay([(200, MISTRAL_STREAM, "text/event-stream")], exercise, flatten=True)

    deltas = [event["choices"][0]["delta"] for event in _events(text) if event["choices"]]
    assert all(not isinstance(delta.get("content"), list) for delta in deltas)
    assert [(delta.get("content"), delta.get("reasoning_content")) for delta in deltas[:3]] == [
        (None, "Plan: "), (None, "list the files."), ("Listing them.", None)]
    # A string content, the tool call and the usage chunk come through as sent.
    assert deltas[3]["content"] == "" and deltas[3]["tool_calls"][0]["function"]["name"] == "ls"
    assert text.endswith("data: [DONE]\n\n")
    assert MISTRAL_STREAM.split("\n\n")[3] in text
    ((_, usage),) = calls.answered
    assert (usage.input_tokens, usage.output_tokens) == (120, 30)


def test_a_flattened_whole_answer_gives_its_message_content_as_text():
    body = json.dumps({"choices": [{"index": 0, "message": {"role": "assistant", "content": [
        {"type": "thinking", "thinking": "Easy."}, {"type": "text", "text": "4"}]}, "finish_reason": "stop"}],
        "usage": {"prompt_tokens": 9, "completion_tokens": 2}})

    async def exercise(client, root, endpoint):
        return (await client.post(f"{root}/v1/chat/completions", json={"model": "m"})).json()

    answer, calls, _ = _through_relay([(200, body, "application/json")], exercise, flatten=True)

    message = answer["choices"][0]["message"]
    assert (message["content"], message["reasoning_content"]) == ("4", "Easy.")
    ((_, usage),) = calls.answered
    assert (usage.input_tokens, usage.output_tokens) == (9, 2)


def test_flatten_leaves_string_content_refusals_and_other_routes_as_the_endpoint_sent_them():
    refusal = '{"error": {"content": [1]}}'
    responses = 'data: {"type": "response.output_text.delta", "content": [{"type": "text"}]}\n\n'

    async def exercise(client, root, endpoint):
        return [(await _chat(client, root)).text,
                (await _chat(client, root)).text,
                (await client.post(f"{root}/v1/responses", json={})).text]

    texts, _, _ = _through_relay([(200, CLAUDE_STREAM, "text/event-stream"), (400, refusal, "application/json"),
                                  (200, responses, "text/event-stream")], exercise, flatten=True)

    assert texts == [CLAUDE_STREAM, refusal, responses]


def test_without_flatten_list_content_is_forwarded_as_sent():
    async def exercise(client, root, endpoint):
        return (await _chat(client, root)).text

    text, _, _ = _through_relay([(200, MISTRAL_STREAM, "text/event-stream")], exercise)

    assert text == MISTRAL_STREAM


def test_flatten_content_appends_thinking_to_reasoning_already_given_and_skips_unknown_parts():
    chunk = {"choices": [{"delta": {"reasoning_content": "a", "content": [
        {"type": "thinking", "thinking": [{"type": "text", "text": "b"}, {"type": "text", "text": "c"}]},
        {"type": "reference", "reference_ids": [1]}, {"type": "text", "text": "x"}, "y"]}}]}

    assert model_relay.flatten_content(chunk) is True
    assert chunk["choices"][0]["delta"] == {"reasoning_content": "abc", "content": "xy"}
    assert model_relay.flatten_content({"choices": [{"delta": {"content": "s"}}]}) is False


_HISTORY = {"model": "m", "stream": True, "messages": [
    {"role": "user", "content": "go"},
    {"role": "assistant", "content": "Running it.", "reasoning_content": "Plan.", "tool_calls": [
        {"id": "c1", "type": "function", "function": {"name": "ls", "arguments": "{}"}}]},
    {"role": "tool", "tool_call_id": "c1", "content": "a.txt"}]}


def _assistant(request):
    return json.loads(request["body"])["messages"][1]


def test_once_an_answer_was_flattened_later_calls_go_without_the_thinking_sent_back():
    async def exercise(client, root, endpoint):
        await _chat(client, root)
        return (await client.post(f"{root}/v1/chat/completions", json=_HISTORY)).status_code

    status, calls, endpoint = _through_relay([(200, MISTRAL_STREAM, "text/event-stream"),
                                              (200, CLAUDE_STREAM, "text/event-stream")], exercise, flatten=True)

    assert status == 200
    assert "reasoning_content" not in _assistant(endpoint.requests[1])
    assert _assistant(endpoint.requests[1])["tool_calls"][0]["id"] == "c1"


def test_thinking_sent_back_reaches_an_endpoint_that_never_gave_content_parts():
    # Models that stream reasoning_content themselves (Kimi, GLM) keep getting it back.
    async def exercise(client, root, endpoint):
        await _chat(client, root)
        return (await client.post(f"{root}/v1/chat/completions", json=_HISTORY)).status_code

    _, _, endpoint = _through_relay([(200, CLAUDE_STREAM, "text/event-stream"),
                                     (200, CLAUDE_STREAM, "text/event-stream")], exercise, flatten=True)

    assert _assistant(endpoint.requests[1])["reasoning_content"] == "Plan."


def test_a_call_refused_for_the_thinking_sent_back_is_sent_again_without_it():
    refusal = json.dumps({"detail": [{"type": "extra_forbidden",
                                      "loc": ["body", "messages", 1, "assistant", "reasoning_content"],
                                      "msg": "Extra inputs are not permitted"}]})

    async def exercise(client, root, endpoint):
        first = await client.post(f"{root}/v1/chat/completions", json=_HISTORY)
        later = await client.post(f"{root}/v1/chat/completions", json=_HISTORY)
        return first.status_code, first.text, later.status_code

    (status, text, later), calls, endpoint = _through_relay(
        [(422, refusal, "application/json"), (200, MISTRAL_STREAM, "text/event-stream"),
         (200, CLAUDE_STREAM, "text/event-stream")], exercise, flatten=True)

    assert (status, later) == (200, 200)
    assert "reasoning_content" in _assistant(endpoint.requests[0])
    assert "reasoning_content" not in _assistant(endpoint.requests[1])
    # Learned: the next call goes without it the first time.
    assert len(endpoint.requests) == 3 and "reasoning_content" not in _assistant(endpoint.requests[2])
    assert '"reasoning_content": "Plan: "' in text
    assert len(calls.answered) == 2  # the refused send is not a call of its own


def test_without_flatten_a_refusal_naming_the_thinking_reaches_the_cli():
    refusal = '{"detail": "reasoning_content: Extra inputs are not permitted"}'

    async def exercise(client, root, endpoint):
        return (await client.post(f"{root}/v1/chat/completions", json=_HISTORY)).status_code

    status, _, endpoint = _through_relay([(422, refusal, "application/json")], exercise)

    assert status == 422 and len(endpoint.requests) == 1


def test_a_refusal_that_wants_the_thinking_on_a_message_reaches_the_cli_and_keeps_it_on_later_calls():
    refusal = json.dumps({"detail": [{"type": "missing", "loc": ["body", "messages", 1, "assistant", "reasoning_content"],
                                      "msg": "Field required"}]})

    async def exercise(client, root, endpoint):
        first = await client.post(f"{root}/v1/chat/completions", json=_HISTORY)
        later = await client.post(f"{root}/v1/chat/completions", json=_HISTORY)
        return first.status_code, later.status_code

    (status, later), _, endpoint = _through_relay(
        [(422, refusal, "application/json"), (200, CLAUDE_STREAM, "text/event-stream")], exercise, flatten=True)

    assert (status, later) == (422, 200) and len(endpoint.requests) == 2
    assert all(_assistant(request)["reasoning_content"] == "Plan." for request in endpoint.requests)
