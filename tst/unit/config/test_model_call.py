"""Core's one model call: its route and key, and its record of what it called and what it cost. A call's cost is what
the endpoint billed, a LiteLLM proxy's ``x-litellm-response-cost`` header, else LiteLLM's price map's figure, never
LiteLLM's own estimate. The real LiteLLM calls a loopback server on the OpenAI and the Anthropic routes."""

from __future__ import annotations

import asyncio
import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from types import SimpleNamespace

import litellm
import pytest
from pytest_socket import enable_socket

from agent_env.config import model_call
from agent_env.config.errors import ConfigError
from agent_env.config.model import ModelRole
from agent_env.config.model_pricing import litellm_prices
from agent_env.task_step.context import TaskStepContext
from agent_env.task_step.usage import StepUsage
from tst.util.config import install_model_config
from tst.util.price_sources import StubPrices

_HOW = "judge_litellm_api_key in the run's overrides"
_USER = [{"role": "user", "content": "grade it"}]


class _Endpoint(BaseHTTPRequestHandler):
    """Answers OpenAI's chat completions and Anthropic's messages with ``usage``, and the ``billed`` header when set;
    an OpenAI answer also carries ``top``'s keys beside its usage."""

    billed: str | None = None
    usage: dict = {}
    top: dict = {}

    def log_message(self, *args) -> None:
        pass

    def do_POST(self) -> None:
        body = json.loads(self.rfile.read(int(self.headers.get("content-length") or 0)) or b"{}")
        if self.path.endswith("/messages"):
            answer = {"id": "m", "type": "message", "role": "assistant", "model": body.get("model"),
                      "content": [{"type": "text", "text": "ok"}], "stop_reason": "end_turn", "usage": self.usage}
        else:
            answer = {"id": "c", "object": "chat.completion", "created": 0, "model": body.get("model"),
                      "choices": [{"index": 0, "message": {"role": "assistant", "content": "ok"},
                                   "finish_reason": "stop"}], "usage": self.usage, **self.top}
        data = json.dumps(answer).encode()
        self.send_response(200)
        self.send_header("content-type", "application/json")
        if self.billed is not None:
            self.send_header("x-litellm-response-cost", self.billed)
        self.send_header("content-length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)


@pytest.fixture(autouse=True)
def _disable_network():
    """Override the suite-wide socket block (tst/unit/conftest.py) for this module: the endpoint is on loopback."""
    enable_socket()
    yield


@pytest.fixture
def endpoint():
    server = ThreadingHTTPServer(("127.0.0.1", 0), _Endpoint)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        yield f"http://127.0.0.1:{server.server_address[1]}"
    finally:
        server.shutdown()
        server.server_close()
        _Endpoint.billed, _Endpoint.usage, _Endpoint.top = None, {}, {}


def _configure(monkeypatch, base_url: str | None) -> None:
    install_model_config(monkeypatch, secrets={"own": "own-key"}, base_url=base_url, api_key="configured-key")


async def _call(monkeypatch, endpoint: str, model: str, *, billed: str | None, usage: dict) -> model_call.ModelReply:
    _configure(monkeypatch, endpoint + "/v1")
    _Endpoint.billed, _Endpoint.usage = billed, usage
    route = model_call.resolve_route(model, api_key=None, api_base=None, who="judge", key_how=_HOW)
    return await model_call.complete(route, _USER, timeout=30)


_OPENAI_USAGE = {"prompt_tokens": 1000, "completion_tokens": 100, "total_tokens": 1100}
_ANTHROPIC_USAGE = {"input_tokens": 100, "cache_read_input_tokens": 900, "output_tokens": 50}


@pytest.mark.asyncio
@pytest.mark.parametrize("model, usage", [("gpt-4.1-mini", _OPENAI_USAGE), ("claude-sonnet-4-6", _ANTHROPIC_USAGE)],
                         ids=["openai route", "anthropic route"])
async def test_a_call_a_proxy_bills_costs_what_it_billed(monkeypatch, endpoint, model, usage):
    reply = await _call(monkeypatch, endpoint, model, billed="0.0123", usage=usage)

    assert reply.content == "ok" and reply.model == model and reply.endpoint_host == endpoint.removeprefix("http://")
    assert reply.fields() | {"usage": None} == {
        "usage": None, "model": model, "endpoint_host": endpoint.removeprefix("http://"), "cost_usd": 0.0123,
        "cost_status": "reported", "cost_source": "provider", "reported_cost_usd": 0.0123}


@pytest.mark.asyncio
@pytest.mark.parametrize("model, usage, usd", [
    ("gpt-4.1-mini", _OPENAI_USAGE, (1000 * 0.4 + 100 * 1.6) / 1e6),
    ("claude-sonnet-4-6", _ANTHROPIC_USAGE, (100 * 3 + 900 * 0.3 + 50 * 15) / 1e6),
], ids=["openai route", "anthropic route, its cache reads at their own rate"])
async def test_a_call_no_one_billed_is_priced_from_litellms_map(monkeypatch, endpoint, model, usage, usd):
    reply = await _call(monkeypatch, endpoint, model, billed=None, usage=usage)

    assert reply.cost.status == "priced" and reply.cost.source == litellm_prices().source
    assert reply.cost.usd == pytest.approx(usd, rel=1e-9) and reply.cost.reported_usd is None
    assert reply.usage["completion_tokens"] == usage.get("completion_tokens", usage.get("output_tokens"))


@pytest.mark.asyncio
async def test_a_role_core_doesnt_name_is_recorded_by_its_name_beside_core_s(monkeypatch, endpoint):
    """A step outside core records its calls under a role it names, as an embedder's check does, and core's roles
    answer to their names too: each role is one entry, priced call by call."""
    reply = await _call(monkeypatch, endpoint, "gpt-4.1-mini", billed=None, usage=_OPENAI_USAGE)
    context = TaskStepContext()
    usage = StepUsage(context, "check")

    usage.reply("validator", reply)
    usage.reply("validator", reply)
    usage.reply(ModelRole.JUDGE, reply)
    usage.reply("judge", reply)

    entries = {entry["role"]: entry for entry in context.metadata["step_usage"]["check"]}
    assert {role: entry["turns"] for role, entry in entries.items()} == {"validator": 2, "judge": 2}
    assert entries["validator"]["cost_usd"] == pytest.approx(2 * reply.cost.usd)
    assert entries["validator"]["input_tokens"] == 2 * _OPENAI_USAGE["prompt_tokens"]


def _judge_entry(reply: model_call.ModelReply) -> dict:
    context = TaskStepContext()
    StepUsage(context, "grade").reply(ModelRole.JUDGE, reply)
    [entry] = context.metadata["step_usage"]["grade"]
    return entry


@pytest.mark.asyncio
async def test_an_anthropic_calls_tier_and_speed_reach_its_entry_and_mark_its_price(monkeypatch, endpoint):
    reply = await _call(monkeypatch, endpoint, "claude-sonnet-4-6", billed=None,
                        usage={**_ANTHROPIC_USAGE, "service_tier": "priority", "speed": "fast"})
    standard = await _call(monkeypatch, endpoint, "claude-sonnet-4-6", billed=None,
                           usage={**_ANTHROPIC_USAGE, "service_tier": "standard", "speed": "standard"})

    assert reply.cost.usd == pytest.approx(standard.cost.usd, rel=1e-9)
    assert reply.cost.fields()["cost_assumed"] == ["standard_service_tier"] and not standard.cost.assumed
    entry = _judge_entry(reply)
    assert (entry["service_tier"], entry["speed"], entry["cost_assumed"]) == ("priority", "fast",
                                                                              ["standard_service_tier"])
    assert (_judge_entry(standard)["service_tier"], "cost_assumed" in _judge_entry(standard)) == ("standard", False)


@pytest.mark.asyncio
@pytest.mark.parametrize("tier, marked", [("flex", True), ("default", False)])
async def test_an_openai_responses_top_level_tier_is_kept_and_reaches_its_entry(monkeypatch, endpoint, tier, marked):
    _Endpoint.top = {"service_tier": tier}
    reply = await _call(monkeypatch, endpoint, "gpt-4.1-mini", billed=None, usage=_OPENAI_USAGE)

    assert reply.service_tier == tier and reply.fields()["service_tier"] == tier
    assert ("cost_assumed" in reply.fields()) is marked
    assert _judge_entry(reply)["service_tier"] == tier


def test_a_calls_usage_is_read_with_the_tier_its_response_named_beside_it():
    openai = {"prompt_tokens": 10, "completion_tokens": 2}
    assert model_call.reply_usage(None, None) is None
    assert model_call.reply_usage(None, "flex").service_tier == "flex"
    assert model_call.reply_usage(openai, "flex").input_tokens == 10
    assert model_call.reply_usage({**openai, "service_tier": "standard"}, "flex").service_tier == "standard"
    assert model_call.reply_usage(openai, 7).service_tier is None


@pytest.mark.asyncio
async def test_a_response_naming_no_tier_records_none(monkeypatch, endpoint):
    reply = await _call(monkeypatch, endpoint, "gpt-4.1-mini", billed=None, usage=_OPENAI_USAGE)

    assert reply.service_tier is None and "service_tier" not in reply.fields()
    assert "service_tier" not in _judge_entry(reply)


@pytest.mark.asyncio
async def test_a_call_no_one_billed_is_priced_from_the_configured_source_before_the_map(monkeypatch, endpoint):
    config = install_model_config(monkeypatch, base_url=endpoint + "/v1", api_key="configured-key")
    monkeypatch.setattr(config, "_model_prices", StubPrices({"qwen3:8b": {"input": 2.0, "output": 8.0}}, source="catalog@7"))
    _Endpoint.usage = _OPENAI_USAGE
    route = model_call.resolve_route("qwen3:8b", api_key=None, api_base=None, who="judge", key_how=_HOW)

    reply = await model_call.complete(route, _USER, timeout=30)

    assert (reply.cost.usd, reply.cost.status, reply.cost.source) == (
        pytest.approx((1000 * 2.0 + 100 * 8.0) / 1e6), "priced", "catalog@7")


@pytest.mark.asyncio
async def test_a_model_the_map_lacks_costs_what_it_was_billed_and_otherwise_nothing(monkeypatch, endpoint):
    billed = await _call(monkeypatch, endpoint, "qwen3:8b", billed="0.002", usage=_OPENAI_USAGE)
    unbilled = await _call(monkeypatch, endpoint, "qwen3:8b", billed=None, usage=_OPENAI_USAGE)

    assert (billed.cost.usd, billed.cost.status, billed.cost.source) == (0.002, "reported", "provider")
    assert unbilled.cost.fields() == {"cost_usd": None, "cost_status": "unpriced", "cost_source": None,
                                      "reported_cost_usd": None, "unpriced_reason": "no_price"}


def _answer(monkeypatch, hidden: dict) -> None:
    """Every call answered with LiteLLM's own response, its ``_hidden_params`` replaced by ``hidden``."""
    async def acompletion(**kwargs):
        response = litellm.ModelResponse(choices=[{"message": {"role": "assistant", "content": "ok"}}],
                                         usage=litellm.Usage(prompt_tokens=1000, completion_tokens=100))
        response._hidden_params = hidden
        return response

    monkeypatch.setattr(litellm, "acompletion", acompletion)


@pytest.mark.asyncio
@pytest.mark.parametrize("model, status, usd", [("gpt-4.1-mini", "priced", 0.00056), ("qwen3:8b", "unpriced", None)])
async def test_litellms_own_estimate_is_never_the_cost(monkeypatch, model, status, usd):
    _configure(monkeypatch, "https://gw.test/v1")
    _answer(monkeypatch, {"response_cost": 9.99, "additional_headers": {}})
    route = model_call.resolve_route(model, api_key=None, api_base=None, who="judge", key_how=_HOW)

    reply = await model_call.complete(route, _USER, timeout=30)

    assert reply.cost.status == status and reply.cost.usd == pytest.approx(usd) and reply.cost.reported_usd is None


@pytest.mark.asyncio
@pytest.mark.parametrize("header", ["n/a", "-1", "nan", None])
async def test_a_header_that_isnt_a_cost_is_no_bill(monkeypatch, header):
    _configure(monkeypatch, "https://gw.test/v1")
    _answer(monkeypatch, {"additional_headers": {"llm_provider-x-litellm-response-cost": header}})
    route = model_call.resolve_route("gpt-4.1-mini", api_key=None, api_base=None, who="judge", key_how=_HOW)

    reply = await model_call.complete(route, _USER, timeout=30)

    assert reply.cost.status == "priced" and reply.cost.reported_usd is None


@pytest.mark.asyncio
async def test_a_response_without_usage_is_unpriced_for_want_of_tokens(monkeypatch):
    _configure(monkeypatch, "https://gw.test/v1")

    async def acompletion(**kwargs):
        return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=None))])

    monkeypatch.setattr(litellm, "acompletion", acompletion)
    route = model_call.resolve_route("gpt-4.1-mini", api_key=None, api_base=None, who="judge", key_how=_HOW)

    reply = await model_call.complete(route, _USER, timeout=30)

    assert (reply.content, reply.usage, reply.cost.status, reply.cost.unpriced) == ("", None, "unpriced", "no_tokens")


def test_a_url_elsewhere_needs_a_key_of_its_own(monkeypatch):
    _configure(monkeypatch, "https://gw.test/v1")

    with pytest.raises(ConfigError, match=r"^judge 'j': other.test isn't the configured model endpoint.*judge_litellm"):
        model_call.resolve_route("gpt-4.1-mini", api_key=None, api_base="https://other.test/v1", who="judge 'j'",
                                 key_how=_HOW)
    own = model_call.resolve_route("gpt-4.1-mini", api_key="secret:own", api_base="https://other.test/v1", who="j",
                                   key_how=_HOW)
    configured = model_call.resolve_route("claude-sonnet-4-6", api_key=None, api_base="https://GW.test/v1/", who="j",
                                          key_how=_HOW)

    assert (own.call.api_key, own.call.api_base, own.endpoint_host) == ("own-key", "https://other.test/v1", "other.test")
    assert (configured.call.api_key, configured.call.api_base) == ("configured-key", "https://GW.test")
    assert (configured.model, configured.litellm_model) == ("claude-sonnet-4-6", "claude-sonnet-4-6")


def test_a_prefixed_name_with_no_endpoint_goes_by_its_provider(monkeypatch):
    _configure(monkeypatch, None)

    route = model_call.resolve_route("openai/gpt-4o", api_key=None, api_base=None, who="j", key_how=_HOW)

    assert (route.litellm_model, route.call.api_base, route.endpoint_host) == ("openai/gpt-4o", None, None)


def _provider(name: str, custom_llm_provider: str | None = None):
    providers = {"claude-sonnet-4-6": "anthropic", "gpt-4.1-mini": "openai", "gemini-2.5-flash": "vertex_ai",
                 "deepseek/deepseek-chat": "deepseek"}
    if custom_llm_provider:
        return name, custom_llm_provider, None, None
    if name not in providers:
        print("Provider List")
        raise ValueError(name)
    return name, providers[name], None, None


def test_the_route_keeps_a_native_name_and_sends_an_unknown_one_as_openai(capsys):
    route = model_call.litellm_route
    assert route("claude-sonnet-4-6", "https://gw.example/v1", _provider) == ("claude-sonnet-4-6", "https://gw.example")
    assert route("gpt-4.1-mini", "https://gw.example/v1", _provider) == ("gpt-4.1-mini", "https://gw.example/v1")
    assert route("qwen3:8b", "https://gw.example", _provider) == ("openai/qwen3:8b", "https://gw.example")
    assert route("qwen3:8b", None, _provider) == ("qwen3:8b", None)
    assert route("claude-sonnet-4-6", "https://gw.example/v1", _provider, "openai") == (
        "claude-sonnet-4-6", "https://gw.example/v1")
    assert route("qwen3:8b", "https://gw.example", _provider, "hosted_vllm") == ("qwen3:8b", "https://gw.example")
    assert route("gemini-2.5-flash", "https://gw.example/v1", _provider) == (
        "openai/gemini-2.5-flash", "https://gw.example/v1")
    assert route("deepseek/deepseek-chat", "https://gw.example/v1", _provider) == (
        "deepseek/deepseek-chat", "https://gw.example/v1")
    assert route("gemini-2.5-flash", "https://gw.example", _provider, "vertex_ai") == (
        "gemini-2.5-flash", "https://gw.example")
    assert capsys.readouterr().out == ""


def test_setup_errors_are_the_ones_no_retry_fixes():
    setup = model_call.setup_errors()

    assert ConfigError in setup and litellm.AuthenticationError in setup and litellm.BudgetExceededError in setup
    assert not issubclass(litellm.Timeout, setup) and not issubclass(litellm.RateLimitError, setup)


def test_a_call_is_cut_off_by_a_cancel_or_a_timeout_even_one_a_retry_gave_up_on():
    timeout = litellm.Timeout("timed out", model="gpt-4o-mini", llm_provider="openai")
    gave_up = RuntimeError("judge failed after 3 attempts")
    gave_up.__cause__ = timeout
    refused = litellm.RateLimitError("slow down", model="gpt-4o-mini", llm_provider="openai")

    assert all(model_call.cut_off(e) for e in (timeout, gave_up, asyncio.CancelledError()))
    assert not any(model_call.cut_off(e) for e in (refused, ValueError("bad answer")))


@pytest.mark.asyncio
async def test_complete_keeps_multimodal_message_and_request_options(monkeypatch):
    _configure(monkeypatch, None)
    route = model_call.resolve_route("openai/example", api_key="dummy", api_base=None, who="test", key_how=_HOW)
    options = {"tools": [{"type": "function", "function": {"name": "paint"}}],
               "modalities": ["image", "text"], "extra_body": {"seed": 7}}
    message = {"role": "assistant", "content": None, "reasoning_content": "planning",
               "images": [{"index": 0, "type": "image_url", "image_url": {"url": "data:image/png;base64,YQ=="}}],
               "tool_calls": [{"type": "function", "id": "1", "function": {"name": "paint", "arguments": "{}"}}]}

    async def respond(**kwargs):
        assert {key: kwargs[key] for key in options} == options
        return litellm.ModelResponse(choices=[{"message": message}], usage=litellm.Usage(prompt_tokens=2))

    monkeypatch.setattr(litellm, "acompletion", respond)
    reply = await model_call.complete(route, _USER, timeout=5, **options)
    assert reply.content == "" and reply.reasoning_content == "planning"
    assert reply.images == message["images"]
    assert reply.tool_calls[0]["function"]["name"] == "paint"
    assert reply.raw_response["choices"][0]["message"] == reply.raw_message
    assert reply.raw_message["reasoning_content"] == "planning"


@pytest.mark.asyncio
async def test_explicit_wire_body_preserves_reply_and_uses_configured_prices(monkeypatch, endpoint):
    config = install_model_config(monkeypatch, base_url=endpoint + "/v1", api_key="local")
    monkeypatch.setattr(config, "_model_prices", StubPrices({"lab/m": {"input": 2, "output": 8}}, source="list"))
    _Endpoint.usage = _OPENAI_USAGE
    _Endpoint.top = {"service_tier": "default", "extra_field": "kept"}
    route = model_call.resolve_route("lab/m", api_key=None, api_base=None, who="test", key_how=_HOW)
    body = {"model": "lab/m", "messages": _USER, "seed": 9}
    reply = await model_call.post_openai_compatible(route, "/chat/completions", body, timeout=10)
    assert reply.raw_response["extra_field"] == "kept"
    assert reply.raw_response["model"] == "lab/m"
    assert reply.raw_message == {"role": "assistant", "content": "ok"}
    assert reply.service_tier == "default" and reply.cost.source == "list"
    assert reply.cost.usd == pytest.approx(0.0028)


@pytest.mark.asyncio
async def test_image_generation_keeps_data_usage_and_bill(monkeypatch, endpoint):
    _configure(monkeypatch, endpoint)
    _Endpoint.billed = "0.04"
    _Endpoint.top = {"data": [{"b64_json": "YQ=="}]}
    _Endpoint.usage = {"input_tokens": 7, "output_tokens": 5}
    route = model_call.resolve_route("paint", api_key=None, api_base=None, who="test", key_how=_HOW)
    reply = await model_call.generate_image(route, "a tree", timeout=10)
    assert reply.images == [{"b64_json": "YQ=="}] and reply.raw_message is None
    assert reply.usage == _Endpoint.usage and reply.endpoint_host == endpoint.removeprefix("http://")
    assert reply.cost.usd == 0.04 and reply.cost.source == "provider"
