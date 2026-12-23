"""The one place core calls a model itself, as its judges do: the route a call takes, the key it carries, and what it
called and what it cost. Nothing else in core imports LiteLLM (``tst/unit/config/test_one_model_call_path.py``), and
this module imports it only where it's used, since its import takes seconds."""

from __future__ import annotations

import asyncio
import contextlib
import io
import math
from dataclasses import dataclass, replace
from typing import Any, Callable, Optional
from urllib.parse import urlsplit

import httpx
from agentenv_protocol.a2a_agent import Usage

from agent_env.config.describe import is_secret_key, mask_value
from agent_env.config.errors import ConfigError
from agent_env.config.model import ModelCallConfig, ModelParam, api_root, endpoint_host, no_key_for
from agent_env.config.model_pricing import Cost, ReportedBy, Tokens, configured_prices, price
from agent_env.config.runtime import get_config


@dataclass(frozen=True)
class ModelRoute:
    """How a call to ``model`` goes: the name and base LiteLLM is handed (``litellm_model``, ``call.api_base``) and
    the key and params it carries. ``model`` is what the call records."""

    model: str
    litellm_model: str
    call: ModelCallConfig

    @property
    def endpoint_host(self) -> Optional[str]:
        return endpoint_host(self.call.api_base)


@dataclass(frozen=True)
class ModelReply:
    """A call's answer, the model it called and the host it reached, its usage as the response carried it, its cost:
    what the endpoint billed when it says, else a listed price (``configured_prices``), else unpriced; and the service
    tier it ran at, its usage's or the one its response named beside it, as OpenAI's does (``reply_usage``)."""

    content: str
    model: str
    endpoint_host: Optional[str]
    usage: Optional[dict]
    cost: Cost
    service_tier: Optional[str] = None
    tool_calls: Optional[list[dict[str, Any]]] = None
    reasoning_content: Optional[str] = None
    images: Optional[list[Any]] = None
    raw_message: Optional[dict[str, Any]] = None
    raw_response: Optional[dict[str, Any]] = None

    def fields(self) -> dict[str, Any]:
        """The record of the call, beside its answer: ``usage``, ``model``, ``endpoint_host``, the cost's keys, and
        ``service_tier`` when it ran at a named one."""
        return {"usage": self.usage, "model": self.model, "endpoint_host": self.endpoint_host, **self.cost.fields(),
                **({"service_tier": self.service_tier} if self.service_tier else {})}

    def read_usage(self) -> Optional[Usage]:
        """The call's usage with the tier it ran at (``reply_usage``)."""
        return reply_usage(self.usage, self.service_tier)


def reply_usage(usage: Optional[dict], service_tier: Optional[str]) -> Optional[Usage]:
    """A call's usage as its response carried it, read by ``Usage.from_model_response`` with the service tier the
    response named beside it, which the usage's own comes before; None when the response carried neither."""
    return Usage.from_model_response(usage or {}, service_tier=service_tier) if usage or service_tier else None


def resolve_route(model: str, *, api_key: Optional[str], api_base: Optional[str], who: str,
                  key_how: str) -> ModelRoute:
    """The route a call to ``model`` takes, given the key and base its caller was handed (either may be None, a key an
    ``env:`` or ``secret:`` reference). A base other than the configured endpoint needs a key of its own, since the
    configured one isn't sent there: without one this refuses, as ``who``, saying ``key_how`` to give one."""
    import litellm

    config = get_config()
    key = config.resolve_reference(api_key)
    if api_base and not key and not config.is_model_endpoint(api_base):
        raise ConfigError(f"{who}: {no_key_for(api_base, key_how)}")
    call = config.resolve_model_call(model, default_api_key=key, base_override=api_base)
    name, base = litellm_route(model, call.api_base, litellm.get_llm_provider, call.params.get("custom_llm_provider"))
    return ModelRoute(model, name, replace(call, api_base=base))


def litellm_route(model: str, api_base: Optional[str], provider_of: Callable[..., Any],
                  custom_provider: Optional[str] = None) -> tuple[str, Optional[str]]:
    """The model name and base a call hands LiteLLM. Through an endpoint, a bare name goes by what LiteLLM makes of
    it: an Anthropic one keeps that route, with the base's trailing ``/v1`` dropped since its client appends
    ``/v1/messages``; an OpenAI one goes as configured; any other, which LiteLLM would send to that provider's own API
    (``gemini-*`` to Vertex), or one it can't place, goes through the endpoint as ``openai/<name>``. A provider prefix
    in the name, or a ``custom_llm_provider`` among the call's params, keeps the route it names. ``provider_of`` is
    LiteLLM's ``get_llm_provider``, which prints a banner before refusing a name it can't place."""
    if api_base is None:
        return model, None
    try:
        with contextlib.redirect_stdout(io.StringIO()):
            provider = provider_of(model, custom_llm_provider=custom_provider)[1]
    except Exception:
        return f"openai/{model}", api_base
    if provider == "anthropic":
        return model, api_root(api_base)
    if provider == "openai" or custom_provider or "/" in model:
        return model, api_base
    return f"openai/{model}", api_base


async def complete(route: ModelRoute, messages: list[dict], *, timeout: Optional[float],
                   response_format: Optional[dict] = None, settings: Optional[dict[str, Any]] = None,
                   tools: Optional[list[dict[str, Any]]] = None, modalities: Optional[list[str]] = None,
                   extra_body: Optional[dict[str, Any]] = None) -> ModelReply:
    """One chat completion by ``route``, raising what LiteLLM raises. ``settings`` are LiteLLM params for this call, such
    as ``reasoning_effort``, over the config's ``[model.params]``; a caller sends only those ``takes`` says the route
    takes."""
    import litellm

    request: dict[str, Any] = {ModelParam.MODEL: route.litellm_model, ModelParam.MESSAGES: messages,
                               ModelParam.TIMEOUT: timeout, **route.call.client_kwargs(), **(settings or {})}
    options = {"response_format": response_format, "tools": tools, "modalities": modalities, "extra_body": extra_body}
    request.update({key: value for key, value in options.items() if value is not None})
    response = await litellm.acompletion(**request)
    return _reply(route, _as_dict(response), _billed(getattr(response, "_hidden_params", None)))


def _as_dict(value: Any) -> dict:
    if isinstance(value, dict):
        return value
    return value.model_dump() if hasattr(value, "model_dump") else vars(value)


def _reply(route: ModelRoute, raw: dict, billed: Optional[float], *, image: bool = False) -> ModelReply:
    usage = raw.get("usage")
    usage = usage.model_dump() if hasattr(usage, "model_dump") else usage
    usage = usage if isinstance(usage, dict) else None
    read = reply_usage(usage, raw.get("service_tier"))
    tokens = Tokens.of(read.to_dict(), one_call=True) if usage else None
    cost = price(tokens, billed, model=route.model, prices=configured_prices(), reported_by=ReportedBy.PROVIDER)
    message = {} if image else _as_dict(_as_dict(raw["choices"][0])["message"])
    images = raw.get("data") if image else message.get("images")
    content = message.get("content") or ""
    if isinstance(content, list):
        images = images or [part["image_url"] for part in content if part.get("type") == "image_url"] or None
        content = "".join(part["text"] for part in content if part.get("type") == "text")
    return ModelReply(content, route.model, route.endpoint_host, usage, cost, read.service_tier if read else None,
                      tool_calls=message.get("tool_calls"), reasoning_content=message.get("reasoning_content"),
                      images=images, raw_message=None if image else message, raw_response=raw)


async def post_openai_compatible(
    route: ModelRoute, path: str, body: dict[str, Any], *, timeout: Optional[float],
    settings: Optional[dict[str, Any]] = None, client: Optional[httpx.AsyncClient] = None,
) -> ModelReply:
    """Post a chat or image request without rewriting model names, message blocks or tool definitions.
    The caller may share an HTTP client across calls. Only request settings become body fields."""
    if not route.call.api_base or path not in ("/chat/completions", "/images/generations"):
        raise ConfigError("A chat or image request needs a model endpoint and a supported path")
    root = urlsplit(api_root(route.call.api_base))
    url = root._replace(path=root.path + "/v1" + path).geturl()
    params = {**route.call.params, **(settings or {})}
    params.pop("custom_llm_provider", None)
    headers = httpx.Headers(route.call.params.get("extra_headers"))
    headers.update(params.pop("extra_headers", None) or {})
    if route.call.api_key:
        headers["Authorization"] = "Bearer " + route.call.api_key
    extra = params.pop("extra_body", None) or {}
    payload = {**params, **extra, **body, "model": route.model}
    async with contextlib.AsyncExitStack() as stack:
        if client is None:
            client = await stack.enter_async_context(httpx.AsyncClient(trust_env=False))
        response = await client.post(url, json=payload, headers=headers, timeout=timeout, follow_redirects=False)
        response.raise_for_status()
        billed = _billed({"additional_headers": {
            "llm_provider-x-litellm-response-cost": response.headers.get("x-litellm-response-cost")}})
        return _reply(route, response.json(), billed, image=path == "/images/generations")


async def generate_image(route: ModelRoute, prompt: str, *, timeout: Optional[float],
                         settings: Optional[dict[str, Any]] = None) -> ModelReply:
    """One image generation, preserving the provider's image data and usage."""
    if route.call.api_base:
        return await post_openai_compatible(route, "/images/generations", {"prompt": prompt},
                                            timeout=timeout, settings=settings)
    import litellm

    response = await litellm.aimage_generation(model=route.litellm_model, prompt=prompt, timeout=timeout,
                                                **{**route.call.client_kwargs(), **(settings or {})})
    return _reply(route, _as_dict(response), _billed(getattr(response, "_hidden_params", None)), image=True)


def sent_params(route: ModelRoute, settings: Optional[dict[str, Any]] = None) -> dict[str, Any]:
    """The params a call by ``route`` with ``settings`` sends (``complete``), the config's ``[model.params]`` with
    ``settings`` over them, as a record of the call keeps them: a value under a secret-shaped key (``config show``'s
    rule, which takes in ``extra_headers``) is left out, through tables and lists, unless it's a number, as
    ``max_tokens`` is, and a URL's userinfo is masked."""
    return _without_secrets({**route.call.params, **(settings or {})})


def _without_secrets(value: Any) -> Any:
    if isinstance(value, dict):
        return {key: _without_secrets(item) for key, item in value.items()
                if not is_secret_key(key) or isinstance(item, (int, float))}
    if isinstance(value, list):
        return [_without_secrets(item) for item in value]
    return mask_value("", value)


def takes(route: ModelRoute, param: str) -> bool:
    """Whether LiteLLM sends ``param`` (``reasoning_effort``, ``thinking``) on ``route``: one of the params it takes for
    the route's provider and model, as LiteLLM's own table says. A route it can't place takes none."""
    import litellm

    try:
        with contextlib.redirect_stdout(io.StringIO()):
            model, provider, _, _ = litellm.get_llm_provider(
                route.litellm_model, custom_llm_provider=route.call.params.get("custom_llm_provider"))
        supported = litellm.get_supported_openai_params(model=model, custom_llm_provider=provider)
    except Exception:
        return False
    return param in (supported or ())


def refused_setting(exc: BaseException) -> bool:
    """Whether ``exc`` is LiteLLM refusing a param's value for the model before sending the call, as GPT-5 refuses
    ``reasoning_effort="xhigh"``: the call wasn't made, so nothing was spent."""
    import litellm

    return isinstance(exc, litellm.UnsupportedParamsError)


def cut_off(exc: BaseException) -> bool:
    """Whether ``exc`` stopped a call that may have reached the model, so it may be billed with no answer: a cancel, or
    LiteLLM's ``Timeout``, raised itself or as the cause of a failure after retries. A timeout LiteLLM's client retried
    on its own and then answered (the OpenAI SDK's ``max_retries``) never reaches the caller, so it isn't seen."""
    import litellm

    return isinstance(exc, asyncio.CancelledError) or any(
        isinstance(e, (litellm.Timeout, httpx.TimeoutException)) for e in (exc, exc.__cause__))


def setup_errors() -> tuple[type[BaseException], ...]:
    """What a call raises when it can't work as set up, as opposed to a flaky failure: agent-env's ConfigError (no key,
    missing config) and LiteLLM's AuthenticationError, PermissionDeniedError, NotFoundError (an unknown model),
    BadRequestError (with its kinds: an unknown provider, unsupported params, a prompt over the context window),
    UnprocessableEntityError and BudgetExceededError."""
    import litellm

    return (ConfigError, litellm.AuthenticationError, litellm.PermissionDeniedError, litellm.NotFoundError,
            litellm.BadRequestError, litellm.UnprocessableEntityError, litellm.BudgetExceededError)


def _billed(hidden: object) -> Optional[float]:
    """What the endpoint billed for the call: a LiteLLM proxy's ``x-litellm-response-cost`` header, as LiteLLM reads
    it, never LiteLLM's own estimate, which its ``response_cost`` holds when the header is missing. None without the
    header, or for one that isn't a cost."""
    if not isinstance(hidden, dict):
        return None
    headers = hidden.get("additional_headers")
    if isinstance(headers, dict):
        raw = headers.get("llm_provider-x-litellm-response-cost")
        if raw is None:
            return None
        try:
            billed = float(raw)
        except (TypeError, ValueError):
            return None
        return billed if math.isfinite(billed) and billed >= 0 else None
    from litellm.cost_calculator import get_response_cost_from_hidden_params

    try:
        billed = get_response_cost_from_hidden_params(hidden)
    except (TypeError, ValueError):
        return None
    return billed if billed is not None and math.isfinite(billed) and billed >= 0 else None
