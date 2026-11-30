"""A model's output limit as the endpoint gives it (``output_limit``): its model group's ``max_output_tokens`` on
LiteLLM's ``/model_group/info``, read with the endpoint's key and headers, once per model; none when the endpoint
doesn't say, read again on the next turn."""
import asyncio
import json

import pytest
from aiohttp import web

from tst.unit.agents.opencode.agent import opencode_bridge

# The real one: the conftest gives every test a stand-in.
OUTPUT_LIMIT = opencode_bridge.output_limit


@pytest.fixture
def endpoint(monkeypatch):
    """Serve ``answers``, each a status and body, one per read, and record each read's query and headers."""
    monkeypatch.setattr(opencode_bridge, "_OUTPUT_LIMITS", {})

    async def read(answers: list, model: str, times: int = 1) -> tuple[list, list]:
        seen, limits = [], []

        async def info(request: web.Request) -> web.Response:
            seen.append((dict(request.query), dict(request.headers)))
            status, body = answers[min(len(seen), len(answers)) - 1]
            return web.Response(status=status, text=body if isinstance(body, str) else json.dumps(body),
                                content_type="application/json")

        app = web.Application()
        app.router.add_get("/model_group/info", info)
        runner = web.AppRunner(app)
        await runner.setup()
        site = web.TCPSite(runner, "127.0.0.1", 0)
        await site.start()
        environ = {"LITELLM_BASE_URL": f"http://127.0.0.1:{site._server.sockets[0].getsockname()[1]}/v1",
                   "LITELLM_API_KEY": "sk-1", "LITELLM_EXTRA_HEADERS": json.dumps({"x-route": "eu"})}
        try:
            for _ in range(times):
                limits.append(await OUTPUT_LIMIT(model, environ))
        finally:
            await runner.cleanup()
        return seen, limits

    return lambda *args, **kwargs: asyncio.run(read(*args, **kwargs))


@pytest.mark.usefixtures("socket_enabled")
def test_the_models_group_gives_its_limit_once_per_model(endpoint):
    answer = {"data": [{"model_group": "claude-fable-5-2", "max_output_tokens": 128000}]}

    seen, limits = endpoint([(200, answer)], "claude-fable-5-2", times=2)

    assert limits == [128000, 128000]
    ((query, headers),) = seen
    assert query == {"model_group": "claude-fable-5-2"}
    assert headers["Authorization"] == "Bearer sk-1" and headers["x-route"] == "eu"


@pytest.mark.usefixtures("socket_enabled")
@pytest.mark.parametrize("answer", [
    (404, {"error": "no route"}), (200, {"data": []}), (200, {"data": [{"max_output_tokens": None}]}),
    (200, {"data": [{"max_output_tokens": True}]}), (200, "not json"), (200, [1]),
])
def test_an_endpoint_that_doesnt_say_gives_none_and_is_asked_again(endpoint, answer):
    seen, limits = endpoint([answer], "m", times=2)

    assert limits == [None, None] and len(seen) == 2
