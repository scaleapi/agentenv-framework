"""Codex's model calls under an endpoint's limit on images (codex_images): a call the endpoint refuses for carrying more
images than it takes goes again with its oldest left out, a note in each one's place, and the run's later calls leave
them out from the start. Any other refusal, or a call this can't bring under the limit, reaches the CLI as it came."""

from __future__ import annotations

import asyncio
import json

import httpx
import pytest
from aiohttp import web

from tst.unit.agents.codex.agent import codex_images, model_relay

# LiteLLM's refusal carrying Azure's, as an endpoint sent it to Codex.
AZURE = {"error": {"message": "Exceeded maximum number of images (50) allowed in the request.",
                   "type": "invalid_request_error", "param": "input", "code": None}}
REFUSAL = json.dumps({"error": {"message": "litellm.BadRequestError: AzureException BadRequestError - "
                                           + json.dumps(AZURE, indent=2), "type": None, "param": None,
                                "code": "400"}}, separators=(",", ":")).encode()
NOTE = codex_images.NOTE.format(limit=50)


def _image(n: int) -> dict:
    return {"type": "input_image", "image_url": f"data:image/png;base64,{n}", "detail": "high"}


def _call(images: int) -> dict:
    """A call whose images come as Codex sends them, in the user's message and in tool calls' output, oldest first."""
    items = [{"type": "message", "role": "user", "content": [{"type": "input_text", "text": "look"}, _image(0)]}]
    for n in range(1, images):
        items += [{"type": "function_call", "name": "view_image", "arguments": "{}", "call_id": f"c{n}"},
                  {"type": "function_call_output", "call_id": f"c{n}", "output": [_image(n)]}]
    return {"model": "gpt-x", "instructions": "You are Codex.", "input": items, "tools": [], "stream": True}


def _parts(call: dict) -> list[dict]:
    return [part for item in call["input"] for part in item.get("content") or item.get("output") or []
            if isinstance(part, dict)]


def _images(call: dict) -> list[str]:
    return [part["image_url"] for part in _parts(call) if part["type"] == "input_image"]


async def _as_written(body: bytes) -> bytes:
    return body


def test_a_call_refused_for_its_images_goes_again_with_its_oldest_left_out_and_a_note_in_each_ones_place():
    cap = codex_images.ImageCap(_as_written)
    sent = _call(53)

    again = json.loads(cap.resend(400, json.dumps(sent).encode(), REFUSAL))

    assert _images(again) == _images(sent)[3:]
    assert [part["text"] for part in _parts(again) if part["type"] == "input_text"] == ["look", NOTE, NOTE, NOTE]
    assert again["input"][0]["content"][1] == {"type": "input_text", "text": NOTE}
    assert again["input"][2]["output"] == [{"type": "input_text", "text": NOTE}]
    assert {key: again[key] for key in again if key != "input"} == {key: sent[key] for key in sent if key != "input"}
    assert cap.limit == 50


@pytest.mark.parametrize("status, refusal, images", [
    (400, b'{"error": {"message": "Invalid value for reasoning.effort"}}', 53),
    (429, b'{"error": {"message": "Rate limit reached"}}', 53),
    # The endpoint counts what this doesn't: the call is left as the CLI wrote it.
    (400, REFUSAL, 50),
])
def test_any_other_refusal_or_a_call_this_cant_bring_under_the_limit_reaches_the_cli_as_it_came(status, refusal,
                                                                                                 images):
    cap = codex_images.ImageCap(_as_written)

    assert cap.resend(status, json.dumps(_call(images)).encode(), refusal) is None
    assert cap.limit is None


def test_a_body_that_isnt_a_json_call_isnt_resent():
    cap = codex_images.ImageCap(_as_written)

    assert cap.resend(400, b"not json", REFUSAL) is None
    assert cap.resend(400, b"[1, 2]", REFUSAL) is None


def test_once_the_endpoint_names_its_limit_the_runs_later_calls_leave_the_oldest_images_out_from_the_start():
    rewritten = []

    async def rewrite(body: bytes) -> bytes:
        rewritten.append(body)
        return body.replace(b"You are Codex.", b"You are Codex, rewritten.")

    cap = codex_images.ImageCap(rewrite)
    before = json.dumps(_call(53)).encode()
    assert asyncio.run(cap.rewrite(before)) == before.replace(b"You are Codex.", b"You are Codex, rewritten.")

    cap.resend(400, before, REFUSAL)
    later = json.loads(asyncio.run(cap.rewrite(json.dumps(_call(60)).encode())))
    within = json.dumps(_call(50)).encode()

    assert _images(later) == _images(_call(60))[10:] and later["instructions"] == "You are Codex, rewritten."
    assert asyncio.run(cap.rewrite(within)) == within.replace(b"You are Codex.", b"You are Codex, rewritten.")
    assert len(rewritten) == 3


def test_text_a_call_holds_goes_as_it_came():
    """Escaped as codex_date writes it, so a lone surrogate an MCP server's tool sent, which UTF-8 can't encode, goes
    too."""
    cap = codex_images.ImageCap(_as_written)
    sent = _call(51)
    sent["input"][0]["content"][0]["text"] = "cut \ud83d, café"

    again = json.loads(cap.resend(400, json.dumps(sent).encode(), REFUSAL))

    assert again["input"][0]["content"][0]["text"] == "cut \ud83d, café"


@pytest.mark.usefixtures("socket_enabled")
def test_through_the_relay_the_cli_gets_the_answer_to_the_capped_call_and_its_next_call_goes_once():
    received = []

    async def endpoint(request):
        received.append(call := await request.json())
        if len(_images(call)) > 50:
            return web.Response(status=400, body=REFUSAL, content_type="application/json")
        return web.json_response({"output": [], "usage": {"input_tokens": 1, "output_tokens": 1, "total_tokens": 2}})

    calls = model_relay.Calls()

    async def run():
        app = web.Application()
        app.router.add_post("/openai/v1/responses", endpoint)
        runner = web.AppRunner(app)
        await runner.setup()
        site = web.TCPSite(runner, "127.0.0.1", 0)
        await site.start()
        upstream = f"http://127.0.0.1:{site._server.sockets[0].getsockname()[1]}"
        cap = codex_images.ImageCap(_as_written)
        try:
            async with model_relay.model_relay(upstream, calls, rewrite=cap.rewrite, resend=cap.resend) as root:
                async with httpx.AsyncClient(timeout=10) as client:
                    return [(await client.post(f"{root}/openai/v1/responses", content=json.dumps(_call(n)))).status_code
                            for n in (52, 55)]
        finally:
            await runner.cleanup()

    assert asyncio.run(run()) == [200, 200]
    assert [len(_images(call)) for call in received] == [52, 50, 50]
    assert _images(received[2]) == _images(_call(55))[5:]
    assert (len(calls.answered), calls.refused) == (2, 0)
