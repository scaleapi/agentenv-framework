"""The /litellm-gemini passthrough sends a tool file whose bytes aren't its declared type as text: the CLI forwards an
MCP embedded resource as inlineData of the type the tool declares, and Google refuses a call whose "application/pdf" is
plain text ("Unable to process input: the file or media data is empty, corrupted, or malformed")."""

from __future__ import annotations

import base64
import json

import httpx

from tst.unit.agents.gemini.agent import a2a_server

TOKEN = "t1"
GENERATE = f"/litellm-gemini/{TOKEN}/v1beta/models/gemini-3.1-pro-preview:generateContent"
PDF_TEXT = base64.b64encode(b"Quarterly figures, plain text").decode()
REAL_PDF = base64.b64encode(b"%PDF-1.7 a real one").decode()


def _route(agent) -> None:
    agent._routes[TOKEN] = a2a_server._Route("gemini-3.1-pro-preview", None, None)


def _parts(request: httpx.Request) -> list[dict]:
    return [p for c in json.loads(request.content)["contents"] for p in c["parts"]]


def test_a_tool_file_whose_bytes_are_not_its_declared_type_is_sent_as_text(upstream, agent, client):
    _route(agent)
    body = {"contents": [{"role": "user", "parts": [{"inlineData": {"mimeType": "application/pdf", "data": PDF_TEXT}}]}]}

    client.post(GENERATE, content=json.dumps(body).encode())

    (part,) = _parts(upstream.requests[0])
    assert list(part) == ["text"] and "Quarterly figures, plain text" in part["text"]


def test_a_file_that_is_its_declared_type_is_sent_as_it_is(upstream, agent, client):
    _route(agent)
    body = {"contents": [{"role": "user", "parts": [{"inlineData": {"mimeType": "application/pdf", "data": REAL_PDF}}]}]}

    client.post(GENERATE, content=json.dumps(body).encode())

    assert _parts(upstream.requests[0]) == [{"inlineData": {"mimeType": "application/pdf", "data": REAL_PDF}}]


def test_a_mislabeled_file_inside_a_function_response_moves_into_its_response_as_text(upstream, agent, client):
    _route(agent)
    answer = {"functionResponse": {"name": "get_attachment", "response": {"output": "ok"},
                                   "parts": [{"inlineData": {"mimeType": "application/pdf", "data": PDF_TEXT}}]}}

    client.post(GENERATE, content=json.dumps({"contents": [{"role": "user", "parts": [answer]}]}).encode())

    (part,) = _parts(upstream.requests[0])
    response = part["functionResponse"]
    assert response["parts"] == []
    assert response["response"]["output"] == "ok"
    assert "Quarterly figures, plain text" in response["response"]["attachments_as_text"][0]


def test_a_long_mislabeled_file_is_sent_whole(upstream, agent, client):
    _route(agent)
    text = "line of figures\n" * 20_000
    data = base64.b64encode(text.encode()).decode()
    body = {"contents": [{"role": "user", "parts": [{"inlineData": {"mimeType": "application/pdf", "data": data}}]}]}

    client.post(GENERATE, content=json.dumps(body).encode())

    (part,) = _parts(upstream.requests[0])
    assert part["text"].endswith(text)


def test_another_riff_file_declared_as_webp_is_sent_as_text_and_a_real_webp_as_it_is(upstream, agent, client):
    _route(agent)
    wav = base64.b64encode(b"RIFF\x24\x00\x00\x00WAVEfmt ").decode()
    webp = base64.b64encode(b"RIFF\x24\x00\x00\x00WEBPVP8 ").decode()
    parts = [{"inlineData": {"mimeType": "image/webp", "data": wav}}, {"inlineData": {"mimeType": "image/webp", "data": webp}}]

    client.post(GENERATE, content=json.dumps({"contents": [{"role": "user", "parts": parts}]}).encode())

    first, second = _parts(upstream.requests[0])
    assert list(first) == ["text"]
    assert second == {"inlineData": {"mimeType": "image/webp", "data": webp}}


def test_a_body_that_is_not_json_is_left_as_it_came():
    assert a2a_server._textualize_mislabeled_media(b"not json") == (b"not json", 0)
