"""A loopback relay an agent's CLI calls in place of the model endpoint, which counts every model call the CLI makes
from the call's own response: its subagents', side calls', summaries' and retries' as much as its main loop's. The
images whose ``shared_sources.toml`` takes this folder copy this file beside their bridge, which imports it."""

from __future__ import annotations

import asyncio
import contextlib
import json
import logging
import re
import secrets
from collections.abc import AsyncIterator, Awaitable, Callable, Mapping
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any

from agentenv_protocol.a2a_agent import SERVICE_LEVEL_FIELDS, ModelUsage, Usage, agreed_service_level
from aiohttp import ClientError, ClientSession, ClientTimeout, web

logger = logging.getLogger(__name__)

# The routes whose POSTs are model calls: Chat Completions, Responses and Anthropic's Messages.
_CALL_ROUTES = ("/chat/completions", "/responses", "/messages")
_HOP_HEADERS = {"host", "content-length", "transfer-encoding", "connection", "keep-alive", "accept-encoding"}
_ANSWER_DROP_HEADERS = {"content-length", "transfer-encoding", "connection", "content-encoding"}
# How much of a JSON answer is kept to read its usage from; a stream's is read as it passes, whatever its length.
_KEPT_BODY_BYTES = 64 * 1024 * 1024
_MAX_REQUEST_BYTES = 256 * 1024 * 1024
# How long the relay, once its turn is done, lets the calls it is still forwarding finish.
_SHUTDOWN_S = 5.0
# How many times a GET the endpoint gave no answer to is sent, and how long apart.
_GET_ATTEMPTS = 3
_GET_RETRY_S = 0.5
_COUNTS = ("input_tokens", "output_tokens", "total_tokens", "cache_read_tokens", "cache_write_tokens")
# How many times one refused model call may be sent again, each time as ``resend`` gives it.
_RESENDS = 3


class Refusal(Exception):
    """A model call the relay answers itself, with this reason, rather than forward."""


def utc_now() -> datetime:
    return datetime.now(timezone.utc)


def stamp(moment: datetime) -> str:
    return moment.astimezone(timezone.utc).isoformat(timespec="milliseconds").replace("+00:00", "Z")


@dataclass
class Calls:
    """The model calls a relay forwarded: each answered call's model, as its request named it, and usage, read as
    ``Usage.from_model_response`` reads one, and how many were answered without usage or refused. A refused call (an
    error status, or none at all) counts nothing. With ``sink``, each call is also handed to it as it ends, as an
    ``agentenv.model_call`` record (its model, status, outcome, counts, and when it started and ended by ``clock``),
    which a bridge feeds its atif/1 adapter as aux; a sink that raises is logged, never the call's failure."""

    answered: list[tuple[str | None, Usage]] = field(default_factory=list)
    unreported: int = 0
    refused: int = 0
    sink: Callable[[dict[str, Any]], None] | None = None
    clock: Callable[[], datetime] = utc_now

    def add(self, status: int | None, usage: Usage | None, model: str | None = None, *,
            started: datetime | None = None, extra: Mapping[str, Any] | None = None) -> None:
        """A call that ended with ``status`` (None when it had none), the usage its answer carried and the model its
        request named. ``extra``, what the relay's ``describe`` said of the call's request, joins its record, never
        over a field the record has of its own."""
        if status is None or status >= 400:
            self.refused += 1
            outcome = "refused"
        elif usage is None:
            self.unreported += 1
            outcome = "unreported"
        else:
            self.answered.append((model, usage))
            outcome = "answered"
        if self.sink is None:
            return
        record: dict[str, Any] = {"type": "agentenv.model_call", "via": "relay", "model": model, "status": status,
                                  "outcome": outcome}
        if outcome == "answered":
            record["usage"] = {**{name: getattr(usage, name) for name in _COUNTS if getattr(usage, name) is not None},
                               "input_includes_cache": usage.input_includes_cache}
        if started is not None:
            record["started"] = stamp(started)
        record["timestamp"] = stamp(self.clock())
        if extra:
            record = {**extra, **record}
        try:
            self.sink(record)
        except Exception:
            logger.warning("the model relay's call sink failed; the atif/1 copy lacks this call", exc_info=True)

    def usage(self, tool_call_count: int, model: str | None = None) -> Usage:
        """The calls' usage summed, with ``input_tokens`` counting the cache, and the calls without usage counted in
        ``unreported_calls``; no counts when no call had any. ``models`` holds them by the model each named, a call
        that named none counted as ``model``'s, the one the turn was configured with. The service tier and speed are
        the ones the calls agree on (``agreed_service_level``)."""
        details: dict[str, Any] = {}
        if self.answered or self.unreported:
            details["model_calls"] = len(self.answered) + self.unreported
        if self.unreported:
            details["unreported_calls"] = self.unreported
        if not self.answered:
            return Usage(tool_call_count=tool_call_count, provider_details=details)
        usages = [usage for _, usage in self.answered]

        def total(name: str) -> int | None:
            values = [getattr(usage, name) for usage in usages if getattr(usage, name) is not None]
            return sum(values) if values else None

        flags = {usage.input_includes_cache for usage in usages}
        return Usage(tool_call_count=tool_call_count, **{name: total(name) for name in _COUNTS},
                     input_includes_cache=flags.pop() if len(flags) == 1 else None, models=self._by_model(model),
                     **self.service_level(), provider_details=details)

    def service_level(self) -> dict[str, str]:
        """The service tier and speed the answered calls agree on (``agreed_service_level``), each left out when no
        call named one."""
        return {name: level for name in SERVICE_LEVEL_FIELDS
                if (level := agreed_service_level(getattr(usage, name) for _, usage in self.answered)) is not None}

    def _by_model(self, configured: str | None) -> tuple[ModelUsage, ...]:
        """The answered calls' counts by model; none when a call named no model and the turn has none configured."""
        by_model: dict[str, list[Usage]] = {}
        for named, usage in self.answered:
            if (name := named or configured) is None:
                return ()
            by_model.setdefault(name, []).append(usage)
        return tuple(ModelUsage.of(name, of) for name, of in by_model.items())


class AnswerReader:
    """Reads an answer's usage as its bytes pass: a stream's events one line at a time, keeping only the usage they
    carry (its last chunk with one in Chat Completions, its ``response.completed`` in Responses, its
    ``message_start`` and ``message_delta`` in Anthropic's Messages), or a JSON body's ``usage``, with the service tier
    an OpenAI answer names beside its usage, a chunk's or the response's. ``stream`` says which the answer is, as its
    content type does; when None, the whole answer is kept and judged by how it begins."""

    def __init__(self, stream: bool | None = None) -> None:
        self._stream = stream
        self._line = bytearray()
        self._body = bytearray()
        self._usage: dict[str, Any] | None = None
        self._tier: str | None = None

    def feed(self, chunk: bytes) -> None:
        if not self._stream:
            if len(self._body) < _KEPT_BODY_BYTES:
                self._body.extend(chunk)
            return
        *lines, rest = (bytes(self._line) + chunk).split(b"\n")
        for line in lines:
            self._event(line)
        self._line = bytearray(rest[:_KEPT_BODY_BYTES])

    def _event(self, line: bytes) -> None:
        if not line.startswith(b"data:"):
            return
        try:
            event = json.loads(line[5:].strip())
        except (json.JSONDecodeError, UnicodeDecodeError):
            return
        if not isinstance(event, dict):
            return
        kind = event.get("type")
        self._tier = _service_tier(event.get("response")) or _service_tier(event) or self._tier
        if kind == "message_start":
            self._usage = dict((event.get("message") or {}).get("usage") or {})
        elif kind == "message_delta" and isinstance(event.get("usage"), dict):
            self._usage = {**(self._usage or {}), **event["usage"]}
        elif kind in ("response.completed", "response.incomplete") and isinstance(event.get("response"), dict):
            self._usage = event["response"].get("usage") or self._usage
        elif isinstance(event.get("usage"), dict) and event["usage"]:
            self._usage = event["usage"]

    def usage(self) -> Usage | None:
        """The answer's usage, None when it carried none, or only zeros, as a gateway sends for a call it didn't
        count."""
        if self._stream is None and self._body.lstrip().startswith((b"data:", b"event:", b":")):
            self._stream, body, self._body = True, bytes(self._body), bytearray()
            self.feed(body)
        if self._stream:
            self._event(bytes(self._line))
            usage = self._usage
        else:
            try:
                body = json.loads(bytes(self._body))
            except (json.JSONDecodeError, UnicodeDecodeError):
                body = None
            usage = body.get("usage") if isinstance(body, dict) else None
            self._tier = _service_tier(body)
        if not isinstance(usage, dict):
            return None
        read = Usage.from_model_response(usage, service_tier=self._tier)
        return read if any(getattr(read, name) for name in _COUNTS) else None


def _service_tier(holder: Any) -> str | None:
    """The ``service_tier`` an OpenAI answer, a chunk of one or a Responses object names, if it's a name."""
    tier = holder.get("service_tier") if isinstance(holder, dict) else None
    return tier if isinstance(tier, str) and tier else None


def _request_model(body: bytes) -> str | None:
    """The model a call's request body names, as its JSON's ``model``; None for a body that names none."""
    try:
        model = json.loads(body).get("model")
    except (ValueError, AttributeError):
        return None
    return model if isinstance(model, str) and model else None


async def _chunks(answer, read: bytes | None) -> AsyncIterator[bytes]:
    """The answer's body as it arrives, or as ``read`` when it was read already."""
    if read is not None:
        yield read
        return
    async for chunk in answer.content.iter_any():
        yield chunk


def _flat_parts(parts: list) -> tuple[str | None, str | None]:
    """A message's ``content`` given as a list of parts, as Mistral's reasoning models give it, split into its text
    and its thinking: each ``text`` part's text, and each ``thinking`` part's, which holds a string or text parts of
    its own. A part of any other type is left out. Either is None when no part carried any."""
    text: list[str] = []
    thinking: list[str] = []
    for part in parts:
        if isinstance(part, str):
            text.append(part)
            continue
        if not isinstance(part, dict):
            continue
        if part.get("type") == "thinking":
            inner = part.get("thinking")
            if isinstance(inner, str):
                thinking.append(inner)
            elif isinstance(inner, list):
                thinking += [piece.get("text") or "" if isinstance(piece, dict) else str(piece) for piece in inner]
        elif part.get("type") == "text" and isinstance(part.get("text"), str):
            text.append(part["text"])
    return ("".join(text) if text else None), ("".join(thinking) if thinking else None)


def _flatten_message(message: Any) -> bool:
    """Make a Chat Completions message or delta whose ``content`` is a list of parts carry its text as a string in
    ``content`` (None when it had none) and its thinking in ``reasoning_content``, after any it carried already, as
    OpenAI-compatible clients read a reasoning model's thinking. True when it changed; a message whose content is a
    string, or None, is left as it is."""
    if not isinstance(message, dict) or not isinstance(message.get("content"), list):
        return False
    text, thinking = _flat_parts(message["content"])
    message["content"] = text
    if thinking is not None:
        message["reasoning_content"] = (message.get("reasoning_content") or "") + thinking
    return True


def flatten_content(answer: Any) -> bool:
    """Flatten the list ``content`` of each choice of a Chat Completions answer or stream chunk (``_flatten_message``):
    the ``message`` of a whole answer, the ``delta`` of a chunk. True when any changed."""
    if not isinstance(answer, dict) or not isinstance(answer.get("choices"), list):
        return False
    changed = False
    for choice in answer["choices"]:
        if isinstance(choice, dict):
            changed = _flatten_message(choice.get("delta")) | changed
            changed = _flatten_message(choice.get("message")) | changed
    return changed


def _flattened_line(line: bytes) -> bytes:
    """A stream's ``data:`` line with its chunk flattened (``flatten_content``); any other line, and a chunk with
    nothing to flatten, as it came."""
    if not line.startswith(b"data:"):
        return line
    try:
        chunk = json.loads(line[5:].strip())
    except (json.JSONDecodeError, UnicodeDecodeError):
        return line
    return b"data: " + json.dumps(chunk, ensure_ascii=False).encode() if flatten_content(chunk) else line


def flattened_body(body: bytes) -> bytes:
    """A whole JSON answer with its choices flattened (``flatten_content``); one with nothing to flatten, or that is
    not JSON, as it came."""
    try:
        answer = json.loads(body)
    except (json.JSONDecodeError, UnicodeDecodeError):
        return body
    return json.dumps(answer, ensure_ascii=False).encode() if flatten_content(answer) else body


async def _flattened_stream(chunks: AsyncIterator[bytes], changed: Callable[[], None]) -> AsyncIterator[bytes]:
    """A stream's bytes with each ``data:`` line flattened (``_flattened_line``), passed on a whole line at a time,
    as each line ends; what follows the last line ending, at the stream's end. ``changed`` is called for each line
    that was."""
    def line_of(line: bytes) -> bytes:
        out = _flattened_line(line)
        if out is not line:
            changed()
        return out

    pending = b""
    async for chunk in chunks:
        *lines, pending = (pending + chunk).split(b"\n")
        if lines:
            yield b"\n".join(line_of(line) for line in lines) + b"\n"
    if pending:
        yield line_of(pending)


async def _flattened_whole(chunks: AsyncIterator[bytes], changed: Callable[[], None]) -> AsyncIterator[bytes]:
    """A JSON answer's bytes, read whole, with its choices flattened (``flattened_body``); ``changed`` is called when
    they were."""
    body = b"".join([chunk async for chunk in chunks])
    out = flattened_body(body)
    if out is not body:
        changed()
    yield out


def without_reasoning(body: bytes) -> bytes:
    """A Chat Completions request with ``reasoning_content`` dropped from each assistant message of its history, where
    a client that read a flattened answer's thinking (``flatten_content``) sends it back and an endpoint that gave the
    thinking as content parts refuses it as a field it doesn't take; a request with none, or that is not JSON, as it
    came."""
    try:
        call = json.loads(body)
    except (json.JSONDecodeError, UnicodeDecodeError):
        return body
    messages = call.get("messages") if isinstance(call, dict) else None
    if not isinstance(messages, list):
        return body
    changed = False
    for message in messages:
        if isinstance(message, dict) and message.get("role") == "assistant" and "reasoning_content" in message:
            del message["reasoning_content"]
            changed = True
    return json.dumps(call, ensure_ascii=False).encode() if changed else body


# How an endpoint says a field is one it doesn't take: Pydantic's (as LiteLLM and the proxy word it) and OpenAI's.
_UNTAKEN_FIELD = re.compile(rb"extra_forbidden|Extra inputs are not permitted|Unrecognized request argument")


def _refuses_reasoning(status: int, refusal: bytes) -> bool:
    """Whether a refusal is the endpoint's to a ``reasoning_content`` it doesn't take: one that names the field and says
    it is not taken, not one that wants it on a message that lacks it."""
    return status in (400, 422) and b"reasoning_content" in refusal and bool(_UNTAKEN_FIELD.search(refusal))


def answer_usage(answer: bytes) -> Usage | None:
    """The usage a whole answer carried, as ``AnswerReader`` reads it."""
    reader = AnswerReader()
    reader.feed(answer)
    return reader.usage()


@asynccontextmanager
async def model_relay(upstream: str, calls: Calls, *, headers: Mapping[str, str] | None = None,
                      models: list[str] | None = None,
                      rewrite: Callable[[bytes], Awaitable[bytes]] | None = None,
                      describe: Callable[[Mapping[str, str], bytes], dict[str, Any]] | None = None,
                      root_paths: tuple[str, ...] = (),
                      pages: Mapping[str, bytes] | None = None,
                      resend: Callable[[int, bytes, bytes], bytes | None] | None = None,
                      sent: Callable[[bytes], dict[str, Any]] | None = None,
                      flatten: bool = False,
                      ) -> AsyncIterator[str]:
    """Serve a relay to ``upstream``, the endpoint's API root, on loopback, and yield its root, which takes the
    endpoint's paths after it (``<root>/v1/chat/completions``). Its path names a token of its own, so a process left
    from another turn reaches no other turn's relay. Each model call it forwards is added to ``calls`` once its answer
    has ended, read to its end even when the CLI hung up. ``headers`` replace the CLI's own on every request, so the
    endpoint's credentials need never reach the CLI; without them, the CLI's are forwarded. ``models`` is the list a
    ``GET .../models`` is answered with, sparing a CLI that lists them the endpoint's whole catalog. ``rewrite`` takes
    each model call's request body and gives the one to forward; what it raises is the call's answer, a 400 with a
    ``Refusal``'s reason or the error's name, which no CLI retries as it would a 500, and the call goes no further.
    ``describe`` takes each model call's request headers and body as the CLI sent them and gives what joins the call's
    record for ``calls``' sink, such as the CLI session a header names; one that raises is logged, and the record goes
    without it. ``root_paths`` are path prefixes, without the leading slash (``muse-code/``), served at the relay's own
    origin too, with no token, for a CLI that calls product paths root-relative rather than under its base URL: each
    is forwarded to ``upstream`` as the endpoint serves it, never answered from ``models``, and handled otherwise as
    a path under the root is. ``pages`` maps a path, as a root path or one under the root (``muse-code/models``), to
    the JSON a GET of it is answered with, the endpoint's own answer read before, so a CLI that reads it each run
    isn't held up by an endpoint slow to serve it again. ``resend`` takes a model call the endpoint refused, its status,
    the body sent and the refusal, and gives a body to send in its place, or None to answer the refusal, up to
    ``_RESENDS`` times; the CLI sees only the last answer, and the call is recorded once, as that answer. ``sent``
    takes each model call's body as it went to the endpoint, after the rewrite and any resend, and gives what joins the
    call's record, as ``describe`` does. ``flatten`` makes each successful Chat Completions answer that gives a
    message's ``content`` as a list of parts, as Mistral's reasoning models do, give it as a string, the text, with
    the thinking in ``reasoning_content`` (``flatten_content``), streamed or whole, for a CLI whose OpenAI-compatible
    client takes only a string; an answer whose content is a string reaches the CLI as the endpoint sent it. Such a
    CLI sends that thinking back as each assistant message's ``reasoning_content``, which those endpoints refuse: once
    the relay has flattened an answer, it drops the field from each later call (``without_reasoning``), and a call
    refused for naming it, as the first of a new relay's can be, is sent again without it."""
    token = secrets.token_hex(16)
    flattened = False

    def saw_flattened() -> None:
        nonlocal flattened
        flattened = True

    send_again = resend
    if flatten:
        def send_again(status: int, body: bytes, refusal: bytes) -> bytes | None:
            if _refuses_reasoning(status, refusal) and (stripped := without_reasoning(body)) is not body:
                saw_flattened()
                return stripped
            return resend(status, body, refusal) if resend is not None else None

    async with ClientSession(timeout=ClientTimeout(total=None)) as client:
        async def forward(request: web.Request) -> web.StreamResponse:
            whole = f"{request.match_info['token']}/{request.match_info['path']}"
            if request.match_info["token"] == token:
                path, rooted = request.match_info["path"], False
            elif whole.startswith(root_paths):
                path, rooted = whole, True
            else:
                raise web.HTTPNotFound()
            if request.method == "GET" and pages and (page := pages.get(path.rstrip("/"))) is not None:
                return web.Response(body=page, content_type="application/json")
            if (models is not None and not rooted and request.method == "GET"
                    and path.rstrip("/").endswith("models")):
                return web.json_response({"object": "list", "data": [{"id": model, "object": "model"} for model in models]})
            outgoing = ({k: v for k, v in request.headers.items() if k.lower() not in _HOP_HEADERS} if headers is None
                        else {**dict(headers), **({"content-type": request.headers["Content-Type"]}
                                                  if "Content-Type" in request.headers else {})})
            # Answered as sent, so its usage can be read.
            outgoing["accept-encoding"] = "identity"
            call = request.method == "POST" and path.rstrip("/").endswith(_CALL_ROUTES)
            status, reader, body, extra = None, AnswerReader(), b"", None
            started = calls.clock() if call and calls.sink is not None else None
            try:
                body = await request.read()
                if started is not None and describe is not None:
                    try:
                        extra = describe(request.headers, body)
                    except Exception:
                        logger.warning("the model relay's describe failed; this call's record goes without it",
                                       exc_info=True)
                if call and rewrite is not None:
                    try:
                        body = await rewrite(body)
                    except Exception as exc:
                        status = 400
                        reason = str(exc) if isinstance(exc, Refusal) else f"model relay: {type(exc).__name__}: {exc}"
                        logger.warning("model relay refused a call: %s", reason)
                        return web.json_response({"error": {"message": reason, "type": "invalid_request_error"}},
                                                 status=status)
                chat = call and path.rstrip("/").endswith("/chat/completions")
                if flatten and chat and flattened:
                    body = without_reasoning(body)
                # A GET the endpoint gave no answer to, as when it closed a pooled connection, is asked again: no CLI
                # retries a catalog read the way it retries a model call, which the relay never sends twice.
                attempts = _GET_ATTEMPTS if request.method == "GET" else 1
                for attempt in range(1, attempts + 1):
                    try:
                        async with contextlib.AsyncExitStack() as answers:
                            answer = await answers.enter_async_context(client.request(
                                request.method, f"{upstream}/{path}", params=request.query, data=body,
                                headers=outgoing))
                            refusal = None
                            for _ in range(_RESENDS if call and send_again is not None else 0):
                                if answer.status < 400:
                                    break
                                refusal = await answer.read()
                                if (again := send_again(answer.status, body, refusal)) is None:
                                    break
                                logger.warning("model relay: the endpoint refused a call (%s); sending it again "
                                               "as its refusal asks", answer.status)
                                body, refusal = again, None
                                answer = await answers.enter_async_context(client.request(
                                    request.method, f"{upstream}/{path}", params=request.query, data=body,
                                    headers=outgoing))
                            status = answer.status
                            reader = AnswerReader(stream=answer.content_type == "text/event-stream")
                            response = web.StreamResponse(status=answer.status, headers={
                                name: value for name, value in answer.headers.items()
                                if name.lower() not in _ANSWER_DROP_HEADERS})
                            listening = True
                            try:
                                await response.prepare(request)
                            except (ConnectionResetError, ClientError):
                                listening = False
                            passing = _chunks(answer, refusal)
                            if flatten and chat and answer.status < 400:
                                passing = (_flattened_stream(passing, saw_flattened)
                                           if answer.content_type == "text/event-stream"
                                           else _flattened_whole(passing, saw_flattened))
                            async for chunk in passing:
                                if call:
                                    reader.feed(chunk)
                                if listening:
                                    try:
                                        await response.write(chunk)
                                    except (ConnectionResetError, ClientError):
                                        listening = False
                            if listening:
                                with contextlib.suppress(ConnectionResetError):
                                    await response.write_eof()
                            return response
                    except ClientError as exc:
                        if status is not None or attempt == attempts:
                            raise
                        logger.warning("model relay: GET %s had no answer (%s); asking again", path,
                                       type(exc).__name__)
                        await asyncio.sleep(_GET_RETRY_S)
            except ClientError as exc:
                if status is None:
                    raise web.HTTPBadGateway(text=f"model relay: {type(exc).__name__}") from exc
                raise
            finally:
                if call:
                    if started is not None and sent is not None:
                        try:
                            extra = {**(extra or {}), **sent(body)}
                        except Exception:
                            logger.warning("the model relay's sent failed; this call's record goes without it",
                                           exc_info=True)
                    calls.add(status, reader.usage(), _request_model(body), started=started, extra=extra)

        app = web.Application(client_max_size=_MAX_REQUEST_BYTES)
        app.router.add_route("*", "/{token}/{path:.*}", forward)
        runner = web.AppRunner(app, shutdown_timeout=_SHUTDOWN_S)
        await runner.setup()
        site = web.TCPSite(runner, "127.0.0.1", 0)
        await site.start()
        port = site._server.sockets[0].getsockname()[1]
        try:
            yield f"http://127.0.0.1:{port}/{token}"
        finally:
            await runner.cleanup()
