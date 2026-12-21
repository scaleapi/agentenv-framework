"""Codex's model calls under an endpoint's limit on images in one request. The CLI sends every image its conversation
has seen with each call, a screenshot or a file it viewed, and an endpoint may take only so many (Azure: "Exceeded
maximum number of images (50) allowed in the request."), so a conversation past that fails its every call. When the
endpoint refuses a call for it, the run's relay sends the call again with its oldest images left out, a note in each
one's place, and leaves them out of the run's later calls from the start, since a conversation's images only grow."""

from __future__ import annotations

import json
import logging
import re
from collections.abc import Awaitable, Callable

logger = logging.getLogger(__name__)

# The refusal as Azure words it, which LiteLLM passes on inside its own.
_LIMIT = re.compile(rb"maximum number of images \((\d+)\) allowed")
NOTE = "[An earlier image was left out here: the model endpoint takes at most {limit} images in one request.]"


class ImageCap:
    """One CLI run's cap on the images in its model calls, none until the endpoint names one, applied after the run's
    own ``rewrite`` of each call."""

    def __init__(self, rewrite: Callable[[bytes], Awaitable[bytes]]) -> None:
        self._rewrite = rewrite
        self.limit: int | None = None

    def resend(self, status: int, body: bytes, refusal: bytes) -> bytes | None:
        """The relay's ``resend``: a call refused for its images, with the oldest left out so as many remain as the
        endpoint takes; None for any other refusal, or for a call this can't bring under the limit."""
        if status != 400 or not (match := _LIMIT.search(refusal)):
            return None
        limit = int(match.group(1))
        if (capped := _capped(body, limit)) is None:
            return None
        self.limit = limit
        return capped

    async def rewrite(self, body: bytes) -> bytes:
        """The relay's ``rewrite``: the run's own, then the oldest images left out once the endpoint has named its
        limit."""
        body = await self._rewrite(body)
        if self.limit is None:
            return body
        return _capped(body, self.limit) or body


def _capped(body: bytes, limit: int) -> bytes | None:
    """``body`` with all but its last ``limit`` images replaced by a note; None when it has no more than that, or isn't
    a call this can read."""
    try:
        request = json.loads(body)
    except ValueError:
        return None
    if not isinstance(request, dict):
        return None
    images = list(_images(request.get("input")))
    if len(images) <= limit:
        return None
    for holder, index in images[:len(images) - limit]:
        holder[index] = {"type": "input_text", "text": NOTE.format(limit=limit)}
    logger.warning("left %d of a model call's %d images out, as the endpoint takes at most %d",
                   len(images) - limit, len(images), limit)
    # Escaped, so a lone surrogate an MCP server's tool sent, which UTF-8 can't encode, goes as it came.
    return json.dumps(request, separators=(",", ":")).encode()


def _images(node):
    """Each image part under ``node``, in the order the model reads them, as (its list, its index): in a message's
    content and in a tool call's output alike."""
    if isinstance(node, list):
        for index, item in enumerate(node):
            if isinstance(item, dict) and item.get("type") == "input_image":
                yield node, index
            else:
                yield from _images(item)
    elif isinstance(node, dict):
        for value in node.values():
            yield from _images(value)
