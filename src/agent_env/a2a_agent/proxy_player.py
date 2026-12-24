"""Validate's player for the proxy agent, whose turns wait for a player outside it: a turn naming, in backticks, an env
tool it offers calls it once with the prompt's first quoted word and replies with its output, any other replies "OK",
each model call recorded before its tool runs, as a model's are, so the proxy records the turn as an agent's."""

from __future__ import annotations

import asyncio
import contextlib
import json
import logging
import re
from typing import Any, Optional

import httpx
from agentenv_protocol.a2a_agent import PROXY_V1, ProxyTextPart, ProxyTool, ProxyToolAction, ProxyTurn

from agent_env.a2a_agent.a2a_agent import A2AAgent
from agent_env.task.episode.proxy import ProxyClient, ProxyRefused
from agent_env.task_step.context import DeployedAgent, TaskStepContext

logger = logging.getLogger(__name__)

#: The model the proxy records each scripted call as.
MODEL = "agentenv-validate/scripted"
NO_TOOL_REPLY = "OK"
#: How often the run's deployments are looked at for a new proxy.
_WATCH_SECONDS = 0.2
#: How long a failed read of a proxy's open turns waits before the next.
_RETRY_SECONDS = 1.0

_NAMED = re.compile(r"`([^`]+)`")
_QUOTED = re.compile(r"""['"]([^'"]+)['"]""")


class ProxyPlayer:
    """Plays every proxy ``context`` deploys while it's entered; a context that deploys none is left alone."""

    def __init__(self, context: TaskStepContext) -> None:
        self._context = context
        self._watched = 0
        self._tasks: set[asyncio.Task] = set()
        self._clients: list[ProxyClient] = []
        self._watch: Optional[asyncio.Task] = None

    async def __aenter__(self) -> ProxyPlayer:
        self._watch = asyncio.create_task(self._watching())
        return self

    async def __aexit__(self, *exc_info: object) -> None:
        tasks = [self._watch, *self._tasks]
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
        for client in self._clients:
            await client.close()

    async def _watching(self) -> None:
        while True:
            for agent in self._context.deployed_agents[self._watched:]:
                self._watched += 1
                if A2AAgent.find_extension(agent.a2a_card or {}, PROXY_V1.uri) is not None:
                    self._spawn(self._drain(agent))
            await asyncio.sleep(_WATCH_SECONDS)

    def _spawn(self, coroutine: Any) -> None:
        task = asyncio.create_task(coroutine)
        self._tasks.add(task)
        task.add_done_callback(self._done)

    def _done(self, task: asyncio.Task) -> None:
        self._tasks.discard(task)
        if not task.cancelled() and task.exception() is not None:
            logger.warning(f"validate stopped playing a proxy: {task.exception()!r}")

    async def _drain(self, agent: DeployedAgent) -> None:
        """Claim ``agent``'s proxy and play each turn it opens. A claim or read that fails as a sandbox's network can is
        made again: a claim with the client's own token is taken again."""
        proxy = ProxyClient(agent.a2a_url or agent.api_url, agent.a2a_card or {}, headers=agent.control_headers)
        self._clients.append(proxy)
        claimed, after, played = False, 0, set()
        while True:
            try:
                if not claimed:
                    await proxy.claim()
                    claimed = True
                    logger.info(f"validate plays proxy '{agent.agent_name}''s turns")
                answer = await proxy.next(after)
            except httpx.HTTPError as e:
                logger.warning(f"reading proxy '{agent.agent_name}''s turns failed, retrying: {e!r}")
                await asyncio.sleep(_RETRY_SECONDS)
                continue
            after = answer.version
            for turn in answer.turns:
                if turn.task_id not in played:
                    played.add(turn.task_id)
                    self._spawn(_play(proxy, agent.agent_name, turn))


async def _play(proxy: ProxyClient, agent: str, turn: ProxyTurn) -> None:
    prompt = "\n".join(part.text for part in turn.parts)
    try:
        tool = _named_tool(prompt, await proxy.tools(turn.task_id))
        if tool is None:
            await proxy.record(turn.task_id, {"role": "assistant", "content": NO_TOOL_REPLY}, MODEL, None)
            await _reply(proxy, turn.task_id, parts=[ProxyTextPart(text=NO_TOOL_REPLY)])
            return
        arguments = _arguments(prompt, tool)
        call = {"id": "call-0", "type": "function", "function": {"name": tool.name, "arguments": json.dumps(arguments)}}
        await proxy.record(turn.task_id, {"role": "assistant", "content": None, "tool_calls": [call]}, MODEL, None)
        result = await proxy.act(turn.task_id, ProxyToolAction(kind="tool", server=tool.server, name=tool.name,
                                                               arguments=arguments))
        text = "".join(part.get("text", "") for part in result.content if part.get("type") == "text")
        await proxy.record(turn.task_id, {"role": "assistant", "content": text}, MODEL, None)
        await _reply(proxy, turn.task_id, parts=[ProxyTextPart(text=text)])
    except asyncio.CancelledError:
        raise
    except Exception as e:  # a turn the player can't play fails as the agent's, not the validation's
        logger.warning(f"validate couldn't play proxy '{agent}''s turn {turn.task_id}: {e!r}")
        with contextlib.suppress(ProxyRefused):
            await _reply(proxy, turn.task_id, error=f"validate couldn't play the turn: {e!r}")


async def _reply(proxy: ProxyClient, task_id: str, **reply: Any) -> None:
    """The turn's end, sent again while the network fails it until the proxy takes it or the turn is gone, as it is
    once a reply whose answer was lost ended it: nothing else would end the turn before its sender gives up."""
    while True:
        try:
            await proxy.reply(task_id, **reply)
            return
        except httpx.HTTPError as e:
            logger.warning(f"replying to proxy turn {task_id} failed, retrying: {e!r}")
            await asyncio.sleep(_RETRY_SECONDS)


def _named_tool(prompt: str, tools: list[ProxyTool]) -> Optional[ProxyTool]:
    """The env tool the prompt names in backticks, by its name or the name it has under its server's prefix."""
    named = _NAMED.findall(prompt)
    return next((tool for tool in tools if tool.server is not None
                 and any(tool.name == name or tool.name.endswith(f"_{name}") for name in named)), None)


def _arguments(prompt: str, tool: ProxyTool) -> dict[str, str]:
    """The prompt's first quoted word for each string argument the tool requires."""
    quoted = _QUOTED.search(prompt)
    word = quoted.group(1) if quoted else ""
    schema = tool.input_schema or {}
    properties = schema.get("properties") or {}
    return {name: word for name in schema.get("required") or () if (properties.get(name) or {}).get("type") == "string"}
