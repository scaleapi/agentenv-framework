"""The Pydantic AI side of the agent: a task is one run of a Pydantic AI agent with the Pydantic AI Harness ``Coder``
tools in the workspace, the task's MCP servers and its skills, continuing the context's message history."""

import asyncio
from collections.abc import Sequence
from contextvars import ContextVar
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Final

from agentenv_protocol.a2a_agent import Usage
from pydantic_ai import Agent
from pydantic_ai.capabilities import Hooks, LocalWorkspace
from pydantic_ai.exceptions import ModelAPIError, ModelHTTPError, UnexpectedModelBehavior, UsageLimitExceeded
from pydantic_ai.mcp import MCPToolset
from pydantic_ai.messages import BinaryContent, ModelMessage, ModelMessagesTypeAdapter, ModelResponse, UserContent
from pydantic_ai.models.openai import OpenAIChatModel
from pydantic_ai.providers.openai import OpenAIProvider
from pydantic_ai.providers.vllm import VLLMProvider
from pydantic_ai.settings import ModelSettings
from pydantic_ai.usage import RunUsage, UsageLimits
from pydantic_ai_harness import Skills
from pydantic_ai_harness.coder import Coder
from pydantic_core import to_json

from pydantic_ai_agent import MESSAGES, Outcome, Turn, effort_sent, to_completion, turn_usage
from pydantic_ai_atif import CANCELLED, DELEGATE_TOOL, DELEGATED, FAILED, TURN

# Consecutive retries a tool gets for arguments it refuses, as many as Coder gives its file tools, so a model that
# fumbles a command twice doesn't end the task.
_TOOL_RETRIES: Final[int] = 5
# Without a key the OpenAI client refuses to start; an endpoint that needs none ignores it.
_NO_KEY: Final[str] = "unset"
# The Pydantic AI providers a model name's prefix picks for the endpoint, as in ``vllm:qwen3.8-27b``: each speaks
# OpenAI Chat Completions, and ``vllm`` fits its requests to the model's family, as a vLLM server needs.
_PROVIDERS: Final = {"openai": OpenAIProvider, "vllm": VLLMProvider}
# The delegate_task call the running delegated run works for: the run that made the call (None for the turn's own) and
# the call's id; None in the turn's own run. Set while the call runs, so the run it starts, inside it, reads it.
_DELEGATION: Final[ContextVar[tuple[str | None, str] | None]] = ContextVar("pydantic_ai_a2a_delegation", default=None)
# The capability inside Coder that caps each tool's result, by its id.
_OUTPUT_LIMITS: Final[str] = "coder_tool_output_limits"


def _model(turn: Turn) -> OpenAIChatModel:
    prefix, _, name = turn.config.model.partition(":")
    provider = _PROVIDERS.get(prefix) if name else None
    if provider is None:
        provider, name = OpenAIProvider, turn.config.model
    return OpenAIChatModel(name, provider=provider(base_url=turn.endpoint.base_url,
                                                   api_key=turn.endpoint.api_key or _NO_KEY))


def _measured(value: Any) -> str:
    """A tool's result as Coder's cap measures and cuts it, each file a mark of its type and size: the cap measures a
    file as its base64 otherwise, so an image over about 48 KB, a screenshot or a file read_file read, reached the model
    as cut-off base64 text rather than an image."""
    marked = [_mark(item) for item in value] if isinstance(value, list) else _mark(value)
    return to_json(marked, fallback=repr, bytes_mode="base64").decode()


def _mark(value: Any) -> Any:
    return f"[{value.media_type}, {len(value.data)} bytes]" if isinstance(value, BinaryContent) else value


def _coder() -> Coder:
    """The harness's Coder, its cap on a tool's result measuring files by their marks, so they reach the model whole
    while text stays capped."""
    coder = Coder(unrestricted_filesystem=True)
    (limits,) = (capability for capability in coder.capabilities if capability.id == _OUTPUT_LIMITS)
    limits.serializer = _measured
    return coder


def _settings(turn: Turn) -> ModelSettings:
    # Sent on every call and kept out of the messages, which a snapshot uploads.
    settings = ModelSettings(extra_headers=dict(turn.endpoint.extra_headers))
    if turn.config.effort is not None:
        settings["thinking"] = turn.config.effort
    return settings


async def _delegating(ctx: Any, /, *, call: Any, tool_def: Any, args: Any, handler: Any) -> Any:
    """Runs a delegate_task call under its ``_DELEGATION``, so the run it starts feeds its messages as that call's."""
    if call.tool_name != DELEGATE_TOOL:
        return await handler(args)
    token = _DELEGATION.set((None if _DELEGATION.get() is None else ctx.run_id, call.tool_call_id))
    try:
        return await handler(args)
    finally:
        _DELEGATION.reset(token)


def _agent(turn: Turn, model: OpenAIChatModel, responses: list[ModelResponse]) -> Agent:
    """The turn's agent, which puts every model response it gets in ``responses``: its own, and those of the runs it
    delegates to with delegate_task, which run this agent again with messages of their own, so they're never in the
    turn's messages, and which it feeds the atif/1 copy when the task builds one. Listed last, the recorder is the first
    to see each response."""

    def feed(ctx: Any, message: ModelMessage) -> None:
        if turn.on_aux is not None and (delegation := _DELEGATION.get()) is not None:
            parent, call = delegation
            (event,) = _events([message])
            turn.on_aux(DELEGATED, {"run": ctx.run_id, "parent": parent, "spawned_by": call, "message": event})

    async def sent(ctx: Any, request_context: Any, /) -> Any:
        """A delegated run's request, fed as it's sent, so the tool results it carries reach the copy even when the
        call it starts fails."""
        feed(ctx, request_context.messages[-1])
        return request_context

    async def keep(ctx: Any, /, *, request_context: Any, response: ModelResponse) -> ModelResponse:
        responses.append(response)
        feed(ctx, response)
        return response

    # The agent runs in a sandbox of its own, so its file tools reach the files attached outside the workspace.
    capabilities: list[Any] = [LocalWorkspace(turn.workspace), _coder()]
    if turn.skill_names:
        capabilities.append(Skills(turn.skills_dir, include=turn.skill_names))
    capabilities.append(Hooks(before_model_request=sent if turn.on_aux else None, after_model_request=keep,
                              tool_execute=_delegating if turn.on_aux else None))
    toolsets = [
        MCPToolset(registration["url"], id=name, headers=dict(registration.get("headers") or {}))
        for name, registration in turn.mcp_servers.items()
    ]
    return Agent(
        model,
        instructions=turn.config.system_prompt,
        model_settings=_settings(turn),
        retries={"tools": _TOOL_RETRIES},
        capabilities=capabilities,
        toolsets=toolsets,
    )


def _load(turn: Turn) -> list[ModelMessage]:
    path = turn.conversation_dir / MESSAGES
    return ModelMessagesTypeAdapter.validate_json(path.read_bytes()) if path.is_file() else []


def _save(turn: Turn, messages: Sequence[ModelMessage]) -> None:
    """The conversation's messages, written aside and moved into place, so a snapshot never reads half of them."""
    turn.conversation_dir.mkdir(parents=True, exist_ok=True)
    staged = turn.conversation_dir / f".{MESSAGES}.tmp"
    staged.write_bytes(ModelMessagesTypeAdapter.dump_json(list(messages)))
    staged.replace(turn.conversation_dir / MESSAGES)


def _events(messages: Sequence[ModelMessage]) -> list[dict[str, Any]]:
    return ModelMessagesTypeAdapter.dump_python(list(messages), mode="json")


def _usage(responses: Sequence[ModelResponse], usage: RunUsage) -> Usage:
    """The turn's usage from each of its model responses', delegated runs' included, and its tool calls and requests
    from the run's, which counts the delegated runs' too."""
    return turn_usage((response.usage for response in responses), tool_calls=usage.tool_calls, requests=usage.requests)


def _failure(exc: Exception, usage: Usage) -> Outcome:
    """A run that raised, typed by whose failure it was: the model endpoint's, or the agent's own."""
    if isinstance(exc, UsageLimitExceeded):
        return Outcome(f"Pydantic AI stopped: {exc}", usage, "pydantic_ai.usage_limit")
    if isinstance(exc, ModelHTTPError):
        return Outcome(f"The model endpoint answered {exc.status_code}: {exc.body}", usage,
                       f"pydantic_ai.model_http_{exc.status_code}", "infra_error")
    if isinstance(exc, ModelAPIError):
        return Outcome(f"The model endpoint failed: {exc}", usage, "pydantic_ai.model_api", "infra_error")
    if isinstance(exc, UnexpectedModelBehavior):
        return Outcome(f"The model misbehaved: {exc}", usage, "pydantic_ai.unexpected_model_behavior")
    # An MCP server or a tool failing to start, for one.
    return Outcome(f"Pydantic AI failed: {type(exc).__name__}: {exc}", usage, "pydantic_ai.error", "infra_error")


@dataclass(slots=True)
class PydanticAIRuntime:
    _runs: set[asyncio.Task[Any]] = field(default_factory=set, init=False, repr=False)

    async def stop(self) -> None:
        runs = list(self._runs)
        for run in runs:
            run.cancel()
        await asyncio.gather(*runs, return_exceptions=True)

    def check_messages(self, data: bytes) -> None:
        ModelMessagesTypeAdapter.validate_json(data)

    async def run(self, turn: Turn) -> Outcome:
        task = asyncio.current_task()
        self._runs.add(task)
        try:
            return await self._run(turn)
        finally:
            self._runs.discard(task)

    async def _run(self, turn: Turn) -> Outcome:
        try:
            history = await asyncio.to_thread(_load, turn)
        except (OSError, ValueError) as exc:
            return Outcome(f"Pydantic AI could not read the conversation: {exc}", Usage(), "pydantic_ai.history",
                           "infra_error")
        prompt: list[UserContent] = [turn.text]
        for image in turn.images:
            prompt.append(BinaryContent(data=await asyncio.to_thread(image.path.read_bytes), media_type=image.media_type))
        responses: list[ModelResponse] = []
        model = _model(turn)
        if turn.on_aux is not None:
            turn.on_aux(TURN, {"effort": effort_sent(turn.config.effort, model.profile)})
        agent = _agent(turn, model, responses)
        recorded = len(history)
        messages: list[ModelMessage] = list(history)
        usage = RunUsage()
        run: Any = None
        try:
            async with agent.iter(prompt, message_history=history,
                                  usage_limits=UsageLimits(request_limit=turn.config.request_limit)) as run:
                async for _node in run:
                    messages = run.all_messages()
                    for event in _events(messages[recorded:]):
                        turn.on_event(event)
                    recorded = len(messages)
                    usage = run.usage
            result = run.result
        except asyncio.CancelledError:
            turn.on_usage(_usage(responses, usage))
            if turn.on_aux is not None and run is not None:
                turn.on_aux(CANCELLED, {"messages": _events(run.all_messages()[recorded:])})
            raise
        except Exception as exc:  # every failure is the task's, typed by whose it was
            failure = _failure(exc, _usage(responses, usage))
            if turn.on_aux is not None:
                # What the run added after its last node, as the request it sent and got no answer to.
                unsent = _events(run.all_messages()[recorded:]) if run is not None else []
                turn.on_aux(FAILED, {"messages": unsent, "at": datetime.now(timezone.utc).isoformat(), "error": {
                    "kind": failure.error_type, "code": failure.error_code, "message": failure.text}})
            return failure
        messages = result.all_messages()
        for event in _events(messages[recorded:]):
            turn.on_event(event)
        # A turn whose run finished is saved whole even if it is cancelled meanwhile, before its locks are let go.
        await to_completion(_save, turn, messages)
        return Outcome(result.output.strip() or "The agent finished without a reply.",
                       _usage(responses, result.usage))
