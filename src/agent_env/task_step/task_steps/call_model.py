"""A model call without a deployed agent, with usage recorded for each reply."""

from __future__ import annotations

import asyncio
import base64
import errno
import json
import os
import re
from collections.abc import AsyncIterator
from contextlib import AsyncExitStack, asynccontextmanager
from dataclasses import KW_ONLY, InitVar, dataclass, fields
from io import BytesIO
from pathlib import Path
from typing import Any, ClassVar, Optional
from urllib.parse import unquote, urlsplit

import jsonschema
from PIL import Image

from agent_env.config import ConfigError, get_config, model_call
from agent_env.config.model import MODEL_PARAMS_RESERVED, RoleName, run_api_key, run_endpoint, run_model
from agent_env.config.model_call import ModelReply, ModelRoute
from agent_env.task_step.context import TaskStepContext
from agent_env.task_step.task_step import TaskStep, TaskStepDependency
from agent_env.task_step.templates import TemplateKind
from agent_env.task_step.usage import StepUsage


def _text(text: str) -> dict:
    return {"type": "text", "text": text}


def _image(url: str) -> dict:
    return {"type": "image_url", "image_url": {"url": url}}


def encode_image_url(value: str, context: Optional[dict] = None, root: Optional[Path] = None) -> str:
    """Keep URLs unchanged and embed files or base64 as data URLs without re-encoding the image."""
    if value.startswith(("https://", "http://", "data:")):
        return value
    context = context or {}
    path = None
    if value.startswith("file://"):
        path = Path(unquote(urlsplit(value).path))
    elif context.get("data_type") != "base64" and len(value) < 1024:
        candidate = Path(value)
        try:
            if root and not candidate.is_absolute() and (root / candidate).is_file():
                candidate = root / candidate
            if candidate.is_file():
                path = candidate
        except OSError as exc:
            if exc.errno != errno.ENAMETOOLONG:
                raise
    raw = path.read_bytes() if path else base64.b64decode(value, validate=True)
    with Image.open(BytesIO(raw)) as image:
        fmt = context.get("image_format") or image.format.lower()
    return f"data:image/{fmt};base64,{base64.b64encode(raw).decode()}"


def save_reply_images(reply: ModelReply, output_dir: Optional[str | Path] = None, key: str = "image") -> list[str]:
    """Return inline image values, or write their original bytes and return the paths. Never fetch a remote URL."""
    paths = []
    for index, item in enumerate(reply.images or ()):
        if isinstance(item, dict):
            item = item.get("b64_json") or item.get("image_url") or item.get("url")
        if isinstance(item, dict):
            item = item["url"]
        if not isinstance(item, str) or not item:
            raise ValueError("Missing image data")
        if output_dir is None:
            paths.append(item)
            continue
        raw = base64.b64decode(item.split(",")[-1], validate=True)
        with Image.open(BytesIO(raw)) as image:
            fmt = image.format.lower()
            image.verify()
        name = re.sub(r"[^a-zA-Z0-9_.-]", "_", key)
        path = Path(output_dir) / "images" / f"{name}_{index}.{fmt}"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(raw)
        paths.append(str(path))
    return paths


@asynccontextmanager
async def open_mcp_tool_sessions(
    mcp_servers: Optional[dict[str, Any]], allow_tools: Optional[list[str]] = None, *, timeout: float = 60.0,
) -> AsyncIterator[tuple[dict[str, Any], list[dict]]]:
    """Open the named stdio servers and yield a tool-to-session map and matching chat definitions."""
    sessions = {}
    definitions = []
    stack = AsyncExitStack()
    try:
        if mcp_servers:
            from mcp import ClientSession, StdioServerParameters
            from mcp.client.stdio import stdio_client

            for spec in mcp_servers.values():
                env = {name: os.environ[name] for name in spec.get("env_names", []) if name in os.environ}
                env.update(spec.get("static_env") or {})
                env.update(spec.get("env") or {})
                server = StdioServerParameters(command=spec["command"], args=spec.get("args", []),
                                               env=env or None, cwd=spec.get("cwd"))
                streams = await stack.enter_async_context(stdio_client(server))
                session = await stack.enter_async_context(ClientSession(*streams))
                async with asyncio.timeout(timeout):
                    await session.initialize()
                    page = await session.list_tools()
                    while True:
                        for tool in page.tools:
                            if allow_tools is not None and tool.name not in allow_tools:
                                continue
                            if tool.name in sessions:
                                raise ValueError(f"Duplicate MCP tool {tool.name!r}")
                            sessions[tool.name] = session
                            definitions.append({"type": "function", "function": {
                                "name": tool.name, "description": tool.description or "", "parameters": tool.inputSchema}})
                        if not page.nextCursor:
                            break
                        page = await session.list_tools(cursor=page.nextCursor)
        if missing := set(allow_tools or ()) - sessions.keys():
            raise ValueError(f"Missing allowed MCP tools: {sorted(missing)}")
        yield sessions, definitions
    finally:
        await stack.aclose()


async def execute_mcp_tool_call(call: dict, sessions: dict[str, Any], timeout: float = 60.0) -> dict:
    """Return one tool message with the original call id, preserving text and image order."""
    fn = call["function"]
    name = fn["name"]
    if name not in sessions:
        raise ValueError(f"Unknown or disallowed MCP tool {name!r}")
    async with asyncio.timeout(timeout):
        result = await sessions[name].call_tool(name, json.loads(fn["arguments"]))
    if any(part.type == "image" for part in result.content):
        content = [_text(part.text) if part.type == "text" else _image(f"data:{part.mimeType};base64,{part.data}")
                   for part in result.content if part.type in ("text", "image")]
    else:
        content = [_text("\n".join(part.text for part in result.content if part.type == "text"))]
    return {"role": "tool", "tool_call_id": call["id"], "content": content}


async def run_model_call(
    route: ModelRoute, messages: Optional[list[dict]] = None, *, prompt: Optional[str] = None,
    tools: Optional[list[dict]] = None, modalities: Optional[list[str]] = None,
    response_format: Optional[dict] = None, settings: Optional[dict[str, Any]] = None,
    timeout: Optional[float] = 120.0,
) -> ModelReply:
    """Send one request. Supply messages for chat, or a prompt for image generation."""
    if (messages is None) == (prompt is None):
        raise ValueError("Supply either messages or an image generation prompt")
    if prompt is not None:
        return await model_call.generate_image(route, prompt, timeout=timeout, settings=settings)
    if route.call.api_base:
        options = {"tools": tools, "modalities": modalities, "response_format": response_format}
        body = {"messages": messages, **{k: v for k, v in options.items() if v is not None}}
        return await model_call.post_openai_compatible(route, "/chat/completions", body,
                                                       timeout=timeout, settings=settings)
    return await model_call.complete(route, messages, timeout=timeout, settings=settings, tools=tools,
                                     modalities=modalities, response_format=response_format)


def _answer(reply: ModelReply) -> tuple[str, Optional[str], dict]:
    text = reply.content.strip()
    think = re.search(r"<think>(.*?)</think>", text, re.DOTALL)
    reasoning = reply.reasoning_content or (think.group(1) if think else None)
    if think:
        text = text.replace(think.group(0), "").strip()
    assistant = {"role": "assistant", "content": [_text(text)]}
    if reasoning:
        reasoning = reasoning.strip()
        assistant["reasoning_content"] = reasoning
    return text, reasoning, assistant


def _parse(text: str, schema: Optional[dict]) -> Any:
    if schema is None:
        return None
    blocks = re.findall(r"```[^\n`]*\n(.*?)```", text, re.DOTALL)
    parsed = json.loads(blocks[-1] if blocks else text)
    jsonschema.validate(parsed, schema)
    return parsed


@dataclass(eq=False, repr=False)
class CallModelTaskStep(TaskStep):
    """Call a model and keep its answer in metadata.model_results under result_id."""

    type: ClassVar[str] = "call_model"
    entity_refs = ()
    template_fields = {"prompt": TemplateKind.TEXT, "system_prompt": TemplateKind.TEXT,
                       "messages": TemplateKind.JSON, "settings.extra_headers{}": TemplateKind.HEADER}

    id: InitVar[str]
    version: InitVar[Optional[int]] = None
    _: KW_ONLY
    role: RoleName = "generator"
    model: Optional[str] = None
    api_base: Optional[str] = None
    api_key: Optional[str] = None
    prompt: Optional[str] = None
    system_prompt: Optional[str] = None
    messages: Optional[list[dict[str, Any]]] = None
    images: Optional[list[str]] = None
    image_generation: bool = False
    modalities: Optional[list[str]] = None
    output_dir: Optional[str] = None
    response_format: Optional[dict[str, Any]] = None
    output_schema: Optional[dict[str, Any]] = None
    max_correction_steps: int = 0
    max_restarts: int = 0
    mcp_servers: Optional[dict[str, Any]] = None
    allow_tools: Optional[list[str]] = None
    max_tool_call_turns: int = 0
    tool_timeout_seconds: float = 60.0
    extract_reasoning_content: bool = False
    with_trace: str = "none"
    settings: Optional[dict[str, Any]] = None
    timeout_seconds: float = 120.0
    result_id: Optional[str] = None
    depends_on: InitVar[Optional[list[TaskStepDependency]]] = None
    fail_task_on_error: InitVar[bool] = True

    def __post_init__(self, id, version, depends_on, fail_task_on_error):
        super().__init__(id, version, depends_on=depends_on, fail_task_on_error=fail_task_on_error)
        self.result_id = self.result_id or id

    def to_dict(self) -> dict:
        return {**super().to_dict(), **{f.name: getattr(self, f.name) for f in fields(self)}}

    @classmethod
    def from_dict(cls, data: dict) -> CallModelTaskStep:
        return cls(**cls._base_from_dict(data), **{f.name: data[f.name] for f in fields(cls) if f.name in data})

    def config_problems(self) -> list[str]:
        problems = []
        if not isinstance(self.role, str) or not self.role.strip():
            problems.append("role must name a model role")
        if not self.messages and not self.images and self.prompt is None:
            problems.append("supply prompt or messages")
        if self.image_generation and (
            self.prompt is None or self.messages or self.images or self.modalities or self.system_prompt
            or self.mcp_servers or self.output_schema is not None or self.response_format is not None
        ):
            problems.append("image_generation takes a prompt only. Use modalities for chat images")
        if reserved := MODEL_PARAMS_RESERVED.intersection(self.settings or {}):
            problems.append(f"settings cannot override {sorted(reserved)}")
        if self.with_trace not in ("none", "last_message", "all_messages"):
            problems.append("with_trace must be none, last_message or all_messages")
        for name in ("max_correction_steps", "max_restarts", "max_tool_call_turns"):
            if type(getattr(self, name)) is not int or getattr(self, name) < 0:
                problems.append(f"{name} must be a non-negative integer")
        if self.output_schema is not None:
            try:
                jsonschema.validators.validator_for(self.output_schema).check_schema(self.output_schema)
            except jsonschema.SchemaError as exc:
                problems.append(f"invalid output_schema: {exc.message}")
        for name in ("timeout_seconds", "tool_timeout_seconds"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, (int, float)) or value <= 0:
                problems.append(f"{name} must be positive")
        return [f"call_model '{self.id}': {problem}" for problem in problems]

    def _messages(self) -> list[dict]:
        history = list(self.messages or [])
        if self.system_prompt:
            history.insert(0, {"role": "system", "content": [_text(self.system_prompt)]})
        if self.prompt is not None or self.images:
            blocks = [_image(encode_image_url(value)) for value in self.images or ()]
            if self.prompt is not None:
                blocks.append(_text(self.prompt))
            history.append({"role": "user", "content": blocks})
        return history

    async def execute(self, context: TaskStepContext) -> TaskStepContext:
        step = self.from_dict(await self.resolve_templates(context))
        if problems := step.config_problems():
            raise ConfigError("; ".join(problems))
        overrides = context.metadata.get("user_overrides") or {}
        params = self.step_param_overrides(context)
        role = step.role
        model = get_config().resolve_model(role, step_params=params.get("model"), run=run_model(role, overrides),
                                           step=self.model).model
        if not model:
            raise ConfigError(f"call_model '{self.id}': no model configured for role {role!r}")
        route = model_call.resolve_route(
            model, api_key=params.get("api_key") or run_api_key(role, overrides) or self.api_key,
            api_base=params.get("api_base") or run_endpoint(role, overrides) or self.api_base,
            who=f"call_model '{self.id}'", key_how=f"{role}_litellm_api_key or api_key")
        async with open_mcp_tool_sessions(step.mcp_servers, step.allow_tools, timeout=step.tool_timeout_seconds) as tools:
            result = await step._run(route, StepUsage(context, self.id), *tools)
        context.metadata.setdefault("model_results", {})[step.result_id] = result
        return context

    async def _run(self, route: ModelRoute, usage: StepUsage, sessions: dict, definitions: list[dict]) -> dict:
        history = self._messages()
        checkpoint = history.copy()
        calls = corrections = restarts = tool_turns = 0
        while True:
            try:
                reply = await run_model_call(
                    route, None if self.image_generation else history,
                    prompt=self.prompt if self.image_generation else None, settings=self.settings,
                    timeout=self.timeout_seconds, modalities=self.modalities,
                    response_format=self.response_format, tools=definitions or None)
            except (Exception, asyncio.CancelledError) as exc:
                if model_call.cut_off(exc):
                    usage.cut_off_call(self.role, model=route.model, endpoint_host=route.endpoint_host)
                raise
            usage.reply(self.role, reply)
            calls += 1
            text, reasoning, assistant = _answer(reply)
            history.append(assistant)
            if reply.tool_calls:
                tool_turns += 1
                if not definitions or tool_turns > self.max_tool_call_turns:
                    raise ValueError("MCP tool turn limit reached")
                assistant["tool_calls"] = reply.tool_calls
                for call in reply.tool_calls:
                    history.append(await execute_mcp_tool_call(call, sessions, self.tool_timeout_seconds))
                checkpoint = history.copy()
                continue
            try:
                parsed = _parse(text, self.output_schema)
                break
            except (json.JSONDecodeError, jsonschema.ValidationError) as exc:
                if corrections < self.max_correction_steps:
                    corrections += 1
                    history.append({"role": "user", "content": [_text(str(exc))]})
                elif restarts < self.max_restarts:
                    restarts += 1
                    corrections = 0
                    history = checkpoint.copy()
                else:
                    raise
        images = save_reply_images(reply, self.output_dir, self.result_id)
        if not images and (self.image_generation or "image" in (self.modalities or ())):
            raise ValueError("No images in response")
        trace = {"none": None, "last_message": [assistant], "all_messages": history}[self.with_trace]
        return {"content": text, "parsed": parsed, "reasoning_content": reasoning if self.extract_reasoning_content else None,
                "trace": trace, "images": images or None, "model": reply.model, "endpoint_host": reply.endpoint_host,
                "role": self.role, "calls": calls}
