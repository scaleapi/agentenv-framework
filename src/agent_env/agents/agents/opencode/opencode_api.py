"""The API OpenCode calls each model on, and what a call there may carry. A Claude model is called on Anthropic's Messages
API and a GPT model on OpenAI's Responses API, as Claude Code and Codex call them; any other on chat completions. Those
APIs take what the model takes and refuse the rest, where LiteLLM's chat completions translated an effort for each model,
so a refusal that says what the model takes teaches it, for the process's later calls of that model: its output limit,
that it takes thinking with a token budget rather than adaptive thinking, and the effort levels it takes. The turn's
model relay sends a refused call again as it learned (``resend``) and later ones that way from the start (``adapt``)."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from typing import Literal

# The OpenCode provider package that calls each API, each bundled in opencode-ai 1.17.18.
PROVIDER_PACKAGES = {"chat": "@ai-sdk/openai-compatible", "responses": "@ai-sdk/openai", "messages": "@ai-sdk/anthropic"}
# The betas OpenCode's own Anthropic provider sends (opencode-ai 1.17.18, provider.ts), which a provider of our own gets
# only by naming them: a model that thinks within a budget thinks again after a tool's result, and a tool call's
# arguments stream as they come.
ANTHROPIC_BETAS = "interleaved-thinking-2025-05-14,fine-grained-tool-streaming-2025-05-14"
# The output tokens a Claude model is asked for by default, as Claude Code asks every current Claude model for: the limit
# of each. The CLI's Anthropic provider holds a model it knows to that model's own limit, and an endpoint's refusal
# lowers it for one it doesn't, such as a gateway's own name for an older model.
CLAUDE_OUTPUT_TOKENS = 128_000
# The effort levels, lowest first: a model that refuses one is asked the nearest it takes at or below it.
EFFORT_LEVELS = ("none", "minimal", "low", "medium", "high", "xhigh", "max")
# A Claude model without adaptive thinking thinks within a budget, the one LiteLLM's chat completions gave each effort,
# below the call's output cap and no less than Anthropic's least, 1,024; a cap with no room for that leaves the call
# without thinking, as LiteLLM left it.
THINKING_BUDGETS = {"minimal": 1024, "low": 1024, "medium": 2048, "high": 4096, "xhigh": 8192, "max": 16384}
LEAST_THINKING_BUDGET = 1024
# The refusals that say what a model takes, in Anthropic's and OpenAI's words as LiteLLM relays them, and LiteLLM's own
# refusal of an effort level, which names no level the model takes.
_OUTPUT_LIMIT = re.compile(rb"max_tokens: \d+ > (\d+), which is the maximum allowed number of output tokens")
_NO_ADAPTIVE = re.compile(rb"adaptive thinking is not supported on this model")
_CLAUDE_EFFORTS = re.compile(rb"does not support effort level[^.]*\. Supported levels: ([a-z, ]+)")
_GPT_EFFORTS = re.compile(rb"Supported values are: ((?:'[a-z]+'(?:,? and |, )?)+)")
_LITELLM_EFFORT = re.compile(rb"(?:reasoning[._]effort=|effort=\\?')([a-z]+)\\?'? is not supported")


@dataclass
class Learned:
    """What a model's refusals said it takes."""

    output_limit: int | None = None
    budget_thinking: bool = False
    efforts: tuple[str, ...] | None = None
    refused: frozenset[str] = frozenset()


LEARNED: dict[str, Learned] = {}


def model_api(model: str) -> Literal["messages", "responses", "chat"]:
    """The API a model is called on, as its vendor's own harness calls it: a Claude model on Anthropic's Messages API,
    as Claude Code does, and a GPT model, bare or OpenAI's or Azure's, on OpenAI's Responses API, as Codex does. Their
    highest effort and their reasoning across a turn's steps are only had there: LiteLLM's chat completions refuse
    GPT-6.2's tools with an effort, and drop Claude's signed thinking from the history. Any other model, an open-weights
    gpt-oss included, is called on chat completions."""
    prefix, _, name = model.lower().rpartition("/")
    if "claude" in name:
        return "messages"
    if prefix in ("", "openai", "azure") and name.startswith("gpt-") and not name.startswith("gpt-oss"):
        return "responses"
    return "chat"


def model_options(api: str, effort: str | None) -> dict:
    """The model's provider options for the API it is called on, its thinking shown as LiteLLM's chat completions showed
    it. On chat completions and the Responses API, the effort is ``reasoningEffort`` (the wire's ``reasoning_effort``,
    ``reasoning.effort``), with the reasoning's summary on the Responses API, as Codex asks it; on the Messages API,
    adaptive thinking at that effort (``output_config.effort``), its thinking summarized rather than left out, as
    current models do by default, since the Anthropic provider has no ``reasoningEffort`` and would send no thinking at
    all. That provider takes no ``minimal``, which is ``low`` there, as LiteLLM made it, and ``none`` is no thinking."""
    if api == "messages":
        return {} if effort in (None, "none") else {"thinking": {"type": "adaptive", "display": "summarized"},
                                                    "effort": "low" if effort == "minimal" else effort}
    if api == "responses":
        return {"reasoningEffort": effort, "reasoningSummary": "auto"} if effort else {}
    return {"additional_drop_params": ["tool_choice"], **({"reasoningEffort": effort} if effort else {})}


def nearest_effort(asked: str, takes: tuple[str, ...] | None = None, refused: frozenset[str] = frozenset()) -> str | None:
    """The level nearest ``asked`` at or below it, else the lowest above it, of those ``takes`` names (any, when None)
    but ``refused``; None if there is none. ``none`` turns reasoning off, so it is only had when asked."""
    if asked not in EFFORT_LEVELS:
        return None
    known = [level for level in EFFORT_LEVELS if (takes is None or level in takes) and level not in refused
             and (level != "none" or asked == "none")]
    below = [level for level in known if EFFORT_LEVELS.index(level) <= EFFORT_LEVELS.index(asked)]
    return below[-1] if below else (known[0] if known else None)


def learn(api: str, call: dict, refusal: bytes) -> bool:
    """Whether ``refusal`` of ``call`` said something its model takes that the call didn't ask, kept in ``LEARNED``."""
    model = call.get("model")
    if not isinstance(model, str):
        return False
    learned = LEARNED.setdefault(model, Learned())
    if api == "messages":
        if (found := _OUTPUT_LIMIT.search(refusal)) and isinstance(call.get("max_tokens"), int) \
                and call["max_tokens"] > int(found.group(1)):
            learned.output_limit = int(found.group(1))
            return True
        if _NO_ADAPTIVE.search(refusal) and (call.get("thinking") or {}).get("type") == "adaptive":
            learned.budget_thinking = True
            return True
        if (found := _CLAUDE_EFFORTS.search(refusal)) and _effort(api, call):
            learned.efforts = tuple(level.strip() for level in found.group(1).decode().split(",") if level.strip())
            return _effort(api, call) not in learned.efforts
    if api == "responses" and (found := _GPT_EFFORTS.search(refusal)) and b"reasoning.effort" in refusal \
            and _effort(api, call):
        learned.efforts = tuple(level.decode() for level in re.findall(rb"'([a-z]+)'", found.group(1)))
        return _effort(api, call) not in learned.efforts
    if (found := _LITELLM_EFFORT.search(refusal)) and found.group(1).decode() == _effort(api, call):
        learned.refused = learned.refused | {found.group(1).decode()}
        return True
    return False


def adapt(api: str, call: dict) -> bool:
    """Make ``call`` ask only what its model's refusals said it takes; whether that changed it."""
    learned = LEARNED.get(call.get("model"))
    if learned is None:
        return False
    before = json.dumps(call, sort_keys=True)
    effort = _effort(api, call)
    if effort and ((learned.efforts and effort not in learned.efforts) or effort in learned.refused) \
            and (nearer := nearest_effort(effort, learned.efforts, learned.refused)) is not None:
        _set_effort(api, call, nearer)
    if api == "messages":
        if learned.output_limit and isinstance(call.get("max_tokens"), int) and call["max_tokens"] > learned.output_limit:
            call["max_tokens"] = learned.output_limit
        if learned.budget_thinking and (call.get("thinking") or {}).get("type") == "adaptive":
            budget = THINKING_BUDGETS.get(effort or "high", THINKING_BUDGETS["high"])
            if isinstance(call.get("max_tokens"), int):
                budget = min(budget, call["max_tokens"] - 1)
            if budget >= LEAST_THINKING_BUDGET:
                call["thinking"] = {"type": "enabled", "budget_tokens": budget}
            else:
                del call["thinking"]
            config = call.get("output_config")
            if isinstance(config, dict):
                config.pop("effort", None)
                if not config:
                    del call["output_config"]
    return json.dumps(call, sort_keys=True) != before


def resend(api: str):
    """The relay's ``resend`` for ``api``: a refused call again, asking what its refusal said the model takes."""
    def again(status: int, body: bytes, refusal: bytes) -> bytes | None:
        if status != 400:
            return None
        try:
            call = json.loads(body)
        except ValueError:
            return None
        if not isinstance(call, dict) or not learn(api, call, refusal) or not adapt(api, call):
            return None
        return json.dumps(call, separators=(",", ":")).encode()

    return again


def sent(api: str):
    """The relay's ``sent`` for ``api``: what a call asked of the model as it went to the endpoint, after anything a
    refusal taught, for its record (``sent``): its effort, its thinking's kind and budget, and its output cap."""
    def record(body: bytes) -> dict:
        try:
            call = json.loads(body)
        except ValueError:
            return {}
        if not isinstance(call, dict):
            return {}
        thinking = call.get("thinking") if isinstance(call.get("thinking"), dict) else {}
        asked = {"effort": call.get("reasoning_effort") if api == "chat" else _effort(api, call),
                 "thinking": thinking.get("type"), "thinking_budget": thinking.get("budget_tokens"),
                 "max_output_tokens": call.get("max_output_tokens" if api == "responses" else "max_tokens")}
        return {"sent": {name: value for name, value in asked.items() if value is not None}}

    return record


def adapted(model: str) -> dict:
    """What ``model``'s refusals taught, for the turn's usage: what its calls were asked instead of what they were."""
    learned = LEARNED.get(model)
    if learned is None:
        return {}
    taught = {"output_limit": learned.output_limit, "budget_thinking": learned.budget_thinking or None,
              "efforts": list(learned.efforts) if learned.efforts else None,
              "refused_efforts": sorted(learned.refused) or None}
    return {name: value for name, value in taught.items() if value is not None}


def _effort(api: str, call: dict) -> str | None:
    holder = call.get("output_config" if api == "messages" else "reasoning")
    effort = holder.get("effort") if isinstance(holder, dict) else None
    return effort if isinstance(effort, str) else None


def _set_effort(api: str, call: dict, effort: str) -> None:
    call["output_config" if api == "messages" else "reasoning"]["effort"] = effort
