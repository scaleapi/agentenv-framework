"""What a call on a model's vendor's API may carry (opencode_api): a refusal that says what the model takes teaches it,
for the process's later calls of that model, and the refused call goes again asking that. The refusals are the
endpoint's own words as LiteLLM relayed them, measured on Scale's LiteLLM proxy."""

import json

import pytest

from tst.unit.agents.opencode.agent import opencode_api


def _relayed(message: str) -> bytes:
    """A vendor's refusal as LiteLLM relays it: its JSON inside LiteLLM's message."""
    inner = json.dumps({"type": "error", "error": {"type": "invalid_request_error", "message": message}})
    return json.dumps({"error": {"message": inner + ". Received Model Group=vertex_ai/global/m", "code": "400"}}).encode()


OUTPUT_LIMIT = _relayed("max_tokens: 128000 > 64000, which is the maximum allowed number of output tokens for "
                        "claude-haiku-4-5-20251001")
NO_ADAPTIVE = _relayed("adaptive thinking is not supported on this model")
CLAUDE_EFFORTS = _relayed("This model does not support effort level 'xhigh'. Supported levels: high, low, max, medium.")
GPT_EFFORTS = json.dumps({"error": {"message": (
    "litellm.BadRequestError: AzureException BadRequestError - {\n  \"error\": {\n    \"message\": \"Unsupported value: "
    "'max' is not supported with the 'gpt-5.5-2026-04-24' model. Supported values are: 'none', 'low', 'medium', "
    "'high', and 'xhigh'.\",\n    \"param\": \"reasoning.effort\"\n  }\n}"), "code": "400"}}).encode()


@pytest.fixture(autouse=True)
def fresh(monkeypatch):
    monkeypatch.setattr(opencode_api, "LEARNED", {})


def _again(api: str, call: dict, refusal: bytes, status: int = 400) -> dict | None:
    sent = opencode_api.resend(api)(status, json.dumps(call).encode(), refusal)
    return None if sent is None else json.loads(sent)


SHOWN = {"type": "adaptive", "display": "summarized"}


@pytest.mark.parametrize(("effort", "options"), [
    (None, {}), ("none", {}), ("minimal", {"thinking": SHOWN, "effort": "low"}), ("max", {"thinking": SHOWN, "effort": "max"}),
])
def test_a_claude_effort_is_adaptive_thinking_shown_at_a_level_its_provider_takes(effort, options):
    """The CLI's Anthropic provider refuses "minimal" before sending anything, which LiteLLM made "low"; and current
    models leave their thinking out unless asked to summarize it, as LiteLLM's chat completions asked."""
    assert opencode_api.model_options("messages", effort) == options


def test_a_gpt_effort_comes_with_the_reasonings_summary_as_codex_asks_it():
    assert opencode_api.model_options("responses", "max") == {"reasoningEffort": "max", "reasoningSummary": "auto"}
    assert opencode_api.model_options("responses", None) == {}


def test_a_model_without_adaptive_thinking_thinks_within_litellms_budget_for_the_effort():
    call = {"model": "claude-haiku-4-5", "max_tokens": 64000, "thinking": {"type": "adaptive"},
            "output_config": {"effort": "max"}, "messages": []}

    again = _again("messages", call, NO_ADAPTIVE)

    assert again == {"model": "claude-haiku-4-5", "max_tokens": 64000, "messages": [],
                     "thinking": {"type": "enabled", "budget_tokens": 16384}}
    later = {**call, "output_config": {"effort": "low"}}
    assert opencode_api.adapt("messages", later) and later["thinking"] == {"type": "enabled", "budget_tokens": 1024}


def test_a_budget_stays_below_the_calls_output_cap():
    call = {"model": "m", "max_tokens": 4000, "thinking": {"type": "adaptive"}, "output_config": {"effort": "max"}}

    assert _again("messages", call, NO_ADAPTIVE)["thinking"] == {"type": "enabled", "budget_tokens": 3999}


@pytest.mark.parametrize("cap", [1024, 1000])
def test_a_cap_with_no_room_for_the_least_budget_leaves_the_call_without_thinking(cap):
    """Anthropic's least budget is 1,024, below the cap; LiteLLM left such a call without thinking."""
    call = {"model": "m", "max_tokens": cap, "thinking": {"type": "adaptive"}, "output_config": {"effort": "max"}}

    assert _again("messages", call, NO_ADAPTIVE) == {"model": "m", "max_tokens": cap}


@pytest.mark.parametrize(("api", "call", "refusal", "effort"), [
    ("messages", {"model": "claude-sonnet-4-6", "output_config": {"effort": "xhigh"}}, CLAUDE_EFFORTS, "high"),
    ("responses", {"model": "gpt-5.5", "reasoning": {"effort": "max"}}, GPT_EFFORTS, "xhigh"),
    ("responses", {"model": "gpt-5.5", "reasoning": {"effort": "minimal"}}, GPT_EFFORTS, "low"),
    ("responses", {"model": "gpt-5.5", "reasoning": {"effort": "minimal"}},
     b"litellm.UnsupportedParamsError: reasoning.effort=minimal is not supported for gpt-5.5. To drop unsupported "
     b"params set `litellm.drop_params = True`", "low"),
    ("messages", {"model": "claude-sonnet-4-6", "output_config": {"effort": "xhigh"}},
     _relayed("effort='xhigh' is not supported by this model. Got model: claude-sonnet-4-6"), "high"),
])
def test_a_refused_effort_is_asked_at_the_nearest_level_the_model_takes_at_or_below_it(api, call, refusal, effort):
    again = _again(api, call, refusal)

    holder = "output_config" if api == "messages" else "reasoning"
    assert again[holder]["effort"] == effort
    learned = opencode_api.LEARNED[call["model"]]
    assert learned.efforts or learned.refused


def test_a_claude_call_refused_above_its_models_limit_asks_that_limit_and_later_ones_do_too():
    call = {"model": "claude-gateway-small", "max_tokens": 128000, "messages": []}

    assert _again("messages", call, OUTPUT_LIMIT)["max_tokens"] == 64000
    later = dict(call)
    assert opencode_api.adapt("messages", later) and later["max_tokens"] == 64000


@pytest.mark.parametrize(("api", "call", "refusal", "status"), [
    ("messages", {"model": "m", "max_tokens": 128000}, _relayed("prompt is too long"), 400),
    ("messages", {"model": "m", "max_tokens": 128000}, OUTPUT_LIMIT, 500),
    ("messages", {"model": "m", "max_tokens": 64000}, OUTPUT_LIMIT, 400),
    ("messages", {"model": "m", "thinking": {"type": "enabled", "budget_tokens": 1024}}, NO_ADAPTIVE, 400),
    ("messages", {"model": "m", "output_config": {"effort": "high"}}, CLAUDE_EFFORTS, 400),
    ("responses", {"model": "m", "reasoning": {"effort": "high"}}, GPT_EFFORTS, 400),
    ("responses", {"model": "m"}, GPT_EFFORTS, 400),
])
def test_any_other_refusal_reaches_the_cli(api, call, refusal, status):
    assert _again(api, call, refusal, status) is None


@pytest.mark.parametrize(("asked", "takes", "nearest"), [
    ("xhigh", ("low", "medium", "high", "max"), "high"), ("max", ("none", "low", "high", "xhigh"), "xhigh"),
    ("minimal", ("none", "low"), "low"), ("none", ("none", "low"), "none"), ("minimal", ("low", "high"), "low"),
    ("odd", ("low",), None),
])
def test_the_nearest_effort_is_at_or_below_the_one_asked_else_the_lowest_above(asked, takes, nearest):
    """Never "none", which turns the reasoning off, unless asked."""
    assert opencode_api.nearest_effort(asked, takes) == nearest


def test_levels_litellm_refused_are_stepped_down_from_one_at_a_time():
    """LiteLLM's own refusal names no level the model takes."""
    assert opencode_api.nearest_effort("max", refused=frozenset({"max"})) == "xhigh"
    assert opencode_api.nearest_effort("max", refused=frozenset({"max", "xhigh"})) == "high"


@pytest.mark.parametrize(("api", "call", "recorded"), [
    ("messages", {"model": "m", "max_tokens": 64000, "thinking": {"type": "enabled", "budget_tokens": 4096}},
     {"thinking": "enabled", "thinking_budget": 4096, "max_output_tokens": 64000}),
    ("messages", {"model": "m", "max_tokens": 128000, "thinking": {"type": "adaptive"}, "output_config": {"effort": "high"}},
     {"effort": "high", "thinking": "adaptive", "max_output_tokens": 128000}),
    ("responses", {"model": "m", "reasoning": {"effort": "xhigh", "summary": "auto"}}, {"effort": "xhigh"}),
    ("chat", {"model": "m", "reasoning_effort": "max", "max_tokens": 32000}, {"effort": "max", "max_output_tokens": 32000}),
])
def test_a_calls_record_says_what_it_asked_of_the_model_as_it_went(api, call, recorded):
    assert opencode_api.sent(api)(json.dumps(call).encode()) == {"sent": recorded}


def test_what_a_models_refusals_taught_goes_with_the_turns_usage():
    assert opencode_api.adapted("m") == {}
    _again("messages", {"model": "m", "thinking": {"type": "adaptive"}, "output_config": {"effort": "max"}}, NO_ADAPTIVE)
    _again("responses", {"model": "m", "reasoning": {"effort": "minimal"}},
           b"reasoning.effort=minimal is not supported for m")

    assert opencode_api.adapted("m") == {"budget_thinking": True, "refused_efforts": ["minimal"]}
