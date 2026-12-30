"""A role's step usage entry: the sums, what they leave out, how they're priced, and where the entry is kept."""

import pytest
from agentenv_protocol.a2a_agent import Usage

from agent_env.a2a_agent.protocol import TerminalResponse
from agent_env.config.model import ModelRole
from agent_env.config.model_call import ModelReply
from agent_env.config.model_pricing import (
    Assumed, ContextTier, Cost, CostStatus, ModelPrice, PriceTable, ReportedBy, Unpriced,
)
from agent_env.task_step.context import ATTEMPT_EPOCH, STEP_TRY, DeployedAgent, TaskStepContext
from agent_env.task_step import usage as usage_module
from agent_env.task_step.usage import RoleUsage, StepUsage


def test_turns_that_disagree_on_whether_input_counts_the_cache_leave_the_flag_unknown():
    role = RoleUsage("solver")
    role.add(Usage(input_tokens=10, output_tokens=1, input_includes_cache=True))
    role.add(Usage(input_tokens=20, output_tokens=2))

    entry = role.entry(PriceTable())

    assert (entry["input_tokens"], entry["input_includes_cache"], entry["partial"]) == (30, None, False)


def test_a_proxy_turn_short_of_some_calls_counts_is_partial():
    role = RoleUsage("solver")
    role.add(Usage(input_tokens=10, output_tokens=1, provider_details={"unreported": {"cost_usd": 2}}))

    entry = role.entry(PriceTable())

    assert entry["partial"] is True and "unreported_calls" not in entry


def test_the_entry_carries_the_attempt_its_step_ran_under():
    token = ATTEMPT_EPOCH.set(3)
    try:
        role = RoleUsage("user_simulator", "claude-haiku-4-5", "proxy.example")
    finally:
        ATTEMPT_EPOCH.reset(token)
    role.add(None)

    entry = role.entry(PriceTable())

    assert (entry["attempt"], entry["model"], entry["turns"], entry["tool_call_count"]) == (3, "claude-haiku-4-5", 1, None)


def test_the_entry_carries_the_try_its_runner_numbered_and_none_otherwise():
    token = STEP_TRY.set(2)
    try:
        numbered = RoleUsage("solver", "claude-haiku-4-5")
        executor = usage_module.executor_entry([{"usage": None}], gateway_boot="boot", gateway_version=1, env_id="e",
                                               endpoint_host=None, prices=PriceTable())
    finally:
        STEP_TRY.reset(token)
    plain = RoleUsage("solver", "claude-haiku-4-5")
    for role in (numbered, plain):
        role.add(None)

    assert numbered.entry(PriceTable())["step_try"] == 2
    assert "step_try" not in plain.entry(PriceTable())
    assert "step_try" not in executor


def test_a_step_whose_roles_ran_no_turns_records_nothing():
    context = TaskStepContext()
    usage = StepUsage(context, "solve")
    usage.start(ModelRole.SOLVER, "m", None)

    assert usage.entries() is None
    assert "step_usage" not in context.metadata


def test_a_step_records_each_started_role_as_each_turn_ends_and_skips_one_never_started():
    context = TaskStepContext()
    usage = StepUsage(context, "solve")
    usage.start(ModelRole.SOLVER, "m", DeployedAgent(agent_name="a", api_url="u", model_endpoint_host="gw:443"))

    usage.turn(ModelRole.SOLVER, TerminalResponse(response_text="", usage=Usage(input_tokens=3, output_tokens=1)))
    usage.turn(ModelRole.USER_SIMULATOR, TerminalResponse(response_text="", usage=Usage(input_tokens=99)))

    [entry] = context.metadata["step_usage"]["solve"]
    assert (entry["role"], entry["model"], entry["endpoint_host"], entry["input_tokens"]) == ("solver", "m", "gw:443", 3)
    assert context.metadata["model_endpoints"] == {"solver": {"solve": {"model": "m", "endpoint_host": "gw:443"}}}


def test_a_judge_call_the_step_made_itself_is_its_own_entry_costed_as_its_endpoint_billed_it():
    context = TaskStepContext()
    usage = StepUsage(context, "talk")
    billed = Cost(0.002, CostStatus.REPORTED, "provider", 0.002)

    for _ in range(2):
        usage.reply(ModelRole.JUDGE, ModelReply("{}", "judge-m", "gw:443", {"prompt_tokens": 50, "completion_tokens": 5},
                                               billed))

    [entry] = context.metadata["step_usage"]["talk"]
    assert (entry["role"], entry["model"], entry["endpoint_host"], entry["turns"]) == ("judge", "judge-m", "gw:443", 2)
    assert (entry["input_tokens"], entry["output_tokens"]) == (100, 10)
    assert (entry["cost_usd"], entry["cost_status"], entry["cost_source"]) == (pytest.approx(0.004), "reported",
                                                                              "provider")

def test_judge_calls_billed_and_priced_sum_as_an_estimate_that_keeps_the_bills_and_assumptions_apart():
    context = TaskStepContext()
    usage = StepUsage(context, "talk")
    tokens = {"prompt_tokens": 50, "completion_tokens": 5}
    rates = {"input": 1.0, "output": 2.0}
    usage.reply(ModelRole.JUDGE, ModelReply("{}", "judge-m", None, tokens, Cost(0.002, CostStatus.REPORTED, "provider",
                                                                               0.002)))
    usage.reply(ModelRole.JUDGE, ModelReply("{}", "judge-m", None, tokens, Cost(
        0.001, CostStatus.PRICED, "litellm@1", None, uncached_input=50, unit_prices=rates,
        assumed=(Assumed.CACHE_READ_RATE,))))

    [entry] = context.metadata["step_usage"]["talk"]
    assert (entry["turns"], entry["cost_usd"], entry["partial"]) == (2, pytest.approx(0.003), False)
    assert (entry["cost_status"], entry["cost_source"], entry["reported_cost_usd"]) == ("priced", "litellm@1", 0.002)
    assert (entry["cost_assumed"], entry["uncached_input_tokens"], entry["unit_prices"]) == (["cache_read_rate"], 50,
                                                                                          rates)

    usage.reply(ModelRole.JUDGE, ModelReply("{}", "judge-m", None, tokens, Cost(None, CostStatus.UNPRICED, None, None)))

    [entry] = context.metadata["step_usage"]["talk"]
    assert (entry["turns"], entry["cost_usd"], entry["partial"]) == (3, pytest.approx(0.003), True)


def test_judge_calls_none_of_which_was_costed_leave_the_entry_unpriced():
    context = TaskStepContext()
    usage = StepUsage(context, "talk")
    usage.reply(ModelRole.JUDGE, ModelReply("{}", "judge-m", None, None, Cost(None, CostStatus.UNPRICED, None, None,
                                                                             unpriced=Unpriced.NO_PRICE)))

    [entry] = context.metadata["step_usage"]["talk"]
    assert (entry["cost_usd"], entry["cost_status"], entry["unpriced_reason"], entry["partial"]) == (
        None, "unpriced", "no_price", True)


def test_a_turn_cut_off_before_its_reply_is_a_turn_of_unknown_usage():
    context = TaskStepContext()
    usage = StepUsage(context, "solve")
    usage.start(ModelRole.SOLVER, "m", None)
    usage.turn(ModelRole.SOLVER, TerminalResponse(response_text="", usage=Usage(input_tokens=3, output_tokens=1)))

    usage.cut_off(ModelRole.SOLVER)
    usage.cut_off(ModelRole.USER_SIMULATOR)  # a human peer's role, never started

    [entry] = context.metadata["step_usage"]["solve"]
    assert (entry["turns"], entry["input_tokens"], entry["partial"]) == (2, 3, True)


def test_a_role_whose_only_turn_was_cut_off_has_no_counts_and_is_partial():
    context = TaskStepContext()
    usage = StepUsage(context, "rate")
    usage.start(ModelRole.USER_SIMULATOR, "m", None)

    usage.cut_off(ModelRole.USER_SIMULATOR)

    [entry] = context.metadata["step_usage"]["rate"]
    assert (entry["turns"], entry["input_tokens"], entry["cost_usd"], entry["partial"]) == (1, None, None, True)


def test_a_turn_that_reported_any_token_count_makes_a_turn_that_reported_none_partial():
    role = RoleUsage("solver")
    role.add(Usage(total_tokens=100))
    role.add(None)

    entry = role.entry(PriceTable())

    assert (entry["total_tokens"], entry["input_tokens"], entry["partial"]) == (100, None, True)


def test_an_entry_keeps_the_first_turns_unreadable_values_and_counts_them_all():
    role = RoleUsage("solver")
    for n in range(8):
        role.add(None, {"input_tokens": -n})

    entry = role.entry(PriceTable())

    assert entry["unparsed"] == [{"input_tokens": -n} for n in range(5)] and entry["unparsed_turns"] == 8


PRICES = PriceTable({"gpt-4o-mini": ModelPrice(input=0.15, output=0.6, cache_read=0.075)}, "litellm@test")


def _step_entry(monkeypatch) -> dict:
    """The entry a step records for one solver turn on openai/gpt-4o-mini that reported a million input tokens, a
    hundred thousand output tokens and its own cost of $0.50."""
    monkeypatch.setattr(usage_module, "configured_prices", lambda: PRICES)
    context = TaskStepContext()
    usage = StepUsage(context, "solve")
    usage.start(ModelRole.SOLVER, "openai/gpt-4o-mini",
                DeployedAgent(agent_name="a", api_url="u"))
    usage.turn(ModelRole.SOLVER, TerminalResponse(response_text="", usage=Usage(
        input_tokens=1_000_000, output_tokens=100_000, input_includes_cache=True, cost_usd=0.5)))
    [entry] = context.metadata["step_usage"]["solve"]
    return entry


def test_usage_on_the_configured_endpoint_is_priced_with_the_agents_own_cost_kept_beside_it(monkeypatch):
    entry = _step_entry(monkeypatch)

    assert entry["cost_usd"] == pytest.approx(0.15 + 0.06)
    assert (entry["cost_status"], entry["cost_source"], entry["reported_cost_usd"]) == (
        "priced", PRICES.source, 0.5)
    assert entry["unit_prices"] == {"input": 0.15, "output": 0.6, "cache_read": 0.075, "cache_write": 0.15}
    assert "cost_assumed" not in entry and "unpriced_reason" not in entry


def test_turns_that_disagree_on_whether_input_counts_the_cache_are_each_charged_for_their_cached_input_once(
        monkeypatch):
    monkeypatch.setattr(usage_module, "configured_prices", lambda: PRICES)
    context = TaskStepContext()
    usage = StepUsage(context, "solve")
    usage.start(ModelRole.SOLVER, "gpt-4o-mini", DeployedAgent(agent_name="a", api_url="u"))
    for turn in (Usage(input_tokens=100, output_tokens=1, cache_read_tokens=80, input_includes_cache=True),
                 Usage(input_tokens=20, output_tokens=1, cache_read_tokens=80, input_includes_cache=False)):
        usage.turn(ModelRole.SOLVER, TerminalResponse(response_text="", usage=turn))

    [entry] = context.metadata["step_usage"]["solve"]
    assert (entry["input_tokens"], entry["cache_read_tokens"], entry["input_includes_cache"]) == (120, 160, None)
    assert entry["uncached_input_tokens"] == 40 and "cost_assumed" not in entry
    assert entry["cost_usd"] == pytest.approx((40 * 0.15 + 2 * 0.6 + 160 * 0.075) / 1_000_000)


@pytest.mark.parametrize("second, why", [
    (Usage(output_tokens=20), "no_tokens"),
    (Usage(input_tokens=20), "no_tokens"),
    (Usage(total_tokens=20), "no_tokens"),
], ids=["output-only", "input-only", "total-only"])
def test_a_turn_without_input_or_output_leaves_the_entry_unpriced_rather_than_priced_short(
        monkeypatch, second, why):
    monkeypatch.setattr(usage_module, "configured_prices", lambda: PRICES)
    context = TaskStepContext()
    usage = StepUsage(context, "solve")
    usage.start(ModelRole.SOLVER, "gpt-4o-mini", DeployedAgent(agent_name="a", api_url="u"))
    for turn in (Usage(input_tokens=100, output_tokens=10), second):
        usage.turn(ModelRole.SOLVER, TerminalResponse(response_text="", usage=turn))

    [entry] = context.metadata["step_usage"]["solve"]
    assert (entry["cost_usd"], entry["cost_status"], entry["unpriced_reason"]) == (None, "unpriced", why)


def test_a_turn_that_reported_no_tokens_beside_priced_ones_leaves_a_partial_lower_bound(monkeypatch):
    monkeypatch.setattr(usage_module, "configured_prices", lambda: PRICES)
    context = TaskStepContext()
    usage = StepUsage(context, "solve")
    usage.start(ModelRole.SOLVER, "gpt-4o-mini", DeployedAgent(agent_name="a", api_url="u"))
    for turn in (Usage(input_tokens=1_000_000, output_tokens=0), Usage(tool_call_count=2), None):
        usage.turn(ModelRole.SOLVER, TerminalResponse(response_text="", usage=turn))

    [entry] = context.metadata["step_usage"]["solve"]
    assert (entry["cost_status"], entry["partial"], entry["uncached_input_tokens"]) == ("priced", True, 1_000_000)
    assert entry["cost_usd"] == pytest.approx(0.15)


def test_a_judges_calls_start_its_role_at_the_first_and_an_endpoints_bill_wins_over_the_map(monkeypatch):
    monkeypatch.setattr(usage_module, "configured_prices", lambda: PRICES)
    context = TaskStepContext()
    usage = StepUsage(context, "grade")
    billed = Usage(input_tokens=1_000_000, output_tokens=100_000, input_includes_cache=True, cost_usd=0.5)
    usage.call(ModelRole.JUDGE, billed, model="gpt-4o-mini", endpoint_host="proxy:4000", reported_by=ReportedBy.PROVIDER)
    usage.call(ModelRole.JUDGE, billed, model="other-model", endpoint_host="elsewhere")
    [entry] = context.metadata["step_usage"]["grade"]
    assert (entry["role"], entry["model"], entry["endpoint_host"], entry["turns"]) == ("judge", "gpt-4o-mini",
                                                                                     "proxy:4000", 2)
    assert (entry["cost_status"], entry["cost_source"], entry["cost_usd"]) == ("reported", "provider", 1.0)
    assert context.metadata["model_endpoints"]["judge"]["grade"] == {"model": "gpt-4o-mini",
                                                                       "endpoint_host": "proxy:4000"}


def test_an_agents_own_cost_still_gives_way_to_the_map(monkeypatch):
    monkeypatch.setattr(usage_module, "configured_prices", lambda: PRICES)
    context = TaskStepContext()
    StepUsage(context, "grade").call(ModelRole.JUDGE, Usage(input_tokens=1_000_000, output_tokens=100_000,
                                                            input_includes_cache=True, cost_usd=0.5),
                                     model="gpt-4o-mini", endpoint_host=None)
    [entry] = context.metadata["step_usage"]["grade"]
    assert (entry["cost_status"], entry["cost_usd"], entry["reported_cost_usd"]) == ("priced", pytest.approx(0.21), 0.5)


def test_an_endpoint_that_billed_only_some_calls_has_the_map_price_them_all(monkeypatch):
    monkeypatch.setattr(usage_module, "configured_prices", lambda: PRICES)
    context = TaskStepContext()
    usage = StepUsage(context, "grade")
    counts = {"input_tokens": 1_000_000, "output_tokens": 100_000, "input_includes_cache": True}
    usage.call(ModelRole.JUDGE, Usage(**counts, cost_usd=0.5), model="gpt-4o-mini", endpoint_host=None,
               reported_by=ReportedBy.PROVIDER)
    usage.call(ModelRole.JUDGE, Usage(**counts), model="gpt-4o-mini", endpoint_host=None)
    [entry] = context.metadata["step_usage"]["grade"]
    assert (entry["cost_status"], entry["cost_usd"]) == ("priced", pytest.approx(0.42))


TIERED = PriceTable({"long-1": ModelPrice(input=2.0, output=8.0,
                                         context_tiers=(ContextTier(272_000, input=4.0, output=12.0),))}, "catalog@7")
PAST_THE_TIER = Usage(input_tokens=300_000, output_tokens=100, input_includes_cache=True)


def test_a_call_given_as_one_is_charged_the_tier_it_passed_and_a_sum_of_calls_the_base_rates_marked(monkeypatch):
    monkeypatch.setattr(usage_module, "configured_prices", lambda: TIERED)
    context = TaskStepContext()
    StepUsage(context, "direct").call(ModelRole.JUDGE, PAST_THE_TIER, model="long-1", endpoint_host=None,
                                      reported_by=ReportedBy.PROVIDER, one_call=True)
    StepUsage(context, "agent").call(ModelRole.JUDGE, PAST_THE_TIER, model="long-1", endpoint_host=None)

    [direct] = context.metadata["step_usage"]["direct"]
    [agent] = context.metadata["step_usage"]["agent"]
    assert (direct["cost_usd"], direct["unit_prices"]["input"], "cost_assumed" in direct) == (
        pytest.approx(1.2012), 4.0, False)
    assert (agent["cost_usd"], agent["unit_prices"]["input"], agent["cost_assumed"]) == (
        pytest.approx(0.6008), 2.0, ["below_context_tier"])


def test_a_call_given_as_one_beside_a_cut_off_one_keeps_its_cost_and_the_entry_a_lower_bound(monkeypatch):
    monkeypatch.setattr(usage_module, "configured_prices", lambda: TIERED)
    context = TaskStepContext()
    usage = StepUsage(context, "direct")
    usage.cut_off_call(ModelRole.JUDGE, model="long-1", endpoint_host=None, reported_by=ReportedBy.PROVIDER)
    usage.call(ModelRole.JUDGE, PAST_THE_TIER, model="long-1", endpoint_host=None, reported_by=ReportedBy.PROVIDER,
               one_call=True)

    [entry] = context.metadata["step_usage"]["direct"]
    assert (entry["turns"], entry["partial"], entry["cost_status"], entry["cost_usd"]) == (
        2, True, "priced", pytest.approx(1.2012))


def test_a_call_given_as_one_that_cant_be_priced_beside_one_that_can_leaves_the_entry_a_lower_bound(monkeypatch):
    monkeypatch.setattr(usage_module, "configured_prices", lambda: TIERED)
    context = TaskStepContext()
    usage = StepUsage(context, "direct")
    for counts in (PAST_THE_TIER, Usage(input_tokens=300_000, input_includes_cache=True)):
        usage.call(ModelRole.JUDGE, counts, model="long-1", endpoint_host=None, reported_by=ReportedBy.PROVIDER,
                   one_call=True)

    [entry] = context.metadata["step_usage"]["direct"]
    assert (entry["turns"], entry["input_tokens"], entry["partial"], entry["cost_status"], entry["cost_usd"]) == (
        2, 600_000, True, "priced", pytest.approx(1.2012))


def test_calls_given_as_one_none_of_which_can_be_priced_leave_the_entry_unpriced_but_complete(monkeypatch):
    monkeypatch.setattr(usage_module, "configured_prices", lambda: TIERED)
    context = TaskStepContext()
    usage = StepUsage(context, "direct")
    for _ in range(2):
        usage.call(ModelRole.JUDGE, PAST_THE_TIER, model="unlisted-1", endpoint_host=None,
                   reported_by=ReportedBy.PROVIDER, one_call=True)

    [entry] = context.metadata["step_usage"]["direct"]
    assert (entry["turns"], entry["input_tokens"], entry["partial"], entry["cost_status"]) == (
        2, 600_000, False, "unpriced")


def test_a_judges_call_cut_off_before_any_answered_starts_its_role_as_a_lower_bound(monkeypatch):
    monkeypatch.setattr(usage_module, "configured_prices", lambda: PRICES)
    context = TaskStepContext()
    usage = StepUsage(context, "grade")
    usage.cut_off_call(ModelRole.JUDGE, model="gpt-4o-mini", endpoint_host="proxy:4000", reported_by=ReportedBy.PROVIDER)
    [entry] = context.metadata["step_usage"]["grade"]
    assert (entry["role"], entry["turns"], entry["input_tokens"], entry["cost_status"]) == ("judge", 1, None, "unpriced")
    usage.call(ModelRole.JUDGE, Usage(input_tokens=1_000_000, output_tokens=100_000, input_includes_cache=True),
               model="gpt-4o-mini", endpoint_host="proxy:4000")
    [entry] = context.metadata["step_usage"]["grade"]
    assert (entry["turns"], entry["partial"], entry["cost_status"]) == (2, True, "priced")
    assert entry["cost_usd"] == pytest.approx(0.21)



def _tiered_entry(*tiers: tuple) -> dict:
    """A solver entry on gpt-4o-mini from one turn per (service tier, speed), each a million input tokens and a
    hundred thousand output tokens."""
    role = RoleUsage("solver", "gpt-4o-mini")
    for tier, speed in tiers:
        role.add(Usage(input_tokens=1_000_000, output_tokens=100_000, input_includes_cache=True, service_tier=tier,
                       speed=speed))
    return role.entry(PRICES)


def test_an_entry_keeps_the_tier_and_speed_its_turns_agree_on_the_standard_names_counting_as_one():
    entry = _tiered_entry(("standard", "standard"), ("default", None), (None, "standard"))

    assert (entry["service_tier"], entry["speed"]) == ("standard", "standard")
    assert entry["cost_usd"] == pytest.approx(3 * 0.21) and "cost_assumed" not in entry


def test_turns_that_disagree_on_their_tier_give_mixed_and_a_cost_marked_as_an_estimate():
    entry = _tiered_entry(("standard", "standard"), ("priority", "standard"))

    assert (entry["service_tier"], entry["speed"]) == ("mixed", "standard")
    assert entry["cost_usd"] == pytest.approx(2 * 0.21)
    assert entry["cost_assumed"] == [Assumed.STANDARD_SERVICE_TIER.value]


def test_one_turn_reporting_a_tier_beside_others_that_report_none_gives_its_tier():
    entry = _tiered_entry((None, None), ("flex", "fast"))

    assert (entry["service_tier"], entry["speed"]) == ("flex", "fast")
    assert entry["cost_assumed"] == [Assumed.STANDARD_SERVICE_TIER.value]


def test_turns_that_report_no_tier_or_speed_leave_both_out():
    entry = _tiered_entry((None, None), (None, None))

    assert "service_tier" not in entry and "speed" not in entry and "cost_assumed" not in entry


def test_a_judge_call_records_the_tier_its_response_named_beside_its_usage_and_the_speed_in_it():
    context = TaskStepContext()
    usage = StepUsage(context, "talk")
    usage.reply(ModelRole.JUDGE, ModelReply(
        "{}", "judge-m", None, {"input_tokens": 50, "output_tokens": 5, "speed": "fast"},
        Cost(0.002, CostStatus.REPORTED, "provider", 0.002), "priority"))

    [entry] = context.metadata["step_usage"]["talk"]
    assert (entry["service_tier"], entry["speed"]) == ("priority", "fast")


def test_a_judge_call_with_a_tier_and_a_bill_but_no_counts_keeps_its_tier():
    context = TaskStepContext()
    StepUsage(context, "talk").reply(ModelRole.JUDGE, ModelReply(
        "{}", "judge-m", None, None, Cost(0.002, CostStatus.REPORTED, "provider", 0.002), "priority"))

    [entry] = context.metadata["step_usage"]["talk"]
    assert (entry["service_tier"], entry["input_tokens"], entry["cost_usd"]) == ("priority", None, 0.002)
