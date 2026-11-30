"""Where usage is priced from: the source ``[model_prices]`` configures, then LiteLLM's map, then an agent's own figure, then
nothing. A source that can't be built, or that raises, leaves the map pricing, with a warning, and never fails the
step whose usage is priced. Every pricing site (a prompt step's entries, a judge's calls, core's own calls) reads it
through ``configured_prices``."""

import logging

import pytest
from agentenv_protocol.a2a_agent import Usage

from agent_env.a2a_agent.protocol import TerminalResponse
from agent_env.config import get_config, reset_config
from agent_env.config.model import ModelRole
from agent_env.config.model_pricing import (
    CostStatus, ModelPrice, PriceChain, PriceTable, ReportedBy, Tokens, Unpriced, configured_prices, litellm_prices,
    price,
)
from agent_env.task_step.context import TaskStepContext
from agent_env.task_step.usage import StepUsage
from tst.util.price_sources import StubPrices

# A model no LiteLLM map lists, so only the configured source can price it.
UNLISTED = "inhouse/model-9"
USAGE = {"input_tokens": 1_000_000, "output_tokens": 100_000, "input_includes_cache": True}


def _configure(monkeypatch, tmp_path, prices: str) -> None:
    path = tmp_path / "config.toml"
    path.write_text(prices)
    monkeypatch.setenv("AGENT_ENV_CONFIG", str(path))
    reset_config()


def _stub(fail: bool = False) -> str:
    """``[model_prices]`` naming the stub source, which lists ``UNLISTED`` at $2 in and $8 out per million, as
    ``catalog@7``; with ``fail``, every lookup raises."""
    return f'''
[model_prices]
impl = "tst.util.price_sources:StubPrices"

[model_prices.config]
source = "catalog@7"
fail = {str(fail).lower()}

[model_prices.config.models."{UNLISTED}"]
input = 2.0
output = 8.0
'''


STUB = _stub()


@pytest.fixture(autouse=True)
def _fresh_config():
    reset_config()
    yield
    reset_config()


def test_without_a_prices_table_usage_is_priced_from_the_map_alone(monkeypatch, tmp_path):
    _configure(monkeypatch, tmp_path, "")
    assert configured_prices() is litellm_prices()


def test_a_configured_source_prices_what_it_lists_and_the_map_the_rest(monkeypatch, tmp_path):
    _configure(monkeypatch, tmp_path, STUB)
    prices = configured_prices()
    listed_by_map = next(iter(litellm_prices().entries))

    own = price(Tokens.of(USAGE), None, model=UNLISTED, prices=prices, reported_by=ReportedBy.HARNESS)
    mapped = price(Tokens.of(USAGE), None, model=listed_by_map, prices=prices, reported_by=ReportedBy.HARNESS)
    figure = price(Tokens.of(USAGE), 0.5, model="nobody/lists-this", prices=prices, reported_by=ReportedBy.HARNESS)
    nothing = price(Tokens.of(USAGE), None, model="nobody/lists-this", prices=prices, reported_by=ReportedBy.HARNESS)

    assert isinstance(prices, PriceChain)
    assert (own.usd, own.status, own.source) == (pytest.approx(2.0 + 0.8), CostStatus.PRICED, "catalog@7")
    assert (mapped.status, mapped.source) == (CostStatus.PRICED, litellm_prices().source)
    assert (figure.usd, figure.status, figure.source) == (0.5, CostStatus.REPORTED, "harness")
    assert (nothing.status, nothing.unpriced) == (CostStatus.UNPRICED, Unpriced.NO_PRICE)


def test_an_endpoints_bill_still_comes_before_the_configured_source(monkeypatch, tmp_path):
    _configure(monkeypatch, tmp_path, STUB)
    cost = price(Tokens.of(USAGE), 0.25, model=UNLISTED, prices=configured_prices(), reported_by=ReportedBy.PROVIDER)
    assert (cost.usd, cost.status, cost.source) == (0.25, CostStatus.REPORTED, "provider")


def test_a_source_that_raises_leaves_the_map_pricing_with_one_warning(caplog):
    failing = StubPrices({}, fail=True)
    chain = PriceChain((failing, PriceTable(litellm_prices().entries, "map@1")))
    listed_by_map = next(iter(litellm_prices().entries))

    with caplog.at_level(logging.WARNING, logger="agent_env.config.model_pricing"):
        first = price(Tokens.of(USAGE), None, model=listed_by_map, prices=chain, reported_by=ReportedBy.HARNESS)
        second = price(Tokens.of(USAGE), None, model=UNLISTED, prices=chain, reported_by=ReportedBy.HARNESS)

    assert (first.status, first.source) == (CostStatus.PRICED, "map@1")
    assert (second.status, second.unpriced) == (CostStatus.UNPRICED, Unpriced.NO_PRICE)
    assert len(failing.asked) == 2
    assert [r.getMessage() for r in caplog.records].count(
        "Price source StubPrices failed, so the next prices: RuntimeError(\"the stub's copy can't be read\")") == 1


def test_a_configured_source_that_raises_warns_once_however_often_usage_is_priced(monkeypatch, tmp_path, caplog):
    _configure(monkeypatch, tmp_path, _stub(fail=True))
    listed_by_map = next(iter(litellm_prices().entries))

    with caplog.at_level(logging.WARNING, logger="agent_env.config.model_pricing"):
        costs = [price(Tokens.of(USAGE), None, model=listed_by_map, prices=prices, reported_by=ReportedBy.HARNESS)
                 for prices in (configured_prices(), configured_prices(), configured_prices())]

    assert {(cost.status, cost.source) for cost in costs} == {(CostStatus.PRICED, litellm_prices().source)}
    assert sum("Price source StubPrices failed" in r.getMessage() for r in caplog.records) == 1


@pytest.mark.parametrize("prices", [
    '[model_prices]\nimpl = "nowhere.at_all:Prices"\n',
    '[model_prices]\nimpl = "tst.util.price_sources:StubPrices"\n[model_prices.config]\nunknown = 1\n',
], ids=["no-such-class", "a-config-it-cant-take"])
def test_a_source_that_cant_be_built_leaves_the_map_alone_with_a_warning(monkeypatch, tmp_path, caplog, prices):
    _configure(monkeypatch, tmp_path, prices)
    with caplog.at_level(logging.WARNING, logger="agent_env.config.runtime"):
        first, second = configured_prices(), configured_prices()

    assert first is litellm_prices() and second is litellm_prices()
    assert sum("[model_prices] can't be built" in r.getMessage() for r in caplog.records) == 1


def test_a_prompt_steps_and_a_judges_entries_are_priced_from_the_configured_source(monkeypatch, tmp_path):
    _configure(monkeypatch, tmp_path, STUB)
    context = TaskStepContext()
    usage = StepUsage(context, "ask")
    usage.start(ModelRole.SOLVER, UNLISTED, None)
    usage.turn(ModelRole.SOLVER, TerminalResponse(response_text="", usage=Usage(
        input_tokens=1_000_000, output_tokens=100_000, input_includes_cache=True)))
    usage.call(ModelRole.JUDGE, Usage(input_tokens=500_000, output_tokens=0, input_includes_cache=True),
               model=UNLISTED, endpoint_host=None)

    solver, judge = context.metadata["step_usage"]["ask"]
    assert (solver["cost_usd"], solver["cost_source"]) == (pytest.approx(2.8), "catalog@7")
    assert (judge["cost_usd"], judge["cost_source"]) == (pytest.approx(1.0), "catalog@7")


def test_a_step_is_priced_at_the_rates_listed_when_its_last_turn_is_recorded(monkeypatch, tmp_path):
    """A refresh during a step moves that step's earlier turns to the new rates, never a finished step's."""
    _configure(monkeypatch, tmp_path, STUB)
    one_turn = TerminalResponse(response_text="", usage=Usage(
        input_tokens=1_000_000, output_tokens=100_000, input_includes_cache=True))
    context = TaskStepContext()
    finished, spanning = StepUsage(context, "finished"), StepUsage(context, "spanning")
    for usage in (finished, spanning):
        usage.start(ModelRole.SOLVER, UNLISTED, None)
        usage.turn(ModelRole.SOLVER, one_turn)

    get_config().get_model_prices().sources[0].models[UNLISTED] = ModelPrice(input=4.0, output=16.0)
    spanning.turn(ModelRole.SOLVER, one_turn)

    [before] = context.metadata["step_usage"]["finished"]
    [after] = context.metadata["step_usage"]["spanning"]
    assert (before["cost_usd"], before["cost_source"]) == (pytest.approx(2.0 + 0.8), "catalog@7")
    assert after["cost_usd"] == pytest.approx(2 * (4.0 + 1.6))
