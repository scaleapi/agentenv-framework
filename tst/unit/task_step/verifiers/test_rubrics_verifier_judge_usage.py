"""A rubrics judge's model calls are the step's usage: one ``judge`` entry in ``metadata.step_usage[<step id>]``,
summed over the step's calls (every batch, every output retry), so the task instance's usage ledger counts judging as
it counts the agents' turns. A direct judge's call is read from its response, the endpoint's bill its cost when it sent
one, else priced as the one call it is, at the long-context tier it passed; an agent judge's from the usage its turn
reported, a sum of its calls."""

from __future__ import annotations

import asyncio
import json
import logging
from types import SimpleNamespace

import litellm
import pytest

from agent_env.a2a_agent import A2AAgent, protocol
from agent_env.config import model_call
from agent_env.config.model import ModelRole
from agent_env.config.model_pricing import ContextTier, Cost, ModelPrice, PriceTable, ReportedBy, price
from agent_env.task_step.context import PromptResponse, TaskStepContext
from agent_env.task_step.task_steps.verifiers import rubrics_verifier
from agent_env.task_step.task_steps.verifiers.rubrics_verifier import RubricsVerifierTaskStep
from agent_env.task_step.usage import StepUsage
from tst.unit.task_step.verifiers.test_rubrics_verifier_golden import _binary, _ids, _step
from tst.util.config import install_model_config

CRITERIA = [{"id": f"c{i}", "title": f"Criterion {i}"} for i in range(1, 8)]


def _verifier(**kw) -> RubricsVerifierTaskStep:
    return RubricsVerifierTaskStep(id="verify", version=1, criteria=CRITERIA, prompt_id="p1", use_agent_judge=False,
                                   use_trajectory=False, verifier_id="vt", **kw)


def _context() -> TaskStepContext:
    return TaskStepContext(prompt_responses=[PromptResponse(prompt_id="p1", response="done", prompt_text="do it")])


def _direct_judge(verifier, *, billed=None):
    """Answers every batch it's sent, each call reporting 1,000 prompt and 50 completion tokens."""
    calls = []

    async def judge(prompt: str, *, model: str, context: TaskStepContext) -> dict:
        calls.append(prompt)
        ids = [c["id"] for c in json.loads(prompt[prompt.index("["):prompt.index("]", prompt.index("[")) + 1])]
        return {"response": json.dumps({"results": [{"id": i, "score": 1.0, "justification": f"Checked record {i} with the sheet tool"} for i in ids]}),
                "trajectory_object_url": None, "usage": {"prompt_tokens": 1000, "completion_tokens": 50},
                "model": "gpt-4.1-mini", "endpoint_host": "proxy.example:4000", "reported_cost_usd": billed}

    verifier._prompt_llm_judge = judge
    return calls


@pytest.mark.asyncio
async def test_a_direct_judges_calls_over_every_batch_are_one_judge_entry():
    verifier = _verifier(judge_batch_size=3)
    calls = _direct_judge(verifier)
    context = _context()

    await verifier.execute(context)

    [entry] = context.metadata["step_usage"]["verify"]
    assert len(calls) == 3
    assert (entry["role"], entry["model"], entry["endpoint_host"], entry["turns"]) == (
        "judge", "gpt-4.1-mini", "proxy.example:4000", 3)
    assert (entry["input_tokens"], entry["output_tokens"], entry["cost_status"]) == (3000, 150, "priced")
    assert context.metadata["model_endpoints"]["judge"]["verify"]["endpoint_host"] == "proxy.example:4000"


@pytest.mark.asyncio
async def test_a_direct_judges_bill_is_its_cost():
    verifier = _verifier()
    _direct_judge(verifier, billed=0.02)
    context = _context()

    await verifier.execute(context)

    [entry] = context.metadata["step_usage"]["verify"]
    assert (entry["cost_status"], entry["cost_source"], entry["cost_usd"]) == ("reported", "provider", 0.02)


def _agent_judge(monkeypatch, state: str, answer: str, reported: dict) -> RubricsVerifierTaskStep:
    """A rubrics verifier whose agent judge ends its one turn in ``state``, replying ``answer`` and its usage."""
    verifier = RubricsVerifierTaskStep(id="verify", version=1, criteria=CRITERIA[:1], prompt_id="p", verifier_id="vt",
                                       use_trajectory=False)

    async def send(url, **kwargs):
        return "task-1", None

    async def poll(url, task_id, **kwargs):
        return {"status": {"state": state, "message": {"parts": [
            {"kind": "text", "text": answer}, {"kind": "data", "data": {"usage": reported}}]}}}

    async def nothing(*args, **kwargs):
        return None

    monkeypatch.setattr(protocol, "send_a2a_message", send)
    monkeypatch.setattr(protocol, "poll_a2a_task", poll)
    monkeypatch.setattr(protocol, "post_agent_config", nothing)
    monkeypatch.setattr(verifier, "_fetch_judge_trajectory", nothing)
    monkeypatch.setattr(rubrics_verifier, "fetch_container_logs", nothing)
    return verifier


_TAKES_A_MODEL = {"capabilities": {"extensions": [{"uri": A2AAgent.EXT_AGENT_CONFIG, "params": {
    "endpoint": "/ext/agent-config", "methods": {"set": {"request": {"supported": ["model"]}}}}}]}}


async def _judge_once(verifier: RubricsVerifierTaskStep, context: TaskStepContext, card: dict = _TAKES_A_MODEL,
                      model: str = "claude-haiku-4-5") -> None:
    await verifier._run_judge_with_output_retries(
        eval_prompt="grade it", criteria=CRITERIA[:1], context=context, model=model,
        judge_a2a_url="http://judge.test", judge_agent_card=card,
        judge_agent=SimpleNamespace(sandbox_id=None, control_headers={}, model_endpoint_host="proxy.example:4000"),
        judge_effort=None, judge_max_thinking_tokens=None, use_agent_judge=True,
        usage=StepUsage(context, "verify"))


@pytest.mark.asyncio
async def test_an_agent_judge_that_runs_its_own_model_is_priced_by_none(monkeypatch):
    answer = json.dumps({"results": [{"id": "c1", "score": 1.0, "justification": "asked first"}]})
    verifier = _agent_judge(monkeypatch, "completed", answer, {"input_tokens": 4000, "output_tokens": 80,
                                                               "input_includes_cache": True})
    context = TaskStepContext()

    await _judge_once(verifier, context, card={})

    [entry] = context.metadata["step_usage"]["verify"]
    assert (entry["model"], entry["input_tokens"], entry["cost_status"]) == (None, 4000, "unpriced")
    assert context.metadata["model_endpoints"]["judge"]["verify"]["model"] is None


@pytest.mark.asyncio
async def test_an_agent_judges_failed_reply_still_counts_its_usage(monkeypatch):
    verifier = _agent_judge(monkeypatch, "failed", "rate limited", {"input_tokens": 900, "output_tokens": 0,
                                                                     "input_includes_cache": True})
    context = TaskStepContext()

    with pytest.raises(RuntimeError, match="Judge A2A task failed"):
        await _judge_once(verifier, context)

    [entry] = context.metadata["step_usage"]["verify"]
    assert (entry["role"], entry["turns"], entry["input_tokens"]) == ("judge", 1, 900)



@pytest.mark.asyncio
async def test_an_agent_judges_failure_is_logged_and_raised_with_the_runs_scrubbed_values_redacted(monkeypatch, caplog):
    secret = "sk-judge-failed-0123"
    verifier = _agent_judge(monkeypatch, "failed", f"it broke on {secret}", {"input_tokens": 1, "output_tokens": 0})

    async def logs(agent, secrets):
        return secrets.scrub(f"Traceback: token {secret} refused")

    monkeypatch.setattr(rubrics_verifier, "fetch_container_logs", logs)
    context = TaskStepContext()
    context.scrub_registry.add(secret, "API_TOKEN")
    caplog.set_level(logging.ERROR)

    with pytest.raises(RuntimeError) as failed:
        await _judge_once(verifier, context)

    redacted = f"[redacted:{len(secret)}]"
    assert secret not in caplog.text and caplog.text.count(redacted) == 2
    assert str(failed.value).endswith(f"it broke on {redacted}\nTraceback: token {redacted} refused")

def test_a_billed_call_without_counts_keeps_its_bill():
    context = TaskStepContext()
    usage = StepUsage(context, "verify")
    RubricsVerifierTaskStep._record_direct_call(usage, {"response": "", "model": "m", "endpoint_host": None,
                                                 "reported_cost_usd": 0.01}, model="m")
    RubricsVerifierTaskStep._record_direct_call(usage, {"response": "", "usage": {"prompt_tokens": 10, "completion_tokens": 1},
                                                 "model": "m", "endpoint_host": None, "reported_cost_usd": 0.02},
                                         model="m")
    [entry] = context.metadata["step_usage"]["verify"]
    assert (entry["cost_status"], entry["cost_usd"], entry["partial"]) == ("reported", pytest.approx(0.03), True)


def test_a_direct_calls_tier_named_beside_its_usage_and_its_speed_reach_the_judge_entry():
    context = TaskStepContext()
    usage = StepUsage(context, "verify")
    RubricsVerifierTaskStep._record_direct_call(usage, {
        "response": "", "usage": {"prompt_tokens": 10, "completion_tokens": 1, "speed": "fast"},
        "service_tier": "flex", "model": "m", "endpoint_host": None}, model="m")
    [entry] = context.metadata["step_usage"]["verify"]
    assert (entry["service_tier"], entry["speed"]) == ("flex", "fast")


def test_a_billed_direct_call_with_a_tier_but_no_counts_keeps_its_tier():
    context = TaskStepContext()
    usage = StepUsage(context, "verify")
    RubricsVerifierTaskStep._record_direct_call(usage, {"response": "", "service_tier": "priority", "model": "m",
                                                        "endpoint_host": None, "reported_cost_usd": 0.01}, model="m")
    [entry] = context.metadata["step_usage"]["verify"]
    assert (entry["service_tier"], entry["cost_usd"], entry["cost_status"]) == ("priority", 0.01, "reported")


@pytest.mark.asyncio
async def test_an_agent_judges_reported_usage_is_its_calls(monkeypatch):
    answer = json.dumps({"results": [{"id": "c1", "score": 1.0, "justification": "asked first"}]})
    reported = {"input_tokens": 4000, "output_tokens": 80, "input_includes_cache": True, "cost_usd": 0.01}
    verifier = _agent_judge(monkeypatch, "completed", answer, reported)
    context = TaskStepContext()

    await _judge_once(verifier, context)

    [entry] = context.metadata["step_usage"]["verify"]
    assert (entry["role"], entry["model"], entry["endpoint_host"], entry["turns"]) == (
        "judge", "claude-haiku-4-5", "proxy.example:4000", 1)
    assert (entry["input_tokens"], entry["output_tokens"], entry["reported_cost_usd"]) == (4000, 80, 0.01)


def test_a_call_with_no_usage_is_a_turn_with_no_counts():
    context = TaskStepContext()
    usage = StepUsage(context, "verify")
    RubricsVerifierTaskStep._record_direct_call(usage, {"response": "", "model": "m", "endpoint_host": None}, model="m")
    RubricsVerifierTaskStep._record_direct_call(usage, {"response": "", "usage": {"prompt_tokens": 10, "completion_tokens": 1},
                                                 "model": "m", "endpoint_host": None}, model="m")
    [entry] = context.metadata["step_usage"]["verify"]
    assert (entry["turns"], entry["input_tokens"], entry["partial"]) == (2, 10, True)
    assert entry["role"] == ModelRole.JUDGE.value


@pytest.mark.asyncio
async def test_an_agent_judge_turn_that_runs_out_of_time_is_a_call_of_unknown_usage(monkeypatch):
    verifier = _agent_judge(monkeypatch, "completed", "", {})

    async def times_out(url, task_id, **kwargs):
        raise TimeoutError("the judge ran out of time")

    monkeypatch.setattr(protocol, "poll_a2a_task", times_out)
    context = TaskStepContext()

    with pytest.raises(TimeoutError):
        await _judge_once(verifier, context)

    [entry] = context.metadata["step_usage"]["verify"]
    assert (entry["model"], entry["turns"], entry["input_tokens"], entry["partial"]) == (
        "claude-haiku-4-5", 1, None, True)


@pytest.mark.asyncio
async def test_a_cancelled_agent_judge_turn_is_a_call_of_unknown_usage(monkeypatch):
    verifier = _agent_judge(monkeypatch, "completed", "", {})
    polling = asyncio.Event()

    async def waits(url, task_id, **kwargs):
        polling.set()
        await asyncio.sleep(3600)

    async def cancel(url, task_id):
        return None

    monkeypatch.setattr(protocol, "poll_a2a_task", waits)
    monkeypatch.setattr(protocol, "cancel_a2a_task", cancel)
    context = TaskStepContext()
    judging = asyncio.create_task(_judge_once(verifier, context))
    await polling.wait()

    judging.cancel()
    with pytest.raises(asyncio.CancelledError):
        await judging

    [entry] = context.metadata["step_usage"]["verify"]
    assert (entry["turns"], entry["partial"]) == (1, True)


@pytest.mark.asyncio
async def test_an_agent_judge_cancelled_while_its_message_is_sent_is_a_call_of_unknown_usage(monkeypatch):
    verifier = _agent_judge(monkeypatch, "completed", "", {})
    sending = asyncio.Event()

    async def waits(url, **kwargs):
        sending.set()
        await asyncio.sleep(3600)

    monkeypatch.setattr(protocol, "send_a2a_message", waits)
    context = TaskStepContext()
    judging = asyncio.create_task(_judge_once(verifier, context))
    await sending.wait()

    judging.cancel()
    with pytest.raises(asyncio.CancelledError):
        await judging

    [entry] = context.metadata["step_usage"]["verify"]
    assert (entry["turns"], entry["partial"]) == (1, True)


_ANSWER = json.dumps({"results": [{"id": "c1", "score": 1.0, "justification": "Checked record c1 with the sheet tool"}]})


def _timeout() -> litellm.Timeout:
    return litellm.Timeout("timed out", model="gpt-4o-mini", llm_provider="openai")


def _completes(monkeypatch, outcomes: list) -> None:
    """The direct judge's model calls answered, one by one, by ``outcomes``: an exception raises, a string answers
    with 100 prompt and 5 completion tokens."""
    install_model_config(monkeypatch, base_url="http://proxy.example:4000", api_key="configured-key")

    async def complete(route, messages, **kwargs):
        outcome = outcomes.pop(0)
        if isinstance(outcome, BaseException):
            raise outcome
        return model_call.ModelReply(outcome, "gpt-4o-mini", "proxy.example:4000",
                                     {"prompt_tokens": 100, "completion_tokens": 5},
                                     price(None, None, model=None, prices=PriceTable(), reported_by=ReportedBy.PROVIDER))

    monkeypatch.setattr(model_call, "complete", complete)


async def _direct_once(verifier: RubricsVerifierTaskStep, context: TaskStepContext) -> None:
    await verifier._run_judge_with_output_retries(
        eval_prompt="grade it", criteria=CRITERIA[:1], context=context, model="gpt-4o-mini", judge_a2a_url=None,
        judge_agent_card={}, judge_agent=None, judge_effort=None, judge_max_thinking_tokens=None,
        use_agent_judge=False, usage=StepUsage(context, "verify"))


@pytest.mark.asyncio
async def test_a_direct_judge_that_ran_out_of_time_on_every_attempt_leaves_a_call_of_unknown_usage(monkeypatch):
    verifier = _verifier()
    _completes(monkeypatch, [_timeout() for _ in range(verifier.DEFAULT_MAX_RETRIES)])
    context = TaskStepContext()

    with pytest.raises(RuntimeError, match="failed after"):
        await _direct_once(verifier, context)

    [entry] = context.metadata["step_usage"]["verify"]
    assert (entry["turns"], entry["input_tokens"], entry["partial"]) == (1, None, True)


@pytest.mark.asyncio
async def test_a_cancelled_direct_judge_call_is_a_call_of_unknown_usage():
    verifier = _verifier()
    calling = asyncio.Event()

    async def waits(prompt, *, model, context):
        calling.set()
        await asyncio.sleep(3600)

    verifier._prompt_llm_judge = waits
    context = TaskStepContext()
    judging = asyncio.create_task(_direct_once(verifier, context))
    await calling.wait()

    judging.cancel()
    with pytest.raises(asyncio.CancelledError):
        await judging

    [entry] = context.metadata["step_usage"]["verify"]
    assert (entry["turns"], entry["partial"], entry["cost_status"]) == (1, True, "unpriced")


@pytest.mark.asyncio
async def test_a_judge_refused_on_every_attempt_records_nothing(monkeypatch):
    verifier = _verifier()
    refused = [litellm.RateLimitError("slow down", model="gpt-4o-mini", llm_provider="openai")
               for _ in range(verifier.DEFAULT_MAX_RETRIES)]
    _completes(monkeypatch, refused)
    context = TaskStepContext()

    with pytest.raises(RuntimeError, match="failed after"):
        await _direct_once(verifier, context)

    assert "verify" not in context.metadata.get("step_usage", {})


LONG = "inhouse/long-1"
# A source listing LONG at $2 in and $8 out per million, and at $4 and $12 for a call whose prompt is over 272,000 tokens.
TIERED = PriceTable({LONG: ModelPrice(input=2.0, output=8.0,
                                      context_tiers=(ContextTier(272_000, input=4.0, output=12.0),))}, "catalog@7")


def _priced_from_tiered(monkeypatch, **model) -> None:
    config = install_model_config(monkeypatch, **model)
    monkeypatch.setattr(config, "_model_prices", TIERED)


def _long_judge(monkeypatch, prompts: list[int | dict], failures: tuple = ()) -> None:
    """The direct judge's calls to ``LONG`` through the configured endpoint, priced from ``TIERED``: the first raise
    ``failures``, one each, and each other answers every criterion it's asked about, its usage the next of ``prompts``:
    that many prompt tokens with 100 out, or the usage given, and no bill."""
    _priced_from_tiered(monkeypatch, base_url="https://gw.test/v1", api_key="configured-key")
    queued, failing = list(prompts), list(failures)

    async def acompletion(**kwargs):
        if failing:
            raise failing.pop(0)
        content = _binary(_ids(kwargs["messages"][-1]["content"]))
        usage = queued.pop(0)
        usage = usage if isinstance(usage, dict) else {"prompt_tokens": usage, "completion_tokens": 100}
        return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=content))], usage=usage,
                               _hidden_params={})

    monkeypatch.setattr(litellm, "acompletion", acompletion)


def _cost(record: dict) -> dict:
    return {key: record[key] for key in Cost.KEYS if key in record}


@pytest.mark.asyncio
@pytest.mark.parametrize("prompt, rates", [(300_000, (4.0, 12.0)), (200_000, (2.0, 8.0))], ids=["past", "below"])
async def test_a_direct_judge_call_is_charged_the_rates_of_the_tier_it_reached_as_its_grade_records_it(
        monkeypatch, prompt, rates):
    _long_judge(monkeypatch, [prompt])
    context = _context()

    await _step(default_model=LONG).execute(context)

    [call] = context.metadata["grades"]["verify"]["judge_calls"]
    [entry] = context.metadata["step_usage"]["verify"]
    assert _cost(entry) == _cost(call)
    assert (entry["cost_status"], entry["cost_source"], entry["model"]) == ("priced", "catalog@7", LONG)
    assert entry["cost_usd"] == pytest.approx((prompt * rates[0] + 100 * rates[1]) / 1_000_000)
    assert (entry["unit_prices"]["input"], entry["unit_prices"]["output"]) == rates and "cost_assumed" not in entry


@pytest.mark.asyncio
async def test_direct_judge_calls_either_side_of_the_tier_are_each_charged_their_own_rates(monkeypatch):
    _long_judge(monkeypatch, [300_000, 100_000])
    context = _context()

    await _step(default_model=LONG, judge_batch_size=1).execute(context)

    calls = context.metadata["grades"]["verify"]["judge_calls"]
    [entry] = context.metadata["step_usage"]["verify"]
    assert len(calls) == 2
    assert entry["cost_usd"] == pytest.approx(sum(call["cost_usd"] for call in calls)) == pytest.approx(1.2012 + 0.2008)
    assert (entry["turns"], entry["input_tokens"], entry["uncached_input_tokens"]) == (2, 400_000, 400_000)
    assert "unit_prices" not in entry and "cost_assumed" not in entry


@pytest.mark.asyncio
async def test_a_direct_call_cut_off_before_one_past_the_tier_answered_leaves_that_calls_cost_a_lower_bound(
        monkeypatch):
    _long_judge(monkeypatch, [300_000], failures=(_timeout(),))
    context = _context()

    await _step(default_model=LONG).execute(context)

    calls = context.metadata["grades"]["verify"]["judge_calls"]
    [entry] = context.metadata["step_usage"]["verify"]
    assert [call["outcome"] for call in calls] == ["cut_off", "answered"]
    assert (entry["turns"], entry["partial"], entry["cost_status"]) == (2, True, "priced")
    assert entry["cost_usd"] == pytest.approx(calls[1]["cost_usd"]) == pytest.approx(1.2012)


@pytest.mark.asyncio
async def test_a_direct_call_whose_usage_cant_be_priced_beside_one_that_can_leaves_the_entry_a_lower_bound(
        monkeypatch):
    _long_judge(monkeypatch, [300_000, {"prompt_tokens": 100_000}])
    context = _context()

    await _step(default_model=LONG, judge_batch_size=1).execute(context)

    calls = context.metadata["grades"]["verify"]["judge_calls"]
    [entry] = context.metadata["step_usage"]["verify"]
    assert [call["cost_status"] for call in calls] == ["priced", "unpriced"]
    assert (entry["turns"], entry["input_tokens"], entry["partial"], entry["cost_status"]) == (
        2, 400_000, True, "priced")
    assert entry["cost_usd"] == pytest.approx(calls[0]["cost_usd"]) == pytest.approx(1.2012)


def test_a_billed_direct_call_past_the_tier_is_charged_its_bill(monkeypatch):
    _priced_from_tiered(monkeypatch)
    context = TaskStepContext()

    RubricsVerifierTaskStep._record_direct_call(StepUsage(context, "verify"), {
        "response": "", "usage": {"prompt_tokens": 300_000, "completion_tokens": 100}, "model": LONG,
        "endpoint_host": None, "reported_cost_usd": 0.5}, model=LONG)

    [entry] = context.metadata["step_usage"]["verify"]
    assert (entry["cost_status"], entry["cost_source"], entry["cost_usd"], entry["reported_cost_usd"]) == (
        "reported", "provider", 0.5, 0.5)


@pytest.mark.asyncio
async def test_an_agent_judges_turn_past_the_tier_keeps_the_base_rates_marked_as_maybe_low(monkeypatch):
    answer = json.dumps({"results": [{"id": "c1", "score": 1.0, "justification": "asked first"}]})
    verifier = _agent_judge(monkeypatch, "completed", answer, {"input_tokens": 300_000, "output_tokens": 100,
                                                               "input_includes_cache": True})
    _priced_from_tiered(monkeypatch)
    context = TaskStepContext()

    await _judge_once(verifier, context, model=LONG)

    [entry] = context.metadata["step_usage"]["verify"]
    assert (entry["model"], entry["cost_usd"], entry["unit_prices"]["input"]) == (LONG, pytest.approx(0.6008), 2.0)
    assert entry["cost_assumed"] == ["below_context_tier"]
