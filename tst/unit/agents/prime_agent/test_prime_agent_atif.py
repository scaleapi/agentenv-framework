"""Prime Agent's ATIF adapter on records shaped as the pinned CLI writes them (``records``) and the bridge feeds them:
the session logs' records as the ``session`` aux file, the relay's ``agentenv.model_call`` records as ``calls``, the
turn's model and level as ``turn`` and each resume as ``attempt``. Each case runs through the protocol's adapter kit,
so the live rule holds after every record and the document validates as a producer's; the scenarios under
``tst/data/prime_agent_atif`` cover whole turns."""
from __future__ import annotations

import pytest
from agentenv_protocol.atif import Fed, RecordedTask, TurnContext, check_adapter, profile_of, strip_profile

from tst.unit.agents.prime_agent import records as r
from tst.unit.agents.prime_agent.agent import prime_agent_atif, prime_bridge
from tst.util.atif_recorded import agent_steps, assert_every_call_has_its_result

PrimeAgentAtif = prime_agent_atif.PrimeAgentAtif
I4 = r.MODEL
ROOT = "019b2a10-0c1e-7a40-9d1b-5e6f7a8b9c01"
CHILD = "019b2a20-2e3f-7c61-9f3d-7a8b9c0d1e03"
T0 = r.START


class Task:
    """One task's records in the order the bridge feeds them."""

    def __init__(self, prompt: str = "go", *, level: str | None = "high", model: str = I4):
        self.prompt = prompt
        self.records = [Fed({"type": "agentenv.turn", "model": model, "effort": level, "session_id": None},
                            aux="turn")]

    def log(self, *entries: dict, session: str = ROOT, parent: str | None = None) -> Task:
        self.records += [Fed({"type": "prime.session", "session": session, "parent": parent, "entry": entry},
                             aux="session") for entry in entries]
        return self

    def opened(self, *, level: str = "high") -> Task:
        return self.log(r.header(ROOT, T0), r.entry("model_change", T0, provider="agentenv", modelId=I4),
                        r.entry("thinking_level_change", T0, thinkingLevel=level), r.message(r.user(self.prompt, T0)))

    def call(self, prompt: int | None = None, output: int = 0, *, at: int = T0, status: int = 200,
             cost: float | None = None) -> Task:
        record = {"prime": {"reasoning_effort": "high"}, "type": "agentenv.model_call", "via": "relay", "model": I4,
                  "status": status, "outcome": "refused" if status >= 400 else "answered",
                  "started": r.stamp(at), "timestamp": r.stamp(at + 500)}
        if status < 400:
            record["usage"] = {"input_tokens": prompt, "output_tokens": output, "total_tokens": prompt + output,
                               "cache_read_tokens": 0, "input_includes_cache": True}
        if cost is not None:
            record["cost_usd"] = cost
        self.records.append(Fed(record, aux="calls"))
        return self

    def attempt(self, number: int) -> Task:
        self.records.append(Fed({"type": "agentenv.attempt", "attempt": number}, aux="attempt"))
        return self


def run(*tasks: Task, states: list[str] | None = None, finals: list[str] | None = None):
    states = states or ["completed"] * len(tasks)
    finals = finals or ["done"] * len(tasks)
    kit = check_adapter(PrimeAgentAtif, [
        RecordedTask(context=TurnContext(index=index, context_id="ctx", task_id=f"t{index}", message_id=f"m{index}",
                                         inbound=[task.prompt], agent_name="Prime Agent", agent_version="1.0.0",
                                         agent_model=I4, started_at=r.stamp(T0 - 1000 + index * 60_000)),
                     records=task.records, state=state, final=[final])
        for index, (task, state, final) in enumerate(zip(tasks, states, finals))])
    kit.raise_for_errors()
    return kit.document


def used(prompt: int, output: int) -> dict:
    return r.usage(prompt, output)


def test_a_call_a_session_log_holds_is_one_step_with_its_reasoning_text_calls_and_results():
    asked = r.assistant(r.thinking("Run it.", "reasoning_content"), r.text("Running."), r.tool_call("call_0", "x"),
                        at=T0 + 100, used=used(1000, 20))
    task = Task().opened().call(1000, 20).log(r.message(asked), r.message(r.result("call_0", r.text("ok"),
                                                                                    at=T0 + 900)))

    (step,) = agent_steps(run(task, finals=["Running."]))

    assert step["model_name"] == I4 and step["reasoning_effort"] == "high" and step["message"] == "Running."
    assert step["reasoning_content"] == "Run it."
    assert [call["function_name"] for call in step["tool_calls"]] == ["python_repl"]
    assert step["observation"]["results"][0]["content"] == "ok"
    assert step["metrics"]["prompt_tokens"] == 1000 and step["metrics"]["completion_tokens"] == 20


def test_a_call_no_session_log_holds_gets_a_step_of_its_own_with_its_price():
    """A subagent kept in memory, as one under a parent with no session file is, logs nothing the bridge reads."""
    answer = r.assistant(r.text("done"), at=T0 + 100, used=used(1000, 20))
    task = Task().opened().call(1000, 20).call(3000, 40, at=T0 + 200, cost=0.000316).log(r.message(answer))

    steps = [step for step in agent_steps(run(task)) if step.get("llm_call_count") != 0]

    assert len(steps) == 2
    extra = steps[-1]
    assert extra["model_name"] == I4 and extra["timestamp"] == r.stamp(T0 + 700)
    assert (extra["metrics"]["prompt_tokens"], extra["metrics"]["completion_tokens"]) == (3000, 40)
    assert extra["metrics"]["cost_usd"] == pytest.approx(0.000316)
    assert extra["metrics"]["extra"]["agentenv"]["cost_source"] == "harness"


def test_a_refused_call_is_a_step_with_no_model_call_holding_its_error():
    refused = r.assistant(at=T0 + 100, stop="error", error="502 upstream connect error")
    task = Task().opened().call(status=502).log(r.message(refused))

    (step, closing) = agent_steps(run(task, states=["failed"], finals=["502 upstream connect error"]))

    assert step["llm_call_count"] == 0 and profile_of(step)["error"]["message"] == "502 upstream connect error"
    assert profile_of(closing)["state"] == "failed"


def test_a_response_cut_off_after_it_streamed_is_a_model_call_with_its_error_and_no_calls():
    cut = r.assistant(r.text("Partial"), r.tool_call("call_0", "x"), at=T0 + 100, stop="error",
                      error="stream ended unexpectedly")
    task = Task().opened().call(1000, 3).log(r.message(cut))

    step = agent_steps(run(task, states=["failed"], finals=["stream ended unexpectedly"]))[0]

    assert step.get("llm_call_count") != 0 and step["message"] == "Partial" and not step.get("tool_calls")
    assert profile_of(step)["error"]["message"] == "stream ended unexpectedly"


def test_the_prompt_a_turn_is_resumed_with_is_a_system_step_after_its_attempt():
    refused = r.assistant(at=T0 + 100, stop="error", error="503 Service Unavailable")
    answer = r.assistant(r.text("done"), at=T0 + 20_000, used=used(1000, 2))
    task = Task().opened().call(status=503).log(r.message(refused)).attempt(2)
    task.log(r.message(r.user(prime_bridge._RESUME_PROMPT, T0 + 19_000))).call(1000, 2).log(r.message(answer))

    document = run(task)

    system = [step for step in document["steps"] if step["source"] == "system"]
    assert [step["message"] for step in system] == [prime_bridge._RESUME_PROMPT]
    assert profile_of(system[0])["attempt"] == 2
    assert [step.get("llm_call_count") for step in agent_steps(document)] == [0, 1]


def test_an_ids_the_endpoint_gave_again_are_numbered_and_each_result_answers_its_own_call():
    """vLLM numbers each response's calls from zero (``functions.python_repl:0``)."""
    first = r.assistant(r.tool_call("functions.python_repl:0", "a"), at=T0 + 100, used=used(1000, 5))
    second = r.assistant(r.tool_call("functions.python_repl:0", "b"), at=T0 + 2000, used=used(1100, 5))
    answer = r.assistant(r.text("done"), at=T0 + 4000, used=used(1200, 1))
    task = Task().opened().call(1000, 5).log(r.message(first))
    task.log(r.message(r.result("functions.python_repl:0", r.text("A"), at=T0 + 1000))).call(1100, 5)
    task.log(r.message(second), r.message(r.result("functions.python_repl:0", r.text("B"), at=T0 + 3000)))
    task.call(1200, 1).log(r.message(answer))

    document = run(task)

    ids = [call["tool_call_id"] for step in agent_steps(document) for call in step.get("tool_calls") or ()]
    assert ids == ["functions.python_repl:0", "functions.python_repl:0#2"]
    results = [(result["source_call_id"], result["content"]) for step in agent_steps(document)
               for result in (step.get("observation") or {}).get("results") or ()]
    assert results == [("functions.python_repl:0", "A"), ("functions.python_repl:0#2", "B")]
    assert_every_call_has_its_result(document)


def _subagent(*, answered_first: bool) -> Task:
    """A cell that spawns a subagent; its log is read before the cell's result, or after it when the cell moved to the
    background and answered first."""
    spawn = r.assistant(r.tool_call("call_0", "await rlm.spawn('count')"), at=T0 + 100, used=used(1000, 10))
    child_answer = r.assistant(r.text("19"), at=T0 + 1300, used=used(800, 2))
    spawned = r.result("call_0", r.text("started" if answered_first else "19"), at=T0 + 2000)
    answer = r.assistant(r.text("19"), at=T0 + 3000, used=used(1100, 2))
    child_log = [r.header(CHILD, T0 + 1200, parent="/p.jsonl", depth=1), r.entry("session_info", T0 + 1200,
                                                                                  name="counter"),
                 r.entry("thinking_level_change", T0 + 1200, thinkingLevel="medium"),
                 r.message(r.user("count", T0 + 1200)), r.message(child_answer)]
    task = Task().opened().call(1000, 10).log(r.message(spawn)).call(800, 2)
    if answered_first:
        task.log(r.message(spawned)).log(*child_log, session=CHILD, parent=ROOT)
    else:
        task.log(*child_log, session=CHILD, parent=ROOT).log(r.message(spawned))
    return task.call(1100, 2).log(r.message(answer))


def test_a_subagent_hangs_off_the_cell_that_spawned_it_at_its_own_level():
    document = run(_subagent(answered_first=False), finals=["19"])

    (child,) = document["subagent_trajectories"]
    spawning = agent_steps(document)[0]
    assert spawning["observation"]["results"][0]["subagent_trajectory_ref"][0]["trajectory_id"] == CHILD
    assert child["agent"]["name"] == "counter"
    assert [step["reasoning_effort"] for step in agent_steps(child)] == ["medium"]
    assert len(agent_steps(document)) == 2


def test_a_subagent_whose_cell_answered_first_has_its_steps_in_its_parents_trajectory():
    document = run(_subagent(answered_first=True), finals=["19"])

    assert not document.get("subagent_trajectories")
    assert [step["message"] for step in agent_steps(document)] == ["", "19", "19"]


def test_a_compaction_is_its_summary_calls_step_with_its_usage():
    summary = r.entry("compaction", T0 + 500, summary="So far: ran it.", firstKeptEntryId="x", tokensBefore=90_000,
                      usage=used(90_000, 300))
    task = Task().opened().call(90_000, 300).log(summary)

    (step,) = agent_steps(run(task, finals=["So far: ran it."]))

    assert step["message"] == "So far: ran it." and step["metrics"]["prompt_tokens"] == 90_000
    assert profile_of(step)["compaction"]["trigger"] == "auto"


def test_a_hooks_compaction_without_usage_made_no_model_call():
    summary = r.entry("compaction", T0 + 500, summary="Kept.", firstKeptEntryId="x", tokensBefore=10, fromHook=True)

    (step,) = agent_steps(run(Task().opened().log(summary), finals=["Kept."]))

    assert step["llm_call_count"] == 0


@pytest.mark.parametrize("level, effort", [("max", "max"), ("off", None), (None, "high")])
def test_the_roots_steps_carry_the_level_the_turn_runs_at(level, effort):
    answer = r.assistant(r.text("done"), at=T0 + 100, used=used(1000, 2))
    task = Task(level=level).opened(level="high").call(1000, 2).log(r.message(answer))

    (step,) = agent_steps(run(task))

    assert step.get("reasoning_effort") == effort


def test_a_notice_the_cli_put_in_the_conversation_is_a_system_step():
    notice = r.entry("custom_message", T0 + 50, customType="notice", content="Context is getting long.", display=True)
    answer = r.assistant(r.text("done"), at=T0 + 100, used=used(1000, 2))

    document = run(Task().opened().log(notice).call(1000, 2).log(r.message(answer)))

    assert [step["message"] for step in document["steps"] if step["source"] == "system"] == ["Context is getting long."]


def test_a_custom_message_the_cli_keeps_from_the_model_is_no_step():
    outcome = r.entry("custom_message", T0 + 50, customType="provider_retry_outcome", content="Retried once.",
                      display=True)
    answer = r.assistant(r.text("done"), at=T0 + 100, used=used(1000, 2))

    document = run(Task().opened().log(outcome).call(1000, 2).log(r.message(answer)))

    assert not [step for step in document["steps"] if step["source"] == "system"]


def test_a_document_converts_back_to_the_clis_events():
    asked = r.assistant(r.thinking("Run it."), r.tool_call("call_0", "x"), at=T0 + 100, used=used(1000, 20))
    answer = r.assistant(r.text("done"), at=T0 + 2000, used=used(1100, 2))
    task = Task().opened().call(1000, 20).log(r.message(asked), r.message(r.result("call_0", r.text("ok"))))
    document = run(task.call(1100, 2).log(r.message(answer)))

    log = PrimeAgentAtif.from_atif(strip_profile(document)).log

    assert [event["type"] for event in log] == ["agent_start", "message_end", "message_end", "message_end",
                                                "message_end", "agent_end"]
    roles = [event["message"]["role"] for event in log if event["type"] == "message_end"]
    assert roles == ["user", "assistant", "toolResult", "assistant"]
    assert log[2]["message"]["content"][0] == {"type": "thinking", "thinking": "Run it."}
    assert log[2]["message"]["usage"]["input"] == 1000 and log[2]["message"]["stopReason"] == "toolUse"
