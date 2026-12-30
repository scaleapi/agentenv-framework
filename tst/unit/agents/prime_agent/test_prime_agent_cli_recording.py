"""Prime Agent 0.10.10's own output for one turn of INTELLECT-4 at ``--thinking max``, recorded outside the image
(``tst/data/prime_agent_atif/cli/python-bash``): the ``--mode json`` events it printed and the session log it wrote,
one ``python_repl`` cell that runs ``bash`` from Python. The provider, model and cwd are swapped for the image's
(``agentenv``, ``PrimeIntellect/INTELLECT-4``, ``/app``); nothing else differs from what the CLI wrote. The bridge
parses the events and tails the log as it does live, and the adapter turns what it tailed into the turn's steps. The
run went through no relay of the bridge's, so no step comes from one."""
from __future__ import annotations

import json
import shutil
from pathlib import Path

import pytest
from agentenv_protocol.atif import Fed, RecordedTask, TurnContext, check_adapter, profile_of

from tst.unit.agents.prime_agent.agent import prime_agent_atif, prime_bridge
from tst.util.atif_recorded import agent_steps, assert_every_call_has_its_result

RECORDED = Path(__file__).resolve().parents[4] / "tst" / "data" / "prime_agent_atif" / "cli" / "python-bash"
SESSION = "01a28f16-806c-7582-8477-ceab74a289cb"
I4 = "PrimeIntellect/INTELLECT-4"
PROMPT = ("Use Python to compute the sum of the squares of 1..100, and use bash to print the kernel name (uname -s). "
          "Report both values in one line.")
ANSWER = "**338350 Linux**"


def _lines(name: str) -> list[str]:
    return (RECORDED / name).read_text().splitlines()


@pytest.fixture
def turn(monkeypatch, tmp_path):
    """The recorded turn as the bridge reads it: the events parsed and fed as they printed, then every record the
    session log gained, the log in the context's ``sessions`` folder where ``--session-dir`` puts it."""
    monkeypatch.setattr(prime_bridge, "CONTEXTS_ROOT", str(tmp_path))
    feed = prime_bridge.SessionFeed("ctx")
    fed: list[Fed] = [Fed({"type": "agentenv.turn", "model": I4, "effort": "max", "session_id": None}, aux="turn")]
    parser = prime_bridge.EventParser(lambda event: fed.append(Fed(event)), on_session=feed.root)
    log = prime_bridge.agent_dir("ctx") / "sessions" / f"{SESSION}.jsonl"
    log.parent.mkdir(parents=True)
    shutil.copy(RECORDED / "session.jsonl", log)
    for line in _lines("events.jsonl"):
        parser.on_line(line)
    tailed = feed.read(final=True)
    fed += [Fed(record, aux=name) for name, record in tailed]
    return parser, tailed, fed


def _document(fed: list[Fed]) -> dict:
    kit = check_adapter(prime_agent_atif.PrimeAgentAtif, [RecordedTask(
        context=TurnContext(index=0, context_id="ctx", task_id="t0", message_id="m0", inbound=[PROMPT],
                            agent_name="Prime Agent", agent_version="1.0.0", agent_model=I4,
                            started_at="2026-12-19T16:15:46.000Z"),
        records=fed, state="completed", final=[ANSWER])])
    kit.raise_for_errors()
    return kit.document


def test_the_events_answer_with_the_last_response_and_count_the_cell(turn):
    parser, _, _ = turn

    result = parser.result(b"", 0)

    assert (result.response, result.error, result.session_id) == (ANSWER, None, SESSION)
    assert (result.tool_call_count, result.responses) == (1, 2)
    kept = [line for line in _lines("events.jsonl") if json.loads(line)["type"] not in prime_bridge._STREAMING_EVENTS]
    assert not parser.tools_running() and len(result.trajectory) == len(kept) < len(_lines("events.jsonl"))
    assert {event["type"] for event in result.trajectory}.isdisjoint({"message_update", "tool_execution_update"})


def test_every_entry_the_session_log_holds_is_fed_once(turn):
    _, tailed, _ = turn

    assert [record["entry"] for _, record in tailed] == [json.loads(line) for line in _lines("session.jsonl")]
    assert {(record["session"], record["parent"]) for _, record in tailed} == {(SESSION, None)}


def test_the_recorded_turn_is_a_step_per_model_call_with_its_reasoning_cell_result_and_usage(turn):
    document = _document(turn[2])
    asked, answered = agent_steps(document)

    assert {step["model_name"] for step in (asked, answered)} == {I4}
    assert {step["reasoning_effort"] for step in (asked, answered)} == {"max"}
    assert asked["reasoning_content"].startswith("The user wants me to:")
    # The CLI's thinkingSignature "reasoning" names the field the text came in, not a signature to keep.
    assert "reasoning" not in profile_of(asked)
    assert asked["message"].startswith("I'll compute the sum of squares in Python")
    (call,) = asked["tool_calls"]
    assert call["function_name"] == "python_repl" and call["tool_call_id"] == "chatcmpl-tool-8e1d981920fc1ae0"
    assert call["arguments"]["code"].startswith('handle = bash("uname -s")')
    assert asked["observation"]["results"][0]["content"] == "python total: 338350\nbash output: 'Linux' exit: 0\n"
    assert (asked["metrics"]["prompt_tokens"], asked["metrics"]["completion_tokens"]) == (11502, 431)
    assert answered["message"] == ANSWER and not answered.get("tool_calls")
    assert (answered["metrics"]["prompt_tokens"], answered["metrics"]["completion_tokens"]) == (11962, 36)
    assert asked["timestamp"] == "2026-12-19T16:15:46.316Z"
    assert_every_call_has_its_result(document)


def test_the_harness_digest_the_model_reads_before_the_prompt_is_the_one_system_step(turn):
    """The CLI's service tier, the tool start it logs before each result and its other bookkeeping add nothing."""
    document = _document(turn[2])

    assert [step["source"] for step in document["steps"]] == ["user", "system", "agent", "agent"]
    system = next(step for step in document["steps"] if step["source"] == "system")
    assert system["message"].startswith("[harness-digest]") and system["message"].endswith("</harness_state>")
