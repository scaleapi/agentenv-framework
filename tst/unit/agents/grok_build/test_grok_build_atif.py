"""Grok Build's ATIF adapter on records shaped as Grok Build 1.0.92 prints them and the turn's relay hands them over:
the CLI's ``--output-format streaming-json`` events as natives, and the relay's ``agentenv.model_call`` records, with
the CLI session and conversation their headers name, as the ``calls`` aux file beside the turn's model, effort and
session (``turn``). Each case runs through the protocol's adapter kit, so the live rule holds after every record and
the document validates as a producer's."""
from __future__ import annotations

import re
from datetime import datetime, timezone

import pytest
from agentenv_protocol.atif import Fed, RecordedTask, TurnContext, check_adapter, strip_profile

from tst.unit.agents.grok_build.agent import AGENT_DIR, grok_build_atif

GrokBuildAtif = grok_build_atif.GrokBuildAtif
MODEL = "xai/grok-4.6"
SESSION = "5db9bff0-ccaa-43f9-9300-393cc2e395b8"
SUBAGENT = "0a7413ae-89b6-4689-aaa1-2e20cf8c49c7"
AGENT = "09dc8eba-d76e-5055-afd2-b2c10599e596"
READ = "call-3797e2ae-c498-4158-928a-7ccb3f69ef25-0"
SHELL = "call-3797e2ae-c498-4158-928a-7ccb3f69ef25-1"
START = 1_795_975_970_000
COMMANDS = {"type": "available_commands", "tools": ["run_terminal_command", "read_file", "spawn_subagent"],
            "commands": ["compact", "context"]}


def stamp(ms: int) -> str:
    return f"{datetime.fromtimestamp(ms // 1000, timezone.utc):%Y-%m-%dT%H:%M:%S}.{ms % 1000:03d}Z"


def at(call: int, start: int = START) -> str:
    """When the feed's ``call``-th relay call, from 1, started."""
    return stamp(start + call * 1010 - 1000)


class Feed:
    """One task's records in the order the bridge feeds them: the CLI's events, and each relay call's record as the
    call ends, each call started 10 ms after the last ended and taking a second, on the relay's clock."""

    def __init__(self, session: str = SESSION, start: int = START):
        self.session, self.clock, self.records = session, start, []

    def native(self, record):
        self.records.append(Fed(record))
        return self

    def turn(self, model=MODEL, effort="high", *, session=True):
        record = {"type": "agentenv.turn", "model": model, "effort": effort}
        if session:
            record["session_id"] = self.session
        self.records.append(Fed(record, aux="turn"))
        return self.native(COMMANDS).native(COMMANDS)

    def thought(self, *chunks):
        for chunk in chunks:
            self.native({"type": "thought", "data": chunk})
        return self

    def text(self, *chunks):
        for chunk in chunks:
            self.native({"type": "text", "data": chunk})
        return self

    def usage(self, uncached, output, read=0, write=0, *, reasoning=0, signature=None):
        """A response's usage line, its input uncached, as the CLI counts it."""
        line = {"type": "usage", "usage": {"input_tokens": uncached, "output_tokens": output,
                                           "cache_read_input_tokens": read, "cache_creation_input_tokens": write,
                                           "reasoning_tokens": reasoning}}
        if signature is not None:
            line["signature"] = signature
        return self.native(COMMANDS).native(line)

    def tool(self, call_id, name, kind, arguments):
        """A call the response asked for, as the CLI prints it first, then its first update."""
        self.native({"type": "tool_call", "toolCallId": call_id, "title": name, "kind": kind, "status": "pending",
                     "toolName": name, "rawInput": arguments, "content": [], "locations": []})
        return self.update(call_id, None, "")

    def update(self, call_id, status, text, raw=None, content=None):
        return self.native({"type": "tool_call_update", "toolCallId": call_id, "status": status,
                            "content": content if content is not None else [
                                {"type": "content", "content": {"type": "text", "text": text}}],
                            "rawOutput": raw, "locations": []})

    def call(self, uncached=0, output=0, read=0, write=0, *, session, conv, outcome="answered", status=200,
             model=MODEL):
        """The relay's record of a call, fed as it ends, with what its headers named: its input holds the cache."""
        started, self.clock = self.clock + 10, self.clock + 1010
        record = {"grok": {"session": session, "conv": conv, "agent": AGENT if session else None},
                  "type": "agentenv.model_call", "via": "relay", "model": model, "status": status, "outcome": outcome}
        if outcome == "answered":
            inputs = uncached + read + write
            record["usage"] = {"input_tokens": inputs, "output_tokens": output, "total_tokens": inputs + output,
                               "cache_read_tokens": read, "cache_write_tokens": write, "input_includes_cache": True}
        record["started"], record["timestamp"] = stamp(started), stamp(self.clock)
        self.records.append(Fed(record, aux="calls"))
        return self

    def root(self, uncached=0, output=0, read=0, write=0, **options):
        """A call of the turn's session's root loop."""
        return self.call(uncached, output, read, write, session=self.session, conv=self.session, **options)

    def refused(self, status=503):
        return self.root(outcome="refused", status=status)

    def title(self, uncached=0, output=0, read=0, **options):
        """A session title's call, which names no session and no conversation."""
        return self.call(uncached, output, read, session=None, conv=None, **options)

    def subagent(self, uncached=0, output=0, read=0, **options):
        return self.call(uncached, output, read, session=SUBAGENT, conv=SUBAGENT, **options)

    def end(self):
        return self.native({"type": "end", "stopReason": "end_turn", "sessionId": self.session, "requestId": "req",
                            "cwd": "/app", "num_turns": 1})

    def error(self, message):
        return self.native({"type": "error", "message": message})


def context(index=0):
    return TurnContext(index=index, context_id="ctx", task_id=f"t{index}", message_id=f"m{index}", inbound=["do it"],
                       agent_name="Grok Build", agent_version="1.0.0", started_at=f"2026-11-28T06:00:0{index}Z")


def run(*feeds, finals=None, state="completed", expected=None):
    finals = finals or [None] * len(feeds)
    kit = check_adapter(GrokBuildAtif, [RecordedTask(context=context(index), records=feed.records, state=state,
                                                     final=None if final is None else [final])
                                        for index, (feed, final) in enumerate(zip(feeds, finals))],
                        expected=expected)
    kit.raise_for_errors()
    assert not kit.findings, kit.findings
    return kit


def agent_steps(document):
    return [step for step in document["steps"] if step["source"] == "agent"]


def profile(step):
    return step.get("extra", {}).get("agentenv", {})


def coding():
    """A first turn shaped as the recorded one: a read and a shell call, the session's title call ending meanwhile,
    then the answer."""
    feed = Feed().turn().thought("I will read notes.txt", " and run the shell command.")
    feed.usage(11884, 66, 1536, reasoning=19, signature="A7Xd+jCO")
    feed.tool(READ, "read_file", "read", {"target_file": "notes.txt"})
    feed.tool(SHELL, "run_terminal_command", "execute", {"command": "echo hello-from-shell", "description": "Echo"})
    feed.update(SHELL, "in_progress", "", {"type": "Bash", "exit_code": 0, "output_for_prompt": ""})
    feed.update(READ, "completed", "1→notes: the answer is 4711\n", {"type": "ReadFile"})
    feed.update(SHELL, "completed", "hello-from-shell\n",
                {"type": "Bash", "exit_code": 0, "output_for_prompt": "exit: 0\nhello-from-shell\n"})
    feed.root(11884, 66, 1536).text("The answer", " is **4711**.").title(108, 318, 1408)
    return feed.usage(211, 86, 13312, reasoning=60, signature="Bmq+0Oi5").root(211, 86, 13312).end()


ANSWER = "The answer is **4711**."
CODING = {
    "schema_version": "ATIF-v1.8",
    "session_id": "ctx",
    "agent": {"name": "Grok Build", "version": "1.0.0"},
    "steps": [
        {"step_id": 1, "timestamp": "2026-11-28T06:00:00Z", "source": "user", "message": "do it",
         "extra": {"agentenv": {"context_id": "ctx", "task_id": "t0", "message_id": "m0", "turn": 0}}},
        {"step_id": 2, "timestamp": at(1), "source": "agent", "model_name": MODEL, "reasoning_effort": "high",
         "message": "", "reasoning_content": "I will read notes.txt and run the shell command.",
         "tool_calls": [
             {"tool_call_id": READ, "function_name": "read_file", "arguments": {"target_file": "notes.txt"}},
             {"tool_call_id": SHELL, "function_name": "run_terminal_command",
              "arguments": {"command": "echo hello-from-shell", "description": "Echo"}}],
         "observation": {"results": [
             {"source_call_id": READ, "content": "1→notes: the answer is 4711\n"},
             {"source_call_id": SHELL, "content": "hello-from-shell\n", "extra": {"agentenv": {"exit_code": 0}}}]},
         "metrics": {"prompt_tokens": 13420, "cached_tokens": 1536, "completion_tokens": 66,
                     "extra": {"agentenv": {"cache_write_tokens": 0}}},
         "llm_call_count": 1, "extra": {"agentenv": {"reasoning": [{"chars": 48, "visibility": "summary"}]}}},
        {"step_id": 3, "timestamp": at(2), "source": "agent", "model_name": MODEL, "message": "",
         "metrics": {"prompt_tokens": 1516, "cached_tokens": 1408, "completion_tokens": 318,
                     "extra": {"agentenv": {"cache_write_tokens": 0}}},
         "llm_call_count": 1},
        {"step_id": 4, "timestamp": at(3), "source": "agent", "model_name": MODEL, "reasoning_effort": "high",
         "message": ANSWER,
         "metrics": {"prompt_tokens": 13523, "cached_tokens": 13312, "completion_tokens": 86,
                     "extra": {"agentenv": {"cache_write_tokens": 0}}},
         "llm_call_count": 1,
         "extra": {"agentenv": {"state": "completed",
                                "reasoning": [{"chars": 0, "visibility": "redacted", "data": "Bmq+0Oi5"}]}}},
    ],
    "final_metrics": {"total_prompt_tokens": 28459, "total_completion_tokens": 470, "total_cached_tokens": 16256,
                      "total_steps": 4, "extra": {"agentenv": {"total_cache_write_tokens": 0}}},
    "extra": {"agentenv": {"version": "1.2", "native_format": "grok-streaming-json/1",
                           "adapter": {"name": "grok-streaming-json-atif", "version": "0.1.0"}}},
}


def test_a_turn_with_tool_calls_is_its_responses_each_with_its_calls_model_time_usage_and_results():
    kit = run(coding(), finals=[ANSWER], expected=CODING)

    assert [event["type"] for event in GrokBuildAtif.from_atif(strip_profile(kit.document)).log] == [
        "thought", "usage", "tool_call", "tool_call_update", "tool_call", "tool_call_update", "usage", "text", "usage",
        "end"]


def test_a_text_only_turn_is_one_step_and_the_answer_the_sdk_adds_nothing_to():
    feed = Feed().turn().thought("Just", " ok.").text("o", "k").usage(13387, 14, reasoning=13).root(13387, 14).end()
    (step,) = agent_steps(run(feed, finals=["ok"]).document)

    assert (step["message"], step["reasoning_content"], step["model_name"], step["timestamp"]) == (
        "ok", "Just ok.", MODEL, at(1))
    assert step["metrics"]["prompt_tokens"] == 13387 and step["metrics"]["completion_tokens"] == 14
    assert profile(step)["reasoning"] == [{"chars": 8, "visibility": "summary"}]
    assert profile(step)["state"] == "completed"


def two_responses(where):
    """A shell call, then the answer, the relay handing over the first response's call ``where``."""
    feed = Feed().turn().thought("Running it.")
    if where == "before its usage line":
        feed.root(100, 10, 50)
    feed.usage(100, 10, 50)
    if where == "after its usage line":
        feed.root(100, 10, 50)
    feed.tool(SHELL, "run_terminal_command", "execute", {"command": "echo four"})
    feed.update(SHELL, "completed", "four\n", {"type": "Bash", "exit_code": 0})
    if where == "after its calls":
        feed.root(100, 10, 50)
    feed.text("fo")
    if where == "after the next response began":
        feed.root(100, 10, 50)
    feed.text("ur").usage(30, 2, 150)
    if where != "after the end":
        return feed.root(30, 2, 150).end()
    return feed.end().root(100, 10, 50).root(30, 2, 150)


PLACES = ["before its usage line", "after its usage line", "after its calls", "after the next response began",
          "after the end"]


@pytest.mark.parametrize("where", PLACES)
def test_a_response_waits_for_its_call_wherever_the_relay_hands_it_over(where):
    document = run(two_responses(where), finals=["four"]).document
    ran, answered = agent_steps(document)

    assert document == run(two_responses(PLACES[0]), finals=["four"]).document
    assert (ran["timestamp"], ran["metrics"]["prompt_tokens"], ran["observation"]["results"][0]["content"]) == (
        at(1), 150, "four\n")
    assert (answered["timestamp"], answered["message"], answered["metrics"]["prompt_tokens"]) == (at(2), "four", 180)


def test_a_refused_root_call_is_an_error_step_before_the_response_its_retry_made():
    feed = Feed().turn().usage(100, 10).root(100, 10).tool(SHELL, "run_terminal_command", "execute", {"command": "ls"})
    feed.update(SHELL, "completed", "a\n", {"type": "Bash", "exit_code": 0}).refused(503).refused(429)
    feed.text("done").usage(120, 3).root(120, 3).end()
    ran, busy, slow, answered = agent_steps(run(feed, finals=["done"]).document)

    assert ran["tool_calls"][0]["tool_call_id"] == SHELL and answered["message"] == "done"
    assert [(step["llm_call_count"], step["model_name"], step["timestamp"], "metrics" in step, profile(step)["error"])
            for step in (busy, slow)] == [
        (0, MODEL, at(2), False, {"kind": "infra_error", "message": "the endpoint refused the call (HTTP 503)",
                                  "code": "503"}),
        (0, MODEL, at(3), False, {"kind": "infra_error", "message": "the endpoint refused the call (HTTP 429)",
                                  "code": "429"})]
    assert (answered["timestamp"], answered["metrics"]["prompt_tokens"]) == (at(4), 120)


def test_title_and_subagent_calls_are_steps_of_their_own_between_the_responses_they_ended_between():
    feed = Feed().turn().thought("Delegating.").usage(500, 20).root(500, 20)
    feed.tool("call-spawn-0", "spawn_subagent", "other", {"prompt": "count the files"})
    feed.title(100, 30).subagent(300, 10).subagent(320, 12, model="xai/grok-4.5")
    feed.update("call-spawn-0", "completed", "it counted 3 files")
    feed.text("three").usage(600, 5).root(600, 5).end().title(700, 40, 512)
    spawned, title, counted, recounted, retitled, answered = agent_steps(run(feed, finals=["three"]).document)

    assert (spawned["timestamp"], spawned["observation"]["results"][0]["content"]) == (at(1), "it counted 3 files")
    assert [(step["model_name"], step["message"], step["llm_call_count"], step["metrics"]["prompt_tokens"],
             step["timestamp"], "reasoning_effort" in step) for step in (title, counted, recounted, retitled)] == [
        (MODEL, "", 1, 100, at(2), False), (MODEL, "", 1, 300, at(3), False),
        ("xai/grok-4.5", "", 1, 320, at(4), False), (MODEL, "", 1, 1212, at(6), False)]
    assert (answered["message"], answered["timestamp"], profile(answered)["state"]) == ("three", at(5), "completed")


def test_an_error_is_the_error_of_the_root_call_the_endpoint_refused_last():
    feed = Feed().turn().usage(100, 10).root(100, 10).tool(SHELL, "run_terminal_command", "execute", {"command": "ls"})
    feed.update(SHELL, "completed", "a\n").refused(502).refused(502)
    feed.error('Internal error: {"message":"upstream failed","http_status":502}')
    ran, first, last = agent_steps(run(feed, state="failed").document)

    assert ran["observation"]["results"][0]["content"] == "a\n"
    assert profile(first)["error"]["message"] == "the endpoint refused the call (HTTP 502)"
    assert profile(last)["error"] == {"kind": "infra_error", "code": "502",
                                      "message": 'Internal error: {"message":"upstream failed","http_status":502}'}
    assert profile(last)["state"] == "failed"


def test_an_error_with_no_refused_call_is_a_step_of_its_own():
    feed = Feed().turn().title(10, 2).error("Couldn't set model 'grok-9'")
    title, failed = agent_steps(run(feed, state="failed").document)

    assert title["metrics"]["prompt_tokens"] == 10
    assert (failed["llm_call_count"], profile(failed)["error"]) == (
        0, {"kind": "infra_error", "message": "Couldn't set model 'grok-9'"})


def test_a_resumed_task_goes_on_in_the_same_document():
    second = Feed(start=START + 60_000).turn().thought("Recalling.").text("hello-from-shell")
    second.usage(205, 74, 13440).root(205, 74, 13440).end()
    kit = run(coding(), second, finals=[ANSWER, "hello-from-shell"])
    steps = kit.document["steps"]

    assert [step["source"] for step in steps] == ["user", "agent", "agent", "agent", "user", "agent"]
    assert [step["step_id"] for step in steps] == [1, 2, 3, 4, 5, 6]
    assert profile(steps[4])["turn"] == 1 and steps[5]["message"] == "hello-from-shell"
    assert (steps[5]["timestamp"], steps[5]["metrics"]["prompt_tokens"]) == (at(1, START + 60_000), 13645)
    assert kit.document["final_metrics"]["total_steps"] == 6


def test_a_turn_whose_session_comes_only_with_its_end_is_joined_then():
    feed = Feed().turn(session=False).title(10, 2).text("ok").usage(13387, 14).root(13387, 14).end()
    title, answered = agent_steps(run(feed, finals=["ok"]).document)

    assert (title["metrics"]["prompt_tokens"], answered["metrics"]["prompt_tokens"]) == (10, 13387)
    assert answered["timestamp"] == at(2)


def test_a_response_no_call_joins_keeps_its_own_counts_and_the_time_the_bridge_read_it():
    feed = Feed().turn()
    for record in ({"type": "text", "data": "  ok\n"}, {"type": "usage", "usage": {
            "input_tokens": 90, "output_tokens": 4, "cache_read_input_tokens": 10, "cache_creation_input_tokens": 5,
            "reasoning_tokens": 0}}):
        feed.native({**record, "timestamp": "2026-11-29T10:37:27.123+00:00"})
    (step,) = agent_steps(run(feed.end(), finals=["ok"]).document)

    assert (step["message"], step["timestamp"], step["model_name"]) == ("ok", "2026-11-29T10:37:27.123Z", MODEL)
    assert step["metrics"] == {"prompt_tokens": 105, "cached_tokens": 10, "completion_tokens": 4,
                               "extra": {"agentenv": {"cache_write_tokens": 5}}}


def test_a_compaction_is_the_step_of_the_last_call_made_while_it_ran():
    feed = Feed().turn().usage(400_000, 10).root(400_000, 10)
    feed.tool(SHELL, "run_terminal_command", "execute", {"command": "cat big"})
    feed.update(SHELL, "completed", "x" * 10).native({"type": "auto_compact_started", "percentage": 81})
    feed.call(390_000, 900, session=SESSION, conv=None).native({"type": "auto_compact_completed"})
    feed.text("summarised").usage(2_000, 3).root(2_000, 3).end()
    ran, summary, answered = agent_steps(run(feed, finals=["summarised"]).document)

    assert (summary["metrics"]["prompt_tokens"], summary["timestamp"]) == (390_000, at(2))
    assert profile(summary)["compaction"] == {"written_by": "assistant", "trigger": "auto"}
    assert (ran["timestamp"], answered["timestamp"]) == (at(1), at(3))


def test_a_failed_compaction_is_an_error_after_the_calls_it_made():
    feed = Feed().turn().usage(400_000, 10).root(400_000, 10).native({"type": "auto_compact_started", "percentage": 95})
    feed.call(390_000, 0, session=SESSION, conv=None, outcome="refused", status=400)
    feed.native({"type": "auto_compact_failed", "error": "context too long"}).text("stuck").usage(400_100, 2)
    feed.root(400_100, 2).end()
    first, refused, failed, answered = agent_steps(run(feed, finals=["stuck"]).document)

    assert profile(refused)["error"]["code"] == "400" and "compaction" not in profile(refused)
    assert (failed["llm_call_count"], profile(failed)["error"]) == (
        0, {"kind": "agent_error", "message": "the compaction failed: context too long"})
    assert answered["message"] == "stuck"


def test_a_turn_stopped_at_its_max_turns_ends_at_its_last_response():
    feed = Feed().turn().native({"type": "plan", "entries": [{"content": "list", "status": "pending"}]})
    feed.usage(100, 10).root(100, 10).tool(SHELL, "run_terminal_command", "execute", {"command": "ls"})
    feed.update(SHELL, "completed", "a\n").native({"type": "max_turns_reached"}).end()
    (ran,) = agent_steps(run(feed, state="failed").document)

    assert ran["observation"]["results"][0]["content"] == "a\n" and profile(ran)["state"] == "failed"


def test_a_resumed_attempt_writes_what_the_one_before_made_then_carries_its_number():
    feed = Feed().turn().usage(100, 10).root(100, 10).tool(SHELL, "run_terminal_command", "execute", {"command": "x"})
    feed.refused(502).error("Internal error: stream ended")
    feed.records.append(Fed({"type": "agentenv.attempt", "attempt": 2}, aux="attempt"))
    feed.native(COMMANDS).text("resumed").usage(130, 4).root(130, 4).end()
    ran, refused, answered = agent_steps(run(feed, finals=["resumed"]).document)

    assert ran["observation"]["results"][0]["extra"]["agentenv"]["status"] == "canceled"
    assert profile(refused)["error"]["message"] == "Internal error: stream ended"
    assert (answered["message"], profile(answered)["attempt"]) == ("resumed", 2)


def test_a_result_with_an_image_keeps_it_as_a_media_file():
    png = "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mNk+M9QDwADhgGAWjR9awAAAABJRU5ErkJggg=="
    feed = Feed().turn().usage(100, 10).root(100, 10).tool("call-shot-0", "screenshot", "other", {})
    feed.update("call-shot-0", "completed", "", content=[
        {"type": "content", "content": {"type": "text", "text": "the screen"}},
        {"type": "content", "content": {"type": "image", "data": png, "mimeType": "image/png"}}])
    feed.text("seen").usage(110, 2).root(110, 2).end()
    kit = run(feed, finals=["seen"])
    (result,) = agent_steps(kit.document)[0]["observation"]["results"]

    assert result["content"][0] == {"type": "text", "text": "the screen"}
    assert result["content"][1]["type"] == "image" and result["content"][1]["source"]["path"] in kit.media


def test_tested_with_is_the_cli_version_the_image_pins():
    pin = re.search(r"^ARG GROK_VERSION=(\S+)$", (AGENT_DIR / "Dockerfile").read_text(), re.M).group(1)

    assert grok_build_atif.TESTED_WITH == (pin,) == ("1.0.92",)
