"""Muse Code's ATIF adapter on records shaped as Muse Code 1.4.25 writes them and the turn's relay hands them over: the
CLI's ``exec --json`` records as natives, the records the root session's log gains during the turn as the ``session``
aux file, and the relay's ``agentenv.model_call`` records, with the CLI session and role their headers name, as the
``calls`` aux file beside the turn's model, effort and session (``turn``). The ids, texts, counts and order are a
recorded two-turn session's. Each case runs through the protocol's adapter kit, so the live rule holds after every
record and the document validates as a producer's."""
from __future__ import annotations

import itertools
import json
import re
from datetime import datetime, timezone

import pytest
from agentenv_protocol.atif import Fed, RecordedTask, TurnContext, check_adapter, strip_profile

from tst.unit.agents.muse_code.agent import AGENT_DIR, muse_code_atif
from tst.util.atif_recorded import assert_every_call_has_its_result, assert_steps_sum_to_reported_usage

MuseCodeAtif = muse_code_atif.MuseCodeAtif
MODEL = "meta_ai/muse-spark-1.3"
BARE = "muse-spark-1.3"
SESSION = "c1c6a871-69d7-49ec-a0eb-b7049491ab7b"
RUNS = ("01a22968-62b3-7200-bbac-4098753b4f1d", "01a22968-891e-7e42-96b4-5584baf35d5a",
        "01a22968-9b40-7c11-8e2d-1f4b8a9c0d21")
REMINDERS = ("01a22968-7fb3-7681-8e8b-0079df149cd1", "01a22968-a9fa-7060-ae1f-60b138b08c05")
GOAL = "reminder:goal-reminder"
RESPONSES = ("resp_6b0ca5fe1047ad10fd074175", "resp_6b0ca60204f4a078e4174273", "resp_6b0ca60eef60551cf5be4911")
SEALED = ("Q-PaDgFHJQgXIR4g57F86cq9BfaiUP0NkirEH6Aa", "Q-PaDgFyth3JAXERKIhI3cVvLOvJVgA4TPlbIN6-",
          "Q-PaDgHeQ3B3V14kBxPUhvD-kFIk8axMpHEECx6w")
READ = "call_01a229687036774aa0f952ccbfcb487e"
SHELL = "call_01a2296870df746b899fcbb223087fee"
PROMPT = ("Read notes.txt, then run `echo hello-from-shell && date -u +%Y` in the shell. Reply with the answer from "
          "the notes and the shell output.\n")
COMMENTARY = "Reading your notes and running the shell check."
NOTES = "Read text file `notes.txt`.\n1|notes: the answer is 4711"
ECHOED = json.dumps({"chunk_id": "exec-1-1", "command": "echo hello-from-shell && date -u +%Y",
                     "description": "Print greeting and current year", "exit_code": 0, "terminal_status": "completed",
                     "output": "hello-from-shell\n2026\n", "original_output_bytes": 22, "original_output_tokens": 6,
                     "truncated": False}, indent=2)
ANSWER = "Notes answer from [notes.txt](/app/notes.txt): 4711\n\nShell output:\n```\nhello-from-shell\n2026\n```"
RECALL = "What did the shell print in your previous turn? Reply in one line.\n"
RECALLED = "It printed `hello-from-shell` and `2026`."
READ_ARGS = {"path": "notes.txt"}
SHELL_ARGS = {"command": "echo hello-from-shell && date -u +%Y", "description": "Print greeting and current year"}
START = 1_795_991_036_000
_IDS = itertools.count(0x7fb3)


def stamp(ms: int) -> str:
    return f"{datetime.fromtimestamp(ms // 1000, timezone.utc):%Y-%m-%dT%H:%M:%S}.{ms % 1000:03d}Z"


def at(call: int, start: int = START) -> str:
    """When the feed's ``call``-th relay call, from 1, started."""
    return stamp(start + call * 1010 - 1000)


class Feed:
    """One task's records in the order the bridge feeds them: the exec records as the CLI prints them, the root
    session's log records as the tail reads them, and each relay call's record as the call ends, each call started
    10 ms after the last ended and taking a second, on the relay's clock."""

    def __init__(self, run: str = RUNS[0], start: int = START):
        self.run, self.clock, self.records = run, start, []
        self._sequence = 0
        self._task: str | None = None

    def _record(self, payload_type, payload, *, record_type="event", stream="session"):
        self._sequence += 1
        return {"schema_version": 1, "id": f"01a22968-{next(_IDS):04x}-7000-8000-{self.run[-12:]}",
                "stream": {"kind": stream, "id": SESSION}, "sequence": self._sequence,
                "recorded_at": (self.clock + self._sequence) * 1000, "record_type": record_type,
                "durability": "durable" if stream == "session" else "ephemeral", "causation_id": self.run,
                "payload_type": payload_type, "payload_schema_version": 1, "payload": payload}

    def native(self, payload_type, kind, *, record_type="event", stream="session", **fields):
        payload = {"command_id": self.run, "kind": kind, "run_stream": {"id": self.run, "kind": "run"}, **fields}
        self.records.append(Fed(self._record(payload_type, payload, record_type=record_type, stream=stream)))
        return self

    def logged(self, record):
        self.records.append(Fed(record, aux="session"))
        return self

    def log(self, kind, **fields):
        payload = {"event": {"kind": kind, **fields}, "kind": "run", "run_id": self.run}
        return self.logged(self._record("runtime.session", payload))

    def turn(self, model=MODEL, effort=None):
        self.records.append(Fed({"type": "agentenv.turn", "session_id": SESSION, "model": model, "effort": effort},
                                aux="turn"))
        return self

    def start(self, prompt=PROMPT, *, resumed=False):
        """The run's first records: the exec stream's command, model and prompt, and the log's frames around them,
        which the copy needs nothing of."""
        self.native("runtime.command.accepted", "command_accepted", record_type="reconciliation", client_id=None,
                    command_kind="turn.submit")
        self.native("session.run.linked", "session_run_linked")
        self.native("run.model.configured", "run_model_configured", display_label=BARE, model_id=BARE,
                    profile_id="tbh", provider_id="meta")
        self.native("turn.input.user", "turn_input_user", record_type="status", prompt=prompt)
        self.native("run.lifecycle.started", "run_started", prompt=prompt)
        self.logged({"retained_frame": "session_permission_transaction", "frame_schema_version": 1,
                     "outer_log_ordinal": 1, "transaction_id": self.run, "children": []})
        if resumed:
            self.logged(self._record("session.resumed", {"kind": "session_resumed", "record": {"prior_turn_count": 1}}))
        self.logged(self._record("runtime.session", {"event": {"approval": "disabled", "effective_mode": "yolo"},
                                                     "kind": "security_mode"}))
        return self.log("started", prompt=prompt)

    def _lifecycle(self, state, **fields):
        return self.native(f"task.lifecycle.{state}", "task_lifecycle", task_id=self._task,
                           event={"kind": state, "task_id": self._task, **fields})

    def task(self, kind):
        """A task the CLI runs, as its first records: a model call, a tool call or a reminder."""
        self._task = f"01a22968-{next(_IDS):04x}-7582-b55b-{self.run[-12:]}"
        self.native("task.stream.linked", "task_stream_linked", task_id=self._task,
                    task_stream={"id": self._task, "kind": "task"})
        return self._lifecycle("proposed", task_kind=kind)._lifecycle("accepted")._lifecycle("started")

    def thinking(self):
        return self.task("model.meta.response")._lifecycle("status", details={"facets": [
            {"attempt": 1, "kind": "external_attempt", "max_attempts": 10, "operation": "model.response"}]})

    def done(self, state="completed"):
        return self._lifecycle(state)

    def respond(self, response, inputs, output, cached=0, reasoning=0, *, sealed=SEALED[0], commentary=None,
                answer=None, calls=(), summary=""):
        """A root response as the log holds it: its reasoning, its messages, its model's end, then its calls."""
        self.log("model_response_created", response_id=response)
        self.log("reasoning_committed", encrypted_content=sealed, message_id=f"m-{response}", producer={
            "provider": "meta"}, provider_item_id=f"rs_{response[5:]}", response_id=response, text=summary)
        if commentary is not None:
            self.log("assistant_message_committed", message_id=f"c-{response}", phase="commentary",
                     provider_item_id=f"rs_{response[5:]}", response_id=response, text=commentary)
        if answer is not None:
            self.log("assistant_message_committed", message_id=f"a-{response}", provider_item_id=f"msg_{response[5:]}",
                     response_id=response, text=answer)
            for start in range(0, len(answer), 24):
                self.native("run.output.delta", "run_output_delta", record_type="status", text=answer[start:start + 24])
        self.log("goal_usage_attribution", record={"owner": {"owner_type": "main_root"}, "quantity": {
            "input_tokens": inputs, "output_tokens": output, "main_llm_steps": 1}})
        completed = {"duration_ms": 3000, "estimated_prompt_tokens": inputs + 500, "model": BARE, "usage": {
            "cache_read_tokens": cached, "cache_write_tokens": 0, "cached_tokens": cached, "input_tokens": inputs,
            "output_tokens": output, "reasoning_tokens": reasoning}}
        if calls:
            completed["finish_reason"] = "tool_calls"
        self.log("model_completed", **completed)
        if calls:
            self.log("assistant_tool_calls_committed", message_id=f"t-{response}", response_id=response, tool_calls=[
                {"args": json.dumps(args, separators=(",", ":")), "call_id": call_id, "id": f"fc_{call_id[5:]}",
                 "name": name} for call_id, name, args in calls])
        return self

    def ran(self, call_id, name, text, outcome="success", *, printed=True):
        """A tool call the CLI ran, and the result it printed, unless ``printed`` is False."""
        self.task(f"tool.{name}")._lifecycle("scheduled", idempotency_key=f"tool:{call_id}")
        self._lifecycle("output", chunk=text, final_result=True).done("completed" if outcome == "success" else "failed")
        if printed:
            self.native("tool.result", "tool_result", call_id=call_id, text=text,
                        correlation_facts={"outcome": outcome, "tool_name": name})
        return self

    def batch(self, *results):
        return self.log("tool_result_batch_committed", batch_id=self.run, results=[
            {"estimated_prompt_tokens": 33875 + index, "text": text, "tool_call_id": call_id, "tool_call_index": index}
            for index, (call_id, text) in enumerate(results)])

    def call(self, inputs=0, output=0, cached=0, *, session, role, parent=None, outcome="answered", status=200,
             model=MODEL, effort=None, cost=None):
        """The relay's record of a call, fed as it ends, with what its headers named and the effort its body asked for."""
        started, self.clock = self.clock + 10, self.clock + 1010
        record = {"muse": {"session": session, "root_session": SESSION, "parent": parent, "role": role,
                           "effort": effort},
                  "type": "agentenv.model_call", "via": "relay", "model": model, "status": status, "outcome": outcome}
        if outcome == "answered":
            record["usage"] = {"input_tokens": inputs, "output_tokens": output, "total_tokens": inputs + output,
                               "cache_read_tokens": cached, "input_includes_cache": True}
        if cost is not None:
            record["cost_usd"] = cost
        record["started"], record["timestamp"] = stamp(started), stamp(self.clock)
        self.records.append(Fed(record, aux="calls"))
        return self

    def root(self, inputs=0, output=0, cached=0, **options):
        """A call of the root loop: the turn's session, role ``main``."""
        return self.call(inputs, output, cached, session=SESSION, role="main", **options)

    def refused(self, status=503):
        return self.root(outcome="refused", status=status)

    def reminder(self, inputs, output, cached=0, *, child=REMINDERS[0], effort=None, cost=None):
        """A background reminder's call, in its own session under the root's."""
        self.log("memory_reminder_child_session_linked", child_session_id=child, reminder_agent_id="goal-reminder",
                 parent_session_id=SESSION)
        return self.call(inputs, output, cached, session=child, role=GOAL, parent=SESSION, effort=effort, cost=cost)

    def attempt(self, number, run):
        self.records.append(Fed({"type": "agentenv.attempt", "attempt": number}, aux="attempt"))
        self.run = run
        return self

    def end(self, text=None, terminal="completed", reason=None):
        """The run's end, in the log and in the exec stream, which prints the run's usage first."""
        self.log("terminal", eot_gate_ms=1836, reason=reason, terminal=terminal, time_to_first_token_ms=7031,
                 turn_duration_ms=9259)
        self.native("run.usage", "run_usage", record_type="status", stream="exec.usage", calls=2, cancelled_calls=0,
                    children_included=False, models=[{"model": BARE, "calls": 2}])
        self.native(f"run.terminal.{terminal}", "run_terminal", reason=reason, terminal=terminal, text=text)
        return self.logged(self._record("session.end", {"kind": "session_end", "record": {"exit_reason": "clean"}}))

    def relay_totals(self):
        """The turn's usage as the relay counts it, its answered calls summed."""
        usages = [fed.record["usage"] for fed in self.records if fed.aux == "calls" and "usage" in fed.record]
        return {name: sum(usage.get(name) or 0 for usage in usages)
                for name in ("input_tokens", "output_tokens", "cache_read_tokens")}


def context(index=0, prompt=PROMPT):
    return TurnContext(index=index, context_id="ctx", task_id=f"t{index}", message_id=f"m{index}", inbound=[prompt],
                       agent_name="Muse Code", agent_version="1.0.0", started_at=stamp(START - 1000 + index * 60_000))


def run(*feeds, finals=None, states=None, prompts=None, expected=None):
    finals = finals or [None] * len(feeds)
    states = states or ["completed"] * len(feeds)
    prompts = prompts or [PROMPT, RECALL, PROMPT][:len(feeds)]
    kit = check_adapter(MuseCodeAtif, [
        RecordedTask(context=context(index, prompt), records=feed if isinstance(feed, list) else feed.records,
                     state=state, final=None if final is None else [final])
        for index, (feed, final, state, prompt) in enumerate(zip(feeds, finals, states, prompts))], expected=expected)
    kit.raise_for_errors()
    assert not kit.findings, kit.findings
    return kit


def agent_steps(document):
    return [step for step in document["steps"] if step["source"] == "agent"]


def profile(step):
    return step.get("extra", {}).get("agentenv", {})


def coding(effort=None):
    """The recorded first turn: a response that reads a file and runs a shell command, the relay's record of its call
    ending before the log's end of it, then the answer, then the goal reminder's call, which ends after the answer."""
    feed = Feed().turn(effort=effort).start().thinking().root(33274, 343)
    feed.respond(RESPONSES[0], 33274, 343, 0, 197, commentary=COMMENTARY,
                 calls=[(READ, "read_file", READ_ARGS), (SHELL, "bash", SHELL_ARGS)]).done()
    feed.ran(READ, "read_file", NOTES).ran(SHELL, "bash", ECHOED).batch((READ, NOTES), (SHELL, ECHOED))
    feed.thinking().respond(RESPONSES[1], 33748, 188, 33265, 145, sealed=SEALED[1], answer=ANSWER)
    feed.root(33748, 188, 33265).done().task("reminder.agent.goal-reminder").reminder(5278, 174).done()
    return feed.end(ANSWER)


def recalled():
    """The recorded second turn, resuming the session: an answer from memory, then the goal reminder's call."""
    feed = Feed(RUNS[1], START + 60_000).turn().start(RECALL, resumed=True).thinking()
    feed.respond(RESPONSES[2], 33958, 144, 0, 123, sealed=SEALED[2], answer=RECALLED).root(33958, 144).done()
    feed.task("reminder.agent.goal-reminder").reminder(5365, 171, child=REMINDERS[1]).done()
    return feed.end(RECALLED)


CODING = {
    "schema_version": "ATIF-v1.8",
    "session_id": "ctx",
    "agent": {"name": "Muse Code", "version": "1.0.0"},
    "steps": [
        {"step_id": 1, "timestamp": stamp(START - 1000), "source": "user", "message": PROMPT,
         "extra": {"agentenv": {"context_id": "ctx", "task_id": "t0", "message_id": "m0", "turn": 0}}},
        {"step_id": 2, "timestamp": at(1), "source": "agent", "model_name": MODEL, "message": COMMENTARY,
         "tool_calls": [
             {"tool_call_id": READ, "function_name": "read_file", "arguments": READ_ARGS},
             {"tool_call_id": SHELL, "function_name": "bash", "arguments": SHELL_ARGS}],
         "observation": {"results": [
             {"source_call_id": READ, "content": NOTES},
             {"source_call_id": SHELL, "content": ECHOED, "extra": {"agentenv": {"exit_code": 0}}}]},
         "metrics": {"prompt_tokens": 33274, "cached_tokens": 0, "completion_tokens": 343},
         "llm_call_count": 1,
         "extra": {"agentenv": {"reasoning": [{"chars": 0, "visibility": "redacted", "data": SEALED[0]}]}}},
        {"step_id": 3, "timestamp": at(3), "source": "agent", "model_name": MODEL, "message": "",
         "metrics": {"prompt_tokens": 5278, "cached_tokens": 0, "completion_tokens": 174}, "llm_call_count": 1},
        {"step_id": 4, "timestamp": at(2), "source": "agent", "model_name": MODEL, "message": ANSWER,
         "metrics": {"prompt_tokens": 33748, "cached_tokens": 33265, "completion_tokens": 188},
         "llm_call_count": 1,
         "extra": {"agentenv": {"state": "completed",
                                "reasoning": [{"chars": 0, "visibility": "redacted", "data": SEALED[1]}]}}},
    ],
    "final_metrics": {"total_prompt_tokens": 72300, "total_completion_tokens": 705, "total_cached_tokens": 33265,
                      "total_steps": 4},
    "extra": {"agentenv": {"version": "1.2", "native_format": "muse-exec-json/1",
                           "adapter": {"name": "muse-exec-json-atif", "version": "0.1.0"}}},
}


def test_a_turn_with_tool_calls_is_its_responses_each_with_its_calls_model_time_usage_and_results():
    feed = coding()
    kit = run(feed, finals=[ANSWER], expected=CODING)

    assert_steps_sum_to_reported_usage(kit.document, [feed.relay_totals()])
    native = MuseCodeAtif.from_atif(strip_profile(kit.document)).log
    assert [record["payload_type"] for record in native] == [
        "turn.input.user", "tool.result", "tool.result", "run.terminal.completed"]
    assert native[-1]["payload"]["text"] == ANSWER


def test_a_text_only_turn_is_one_step_whose_message_is_the_answer():
    feed = Feed().turn(effort="high").start(RECALL).thinking()
    feed.respond(RESPONSES[2], 33958, 144, 0, 123, sealed=SEALED[2], answer=RECALLED).root(33958, 144).done()
    (step,) = agent_steps(run(feed.end(RECALLED), finals=[RECALLED], prompts=[RECALL]).document)

    assert (step["message"], step["model_name"], step["reasoning_effort"], step["timestamp"]) == (
        RECALLED, MODEL, "high", at(1))
    assert step["metrics"] == {"prompt_tokens": 33958, "cached_tokens": 0, "completion_tokens": 144}
    assert profile(step) == {"state": "completed",
                             "reasoning": [{"chars": 0, "visibility": "redacted", "data": SEALED[2]}]}


def test_a_reasoning_summary_the_log_holds_is_the_steps_reasoning():
    feed = Feed().turn().start(RECALL).thinking()
    feed.respond(RESPONSES[2], 900, 12, summary="Recalling the shell output.", answer=RECALLED).root(900, 12)
    (step,) = agent_steps(run(feed.done().end(RECALLED), finals=[RECALLED], prompts=[RECALL]).document)

    assert step["reasoning_content"] == "Recalling the shell output."
    assert profile(step)["reasoning"] == [{"chars": 27, "visibility": "summary"}]


def test_reminder_calls_are_steps_of_their_own_where_they_ended_and_the_answer_is_last():
    """A reminder that ends between two root calls is a step between their responses; one that ends after the answer's
    call comes before the answer. Only the root loop's steps carry the turn's effort."""
    feed = Feed().turn(effort="max").start().thinking().root(33274, 343)
    feed.respond(RESPONSES[0], 33274, 343, calls=[(SHELL, "bash", SHELL_ARGS)]).done().ran(SHELL, "bash", ECHOED)
    feed.batch((SHELL, ECHOED)).task("reminder.agent.goal-reminder").reminder(5278, 174).done()
    feed.thinking().respond(RESPONSES[1], 33748, 188, 33265, answer=ANSWER).root(33748, 188, 33265).done()
    feed.task("reminder.agent.goal-reminder").reminder(5365, 171, child=REMINDERS[1]).done().end(ANSWER)
    kit = run(feed, finals=[ANSWER])
    ran, nudged, reminded, answered = agent_steps(kit.document)

    assert [(step["timestamp"], step["model_name"], step["metrics"]["prompt_tokens"], step.get("reasoning_effort"))
            for step in (ran, nudged, reminded, answered)] == [
        (at(1), MODEL, 33274, "max"), (at(2), MODEL, 5278, None), (at(4), MODEL, 5365, None),
        (at(3), MODEL, 33748, "max")]
    assert (nudged["message"], "tool_calls" in nudged, answered["message"]) == ("", False, ANSWER)
    assert profile(answered)["state"] == "completed"
    assert_steps_sum_to_reported_usage(kit.document, [feed.relay_totals()])


def test_each_step_carries_the_effort_its_call_asked_for_when_the_run_set_none():
    feed = Feed().turn().start().thinking().root(33274, 343, effort="max")
    feed.respond(RESPONSES[0], 33274, 343, calls=[(SHELL, "bash", SHELL_ARGS)]).done().ran(SHELL, "bash", ECHOED)
    feed.batch((SHELL, ECHOED)).task("reminder.agent.goal-reminder").reminder(5278, 174, effort="low").done()
    feed.thinking().respond(RESPONSES[1], 33748, 188, 33265, answer=ANSWER).root(33748, 188, 33265, effort="max").done()
    ran, nudged, answered = agent_steps(run(feed.end(ANSWER), finals=[ANSWER]).document)

    assert [step.get("reasoning_effort") for step in (ran, nudged, answered)] == ["max", "low", "max"]


def test_each_call_the_bridge_priced_carries_its_cost_and_the_steps_sum_to_the_turns():
    feed = Feed().turn().start().thinking().root(33274, 343, cost=0.0201)
    feed.respond(RESPONSES[0], 33274, 343, calls=[(SHELL, "bash", SHELL_ARGS)]).done().ran(SHELL, "bash", ECHOED)
    feed.batch((SHELL, ECHOED)).task("reminder.agent.goal-reminder").reminder(5278, 174, cost=0.0034).done()
    feed.thinking().respond(RESPONSES[1], 33748, 188, 33265, answer=ANSWER).root(33748, 188, 33265, cost=0.0061).done()
    kit = run(feed.end(ANSWER), finals=[ANSWER])
    steps = agent_steps(kit.document)

    assert [step["metrics"].get("cost_usd") for step in steps] == [0.0201, 0.0034, 0.0061]
    assert kit.document["final_metrics"]["total_cost_usd"] == pytest.approx(0.0296)


def test_an_image_a_result_handed_the_model_is_in_that_result():
    png = "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR4nGNgYGD4DwABBAEAwS2OUAAAAABJRU5ErkJggg=="
    feed = Feed().turn().start().thinking().root(33274, 343)
    feed.respond(RESPONSES[0], 33274, 343, calls=[(SHELL, "mcp__browser__browser_take_screenshot", "{}")]).done()
    feed.ran(SHELL, "mcp__browser__browser_take_screenshot", "### Result\n[MCP image content: media_type=image/png]")
    feed.batch((SHELL, "### Result")).log("tool_result_model_visible_content", call_id=SHELL, content=[
        {"kind": "image", "media_type": "image/png", "base64_data": png, "width": 1, "height": 1, "path": "mcp-image"}])
    feed.thinking().respond(RESPONSES[1], 33748, 188, 33265, answer=ANSWER).root(33748, 188, 33265).done()
    kit = run(feed.end(ANSWER), finals=[ANSWER])
    shot, _ = agent_steps(kit.document)

    (result,) = shot["observation"]["results"]
    assert [part["type"] for part in result["content"]] == ["text", "image"]
    assert result["content"][1]["source"]["media_type"] == "image/png"
    assert_every_call_has_its_result(kit.document)


def test_a_response_the_log_finishes_after_the_runs_end_is_one_step():
    """The log is read apart from the exec records, so the run's end can arrive while a response is half logged: the
    rest of it is that response's, never a second one that counts its call again."""
    feed = Feed().turn().start(RECALL).thinking()
    feed.respond(RESPONSES[2], 33958, 144, 0, 123, sealed=SEALED[2], answer=RECALLED).root(33958, 144).done()
    records = feed.end(RECALLED).records
    completed = next(index for index, fed in enumerate(records)
                     if fed.aux == "session" and (fed.record.get("payload") or {}).get("event", {}).get("kind") == "model_completed")
    ending = [fed for fed in records
              if fed.aux is None and fed.record["payload_type"].startswith(("run.terminal", "run.usage"))]
    early = [fed for fed in records[:completed] if fed not in ending] + ending + [
        fed for fed in records[completed:] if fed not in ending]
    (step,) = agent_steps(run(early, finals=[RECALLED], prompts=[RECALL]).document)

    assert (step["message"], step["metrics"]["prompt_tokens"], step["metrics"]["completion_tokens"]) == (
        RECALLED, 33958, 144)


def test_the_two_turn_session_goes_on_in_the_same_document():
    first, second = coding(), recalled()
    kit = run(first, second, finals=[ANSWER, RECALLED])
    steps = kit.document["steps"]

    assert [step["source"] for step in steps] == ["user", "agent", "agent", "agent", "user", "agent", "agent"]
    assert [step["step_id"] for step in steps] == list(range(1, 8))
    assert (profile(steps[4])["turn"], steps[4]["message"]) == (1, RECALL)
    reminded, answered = steps[5:]
    assert (reminded["metrics"]["prompt_tokens"], reminded["timestamp"]) == (5365, at(2, START + 60_000))
    assert (answered["message"], answered["timestamp"], answered["metrics"]["prompt_tokens"]) == (
        RECALLED, at(1, START + 60_000), 33958)
    assert kit.document["final_metrics"]["total_steps"] == 7
    totals = [first.relay_totals(), second.relay_totals()]
    assert_steps_sum_to_reported_usage(kit.document, totals)
    assert kit.document["final_metrics"]["total_prompt_tokens"] == 72300 + 39323


def test_a_refused_call_is_an_error_step_before_the_response_its_retry_made():
    feed = Feed().turn().start(RECALL).thinking().refused(503).refused(429).root(33958, 144)
    feed.respond(RESPONSES[2], 33958, 144, answer=RECALLED).done().end(RECALLED)
    busy, slow, answered = agent_steps(run(feed, finals=[RECALLED], prompts=[RECALL]).document)

    assert [(step["llm_call_count"], step["model_name"], step["timestamp"], "metrics" in step, profile(step)["error"])
            for step in (busy, slow)] == [
        (0, MODEL, at(1), False, {"kind": "infra_error", "message": "the endpoint refused the call (HTTP 503)",
                                  "code": "503"}),
        (0, MODEL, at(2), False, {"kind": "infra_error", "message": "the endpoint refused the call (HTTP 429)",
                                  "code": "429"})]
    assert (answered["message"], answered["timestamp"], answered["metrics"]["prompt_tokens"]) == (
        RECALLED, at(3), 33958)


def first_response(feed):
    """A first response that reads the notes, its result printed."""
    feed.thinking().root(33274, 343).respond(RESPONSES[0], 33274, 343, calls=[(READ, "read_file", READ_ARGS)])
    return feed.done().ran(READ, "read_file", NOTES).batch((READ, NOTES))


def test_a_failed_run_ends_on_the_error_of_the_root_call_the_endpoint_refused_last():
    reason = "model request failed after 10 attempts: HTTP 502 Bad Gateway"
    feed = first_response(Feed().turn().start()).thinking().refused(502).refused(502).done("failed")
    read, first, last = agent_steps(run(feed.end(None, "failed", reason), states=["failed"]).document)

    assert read["observation"]["results"] == [{"source_call_id": READ, "content": NOTES}]
    assert profile(first)["error"]["message"] == "the endpoint refused the call (HTTP 502)"
    assert profile(last)["error"] == {"kind": "infra_error", "message": reason, "code": "502"}
    assert profile(last)["state"] == "failed"


def test_a_run_failed_with_no_refused_call_ends_on_a_step_of_its_own():
    """As at its model-step limit: its last response ran, and the run's reason is the error."""
    feed = first_response(Feed().turn().start()).end(None, "failed", "model step limit reached (1)")
    read, failed = agent_steps(run(feed, states=["failed"]).document)

    assert read["observation"]["results"][0]["content"] == NOTES
    assert (failed["llm_call_count"], profile(failed)["error"], profile(failed)["state"]) == (
        0, {"kind": "agent_error", "message": "model step limit reached (1)"}, "failed")


def test_a_cancelled_run_cancels_the_calls_it_left_running():
    feed = Feed().turn().start().thinking().root(33274, 343)
    feed.respond(RESPONSES[0], 33274, 343, calls=[(READ, "read_file", READ_ARGS), (SHELL, "bash", SHELL_ARGS)])
    feed.done().ran(READ, "read_file", NOTES).end(None, "cancelled")
    ran, cancelled = agent_steps(run(feed, states=["canceled"]).document)

    assert ran["observation"]["results"] == [
        {"source_call_id": READ, "content": NOTES},
        {"source_call_id": SHELL, "content": "", "extra": {"agentenv": {"status": "canceled"}}}]
    assert profile(cancelled) == {"state": "canceled", "error": {"kind": "agent_error",
                                                                 "message": "the run cancelled"}}


def test_a_result_the_exec_records_never_gave_is_the_one_the_log_handed_the_model():
    feed = Feed().turn().start().thinking().root(33274, 343)
    feed.respond(RESPONSES[0], 33274, 343, calls=[(SHELL, "bash", SHELL_ARGS)]).done()
    feed.ran(SHELL, "bash", ECHOED, printed=False).batch((SHELL, ECHOED))
    feed.thinking().respond(RESPONSES[1], 33748, 188, 33265, answer=ANSWER).root(33748, 188, 33265).done().end(ANSWER)
    ran, answered = agent_steps(run(feed, finals=[ANSWER]).document)

    assert ran["observation"]["results"] == [
        {"source_call_id": SHELL, "content": ECHOED, "extra": {"agentenv": {"exit_code": 0}}}]
    assert answered["message"] == ANSWER


def test_a_tool_that_failed_is_an_error_result_and_a_command_that_failed_keeps_its_exit_code():
    missing = "File not found: missing.txt"
    failed = ECHOED.replace('"exit_code": 0', '"exit_code": 1')
    feed = Feed().turn().start().thinking().root(33274, 343)
    feed.respond(RESPONSES[0], 33274, 343, calls=[(READ, "read_file", {"path": "missing.txt"}),
                                                    (SHELL, "bash", SHELL_ARGS)]).done()
    feed.ran(READ, "read_file", missing, "error").ran(SHELL, "bash", failed).batch((READ, missing), (SHELL, failed))
    feed.thinking().respond(RESPONSES[1], 900, 9, answer="It failed.").root(900, 9).done().end("It failed.")
    ran, _ = agent_steps(run(feed, finals=["It failed."]).document)

    assert ran["observation"]["results"] == [
        {"source_call_id": READ, "content": missing, "extra": {"agentenv": {"status": "error"}}},
        {"source_call_id": SHELL, "content": failed, "extra": {"agentenv": {"exit_code": 1}}}]


def test_a_response_no_relay_call_joins_keeps_its_own_counts():
    feed = Feed().turn().start(RECALL).thinking()
    feed.respond(RESPONSES[2], 33958, 144, 30000, answer=RECALLED).done().end(RECALLED)
    (step,) = agent_steps(run(feed, finals=[RECALLED], prompts=[RECALL]).document)

    assert (step["message"], step["model_name"], "timestamp" in step) == (RECALLED, MODEL, False)
    assert step["metrics"] == {"prompt_tokens": 33958, "cached_tokens": 30000, "completion_tokens": 144,
                               "extra": {"agentenv": {"cache_write_tokens": 0}}}


def test_a_resumed_attempt_writes_what_the_one_before_made_then_carries_its_number():
    reason = "model request failed after 10 attempts: HTTP 502 Bad Gateway"
    feed = first_response(Feed().turn().start()).thinking().refused(502).done("failed").end(None, "failed", reason)
    feed.attempt(2, RUNS[2]).start("Your previous turn was interrupted.", resumed=True).thinking()
    feed.respond(RESPONSES[1], 33748, 188, 33265, answer=ANSWER).root(33748, 188, 33265).done().end(ANSWER)
    read, refused, answered = agent_steps(run(feed, finals=[ANSWER]).document)

    assert read["observation"]["results"][0]["content"] == NOTES and "attempt" not in profile(read)
    assert profile(refused)["error"] == {"kind": "infra_error", "message": reason, "code": "502"}
    assert (answered["message"], answered["timestamp"], profile(answered)["attempt"]) == (ANSWER, at(3), 2)


def test_a_call_a_resumed_attempt_left_running_is_canceled():
    feed = Feed().turn().start().thinking().root(33274, 343)
    feed.respond(RESPONSES[0], 33274, 343, calls=[(SHELL, "bash", SHELL_ARGS)]).done()
    feed.end(None, "failed", "stream ended before the response completed")
    feed.attempt(2, RUNS[2]).start("Your previous turn was interrupted.", resumed=True).thinking()
    feed.respond(RESPONSES[1], 900, 9, answer="resumed").root(900, 9).done().end("resumed")
    kit = run(feed, finals=["resumed"])
    ran, failed, answered = agent_steps(kit.document)

    assert ran["observation"]["results"][0]["extra"]["agentenv"]["status"] == "canceled"
    assert profile(failed)["error"]["message"] == "stream ended before the response completed"
    assert (answered["message"], profile(answered)["attempt"]) == ("resumed", 2)
    assert_every_call_has_its_result(kit.document)


def reordered(feed, first):
    """The feed's records with those of the streams in ``first`` (aux file names, None for the exec records) before
    the rest, the turn's settings still first, each stream in its own order."""
    settings = [fed for fed in feed.records if fed.aux == "turn"]
    rest = [fed for fed in feed.records if fed.aux != "turn"]
    return settings + [fed for fed in rest if fed.aux in first] + [fed for fed in rest if fed.aux not in first]


ORDERS = {"exec records first": (None,), "session log first": ("session",), "relay calls first": ("calls",),
          "aux first": ("session", "calls"), "relay calls last": (None, "session"),
          "session log last": (None, "calls")}


@pytest.mark.parametrize("order", ORDERS)
def test_aux_arriving_early_or_late_gives_the_same_document(order):
    natural = run(coding(), recalled(), finals=[ANSWER, RECALLED]).document
    moved = run(reordered(coding(), ORDERS[order]), reordered(recalled(), ORDERS[order]),
                finals=[ANSWER, RECALLED]).document

    assert moved == natural


def test_tested_with_is_the_cli_version_the_image_pins():
    pin = re.search(r"^ARG MUSE_VERSION=(\S+)$", (AGENT_DIR / "Dockerfile").read_text(), re.M).group(1)

    assert muse_code_atif.TESTED_WITH == (pin.split("-", 1)[0],) == ("1.4.25",)
