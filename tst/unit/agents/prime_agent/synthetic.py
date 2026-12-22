"""Prime Agent's synthetic atif/1 scenarios (``tst/data/prime_agent_atif/synthetic-*.json``), written from records
shaped as the pinned CLI's serde structs write them (``records``), for the adapter's recorded tests until runs recorded
through the image (``tst/manual/agents_atif/record.py``) land beside them under their own names. Each turn is fed as
the bridge feeds it: the CLI's ``--mode json`` events, the turn's settings, each session log record in the order
``SessionFeed`` reads them (a subagent's, under ``session-artifacts/<parent's id>/<child id>/``, before its parent's in
one poll), and each model call the relay forwarded, priced as ``priced_calls`` prices it.

Write them again after an intended change with: python tst/unit/agents/prime_agent/synthetic.py, then regenerate the
expected documents with: python tst/unit/agents/prime_agent/test_prime_agent_atif_recorded.py."""

from __future__ import annotations

import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

REPO = Path(__file__).resolve().parents[4]
if __name__ == "__main__":
    sys.path.insert(0, str(REPO))

from agentenv_protocol.a2a_agent import Usage  # noqa: E402

from tst.unit.agents.prime_agent import records as r  # noqa: E402
from tst.unit.agents.prime_agent.agent import model_relay, prime_bridge  # noqa: E402

OUT = REPO / "tst" / "data" / "prime_agent_atif"
I4 = prime_bridge.INTELLECT_4["cost"]
# A one-pixel green PNG.
PNG = "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mNk+M9QDwADhgGAWjR9awAAAABJRU5ErkJggg=="


def coding() -> None:
    """Two turns of one conversation: a cell that writes and runs a script, then an answer; the next turn resumes
    the session."""
    scenario, root = "synthetic-coding", "019b2a10-0c1e-7a40-9d1b-5e6f7a8b9c01"
    t0 = r.START
    prompt = ("Create hello.py that prints the sum of the integers 1 to 100, run it with python3, and reply with only "
              "the number it prints.")
    code = ("from pathlib import Path\nPath('hello.py').write_text('print(sum(range(1, 101)))\\n')\n"
            "print(bash('python3 hello.py'))")
    first = r.assistant(r.thinking("I'll write the script and run it in one cell.", "reasoning_content"),
                        r.text("Writing and running hello.py."), r.tool_call("call_0", code),
                        at=t0 + 100, used=_used(4210, 96))
    ran = r.result("call_0", r.text("5050\n"), at=t0 + 2400)
    answer = r.assistant(r.thinking("It printed 5050.", "reasoning_content"), r.text("5050"),
                         at=t0 + 2500, used=_used(4330, 18, cache_read=4096))
    turn = _Turn(scenario, 0, prompt, t0)
    events = r.run_events(root, prompt, first, ran, answer, at=t0)
    turn.natives(*events[:5])
    turn.call(t0 + 100, t0 + 2100, 4210, 96)
    turn.natives(*events[5:8])
    user = r.message(r.user(prompt, t0))
    opened = [*_opening(root, t0), user, r.message(first, t0 + 2100, user["id"])]
    turn.logged(root, None, *opened)
    turn.tools += 1
    turn.natives(*events[8:13])
    turn.call(t0 + 2500, t0 + 3200, 4330, 18, cache_read=4096)
    turn.natives(*events[13:])
    turn.logged(root, None, r.message(ran, parent=opened[-1]["id"]), r.message(answer, t0 + 3200))
    turns = [turn.served(final="5050", ended=t0 + 3300)]

    t1 = t0 + 60_000
    again = "Now change it to sum 1 to 1000, run it again, and reply with only the number."
    code = "Path('hello.py').write_text('print(sum(range(1, 1001)))\\n')\nprint(bash('python3 hello.py'))"
    first = r.assistant(r.tool_call("call_0", code), at=t1 + 100, used=_used(4420, 61, cache_read=4224))
    ran = r.result("call_0", r.text("500500\n"), at=t1 + 1900)
    answer = r.assistant(r.text("500500"), at=t1 + 2000, used=_used(4510, 9, cache_read=4352))
    turn = _Turn(scenario, 1, again, t1, session=root)
    events = r.run_events(root, again, first, ran, answer, at=t1)
    turn.natives(*events[:5])
    turn.call(t1 + 100, t1 + 1500, 4420, 61, cache_read=4224)
    turn.natives(*events[5:8])
    user = r.message(r.user(again, t1))
    turn.logged(root, None, user, r.message(first, t1 + 1500, user["id"]))
    turn.tools += 1
    turn.natives(*events[8:13])
    turn.call(t1 + 2000, t1 + 2600, 4510, 9, cache_read=4352)
    turn.natives(*events[13:])
    turn.logged(root, None, r.message(ran), r.message(answer, t1 + 2600))
    turns.append(turn.served(final="500500", ended=t1 + 2700))
    _write(scenario, turns)


def subagent() -> None:
    """A cell that spawns a subagent with ``rlm.spawn`` and waits for it: the subagent's log, which names its parent's
    in its header (crates/pa-cli/src/print_rlm.rs), is read in the same poll as the parent's first response, deeper
    first."""
    scenario = "synthetic-subagent"
    root, child = "019b2a20-1d2e-7b50-8e2c-6f7a8b9c0d02", "019b2a20-2e3f-7c61-9f3d-7a8b9c0d1e03"
    context = hashlib.sha1(f"ctx-prime-agent-{scenario}".encode()).hexdigest()[:16]
    t0 = r.START + 3_600_000
    prompt = ("In your Python REPL, use rlm.spawn to start a subagent that runs `wc -l /etc/passwd` and reports the "
              "count back to you, wait for its result, then reply with only that number.")
    asked = "Run `wc -l /etc/passwd` with bash() and reply with only the count."
    code = f"result = await rlm.spawn({asked!r}, name='counter')\nprint(result)"
    spawn = r.assistant(r.thinking("I'll spawn a counter subagent.", "reasoning_content"), r.tool_call("call_0", code),
                        at=t0 + 100, used=_used(5120, 74))
    child_call = r.assistant(r.tool_call("call_0", "print(bash('wc -l < /etc/passwd'))"), at=t0 + 1300,
                             used=_used(3900, 31))
    child_ran = r.result("call_0", r.text("19\n"), at=t0 + 2200)
    child_answer = r.assistant(r.text("19"), at=t0 + 2300, used=_used(3960, 5, cache_read=3840))
    spawned = r.result("call_0", r.text("19\n"), at=t0 + 3000)
    answer = r.assistant(r.text("19"), at=t0 + 3100, used=_used(5230, 6, cache_read=5120))

    turn = _Turn(scenario, 0, prompt, t0)
    events = r.run_events(root, prompt, spawn, spawned, answer, at=t0)
    turn.natives(*events[:5])
    turn.call(t0 + 100, t0 + 1000, 5120, 74)
    turn.natives(*events[5:8])
    turn.call(t0 + 1300, t0 + 2000, 3900, 31)
    child_user = r.message(r.user(asked, t0 + 1200))
    turn.logged(child, root, r.header(child, t0 + 1200, parent=f"/home/agent/contexts/{context}/agent/sessions/"
                                                              f"{root}.jsonl", depth=1),
                r.entry("session_info", t0 + 1200, None, name="counter"), *_opening(None, t0 + 1200), child_user,
                r.message(child_call, t0 + 2000, child_user["id"]))
    user = r.message(r.user(prompt, t0))
    turn.logged(root, None, *_opening(root, t0), user, r.message(spawn, t0 + 1000, user["id"]))
    turn.call(t0 + 2300, t0 + 2800, 3960, 5, cache_read=3840)
    turn.logged(child, root, r.message(child_ran), r.message(child_answer, t0 + 2800))
    turn.tools += 1
    turn.natives(*events[8:13])
    turn.call(t0 + 3100, t0 + 3500, 5230, 6, cache_read=5120)
    turn.natives(*events[13:])
    turn.logged(root, None, r.message(spawned), r.message(answer, t0 + 3500))
    _write(scenario, [turn.served(final="19", ended=t0 + 3600)])


def reasoning() -> None:
    """INTELLECT-4 at max, which reaches the endpoint as reasoning_effort "max"."""
    scenario, root = "synthetic-reasoning", "019b2a30-3f40-7d72-8a4e-8b9c0d1e2f04"
    t0 = r.START + 7_200_000
    prompt = ("Think it through, then reply with only the answer: how many positive integers below 1000 are divisible "
              "by 3 or 5 but not by 15?")
    answer = r.assistant(r.thinking("Multiples of 3 below 1000: 333. Of 5: 199. Of 15: 66. Divisible by 3 or 5: "
                                    "333 + 199 - 66 = 466. Not by 15: 466 - 66 = 400.", "reasoning_content"),
                         r.text("400"), at=t0 + 100, used=_used(3880, 1450))
    turn = _Turn(scenario, 0, prompt, t0, level="max")
    events = r.run_events(root, prompt, answer, at=t0)
    turn.natives(*events[:5])
    turn.call(t0 + 100, t0 + 9100, 3880, 1450, effort="max")
    turn.natives(*events[5:])
    user = r.message(r.user(prompt, t0))
    turn.logged(root, None, *_opening(root, t0, level="max"), user, r.message(answer, t0 + 9100, user["id"]))
    _write(scenario, [turn.served(final="400", ended=t0 + 9200)])


def refused() -> None:
    """The endpoint refusing every call: the CLI's own retries, each refused, end the run with an error response the
    bridge resumes once in the same session with its resume prompt, refused the same way."""
    scenario, root = "synthetic-refused", "019b2a40-4051-7e83-9b5f-9c0d1e2f3a05"
    t0 = r.START + 10_800_000
    error = "502 upstream connect error or disconnect/reset before headers"
    turn = _Turn(scenario, 0, "Reply with ok.", t0)
    failed = r.assistant(at=t0 + 100, stop="error", error=error)
    events = r.run_events(root, "Reply with ok.", failed, at=t0)
    turn.natives(*events[:5])
    for n in range(3):
        turn.call(t0 + 100 + n * 2000, t0 + 400 + n * 2000, status=502)
    turn.natives(*events[5:])
    user = r.message(r.user("Reply with ok.", t0))
    turn.logged(root, None, *_opening(root, t0), user, r.message(failed, t0 + 4400, user["id"]))
    turn.aux_record("attempt", {"type": "agentenv.attempt", "attempt": 2})
    t1 = t0 + 10_000
    again = r.assistant(at=t1 + 100, stop="error", error=error)
    resumed = r.run_events(root, prime_bridge._RESUME_PROMPT, again, at=t1)
    turn.natives(*resumed[:5])
    for n in range(3):
        turn.call(t1 + 100 + n * 2000, t1 + 400 + n * 2000, status=502)
    turn.natives(*resumed[5:])
    turn.logged(root, None, r.message(r.user(prime_bridge._RESUME_PROMPT, t1)), r.message(again, t1 + 4400))
    final = f"{error} on attempt 2 (attempt 1: {error})"
    _write(scenario, [turn.served(state="failed", final=final, ended=t1 + 4500)])


def retried() -> None:
    """A call the endpoint refused, which the CLI recorded as an error response and retried itself, then a cell and
    an answer."""
    scenario, root = "synthetic-retried", "019b2a50-5162-7f94-8c6a-0d1e2f3a4b06"
    t0 = r.START + 14_400_000
    prompt = ("Run `echo first` with your shell tool, then run `echo second` with it, then reply with both outputs on "
              "one line.")
    failed = r.assistant(at=t0 + 100, stop="error", error="503 Service Unavailable")
    code = "print(bash('echo first'))\nprint(bash('echo second'))"
    first = r.assistant(r.tool_call("call_0", code), at=t0 + 2200, used=_used(4010, 40))
    ran = r.result("call_0", r.text("first\nsecond\n"), at=t0 + 3000)
    answer = r.assistant(r.text("first second"), at=t0 + 3100, used=_used(4090, 6, cache_read=3968))
    turn = _Turn(scenario, 0, prompt, t0)
    events = r.run_events(root, prompt, first, ran, answer, at=t0)
    turn.natives(*events[:5])
    turn.call(t0 + 100, t0 + 300, status=503)
    turn.call(t0 + 2200, t0 + 2800, 4010, 40)
    turn.natives(*events[5:8])
    user = r.message(r.user(prompt, t0))
    turn.logged(root, None, *_opening(root, t0), user, r.message(failed, t0 + 300, user["id"]),
                r.message(first, t0 + 2800, user["id"]))
    turn.tools += 1
    turn.natives(*events[8:13])
    turn.call(t0 + 3100, t0 + 3500, 4090, 6, cache_read=3968)
    turn.natives(*events[13:])
    turn.logged(root, None, r.message(ran), r.message(answer, t0 + 3500))
    _write(scenario, [turn.served(final="first second", ended=t0 + 3600)])


def compaction() -> None:
    """An automatic compaction between a cell and the answer: its summary call is the compaction entry's
    (``CompactionEntry``), with its usage."""
    scenario, root = "synthetic-compaction", "019b2a60-6273-7a05-9d7b-1e2f3a4b5c07"
    t0 = r.START + 18_000_000
    prompt = "Run `seq 1 20000` with bash() and reply with only the last line it printed."
    first = r.assistant(r.tool_call("call_0", "print(bash('seq 1 20000'))"), at=t0 + 100, used=_used(4100, 30))
    ran = r.result("call_0", r.text("1\n2\n...\n20000\n"), at=t0 + 900)
    answer = r.assistant(r.text("20000"), at=t0 + 4000, used=_used(2300, 6))
    turn = _Turn(scenario, 0, prompt, t0)
    events = r.run_events(root, prompt, first, ran, answer, at=t0)
    turn.natives(*events[:5])
    turn.call(t0 + 100, t0 + 800, 4100, 30)
    turn.natives(*events[5:8])
    user = r.message(r.user(prompt, t0))
    turn.logged(root, None, *_opening(root, t0), user, r.message(first, t0 + 800, user["id"]))
    turn.tools += 1
    turn.natives(*events[8:13])
    turn.call(t0 + 1000, t0 + 3800, 120_400, 410)
    kept = r.message(ran)
    summary = r.entry("compaction", t0 + 3800, kept["id"], summary=(
        "The user asked for the last line of `seq 1 20000`; the cell ran it and printed 1 through 20000."),
        firstKeptEntryId=kept["id"], tokensBefore=120_400, usage=_used(120_400, 410))
    turn.call(t0 + 4000, t0 + 4300, 2300, 6)
    turn.natives(*events[13:])
    turn.logged(root, None, kept, summary, r.message(answer, t0 + 4300))
    _write(scenario, [turn.served(final="20000", ended=t0 + 4400)])


def image() -> None:
    """A model that reads images, unpriced: a cell's ``attach_image`` hands it a picture, which its result carries."""
    scenario, root, model = "synthetic-image", "019b2a70-7384-7b16-8e8c-2f3a4b5c6d08", "openai/gpt-5.4-mini"
    t0 = r.START + 21_600_000
    prompt = "Attach /app/shot.png with attach_image and reply with the colour of its one pixel."
    first = r.assistant(r.tool_call("call_0", "attach_image('/app/shot.png')"), at=t0 + 100, model=model,
                        used=_used(3500, 20, rates={}))
    shown = r.result("call_0", r.text("Attached /app/shot.png"), r.image(PNG), at=t0 + 700)
    answer = r.assistant(r.text("Green."), at=t0 + 800, model=model, used=_used(3600, 4, rates={}))
    turn = _Turn(scenario, 0, prompt, t0, model=model, level="medium")
    events = r.run_events(root, prompt, first, shown, answer, at=t0)
    turn.natives(*events[:5])
    turn.call(t0 + 100, t0 + 600, 3500, 20, effort="medium")
    turn.natives(*events[5:8])
    user = r.message(r.user(prompt, t0))
    turn.logged(root, None, *_opening(root, t0, model=model, level="medium"), user,
                r.message(first, t0 + 600, user["id"]))
    turn.tools += 1
    turn.natives(*events[8:13])
    turn.call(t0 + 800, t0 + 1200, 3600, 4, effort="medium")
    turn.natives(*events[13:])
    turn.logged(root, None, r.message(shown), r.message(answer, t0 + 1200))
    _write(scenario, [turn.served(final="Green.", ended=t0 + 1300)])


SCENARIOS = (coding, subagent, reasoning, refused, retried, compaction, image)


class _Turn:
    """One task as the agent served it: its natives and aux in feed order, each aux after the natives fed before it,
    and the relay's record of its calls."""

    def __init__(self, scenario: str, index: int, prompt: str, start: int, *, model: str = r.MODEL,
                 level: str = "high", session: str | None = None) -> None:
        self.scenario, self.index, self.prompt, self.start, self.model = scenario, index, prompt, start, model
        self.native: list[dict] = []
        self.aux: list[dict] = []
        self.tools = 0
        self._now = start
        self.calls = model_relay.Calls(sink=prime_bridge.priced_calls(self.aux_record),
                                       clock=lambda: datetime.fromtimestamp(self._now / 1000, timezone.utc))
        self.aux_record("turn", {"type": "agentenv.turn", "model": model, "effort": level, "session_id": session})

    def aux_record(self, name: str, record: dict) -> None:
        self.aux.append({"name": name, "record": record, "after": len(self.native)})

    def natives(self, *events: dict) -> None:
        self.native += events

    def logged(self, session: str, parent: str | None, *entries: dict) -> None:
        for entry in entries:
            self.aux_record("session", {"type": "prime.session", "session": session, "parent": parent,
                                        "entry": entry})

    def call(self, started: int, ended: int, prompt: int | None = None, output: int = 0, cache_read: int = 0,
             status: int = 200, effort: str = "high") -> None:
        """A call the relay forwarded from ``started`` to ``ended`` (ms), its prompt counting the cache, as Chat
        Completions' prompt_tokens does; a refused one has no usage."""
        self._now = ended
        usage = None if prompt is None else Usage(input_tokens=prompt, output_tokens=output,
                                                  total_tokens=prompt + output, cache_read_tokens=cache_read,
                                                  input_includes_cache=True)
        self.calls.add(status, usage, self.model, started=datetime.fromtimestamp(started / 1000, timezone.utc),
                       extra=prime_bridge.describe_call({}, json.dumps({"reasoning_effort": effort}).encode()))

    def served(self, *, final: str, ended: int, state: str = "completed") -> dict:
        usage = self.calls.usage(self.tools, self.model)
        usage = prime_bridge.priced(usage) if usage.models else usage
        turn = {"index": self.index, "context_id": f"ctx-prime-agent-{self.scenario}",
                "task_id": f"task-{self.scenario}-{self.index}", "message_id": f"msg-{self.scenario}-{self.index}",
                "agent_name": "Prime Agent", "agent_version": "1.0.0", "agent_model": self.model,
                "started_at": r.stamp(self.start - 400), "inbound": [self.prompt], "state": state, "final": [final],
                "ended_at": r.stamp(ended)}
        return {"turn": turn, "native": self.native, "aux": self.aux, "usage": usage.to_dict()}


def _opening(session: str | None, at: int, *, model: str = r.MODEL, level: str = "high") -> list[dict]:
    """A session's first lines: its header, when ``session`` is given, and the model and level it runs
    (``ModelChangeEntry``, ``ThinkingLevelChangeEntry``)."""
    return [*([r.header(session, at)] if session else []),
            r.entry("model_change", at, None, provider=prime_bridge.PROVIDER, modelId=model),
            r.entry("thinking_level_change", at, None, thinkingLevel=level)]


def _used(prompt: int, output: int, cache_read: int = 0, *, rates: dict | None = None) -> dict:
    """A session message's ``Usage`` for a call whose prompt, counting the cache, was ``prompt``: INTELLECT-4's
    catalog rates unless ``rates`` says otherwise."""
    return r.usage(prompt - cache_read, output, cache_read, rates=I4 if rates is None else rates)


def _write(scenario: str, turns: list[dict]) -> None:
    text = json.dumps({"scenario": scenario, "cli": prime_bridge.TOOLS_CLI_VERSION, "turns": turns}, indent=1,
                      ensure_ascii=False)
    (OUT / f"{scenario}.json").write_text(text + "\n")
    print("wrote", scenario)


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    for write in SCENARIOS:
        write()
