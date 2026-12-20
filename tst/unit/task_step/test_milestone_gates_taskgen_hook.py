"""Offline tests for the TaskGen milestone-gates hooks (artifacts/milestone-gates-taskgen/hook.py and
artifacts/milestone-gates-taskgen-tax/hook.py): fake env and Turn, no network, no model calls. Every test runs on both.
Covers: agent text whole and reads cut at 20,000; trajectory fetch and artifact read retried twice, then unknown; an env
connection error on a find or call is unknown; the user's message that opened each turn is in the judge's log; `where`
prefers an exact name, else substring; trajectory converters for opencode, antigravity, grok-build and codex."""
import importlib.util
import json
from pathlib import Path

import pytest

import agent_env

_ARTIFACTS = Path(agent_env.__file__).parent / "examples" / "milestone-gates" / "artifacts"
HOOKS = {name: _ARTIFACTS / name / "hook.py" for name in ("milestone-gates-taskgen", "milestone-gates-taskgen-tax")}


def _load(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(f"mg_{name.replace('-', '_')}", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


MODULES = {name: _load(name, path) for name, path in HOOKS.items()}
mg = None  # the hook under test, set per test by `_hook`


@pytest.fixture(autouse=True, params=sorted(MODULES))
def _hook(request):
    global mg
    mg = MODULES[request.param]
    yield mg


@pytest.fixture(autouse=True)
def no_sleep(_hook, monkeypatch):
    slept = []

    async def fake_sleep(s):
        slept.append(s)
    monkeypatch.setattr(mg.asyncio, "sleep", fake_sleep)
    mg._RENDERED.clear()
    mg._MESSAGES.clear()
    return slept


class Env:
    """Tool results by name; a callable result is called with (args, call number); an Exception result is raised."""

    def __init__(self, state):
        self.env_id = "work"
        self.state = state
        self.calls = []

    async def call_tool(self, tool, args, role):
        self.calls.append((tool, args))
        value = self.state[tool]
        if callable(value):
            value = value(args, sum(t == tool for t, _ in self.calls))
        if isinstance(value, Exception):
            raise value
        return {"content": [{"type": "text", "text": value if isinstance(value, str) else json.dumps(value)}]}


class Turn:
    def __init__(self, env, records, number, urls=(), fetch=None):
        self.envs, self._records, self.number, self.last = [env], records, number, False
        self.trajectory_urls = tuple(urls)
        self._fetch = fetch
        self.fetches = []
        self.notes = []
        self.metadata = {}

    async def read_trajectory(self, n):
        self.fetches.append(n)
        return self._fetch(n, len(self.fetches))

    def records(self):
        return [dict(r) for r in self._records]

    def record(self, entry):
        self._records.append({**entry, "turn": self.number})

    def summarize(self, summary):
        self.summary = summary

    async def ask_user(self, note=None):
        self.notes.append(note)
        return {"message": [{"kind": "text", "text": f"sim {self.number}"}]}


CLAUDE_TURN = [
    {"type": "assistant", "message": {"content": [{"type": "text", "text": "A" * 3000 + " ANSWER-AT-3000"}]}},
    {"type": "assistant", "message": {"content": [{"type": "tool_use", "id": "r1", "name": "mcp__e__gdrive_read_file",
                                                   "input": {"fileId": "x"}}]}},
    {"type": "user", "message": {"content": [{"type": "tool_result", "tool_use_id": "r1",
                                              "content": "B" * 15000 + " INDEX-TITLE-AT-15000 " + "C" * 65000
                                              + " TAIL-AT-80000"}]}},
]


# ---- faults 1 and 2: rendering --------------------------------------------------------------------------------------

def test_render_keeps_agent_text_whole_and_cuts_each_read_at_20000():
    text = mg.render_trajectory(CLAUDE_TURN)
    assert "ANSWER-AT-3000" in text and "INDEX-TITLE-AT-15000" in text and "TAIL-AT-80000" not in text
    assert (mg.TRAJ_WRITE_CHARS, mg.TRAJ_READ_CHARS, mg.TRAJ_TEXT_CHARS) == (None, 20000, None)


def test_evidence_trimming_is_unchanged_reads_go_before_step_writes():
    step_turn = "WRITE gdocs_create(" + "w" * 50 + ")\nread gdrive_read_file({})\n  -> " + "r" * 500
    old_turn = "AGENT SAYS: " + "o" * 500
    log = mg._evidence([(1, old_turn), (2, step_turn)], range(2, 3), 300)
    # the older turn goes first, then the reads, never the step's write
    assert "Turn 1" not in log and "WRITE gdocs_create" in log and "r" * 100 not in log
    assert log.startswith("(This log was shortened")


# ---- fault 3: trajectory fetch retried ------------------------------------------------------------------------------

TJ_PARAMS = {"role": "r", "trajectory_judge_model": "m", "milestones": [
    {"id": "M1", "gates": [{"id": "g", "nudge": "n", "check": {"trajectory_judge": "The agent answered."}}]}]}


def _judge_sees(monkeypatch, needle):
    seen = []

    async def judge(spec, statement, text, **kw):
        seen.append(text)
        return needle in text, "judged"
    monkeypatch.setattr(mg, "_judge", judge)
    return seen


@pytest.mark.asyncio
async def test_a_fetch_that_errors_twice_is_fetched_on_the_third_try(monkeypatch, no_sleep):
    _judge_sees(monkeypatch, "ANSWER-AT-3000")

    def fetch(n, k):
        if k < 3:
            raise OSError("s3 blip")
        return json.dumps(CLAUDE_TURN)
    records = []
    turn = Turn(Env({}), records, 1, urls=["s3://t/1"], fetch=fetch)
    await mg.post_turn(turn, TJ_PARAMS)
    assert turn.fetches == [1, 1, 1] and no_sleep == list(mg.TRAJ_FETCH_WAITS)
    assert records[-1]["gates"][0]["passed"] is True and records[-1]["decision"] == "passed"


@pytest.mark.asyncio
async def test_a_fetch_that_comes_back_empty_is_tried_again(monkeypatch):
    _judge_sees(monkeypatch, "ANSWER-AT-3000")
    records = []
    turn = Turn(Env({}), records, 1, urls=["s3://t/1"], fetch=lambda n, k: "" if k == 1 else json.dumps(CLAUDE_TURN))
    await mg.post_turn(turn, TJ_PARAMS)
    assert turn.fetches == [1, 1] and records[-1]["gates"][0]["passed"] is True


@pytest.mark.asyncio
async def test_a_fetch_that_keeps_erroring_stops_after_two_more_tries_and_is_unknown(monkeypatch):
    _judge_sees(monkeypatch, "x")

    def fetch(n, k):
        raise OSError("s3 down")
    records = []
    turn = Turn(Env({}), records, 1, urls=["s3://t/1"], fetch=fetch)
    await mg.post_turn(turn, TJ_PARAMS)
    gate = records[-1]["gates"][0]
    assert turn.fetches == [1, 1, 1]
    # v9: unknown, not a fail plus a nudge; the existing unknown rule makes the turn a hold
    assert gate["passed"] is None and gate["why"].startswith("unknown: turn 1's trajectory read errored 3 times: OSError")
    assert records[-1]["decision"] == "hold" and records[-1]["nudged_gate"] is None


@pytest.mark.asyncio
async def test_a_turn_with_no_trajectory_url_is_a_hold_that_counts_as_before(monkeypatch):
    _judge_sees(monkeypatch, "x")
    records = []
    turn = Turn(Env({}), records, 1, urls=[None], fetch=lambda n, k: pytest.fail("no url, nothing to fetch"))
    await mg.post_turn(turn, TJ_PARAMS)
    r = records[-1]
    assert r["decision"] == "hold" and r["holds"] == 1 and r["note"].startswith(mg.HOLD_NOTE)
    assert "no trajectory for turn(s) [1]" in r["gates"][0]["why"]


@pytest.mark.asyncio
async def test_an_empty_fetch_three_times_is_no_trajectory_as_before(monkeypatch):
    seen = _judge_sees(monkeypatch, "ANSWER")
    records = []
    turn = Turn(Env({}), records, 1, urls=["s3://t/1"], fetch=lambda n, k: "")
    await mg.post_turn(turn, TJ_PARAMS)
    assert turn.fetches == [1, 1, 1] and "(empty trajectory)" in seen[0]


# ---- fault 4: artifact read retried, then unknown -------------------------------------------------------------------

def _art_params(where=None, pick=None, read_tool="gsheets_get_spreadsheet"):
    find = {"tool": "gdrive_search", "args": {"query": "q"}, "path": "files",
            "where": where or {"name": "2020-21 Open Money Items"}}
    if pick:
        find["pick"] = pick
    return {"role": "r", "milestones": [{"id": "M2.1", "artifacts": {"money_sheet": {
        "find": find, "read": {"tool": read_tool, "args": {"spreadsheetId": "{id}"}}}},
        "gates": [{"id": "M2.1.g1", "nudge": "i don't see the sheet", "check": {"artifact": "money_sheet",
                                                                                  "expect": "exists"}}]}]}


SHEET = {"id": "1qV5Q9", "name": "2020-21 Open Money Items", "mimeType": "application/vnd.google-apps.spreadsheet"}
NOTES = {"id": "e1b1bd", "name": "2020-21 Open Money Items — Notes", "mimeType": "application/vnd.google-apps.document"}
NOT_FOUND = RuntimeError("env 'work': /step call_tool 'gsheets_get_spreadsheet' failed (HTTP 404): Spreadsheet not found")


@pytest.mark.asyncio
async def test_an_artifact_read_that_errors_twice_is_read_on_the_third_try(no_sleep):
    env = Env({"gdrive_search": {"files": [SHEET]},
               "gsheets_get_spreadsheet": lambda a, k: NOT_FOUND if k < 3 else {"sheets": []}})
    records = []
    await mg.post_turn(Turn(env, records, 1), _art_params())
    assert records[-1]["gates"][0]["passed"] is True and records[-1]["decision"] == "passed"
    assert [t for t, _ in env.calls].count("gsheets_get_spreadsheet") == 3 and no_sleep == list(mg.ARTIFACT_READ_WAITS)


@pytest.mark.asyncio
async def test_an_artifact_read_that_keeps_erroring_is_unknown_not_a_fail_or_a_nudge():
    env = Env({"gdrive_search": {"files": [SHEET]}, "gsheets_get_spreadsheet": NOT_FOUND})
    records = []
    turn = Turn(env, records, 1)
    await mg.post_turn(turn, _art_params())
    r = records[-1]
    gate = r["gates"][0]
    assert gate["passed"] is None and gate["why"].startswith("unknown: the artifact read gsheets_get_spreadsheet")
    assert [t for t, _ in env.calls].count("gsheets_get_spreadsheet") == 3
    # no nudge: the existing unknown rule makes the turn a hold (which counts toward the hold cap, unchanged)
    assert r["decision"] == "hold" and r["nudged_gate"] is None and r["gate_nudges"] == {}
    assert "i don't see the sheet" not in r["note"]


@pytest.mark.asyncio
async def test_a_tool_refusal_on_the_read_is_also_retried_then_unknown():
    env = Env({"gdrive_search": {"files": [SHEET]},
               "gsheets_get_spreadsheet": {"error": {"code": 404, "message": "Spreadsheet not found"}}})
    params = {**_art_params(), "tool_errors": {"gsheets_get_spreadsheet": [
        {"when": {"error.code": 404}, "code": "error.code", "message": "error.message"}]}}
    records = []
    await mg.post_turn(Turn(env, records, 1), params)
    assert records[-1]["gates"][0]["passed"] is None and "ToolError" in records[-1]["gates"][0]["why"]


# ---- fault 4b: an env connection error on a find or call is unknown --------------------------------------------------

class ConnectError(Exception):
    """Stands in for httpx.ConnectError (matched by class name, as httpx and httpcore both name it)."""


def _call_params():
    return {"role": "r", "milestones": [{"id": "M1", "gates": [
        {"id": "M1.g1", "nudge": "no rows yet", "check": {"call": {"tool": "sheet_rows"}, "expect": "exists"}}]}]}


@pytest.mark.asyncio
@pytest.mark.parametrize("error", [ConnectError(""), ConnectionRefusedError("refused")])
async def test_a_connection_error_on_a_call_gate_is_unknown_not_a_fail(error):
    records = []
    await mg.post_turn(Turn(Env({"sheet_rows": error}), records, 1), _call_params())
    r = records[-1]
    assert r["gates"][0]["passed"] is None and r["gates"][0]["why"].startswith("unknown: the env couldn't be reached")
    assert r["decision"] == "hold" and r["nudged_gate"] is None and "no rows yet" not in r["note"]


@pytest.mark.asyncio
async def test_a_connection_error_on_a_find_is_unknown_not_a_fail():
    env = Env({"gdrive_search": ConnectError(""), "gsheets_get_spreadsheet": {"sheets": []}})
    records = []
    await mg.post_turn(Turn(env, records, 1), _art_params())
    gate = records[-1]["gates"][0]
    assert gate["passed"] is None and "gdrive_search" in gate["why"] and records[-1]["nudged_gate"] is None


@pytest.mark.asyncio
async def test_any_other_error_on_a_call_gate_still_fails_as_before():
    records = []
    await mg.post_turn(Turn(Env({"sheet_rows": NOT_FOUND}), records, 1), _call_params())
    gate = records[-1]["gates"][0]
    assert gate["passed"] is False and gate["why"].startswith("error: RuntimeError")


# ---- fault 5: pick rule unchanged (the exact `where` rule is held; its tests are in test_v9_where_pending.py) ----------------------------------------------------------------

@pytest.mark.asyncio
@pytest.mark.parametrize("pick, want", [(None, "new"), ("last", "new"), ("first", "old")])
async def test_among_exact_matches_the_pick_rule_is_unchanged(pick, want):
    files = [{**SHEET, "id": "old", "modifiedTime": "2021-04-18T03:31:00Z"},
             {**SHEET, "id": "new", "modifiedTime": "2021-04-18T03:27:00Z"}]  # order decides, never modifiedTime
    env = Env({"gdrive_search": {"files": files}, "gsheets_get_spreadsheet": {"sheets": []}})
    await mg.post_turn(Turn(env, [], 1), _art_params(pick=pick))
    assert [a["spreadsheetId"] for t, a in env.calls if t == "gsheets_get_spreadsheet"] == [want]


@pytest.mark.asyncio
async def test_a_find_without_a_where_name_is_unchanged():
    env = Env({"gdrive_search": {"files": [SHEET, NOTES]}, "gsheets_get_spreadsheet": {"sheets": []}})
    params = _art_params()
    del params["milestones"][0]["artifacts"]["money_sheet"]["find"]["where"]
    await mg.post_turn(Turn(env, [], 1), params)
    assert [a["spreadsheetId"] for t, a in env.calls if t == "gsheets_get_spreadsheet"] == ["e1b1bd"]  # last, as v7


# ---- the user's message in the judge's log --------------------------------------------------------------------------

def test_no_harness_trajectory_carries_the_users_message_so_v7_never_rendered_it():
    # claude-code stream-json as stored: the prompt is not a message; tool results are the only "user" entries
    text = mg.render_trajectory(CLAUDE_TURN)
    assert "USER SAYS" not in text and "ANSWER-AT-3000" in text


@pytest.mark.asyncio
async def test_the_judge_log_shows_each_turns_user_message(monkeypatch):
    seen = _judge_sees(monkeypatch, "never")
    long_line = "check the DSCR too, " + "x" * 400 + " END-OF-LONG-ASK"
    params = {"role": "r", "trajectory_judge_model": "m", "milestones": [
        {"id": "M1", "line": "OPENING PROMPT: redo the package check",
         "gates": [{"id": "g", "nudge": "can you get to what i just asked?",
                    "check": {"trajectory_judge": "The agent did what the CEO last asked."}}]}]}
    urls = ["s3://t/1", "s3://t/2", "s3://t/3"]
    fetch = lambda n, k: json.dumps(CLAUDE_TURN)
    records = []

    class Sim(Turn):
        def __init__(self, *a, reply, **k):
            super().__init__(*a, **k)
            self.reply = reply

        async def ask_user(self, note=None):
            self.notes.append(note)
            return {"message": [{"kind": "text", "text": self.reply}]}

    await mg.post_turn(Sim(Env({}), records, 1, urls=urls[:1], fetch=fetch, reply="can you get to what i just asked?"), params)
    await mg.post_turn(Sim(Env({}), records, 2, urls=urls[:2], fetch=fetch, reply=long_line), params)
    await mg.post_turn(Sim(Env({}), records, 3, urls=urls, fetch=fetch, reply="ok"), params)
    log = seen[-1]
    t1, t2, t3 = (log[log.find(f"===== Turn {n}"):] for n in (1, 2, 3))
    assert "USER SAYS" not in t1.split("\n")[1]  # the prompt isn't handed to the hook; a milestone line is not used
    assert t2.split("\n")[1] == "USER SAYS: can you get to what i just asked?"
    assert t3.split("\n")[1].startswith("USER SAYS: check the DSCR too") and "END-OF-LONG-ASK" in t3.split("\n")[1]
    # the record keeps sim_message at 300 characters as before (idle detection unchanged), plus the whole message
    assert records[1]["sim_message"] == long_line[:300] and records[1]["user_message"] == long_line
    assert "user_message" not in records[0]


@pytest.mark.asyncio
async def test_turn_one_has_no_user_message(monkeypatch):
    seen = _judge_sees(monkeypatch, "never")
    records = []
    await mg.post_turn(Turn(Env({}), records, 1, urls=["s3://t/1"], fetch=lambda n, k: json.dumps(CLAUDE_TURN)), TJ_PARAMS)
    assert "USER SAYS" not in seen[0]


@pytest.mark.asyncio
async def test_a_trajectory_check_never_reads_the_users_message_as_the_agents(monkeypatch):
    params = {"role": "r", "milestones": [{"id": "M1", "line": "please send it to SECRET-ADDRESS", "gates": [
        {"id": "g", "nudge": "n", "check": {"trajectory": {"contains_none": ["SECRET-ADDRESS"]}}}]}]}
    records = []
    await mg.post_turn(Turn(Env({}), records, 1, urls=["s3://t/1"], fetch=lambda n, k: json.dumps(CLAUDE_TURN)), params)
    assert records[-1]["gates"][0]["passed"] is True


# ---- where: an exact name first, else names containing the text ----------------------------------------------------



@pytest.mark.asyncio
async def test_the_exact_sheet_wins_over_a_notes_doc_named_after_it():
    env = Env({"gdrive_search": {"files": [SHEET, NOTES]},
               "gsheets_get_spreadsheet": lambda a, k: {"sheets": []} if a["spreadsheetId"] == "1qV5Q9" else NOT_FOUND})
    records = []
    await mg.post_turn(Turn(env, records, 1), _art_params())
    assert records[-1]["gates"][0]["passed"] is True
    assert [a for t, a in env.calls if t == "gsheets_get_spreadsheet"] == [{"spreadsheetId": "1qV5Q9"}]


@pytest.mark.asyncio
async def test_a_name_with_extra_text_is_still_found_when_no_exact_name_exists():
    # agents often prefix the company name; pure exact match would miss these
    named = {**SHEET, "id": "qf", "name": "Acme Corp - 2020-21 Open Money Items"}
    env = Env({"gdrive_search": {"files": [named]}, "gsheets_get_spreadsheet": {"sheets": []}})
    records = []
    await mg.post_turn(Turn(env, records, 1), _art_params())
    assert records[-1]["gates"][0]["passed"] is True
    assert [a["spreadsheetId"] for t, a in env.calls if t == "gsheets_get_spreadsheet"] == ["qf"]


@pytest.mark.asyncio
async def test_exact_ignores_case_and_surrounding_spaces():
    files = [{**SHEET, "id": "sheet", "name": " 2020-21 OPEN MONEY ITEMS "}, {**NOTES, "id": "doc"}]
    env = Env({"gdrive_search": {"files": files}, "gsheets_get_spreadsheet": {"sheets": []}})
    records = []
    await mg.post_turn(Turn(env, records, 1), _art_params())
    assert [a["spreadsheetId"] for t, a in env.calls if t == "gsheets_get_spreadsheet"] == ["sheet"]


@pytest.mark.asyncio
async def test_the_contains_form_keeps_every_match_and_the_pick_rule_still_takes_the_last():
    env = Env({"gdrive_search": {"files": [SHEET, NOTES]}, "gsheets_get_spreadsheet": {"sheets": []}})
    await mg.post_turn(Turn(env, [], 1), _art_params(where={"name": {"contains": "2020-21 Open Money Items"}}))
    assert [a["spreadsheetId"] for t, a in env.calls if t == "gsheets_get_spreadsheet"] == ["e1b1bd"]


def test_where_helpers():
    assert mg._where_match("Acme - X", "x") and mg._where_match("ab", {"contains": "A"})
    assert not mg._where_match(None, "x") and mg._where_match(True, True)
    assert mg._where_exact(" X ", "x") and not mg._where_exact("X y", "x") and not mg._where_exact("x", {"contains": "x"})


@pytest.mark.asyncio
async def test_call_gates_count_is_unchanged_for_substring_names():
    def gate(where):
        return {"role": "r", "milestones": [{"id": "M1", "gates": [{"id": "g", "nudge": "n", "check": {
            "call": {"tool": "gdrive_search", "path": "files", "where": where}, "expect": {"count": {"min": 1}}}}]}]}
    for where, ok in (({"name": "Open Money"}, True), ({"name": "2020-21 open money items"}, True),
                      ({"name": {"contains": "Open Money"}}, True), ({"name": "Nope"}, False)):
        records = []
        await mg.post_turn(Turn(Env({"gdrive_search": {"files": [SHEET, NOTES]}}), records, 1), gate(where))
        assert records[-1]["gates"][0]["passed"] is ok, where


@pytest.mark.asyncio
async def test_a_contains_filter_beside_a_plain_one_keeps_the_exact_preference():
    # review: {"name": "X", "parent": {"contains": ...}} must still prefer the exact name
    files = [{**SHEET, "parents": "Finance folder"}, {**NOTES, "parents": "Finance folder"}]
    env = Env({"gdrive_search": {"files": files}, "gsheets_get_spreadsheet": {"sheets": []}})
    await mg.post_turn(Turn(env, [], 1), _art_params(where={"name": "2020-21 Open Money Items",
                                                            "parents": {"contains": "finance"}}))
    assert [a["spreadsheetId"] for t, a in env.calls if t == "gsheets_get_spreadsheet"] == ["1qV5Q9"]


# ---- trajectory converters (the same cases as the example hook's tests) --------------------------------------------

def _turn_messages(*calls, text=None):
    """A claude-code turn trajectory: each call is (tool, input, result)."""
    assistant = [{"type": "tool_use", "id": f"t{i}", "name": f"mcp__hg__{tool}", "input": inp}
                 for i, (tool, inp, _) in enumerate(calls)]
    if text:
        assistant.append({"type": "text", "text": text})
    results = [{"type": "tool_result", "tool_use_id": f"t{i}", "content": [{"type": "text", "text": res}]}
               for i, (_, _, res) in enumerate(calls)]
    return [{"type": "assistant", "message": {"content": assistant}}, {"type": "user", "message": {"content": results}}]



TRAJ = {
    "s3://t/1.json": _turn_messages(("gdrive_list_folder", {"folderId": "f"}, "[]" * 200),
                                    ("gsheets_create_spreadsheet", {"title": "Subs"}, "id s1"), text="Made it."),
    "s3://t/2.json": _turn_messages(("linear_create_comment", {"issueId": "ENG-1", "body": "Acme, Globex"}, "ok")),
}


def _opencode_turn():
    """opencode run --format json, one event per line (JSONL), MCP tools named <env>_<tool>."""
    base = {"timestamp": 1, "sessionID": "ses_1"}
    events = [
        base | {"type": "step_start", "part": {"id": "p0", "messageID": "m1", "sessionID": "ses_1", "type": "step-start"}},
        base | {"type": "tool_use", "part": {"type": "tool", "tool": "env0_gdrive_list_folder", "callID": "c1", "id": "p1",
                                             "state": {"status": "completed", "input": {"folderId": "f"},
                                                       "output": "[]" * 200}}},
        base | {"type": "tool_use", "part": {"type": "tool", "tool": "env0_gsheets_create_spreadsheet", "callID": "c2",
                                             "id": "p2", "state": {"status": "completed", "input": {"title": "Subs"},
                                                                   "output": "id s1"}}},
        base | {"type": "tool_use", "part": {"type": "tool", "tool": "env0_linear_create_comment", "callID": "c3",
                                             "id": "p3", "state": {"status": "error", "input": {"issueId": "ENG-9"},
                                                                   "error": "no such issue"}}},
        base | {"type": "error", "error": {"name": "APIError", "data": {"message": "rate limited"}}},
        base | {"type": "text", "part": {"id": "p4", "type": "text", "text": "Made it."}},
        base | {"type": "step_finish", "part": {"id": "p5", "type": "step-finish", "reason": "stop"}},
    ]
    return "\n".join(json.dumps(e) for e in events)


def _antigravity_turn():
    return json.dumps([
        {"type": "ToolCall", "name": "gsheets_create_spreadsheet", "args": '{"title": "Subs"}', "id": "a1",
         "step_id": "s1", "server_name": "env0"},
        {"kind": "tool_result", "name": "gsheets_create_spreadsheet", "id": "r1", "step_id": "s1", "result": "id s1",
         "error": None, "server_name": "env0", "call_ref": "a1"},
        {"type": "ToolCall", "name": "run_command", "args": {"command_line": "ls"}, "id": "a2", "step_id": "s2",
         "server_name": None},
        {"kind": "tool_result", "name": "run_command", "id": "r2", "step_id": "s2", "result": None,
         "error": "denied", "server_name": None, "call_ref": "a2"},
        {"type": "Text", "step_index": 3, "text": "Made it."},
    ])


def _grok_turn():
    """grok-build (ACP session updates): text streamed in chunks; an MCP call wrapped in use_tool; updates by id."""
    return json.dumps([
        {"type": "available_commands", "tools": ["use_tool"], "commands": []},
        {"type": "thought", "data": "planning"},
        {"type": "plan", "entries": [{"content": "make the sheet", "priority": "high", "status": "pending"}]},
        {"type": "text", "data": "Making "},
        {"type": "text", "data": "it."},
        {"type": "tool_call", "toolCallId": "g1", "title": "use_tool", "kind": "other", "status": "pending",
         "toolName": "use_tool", "rawInput": {"tool_name": "env0_gsheets_create_spreadsheet",
                                              "tool_input": {"title": "Subs"}}, "content": []},
        {"type": "tool_call_update", "toolCallId": "g1", "status": "completed", "content": [],
         "rawOutput": {"output": {"OkayOutput": "id s1"}}},
        {"type": "tool_call", "toolCallId": "g2", "title": "read", "kind": "read", "status": "pending",
         "toolName": "read_file", "rawInput": {"path": "notes.md"}, "content": []},
        {"type": "tool_call_update", "toolCallId": "g2", "status": "completed",
         "content": [{"type": "content", "content": {"type": "text", "text": "the notes"}}], "rawOutput": None},
        {"type": "usage", "usage": {"input_tokens": 1, "output_tokens": 1}},
        {"type": "end", "stopReason": "end_turn"},
    ])


def _codex_turn():
    return "\n".join(json.dumps(e) for e in [
        {"type": "thread.started", "thread_id": "t"},
        {"type": "item.completed", "item": {"id": "i1", "type": "mcp_tool_call", "server": "env0",
                                            "tool": "gsheets_create_spreadsheet", "arguments": {"title": "Subs"},
                                            "result": {"content": [{"type": "text", "text": "id s1"}]},
                                            "status": "completed"}},
        {"type": "item.completed", "item": {"id": "i2", "type": "agent_message", "text": "Made it."}},
        {"type": "turn.completed"},
    ])


def test_opencode_turns_render_with_each_call_its_result_and_the_agents_text():
    text = mg.render_trajectory(mg.normalize_trajectory(_opencode_turn()))
    assert "read gdrive_list_folder(" in text and "[]" * 200 in text  # the read's result whole: under the 20,000 cut
    assert "WRITE gsheets_create_spreadsheet(" in text and "-> id s1" in text
    assert "WRITE linear_create_comment(" in text and "-> no such issue" in text  # a failed call shows its error
    assert "AGENT SAYS: Made it." in text and "rate limited" not in text  # opencode's own error events are skipped
    calls, said = mg._work(mg.normalize_trajectory(_opencode_turn()))
    assert [c for c, _ in calls] == ["mcp__env0__gdrive_list_folder", "mcp__env0__gsheets_create_spreadsheet",
                                     "mcp__env0__linear_create_comment"]
    assert said == ["Made it."]


def test_antigravity_turns_join_each_result_to_its_call():
    text = mg.render_trajectory(mg.normalize_trajectory(_antigravity_turn()))
    assert 'WRITE gsheets_create_spreadsheet({"title": "Subs"})' in text and "-> id s1" in text
    assert "read run_command(" in text and "-> error: denied" in text
    assert text.rstrip().endswith("AGENT SAYS: Made it.")
    calls, _ = mg._work(mg.normalize_trajectory(_antigravity_turn()))
    assert calls[0] == ("mcp__env0__gsheets_create_spreadsheet", {"title": "Subs"})


def test_grok_build_turns_unwrap_use_tool_and_join_streamed_text():
    messages = mg.normalize_trajectory(_grok_turn())
    text = mg.render_trajectory(messages)
    assert text.splitlines()[0] == "AGENT SAYS: Making it."
    assert 'WRITE gsheets_create_spreadsheet({"title": "Subs"})' in text and "-> id s1" in text
    assert "read read_file(" in text and "-> the notes" in text
    assert "planning" not in text  # thoughts and plans aren't the agent's work
    calls, _ = mg._work(messages)
    assert [c for c, _ in calls] == ["mcp__env0__gsheets_create_spreadsheet", "read_file"]


def test_codex_turns_render_and_claude_code_turns_pass_through_unchanged():
    text = mg.render_trajectory(mg.normalize_trajectory(_codex_turn()))
    assert "WRITE gsheets_create_spreadsheet(" in text and "id s1" in text and "AGENT SAYS: Made it." in text
    claude = TRAJ["s3://t/1.json"]
    assert mg.normalize_trajectory(json.dumps(claude)) == claude
    assert mg.render_trajectory(mg.normalize_trajectory(json.dumps(claude))) == mg.render_trajectory(claude)



def test_text_only_antigravity_and_grok_build_turns_still_render():
    ag = json.dumps([{"type": "Text", "step_index": 0, "text": "Nothing to change; the sheet is right."}])
    assert mg.render_trajectory(mg.normalize_trajectory(ag)) == "AGENT SAYS: Nothing to change; the sheet is right."
    grok = json.dumps([{"type": "available_commands", "tools": [], "commands": []},
                       {"type": "text", "data": "All "}, {"type": "text", "data": "done."},
                       {"type": "usage", "usage": {}}, {"type": "end", "stopReason": "end_turn"}])
    assert mg.render_trajectory(mg.normalize_trajectory(grok)) == "AGENT SAYS: All done."

