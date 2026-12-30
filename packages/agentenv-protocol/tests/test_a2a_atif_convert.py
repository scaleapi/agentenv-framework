"""An agent that serves atif/1 converts through its adapter on request, with no model, env or live conversation
(``TRAJECTORY_V1.convert``): a context's recorded tasks, as its atif/1 final reads serve them, into the document a live
read serves, and a document back into a native log and, where the adapter declares ``session``, a session's files."""
from __future__ import annotations

import base64
import json
from typing import Any

import pytest
from starlette.testclient import TestClient
from test_a2a_atif_media import SHOT, _file, _path, _shooting
from test_a2a_atif_serving import NATIVE, Hooks, _atif, _ended, _read, _send, _serving, _toy

from agentenv_protocol.a2a_agent import (
    TRAJECTORY_V1,
    AgentEnvAgent,
    AgentIdentity,
    TaskRequest,
    TaskResult,
    a2a_agent,
    enable,
)
from agentenv_protocol.atif import (
    PROFILE_VERSION,
    SCHEMA_VERSION,
    AtifError,
    Native,
    RecordedTask,
    atif_adapter,
    check_adapter,
    errors_in,
    native,
    strip_profile,
    validate,
)


def _session(log: list[Any]) -> bytes:
    return "\n".join(json.dumps(record) for record in log).encode()


@atif_adapter(native_format=NATIVE, version="0.2.0", input_includes_cache=False, session=True)
class Resumes(Hooks):
    """The toy adapter, giving back its agent's messages as the native log and as the file a CLI resumes from."""

    @classmethod
    def from_atif(cls, document: dict[str, Any]) -> Native:
        log = [{"type": "say", "step": str(step["step_id"]), "text": step["message"]}
               for step in document["steps"] if step["source"] == "agent" and step.get("message")]
        return Native(log=log, session={"session.jsonl": _session(log)})


@atif_adapter(native_format=NATIVE, version="0.6.0", input_includes_cache=False, session=True)
class Promises(Hooks):
    """Declares ``session`` with no ``from_atif`` at all."""


@atif_adapter(native_format=NATIVE, version="0.4.0", input_includes_cache=False, session=True)
class Forgets(Resumes):
    """Declares ``session`` but gives back none."""

    @classmethod
    def from_atif(cls, document: dict[str, Any]) -> Native:
        return Native(log=[])


@atif_adapter(native_format=NATIVE, version="0.5.0", input_includes_cache=False)
class Quotes(Hooks):
    """Refuses a ``bad`` record, quoting it."""

    @native(type="bad")
    def bad(self, record: dict[str, Any], turn: Any) -> None:
        raise ValueError(f"can't take {record['text']!r}")


@atif_adapter(native_format=NATIVE, version="0.7.0", input_includes_cache=False)
class Unfinished(Hooks):
    """Has a record its handler doesn't take yet, and no ``from_atif``."""

    @native(type="todo")
    def todo(self, record: dict[str, Any], turn: Any) -> None:
        raise NotImplementedError("todo records aren't converted yet")


def _params(client: TestClient) -> dict[str, Any]:
    card = client.get("/.well-known/agent-card.json").json()
    [trajectory] = [ext for ext in card["capabilities"]["extensions"] if ext["uri"] == TRAJECTORY_V1.uri]
    return trajectory["params"]


def _convert(client: TestClient, **payload: Any) -> Any:
    return client.post("/ext/trajectory/convert", json=payload)


def _play(client: TestClient, *prompts: str) -> list[str]:
    tasks = []
    for index, prompt in enumerate(prompts):
        tasks.append(_send(client, prompt, f"m-{index}"))
        _ended(client, tasks[-1])
    return tasks


def _recorded(client: TestClient, tasks: list[str]) -> list[dict[str, Any]]:
    """Each task as a worker keeps it from the task's final reads: its turn context, native log and aux log."""
    recorded = []
    for task_id in tasks:
        served = _atif(client, task_id=task_id)
        recorded.append({"turn": served["turn_context"], "native": _read(client, task_id=task_id).json()["trajectory"],
                         "aux": served["aux"]})
    return recorded


def test_the_card_offers_convert_and_says_whether_a_document_seeds_a_session() -> None:
    params = {}
    for name, agent in (("hooks", _toy()), ("resumes", _toy(atif=Resumes)), ("native", _toy(atif=None))):
        with _serving(agent) as client:
            params[name] = _params(client)
    assert "convert" in params["hooks"]["methods"] and "atif_session" not in params["hooks"]
    assert "convert" in params["resumes"]["methods"] and params["resumes"]["atif_session"] is True
    assert "convert" not in params["native"]["methods"] and "atif_session" not in params["native"]


def test_a_contexts_recorded_tasks_convert_to_the_document_a_live_read_served() -> None:
    with _serving(_toy()) as client:
        tasks = _play(client, "hooks t1", "work t2")
        live = _atif(client, task_id=tasks[1])["trajectory"]
        recorded = _recorded(client, tasks)
        answer = _convert(client, tasks=recorded, trajectory_id=live["trajectory_id"])
        first = _convert(client, tasks=recorded[:1], trajectory_id=live["trajectory_id"]).json()["trajectory"]
        unnamed = _convert(client, tasks=recorded).json()["trajectory"]
    assert answer.status_code == 200, answer.text
    assert answer.json() == {"trajectory": live, "media": {}, "schema_version": SCHEMA_VERSION,
                             "profile_version": PROFILE_VERSION, "adapter_version": "0.1.0"}
    assert errors_in(validate(live)) == []
    # The first task alone converts to the document as it stood when that task ended.
    assert live["steps"][:len(first["steps"])] == first["steps"]
    # Naming no trajectory id, the document carries none.
    assert {**unnamed, "trajectory_id": live["trajectory_id"]} == live and "trajectory_id" not in unnamed


def test_a_conversion_gives_back_the_media_files_the_adapter_stored_by_path() -> None:
    with _serving(_shooting()) as client:
        task_id = _send(client, "shoot", "m-1", extra_parts=[_file(SHOT, "image/png")])
        _ended(client, task_id)
        live = _atif(client, task_id=task_id)["trajectory"]
        body = _convert(client, tasks=_recorded(client, [task_id]), trajectory_id=live["trajectory_id"]).json()
    assert body["trajectory"] == live
    assert {path: base64.b64decode(data) for path, data in body["media"].items()} == {_path(SHOT, ".png"): SHOT}


def test_a_conversion_is_scrubbed_as_a_live_read_is(monkeypatch: pytest.MonkeyPatch) -> None:
    key = "sk-model-key-0123456789"
    monkeypatch.setenv("LITELLM_API_KEY", key)
    with _serving(_toy()) as client:
        recorded = _recorded(client, _play(client, "work t1"))
        recorded[0]["native"][0]["text"] = f"the key is {key}"
        body = _convert(client, tasks=recorded).json()
    assert body["trajectory"]["steps"][1]["message"] == f"the key is [redacted:{len(key)}]"
    assert key not in json.dumps(body)


def test_a_document_converts_back_to_a_native_log_and_a_sessions_files() -> None:
    with _serving(_toy(atif=Resumes)) as client:
        live = _atif(client, task_id=_play(client, "work t1")[0])["trajectory"]
        answer = _convert(client, document=strip_profile(live))
    assert answer.status_code == 200, answer.text
    log = [{"type": "say", "step": "2", "text": "t1: listing"}, {"type": "say", "step": "3", "text": "t1: two files"}]
    assert answer.json() == {"log": log, "adapter_version": "0.2.0",
                             "session": {"session.jsonl": base64.b64encode(_session(log)).decode()}}


def test_a_final_answer_holding_a_secret_converts_to_the_live_document() -> None:
    """The served turn context has the final answer scrubbed and the native log has it raw; compared as the reader is
    served both, the answer that repeats the last message adds no step offline, as it added none live."""
    secret = "sk-registered-0123456789"

    @a2a_agent(identity=AgentIdentity(name="repeats", description="test", version="1"),
               extensions=(enable(TRAJECTORY_V1, live=True, native=NATIVE, atif=Hooks),))
    class Repeats(AgentEnvAgent):
        async def run(self, request: TaskRequest) -> TaskResult:
            self.register_secret(secret)
            request.trajectory.append({"type": "say", "step": "s1", "text": f"the key is {secret}"})
            return TaskResult.text(f"the key is {secret}")

    with _serving(Repeats()) as client:
        tasks = _play(client, "say it")
        live = _atif(client, task_id=tasks[0])["trajectory"]
        body = _convert(client, tasks=_recorded(client, tasks), trajectory_id=live["trajectory_id"]).json()
    assert [step["source"] for step in live["steps"]] == ["user", "agent"]
    assert body["trajectory"] == live


def test_a_conversion_error_quoting_a_secret_leaves_it_out(monkeypatch: pytest.MonkeyPatch) -> None:
    key = "sk-model-key-0123456789"
    monkeypatch.setenv("LITELLM_API_KEY", key)
    with _serving(_toy(atif=Quotes)) as client:
        recorded = _recorded(client, _play(client, "work t1"))
        recorded[0]["native"].append({"type": "bad", "text": f"the key is {key}"})
        answer = _convert(client, tasks=recorded)
    assert answer.status_code == 422
    assert answer.json()["error"]["message"] == (
        f"Quotes couldn't convert the tasks: ValueError: can't take 'the key is [redacted:{len(key)}]'")


def test_an_adapter_without_from_atif_says_so() -> None:
    with _serving(_toy()) as client:
        answer = _convert(client, document=_atif(client, task_id=_play(client, "work t1")[0])["trajectory"])
    assert answer.status_code == 400
    assert answer.json()["error"]["code"] == "from_atif_unsupported"
    assert answer.json()["error"]["message"] == "Hooks doesn't convert ATIF back to its native format"


def test_a_handler_not_implemented_fails_the_conversion_and_only_from_atif_is_unsupported() -> None:
    with _serving(_toy(atif=Unfinished)) as client:
        recorded = _recorded(client, _play(client, "work t1"))
        recorded[0]["native"].append({"type": "todo"})
        tasks = _convert(client, tasks=recorded)
        document = _convert(client, document={"steps": []})
    assert tasks.status_code == 422 and tasks.json()["error"] == {
        "code": "conversion_failed", "retryable": False, "applied": "no",
        "message": "Unfinished couldn't convert the tasks: NotImplementedError: todo records aren't converted yet"}
    assert document.status_code == 400 and document.json()["error"]["code"] == "from_atif_unsupported"


def test_records_the_adapter_cant_take_fail_the_conversion_not_the_agent() -> None:
    with _serving(_toy()) as client:
        recorded = _recorded(client, _play(client, "hooks t1"))
        unmatched = json.loads(json.dumps(recorded))
        unmatched[0]["native"].insert(0, {"type": "result", "out": "a result naming no call"})
        misplaced = json.loads(json.dumps(recorded))
        misplaced[0]["aux"][0]["after"] = len(misplaced[0]["native"]) + 1
        answers = [_convert(client, tasks=tasks) for tasks in (unmatched, misplaced)]
        after = _send(client, "work t2", "m-after")
        _ended(client, after)
        served = _atif(client, task_id=after)["trajectory"]
    for answer, error in zip(answers, ("KeyError", "IndexError")):
        assert answer.status_code == 422, answer.text
        assert answer.json()["error"]["code"] == "conversion_failed"
        assert answer.json()["error"]["message"].startswith(f"Hooks couldn't convert the tasks: {error}")
    assert errors_in(validate(served)) == []


@pytest.mark.parametrize("payload", [
    {"tasks": []},
    {"tasks": [{"turn": {"index": 0}, "native": []}]},
    {"tasks": [], "document": {"steps": []}},
    {},
])
def test_a_request_that_is_neither_conversion_is_refused(payload: dict[str, Any]) -> None:
    with _serving(_toy()) as client:
        answer = _convert(client, **payload)
    assert answer.status_code == 400, answer.text


def test_an_agent_without_an_adapter_doesnt_serve_convert() -> None:
    with _serving(_toy(atif=None)) as client:
        answer = _convert(client, document={"steps": []})
    assert answer.status_code == 404


def test_the_kit_checks_a_session_against_the_adapters_declaration() -> None:
    with _serving(_toy()) as client:
        served = json.dumps(_recorded(client, _play(client, "work t1", "hooks t2")))
    findings = {}
    for adapter in (Resumes, Forgets, Promises, Hooks):
        # Hooks takes the text out of the aux record it's handed, so each run gets its own records.
        recorded = [RecordedTask.from_served(task["turn"], task["native"], task["aux"]) for task in json.loads(served)]
        findings[adapter.__name__] = [(f.rule, f.severity) for f in check_adapter(adapter, recorded).findings]
    assert findings == {"Resumes": [], "Forgets": [("kit-session", "error")], "Promises": [("kit-session", "error")],
                        "Hooks": [("kit-from-atif", "warning")]}


def test_atif_adapter_takes_session_as_true_or_false() -> None:
    with pytest.raises(AtifError, match="session is true or false"):
        atif_adapter(native_format=NATIVE, version="1", input_includes_cache=False, session="yes")
