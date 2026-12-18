"""A stored run's native trajectories renormalized through an agent's atif/1 adapter, offline, against an SDK agent served
in process: each A2A context becomes one document stamped with the adapter's version, however many prompt steps it ran
across, redacted, with no time the native records didn't give, stored beside the run's native copies with a record of
what was done; a context a run kept no native of is refused; and the export writes the renormalized copies out."""
from __future__ import annotations

import contextlib
import json
from datetime import datetime, timezone
from types import SimpleNamespace
from typing import Any

import httpx
import pytest
from agentenv_protocol.a2a_agent import (
    TRAJECTORY_V1,
    AgentEnvAgent,
    AgentIdentity,
    TaskRequest,
    TaskResult,
    a2a_agent,
    enable,
)
from agentenv_protocol.atif import Adapter, atif_adapter, errors_in, native, profile_of, validate

import agent_env.trajectory.renormalize as renormalize_module
from agent_env.a2a_agent.a2a_agent import DeployedA2AAgent
from agent_env.a2a_agent.offline import OfflineAdapter
from agent_env.config import configure, get_config
from agent_env.store.base import ObjectAlreadyExistsError
from agent_env.task_step.context import DeployedAgent, PromptResponse, TaskStepContext
from agent_env.task_step.task_steps.always_on_ends import ALWAYS_ON_KEY
from agent_env.task_step.task_steps.always_on_prompts import kept_chars, kept_parts, turn_text
from agent_env.trajectory import (
    RENORMALIZED,
    TRAJECTORY,
    export_copies,
    native_contexts,
    renormalize_run,
    renormalized_copies,
)
from tst.unit.task_step.prompt_agent_rig import AGENT_URL, card_of, route_clients
from tst.util.granting_object_store import GrantingObjectStore

NATIVE = "renorm-events/1"
ADAPTER_VERSION = "3.4.0"
MODEL_KEY = "sk-live-model-key-0123456789"


@atif_adapter(native_format=NATIVE, version=ADAPTER_VERSION, input_includes_cache=False)
class _Events(Adapter):
    """Each native record a spoken step; a ``bad`` record refuses the context."""

    @native(type="say")
    def say(self, record: dict, turn: Any) -> None:
        turn.step(key=record["step"], llm_call_count=1)
        turn.message(step=record["step"], text=record["text"])

    @native(type="bad")
    def bad(self, record: dict, turn: Any) -> None:
        raise ValueError("this record can't be converted")


def _app():
    @a2a_agent(identity=AgentIdentity(name="solver", description="test", version="1"),
               extensions=(enable(TRAJECTORY_V1, live=True, native=NATIVE, atif=_Events),))
    class Agent(AgentEnvAgent):
        async def run(self, request: TaskRequest) -> TaskResult:
            return TaskResult.text("unused")

    return Agent().create_app()


@pytest.fixture
def store(tmp_path, monkeypatch) -> GrantingObjectStore:
    store = GrantingObjectStore(str(tmp_path / "store"))
    configure(object_store=store)
    app = _app()
    route_clients(monkeypatch, httpx.ASGITransport(app=app))
    deployed = DeployedA2AAgent(agent_id="@local/solver", agent_version=7, a2a_url=AGENT_URL, sandbox_id="sb",
                                agent_card=card_of(app))
    asked: list[Any] = []

    @contextlib.asynccontextmanager
    async def offline(agent, *, sandbox_type=None):
        asked.append((agent, sandbox_type))
        yield OfflineAdapter(deployed)

    monkeypatch.setattr(renormalize_module, "offline_adapter", offline)
    monkeypatch.setattr(renormalize_module, "get_a2a_agent_instance_store",
                        lambda: SimpleNamespace(get=lambda instance_id: SimpleNamespace(agent_id=f"@local/{instance_id}")))
    monkeypatch.setattr(renormalize_module.A2AAgent, "get",
                        classmethod(lambda cls, agent_id, version=None: SimpleNamespace(id=agent_id, version=version or 9)))
    store.asked = asked
    return store


def _native(store: GrantingObjectStore, task: str, records: list[dict]) -> str:
    return store.put(f"runs/solve/trajectory-{task}.json", json.dumps(records).encode(), allow_overwrite=True)


def _response(store: GrantingObjectStore, context_id: str | None, turns: dict[str, list[dict]], *,
              agent: str = "solver", formats: list[str | None] | None = None, error: str | None = None) -> PromptResponse:
    urls = [_native(store, task, records) for task, records in turns.items()]
    return PromptResponse(
        prompt_id="solve", response="all done", prompt_text="first ask", agent_name=agent, a2a_context_id=context_id,
        source_agent_per_turn_prompt_parts=[None] + [[{"kind": "text", "text": f"then {task}"}] for task in list(turns)[1:]],
        target_agent_per_turn_trajectory_object_urls=urls, error_type=error, error_message=error,
        target_agent_per_turn_trajectories=[{"format": fmt, "atif": None}
                                            for fmt in (formats or [NATIVE] * len(urls))])


def _context(*responses: PromptResponse, user_overrides: dict | None = None) -> TaskStepContext:
    return TaskStepContext(
        prompt_responses=list(responses),
        deployed_agents=[DeployedAgent(agent_name="solver", api_url=AGENT_URL, instance_id="solver-agent",
                                       control_token="control-token-0123456789")],
        metadata={"user_overrides": user_overrides or {}})


def _say(step: str, text: str) -> dict:
    return {"type": "say", "step": step, "text": text}


def _stored(store: GrantingObjectStore, entry) -> dict:
    return json.loads(store.get(entry.url))


@pytest.mark.asyncio
async def test_a_contexts_turns_become_one_document_stamped_with_the_adapters_version_beside_the_native(store):
    context = _context(_response(store, "ctx-1", {"t1": [_say("a", "looking")], "t2": [_say("b", "found it")]}))
    [entry], refused = await renormalize_run("run-1", context)
    assert refused == [] and entry.status == "valid" and entry.turns == 2
    assert entry.adapter_version == ADAPTER_VERSION
    assert f"atif/instance_id=run-1/solver/{RENORMALIZED}/{entry.attempt}/" in entry.url
    document = _stored(store, entry)
    assert profile_of(document)["adapter"]["version"] == ADAPTER_VERSION
    assert errors_in(validate(document)) == []
    users = [step for step in document["steps"] if step["source"] == "user"]
    assert [step["message"] for step in users] == ["first ask", "then t2"]
    assert [profile_of(step)["task_id"] for step in users] == ["t1", "t2"]
    agents = [step["message"] for step in document["steps"] if step["source"] == "agent"]
    assert agents[:2] == ["looking", "found it"]
    prefix = get_config().get_artifact_key_prefix()
    record = json.loads(store.read(f"{prefix}atif/instance_id=run-1/solver/{RENORMALIZED}/{entry.attempt}.json"))
    assert (record["agent_id"], record["agent_version"], record["attempt"]) == ("@local/solver-agent", 9, entry.attempt)
    assert [(item["status"], item["adapter_version"]) for item in record["contexts"]] == [("valid", ADAPTER_VERSION)]
    assert store.asked[0][0].version == 9


@pytest.mark.asyncio
async def test_the_version_asked_for_is_the_one_deployed(store):
    context = _context(_response(store, "ctx-1", {"t1": [_say("a", "hi")]}))
    await renormalize_run("run-1", context, agent_version=4, sandbox_type="local")
    [(agent, sandbox)] = store.asked
    assert (agent.version, sandbox) == (4, "local")


@pytest.mark.asyncio
async def test_a_context_run_across_prompt_steps_after_a_restart_renormalizes_into_one_document(store):
    first = _response(store, "ctx-1", {"t1": [_say("a", "before the restart")]})
    second = _response(store, "ctx-1", {"t2": [_say("b", "after the restart")]})
    [entry], _ = await renormalize_run("run-1", _context(first, second))
    assert entry.turns == 2
    messages = [step["message"] for step in _stored(store, entry)["steps"] if step["source"] == "agent"]
    assert messages.index("before the restart") < messages.index("after the restart")


@pytest.mark.asyncio
async def test_a_secret_the_sdk_redacts_live_is_redacted_in_the_renormalized_copy(store):
    records = [_say("a", f"the key is {MODEL_KEY} and the token control-token-0123456789")]
    context = _context(_response(store, "ctx-1", {"t1": records}), user_overrides={"litellm_api_key": "env:Y11_KEY"})
    with pytest.MonkeyPatch.context() as patch:
        patch.setenv("Y11_KEY", MODEL_KEY)
        [entry], _ = await renormalize_run("run-1", context)
    text = store.get(entry.url).decode()
    assert MODEL_KEY not in text and "control-token-0123456789" not in text
    assert entry.redacted == {"run-secret": 2}


@pytest.mark.asyncio
async def test_a_run_stored_without_aux_logs_leaves_times_absent(store):
    [entry], _ = await renormalize_run("run-1", _context(_response(store, "ctx-1", {"t1": [_say("a", "hi")]})))
    document = _stored(store, entry)
    assert all("timestamp" not in step for step in document["steps"])


@pytest.mark.asyncio
async def test_contexts_the_run_kept_no_native_of_are_refused_and_the_rest_renormalized(store):
    prescribed = _response(store, "ctx-atif", {"t1": [_say("a", "x")], "t2": [_say("b", "y")]},
                           formats=[NATIVE, "atif/1"])
    nameless = _response(store, None, {"t3": [_say("c", "z")]})
    fine = _response(store, "ctx-ok", {"t4": [_say("d", "w")]})
    done, refused = await renormalize_run("run-1", _context(prescribed, nameless, fine))
    assert [entry.context_id for entry in done] == ["ctx-ok"]
    reasons = {entry.context_id: entry.reason for entry in refused}
    assert "turn 2 was stored as its atif/1 copy" in reasons["ctx-atif"]
    assert "recorded no A2A context id" in reasons[None]


@pytest.mark.asyncio
async def test_a_context_its_adapter_refuses_or_whose_records_dont_read_fails_and_the_rest_go_on(store):
    refused_by_adapter = _response(store, "ctx-bad", {"t1": [{"type": "bad"}]})
    unreadable = _response(store, "ctx-unread", {"t2": [_say("a", "x")]})
    store.put("runs/solve/trajectory-t2.json", b"{not json", allow_overwrite=True)
    fine = _response(store, "ctx-ok", {"t3": [_say("b", "y")]})
    done, _ = await renormalize_run("run-1", _context(refused_by_adapter, unreadable, fine))
    status = {entry.context_id: (entry.status, entry.reason) for entry in done}
    assert status["ctx-ok"] == ("valid", None)
    assert status["ctx-bad"][0] == "failed" and status["ctx-unread"][0] == "failed"


@pytest.mark.asyncio
async def test_an_agent_the_run_recorded_no_deployment_of_is_refused_whole(store):
    context = _context(_response(store, "ctx-1", {"t1": [_say("a", "x")]}, agent="stranger"))
    done, refused = await renormalize_run("run-1", context)
    assert done == [] and [entry.agent for entry in refused] == ["stranger"]
    assert "recorded no deployment of 'stranger'" in refused[0].reason


@pytest.mark.asyncio
async def test_the_export_writes_the_renormalized_copies_out(store, tmp_path):
    context = _context(_response(store, "ctx-1", {"t1": [_say("a", "hi")], "t2": [_say("b", "bye")]}))
    [entry], _ = await renormalize_run("run-1", context)
    copies = renormalized_copies("run-1", context, entry.attempt)
    assert list(copies["agents"]) == ["solver"]
    [trial] = export_copies(copies, tmp_path / "out").trials
    assert trial.errors == [] and trial.session_id == "ctx-1"
    assert json.loads((trial.folder / "agent" / TRAJECTORY).read_text())["trajectory_id"] == _stored(
        store, entry)["trajectory_id"]
    with pytest.raises(ValueError, match="no renormalize attempt 0.0.1"):
        renormalized_copies("run-1", context, "0.0.1")


def test_native_contexts_group_turns_by_agent_and_context_in_run_order(store):
    first = _response(store, "ctx-1", {"t1": [], "t2": []})
    other = _response(store, "ctx-2", {"t3": []})
    again = _response(store, "ctx-1", {"t4": []}, error="boom")
    found, refused = native_contexts(_context(first, other, again))
    assert refused == []
    assert [(entry.context_id, [turn.task_id for turn in entry.turns]) for entry in found] == [
        ("ctx-1", ["t1", "t2", "t4"]), ("ctx-2", ["t3"])]
    turns = found[0].turns
    assert [turn.final for turn in turns] == [None, ["all done"], None]
    assert turns[2].error == {"kind": "agent_error", "message": "boom"}
    assert [turn.inbound for turn in turns] == [["first ask"], ["then t2"], ["first ask"]]


def _always_on(store: GrantingObjectStore, prompts: list[list[dict]], *, timeline=lambda events: events,
               record: dict | None = None) -> TaskStepContext:
    """A run of an always_on step (``week``) that sent ``prompts``, one per turn: its prompt response keeps each cut,
    and its stored timeline (``timeline`` of the events as the step logs them) keeps each whole."""
    kept, events = [], [{"event": "start"}]
    for number, parts in enumerate(prompts, 1):
        kept.append(kept_parts(parts, kept_chars(kept)))
        events += [{"event": "wake", "n": number, **turn_text(parts)}, {"event": "agent_turn_end", "n": number}]
    urls = [_native(store, f"w{number}", [_say(f"s{number}", f"answer {number}")])
            for number in range(1, len(prompts) + 1)]
    response = PromptResponse(
        prompt_id="ask", response="all done", prompt_text="first ask", agent_name="solver", a2a_context_id="ctx-ao",
        step_id="week", source_agent_per_turn_prompt_parts=kept, target_agent_per_turn_trajectory_object_urls=urls,
        target_agent_per_turn_trajectories=[{"format": NATIVE, "atif": None} for _ in urls])
    if record is None:
        record = {"object_url": store.put("always_on_timeline/week.json",
                                          json.dumps({"timeline": timeline(events)}).encode(), allow_overwrite=True)}
    context = _context(response)
    context.metadata[ALWAYS_ON_KEY] = {"week": record}
    return context


def _users(store: GrantingObjectStore, entry) -> list[str]:
    return [step["message"] for step in _stored(store, entry)["steps"] if step["source"] == "user"]


@pytest.mark.asyncio
async def test_an_always_on_turn_whose_prompt_its_step_kept_cut_has_its_whole_prompt_from_the_run_s_timeline(store):
    long = "news: " + "y" * 6_000 + "\nend of the alert"
    context = _always_on(store, [[{"kind": "text", "text": "the rules"}, {"kind": "text", "text": long}],
                                 [{"kind": "text", "text": "a short wake"}]])
    [entry], refused = await renormalize_run("run-1", context)
    assert refused == [] and entry.status == "valid" and entry.turns == 2
    assert _users(store, entry) == [f"the rules\n\n{long}", "a short wake"]
    assert (entry.prompts_cut, entry.prompts_joined) == ([], [])
    assert (_record_of(store, entry)["contexts"][0]["prompts_cut"], _record_of(store, entry)["contexts"][0][
        "prompts_joined"]) == ([], [])


@pytest.mark.asyncio
async def test_a_turn_the_run_s_timeline_has_no_event_for_keeps_its_cut_prompt_and_the_record_names_it(store):
    first, last = "a" * 5_000, "b" * 5_000
    context = _always_on(store, [[{"kind": "text", "text": first}], [{"kind": "text", "text": last}]],
                         timeline=lambda events: events[:3])  # the run's timeline stops before its last wake
    [entry], _ = await renormalize_run("run-1", context)
    assert entry.status == "valid" and _users(store, entry) == [first, "b" * 4_000 + "… (cut)"]
    cut = [{"turn": 2, "reason": "the run's timeline has no event for it"}]
    assert entry.prompts_cut == cut and _record_of(store, entry)["contexts"][0]["prompts_cut"] == cut


@pytest.mark.asyncio
async def test_a_run_whose_timeline_wasn_t_stored_or_doesn_t_read_names_each_cut_turn(store):
    prompts = [[{"kind": "text", "text": "short"}], [{"kind": "text", "text": "c" * 5_000}]]
    unstored = _always_on(store, prompts, record={"timeline_store_error": "OSError: bucket gone", "timeline_tail": []})
    [entry], _ = await renormalize_run("run-1", unstored)
    assert entry.prompts_cut == [{"turn": 2, "reason": "the run's timeline wasn't stored (OSError: bucket gone)"}]
    gone = _always_on(store, prompts, record={"object_url": store.object_url("always_on_timeline/gone.json")})
    [entry], _ = await renormalize_run("run-1", gone)
    [cut] = entry.prompts_cut
    assert cut["turn"] == 2 and cut["reason"].startswith("the run's timeline doesn't read: ")
    assert _users(store, entry) == ["short", "c" * 4_000 + "… (cut)"]


@pytest.mark.asyncio
@pytest.mark.parametrize("timeline", [[None], "a text", {"wake": 1}, 5], ids=["null_event", "text", "object", "number"])
async def test_a_timeline_stored_in_another_shape_names_each_cut_turn_and_the_context_still_renormalizes(store,
                                                                                                         timeline):
    prompts = [[{"kind": "text", "text": "short"}], [{"kind": "text", "text": "c" * 5_000}]]
    [entry], refused = await renormalize_run("run-1", _always_on(store, prompts, timeline=lambda events: timeline))
    assert refused == [] and entry.status == "valid"
    [cut] = entry.prompts_cut
    assert cut["turn"] == 2 and cut["reason"].startswith("the run's timeline doesn't read: ")
    assert _users(store, entry) == ["short", "c" * 4_000 + "… (cut)"]


@pytest.mark.asyncio
async def test_a_timeline_stored_before_it_kept_lengths_gives_a_cut_prompt_s_text_as_one(store):
    def without_lengths(events):
        return [{key: value for key, value in event.items() if key != "text_lengths"} for event in events]

    context = _always_on(store, [[{"kind": "text", "text": "rules"}, {"kind": "text", "text": "d" * 5_000}]],
                         timeline=without_lengths)
    [entry], _ = await renormalize_run("run-1", context)
    assert _users(store, entry) == ["rules\n" + "d" * 5_000]
    assert (entry.prompts_cut, entry.prompts_joined) == ([], [1])


def _record_of(store: GrantingObjectStore, entry) -> dict:
    prefix = get_config().get_artifact_key_prefix()
    return json.loads(store.read(f"{prefix}atif/instance_id=run-1/{entry.agent}/{RENORMALIZED}/{entry.attempt}.json"))


@pytest.mark.asyncio
async def test_contexts_whose_ids_name_the_same_safe_file_keep_documents_of_their_own(store, tmp_path):
    context = _context(_response(store, "review/a", {"t1": [_say("a", "first")]}),
                       _response(store, "review:a", {"t2": [_say("b", "second")]}))
    done, _ = await renormalize_run("run-1", context)
    assert len({entry.url for entry in done}) == 2
    trials = export_copies(renormalized_copies("run-1", context, done[0].attempt), tmp_path / "out").trials
    assert sorted(trial.session_id for trial in trials) == ["review/a", "review:a"]


@pytest.mark.asyncio
async def test_an_attempt_exports_its_own_documents_and_not_an_earlier_attempts(store, tmp_path):
    context = _context(_response(store, "ctx-1", {"t1": [_say("a", "hi")]}))
    [first], _ = await renormalize_run("run-1", context)
    store.put("runs/solve/trajectory-t1.json", b"{not json", allow_overwrite=True)
    [second], _ = await renormalize_run("run-1", context)
    assert (first.status, second.status) == ("valid", "failed") and second.attempt != first.attempt
    assert export_copies(renormalized_copies("run-1", context, second.attempt), tmp_path / "second").trials == []
    assert [item["status"] for item in _record_of(store, second)["contexts"]] == ["failed"]
    [trial] = export_copies(renormalized_copies("run-1", context, first.attempt), tmp_path / "first").trials
    assert trial.session_id == "ctx-1"


@pytest.mark.asyncio
async def test_every_contexts_outcome_is_recorded_a_failed_ones_with_its_reason(store):
    context = _context(_response(store, "ctx-bad", {"t1": [{"type": "bad"}]}),
                       _response(store, "ctx-ok", {"t2": [_say("a", "hi")]}))
    done, _ = await renormalize_run("run-1", context)
    record = _record_of(store, done[0])
    outcomes = {item["context_id"]: (item["status"], item["reason"] is not None) for item in record["contexts"]}
    assert outcomes == {"ctx-bad": ("failed", True), "ctx-ok": ("valid", False)}


@pytest.mark.asyncio
async def test_a_context_the_agent_never_answers_fails_alone_and_a_deploy_that_fails_refuses_its_agent(store,
                                                                                                       monkeypatch):
    real = renormalize_module.offline_adapter

    @contextlib.asynccontextmanager
    async def flaky(agent, *, sandbox_type=None):
        if agent.id.endswith("helper-agent"):
            raise RuntimeError("image pull failed")
        async with real(agent, sandbox_type=sandbox_type) as adapter:
            to_atif = adapter.to_atif

            async def answer(tasks, *, trajectory_id=None):
                if tasks[0]["turn"]["context_id"] == "ctx-slow":
                    raise httpx.ReadTimeout("no answer in 600 s")
                return await to_atif(tasks, trajectory_id=trajectory_id)

            adapter.to_atif = answer
            yield adapter

    monkeypatch.setattr(renormalize_module, "offline_adapter", flaky)
    context = _context(_response(store, "ctx-slow", {"t1": [_say("a", "x")]}),
                       _response(store, "ctx-ok", {"t2": [_say("b", "y")]}),
                       _response(store, "ctx-helper", {"t3": [_say("c", "z")]}, agent="helper"))
    context.deployed_agents.append(DeployedAgent(agent_name="helper", api_url=AGENT_URL, instance_id="helper-agent"))
    done, refused = await renormalize_run("run-1", context)
    status = {entry.context_id: (entry.status, entry.reason) for entry in done}
    assert status["ctx-ok"] == ("valid", None)
    assert status["ctx-slow"] == ("failed", "ReadTimeout: no answer in 600 s")
    assert [(entry.agent, entry.context_id) for entry in refused] == [("helper", "ctx-helper")]
    assert "the agent's deploy failed: RuntimeError: image pull failed" in refused[0].reason


@pytest.mark.asyncio
async def test_an_attempt_never_writes_over_another_attempts_document(store, monkeypatch):
    context = _context(_response(store, "ctx-1", {"t1": [_say("a", "first")]}))
    monkeypatch.setattr(renormalize_module.secrets_module, "token_hex", lambda n: "same")
    moment = datetime(2026, 12, 17, 3, 0, tzinfo=timezone.utc)
    monkeypatch.setattr(renormalize_module, "datetime", type("Frozen", (), {"now": staticmethod(lambda tz=None: moment)}))
    [first], _ = await renormalize_run("run-1", context)
    stored = store.get(first.url)
    _native(store, "t1", [_say("a", "second")])
    with pytest.raises(ObjectAlreadyExistsError):
        await renormalize_run("run-1", context)
    assert store.get(first.url) == stored


@pytest.mark.asyncio
async def test_latest_names_the_newest_attempt(store, tmp_path):
    context = _context(_response(store, "ctx-1", {"t1": [_say("a", "first")]}))
    [first], _ = await renormalize_run("run-1", context)
    _native(store, "t1", [_say("a", "second")])
    [second], _ = await renormalize_run("run-1", context)
    assert first.attempt < second.attempt
    latest = renormalized_copies("run-1", context, "latest")
    assert latest == renormalized_copies("run-1", context, second.attempt)
    [trial] = export_copies(latest, tmp_path / "out").trials
    agent_steps = json.loads((trial.folder / "agent" / TRAJECTORY).read_text())["steps"]
    assert "second" in [step.get("message") for step in agent_steps]


@pytest.mark.asyncio
async def test_the_run_scope_is_the_instances_and_an_agent_name_may_hold_a_slash(store, monkeypatch, tmp_path):
    scoped = []
    real = renormalize_module.run_scope

    @contextlib.contextmanager
    def recording(owner_id):
        scoped.append(owner_id)
        with real(owner_id):
            yield

    monkeypatch.setattr(renormalize_module, "run_scope", recording)
    context = _context(_response(store, "ctx-1", {"t1": [_say("a", "hi")]}, agent="team/solver"))
    context.deployed_agents.append(DeployedAgent(agent_name="team/solver", api_url=AGENT_URL, instance_id="team"))
    [entry], _ = await renormalize_run("@local/x/run-1", context)
    copies = renormalized_copies("@local/x/run-1", context, "latest")
    assert scoped == ["@local/x/run-1", "@local/x/run-1"]
    assert list(copies["agents"]) == ["team/solver"]
    [trial] = export_copies(copies, tmp_path / "out").trials
    assert trial.session_id == "ctx-1" and trial.errors == []
