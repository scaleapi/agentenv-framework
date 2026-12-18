"""prompt_agent: generic capture of an agent's StructuredOutput from its terminal response.

The agent harness flattens structured_output to a JSON string in the response text, so the
capture is a tolerant parse. It must be a no-op (None) for free-text replies, so the many
other prompt_agent users are unaffected."""

import asyncio
import json
from collections.abc import Callable
from datetime import UTC, datetime, timedelta
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import httpx
import pytest
from agentenv_protocol.a2a_agent import (
    TRAJECTORY_V1,
    TaskObjectTrajectoryRequest,
    TaskTrajectoryRequest,
    build_registry,
    enable,
)
from agentenv_protocol.transfers import HttpPutGrant

from agent_env.a2a_agent.object_transfer import DEFAULT_TRAJECTORY_MAX_BYTES
from agent_env.config import configure
from agent_env.store.object_store import LocalFilesystemObjectStore
from agent_env.task_step.context import DeployedAgent, PromptResponse, StepContextError, TaskStepContext
from agent_env.task_step.scrub import ScrubRegistry
from agent_env.task_step.snapshot_utils import agent_state_capture
from agent_env.task_step.task_steps import prompt_agent as pa
from agent_env.task_step.task_steps.prompt_agent import (
    PromptAgentTaskStep,
    _duplicates_prompt_text,
    _parse_structured_output,
    is_prompt_step,
)
from tst.util.fake_a2a import FakeA2AAgents


def test_parses_pure_json_object():
    out = _parse_structured_output(
        '{"status":"success","artifacts":{"gold_patch":"/app/patches/gold_patch.diff"}}'
    )
    assert out["status"] == "success"
    assert out["artifacts"]["gold_patch"].endswith("gold_patch.diff")


def test_strips_json_code_fence():
    assert _parse_structured_output('```json\n{"a": 1}\n```') == {"a": 1}
    assert _parse_structured_output('```json{"a": 1}```') == {"a": 1}


def test_none_for_non_object_responses():
    # free text, a JSON array (not an object), and empty/whitespace all yield None -> no capture
    assert _parse_structured_output("I refactored the repo and zipped the harbor.") is None
    assert _parse_structured_output("[1, 2, 3]") is None
    assert _parse_structured_output("") is None
    assert _parse_structured_output("   \n  ") is None


def test_tolerates_surrounding_whitespace():
    assert _parse_structured_output('  \n {"x": true}\n ') == {"x": True}


def test_extracts_object_embedded_in_prose():
    # the harness may emit the structured_output alongside other text blocks
    assert _parse_structured_output('Done. Here is the result:\n{"status": "success"}') == {"status": "success"}
    assert _parse_structured_output('{"status": "success"}\n\nLet me know if you need anything else.') == {"status": "success"}
    # nested objects survive (raw_decode balances braces)
    assert _parse_structured_output('prefix {"a": {"b": 1}} suffix') == {"a": {"b": 1}}
    # an earlier JSON-looking snippet in prose must NOT win over the real (last) output
    assert _parse_structured_output(
        'considered {"foo": 1} but produced:\n{"status": "ok"}'
    ) == {"status": "ok"}


# _duplicates_prompt_text: turn-0 dedup of source_agent_per_turn_prompt_parts vs
# prompt_text. Only the exact prompt-mode shape — a single text part whose
# text equals prompt_text — is a duplicate; anything else must be stored verbatim.


def test_duplicate_when_single_text_part_equals_prompt_text():
    prompt = "Fix the bug in /inputs/main.py\n\ndata:image/png;base64,iVBORw0KGgo..."
    assert _duplicates_prompt_text([{"kind": "text", "text": prompt}], prompt) is True


def test_not_duplicate_without_prompt_text():
    # parts-mode steps persist prompt_text=None — nothing to dedup against
    assert _duplicates_prompt_text([{"kind": "text", "text": "hello"}], None) is False


def test_not_duplicate_for_different_text():
    assert _duplicates_prompt_text([{"kind": "text", "text": "hello"}], "other") is False


def test_not_duplicate_for_multi_part_or_non_text_parts():
    prompt = "hello"
    multi = [
        {"kind": "text", "text": prompt},
        {"kind": "file", "file": {"uri": "s3://bucket/a.png"}},
    ]
    assert _duplicates_prompt_text(multi, prompt) is False
    assert _duplicates_prompt_text([{"kind": "file", "file": {"uri": "s3://b/a.png"}}], prompt) is False
    assert _duplicates_prompt_text([], prompt) is False


def test_not_duplicate_when_part_carries_extra_keys():
    # extra metadata on the part means it is NOT the materialized prompt shape
    assert (
        _duplicates_prompt_text([{"kind": "text", "text": "hello", "metadata": {"a": 1}}], "hello")
        is False
    )


def _on_loop() -> bool:
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return False
    return True


def test_fetch_trajectory_object_named_by_target_a2a_task_id(monkeypatch):
    """Inline trajectory is named by `target_a2a_task_id` (the client message id, recorded on the
    conversation as `a2a_task_id`), not `a2a_server_task_id` — so it's resolvable from a conversation."""
    client = MagicMock()
    client.__aenter__.return_value.post = AsyncMock(
        return_value=SimpleNamespace(raise_for_status=lambda: None, json=lambda: {"trajectory": {}})
    )
    monkeypatch.setattr(pa.httpx, "AsyncClient", lambda *a, **k: client)
    puts_on_loop = []

    def put(key, *args, **kwargs):
        puts_on_loop.append(_on_loop())
        return f"s3://b/{key}"

    store = SimpleNamespace(get_object_key=lambda p: "traj/", put=put)
    config = SimpleNamespace(get_object_store=lambda: store)
    monkeypatch.setattr(pa, "get_config", lambda: config)
    monkeypatch.setattr(agent_state_capture, "get_config", lambda: config)

    uri = asyncio.run(pa.fetch_native_trajectory(
        "http://a", {"params": {"endpoint": "/t"}}, "SERVER-ID", "s3://b/traj/",
        "CLIENT-ID", sandbox_type="local", headers={}, secrets=ScrubRegistry())).url
    assert uri == "s3://b/traj/trajectory-CLIENT-ID.json"
    assert puts_on_loop == [False]


def test_a_native_trajectory_returned_inline_is_stored_with_the_runs_scrubbed_values_redacted(monkeypatch):
    client = MagicMock()
    client.__aenter__.return_value.post = AsyncMock(return_value=SimpleNamespace(
        raise_for_status=lambda: None, json=lambda: {"trajectory": [{"said": "sk-native-0123"}]}))
    monkeypatch.setattr(pa.httpx, "AsyncClient", lambda *a, **k: client)
    stored = []
    store = SimpleNamespace(get_object_key=lambda p: "traj/",
                            put=lambda key, body, **kwargs: stored.append(body) or f"s3://b/{key}")
    config = SimpleNamespace(get_object_store=lambda: store)
    monkeypatch.setattr(pa, "get_config", lambda: config)
    monkeypatch.setattr(agent_state_capture, "get_config", lambda: config)
    secrets = ScrubRegistry()
    secrets.add("sk-native-0123", "API_TOKEN")

    asyncio.run(pa.fetch_native_trajectory("http://a", {"params": {"endpoint": "/t"}}, "SERVER-ID", "s3://b/traj/",
                                           "CLIENT-ID", sandbox_type="local", headers={}, secrets=secrets))

    assert [json.loads(body) for body in stored] == [[{"said": "[redacted:14]"}]]


def test_fetch_trajectory_prefers_advertised_object_mode(monkeypatch):
    sent = {}
    grants_on_loop = []
    client = MagicMock()

    async def post(url, *, json, timeout, headers=None):
        sent.update(url=url, json=json, timeout=timeout)
        return SimpleNamespace(
            raise_for_status=lambda: None,
            json=lambda: {
                "objects": {
                    "trajectory": {"size_bytes": 42}
                }
            },
        )

    client.__aenter__.return_value.post = post
    monkeypatch.setattr(pa.httpx, "AsyncClient", lambda *a, **k: client)

    class Store:
        supports_transfer_grants = True
        max_single_upload_bytes = None

        def get_object_key(self, prefix):
            assert prefix == "s3://b/traj/"
            return "traj/"

        def object_url(self, key):
            return f"s3://b/{key}"

        def grants_reach(self, sandbox_type):
            return True

        def issue_write_grant(self, object_url, *, media_type, max_bytes, expires_in=None):
            grants_on_loop.append(_on_loop())
            assert object_url == "s3://b/traj/trajectory-CLIENT-ID.json"
            assert media_type == "application/json"
            assert max_bytes == DEFAULT_TRAJECTORY_MAX_BYTES
            return HttpPutGrant(
                kind="http-put",
                url="https://objects.example.test/write?secret=signed",
                expires_at=datetime.now(UTC) + timedelta(minutes=5),
            )

    monkeypatch.setattr(
        pa, "get_config", lambda: SimpleNamespace(get_object_store=lambda: Store())
    )
    extension = {
        "params": {
            "endpoint": "/t",
            "methods": {
                "get": {
                    "request": {
                        "oneOf": [
                            {"required": ["task_id"]},
                            {"required": ["task_id", "objects"]},
                        ]
                    }
                }
            },
        }
    }
    uri = asyncio.run(
        pa.fetch_native_trajectory(
            "https://agent.example.test",
            extension,
            "SERVER-ID",
            "s3://b/traj/",
            "CLIENT-ID",
            sandbox_type="local", headers={}, secrets=ScrubRegistry(),
        )
    ).url

    assert uri == "s3://b/traj/trajectory-CLIENT-ID.json"
    assert grants_on_loop == [False]
    assert sent["url"] == "https://agent.example.test/t"
    assert sent["json"]["task_id"] == "SERVER-ID"
    descriptor = sent["json"]["objects"]["trajectory"]
    assert descriptor["media_type"] == "application/json"
    assert descriptor["max_bytes"] == DEFAULT_TRAJECTORY_MAX_BYTES
    assert descriptor["write"]["kind"] == "http-put"


def _trajectory_extension(**enabled) -> dict:
    async def sdk_get(request: TaskTrajectoryRequest | TaskObjectTrajectoryRequest):
        return {"trajectory": []}

    [extension] = build_registry(
        object(), [enable(TRAJECTORY_V1, **enabled)], sdk_handlers={(TRAJECTORY_V1.uri, "get"): sdk_get}
    ).card_extensions()
    return extension


async def _one_turn(monkeypatch, tmp_path, extension: dict, answer: Callable[[dict], dict], *,
                    formats: list[str] | None = None) -> tuple[PromptResponse, list[dict], LocalFilesystemObjectStore]:
    """One turn of a prompt step against an agent whose card carries ``extension`` and whose trajectory reads
    ``answer`` gives each body, in a run that prescribes ``formats``: the step's prompt response, the read bodies it
    sent and the store it wrote to."""
    store = LocalFilesystemObjectStore(str(tmp_path))
    configure(object_store=store)
    for fn in ("reopen", "create_conversation", "add_a2a_task", "complete_a2a_task",
               "mark_closed", "get_conversation"):
        monkeypatch.setattr(pa.conversation_store, fn, lambda *a, **kw: {})
    requests: list[dict] = []

    def trajectory(request: httpx.Request) -> httpx.Response:
        assert request.url.path == "/ext/trajectory"
        requests.append(json.loads(request.content))
        return httpx.Response(200, json=answer(requests[-1]))

    FakeA2AAgents({"http://agent.test": [{"kind": "text", "text": "Echo: hi"}]}, other=trajectory).serve(monkeypatch)
    context = TaskStepContext(instance_id="ti-1")
    if formats is not None:
        context.metadata["user_overrides"] = {"trajectory_formats": formats}
    context.deployed_agents.append(DeployedAgent(
        agent_name="solver", api_url="http://agent.test", a2a_url="http://agent.test",
        a2a_card={"capabilities": {"extensions": [extension]}},
    ))
    step = PromptAgentTaskStep(
        id="solve", version=None, prompt="hi", agent_name="solver", poll_interval_seconds=0,
        trajectory_output_prefix=store.object_url("prompt_agent_trajectories"),
    )
    return (await step.execute(context)).prompt_responses[-1], requests, store


@pytest.mark.asyncio
async def test_sdk_agent_on_the_local_store_still_records_its_trajectory(monkeypatch, tmp_path):
    response, requests, store = await _one_turn(
        monkeypatch, tmp_path, _trajectory_extension(),
        lambda body: {"trajectory": [{"type": "echo", "output": "Echo: hi"}]})

    uri = response.agent_trajectory_object_url
    assert requests == [{"task_id": "task-1"}]
    assert response.target_agent_per_turn_trajectories == [{"format": None, "atif": None}]
    assert store.get_object_key(uri).startswith("prompt_agent_trajectories/trajectory-")
    assert json.loads(store.get(uri)) == [{"type": "echo", "output": "Echo: hi"}]


@pytest.mark.asyncio
async def test_a_card_from_before_formats_in_a_run_that_prescribes_atif_reads_native_as_ever(monkeypatch, tmp_path):
    """A pinned image's card names no formats, so it can't build atif/1: its turn stays native, read as it always was,
    and its record says why (Y4-7, Y4-10)."""
    response, requests, store = await _one_turn(
        monkeypatch, tmp_path, _trajectory_extension(),
        lambda body: {"trajectory": [{"type": "echo", "output": "Echo: hi"}]}, formats=["atif/1"])

    assert requests == [{"task_id": "task-1"}]
    [turn] = response.target_agent_per_turn_trajectories
    assert turn["format"] is None and (turn["atif"]["status"], turn["atif"]["reason"]) == (
        "unavailable", "format_not_offered")
    assert json.loads(store.get(response.agent_trajectory_object_url)) == [{"type": "echo", "output": "Echo: hi"}]


@pytest.mark.asyncio
async def test_a_card_that_offers_formats_is_asked_for_its_native_one_whatever_its_default(monkeypatch, tmp_path):
    """A card whose default is atif/1 is still read as native by name in a run that doesn't prescribe atif/1."""
    extension = _trajectory_extension(native="echo/1")
    extension["params"].update(formats=["echo/1", "atif/1"], default="atif/1")

    response, requests, store = await _one_turn(
        monkeypatch, tmp_path, extension,
        lambda body: {"trajectory": [{"type": "echo"}], "format": body.get("format", "atif/1")})

    assert requests == [{"task_id": "task-1", "format": "echo/1"}]
    assert response.target_agent_per_turn_trajectories == [{"format": "echo/1", "atif": None}]
    assert json.loads(store.get(response.agent_trajectory_object_url)) == [{"type": "echo"}]


def test_a_runs_override_names_the_formats_it_prescribes_over_config(monkeypatch):
    monkeypatch.setattr(pa, "get_config", lambda: SimpleNamespace(get_trajectory_formats=lambda: ("from-config/1",)))
    assert pa.prescribed_formats(TaskStepContext()) == ("from-config/1",)
    overridden = TaskStepContext(metadata={"user_overrides": {"trajectory_formats": ["atif/1"]}})
    assert pa.prescribed_formats(overridden) == ("atif/1",)
    assert pa.prescribed_formats(TaskStepContext(metadata={"user_overrides": {"trajectory_formats": []}})) == ()
    with pytest.raises(StepContextError, match="trajectory_formats must be a list of format names"):
        pa.prescribed_formats(TaskStepContext(metadata={"user_overrides": {"trajectory_formats": "atif/1"}}))


def _prescribing_agent(*, method: bool = True) -> DeployedAgent:
    methods = {"get": {"request": {}}, **({"prescribe": {"request": {}}} if method else {})}
    extension = {"uri": TRAJECTORY_V1.uri, "params": {
        "formats": ["echo/1", "atif/1"] if method else ["echo/1"], "native": "echo/1", "default": "echo/1",
        "methods": methods}}
    return DeployedAgent(agent_name="solver", api_url="http://agent.test", a2a_url="http://agent.test",
                         a2a_card={"capabilities": {"extensions": [extension]}})


def _prescribing(*formats: str) -> TaskStepContext:
    return TaskStepContext(metadata={"user_overrides": {"trajectory_formats": list(formats)}})


@pytest.mark.asyncio
async def test_an_agent_is_prescribed_only_formats_its_card_offers_and_the_step_records_what_it_builds(
        monkeypatch, caplog):
    sent: list[tuple[str, dict]] = []

    def answer(request: httpx.Request) -> httpx.Response:
        sent.append((request.url.path, json.loads(request.content)))
        return httpx.Response(200, json={"formats": ["echo/1", "atif/1"]})

    FakeA2AAgents({}, other=answer).serve(monkeypatch)
    context = _prescribing("atif/1", "atif1")

    await pa.prescribe_formats(context, "solve", _prescribing_agent(), "http://agent.test")

    assert sent == [("/ext/trajectory/prescribe", {"formats": ["atif/1"]})]
    assert context.metadata[pa.TRAJECTORY_FORMATS_KEY] == {"solve": {
        "agent": "solver", "prescribed": ["atif/1", "atif1"], "built": ["echo/1", "atif/1"]}}
    assert "agent 'solver' can't build ['atif1'], which the run prescribes: it builds ['echo/1', 'atif/1']" in caplog.text


@pytest.mark.asyncio
async def test_a_run_that_prescribes_atif_to_an_agent_that_cant_build_it_says_so(monkeypatch, caplog):
    FakeA2AAgents({}, other=lambda request: pytest.fail(f"unexpected request to {request.url}")).serve(monkeypatch)
    context = _prescribing("atif/1")

    await pa.prescribe_formats(context, "solve", _prescribing_agent(method=False), "http://agent.test")

    assert context.metadata[pa.TRAJECTORY_FORMATS_KEY]["solve"] == {
        "agent": "solver", "prescribed": ["atif/1"], "built": None}
    assert "agent 'solver' can't build ['atif/1'], which the run prescribes: it builds ['echo/1']" in caplog.text


@pytest.mark.asyncio
async def test_an_agent_on_an_older_sdk_that_offers_atif_unasked_gets_no_call_and_no_warning(monkeypatch, caplog):
    """Its card lists atif/1 without ``prescribe``: it builds atif/1 for every conversation, so it isn't warned of."""
    agent = _prescribing_agent(method=False)
    agent.a2a_card["capabilities"]["extensions"][0]["params"]["formats"] = ["echo/1", "atif/1"]
    FakeA2AAgents({}, other=lambda request: pytest.fail(f"unexpected request to {request.url}")).serve(monkeypatch)
    context = _prescribing("atif/1")

    await pa.prescribe_formats(context, "solve", agent, "http://agent.test")

    assert context.metadata[pa.TRAJECTORY_FORMATS_KEY]["solve"]["built"] is None
    assert "can't build" not in caplog.text


@pytest.mark.asyncio
async def test_a_prescription_the_agent_cant_be_reached_for_is_tried_again(monkeypatch):
    monkeypatch.setattr(pa, "_PRESCRIBE_RETRY_SECONDS", 0)
    tries: list[int] = []

    def flaky(request: httpx.Request) -> httpx.Response:
        tries.append(1)
        if len(tries) < 3:
            raise httpx.ConnectError("agent restarting", request=request)
        return httpx.Response(200, json={"formats": ["echo/1", "atif/1"]})

    FakeA2AAgents({}, other=flaky).serve(monkeypatch)
    context = _prescribing("atif/1")

    await pa.prescribe_formats(context, "solve", _prescribing_agent(), "http://agent.test")

    assert len(tries) == 3 and context.metadata[pa.TRAJECTORY_FORMATS_KEY]["solve"]["built"] == ["echo/1", "atif/1"]


@pytest.mark.asyncio
async def test_a_prescription_that_fails_leaves_the_run_going_and_records_why(monkeypatch, caplog):
    monkeypatch.setattr(pa, "_PRESCRIBE_RETRY_SECONDS", 0)

    def refuse(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("agent gone", request=request)

    FakeA2AAgents({}, other=refuse).serve(monkeypatch)
    context = _prescribing("atif/1")

    await pa.prescribe_formats(context, "solve", _prescribing_agent(), "http://agent.test")

    record = context.metadata[pa.TRAJECTORY_FORMATS_KEY]["solve"]
    assert (record["built"], record["error"]) == (None, "ConnectError: agent gone")
    assert "prescribing trajectory formats ['atif/1'] failed, so it builds what it was last prescribed" in caplog.text


def test_a_prompt_step_is_a_prompt_agent_or_a_subclass_whether_a_step_or_its_config():
    class _Unregistered(PromptAgentTaskStep):
        type = "unregistered_prompt"

    assert is_prompt_step({"type": "prompt_agent"}) and is_prompt_step({"type": "always_on"})
    assert is_prompt_step(SimpleNamespace(type="always_on"))
    assert is_prompt_step(_Unregistered(id="p", version=None, prompt="hi"))
    assert not is_prompt_step({"type": "deploy_agent"})
    assert not is_prompt_step({"type": "deploy_user_sim_agent"})
    assert not is_prompt_step({"type": "no_such_step"}) and not is_prompt_step({})


