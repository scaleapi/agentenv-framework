"""Human asks: the A2A endpoint ``[conversations] default_human_a2a_url`` names, per instance as ``deploy_human_agent``
builds it, which stores each ``message/send`` as a working task, reads it with ``tasks/get`` and cancels it with
``tasks/cancel``; the asks that wait, and the reply that completes one, first writer winning. Every route takes its
caller from the identity resolver. The framework's own senders, a ``prompt_agent`` human turn and a peer's message to a
``deploy_human_agent`` peer, complete against it."""

import asyncio
import uuid
from urllib.parse import quote

import httpx
import pytest

pytest.importorskip("fastapi")

from agentenv_protocol.a2a_agent import peer_agents
from agentenv_protocol.a2a_agent.extensions import PeerAgent
from fastapi.testclient import TestClient

from agent_env.a2a_agent.object_transfer import send_and_wait
from agent_env.artifact.store import reset_artifact_store
from agent_env.config import configure, get_config, reset_config
from agent_env.runner import store as run_store
from agent_env.task_step.context import TaskStepContext
from agent_env.task_step.task_steps.deploy_human_agent import DeployHumanAgentTaskStep

RESOLVER = "tst.unit.explorer.identity_test:HeaderIdentity"
BASE = "http://localhost/api/v1/human"
WORKER = {"x-test-id": "worker", "x-test-kind": "service"}
ANN = {"x-test-id": "ann"}


@pytest.fixture
def explorer(tmp_path, monkeypatch):
    """The explorer over local stores, its callers named by ``HeaderIdentity``, the human URL its own."""
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("AGENT_ENV_OBJECT_STORE", "local")
    monkeypatch.setenv("AGENT_ENV_DOCUMENT_STORE", "local")
    config = tmp_path / "config.toml"
    config.write_text(f'[explorer.identity]\nimpl = "{RESOLVER}"\n'
                      f'[conversations]\ndefault_human_a2a_url = "{BASE}"\n')
    monkeypatch.setenv("AGENT_ENV_CONFIG", str(config))
    reset_config()
    configure()
    reset_artifact_store()
    run_store.ensure_indexes()

    from agent_env.explorer.app import create_app

    app = create_app()
    with TestClient(app, base_url="http://localhost") as client:
        client.app_ = app
        yield client
    reset_config()
    reset_artifact_store()


def _instance(run_id: str = None) -> tuple[str, str]:
    """A run's instance, as ``Task.run`` registers it with the run's id: (instance id, run id)."""
    instance_id = f"@local/demo/draft-{uuid.uuid4().hex[:8]}"
    run_id = run_id or f"run-{uuid.uuid4().hex}"
    get_config().get_document_store().insert("task_instances", {
        "instance_id": instance_id, "task_id": "@local/demo/draft", "task_version": 1, "status": "running",
        "current_step": 1, "total_steps": 3, "context": {"metadata": {"workflow_id": run_id}}})
    return instance_id, run_id


def _rpc(client, url: str, method: str, params: dict, headers=WORKER):
    return client.post(url, json={"jsonrpc": "2.0", "id": "1", "method": method, "params": params}, headers=headers)


def _send(client, instance_id: str = None, text: str = "Which region?", headers=WORKER) -> dict:
    url = f"{BASE}/instance/{instance_id}/a2a" if instance_id else f"{BASE}/a2a"
    message = {"messageId": uuid.uuid4().hex, "role": "user", "parts": [{"kind": "text", "text": text}],
               "contextId": "conversation-1"}
    return _rpc(client, url, "message/send", {"message": message, "configuration": {"blocking": False}},
                headers).json()


def _get(client, instance_id: str, task_id: str, headers=WORKER) -> dict:
    return _rpc(client, f"{BASE}/instance/{instance_id}/a2a", "tasks/get", {"id": task_id}, headers).json()


def _reply(client, ask_id: str, headers=ANN, **body):
    return client.post(f"/api/v1/asks/{ask_id}/reply", json=body or {"text": "eu-west-1"}, headers=headers)


def test_a_message_is_stored_as_a_working_task_that_waits_as_an_ask(explorer):
    instance_id, run_id = _instance()

    sent = _send(explorer, instance_id)

    task = sent["result"]
    assert (task["kind"], task["status"]["state"], task["contextId"]) == ("task", "working", "conversation-1")
    assert _get(explorer, instance_id, task["id"])["result"]["status"]["state"] == "working"
    [ask] = explorer.get("/api/v1/asks", headers=ANN).json()["items"]
    assert (ask["ask_id"], ask["instance_id"], ask["run_id"], ask["task_id"], ask["text"], ask["state"]) == (
        task["id"], instance_id, run_id, "@local/demo/draft", "Which region?", "working")
    assert ask["asked_at"] and ask["asked_by"] == "worker"
    assert ask["parts"] == [{"kind": "text", "text": "Which region?"}]


def test_a_reply_completes_the_task_and_keeps_who_answered_and_when(explorer):
    instance_id, _ = _instance()
    task_id = _send(explorer, instance_id)["result"]["id"]

    replied = _reply(explorer, task_id, headers={**ANN, "x-answered-by": "mallory"}, text="eu-west-1",
                     answered_by="mallory")

    assert replied.status_code == 200
    ask = replied.json()
    assert (ask["state"], ask["answered_by"], ask["answered_by_tenant"], ask["answered_by_kind"]) == (
        "completed", "ann", "acme", "person")
    assert ask["answered_at"]
    task = _get(explorer, instance_id, task_id)["result"]
    assert task["status"]["state"] == "completed"
    assert task["status"]["message"]["role"] == "agent"
    assert task["status"]["message"]["parts"] == [{"kind": "text", "text": "eu-west-1"}]
    assert explorer.get("/api/v1/asks", headers=ANN).json()["items"] == []
    assert explorer.get(f"/api/v1/asks/{task_id}", headers=ANN).json() == ask


def test_a_reply_may_carry_parts(explorer):
    task_id = _send(explorer, _instance()[0])["result"]["id"]
    parts = [{"kind": "text", "text": "see the data"}, {"kind": "data", "data": {"region": "eu-west-1"}}]

    assert _reply(explorer, task_id, parts=parts).json()["reply"]["parts"] == parts


@pytest.mark.parametrize("body", [{"text": "a", "parts": [{"kind": "text", "text": "a"}]}, {"parts": []}, {"x": 1}],
                         ids=["both", "no-parts", "neither"])
def test_a_reply_with_no_content_or_two_is_422_and_answers_nothing(explorer, body):
    task_id = _send(explorer, _instance()[0])["result"]["id"]

    assert _reply(explorer, task_id, **body).status_code == 422
    assert explorer.get(f"/api/v1/asks/{task_id}", headers=ANN).json()["state"] == "working"


def test_a_second_reply_is_409_naming_who_answered_and_changes_nothing(explorer):
    task_id = _send(explorer, _instance()[0])["result"]["id"]
    first = _reply(explorer, task_id, text="first").json()

    again = _reply(explorer, task_id, headers={"x-test-id": "bob"}, text="second")

    assert again.status_code == 409
    assert again.json()["detail"] == {"error": "already_answered", "answered_by": "ann",
                                      "answered_at": first["answered_at"]}
    assert explorer.get(f"/api/v1/asks/{task_id}", headers=ANN).json() == first
    assert _reply(explorer, task_id, text="first").status_code == 409


@pytest.mark.asyncio
async def test_of_replies_sent_together_the_first_writer_wins(explorer):
    task_id = _send(explorer, _instance()[0])["result"]["id"]

    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=explorer.app_), base_url="http://localhost") as c:
        responses = await asyncio.gather(*(
            c.post(f"/api/v1/asks/{task_id}/reply", json={"text": f"answer {i}"}, headers={"x-test-id": f"p{i}"})
            for i in range(10)))

    assert sorted(r.status_code for r in responses) == [200] + [409] * 9
    [winner] = [r.json() for r in responses if r.status_code == 200]
    stored = explorer.get(f"/api/v1/asks/{task_id}", headers=ANN).json()
    assert (stored["answered_by"], stored["reply"]) == (winner["answered_by"], winner["reply"])


def test_a_cancelled_ask_no_longer_waits_and_a_reply_after_is_409(explorer):
    instance_id, _ = _instance()
    task_id = _send(explorer, instance_id)["result"]["id"]

    cancelled = _rpc(explorer, f"{BASE}/instance/{instance_id}/a2a", "tasks/cancel", {"id": task_id}).json()

    assert cancelled["result"]["status"]["state"] == "canceled"
    assert explorer.get("/api/v1/asks", headers=ANN).json()["items"] == []
    late = _reply(explorer, task_id)
    assert late.status_code == 409
    assert late.json()["detail"] == {"error": "not_waiting", "state": "canceled"}
    assert _get(explorer, instance_id, task_id)["result"]["status"]["state"] == "canceled"


def test_an_answered_ask_cannot_be_cancelled(explorer):
    instance_id, _ = _instance()
    task_id = _send(explorer, instance_id)["result"]["id"]
    _reply(explorer, task_id)

    refused = _rpc(explorer, f"{BASE}/instance/{instance_id}/a2a", "tasks/cancel", {"id": task_id}).json()

    assert refused["error"]["code"] == -32002
    assert _get(explorer, instance_id, task_id)["result"]["status"]["state"] == "completed"


def test_a_task_is_found_only_under_the_instance_that_asked_it(explorer):
    instance_id, _ = _instance()
    other, _ = _instance()
    task_id = _send(explorer, instance_id)["result"]["id"]

    assert _get(explorer, other, task_id)["error"]["code"] == -32001
    assert _get(explorer, instance_id, "no-such-task")["error"]["code"] == -32001
    assert _rpc(explorer, f"{BASE}/a2a", "tasks/get", {"id": task_id}).json()["error"]["code"] == -32001


def test_the_ask_list_filters_by_instance(explorer):
    first, _ = _instance()
    second, _ = _instance()
    _send(explorer, first)
    asked = _send(explorer, second)["result"]["id"]

    items = explorer.get("/api/v1/asks", params={"instance_id": second}, headers=ANN).json()["items"]

    assert [a["ask_id"] for a in items] == [asked]


def test_an_ask_on_the_base_url_has_no_instance(explorer):
    task_id = _send(explorer)["result"]["id"]

    ask = explorer.get(f"/api/v1/asks/{task_id}", headers=ANN).json()

    assert (ask["instance_id"], ask["run_id"], ask["text"]) == (None, None, "Which region?")


def test_a_malformed_call_gets_its_json_rpc_error(explorer):
    url = f"{BASE}/instance/{_instance()[0]}/a2a"

    assert explorer.post(url, content=b"{not json", headers=WORKER).json()["error"]["code"] == -32700
    assert _rpc(explorer, url, "tasks/resubscribe", {"id": "x"}).json()["error"]["code"] == -32601
    assert _rpc(explorer, url, "message/send", {"message": {"parts": "hi"}}).json()["error"]["code"] == -32602
    assert _rpc(explorer, url, "tasks/get", {}).json()["error"]["code"] == -32602


def test_the_agent_card_answers_on_the_base_and_each_instance(explorer):
    instance_id, _ = _instance()

    for url in (f"{BASE}/.well-known/agent.json", f"{BASE}/instance/{instance_id}/.well-known/agent.json"):
        card = explorer.get(url, headers=WORKER).json()
        assert card["name"] == "human" and card["defaultInputModes"] == ["text"]
        assert "url" not in card


def test_every_route_needs_an_identity(explorer):
    instance_id, _ = _instance()
    task_id = _send(explorer, instance_id)["result"]["id"]
    nobody = {"x-identity": "ann", "authorization": "Bearer ann"}

    assert explorer.get(f"{BASE}/instance/{instance_id}/.well-known/agent.json", headers=nobody).status_code == 401
    assert explorer.get(f"{BASE}/.well-known/agent.json", headers=nobody).status_code == 401
    assert _rpc(explorer, f"{BASE}/instance/{instance_id}/a2a", "tasks/get", {"id": task_id},
                nobody).status_code == 401
    assert _rpc(explorer, f"{BASE}/a2a", "tasks/get", {"id": task_id}, nobody).status_code == 401
    assert explorer.get("/api/v1/asks", headers=nobody).status_code == 401
    assert explorer.get(f"/api/v1/asks/{task_id}", headers=nobody).status_code == 401
    assert _reply(explorer, task_id, headers=nobody, answered_by="ann").status_code == 401
    assert explorer.get(f"/api/v1/asks/{task_id}", headers=ANN).json()["state"] == "working"


def test_a_reply_to_no_such_ask_is_404(explorer):
    assert _reply(explorer, "no-such-ask").status_code == 404
    assert explorer.get("/api/v1/asks/no-such-ask", headers=ANN).status_code == 404


# --- the framework's own senders ----------------------------------------------------------------------------------


@pytest.fixture
def through_the_app(explorer, monkeypatch):
    """Every ``httpx.AsyncClient`` the framework makes reaches the explorer in process, as the worker's service
    identity; and an async client of the explorer for the person who answers."""
    real = httpx.AsyncClient

    class ToTheExplorer(real):
        def __init__(self, *args, **kwargs):
            kwargs.pop("transport", None)
            super().__init__(*args, transport=httpx.ASGITransport(app=explorer.app_), headers=WORKER, **kwargs)

    monkeypatch.setattr(httpx, "AsyncClient", ToTheExplorer)
    monkeypatch.setattr(peer_agents, "_POLL_INTERVAL_SECONDS", 0.01)
    return lambda: real(transport=httpx.ASGITransport(app=explorer.app_), base_url="http://localhost", headers=ANN)


async def _answer(person: httpx.AsyncClient, text: str, instance_id) -> str:
    """Wait for the ask of ``instance_id`` to arrive, answer it, and return the text it asked."""
    while True:
        asks = (await person.get("/api/v1/asks")).json()["items"]
        asked = [a for a in asks if a["instance_id"] == instance_id]
        if asked:
            assert (await person.post(f"/api/v1/asks/{asked[0]['ask_id']}/reply", json={"text": text})).status_code \
                == 200
            return asked[0]["text"]
        await asyncio.sleep(0.01)


@pytest.mark.asyncio
@pytest.mark.parametrize("per_instance", [True, False], ids=["deploy_human_agent-url", "default-url"])
async def test_a_prompt_agent_human_turn_completes_with_the_persons_reply(explorer, through_the_app, per_instance):
    """What ``prompt_agent`` sends a human peer: ``send_and_wait`` with no deployed agent, at the URL
    ``deploy_human_agent`` registered, or at the configured URL itself when no step registered one."""
    instance_id = _instance()[0] if per_instance else None
    url = f"{BASE}/instance/{instance_id}" if per_instance else get_config().get_default_human_a2a_url()

    async with through_the_app() as person:
        turn, asked = await asyncio.wait_for(asyncio.gather(
            send_and_wait(url, [{"kind": "text", "text": "Ship it?"}], agent=None, message_id=uuid.uuid4().hex,
                          context_id="conversation-1", timeout_seconds=30, poll_interval_seconds=0),
            _answer(person, "Yes, ship it.", instance_id)), timeout=30)

    assert asked == "Ship it?"
    assert str(turn.state) == "completed" and turn.reply.response_text == "Yes, ship it."


@pytest.mark.asyncio
async def test_a_peer_message_to_a_deploy_human_agent_peer_completes_with_the_persons_reply(explorer, through_the_app):
    """A solver's ``peer_send_message`` to the human ``deploy_human_agent`` registered: the step fetches the
    explorer's card from the per-instance URL, and the peer tool reaches the endpoint by it."""
    instance_id, _ = _instance()
    context = await DeployHumanAgentTaskStep(id="human", version=None).execute(TaskStepContext(instance_id=instance_id))
    [human] = context.deployed_agents
    assert human.a2a_url == f"{BASE}/instance/{instance_id}"
    assert human.a2a_card["name"] == "human"
    peers = peer_agents.PeerAgents()
    peers.set([PeerAgent(name=human.agent_name, url=human.a2a_url, card=human.a2a_card)])
    ask = peer_agents._MessageAndWait(name=human.agent_name, prompt="Which region?", timeout_seconds=30)

    async with through_the_app() as person:
        outcome, asked = await asyncio.wait_for(asyncio.gather(
            peers._peer_send_message(ask), _answer(person, "eu-west-1", instance_id)), timeout=30)

    assert asked == "Which region?"
    assert (outcome["state"], outcome["response"]) == ("completed", "eu-west-1")


def test_an_instance_id_may_arrive_encoded_or_not(explorer):
    instance_id, _ = _instance()

    for path in (instance_id, quote(instance_id, safe="")):
        sent = _rpc(explorer, f"{BASE}/instance/{path}/a2a", "message/send",
                    {"message": {"messageId": "m", "role": "user", "parts": [{"kind": "text", "text": "hi"}]}}).json()
        assert explorer.get(f"/api/v1/asks/{sent['result']['id']}", headers=ANN).json()["instance_id"] == instance_id
