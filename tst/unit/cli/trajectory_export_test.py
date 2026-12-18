"""`agent-env trajectory export`: a stored run's atif/1 copies written in Harbor's trial layout, one line per trial
written, the run's own secrets redacted, and exit 1 when a document written doesn't check."""
from __future__ import annotations

import importlib
import json
from pathlib import Path

import pytest
from click.testing import CliRunner

from agent_env.cli import cli
from agent_env.config import configure
from agent_env.store import LocalSecretStore
from agent_env.store.base import NotFoundError
from agent_env.task.store import TaskInstance
from agent_env.trajectory.renormalize import Refused, Renormalized
from tst.util.granting_object_store import GrantingObjectStore

export_module = importlib.import_module("agent_env.cli.trajectory.export")
FIXTURES = Path(__file__).resolve().parents[3] / "packages/agentenv-protocol/src/agentenv_protocol/atif/fixtures"
INSTANCE = "@local/agentenv-framework/hello/tasks/hello-abc12345"


@pytest.fixture
def store(tmp_path) -> GrantingObjectStore:
    store = GrantingObjectStore(str(tmp_path / "store"))
    configure(object_store=store,
              secret_store=LocalSecretStore(values={"per-run": "per-run-key-0123456789"}, use_env=False))
    return store


def _instance(monkeypatch, metadata: dict, prompt_responses: list[dict] | None = None) -> None:
    def get(instance_id: str) -> TaskInstance:
        if instance_id != INSTANCE:
            raise NotFoundError(instance_id)
        return TaskInstance(instance_id=INSTANCE, task_id="t", task_version=1, status="completed", current_step=1,
                            total_steps=1, context={"metadata": metadata, "prompt_responses": prompt_responses or []})

    monkeypatch.setattr(export_module, "get_task_instance_store", lambda: type("S", (), {"get": staticmethod(get)}))


def _copies(store: GrantingObjectStore, document: dict) -> dict:
    folder = "artifacts/atif/instance_id=run-1/solver/"
    store.put(f"{folder}{document['trajectory_id']}.json", json.dumps(document).encode())
    return {"run": "run-1", "agents": {"solver": {"folder": store.object_url(folder), "sessions": {}}}}


def _coding(**changes) -> dict:
    return {**json.loads((FIXTURES / "coding.json").read_text()), "trajectory_id": "t1", "session_id": "ctx-1",
            **changes}


def test_it_writes_a_trial_per_context_and_redacts_the_runs_own_secrets(store, monkeypatch, tmp_path):
    document = _coding()
    document["steps"][0]["message"] = "the run's key per-run-key-0123456789"
    _instance(monkeypatch, {"atif_copies": _copies(store, document),
                            "user_overrides": {"litellm_api_key": "secret:per-run"}})
    out = tmp_path / "out"
    result = CliRunner().invoke(cli, ["trajectory", "export", INSTANCE, "--out", str(out)])
    assert result.exit_code == 0, result.output
    assert result.output.strip() == (f"{out}/solver__ctx-1: solver, context ctx-1: 1 document, 0 media, "
                                     "redacted 1 run-secret")
    written = (out / "solver__ctx-1" / "agent" / "trajectory.json").read_text()
    assert "per-run-key-0123456789" not in written and "[redacted:22]" in written


def test_it_writes_into_a_folder_named_after_the_instance_by_default(store, monkeypatch, tmp_path):
    _instance(monkeypatch, {"atif_copies": _copies(store, _coding())})
    monkeypatch.chdir(tmp_path)
    result = CliRunner().invoke(cli, ["trajectory", "export", INSTANCE])
    assert result.exit_code == 0, result.output
    assert (tmp_path / "hello-abc12345" / "solver__ctx-1" / "agent" / "trajectory.json").is_file()


def test_it_exits_1_naming_each_finding_when_a_document_does_not_check(store, monkeypatch, tmp_path):
    document = _coding()
    missing = {"type": "image", "source": {"media_type": "image/png", "path": f"media/{'0' * 64}.png"}}
    document["steps"][0]["message"] = [missing]
    _instance(monkeypatch, {"atif_copies": _copies(store, document)})
    result = CliRunner().invoke(cli, ["trajectory", "export", INSTANCE, "--out", str(tmp_path / "o")])
    assert result.exit_code == 1
    assert "media-bytes" in result.stderr


def test_an_instance_that_stored_no_copies_is_refused_naming_how_a_run_stores_them(store, monkeypatch, tmp_path):
    _instance(monkeypatch, {})
    result = CliRunner().invoke(cli, ["trajectory", "export", INSTANCE, "--out", str(tmp_path / "o")])
    assert result.exit_code == 1
    assert "stored no atif/1 copies" in result.output and "[trajectories] formats" in result.output
    assert not (tmp_path / "o").exists()


def test_an_unknown_instance_is_refused(store, monkeypatch, tmp_path):
    _instance(monkeypatch, {})
    result = CliRunner().invoke(cli, ["trajectory", "export", "@local/nope", "--out", str(tmp_path / "o")])
    assert result.exit_code == 1 and "no task instance '@local/nope'" in result.output


def test_a_turn_missing_from_the_export_is_named(store, monkeypatch, tmp_path):
    record = {"url": None, "task_id": "task-lost", "through_step": None, "status": "unavailable", "rules": [],
              "reason": "timeout", "validator_version": None, "adapter_version": None, "aux_url": None,
              "turn_context_url": None}
    _instance(monkeypatch, {"atif_copies": _copies(store, _coding())},
              [{"prompt_id": "solve", "response": "done", "agent_name": "solver",
                "target_agent_per_turn_trajectories": [{"format": "atif/1", "atif": record}]}])
    result = CliRunner().invoke(cli, ["trajectory", "export", INSTANCE, "--out", str(tmp_path / "o")])
    assert result.exit_code == 0, result.output
    assert "task task-lost's turn isn't in the export: its atif/1 copy was never stored (timeout)" in result.stderr


def test_format_otel_writes_traces_naming_each_trials_spans(store, monkeypatch, tmp_path):
    _instance(monkeypatch, {"atif_copies": _copies(store, _coding())})
    out = tmp_path / "out"
    result = CliRunner().invoke(cli, ["trajectory", "export", INSTANCE, "--out", str(out), "--format", "otel"])
    assert result.exit_code == 0, result.output
    [line] = result.output.strip().splitlines()
    assert line.startswith(f"{out}/traces.jsonl: solver, context ctx-1: 1 document, ") and line.endswith(" spans")
    assert [path.name for path in out.iterdir()] == ["traces.jsonl"]


renormalize_module = importlib.import_module("agent_env.cli.trajectory.renormalize")


def test_renormalize_names_each_context_and_the_export_that_writes_them_out(store, monkeypatch):
    _instance(monkeypatch, {})
    monkeypatch.setattr(renormalize_module, "get_task_instance_store", export_module.get_task_instance_store)
    asked = {}

    async def renormalized(instance_id, context, *, agent_version, sandbox_type):
        asked.update(agent_version=agent_version, sandbox_type=sandbox_type)
        return ([Renormalized("solver", "ctx-1", 2, url="u", adapter_version="3.4.0", attempt="20261217T000000Z-ab12",
                              redacted={"run-secret": 1})],
                [Refused("solver", "ctx-2", "turn 1 was stored as its atif/1 copy")])

    monkeypatch.setattr(renormalize_module, "renormalize_run", renormalized)
    result = CliRunner().invoke(cli, ["trajectory", "renormalize", INSTANCE, "--agent-version", "4"])
    assert result.exit_code == 1
    assert asked == {"agent_version": 4, "sandbox_type": None}
    assert "solver, context ctx-1: 2 turns, valid, adapter 3.4.0, redacted 1 run-secret" in result.stdout
    assert f"agent-env trajectory export {INSTANCE} --renormalized 20261217T000000Z-ab12" in result.stdout
    assert "solver, context ctx-2: refused: turn 1 was stored as its atif/1 copy" in result.stderr


def test_renormalize_names_each_turn_whose_prompt_stays_cut_and_each_whose_text_is_one_part(store, monkeypatch):
    _instance(monkeypatch, {})
    monkeypatch.setattr(renormalize_module, "get_task_instance_store", export_module.get_task_instance_store)

    async def renormalized(instance_id, context, *, agent_version, sandbox_type):
        return ([Renormalized("solver", "ctx-1", 4, url="u", adapter_version="3.4.0", attempt="a1",
                              prompts_cut=[{"turn": 4, "reason": "the run's timeline has no event for it"}],
                              prompts_joined=[1, 2])], [])

    monkeypatch.setattr(renormalize_module, "renormalize_run", renormalized)
    result = CliRunner().invoke(cli, ["trajectory", "renormalize", INSTANCE])
    assert result.exit_code == 0
    assert "  turn 4's prompt is cut, as its step kept it: the run's timeline has no event for it" in result.stdout
    assert "  turns 1, 2: the prompt's text is one part, as the run's timeline keeps it" in result.stdout
