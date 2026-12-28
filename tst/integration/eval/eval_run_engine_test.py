"""``agent-env eval run`` on the eval engine end to end, with no infra: the shipped hello task stored by ``agent-env run
hello``, an eval of it, and its runs through the real ``LocalRunner`` in local VM-mode sandboxes, each scored by its
verifier. The instance is recorded with every slot's result, printed first and summarized last, written as JSON, and
the refusals leave nothing written."""

import json
import logging
import re

import pytest
from click.testing import CliRunner

from agent_env.artifact.store import reset_artifact_store
from agent_env.cli import cli
from agent_env.config import configure, reset_config
from agent_env.eval.instance_store import get_eval_instance, get_slots, list_eval_instances
from agent_env.store.routing import namespace_routing
from agent_env.task.store import find_task_instance

pytestmark = pytest.mark.integration
EVAL_ID = "@local/e7/smoke"


@pytest.fixture
def stored_eval(monkeypatch, tmp_path):
    """The hello task stored as ``agent-env run hello`` stores it, and an eval listing it. Whatever ran, no sandbox
    work folder may be left behind."""
    sandboxes = tmp_path / "sandboxes"
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path / "state"))
    monkeypatch.setenv("AGENT_ENV_DOCUMENT_STORE", "local")
    monkeypatch.setenv("AGENT_ENV_OBJECT_STORE", "local")
    monkeypatch.setenv("AGENT_ENV_LOCAL_SANDBOX_DIR", str(sandboxes))
    configure()
    reset_artifact_store()
    logging.disable(logging.CRITICAL)
    try:
        ran = CliRunner().invoke(cli, ["run", "hello"])
        assert ran.exit_code == 0, ran.output
        (task_id,) = {match.rsplit("-", 1)[0]
                      for match in re.findall(r"instance (@local/agentenv-framework/hello/hello-\S+)", ran.output)}
        listing = tmp_path / "eval.json"
        listing.write_text(json.dumps([{"task_id": task_id}]))
        created = CliRunner().invoke(cli, ["eval", "create", str(listing), "--id", EVAL_ID])
        assert created.exit_code == 0, created.output
        yield task_id
        assert not sandboxes.exists() or not any(sandboxes.iterdir()), "a run left a sandbox work folder"
    finally:
        logging.disable(logging.NOTSET)
        reset_artifact_store()
        reset_config()


def test_an_eval_runs_on_the_engine_its_instance_printed_first_and_summarized_last(stored_eval):
    outcome = CliRunner().invoke(cli, ["eval", "run", "--id", EVAL_ID, "--k", "2", "--fail-under", "1.0"])

    assert outcome.exit_code == 0, outcome.output
    lines = outcome.stdout.splitlines()
    with namespace_routing():
        [instance] = list_eval_instances()
        slots = get_slots(instance.id)
        runs = [find_task_instance(slot.attempts[-1].instance_id) for slot in slots]
    assert lines[0] == f"Eval instance {instance.id}"
    assert sum(f"{stored_eval} #" in line and "passed (hello: 1)" in line for line in lines) == 2
    assert any(line.startswith(f"{EVAL_ID} v1 · instance {instance.id} · finished") for line in lines)
    assert (instance.status, instance.driver, instance.error) == ("finished", None, None)
    assert [(str(slot.state), len(slot.attempts)) for slot in slots] == [("graded", 1), ("graded", 1)]
    assert [slot.result for slot in slots] == [run.result[-1] for run in runs]
    assert [(run.eval_instance_id, run.slot, run.attempt) for run in runs] == [
        (instance.id, slot.id, 1) for slot in slots]
    assert instance.summary["headline"]["mean"]["value"] == 1.0 and instance.summary["form"] == "stored"


def test_json_and_output_dir_give_the_instance_its_summary_and_every_slot(stored_eval, tmp_path):
    folder = tmp_path / "out"
    outcome = CliRunner().invoke(cli, ["eval", "run", "--id", EVAL_ID, "--json", "--output-dir", str(folder)])

    assert outcome.exit_code == 0, outcome.output
    document = json.loads(outcome.stdout)
    assert json.loads((folder / "eval_instance.json").read_text()) == document
    assert document["exit_code"] == 0 and document["eval_instance"]["status"] == "finished"
    assert [slot["attempts"][-1]["result"]["result"] for slot in document["slots"]] == ["passed"]
    assert document["summary"]["stats"]["runs"]["graded"] == 1


def test_a_grade_no_task_has_is_refused_and_nothing_is_written(stored_eval):
    outcome = CliRunner().invoke(cli, ["eval", "run", "--id", EVAL_ID, "--grade", "speed"])

    assert outcome.exit_code == 1 and "no task has a grade named 'speed'" in outcome.output
    with namespace_routing():
        assert list_eval_instances() == []
        assert get_eval_instance(f"{EVAL_ID}-x") is None
