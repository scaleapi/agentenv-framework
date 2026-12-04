"""`agent-env task get --summary` prints a line per step rather than the task's JSON."""

import json

import pytest
from click.testing import CliRunner

from agent_env.cli.task.get import get
from agent_env.task import Task

STEPS = [{"id": "box", "type": "deploy_sandbox", "sandbox_name": "box", "sandbox_mode": "vm"},
         {"id": "tests", "type": "verify_sandbox", "sandbox_name": "box", "verifier_id": "tests", "criteria": []}]


@pytest.mark.parametrize("headlines", [None, ["tests"]], ids=["bare", "headlines"])
def test_summary_prints_each_steps_index_type_and_id(monkeypatch, headlines):
    task = Task.from_dict({"id": "t", "version": 1, "steps": STEPS, "headline_verifiers": headlines})
    monkeypatch.setattr(Task, "get", classmethod(lambda cls, task_id, version=None: task))

    result = CliRunner().invoke(get, ["--id", "t", "--summary"])

    assert result.exit_code == 0, result.output
    assert result.output.splitlines() == ["0\tdeploy_sandbox\tbox", "1\tverify_sandbox\ttests"]
    with pytest.raises(json.JSONDecodeError):
        json.loads(result.output)
