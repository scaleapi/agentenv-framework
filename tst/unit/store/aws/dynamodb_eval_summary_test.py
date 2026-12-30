"""An eval instance's stored summary fits one DynamoDB item however many tasks and grade names the eval has: written
through the lease for 5,000 tasks, each naming its own grade, and read back whole, where the full summary is refused."""

from datetime import datetime, timezone

import pytest
from moto import mock_aws

from agent_env.config import configure, reset_config
from agent_env.eval import instance_store
from agent_env.eval.headline import TaskGrades
from agent_env.eval.instance import EvalInstanceStatus, planned_slots
from agent_env.eval.summary.record import summarize
from agent_env.store import DynamoDbDocumentStore
from tst.unit.eval.summary.helpers import graded, instance, slot

TASKS = 5000


@pytest.fixture
def dynamodb(one_aws_call_at_a_time):
    with mock_aws():
        configure(document_store=DynamoDbDocumentStore(table_prefix="test_", region="us-west-2"))
        yield
        reset_config()


def test_a_5000_task_evals_stored_summary_fits_one_item_and_its_full_one_would_not(dynamodb):
    plan = [TaskGrades(f"evals/large/tasks/task-number-{i:05d}", 1, {f"verify-{i:05d}": True}) for i in range(TASKS)]
    made = instance(status=EvalInstanceStatus.RUNNING, k=1, eval_id="evals/large")
    instance_store.create_eval_instance(made, planned_slots(made.id, [task.key for task in plan], k=1))
    slots = [slot(task.task_id, 1, 1, graded(0.25 * (i % 5), name=f"verify-{i:05d}"), eval_instance_id=made.id)
             for i, task in enumerate(plan)]
    summary = summarize(made, slots, plan, now=datetime(2026, 12, 16, tzinfo=timezone.utc))

    lease = instance_store.take_driver(made.id, instance_store.new_driver_holder())
    with pytest.raises(Exception, match="(?i)size"):
        lease.update(summary=summary.to_dict())
    lease.release(status=EvalInstanceStatus.FINISHED, summary=summary.stored())
    assert instance_store.get_eval_instance(made.id).final_summary == summary.stored()
