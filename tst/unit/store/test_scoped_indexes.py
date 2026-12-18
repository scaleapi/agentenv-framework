import gc
import weakref

import pytest

from agent_env.a2a_agent.store import get_a2a_agent_instance_store
from agent_env.config import Config, use_config
from agent_env.env.env_artifact_store import get_env_artifact_store
from agent_env.env.snapshot_store import get_env_snapshot_store
from agent_env.env.store import get_env_instance_store
from agent_env.eval import instance_store
from agent_env.providers.env_state.store import get_env_state_instance_store
from agent_env.runner import store as run_store
from agent_env.store.base import NotFoundError
from agent_env.task.store import find_task_instance, get_task_store
from agent_env.task_step.review_store import get_review_store
from tst.unit.store.fakes import FakeDocumentStore


def _read_stores(config):
    with use_config(config):
        run_store.ensure_indexes()
        instance_store.ensure_indexes()
        for store in (get_a2a_agent_instance_store(), get_env_instance_store(), get_env_state_instance_store()):
            with pytest.raises(NotFoundError):
                store.get("missing")
        assert find_task_instance("instance") is None
        assert get_review_store().get("instance", "step") is None
        assert get_env_artifact_store().get("env", 1, "artifact", 1, "type") is None
        assert get_env_snapshot_store().get("env", "universe", "instance") is None
        assert get_task_store().next_version("task") == 1


def test_switching_scopes_builds_each_stores_indexes_once():
    first, second = Config(), Config()
    a, b = FakeDocumentStore(), FakeDocumentStore()
    first.set_document_store(a)
    second.set_document_store(b)
    _read_stores(first)
    indexes = a.indexes.copy()
    assert indexes
    _read_stores(second)
    _read_stores(first)
    _read_stores(second)
    assert a.indexes == b.indexes == indexes


def test_the_store_caches_do_not_keep_a_scoped_backend_alive():
    config = Config()
    config.set_document_store(FakeDocumentStore())
    backend = weakref.ref(config.get_document_store())
    _read_stores(config)
    del config
    gc.collect()
    assert backend() is None


def test_unhashable_document_stores_can_still_be_used():
    class UnhashableStore(FakeDocumentStore):
        __hash__ = None

    config = Config()
    config.set_document_store(UnhashableStore())
    _read_stores(config)
    _read_stores(config)
