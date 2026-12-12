"""A Codex snapshot carries the rollout and the workspace; a save refuses while Codex's goal, memory or queue store
holds rows, which a resumed thread would go on without."""

from __future__ import annotations

import sqlite3

from tst.unit.agents.codex.agent import a2a_server


def _store(path, table: str, rows: int) -> None:
    with sqlite3.connect(path) as db:
        db.execute(f"CREATE TABLE {table} (id INTEGER)")
        db.executemany(f"INSERT INTO {table} VALUES (?)", [(i,) for i in range(rows)])


def test_only_a_goal_memory_or_queue_store_holding_rows_is_named(tmp_path):
    _store(tmp_path / "goals_1.sqlite", "thread_goals", 0)
    _store(tmp_path / "memories_1.sqlite", "stage1_outputs", 0)
    _store(tmp_path / "state_5.sqlite", "threads", 3)   # an index rebuilt from the rollout
    assert a2a_server._uncarried_state(tmp_path) == []
    _store(tmp_path / "queue_1.sqlite", "queued_items", 2)
    assert a2a_server._uncarried_state(tmp_path) == ["queue_1.sqlite:queued_items"]
