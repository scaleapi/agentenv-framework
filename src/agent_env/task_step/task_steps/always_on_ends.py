"""What the steps that read an always_on run's record need of how it ended: the key the record is kept under, and the
ends that are the agent's own failure. A leaf that imports nothing of agent-env's, so the verifiers and the
satisfaction rating import it where always_on, which imports their peers, can't be."""

from __future__ import annotations

from typing import Any, Optional

ALWAYS_ON_KEY = "always_on"  # each run's record: metadata[ALWAYS_ON_KEY][step_id]
# The error ends that are the agent's own doing: its turns failing always_on's FAILED_TURNS_IN_A_ROW_MAX times in a
# row, or a turn agent-env gave up waiting on. A run that ends on one is judged as a whole (ended_on_agent_failure).
AGENT_FAILURE_ENDS = ("agent_turn_failed", "agent_turn_timeout")


def record_ended_on_agent_failure(record: Any) -> bool:
    """Whether an always_on run's record says the run ended on its agent's own failure (``AGENT_FAILURE_ENDS``)."""
    return isinstance(record, dict) and record.get("end_reason") in AGENT_FAILURE_ENDS


def ended_on_agent_failure(metadata: dict, step_id: Optional[str]) -> bool:
    """Whether ``step_id`` is an always_on step whose run ended on its agent's own failure (``AGENT_FAILURE_ENDS``),
    its prompt response's ``error_type`` set: such a run is judged as a whole, wakes that ran and turns that failed
    alike, each failure counted against the agent, never left unjudged for them. False for any other step's prompt and
    any other end (an infrastructure failure, the user sim's, the step's own error)."""
    return record_ended_on_agent_failure((metadata.get(ALWAYS_ON_KEY) or {}).get(step_id) if step_id else None)
