"""A step can release its worker while it waits for an external event."""

from typing import Any


class StepSuspended(Exception):
    """Resume this step once the event identified by wait_id has arrived."""

    def __init__(self, step_id: str, kind: str, wait_id: str, payload: dict[str, Any]):
        super().__init__(step_id, kind, wait_id, payload)
        self.step_id = step_id
        self.kind = kind
        self.wait_id = wait_id
        self.payload = payload

    def to_dict(self) -> dict[str, Any]:
        return {**self.payload, "step_id": self.step_id, "kind": self.kind, "wait_id": self.wait_id}
