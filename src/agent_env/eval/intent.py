"""What a run of a task is asked to do, computed the same way by an eval's plan (``agent_env.eval.resolve``) and by
each run on the process that runs it (``agent_env.task.run_lock``), so the two compare: the task's content hash, the
overrides a run reads, each role's model and the host its calls go to, and those overrides as a record keeps them.
"""

from __future__ import annotations

import hashlib
from typing import TYPE_CHECKING, Any, Mapping, Optional

from agent_env.config import get_config
from agent_env.config.errors import ConfigError
from agent_env.config.model import ModelRole, endpoint_host, run_endpoint, run_model, without_credentials
from agent_env.entity.pins import PINS_KEY
from agent_env.eval.lock import RoleModel
from agent_env.task_step.context import strip_redacted_keys
from agent_env.utils.canonical import canonical_json

if TYPE_CHECKING:
    from agent_env.task import Task


def content_hash(task: "Task") -> str:
    """A hash of what the task runs, without its id and version, which a lock records beside it: a version that
    republishes the same content hashes the same."""
    content = {key: value for key, value in task.to_dict().items() if key not in ("id", "version")}
    return "sha256:" + hashlib.sha256(canonical_json(content)).hexdigest()


def run_overrides(user_overrides: Mapping[str, Any], *, agent_model: Optional[str] = None,
                  agent_artifact_id: Optional[str] = None) -> dict[str, Any]:
    """The overrides a run reads, without its pins, which a lock records apart: ``user_overrides`` with the run's
    ``agent_model`` and ``agent_artifact_id``, which ``Task.run`` takes beside them."""
    overrides = {key: value for key, value in user_overrides.items() if key != PINS_KEY}
    overrides.update({key: value for key, value in (("agent_model", agent_model),
                                                    ("agent_artifact_id", agent_artifact_id)) if value})
    return overrides


def role_models(overrides: Mapping[str, Any]) -> dict[str, RoleModel]:
    """Each role's model where no step or agent names one, as this process's config resolves it with ``overrides``,
    and the host its calls go to, by the role's name."""
    config = get_config()
    try:
        configured = config.get_litellm_base_url()
    except ConfigError:
        configured = None
    roles = {}
    for role in ModelRole:
        resolved = config.resolve_model(role, run=run_model(role, overrides))
        roles[role.value] = RoleModel(resolved.model, None if resolved.source is None else str(resolved.source),
                                      endpoint_host(run_endpoint(role, overrides) or configured))
    return roles


def recorded_overrides(overrides: Mapping[str, Any]) -> dict[str, Any]:
    """``overrides`` without secrets, at any depth (a step's ``step_params`` included): each endpoint override as its
    host, and no URL with a user or password in it."""
    return without_credentials(strip_redacted_keys(dict(overrides)))
