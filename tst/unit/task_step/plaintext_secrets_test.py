"""plaintext_secrets: the paths of the secrets a run's metadata holds in plain, which strip_redacted_keys drops."""
from __future__ import annotations

import pytest

from agent_env.task_step.context import plaintext_secrets, strip_redacted_keys

CASES = [
    ({"litellm_api_key": "sk-raw", "agent_effort": "high"}, ["litellm_api_key"]),
    ({"litellm_api_key": "env:LITELLM_API_KEY", "judge_litellm_api_key": "secret:judge"}, []),
    ({"judge_litellm_api_key": "env:JUDGE_KEY?sk-raw-default"}, ["judge_litellm_api_key"]),
    ({"user_overrides": {"litellm_api_key": "sk-raw", "usersim_api_key": "secret:sim"}, "task_id": "t"},
     ["user_overrides.litellm_api_key"]),
    ({"rows": [{"id": 1}, {"id": 2, "remote_tokens": "t1"}]}, ["rows.1.remote_tokens"]),
    ({"auth": {"remote_tokens": {"a": "t0", "b": "t1"}}}, ["auth.remote_tokens"]),
    ({"user_overrides": {"agent_sandbox": "local"}, "rows": [1, {"id": 2}], "task_id": "t"}, []),
]


@pytest.mark.parametrize("metadata, paths", CASES)
def test_each_secret_held_in_plain_is_named_by_its_path_and_a_bare_reference_is_not(metadata, paths):
    assert plaintext_secrets(metadata) == paths


@pytest.mark.parametrize("metadata", [metadata for metadata, _ in CASES])
def test_what_strip_redacted_keys_keeps_holds_no_plaintext_secret(metadata):
    assert plaintext_secrets(strip_redacted_keys(metadata)) == []
