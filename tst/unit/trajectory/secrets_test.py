"""What an export redacts: the run's secrets this machine's config resolves, in every form an agent's own reads redact
them in, and credential-shaped strings, never ordinary text a document is full of."""
from __future__ import annotations

import json
import logging
from urllib.parse import quote

import pytest

from agent_env.trajectory import CREDENTIAL_SHAPES, RUN_SECRET, Redactor, run_secrets
from tst.util.config import install_model_config

SECRET = "s3cr3t-value-ü-42"


@pytest.mark.parametrize("form", [SECRET, json.dumps(SECRET)[1:-1], json.dumps(SECRET, ensure_ascii=False)[1:-1],
                                  quote(SECRET, safe="")])
def test_a_known_secret_is_redacted_in_each_form_it_can_be_stored_in(form):
    redactor = Redactor([SECRET])
    assert redactor.redact({"text": f"before {form} after"}) == {"text": f"before [redacted:{len(form)}] after"}
    assert redactor.counts == {RUN_SECRET: 1}


def test_keys_and_nested_values_are_redacted_and_other_values_kept():
    redactor = Redactor([SECRET])
    assert redactor.redact({SECRET: [SECRET, 3, None, {"x": True}]}) == {
        f"[redacted:{len(SECRET)}]": [f"[redacted:{len(SECRET)}]", 3, None, {"x": True}]}


def test_a_known_value_too_short_to_redact_everywhere_is_left():
    assert Redactor(["short"]).redact("a short word") == "a short word"


@pytest.mark.parametrize(("rule", "credential"), [
    ("private-key", "-----BEGIN OPENSSH PRIVATE KEY-----\nb3BlbnNzaC1rZXktdjEA\n-----END OPENSSH PRIVATE KEY-----"),
    ("aws-access-key-id", "AKIAIOSFODNN7EXAMPLE"),
    ("github-token", "ghp_" + "a" * 36),
    ("github-token", "github_pat_" + "B" * 30),
    ("slack-token", "xoxb-1234567890-abcdefghij"),
    ("anthropic-key", "sk-ant-api03-" + "x" * 40),
    ("openai-style-key", "sk-proj-" + "y" * 40),
    ("openai-style-key", "sk-" + "Z" * 22),
    ("google-api-key", "AIza" + "c" * 35),
    ("hugging-face-token", "hf_" + "d" * 34),
    ("stripe-live-key", "sk_live_" + "e" * 24),
    ("jwt", "eyJhbGciOiJIUzI1NiJ9.eyJzdWIiOiIxMjM0NTY3ODkwIn0.dozjgNryP4J3jVmNHl0w5N_XgL0n3I9PlFUP0THsR8U"),
])
def test_each_credential_shape_is_redacted(rule, credential):
    redactor = Redactor()
    assert redactor.redact(f"found {credential} here") == f"found [redacted:{len(credential)}] here"
    assert redactor.counts == {rule: 1}


@pytest.mark.parametrize("text", [
    "media/482405b002a62efa8516c36709a7a100637507670576fa73a20ad5420d55c66f.png",
    "context 0f8fad5b-d9cb-469f-a165-70867728950e, trajectory_id solver-1",
    "run sk-learn and the task-runner, then ask a skilled reviewer",
    "the key is AKIA but not a key; ghp_short; xoxb-; eyJhbGciOiJIUzI1NiJ9 alone",
    "BEGIN PRIVATE KEY without its armour",
])
def test_ordinary_text_is_kept(text):
    redactor = Redactor()
    assert redactor.redact(text) == text
    assert not redactor.counts


def test_the_shapes_are_named_as_the_redaction_counts_name_them():
    assert RUN_SECRET not in CREDENTIAL_SHAPES and all(name == name.lower() for name in CREDENTIAL_SHAPES)


def test_run_secrets_are_the_configured_model_key_and_headers_and_the_runs_references(monkeypatch, caplog):
    install_model_config(monkeypatch, base_url="https://models.test", api_key="secret:model-key",
                         headers={"X-Gateway-Token": "gw-token-123456", "Content-Type": "application/json"},
                         secrets={"model-key": "the-model-key-abc", "per-run": "per-run-key-xyz"})
    monkeypatch.setenv("JUDGE_KEY", "judge-key-from-env")
    with caplog.at_level(logging.WARNING):
        found = run_secrets({"litellm_api_key": "secret:per-run", "judge_litellm_api_key": "env:JUDGE_KEY",
                             "usersim_api_key": "secret:not-here", "a2a_agent_id": "secret:per-run",
                             "model_headers": {"X-Other": "env:JUDGE_KEY"}})
    assert sorted(found) == sorted(["the-model-key-abc", "gw-token-123456", "per-run-key-xyz", "judge-key-from-env",
                                    "judge-key-from-env"])
    assert "secret:not-here" in caplog.text and "usersim_api_key" in caplog.text


def test_run_secrets_need_no_model_endpoint(monkeypatch):
    install_model_config(monkeypatch, secrets={"per-run": "per-run-key-xyz"})
    assert run_secrets({"litellm_api_key": "secret:per-run"}) == ["per-run-key-xyz"]


def test_the_configured_headers_are_known_with_no_configured_key(monkeypatch):
    install_model_config(monkeypatch, base_url="https://models.test", headers={"X-Gateway-Token": "gw-token-123456"})
    assert run_secrets({}) == ["gw-token-123456"]
