"""What an export redacts: the run's secrets this machine's config resolves, in every form an agent's own reads redact
them in, and credential-shaped strings, never ordinary text a document is full of."""
from __future__ import annotations

import json
import logging
import time
from urllib.parse import quote

import pytest

from agent_env.trajectory import CREDENTIAL_SHAPES, RUN_SECRET, Redactor, run_secrets
from agent_env.config import runtime
from agent_env.store import LocalSecretStore
from agent_env.trajectory.secrets import URL_CREDENTIAL
from tst.util.config import config_with_document, install_model_config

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
    ("openai-style-key", "sk-proj-" + "yA3" * 14),
    ("openai-style-key", "sk-" + "Z1" * 11),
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
    "the sk-learn-preprocessing-pipeline-docs and sk-some-long-lowercase-slug-name pages",
    "https://github.com/scaleapi/agentenv-framework/pull/1091?tab=files and https://docs.test/search?q=secret+keys&page=10",
    "the authorization flow, a bearer bond, Authorization: required, bearer instruments-without-digits",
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


@pytest.mark.parametrize(("text", "kept", "redacted"), [
    ("curl -H 'Authorization: Bearer abcdefghijklmnop1234' https://api.test", "Authorization: Bearer ",
     "abcdefghijklmnop1234"),
    ('{"authorization": "Basic dXNlcjpwYXNzd29yZA=="}', '"authorization": "Basic ', "dXNlcjpwYXNzd29yZA=="),
    ("-H 'Proxy-Authorization: Token abc123def456'", "Proxy-Authorization: Token ", "abc123def456"),
    ("send it with Bearer 0123456789abcdefXYZ please", "with Bearer ", "0123456789abcdefXYZ"),
])
def test_an_authorization_header_or_bearer_token_has_its_credential_redacted(text, kept, redacted):
    result = Redactor().redact(text)
    assert kept in result and redacted not in result and f"[redacted:{len(redacted)}]" in result


@pytest.mark.parametrize(("url", "credentials", "kept"), [
    ("https://user:s3cretpassw0rd@db.example.test/x", ["s3cretpassw0rd"], "https://user:"),
    ("postgres://admin:hunter2hunter2@db:5432/app", ["hunter2hunter2"], "@db:5432/app"),
    ("https://b.s3.amazonaws.com/k?X-Amz-Algorithm=AWS4-HMAC-SHA256&X-Amz-Signature=abcdef0123456789",
     ["abcdef0123456789"], "X-Amz-Algorithm=AWS4-HMAC-SHA256"),
    ("https://api.test/v1/items?api_key=k-0123456789&page=2&access_token=tok-abcdefgh", ["k-0123456789", "tok-abcdefgh"],
     "&page=2"),
    ("https://h.test/?password=abc?defghijk&x=1", ["abc?defghijk"], "&x=1"),
])
def test_a_urls_password_and_credential_like_query_values_are_redacted(url, credentials, kept):
    redactor = Redactor()
    result = redactor.redact(f"fetched {url} ok")
    assert kept in result and not any(credential in result for credential in credentials)
    assert redactor.counts[URL_CREDENTIAL] == len(credentials)


def _install(monkeypatch, document: dict, secrets: dict[str, str]) -> None:
    config = config_with_document(document)
    config.set_secret_store(LocalSecretStore(values=secrets, use_env=False))
    monkeypatch.setattr(runtime, "_config", config)
    monkeypatch.delenv("LITELLM_API_KEY", raising=False)
    monkeypatch.delenv("LITELLM_BASE_URL", raising=False)


def test_a_configured_key_or_header_that_does_not_resolve_here_is_named_in_a_warning(monkeypatch, caplog):
    _install(monkeypatch, {"model": {"base_url": "https://models.test", "api_key": "secret:gone",
                                     "headers": {"X-Gateway-Token": "secret:also-gone"}}}, {})
    with caplog.at_level(logging.WARNING):
        assert run_secrets({}) == []
    assert "[model] api_key doesn't resolve here" in caplog.text and "secret:gone" in caplog.text
    assert "[model.headers] doesn't resolve here" in caplog.text


def test_nothing_configured_is_no_warning(monkeypatch, caplog):
    _install(monkeypatch, {}, {})
    with caplog.at_level(logging.WARNING):
        assert run_secrets({}) == []
    assert not caplog.text


def test_a_url_inside_another_urls_text_has_its_credentials_redacted_too():
    text = "see https://ex(https://admin:p4Ssw0rd-inner@db.test:5432/app)ample.com/ now"
    result = Redactor().redact(text)
    assert "p4Ssw0rd-inner" not in result and "https://ex(https://admin:[redacted:14]@db.test" in result


def test_a_urls_credentials_are_read_before_a_known_secret_in_its_host_is_redacted():
    redactor = Redactor(["host-secret-value"])
    result = redactor.redact("GET https://admin:unlisted-password@a.host-secret-value.test/x?token=tok-0123456789 ok")
    assert not any(secret in result for secret in ("unlisted-password", "tok-0123456789", "host-secret-value"))
    assert redactor.counts == {URL_CREDENTIAL: 2, RUN_SECRET: 1}


@pytest.mark.parametrize("text", ["https://h[x.test/p?api_key=k-0123456789#f", "http://[::1:8080/a?token=tok-01234567"])
def test_a_url_no_parser_would_read_still_has_its_query_credentials_redacted(text):
    result = Redactor().redact(text)
    assert "k-0123456789" not in result and "tok-01234567" not in result


def test_a_long_run_of_adjacent_urls_is_read_once():
    urls = ",".join(f"https://u{n}.test/p?page={n}" for n in range(40_000)) + ",https://x.test/?token=tok-0123456789"
    started = time.monotonic()
    result = Redactor().redact(urls)
    assert time.monotonic() - started < 10
    assert "tok-0123456789" not in result and result.count("https://") == 40_001


def test_many_distinct_url_credentials_are_redacted_in_one_pass():
    urls = ",".join(f"https://u{n}:pw{n}-xxxxxx@h.test/p?token=tok{n}-xxxxxx" for n in range(20_000))
    started = time.monotonic()
    redactor = Redactor()
    result = redactor.redact(urls)
    assert time.monotonic() - started < 10
    assert "-xxxxxx" not in result and redactor.counts == {URL_CREDENTIAL: 40_000}


def test_a_token_right_before_another_urls_scheme_is_redacted_whole():
    text = "goto('https://h.test/?next=https://x.test&token=t0KiMoLq-Une.VgWFMWT2xvPI.ttps://example.com')"
    result = Redactor().redact(text)
    assert "t0KiMoLq" not in result and "VgWFMWT2xvPI" not in result and "ttps://example.com')" in result
