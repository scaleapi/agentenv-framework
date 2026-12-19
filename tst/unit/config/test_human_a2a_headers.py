"""``[conversations.default_human_a2a_headers]``: the headers the framework sends with its own requests to the configured
human A2A endpoint, such as a credential the endpoint's identity resolver needs. They go to that endpoint and below it
alone, resolved as each request is made, and with nothing configured nothing is sent."""

import pytest

from agent_env.config.describe import explain_path
from agent_env.config.errors import ConfigError
from agent_env.store.secret_store import SecretStore
from tst.util.config import config_with_document

URL = "https://hub.example/api/v1/human"
ENV_VAR = "AGENT_ENV_HUMAN_A2A_URL"


@pytest.fixture(autouse=True)
def _clear_env(monkeypatch):
    monkeypatch.delenv(ENV_VAR, raising=False)


class _Secrets(SecretStore):
    """A secret store whose values a test changes, counting each read."""

    def __init__(self, **values):
        self.values = dict(values)
        self.reads = []

    def get(self, name):
        self.reads.append(name)
        return self.values.get(name)


def _config(headers=None, url=URL, secrets=None, **kwargs):
    conversations = {} if url is None else {"default_human_a2a_url": url}
    if headers is not None:
        conversations["default_human_a2a_headers"] = headers
    config = config_with_document({"conversations": conversations}, **kwargs)
    if secrets is not None:
        config.set_secret_store(secrets)
    return config


def test_with_no_headers_configured_none_are_sent_and_no_url_is_needed():
    assert _config().get_human_a2a_headers(f"{URL}/a2a") == {}
    assert _config(url=None).get_human_a2a_headers(f"{URL}/a2a") == {}


@pytest.mark.parametrize("url", [
    URL, f"{URL}/", f"{URL}/a2a", f"{URL}/.well-known/agent.json", f"{URL}/instance/@local/demo/draft-1/a2a",
    f"{URL}/instance/%40local%2Fdemo%2Fdraft-1/a2a", "HTTPS://Hub.Example/api/v1/human/a2a",
    "https://hub.example:443/api/v1/human/a2a",
], ids=["itself", "trailing-slash", "rpc", "card", "an-instance", "an-encoded-instance", "case", "default-port"])
def test_the_headers_go_to_the_endpoint_and_below_it(url):
    assert _config({"Authorization": "Bearer t0ken"}).get_human_a2a_headers(url) == {"Authorization": "Bearer t0ken"}


@pytest.mark.parametrize("url", [
    "https://elsewhere.example/api/v1/human/a2a", "http://hub.example/api/v1/human/a2a",
    "https://hub.example:8443/api/v1/human/a2a", "https://hub.example/api/v1/humans/a2a",
    "https://hub.example/api/v1/asks", "https://hub.example/api/v1", "https://hub.example/",
    "https://hub.example/api/v1/human/../asks", "https://hub.example/api/v1/human/%2e%2e/asks",
    "https://hub.example/api/v1/human%2F..%2Fasks", "https://hub.example/api/v1/human/x%2F..%2F..%2Fasks",
    "https://hub.example/api/v1/human/..%5Casks", "https://hub.example.attacker.example/api/v1/human/a2a",
    "https://hub.example@elsewhere.example/api/v1/human/a2a", "not a url", "", None,
], ids=["other-host", "other-scheme", "other-port", "sibling-path", "other-path", "parent-path", "root",
        "dot-segment", "encoded-dot-segment", "encoded-slash", "encoded-slash-below", "encoded-backslash",
        "host-suffix", "userinfo-host", "junk", "empty", "none"])
def test_the_headers_go_nowhere_else_and_resolve_nothing_for_another_url(url):
    secrets = _Secrets(human_a2a_auth="Bearer t0ken")
    config = _config({"Authorization": "secret:human_a2a_auth"}, secrets=secrets)

    assert config.get_human_a2a_headers(url) == {}
    assert secrets.reads == []


def test_a_configured_url_with_a_trailing_slash_scopes_the_same():
    config = _config({"Authorization": "Bearer t0ken"}, url=f"{URL}/")

    assert config.get_human_a2a_headers(f"{URL}/a2a") == {"Authorization": "Bearer t0ken"}
    assert config.get_human_a2a_headers("https://hub.example/api/v1/humans/a2a") == {}


def test_the_scope_is_the_url_the_framework_sends_to_whichever_layer_names_it(monkeypatch):
    explicit = _config({"Authorization": "Bearer t0ken"}, default_human_a2a_url="https://explicit.example/human")
    assert explicit.get_human_a2a_headers("https://explicit.example/human/a2a") == {"Authorization": "Bearer t0ken"}
    assert explicit.get_human_a2a_headers(f"{URL}/a2a") == {}

    monkeypatch.setenv(ENV_VAR, "http://localhost:8234/api/v1/human")
    config = _config({"Authorization": "Bearer t0ken"})

    assert config.get_human_a2a_headers("http://localhost:8234/api/v1/human/a2a") == {"Authorization": "Bearer t0ken"}
    assert config.get_human_a2a_headers(f"{URL}/a2a") == {}


def test_headers_with_no_human_url_configured_go_nowhere():
    assert _config({"Authorization": "Bearer t0ken"}, url=None).get_human_a2a_headers(f"{URL}/a2a") == {}


def test_env_and_secret_references_resolve(monkeypatch):
    monkeypatch.setenv("HUMAN_A2A_TENANT", "acme")
    secrets = _Secrets(human_a2a_auth="Bearer t0ken")
    config = _config({"Authorization": "secret:human_a2a_auth", "X-Tenant": "env:HUMAN_A2A_TENANT"}, secrets=secrets)

    assert config.get_human_a2a_headers(f"{URL}/a2a") == {"Authorization": "Bearer t0ken", "X-Tenant": "acme"}


def test_a_secret_is_read_afresh_for_every_request():
    secrets = _Secrets(human_a2a_auth="Bearer first")
    config = _config({"Authorization": "secret:human_a2a_auth"}, secrets=secrets)

    first = config.get_human_a2a_headers(f"{URL}/a2a")
    secrets.values["human_a2a_auth"] = "Bearer second"
    second = config.get_human_a2a_headers(f"{URL}/a2a")

    assert (first, second) == ({"Authorization": "Bearer first"}, {"Authorization": "Bearer second"})
    assert secrets.reads == ["human_a2a_auth", "human_a2a_auth"]


def test_an_unresolved_secret_fails_the_endpoints_request_naming_the_reference():
    config = _config({"Authorization": "secret:human_a2a_auth"}, secrets=_Secrets())

    with pytest.raises(ConfigError, match="secret:human_a2a_auth"):
        config.get_human_a2a_headers(f"{URL}/a2a")
    assert config.get_human_a2a_headers("https://elsewhere.example/a2a") == {}


@pytest.mark.parametrize("headers, match", [
    ("Bearer t0ken", "maps header names to strings"),
    ({"Authorization": 7}, "maps header names to strings"),
    ({"Bad Name": "x"}, "is not an HTTP header name"),
    ({"Authorization": "Bearer t0ken\r\nX-Evil: 1"}, "has a value HTTP can't carry"),
], ids=["not-a-table", "not-a-string", "bad-name", "crlf"])
def test_a_malformed_table_fails_the_endpoints_request_without_its_value_and_nothing_else(headers, match):
    config = _config(headers)

    with pytest.raises(ConfigError, match=match) as raised:
        config.get_human_a2a_headers(f"{URL}/a2a")
    assert "t0ken" not in str(raised.value)
    assert config.get_human_a2a_headers("https://elsewhere.example/a2a") == {}


def test_a_secret_that_resolves_to_a_value_http_cant_carry_is_refused_without_it():
    config = _config({"Authorization": "secret:human_a2a_auth"},
                     secrets=_Secrets(human_a2a_auth="Bearer t0ken\nX-Evil: 1"))

    with pytest.raises(ConfigError, match="has a value HTTP can't carry") as raised:
        config.get_human_a2a_headers(f"{URL}/a2a")
    assert "t0ken" not in str(raised.value)


def test_config_explain_masks_the_headers(tmp_path, monkeypatch):
    path = tmp_path / "config.toml"
    path.write_text(f'[conversations]\ndefault_human_a2a_url = "{URL}"\n'
                    '[conversations.default_human_a2a_headers]\nAuthorization = "Bearer t0ken"\n'
                    'X-Ref = "secret:human_a2a_auth"\n')
    monkeypatch.setenv("AGENT_ENV_CONFIG", str(path))

    for explained in (explain_path("conversations.default_human_a2a_headers"), explain_path("conversations")):
        assert "t0ken" not in repr(explained)
