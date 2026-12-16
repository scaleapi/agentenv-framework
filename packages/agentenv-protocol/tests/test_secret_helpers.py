"""The secret helpers an agent's reads and a run's export share: the forms a secret is matched in, the headers that may
carry a credential, and the credentials any URL carries in the open."""
from __future__ import annotations

from agentenv_protocol.a2a_agent import MIN_SECRET_LENGTH, header_secrets, secret_forms, url_credentials


def test_a_secret_is_matched_raw_json_escaped_and_percent_encoded():
    assert secret_forms('pa"ss ü/') == {'pa"ss ü/', 'pa\\"ss \\u00fc/', 'pa\\"ss ü/', "pa%22ss%20%C3%BC%2F"}
    assert MIN_SECRET_LENGTH == 8


def test_every_header_but_those_that_describe_the_request_may_carry_a_credential():
    assert header_secrets({"Content-Type": "application/json", "X-Api-Key": "k", "Authorization": "Bearer t",
                           "count": 3}) == ["k", "Bearer t"]
    assert header_secrets(None) == []


def test_a_url_carries_its_password_and_credential_like_query_values_in_the_open():
    url = "https://u:pw%21word@h.test/v1/agentenv-framework-long-path?X-Amz-Signature=ab%2Fcd&page=2&token=t1"
    assert sorted(set(url_credentials(url))) == sorted({"ab/cd", "ab%2Fcd", "t1", "pw%21word"})
    assert url_credentials("https://github.com/scaleapi/agentenv-framework/pull/1091") == []


def test_a_url_urlsplit_cannot_read_gives_its_query_credentials():
    assert url_credentials("https://h[x.test/p?api_key=k-0123456789&page=2#f") == ["k-0123456789", "k-0123456789"]
