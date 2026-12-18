"""The secret helpers an agent's reads and a run's export share, beside ``Secrets``: the headers that may carry a
credential, and a query string's credential-like values."""
from __future__ import annotations

from agentenv_protocol.a2a_agent import header_secrets, query_credentials


def test_every_header_but_those_that_describe_the_request_may_carry_a_credential():
    assert header_secrets({"Content-Type": "application/json", "X-Api-Key": "k", "Authorization": "Bearer t",
                           "count": 3}) == ["k", "Bearer t"]
    assert header_secrets(None) == []


def test_a_query_strings_credential_like_values_are_given_decoded_and_as_written():
    assert query_credentials("X-Amz-Signature=ab%2Fcd&page=2&token=t1&X-Amz-Algorithm=AWS4-HMAC-SHA256&key=") == [
        "ab/cd", "ab%2Fcd", "t1", "t1"]
    assert query_credentials("") == []
