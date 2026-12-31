"""What the Mistral Vibe agent's relay does to a model call on its way to the endpoint, checked offline: the headers it
adds, the fields it leaves out of a body, and the resend after a strict endpoint refuses a field."""

import json

from tst.unit.agents.mistral_vibe.agent import a2a_server


def test_the_relay_sends_the_key_and_the_runs_attribution():
    headers = a2a_server.relay_headers("sk-test", "project", "task", {})

    assert headers == {"Authorization": "Bearer sk-test", "x-litellm-customer-id": "project",
                       "x-litellm-tags": "projectId:project,taskId:task"}


def test_configured_tags_win_over_the_runs_and_their_header_name_is_matched_in_any_case():
    headers = a2a_server.relay_headers(None, "project", "task", {"X-LiteLLM-Tags": "projectId:configured,team:x"})

    assert headers == {"x-litellm-customer-id": "project",
                       "x-litellm-tags": "projectId:configured,team:x,taskId:task"}


def test_a_run_without_attribution_keeps_the_configured_headers_as_they_are():
    assert a2a_server.relay_headers(None, None, None, {"x-smig-tags": "projectId:p"}) == {"x-smig-tags": "projectId:p"}


def test_a_streamed_call_asks_for_usage_and_loses_prefix_false():
    body = {"stream": True, "messages": [{"role": "assistant", "content": "hi", "prefix": False},
                                         {"role": "assistant", "content": "", "prefix": True}]}

    sent = json.loads(a2a_server.prepared(json.dumps(body).encode()))

    assert sent["stream_options"] == {"include_usage": True}
    assert sent["messages"] == [{"role": "assistant", "content": "hi"},
                                {"role": "assistant", "content": "", "prefix": True}]


def test_a_body_the_relay_has_nothing_to_change_in_goes_as_it_was():
    body = b'{"messages": [{"role": "user", "content": "hi"}]}'

    assert a2a_server.prepared(body) is body
    assert a2a_server.prepared(b"not json") == b"not json"


def _refusal(*locs):
    return json.dumps({"detail": [{"type": "extra_forbidden", "loc": list(loc)} for loc in locs]}).encode()


def test_a_422_naming_message_fields_resends_without_them_null_ones_included():
    body = json.dumps({"messages": [{"role": "user", "content": "hi", "name": None},
                                    {"role": "assistant", "content": "", "reasoning": "r"}]}).encode()

    resent, dropped = a2a_server.without_refused_fields(
        422, body, _refusal(["body", "messages", 0, "name"], ["body", "messages", 1, "assistant", "reasoning"]))

    assert dropped == ["messages[0].name", "messages[1].reasoning"]
    assert json.loads(resent)["messages"] == [{"role": "user", "content": "hi"}, {"role": "assistant", "content": ""}]


def test_any_other_refusal_is_not_resent():
    body = json.dumps({"messages": [{"role": "user", "content": "hi"}]}).encode()

    assert a2a_server.without_refused_fields(400, body, _refusal(["body", "messages", 0, "name"])) is None
    assert a2a_server.without_refused_fields(422, body, _refusal(["body", "messages", 0, "name"])) is None
    assert a2a_server.without_refused_fields(422, body, _refusal(["body", "model"])) is None
    assert a2a_server.without_refused_fields(422, body, b"{}") is None


def test_the_card_offers_mcp_and_its_native_trajectory():
    uris = {extension.uri for extension in a2a_server.AGENT_CARD.capabilities.extensions}

    assert any("mcp-config" in uri for uri in uris) and any("trajectory" in uri for uri in uris)
