"""A judge's context facts show no credential: a path through one, or through the run's ``user_overrides``, renders as
unavailable, and a value holding one renders without it, each with a warning; every other value renders as it did."""

from __future__ import annotations

import json
import logging

import pytest

from agent_env.task_step.context import _REDACTED_KEYS, credential_key
from agent_env.task_step.scrub import ScrubRegistry
from agent_env.task_step.task_steps.verifiers.rubrics_verifier import (
    CONTEXT_FACT_MAX_CHARS,
    CONTEXT_FACT_NOT_AVAILABLE,
    resolve_context_facts,
)
from tst.unit.task_step.verifiers.test_judge_inputs_stored import _Store, _using
from tst.unit.task_step.verifiers.test_rubrics_verifier_golden import _context, _step
from tst.unit.task_step.verifiers.test_rubrics_verifier_judge_settings import _grade, _llm

NO_SECRETS = ScrubRegistry()

MODEL_KEY = "sk-decrypted-model-key-0123456789"
CAPABILITY_NAMES = ["control_token", "vnc_url", "tunnel_urls", "staging_url", "db_web_url", "db_mcp_url", "egress_proxy"]

# The shapes stored fact paths read: script results, trigger state, verifier output, hook summaries.
RUN = {
    "script_results": {"ask_human_records": {"records": [{"question": "Which room?", "answer": "B"}], "count": 1}},
    "env_trigger_state": {"brookfield-coop-v1": {"error": None, "statuses": {"t1": "fired", "t2": "pending"}}},
    "verifications": {"author-evidence": {"results": [{"detail": "ok", "score": 1.0}, {"detail": "no", "score": 0}],
                                          "passed": True}},
    "agent_trigger_state": {"kai-usersim": {"fired": [1, 2], "last": {"at": "2026-12-17T10:00:00Z"}}},
    "post_turn_hook_summaries": {"ask": {"gates": {"milestones": [{"status": "met"}]}}},
    "env_trigger_registrations": [{"id": "t1", "at": 3}],
    "evidence": "Café ½ ²",
    "long": "x" * 2000,
}


def _paths(node, prefix: str = ""):
    """Every path into ``node``, parents before children."""
    items = node.items() if isinstance(node, dict) else enumerate(node) if isinstance(node, list) else ()
    for key, child in items:
        path = f"{prefix}.{key}" if prefix else str(key)
        yield path
        yield from _paths(child, path)


def _before(value) -> str:
    text = json.dumps(value, ensure_ascii=False, sort_keys=True, default=str)
    return text[:CONTEXT_FACT_MAX_CHARS] + "…" if len(text) > CONTEXT_FACT_MAX_CHARS else text


def test_every_path_and_parent_into_a_run_without_credentials_renders_as_before(caplog):
    paths = list(_paths(RUN))
    facts = {f"f{i}": path for i, path in enumerate(paths)}

    with caplog.at_level(logging.WARNING):
        rendered = resolve_context_facts(facts, RUN, NO_SECRETS)

    expected = []
    for label, path in facts.items():
        node = RUN
        for segment in path.split("."):
            node = node[int(segment)] if isinstance(node, list) else node[segment]
        expected.append((label, _before(node)))
    assert rendered == expected and len(paths) > 30
    assert not caplog.records


@pytest.mark.parametrize("path", [
    "user_overrides", "user_overrides.agent_model", "user_overrides.litellm_api_key",
    *(f"script_results.out.{name}" for name in sorted(_REDACTED_KEYS) + CAPABILITY_NAMES),
    "agent_changelog.0.staging_url", "verifications.v.control_token.0",
])
def test_a_path_through_a_credential_renders_unavailable_with_a_warning(path, caplog):
    metadata = {"user_overrides": {"agent_model": "m", "litellm_api_key": MODEL_KEY},
                "script_results": {"out": {name: MODEL_KEY for name in [*_REDACTED_KEYS, *CAPABILITY_NAMES]}},
                "agent_changelog": [{"staging_url": f"https://store.test/stage?sig={MODEL_KEY}"}],
                "verifications": {"v": {"control_token": [MODEL_KEY]}}}

    with caplog.at_level(logging.WARNING):
        assert resolve_context_facts({"fact": path}, metadata, NO_SECRETS) == [("fact", CONTEXT_FACT_NOT_AVAILABLE)]

    [record] = caplog.records
    assert "'fact'" in record.getMessage() and path in record.getMessage() and MODEL_KEY not in record.getMessage()


def test_only_the_runs_own_user_overrides_are_withheld_not_a_key_of_that_name_deeper_down(caplog):
    metadata = {"script_results": {"user_overrides": {"seen": 1}}}

    with caplog.at_level(logging.WARNING):
        assert resolve_context_facts({"f": "script_results.user_overrides"}, metadata, NO_SECRETS) == [
            ("f", '{"seen": 1}')]
    assert not caplog.records


def test_a_value_holding_credentials_renders_without_them_and_keeps_the_rest(caplog):
    changelog = [{"version": 2, "staging_url": "https://store.test/stage?sig=s1"},
                 {"version": 3, "staging_url": "https://store.test/stage?sig=s2", "notes": "fix"}]
    metadata = {"agent_changelog": changelog,
                "script_results": {"run": {"stdout": "done", "headers": {"control_token": "t0k", "x": 1},
                                           "remote_tokens": {"gh": "ghp_x"}, "litellm_api_key": "secret:KEY"}}}

    with caplog.at_level(logging.WARNING):
        rendered = dict(resolve_context_facts({"log": "agent_changelog", "run": "script_results.run"}, metadata,
                                              NO_SECRETS))

    assert rendered["log"] == '[{"version": 2}, {"notes": "fix", "version": 3}]'
    assert rendered["run"] == '{"headers": {"x": 1}, "stdout": "done"}'
    assert [r.getMessage() for r in caplog.records] == [
        "context_facts_for_judge 'log': agent_changelog holds staging_url, which a judge isn't shown; it renders "
        "without them",
        "context_facts_for_judge 'run': script_results.run holds control_token, litellm_api_key, remote_tokens, which "
        "a judge isn't shown; it renders without them"]


@pytest.mark.parametrize("segment", ["²", "٣", "１"])
def test_a_list_index_that_isnt_ascii_digits_renders_unavailable_instead_of_raising(segment):
    step = _step(context_facts_for_judge={"f": f"items.{segment}"})

    assert resolve_context_facts(step.context_facts_for_judge, {"items": ["a", "b", "c", "d"]}, NO_SECRETS) == [
        ("f", CONTEXT_FACT_NOT_AVAILABLE)]


def test_lint_warns_of_a_fact_path_through_a_credential_and_of_no_other():
    step = _step(context_facts_for_judge={"model": "user_overrides.agent_model", "token": "script_results.x.vnc_url",
                                          "ok": "verifications.v.passed"})

    assert step.config_warnings() == [
        "context_facts_for_judge 'model': user_overrides.agent_model goes through user_overrides, which a judge isn't "
        f"shown, so the judge always sees {CONTEXT_FACT_NOT_AVAILABLE}",
        "context_facts_for_judge 'token': script_results.x.vnc_url goes through vnc_url, which a judge isn't shown, so "
        f"the judge always sees {CONTEXT_FACT_NOT_AVAILABLE}"]


def test_every_redacted_key_is_a_credential():
    assert all(credential_key(key) for key in _REDACTED_KEYS)
    assert not any(credential_key(key) for key in ("mcp_url", "gateway_url", "a2a_url", "user_overrides"))


@pytest.mark.asyncio
async def test_the_model_key_a_runner_writes_into_user_overrides_reaches_neither_the_judge_nor_its_recorded_input(
        monkeypatch):
    """As the hub runs a step: the decrypted model key in ``metadata.user_overrides`` before the judge runs."""
    store = _using(monkeypatch, _Store())
    requests = _llm(monkeypatch)
    context = _context({"litellm_api_key": MODEL_KEY, "model_headers": {"X-Key": MODEL_KEY}, "agent_model": "m"})
    context.metadata["agent_changelog"] = [{"version": 1, "staging_url": f"https://store.test/stage?sig={MODEL_KEY}"}]
    context.metadata["script_results"] = {"probe": {"rows": 3}}
    step = _step(context_facts_for_judge={"key": "user_overrides.litellm_api_key", "overrides": "user_overrides",
                                          "changelog": "agent_changelog", "rows": "script_results.probe.rows"})

    grade = await _grade(step, context)

    prompts = json.dumps([r["messages"] for r in requests])
    assert MODEL_KEY not in prompts and "store.test" not in prompts
    for label in ("key", "overrides"):
        assert f"- {label}: {CONTEXT_FACT_NOT_AVAILABLE}" in prompts
    assert '- changelog: [{\\"version\\": 1}]' in prompts and "- rows: 3" in prompts
    assert grade["judge_calls"] and store.objects
    assert not any(MODEL_KEY.encode() in data for data in store.objects.values())
    assert MODEL_KEY not in json.dumps(grade, default=str)


@pytest.mark.asyncio
async def test_a_fact_holding_a_value_the_run_scrubs_is_redacted_before_it_is_cut(monkeypatch):
    """A fact is cut at ``CONTEXT_FACT_MAX_CHARS``: the judge reads it from the run's metadata as stored, so a value
    across the cut is redacted whole."""
    _using(monkeypatch, _Store())
    requests = _llm(monkeypatch)
    secret = "sk-fact-0123456789abcdef"
    context = _context({"agent_model": "m"})
    context.scrub_registry.add(secret, "API_TOKEN")
    context.metadata["script_results"] = {"note": "n" * (CONTEXT_FACT_MAX_CHARS - 9) + secret}

    await _grade(_step(context_facts_for_judge={"note": "script_results.note"}), context)

    prompts = json.dumps([r["messages"] for r in requests])
    assert secret[:8] not in prompts and "n" * (CONTEXT_FACT_MAX_CHARS - 9) + "[redacte" in prompts


@pytest.mark.asyncio
async def test_a_credential_is_left_out_of_a_fact_before_a_value_the_run_scrubs_renames_its_key(monkeypatch):
    """A key that holds a scrubbed value is still a credential's name: it is left out before the fact is redacted."""
    _using(monkeypatch, _Store())
    requests = _llm(monkeypatch)
    context = _context({"agent_model": "m"})
    context.scrub_registry.add("control_token", "API_TOKEN")
    context.metadata["script_results"] = {"out": {"control_token": "another-private-token", "rows": 3}}

    await _grade(_step(context_facts_for_judge={"out": "script_results.out"}), context)

    prompts = json.dumps([r["messages"] for r in requests])
    assert "another-private-token" not in prompts and '- out: {\\"rows\\": 3}' in prompts
