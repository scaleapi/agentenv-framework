"""A run's scrub registry: each env value its templates resolve under a variable or key name that looks secret, kept out
of what the run records (the stored context, the diffs and their journal, its errors and its step failure logs) but
not out of the deployed envs, agents and sandboxes teardown and resume read back; and every record as before when it
holds nothing."""

from __future__ import annotations

import copy
import dataclasses
import json
import logging
import os
from pathlib import Path
from typing import Any
from urllib.parse import quote

import pytest
from click.testing import CliRunner

import agent_env.task_step.scrub as scrub_mod
from agent_env.cli import cli
from agent_env.config import set_document_store
from agent_env.config.runtime import Config
from agent_env.store import LocalSqliteDocumentStore
from agent_env.runner.runner import RunStatus, run_outcome
from agent_env.task.store import (
    TASK_INSTANCES_COLLECTION,
    TASK_STEP_JOURNAL_COLLECTION,
    TaskInstanceStore,
    set_task_instance_store,
)
from agent_env.task.task import Task
from agent_env.task_step.context import DeployedSandbox, PromptResponse, TaskStepContext
from agent_env.task_step.context_ops import build_context_update_ops
from agent_env.task_step.scrub import ScrubRegistry
from agent_env.task_step.task_step import RetryConfig, TaskStep
from agent_env.task_step.templates import register_run_secrets
from tst.unit.bundle._support import layout
from tst.unit.task_step.templates_test import _Templated

SECRET = "sk-scrub-0123456789"
REDACTED = f"[redacted:{len(SECRET)}]"


class _Leaky(TaskStep):
    """A step that doesn't scrub what it writes: the host's ``SCRUB_TOKEN`` into the context, as a value and as a key,
    and a prompt response, and into its error on each of its first ``failures`` runs."""

    type = "test_leaky"

    def __init__(self, id: str, version: int | None = None, failures: int = 0, depends_on: list | None = None,
                 fail_task_on_error: bool = True, retry_config: RetryConfig | None = None):
        super().__init__(id, version, depends_on, fail_task_on_error, retry_config)
        self.failures, self.runs = failures, 0

    async def execute(self, context: TaskStepContext) -> TaskStepContext:
        self.runs += 1
        said = f"{self.id} saw {os.environ['SCRUB_TOKEN']}"
        context.metadata.setdefault("said", {})[self.id] = said
        context.metadata.setdefault("keyed", {})[said] = [self.id]
        context.prompt_responses.append(PromptResponse(prompt_id=f"{self.id}-{self.runs}", response=said,
                                                       step_id=self.id))
        if self.runs <= self.failures:
            raise RuntimeError(said)
        return context

    def to_dict(self) -> dict[str, Any]:
        return {**super().to_dict(), "failures": self.failures}

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> _Leaky:
        return cls(**cls._base_from_dict(data), failures=data.get("failures", 0))


class _Reader(TaskStep):
    """A step that keeps what it reads of ``early``'s writes, its metadata entry and every reply, on each run, and fails
    its first ``failures`` runs."""

    type = "test_reader"

    def __init__(self, id: str, version: int | None = None, failures: int = 0, depends_on: list | None = None,
                 fail_task_on_error: bool = True, retry_config: RetryConfig | None = None):
        super().__init__(id, version, depends_on, fail_task_on_error, retry_config)
        self.failures, self.seen = failures, []

    async def execute(self, context: TaskStepContext) -> TaskStepContext:
        self.seen.append((context.metadata["said"]["early"], [r.response for r in context.prompt_responses]))
        if len(self.seen) <= self.failures:
            raise RuntimeError("not yet")
        return context

    def to_dict(self) -> dict[str, Any]:
        return {**super().to_dict(), "failures": self.failures}

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> _Reader:
        return cls(**cls._base_from_dict(data), failures=data.get("failures", 0))


class _Overwriter(TaskStep):
    """A step that keeps what it reads of ``early``'s metadata entry on each run, and on its first run writes the host's
    ``SCRUB_OTHER`` over it and fails."""

    type = "test_overwriter"

    def __init__(self, id: str, version: int | None = None, depends_on: list | None = None,
                 fail_task_on_error: bool = True, retry_config: RetryConfig | None = None):
        super().__init__(id, version, depends_on, fail_task_on_error, retry_config)
        self.seen = []

    async def execute(self, context: TaskStepContext) -> TaskStepContext:
        self.seen.append(context.metadata["said"]["early"])
        if len(self.seen) == 1:
            context.metadata["said"]["early"] = f"early saw {os.environ['SCRUB_OTHER']}"
            raise RuntimeError("not yet")
        return context


@pytest.fixture
def store(tmp_path):
    doc = LocalSqliteDocumentStore(str(tmp_path / "instances.db"))
    doc.ensure_index(TASK_INSTANCES_COLLECTION, ["instance_id"], unique=True)
    doc.ensure_index(TASK_STEP_JOURNAL_COLLECTION, ["instance_id", "step_id"], unique=True)
    doc.ensure_index(TASK_STEP_JOURNAL_COLLECTION, ["instance_id", "seq"])
    set_document_store(doc)
    instance_store = TaskInstanceStore()
    set_task_instance_store(instance_store)
    try:
        yield instance_store
    finally:
        set_task_instance_store(None)


def _stored_bytes(tmp_path: Path) -> bytes:
    """Everything the run's document store wrote, its journal and write-ahead log included."""
    return b"".join(path.read_bytes() for path in sorted(tmp_path.glob("instances.db*")))


def _secret_template(name: str = "API_TOKEN", variable: str = "SCRUB_TOKEN") -> _Templated:
    return _Templated("t", env={name: f"${{env:{variable}}}"})


# --------------------------------------------------------------------------- #
# The registry                                                                  #
# --------------------------------------------------------------------------- #
def test_a_value_under_a_secret_name_is_redacted_raw_json_escaped_and_percent_encoded():
    registry = ScrubRegistry()
    value = 'pa"ss/w0rd é'
    registry.add(value, "DB_PASSWORD")

    scrubbed = registry.scrub({"raw": f"x{value}x", "json": json.dumps({"v": value}),
                               "url": f"?p={quote(value, safe='')}", value: [value]})

    assert value not in json.dumps(scrubbed, ensure_ascii=False)
    assert quote(value, safe="") not in scrubbed["url"]
    assert scrubbed["raw"] == f"x[redacted:{len(value)}]x" and list(scrubbed)[-1] == f"[redacted:{len(value)}]"


@pytest.mark.parametrize("names,kept", [
    (("API_TOKEN",), True), (("MODE", "Authorization"), True), (("my_secret", 0), True),
    (("MODE",), False), (("MODE", 3), False), (("OPENAI_KEY",), False),
])
def test_a_value_is_scrubbed_when_the_variable_or_the_key_it_came_under_looks_secret(names, kept):
    registry = ScrubRegistry()
    registry.add(SECRET, *names)

    assert (registry.scrub(f"a {SECRET}") == f"a {REDACTED}") is kept


def test_a_value_under_eight_characters_is_never_scrubbed():
    registry = ScrubRegistry()
    registry.add("short12", "API_TOKEN")

    assert registry.scrub("a short12") == "a short12" and not registry.held
    registry.add("long1234", "API_TOKEN")
    assert registry.held


def test_a_registry_that_holds_nothing_hands_back_what_it_is_given():
    registry, value = ScrubRegistry(), {"said": [f"saw {SECRET}"]}
    registry.add(SECRET, "MODE")

    assert registry.scrub(value) is value and ScrubRegistry().scrub(value) is value


def test_a_copy_of_the_context_shares_its_registry_and_no_stored_form_holds_it():
    context = TaskStepContext()
    context.scrub_registry.add(SECRET, "API_TOKEN")

    assert copy.deepcopy(context).scrub_registry is context.scrub_registry
    assert set(context.to_safe_dict()) == {f.name for f in dataclasses.fields(TaskStepContext)}
    assert TaskStepContext.from_dict(context.to_dict()).scrub(SECRET) == SECRET


def test_register_run_secrets_reads_each_steps_env_and_header_templates_with_the_runs_step_params(monkeypatch):
    monkeypatch.setenv("SCRUB_TOKEN", SECRET)
    monkeypatch.setenv("SCRUB_OTHER", "other-secret-value")
    monkeypatch.setenv("SCRUB_PLAIN", "plain-but-long-value")
    monkeypatch.setenv("SCRUB_TEXT", "text-secret-value")
    monkeypatch.delenv("SCRUB_UNSET", raising=False)
    context = TaskStepContext(metadata={"user_overrides": {"step_params": {
        "b": {"headers": {"X-Auth-Token": "Bearer ${env:SCRUB_OTHER}"}}}}})
    steps = [_Templated("a", env={"API_TOKEN": "${env:SCRUB_TOKEN}", "GONE": "${env:SCRUB_UNSET}"}),
             _Templated("b", headers={"X-Auth-Token": "literal"}),
             _Templated("c", env={"MODE": "${env:SCRUB_PLAIN}"}, data={"api_token": "${env:SCRUB_TEXT}"})]

    register_run_secrets(steps, context)

    assert context.scrub(f"{SECRET} other-secret-value plain-but-long-value text-secret-value") == (
        f"{REDACTED} [redacted:18] plain-but-long-value text-secret-value")


@pytest.mark.asyncio
async def test_resolve_templates_gives_the_context_each_value_it_resolves(monkeypatch):
    monkeypatch.setenv("SCRUB_TOKEN", SECRET)
    context = TaskStepContext()

    await _Templated("s", headers={"Authorization": "${env:SCRUB_TOKEN}"}).resolve_templates(context)

    assert context.scrub(SECRET) == REDACTED


# --------------------------------------------------------------------------- #
# What a run records                                                            #
# --------------------------------------------------------------------------- #
@pytest.mark.asyncio
async def test_a_run_keeps_a_secret_named_value_out_of_every_record_and_its_failure_logs(store, tmp_path,
                                                                                       monkeypatch, caplog):
    monkeypatch.setenv("SCRUB_TOKEN", SECRET)
    context = TaskStepContext()
    caplog.set_level(logging.INFO)

    with pytest.raises(RuntimeError) as raised:
        await Task(id="t", version=1, steps=[_Leaky("early"), _secret_template(), _Leaky("late", failures=1)]).run(
            context=context)

    assert SECRET.encode() not in _stored_bytes(tmp_path)
    instance = store.get(context.instance_id)
    assert instance.status == "failed" and instance.error == f"late saw {REDACTED}"
    assert instance.context["metadata"]["said"] == {"early": f"early saw {REDACTED}", "late": f"late saw {REDACTED}"}
    assert [p["response"] for p in instance.context["prompt_responses"]] == [f"early saw {REDACTED}",
                                                                             f"late saw {REDACTED}"]
    assert instance.context["metadata"]["keyed"] == {f"early saw {REDACTED}": ["early"],
                                                     f"late saw {REDACTED}": ["late"]}
    assert REDACTED in json.dumps(instance.context["metadata"]["failed_steps"])
    assert SECRET not in caplog.text and f"Step late failed (fatal): late saw {REDACTED}" in caplog.text
    assert run_outcome(context, raised.value) == (RunStatus.FAILED, f"RuntimeError: late saw {REDACTED}")
    assert SECRET not in run_outcome(context)[1]
    assert context.metadata["said"]["early"] == f"early saw {SECRET}"
    assert SECRET not in json.dumps(context.metadata["failed_steps"])


def test_a_key_that_holds_a_scrubbed_value_is_redacted_from_each_path_a_diff_writes():
    pre = TaskStepContext(metadata={"gone": {SECRET: 1, "kept": 1}, "set": {}})
    post = copy.deepcopy(pre)
    post.scrub_registry.add(SECRET, "API_TOKEN")
    del post.metadata["gone"][SECRET]
    post.metadata["set"][SECRET] = "v"
    post.metadata["listed"] = {SECRET: [SECRET]}

    ops = build_context_update_ops(pre, post)

    assert (ops.sets, ops.add_to_sets, ops.unsets) == (
        {f"context.metadata.set.{REDACTED}": "v"}, {f"context.metadata.listed.{REDACTED}": [REDACTED]},
        {f"context.metadata.gone.{REDACTED}"})


def test_two_keys_that_scrub_alike_are_one_path_so_the_completion_write_stays_valid():
    other = "B" * len(SECRET)
    pre = TaskStepContext(metadata={"by_token": {SECRET: 1}, "mixed": {}})
    pre.scrub_registry.add(SECRET, "API_TOKEN")
    pre.scrub_registry.add(other, "OTHER_TOKEN")
    post = copy.deepcopy(pre)
    post.metadata["by_token"] = {other: 2}
    post.metadata["mixed"] = {SECRET: 1, other: {"k": 2}}

    spec = build_context_update_ops(pre, post).to_update_spec()

    spec.validate()
    assert (spec.set, spec.unset) == (
        {f"context.metadata.by_token.{REDACTED}": 2, f"context.metadata.mixed.{REDACTED}.k": 2}, set())


@pytest.mark.parametrize("seeded", [True, False])
def test_a_value_that_spells_a_redacted_key_leaves_that_key_out_of_a_diff(seeded):
    pre = None if seeded else TaskStepContext(metadata={"user_overrides": {}})
    post = TaskStepContext(metadata={"user_overrides": {"litellm_api_key": "sk-other-0123456789", "kept": 1}})
    post.scrub_registry.add("litellm_api_key", "API_TOKEN")

    ops = build_context_update_ops(pre, post)

    assert "sk-other" not in json.dumps(ops.to_journal_dict())
    assert ops.sets == {"context.metadata.user_overrides.kept": 1}


def test_scrub_text_keeps_json_lines_as_lines_and_other_text_as_text():
    registry = ScrubRegistry()
    registry.add(SECRET, "API_TOKEN")
    untouched = '{"a": 1}\n'

    assert registry.scrub_text(f'{{"a":"{SECRET}"}}\n\n[1,"{SECRET}"]\n') == f'{{"a": "{REDACTED}"}}\n\n[1, "{REDACTED}"]\n'
    assert registry.scrub_text(f'"{SECRET}" and {{"a":1}}') == f'"{REDACTED}" and {{"a":1}}'
    assert registry.scrub_text(untouched) is untouched


def test_scrub_text_redacts_a_string_holding_json_as_parsed_values_so_it_still_parses():
    """An OpenTelemetry span's completion is a JSON document inside a string: scrubbed as text, a digit-only value it
    holds as a number would leave it unparseable."""
    registry = ScrubRegistry()
    registry.add("12345678", "ACCOUNT_PASSWORD")
    completion = json.dumps({"count": 12345678, "note": "pin 12345678", "screenshot": "/9j/AAAA"})
    span = {"attributes": {"gen_ai.completion": completion}}

    for text, read in ((json.dumps([span]), lambda out: json.loads(out)[0]),
                       (json.dumps([span], indent=2), lambda out: json.loads(out)[0]),
                       (json.dumps(span) + "\n" + json.dumps(span), lambda out: json.loads(out.splitlines()[1]))):
        inner = json.loads(read(registry.scrub_text(text))["attributes"]["gen_ai.completion"])
        assert inner == {"count": 12345678, "note": "pin [redacted:8]", "screenshot": "/9j/AAAA"}


@pytest.mark.parametrize("value", ['{"key": "abcdefgh"}', '{"key":"abcdefgh"}', '[{"key": "abcdefgh"}, 1]'])
def test_scrub_text_redacts_a_value_that_is_itself_json_wherever_parsed_json_holds_it(value):
    """A value that is itself a JSON object or array, such as a credentials file, isn't parsed apart and written again:
    a string equal to it, a string holding it written another way, and an object or array equal to it are redacted."""
    registry = ScrubRegistry()
    registry.add(value, "CREDENTIALS_JSON")
    structure = json.loads(value)
    marker = f"[redacted:{len(value)}]"
    span = {"attributes": {"gen_ai.prompt": value, "gen_ai.completion": json.dumps({"creds": structure, "count": 7}),
                           "pretty": json.dumps(structure, indent=2)}}
    document = {"spans": [span], "creds": structure, "kept": "abcdefg"}

    for text, read in ((json.dumps(document), json.loads), (json.dumps(document, indent=2), json.loads),
                       (json.dumps(span) + "\n" + json.dumps(document), lambda out: json.loads(out.splitlines()[1]))):
        out = registry.scrub_text(text)
        assert "abcdefgh" not in out
        scrubbed = read(out)
        attributes = scrubbed["spans"][0]["attributes"]
        assert attributes["gen_ai.prompt"] == attributes["pretty"] == marker
        assert json.loads(attributes["gen_ai.completion"]) == {"creds": marker, "count": 7}
        assert scrubbed["creds"] == marker and scrubbed["kept"] == "abcdefg"


def test_scrub_text_redacts_an_object_equal_to_a_value_that_is_itself_json_when_no_text_matches_it():
    registry = ScrubRegistry()
    registry.add('{"key":"abcdefgh"}', "CREDENTIALS_JSON")

    out = registry.scrub_text(json.dumps({"creds": {"key": "abcdefgh"}, "n": 1}))

    assert json.loads(out) == {"creds": "[redacted:18]", "n": 1}


def test_scrub_text_keeps_json_it_redacts_nothing_in_as_written():
    registry = ScrubRegistry()
    registry.add('{"key": "abcdefgh"}', "CREDENTIALS_JSON")
    text = '{"a":   {"key": "other"},\n "b": "{\\"x\\":1}"}'

    assert registry.scrub_text(text) == text


@pytest.mark.parametrize("value", ["metadata", "prompt_responses", "context.metadata", "ontext.prompt_re"])
def test_a_value_the_field_s_own_name_holds_leaves_the_field_a_diff_writes_to_as_it_is(value):
    pre = TaskStepContext(metadata={"set": {}}, prompt_responses=[])
    post = copy.deepcopy(pre)
    post.scrub_registry.add(value, "API_TOKEN")
    post.metadata["grades"] = {value: 1}
    post.metadata["set"]["k"] = value
    post.prompt_responses.append(PromptResponse(prompt_id="p", response="r"))

    ops = build_context_update_ops(pre, post)

    assert ops.sets == {
        "context.metadata.set.k": f"[redacted:{len(value)}]", f"context.metadata.grades.[redacted:{len(value)}]": 1}
    assert [*ops.add_to_sets] == ["context.prompt_responses"]


def test_agent_env_run_prints_a_failed_steps_error_with_the_value_redacted(tmp_path, monkeypatch, local_stores):
    steps = {**Config().task_step_registry(), _Templated.type: _Templated, _Leaky.type: _Leaky}
    monkeypatch.setattr(Config, "task_step_registry", lambda self: steps)
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("SCRUB_TOKEN", SECRET)
    layout(tmp_path / "leaks", {"tasks/t.json": json.dumps([
        _secret_template().to_dict(), {"id": "late", "type": _Leaky.type, "failures": 1}])})
    logging.disable(logging.CRITICAL)
    try:
        result = CliRunner().invoke(cli, ["--verbose", "run", str(tmp_path / "leaks")])
    finally:
        logging.disable(logging.NOTSET)

    assert result.exit_code == 1, result.output
    assert f"at step 'late': RuntimeError: late saw {REDACTED}" in result.output and SECRET not in result.output
    assert f"RuntimeError: late saw {REDACTED}" in result.output.split(" raised:\n", 1)[1]


@pytest.mark.asyncio
async def test_names_that_dont_look_secret_leave_the_runs_records_as_they_were(store, monkeypatch):
    monkeypatch.setenv("SCRUB_TOKEN", SECRET)
    monkeypatch.setenv("SCRUB_PLAIN", SECRET)

    async def stored() -> dict[str, Any]:
        context = TaskStepContext(metadata={"run_group_id": "g"})
        await Task(id="t", version=1, steps=[_Leaky("early"), _secret_template("MODE", "SCRUB_PLAIN"),
                                             _Leaky("late")]).run(
            context=context)
        recorded = store.get(context.instance_id).context
        recorded.pop("instance_id")
        return recorded

    scrubbed = await stored()
    monkeypatch.setattr(scrub_mod.ScrubRegistry, "scrub", lambda self, value: value)

    assert scrubbed == await stored()
    assert scrubbed["metadata"]["said"]["late"] == f"late saw {SECRET}"


@pytest.mark.asyncio
async def test_a_resumed_run_scrubs_a_value_a_step_it_doesnt_run_again_resolved(store, tmp_path, monkeypatch):
    monkeypatch.setenv("SCRUB_TOKEN", SECRET)
    first = TaskStepContext()
    with pytest.raises(RuntimeError):
        await Task(id="t", version=1, steps=[_secret_template(), _Leaky("late", failures=1)]).run(context=first)

    resumed = TaskStepContext.from_dict(store.get(first.instance_id).context)
    await Task(id="t", version=1, steps=[_secret_template(), _Leaky("late")]).run(
        context=resumed, instance_id=first.instance_id, start_step=1)

    assert SECRET.encode() not in _stored_bytes(tmp_path)
    instance = store.get(first.instance_id)
    assert instance.status == "completed" and instance.context["metadata"]["said"]["late"] == f"late saw {REDACTED}"


@pytest.mark.asyncio
async def test_a_retried_span_keeps_the_value_out_of_its_rollback(store, tmp_path, monkeypatch):
    monkeypatch.setenv("SCRUB_TOKEN", SECRET)
    late = _Leaky("late", failures=1, retry_config=RetryConfig(retry_from_step_id="late", max_retries=1))
    context = TaskStepContext()

    await Task(id="t", version=1, steps=[_secret_template(), late]).run(context=context)

    assert late.runs == 2 and SECRET.encode() not in _stored_bytes(tmp_path)
    [failed] = store.get(context.instance_id).context["metadata"]["failed_steps"]
    assert failed["retried"] and REDACTED in json.dumps(failed)



@pytest.mark.asyncio
async def test_a_retried_span_reads_the_values_an_earlier_step_wrote_as_its_first_run_did(store, tmp_path, monkeypatch):
    monkeypatch.setenv("SCRUB_TOKEN", SECRET)
    reader = _Reader("reader", failures=1, retry_config=RetryConfig(retry_from_step_id="reader", max_retries=1))
    context = TaskStepContext()

    await Task(id="t", version=1, steps=[_secret_template(), _Leaky("early"), reader]).run(context=context)

    said = f"early saw {SECRET}"
    assert reader.seen == [(said, [said]), (said, [said])]
    assert context.metadata["keyed"] == {said: ["early"]}
    assert SECRET.encode() not in _stored_bytes(tmp_path)


def test_restore_takes_each_part_a_record_holds_unchanged_from_the_live_context():
    registry = ScrubRegistry()
    registry.add(SECRET, "API_TOKEN")
    live = {"said": {"early": f"saw {SECRET}"}, "keyed": {f"saw {SECRET}": [1]}, "plain": {"n": 2},
            "replies": [f"a {SECRET}", "b", f"c {SECRET}"], "changed": f"now {SECRET}"}
    stored = registry.scrub({**live, "replies": [f"c {SECRET}", f"a {SECRET}"], "changed": f"was {SECRET}"})

    restored = registry.restore(stored, live)

    assert restored == {**live, "replies": [f"c {SECRET}", f"a {SECRET}"], "changed": f"was {REDACTED}"}


def test_restore_leaves_a_key_two_live_keys_scrub_to_as_the_record_has_it_where_the_record_changed_their_mapping():
    registry = ScrubRegistry()
    registry.add(SECRET, "API_TOKEN")
    live = {SECRET: 1, REDACTED: 2, "n": 3}

    assert registry.restore(registry.scrub(live), live) is live
    assert registry.restore({REDACTED: 2, "n": 4}, live) == {REDACTED: 2, "n": 4}
    stored = {"said": REDACTED}
    assert ScrubRegistry().restore(stored, {"said": SECRET}) is stored


@pytest.mark.asyncio
async def test_a_retried_span_reads_a_marker_where_the_failed_run_wrote_another_value_of_the_same_length(store, tmp_path,
                                                                                                       monkeypatch):
    other = "sk-other-0123456789"
    monkeypatch.setenv("SCRUB_TOKEN", SECRET)
    monkeypatch.setenv("SCRUB_OTHER", other)
    templated = _Templated("t", env={"API_TOKEN": "${env:SCRUB_TOKEN}", "OTHER_TOKEN": "${env:SCRUB_OTHER}"})
    overwriter = _Overwriter("over", retry_config=RetryConfig(retry_from_step_id="over", max_retries=1))

    await Task(id="t", version=1, steps=[templated, _Leaky("early"), overwriter]).run(context=TaskStepContext())

    assert overwriter.seen == [f"early saw {SECRET}", f"early saw {REDACTED}"]


def test_restore_leaves_a_marker_two_scrubbed_strings_of_one_length_write_as_the_record_has_it():
    other, longer = "sk-other-0123456789", "sk-longer-0123456789"
    registry = ScrubRegistry()
    for value in (SECRET, other, longer):
        registry.add(value, "API_TOKEN")
    live = {"x": f"now {other}", "y": f"saw {longer}", "l": [other, "b"], "k": {other: 3}, other: 1, longer: 2}
    stored = registry.scrub({**live, "x": f"now {SECRET}", "l": [SECRET, "b"], "k": {SECRET: 3}, SECRET: 1})

    assert registry.restore(stored, live) == {"x": f"now {REDACTED}", "y": f"saw {longer}", "l": [REDACTED, "b"],
                                              "k": {REDACTED: 3}, REDACTED: 1, longer: 2}
    accented = ScrubRegistry()
    accented.add("sk-\u00e9-0123456789", "API_TOKEN")
    escaped, encoded = json.dumps("sk-\u00e9-0123456789")[1:-1], quote("sk-\u00e9-0123456789", safe="")
    assert len(escaped) == len(encoded)
    stored = accented.scrub({"x": encoded})
    assert accented.restore(stored, {"x": escaped}) == stored


def test_the_deployed_envs_agents_and_sandboxes_are_recorded_as_they_are():
    sandbox = DeployedSandbox(sandbox_name="h", sandbox_id=f"sb-{SECRET}", sandbox_mode="vm")
    context = TaskStepContext(deployed_sandboxes=[sandbox], metadata={"said": SECRET})
    context.scrub_registry.add(SECRET, "API_TOKEN")

    safe = context.to_safe_dict()
    ops = build_context_update_ops(None, context)

    assert safe["deployed_sandboxes"] == [dataclasses.asdict(sandbox)] and safe["metadata"] == {"said": REDACTED}
    assert ops.add_to_sets["context.deployed_sandboxes"] == [dataclasses.asdict(sandbox)]
    assert ops.sets["context.metadata.said"] == REDACTED
    assert DeployedSandbox.from_dict(safe["deployed_sandboxes"][0]) == sandbox
