"""Templates in declared step fields: the tokenizer, ``escape``, the resolver, the seed pass, lint and the scheduler."""

from __future__ import annotations

import json
import re
from typing import Any

import pytest
from hypothesis import assume, given, settings
from hypothesis import strategies as st

import agent_env.task.store as store_mod
from agent_env.config import reset_config, set_document_store
from agent_env.store import LocalSqliteDocumentStore
from agent_env.task.lint import Severity, lint, refuses
from agent_env.task.outcome import FailureCause, classify_failure
from agent_env.task.store import (
    TASK_INSTANCES_COLLECTION,
    TASK_STEP_JOURNAL_COLLECTION,
    TaskInstanceStore,
    set_task_instance_store,
)
from agent_env.task.task import Task, substitute_seed_in_steps
from agent_env.task_step.context import TaskStepContext
from agent_env.task_step.registry import get_task_step_registry
from agent_env.task_step.task_step import RetryConfig, TaskStep
from agent_env.task_step.templates import (
    ESCAPED,
    Reference,
    TemplateError,
    TemplateKind,
    escape,
    resolve_fields,
    seed_template,
    template_problems,
    tokens,
)

SENTINEL = "S3NT1NEL-value"


class _Templated(TaskStep):
    type = "test_templated"
    template_fields = {
        "env{}": TemplateKind.ENV,
        "headers{}": TemplateKind.HEADER,
        "prompt": TemplateKind.TEXT,
        "data": TemplateKind.JSON,
    }

    def __init__(self, id: str, version: int | None = None, env: dict | None = None, headers: dict | None = None,
                 prompt: str | None = None, data: Any = None, command: str | None = None, note: str | None = None,
                 depends_on: list | None = None, fail_task_on_error: bool = True,
                 retry_config: RetryConfig | None = None):
        super().__init__(id, version, depends_on, fail_task_on_error, retry_config)
        self.env, self.headers, self.prompt, self.data = env, headers, prompt, data
        self.command, self.note = command, note
        self.seen: list[dict] = []

    async def execute(self, context: TaskStepContext) -> TaskStepContext:
        self.seen.append(await self.resolve_templates(context))
        return context

    def to_dict(self) -> dict[str, Any]:
        fields = {"env": self.env, "headers": self.headers, "prompt": self.prompt, "data": self.data,
                  "command": self.command, "note": self.note}
        return {**super().to_dict(), **{key: value for key, value in fields.items() if value is not None}}

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "_Templated":
        return cls(**cls._base_from_dict(data), **{key: data.get(key) for key in
                                                   ("env", "headers", "prompt", "data", "command", "note")})


def _resolve(text: str, environ: dict[str, str] | None = None, kind: str = "env") -> str:
    step = _Templated("s")
    data = {"env": {"V": text}} if kind == "env" else {"prompt": text}
    resolve_fields(step, data, environ or {})
    return data["env"]["V"] if kind == "env" else data["prompt"]


def _refs(text: str) -> list[str]:
    return [token.raw for token in tokens(text) if isinstance(token, Reference)]


_PIECES = st.sampled_from(["$", "{", "}", "a", " ", ":", "?", "env:", "${", "${$}", "${env:A}", "${env:B?d}",
                           "${secret:K}", "${ctx:x}", "${evn:A}", "$$", "{env:A}", "{$}"])
_TEXT = st.lists(_PIECES | st.text(alphabet="$:{}?ab ", max_size=4), max_size=12).map("".join)
_SEED = st.lists(st.sampled_from(["$", "{", "}", "env:A", "${env:A}", "${$}", "{env:A}", "x", "<k>", "?"]),
                 max_size=6).map("".join)
_TEMPLATE = st.lists(_PIECES | st.just("<k>"), max_size=12).map("".join)


# --------------------------------------------------------------------------- #
# Properties                                                                    #
# --------------------------------------------------------------------------- #
@settings(max_examples=500, deadline=None)
@given(_TEXT)
def test_an_escaped_string_resolves_to_itself(text):
    assert _resolve(escape(text)) == text
    assert _resolve(escape(text), kind="text") == text


@settings(max_examples=500, deadline=None)
@given(_TEXT)
def test_a_string_with_no_reference_or_escape_start_resolves_to_itself(text):
    assume(escape(text) == text)
    assert _resolve(text) == text
    assert template_problems(_Templated("s", prompt=text, env={"V": text})) == []


@settings(max_examples=300, deadline=None)
@given((st.text() | _TEXT).filter(lambda value: "\0" not in value))
def test_a_resolved_value_is_never_scanned_again(value):
    step = _Templated("s")
    data = {"env": {"V": "${env:X}${env:Y?d}"}}
    read = resolve_fields(step, data, {"X": value})
    assert data["env"]["V"] == value + "d"
    assert read == {"env.V": [{"ref": "env:X", "default_used": False}, {"ref": "env:Y", "default_used": True}]}


@settings(max_examples=800, deadline=None)
@given(_TEMPLATE, _SEED)
def test_a_seeded_field_keeps_the_templates_references_and_takes_the_seed_value_as_given(template, value):
    placeholders = re.compile(re.escape("<k>"))
    try:
        seeded = seed_template(_Templated("s"), "env.V", template, placeholders, {"k": value})
    except TemplateError as exc:
        assert any("<k>" in raw for raw in _refs(template))
        assert "env.V" in str(exc)
        return
    assert _refs(seeded) == _refs(template)
    environ = {"A": "va"}
    expected, problem = [], False
    for token in tokens(template):
        if token is ESCAPED:
            expected.append("$")
        elif isinstance(token, Reference):
            problem = problem or token.problem is not None
            expected.append(environ.get(token.name, token.default or ""))
        else:
            expected.append(token.replace("<k>", value))
    if problem:
        with pytest.raises(TemplateError):
            _resolve(seeded, environ)
    else:
        assert _resolve(seeded, environ) == "".join(expected)


# --------------------------------------------------------------------------- #
# Tokenizer                                                                     #
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("text, expected", [
    ("${HOME:-${env:X}}", ["${HOME:-", "${env:X}", "}"]),
    ("${word:${env:X}}", ["${word:", "${env:X}", "}"]),
    ("${${env:X}", ["${", "${env:X}"]),
    ("a${$}b$$c", ["a", ESCAPED, "b$$c"]),
    ("${env:X?a:b}", ["${env:X?a:b}"]),
])
def test_tokens_find_a_reference_inside_other_dollar_brace_text(text, expected):
    assert [token.raw if isinstance(token, Reference) else token for token in tokens(text)] == expected


def test_a_default_runs_to_the_first_closing_brace():
    (reference, rest) = tokens("${env:X?a}b}")
    assert (reference.name, reference.default, rest) == ("X", "a", "b}")
    assert _resolve("${HOME:-${env:X}}", {"X": "v"}) == "${HOME:-v}"
    assert _resolve("${env:E?d}", {"E": ""}) == ""


def test_escape_writes_only_reference_and_escape_starts():
    assert escape("${env:X}${$}$$ ${word: ${secret:K}") == "${$}{env:X}${$}{$}$$ ${word: ${$}{secret:K}"


# --------------------------------------------------------------------------- #
# Errors                                                                        #
# --------------------------------------------------------------------------- #
_ENVIRON = {"A": SENTINEL, "CR": f"{SENTINEL}\r\n", "NUL": f"{SENTINEL}\0"}


@pytest.mark.parametrize("fields, where, reference, reason", [
    ({"env": {"V": "x ${env:A"}}, "env.V", "${env:A", "has no closing }"),
    ({"env": {"V": "${env:}"}}, "env.V", "${env:}", "names no variable"),
    ({"env": {"V": "${env:1A}"}}, "env.V", "${env:1A}", "isn't an environment variable's"),
    ({"env": {"V": "${secret:K}"}}, "env.V", "${secret:K}", "source secret: isn't in this release"),
    ({"headers": {"H": "${ctx:a.b}"}}, "headers.H", "${ctx:a.b}", "source ctx: isn't in this release"),
    ({"env": {"V": "${env:A?x{y}"}}, "env.V", "${env:A?x{y}", "default holds {"),
    ({"env": {"V": "${env:A?<k>}"}}, "env.V", "${env:A?<k>}", "holds <k>: a seed placeholder"),
    ({"env": {"V": "${env:<k>}"}}, "env.V", "${env:<k>}", "holds <k>: a seed placeholder"),
    ({"prompt": "say ${env:A}"}, "prompt", "${env:A}", "this is a text field"),
    ({"data": {"rows": ["${env:A}"]}}, "data.rows[0]", "${env:A}", "this is a json field"),
])
def test_a_reference_that_cant_resolve_as_written_is_a_config_problem_and_fails_the_step(fields, where, reference,
                                                                                         reason):
    step = _Templated("s", **fields)
    (problem,) = template_problems(step)
    assert problem.startswith(f"test_templated 's': {where} reads {reference}") and reason in problem
    with pytest.raises(TemplateError) as raised:
        resolve_fields(step, json.loads(json.dumps(step.to_dict())), _ENVIRON)
    assert str(raised.value) == problem
    assert SENTINEL not in str(raised.value)


@pytest.mark.parametrize("fields, where, reference, reason", [
    ({"env": {"V": "${env:UNSET_X}"}}, "env.V", "${env:UNSET_X}", "not set on this host and has no default"),
    ({"headers": {"H": "Bearer ${env:CR}"}}, "headers.H", "${env:CR}", "holds a CR or LF"),
    ({"env": {"V": "${env:NUL}"}}, "env.V", "${env:NUL}", "holds a NUL"),
])
def test_a_reference_the_host_cant_satisfy_fails_the_step_naming_it_never_its_value(fields, where, reference, reason):
    step = _Templated("s", **fields)
    assert template_problems(step) == []
    with pytest.raises(TemplateError) as raised:
        resolve_fields(step, step.to_dict(), _ENVIRON)
    message = str(raised.value)
    assert message.startswith(f"test_templated 's': {where} reads {reference}") and reason in message
    assert SENTINEL not in message


def test_every_failure_is_named_in_one_error():
    step = _Templated("s", env={"V": "${env:UNSET_X}", "W": "${secret:K}"}, prompt="${env:A}")
    with pytest.raises(TemplateError) as raised:
        resolve_fields(step, step.to_dict(), _ENVIRON)
    assert [failure.split(" reads ")[0] for failure in raised.value.failures] == [
        "test_templated 's': env.V", "test_templated 's': env.W", "test_templated 's': prompt"]


def test_a_long_reference_is_cut_in_the_message():
    step = _Templated("s", env={"V": "${env:A?" + "d" * 200})
    (problem,) = template_problems(step)
    assert "d" * 72 + "…, which has no closing }" in problem
    assert "d" * 80 not in problem


def test_a_message_quotes_a_reference_on_one_line():
    step = _Templated("s", env={"V": "${env:UNSET_X?a\0b}"}, headers={"H": "${env:UNSET_X?x\r\ny}"})
    with pytest.raises(TemplateError) as raised:
        resolve_fields(step, step.to_dict(), {})
    assert raised.value.failures == [
        "test_templated 's': env.V reads ${env:UNSET_X?a\\x00b}, whose value holds a NUL, which an environment "
        "variable can't",
        "test_templated 's': headers.H reads ${env:UNSET_X?x\\r\\ny}, whose value holds a CR or LF, which a header "
        "can't",
    ]


def test_a_seed_placeholder_inside_a_reference_refuses_the_seed():
    step = _Templated("s", env={"V": "${env:<key>}"}, note="${env:<key>}")
    with pytest.raises(TemplateError, match=r"env\.V reads \$\{env:<key>\}, which holds <key>: a seed placeholder"):
        substitute_seed_in_steps([step], {"key": "HOME"})


# --------------------------------------------------------------------------- #
# Seeding a task                                                                #
# --------------------------------------------------------------------------- #
def test_a_seed_value_in_a_declared_field_arrives_as_given_and_elsewhere_as_before():
    step = _Templated("s", env={"V": "$<k>", "W": "${env:A} <k>"}, prompt="cost <k>", note="$<k>",
                      data={"<k>": ["<k>"]})
    (seeded,) = substitute_seed_in_steps([step], {"k": "{env:A} $5 ${env:A}"})
    assert seeded.env == {"V": "${$}{env:A} ${$}5 ${$}{env:A}", "W": "${env:A} {env:A} ${$}5 ${$}{env:A}"}
    assert seeded.prompt == "cost {env:A} ${$}5 ${$}{env:A}"
    assert seeded.note == "${env:A} $5 ${env:A}"
    assert seeded.data == {"<k>": ["{env:A} ${$}5 ${$}{env:A}"]}
    resolved = resolve_fields(seeded, data := seeded.to_dict(), {"A": "a"}) and data
    assert resolved["env"] == {"V": "${env:A} $5 ${env:A}", "W": "a {env:A} $5 ${env:A}"}
    assert resolved["prompt"] == "cost {env:A} $5 ${env:A}"


def test_seeding_never_changes_the_step_it_seeds():
    step = _Templated("s", env={"V": "$<k>"}, data={"rows": ["<k>"]})
    before = json.loads(json.dumps(step.to_dict()))
    (first,) = substitute_seed_in_steps([step], {"k": "{env:A}"})
    (second,) = substitute_seed_in_steps([step], {"k": "{env:B}"})
    assert (first.env, first.data, second.env, second.data) == (
        {"V": "${$}{env:A}"}, {"rows": ["{env:A}"]}, {"V": "${$}{env:B}"}, {"rows": ["{env:B}"]})
    assert step.to_dict() == before


def test_a_seed_leaves_a_step_with_no_declared_field_as_it_was():
    class _Plain(_Templated):
        type = "test_plain"

    step = _Plain("s", env={"V": "$<k>"}, prompt="<k>")
    (seeded,) = substitute_seed_in_steps([step], {"k": "{env:A}"})
    assert (seeded.env, seeded.prompt) == ({"V": "${env:A}"}, "{env:A}")


# --------------------------------------------------------------------------- #
# The step                                                                      #
# --------------------------------------------------------------------------- #
@pytest.mark.asyncio
async def test_resolve_templates_returns_a_copy_and_records_what_it_read_never_a_value(monkeypatch):
    monkeypatch.setenv("TPL_A", SENTINEL)
    monkeypatch.delenv("TPL_B", raising=False)
    step = _Templated("s", env={"V": "${env:TPL_A}", "W": "${env:TPL_B?fallback}", "X": "plain"},
                      headers={"Authorization": "Bearer ${env:TPL_A}"}, prompt="${$}5", note="${env:TPL_A}")
    before = step.to_dict()
    context = TaskStepContext()
    resolved = await step.resolve_templates(context)

    assert resolved["env"] == {"V": SENTINEL, "W": "fallback", "X": "plain"}
    assert resolved["headers"] == {"Authorization": f"Bearer {SENTINEL}"}
    assert (resolved["prompt"], resolved["note"]) == ("$5", "${env:TPL_A}")
    assert step.to_dict() == before
    assert context.metadata["templates"] == {"s": {
        "env.V": [{"ref": "env:TPL_A", "default_used": False}],
        "env.W": [{"ref": "env:TPL_B", "default_used": True}],
        "headers.Authorization": [{"ref": "env:TPL_A", "default_used": False}],
    }}
    assert SENTINEL not in json.dumps(context.to_safe_dict())

    monkeypatch.setenv("TPL_B", "set")
    await step.resolve_templates(context)
    assert context.metadata["templates"]["s"]["env.W"] == [{"ref": "env:TPL_B", "default_used": False}]


@pytest.mark.asyncio
async def test_a_template_reads_only_the_variables_the_host_lets_a_reference_name(tmp_path, monkeypatch):
    (tmp_path / "config.toml").write_text('[references]\nenv = ["TPL_A"]\n')
    monkeypatch.setenv("AGENT_ENV_CONFIG", str(tmp_path / "config.toml"))
    monkeypatch.setenv("TPL_A", "a")
    monkeypatch.setenv("TPL_HOST", SENTINEL)
    reset_config()
    try:
        step = _Templated("s", env={"V": "${env:TPL_A}", "W": "${env:TPL_HOST?fallback}"})
        assert (await step.resolve_templates(TaskStepContext()))["env"] == {"V": "a", "W": "fallback"}
        with pytest.raises(TemplateError, match="TPL_HOST"):
            await _Templated("s", env={"V": "${env:TPL_HOST}"}).resolve_templates(TaskStepContext())
    finally:
        reset_config()


@pytest.mark.asyncio
async def test_resolve_templates_reads_the_runs_step_params(monkeypatch):
    monkeypatch.setenv("TPL_A", "a")
    step = _Templated("s", env={"V": "stored"})
    context = TaskStepContext(metadata={"user_overrides": {"step_params": {"s": {"env": {"V": "${env:TPL_A}"}}}}})
    assert (await step.resolve_templates(context))["env"] == {"V": "a"}


def test_a_declaration_must_be_a_field_path_with_a_kind():
    with pytest.raises(ValueError, match="'bad path' is not dotted keys"):
        type("_Bad", (_Templated,), {"type": "bad", "template_fields": {"bad path": TemplateKind.ENV}})
    with pytest.raises(ValueError, match="'env' is not a TemplateKind"):
        type("_Bad", (_Templated,), {"type": "bad", "template_fields": {"x": "env"}})
    for paths in (("env", "env{}"), ("headers{}", "headers.X"), ("a[].b", "a")):
        with pytest.raises(ValueError, match=re.escape(f"{paths[0]!r} and {paths[1]!r} overlap")):
            type("_Bad", (_Templated,), {"type": "bad", "template_fields": dict.fromkeys(paths, TemplateKind.ENV)})
    type("_Fine", (_Templated,), {"type": "fine", "template_fields": {"a[].b": TemplateKind.ENV,
                                                                       "a[].c": TemplateKind.TEXT}})


def test_template_fields_are_never_inherited_or_serialized():
    class _Child(_Templated):
        type = "test_child"

    assert _Child.template_fields == {}
    assert "template_fields" not in _Templated("s", env={"V": "x"}).to_dict()


# --------------------------------------------------------------------------- #
# Lint and preflight                                                            #
# --------------------------------------------------------------------------- #
def test_lint_refuses_a_template_problem_even_with_skip_lint_and_warns_about_what_stays_literal():
    step = _Templated("s", env={"V": "${secret:K}", "W": "${evn:X}"}, prompt="${name:-d} ${count:=0} ${s:0:3}",
                      note="${env:A}", command="run ${env:A}")
    findings = lint(Task(id="t", version=1, steps=[step]), config=True, unpinned=False)
    errors = [finding for finding in findings if finding.severity is Severity.ERROR]
    assert [(finding.rule, finding.message) for finding in errors] == [
        ("step-config", "test_templated 's': env.V reads ${secret:K}, but the source secret: isn't in this release")]
    assert refuses(errors[0], skip_lint=True)
    warnings = {finding.message for finding in findings
                if finding.severity is Severity.WARNING and finding.rule == "step-config"}
    assert warnings == {
        "test_templated 's': env.W holds ${evn:, which isn't a template source, so it stays as written",
        "test_templated 's': note holds ${env:, which isn't resolved in this field, so it stays as written",
        "test_templated 's': command holds ${env:, which isn't resolved in this field, so it stays as written",
    }


def test_preflight_reports_a_template_problem():
    task = Task(id="t", version=1, steps=[_Templated("s", prompt="${env:A}")])
    assert any("prompt reads ${env:A}, but env values go only into env and header fields" in problem
               for problem in task.preflight())


# --------------------------------------------------------------------------- #
# The scheduler                                                                 #
# --------------------------------------------------------------------------- #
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


class _Counted(_Templated):
    type = "test_counted"

    async def execute(self, context: TaskStepContext) -> TaskStepContext:
        self.seen.append({})
        return context


@pytest.mark.asyncio
async def test_a_template_error_in_a_retried_span_fails_once_with_no_rollback(store, monkeypatch):
    monkeypatch.delenv("TPL_UNSET", raising=False)
    undos = []
    real_undo = store_mod.undo_steps

    async def _spy(*args, **kwargs):
        undos.append(args)
        return await real_undo(*args, **kwargs)

    monkeypatch.setattr(store_mod, "undo_steps", _spy)
    first = _Counted("s0")
    templated = _Templated("s1", env={"V": "${env:TPL_UNSET}"}, retry_config=RetryConfig(retry_from_step_id="s0"))
    context = TaskStepContext()
    with pytest.raises(TemplateError, match=r"env\.V reads \$\{env:TPL_UNSET\}, which is not set") as raised:
        await Task(id="t", version=1, steps=[first, templated]).run(context=context)

    assert (len(first.seen), templated.seen, undos) == (1, [], [])
    assert classify_failure(raised.value) is FailureCause.UNKNOWN
    instance = store.get(context.instance_id)
    assert instance.status == "failed" and instance.attempt_epoch == 0
    assert [failed.get("retried") for failed in context.metadata["failed_steps"]] == [None]


@pytest.mark.asyncio
async def test_a_seed_placeholder_inside_a_reference_fails_the_run_before_it_registers(store, monkeypatch):
    registered = []
    real_register = store_mod.register_task_instance

    def _spy(*args, **kwargs):
        registered.append(kwargs.get("task_id", args[:1]))
        return real_register(*args, **kwargs)

    monkeypatch.setattr(store_mod, "register_task_instance", _spy)
    context = TaskStepContext(metadata={"seed": {"k": "HOME"}})
    with pytest.raises(TemplateError, match=r"env\.V reads \$\{env:<k>\}, which holds <k>: a seed placeholder"):
        await Task(id="t", version=1, steps=[_Templated("s", env={"V": "${env:<k>}"})]).run(context=context)
    assert (registered, context.instance_id) == ([], None)

    await Task(id="t", version=1, steps=[_Templated("s", env={"V": "<k>"})]).run(
        context=TaskStepContext(metadata={"seed": {"k": "v"}}))
    assert len(registered) == 1


# --------------------------------------------------------------------------- #
# Fields that never take templates                                              #
# --------------------------------------------------------------------------- #
NEVER_TEMPLATED = {
    "prompt_agent": ("model_params", "triggers"),
    "always_on": ("model_params", "final_reminder"),
    "deploy_env": ("env_params",),
    "register_env_triggers": ("triggers",),
    "register_agent_triggers": ("triggers",),
    "computer_exec": ("command",),
    "run_docker_container": ("command_override", "ready_command"),
    "run_container_unit_tests_verifier": ("command", "setup_commands"),
}


def _declared(step_type: type[TaskStep]) -> set[str]:
    return {re.split(r"[.\[{]", path, maxsplit=1)[0] for path in step_type.template_fields}


def test_no_registered_step_declares_a_field_that_never_takes_templates():
    registry = get_task_step_registry()
    for type_name, fields in NEVER_TEMPLATED.items():
        assert not _declared(registry[type_name]) & set(fields), type_name
    assert registry["install_agent"].template_fields == {}
