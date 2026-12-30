"""Two attempts' run records compare by the lock table: each row's change is one difference of its class, every record
field is in a row or named as not compared, and an image's identity, not its artifact's version, says whether it
changed."""

import copy
import dataclasses
from dataclasses import dataclass, replace
from typing import Callable

import pytest

from agent_env.eval.lock import RoleModel
from agent_env.task.drift import NOT_COMPARED, ROWS, Drift, Records, compare
from agent_env.task.run_records import (
    ImageRecord,
    InstalledPlugin,
    ReadRecord,
    RunIntent,
    RunLock,
    RunRuntime,
    SandboxRecord,
    Stage,
    VerifierRecord,
)
from agent_env.task.store import TaskInstance

RECORD_CLASSES = (RunRuntime, InstalledPlugin, RunLock, RunIntent, RoleModel, VerifierRecord, ReadRecord,
                  SandboxRecord, ImageRecord)
HARD, SOFT, NEVER = Drift.HARD, Drift.SOFT, Drift.NEVER


def _records(instance_id="first", epoch=0) -> Records:
    """An attempt whose every field is set, the base each case changes one thing of."""
    runtime = RunRuntime(attempt_epoch=epoch,
                         packages={"agentenv-framework": "1.0", "agentenv-framework-protocol": "1.0"},
                         python="3.12.4", plugins={"acme-steps": InstalledPlugin("1.2.0", "index")},
                         config_selected_by="discovered",
                         types={"task_steps": {"grade": "acme-steps"},
                                "sandbox_providers": {"local": "agentenv-framework"}},
                         stage=Stage.FINISHED)
    intent = RunIntent(task_id="t", task_version=1, content_hash="sha256:c", steps_hash="sha256:s",
                       trajectory_formats=["atif/1"], pins={"env": {"office": 1}},
                       roles={"solver": RoleModel("m", "run", "models.example"),
                              "judge": RoleModel("j", "config_role", "models.example")},
                       overrides={"judge_model": "j", "judge_samples": 1, "agent_sandbox": "local",
                                  "step_params": {"score": {"threshold": 0.5}}},
                       result_rules_version=1, sandbox_defaults={"default": "local", "agent_default": "local"})
    verifiers = {"score": VerifierRecord("grade", "acme-steps", "1.2.0",
                                         {"threshold": 0.5, "overridden": [], "judge_sandbox_type": "local"},
                                         {"threshold": 0.5, "model": "j", "overridden": [],
                                          "judge_sandbox_type": "local", "judge_endpoint_host": "models.example",
                                          "trajectory_sources": [
                                              {"turn": 1, "format": "atif/1", "adapter_version": "1"}]})}
    reads = [ReadRecord("env", "office", 1, "multi", latest=True),
             ReadRecord("artifact", "office-image", 3, "docker_image", image_identity="source:sha256:x"),
             ReadRecord("agent", "solver", 2, "a2a_agent", latest=True),
             ReadRecord("artifact", "solver-image", 1, "docker_image", image_identity="registry:sha256:h1"),
             ReadRecord("artifact", "macos-15", 1, "computer")]
    sandboxes = [SandboxRecord("env", "office", f"{instance_id}-1", "local",
                               (ImageRecord("gateway", "gw:v1", "sha256:g", "docker", "source:sha256:gw"),
                                ImageRecord("email", "mail:v1", "sha256:e", "docker", "source:sha256:x"))),
                 SandboxRecord("agent", "solver", f"{instance_id}-2", "local",
                               (ImageRecord("agent", "solver:v1", "sha256:s", "docker", "registry:sha256:h1"),))]
    return Records(instance_id, runtime, RunLock(epoch, intent, verifiers, reads, steps_run=["deploy", "score"],
                                                 completed=True, sandboxes=sandboxes, stage=Stage.FINISHED))


def _changed(change: Callable[[Records], None]) -> Records:
    records = copy.deepcopy(_records("second"))
    change(records)
    return records


def _read(records: Records, entity_id: str, **fields) -> None:
    records.lock.reads[:] = [replace(r, **fields) if r.id == entity_id else r for r in records.lock.reads]


def _unfinished(records: Records) -> None:
    """As a killed attempt leaves its records: started, its reads and sandboxes not recorded."""
    records.lock.reads, records.lock.steps_run, records.lock.completed = None, None, None
    records.lock.sandboxes = None
    records.lock.stage = records.runtime.stage = Stage.STARTED


def _threshold(records: Records, value: float) -> None:
    """A starting setting changed as a run changes it: its grade records it too, which is still one difference."""
    verifier = records.lock.verifiers["score"]
    verifier.settings["threshold"] = verifier.graded_settings["threshold"] = value


@dataclass(frozen=True)
class Case:
    row: str
    change: Callable[[Records], None]
    key: tuple
    drift: Drift
    regrade: bool = False


def _set(path: str, value):
    """A change that sets the attribute at the dotted ``path`` of the records, through any mapping on the way."""
    *parents, name = path.split(".")

    def change(records):
        target = records
        for part in parents:
            target = target[part] if isinstance(target, dict) else getattr(target, part)
        if isinstance(target, dict):
            target[name] = value
        else:
            setattr(target, name, value)
    return change


CASES = (
    Case("task id", _set("lock.intent.task_id", "u"), (), HARD),
    Case("task version", _set("lock.intent.task_version", 2), (), HARD),
    Case("task content", _set("lock.intent.content_hash", "sha256:d"), (), HARD),
    Case("steps as run", _set("lock.intent.steps_hash", "sha256:t"), (), HARD),
    Case("steps it ran", _set("lock.steps_run", ["score"]), (), NEVER),
    Case("trajectory formats prescribed", _set("lock.intent.trajectory_formats", []), (), HARD),
    Case("pins", lambda r: (_unfinished(r), r.lock.intent.pins["env"].update(office=2)), ("env", "office"), HARD),
    Case("completed its steps", _set("lock.completed", False), (), NEVER),
    Case("entity version", lambda r: _read(r, "office", version=2), ("env", "office"), HARD),
    Case("entity type", lambda r: _read(r, "office", type="mcp_server"), ("env", "office"), HARD),
    Case("image identity", lambda r: _read(r, "solver-image", image_identity="registry:sha256:h2"),
         ("artifact", "solver-image"), HARD),
    Case("read at its latest", lambda r: _read(r, "office", latest=False), ("env", "office"), NEVER),
    Case("read through an alias", lambda r: _read(r, "solver", alias=True), ("agent", "solver"), NEVER),
    Case("role model", lambda r: r.lock.intent.roles.update(judge=RoleModel("k", "config_role", "models.example")),
         ("judge",), HARD),
    Case("role endpoint host",
         lambda r: r.lock.intent.roles.update(judge=RoleModel("j", "config_role", "other.example")), ("judge",), SOFT),
    Case("role model's source", lambda r: r.lock.intent.roles.update(judge=RoleModel("j", "run", "models.example")),
         ("judge",), NEVER),
    Case("override", _set("lock.intent.overrides.judge_samples", 3), ("judge_samples",), HARD),
    Case("result rules", _set("lock.intent.result_rules_version", 2), (), HARD, regrade=True),
    Case("verifier", lambda r: r.lock.verifiers.update(score=replace(r.lock.verifiers["score"], type="rubric")),
         ("score",), HARD),
    Case("verifier settings", lambda r: _threshold(r, 0.9), ("score", "threshold"), HARD, regrade=True),
    Case("verifier settings as graded",
         lambda r: r.lock.verifiers["score"].graded_settings.update(model="k"), ("score", "model"), HARD, regrade=True),
    Case("where a verifier's judge ran", lambda r: [settings.update(judge_sandbox_type="modal") for settings in (
        r.lock.verifiers["score"].settings, r.lock.verifiers["score"].graded_settings)],
         ("score", "judge_sandbox_type"), SOFT),
    Case("trajectory formats a judge read",
         lambda r: r.lock.verifiers["score"].graded_settings.update(
             trajectory_sources=[{"turn": 1, "format": "native"}]),
         ("score",), SOFT),
    Case("judge endpoint host",
         lambda r: r.lock.verifiers["score"].graded_settings.update(judge_endpoint_host="fallback.example"),
         ("score",), SOFT),
    Case("verifier settings overridden",
         lambda r: r.lock.verifiers["score"].settings.update(overridden=["threshold"]), ("score",), NEVER),
    Case("verifier package", lambda r: r.lock.verifiers.update(score=replace(r.lock.verifiers["score"],
                                                                             distribution="acme-grades")),
         ("score",), SOFT),
    Case("verifier package version",
         lambda r: r.lock.verifiers.update(score=replace(r.lock.verifiers["score"], version="1.3.0")),
         ("score",), SOFT),
    Case("core package", _set("runtime.packages.agentenv-framework", "1.1"), ("agentenv-framework",), SOFT),
    Case("python", _set("runtime.python", "3.13.1"), (), SOFT),
    Case("plugin", lambda r: r.runtime.plugins.update({"acme-steps": InstalledPlugin("1.3.0", "index")}),
         ("acme-steps",), SOFT),
    Case("plugin install", lambda r: r.runtime.plugins.update({"acme-steps": InstalledPlugin("1.2.0", "editable")}),
         ("acme-steps",), SOFT),
    Case("type's package", lambda r: r.runtime.types["task_steps"].update(grade="acme-grades"),
         ("task_steps", "grade"), SOFT),
    Case("config found by", _set("runtime.config_selected_by", "environment"), (), NEVER),
    Case("sandbox default", _set("lock.intent.sandbox_defaults.default", "modal,local"), ("default",), SOFT),
    Case("sandboxes ran on", lambda r: r.lock.sandboxes.__setitem__(1, replace(r.lock.sandboxes[1], type="modal")),
         ("agent", "solver"), NEVER),
    Case("images ran", lambda r: r.lock.sandboxes.__setitem__(1, replace(
        r.lock.sandboxes[1], images=(ImageRecord("agent", "solver:v1", "sha256:rebuilt", "docker", "registry:sha256:h1"),))),
         ("agent", "solver", "agent"), NEVER),
)


def test_every_row_has_a_case_and_every_record_field_a_row_or_a_reason():
    assert {case.row for case in CASES} == {row.name for row in ROWS}
    assert len({row.name for row in ROWS}) == len(ROWS)
    fields = {f"{cls.__name__}.{f.name}" for cls in RECORD_CLASSES for f in dataclasses.fields(cls)}
    in_rows = [name for row in ROWS for name in row.fields]
    assert len(in_rows) == len(set(in_rows)) and not set(in_rows) & set(NOT_COMPARED)
    assert set(in_rows) | set(NOT_COMPARED) == fields


@pytest.mark.parametrize("case", CASES, ids=[case.row for case in CASES])
def test_a_change_in_one_row_is_one_difference_of_its_class(case):
    comparison = compare(_records(), _changed(case.change))

    [difference] = comparison.differences
    assert (difference.row, difference.key, difference.drift, difference.regrade) == (
        case.row, case.key, case.drift, case.regrade)
    assert comparison.like_for_like is (case.drift is not HARD) and comparison.regrade is case.regrade


def test_identical_attempts_have_no_differences():
    comparison = compare(_records(), _records("second", epoch=1))
    assert (comparison.differences, comparison.not_compared, comparison.like_for_like) == ([], [], True)


def test_an_image_put_again_from_an_unchanged_context_is_the_same_image():
    """Rebuilding an unchanged build context makes a new version of its artifact with the same identity."""
    comparison = compare(_records(), _changed(lambda r: _read(r, "office-image", version=4)))

    [difference] = comparison.differences
    assert (difference.row, difference.drift, difference.old, difference.new) == ("entity version", NEVER, 3, 4)
    assert comparison.like_for_like


def test_an_image_at_another_version_with_another_identity_is_hard_drift_in_both_rows():
    comparison = compare(_records(), _changed(
        lambda r: _read(r, "office-image", version=4, image_identity="source:sha256:y")))

    assert [(d.row, d.drift) for d in comparison.differences] == [("entity version", HARD), ("image identity", HARD)]


def test_an_entity_read_at_two_versions_lists_both_in_order():
    def change(records):
        records.lock.reads.append(ReadRecord("agent", "solver", 10, "a2a_agent"))

    differences = compare(_records(), _changed(change)).differences
    assert [(d.row, d.old, d.new) for d in differences] == [("entity version", 2, (2, 10)),
                                                            ("read at its latest", True, (False, True))]


def test_an_entity_only_one_attempt_read_is_hard_drift_when_both_ran_the_same_steps():
    """As when the configured default agent changed: the same steps read another agent."""
    def change(records):
        records.lock.reads[:] = [r for r in records.lock.reads if r.id != "solver"]

    [difference] = compare(_records(), _changed(change)).differences
    assert (difference.row, difference.key, difference.old, difference.new, difference.drift) == (
        "entity version", ("agent", "solver"), 2, None, HARD)


def test_a_resume_that_ran_the_rest_is_compared_on_what_both_read():
    def change(records):
        records.lock.steps_run = ["score"]
        records.lock.reads[:] = [r for r in records.lock.reads if r.id == "office"]

    comparison = compare(_records(), _changed(change))

    assert [(d.row, d.drift) for d in comparison.differences] == [("steps it ran", NEVER)]
    assert comparison.not_compared == [
        "entity version of agent solver, artifact macos-15, artifact office-image and 1 more: only one "
        "of them read it, and they didn't both run and complete the same steps: attempt 0 of first ran 2 steps and "
        "completed them, and attempt 0 of second ran 1 step and completed them"]
    assert comparison.like_for_like


def test_an_attempt_that_doesnt_record_its_steps_is_compared_on_what_both_read():
    def change(records):
        records.lock.steps_run = None
        records.lock.reads.pop()

    comparison = compare(_records(), _changed(change))

    assert comparison.differences == []
    assert comparison.not_compared == [
        "entity version of artifact macos-15: only one of them read it, and they didn't both run and "
        "complete the same steps: attempt 0 of first ran 2 steps and completed them, and attempt 0 of second doesn't "
        "record which steps it ran"]


def test_a_judge_that_read_more_turns_of_the_same_formats_read_the_same_thing():
    """Two runs alike but for how long their conversations went."""
    def change(records):
        records.lock.verifiers["score"].graded_settings["trajectory_sources"] = [
            {"turn": turn, "format": "atif/1", "adapter_version": "1"} for turn in (1, 2, 3, 4, 5)]

    assert compare(_records(), _changed(change)).differences == []


HASHED = {"sha256": "f" * 64, "bytes": 4096}


@pytest.mark.parametrize("summary, rows", [(["atif/1@1"], []), (["atif/1@1", "native-stream"], [
    ("trajectory formats a judge read", SOFT)])], ids=["the same formats", "another format too"])
def test_a_long_conversations_formats_are_compared_by_their_summary_when_its_turns_are_kept_as_a_hash(summary, rows):
    def change(records):
        records.lock.verifiers["score"].graded_settings.update(trajectory_sources=HASHED,
                                                               trajectory_formats_read=summary)

    comparison = compare(_records(), _changed(change))
    assert [(d.row, d.drift) for d in comparison.differences] == rows and comparison.not_compared == []


def test_formats_kept_only_as_a_hash_arent_compared_and_the_listing_says_so():
    def change(records):
        records.lock.verifiers["score"].graded_settings["trajectory_sources"] = HASHED

    comparison = compare(_records(), _changed(change))

    assert comparison.differences == []
    assert comparison.not_compared == ["trajectory formats a judge read of score: attempt 0 of second "
                                       "keeps only a hash of them"]


def test_formats_both_attempts_keep_only_as_a_hash_are_said_not_to_be_compared():
    first = _records()
    first.lock.verifiers["score"].graded_settings["trajectory_sources"] = HASHED

    comparison = compare(first, _changed(lambda r: r.lock.verifiers["score"].graded_settings.update(
        trajectory_sources=HASHED)))

    assert comparison.differences == []
    assert comparison.not_compared == ["trajectory formats a judge read of score: attempt 0 of first keeps only a hash "
                                       "of them; attempt 0 of second keeps only a hash of them"]


@pytest.mark.parametrize("override, rows", [(["atif/1"], []), ([], [("trajectory formats prescribed", HARD)])],
                         ids=["the same formats", "other formats"])
def test_an_attempt_recorded_before_its_prescribed_formats_is_compared_by_its_override_of_them(override, rows):
    def change(records):
        records.lock.intent.trajectory_formats = None
        records.lock.intent.overrides["trajectory_formats"] = override

    assert [(d.row, d.drift) for d in compare(_records(), _changed(change)).differences] == rows


def test_an_attempt_that_records_neither_its_prescribed_formats_nor_an_override_isnt_compared_on_them():
    def change(records):
        records.lock.intent.trajectory_formats = None

    comparison = compare(_records(), _changed(change))

    assert comparison.differences == []
    assert comparison.not_compared == ["trajectory formats prescribed: attempt 0 of second records "
                                       "neither them nor an override of them"]


def test_an_override_of_the_formats_that_isnt_a_list_is_said_to_be_so():
    def change(records):
        records.lock.intent.trajectory_formats = None
        records.lock.intent.overrides["trajectory_formats"] = "atif/1"

    assert compare(_records(), _changed(change)).not_compared == [
        "trajectory formats prescribed: attempt 0 of second names them by an override that isn't a "
        "list of formats"]


def test_a_change_the_overrides_made_to_a_judge_is_its_settings_hard_and_their_names_never():
    def change(records):
        verifier = records.lock.verifiers["score"]
        verifier.settings.update(threshold=0.9, overridden=["threshold"])
        verifier.graded_settings.update(threshold=0.9, overridden=["threshold"])

    differences = compare(_records(), _changed(change)).differences
    assert [(d.row, d.key, d.drift) for d in differences] == [
        ("verifier settings", ("score", "threshold"), HARD), ("verifier settings overridden", ("score",), NEVER)]


def test_prescribed_formats_given_as_an_override_are_compared_once_as_prescribed():
    def change(records):
        records.lock.intent.overrides["trajectory_formats"] = []
        records.lock.intent.trajectory_formats = []

    [difference] = compare(_records(), _changed(change)).differences
    assert (difference.row, difference.drift) == ("trajectory formats prescribed", HARD)


def test_a_failed_run_and_a_passing_one_differ_only_in_whether_they_completed_their_steps():
    """The failed one stopped before it read the agent or used an env, which isn't a difference in what they were asked
    to run."""
    def change(records):
        records.lock.completed = False
        records.lock.reads[:] = [r for r in records.lock.reads if r.id not in ("solver", "solver-image")]
        records.runtime.types.pop("envs", None)
    first = _records()
    first.runtime.types["envs"] = {"multi": "agentenv-framework"}

    comparison = compare(first, _changed(change))

    assert [(d.row, d.drift) for d in comparison.differences] == [("completed its steps", NEVER)]
    why = ("they didn't both run and complete the same steps: attempt 0 of first ran 2 steps and completed them, and "
           "attempt 0 of second ran 2 steps and didn't complete them")
    assert comparison.not_compared == [
        f"entity version of agent solver, artifact solver-image: only one of them read it, and {why}",
        f"type's package of envs multi: only one of them used it, and {why}"]
    assert comparison.like_for_like


def test_where_a_run_ran_is_soft_and_each_of_a_steps_params_is_its_own_override():
    def change(records):
        records.lock.intent.overrides.update(agent_sandbox="modal", sandbox="modal",
                                             step_params={"score": {"threshold": 0.9}})

    comparison = compare(_records(), _changed(change))

    assert [(d.key, d.drift) for d in comparison.differences] == [
        (("agent_sandbox",), SOFT), (("sandbox",), SOFT), (("step_params", "score", "threshold"), HARD)]


def test_an_endpoint_override_is_the_role_rows_and_soft_in_a_step_and_a_secrets_reference_is_never_drift():
    def change(records):
        records.lock.intent.overrides.update(
            litellm_base_url="other.example", litellm_api_key="env:ANOTHER_KEY",
            step_params={"score": {"threshold": 0.5, "litellm_base_url": "127.0.0.1:41234",
                                   "litellm_api_key": "env:EPISODE_KEY"}})

    comparison = compare(_records(), _changed(change))

    assert [(d.key, d.drift) for d in comparison.differences] == [
        (("litellm_api_key",), NEVER), (("step_params", "score", "litellm_api_key"), NEVER),
        (("step_params", "score", "litellm_base_url"), SOFT)]


def test_a_model_override_is_hard_though_the_role_it_names_resolves_alike():
    """The config names model A and the task's prompt step names B: a plain run uses B, and one given the override of
    A uses A, though the role's model, resolved where no step names one, is A in both."""
    def change(records):
        records.lock.intent.overrides["agent_model"] = "A"
    first = _records()
    first.lock.intent.roles["solver"] = RoleModel("A", "config_role", "models.example")
    second = _changed(change)
    second.lock.intent.roles["solver"] = RoleModel("A", "run", "models.example")

    comparison = compare(first, second)

    assert [(d.row, d.key, d.drift) for d in comparison.differences] == [
        ("role model's source", ("solver",), NEVER), ("override", ("agent_model",), HARD)]
    assert not comparison.like_for_like


def test_a_setting_two_judges_started_with_otherwise_is_one_difference_however_they_graded():
    """One started with no effort and its judge resolved one; the other was given that effort from the start."""
    def change(records):
        verifier = records.lock.verifiers["score"]
        verifier.settings["effort"] = verifier.graded_settings["effort"] = "high"
    first = _records()
    first.lock.verifiers["score"].graded_settings["effort"] = "high"

    [difference] = compare(first, _changed(change)).differences
    assert (difference.row, difference.key, difference.old, difference.new) == (
        "verifier settings", ("score", "effort"), None, "high")


def test_a_verifier_added_is_one_difference_however_many_fields_it_has():
    def change(records):
        records.lock.verifiers["late"] = VerifierRecord("grade", "acme-steps", "1.2.0", {"threshold": 0.7}, None)

    [difference] = compare(_records(), _changed(change)).differences
    assert (difference.row, difference.key, difference.old, difference.new) == ("verifier", ("late",), None, "grade")


def test_a_verifier_one_attempt_didnt_grade_is_compared_by_its_starting_settings_alone():
    """A resume that doesn't rerun a verifier records no graded settings for it, which isn't a difference."""
    def change(records):
        records.lock.verifiers["score"] = replace(records.lock.verifiers["score"], graded_settings=None)

    assert compare(_records(), _changed(change)).differences == []


def test_an_attempt_that_didnt_finish_is_compared_without_its_reads_and_the_types_beyond_its_steps():
    """As a killed run leaves it: started records, its step types alone and no reads."""
    def change(records):
        records.lock.reads = records.lock.sandboxes = None
        records.lock.stage = records.runtime.stage = Stage.STARTED
        records.runtime.types = {"task_steps": dict(records.runtime.types["task_steps"])}
    first = _records()
    first.runtime.types["envs"] = {"multi": "agentenv-framework"}

    comparison = compare(first, _changed(change))

    assert comparison.differences == []
    assert comparison.not_compared == ["attempt 0 of second didn't finish, so what it read, the sandboxes it ran on "
                                       "and the types it used beyond its steps' aren't recorded"]


def test_a_fallback_that_served_on_another_link_is_where_it_ran_never_drift():
    """Both attempts' config asks for modal,local; the second's agent deploy fell back to local: where it ran and the
    provider only one used are listed, and they ran the same thing."""
    def change(records):
        records.lock.sandboxes[1] = replace(records.lock.sandboxes[1], type="modal")
        records.runtime.types["sandbox_providers"]["modal"] = "agentenv-framework"

    comparison = compare(_records(), _changed(change))

    assert [(d.row, d.key, d.old, d.new, d.drift) for d in comparison.differences] == [
        ("type's package", ("sandbox_providers", "modal"), None, "agentenv-framework", NEVER),
        ("sandboxes ran on", ("agent", "solver"), ("local",), ("modal",), NEVER)]
    assert comparison.like_for_like and comparison.not_compared == []


def test_a_provider_the_config_asks_for_instead_warns_where_a_fallback_doesnt():
    """The second attempt's config asks for modal, which served: what it asked for is soft, where it ran never."""
    def change(records):
        records.lock.intent.sandbox_defaults["default"] = "modal"
        records.runtime.types["sandbox_providers"] = {"modal": "agentenv-framework"}
        records.lock.sandboxes[:] = [replace(s, type="modal") for s in records.lock.sandboxes]

    comparison = compare(_records(), _changed(change))

    assert [(d.row, d.key, d.drift) for d in comparison.differences] == [
        ("type's package", ("sandbox_providers", "local"), NEVER), ("type's package", ("sandbox_providers", "modal"), NEVER),
        ("sandbox default", ("default",), SOFT), ("sandboxes ran on", ("agent", "solver"), NEVER),
        ("sandboxes ran on", ("env", "office"), NEVER)]
    assert comparison.like_for_like


def test_against_an_attempt_recorded_before_the_config_asked_for_anything_a_provider_only_one_used_is_soft():
    """The only sign left that the config asked for another provider, before and after an upgrade."""
    def change(records):
        records.runtime.types["sandbox_providers"] = {"modal": "agentenv-framework"}
        records.lock.sandboxes[:] = [replace(s, type="modal") for s in records.lock.sandboxes]
    older = _records()
    older.lock.intent.sandbox_defaults, older.lock.sandboxes = None, None

    comparison = compare(older, _changed(change))

    assert [(d.key, d.drift) for d in comparison.differences] == [
        (("sandbox_providers", "local"), SOFT), (("sandbox_providers", "modal"), SOFT)]
    assert comparison.not_compared == ["attempt 0 of first was recorded before runs recorded the sandbox providers "
                                       "their config asks for and the sandboxes they ran on"]


def test_a_sandbox_providers_package_both_used_is_soft_and_one_only_one_used_is_never_whatever_steps_they_ran():
    def change(records):
        records.lock.completed = False
        records.runtime.types["sandbox_providers"] = {"local": "acme-sandboxes", "e2b": "agentenv-framework"}

    comparison = compare(_records(), _changed(change))

    assert [(d.row, d.key, d.drift) for d in comparison.differences] == [
        ("completed its steps", (), NEVER), ("type's package", ("sandbox_providers", "e2b"), NEVER),
        ("type's package", ("sandbox_providers", "local"), SOFT)]
    assert comparison.not_compared == []


def test_a_type_only_one_attempt_used_is_a_difference_though_neither_can_name_its_package():
    """A provider configuration registers comes from no installed package, which its records keep as None."""
    def change(records):
        records.runtime.types["sandbox_providers"]["kitflaky"] = None
        records.runtime.types["envs"] = {"office": None}

    comparison = compare(_records(), _changed(change))

    assert [(d.key, d.old, d.new, d.drift) for d in comparison.differences] == [
        (("envs", "office"), None, "unknown", SOFT), (("sandbox_providers", "kitflaky"), None, "unknown", NEVER)]


def test_a_sandbox_a_retry_rolled_back_is_compared_by_its_kind_as_its_record_names_no_deployment():
    def change(records):
        records.lock.sandboxes.append(SandboxRecord("env", None, "gone", "modal"))

    [difference] = compare(_records(), _changed(change)).differences

    assert (difference.row, difference.key, difference.old, difference.new, difference.drift) == (
        "sandboxes ran on", ("env", "rolled back"), None, ("modal",), NEVER)


def test_an_image_built_again_from_an_unchanged_context_ran_the_same_thing():
    """Its artifact's identity, the context's hash, holds, so the new digest is evidence only."""
    def change(records):
        records.lock.sandboxes[1] = replace(records.lock.sandboxes[1], images=(
            ImageRecord("agent", "solver:v1", "sha256:rebuilt", "docker", "registry:sha256:h1"),))

    comparison = compare(_records(), _changed(change))

    assert [(d.row, d.key, d.old, d.new, d.drift) for d in comparison.differences] == [
        ("images ran", ("agent", "solver", "agent"), ("sha256:s",), ("sha256:rebuilt",), NEVER)]
    assert comparison.like_for_like


def test_an_attempt_recorded_before_images_were_isnt_compared_on_them_and_says_so():
    def change(records):
        records.lock.sandboxes[:] = [replace(s, images=None) for s in records.lock.sandboxes]

    comparison = compare(_records(), _changed(change))

    assert comparison.differences == []
    assert comparison.not_compared == [
        "attempt 0 of second was recorded before runs recorded the images their sandboxes ran"]


def test_a_resume_isnt_compared_on_the_images_of_what_the_attempt_it_resumed_deployed():
    """A resume lists the earlier attempt's sandboxes, but notes images only for what it deploys itself."""
    def change(records):
        records.lock.sandboxes[0] = replace(records.lock.sandboxes[0], images=())

    comparison = compare(_records(), _changed(change))

    assert comparison.differences == []
    assert comparison.not_compared == [
        "images ran of env office email, env office gateway: attempt 0 of second noted no image on a sandbox of that "
        "deployment, as a resume doesn't on what the attempt it resumed deployed, nor a deploy path that notes none"]


def _ran(reference: str, digest: str, source: str = "docker", identity: str | None = None):
    def change(records):
        records.lock.sandboxes.append(SandboxRecord("sandbox", "box", f"{records.instance_id}-3", "local",
                                                    (ImageRecord("box", reference, digest, source, identity),)))
    return change


@pytest.mark.parametrize("first, second, drift", [
    (("python:3.12", "sha256:a"), ("python:3.12", "sha256:b"), SOFT),
    (("box@sha256:p", "sha256:a"), ("box@sha256:p", "sha256:b"), NEVER),
    (("box:v1", "sha256:a", "docker", "source:sha256:c"), ("box:v1", "sha256:b", "docker", "source:sha256:c"), NEVER),
    (("box:v1", "sha256:a", "docker", "source:sha256:c"), ("box:v1", "sha256:b", "docker", "source:sha256:d"), SOFT),
], ids=["a tag that moved", "a pinned reference", "the same identity", "another identity"])
def test_a_digest_change_is_never_drift_only_where_an_identity_or_pin_fixes_what_ran_in_both(first, second, drift):
    comparison = compare(_changed(_ran(*first)), _changed(_ran(*second)))

    [difference] = comparison.differences
    assert (difference.row, difference.key, difference.drift) == ("images ran", ("sandbox", "box", "box"), drift)


@pytest.mark.parametrize("other", [("box:v1", "im-1", "modal"), ("box:v1", "sha256:b", "docker-containerd")],
                         ids=["a provider's own id", "the containerd image store's"])
def test_digests_from_different_sources_arent_compared(other):
    """A Docker daemon's id, Modal's and a containerd store's name the same image differently; a failed lookup none."""
    comparison = compare(_changed(_ran("box:v1", "sha256:a")), _changed(_ran(*other)))

    assert comparison.differences == []
    assert comparison.not_compared == [
        "images ran of sandbox box box: the attempts name its digest from different sources (a Docker daemon's id from "
        "one image store or the other, a pinned reference's digest, a container provider's id, or none), which don't "
        "compare"]


def test_how_many_sandboxes_ran_an_image_is_the_sandboxes_rows_to_report_and_a_rolled_back_ones_too():
    """A judge's agent runs once a sample, and a retry rolls back as many deployments as failed."""
    def more(records):
        image = records.lock.sandboxes[1].images[0]
        records.lock.sandboxes.append(SandboxRecord("agent", "solver", "again", "local", (image,)))
        records.lock.sandboxes.append(SandboxRecord("agent", None, "rolled", "local", (replace(image, digest="sha256:x"),)))

    comparison = compare(_records(), _changed(more))

    assert [(d.row, d.key, d.drift) for d in comparison.differences] == [
        ("sandboxes ran on", ("agent", "rolled back"), NEVER), ("sandboxes ran on", ("agent", "solver"), NEVER)]


def test_a_container_only_one_attempt_ran_in_a_deployment_both_ran_is_never_drift():
    """What added it, an env's version or the steps, is another row's to report."""
    def more(records):
        office = records.lock.sandboxes[0]
        records.lock.sandboxes[0] = replace(office, images=(*office.images, ImageRecord("pgweb", "pgweb:v1", "sha256:p")))

    [difference] = compare(_records(), _changed(more)).differences

    assert (difference.row, difference.key, difference.old, difference.drift) == (
        "images ran", ("env", "office", "pgweb"), None, NEVER)


def test_sandboxes_are_compared_by_where_each_deployment_ran_not_by_their_ids_or_their_order():
    """Each attempt deploys its sandboxes anew, and a gateway's containers come up in any order."""
    def change(records):
        records.lock.sandboxes.append(SandboxRecord("env", "office", "third", "modal_vm"))
    first = _records()
    first.lock.sandboxes.insert(0, SandboxRecord("env", "office", "zeroth", "modal_vm"))

    assert compare(first, _changed(change)).differences == []


def test_an_attempt_recorded_before_sandboxes_were_is_compared_without_them_and_says_so():
    def change(records):
        records.lock.sandboxes, records.lock.intent.sandbox_defaults = None, None
        records.runtime.types.pop("sandbox_providers")

    comparison = compare(_records(), _changed(change))

    assert [(d.row, d.key, d.drift) for d in comparison.differences] == [
        ("type's package", ("sandbox_providers", "local"), SOFT)]
    assert comparison.like_for_like and len(comparison.not_compared) == 1


@pytest.mark.parametrize("gap, change, row", [
    ("an unpinned harness version: the agent's image rebuilt with another one",
     lambda r: _read(r, "solver-image", image_identity="registry:sha256:h2"), "image identity"),
    ("an unpinned effort: one run pins it",
     lambda r: r.lock.intent.overrides.update(agent_effort="high"), "override"),
    ("an unrecorded macOS build: the computer, built from another base image, is a new version of its artifact",
     lambda r: _read(r, "macos-15", version=2), "entity version"),
], ids=["harness version", "effort", "macos build"])
def test_the_run_manifest_gaps_each_show_up_as_a_hard_difference(gap, change, row):
    [difference] = compare(_records(), _changed(change)).differences
    assert (difference.row, difference.drift) == (row, HARD), gap


def test_an_instances_records_by_attempt_and_its_latest_by_default():
    first, later = _records(epoch=0), _records(epoch=2)
    instance = TaskInstance(instance_id="i", task_id="t", task_version=1, status="completed", current_step=1,
                            total_steps=1, runtimes=[first.runtime, later.runtime],
                            run_locks=[first.lock, later.lock, replace(first.lock, attempt_epoch=5)])

    assert Records.epochs(instance) == [0, 2]
    assert Records.of(instance).attempt_epoch == 2 and Records.of(instance, 0).attempt_epoch == 0
    with pytest.raises(LookupError, match="no records of attempt 5"):
        Records.of(instance, 5)
