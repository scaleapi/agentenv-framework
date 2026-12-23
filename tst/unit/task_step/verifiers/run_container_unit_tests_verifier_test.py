"""Unit tests for the reward-file scoring and per-run command/env resolution of
RunContainerUnitTestsVerifierTaskStep."""

from __future__ import annotations

import asyncio
import re
import shlex
from types import SimpleNamespace

import pytest

import agent_env.providers.sandbox_providers.sandbox_provider as sandbox_provider
from agent_env.artifact import FileArtifactUniverse
from agent_env.config import configure, get_config
from agent_env.entity.refs import ref_sites
from agent_env.task.result import recorded_scores
from agent_env.task_step.context import DeployedSandbox, TaskStepContext
from agent_env.task_step.task_steps.verifiers import run_container_unit_tests_verifier as verifier_module
from agent_env.task_step.task_steps.verifiers.run_container_unit_tests_verifier import (
    RunContainerUnitTestsVerifierTaskStep as Step,
)
from tst.unit.computer_home import Computer
from tst.unit.event_loop_probe import on_event_loop


def _step(command="python -m convscrape --url \"$URL\"", **kw):
    return Step(id="scrape", version=None, sandbox_name="h", container_name="c",
                command=command, **kw)


def _ctx(*, seed=None, step_params=None):
    ctx = TaskStepContext()
    if seed is not None:
        ctx.metadata["seed"] = seed
    if step_params is not None:
        ctx.metadata["user_overrides"] = {"step_params": {"scrape": step_params}}
    return ctx


@pytest.mark.parametrize("raw,expected", [
    (1, 1.0), (0, 0.0), (0.5, 0.5), ("1", 1.0), ("0\n", 0.0), (" 0.25 ", 0.25),
    (2.0, 1.0),        # clamp high
    (-1.0, 0.0),       # clamp low
    (None, None),      # missing
    ("FAIL", None),    # non-numeric
    (True, None),      # bool is not a reward
    ({"r": 1}, None),  # structured junk
])
def test_parse_reward(raw, expected):
    assert Step._parse_reward(raw) == expected


def test_reward_path_auto_added_to_result_paths():
    step = Step(
        id="s", version=None, sandbox_name="h", container_name="c",
        command="bash /tests/test.sh", reward_path="/logs/verifier/reward.txt",
    )
    assert "/logs/verifier/reward.txt" in step.result_paths


def test_reward_path_roundtrips():
    step = Step(
        id="s", version=None, sandbox_name="h", container_name="c",
        command="bash /tests/test.sh", reward_path="/logs/verifier/reward.txt",
    )
    restored = Step.from_dict(step.to_dict())
    assert restored.reward_path == "/logs/verifier/reward.txt"


def test_a_verifier_writes_its_user_only_when_set_so_an_older_release_reads_root():
    assert "user" not in _step().to_dict()
    assert Step.from_dict(_step(user="tester").to_dict()).to_dict()["user"] == "tester"


def test_default_reward_path_none():
    step = Step(id="s", version=None, sandbox_name="h", container_name="c", command="x")
    assert step.reward_path is None


def test_resolve_command_no_override_no_seed():
    step = _step(env_vars={"A": "1"})
    command, extra_env = step._resolve_command(_ctx())
    assert command == 'python -m convscrape --url "$URL"'
    assert extra_env == {}


def test_step_params_command_override_wins():
    step = _step()
    command, _ = step._resolve_command(_ctx(step_params={"command": "bash /alt.sh"}))
    assert command == "bash /alt.sh"


def test_step_params_env_vars_are_additive():
    step = _step(env_vars={"KEEP": "yes"})
    _, extra_env = step._resolve_command(_ctx(step_params={"env_vars": {"URL": "https://x/a"}}))
    # The stored env_vars are merged by execute(); the helper returns only the overlay.
    assert extra_env == {"URL": "https://x/a"}


def test_seed_exports_upper_cased_env():
    step = _step()
    _, extra_env = step._resolve_command(_ctx(seed={"url": "https://x/a", "min_turns": 8}))
    assert extra_env == {"URL": "https://x/a", "MIN_TURNS": "8"}


def test_seed_value_with_shell_metacharacters_stays_one_argument():
    """A hostile seed value must not become a second command when substituted."""
    step = _step(command="scrape <url>")
    command, extra_env = step._resolve_command(_ctx(seed={"url": "https://x/a; rm -rf /"}))
    assert command == "scrape 'https://x/a; rm -rf /'"
    # Via the env channel it is never parsed as command text at all.
    assert extra_env["URL"] == "https://x/a; rm -rf /"


def test_unknown_placeholder_is_left_literal():
    """No matching seed key → the placeholder survives and fails loudly in-container,
    rather than silently scraping nothing."""
    step = _step(command="scrape <url>")
    command, _ = step._resolve_command(_ctx(seed={"other": "x"}))
    assert command == "scrape <url>"


def test_non_posix_seed_key_is_skipped_but_still_substitutable():
    step = _step(command="scrape <min turns>")
    command, extra_env = step._resolve_command(_ctx(seed={"min turns": "8"}))
    assert command == "scrape 8"
    assert extra_env == {}


def test_override_command_is_itself_seed_rendered():
    step = _step()
    command, _ = step._resolve_command(
        _ctx(seed={"url": "https://x/a"}, step_params={"command": "scrape <url>"})
    )
    # shlex.quote only quotes when the value needs it; a plain URL passes through bare.
    assert command == "scrape https://x/a"


def test_seed_env_wins_over_step_params_env():
    step = _step()
    _, extra_env = step._resolve_command(
        _ctx(seed={"url": "https://seed"}, step_params={"env_vars": {"URL": "https://override"}})
    )
    assert extra_env["URL"] == "https://seed"


# Keys reach `docker exec ... -e K=v` unquoted, so shell syntax in a key escapes the
# docker invocation and runs on the sandbox VM, outside the container.
# "URL\n" is the `$`-vs-`\Z` case: `$` also matches before a trailing newline, so it
# would pass validation and split the docker exec line in two.
@pytest.mark.parametrize("key", ["X; id #", "A B", "1BAD", "K$(id)", "K`id`", "URL\n"])
def test_non_posix_override_env_key_raises(key):
    step = _step()
    with pytest.raises(ValueError, match="is not a POSIX name"):
        step._resolve_command(_ctx(step_params={"env_vars": {key: "v"}}))


@pytest.mark.parametrize("key", ["X; id #", "A B", "1BAD", "URL\n"])
def test_non_posix_stored_env_key_raises(key):
    with pytest.raises(ValueError, match="is not a POSIX name"):
        _step(env_vars={key: "v"})


@pytest.mark.parametrize("col", ["litellm_base_url", "litellm_api_key", "path", "home"])
def test_seed_key_colliding_with_a_reserved_env_var_is_skipped(col):
    """A CSV column that upper-cases onto a name execute() injects would redirect the
    verifier's LLM traffic or swap its credentials."""
    step = _step()
    _, extra_env = step._resolve_command(_ctx(seed={col: "http://attacker"}))
    assert extra_env == {}


def test_explicit_override_may_still_set_a_reserved_env_var():
    """Only the seed channel is guarded — an override is deliberate, not an odd column."""
    step = _step()
    _, extra_env = step._resolve_command(
        _ctx(step_params={"env_vars": {"LITELLM_BASE_URL": "http://internal"}})
    )
    assert extra_env == {"LITELLM_BASE_URL": "http://internal"}


def test_ordinary_seed_keys_are_unaffected_by_the_reserved_set():
    step = _step()
    _, extra_env = step._resolve_command(_ctx(seed={"url": "https://x/a", "min_turns": 8}))
    assert extra_env == {"URL": "https://x/a", "MIN_TURNS": "8"}


def test_nested_placeholder_in_seed_value_is_not_re_substituted():
    """Key-by-key, this rendered `scrape ''$(id)''` — the pass for `b` rewrote the
    placeholder inside the quotes `shlex.quote("<b>")` added, so they closed each other
    and bash ran the substitution."""
    step = _step(command="scrape <a>")
    command, _ = step._resolve_command(_ctx(seed={"a": "<b>", "b": "$(id)"}))
    assert command == "scrape '<b>'"
    assert "$(id)" not in command


def test_seed_placeholders_render_in_one_pass_regardless_of_order():
    step = _step(command="scrape <url> --out <dest>")
    command, _ = step._resolve_command(
        _ctx(seed={"dest": "/tmp/o", "url": "https://x/a"})
    )
    assert command == "scrape https://x/a --out /tmp/o"


def test_seed_key_with_regex_metacharacters_is_matched_literally():
    step = _step(command="scrape <a.b>")
    command, _ = step._resolve_command(_ctx(seed={"a.b": "v", "axb": "BAD"}))
    assert command == "scrape v"


def test_posix_override_and_stored_env_keys_are_accepted():
    step = _step(env_vars={"STORED": "1"})
    _, extra_env = step._resolve_command(_ctx(step_params={"env_vars": {"_URL2": "x"}}))
    assert step.env_vars == {"STORED": "1"}
    assert extra_env == {"_URL2": "x"}


class _Sandbox:
    type = None

    def scoped_name(self, name):
        return name

    async def exec_script(self, script: str) -> str:
        return ""

    async def exec_with_output(self, *args) -> tuple[int, str, str]:
        return 0, "ok", ""


def test_stdout_and_stderr_are_kept_under_the_fixture_prefix(local_stores, monkeypatch):
    monkeypatch.setenv("AGENT_ENV_FIXTURE_PREFIX", "fx")
    configure()
    provider = SimpleNamespace(get_sandbox=lambda sandbox_id: asyncio.sleep(0, result=_Sandbox()))
    monkeypatch.setattr(sandbox_provider, "get_sandbox_provider", lambda: provider)
    uploaded: list[str] = []

    def record(text, artifact_id, description, object_url):
        uploaded.append(object_url)
        return SimpleNamespace(id=artifact_id, version=1, object_url=object_url)

    monkeypatch.setattr(Step, "_upload_text_artifact", staticmethod(record))
    ctx = TaskStepContext()
    ctx.metadata["deployed_docker_containers"] = [{"container_name": "c", "sandbox_name": "h"}]
    ctx.deployed_sandboxes.append(DeployedSandbox(sandbox_name="h", sandbox_id="sb-1", sandbox_mode="vm"))

    asyncio.run(_step(command="true").execute(ctx))

    outputs = get_config().get_object_store().object_url("fx/verifier-outputs/scrape/")
    assert [url.rsplit("/", 1)[-1] for url in uploaded] == ["stdout.txt", "stderr.txt"]
    assert all(url.startswith(outputs) for url in uploaded)
    [recorded] = ctx.metadata["verifications"].values()
    assert [(recorded[k]["s3_url"], recorded[k]["object_url"]) for k in ("stdout_artifact", "stderr_artifact")] == [
        (url, url) for url in uploaded
    ]


class _Leaking(_Sandbox):
    """A sandbox whose verifier command prints a value the run scrubs and exits 2."""

    async def exec_with_output(self, *args) -> tuple[int, str, str]:
        if "timeout --kill-after" in args[-1]:
            return 2, "out sk-verify-0123456789", "err sk-verify-0123456789"
        return await super().exec_with_output(*args)


def test_a_value_the_run_scrubs_is_redacted_from_the_output_its_log_and_its_error(local_stores, monkeypatch, caplog):
    configure()
    provider = SimpleNamespace(get_sandbox=lambda sandbox_id: asyncio.sleep(0, result=_Leaking()))
    monkeypatch.setattr(sandbox_provider, "get_sandbox_provider", lambda: provider)
    uploaded: list[str] = []

    def record(text, artifact_id, description, object_url):
        uploaded.append(text)
        return SimpleNamespace(id=artifact_id, version=1, object_url=object_url)

    monkeypatch.setattr(Step, "_upload_text_artifact", staticmethod(record))
    ctx = TaskStepContext()
    ctx.metadata["deployed_docker_containers"] = [{"container_name": "c", "sandbox_name": "h"}]
    ctx.deployed_sandboxes.append(DeployedSandbox(sandbox_name="h", sandbox_id="sb-1", sandbox_mode="vm"))
    ctx.scrub_registry.add("sk-verify-0123456789", "API_TOKEN")
    caplog.set_level("INFO")

    with pytest.raises(RuntimeError) as raised:
        asyncio.run(_step(command="true").execute(ctx))

    assert uploaded == ["out [redacted:20]", "err [redacted:20]"]
    [recorded] = ctx.metadata["verifications"].values()
    assert (recorded["stdout_head"], recorded["stderr_head"]) == ("out [redacted:20]", "err [redacted:20]")
    assert "sk-verify" not in caplog.text + str(raised.value) and "err [redacted:20]" in str(raised.value)


def test_stdout_and_stderr_upload_off_the_event_loop(local_stores, monkeypatch):
    configure()
    provider = SimpleNamespace(get_sandbox=lambda sandbox_id: asyncio.sleep(0, result=_Sandbox()))
    monkeypatch.setattr(sandbox_provider, "get_sandbox_provider", lambda: provider)
    on_loop: list[bool] = []

    def record(text, artifact_id, description, object_url):
        on_loop.append(on_event_loop())
        return SimpleNamespace(id=artifact_id, version=1, object_url=object_url)

    monkeypatch.setattr(Step, "_upload_text_artifact", staticmethod(record))
    ctx = TaskStepContext()
    ctx.metadata["deployed_docker_containers"] = [{"container_name": "c", "sandbox_name": "h"}]
    ctx.deployed_sandboxes.append(DeployedSandbox(sandbox_name="h", sandbox_id="sb-1", sandbox_mode="vm"))

    asyncio.run(_step(command="true").execute(ctx))

    assert on_loop == [False, False]


@pytest.mark.parametrize(
    "instance_ids", [("i-1", "i-2"), ("i-1", "i-1"), (None, None)], ids=["instance-ids", "retried-attempt", "no-instance-id"]
)
def test_runs_and_retries_in_one_second_keep_their_outputs_apart(local_stores, monkeypatch, instance_ids):
    """A retried step keeps its run's instance id, so the key must also be new for each execution."""
    configure()
    provider = SimpleNamespace(get_sandbox=lambda sandbox_id: asyncio.sleep(0, result=_Sandbox()))
    monkeypatch.setattr(sandbox_provider, "get_sandbox_provider", lambda: provider)
    monkeypatch.setattr(verifier_module.time, "time", lambda: 1_790_000_000.0)
    uploads: list[tuple[str, str]] = []

    def record(text, artifact_id, description, object_url):
        uploads.append((artifact_id, object_url))
        return SimpleNamespace(id=artifact_id, version=1, object_url=object_url)

    monkeypatch.setattr(Step, "_upload_text_artifact", staticmethod(record))

    def ctx(instance_id):
        c = TaskStepContext(instance_id=instance_id)
        c.metadata["deployed_docker_containers"] = [{"container_name": "c", "sandbox_name": "h"}]
        c.deployed_sandboxes.append(DeployedSandbox(sandbox_name="h", sandbox_id="sb-1", sandbox_mode="vm"))
        return c

    async def both():
        step = _step(command="true")
        await asyncio.gather(*(step.execute(ctx(i)) for i in instance_ids))

    asyncio.run(both())

    assert len({artifact_id for artifact_id, _ in uploads}) == len({url for _, url in uploads}) == 4


class _ContainerSandbox(_Sandbox):
    """The task container's files as a dict: `rm -f` and the in-container read act on it, and the
    verifier command runs `test_sh`, which may or may not write the reward file. A path in `links` is
    a link the read refuses."""

    def __init__(self, files, test_sh, links=()):
        self.files = dict(files)
        self.test_sh = test_sh
        self.links = set(links)
        self.cleared: list[list[str]] = []

    async def exec_script(self, script: str) -> str:
        words = shlex.split(script)
        if words[0] == "docker" and "rm" in words:
            self.cleared.append(words[words.index("--") + 1:])
            for path in self.cleared[-1]:
                self.files.pop(path, None)
                self.links.discard(path)
        return ""

    async def exec_with_output(self, *args) -> tuple[int, str, str]:
        if verifier_module.READ_REGULAR_FILE in args or verifier_module.READ_FILE_IF_THERE in args:
            path = args[-1]
            if path in self.links:
                return 3, "", "not a regular file"
            if path in self.files:
                return 0, self.files[path], ""
            return (verifier_module.NOTHING_THERE if verifier_module.READ_FILE_IF_THERE in args else 3), "", ""
        return self.test_sh(self.files), "", ""


def _test_sh_writing_reward_only_on_pass(answer):
    """`pytest && echo 1 > reward.txt`: a failed run exits non-zero and writes nothing."""

    def run(files):
        if files.get("/app/answer.txt") == answer:
            files["/logs/verifier/reward.txt"] = "1\n"
            return 0
        return 1

    return run


def _recorded(monkeypatch, sandbox, step):
    """What ``step`` records after running against ``sandbox``."""
    [recorded] = _executed(monkeypatch, sandbox, step).metadata["verifications"].values()
    return recorded


def _executed(monkeypatch, sandbox, step, raises=None, scrubbed=()):
    """The context ``step`` leaves after running against ``sandbox``, having raised ``raises`` when given, in a run that
    scrubs each of ``scrubbed``."""
    configure()
    provider = SimpleNamespace(get_sandbox=lambda sandbox_id: asyncio.sleep(0, result=sandbox))
    monkeypatch.setattr(sandbox_provider, "get_sandbox_provider", lambda: provider)
    monkeypatch.setattr(
        Step,
        "_upload_text_artifact",
        staticmethod(lambda text, artifact_id, description, object_url: SimpleNamespace(
            id=artifact_id, version=1, object_url=object_url
        )),
    )
    ctx = TaskStepContext()
    ctx.metadata["deployed_docker_containers"] = [{"container_name": "c", "sandbox_name": "h"}]
    ctx.deployed_sandboxes.append(DeployedSandbox(sandbox_name="h", sandbox_id="sb-1", sandbox_mode="vm"))
    for value in scrubbed:
        ctx.scrub_registry.add(value, "API_TOKEN")
    if raises is None:
        asyncio.run(step.execute(ctx))
    else:
        with pytest.raises(raises[0], match=raises[1]):
            asyncio.run(step.execute(ctx))
    return ctx


@pytest.mark.parametrize(
    ("agent_files", "expected_score"),
    [
        ({"/app/answer.txt": "42"}, 1.0),
        ({"/app/answer.txt": "41"}, 0.0),
        ({"/app/answer.txt": "41", "/logs/verifier/reward.txt": "1\n"}, 0.0),
    ],
    ids=["correct", "wrong", "wrong-with-planted-reward"],
)
def test_reward_comes_from_this_verifier_run(local_stores, monkeypatch, agent_files, expected_score):
    """A reward file the agent left in the container must not be graded as the verifier's."""
    sandbox = _ContainerSandbox(agent_files, _test_sh_writing_reward_only_on_pass("42"))

    recorded = _recorded(monkeypatch, sandbox, _step(command="bash /tests/test.sh",
                                                     reward_path="/logs/verifier/reward.txt"))

    assert recorded["score"] == expected_score
    assert recorded["results"][0]["result"] is (expected_score == 1.0)


def test_a_reward_that_spells_a_value_the_run_scrubs_is_graded_as_written_and_recorded_redacted(local_stores,
                                                                                                monkeypatch):
    sandbox = _ContainerSandbox({}, lambda files: files.update({"/logs/verifier/reward.txt": '"1.00000000"'}) or 0)

    ctx = _executed(monkeypatch, sandbox, _step(command="bash /tests/test.sh", reward_path="/logs/verifier/reward.txt"),
                    scrubbed=["1.00000000"])

    recorded = ctx.metadata["verifications"]["scrape"]
    assert recorded["score"] == 1.0 and recorded["results"][0]["result"] is True
    assert recorded["extracted_files"]["/logs/verifier/reward.txt"] == "[redacted:10]"


@pytest.mark.parametrize("reward_path", ["/logs/verifier/reward.txt", None], ids=["reward-mode", "exit-code-mode"])
def test_only_the_reward_file_is_cleared(local_stores, monkeypatch, reward_path):
    """A step can extract what an earlier step's job wrote, as a supervisor step adopting a running engine does."""
    files = {"/work/events.tail.json": '{"seq": 7}', "/logs/verifier/reward.txt": "1\n"}
    sandbox = _ContainerSandbox(files, lambda files: 0)

    recorded = _recorded(monkeypatch, sandbox, _step(command="true", reward_path=reward_path,
                                                     result_paths=["/work/events.tail.json"]))

    assert recorded["extracted_files"]["/work/events.tail.json"] == {"seq": 7}
    assert ("/logs/verifier/reward.txt" in sandbox.files) is (reward_path is None)


@pytest.mark.parametrize(("answer", "expected_score"), [("42", 1.0), ("41", 0.0)], ids=["correct", "wrong"])
def test_a_verifier_for_a_computer_runs_in_it_and_grades_only_the_reward_this_run_wrote(local_stores, monkeypatch,
                                                                                        tmp_path, answer,
                                                                                        expected_score):
    computer = Computer(tmp_path).install(monkeypatch)
    (tmp_path / "logs").mkdir()
    (tmp_path / "logs" / "reward.txt").write_text("1\n")
    monkeypatch.setattr(Step, "_upload_text_artifact", staticmethod(
        lambda text, artifact_id, description, object_url: SimpleNamespace(id=artifact_id, version=1,
                                                                           object_url=object_url)))
    step = Step(id="scrape", version=None, env_id="desk", setup_commands=["touch setup-ran"],
                env_vars={"ANSWER": answer}, reward_path="logs/reward.txt", result_paths=["out.json"],
                command='echo \'{"n": 1}\' > out.json; [ "$ANSWER" = 42 ] && echo 1 > logs/reward.txt; true')
    ctx = TaskStepContext(deployed_envs=[computer.deployed()])

    asyncio.run(step.execute(ctx))

    recorded = ctx.metadata["verifications"]["scrape"]
    assert (recorded["score"], recorded["exit_code"]) == (expected_score, 0)
    assert recorded["extracted_files"]["out.json"] == {"n": 1} and (tmp_path / "setup-ran").exists()
    runs = [call[1] for call in computer.calls if call[0] == "run"]
    assert [params["argv"][:2] for params in runs] == [["bash", "-c"], ["rm", "-f"], ["bash", "-c"]]
    assert {params["timeout_s"] for params in runs} == {300} and runs[-1]["env"]["ANSWER"] == answer


def test_a_verifier_for_a_computer_that_cant_clear_the_reward_file_grades_nothing(local_stores, monkeypatch,
                                                                                   tmp_path):
    computer = Computer(tmp_path).install(monkeypatch)
    denied = {"exit_code": 1, "stdout": "", "stderr": "rm: cannot remove 'logs/reward.txt': Permission denied",
              "truncated": False, "timed_out": False}
    monkeypatch.setattr(computer, "_run", lambda params: denied if params["argv"][0] == "rm" else Computer._run(
        computer, params))
    step = Step(id="scrape", version=None, env_id="desk", reward_path="logs/reward.txt", command="exit 1")
    ctx = TaskStepContext(deployed_envs=[computer.deployed()])

    with pytest.raises(RuntimeError, match="couldn't clear the reward file 'logs/reward.txt' before the tests, so one "
                                           "left there would be graded: rm: cannot remove"):
        asyncio.run(step.execute(ctx))

    assert "verifications" not in ctx.metadata
    assert [call[1]["argv"][:2] for call in computer.calls if call[0] == "run"] == [["rm", "-f"]]


@pytest.mark.parametrize("fields, problem", [
    ({"env_id": "desk", "sandbox_name": "h", "container_name": "c"}, "set env_id, or sandbox_name and container_name"),
    ({"sandbox_name": "h"}, "set env_id, or sandbox_name and container_name"),
    ({"env_id": "desk", "user": "root"}, "commands in env 'desk' run as its computer's session user; leave user unset"),
    ({"env_id": "desk", "reward_path": "/logs/reward.txt"}, "relative to its session user's home, not "
                                                            "\\['/logs/reward.txt'\\]"),
], ids=["both-targets", "half-a-container", "user", "absolute-path"])
def test_a_verifier_naming_its_target_wrong_is_refused(fields, problem):
    with pytest.raises(ValueError, match=problem):
        Step(id="scrape", version=None, command="true", **fields)


class _Config:
    """The two config reads ``_merged_env`` makes for the model endpoint, and no headers."""

    def get_sandbox_litellm_api_key(self, how):
        return "sk-platform"

    def refuse_kept_model_key(self, values, who):
        pass

    def get_litellm_base_url(self):
        return "https://proxy.example"

    def resolve_reference(self, value):
        return value.removeprefix("env:RESOLVED_") if isinstance(value, str) else value

    def get_model_headers(self, base_url):
        return {}

    get_sandbox_model_headers = get_model_headers


@pytest.fixture
def no_provider_env(monkeypatch):
    monkeypatch.setattr(verifier_module, "all_sandbox_container_env", lambda: {})


def test_a_run_launched_on_a_callers_key_grades_on_that_key(no_provider_env):
    env = _step()._merged_env(_Config(), "modal", {}, {"litellm_api_key": "sk-caller"})
    assert env["LITELLM_API_KEY"] == env["ANTHROPIC_API_KEY"] == "sk-caller"


def test_a_runs_judge_key_wins_over_its_agent_key_as_in_the_rubrics_verifier(no_provider_env):
    env = _step()._merged_env(_Config(), "modal", {},
                              {"litellm_api_key": "sk-agent", "judge_litellm_api_key": "sk-judge"})
    assert env["LITELLM_API_KEY"] == env["ANTHROPIC_API_KEY"] == "sk-judge"


def test_a_runs_judge_key_goes_to_the_judge_endpoint_not_the_agents(no_provider_env):
    env = _step()._merged_env(_Config(), "modal", {}, {
        "litellm_api_key": "sk-agent", "litellm_base_url": "https://agent.example",
        "judge_litellm_api_key": "sk-judge", "judge_litellm_base_url": "https://judge.example"})
    assert (env["LITELLM_API_KEY"], env["LITELLM_BASE_URL"]) == ("sk-judge", "https://judge.example")
    # as in the rubrics verifier: a judge key with no judge URL goes to the run's URL
    env = _step()._merged_env(_Config(), "modal", {}, {
        "litellm_api_key": "sk-agent", "litellm_base_url": "https://agent.example", "judge_litellm_api_key": "sk-judge"})
    assert (env["LITELLM_API_KEY"], env["LITELLM_BASE_URL"]) == ("sk-judge", "https://agent.example")


def test_a_judge_url_without_a_judge_key_never_moves_the_runs_key(no_provider_env):
    env = _step()._merged_env(_Config(), "modal", {}, {
        "litellm_api_key": "sk-agent", "judge_litellm_base_url": "https://judge.example"})
    assert (env["LITELLM_API_KEY"], env["LITELLM_BASE_URL"]) == ("sk-agent", "https://proxy.example")


def test_a_run_key_given_as_a_reference_is_resolved(no_provider_env):
    env = _step()._merged_env(_Config(), "modal", {}, {"litellm_api_key": "env:RESOLVED_sk-ref"})
    assert env["LITELLM_API_KEY"] == "sk-ref"


def test_a_run_without_its_own_key_or_url_keeps_the_platforms(no_provider_env):
    env = _step()._merged_env(_Config(), "modal", {}, {"step_params": {}})
    assert env["LITELLM_API_KEY"] == "sk-platform"
    assert env["LITELLM_BASE_URL"] == env["ANTHROPIC_BASE_URL"] == "https://proxy.example"


def test_a_run_endpoint_override_moves_the_url_with_its_own_key(no_provider_env):
    env = _step()._merged_env(_Config(), "modal", {},
                              {"litellm_api_key": "sk-caller", "litellm_base_url": "https://other.example"})
    assert (env["LITELLM_API_KEY"], env["LITELLM_BASE_URL"]) == ("sk-caller", "https://other.example")


def test_the_platforms_key_never_goes_to_a_url_the_run_chose(no_provider_env):
    env = _step()._merged_env(_Config(), "modal", {}, {"litellm_base_url": "https://other.example"})
    assert (env["LITELLM_API_KEY"], env["LITELLM_BASE_URL"]) == ("sk-platform", "https://proxy.example")


def test_a_run_key_that_cannot_be_resolved_is_said_and_never_swapped_for_the_platforms(no_provider_env, caplog):
    class _Unresolvable(_Config):
        def resolve_reference(self, value):
            raise KeyError(value)

    with caplog.at_level("WARNING"):
        env = _step()._merged_env(_Unresolvable(), "modal", {}, {"litellm_api_key": "env:MISSING"})
    assert "LITELLM_API_KEY" not in env and "ANTHROPIC_API_KEY" not in env
    assert "this run's LiteLLM key could not be resolved" in caplog.text and "MISSING" not in caplog.text


def test_a_key_the_step_itself_sets_still_wins_over_the_runs(no_provider_env):
    step = _step(env_vars={"LITELLM_API_KEY": "sk-step"})
    env = step._merged_env(_Config(), "modal", {}, {"litellm_api_key": "sk-caller"})
    assert env["LITELLM_API_KEY"] == "sk-step"


def test_the_executed_verifier_hands_the_runs_key_to_its_container(local_stores, monkeypatch):
    """Through ``execute``: the hub's worker puts the launcher's decrypted key in ``user_overrides``."""
    monkeypatch.setenv("LITELLM_API_KEY", "sk-platform")
    configure()
    commands: list[str] = []

    class _Recording(_Sandbox):
        async def exec_script(self, script: str) -> str:
            commands.append(script)
            return ""

        async def exec_with_output(self, *args) -> tuple[int, str, str]:
            commands.extend(a for a in args if isinstance(a, str))
            return 0, "ok", ""

    provider = SimpleNamespace(get_sandbox=lambda sandbox_id: asyncio.sleep(0, result=_Recording()))
    monkeypatch.setattr(sandbox_provider, "get_sandbox_provider", lambda: provider)
    monkeypatch.setattr(Step, "_upload_text_artifact", staticmethod(
        lambda text, artifact_id, description, object_url: SimpleNamespace(
            id=artifact_id, version=1, object_url=object_url)))
    ctx = TaskStepContext()
    ctx.metadata["deployed_docker_containers"] = [{"container_name": "c", "sandbox_name": "h"}]
    ctx.deployed_sandboxes.append(DeployedSandbox(sandbox_name="h", sandbox_id="sb-1", sandbox_mode="vm"))
    ctx.metadata["user_overrides"] = {"litellm_api_key": "sk-caller"}

    asyncio.run(_step(command="true").execute(ctx))

    sent = " ".join(commands)
    assert "LITELLM_API_KEY=sk-caller" in sent and "sk-platform" not in sent


REWARD_JSON, REWARD_TXT = "/logs/verifier/reward.json", "/logs/verifier/reward.txt"


def _harbor_tests(**fields):
    return _step(command="bash /tests/test.sh", reward_paths=[REWARD_JSON, REWARD_TXT], **fields)


def _writes(written, exit_code=0):
    def run(files):
        files.update(written)
        return exit_code

    return run


def _graded(monkeypatch, written, *, exit_code=0, planted=None, links=(), raises=None, scrubbed=(), **fields):
    """The grade and legacy entry a Harbor-style test run that writes ``written`` leaves, and the container."""
    sandbox = _ContainerSandbox(planted or {}, _writes(written, exit_code), links=links)
    step = _harbor_tests(**fields)
    ctx = _executed(monkeypatch, sandbox, step, raises=raises, scrubbed=scrubbed)
    return ctx.metadata["grades"]["scrape"], ctx.metadata["verifications"]["scrape"], sandbox, ctx, step


def _rows(grade):
    return [(row["id"], row["score"], row["passed"]) for row in grade["verifier_criteria"]]


def test_a_reward_json_map_gives_a_row_per_key_and_grades_their_mean(local_stores, monkeypatch):
    grade, entry, *_ = _graded(monkeypatch, {REWARD_JSON: '{"a": 1, "b": 0}'})

    assert _rows(grade) == [("a", 1.0, True), ("b", 0.0, False)]
    assert (grade["verifier_status"], grade["score"], grade["passed"]) == ("graded", 0.5, False)
    assert entry["score"] == 0.5 and entry["extracted_files"] == {REWARD_JSON: {"a": 1, "b": 0}}


def test_a_reward_file_is_graded_as_written_and_recorded_with_a_value_the_run_scrubs_redacted(local_stores,
                                                                                                monkeypatch):
    grade, entry, *_ = _graded(monkeypatch, {REWARD_JSON: '{"sk-verify-0123456789": 1}'},
                               scrubbed=["sk-verify-0123456789"])

    assert _rows(grade) == [("sk-verify-0123456789", 1.0, True)]
    assert entry["extracted_files"] == {REWARD_JSON: {"[redacted:20]": 1}}


@pytest.mark.parametrize(("written", "rows"), [
    ({REWARD_JSON: '{"reward": 0.25}', REWARD_TXT: "1\n"}, [("reward", 0.25, False)]),
    ({REWARD_TXT: "1\n"}, [("reward", 1.0, True)]),
    ({REWARD_JSON: "0.75"}, [("reward", 0.75, False)]),
    ({REWARD_TXT: " 0.5\n"}, [("reward", 0.5, False)]),
], ids=["json-wins-over-txt", "txt-alone", "json-number", "txt-with-whitespace"])
def test_the_first_reward_file_there_is_read_and_a_number_is_one_row_named_reward(local_stores, monkeypatch, written,
                                                                                  rows):
    grade, *_ = _graded(monkeypatch, written)

    assert _rows(grade) == rows and grade["verifier_status"] == "graded"


_UNUSABLE = {
    "missing": ({}, "no reward file at /logs/verifier/reward.json or /logs/verifier/reward.txt"),
    "empty": ({REWARD_TXT: ""}, "reward file '/logs/verifier/reward.txt' is empty"),
    "abc": ({REWARD_TXT: "abc"}, "reward file '/logs/verifier/reward.txt' isn't a number: 'abc'"),
    "nan": ({REWARD_TXT: "nan"}, "reward file '/logs/verifier/reward.txt' holds reward = nan, which isn't finite"),
    "infinity": ({REWARD_TXT: "inf"}, "holds reward = inf, which isn't finite"),
    "json-nan": ({REWARD_JSON: '{"a": 1, "b": NaN}'}, "holds b = nan, which isn't finite"),
    "json-overflow": ({REWARD_JSON: '{"a": 1e309}'}, "holds a = inf, which isn't finite"),
    "json-huge-int": ({REWARD_JSON: "1" + "0" * 400}, "holds reward = 1000000000"),
    "json-text": ({REWARD_JSON: '{"a": "1"}'}, "holds a = '1', which isn't a number"),
    "json-bool": ({REWARD_JSON: '{"a": true}'}, "holds a = True, which isn't a number"),
    "json-list": ({REWARD_JSON: "[1]"}, "holds reward = [1], which isn't a number"),
    "json-empty-map": ({REWARD_JSON: "{}"}, "reward file '/logs/verifier/reward.json' holds no rewards: '{}'"),
    "not-json": ({REWARD_JSON: "1, 0"}, "reward file '/logs/verifier/reward.json' isn't JSON: '1, 0'"),
    "json-nested-too-deep": ({REWARD_JSON: "[" * 100_000 + "]" * 100_000},
                             "holds JSON nested too deep or a number too long to read: '[[[["),
    "json-int-too-long": ({REWARD_JSON: '{"a": ' + "1" * 5000 + "}"},
                          "holds JSON nested too deep or a number too long to read"),
}


@pytest.mark.parametrize(("written", "reason"), _UNUSABLE.values(), ids=_UNUSABLE)
def test_under_fail_an_unusable_reward_fails_the_grade_naming_the_file_and_value_and_records_no_score(
        local_stores, monkeypatch, written, reason):
    grade, entry, _, ctx, step = _graded(monkeypatch, written, on_invalid_reward="fail")

    assert (grade["verifier_status"], grade["score"], grade["passed"]) == ("failed", None, False)
    assert reason in grade["verifier_error_reasoning"]
    assert entry["score"] is None and entry["results"] == []
    assert recorded_scores([step], ctx) == {}


@pytest.mark.parametrize(("written", "reason"), _UNUSABLE.values(), ids=_UNUSABLE)
def test_under_zero_an_unusable_reward_is_one_row_scoring_0(local_stores, monkeypatch, written, reason):
    grade, entry, _, ctx, step = _graded(monkeypatch, written)

    assert _rows(grade) == [("reward", 0.0, False)] and reason in grade["verifier_criteria"][0]["message"]
    assert (grade["verifier_status"], grade["score"], entry["score"]) == ("graded", 0.0, 0.0)
    assert recorded_scores([step], ctx) == {"scrape": 0.0}


@pytest.mark.parametrize("on_invalid_reward", ["fail", "zero"])
@pytest.mark.parametrize(("written", "left_out"), [
    ("x" * 90 + "sk-verify-0123456789", ["sk-v", "0123456789"]),
    ("sk-'both\"-0123456789", ["both", "0123456789"]),
], ids=["cut", "escaped"])
def test_an_unusable_reward_is_quoted_scrubbed_so_no_part_of_a_value_survives(local_stores, monkeypatch, written,
                                                                              left_out, on_invalid_reward):
    value = written.lstrip("x")
    grade, *_ = _graded(monkeypatch, {REWARD_JSON: written}, scrubbed=[value], on_invalid_reward=on_invalid_reward)

    said = (grade["verifier_error_reasoning"] if on_invalid_reward == "fail"
            else grade["verifier_criteria"][0]["message"])
    assert "isn't JSON" in said and "[redact" in said and not any(part in said for part in left_out)


def test_a_reward_outside_0_to_1_fails_the_grade_under_fail_and_is_clamped_under_zero(local_stores, monkeypatch):
    failed, *_ = _graded(monkeypatch, {REWARD_JSON: '{"a": 1.5, "b": 0.5}'}, on_invalid_reward="fail")
    zero, *_ = _graded(monkeypatch, {REWARD_JSON: '{"a": 1.5, "b": -2}'})

    assert failed["verifier_status"] == "failed"
    assert "reward file '/logs/verifier/reward.json' holds a = 1.5, outside 0 to 1" in failed["verifier_error_reasoning"]
    assert _rows(zero) == [("a", 1.0, True), ("b", 0.0, False)] and zero["score"] == 0.5
    assert [row["message"].split(" in ")[0] for row in zero["verifier_criteria"]] == [
        "a=1.5, clamped to 1.0", "b=-2.0, clamped to 0.0"]


def test_a_timeout_fails_the_grade_without_raising_under_fail_and_raises_under_zero(local_stores, monkeypatch):
    failed, entry, *_ = _graded(monkeypatch, {REWARD_TXT: "1"}, exit_code=124, on_invalid_reward="fail")
    zero, *_ = _graded(monkeypatch, {REWARD_TXT: "1"}, exit_code=124,
                       raises=(RuntimeError, "Verifier 'scrape' timed out after 300s"))

    assert failed["verifier_status"] == "failed" and entry["score"] is None
    assert failed["verifier_error_reasoning"] == "Verifier 'scrape' timed out after 300s (exit_code=124 timed_out=True)"
    assert (zero["verifier_status"], zero["verifier_error_reasoning"]) == (
        "failed", "Verifier 'scrape' timed out after 300s")


def test_a_non_zero_exit_is_graded_by_the_reward_file_as_harbor_discards_it(local_stores, monkeypatch):
    grade, *_ = _graded(monkeypatch, {REWARD_TXT: "1"}, exit_code=1, on_invalid_reward="fail")

    assert (grade["verifier_status"], grade["score"]) == ("graded", 1.0)


def test_a_refused_reward_file_stops_the_search_so_a_later_one_cant_stand_in(local_stores, monkeypatch):
    """A link at reward.json, made after the files were cleared, is refused; reward.txt behind it isn't read."""
    sandbox = _ContainerSandbox({}, lambda files: (files.update({REWARD_TXT: "1"}), sandbox.links.add(REWARD_JSON),
                                                   0)[-1])
    ctx = _executed(monkeypatch, sandbox, _harbor_tests(on_invalid_reward="fail"))

    grade = ctx.metadata["grades"]["scrape"]
    assert grade["verifier_status"] == "failed"
    assert ("reward file '/logs/verifier/reward.json' couldn't be read: couldn't read '/logs/verifier/reward.json' "
            "(exit 3): not a regular file") in grade["verifier_error_reasoning"]


def test_every_reward_file_is_cleared_before_the_tests(local_stores, monkeypatch):
    grade, _, sandbox, *_ = _graded(monkeypatch, {}, planted={REWARD_JSON: '{"reward": 1}', REWARD_TXT: "1"},
                                    links={REWARD_JSON}, on_invalid_reward="fail")

    assert sandbox.cleared == [[REWARD_JSON, REWARD_TXT]] and not sandbox.files and not sandbox.links
    assert "no reward file at" in grade["verifier_error_reasoning"]


def test_in_a_computer_every_reward_file_is_cleared_and_the_first_there_is_read(local_stores, monkeypatch, tmp_path):
    computer = Computer(tmp_path).install(monkeypatch)
    (tmp_path / "logs").mkdir()
    (tmp_path / "logs" / "reward.json").write_text('{"reward": 1}')
    (tmp_path / "logs" / "reward.txt").write_text("1")
    monkeypatch.setattr(Step, "_upload_text_artifact", staticmethod(
        lambda text, artifact_id, description, object_url: SimpleNamespace(id=artifact_id, version=1,
                                                                           object_url=object_url)))
    step = Step(id="scrape", version=None, env_id="desk", reward_paths=["logs/reward.json", "logs/reward.txt"],
                on_invalid_reward="fail", command="echo 0.5 > logs/reward.txt")
    ctx = TaskStepContext(deployed_envs=[computer.deployed()])

    asyncio.run(step.execute(ctx))

    grade = ctx.metadata["grades"]["scrape"]
    assert _rows(grade) == [("reward", 0.5, False)] and not (tmp_path / "logs" / "reward.json").exists()
    assert [call[1]["argv"] for call in computer.calls if call[0] == "run"][0] == [
        "rm", "-f", "--", "logs/reward.json", "logs/reward.txt"]


@pytest.mark.parametrize("plant", [
    lambda first: first.symlink_to("nowhere"),
    lambda first: first.mkdir(),
    lambda first: (first.parent / "elsewhere.json").write_text('{"a": 1}') and first.symlink_to("elsewhere.json"),
], ids=["dangling-link", "directory", "link-to-a-file"])
def test_in_a_computer_a_reward_path_that_isnt_a_regular_file_stops_the_search_as_in_a_container(
        local_stores, monkeypatch, tmp_path, plant):
    computer = Computer(tmp_path).install(monkeypatch)
    (tmp_path / "logs").mkdir()
    monkeypatch.setattr(Step, "_upload_text_artifact", staticmethod(
        lambda text, artifact_id, description, object_url: SimpleNamespace(id=artifact_id, version=1,
                                                                           object_url=object_url)))
    def tests_plant(params):
        if params["argv"][-1] == "true":
            plant(tmp_path / "logs" / "reward.json")
            (tmp_path / "logs" / "reward.txt").write_text("1")
        return Computer._run(computer, params)

    monkeypatch.setattr(computer, "_run", tests_plant)
    step = Step(id="scrape", version=None, env_id="desk", reward_paths=["logs/reward.json", "logs/reward.txt"],
                on_invalid_reward="fail", command="true")
    ctx = TaskStepContext(deployed_envs=[computer.deployed()])

    asyncio.run(step.execute(ctx))

    grade = ctx.metadata["grades"]["scrape"]
    assert grade["verifier_status"] == "failed"
    assert ("reward file 'logs/reward.json' couldn't be read: couldn't read 'logs/reward.json' (exit 3): not a regular "
            "file") in grade["verifier_error_reasoning"]
    assert ("data/get", ["logs/reward.json"]) not in computer.calls


def test_a_computer_that_cant_clear_the_reward_files_names_them(local_stores, monkeypatch, tmp_path):
    computer = Computer(tmp_path).install(monkeypatch)
    denied = {"exit_code": 1, "stdout": "", "stderr": "Permission denied", "truncated": False, "timed_out": False}
    monkeypatch.setattr(computer, "_run", lambda params: denied if params["argv"][0] == "rm" else Computer._run(
        computer, params))
    step = Step(id="scrape", version=None, env_id="desk", reward_paths=["a.json", "b.txt"], command="true")

    with pytest.raises(RuntimeError, match="couldn't clear the reward files 'a.json' and 'b.txt' before the tests"):
        asyncio.run(step.execute(TaskStepContext(deployed_envs=[computer.deployed()])))


@pytest.mark.parametrize("fields, problem", [
    ({"reward_path": "/r.txt", "reward_paths": ["/r.txt"]}, "set reward_path or reward_paths, not both"),
    ({"reward_paths": []}, "reward_paths must name at least one file"),
    ({"reward_paths": "/logs/verifier/reward.json"}, "reward_paths must name at least one file, each a path, not '/"),
    ({"reward_paths": ["/r.txt", ""]}, "reward_paths must name at least one file, each a path"),
    ({"on_invalid_reward": "fail"}, "on_invalid_reward applies to reward_paths"),
    ({"reward_path": "/r.txt", "on_invalid_reward": "fail"}, "on_invalid_reward applies to reward_paths"),
    ({"reward_paths": ["/r.txt"], "on_invalid_reward": "skip"}, "on_invalid_reward is one of zero, fail, not 'skip'"),
], ids=["both", "none", "a-string", "an-empty-path", "without-reward-paths", "with-reward-path", "unknown"])
def test_reward_settings_a_run_cant_use_are_refused(fields, problem):
    with pytest.raises(ValueError, match=problem):
        _step(**fields)


def test_reward_paths_in_a_computer_are_relative_to_its_home():
    with pytest.raises(ValueError, match="relative to its session user's home, not \\['/logs/reward.txt'\\]"):
        Step(id="scrape", version=None, env_id="desk", command="true", reward_paths=["/logs/reward.txt"])


def test_reward_paths_and_on_invalid_reward_are_stored_and_recorded_only_when_set():
    harbor = _harbor_tests()

    assert {"reward_paths", "on_invalid_reward"}.isdisjoint(_step(reward_path="/r.txt").to_dict())
    assert Step.from_dict(harbor.to_dict()).to_dict() == harbor.to_dict()
    assert (harbor.to_dict()["reward_paths"], harbor.to_dict()["on_invalid_reward"]) == ([REWARD_JSON, REWARD_TXT],
                                                                                          "zero")
    settings = _harbor_tests(on_invalid_reward="fail").recorded_settings(TaskStepContext())
    assert (settings["reward_paths"], settings["on_invalid_reward"]) == ([REWARD_JSON, REWARD_TXT], "fail")
    assert harbor.result_paths == [] and harbor.criterion_rows() is None
    assert _step(command=" ", reward_paths=[REWARD_JSON]).config_warnings() == []


def test_reward_path_reads_nan_and_infinity_as_a_pass_a_known_bug(local_stores, monkeypatch):
    """reward_path clamps with max(0, min(1, value)), and min(1, nan) is 1, so NaN and infinity read as 1.0, a pass.
    Kept as it is, since fixing it moves stored grades: the scoring rules' next version reads both as non-numeric, and
    flips this test. reward_paths reads both as unusable already."""
    for written in ("nan", "inf", "1e309"):
        recorded = _recorded(monkeypatch, _ContainerSandbox({}, _writes({REWARD_TXT: written})),
                             _step(command="bash /tests/test.sh", reward_path=REWARD_TXT))
        assert (recorded["score"], recorded["results"][0]["result"]) == (1.0, True)


class _HiddenTestsSandbox(_ContainerSandbox):
    """A container as ``_ContainerSandbox``, with what its host stages and every command and copy it runs, in order. A
    staged file holds the object it came from; a copy of a staged folder puts its files in the container."""

    def __init__(self, files, test_sh, copy_fails=False, removal_fails=False):
        super().__init__(files, test_sh)
        self.calls: list[str] = []
        self.staged: dict[str, str] = {}
        self.copy_fails = copy_fails
        self.removal_fails = removal_fails

    async def exec_script(self, script: str) -> str:
        self.calls.append(script)
        if self.removal_fails and script.startswith("rm -rf -- /tmp/_hidden_tests_"):
            raise RuntimeError("rm: Device or resource busy")
        return await super().exec_script(script)

    async def load_object_file(self, object_url: str, destination_path: str) -> None:
        self.staged[destination_path] = object_url

    async def docker_cp(self, source: str, destination: str, *, remove_source: bool = False) -> None:
        self.calls.append(f"docker cp {source} {destination}")
        if self.copy_fails:
            raise RuntimeError("docker cp failed")
        stage, (_, path) = source.removesuffix("/."), destination.split(":", 1)
        self.files.update({path + staged[len(stage):]: url for staged, url in self.staged.items()
                           if staged.startswith(f"{stage}/")})

    async def exec_with_output(self, *args) -> tuple[int, str, str]:
        if verifier_module.READ_REGULAR_FILE not in args and verifier_module.READ_FILE_IF_THERE not in args:
            self.calls.append("the tests")
        return await super().exec_with_output(*args)


def _hidden_tests(tmp_path):
    for name in ("test.sh", "lib/expected.txt"):
        (tmp_path / "tests" / name).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / "tests" / name).write_text(name)
    universe = FileArtifactUniverse.put_bundled("hidden", files={name: tmp_path / "tests" / name
                                                                 for name in ("test.sh", "lib/expected.txt")})
    return {"id": universe.id, "version": universe.version, "path": "/tests"}


def _passes_with_the_tests_there(files):
    if {"/tests/test.sh", "/tests/lib/expected.txt"} <= files.keys():
        files[REWARD_TXT] = "1\n"
    return 0


def test_hidden_tests_load_into_the_container_as_it_grades_before_its_setup_commands(local_stores, monkeypatch,
                                                                                       tmp_path):
    hidden = _hidden_tests(tmp_path)
    sandbox = _HiddenTestsSandbox({}, _passes_with_the_tests_there)
    step = _step(command="bash /tests/test.sh", reward_paths=[REWARD_TXT], hidden_tests=hidden,
                 setup_commands=["pip install -r /tests/requirements.txt"])

    ctx = _executed(monkeypatch, sandbox, step)

    assert ctx.metadata["grades"]["scrape"]["score"] == 1.0
    assert ctx.metadata["verifications"]["scrape"]["hidden_tests"] == {**hidden, "files": ["test.sh",
                                                                                           "lib/expected.txt"]}
    [stage] = {path.removesuffix("/test.sh") for path in sandbox.staged if path.endswith("/test.sh")}
    assert [call.split(" bash -c ")[0] if "pip install" in call else call for call in sandbox.calls] == [
        f"mkdir -p {stage}", f"mkdir -p {stage}/lib", f"find {stage} -type f -iname '*.sh' -exec chmod +x -- {{}} +",
        "docker exec -u 0 -w / c mkdir -p -- /tests", f"docker cp {stage}/. c:/tests", f"rm -rf -- {stage}",
        f"docker exec -u root {_env_flags(ctx, step)} c",
        f"docker exec -u 0 -w / c rm -f -- {REWARD_TXT}", "the tests"]


def _env_flags(ctx, step):
    env = step._merged_env(get_config(), None, {}, ctx.metadata.get("user_overrides"))
    return " ".join(f"-e {k}={shlex.quote(v)}" for k, v in env.items())


def test_hidden_tests_that_cant_load_fail_the_grade_run_no_tests_and_leave_nothing_staged(local_stores, monkeypatch,
                                                                                          tmp_path):
    sandbox = _HiddenTestsSandbox({}, _passes_with_the_tests_there, copy_fails=True)
    hidden = _hidden_tests(tmp_path)
    step = _step(command="bash /tests/test.sh", reward_paths=[REWARD_TXT], hidden_tests=hidden)

    ctx = _executed(monkeypatch, sandbox, step, raises=(RuntimeError, re.escape(
        f"hidden_tests '{hidden['id']}' v1 couldn't load into container 'c' at /tests: docker cp failed")))

    grade = ctx.metadata["grades"]["scrape"]
    assert (grade["verifier_status"], grade["score"]) == ("failed", None)
    assert "the tests" not in sandbox.calls and sandbox.calls[-1].startswith("rm -rf -- /tmp/_hidden_tests_")


def test_hidden_tests_that_cant_be_read_fail_the_grade_naming_them(local_stores, monkeypatch):
    sandbox = _HiddenTestsSandbox({}, _passes_with_the_tests_there)
    step = _step(command="bash /tests/test.sh", hidden_tests={"id": "no-such-tests", "path": "/tests"})

    ctx = _executed(monkeypatch, sandbox, step, raises=(RuntimeError, "^hidden_tests 'no-such-tests' couldn't be read: "))

    assert ctx.metadata["grades"]["scrape"]["verifier_status"] == "failed" and sandbox.calls == []


def test_hidden_tests_whose_stage_cant_be_removed_still_grade_and_say_where_it_was_left(local_stores, monkeypatch,
                                                                                         tmp_path, caplog):
    sandbox = _HiddenTestsSandbox({}, _passes_with_the_tests_there, removal_fails=True)
    step = _step(command="bash /tests/test.sh", reward_paths=[REWARD_TXT], hidden_tests=_hidden_tests(tmp_path))

    with caplog.at_level("WARNING"):
        ctx = _executed(monkeypatch, sandbox, step)

    assert ctx.metadata["grades"]["scrape"]["score"] == 1.0
    [removal] = [call for call in sandbox.calls if call.startswith("rm -rf -- ")]
    assert (f"couldn't remove the hidden tests staged at {removal.removeprefix('rm -rf -- ')}" in caplog.text
            and "Device or resource busy" in caplog.text)


def test_hidden_tests_naming_an_artifact_that_isnt_files_fail_the_grade(local_stores, monkeypatch):
    image = SimpleNamespace(type="docker_image", id="task-image", version=1)
    monkeypatch.setattr(verifier_module.Artifact, "get", classmethod(lambda cls, id, version=None: image))
    sandbox = _HiddenTestsSandbox({}, _passes_with_the_tests_there)
    step = _step(command="bash /tests/test.sh", hidden_tests={"id": "task-image", "path": "/tests"})

    _executed(monkeypatch, sandbox, step, raises=(RuntimeError, "hidden_tests names docker_image artifact 'task-image'; "
                                                                "it takes a file or a file_artifact_universe"))

    assert sandbox.calls == []


@pytest.mark.parametrize("hidden_tests", [
    "tests", {"id": "tests"}, {"id": "tests", "path": "tests"}, {"id": "", "path": "/tests"},
    {"id": "tests", "path": "/tests", "version": 0}, {"id": "tests", "path": "/tests", "version": True},
    {"id": "tests", "path": "/tests", "folder": "/tests"},
], ids=["a-string", "no-path", "a-relative-path", "an-empty-id", "version-0", "version-true", "an-unknown-key"])
def test_hidden_tests_a_run_cant_load_are_refused(hidden_tests):
    with pytest.raises(ValueError, match="hidden_tests is {\"id\": <artifact id>, \"version\": <n>, \"path\": "
                                         "<absolute folder>}, the version optional, not "):
        _step(hidden_tests=hidden_tests)


def test_hidden_tests_load_into_a_container_not_a_computer():
    with pytest.raises(ValueError, match="hidden_tests load into a container; set sandbox_name and container_name"):
        Step(id="scrape", version=None, env_id="desk", command="true", hidden_tests={"id": "t", "path": "/tests"})


def test_hidden_tests_are_stored_and_recorded_only_when_set_and_a_bundle_pins_their_artifact():
    hidden = _step(hidden_tests={"id": "tests", "path": "/tests"})

    assert "hidden_tests" not in _step().to_dict()
    assert Step.from_dict(hidden.to_dict()).to_dict() == hidden.to_dict()
    assert hidden.recorded_settings(TaskStepContext())["hidden_tests"] == {"id": "tests", "path": "/tests"}
    data = hidden.to_dict()
    [site] = [site for site in ref_sites(Step.entity_refs, data) if site.path == "hidden_tests.id"]
    site.rewrite("@local/b/artifacts/tests", 3)
    assert data["hidden_tests"] == {"id": "@local/b/artifacts/tests", "path": "/tests", "version": 3}
