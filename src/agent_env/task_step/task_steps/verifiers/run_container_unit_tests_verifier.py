"""Run a unit-tests-style verifier inside a deployed task container, or inside a computer env.

Optionally runs setup_commands first (to install verifier dependencies the
agent's container didn't have). The main command's exit code, stdout/stderr,
and any extracted result files land on context.metadata["verifications"].

With ``env_id``, the commands run inside that env's computer as its session user, through its
driver's computer-exec/v1 ``run``, with ``env_vars`` in their environment; ``result_paths`` and
``reward_path`` are relative to the home and read with ``data/get``.

stdout and stderr are each persisted as their own FileArtifact in S3 (so the
verification entry stays small and the full output is addressable via the
artifact API). Result files declared via `result_paths` are read in the
container, a link or anything but a regular file refused, and stored inline in
`extracted_files` (parsed JSON when valid).

The command and env are resolved per run from ``step_overrides`` and
``metadata["seed"]`` (see ``_resolve_command``), so one stored task can be pointed
at a different input without a new task version.

A timeout fails the step's grade, and a non-zero exit without a reward file grades it 0; both raise once the grade
and the entry are recorded, so the run instance has the verification context even when the verifier aborts the task.
Verifiers that always exit 0 and encode pass/fail inside a result JSON (Harbor-style test.sh) will always look "passed"
at the step level; downstream consumers must read `extracted_files` to grade.

``reward_paths`` reads the reward by Harbor's rules instead of ``reward_path``'s: the first of its files there after the
tests, a ``.json`` one a number or a map of numbers (a row per key, the grade their mean), any other one number, each
finite. With ``on_invalid_reward`` ``zero``, the default, an unusable reward grades 0 and one outside 0 to 1 is
clamped, as ``reward_path`` does; with ``fail``, either, or a timeout, fails the grade, as Harbor's ``verifier_failed``
does, without raising, since the failed grade decides the run.

``hidden_tests`` names a file or folder artifact, ``{"id": ..., "version": ..., "path": ...}``, loaded into the container
at ``path`` only when the verifier runs, after the agent's turns, before the setup commands: as root, over whatever is
there, its ``.sh`` files made executable, as Harbor's upload of a task's tests does. The output records what it loaded.
A process the agent left running, or a file it left at ``path``, can still meet the tests; a grading container of the
task's own, which the verifier names instead of the agent's, keeps both out.
"""

from __future__ import annotations

import asyncio
import json
import logging
import math
import os
import posixpath
import re
import shlex
import tempfile
import time
import uuid
from collections.abc import Awaitable, Callable, Mapping
from dataclasses import dataclass
from typing import Any, ClassVar, Optional

from agent_env.artifact import Artifact, FileArtifact, FileArtifactUniverse
from agent_env.config import ConfigError, get_config
from agent_env.config.model import MODEL_HEADERS_ENV, api_root, no_key_for
from agent_env.entity.refs import EntityRef
from agent_env.env.env import require_sandbox
from agent_env.env.envs.computer.utils import inside
from agent_env.providers.sandbox_providers.local_docker.provider import host_url_for
from agent_env.providers.sandbox_providers.sandbox_provider import (
    all_sandbox_container_env,
    registered_sandbox_provider_classes,
)
from agent_env.store.ids import derive_id, is_local_id, key_segment, validate_local_id
from agent_env.task_step.context import StepContextError, TaskStepContext, dual_keyed
from agent_env.task_step.task_step import TaskStepDependency
from agent_env.task_step.task_steps.load_artifact import _load_universe_onto_vm
from agent_env.task_step.task_steps.run_code import _DriverTarget
from agent_env.task_step.task_steps.verifiers.scoring import ScoreAggregator
from agent_env.task_step.task_steps.verifiers.verifier import OVERRIDDEN_SETTING, Verification, VerifierTaskStep

logger = logging.getLogger(__name__)

# How many characters of stdout/stderr to inline on the verification entry as a
# preview. Full output lives in the FileArtifact uploaded to S3; this is just a
# convenience for `agent-env task run` / hub UI to show a head without an S3
# round-trip.
_OUTPUT_PREVIEW_CHARS = 500
# How much of a failed command's stderr an error quotes, from its end.
_ERROR_TAIL_CHARS = 1500

# Every env var key — stored, override or seed — reaches the `docker exec` string
# unquoted (`-e 'K=v'` and `-e K=v` differ to docker), so it must be a POSIX name
# first. `\Z` not `$`: `$` also matches before a trailing newline, so `"URL\n"` would
# pass and split the command.
_SAFE_ENV_KEY = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*\Z")

# Names execute() injects before the seed overlay lands. A CSV column that upper-cases
# onto one of these is almost certainly accidental, and would redirect the verifier's
# LLM traffic or swap its credentials. An explicit step_params override still wins —
# that one is deliberate. Keep in sync with the injection block in execute(); the
# sandbox platforms' own names come from their providers, so a new provider
# does not need this list edited.
_RESERVED_ENV_KEYS = frozenset({
    "LITELLM_API_KEY", "ANTHROPIC_API_KEY",
    "LITELLM_BASE_URL", "ANTHROPIC_BASE_URL",
    MODEL_HEADERS_ENV,
    "PATH", "HOME",
})
_MODEL_URL_KEYS = frozenset({"LITELLM_BASE_URL", "ANTHROPIC_BASE_URL"})
# Exits 3 unless its argument names a regular file, not a link.
_REGULAR_FILE = 'if [ -L "$1" ] || [ ! -f "$1" ]; then echo "not a regular file" >&2; exit 3; fi'
# Prints the file its argument names, which must be a regular file and not a link; `-w /` resolves a relative path.
READ_REGULAR_FILE = f'{_REGULAR_FILE}; exec cat -- "$1"'
# Exits NOTHING_THERE when nothing, not even a dangling link, is at the path, so a reward file that isn't there is told
# from one that is but is refused: READ_FILE_IF_THERE reads it in a container, REGULAR_FILE_IF_THERE checks it in a
# computer, whose data/get leaves out what isn't a file.
NOTHING_THERE = 4
_THERE = f'if [ ! -e "$1" ] && [ ! -L "$1" ]; then exit {NOTHING_THERE}; fi'
READ_FILE_IF_THERE = f'{_THERE}; {READ_REGULAR_FILE}'
REGULAR_FILE_IF_THERE = f'{_THERE}; {_REGULAR_FILE}'
ON_INVALID_REWARD = ("zero", "fail")
# How much of an unusable reward a reason quotes.
_QUOTED_CHARS = 100


@dataclass(frozen=True)
class RewardFile:
    """The first of a verifier's ``reward_paths`` there after its tests: its path and text, or why it couldn't be read;
    no path when none was there."""

    path: Optional[str] = None
    text: Optional[str] = None
    unreadable: Optional[str] = None


class RunContainerUnitTestsVerifierTaskStep(VerifierTaskStep):
    type: ClassVar[str] = "run_container_unit_tests_verifier"
    entity_refs = (EntityRef.env("env_id"), EntityRef.artifact("hidden_tests.id", version_field="version"))

    def __init__(
        self,
        id: str,
        version: Optional[int],
        sandbox_name: Optional[str] = None,
        container_name: Optional[str] = None,
        *,
        command: str,
        env_id: Optional[str] = None,
        verifier_id: Optional[str] = None,
        setup_commands: Optional[list[str]] = None,
        user: Optional[str] = None,
        timeout_sec: int = 300,
        env_vars: Optional[dict[str, str]] = None,
        result_paths: Optional[list[str]] = None,
        reward_path: Optional[str] = None,
        reward_paths: Optional[list[str]] = None,
        on_invalid_reward: Optional[str] = None,
        hidden_tests: Optional[dict[str, Any]] = None,
        depends_on: Optional[list[TaskStepDependency]] = None,
        fail_task_on_error: bool = True,
        score_aggregator: Optional[ScoreAggregator | str] = None,
        min_passing_score: Optional[float] = None,
    ):
        super().__init__(id, version, depends_on=depends_on, fail_task_on_error=fail_task_on_error,
                         verifier_id=verifier_id, score_aggregator=score_aggregator, min_passing_score=min_passing_score)
        container = (sandbox_name, container_name)
        if (env_id is None and None in container) or (env_id is not None and container != (None, None)):
            raise ValueError(f"run_container_unit_tests_verifier '{id}': set env_id, or sandbox_name and "
                             "container_name")
        if env_id is not None and user is not None:
            raise ValueError(f"run_container_unit_tests_verifier '{id}': commands in env '{env_id}' run as its "
                             "computer's session user; leave user unset")
        if reward_paths is not None:
            if reward_path is not None:
                raise ValueError(f"run_container_unit_tests_verifier '{id}': set reward_path or reward_paths, not both")
            if not isinstance(reward_paths, list) or not reward_paths or not all(
                    isinstance(path, str) and path for path in reward_paths):
                raise ValueError(f"run_container_unit_tests_verifier '{id}': reward_paths must name at least one "
                                 f"file, each a path, not {reward_paths!r}")
        if on_invalid_reward is not None:
            if reward_paths is None:
                raise ValueError(f"run_container_unit_tests_verifier '{id}': on_invalid_reward applies to "
                                 "reward_paths; set them, a list of one for a single file")
            if on_invalid_reward not in ON_INVALID_REWARD:
                raise ValueError(f"run_container_unit_tests_verifier '{id}': on_invalid_reward is one of "
                                 f"{', '.join(ON_INVALID_REWARD)}, not {on_invalid_reward!r}")
        if hidden_tests is not None:
            if env_id is not None:
                raise ValueError(f"run_container_unit_tests_verifier '{id}': hidden_tests load into a container; set "
                                 "sandbox_name and container_name, not env_id")
            if not _hidden_tests_ok(hidden_tests):
                raise ValueError(f"run_container_unit_tests_verifier '{id}': hidden_tests is {{\"id\": <artifact id>, "
                                 f"\"version\": <n>, \"path\": <absolute folder>}}, the version optional, not "
                                 f"{hidden_tests!r}")
        self.sandbox_name = sandbox_name
        self.container_name = container_name
        self.env_id = env_id
        self.command = command
        self.setup_commands = list(setup_commands or [])
        self.user = user
        self.timeout_sec = timeout_sec
        self.env_vars = dict(env_vars or {})
        for key in self.env_vars:
            if not _SAFE_ENV_KEY.match(key):
                raise ValueError(
                    f"env_vars key {key!r} is not a POSIX name ([A-Za-z_][A-Za-z0-9_]*)"
                )
        self.result_paths = list(result_paths or [])
        # When set, the recorded score is the float read from this extracted
        # result file (a Harbor-style reward, 0.0–1.0) instead of the process
        # exit-code surrogate — a test.sh that exits 0 while writing reward 0
        # must NOT be recorded as a pass. Must also appear in `result_paths`.
        self.reward_path = reward_path
        if reward_path and reward_path not in self.result_paths:
            self.result_paths.append(reward_path)
        self.reward_paths = list(reward_paths) if reward_paths is not None else None
        self.on_invalid_reward = on_invalid_reward or "zero"
        self.hidden_tests = dict(hidden_tests) if hidden_tests is not None else None
        if env_id is not None and (absolute := [path for path in [*self.result_paths, *(self.reward_paths or [])]
                                                if posixpath.isabs(path)]):
            raise ValueError(f"run_container_unit_tests_verifier '{id}': result paths in env '{env_id}' are relative "
                             f"to its session user's home, not {absolute}")

    @property
    def cleared_paths(self) -> list[str]:
        """The reward files removed before the tests run, so one left there isn't graded."""
        return [self.reward_path] if self.reward_path else list(self.reward_paths or [])

    def criterion_rows(self) -> Optional[int]:
        """One: the test command's pass or fail, or its reward; with ``reward_paths``, a row per key of the reward a
        run's tests write, which only the run tells."""
        return None if self.reward_paths is not None else 1

    def config_problems(self) -> list[str]:
        """A ``command`` or ``timeout_sec`` a run can't use, and a negative ``timeout_sec``, which ``timeout``
        refuses, so the tests never run."""
        problems = super().config_problems()
        if not isinstance(self.command, str):
            problems.append(f"command must be a string, not {type(self.command).__name__}")
        if not isinstance(self.timeout_sec, (int, float)) or isinstance(self.timeout_sec, bool):
            problems.append(f"timeout_sec must be a number of seconds, not {self.timeout_sec!r}")
        elif self.timeout_sec < 0:
            problems.append(f"timeout_sec {self.timeout_sec} is negative; give the tests at least 1 s")
        return problems

    def config_warnings(self) -> list[str]:
        """What runs without testing anything: an empty ``command``, which exits 0 and so passes without a
        ``reward_path``, and a ``timeout_sec`` of 0, which ``timeout`` reads as no limit."""
        warnings = super().config_warnings()
        if isinstance(self.command, str) and not self.command.strip() and not self.cleared_paths:
            warnings.append("command is empty, so it exits 0 and the tests pass without running anything")
        if self.timeout_sec == 0:
            warnings.append("timeout_sec 0 means no time limit, so a hung test runs until the sandbox's own TTL")
        return warnings

    def to_dict(self) -> dict:
        base = super().to_dict()
        base["sandbox_name"] = self.sandbox_name
        base["container_name"] = self.container_name
        base["env_id"] = self.env_id
        base["command"] = self.command
        base["verifier_id"] = self.verifier_id
        base["setup_commands"] = self.setup_commands
        if self.user is not None:  # a release before env_id targets reads a missing user as root, and null as None
            base["user"] = self.user
        base["timeout_sec"] = self.timeout_sec
        base["env_vars"] = self.env_vars
        base["result_paths"] = self.result_paths
        base["reward_path"] = self.reward_path
        if self.reward_paths is not None:  # only beside them, so a task without them keeps its document and settings
            base["reward_paths"] = self.reward_paths
            base["on_invalid_reward"] = self.on_invalid_reward
        if self.hidden_tests is not None:
            base["hidden_tests"] = self.hidden_tests
        return base

    @classmethod
    def from_dict(cls, data: dict) -> RunContainerUnitTestsVerifierTaskStep:
        return cls(
            **cls._base_from_dict(data),
            sandbox_name=data.get("sandbox_name"),
            container_name=data.get("container_name"),
            command=data["command"],
            env_id=data.get("env_id"),
            setup_commands=data.get("setup_commands"),
            user=data.get("user"),
            timeout_sec=data.get("timeout_sec", 300),
            env_vars=data.get("env_vars"),
            result_paths=data.get("result_paths"),
            reward_path=data.get("reward_path"),
            reward_paths=data.get("reward_paths"),
            on_invalid_reward=data.get("on_invalid_reward"),
            hidden_tests=data.get("hidden_tests"),
        )

    def verifier_settings(self, context: TaskStepContext) -> dict[str, Any]:
        """Its fields with a run's ``step_params`` ``command`` in place of its own, and the names of the env vars it sets,
        never their values; read without ``_resolve_command``, which raises on a name it refuses."""
        settings = super().verifier_settings(context)
        overrides = self.step_param_overrides(context)
        override_env = {key: str(value) for key, value in (overrides.get("env_vars") or {}).items()}
        overridden = [key for key, changed in (
            ("command", "command" in overrides and overrides["command"] != self.command),
            ("env_vars", any(self.env_vars.get(key) != value for key, value in override_env.items())),
        ) if changed]
        settings["command"] = overrides.get("command", self.command)
        settings["env_vars"] = sorted({*self.env_vars, *override_env})
        return {**settings, OVERRIDDEN_SETTING: overridden}

    def _resolve_command(self, context: TaskStepContext) -> tuple[str, dict[str, str]]:
        """Resolve ``(command, extra_env)`` for this run, so a value can vary without a
        new task version: ``step_params`` for a targeted or resumed run, ``seed`` for
        ``task run-batch --seeds`` fan-out. Both are additive to the stored ``env_vars``.

        Seed values reach the container as env vars, ``-e K=<quoted>``, and bash expands
        ``"$K"`` without re-parsing them, so a command that takes data reads it that way.
        A ``<key>`` in the stored command was already filled with the value as written
        when the run started (``substitute_seed_in_steps``); this pass shell-quotes the
        placeholders of a ``step_params`` command only.
        """
        overrides = self.step_param_overrides(context)
        seed = context.metadata.get("seed") or {}

        command = overrides.get("command", self.command)
        if seed:
            placeholders = re.compile("|".join(re.escape(f"<{k}>") for k in seed))
            command = placeholders.sub(
                lambda m: shlex.quote(str(seed[m.group(0)[1:-1]])), command
            )

        extra_env = {}
        for key, value in (overrides.get("env_vars") or {}).items():
            if not _SAFE_ENV_KEY.match(key):
                # Raises where a seed key is skipped: an explicit override is a caller
                # bug, not one odd column of a batch.
                raise ValueError(
                    f"step_params env_vars key {key!r} is not a POSIX name "
                    f"([A-Za-z_][A-Za-z0-9_]*)"
                )
            extra_env[key] = str(value)
        reserved = _RESERVED_ENV_KEYS | {
            name for cls in registered_sandbox_provider_classes() for name in cls.CONTAINER_ENV
        }
        for key, value in seed.items():
            env_key = key.upper()
            if not _SAFE_ENV_KEY.match(env_key):
                # Still reachable via the <key> placeholder above; skipping keeps one
                # odd CSV column from failing a whole batch.
                logger.warning(
                    f"[{self.verifier_id}] seed key {key!r} is not a POSIX name; "
                    f"not exported as an env var"
                )
                continue
            if env_key in reserved:
                logger.warning(
                    f"[{self.verifier_id}] seed key {key!r} would overwrite {env_key}; "
                    f"not exported as an env var"
                )
                continue
            extra_env[env_key] = str(value)
        return command, extra_env

    async def verify(self, context: TaskStepContext) -> Verification:
        # The outputs are named after the run: refuse an id they can't take before the tests run.
        if context.instance_id and is_local_id(context.instance_id):
            validate_local_id(derive_id(context.instance_id, f"verifier-stdout-{self.id}"))

        config = get_config()
        command, extra_env = self._resolve_command(context)
        user_overrides = context.metadata.get("user_overrides") or {}
        hidden_tests = None
        if self.env_id is not None:
            target = self._computer(context)
            target.env = self._merged_env(config, target.deployed.sandbox_type, extra_env, user_overrides)
            exit_code, stdout, stderr, extracted_files, reward_file = await self._run_in_computer(target, command)
        else:
            sandbox = await self._container_sandbox(context)
            hidden_tests = await self._load_hidden_tests(sandbox) if self.hidden_tests is not None else None
            merged_env = self._merged_env(config, sandbox.type, extra_env, user_overrides)
            exit_code, stdout, stderr, extracted_files, reward_file = await self._run_in_container(
                sandbox, merged_env, command)
        if reward_file is not None and reward_file.text is not None:
            extracted_files.setdefault(reward_file.path, _parsed(reward_file.text))
        stdout, stderr = context.scrub(stdout), context.scrub(stderr)
        timed_out = exit_code in (124, 137)
        logger.info(
            f"[{self.verifier_id}] exit_code={exit_code} timed_out={timed_out} "
            f"stdout_chars={len(stdout)} stderr_chars={len(stderr)}"
        )
        if stdout:
            logger.info(f"[{self.verifier_id}] stdout:\n{stdout}")
        if stderr:
            logger.info(f"[{self.verifier_id}] stderr:\n{stderr}")

        # Persist stdout + stderr as separate FileArtifacts
        # Every execution gets its own key: a retried step keeps its run's instance id, and the
        # outputs are write-once. The instance id and the time only group and order them.
        stamp = f"{int(time.time())}-{uuid.uuid4().hex[:12]}"
        run = "-".join(filter(None, (context.instance_id and key_segment(context.instance_id), stamp)))
        base = context.instance_id or f"adhoc-{uuid.uuid4().hex[:12]}"
        store = config.get_object_store()
        outputs = f"{config.get_artifact_key_prefix()}verifier-outputs/{self.id}/{run}"
        stdout_artifact = await asyncio.to_thread(
            self._upload_text_artifact,
            text=stdout,
            artifact_id=derive_id(base, f"verifier-stdout-{self.id}-{stamp}"),
            description=f"stdout of {self.verifier_id} from step {self.id}",
            object_url=store.object_url(f"{outputs}/stdout.txt"),
        )
        stderr_artifact = await asyncio.to_thread(
            self._upload_text_artifact,
            text=stderr,
            artifact_id=derive_id(base, f"verifier-stderr-{self.id}-{stamp}"),
            description=f"stderr of {self.verifier_id} from step {self.id}",
            object_url=store.object_url(f"{outputs}/stderr.txt"),
        )

        output = {
            "command": command,
            "exit_code": exit_code,
            "timed_out": timed_out,
            "stdout_artifact": {
                "id": stdout_artifact.id,
                "version": stdout_artifact.version,
                **dual_keyed("s3_url", "object_url", stdout_artifact.object_url),
            },
            "stderr_artifact": {
                "id": stderr_artifact.id,
                "version": stderr_artifact.version,
                **dual_keyed("s3_url", "object_url", stderr_artifact.object_url),
            },
            "stdout_head": stdout[:_OUTPUT_PREVIEW_CHARS],
            "stderr_head": stderr[:_OUTPUT_PREVIEW_CHARS],
            "extracted_files": context.scrub(extracted_files),
        }
        if hidden_tests is not None:
            output["hidden_tests"] = hidden_tests
        if reward_file is not None:
            return self._graded_by_reward_paths(reward_file, exit_code, timed_out, output, context.scrub)

        # The entry's shape is the one aggregate_verifiers reads.
        # Harbor-style verifiers (reward_path set) grade by the reward file, not
        # the exit code: test.sh exits 0 and encodes pass/fail in the reward.
        passed_surrogate = exit_code == 0 and not timed_out
        if self.reward_path is not None:
            reward = self._parse_reward(extracted_files.get(self.reward_path))
            if reward is None:
                score = 0.0
                result_bool = False
                message = (
                    f"reward file {self.reward_path!r} missing or non-numeric "
                    f"(exit_code={exit_code} timed_out={timed_out})"
                )
            else:
                score = reward
                result_bool = reward >= 1.0
                message = f"reward={reward} (exit_code={exit_code} timed_out={timed_out})"
            result_id = "reward"
        else:
            score = 1.0 if passed_surrogate else 0.0
            result_bool = passed_surrogate
            message = f"exit_code={exit_code} timed_out={timed_out}"
            result_id = "exit_code"
        verification = Verification(criteria=[{"id": result_id, "score": score, "result": result_bool,
                                               "message": message}], score=score, output=output)

        # Raise on timeout / non-zero exit AFTER recording. In reward mode a
        # non-zero exit is graded by the reward file this run wrote (score 0 when
        # it wrote none), not a step error — only an unfinished (timed-out) run is
        # unreliable, so its grade is failed.
        if timed_out:
            verification.error = f"Verifier '{self.verifier_id}' timed out after {self.timeout_sec}s"
            verification.raise_after = RuntimeError(verification.error)
        elif exit_code != 0 and self.reward_path is None:
            verification.raise_after = RuntimeError(
                f"Verifier '{self.verifier_id}' exited {exit_code}; "
                f"stderr (last {_ERROR_TAIL_CHARS} chars):\n{stderr[-_ERROR_TAIL_CHARS:]}"
            )
        return verification

    def _graded_by_reward_paths(self, found: RewardFile, exit_code: int, timed_out: bool,
                                output: dict[str, Any], scrub: Callable[[Any], Any]) -> Verification:
        """The grade the reward ``found`` gives by Harbor's rules: a row per key, passed at 1, and their mean. Under
        ``on_invalid_reward`` ``fail``, an unusable reward, one outside 0 to 1, or a timeout is a failed grade with no
        score, the reason naming the file and its value; under ``zero``, an unusable reward is one row, ``reward``,
        scoring 0, each key is clamped to 0..1, and a timeout raises, as with ``reward_path``."""
        ran = f"exit_code={exit_code} timed_out={timed_out}"
        if found.path is None:
            rewards, problem = {}, f"no reward file at {' or '.join(self.reward_paths)}"
        elif found.text is None:
            rewards, problem = {}, f"reward file {found.path!r} couldn't be read: {found.unreadable}"
        else:
            rewards, problem = _harbor_rewards(found.path, found.text, scrub)
        failing = self.on_invalid_reward == "fail"
        if failing and problem is None and (outside := next(
                ((key, value) for key, value in rewards.items() if not 0.0 <= value <= 1.0), None)):
            problem = f"reward file {found.path!r} holds {outside[0]} = {_quoted(outside[1], scrub)}, outside 0 to 1"
        if failing and (timed_out or problem is not None):
            why = f"Verifier '{self.verifier_id}' timed out after {self.timeout_sec}s" if timed_out else problem
            return Verification(output=output, error=f"{why} ({ran})")
        if problem is not None:
            criteria = [{"id": "reward", "score": 0.0, "result": False, "message": f"{problem} ({ran})"}]
        else:
            criteria = []
            for key, value in rewards.items():
                score = max(0.0, min(1.0, value))
                clamped = f", clamped to {score}" if score != value else ""
                criteria.append({"id": key, "score": score, "result": score >= 1.0,
                                 "message": f"{key}={value}{clamped} in {found.path} ({ran})"})
        verification = Verification(criteria=criteria, output=output,
                                    score=sum(row["score"] for row in criteria) / len(criteria))
        if timed_out:
            verification.error = f"Verifier '{self.verifier_id}' timed out after {self.timeout_sec}s"
            verification.raise_after = RuntimeError(verification.error)
        return verification

    def model_key_problem(self, extra_env: Optional[Mapping[str, str]] = None) -> Optional[str]:
        """Why the commands can't be given the configured key: a model URL among ``env_vars`` and ``extra_env``
        that isn't the configured endpoint, with no key of its own beside it; None when there's none."""
        given = {**self.env_vars, **(extra_env or {})}
        for url_name, key_name in (("LITELLM_BASE_URL", "LITELLM_API_KEY"), ("ANTHROPIC_BASE_URL", "ANTHROPIC_API_KEY")):
            url = given.get(url_name)
            if url and key_name not in given and not get_config().is_model_endpoint(url):
                return f"{url_name}: {no_key_for(url, f'{key_name} in the env_vars of the step or its step_params')}"
        return None

    def _merged_env(
        self, config, sandbox_type: Optional[str], extra_env: dict[str, str],
        user_overrides: Optional[dict[str, Any]] = None,
    ) -> dict[str, str]:
        """The commands' environment: the model endpoint's key and URL, every sandbox provider's container env,
        ``env_vars`` and this run's ``extra_env``, then the endpoint's headers, its URL as ``sandbox_type``'s
        containers reach it. The key and URL are the run's own (``user_overrides`` ``litellm_api_key`` /
        ``litellm_base_url``, as ``deploy_agent`` takes them; ``judge_litellm_api_key`` / ``judge_litellm_base_url``
        first, as ``rubrics_verifier``)
        when it names them, else agent-env's config: a run
        launched on a caller's key grades on that key and bills it, not the platform's. The run's URL is taken only
        with the run's own key, so agent-env's key never goes to an endpoint a run chose. A URL among ``env_vars``
        and ``extra_env`` other than the configured endpoint needs its key beside it."""
        if problem := self.model_key_problem(extra_env):
            raise ConfigError(f"{self.type} '{self.id}': {problem}")
        overrides = user_overrides or {}
        merged_env: dict[str, str] = {}
        # as rubrics_verifier: a judge key and its URL, when the run names one, then the run's own key and URL
        judge_key = overrides.get("judge_litellm_api_key")
        run_key = judge_key or overrides.get("litellm_api_key")
        run_url = (
            (overrides.get("judge_litellm_base_url") or overrides.get("litellm_base_url"))
            if judge_key
            else overrides.get("litellm_base_url")
        )
        try:
            litellm_key = (config.resolve_reference(run_key) if run_key
                           else config.get_sandbox_litellm_api_key("litellm_api_key in the run's overrides"))
            merged_env["LITELLM_API_KEY"] = litellm_key
            merged_env["ANTHROPIC_API_KEY"] = litellm_key
        except (KeyError, ConfigError) as e:
            if run_key:
                # never agent-env's key instead: the run named its own, and would be billed for none of it
                logger.warning("this run's LiteLLM key could not be resolved; verifier won't have LLM creds")
            else:
                logger.warning("LITELLM_API_KEY unavailable; verifier won't have LLM creds: %s", e)
        try:
            litellm_url = (run_url if run_key else None) or config.get_litellm_base_url()
            merged_env["LITELLM_BASE_URL"] = litellm_url
            merged_env["ANTHROPIC_BASE_URL"] = api_root(litellm_url)
        except (KeyError, ConfigError):
            logger.warning("LITELLM_BASE_URL unavailable; verifier won't have LLM base URL")
        merged_env.update(all_sandbox_container_env())
        merged_env.update(self.env_vars)
        merged_env.update(extra_env)
        # Unlike a missing key or URL, configured headers that don't resolve fail the step: a verifier that ran
        # without them would grade against an endpoint that answers differently, or bills someone else.
        if MODEL_HEADERS_ENV not in merged_env:
            if headers := config.get_sandbox_model_headers(merged_env.get("LITELLM_BASE_URL")):
                merged_env[MODEL_HEADERS_ENV] = json.dumps(headers)
        for key in _MODEL_URL_KEYS & merged_env.keys():
            merged_env[key] = host_url_for(merged_env[key], sandbox_type)
        config.refuse_kept_model_key(merged_env.values(), f"{self.type} '{self.id}'")
        return merged_env

    async def _container_sandbox(self, context: TaskStepContext):
        """The sandbox that hosts the container, once the container is found in the run."""
        from agent_env.providers.sandbox_providers.sandbox_provider import (
            build_sandbox_provider,
            get_sandbox_provider,
        )

        containers = context.metadata.get("deployed_docker_containers", [])
        container_entry = next(
            (
                c for c in containers
                if c.get("container_name") == self.container_name
                and c.get("sandbox_name") == self.sandbox_name
            ),
            None,
        )
        if container_entry is None:
            raise RuntimeError(
                f"Container '{self.container_name}' not found on sandbox '{self.sandbox_name}' in "
                f"context.metadata['deployed_docker_containers']"
            )
        ds = next((s for s in context.deployed_sandboxes if s.sandbox_name == self.sandbox_name), None)
        if ds is None:
            raise StepContextError(f"Sandbox '{self.sandbox_name}' not found in context.deployed_sandboxes")

        provider = (
            build_sandbox_provider(ds.sandbox_type) if ds.sandbox_type else get_sandbox_provider()
        )
        return await provider.get_sandbox(ds.sandbox_id)

    async def _load_hidden_tests(self, sandbox) -> dict[str, Any]:
        """``hidden_tests``' files loaded into the container at its path as root, over what is there, each ``.sh`` one
        made executable as Harbor makes its test script, on the stage, so no command grows with the folder; the
        artifact, the path and the files, as the output records them. A load that fails names the tests, container and
        path."""
        try:
            artifact = await asyncio.to_thread(Artifact.get, self.hidden_tests["id"], self.hidden_tests.get("version"))
        except Exception as e:
            raise RuntimeError(f"hidden_tests '{self.hidden_tests['id']}' couldn't be read: {e}") from e
        if not isinstance(artifact, (FileArtifact, FileArtifactUniverse)):
            raise RuntimeError(f"hidden_tests names {artifact.type} artifact '{artifact.id}'; it takes a file or a "
                               "file_artifact_universe, a folder of files")
        path, container = self.hidden_tests["path"], sandbox.scoped_name(self.container_name)
        in_container = f"docker exec -u 0 -w / {shlex.quote(container)}"
        stage = f"/tmp/_hidden_tests_{uuid.uuid4().hex[:12]}"
        logger.info(f"[{self.verifier_id}] loading hidden tests '{artifact.id}' v{artifact.version} into container "
                    f"'{self.container_name}' at {path}")
        try:
            files = await _load_universe_onto_vm(sandbox, artifact, stage)
            await sandbox.exec_script(f"find {shlex.quote(stage)} -type f -iname '*.sh' -exec chmod +x -- {{}} +")
            await sandbox.exec_script(f"{in_container} mkdir -p -- {shlex.quote(path)}")
            await sandbox.docker_cp(f"{stage}/.", f"{container}:{path}")
        except Exception as e:
            raise RuntimeError(f"hidden_tests '{artifact.id}' v{artifact.version} couldn't load into container "
                               f"'{self.container_name}' at {path}: {e}") from e
        finally:
            try:
                await sandbox.exec_script(f"rm -rf -- {shlex.quote(stage)}")
            except Exception as e:  # the load's own error is the one to report
                logger.warning(f"[{self.verifier_id}] couldn't remove the hidden tests staged at {stage} on the "
                               f"sandbox's host (ignored): {e}")
        return {"id": artifact.id, "version": artifact.version, "path": path, "files": files}

    async def _run_in_container(self, sandbox, merged_env: dict[str, str],
                                command: str) -> tuple[int, str, str, dict[str, Any], Optional[RewardFile]]:
        """Run the setup commands and the command in the container; the command's exit code, stdout and stderr, the
        result files, and the reward file ``reward_paths`` finds."""
        env_flags = " ".join(f"-e {k}={shlex.quote(v)}" for k, v in merged_env.items())
        user = shlex.quote(self.user or "root")
        container = shlex.quote(sandbox.scoped_name(self.container_name))

        # Setup commands fail loud.
        for i, setup_cmd in enumerate(self.setup_commands, 1):
            self._log_setup(i, setup_cmd)
            await sandbox.exec_script(f"docker exec -u {user} {env_flags} {container} bash -c {shlex.quote(setup_cmd)}")

        # Clear the reward files the score is read from, so one the agent left in this container
        # isn't graded; a process the agent left running can still write it. Other result files
        # stay: a step can extract what an earlier step's job wrote. `-w /` resolves a relative
        # path as `docker cp` does, and uid 0 needs no passwd entry.
        if cleared := self.cleared_paths:
            paths = " ".join(shlex.quote(path) for path in cleared)
            await sandbox.exec_script(f"docker exec -u 0 -w / {container} rm -f -- {paths}")

        # The command, bounded by in-container timeout(1).
        logger.info(
            f"[{self.verifier_id}] running verifier (timeout={self.timeout_sec}s) "
            f"in container '{self.container_name}': {command[:160]}"
        )
        wrapped = (
            f"docker exec -u {user} {env_flags} {container} "
            f"timeout --kill-after=10 {shlex.quote(str(self.timeout_sec))} bash -c {shlex.quote(command)}"
        )
        exit_code, stdout, stderr = await sandbox.exec_with_output("sudo", "bash", "-c", wrapped)
        return (exit_code, stdout, stderr, await self._extracted(lambda path: self._extract_file(sandbox, path)),
                await self._reward_file(lambda path: self._extract_file(sandbox, path, if_there=True)))

    def _computer(self, context: TaskStepContext) -> _DriverTarget:
        """``env_id``'s computer, through its driver, once its card serves what the commands need and allows their
        timeout."""
        deployed = next((d for d in context.deployed_envs if d.env_id == self.env_id), None)
        if deployed is None:
            raise StepContextError(f"Env '{self.env_id}' not found in context.deployed_envs")
        deployed = require_sandbox(deployed, "Running a verifier in an env")
        if missing := inside.missing(deployed):
            raise RuntimeError(f"env '{self.env_id}' doesn't serve {', '.join(missing)}, which running a verifier in "
                               "it needs")
        if self.timeout_sec > (limit := inside.max_timeout_s(deployed)):
            raise RuntimeError(f"timeout_sec {self.timeout_sec} is above the {limit} s env '{self.env_id}' lets a "
                               "command run")
        return _DriverTarget(deployed, self.timeout_sec)

    async def _run_in_computer(self, target: _DriverTarget,
                               command: str) -> tuple[int, str, str, dict[str, Any], Optional[RewardFile]]:
        """Run the setup commands and the command in the computer as its session user; the command's exit code, stdout
        and stderr, each cut at the driver's output cap, the result files, and the reward file ``reward_paths``
        finds."""
        for i, setup_cmd in enumerate(self.setup_commands, 1):
            self._log_setup(i, setup_cmd)
            exit_code, _, stderr = await target.run("bash", "-c", setup_cmd)
            if exit_code != 0:
                raise RuntimeError(f"Verifier '{self.verifier_id}' setup command {i} exited {exit_code}: "
                                   f"{stderr[-_ERROR_TAIL_CHARS:]}")
        if cleared := self.cleared_paths:
            exit_code, _, stderr = await target.run("rm", "-f", "--", *cleared)
            if exit_code != 0:
                files = f"file {cleared[0]!r}" if len(cleared) == 1 else f"files {' and '.join(map(repr, cleared))}"
                raise RuntimeError(f"Verifier '{self.verifier_id}' couldn't clear the reward {files} before the tests, "
                                   f"so one left there would be graded: {stderr.strip()}")
        logger.info(f"[{self.verifier_id}] running verifier (timeout={self.timeout_sec}s) in env '{self.env_id}': "
                    f"{command[:160]}")
        exit_code, stdout, stderr = await target.run("bash", "-c", command)

        async def read_if_there(path: str) -> Optional[str]:
            exit_code, _, stderr = await target.run("sh", "-c", REGULAR_FILE_IF_THERE, "check", path)
            if exit_code == NOTHING_THERE:
                return None
            if exit_code != 0:
                raise RuntimeError(f"couldn't read {path!r} (exit {exit_code}): {stderr.strip()[-_ERROR_TAIL_CHARS:]}")
            return await target.read_file(path)

        return (exit_code, stdout, stderr, await self._extracted(target.read_file),
                await self._reward_file(read_if_there))

    def _log_setup(self, i: int, setup_cmd: str) -> None:
        logger.info(f"[{self.verifier_id}] setup [{i}/{len(self.setup_commands)}]: {setup_cmd.splitlines()[0][:140]}")

    async def _extracted(self, read: Callable[[str], Awaitable[str]]) -> dict[str, Any]:
        """Each result file as ``read`` reads it, parsed when it's JSON; None for one that couldn't be read."""
        extracted_files: dict[str, Any] = {}
        for result_path in self.result_paths:
            try:
                extracted_files[result_path] = _parsed(await read(result_path))
            except Exception as e:
                logger.warning(f"[{self.verifier_id}] failed to extract {result_path}: {e}")
                extracted_files[result_path] = None
        return extracted_files

    async def _reward_file(self, read: Callable[[str], Awaitable[Optional[str]]]) -> Optional[RewardFile]:
        """The first of ``reward_paths`` there, as ``read`` reads it, None for a path with nothing at it; one there that
        couldn't be read stops the search, since a later file can't stand in for it. None without ``reward_paths``."""
        if self.reward_paths is None:
            return None
        for path in self.reward_paths:
            try:
                text = await read(path)
            except Exception as e:
                logger.warning(f"[{self.verifier_id}] failed to read the reward file {path}: {e}")
                return RewardFile(path, unreadable=str(e))
            if text is not None:
                return RewardFile(path, text)
        return RewardFile()

    @staticmethod
    def _parse_reward(raw: Any) -> Optional[float]:
        """Coerce an extracted reward file's content to a float in [0, 1], or None.

        ``raw`` is whatever ``extracted_files`` holds — a JSON-parsed number
        (``0``/``1``/``0.5``) or a raw string (``"0\\n"``). Returns None when the
        value is missing or non-numeric so the caller can record a hard 0.
        """
        if raw is None or isinstance(raw, bool):
            return None
        try:
            value = float(str(raw).strip())
        except (TypeError, ValueError):
            return None
        return max(0.0, min(1.0, value))

    @staticmethod
    def _upload_text_artifact(text: str, artifact_id: str, description: str, object_url: str):
        from agent_env.artifact.artifacts.file import FileArtifact

        with tempfile.NamedTemporaryFile(mode="w", suffix=".txt", delete=False) as tmp:
            tmp.write(text)
            tmp_path = tmp.name
        try:
            return FileArtifact.put_at(
                id=artifact_id,
                description=description,
                file_path=tmp_path,
                object_url=object_url,
            )
        finally:
            try:
                os.unlink(tmp_path)
            except OSError:
                pass

    async def _extract_file(self, sandbox, path_in_container: str, *, if_there: bool = False) -> Optional[str]:
        """A result file's text, read in the container as root: a link, or anything but a regular file, is refused, so
        one the agent left there can't point the read at a file outside the container. ``if_there``: None when nothing
        is at the path."""
        exit_code, stdout, stderr = await sandbox.exec_with_output(
            "sudo", "docker", "exec", "-u", "0", "-w", "/", sandbox.scoped_name(self.container_name),
            "sh", "-c", READ_FILE_IF_THERE if if_there else READ_REGULAR_FILE, "read", path_in_container)
        if if_there and exit_code == NOTHING_THERE:
            return None
        if exit_code != 0:
            raise RuntimeError(f"couldn't read {path_in_container!r} (exit {exit_code}): "
                               f"{stderr.strip()[-_ERROR_TAIL_CHARS:]}")
        return stdout


def _parsed(text: str) -> Any:
    """A result file's content as ``extracted_files`` holds it: parsed when it's JSON, else its text; None for JSON
    nested too deep, or with an integer too long, to parse."""
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        return text
    except (ValueError, RecursionError):
        return None


def _harbor_rewards(path: str, text: str, scrub: Callable[[Any], Any]) -> tuple[dict[str, float], Optional[str]]:
    """The rewards reward file ``path`` holds by Harbor's rules, by key, or why it holds none: a ``.json`` file holds a
    number, kept as ``reward``, or a map of numbers, any other file one number as text; every value finite."""
    quoted = _quoted(text, scrub)
    if not text.strip():
        return {}, f"reward file {path!r} is empty"
    if path.endswith(".json"):
        try:
            parsed = json.loads(text)
        except json.JSONDecodeError:
            return {}, f"reward file {path!r} isn't JSON: {quoted}"
        except (ValueError, RecursionError):
            return {}, f"reward file {path!r} holds JSON nested too deep or a number too long to read: {quoted}"
        rewards = parsed if isinstance(parsed, dict) else {"reward": parsed}
        if not rewards:
            return {}, f"reward file {path!r} holds no rewards: {quoted}"
    else:
        try:
            rewards = {"reward": float(text)}
        except ValueError:
            return {}, f"reward file {path!r} isn't a number: {quoted}"
    numbers = {}
    for key, value in rewards.items():
        if not isinstance(value, (int, float)) or isinstance(value, bool):
            return {}, f"reward file {path!r} holds {key} = {_quoted(value, scrub)}, which isn't a number"
        try:
            number = float(value)
        except OverflowError:
            number = math.inf
        if not math.isfinite(number):
            return {}, f"reward file {path!r} holds {key} = {_quoted(value, scrub)}, which isn't finite"
        numbers[key] = number
    return numbers, None


def _hidden_tests_ok(value: Any) -> bool:
    """Whether ``value`` is a ``hidden_tests`` a run can load: an artifact id, its version or none, and an absolute
    path."""
    if not isinstance(value, dict) or not value.keys() <= {"id", "version", "path"}:
        return False
    version, path = value.get("version"), value.get("path")
    return (isinstance(value.get("id"), str) and bool(value["id"]) and isinstance(path, str) and posixpath.isabs(path)
            and (version is None or (isinstance(version, int) and not isinstance(version, bool) and version >= 1)))


def _quoted(value: Any, scrub: Callable[[Any], Any]) -> str:
    """``value`` as a reason quotes it, cut at ``_QUOTED_CHARS``: scrubbed first, so the quote neither escapes a
    value out of the form the run scrubs nor cuts one short."""
    text = repr(scrub(value))
    return text if len(text) <= _QUOTED_CHARS else f"{text[:_QUOTED_CHARS]}… ({len(text)} characters)"
