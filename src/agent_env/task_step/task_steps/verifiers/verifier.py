"""The base every verifier step subclasses. A verifier implements ``verify``; the base scores what it returns and writes
the step's named grade to ``context.metadata["grades"][<step id>]``, beside the ``verifications`` entries today's
readers take."""

from __future__ import annotations

import functools
import hashlib
import json
import logging
import uuid
from abc import abstractmethod
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, ClassVar, Iterable, Mapping, Optional, TypedDict

from agent_env.config import get_config
from agent_env.plugins import distribution_version
from agent_env.task_step.context import ATTEMPT_EPOCH, TaskStepContext
from agent_env.task_step.task_step import RetryConfig, StepRole, TaskStep, TaskStepDependency
from agent_env.task_step.task_steps.verifiers.scoring import ScoreAggregator, aggregate_score
from agent_env.task_step.thread_work import finish_on_thread
from agent_env.utils.canonical import canonical_json

logger = logging.getLogger(__name__)

GRADES_KEY = "grades"
VERIFICATIONS_KEY = "verifications"
# The version of the rules the base applies to every verifier's rows and pass rule; a change that can move a grade
# bumps it, and every grade records it in its verifier_settings.
SCORING_RULES = 1
# Keys a verifier's settings may hold that record how its grading went, not what it graded with: the host its judge's
# calls reached, the trajectory source of each turn it read and the formats those were, and which settings a run's
# overrides changed, whose values the settings hold too. A comparison of two runs' settings reads these apart
# (``agent_env.task.drift``).
JUDGE_ENDPOINT_HOST_SETTING = "judge_endpoint_host"
TRAJECTORY_SOURCES_SETTING = "trajectory_sources"
TRAJECTORY_FORMATS_READ_SETTING = "trajectory_formats_read"
OVERRIDDEN_SETTING = "overridden"
GRADING_EVIDENCE_SETTINGS = frozenset({JUDGE_ENDPOINT_HOST_SETTING, TRAJECTORY_SOURCES_SETTING,
                                       TRAJECTORY_FORMATS_READ_SETTING, OVERRIDDEN_SETTING})
# Settings that say where a verifier's judge runs, as a run's sandbox overrides do, not what it grades with.
JUDGE_SANDBOX_TYPE_SETTING = "judge_sandbox_type"
PLACEMENT_SETTINGS = frozenset({JUDGE_SANDBOX_TYPE_SETTING})
DEFAULT_MIN_PASSING_SCORE = 1.0
OUTPUT_INLINE_BYTES = 16 * 1024
SETTING_INLINE_BYTES = 1024
# A failed grade's reason is an exception's text, which can carry pages of logs (a judge's container output).
REASONING_CHARS = 2000
# The step's fields left out of its verifier_settings: those that name or schedule it rather than say how it grades, and
# min_passing_score, which the grade holds itself.
_NOT_SETTINGS = ("id", "type", "version", "depends_on", "fail_task_on_error", "retry_config", "verifier_id",
                 "min_passing_score")


class VerifierStatus(str, Enum):
    GRADED = "graded"
    SKIPPED = "skipped"
    FAILED = "failed"


class _GradeFields(TypedDict):
    name: str
    score: Optional[float]
    min_passing_score: float
    passed: bool
    verifier_status: str
    verifier_error_reasoning: Optional[str]
    verifier_skip_reasoning: Optional[str]
    verifier_output: Any
    verifier_criteria: list[dict[str, Any]]
    verifier_type: str
    verifier_version: Optional[str]
    verifier_settings: dict[str, Any]
    attempt_epoch: Optional[int]


class Grade(_GradeFields, total=False):
    """A verifier step's named grade, as ``context.metadata["grades"][<step id>]`` holds it. ``verifier_status`` is a
    ``VerifierStatus`` value, and ``score`` is None unless it is ``graded``; each ``verifier_criteria`` row has ``id``,
    ``score``, ``passed``, ``weight`` and ``skipped``, besides any other keys the verifier gave it. ``attempt_epoch``
    is the attempt epoch the step ran under (``ATTEMPT_EPOCH``), None outside ``Task.run``, so a reader can tell a grade
    an attempt wrote from one its resume restored. The two ``verifier_output`` fields here are written only for a large
    output; ``judge_calls``, a judge's record of each model call it made, only by a judge (``grade_fields``)."""

    verifier_output_ref: dict[str, Any]
    verifier_output_offload_error: str
    judge_calls: list[dict[str, Any]]


@dataclass
class Verification:
    """What one run of a verifier found.

    ``criteria``: a row per check, read for ``id``, ``score``, ``result``, ``weight`` and ``skipped``, any other keys
    kept. ``score``: the verifier's own score when it isn't the step's aggregate of the rows, which it then replaces.
    ``output``: anything else worth keeping, such as a judge's justification or a test's log; a dict's keys also join
    the step's legacy ``verifications`` entry, after its ``results`` and ``score``. ``skipped``: why the verifier judged
    nothing. ``raise_after``: an exception the step raises once both are written, for a verdict that also fails its
    step. ``error``: why the verdict it recorded can't be trusted, such as a test command that timed out: the grade is
    failed with it, and the legacy entry is still written, with no score when the verdict has neither rows nor a score,
    so no reader takes it for a 0."""

    criteria: list[dict[str, Any]] = field(default_factory=list)
    score: Optional[float] = None
    output: Any = None
    skipped: Optional[str] = None
    raise_after: Optional[BaseException] = None
    error: Optional[str] = None


class VerifierTaskStep(TaskStep):
    """A step that grades a run. ``execute`` runs ``verify`` and writes the step's grade, and its legacy entry after
    it; an exception from ``verify`` is a failed grade, raised again. Subclasses implement ``verify``, not ``execute``,
    and their ``__init__`` takes and passes on ``verifier_id``, ``score_aggregator`` and ``min_passing_score``, which
    ``_base_from_dict`` reads for them."""

    step_role = StepRole.GRADER
    DEFAULT_SCORE_AGGREGATOR: ClassVar[ScoreAggregator] = ScoreAggregator.ALL_PASS

    def __init__(
        self,
        id: str,
        version: Optional[int],
        depends_on: Optional[list[TaskStepDependency]] = None,
        fail_task_on_error: bool = True,
        retry_config: Optional[RetryConfig | dict] = None,
        *,
        verifier_id: Optional[str] = None,
        score_aggregator: Optional[ScoreAggregator | str] = None,
        min_passing_score: Optional[float] = None,
    ):
        super().__init__(id, version, depends_on=depends_on, fail_task_on_error=fail_task_on_error,
                         retry_config=retry_config)
        self.verifier_id = verifier_id or id
        self.score_aggregator = ScoreAggregator(score_aggregator) if score_aggregator else self.DEFAULT_SCORE_AGGREGATOR
        self.min_passing_score = DEFAULT_MIN_PASSING_SCORE if min_passing_score is None else float(min_passing_score)

    @abstractmethod
    async def verify(self, context: TaskStepContext) -> Verification:
        """Grade the run in ``context``."""

    async def execute(self, context: TaskStepContext) -> TaskStepContext:
        try:
            verification = await self.verify(context)
            await self.settle(context)
            score = self._score(verification)
            status = (VerifierStatus.SKIPPED if verification.skipped is not None
                      else VerifierStatus.FAILED if verification.error is not None else VerifierStatus.GRADED)
            grade = self._grade(context, status, float(score) if status is VerifierStatus.GRADED else None,
                                verification.criteria or [], error=_capped(context.scrub(verification.error)),
                                skip=verification.skipped)
            grade.update(await self._output(context, verification.output))
        except Exception as exc:
            await self.settle(context)
            self._write_grade(context, self._grade(context, VerifierStatus.FAILED, None, [],
                                                   error=_capped(context.scrub(f"{type(exc).__name__}: {exc}"))))
            raise
        self._write_grade(context, grade)
        entry = {"results": verification.criteria, "score": score}
        if verification.skipped is not None:
            entry["skipped"] = verification.skipped
        if isinstance(verification.output, dict):
            entry.update(verification.output)
        context.metadata.setdefault(VERIFICATIONS_KEY, {})[self.verifier_id] = entry
        if verification.raise_after is not None:
            raise verification.raise_after
        return context

    def verifier_settings(self, context: TaskStepContext) -> dict[str, Any]:
        """What this step grades with in ``context``'s run: its own fields and its ``score_aggregator`` whether or not it
        is its default. A subclass adds what the run changes or decides, such as the ``step_params`` it applies or a
        judge's model. Pure, since it is also read at run start; the grade keeps a value over ``SETTING_INLINE_BYTES``
        as its sha256 and size."""
        fields = {k: v for k, v in self.to_dict().items() if k not in _NOT_SETTINGS}
        return {**fields, "score_aggregator": self.score_aggregator.value}

    def grade_fields(self, context: TaskStepContext) -> dict[str, Any]:
        """Fields of the grade beside the base's, written whether the step graded, skipped or failed, so they say what
        a failed run did too, as a judge's ``judge_calls``. None by default."""
        return {}

    async def settle(self, context: TaskStepContext) -> None:
        """Work ``verify`` left running that ``grade_fields`` reports, as a judge's uploads, finished before the grade is
        written, whether the step graded or failed. Nothing by default; it must not raise."""

    def criterion_rows(self) -> Optional[int]:
        """How many criterion rows a run of this verifier grades, when its config alone says, for lint to weigh a
        pooled aggregate's sources; None when only a run can tell, as for a script's or a test run's rows."""
        return None

    def config_problems(self) -> list[str]:
        problems = super().config_problems()
        if not isinstance(self.verifier_id, str):
            problems.append(f"verifier_id must be a string, not {type(self.verifier_id).__name__}")
        if not 0.0 < self.min_passing_score <= 1.0:
            problems.append(f"min_passing_score must be above 0 and at most 1, not {self.min_passing_score}")
        return problems

    def to_dict(self) -> dict[str, Any]:
        base = super().to_dict()
        if self.verifier_id != self.id:
            base["verifier_id"] = self.verifier_id
        if self.score_aggregator is not self.DEFAULT_SCORE_AGGREGATOR:
            base["score_aggregator"] = self.score_aggregator.value
        if self.min_passing_score != DEFAULT_MIN_PASSING_SCORE:
            base["min_passing_score"] = self.min_passing_score
        return base

    @classmethod
    def _base_from_dict(cls, data: dict) -> dict:
        return {
            **super()._base_from_dict(data),
            "verifier_id": data.get("verifier_id"),
            "score_aggregator": data.get("score_aggregator"),
            "min_passing_score": data.get("min_passing_score"),
        }

    def _grade(self, context: TaskStepContext, status: VerifierStatus, score: Optional[float],
               criteria: list[dict[str, Any]], *, error: Optional[str] = None, skip: Optional[str] = None) -> Grade:
        passed = status is VerifierStatus.GRADED and score >= self.min_passing_score
        rows = [_row(i, row) for i, row in enumerate(criteria)] or [{
            "id": self.id, "score": score, "passed": passed, "weight": 1.0, "skipped": status is VerifierStatus.SKIPPED,
        }]
        return Grade(
            name=self.id,
            score=score,
            min_passing_score=self.min_passing_score,
            passed=passed,
            verifier_status=status.value,
            verifier_error_reasoning=error,
            verifier_skip_reasoning=skip,
            verifier_output=None,
            verifier_criteria=rows,
            verifier_type=self.type,
            verifier_version=distribution_version(type(self)),
            verifier_settings=self.recorded_settings(context),
            attempt_epoch=ATTEMPT_EPOCH.get(),
            **self.grade_fields(context),
        )

    def _score(self, verification: Verification) -> Optional[float]:
        if verification.skipped is not None:
            return None
        if verification.score is not None:
            return verification.score
        if verification.error is not None and not verification.criteria:
            return None
        return aggregate_score(verification.criteria or [], self.score_aggregator)

    def recorded_settings(self, context: TaskStepContext) -> dict[str, Any]:
        """``verifier_settings`` as a record keeps them, compacted: the grade, and a run's lock at its start
        (``agent_env.task.run_lock``); a failing one is recorded rather than raised, since a failed grade records
        settings too and must not lose the verifier's own error."""
        try:
            settings = {k: _compact(v) for k, v in self.verifier_settings(context).items()}
        except Exception as exc:
            logger.warning("verifier %s: its settings couldn't be read: %s", self.id, exc)
            return {"scoring_rules": SCORING_RULES, "settings_error": _capped(f"{type(exc).__name__}: {exc}")}
        return {"scoring_rules": SCORING_RULES, **settings}

    async def _output(self, context: TaskStepContext, output: Any) -> dict[str, Any]:
        """``verifier_output`` inline, or, over ``OUTPUT_INLINE_BYTES``, a ``verifier_output_ref`` to its copy in the
        object store, written on a worker thread; inline with ``verifier_output_offload_error`` when that write fails,
        which never fails the step."""
        if output is None:
            return {}
        body = json.dumps(context.scrub(output)).encode()
        if len(body) <= OUTPUT_INLINE_BYTES:
            return {"verifier_output": output}
        try:
            url = await finish_on_thread(functools.partial(_store_output, context.instance_id, self.id, body),
                                         f"Uploading verifier {self.id}'s output")
        except Exception as exc:
            logger.warning("verifier %s: kept its %d-byte output inline, the object store refused it: %s",
                           self.id, len(body), exc)
            return {"verifier_output": output, "verifier_output_offload_error": f"{type(exc).__name__}: {exc}"}
        return {"verifier_output_ref": {"object_url": url, "bytes": len(body),
                                        "sha256": hashlib.sha256(body).hexdigest()}}

    def _write_grade(self, context: TaskStepContext, grade: Grade) -> None:
        context.metadata.setdefault(GRADES_KEY, {})[self.id] = grade
        logger.info("verifier %s: %s, score %s, %s", self.id, grade["verifier_status"], grade["score"],
                    "passed" if grade["passed"] else "not passed")


def _row(index: int, row: dict[str, Any]) -> dict[str, Any]:
    """The grade's copy of a verifier's ``row``: its ``passed`` whether the row passes under scoring rules 1, an
    explicit ``True`` ``result`` (as ALL_PASS and ANY_PASS count it), and each other key's default the one
    ``aggregate_score`` reads the row with."""
    copied = {k: v for k, v in row.items() if k != "result"}
    return {
        **copied,
        "id": row.get("id", str(index)),
        "score": row.get("score", 1.0 if row.get("result") else 0.0),
        "passed": row.get("result") is True,
        "weight": row.get("weight", 1.0),
        "skipped": row.get("skipped", False),
    }


def _capped(text: Optional[str]) -> Optional[str]:
    if text is None or len(text) <= REASONING_CHARS:
        return text
    return f"{text[:REASONING_CHARS]}… ({len(text)} characters)"


def trajectory_formats_read(sources: Iterable[Mapping[str, Any]]) -> list[str]:
    """The distinct formats a judge's ``trajectory_sources`` read its turns as, an ATIF copy's with its adapter's
    version, however many turns it read: a few names, which stay whole where the per-turn list, past
    ``SETTING_INLINE_BYTES``, is kept as its hash."""
    return sorted({f"{source.get('format')}@{source['adapter_version']}" if source.get("adapter_version")
                   else str(source.get("format")) for source in sources})


def _compact(value: Any) -> Any:
    body = canonical_json(value)
    if len(body) <= SETTING_INLINE_BYTES:
        return value
    return {"sha256": hashlib.sha256(body).hexdigest(), "bytes": len(body)}


def _store_output(instance_id: Optional[str], step_id: str, body: bytes) -> str:
    config = get_config()
    key = (f"{config.get_artifact_key_prefix()}verifier-outputs/instance_id={instance_id}/"
           f"{step_id}-{uuid.uuid4().hex}.json")
    return config.get_object_store().put(key, body, content_type="application/json")
