"""Verify agent output against rubric criteria using an LLM judge."""

from __future__ import annotations

import asyncio
import contextlib
import json
import logging
import re
import uuid
from collections.abc import AsyncIterator, Callable, Coroutine, Mapping, Sequence
from dataclasses import dataclass, field, replace
from typing import Any, ClassVar, NamedTuple, Optional, TypeVar

from agentenv_protocol.a2a_agent import Usage

from agent_env.a2a_agent.object_transfer import (
    TrajectoryUpload,
    fetch_trajectory,
    trajectory_mode,
)
from agent_env.a2a_agent.a2a_agent import unwritten_local_agent
from agent_env.a2a_agent.staging import transfer_store
from agent_env.config import get_config
from agent_env.config.errors import ConfigError
from agent_env.config import model_call
from agent_env.config.model import ModelRole, no_key_for, run_api_key, run_endpoint, run_model
from agent_env.config.model_pricing import Cost, ReportedBy
from agent_env.providers.sandbox_providers.local_docker.provider import remove_local_work_dir
from agent_env.providers.sandbox_providers.sandbox import into_container
from agent_env.task_step.context import (
    PromptResponse,
    StepContextError,
    TaskStepContext,
    VerifierNotPassingError,
    context_path_segments,
    credential_key,
    dual_keyed,
)
from agent_env.task_step.task_steps.verifiers.judge_utils.judge_output_format import (
    SCREENSHOT_GROUNDING,
    JudgeOutputFormat,
    JudgeOutputFormatSpec,
    ResultRows,
    evidence_checks_instruction,
    get_judge_output_format_spec,
    per_criterion_grounding,
    trajectory_mistakes_rows_from_evidence,
)
from agent_env.task_step.snapshot_utils.agent_state_capture import (
    store_trajectory,
    trajectory_object_url,
)
from agent_env.entity.refs import EntityRef
from agent_env.entity.scopes import FieldScope
from agent_env.store.base import NotFoundError
from agent_env.store.ids import is_local_id
from agent_env.task_step.task_step import TaskStep, TaskStepDependency
from agent_env.task_step.usage import StepUsage
from agent_env.task_step.task_steps.verifiers.run_context import Run, load_run_context, render_run_context
from agent_env.task_step.task_steps.verifiers.scoring import ScoreAggregator, aggregate_score
from agent_env.task_step.task_steps.verifiers.verifier import (
    JUDGE_ENDPOINT_HOST_SETTING,
    JUDGE_SANDBOX_TYPE_SETTING,
    OVERRIDDEN_SETTING,
    TRAJECTORY_FORMATS_READ_SETTING,
    TRAJECTORY_SOURCES_SETTING,
    VERIFICATIONS_KEY,
    Verification,
    VerifierTaskStep,
    trajectory_formats_read,
)
from agent_env.task_step.task_steps.sandbox_utils.sandbox_utils import (
    agent_error_text,
    fetch_container_logs,
)
from agent_env.task_step.task_steps.load_artifact import LOADED_FILE_UNIVERSES, loads_into
from agent_env.task_step.task_steps.verifiers.judge_utils import judge_samples as judge_samples_rule
from agent_env.task_step.task_steps.verifiers.judge_utils import judge_usage
from agent_env.task_step.task_steps.verifiers.judge_utils.judge_usage import JudgeUsage
from agent_env.task_step.task_steps.verifiers.judge_utils.atif_turns import (
    ATIF,
    AtifDocuments,
    TurnSource,
    atif_turns,
    compact_atif_trajectory,
    transcript_from_atif,
    turns as prompt_turns,
)
from agent_env.task_step.task_steps.verifiers.judge_utils.frame_selection import (
    LabeledFrame,
    Transcript,
    action_log,
    select_frames_per_criterion,
    transcript_from_raw,
)
from agent_env.task_step.task_steps.verifiers.judge_utils.trajectory_filter import (
    CompactionType,
    FrameStrategy,
    ImageFrame,
    TrajectoryFilter,
    TrajectoryText,
    compact_otel_trajectory,
    final_image_frames,
    strip_trajectory_images,
)

logger = logging.getLogger(__name__)
# How a judge sent to a URL other than the configured endpoint is given that URL's key.
_JUDGE_KEY_HOW = "judge_litellm_api_key, or litellm_api_key, in the run's overrides"
# The judge settings a call carries, besides its model.
_JUDGE_SETTINGS = ("effort", "max_thinking_tokens")


# The judge echoes each criterion's id back and results are matched by exact string.
# Models drop or transpose a character when copying a 36-char UUID, and one mismatched
# id discards the whole judge response. Short positional keys (c1..cN) remove that
# transcription surface; the real ids stay the source of truth and are restored on
# the graded rows.
def _to_short_keyed_criteria(criteria: list[dict]) -> tuple[list[dict], dict[str, str]]:
    """Return (criteria re-keyed as c1..cN, {short_id: real_id}). Does not mutate the input.

    Raises ValueError if the criterion ids are not unique non-empty strings — a
    malformed rubric that generated keys would otherwise mask.
    """
    ids = [c.get("id") for c in criteria]
    if not all(isinstance(i, str) and i for i in ids) or len(set(ids)) != len(ids):
        raise ValueError("rubric criteria must have unique, non-empty string ids")
    short_criteria: list[dict] = []
    real_by_short: dict[str, str] = {}
    for index, criterion in enumerate(criteria, start=1):
        short_id = f"c{index}"
        real_by_short[short_id] = criterion.get("id")
        short_criteria.append({**criterion, "id": short_id})
    return short_criteria, real_by_short


def _restore_criterion_ids(results: list[dict], real_by_short: dict[str, str]) -> None:
    """Rewrite each row's short id (c1..cN) back to its real criterion id, in place.

    Rows whose id is not a known short key are left untouched, so this is safe to run
    over default/failure rows or an already-real id.
    """
    for row in results:
        real_id = real_by_short.get(row.get("id"))
        if real_id is not None:
            row["id"] = real_id


_FRAME_LABEL_ID = re.compile(r"\[(c\d+)\]")


def _restore_frame_labels(rows: list[dict], real_by_short: dict[str, str]) -> None:
    """Rewrite the short criterion keys inside cited frame labels ("[c1][c3] action 17") to the real ids, in place."""
    for row in rows:
        frame = row.get("frame")
        if isinstance(frame, str) and frame:
            row["frame"] = _FRAME_LABEL_ID.sub(lambda m: f"[{real_by_short.get(m.group(1), m.group(1))}]", frame)


# A rubric_evidence_with_mistakes step writes its trajectory-mistakes entry under its own verifier_id plus this
# suffix (``trajectory_mistakes_key``).
TRAJECTORY_MISTAKES_SUFFIX = "-trajectory-mistakes"


def trajectory_mistakes_key(verifier_id: str) -> str:
    """The ``verifications`` key a ``rubric_evidence_with_mistakes`` step writes its second (trajectory_mistakes-
    shaped) entry under: the step's own ``verifier_id`` + ``TRAJECTORY_MISTAKES_SUFFIX``. A reader that knows
    the verifier id rebuilds the key from it; the entry also carries ``source_verifier_id``."""
    return f"{verifier_id}{TRAJECTORY_MISTAKES_SUFFIX}"


# A graded batch is a bulk verdict when this many of its rows share one justification (at least
# _BULK_MIN_SHARED of them), or when this share of justifications is shorter than _BULK_SHORT_CHARS.
_BULK_SHARED_FRACTION = 0.25
_BULK_MIN_SHARED = 5
_BULK_SHORT_FRACTION = 0.5
_BULK_SHORT_CHARS = 20
# How much of a shared justification the stored discrepancy keeps, and how much the warning logs.
_BULK_STORED_EXCERPT_CHARS = 200
_BULK_LOGGED_EXCERPT_CHARS = 80


def _bulk_verdicts(rows: list[dict]) -> Optional[dict]:
    """What makes ``rows`` look scripted rather than graded one by one, or None. A judge facing many
    criteria tends to grep for a few keywords and assign the rest a default with a stock justification."""
    if not rows:
        return None
    justifications = [str(r.get("justification") or "").strip() for r in rows]
    counts: dict[str, int] = {}
    for j in justifications:
        key = j.lower().rstrip(".!")
        counts[key] = counts.get(key, 0) + 1
    shared_text, shared = max(counts.items(), key=lambda kv: kv[1])
    short = sum(1 for j in justifications if len(j) < _BULK_SHORT_CHARS)
    too_shared = shared >= max(_BULK_MIN_SHARED, _BULK_SHARED_FRACTION * len(rows))
    too_short = short >= _BULK_SHORT_FRACTION * len(rows)
    if not (too_shared or too_short):
        return None
    return {
        "kind": "bulk_verdicts",
        "rows": len(rows),
        "shared_justification": shared_text[:_BULK_STORED_EXCERPT_CHARS],
        "shared_count": shared,
        "short_count": short,
    }


def _bulk_verdicts_correction(eval_prompt: str, bulk: dict) -> str:
    problems = []
    if bulk["shared_count"] >= max(_BULK_MIN_SHARED, _BULK_SHARED_FRACTION * bulk["rows"]):
        problems.append(
            f"{bulk['shared_count']} of {bulk['rows']} criteria got the same justification "
            f"({bulk['shared_justification']!r})")
    if bulk["short_count"] >= _BULK_SHORT_FRACTION * bulk["rows"]:
        problems.append(
            f"{bulk['short_count']} of {bulk['rows']} justifications are under {_BULK_SHORT_CHARS} characters")
    return (
        f"{eval_prompt}\n\n## Correction Required\n\nYour previous answer was a bulk verdict, not a grade: "
        f"{'; '.join(problems)}. Grade every criterion again on its own. Check the evidence for it, and write "
        "a justification that names what it rests on: the record (tool and id), the file, or the trajectory "
        "turn. Do not assign verdicts with a script, a loop or a default for the criteria you did not check."
    )
CONTEXT_FACT_MAX_CHARS = 600                    # longer rendered values are cut and end in "…"
CONTEXT_FACT_NOT_AVAILABLE = "(not available)"  # rendered for a path that does not resolve or that a judge isn't shown
# Top-level metadata a judge isn't shown: the run's raw input, into which a runner may write the decrypted model key.
_WITHHELD_METADATA = frozenset({"user_overrides"})
_MISSING = object()


def _withheld_segment(segments: list[str]) -> Optional[str]:
    """The first segment of a path into metadata that a judge isn't shown, or None."""
    if segments and segments[0] in _WITHHELD_METADATA:
        return segments[0]
    return next((segment for segment in segments if credential_key(segment)), None)


def _lookup(metadata: dict, segments: list[str]) -> object:
    node = metadata
    for segment in segments:
        if isinstance(node, dict):
            if segment not in node:
                return _MISSING
            node = node[segment]
        elif isinstance(node, list) and segment.isascii() and segment.isdigit() and int(segment) < len(node):
            node = node[int(segment)]
        else:
            return _MISSING
    return node


def _without_credentials(value: object, dropped: set[str]) -> object:
    """``value`` without the entries ``credential_key`` names, at any depth; their names go into ``dropped``."""
    if isinstance(value, dict):
        kept = {}
        for key, item in value.items():
            if credential_key(key):
                dropped.add(str(key))
            else:
                kept[key] = _without_credentials(item, dropped)
        return kept
    if isinstance(value, list):
        return [_without_credentials(item, dropped) for item in value]
    return value


def _render_fact(value: object) -> str:
    """Compact JSON with sorted keys; stored key order when the keys cannot be sorted; ``str`` when not JSON."""
    try:
        return json.dumps(value, ensure_ascii=False, sort_keys=True, default=str)
    except (TypeError, ValueError):
        pass
    try:
        return json.dumps(value, ensure_ascii=False, default=str)
    except (TypeError, ValueError):
        return str(value)


def resolve_context_facts(facts: dict[str, str], metadata: dict) -> list[tuple[str, str]]:
    """Resolve ``{label: dotted path}`` against ``metadata`` into ``[(label, rendered value)]``, in order.
    A path walks dicts by key and lists by ASCII index; one that does not resolve renders as
    ``CONTEXT_FACT_NOT_AVAILABLE`` so the judge sees the fact was requested. A judge sees no credential: a path through
    one (``credential_key``, or the run's ``user_overrides``) renders as ``CONTEXT_FACT_NOT_AVAILABLE`` and a value
    holding one renders without it, each with a warning. Never raises.
    A bundle rewrites an id a path names to the one it gives that entity (``TaskStep.context_paths``)."""
    rendered: list[tuple[str, str]] = []
    for label, path in facts.items():
        segments = context_path_segments(path)
        withheld = _withheld_segment(segments) if segments is not None else None
        if withheld:
            logger.warning("context_facts_for_judge %r: %s goes through %s, which a judge isn't shown; it renders %s",
                           label, path, withheld, CONTEXT_FACT_NOT_AVAILABLE)
        value = _MISSING if segments is None or withheld else _lookup(metadata, segments)
        if value is _MISSING:
            text = CONTEXT_FACT_NOT_AVAILABLE
        else:
            dropped: set[str] = set()
            text = _render_fact(_without_credentials(value, dropped))
            if dropped:
                logger.warning("context_facts_for_judge %r: %s holds %s, which a judge isn't shown; it renders without "
                               "them", label, path, ", ".join(sorted(dropped)))
            if len(text) > CONTEXT_FACT_MAX_CHARS:
                text = text[:CONTEXT_FACT_MAX_CHARS] + "…"
        rendered.append((label, text))
    return rendered


# What of the run beyond its trajectory `run_context_for_judge` may show the judge.
RUN_CONTEXT_PARTS = ("conversation", "trigger_log")


def _validated_run_context_parts(parts: Optional[list[str]]) -> Optional[list[str]]:
    if parts is None:
        return None
    if not isinstance(parts, list) or not parts or any(p not in RUN_CONTEXT_PARTS for p in parts):
        raise ValueError(f"run_context_for_judge must be a non-empty list of {list(RUN_CONTEXT_PARTS)}, got {parts!r}")
    return list(dict.fromkeys(parts))


# Only fall back from structured output when the error clearly says the response
# format itself is unsupported. Image/provider/transient failures should retry as-is.
_SCHEMA_TERMS = (
    "response_format",
    "response format",
    "json_schema",
    "json schema",
    "response schema",
    "structured output",
)
_UNSUPPORTED_TERMS = (
    "not supported",
    "unsupported",
    "not allowed",
    "does not support",
    "cannot be used",
    "incompatible",
)


def _looks_like_response_format_error(exc: Exception) -> bool:
    msg = str(exc).lower()
    return any(s in msg for s in _SCHEMA_TERMS) and any(u in msg for u in _UNSUPPORTED_TERMS)


def _caches_prompts(model: str) -> bool:
    """Whether a judge call to ``model`` marks its shared prefix for the prompt cache: Claude models, by any route."""
    return "claude" in model.lower()


def _direct_settings(route: model_call.ModelRoute, run: Mapping[str, Any]
                     ) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    """The LiteLLM params a direct judge call carries for the run's effort and thinking budget, where the route takes
    them (``model_call.takes``), over the config's ``[model.params]``; the settings the request then sends, read from
    the two merged, with any ``temperature`` and ``seed``; and the run's settings the route doesn't take, left out."""
    params: dict[str, Any] = {}
    not_sent: dict[str, Any] = {}
    for setting, param, value in (("effort", "reasoning_effort", run["effort"]),
                                  ("max_thinking_tokens", "thinking", run["max_thinking_tokens"])):
        if value is None:
            continue
        if not model_call.takes(route, param):
            not_sent[setting] = value
            continue
        params[param] = value if param == "reasoning_effort" else {"type": "enabled", "budget_tokens": value}
    if not_sent:
        logger.warning("%s takes no %s; the judge grades without them", route.model, sorted(not_sent))
    request = model_call.sent_params(route, params)
    thinking = request.get("thinking")
    sent = {"effort": request.get("reasoning_effort"),
            "max_thinking_tokens": thinking.get("budget_tokens") if isinstance(thinking, Mapping) else None,
            **{key: request[key] for key in ("temperature", "seed") if key in request}}
    return params, {key: value for key, value in sent.items() if value is not None}, not_sent


def _record_failed_call(judge: JudgeUsage, exc: BaseException, *, model: str, endpoint_host: Optional[str],
                        sent: Optional[Mapping[str, Any]]) -> None:
    """A direct judge request that got no answer, in the run's record with what it was sent: cut off by a time limit
    (maybe billed, so a call of unknown usage in the step's usage too), or refused, costing nothing."""
    if model_call.cut_off(exc):
        judge.cut_off_call(ModelRole.JUDGE, model=model, endpoint_host=endpoint_host, reported_by=ReportedBy.PROVIDER,
                           sent=sent)
    else:
        judge.refused_call(model=model, endpoint_host=endpoint_host, error=f"{type(exc).__name__}: {exc}", sent=sent)


def _trajectory_sources(prompt_response: PromptResponse) -> list[dict[str, Any]]:
    """Each turn of ``prompt_response`` the judge reads, by its stored label: the turn, its format, and an ATIF copy's
    adapter version."""
    sources = []
    for turn, record in enumerate(prompt_response.target_agent_per_turn_trajectories or [], 1):
        record = record or {}
        fmt = record.get("format")
        atif = (record.get("atif") or {}) if fmt == ATIF else None
        sources.append({"turn": turn, "format": fmt,
                        **({"adapter_version": atif.get("adapter_version")} if atif is not None else {})})
    return sources


def _image_url_block(frame: ImageFrame) -> dict:
    """Adapt a neutral trajectory image to LiteLLM's image block shape."""
    return {
        "type": "image_url",
        "image_url": {"url": f"data:{frame.media_type};base64,{frame.data}"},
    }


def validated_context_prompt_ids(value: Any, prompt_id: str) -> Optional[list[str]]:
    """``context_prompt_ids`` as a step holds it: None, or a non-empty list of distinct non-empty prompt ids that leaves
    out the graded ``prompt_id``."""
    if value is None:
        return None
    if not isinstance(value, list) or not value or not all(isinstance(i, str) and i for i in value):
        raise ValueError(f"context_prompt_ids must be a non-empty list of non-empty prompt ids, got {value!r}")
    if duplicates := sorted({i for i in value if value.count(i) > 1}):
        raise ValueError(f"context_prompt_ids lists {duplicates} more than once")
    if prompt_id in value:
        raise ValueError(f"context_prompt_ids lists the graded prompt {prompt_id!r}: it is staged already")
    return list(value)


def context_prompt_responses(context: TaskStepContext, prompt_response: PromptResponse,
                             prompt_ids: list[str]) -> list[PromptResponse]:
    """The responses of ``prompt_ids``, in the order listed, each of a prompt that ran before ``prompt_response`` (found
    by identity, else by its prompt_id) and stored a trajectory; any agent's. Raises naming every id that is missing
    from the run, ran at or after the graded prompt, or stored no trajectory: one is never skipped, and later work
    never reaches the judge."""
    responses = context.prompt_responses
    graded = next((i for i, pr in enumerate(responses) if pr is prompt_response), None)
    if graded is None:
        graded = next((i for i, pr in enumerate(responses) if pr.prompt_id == prompt_response.prompt_id), len(responses))
    index = {}
    for i, pr in enumerate(responses):
        index.setdefault(pr.prompt_id, i)
    missing = [i for i in prompt_ids if i not in index]
    later = [i for i in prompt_ids if i in index and index[i] >= graded]
    untraced = [i for i in prompt_ids if i in index and index[i] < graded
                and not responses[index[i]].distinct_trajectory_object_urls()]
    problems = [f"{label}: {ids}" for label, ids in (("not in this run", missing),
                                                      (f"not run before {prompt_response.prompt_id!r}", later),
                                                      ("stored no trajectory", untraced)) if ids]
    if problems:
        raise RuntimeError("context_prompt_ids can't be staged for the judge, " + "; ".join(problems))
    return [responses[index[i]] for i in prompt_ids]


def _messages_sent(response: PromptResponse) -> str:
    """What ``response``'s prompt sent its agent, turn by turn: the prompt text, then each later turn's text parts (a
    None entry is the prompt text again). A compacted turn file keeps the agent's steps but not these messages."""
    sent = response.source_agent_per_turn_prompt_parts or [None]
    blocks = []
    for turn, parts in enumerate(sent, 1):
        text = (response.prompt_text or "") if parts is None else "\n".join(
            part.get("text") or "" for part in parts if isinstance(part, dict) and part.get("kind") == "text")
        blocks.append(f"## Turn {turn}\n\n{text}")
    return f"# Messages sent to the agent in prompt {response.prompt_id}\n\n" + "\n\n".join(blocks) + "\n"


@dataclass
class _JudgeAgent:
    """An agent judge the run grades with: where it's reached, its card and record, the container its files go in, the
    deployment this step made of it (None for the task's own agent), and what was staged in its sandbox."""

    a2a_url: Optional[str]
    sandbox_id: Optional[str]
    sandbox_type: Optional[str]
    card: dict
    agent: Any
    container: Optional[str]
    deployed: Any = None
    staged: Optional[StagedTrajectory] = None
    atif_note: str = ""
    context_note: str = ""


@dataclass
class _CompactedTrajectory:
    """Every representation the filter produced; the caller picks what its judge consumes."""

    container_object_url: Optional[str] = None       # trajectory file (loaded into an agent-judge container)
    tool_result_files: list[tuple[str, str]] = field(default_factory=list)
    inline_text: Optional[str] = None            # pre-rendered text (screenshot); None for DEFAULT (read lazily)
    image_blocks: list[dict] = field(default_factory=list)  # frame images (screenshot); a label text block before each per-criterion
    compact_object_url: Optional[str] = None         # compacted URI, if produced; recorded on the result only
    per_criterion: bool = False                  # labelled per-criterion frames were attached (False when that selection found none)

    @classmethod
    def empty(cls) -> "_CompactedTrajectory":
        return cls()

    @classmethod
    def for_default(
        cls, container_object_url: Optional[str], tool_result_files: list[tuple[str, str]],
        compact_object_url: Optional[str] = None,
    ) -> "_CompactedTrajectory":
        return cls(container_object_url=container_object_url, tool_result_files=tool_result_files,
                   compact_object_url=compact_object_url)

    @classmethod
    def for_screenshot(
        cls, inline_text: Optional[str], image_blocks: list[dict],
        container_object_url: Optional[str] = None, per_criterion: bool = False,
    ) -> "_CompactedTrajectory":
        # container_object_url = raw file, kept so an agent judge (no inline frames) can still load it.
        return cls(inline_text=inline_text, image_blocks=image_blocks or [], container_object_url=container_object_url,
                   per_criterion=per_criterion)


@dataclass(frozen=True)
class StagedTrajectory:
    """A run a subclass staged in the agent judge's sandbox itself (``stage_trajectory``): the path the judge prompt
    names as the trajectory, a note added to every judge prompt on how to read it, and what the verification entry
    keeps of the staging (``trajectory_staging``)."""

    path: str
    prompt_note: str
    record: dict = field(default_factory=dict)


@dataclass
class RubricsVerdict(Verification):
    """A rubrics verdict, and for rubric_evidence_with_mistakes the trajectory_mistakes-shaped entry ``verify`` writes
    under ``trajectory_mistakes_key`` beside it."""

    mistakes_entry: Optional[dict] = None


class JudgeTimeoutError(TimeoutError):
    """An agent judge ran out of ``judge_timeout_seconds``; ``trajectory_object_url`` is what it had done by then, when
    its trajectory could be fetched."""

    def __init__(self, message: str, trajectory_object_url: Optional[str]):
        super().__init__(message)
        self.trajectory_object_url = trajectory_object_url


class JudgeSettingRefused(RuntimeError):
    """A direct judge's model refused a value of one of its settings, as GPT-5 refuses ``reasoning_effort="xhigh"``:
    raised at once, not retried, so the grade fails with the refusal."""


# With timeout retries on, the judge is allowed this much longer than the poll waits, so it never stops itself first:
# the poll's deadline (which cancels the task) is the one sign that it ran out of time, whatever the harness names its
# own timeout. More than a poll interval plus a request; the judge's own limit stays behind it as a backstop.
_JUDGE_TIMEOUT_MARGIN_SECONDS = 60


async def _terminate_auto_deployed_judge(judge: Any) -> None:
    """Terminate the judge sandbox a verifier deployed itself and, on this machine, remove its work folder, as a run's
    teardown does for the sandboxes it records, which this one isn't; None (it used a task's agent) has nothing to
    release."""
    if judge is None:
        return
    from agent_env.providers.sandbox_providers.sandbox_provider import build_sandbox_provider, get_agent_sandbox_provider
    try:
        provider = build_sandbox_provider(judge.sandbox_type) if judge.sandbox_type else get_agent_sandbox_provider()
        sandbox = await provider.get_sandbox(judge.sandbox_id)
        await sandbox.terminate()
        logger.info(f"Terminated auto-deployed judge sandbox {judge.sandbox_id}")
    except Exception as e:
        logger.warning(f"Failed to terminate auto-deployed judge sandbox: {e}")
        return
    if sandbox.ON_THIS_MACHINE:
        try:
            await asyncio.to_thread(remove_local_work_dir, judge.sandbox_id)
        except OSError as e:
            logger.warning(f"Judge sandbox {judge.sandbox_id}'s work folder was not removed: {e}")


_T = TypeVar("_T")


class _JudgeOutcome(NamedTuple):
    """What grading a batch gave, as ``_run_judge_with_output_retries`` returns it: its rows, the output retries it
    took, the discrepancies they corrected and the judge's trajectory; for a sampled batch, its samples merged."""

    rows: list[dict]
    retries: int
    discrepancies: list[dict]
    trajectory_url: Optional[str]


async def _side_by_side(calls: Sequence[Coroutine[Any, Any, _T]]) -> list[_T]:
    """Each of ``calls`` run at once, their results in order. The first to fail is raised as itself, as a lone call
    would raise it, and the rest are cancelled."""
    try:
        async with asyncio.TaskGroup() as group:
            tasks = [group.create_task(call) for call in calls]
    except ExceptionGroup as failed:
        raise failed.exceptions[0] from failed
    return [task.result() for task in tasks]


def _merged_samples(outcomes: Sequence[_JudgeOutcome]) -> _JudgeOutcome:
    """A batch's samples as one outcome: each criterion's median row (``judge_samples.median_rows``), every sample's
    retries, each discrepancy named by its sample, and the first trajectory a sample left."""
    return _JudgeOutcome(judge_samples_rule.median_rows([o.rows for o in outcomes]), sum(o.retries for o in outcomes),
                         [{**d, "sample": n} for n, o in enumerate(outcomes, 1) for d in o.discrepancies],
                         next((o.trajectory_url for o in outcomes if o.trajectory_url), None))


@contextlib.asynccontextmanager
async def _judge_agents(make: Callable[[], Coroutine[Any, Any, _JudgeAgent]], count: int
                        ) -> AsyncIterator[list[_JudgeAgent]]:
    """``count`` agent judges from ``make``, none for a direct judge, each one this step deployed terminated on the way
    out. One is made in the caller's task, as before sampling; several are made at once, and when one can't be, those
    that were are terminated and its error is raised as itself."""
    if count <= 1:
        judges = [await make()] if count else []
    else:
        made: list[asyncio.Task] = []
        try:
            async with asyncio.TaskGroup() as group:
                made = [group.create_task(make()) for _ in range(count)]
        except BaseException as failed:
            await asyncio.gather(*(_terminate_auto_deployed_judge(task.result().deployed) for task in made
                                   if task.done() and not task.cancelled() and task.exception() is None))
            if isinstance(failed, ExceptionGroup):
                raise failed.exceptions[0] from failed
            raise
        judges = [task.result() for task in made]
    try:
        yield judges
    finally:
        await asyncio.gather(*(_terminate_auto_deployed_judge(one.deployed) for one in judges))


def _image_count(blocks: list[dict]) -> int:
    """Images among judge message blocks (per-criterion frames interleave a ``FRAME:`` text block before each)."""
    return sum(1 for b in blocks if b.get("type") == "image_url")


def _labeled_image_blocks(frames: list[LabeledFrame]) -> list[dict]:
    """``FRAME: <label>`` text block, then the image — the judge cites the label in each row's ``frame``."""
    blocks: list[dict] = []
    for f in frames:
        blocks.append({"type": "text", "text": f"FRAME: {f.label}"})
        blocks.append(_image_url_block(f.frame))
    return blocks


def _is_per_criterion(tf: TrajectoryFilter | None) -> bool:
    return (tf is not None and tf.compaction_type == CompactionType.SCREENSHOT
            and tf.frame_strategy == FrameStrategy.PER_CRITERION)



def _validated_turn(turn: Optional[int]) -> Optional[int]:
    if turn is None:
        return None
    if isinstance(turn, bool) or not isinstance(turn, int) or turn < 1:
        raise ValueError(f"grade_up_to_turn must be a positive (1-based) turn number, got {turn!r}")
    return turn


def _validated_batch_option(name: str, value: Optional[int]) -> Optional[int]:
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ValueError(f"{name} must be a positive integer, got {value!r}")
    return value


def _unbatchable_format_message(output_format: JudgeOutputFormat) -> str:
    return f"judge_batch_size does not apply to output_format={output_format.value}."


def _unsamplable_format_message(output_format: JudgeOutputFormat, field: str = "judge_samples") -> str:
    return (f"{field} does not apply to output_format={output_format.value}: only a rubric_binary or "
            "rubric_partial judge's rows have one score each to take the median of.")


def _override_or(overrides: dict, key: str, stored: Optional[int]) -> Optional[int]:
    """The run's override when present (even an invalid one, so validation reports it), else the stored value."""
    return overrides[key] if overrides.get(key) is not None else stored


def _as_of_turn(prompt_response: PromptResponse, turn: Optional[int]) -> PromptResponse:
    """A copy of a multi-turn PromptResponse cut off after ``turn``, or the original when there is
    nothing to cut. The stored response is the conversation's last reply, so a cut copy points the
    judge at the end of the turn's own trajectory instead of leaking later turns; the per-turn records are cut with the
    urls, since an atif/1 turn's url is a document its later turns overwrite and only its record's task is the turn's
    own. A failed turn
    ends the conversation, so every turn before the last completed: the stored error is the last
    turn's and is dropped from a cut copy."""
    turn_urls = prompt_response.target_agent_per_turn_trajectory_object_urls or []
    records = prompt_response.target_agent_per_turn_trajectories
    prompt_parts = prompt_response.source_agent_per_turn_prompt_parts
    # Per-turn prompt parts are recorded every turn; per-turn trajectories only when the agent
    # exposes them, so the turn count comes from whichever is longer.
    n_turns = max(len(turn_urls), len(prompt_parts or []))
    if turn is None or turn >= n_turns:
        return prompt_response
    if len(turn_urls) < n_turns or turn_urls[turn - 1] is None:
        raise RuntimeError(
            f"grade_up_to_turn={turn}: the run has {n_turns} turns but no stored trajectory for turn "
            f"{turn}, so the judge would see either later turns or nothing from turn {turn}."
        )
    return replace(
        prompt_response,
        target_agent_per_turn_trajectory_object_urls=turn_urls[:turn],
        target_agent_per_turn_trajectories=records[:turn] if records is not None else None,
        agent_trajectory_object_url=turn_urls[turn - 1],
        source_agent_per_turn_prompt_parts=prompt_parts[:turn] if prompt_parts is not None else None,
        structured_output=None,
        error_type=None,
        error_code=None,
        error_message=None,
        response=(
            f"(Graded as of turn {turn} of {len(turn_urls)}: the agent's reply at this point is the "
            f"final message of turn {turn}'s trajectory.)"
        ),
    )


class RubricsVerifierTaskStep(VerifierTaskStep):
    type: ClassVar[str] = "rubrics_verifier"
    entity_refs = (EntityRef.agent("judge_a2a_agent_id"),)
    context_paths = ("context_facts_for_judge{}",)
    field_scopes = {**TaskStep.field_scopes, **dict.fromkeys(
        ("judge_a2a_agent_id", "default_model", "default_model_api_base", "effort", "max_thinking_tokens",
         "judge_sandbox_type", "judge_batch_size", "judge_batch_concurrency", "judge_samples", "min_judge_agreement"),
        FieldScope.USER)}
    DEFAULT_JUDGE_TIMEOUT_SECONDS: ClassVar[int] = 1000
    DEFAULT_JUDGE_BATCH_CONCURRENCY: ClassVar[int] = 4
    _PER_ROW_EVIDENCE_NOTE: ClassVar[str] = (
        "\n\n## How to grade\n\nGrade each criterion on its own evidence. Do not assign verdicts with a script, "
        "a loop or a default for criteria you did not check. Each justification names what it rests on: the "
        "record (tool and id), the file, or the trajectory turn."
    )
    _BATCH_NOTE: ClassVar[str] = (
        "\n\nThese are criteria {first}–{last} of {total}; other judges grade the rest. Return exactly the "
        "{count} criteria above."
    )
    DEFAULT_MAX_RETRIES: ClassVar[int] = 3
    DEFAULT_POLL_INTERVAL_SECONDS: ClassVar[int] = 10
    RUN_CONTEXT_MESSAGE_MAX_CHARS: ClassVar[int] = 4000  # a longer message is cut and ends in "…"
    RUN_CONTEXT_FIRINGS_MAX: ClassVar[int] = 200  # the most recent trigger firings; the rest are counted
    TRAJECTORY_CONTAINER_PATH: ClassVar[str] = "/tmp/prompt_trajectory.json"
    # Multi-turn agent judge: base for a per-run subdir holding turn_NN.json files.
    TRAJECTORY_CONTAINER_DIR: ClassVar[str] = "/tmp/prompt_trajectory_turns"
    # How many hex characters of a fresh uuid name a run's subdir under a staging base.
    RUN_DIR_ID_CHARS: ClassVar[int] = 12
    # context_prompt_ids: base for a per-run subdir holding one NN_<prompt_id>/turn_NN.json folder per listed prompt.
    CONTEXT_PROMPTS_DIR: ClassVar[str] = "/tmp/context_prompt_trajectories"
    # Each context prompt's folder also holds what it was sent, which a compacted turn file leaves out.
    CONTEXT_PROMPT_MESSAGES_FILE: ClassVar[str] = "messages_sent.md"
    _CONTEXT_PROMPTS_NOTE: ClassVar[str] = (
        "\n\n## Context prompts\n\nThese prompts ran in this run before the one you are grading, and the agent "
        "keeps what it learned there. Their trajectories are staged in your container, in the order listed, each "
        "folder holding one file per turn (turn_01.json, ...):\n{listing}\n\nUse them only to check what the agent "
        "already knew: a fact it states now that one of these trajectories shows it read or was told earlier is not "
        "invented. Grade only the work of the prompt above; what was done in a context prompt earns nothing here."
    )
    _MULTITURN_DIR_NOTE: ClassVar[str] = (
        "\n\nNOTE: This is a multi-turn conversation. The trajectory path above is a "
        "DIRECTORY containing {n} files named turn_01.json, turn_02.json, … — one per "
        "conversation turn, in chronological order. Read every file, in order, to judge the "
        "full conversation; actions the agent took in earlier turns count."
    )
    _ATIF_FILES_NOTE: ClassVar[str] = "\n\nNOTE: The trajectory path above is a DIRECTORY holding {held}. {atif}{media}"
    _CONTEXT_FACTS_LEAD: ClassVar[str] = (
        "These values were measured from the run's record. Rely on them over what the screenshots or "
        "trajectory text appear to show."
    )

    def __init__(
        self,
        id: str,
        version: Optional[int],
        criteria: list[dict],
        prompt_id: str,
        default_model: Optional[str] = None,
        default_model_api_base: Optional[str] = None,
        score_aggregator: Optional[ScoreAggregator] = None,
        verifier_id: Optional[str] = None,
        agent_name: Optional[str] = None,
        trajectory_filter: Optional[TrajectoryFilter] = None,
        max_thinking_tokens: Optional[int] = None,
        effort: Optional[str] = None,
        use_agent_judge: bool = True,
        use_trajectory: bool = True,
        judge_a2a_agent_id: Optional[str] = None,
        judge_sandbox_type: Optional[str] = None,
        judge_timeout_seconds: Optional[int] = None,
        output_format: JudgeOutputFormat | str = JudgeOutputFormat.RUBRIC_BINARY,
        grading_policy_prompt: Optional[str] = None,
        context_facts_for_judge: Optional[dict[str, str]] = None,
        grade_up_to_turn: Optional[int] = None,
        run_context_for_judge: Optional[list[str]] = None,
        judge_batch_size: Optional[int] = None,
        judge_batch_concurrency: Optional[int] = None,
        judge_samples: Optional[int] = None,
        min_judge_agreement: Optional[float] = None,
        judge_timeout_retries: Optional[int] = None,
        judge_max_turns: Optional[int] = None,
        context_prompt_ids: Optional[list[str]] = None,
        depends_on: Optional[list[TaskStepDependency]] = None,
        fail_task_on_error: bool = True,
        fail_task_when_not_passing: bool = False,
        min_passing_score: Optional[float] = None,
    ):
        super().__init__(id, version, depends_on=depends_on, fail_task_on_error=fail_task_on_error,
                         verifier_id=verifier_id or uuid.uuid4().hex, score_aggregator=score_aggregator,
                         min_passing_score=min_passing_score)
        if fail_task_when_not_passing and not fail_task_on_error:
            raise ValueError(
                "fail_task_when_not_passing needs fail_task_on_error: a tolerated failure lets the steps after it "
                "run and score the run."
            )
        # A verdict below min_passing_score fails the step with VerifierNotPassingError once the verdict is recorded.
        self.fail_task_when_not_passing = fail_task_when_not_passing
        # RUN_CONTEXT_PARTS the judge also sees, cut at grade_up_to_turn like the trajectory.
        self.run_context_for_judge = _validated_run_context_parts(run_context_for_judge)
        # Split the criteria into batches of this many, each graded by its own judge call (up to
        # judge_batch_concurrency at once), and retry a batch whose rows read as bulk verdicts.
        self.judge_batch_size = _validated_batch_option("judge_batch_size", judge_batch_size)
        self.judge_batch_concurrency = _validated_batch_option("judge_batch_concurrency", judge_batch_concurrency)
        # Grade each criterion this many times and keep its median, the lower middle score on a tie, every sample's
        # score kept.
        self.judge_samples = judge_samples_rule.validated(judge_samples)
        # The share of samples that must give each criterion's kept verdict, else the grade fails; None is the
        # default, 0.5, which never fails, so the median decides; 1.0 fails any split.
        self.min_judge_agreement = judge_samples_rule.validated_agreement(min_judge_agreement)
        # An agent judge call (a batch's, with batches) that runs out of judge_timeout_seconds is tried again this many
        # times, and the timed-out attempt's trajectory is kept; None keeps the first timeout fatal, as it always was.
        if judge_timeout_retries is not None and (isinstance(judge_timeout_retries, bool)
                                                  or not isinstance(judge_timeout_retries, int)
                                                  or judge_timeout_retries < 0):
            raise ValueError(f"judge_timeout_retries must be a non-negative integer, got {judge_timeout_retries!r}")
        self.judge_timeout_retries = judge_timeout_retries
        # The agent judge's turn cap (its agent config's max_turns); None leaves the judge's own.
        self.judge_max_turns = _validated_batch_option("judge_max_turns", judge_max_turns)
        # Earlier prompts of the run, by id, whose trajectories are staged in the agent judge's container beside this
        # prompt's (``context_prompt_responses``), so it can tell a fact the agent learned earlier from one it invented.
        # Only an agent judge reads files, and only with the trajectory.
        self.context_prompt_ids = validated_context_prompt_ids(context_prompt_ids, prompt_id)
        if self.context_prompt_ids and not (use_agent_judge and use_trajectory):
            raise ValueError("context_prompt_ids stages earlier prompts' trajectories as files for an agent judge, "
                             "so it needs use_agent_judge=True and use_trajectory=True.")
        # Grade a multi-turn run as it stood after this (1-based) turn: the judge sees turns 1..k only,
        # so a per-turn env snapshot can be scored on what the agent had done by then. None grades all.
        self.grade_up_to_turn = _validated_turn(grade_up_to_turn)
        # Task-authored rules the criteria alone do not state, appended as a "## Grading policy" section;
        # with rubric_evidence its findings come back as `checks`.
        self.grading_policy_prompt = grading_policy_prompt
        # {label: dotted path into context.metadata}, resolved at execute time (``resolve_context_facts``)
        # and shown as a "## Context facts" section the judge trusts over the pixels.
        if context_facts_for_judge is not None:
            if not isinstance(context_facts_for_judge, dict) or not all(
                isinstance(label, str) and label and context_path_segments(path) is not None
                for label, path in context_facts_for_judge.items()
            ):
                raise ValueError(
                    "context_facts_for_judge must map non-empty labels to dotted paths of identifiers "
                    "(letters, digits, '_' and '-' per segment, or any id in brackets), e.g. "
                    '{"items in cart": "verifications.cart-check.count"}.'
                )
        self.context_facts_for_judge = context_facts_for_judge
        if isinstance(output_format, str):
            output_format = JudgeOutputFormat(output_format)
        self.output_format = output_format
        self.criteria = criteria
        self.prompt_id = prompt_id
        # The author's model, or None to judge with the run's config when the step runs (``_judge_model``), so a
        # stored task never carries the config of whoever wrote it.
        self.default_model = default_model
        self.default_model_api_base = default_model_api_base
        self.agent_name = agent_name
        if isinstance(trajectory_filter, dict):
            trajectory_filter = TrajectoryFilter.from_dict(trajectory_filter)
        self.trajectory_filter = trajectory_filter
        self.max_thinking_tokens = max_thinking_tokens
        self.effort = effort
        self.use_agent_judge = use_agent_judge
        self.use_trajectory = use_trajectory
        self.judge_a2a_agent_id = judge_a2a_agent_id
        self.judge_sandbox_type = judge_sandbox_type
        self.judge_timeout_seconds = judge_timeout_seconds or self.DEFAULT_JUDGE_TIMEOUT_SECONDS
        if self.default_model_api_base and self.use_agent_judge:
            # Agent judges route through their deployed runtime, so this direct-judge
            # default would otherwise be silently ignored.
            raise ValueError(
                "default_model_api_base only applies to the direct LLM judge "
                "(use_agent_judge=False); it is ignored by the agent judge."
            )
        if self._spec().cites_evidence and not (
            not self.use_agent_judge and self.use_trajectory and _is_per_criterion(self.trajectory_filter)
        ):
            # rubric_evidence / rubric_evidence_with_mistakes: the rows cite labelled per-criterion frames; only
            # the direct judge gets them.
            raise ValueError(
                f"output_format={self.output_format.value} requires the direct LLM judge (use_agent_judge=False) "
                "with use_trajectory=True and a trajectory_filter with compaction_type=screenshot and "
                "frame_strategy=per_criterion."
            )
        if self.judge_batch_size is not None and not self._spec().batchable:
            raise ValueError(_unbatchable_format_message(self.output_format))
        if (self.judge_samples or 1) > 1 and not self._spec().samplable:
            raise ValueError(_unsamplable_format_message(self.output_format))
        if self.min_judge_agreement is not None and not self._spec().samplable:
            raise ValueError(_unsamplable_format_message(self.output_format, "min_judge_agreement"))

    def _spec(self) -> JudgeOutputFormatSpec:
        return get_judge_output_format_spec(self.output_format)

    @property
    def writes_mistakes_entry(self) -> bool:
        """rubric_evidence_with_mistakes: the same judge call also detects trajectory mistakes and a second entry,
        shaped and scored as a standalone trajectory_mistakes step's, is written under
        ``trajectory_mistakes_key(self.verifier_id)`` (see ``_entries``)."""
        return self.output_format is JudgeOutputFormat.RUBRIC_EVIDENCE_WITH_MISTAKES

    def _entry_format_fields(self) -> dict:
        """``format`` on the verification entry — the shape of its rows (``JudgeOutputFormatSpec.stored_format``)
        — plus ``judge_output_format``, the format the judge actually ran, when the two differ."""
        stored = self._spec().stored_format
        if stored is None:
            return {"format": self.output_format.value}
        return {"format": stored, "judge_output_format": self.output_format.value}

    def _mistakes_entry_fields(self) -> dict:
        """``format`` / ``source_verifier_id`` of the second entry written under ``trajectory_mistakes_key``."""
        return {"format": JudgeOutputFormat.TRAJECTORY_MISTAKES.value, "source_verifier_id": self.verifier_id}

    def _skipped(self, row_id: str, message: str) -> RubricsVerdict:
        """A zero score with one row saying why the run was not judged, graded rather than skipped so the score stays
        where readers count it; for rubric_evidence_with_mistakes the second entry says the same."""
        def rows() -> list[dict]:
            return [{"id": row_id, "score": 0, "result": False, "message": message}]
        mistakes = ({**self._mistakes_entry_fields(), "results": rows(), "score": 0}
                    if self.writes_mistakes_entry else None)
        return RubricsVerdict(criteria=rows(), score=0, output=self._entry_format_fields(), mistakes_entry=mistakes)

    def _not_graded(self, reason: str) -> RubricsVerdict:
        """A true skip, no score and no rows: a run that says nothing about the agent, which an aggregate leaves out;
        for rubric_evidence_with_mistakes the second entry is skipped too."""
        mistakes = ({**self._mistakes_entry_fields(), "results": [], "score": None, "skipped": reason}
                    if self.writes_mistakes_entry else None)
        return RubricsVerdict(skipped=reason, output=self._entry_format_fields(), mistakes_entry=mistakes)

    def _not_graded_reason(self, context: TaskStepContext, prompt_response: PromptResponse) -> Optional[str]:
        """Why a run is left ungraded (``_not_graded``: no score, no rows), else None: never here, so a prompt_agent
        turn that failed for an infrastructure reason scores 0 unjudged (a ``prompt_error`` row) as any failed prompt
        does. always_on_agent_verifier leaves ungraded an always_on run that ended on an infrastructure failure."""
        return None

    def _judges_failed_run(self, context: TaskStepContext, prompt_response: PromptResponse) -> bool:
        """Whether a prompt response whose agent failed (an ``error_type`` that isn't ``infra_error``) is judged as it
        stands rather than scored 0 unjudged (a ``prompt_error`` row): never here, since a prompt_agent turn that
        failed left no answer to judge. always_on_agent_verifier judges an always_on run that ended on its agent's own
        failure, as a whole."""
        return False

    def _judges_without_trajectory(self, context: TaskStepContext, prompt_response: PromptResponse) -> bool:
        """Whether a run graded with use_trajectory that stored no trajectory at all is judged all the same, from what
        else it recorded, its ``stage_trajectory`` staging the run and saying which turns have none, rather than
        refused ("No trajectory available"): never here. always_on_agent_verifier judges so an always_on run whose
        every turn failed, which can leave it none (a turn agent-env gave up waiting on stores none)."""
        return False

    def _judge_model(self, context: TaskStepContext) -> str:
        """The model this judge asks for in this run: the run's ``judge_model``, the step's own, then the config's judge
        role and default, and claude-sonnet-5-5 last."""
        overrides = context.metadata.get("user_overrides") or {}
        return get_config().resolve_model(ModelRole.JUDGE, run=run_model(ModelRole.JUDGE, overrides),
                                          step=self.default_model).model

    def criterion_rows(self) -> Optional[int]:
        return len(self.criteria) if isinstance(self.criteria, list) else None

    def to_dict(self) -> dict:
        base = super().to_dict()
        base["verifier_id"] = self.verifier_id
        base["criteria"] = self.criteria
        base["prompt_id"] = self.prompt_id
        base["default_model"] = self.default_model
        base["default_model_api_base"] = self.default_model_api_base
        base["score_aggregator"] = self.score_aggregator.value
        base["agent_name"] = self.agent_name
        base["trajectory_filter"] = self.trajectory_filter.to_dict() if self.trajectory_filter else None
        base["max_thinking_tokens"] = self.max_thinking_tokens
        base["effort"] = self.effort
        base["use_agent_judge"] = self.use_agent_judge
        base["use_trajectory"] = self.use_trajectory
        base["judge_a2a_agent_id"] = self.judge_a2a_agent_id
        base["judge_sandbox_type"] = self.judge_sandbox_type
        base["judge_timeout_seconds"] = self.judge_timeout_seconds
        base["output_format"] = self.output_format.value
        base["grading_policy_prompt"] = self.grading_policy_prompt
        base["context_facts_for_judge"] = self.context_facts_for_judge
        if self.grade_up_to_turn is not None:
            base["grade_up_to_turn"] = self.grade_up_to_turn
        if self.run_context_for_judge is not None:
            base["run_context_for_judge"] = self.run_context_for_judge
        if self.judge_batch_size is not None:
            base["judge_batch_size"] = self.judge_batch_size
        if self.judge_batch_concurrency is not None:
            base["judge_batch_concurrency"] = self.judge_batch_concurrency
        if self.judge_samples is not None:
            base["judge_samples"] = self.judge_samples
        if self.min_judge_agreement is not None:
            base["min_judge_agreement"] = self.min_judge_agreement
        if self.judge_timeout_retries is not None:
            base["judge_timeout_retries"] = self.judge_timeout_retries
        if self.judge_max_turns is not None:
            base["judge_max_turns"] = self.judge_max_turns
        if self.context_prompt_ids is not None:
            base["context_prompt_ids"] = self.context_prompt_ids
        if self.fail_task_when_not_passing:
            base["fail_task_when_not_passing"] = True
        return base

    @classmethod
    def from_dict(cls, data: dict) -> RubricsVerifierTaskStep:
        raw_tf = data.get("trajectory_filter")
        return cls(
            **cls._base_from_dict(data),
            criteria=data["criteria"],
            prompt_id=data["prompt_id"],
            default_model=data.get("default_model"),
            default_model_api_base=data.get("default_model_api_base"),
            agent_name=data.get("agent_name"),
            trajectory_filter=TrajectoryFilter.from_dict(raw_tf) if raw_tf else None,
            max_thinking_tokens=data.get("max_thinking_tokens"),
            effort=data.get("effort"),
            use_agent_judge=data.get("use_agent_judge", True),
            use_trajectory=data.get("use_trajectory", True),
            judge_a2a_agent_id=data.get("judge_a2a_agent_id"),
            judge_sandbox_type=data.get("judge_sandbox_type"),
            judge_timeout_seconds=data.get("judge_timeout_seconds"),
            output_format=data.get("output_format", "rubric_binary"),
            grading_policy_prompt=data.get("grading_policy_prompt"),
            context_facts_for_judge=data.get("context_facts_for_judge"),
            grade_up_to_turn=data.get("grade_up_to_turn"),
            run_context_for_judge=data.get("run_context_for_judge"),
            judge_batch_size=data.get("judge_batch_size"),
            judge_samples=data.get("judge_samples"),
            min_judge_agreement=data.get("min_judge_agreement"),
            judge_batch_concurrency=data.get("judge_batch_concurrency"),
            judge_timeout_retries=data.get("judge_timeout_retries"),
            judge_max_turns=data.get("judge_max_turns"),
            context_prompt_ids=data.get("context_prompt_ids"),
            fail_task_when_not_passing=data.get("fail_task_when_not_passing", False),
        )

    def config_warnings(self) -> list[str]:
        """A context fact whose path goes through an entry a judge isn't shown, so it always renders as unavailable."""
        warnings = super().config_warnings()
        for label, path in (self.context_facts_for_judge or {}).items():
            if withheld := _withheld_segment(context_path_segments(path) or []):
                warnings.append(f"context_facts_for_judge {label!r}: {path} goes through {withheld}, which a judge "
                                f"isn't shown, so the judge always sees {CONTEXT_FACT_NOT_AVAILABLE}")
        return warnings

    async def judge_prompt_sections(self, context: TaskStepContext, prompt_response: PromptResponse) -> list[str]:
        """Sections a subclass adds to this run's judge prompt, after the run context: an override point, called once
        per run (never for one skipped) with the prompt's stored response. None here."""
        return []

    async def judge_trajectory_content(self, context: TaskStepContext, prompt_response: PromptResponse) -> Optional[str]:
        """What the judge prompt shows as the run's trajectory (the inline template's ``$trajectory_content``), in place
        of a recorded trajectory, for a step with ``use_trajectory`` off: an override point, called once per run (never
        for one skipped) with the prompt's stored response. A subclass that puts the run here, rather than in
        ``judge_prompt_sections`` after the criteria, keeps it in the part of the prompt each batch shares. None here:
        the prompt shows the recorded trajectory, or none."""
        return None

    async def unjudged_rows(self, context: TaskStepContext, prompt_response: PromptResponse) -> list[dict]:
        """Rows no judge grades, computed from the run or fixed, that the entry holds after the judge's and that are
        scored with them: an override point, called once per run before the judge (never for one skipped) with the
        prompt's stored response. Each is shaped as a judge's row (``id``, ``result`` / ``score``, any ``weight``),
        with an id no criterion has. None here."""
        return []

    def _criteria_batches(self, criteria: list[dict], size: Optional[int]) -> list[list[dict]]:
        """The judge calls ``criteria`` are graded in, one batch per call: ``size`` at a time in order, or all in one
        call when ``size`` is None. An override point: a subclass may group them otherwise, putting every criterion
        in exactly one non-empty batch. The criteria carry their short ids (c1..cN) and every other field."""
        if size is None:
            return [criteria]
        return [criteria[i:i + size] for i in range(0, len(criteria), size)] or [[]]

    async def stage_trajectory(self, context: TaskStepContext, prompt_response: PromptResponse,
                               run_context: Optional[Run], sandbox: Any,
                               container: Optional[str]) -> Optional[StagedTrajectory]:
        """An override point for an agent judge with use_trajectory: stage the run in the judge's ``sandbox`` (into
        ``container`` when the judge runs in one) and say where. None here: the prompt's trajectory files are loaded
        as they are."""
        return None

    def judge_agent_config(self, judge_agent_card: dict) -> dict:
        """Settings an override adds to what the agent judge is configured with, given the judge's card (its
        agent-config extension takes only the ones it supports). None here."""
        return {}

    def _resolved_criteria(self, context: TaskStepContext) -> list[dict]:
        """The criteria this run asks (``_run_values``): an override point, which user_sim_judge's plan replaces."""
        return list(self._run_values(context)["criteria"])

    def _run_values(self, context: TaskStepContext) -> dict[str, Any]:
        """Each setting a run's ``step_params`` or ``user_overrides`` can change, by the step's own field name, at the
        value this run judges with: the judge reads these and ``verifier_settings`` records them, so the two can't
        disagree. Unvalidated; the judge checks them as it reads them. Never mutates ``self``, which concurrent runs
        share. A ``step_params`` ``criteria`` replaces on presence, so ``[]`` replaces too; the run's effort and thinking
        budget reach every judge, and the agent sandbox only a judge the step deploys."""
        step_params = self.step_param_overrides(context)
        overrides = context.metadata.get("user_overrides") or {}
        use_agent_judge = self.use_agent_judge if overrides.get("use_agent_judge") is None else overrides["use_agent_judge"]
        apply_filter = overrides.get("apply_trajectory_filter")
        trajectory_filter = (None if apply_filter is False
                             else self.trajectory_filter or TrajectoryFilter() if apply_filter is True
                             else self.trajectory_filter)
        return {
            "criteria": list(step_params["criteria"]) if "criteria" in step_params else self.criteria,
            "grade_up_to_turn": step_params["grade_up_to_turn"] if "grade_up_to_turn" in step_params
            else self.grade_up_to_turn,
            "use_agent_judge": use_agent_judge,
            "trajectory_filter": trajectory_filter,
            "effort": overrides.get("judge_effort") or self.effort,
            "max_thinking_tokens": overrides.get("judge_max_thinking_tokens") or self.max_thinking_tokens,
            "judge_batch_size": _override_or(overrides, "judge_batch_size", self.judge_batch_size),
            "judge_batch_concurrency": _override_or(overrides, "judge_batch_concurrency", self.judge_batch_concurrency),
            "judge_samples": _override_or(overrides, "judge_samples", self.judge_samples),
            "min_judge_agreement": _override_or(overrides, "min_judge_agreement", self.min_judge_agreement),
            JUDGE_SANDBOX_TYPE_SETTING: (overrides.get("agent_sandbox") or self.judge_sandbox_type)
            if use_agent_judge and self.agent_name is None else self.judge_sandbox_type,
        }

    def _recorded_values(self, context: TaskStepContext) -> dict[str, Any]:
        """``_run_values`` as ``verifier_settings`` records them, the trajectory filter as its dict; a subclass leaves
        out the ones its judge never uses."""
        values = self._run_values(context)
        trajectory_filter = values["trajectory_filter"]
        return {**values, "trajectory_filter": trajectory_filter.to_dict() if trajectory_filter is not None else None}

    def verifier_settings(self, context: TaskStepContext) -> dict[str, Any]:
        """The step's fields as this run judges with them (``_recorded_values`` in place of the stored ones), the judge
        model the run recorded (else the one it resolves), the agent it deploys as its judge when it deploys one, and
        ``overridden``, the settings this run's overrides changed. Once the judge has called, its effort and thinking
        budget are those its calls carried, ``not_sent`` those it couldn't send, with ``judge_endpoint_host`` and any
        ``temperature`` and ``seed`` the config gave a direct call; a run's ``judge_samples`` or ``min_judge_agreement``
        its format can't take is in ``not_sent`` too, and a sampled judge's ``min_judge_agreement`` is the bar it
        applied, the default included. Never a key, header or base URL."""
        settings = super().verifier_settings(context)
        settings.pop("default_model_api_base", None)
        values, stored = self._recorded_values(context), self._recorded_values(TaskStepContext())
        overridden = [key for key, value in values.items() if value != stored[key]]
        settings.update({key: values[key] for key in overridden})
        overrides = context.metadata.get("user_overrides") or {}
        if (judge_model := run_model(ModelRole.JUDGE, overrides)) and judge_model != self.default_model:
            overridden.append("judge_model")
        if settings.get("use_agent_judge") and self.agent_name is None and not self.judge_a2a_agent_id:
            settings["judge_a2a_agent_id"] = get_config().get_default_a2a_agent_id()
        recorded = (context.metadata.get("models") or {}).get(ModelRole.JUDGE.record_key) or {}
        settings["judge_model"] = recorded[self.id] if self.id in recorded else self._judge_model(context)
        if (judge := judge_usage.current()) is not None and judge.sent is not None:
            for key in _JUDGE_SETTINGS:
                if key in settings or key in judge.sent or key in judge.not_sent:
                    settings[key] = judge.sent.get(key)
            settings.update({key: value for key, value in judge.sent.items() if key not in _JUDGE_SETTINGS})
            if judge.not_sent:
                settings["not_sent"] = dict(judge.not_sent)
            if judge.endpoint_host:
                settings[JUDGE_ENDPOINT_HOST_SETTING] = judge.endpoint_host
        if judge is not None and judge.sources:
            settings[TRAJECTORY_SOURCES_SETTING] = list(judge.sources)
            settings[TRAJECTORY_FORMATS_READ_SETTING] = trajectory_formats_read(judge.sources)
        asked, bar = values.get("judge_samples"), values.get("min_judge_agreement")
        if not self._spec().samplable:
            # A run-wide judge_samples reaches every judge; one whose format can't take it grades once.
            refused = {**({"judge_samples": asked} if isinstance(asked, int) and asked > 1 else {}),
                       **({"min_judge_agreement": bar} if bar is not None else {})}
            if "judge_samples" in refused:
                settings["judge_samples"] = 1
            settings.pop("min_judge_agreement", None)
            if refused:
                settings["not_sent"] = {**(settings.get("not_sent") or {}), **refused}
        elif isinstance(asked, int) and asked > 1:
            settings["min_judge_agreement"] = judge_samples_rule.DEFAULT_MIN_AGREEMENT if bar is None else bar
        return {**settings, OVERRIDDEN_SETTING: overridden}

    def grade_fields(self, context: TaskStepContext) -> dict[str, Any]:
        """``judge_calls``, the record of each model call the run's judge made, when it made any."""
        calls = judge_usage.calls()
        return {"judge_calls": calls} if calls else {}

    async def execute(self, context: TaskStepContext) -> TaskStepContext:
        """The base's, with this run's judge record scoped to it, so a grade reads only its own run's calls."""
        with judge_usage.scope():
            return await super().execute(context)

    async def settle(self, context: TaskStepContext) -> None:
        """The run's judge inputs stored before the grade says what each call was sent (``JudgeUsage.settle``)."""
        judge = judge_usage.current()
        if judge is not None:
            await judge.settle()

    async def verify(self, context: TaskStepContext) -> Verification:
        verdict = self._gated(await self._judged(context))
        if verdict.mistakes_entry is not None:
            context.metadata.setdefault(VERIFICATIONS_KEY, {})[trajectory_mistakes_key(self.verifier_id)] = (
                verdict.mistakes_entry)
        return verdict

    def _gated(self, verdict: RubricsVerdict) -> RubricsVerdict:
        """``verdict``, failing its step once recorded when ``fail_task_when_not_passing`` and it scores under
        ``min_passing_score``, naming the rows that weren't met; one that failed already, as a judge whose samples
        split, keeps its own error."""
        if (verdict.skipped is not None or verdict.error is not None or not self.fail_task_when_not_passing
                or verdict.score >= self.min_passing_score):
            return verdict
        unmet = [str(row.get("id")) for row in verdict.criteria
                 if row.get("score", 1.0 if row.get("result") else 0.0) < 1]
        return replace(verdict, raise_after=VerifierNotPassingError(
            f"Verifier '{self.verifier_id}' isn't passing (score {verdict.score}); rows not met: {unmet}"))

    async def _judge_agent_of(self, context: TaskStepContext, run: dict[str, Any]) -> _JudgeAgent:
        """The agent judge to grade with, nothing staged in it yet: the task's agent ``agent_name`` names, or one this
        step deploys (``judge_a2a_agent_id``, else the configured default) with the run's model key and endpoint."""
        if self.agent_name is not None:
            agent = next((a for a in context.deployed_agents if a.agent_name == self.agent_name), None)
            if agent is None:
                raise StepContextError(f"Agent '{self.agent_name}' not found in context.deployed_agents")
            if not agent.sandbox_id:
                raise RuntimeError(f"Agent '{self.agent_name}' has no sandbox_id")
            return _JudgeAgent(a2a_url=agent.a2a_url or agent.api_url, sandbox_id=agent.sandbox_id,
                               sandbox_type=agent.sandbox_type, card=agent.a2a_card or {}, agent=agent,
                               container=agent.installed_container)
        from agent_env.a2a_agent import A2AAgent
        from agent_env.config import get_config

        overrides = context.metadata.get("user_overrides", {})
        config = get_config()
        api_key = config.resolve_reference(run_api_key(ModelRole.JUDGE, overrides))
        config.refuse_kept_model_key([api_key], f"{self.type} '{self.id}': its judge agent")
        litellm_base_url = run_endpoint(ModelRole.JUDGE, overrides) or config.get_litellm_base_url()
        if not api_key:
            if not config.is_model_endpoint(litellm_base_url):
                raise ConfigError(f"{self.type} '{self.id}': its judge agent: "
                                  f"{no_key_for(litellm_base_url, _JUDGE_KEY_HOW)}")
            try:
                api_key = config.get_sandbox_litellm_api_key(_JUDGE_KEY_HOW)
            except ConfigError as e:
                raise ConfigError(f"{self.type} '{self.id}': its judge agent: {e}") from None
        env_vars = {"LITELLM_API_KEY": api_key, "LITELLM_BASE_URL": litellm_base_url}
        resolved_judge_id = self.judge_a2a_agent_id or config.get_default_a2a_agent_id()
        try:
            a2a_agent = A2AAgent.get(resolved_judge_id)
        except NotFoundError:
            if not is_local_id(resolved_judge_id):
                raise
            raise NotFoundError(unwritten_local_agent(resolved_judge_id, "judge_a2a_agent_id")) from None
        deploy_kwargs = {"env_vars": env_vars}
        if run["judge_sandbox_type"]:
            deploy_kwargs["sandbox_type"] = run["judge_sandbox_type"]
        deployed = await a2a_agent.deploy(**deploy_kwargs)
        logger.info(f"Auto-deployed judge A2A agent '{resolved_judge_id}' at {deployed.a2a_url}")
        return _JudgeAgent(a2a_url=deployed.a2a_url, sandbox_id=deployed.sandbox_id, sandbox_type=deployed.sandbox_type,
                           card=deployed.agent_card, agent=deployed, container=None, deployed=deployed)

    async def _judged(self, context: TaskStepContext) -> RubricsVerdict:
        """What the judge found in this run, written by nothing: an override point, whose result ``verify`` gates."""
        prompt_response = next((pr for pr in context.prompt_responses if pr.prompt_id == self.prompt_id), None)
        if prompt_response is None:
            raise StepContextError(f"PromptResponse with prompt_id='{self.prompt_id}' not found in context")
        run = self._run_values(context)
        judge = judge_usage.start(context, self.id)
        if run["use_agent_judge"] and self.agent_name:
            judge.loaded = loads_into(context, self.agent_name)
        grade_up_to_turn = _validated_turn(run["grade_up_to_turn"])
        if self.context_prompt_ids and not run["use_agent_judge"]:
            # The constructor checked the step; a run's user_overrides.use_agent_judge can still turn the agent judge off,
            # and a direct judge never sees the context prompts' files the task asks for.
            raise RuntimeError(f"Verifier '{self.verifier_id}': context_prompt_ids stages earlier prompts' "
                               "trajectories as files for an agent judge, but this run's user_overrides set "
                               "use_agent_judge=False.")
        as_of = _as_of_turn(prompt_response, grade_up_to_turn)
        if as_of is not prompt_response and not self.use_trajectory:
            # A cut copy's reply only points at turn k's trajectory, which use_trajectory=False never loads.
            raise RuntimeError(
                f"Verifier '{self.verifier_id}': grade_up_to_turn={grade_up_to_turn} needs "
                "use_trajectory=True — turn k's reply is only in its trajectory."
            )
        stored_response, prompt_response = prompt_response, as_of

        if (reason := self._not_graded_reason(context, stored_response)) is not None:
            logger.warning(f"Not grading '{self.verifier_id}': {reason}")
            return self._not_graded(reason)
        if prompt_response.error_type and not self._judges_failed_run(context, stored_response):
            logger.warning(f"Skipping verification '{self.verifier_id}': prompt had error_type={prompt_response.error_type}")
            return self._skipped("prompt_error", f"Skipped: prompt had error_type={prompt_response.error_type}")
        run_context = None
        if self.run_context_for_judge:
            # The stored response, not the cut copy: the loader finds the prompt's place among the run's by identity.
            run_context = await load_run_context(context, stored_response)
            if grade_up_to_turn is not None:
                run_context = run_context.as_of(grade_up_to_turn)
        extra_sections = await self.judge_prompt_sections(context, stored_response)

        per_turn_uris = [u for u in (prompt_response.target_agent_per_turn_trajectory_object_urls or []) if u]
        stored_any = bool(per_turn_uris or prompt_response.agent_trajectory_object_url)
        if self.use_trajectory and not stored_any and not self._judges_without_trajectory(context, stored_response):
            raise RuntimeError(f"No trajectory available for prompt_id='{self.prompt_id}'")
        # A run whose turns are atif/1 copies reads each turn by its label; one with none keeps the native path.
        atif = atif_turns(prompt_response) if self.use_trajectory else None
        if self.use_trajectory:
            judge.read(_trajectory_sources(prompt_response))
        documents = AtifDocuments()

        use_agent_judge = run["use_agent_judge"]
        criteria = self._resolved_criteria(context)
        # The judge sees/echoes short keys (c1..cN), not UUIDs; frame labels use them too, hence before compaction.
        criteria_for_judge, real_by_short = _to_short_keyed_criteria(criteria)
        filter_to_apply = run["trajectory_filter"]

        # Multi-turn: judge every turn (fed from the per-turn URIs already on the
        # PromptResponse), not just the last. DEFAULT compaction runs per turn; SCREENSHOT
        # across turns isn't supported yet — fail fast rather than silently judging only the
        # last turn and producing misleading results.
        multiturn = self.use_trajectory and len(per_turn_uris) >= 2
        if multiturn and filter_to_apply is not None and filter_to_apply.compaction_type == CompactionType.SCREENSHOT:
            raise RuntimeError(
                f"Verifier '{self.verifier_id}': SCREENSHOT compaction is not supported on a "
                f"multi-turn run ({len(per_turn_uris)} turns) — it would silently judge only the "
                "last turn. Use the DEFAULT filter (compacted per turn) or no filter."
            )

        per_criterion_filter = _is_per_criterion(filter_to_apply)
        # Per-criterion frames are image attachments for a direct judge; the agent judge loads the raw file.
        if use_agent_judge and per_criterion_filter:
            raise RuntimeError(
                f"Verifier '{self.verifier_id}': frame_strategy=per_criterion only applies to the "
                "direct LLM judge (use_agent_judge=False)."
            )

        # Per-run dir so per-turn files can't collide with a prior run's on a reused (agent_name)
        # judge sandbox — a shorter run would otherwise leave stale later-turn files behind. An atif/1 run's
        # media sit beside its turns, so it gets one even for a single turn.
        multiturn_dir = (f"{self.TRAJECTORY_CONTAINER_DIR}/{uuid.uuid4().hex[:self.RUN_DIR_ID_CHARS]}"
                         if multiturn or atif is not None else None)

        # Single-file compaction is only needed off the multi-turn path. It reads the trajectory,
        # and for the DEFAULT filter writes a compacted copy back, so it runs on a thread.
        label_ids = {real: short for short, real in real_by_short.items()}
        if multiturn or not stored_any:  # none stored: what stage_trajectory stages is all the judge reads
            compacted = _CompactedTrajectory.empty()
        elif atif is not None:
            compacted = await asyncio.to_thread(self._compact_atif_turn, atif[0], documents, filter_to_apply,
                                                criteria=criteria, label_ids=label_ids)
        else:
            compacted = await asyncio.to_thread(self._compact_trajectory, prompt_response, filter_to_apply,
                                                criteria=criteria, label_ids=label_ids)
        if not use_agent_judge:
            compacted.tool_result_files = []  # only an agent judge's container reads them; they can be large
        if self._spec().cites_evidence and not compacted.per_criterion:
            fmt = self.output_format.value
            if per_criterion_filter:
                # The selection found no screenshots (none recorded, or malformed): a fact about the run,
                # not the configuration — a skipped entry, as for a prompt error.
                logger.warning(
                    f"Skipping verification '{self.verifier_id}': output_format={fmt} needs "
                    "per-criterion frames, but the trajectory holds no screenshots."
                )
                return self._skipped(
                    "no_screenshots", f"Skipped: {fmt} needs per-criterion frames, but the trajectory holds no screenshots")
            # The constructor checked the stored filter; a run-time override can still drop it, leaving a
            # prompt that demands `frame` / `evidence_status` with nothing to cite.
            raise RuntimeError(
                f"Verifier '{self.verifier_id}': output_format={fmt} needs per-criterion frames, "
                "but this run's trajectory filter attached none (user_overrides.apply_trajectory_filter=False?)."
            )

        # The subclass hooks run once the run is known not to be skipped, and before any judge is deployed.
        trajectory_content = await self.judge_trajectory_content(context, stored_response)
        if trajectory_content is not None and self.use_trajectory:
            raise RuntimeError(f"Verifier '{self.verifier_id}': judge_trajectory_content stands in for the recorded "
                               "trajectory, so it needs use_trajectory=False.")
        unjudged = [dict(row) for row in await self.unjudged_rows(context, stored_response)]
        if clashing := {row.get("id") for row in unjudged} & {c.get("id") for c in criteria}:
            raise RuntimeError(f"Verifier '{self.verifier_id}': unjudged_rows gave rows with a criterion's id: "
                               f"{sorted(map(str, clashing))}")

        samples = judge_samples_rule.validated(run["judge_samples"]) or 1
        bar = judge_samples_rule.validated_agreement(run["min_judge_agreement"])
        if samples > 1 and not self._spec().samplable:
            logger.warning("Verifier '%s': %s It grades once.", self.verifier_id,
                           _unsamplable_format_message(self.output_format))
            samples = 1
        bar = judge_samples_rule.DEFAULT_MIN_AGREEMENT if bar is None else bar

        try:
            context_prompts = (context_prompt_responses(context, stored_response, self.context_prompt_ids)
                     if self.context_prompt_ids else [])
        except RuntimeError as e:
            raise RuntimeError(f"Verifier '{self.verifier_id}': {e}") from e

        async def judge_agent() -> _JudgeAgent:
            """An agent judge for the run with the trajectory staged in its sandbox; one this step deployed is
            terminated here too when staging fails."""
            one = await self._judge_agent_of(context, run)
            # Loading the trajectory can fail (an override's staging, a transfer): the judge this step deployed is
            # released then too, not only after grading.
            try:
                if self.use_trajectory:
                    from agent_env.providers.sandbox_providers.sandbox_provider import build_sandbox_provider, get_agent_sandbox_provider
                    provider = build_sandbox_provider(one.sandbox_type) if one.sandbox_type else get_agent_sandbox_provider()
                    sandbox = judge.recording(await provider.get_sandbox(one.sandbox_id), one.sandbox_id)
                    one.staged = await self.stage_trajectory(context, stored_response, run_context, sandbox,
                                                             one.container)
                    if one.staged is None and atif is not None:
                        media = await self._stage_atif_turns(
                            sandbox, atif, multiturn_dir, filter_to_apply, one.container, documents)
                        one.atif_note = self._atif_note(atif, filter_to_apply, media=media)
                    elif one.staged is None and multiturn:
                        await self._load_per_turn_trajectories(
                            sandbox, per_turn_uris, multiturn_dir, filter_to_apply, one.container)
                    elif one.staged is None and not stored_any:  # _judges_without_trajectory, but nothing staged
                        raise RuntimeError(f"No trajectory available for prompt_id='{self.prompt_id}'")
                    elif one.staged is None:
                        await sandbox.write_file_from_object(compacted.container_object_url, self.TRAJECTORY_CONTAINER_PATH,
                                                             **into_container(one.container))
                        if compacted.tool_result_files:
                            await self._load_tool_result_files(sandbox, compacted.tool_result_files, one.container)
                    if context_prompts:
                        one.context_note = await self._stage_context_prompts(sandbox, context_prompts, filter_to_apply, one.container,
                                                                         documents)
            except BaseException:
                await _terminate_auto_deployed_judge(one.deployed)
                raise
            return one

        # A judge this step deploys gets a deployment of its own per sample, so no sample sees another's files; the
        # task's own judge is the one agent the task deployed, which its samples share.
        agents = 0 if not use_agent_judge else 1 if self.agent_name is not None or samples == 1 else samples
        async with _judge_agents(judge_agent, agents) as judges:
            if use_agent_judge:
                compacted.tool_result_files = []
            model = self._judge_model(context)
            context.record_model(ModelRole.JUDGE.record_key, self.id, model)
            agent_prompt_text = prompt_response.prompt_text or ""
            judge_effort, judge_max_thinking_tokens = run["effort"], run["max_thinking_tokens"]
            batch_size = _validated_batch_option("judge_batch_size", run["judge_batch_size"])
            batch_concurrency = _validated_batch_option("judge_batch_concurrency", run["judge_batch_concurrency"])
            if batch_size is not None and not self._spec().batchable:
                raise RuntimeError(f"Verifier '{self.verifier_id}': {_unbatchable_format_message(self.output_format)}")
            loaded_for_judge: list[dict] = []
            if use_agent_judge and self.agent_name is not None:
                loaded_for_judge = [
                    e for e in (context.metadata.get(LOADED_FILE_UNIVERSES) or [])
                    if e.get("agent_name") == self.agent_name
                ]
            context_facts = (resolve_context_facts(self.context_facts_for_judge, context.metadata)
                             if self.context_facts_for_judge else [])
            image_blocks: list[dict] = []
            trajectory_inline: Optional[str] = None
            if use_agent_judge:
                # Agent judge can't use inline screenshot frames; it loads the raw file.
                if filter_to_apply and filter_to_apply.compaction_type == CompactionType.SCREENSHOT:
                    logger.warning(
                        f"compaction_type=screenshot only applies on the direct-LLM judge; "
                        f"verifier '{self.verifier_id}' uses an agent judge — raw trajectory "
                        "passed through unchanged."
                    )
            else:
                image_blocks = compacted.image_blocks
                # Direct judge embeds the trajectory inline; DEFAULT has no pre-rendered text.
                if multiturn and atif is not None:
                    trajectory_inline = await asyncio.to_thread(self._atif_turns_text, atif, filter_to_apply, documents)
                elif multiturn:
                    trajectory_inline = await asyncio.to_thread(self._merge_per_turn_text, per_turn_uris, filter_to_apply)
                else:
                    trajectory_inline = compacted.inline_text
                    if trajectory_inline is None and compacted.container_object_url:
                        trajectory_inline = await asyncio.to_thread(self._read_trajectory_text, compacted.container_object_url)
            if trajectory_content is not None:
                trajectory_inline = trajectory_content

            def trajectory_path_of(one: _JudgeAgent) -> Optional[str]:
                if one.staged is not None:
                    return one.staged.path
                if self.use_trajectory:
                    return multiturn_dir if multiturn or atif is not None else self.TRAJECTORY_CONTAINER_PATH
                return None

            def eval_prompt_for(batch: list[dict], one: Optional[_JudgeAgent]) -> str:
                criteria_json = json.dumps([
                    {**c, "negative": True} if (c.get("weight") is not None and c["weight"] < 0) else c
                    for c in batch
                ], indent=2)
                if one is not None:
                    prompt = self._build_eval_prompt(
                        agent_prompt=agent_prompt_text,
                        agent_response=prompt_response.response,
                        criteria_json=criteria_json,
                        trajectory_path=trajectory_path_of(one),
                        trajectory_inline=trajectory_inline,
                        loaded_artifacts=loaded_for_judge,
                        context_facts=context_facts,
                        run_context=run_context,
                        extra_sections=extra_sections,
                    )
                    if one.staged is not None:
                        prompt += one.staged.prompt_note
                    elif one.atif_note:
                        prompt += one.atif_note
                    elif self.use_trajectory and multiturn:
                        prompt += self._MULTITURN_DIR_NOTE.format(n=len(per_turn_uris))
                    prompt += one.context_note
                else:
                    prompt = self._build_eval_prompt(
                        agent_prompt=agent_prompt_text,
                        agent_response=prompt_response.response,
                        criteria_json=criteria_json,
                        trajectory_inline=trajectory_inline,
                        image_blocks=image_blocks,
                        per_criterion_frames=compacted.per_criterion,
                        context_facts=context_facts,
                        run_context=run_context,
                        extra_sections=extra_sections,
                    )
                    if image_blocks:
                        logger.info(
                            f"Verifier '{self.verifier_id}': direct judge — {_image_count(image_blocks)} "
                            f"image(s){' chosen per criterion' if compacted.per_criterion else ''}, "
                            f"eval prompt {len(prompt)} chars (~{len(prompt) // 4} tokens)."
                        )
                if batch_size is not None:
                    prompt += self._PER_ROW_EVIDENCE_NOTE
                return prompt

            batches = self._criteria_batches(criteria_for_judge, batch_size)
            position = {c["id"]: i for i, c in enumerate(criteria_for_judge, 1)}
            batched_ids = [c["id"] for batch in batches for c in batch]
            if sorted(batched_ids) != sorted(position) or (len(batches) > 1 and not all(batches)):
                raise RuntimeError(f"Verifier '{self.verifier_id}': _criteria_batches must put every criterion in "
                                   "exactly one batch, and leave no batch empty")
            if len(batches) > 1 and not self._spec().batchable:
                # Batches merge by concatenating rows, which drops a format's one-per-call reasoning, checks and mistakes.
                raise RuntimeError(f"Verifier '{self.verifier_id}': _criteria_batches gave {len(batches)} batches, but "
                                   f"output_format={self.output_format.value} is graded in one judge call.")
            # Every call, a batch's or a sample's, takes a place of this limit.
            concurrency = asyncio.Semaphore(batch_concurrency or self.DEFAULT_JUDGE_BATCH_CONCURRENCY)
            usage = judge
            sample_trajectory_urls: dict[Optional[int], list[Optional[str]]] = {}

            def judge_for(sample_number: Optional[int]) -> Optional[_JudgeAgent]:
                """The agent judge a sample's calls go to: its own when each sample has one; None for a direct one."""
                if len(judges) > 1:
                    return judges[(sample_number or 1) - 1]
                return judges[0] if judges else None

            async def call(batch: list[dict], prompt: str, one: Optional[_JudgeAgent]) -> _JudgeOutcome:
                async with concurrency:
                    return _JudgeOutcome(*await self._run_judge_with_output_retries(
                        eval_prompt=prompt,
                        context=context,
                        model=model,
                        judge_a2a_url=one.a2a_url if one is not None else None,
                        judge_agent_card=one.card if one is not None else {},
                        judge_agent=one.agent if one is not None else None,
                        judge_effort=judge_effort,
                        judge_max_thinking_tokens=judge_max_thinking_tokens,
                        use_agent_judge=use_agent_judge,
                        criteria=batch,
                        image_blocks=image_blocks,
                        reject_bulk_verdicts=batch_size is not None and self._spec().checks_bulk_verdicts,
                        usage=usage,
                    ))

            async def grade(batch: list[dict], number: Optional[int] = None) -> _JudgeOutcome:
                judge_usage.batch(number)

                def prompt_for(one: Optional[_JudgeAgent]) -> str:
                    prompt = eval_prompt_for(batch, one)
                    if len(batches) > 1:
                        prompt += self._BATCH_NOTE.format(
                            first=position[batch[0]["id"]], last=position[batch[-1]["id"]],
                            total=len(criteria_for_judge), count=len(batch))
                    return prompt

                if samples == 1:
                    return await call(batch, prompt_for(judge_for(None)), judge_for(None))

                async def sample(n: int) -> _JudgeOutcome:
                    judge_usage.sample(n)
                    return await call(batch, prompt_for(judge_for(n)), judge_for(n))

                # A sample that fails fails the grade, as a batch does.
                outcomes = await _side_by_side([sample(n) for n in range(1, samples + 1)])
                sample_trajectory_urls[number] = [o.trajectory_url for o in outcomes]
                return _merged_samples(outcomes)

            outcomes = ([await grade(batches[0])] if len(batches) == 1
                        else await _side_by_side([grade(batch, number) for number, batch in enumerate(batches, 1)]))
            if len(outcomes) == 1:
                verification_results, judge_output_retries, judge_output_discrepancies, judge_trajectory_url = (
                    outcomes[0])
            else:
                verification_results = [row for o in outcomes for row in o.rows]
                judge_output_retries = sum(o.retries for o in outcomes)
                judge_output_discrepancies = [
                    {**d, "batch": i} for i, o in enumerate(outcomes, 1) for d in o.discrepancies]
                batch_trajectory_urls = [o.trajectory_url for o in outcomes]
                judge_trajectory_url = next((url for url in batch_trajectory_urls if url), None)
            # Rows come back keyed by c1..cN; restore the real criterion ids, in the cited frame labels too.
            _restore_criterion_ids(verification_results, real_by_short)
            if isinstance(verification_results, ResultRows):
                _restore_frame_labels(verification_results, real_by_short)
                _restore_frame_labels(verification_results.checks, real_by_short)

        judge_call_fields: dict = {
            **dual_keyed("compact_trajectory_s3_uri", "compact_trajectory_object_url", compacted.compact_object_url),
            **dual_keyed("judge_trajectory_s3_uri", "judge_trajectory_object_url", judge_trajectory_url),
        }
        if judge_output_retries:
            judge_call_fields["judge_output_retries"] = judge_output_retries
        if judge_output_discrepancies:
            judge_call_fields["judge_output_discrepancies"] = judge_output_discrepancies
        if len(batches) > 1:
            judge_call_fields["judge_batches"] = len(batches)
            judge_call_fields["judge_batch_trajectory_object_urls"] = batch_trajectory_urls
        if samples > 1:
            judge_call_fields["judge_samples"] = samples
            urls = [url for number in (range(1, len(batches) + 1) if len(batches) > 1 else [None])
                    for url in sample_trajectory_urls.get(number, [])]
            if any(urls):
                judge_call_fields["judge_sample_trajectory_object_urls"] = urls
        if grade_up_to_turn is not None:
            judge_call_fields["graded_up_to_turn"] = grade_up_to_turn
        if judges and judges[0].staged is not None:
            judge_call_fields["trajectory_staging"] = judges[0].staged.record
        verdict = self._entries(verification_results, judge_call_fields, unjudged=unjudged)
        if samples > 1 and (split := judge_samples_rule.disagreeing(verdict.criteria, bar)):
            # The rows stay on the failed grade, each with its samples, for whoever has to see why it split.
            reason = judge_samples_rule.disagreement(self.verifier_id, split, bar)
            verdict = replace(verdict, error=reason, raise_after=judge_samples_rule.JudgeDisagreementError(reason),
                              output={**verdict.output, "judge_disagreement": {
                                  "min_judge_agreement": bar,
                                  "criteria": [{"id": row.get("id"), "agreement": row["agreement"]} for row in split]}})
        return verdict

    def _entries(self, verification_results: list[dict], judge_call_fields: dict, *,
                 unjudged: Sequence[dict] = ()) -> RubricsVerdict:
        """The rubric verdict and, for rubric_evidence_with_mistakes, the trajectory-mistakes entry;
        ``judge_call_fields`` (URIs, retries) go on both. The mistake rows are built first, so a response they cannot
        be derived from leaves neither. ``unjudged`` rows (``unjudged_rows``) join the rubric verdict's, after the
        judge's, and its score; the mistakes entry is the judge's alone."""
        mistake_rows: Optional[list[dict]] = None
        if self.writes_mistakes_entry:
            if not isinstance(verification_results, ResultRows):
                raise RuntimeError(
                    f"Verifier '{self.verifier_id}': the judge response carries no mistake findings "
                    f"({type(verification_results).__name__})")
            mistake_rows = trajectory_mistakes_rows_from_evidence(verification_results)
        verification_results.extend(unjudged)  # in place, so a ResultRows keeps its reasoning and checks
        score = aggregate_score(verification_results, self.score_aggregator)
        output = {**self._entry_format_fields(), **judge_call_fields}
        if isinstance(verification_results, ResultRows):
            # rubric_evidence: the judge's `reasoning` and policy `checks` ride on the entry, not the rows.
            output["reasoning"] = verification_results.reasoning
            output["checks"] = verification_results.checks
        logger.info(f"Verification '{self.verifier_id}' complete: {len(verification_results)} criteria, score={score}")

        mistakes: Optional[dict] = None
        if mistake_rows is not None:
            mistakes_score = aggregate_score(mistake_rows, ScoreAggregator.WEIGHTED_AVERAGE)
            mistakes = {**self._mistakes_entry_fields(), "results": mistake_rows, "score": mistakes_score,
                        **judge_call_fields}
            logger.info(
                f"Verification '{trajectory_mistakes_key(self.verifier_id)}' complete (from '{self.verifier_id}'): "
                f"{len(mistake_rows)} rows, score={mistakes_score}")
        return RubricsVerdict(criteria=list(verification_results), score=score, output=output, mistakes_entry=mistakes)

    def _compact_trajectory(
        self,
        prompt_response: "PromptResponse",
        filter_to_apply: Optional[TrajectoryFilter],
        criteria: Optional[list[dict]] = None,
        label_ids: Optional[dict[str, str]] = None,
    ) -> _CompactedTrajectory:
        """Compact per the filter and return every representation; judge-agnostic — the
        caller picks which one its judge path consumes. ``criteria`` / ``label_ids`` (criterion id ->
        the key the judge sees) only matter to per-criterion frame selection."""
        if not self.use_trajectory:
            return _CompactedTrajectory.empty()

        # Fall back to the last per-turn URI when agent_trajectory_object_url is unset (the value
        # it normally holds). The execute() guard guarantees one source exists; the raise only narrows the type.
        raw_uri = prompt_response.agent_trajectory_object_url or next(
            (u for u in reversed(prompt_response.target_agent_per_turn_trajectory_object_urls or []) if u),
            None,
        )
        if raw_uri is None:
            raise RuntimeError(f"No trajectory available for prompt_id='{self.prompt_id}'")
        ctype = filter_to_apply.compaction_type if filter_to_apply else CompactionType.DEFAULT

        if filter_to_apply is not None and ctype == CompactionType.SCREENSHOT:
            raw_text = self._read_trajectory_text(raw_uri)
            return self._compact_screenshot(raw_text, raw_uri, filter_to_apply, criteria or [], label_ids or {})

        object_url, tool_files = raw_uri, []
        compact_object_url: Optional[str] = None
        if filter_to_apply and ctype == CompactionType.DEFAULT:
            object_url, tool_files = self._filter_trajectory(raw_uri, filter_to_apply)
            # Return the URI; never write it back onto prompt_response. It's an appended
            # item in context.prompt_responses ($addToSet, immutable) — mutating it re-adds
            # a duplicate (hub renders the trajectory twice). Recorded on the result instead.
            compact_object_url = object_url
        return _CompactedTrajectory.for_default(object_url, tool_files, compact_object_url)

    def _compact_screenshot(
        self, raw_text: str, raw_uri: str, tf: TrajectoryFilter, criteria: list[dict],
        label_ids: dict[str, str],
    ) -> _CompactedTrajectory:
        """SCREENSHOT compaction for the direct judge: the frames ``frame_strategy`` picks and the text
        ``trajectory_text`` selects."""
        per_criterion = tf.frame_strategy == FrameStrategy.PER_CRITERION
        action_log_text = tf.trajectory_text == TrajectoryText.ACTION_LOG
        transcript = transcript_from_raw(raw_text) if per_criterion or action_log_text else Transcript([], [])
        attached: list[str] = []    # frame payloads the FULL text flags as attached (final frames only)
        if per_criterion:
            # The regex knobs are matched case-insensitively (see TrajectoryFilter).
            exclude = re.compile(tf.evidence_exclude_pattern, re.I) if tf.evidence_exclude_pattern else None
            always_show = {label: re.compile(pattern, re.I) for label, pattern in (tf.always_show_actions or {}).items()}
            labeled = select_frames_per_criterion(transcript.actions, criteria, max_frames=tf.frame_budget,
                                                  exclude_pattern=exclude, always_show=always_show, label_ids=label_ids)
            image_blocks = _labeled_image_blocks(labeled)
        else:
            final = final_image_frames(raw_text, tf.screenshot_last_n)
            image_blocks = [_image_url_block(f) for f in final]
            attached = [f.data for f in final]
        if action_log_text:
            inline_text = action_log(transcript.actions, messages=transcript.messages, max_lines=tf.action_log_max_lines)
        else:
            inline_text = strip_trajectory_images(raw_text, attached=attached)
        # A trajectory with no screenshots selects nothing: the judge gets the text alone, with no frame rules.
        return _CompactedTrajectory.for_screenshot(inline_text, image_blocks, container_object_url=raw_uri,
                                                   per_criterion=per_criterion and bool(image_blocks))

    def _filter_trajectory(self, object_url: str, trajectory_filter: TrajectoryFilter) -> tuple[str, list[tuple[str, str]]]:
        """Download the trajectory, apply the compact filter, and upload the compact version.

        Returns:
            (compact_object_url, tool_result_files) where tool_result_files is a list of
            (container_path, content_json) pairs for externalized tool results.
        """
        from agent_env.config import get_config

        config = get_config()
        spans = json.loads(config.get_object_store_at(object_url).get(object_url))
        filtered, tool_result_files = compact_otel_trajectory(spans, trajectory_filter)
        compact_key = f"{config.get_artifact_key_prefix()}compacted-trajectories/{uuid.uuid4().hex}.json"
        compact_url = config.get_object_store().put(compact_key, json.dumps(filtered).encode(), content_type="application/json")
        return compact_url, tool_result_files

    async def _load_tool_result_files(
        self, sandbox, tool_result_files: list[tuple[str, str]], container: Optional[str] = None,
    ) -> None:
        """Write externalized tool result files into the agent container: ``container``, when install_agent put the
        agent in one."""
        for container_path, content in tool_result_files:
            await sandbox.write_file_from_text(content, container_path, **into_container(container))
        logger.info(f"Loaded {len(tool_result_files)} tool result files into container")

    async def _load_trajectory_into_container(self, sandbox_id: str, object_url: str) -> None:
        """Load the trajectory from the object store into an existing agent's container."""
        from agent_env.providers.sandbox_providers.sandbox_provider import get_agent_sandbox_provider
        sandbox = await get_agent_sandbox_provider().get_sandbox(sandbox_id)
        await sandbox.write_file_from_object(object_url, self.TRAJECTORY_CONTAINER_PATH)

    def _read_trajectory_text(self, object_url: str) -> str:
        from agent_env.config import get_config
        return get_config().get_object_store_at(object_url).get(object_url).decode("utf-8", errors="replace")

    async def _load_per_turn_trajectories(
        self, sandbox, per_turn_uris: list[str], container_dir: str,
        trajectory_filter: Optional[TrajectoryFilter] = None, container: Optional[str] = None,
    ) -> None:
        """Load each turn into the judge container as turn_NN.json under ``container_dir``.

        No filter → direct object-store pull per turn. DEFAULT filter → compact each turn in memory and
        write as text, its externalized tool-result files namespaced ``turn_NN_`` to avoid
        collisions, then loaded into the sandbox. The write methods create ``container_dir``
        inside the container, so no separate mkdir is needed.
        """
        tool_result_files: list[tuple[str, str]] = []
        for i, uri in enumerate(per_turn_uris, start=1):
            dest = f"{container_dir}/turn_{i:02d}.json"
            if trajectory_filter is not None:
                content, turn_files = await asyncio.to_thread(
                    self._filter_trajectory_content, uri, trajectory_filter, f"turn_{i:02d}_"
                )
                await sandbox.write_file_from_text(content, dest, **into_container(container))
                tool_result_files.extend(turn_files)
            else:
                await sandbox.write_file_from_object(uri, dest, **into_container(container))
        if tool_result_files:
            await self._load_tool_result_files(sandbox, tool_result_files, container)
        logger.info(
            f"Loaded {len(per_turn_uris)} per-turn trajectories into {container_dir}"
            f"{' (filtered)' if trajectory_filter else ''}, {len(tool_result_files)} tool-result files"
        )

    async def _stage_context_prompts(
        self, sandbox, context_prompts: list[PromptResponse], trajectory_filter: Optional[TrajectoryFilter],
        container: Optional[str], documents: AtifDocuments,
    ) -> str:
        """Stage each context prompt's turns as turn_NN.json files under its own NN_<prompt_id> folder of a per-run dir,
        by ``_stage_atif_turns`` as this prompt's are, and return the judge prompt's note listing them. An atif/1 turn
        is its own task cut from the conversation's document (``AtifDocuments.view``), never the document whole, which
        a later prompt goes on writing; the media it names are staged in the folder's ``media/``. A native turn's
        trajectory is that prompt's own object, stored under its prompt_id when its turn ended. A SCREENSHOT filter
        leaves an agent judge's files as they are, so only the DEFAULT one is applied."""
        usable_filter = (trajectory_filter if trajectory_filter is not None
                         and trajectory_filter.compaction_type == CompactionType.DEFAULT else None)
        run_dir = f"{self.CONTEXT_PROMPTS_DIR}/{uuid.uuid4().hex[:self.RUN_DIR_ID_CHARS]}"
        listing = []
        for n, response in enumerate(context_prompts, 1):
            folder = f"{run_dir}/{n:02d}_{re.sub(r'[^A-Za-z0-9_.-]+', '_', response.prompt_id)}"
            sources = [source for source in prompt_turns(response) if source is not None]
            if not sources:  # only the response's own url (no per-turn list): its one turn
                sources = [TurnSource(source.url) for source in response.distinct_trajectory_object_urls()]
            media = await self._stage_atif_turns(sandbox, sources, folder, usable_filter, container, documents,
                                                 result_file_prefix=f"prior_{n:02d}_")
            await sandbox.write_file_from_text(_messages_sent(response), f"{folder}/{self.CONTEXT_PROMPT_MESSAGES_FILE}",
                                               **into_container(container))
            where = " Media paths in its files (media/<sha256>.<ext>) are relative to this folder." if media else ""
            listing.append(f"- `{folder}/`: prompt `{response.prompt_id}` ({len(sources)} turn file(s), and "
                           f"{self.CONTEXT_PROMPT_MESSAGES_FILE}, what the agent was sent).{where}")
        return self._CONTEXT_PROMPTS_NOTE.format(listing="\n".join(listing))

    def _merge_per_turn_text(
        self, per_turn_uris: list[str], trajectory_filter: Optional[TrajectoryFilter] = None,
    ) -> str:
        """Concatenate every turn's trajectory text, turn-marked, for the direct-LLM judge
        (embedded inline; in-memory, no object-store write). A DEFAULT filter compacts each turn; its
        externalized files are dropped, as on the single-turn direct-judge path (no container)."""
        parts = []
        for i, uri in enumerate(per_turn_uris, start=1):
            if trajectory_filter is not None:
                text, _ = self._filter_trajectory_content(uri, trajectory_filter, f"turn_{i:02d}_")
            else:
                text = self._read_trajectory_text(uri)
            parts.append(f"===== Turn {i} =====\n{text}")
        return "\n\n".join(parts)

    def _filter_trajectory_content(
        self, object_url: str, trajectory_filter: TrajectoryFilter, result_file_prefix: str = "",
    ) -> tuple[str, list[tuple[str, str]]]:
        """DEFAULT-compact one trajectory in memory (no re-upload), returning
        (compacted_json_text, tool_result_files). ``result_file_prefix`` namespaces the
        externalized filenames so per-turn files don't collide. In-memory sibling of
        ``_filter_trajectory`` (which re-uploads for the single-file path)."""
        spans = json.loads(self._read_trajectory_text(object_url))
        filtered, tool_result_files = compact_otel_trajectory(
            spans, trajectory_filter, result_file_prefix=result_file_prefix,
        )
        return json.dumps(filtered), tool_result_files

    def _atif_turn_content(self, source: TurnSource, documents: AtifDocuments,
                           trajectory_filter: Optional[TrajectoryFilter],
                           result_file_prefix: str = "") -> tuple[str, list[tuple[str, str]]]:
        """An atif/1 turn's text for a judge: its view, or under the DEFAULT filter its compaction, with the tool-result
        files that writes out. A SCREENSHOT filter leaves it as it is, as it leaves a native turn for an agent judge."""
        if trajectory_filter is None or trajectory_filter.compaction_type != CompactionType.DEFAULT:
            return documents.text(source), []
        events, files = compact_atif_trajectory(documents.view(source), trajectory_filter,
                                                result_file_prefix=result_file_prefix)
        return json.dumps(events), files

    def _compact_atif_turn(self, source: TurnSource, documents: AtifDocuments,
                           filter_to_apply: Optional[TrajectoryFilter], criteria: list[dict],
                           label_ids: dict[str, str]) -> _CompactedTrajectory:
        """``_compact_trajectory`` for a run of one atif/1 turn: its view's text, its DEFAULT compaction (written back
        as the native one is, for the entry to record), or its SCREENSHOT frames from the media its results name."""
        if filter_to_apply is not None and filter_to_apply.compaction_type == CompactionType.SCREENSHOT:
            return self._compact_atif_screenshot(source, documents, filter_to_apply, criteria, label_ids)
        text, files = self._atif_turn_content(source, documents, filter_to_apply)
        if filter_to_apply is None:
            return _CompactedTrajectory(inline_text=text)
        config = get_config()
        compact_key = f"{config.get_artifact_key_prefix()}compacted-trajectories/{uuid.uuid4().hex}.json"
        compact_url = config.get_object_store().put(compact_key, text.encode(), content_type="application/json")
        return _CompactedTrajectory(inline_text=text, tool_result_files=files, compact_object_url=compact_url)

    def _compact_atif_screenshot(self, source: TurnSource, documents: AtifDocuments, tf: TrajectoryFilter,
                                 criteria: list[dict], label_ids: dict[str, str]) -> _CompactedTrajectory:
        """``_compact_screenshot`` for an atif/1 turn: the actions from its tool calls and the frames from its results'
        image parts, each read from the document's media."""
        view = documents.view(source)
        transcript, frames = transcript_from_atif(view, lambda path: documents.media(source.url, path))
        per_criterion = tf.frame_strategy == FrameStrategy.PER_CRITERION
        if per_criterion:
            exclude = re.compile(tf.evidence_exclude_pattern, re.I) if tf.evidence_exclude_pattern else None
            always_show = {label: re.compile(pattern, re.I) for label, pattern in (tf.always_show_actions or {}).items()}
            labeled = select_frames_per_criterion(transcript.actions, criteria, max_frames=tf.frame_budget,
                                                  exclude_pattern=exclude, always_show=always_show, label_ids=label_ids)
            image_blocks = _labeled_image_blocks(labeled)
        else:
            image_blocks = [_image_url_block(f) for f in frames[-tf.screenshot_last_n:]]
        if tf.trajectory_text == TrajectoryText.ACTION_LOG:
            inline_text = action_log(transcript.actions, messages=transcript.messages, max_lines=tf.action_log_max_lines)
        else:
            inline_text = strip_trajectory_images(json.dumps(view, ensure_ascii=False))
        return _CompactedTrajectory.for_screenshot(inline_text, image_blocks,
                                                   per_criterion=per_criterion and bool(image_blocks))

    async def _stage_atif_turns(self, sandbox, sources: list[TurnSource], container_dir: str,
                                trajectory_filter: Optional[TrajectoryFilter], container: Optional[str],
                                documents: AtifDocuments, result_file_prefix: str = "") -> bool:
        """Each turn into ``container_dir`` as turn_NN.json by its label: an atif/1 turn's view (or its DEFAULT
        compaction) with the media it names in the folder's ``media/``, a native one as the multi-turn path loads it.
        ``result_file_prefix`` namespaces the tool-result files, for turns staged beside another prompt's. Whether any
        media was staged."""
        tool_result_files: list[tuple[str, str]] = []
        media: dict[str, str] = {}
        for i, source in enumerate(sources, start=1):
            dest = f"{container_dir}/turn_{i:02d}.json"
            prefix = result_file_prefix + (f"turn_{i:02d}_" if len(sources) > 1 else "")
            if source.atif:
                text, files = await asyncio.to_thread(self._atif_turn_content, source, documents, trajectory_filter,
                                                      prefix)
                media.update(await asyncio.to_thread(documents.staged_media, source))
            elif trajectory_filter is not None:
                text, files = await asyncio.to_thread(self._filter_trajectory_content, source.url, trajectory_filter,
                                                      prefix)
            else:
                await sandbox.write_file_from_object(source.url, dest, **into_container(container))
                continue
            await sandbox.write_file_from_text(text, dest, **into_container(container))
            tool_result_files.extend(files)
        for path, url in media.items():
            await sandbox.write_file_from_object(url, f"{container_dir}/{path}", **into_container(container))
        if tool_result_files:
            await self._load_tool_result_files(sandbox, tool_result_files, container)
        logger.info(f"Loaded {len(sources)} turns ({sum(s.atif for s in sources)} atif/1) into {container_dir}, "
                    f"{len(media)} media files, {len(tool_result_files)} tool-result files")
        return bool(media)

    def _atif_note(self, sources: list[TurnSource], trajectory_filter: Optional[TrajectoryFilter], *,
                   media: bool) -> str:
        """What the agent judge is told of the turn files ``_stage_atif_turns`` wrote: which are ATIF and how media
        paths in them resolve."""
        names = [f"turn_{i:02d}.json" for i in range(1, len(sources) + 1)]
        if len(names) == 1:
            held = f"one file, {names[0]}, the turn being graded"
        else:
            held = (f"{len(names)} files named {names[0]} … {names[-1]}, one per conversation turn, in chronological "
                    "order; read every file, in order, to judge the full conversation, since actions the agent took in "
                    "earlier turns count")
        atif = [name for name, source in zip(names, sources) if source.atif]
        subject = (f"{atif[0]} is" if len(atif) == 1 else "Each file is" if len(atif) == len(names)
                   else f"Each of {', '.join(atif)} is")
        compacted = trajectory_filter is not None and trajectory_filter.compaction_type == CompactionType.DEFAULT
        what = ("a compacted event list made from its turn's ATIF (Agent Trajectory Interchange Format) document."
                if compacted else "an ATIF (Agent Trajectory Interchange Format, v1.8) document holding its turn "
                "alone, its steps numbered from 1.")
        where = (" A media path in a turn file, or in a tool-result file it names (media/<sha256>.<ext>), is relative "
                 "to this directory." if media else "")
        return self._ATIF_FILES_NOTE.format(held=held, atif=f"{subject} {what}", media=where)

    def _atif_turns_text(self, sources: list[TurnSource], trajectory_filter: Optional[TrajectoryFilter],
                         documents: AtifDocuments) -> str:
        """``_merge_per_turn_text`` by each turn's label: an atif/1 turn's view, or its DEFAULT compaction."""
        parts = []
        for i, source in enumerate(sources, start=1):
            if source.atif:
                text, _ = self._atif_turn_content(source, documents, trajectory_filter, f"turn_{i:02d}_")
            elif trajectory_filter is not None:
                text, _ = self._filter_trajectory_content(source.url, trajectory_filter, f"turn_{i:02d}_")
            else:
                text = self._read_trajectory_text(source.url)
            parts.append(f"===== Turn {i} =====\n{text}")
        return "\n\n".join(parts)

    async def _prompt_llm_judge(
        self,
        eval_prompt: str,
        *,
        model: str,
        context: TaskStepContext,
        image_blocks: Optional[list[dict]] = None,
        system: Optional[str] = None,
        cached_prefix: Optional[str] = None,
    ) -> dict:
        """Direct judge — no agent boot, no tools — through core's one model call (``config.model_call``). Returns
        ``response`` and ``trajectory_object_url`` (None), and the call's record: its ``usage`` as the response carried
        it, the ``model`` called, the ``endpoint_host`` it reached, its cost's keys, ``cost_usd`` what the endpoint
        billed or else LiteLLM's price map's figure, and under the run's judge record ``judge_input``, the reference to
        what it was sent. A request that got no answer goes in that record here (``_record_failed_call``); the answered
        one the step records from what this returns (``_record_direct_call``), so an override that answers itself
        is recorded too.

        When ``image_blocks`` are provided the user message becomes multimodal (text + images); otherwise it stays
        a plain string. ``system`` is sent as a system message first. ``cached_prefix`` is the start of
        ``eval_prompt`` that each of the run's calls shares: on a Claude model it is sent as its own text block,
        marked for Anthropic's prompt cache, so the calls after the first read it from the cache; a prompt that
        doesn't start with it is sent whole. The step's own calls pass neither, so their request is unchanged; a
        subclass opts in by overriding this and calling it with them."""
        overrides = context.metadata.get("user_overrides", {})
        route = model_call.resolve_route(
            model, api_key=run_api_key(ModelRole.JUDGE, overrides),
            api_base=run_endpoint(ModelRole.JUDGE, overrides) or self.default_model_api_base,
            who=f"{self.type} '{self.id}'", key_how=_JUDGE_KEY_HOW)
        text_blocks: list[dict] = [{"type": "text", "text": eval_prompt}]
        cached = bool(cached_prefix) and eval_prompt.startswith(cached_prefix or "") and _caches_prompts(model)
        if cached:
            rest = eval_prompt[len(cached_prefix or ""):]
            text_blocks = [{"type": "text", "text": cached_prefix, "cache_control": {"type": "ephemeral"}},
                           *([{"type": "text", "text": rest}] if rest else [])]
        user_content = [*text_blocks, *(image_blocks or [])] if image_blocks or cached else eval_prompt
        messages = [*([{"role": "system", "content": system}] if system else []),
                    {"role": "user", "content": user_content}]
        response_format = {
            "type": "json_schema",
            "json_schema": {
                "name": "rubrics_verification",
                "schema": self._spec().output_format["schema"],
                "strict": True,
            },
        }
        params, sent, not_sent = _direct_settings(route, self._run_values(context))
        judge = judge_usage.current()
        if judge is not None:
            judge.carried(sent, not_sent, route.endpoint_host)
        # Some endpoints reject json_schema with images. Fall back once on that exact
        # error shape; malformed JSON is handled by the outer output-retry loop.
        use_response_format = True

        last_exc: Exception | None = None
        for attempt in range(1, self.DEFAULT_MAX_RETRIES + 1):
            judge_input = None if judge is None else await judge.input({
                "messages": messages, "response_format": response_format if use_response_format else None,
                "settings": model_call.sent_params(route, params)})
            try:
                reply = await model_call.complete(route, messages, timeout=self.judge_timeout_seconds,
                                                  response_format=response_format if use_response_format else None,
                                                  settings=params)
                return {"response": reply.content, "trajectory_object_url": None, "judge_input": judge_input,
                        **reply.fields()}
            except asyncio.CancelledError as exc:
                if judge is not None:
                    _record_failed_call(judge, exc, model=model, endpoint_host=route.endpoint_host, sent=judge_input)
                raise
            except Exception as exc:
                last_exc = exc
                if judge is not None:
                    _record_failed_call(judge, exc, model=model, endpoint_host=route.endpoint_host, sent=judge_input)
                if params and model_call.refused_setting(exc):
                    raise JudgeSettingRefused(f"{model} refused the judge's "
                                              f"{sorted(key for key in _JUDGE_SETTINGS if key in sent)}: {exc}") from exc
                if image_blocks and use_response_format and _looks_like_response_format_error(exc):
                    logger.warning(
                        f"Multimodal judge call with json_schema failed for verifier "
                        f"'{self.verifier_id}' ({type(exc).__name__}: {exc}); retrying "
                        f"WITHOUT response_format (text-completion + parse)."
                    )
                    use_response_format = False
                    continue
                if attempt < self.DEFAULT_MAX_RETRIES:
                    logger.warning(f"LLM judge attempt {attempt}/{self.DEFAULT_MAX_RETRIES} failed ({type(exc).__name__}: {exc}), retrying...")
                else:
                    logger.error(f"LLM judge failed after {self.DEFAULT_MAX_RETRIES} attempts ({type(exc).__name__}: {exc})")
        raise RuntimeError(f"LLM judge on {model} failed after {self.DEFAULT_MAX_RETRIES} attempts "
                           f"({type(last_exc).__name__}: {last_exc})") from last_exc

    async def _configure_judge_a2a(
        self,
        *,
        judge_a2a_url: str,
        judge_agent_card: dict,
        model: str,
        judge_effort: Optional[str],
        judge_max_thinking_tokens: Optional[int],
        context: TaskStepContext,
        headers: Mapping[str, str],
        endpoint_host: Optional[str] = None,
    ) -> Optional[str]:
        """Configure the judge agent through its agent-config extension; the model it took, None for one that runs its
        own. An effort or thinking budget its card doesn't take is left out and the run's judge record says so; a value
        it refuses fails the post, so the grade."""
        from agent_env.a2a_agent import A2AAgent
        from agent_env.a2a_agent import protocol

        desired_config: dict = {
            "model": model,
            "effort": judge_effort,
            "max_thinking_tokens": judge_max_thinking_tokens,
            "output_format": self._spec().output_format,
            "timeout_seconds": (self.judge_timeout_seconds + _JUDGE_TIMEOUT_MARGIN_SECONDS
                                if self.judge_timeout_retries is not None else self.judge_timeout_seconds),
            "max_turns": self.judge_max_turns,
            "task_id": context.metadata.get("task_id"),
            **self.judge_agent_config(judge_agent_card),
        }
        desired_config = {k: v for k, v in desired_config.items() if v is not None}
        config_ext = A2AAgent.find_extension(judge_agent_card, A2AAgent.EXT_AGENT_CONFIG)
        config_payload = {}
        if config_ext and desired_config:
            supported = (config_ext.get("params") or {}).get("methods", {}).get("set", {}).get("request", {}).get("supported", [])
            config_payload = {k: v for k, v in desired_config.items() if k in supported}
            if unsupported := sorted(set(self.judge_agent_config(judge_agent_card)) - set(supported)):
                logger.warning("Verifier '%s': the judge agent doesn't take %s; it runs without them",
                               self.verifier_id, unsupported)
            if config_payload:
                endpoint = (config_ext.get("params") or {}).get("endpoint", "/ext/agent-config")
                await protocol.post_agent_config(judge_a2a_url + endpoint, config_payload, headers=headers)
                logger.info(f"Set judge agent config: {list(config_payload.keys())}")
        sent = {k: config_payload[k] for k in _JUDGE_SETTINGS if k in config_payload}
        not_sent = {k: desired_config[k] for k in _JUDGE_SETTINGS if k in desired_config and k not in config_payload}
        if not_sent:
            logger.warning("Verifier '%s': the judge agent doesn't take %s; it grades without them",
                           self.verifier_id, sorted(not_sent))
        if (judge := judge_usage.current()) is not None:
            judge.carried(sent, not_sent, endpoint_host)
        # What the judge agent took; one that doesn't accept a model grades on its own.
        context.record_model(ModelRole.JUDGE.record_key, self.id, config_payload.get("model"))
        return config_payload.get("model")

    async def _invoke_judge_a2a(
        self,
        *,
        eval_prompt: str,
        judge_a2a_url: str,
        judge_agent_card: dict,
        judge_agent,
        model: Optional[str],
        usage: StepUsage,
    ) -> dict:
        """Send one evaluation prompt to an A2A judge and return its response. The turn's reported usage goes into
        ``usage`` as soon as the judge replies, a failed reply's too; a turn cut off waiting for the reply (a time
        limit, a cancel, a judge that stopped answering) goes in as a call of unknown usage."""
        from agent_env.a2a_agent import protocol

        host = getattr(judge_agent, "model_endpoint_host", None)
        sent = ({"sent": usage.agent_input(eval_prompt, getattr(judge_agent, "sandbox_id", None))}
                if isinstance(usage, JudgeUsage) else {})
        try:
            task_id, _ = await protocol.send_a2a_message(
                judge_a2a_url,
                parts=[{"kind": "text", "text": eval_prompt}],
                message_id=uuid.uuid4().hex,
                context_id=None,
                timeout_seconds=self.judge_timeout_seconds,
            )
        except (TimeoutError, asyncio.CancelledError):
            # The judge may have taken the message before its task id came back; with no id, it can't be cancelled.
            usage.cut_off_call(ModelRole.JUDGE, model=model, endpoint_host=host, **sent)
            raise
        try:
            result = await protocol.poll_a2a_task(
                judge_a2a_url,
                task_id,
                timeout_seconds=self.judge_timeout_seconds,
                poll_interval_seconds=self.DEFAULT_POLL_INTERVAL_SECONDS,
                sandbox_id=getattr(judge_agent, "sandbox_id", None),
            )
        except asyncio.CancelledError:
            usage.cut_off_call(ModelRole.JUDGE, model=model, endpoint_host=host, **sent)
            # A sibling batch failed: stop this judge too, or it keeps working on a reused judge sandbox.
            await asyncio.shield(protocol.cancel_a2a_task(judge_a2a_url, task_id))
            raise
        except protocol.AgentUnreachableError:
            usage.cut_off_call(ModelRole.JUDGE, model=model, endpoint_host=host, **sent)
            raise
        except TimeoutError as e:
            usage.cut_off_call(ModelRole.JUDGE, model=model, endpoint_host=host, **sent)
            if self.judge_timeout_retries is None:
                raise
            raise await self._judge_timed_out(str(e), judge_a2a_url, judge_agent_card, task_id, judge_agent) from e
        state = result["status"]["state"]
        status_msg = (result.get("status") or {}).get("message") or {}
        tr = protocol.TerminalResponse.from_message(status_msg)
        usage.call(ModelRole.JUDGE, tr.usage, model=model, endpoint_host=host, **sent)
        if state == "failed":
            sandbox_id = getattr(judge_agent, "sandbox_id", None)
            logger.error(
                "Judge A2A task %s failed (verifier=%s sandbox=%s error_type=%s exception=%s). "
                "Raw A2A status message: %s",
                task_id, self.verifier_id, sandbox_id,
                tr.error_type, tr.error_class, json.dumps(status_msg, default=str)[:4000],
            )
            detail = ", ".join(filter(None, [
                f"error_type={tr.error_type}" if tr.error_type else None,
                f"exception={tr.error_class}" if tr.error_class else None,
                f"task_id={task_id}",
                f"judge_sandbox={sandbox_id}" if sandbox_id else None,
            ]))
            body = agent_error_text(tr.error_message, tr.response_text)
            # Fetched here, inside execute()'s try, so it runs before the finally
            # terminates an auto-deployed judge sandbox.
            container_logs = await fetch_container_logs(judge_agent)
            if container_logs:
                logger.error(
                    "Judge container logs for failed A2A task %s (verifier=%s):\n%s",
                    task_id, self.verifier_id, container_logs,
                )
                body = f"{body}\n{container_logs}" if body else container_logs
            raise RuntimeError(f"Judge A2A task failed ({detail}): {body}")
        judge_trajectory_url = await self._fetch_judge_trajectory(
            judge_a2a_url=judge_a2a_url,
            judge_agent_card=judge_agent_card,
            a2a_server_task_id=task_id,
            sandbox_type=getattr(judge_agent, "sandbox_type", None),
            headers=judge_agent.control_headers,
        )
        return {"response": tr.response_text, "trajectory_object_url": judge_trajectory_url}

    async def _judge_timed_out(self, why: str, judge_a2a_url: str, judge_agent_card: dict, task_id: str,
                               judge_agent: Any) -> JudgeTimeoutError:
        """The error for a judge call that ran out of time, carrying the judge's trajectory so far."""
        url = await self._fetch_judge_trajectory(judge_a2a_url=judge_a2a_url, judge_agent_card=judge_agent_card,
                                                 a2a_server_task_id=task_id,
                                                 sandbox_type=getattr(judge_agent, "sandbox_type", None),
                                                 headers=judge_agent.control_headers)
        logger.warning("Verifier '%s': judge task %s ran out of its %ss (%s); its trajectory so far: %s",
                       self.verifier_id, task_id, self.judge_timeout_seconds, why, url)
        return JudgeTimeoutError(f"Judge A2A task {task_id} ran out of its {self.judge_timeout_seconds}s: {why} "
                                 f"(its trajectory so far: {url})", url)

    async def _invoke_judge_retrying_timeouts(self, *, discrepancy_log: list[dict], **kwargs: Any) -> dict:
        """``_invoke_judge_a2a``, tried again up to ``judge_timeout_retries`` times when it runs out of time; each
        timeout is logged in ``discrepancy_log`` with the trajectory the judge left."""
        retries = self.judge_timeout_retries or 0
        for attempt in range(1, retries + 2):
            try:
                return await self._invoke_judge_a2a(**kwargs)
            except JudgeTimeoutError as e:
                discrepancy_log.append({"kind": "judge_timeout", "attempt": attempt,
                                        "timeout_seconds": self.judge_timeout_seconds,
                                        "judge_trajectory_object_url": e.trajectory_object_url})
                if attempt > retries:
                    raise
        raise RuntimeError("Judge timeout retry loop exited unexpectedly")

    async def _fetch_judge_trajectory(
        self,
        *,
        judge_a2a_url: str,
        judge_agent_card: dict,
        a2a_server_task_id: str,
        sandbox_type: Optional[str],
        headers: Mapping[str, str],
    ) -> Optional[str]:
        """Best-effort capture of the judge's own reasoning trajectory, via the same
        EXT_TRAJECTORY extension `prompt_agent` uses, keyed by the A2A task id. Retries
        the fetch up to DEFAULT_MAX_RETRIES times; never raises — a fetch failure is a
        log line, not a broken run."""
        from agent_env.a2a_agent import A2AAgent

        traj_ext = A2AAgent.find_extension(judge_agent_card, A2AAgent.EXT_TRAJECTORY)
        if not traj_ext:
            return None
        if not (traj_ext.get("params") or {}).get("endpoint"):
            # Don't guess a path — the extension is self-describing precisely so callers
            # never have to assume where it lives (it may differ by judge/version).
            logger.warning(
                "Verifier '%s': judge's EXT_TRAJECTORY extension has no params.endpoint — "
                "skipping trajectory capture", self.verifier_id,
            )
            return None
        get_method, get_path = A2AAgent.operation(traj_ext, "get")
        config = get_config()
        store = transfer_store(config.get_object_store(), judge_a2a_url, judge_agent_card, sandbox_type=sandbox_type)
        prefix = store.object_url(f"{config.get_artifact_key_prefix()}judge_trajectories/verifier_id={self.verifier_id}/")
        mode = trajectory_mode(get_method, store, by="task_id", sandbox_type=sandbox_type)
        if mode is None:
            logger.warning(
                "Verifier '%s': judge advertises no trajectory get form this object store "
                "can serve — skipping trajectory capture", self.verifier_id,
            )
            return None
        # Named per call rather than by the judge's own task id, which a judge could reuse
        # to overwrite another run's trajectory.
        upload = None
        if mode == "objects":
            try:
                upload = await asyncio.to_thread(TrajectoryUpload.to, store, trajectory_object_url(prefix, store=store))
            except Exception as exc:
                logger.warning(
                    "Verifier '%s': judge trajectory grant unavailable (continuing without it): %s",
                    self.verifier_id, exc,
                )
                return None
        last_exc: Optional[Exception] = None
        for attempt in range(1, self.DEFAULT_MAX_RETRIES + 1):
            try:
                fetched = await fetch_trajectory(
                    judge_a2a_url + get_path, {"task_id": a2a_server_task_id}, upload=upload, store=store,
                    headers=headers,
                )
                return await asyncio.to_thread(store_trajectory, fetched, prefix)
            except Exception as exc:
                last_exc = exc
                if attempt < self.DEFAULT_MAX_RETRIES:
                    logger.warning(
                        "Verifier '%s': judge trajectory fetch attempt %d/%d failed (%s), retrying...",
                        self.verifier_id, attempt, self.DEFAULT_MAX_RETRIES, exc,
                    )
        logger.warning(
            "Verifier '%s': judge trajectory fetch failed after %d attempts (continuing without it): %s",
            self.verifier_id, self.DEFAULT_MAX_RETRIES, last_exc,
        )
        return None

    async def _judge_directly(self, prompt: str, *, model: str, context: TaskStepContext,
                              image_blocks: Optional[list[dict]], usage: StepUsage) -> dict:
        """One direct judge call, its usage in ``usage``: what it answered, or, when a cancel or a time limit stopped
        it, a call of unknown usage. Under a judge's record (``JudgeUsage``), each request that failed or was cancelled
        is already in it, with what it was sent, from ``_prompt_llm_judge`` itself."""
        try:
            if image_blocks:
                data = await self._prompt_llm_judge(prompt, model=model, context=context, image_blocks=image_blocks)
            else:
                data = await self._prompt_llm_judge(prompt, model=model, context=context)
        except BaseException as exc:
            if not isinstance(usage, JudgeUsage) and model_call.cut_off(exc):
                usage.cut_off_call(ModelRole.JUDGE, model=model, endpoint_host=None, reported_by=ReportedBy.PROVIDER)
            raise
        self._record_direct_call(usage, data, model=model)
        return data

    @staticmethod
    def _record_direct_call(usage: StepUsage, data: dict, *, model: str) -> None:
        """One direct judge call's usage in the step's ``judge`` entry, as the response carried it, costed as the one
        call it is, as ``model_call`` costed it: the endpoint's bill when it sent one, with or without token counts,
        else its tokens at the long-context tier they passed. In a judge's record, with what it was sent."""
        read = model_call.reply_usage(data.get("usage"), data.get("service_tier"))
        if data.get("reported_cost_usd") is not None:
            read = replace(read or Usage(), cost_usd=data["reported_cost_usd"])
        extra = ({"cost": {key: data[key] for key in Cost.KEYS if key in data}, "sent": data.get("judge_input")}
                 if isinstance(usage, JudgeUsage) else {})
        usage.call(ModelRole.JUDGE, read, model=data.get("model") or model, endpoint_host=data.get("endpoint_host"),
                   reported_by=ReportedBy.PROVIDER, one_call=True, **extra)

    async def _run_judge_with_output_retries(
        self,
        *,
        eval_prompt: str,
        context: TaskStepContext,
        model: str,
        judge_a2a_url: Optional[str],
        judge_agent_card: dict,
        judge_agent,
        judge_effort: Optional[str],
        judge_max_thinking_tokens: Optional[int],
        use_agent_judge: bool,
        criteria: list[dict],
        usage: StepUsage,
        image_blocks: Optional[list[dict]] = None,
        reject_bulk_verdicts: bool = False,
    ) -> tuple[list[dict], int, list[dict], Optional[str]]:
        """Invoke the judge, retrying with corrective feedback when output ids/count are wrong and, with
        ``reject_bulk_verdicts``, when the rows read as bulk verdicts (kept, and logged, on the last attempt). Each
        call's usage goes into ``usage``, the step's.

        ``use_agent_judge`` is the run-resolved value (passed in, not read off self — see execute()).
        """
        spec = self._spec()
        prompt = eval_prompt
        discrepancy_log: list[dict] = []
        judge_trajectory_url: Optional[str] = None
        agent_model: Optional[str] = None

        if use_agent_judge:
            if not judge_a2a_url:
                raise RuntimeError("Judge A2A URL is required when use_agent_judge=True")
            agent_model = await self._configure_judge_a2a(
                judge_a2a_url=judge_a2a_url,
                judge_agent_card=judge_agent_card,
                model=model,
                judge_effort=judge_effort,
                judge_max_thinking_tokens=judge_max_thinking_tokens,
                context=context,
                headers=judge_agent.control_headers,
                endpoint_host=getattr(judge_agent, "model_endpoint_host", None),
            )

        for attempt in range(1, self.DEFAULT_MAX_RETRIES + 1):
            judge_usage.attempt(attempt)
            if use_agent_judge:
                data = await self._invoke_judge_retrying_timeouts(
                    discrepancy_log=discrepancy_log,
                    eval_prompt=prompt,
                    judge_a2a_url=judge_a2a_url,
                    judge_agent_card=judge_agent_card,
                    judge_agent=judge_agent,
                    model=agent_model,
                    usage=usage,
                )
            else:
                data = await self._judge_directly(prompt, model=model, context=context, image_blocks=image_blocks,
                                                  usage=usage)

            logger.info(f"Judge response: {data['response'][:200]}...")
            judge_trajectory_url = data.get("trajectory_object_url")

            results, discrepancy = spec.diagnose_response(data["response"], criteria)
            if discrepancy is None:
                assert results is not None
                bulk = _bulk_verdicts(results) if reject_bulk_verdicts else None
                if bulk is None or attempt == self.DEFAULT_MAX_RETRIES:
                    if bulk is not None:
                        discrepancy_log.append({**bulk, "accepted": True})
                    return results, attempt - 1, discrepancy_log, judge_trajectory_url
                logger.warning(
                    "Judge returned bulk verdicts (attempt %d/%d, verifier_id=%s): %d/%d rows share %r, %d short",
                    attempt, self.DEFAULT_MAX_RETRIES, self.verifier_id, bulk["shared_count"], bulk["rows"],
                    bulk["shared_justification"][:_BULK_LOGGED_EXCERPT_CHARS], bulk["short_count"],
                )
                discrepancy_log.append(bulk)
                prompt = _bulk_verdicts_correction(eval_prompt, bulk)
                continue

            logger.warning(
                "Judge rubric output discrepancy (attempt %d/%d, verifier_id=%s): %s",
                attempt,
                self.DEFAULT_MAX_RETRIES,
                self.verifier_id,
                discrepancy,
            )
            discrepancy_log.append(discrepancy.to_dict())
            if attempt == self.DEFAULT_MAX_RETRIES:
                if discrepancy.non_finite_score_ids or discrepancy.row_problems:
                    raise ValueError(f"Judge output invalid after {attempt} attempts: {discrepancy}")
                raise ValueError(
                    f"Judge returned {discrepancy.returned_count} results but expected "
                    f"{discrepancy.expected_count} criteria"
                )

            prompt = spec.format_correction_prompt(
                eval_prompt=eval_prompt,
                previous_response=data["response"],
                discrepancy=discrepancy,
            )

        raise RuntimeError("Judge output retry loop exited unexpectedly")

    def _build_eval_prompt(
        self,
        *,
        agent_prompt: str,
        agent_response: str,
        criteria_json: str,
        trajectory_path: Optional[str] = None,
        trajectory_inline: Optional[str] = None,
        loaded_artifacts: Optional[list[dict]] = None,
        image_blocks: Optional[list[dict]] = None,
        per_criterion_frames: bool = False,
        context_facts: Optional[list[tuple[str, str]]] = None,
        run_context: Optional[Run] = None,
        extra_sections: Sequence[str] = (),
    ) -> str:
        """``context_facts`` are rendered ``(label, value)`` pairs (``resolve_context_facts``); ``image_blocks``
        are the blocks attached to the judge message, labels included when ``per_criterion_frames``;
        ``extra_sections`` are ``judge_prompt_sections``', after the run context."""
        spec = self._spec()
        # Only the rubric_evidence templates have this placeholder; the others ignore the argument.
        checks_instruction = evidence_checks_instruction(has_policy=bool(self.grading_policy_prompt))
        if trajectory_path is not None:
            base = spec.prompt_template_path.substitute(
                agent_prompt=agent_prompt,
                agent_response=agent_response,
                criteria_json=criteria_json,
                trajectory_path=trajectory_path,
                checks_instruction=checks_instruction,
            )
        elif trajectory_inline is not None:
            base = spec.prompt_template_inline.substitute(
                agent_prompt=agent_prompt,
                agent_response=agent_response,
                criteria_json=criteria_json,
                trajectory_content=trajectory_inline,
                checks_instruction=checks_instruction,
            )
        else:
            base = spec.prompt_template_no_trajectory.substitute(
                agent_prompt=agent_prompt,
                agent_response=agent_response,
                criteria_json=criteria_json,
                checks_instruction=checks_instruction,
            )
        if loaded_artifacts:
            base += "\n\n" + self._build_loaded_artifacts_block(loaded_artifacts)
        if run_context is not None and self.run_context_for_judge:
            base += "\n\n" + render_run_context(run_context, self.run_context_for_judge,
                                                 message_max_chars=self.RUN_CONTEXT_MESSAGE_MAX_CHARS,
                                                 firings_max=self.RUN_CONTEXT_FIRINGS_MAX)
        for section in extra_sections:
            base += "\n\n" + section
        if context_facts:
            # Facts before the policy: they are inputs, the policy is how to read them.
            base += "\n\n## Context facts\n" + self._CONTEXT_FACTS_LEAD + "\n" + "\n".join(
                f"- {label}: {value}" for label, value in context_facts)
        if self.grading_policy_prompt:
            base += "\n\n## Grading policy\n" + self.grading_policy_prompt.strip()
        if image_blocks:
            # Images are attached to the judge message separately; tell it how to use them.
            n = _image_count(image_blocks)
            if per_criterion_frames:
                base += per_criterion_grounding(n, cites_evidence=spec.cites_evidence)
            else:
                base += SCREENSHOT_GROUNDING.format(n=n)
        return base

    @staticmethod
    def _build_loaded_artifacts_block(entries: list[dict]) -> str:
        lines = [
            "## Files Available For Inspection",
            "",
            "The following file artifacts have been pre-loaded into your container so you can verify the agent's claims about files:",
            "",
        ]
        for e in entries:
            dest = (e.get("destination_path") or "/tmp/file_artifacts").rstrip("/")
            artifact_id = e.get("id") or "<unknown>"
            raw_files = e.get("files") or []
            file_names = list(raw_files.keys()) if isinstance(raw_files, dict) else list(raw_files)
            if file_names:
                preview = ", ".join(file_names[:8])
                if len(file_names) > 8:
                    preview += f", ... ({len(file_names)} files total)"
                lines.append(f"- `{artifact_id}` at `{dest}/` — contains: {preview}")
            else:
                lines.append(f"- `{artifact_id}` at `{dest}/`")
        lines += [
            "",
            "When the criteria reference files the agent produced, claimed to produce, or operates on, "
            "inspect these locations using Bash (`ls`, `cat`, `find`, `grep`, `wc -c`, `file`) or Read tools. "
            "The agent may have written files in nested subdirectories — use `find` to search recursively. "
            "Do not rely solely on the agent's response text — verify against the actual files when possible.",
        ]
        return "\n".join(lines)


def is_rubrics_verifier(step_or_config: TaskStep | dict[str, Any]) -> bool:
    """Whether a step, or a stored step (its dict, its ``type`` looked up in the step registry), is a rubrics_verifier
    or a subclass of one, such as always_on_agent_verifier: what code that would check the type string asks instead,
    so the subclasses count. A dict of an unknown type is not one."""
    if isinstance(step_or_config, dict):
        from agent_env.task_step.registry import get_task_step_registry  # its built-ins import this module

        cls = get_task_step_registry().get(step_or_config.get("type"))
    else:
        cls = type(step_or_config)
    return isinstance(cls, type) and issubclass(cls, RubricsVerifierTaskStep)
