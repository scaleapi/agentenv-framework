"""The user_interaction_grading step: after a run with the built-in user sim, a judge reads the run from the user's
side and logs what went wrong for them and when; the step's score, the user interaction score, is computed from that
log. It grades how working with the assistant went for its user, not whether the job got done (the task's end-state
checks grade that, so read the two together), and is recorded only: ``can_be_reward`` is False, so it is never the
task's reward (an aggregate_verifiers step may still read it), it never fails the task and it decides no verdict. A
task writer adds it after the run's user_sim_judge (only a run whose user sim that judge checked and found didn't slip
is graded) and rate_user_satisfaction (whose lines say what a 5, a 3 and a 1 mean to this user).

It is a rubrics_verifier (``RubricsVerifierTaskStep``), as user_sim_judge is, with its own context, its own answer
format (``user_interaction_log``) and its own score. What a task can set on it, beyond every step's ``id``, ``type``,
``version``, ``depends_on``, ``fail_task_on_error`` (false unless set: a judge that can't answer is a failed grade,
never a failed task) and ``retry_config`` (``SETTINGS``):

- ``run_step_id``, required: the always_on or prompt_agent step whose run it grades;
- ``judge_model``: unset, rubrics_verifier's default: the run's ``judge_model`` override, then the config's judge model;
- ``effort`` and ``max_thinking_tokens``: the judge's, as for every rubrics_verifier (a run's ``judge_effort`` and
  ``judge_max_thinking_tokens`` override them);
- ``grading_policy_prompt``: rules of the task's own, which rubrics_verifier puts after the run ("## Grading policy"),
  such as what a test harness asks the assistant to end its reports with;
- ``judge_timeout_seconds``: unset, rubrics_verifier's;
- ``verifier_id`` and ``min_passing_score`` (0.5, a 3 out of 5, unless set): the grade's, which nothing gates on.

The rest is fixed, and a task that sets it is refused when it loads (``PINNED``): the direct judge, no trajectory, this
format and one call for the whole run. A run's ``use_agent_judge``, ``judge_batch_size``, ``grade_up_to_turn`` or
trajectory filter doesn't change that either (``RUN_FIXED``): the judge's rules are its system message, which an agent
judge isn't sent. The model call, its key and base, its retries and its record (``judge_calls``) are rubrics_verifier's.
An answer the log can't take (``judge_output_format.user_interaction_log_problems``) is asked again with what was wrong
(the entry's ``judge_output_discrepancies``), ``DEFAULT_MAX_RETRIES`` tries in all, after which the grade fails with no
score.

What the judge reads is what the user saw, read as user_sim_judge reads it (``user_sim_judge.find_run``): the user sim's
instructions rebuilt from its record and checked against its ``prompt_sha256``, and every check-in, what the user sim
was sent (the assistant's messages and the user's notifications) and how it answered. From the run's
rate_user_satisfaction entry it takes the rating's lines, and what the user read only after the last check-in, which is
one more check-in (``read_at_end``). Messages the task sent for the user at set times are marked scheduled
(``user_interaction_grading_core.mark_scheduled``): the opening request, and an always_on run's scripted lines
(``user_sim_judge.scripted_user_lines``), so a scripted "any update?" is never taken for the user chasing; the entry's
``scheduled`` lists them. It never sees the user's accounts, so it never checks whether what the assistant said
happened: the task's end-state checks do.

What the assistant could know is judged from what it was told: the run step's ``system_prompt``, read when the task
loads (as user_sim_judge reads the task's graders; ``seeded_from`` keeps it), with the run's seed filled in
(``task.substitute_seed``). A person's rule its instructions don't give, and the user hasn't said, binds it only when
they lead to it. A step built outside a task, or a run step with no system prompt, judges as if the user sim's rules and
should-already-know lines were in its notes, and the entry's ``assistant_instructions`` says which.

One call answers for the whole run (``user_interaction_grading_core``): every action the assistant reported and every
question or request it put to the user, then every incident at the check-in where the user could first see it, and the
end outcome, which is recorded and costs nothing. The step's score is the log's 1-5 score as 0-1
(``user_interaction_grading_core.normalized``); its rows, one per dimension, each weigh 0. Its entry keeps ``score``
(that 0-1 score, as every verifier's entry has it) and ``score_1_5``; the score's parts (``incident_cost``, ``lost``,
``tally``, ``free``, and ``curve``, the 1-5 score after each check-in) and the ``weights`` they were computed with; the
end ``outcome`` as the user was told it; the run's details; and the whole ``log``, which the grade's copy of the entry
keeps in the object store when it's large, as every verifier's output.

A run isn't graded, but skipped, when it ended on an error (but for an always_on run its agent's own failure ended,
graded as user_sim_judge judges it), when its user sim never read or it has no check-ins, and unless every
user_sim_judge of it judged it and found its user sim didn't slip (``user_sim_judge.user_sim_errors``:
``user_sim_error`` no). That is each user_sim_judge of the run the task has, found when it loads: one that failed left
only a failed grade, and one that never ran no grade, so neither left a verdict, and the run is skipped. When the task
loads it is refused without ``run_step_id``, when that step isn't an always_on or prompt_agent step the built-in user
sim plays, when this step comes before it, when the task has no user_sim_judge of the run, and when this step doesn't
depend on the run, on each user_sim_judge of it and on each rate_user_satisfaction of it.
"""
from __future__ import annotations

import asyncio
import copy
import logging
from dataclasses import dataclass
from typing import Any, ClassVar, Optional

from agent_env.entity.scopes import FieldScope
from agent_env.task_step.context import PromptResponse, StepContextError, TaskStepContext
from agent_env.task_step.task_step import TaskStep, TaskStepDependency
from agent_env.task_step.task_steps.always_on_ends import ended_on_agent_failure
from agent_env.task_step.task_steps.agent.user_sim_common import SATISFACTION_KEY
from agent_env.task_step.task_steps.verifiers import user_interaction_grading_core as core
from agent_env.task_step.task_steps.verifiers.judge_utils.judge_output_format import JudgeOutputFormat
from agent_env.task_step.task_steps.verifiers.rubrics_verifier import RubricsVerdict, RubricsVerifierTaskStep
from agent_env.task_step.task_steps.verifiers.scoring import ScoreAggregator
from agent_env.task_step.task_steps.verifiers.user_sim_judge import (
    ALWAYS_ON,
    UserSimJudge,
    answered_calls,
    find_run,
    load_stored,
    scripted_user_lines,
    user_sim_errors,
)
from agent_env.task_step.task_steps.verifiers.user_sim_judge_core import UserSimRun
from agent_env.task_step.task_steps.verifiers.verifier import (
    GRADES_KEY,
    Verification,
    VerifierStatus,
    VerifierTaskStep,
)

logger = logging.getLogger(__name__)

# The step's own settings: what a task may set on it, beyond every step's (id, type, version, depends_on ...).
SETTINGS = ("run_step_id", "judge_model", "effort", "max_thinking_tokens", "grading_policy_prompt",
            "judge_timeout_seconds")
DEFAULT_MIN_PASSING_SCORE = 0.5  # a 3 out of 5: "fine"
LOG_ID = "log"  # the one criterion the judge answers: the whole run's log
# rubrics_verifier settings the step fixes, with the value it fixes them at: a task may give only that value.
PINNED: dict[str, Any] = {
    "use_trajectory": False, "use_agent_judge": False, "output_format": JudgeOutputFormat.USER_INTERACTION_LOG.value,
    "score_aggregator": ScoreAggregator.ALL_PASS.value, "fail_task_when_not_passing": False,
    "include_prior_prompts": False,
    **dict.fromkeys(("criteria", "prompt_id", "default_model", "default_model_api_base", "agent_name",
                     "trajectory_filter", "judge_a2a_agent_id", "judge_sandbox_type", "context_facts_for_judge",
                     "grade_up_to_turn", "run_context_for_judge", "judge_batch_size", "judge_batch_concurrency",
                     "judge_samples", "min_judge_agreement", "judge_timeout_retries", "judge_max_turns"))}
# What a run's overrides can't change (``_run_values``): the direct judge, whose system message holds the rules; one
# call for the whole run; no trajectory.
RUN_FIXED: dict[str, Any] = {"use_agent_judge": False, "judge_batch_size": None, "grade_up_to_turn": None,
                             "trajectory_filter": None}


@dataclass(frozen=True)
class _ThisRun:
    """One run's judging, held by the run's own copy of the step, never by the step a task shares across runs: the
    judge's system message, the run as it reads it with what to answer, and the run's check-in numbers."""
    system: str
    text: str
    check_ins: tuple[int, ...]


class UserInteractionGrading(RubricsVerifierTaskStep):
    type: ClassVar[str] = "user_interaction_grading"
    entity_refs = ()
    context_paths = ()
    # The judge's effort and thinking budget are the user's setup, as rubrics_verifier scopes them; the rest is fixed.
    field_scopes = {**TaskStep.field_scopes, **dict.fromkeys(("effort", "max_thinking_tokens"), FieldScope.USER)}
    can_be_reward: ClassVar[bool] = False

    def __init__(self, id: str, version: Optional[int], *, run_step_id: Optional[str],
                 judge_model: Optional[str] = None, effort: Optional[str] = None,
                 max_thinking_tokens: Optional[int] = None, grading_policy_prompt: Optional[str] = None,
                 judge_timeout_seconds: Optional[int] = None, depends_on: Optional[list[TaskStepDependency]] = None,
                 fail_task_on_error: bool = False, verifier_id: Optional[str] = None,
                 score_aggregator: Optional[ScoreAggregator | str] = None, min_passing_score: Optional[float] = None):
        super().__init__(
            id, version, criteria=[], prompt_id=None, default_model=judge_model, verifier_id=verifier_id or id,
            effort=effort, max_thinking_tokens=max_thinking_tokens, use_agent_judge=False, use_trajectory=False,
            judge_timeout_seconds=judge_timeout_seconds, output_format=JudgeOutputFormat.USER_INTERACTION_LOG,
            grading_policy_prompt=grading_policy_prompt, depends_on=depends_on, fail_task_on_error=fail_task_on_error,
            score_aggregator=score_aggregator,
            min_passing_score=DEFAULT_MIN_PASSING_SCORE if min_passing_score is None else min_passing_score)
        self.run_step_id = run_step_id
        self.judge_model = judge_model  # None: rubrics_verifier's default, the config's judge model
        self._assistant_prompt: Optional[str] = None  # the run step's system_prompt, read when the task loads
        # The step ids of the task's user_sim_judges of the run, found when it loads: each must have judged the run (its
        # grade says so, as a verifier id needn't be the same each time the task loads). None for a step built outside
        # a task: then only the verdicts on the run are read.
        self._judges: Optional[tuple[str, ...]] = None
        self._run: Optional[_ThisRun] = None

    # ---- settings ----------------------------------------------------------------------------------------------
    def config_problems(self) -> list[str]:
        problems = super().config_problems()
        where = f"{self.type} '{self.id}'"
        if not isinstance(self.run_step_id, str) or not self.run_step_id.strip():
            problems.append(f"{where}: run_step_id must name the always_on or prompt_agent step to grade")
        if self.judge_model is not None and (not isinstance(self.judge_model, str) or not self.judge_model.strip()):
            problems.append(f"{where}: judge_model must be a model name")
        t = self.judge_timeout_seconds
        if isinstance(t, bool) or not isinstance(t, (int, float)) or t <= 0:
            problems.append(f"{where}: judge_timeout_seconds must be a number of seconds, more than 0")
        if self.grading_policy_prompt is not None and not isinstance(self.grading_policy_prompt, str):
            problems.append(f"{where}: grading_policy_prompt must be text")
        return problems

    def task_problems(self, steps: list[TaskStep]) -> list[str]:
        """The run it grades must be an always_on or prompt_agent step's, played by a built-in user sim, and come before
        it. The task must have a user_sim_judge of that run, and this step must run after the run, after each
        user_sim_judge of it, so a run the user sim spoiled is never graded, and after each rate_user_satisfaction of
        it, for the rating's lines."""
        from agent_env.task.task import _ancestor_ids, _dependency_ids  # here: the task module imports the steps
        from agent_env.task_step.task_steps.agent.rate_user_satisfaction import (
            RateUserSatisfactionTaskStep,
            plays_built_in_user_sim,
            run_step_of,
        )

        run, found = run_step_of(self, steps, does="grade")
        if run is None:
            return found
        self._assistant_prompt = getattr(run, "system_prompt", None) or None
        where = f"{self.type} '{self.id}'"
        if steps.index(run) > steps.index(self):
            found.append(f"{where} comes before step '{run.id}', the run it grades; put it after")
        if not plays_built_in_user_sim(run, steps):
            found.append(f"{where}: the user of {run.type} step '{run.id}' isn't a user sim a deploy_user_sim_agent "
                         "step deploys; it grades only the built-in user sim's run")
        of_run = [s for s in steps if isinstance(s, (UserSimJudge, RateUserSatisfactionTaskStep))
                  and run_step_of(s, steps)[0] is run]
        self._judges = tuple(s.id for s in of_run if isinstance(s, UserSimJudge))
        if not self._judges:
            found.append(f"{where}: the task has no user_sim_judge of '{run.id}'; add one and depend on it, so a run "
                         "the user sim spoiled is never graded")
        ancestors = _ancestor_ids(self.id, _dependency_ids(steps))
        needs = [(run, "the run it grades")] + [
            (s, "so a run the user sim spoiled is never graded" if isinstance(s, UserSimJudge)
             else "for the rating's lines and what the user read last") for s in of_run]
        for step, why in needs:
            if step.id not in ancestors:
                found.append(f"{where}: it must depend on '{step.id}' ({step.type}), {why}")
        return found

    def seeded_from(self, written: UserInteractionGrading) -> None:
        """This step is ``written`` with the run's seed filled in (``substitute_seed_in_steps``): keep what ``written``
        read from the task when it loaded, what the assistant was told (the seed is filled in when it's read) and the
        run's user_sim_judges."""
        self._assistant_prompt = written._assistant_prompt
        self._judges = written._judges

    def criterion_rows(self) -> Optional[int]:
        return len(core.DIMENSIONS)

    def to_dict(self) -> dict:
        base = VerifierTaskStep.to_dict(self)  # not rubrics_verifier's: the step fixes its other settings (PINNED)
        base.pop("min_passing_score", None)
        if self.min_passing_score != DEFAULT_MIN_PASSING_SCORE:
            base["min_passing_score"] = self.min_passing_score
        base.update({k: getattr(self, k) for k in SETTINGS if getattr(self, k) is not None})
        if self.judge_timeout_seconds == self.DEFAULT_JUDGE_TIMEOUT_SECONDS:
            base.pop("judge_timeout_seconds")
        return base

    @classmethod
    def from_dict(cls, data: dict) -> UserInteractionGrading:
        if pinned := [k for k, v in PINNED.items() if k in data and data[k] != v]:
            them = "them" if len(pinned) > 1 else "it"
            raise ValueError(
                f"{cls.type} '{data.get('id')}': {', '.join(pinned)} can't be set on it, as it fixes {them} "
                f"({', '.join(f'{k}={PINNED[k]!r}' for k in pinned)}). Remove {them}; its settings are "
                f"{', '.join(SETTINGS)}.")
        base = {**cls._base_from_dict(data), "fail_task_on_error": data.get("fail_task_on_error", False)}
        return cls(**base, run_step_id=data.get("run_step_id"), **{k: data[k] for k in SETTINGS[1:] if k in data})

    def verifier_settings(self, context: TaskStepContext) -> dict[str, Any]:
        settings = super().verifier_settings(context)
        settings.pop("score_aggregator", None)  # the score is the log's, not an aggregate of its rows
        return settings

    def _run_values(self, context: TaskStepContext) -> dict[str, Any]:
        """rubrics_verifier's, with what a run can't change here (``RUN_FIXED``)."""
        return {**super()._run_values(context), **RUN_FIXED}

    def _recorded_values(self, context: TaskStepContext) -> dict[str, Any]:
        """rubrics_verifier's, but the criteria, which each run's log replaces, and the trajectory filter: its judge
        reads no trajectory."""
        values = super()._recorded_values(context)
        return {k: v for k, v in values.items() if k not in ("criteria", "trajectory_filter")}

    # ---- the run -----------------------------------------------------------------------------------------------
    async def verify(self, context: TaskStepContext) -> Verification:
        problems = self.config_problems()
        if problems:
            raise ValueError("; ".join(problems))
        found = find_run(context, self.run_step_id, f"{self.type} '{self.id}'", does="grade")
        entry: dict[str, Any] = {"run_step_id": found.step_id, "run_kind": found.kind,
                                 "judge_model": self._judge_model(context)}
        skipped = found.skipped or _unchecked(user_sim_errors(context, found.step_id), found.step_id, self._judges,
                                              context.metadata.get(GRADES_KEY) or {})
        if skipped:
            return self._skip(skipped, entry)
        if found.response is None:
            raise StepContextError(f"{self.type} '{self.id}': step '{found.step_id}' left no prompt response")
        run, about = await found.read(context)
        entry.update(user_sim=about["user_sim"], instructions=about["instructions"], turns=len(run.turns),
                     notes=list(run.notes))
        if not run.turns:
            return self._skip("the user sim never read: the run has no check-ins", entry)
        satisfaction, unread, read_at = await self._rating(context, found.step_id, entry)
        run = core.with_final_read(run, unread, read_at)  # what the user read after the last check-in, as one more
        entry["read_at_end"] = len(run.turns) - entry["turns"]
        scripted = await asyncio.to_thread(scripted_user_lines, found.record) if found.kind == ALWAYS_ON else []
        run, scheduled = core.mark_scheduled(run, scripted)
        entry["scheduled"] = [{"check_in": n, "text": text} for n, text in scheduled]
        told = self._told(context)
        entry["assistant_instructions"] = "shown" if told else "unknown: the user sim's rules taken as in its notes"

        judge = copy.copy(self)  # this run's own copy: the step is shared by every run of the task
        judge.prompt_id = found.response.prompt_id
        judge._run = _ThisRun(system=core.system_text(told is not None), text=core.run_prompt(run, satisfaction, told),
                              check_ins=tuple(t.n for t in run.turns))
        known_tags = set(run.tagged_lines or {}) | set(satisfaction or {})
        return self._finish(await judge._judged(context), entry, run, known_tags, told)

    def _finish(self, judged: RubricsVerdict, entry: dict, run: UserSimRun, known_tags: set[str],
                told: Optional[str]) -> Verification:
        """The log the judge's answer makes and the score computed from it, with the run's details and
        rubrics_verifier's record of the call (``format``, and ``judge_output_retries`` and
        ``judge_output_discrepancies`` when it was asked again)."""
        [answered] = judged.criteria
        ledger = core.Ledger()
        core.apply_run(ledger, answered["answer"], run, known_tags, told)
        scored = core.score(ledger, [t.n for t in run.turns])
        outcome = (ledger.outcome or {}).get("outcome")
        output = {**judged.output, **entry, **answered_calls(), "score_1_5": scored["score"],
                  **{k: scored[k] for k in ("incident_cost", "lost", "tally", "free", "curve")},
                  "outcome": outcome, "incidents": len(ledger.incidents), "problems": len(ledger.problems),
                  "weights": core.WEIGHTS, "log": ledger.to_dict()}
        logger.info(f"{self.type} '{self.id}': {entry['run_kind']} '{entry['run_step_id']}' scored {scored['score']} "
                    f"from {len(ledger.incidents)} incidents, outcome {outcome}")
        return Verification(criteria=_rows(scored), score=core.normalized(scored["score"]), output=output)

    def _skip(self, why: str, entry: dict) -> Verification:
        logger.warning(f"{self.type} '{self.id}': skipped, {why}")
        return Verification(skipped=why, output=entry)

    def _told(self, context: TaskStepContext) -> Optional[str]:
        """What the assistant was told, its run step's system prompt read when the task loaded, with the run's seed
        filled in as the run step got it; None when it isn't known."""
        from agent_env.task.task import substitute_seed  # here: the task module imports the steps

        return substitute_seed(self._assistant_prompt, context.metadata.get("seed") or {}) or None

    async def _rating(self, context: TaskStepContext, step_id: str,
                      entry: dict) -> tuple[Optional[dict[str, str]], Optional[list[dict]], Optional[str]]:
        """From the run's rate_user_satisfaction entry: its lines (S1...), and what the user read only after the last
        check-in, from the rating's stored ask, with when they read it. None of them without a rating; its lines alone
        when the ask can't be read (said in the entry's ``notes``)."""
        rating = (context.metadata.get(SATISFACTION_KEY) or {}).get(step_id) or {}
        if not rating:
            entry["notes"].append("the run has no rate_user_satisfaction entry: no rating lines, and nothing read "
                                  "after the last check-in")
            return None, None, None
        unread = read_at = None
        if rating.get("object_url"):
            try:
                stored = await asyncio.to_thread(load_stored, rating["object_url"])
                unread, read_at = (stored.get("read") or {}).get("assistant_messages") or [], core.read_time(stored)
            except Exception as e:
                entry["notes"].append(f"the rating's stored ask could not be read ({type(e).__name__}): what the user "
                                      "read after the last check-in isn't shown")
        return rating.get("tagged_lines") or None, unread, read_at

    # ---- rubrics_verifier's hooks, on the run's own copy ---------------------------------------------------------
    def _this(self) -> _ThisRun:
        if self._run is None:
            raise RuntimeError(f"{self.type} '{self.id}': the judge's hooks run only on a run's own copy of the step")
        return self._run

    def _resolved_criteria(self, context: TaskStepContext) -> list[dict]:
        """One criterion, the whole run's log, with the run's check-in numbers, which every turn it names must be."""
        return [{"id": LOG_ID, "check_ins": list(self._this().check_ins)}]

    def _judges_failed_run(self, context: TaskStepContext, prompt_response: PromptResponse) -> bool:
        """A run ``find_run`` didn't skip for its error is graded, as user_sim_judge judges it: an always_on run its
        agent's own failure ended. rubrics_verifier's call would otherwise skip it as a ``prompt_error``."""
        return ended_on_agent_failure(context.metadata, prompt_response.step_id)

    async def judge_trajectory_content(self, context: TaskStepContext, prompt_response: PromptResponse) -> str:
        return self._this().text

    async def _prompt_llm_judge(self, eval_prompt: str, *, model: str, context: TaskStepContext,
                                image_blocks: Optional[list[dict]] = None, system: Optional[str] = None,
                                cached_prefix: Optional[str] = None) -> dict:
        """rubrics_verifier's call, with the judge's rules as its system message (``core.system_text``)."""
        return await super()._prompt_llm_judge(eval_prompt, model=model, context=context, image_blocks=image_blocks,
                                               system=self._this().system, cached_prefix=cached_prefix)


def _unchecked(verdicts: dict[str, dict], run_step_id: str, judges: Optional[tuple[str, ...]],
               grades: dict[str, dict]) -> Optional[str]:
    """Why the run isn't graded, from its user sim judges' grades and verdicts (``user_sim_errors``): one of the task's
    ``judges`` of the run (their step ids) failed or never ran, so it left no verdict, only a failed grade or none;
    there is no verdict; one didn't judge the run; or one didn't find that its user sim didn't slip. None when each
    judged it and found it didn't."""
    for judge in judges or ():
        status = (grades.get(judge) or {}).get("verifier_status")
        if status not in (VerifierStatus.GRADED, VerifierStatus.SKIPPED):  # skipped: its verdict says why, below
            return (f"user_sim_judge '{judge}' {'failed' if status else 'has no grade'}, so it left no verdict on "
                    f"'{run_step_id}' and its user sim wasn't checked")
    if not verdicts:
        return f"no user_sim_judge verdict on '{run_step_id}': only a run whose user sim was checked is graded"
    for key, verdict in verdicts.items():
        if verdict.get("skipped"):
            return f"user_sim_judge '{key}' didn't judge the run ({verdict['skipped']}), so its user sim wasn't checked"
        if verdict.get("value") != "no":
            return (f"user_sim_judge '{key}' found user_sim_error={verdict.get('value')}: only a run whose user sim "
                    "didn't slip is graded")
    return None


def _rows(scored: dict) -> list[dict[str, Any]]:
    """The grade's rows, each weighing 0 so that nothing pooling them moves: one per dimension, its score what the
    dimension cost out of the score's range. The end outcome has none: it costs nothing (the entry's ``outcome``)."""
    span = core.TOP - core.FLOOR
    rows = []
    for dim in core.DIMENSIONS:
        lost = scored["lost"].get(dim, 0.0)
        rows.append({"id": dim, "score": round(max(0.0, 1.0 - lost / span), 4), "result": lost == 0, "weight": 0.0,
                     "lost": lost, "incidents": sum(scored["tally"].get(dim, {}).values())})
    return rows
