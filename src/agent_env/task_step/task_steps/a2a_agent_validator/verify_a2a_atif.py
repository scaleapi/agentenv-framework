"""Gate an agent whose card lists atif/1 on the copies it serves, as a run reads them: on an agent of its own, with
atif/1 prescribed, two turns of one conversation, the first calling the validation env's tool. While each runs, its
pages are read whole and followed by cursor, as a prompt step follows a turn; once it ends, its copy is read, stored and
checked as a prompt step checks it (``AtifCopies``). A turn passes when its copy validates as a producer's with its
media stored, its pages keep the live rule against it, and the cursor reads' steps are its steps. An agent that doesn't
list atif/1 is left to today's checks, with nothing deployed or recorded."""

from __future__ import annotations

import asyncio
import contextlib
import json
import logging
import uuid
from collections.abc import Mapping
from typing import Any, ClassVar, Optional

import httpx
from a2a.types import TaskState
from agentenv_protocol.atif import FORMAT as ATIF, errors_in, tasks, validate_live

from agent_env.a2a_agent import protocol
from agent_env.a2a_agent.object_transfer import TrajectoryFormats, send_and_wait
from agent_env.a2a_agent.protocol import raise_for_extension_status
from agent_env.a2a_agent.trajectory_follower import (
    TrajectoryBatch,
    follow_trajectory,
    live_reads_take_cursors,
    live_trajectory_endpoint,
)
from agent_env.config import get_config
from agent_env.config.model import ModelRole, resolve_model
from agent_env.entity.refs import EntityRef
from agent_env.task_step.context import DeployedAgent, TaskStepContext, TurnTrajectory
from agent_env.task_step.snapshot_utils.atif_copies import INVALID, NEWER, UNAVAILABLE, AtifCopies
from agent_env.task_step.task_step import StepRole, TaskStep, TaskStepDependency
from agent_env.task_step.task_steps.deploy_agent import DeployAgentTaskStep
from agent_env.task_step.task_steps.prompt_agent import TRAJECTORY_FORMATS_KEY, prescribe_formats

logger = logging.getLogger(__name__)

#: The deployment the gate prompts: one of its own, so the formats it prescribes reach no other check's turns.
AGENT_NAME = "atif-gate-agent"
#: What the gate records in the run's ``verifications``, and what the CLI fails on.
VERIFICATION = "a2a_atif"
#: The turns of the gate's conversation: a tool call and its result, then a later task of the same document.
TURNS = (
    "Use the `search_emails` MCP tool (from the registered MCP server) to search for emails containing \"report\". "
    "Actually invoke the tool rather than answering from memory, then say how many emails it found and give their "
    "subjects.",
    "Now reply with only the number of emails that search found.",
)
#: How long a page read waits for the agent.
_READ_TIMEOUT_SECONDS = 30
#: How long the gate waits for a turn's copy, and for its cursor reads to drain, once the turn has ended.
_SETTLE_SECONDS = 120
#: How much of the error that stopped the gate, and of a failed turn's reply, a problem keeps.
_ERROR_CHARS = 600
_REPLY_CHARS = 300


class VerifyA2AAtifStep(TaskStep):
    type: ClassVar[str] = "verify_a2a_atif"
    step_role = StepRole.GRADER
    entity_refs = (EntityRef.agent("a2a_agent_id", version_field="a2a_agent_version"),)

    def __init__(
        self,
        id: str,
        version: Optional[int],
        a2a_agent_id: str,
        a2a_agent_version: Optional[int] = None,
        env_ids: Optional[list[str]] = None,
        timeout_seconds: int = 300,
        poll_interval_seconds: int = 2,
        depends_on: Optional[list[TaskStepDependency]] = None,
        fail_task_on_error: bool = True,
    ):
        super().__init__(id, version, depends_on=depends_on, fail_task_on_error=fail_task_on_error)
        self.a2a_agent_id = a2a_agent_id
        self.a2a_agent_version = a2a_agent_version
        self.env_ids = list(env_ids or [])
        self.timeout_seconds = timeout_seconds
        self.poll_interval_seconds = poll_interval_seconds

    def to_dict(self) -> dict:
        return {**super().to_dict(), "a2a_agent_id": self.a2a_agent_id, "a2a_agent_version": self.a2a_agent_version,
                "env_ids": self.env_ids, "timeout_seconds": self.timeout_seconds,
                "poll_interval_seconds": self.poll_interval_seconds}

    @classmethod
    def from_dict(cls, data: dict) -> VerifyA2AAtifStep:
        return cls(**cls._base_from_dict(data), a2a_agent_id=data["a2a_agent_id"],
                   a2a_agent_version=data.get("a2a_agent_version"), env_ids=data.get("env_ids"),
                   timeout_seconds=data.get("timeout_seconds", 300),
                   poll_interval_seconds=data.get("poll_interval_seconds", 2))

    async def execute(self, context: TaskStepContext) -> TaskStepContext:
        from agent_env.a2a_agent import A2AAgent

        main = next(iter(context.deployed_agents), None)
        if main is None:
            raise RuntimeError("No deployed agent found in context")
        offered = TrajectoryFormats.of(A2AAgent.find_extension(main.a2a_card or {}, A2AAgent.EXT_TRAJECTORY))
        if ATIF not in offered.formats:
            return context
        try:
            result = await self._gate(context, await self._deploy(context))
        except Exception as exc:  # the agent lists atif/1, so a gate that can't run is a gate it fails
            logger.exception("atif/1 gate couldn't run")
            result = {"passed": False, "rules": ["error"], "problems": [f"the gate couldn't run: {exc!r}"[:_ERROR_CHARS]],
                      "turns": []}
        context.metadata.setdefault("verifications", {})[VERIFICATION] = result
        stored = A2AAgent.get(self.a2a_agent_id, self.a2a_agent_version)
        extensions = stored.metadata.get("validated_a2a_extensions", {})
        trajectory = extensions.setdefault(A2AAgent.EXT_TRAJECTORY, {})
        trajectory.setdefault("formats", {})[ATIF] = {"supported": result["passed"], "rules": result["rules"]}
        stored.update_metadata({**stored.metadata, "validated_a2a_extensions": extensions})
        for turn in result["turns"]:
            logger.info(f"atif/1 gate, task {turn['task_id']}: {turn['state']}, copy {turn['copy']}, {turn['pages']} "
                        f"pages, {turn['cursor_reads']} cursor reads (steps match: {turn['steps_match']}), "
                        f"{turn['tool_calls']} tool calls")
        if not result["passed"]:
            logger.warning(f"atif/1 gate failed: {result['problems']}")
        return context

    async def _deploy(self, context: TaskStepContext) -> DeployedAgent:
        """The gate's own deployment of the agent, with the validation env's tools."""
        await DeployAgentTaskStep(id=f"{self.id}-deploy", version=None, env_ids=self.env_ids,
                                  a2a_agent_id=self.a2a_agent_id, a2a_agent_version=self.a2a_agent_version,
                                  agent_name=AGENT_NAME).execute(context)
        return next(agent for agent in context.deployed_agents if agent.agent_name == AGENT_NAME)

    async def _gate(self, context: TaskStepContext, agent: DeployedAgent) -> dict[str, Any]:
        from agent_env.a2a_agent import A2AAgent

        card = agent.a2a_card or {}
        a2a_url = agent.a2a_url or agent.api_url
        extension = A2AAgent.find_extension(card, A2AAgent.EXT_TRAJECTORY)
        problems: list[str] = []
        await self._configure(context, agent, a2a_url, card)
        await prescribe_formats(context, self.id, agent, a2a_url, formats=(ATIF,))
        built = context.metadata[TRAJECTORY_FORMATS_KEY][self.id]["built"]
        if built is not None and ATIF not in built:
            problems.append(f"the agent builds {built} when atif/1 is prescribed")
            return {"passed": False, "rules": ["prescribe"], "problems": problems, "turns": []}
        copies = AtifCopies(context, agent, a2a_url, extension, prescribed=True)
        conversation = uuid.uuid4().hex
        turns = []
        for index, text in enumerate(TURNS):
            turns.append(await self._turn(context, agent, a2a_url, card, copies, conversation, index, text))
        rules = sorted({rule for turn in turns for rule in turn["rules"]})
        problems += [problem for turn in turns for problem in turn["problems"]]
        return {"passed": not problems, "rules": rules, "problems": problems, "turns": turns}

    async def _configure(self, context: TaskStepContext, agent: DeployedAgent, a2a_url: str, card: dict) -> None:
        """The agent's config as a prompt step sends it before its turns: the run's solver model, which an agent with no
        model of its own needs, the turn's timeout and the tools the card names."""
        from agent_env.a2a_agent import A2AAgent

        model = resolve_model(ModelRole.SOLVER, run=context.agent_model, agent=context.default_agent_model).model
        desired = {"model": model, "timeout_seconds": self.timeout_seconds, **A2AAgent.tool_settings(card)}
        negotiated = A2AAgent.negotiate_agent_config(card, {key: value for key, value in desired.items()
                                                            if value is not None})
        if negotiated:
            await protocol.post_agent_config(a2a_url + negotiated.endpoint, negotiated.fields,
                                             headers=agent.control_headers)

    async def _turn(self, context: TaskStepContext, agent: DeployedAgent, a2a_url: str, card: dict,
                    copies: AtifCopies, conversation: str, index: int, text: str) -> dict[str, Any]:
        """One turn: sent, its pages read whole and by cursor while it runs, then its copy read and checked."""
        pages: list[Optional[dict]] = []
        batches: list[TrajectoryBatch] = []
        stop = asyncio.Event()
        readers: list[asyncio.Task] = []

        async def keep(batch: TrajectoryBatch) -> None:
            batches.append(batch)

        endpoint = live_trajectory_endpoint(card, a2a_url)

        def sent(task_id: str) -> None:
            readers.append(asyncio.create_task(self._read_pages(a2a_url, card, agent, conversation, stop, pages)))
            if endpoint is not None:
                readers.append(asyncio.create_task(follow_trajectory(
                    endpoint, task_id, keep, poll_interval_seconds=self.poll_interval_seconds, stop=stop,
                    headers=agent.control_headers, format=ATIF, cursors=live_reads_take_cursors(card))))

        try:
            turn = await send_and_wait(a2a_url, [{"kind": "text", "text": text}], agent=agent,
                                       message_id=uuid.uuid4().hex, context_id=conversation,
                                       timeout_seconds=self.timeout_seconds,
                                       poll_interval_seconds=self.poll_interval_seconds, on_sent=sent)
        finally:
            stop.set()
            late: set[asyncio.Task] = set()
            if readers:
                _, late = await asyncio.wait(readers, timeout=_SETTLE_SECONDS)
                for reader in late:
                    reader.cancel()
        failed_reads = [f"turn {index}'s live reads failed: {reader.exception()!r}" for reader in readers
                        if reader not in late and reader.exception() is not None]
        if late:
            failed_reads.append(f"turn {index}'s live reads didn't finish within {_SETTLE_SECONDS}s of its end")
        state = (turn.task.get("status") or {}).get("state")
        record = TurnTrajectory(format=None)
        copies.turn(index, turn.task_id, f"atif-gate-{index}", record, native=_no_native)
        await copies.join(timeout=_SETTLE_SECONDS)
        atif = record["atif"]
        problems = ([f"turn {index} ended {state}: {turn.reply.response_text[:_REPLY_CHARS]}"]
                    if state != TaskState.completed.value else []) + failed_reads
        rules = (list(atif["rules"]) if atif["status"] == INVALID else []) + (["live-read"] if failed_reads else [])
        if atif["status"] == UNAVAILABLE:
            problems.append(f"turn {index}'s copy is unavailable ({atif['reason']})")
            rules.append("unavailable")
        elif atif["status"] == INVALID:
            problems.append(f"turn {index}'s copy is invalid: {atif['reason']}")
        final = json.loads(get_config().get_object_store().get(atif["url"])) if atif["url"] else None
        live: list[str] = []
        steps_match: Optional[bool] = None
        if final is not None and atif["status"] != NEWER:
            found = errors_in(validate_live(pages, final))
            live = sorted({finding.rule for finding in found})
            problems += [f"turn {index}'s live pages: {finding}" for finding in found]
            rules += live
            if endpoint is not None:  # cursor reads that served nothing hold none of the task's steps
                steps_match = _held_in(_followed(batches), final, turn.task_id)
                if not steps_match:
                    problems.append(f"turn {index}'s cursor reads don't hold its copy's steps")
                    rules.append("live-cursor")
        return {"task_id": turn.task_id, "state": state, "copy": atif["status"], "adapter_version":
                atif["adapter_version"], "pages": len(pages), "cursor_reads": len(batches), "steps_match": steps_match,
                "tool_calls": _tool_calls(final, turn.task_id), "rules": sorted(set(rules)), "problems": problems}

    async def _read_pages(self, a2a_url: str, card: dict, agent: DeployedAgent, conversation: str,
                          stop: asyncio.Event, pages: list[Optional[dict]]) -> None:
        """The conversation's live page, read whole every poll until the turn ends: none before its first closed step;
        after one, a read that finds none is kept as None, which the live rule refuses. A read that fails as a
        sandbox's network can (a 5xx, the connection) is read again at the next poll, as a cursor follow retries it;
        a turn none of whose reads were answered fails, as does any other refusal."""
        from agent_env.a2a_agent import A2AAgent

        _, path = A2AAgent.operation(A2AAgent.find_extension(card, A2AAgent.EXT_TRAJECTORY), "get")
        answered, failed = 0, []
        async with httpx.AsyncClient() as client:
            while not stop.is_set():
                try:
                    response = await client.post(a2a_url + path, json={"context_id": conversation, "format": ATIF},
                                                 headers=agent.control_headers, timeout=_READ_TIMEOUT_SECONDS)
                except httpx.TransportError as exc:
                    failed.append(repr(exc))
                else:
                    if response.status_code >= 500:
                        failed.append(f"HTTP {response.status_code}")
                    elif response.status_code == 404:
                        answered += 1
                        if pages:
                            pages.append(None)
                    else:
                        raise_for_extension_status(response, operation="atif/1 page read")
                        answered += 1
                        page = response.json().get("trajectory")
                        if isinstance(page, Mapping) and (not pages or page != pages[-1]):
                            pages.append(dict(page))
                with contextlib.suppress(TimeoutError):
                    await asyncio.wait_for(stop.wait(), self.poll_interval_seconds)
        if failed and not answered:
            raise RuntimeError(f"none of the turn's {len(failed)} live page reads was answered, the last: {failed[-1]}")


async def _no_native() -> tuple[None, None]:
    """The gate reads no native trajectory in a copy's place: a copy it can't have fails it."""
    return None, None


def _followed(batches: list[TrajectoryBatch]) -> dict[str, list[Any]]:
    """The steps a task's cursor reads served, by trajectory: the root's under ``""``, each sub-agent's under its id."""
    steps: dict[str, list[Any]] = {"": []}
    for batch in batches:
        steps[""] += batch.events
        for sub in batch.subagents:
            served = steps.setdefault(sub.get("trajectory_id"), [])
            ids = {step.get("step_id") for step in served}
            served += [step for step in sub.get("steps") or () if step.get("step_id") not in ids]
    return steps


def _held_in(followed: dict[str, list[Any]], final: Mapping[str, Any], task_id: str) -> bool:
    """Whether a task's cursor reads served its steps in the copy, which are the task's alone, and each sub-agent they
    served whole as the copy holds it."""
    own = next((task.steps for task in tasks(final) if task.task_id == task_id), [])
    subs = {sub.get("trajectory_id"): list(sub.get("steps") or []) for sub in final.get("subagent_trajectories") or ()}
    return followed[""] == own and all(subs.get(sub_id) == steps for sub_id, steps in followed.items() if sub_id)


def _tool_calls(document: Optional[Mapping[str, Any]], task_id: str) -> int:
    """The tool calls of the task's own steps in the copy."""
    own = next((task.steps for task in tasks(document) if task.task_id == task_id), []) if document else []
    return sum(len(step.get("tool_calls") or ()) for step in own)
