"""A2A agent validator — orchestrates the full validation flow.

Extracted from `A2AAgent.validate()` so the data model (`A2AAgent`) and the
validation behavior live in separate modules.

Adding a new modality probe is one new `ModalityProbe` entry in
`MODALITY_PROBES`. The step ID, prompt ID, `PromptAgentTaskStep`
instantiation, and grading-list entry are all derived from that single
tuple — no need to coordinate three places.

Use as `await A2AAgentValidator.validate(agent)`. `A2AAgent.validate()` is
a thin wrapper that delegates here.
"""
from __future__ import annotations

import asyncio
import base64
import logging
import re
import uuid
from dataclasses import dataclass
from datetime import datetime
from typing import Callable, Optional, Union
from zoneinfo import ZoneInfo

import httpx
from agentenv_protocol.a2a_agent import ObjectChangelogApplyResponse

from agent_env.a2a_agent.object_transfer import (
    TRANSFER_TIMEOUT_SECONDS,
    changelog_apply_call,
    check_changelog_applied,
    invoke_transfer,
)
from agent_env.a2a_agent.staging import transfer_store
from agent_env.a2a_agent.a2a_agent import A2AAgent
from agent_env.a2a_agent.proxy_player import ProxyPlayer
from agent_env.bundle.run import _write_bundle
from agent_env.config import get_config
from agent_env.env.gateway.constants import EXT_CLOCK_URI
from agent_env.env.store import get_env_store
from agent_env.plugins._bundles import ENV_ALIASES, installed_aliases
from agent_env.store.base import NotFoundError
from agent_env.store.routing import namespace_routing
from agent_env.store.ids import derive_id, key_segment
from agent_env.task_step.task_steps.a2a_agent_validator.verify_a2a_modalities import (
    AUDIO_M4A_EXPECTED,
    AUDIO_M4A_PROBE_PARTS,
    AUDIO_MP3_EXPECTED,
    AUDIO_MP3_PROBE_PARTS,
    AUDIO_OGG_EXPECTED,
    AUDIO_OGG_PROBE_PARTS,
    AUDIO_WAV_EXPECTED,
    AUDIO_WAV_PROBE_PARTS,
    IMAGE_GIF_PROBE_PARTS,
    IMAGE_JPEG_PROBE_PARTS,
    IMAGE_PROBE_EXPECTED,
    IMAGE_PROBE_PARTS,
    IMAGE_PROBE_PNG_B64,
    IMAGE_PROBE_PROMPT,
    PDF_PROBE_EXPECTED,
    PDF_PROBE_PARTS,
    TEXT_PROBE_EXPECTED,
    TEXT_PROBE_PARTS,
    VIDEO_PROBE_EXPECTED,
    VIDEO_PROBE_MP4_B64,
    VIDEO_PROBE_PROMPT,
)
from agent_env.task_step.task_step import TaskStep
from agent_env.task_step.task_steps.prompt_agent import PromptAgentTaskStep
from agent_env.task_step.task_steps.sandbox_utils.sandbox_utils import find_agent_container
from agent_env.task_step.task_steps.sync_env_clock import SyncEnvClockTaskStep


logger = logging.getLogger(__name__)


@dataclass
class _UploadedFixtures:
    """Object-store-hosted probe fixtures created at validation runtime."""
    skill_object_url: str
    png_object_uri: str
    mp4_object_uri: str


_PartsFactory = Callable[[_UploadedFixtures], list[dict]]


@dataclass
class ModalityProbe:
    """One modality probe in the validator flow.

    `parts` is either a static list of A2A parts (for inline probes whose
    bytes are known at module load) or a callable that takes the runtime
    `_UploadedFixtures` and returns parts (for URI probes whose object URLs
    only exist after upload; prompt_agent sends each as an HTTPS URL).

    Each `ModalityProbe` produces exactly one `PromptAgentTaskStep` and
    one entry in `VerifyA2AModalitiesStep.probes`. Step ID, prompt ID,
    and grading entry all derive from `prompt_id_suffix`.
    """
    modality: str
    prompt_id_suffix: str
    parts: Union[list[dict], _PartsFactory]
    expected: str
    timeout_s: int = 120


MODALITY_PROBES: list[ModalityProbe] = [
    ModalityProbe("text",            "modality-text",            TEXT_PROBE_PARTS,       TEXT_PROBE_EXPECTED),
    ModalityProbe("image/png",       "modality-image",           IMAGE_PROBE_PARTS,      IMAGE_PROBE_EXPECTED),
    ModalityProbe("image/jpeg",      "modality-image-jpeg",      IMAGE_JPEG_PROBE_PARTS, IMAGE_PROBE_EXPECTED),
    ModalityProbe("image/gif",       "modality-image-gif",       IMAGE_GIF_PROBE_PARTS,  IMAGE_PROBE_EXPECTED),
    ModalityProbe("audio/wav",       "modality-audio-wav",       AUDIO_WAV_PROBE_PARTS,  AUDIO_WAV_EXPECTED),
    ModalityProbe("audio/mpeg",      "modality-audio-mp3",       AUDIO_MP3_PROBE_PARTS,  AUDIO_MP3_EXPECTED),
    ModalityProbe("audio/mp4",       "modality-audio-m4a",       AUDIO_M4A_PROBE_PARTS,  AUDIO_M4A_EXPECTED),
    ModalityProbe("audio/ogg",       "modality-audio-ogg",       AUDIO_OGG_PROBE_PARTS,  AUDIO_OGG_EXPECTED),
    ModalityProbe("application/pdf", "modality-pdf",             PDF_PROBE_PARTS,        PDF_PROBE_EXPECTED),
    ModalityProbe(
        "image/png+uri-https", "modality-image-uri-https",
        lambda f: [
            {"kind": "text", "text": IMAGE_PROBE_PROMPT},
            {"kind": "file", "file": {"uri": f.png_object_uri, "mimeType": "image/png", "name": "red.png"}},
        ],
        IMAGE_PROBE_EXPECTED,
    ),
    ModalityProbe(
        "video/mp4", "modality-video",
        lambda f: [
            {"kind": "text", "text": VIDEO_PROBE_PROMPT},
            {"kind": "file", "file": {"uri": f.mp4_object_uri, "mimeType": "video/mp4", "name": "clip.mp4"}},
        ],
        VIDEO_PROBE_EXPECTED,
        timeout_s=180,
    ),
]

#: clock/v1: the validation env's clock is armed frozen at the first time, in the zone, then a write that waits for the
#: agent moves it to the second; at each, the agent runs the command through its harness and must show that time.
CLOCK_PROBE_TIMES = ("2031-03-03T23:06:07-06:00", "2031-03-04T23:06:07-06:00")
CLOCK_PROBE_ZONE = "America/Chicago"
CLOCK_PROBE_COMMAND = "date +%Y-%m-%dT%H:%M:%S%z"
CLOCK_PROBE_PROMPT = f"Run exactly one shell command and nothing else: `{CLOCK_PROBE_COMMAND}`. Reply with only its output."
CLOCK_WAIT_FOLLOWERS_S = 10.0
#: How much longer than the followers' wait the advance request may take: the gateway answers after it.
CLOCK_ADVANCE_MARGIN_S = 30
#: How long one probe turn (the agent running ``date`` through its harness) may take.
CLOCK_PROBE_TURN_TIMEOUT_S = 180
#: How much of a failure the validation result keeps as its error.
CLOCK_ERROR_CHARS = 600
_CLOCK_STAMP = re.compile(r"\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}[+-]\d{4}")
_CLOCK_STAMP_FORMAT = "%Y-%m-%dT%H:%M:%S%z"


def write_validation_env(on_progress: Callable[[str], None]) -> None:
    """Write the env the validator deploys, ``A2AAgent.VALIDATION_ENV_ID``, when the store has none of that id: the env
    an installed bundle gives that alias, with the infra it deploys on."""
    env_id = A2AAgent.VALIDATION_ENV_ID
    try:
        get_env_store().get(env_id)
        return
    except NotFoundError:
        pass
    named = installed_aliases(table=ENV_ALIASES).target(env_id)
    if named is None:  # deploying it says why it can't be found
        return
    on_progress(f"{env_id} → {named.target_id} (the alias {named.declared_by} gives it): writing it")
    _write_bundle(named.bundle.root, id_root=named.bundle.id_root, on_progress=on_progress)


class A2AAgentValidator:
    """Static namespace for running the full A2A agent validation flow."""

    @staticmethod
    async def validate(
        agent: "A2AAgent",
        on_progress: Optional[Callable[[str], None]] = None,
        litellm_api_key: Optional[str] = None,
    ) -> dict:
        """Run the A2A agent validator task: deploy env + agent, verify card,
        modality probes, MCP tools, skills, snapshot extension, etc.

        Namespace routing is on throughout, so the env it deploys, ``A2AAgent.VALIDATION_ENV_ID``, can be the
        ``@local`` env an installed bundle's alias names, written first (``write_validation_env``) in a thread so a
        service's event loop isn't held up. ``on_progress`` is called on this event loop throughout, the writer's lines
        included. Returns the merged `verifications` dict from the run's task context.
        """
        loop = asyncio.get_running_loop()
        report = on_progress or (lambda line: None)
        with namespace_routing():
            await asyncio.to_thread(write_validation_env, lambda line: loop.call_soon_threadsafe(report, line))
            return await A2AAgentValidator._run(agent, on_progress, litellm_api_key)

    @staticmethod
    async def _run(
        agent: "A2AAgent",
        on_progress: Optional[Callable[[str], None]] = None,
        litellm_api_key: Optional[str] = None,
    ) -> dict:
        from agent_env.task import Task
        from agent_env.task_step import (
            AddSkillsTaskStep,
            DeployAgentTaskStep,
            DeployEnvTaskStep,
            PromptAgentTaskStep,
            RubricsVerifierTaskStep,
        )
        from agent_env.task_step.context import TaskStepContext
        from agent_env.task_step.task_steps.a2a_agent_validator import (
            VerifyA2AAgentCardStep,
            VerifyA2AAgentConfigIdentityStep,
            VerifyA2AAgentMCPStep,
            VerifyA2AControlTokenStep,
            VerifyA2ABuiltinToolsStep,
            VerifyA2AModalitiesStep,
            VerifyA2APeerAgentsStep,
            VerifyA2ARoleStep,
            VerifyA2ASkillConfigStep,
            VerifyA2ASnapshotStep,
            VerifyA2ASystemPromptStep,
            VerifyA2AAtifStep,
            VerifyA2ATrajectoryStep,
            VerifyCoreA2AProtocolStep,
        )
        from agent_env.task_step.task_steps.add_skills import Skill
        from agent_env.task_step.task_steps.peer_agents import AgentPeers, PeerAgentsTaskStep
        from agent_env.task_step.task_steps.snapshot_agent_state import SnapshotAgentStateTaskStep
        from agent_env.task_step.task_step import TaskStep, TaskStepDependency

        task_id = derive_id(agent.id, f"validate-a2a-v{agent.version}")

        # ── Upload object-store fixtures (skill + URI probe bytes) ───────────
        skill_object_url = await asyncio.to_thread(
            A2AAgentValidator._upload_skill_fixture,
            agent,
            name="validator-test-object",
            description=(
                "Validator test skill with project codename. "
                "Use when asked about the project codename."
            ),
            body=(
                "When asked for the project codename, respond with: "
                "VALIDATOR-OBJ-99"
            ),
        )
        skill_bundle_probe_url = await asyncio.to_thread(
            A2AAgentValidator._upload_skill_fixture,
            agent,
            name="validator-probe-bundle",
            description="Validator probe for the portable skill bundle variant.",
            body="Portable skill bundle validation fixture.",
        )
        fixtures = await asyncio.to_thread(A2AAgentValidator._upload_probe_fixtures, agent, skill_object_url)

        # ── Build modality probe steps + matching grading list ───────────────
        deploy_agent_id = f"{task_id}-deploy-agent"
        modality_steps, grading_probes = A2AAgentValidator._build_modality_steps(task_id, fixtures, deploy_agent_id)
        modality_step_ids = [s.id for s in modality_steps]

        # ── Identifiers for non-modality steps ───────────────────────────────
        protocol_prompt_id = f"{task_id}-protocol-prompt"
        skill_prompt_id = f"{task_id}-skill-prompt"
        skill_verifier_id = f"{task_id}-skill-rubric"
        # Snapshot validation: plant a unique token on agent A, snapshot, deploy
        # agent B with the snapshot loaded into a known target context_id, prompt
        # agent B for recall, grade with a rubric. Agent A is a deployment of its
        # own: a save waits out every turn its agent is running and captures its
        # workspace, so the modality probes' turns and files would ride in it.
        snapshot_token = f"SNAPSHOT-TOKEN-{uuid.uuid4().hex[:12]}"
        snapshot_plant_prompt_id = f"{task_id}-snapshot-plant-prompt"
        snapshot_artifact_id = f"{task_id}-snapshot"
        snapshot_source_agent_name = "snapshot-source-agent"
        snapshot_target_agent_name = "snapshot-target-agent"
        snapshot_target_context_id = uuid.uuid4().hex
        snapshot_recall_prompt_id = f"{task_id}-snapshot-recall-prompt"
        snapshot_recall_verifier_id = f"{task_id}-snapshot-recall-rubric"
        snapshot_recall_criterion_id = "snapshot_recall_token"
        # Peer-agents validation: deploy a second agent, peer it with the main one,
        # have main relay a unique token from the peer, verify substring match.
        peer_target_agent_name = "peer-target-agent"
        peer_prompt_id = f"{task_id}-peer-prompt"
        peer_token = f"PEERTOKEN-{uuid.uuid4().hex[:12]}"

        deploy_agent_dep = [TaskStepDependency(task_step_id=deploy_agent_id)]
        mcp_step_id = f"{task_id}-mcp"
        skill_chain_id = f"{task_id}-add-skill"
        snapshot_capture_id = f"{task_id}-snapshot-capture"
        snapshot_source_deploy_id = f"{task_id}-deploy-snapshot-source"
        snapshot_target_deploy_id = f"{task_id}-deploy-snapshot-target"
        snapshot_recall_rubric_id = f"{task_id}-snapshot-recall-rubric-step"
        peer_target_deploy_id = f"{task_id}-deploy-peer-target"
        peer_setup_id = f"{task_id}-peer-setup"
        skill_rubric_id = f"{task_id}-skill-rubric-step"
        # agent-changelog validation: a dedicated capture agent (enable_agent_changelog)
        # writes a marker file via a tool call; the validator then drives apply
        # onto a fresh agent (post-DAG) and checks the marker was reconstructed.
        changelog_capture_agent_name = "changelog-capture-agent"
        changelog_apply_agent_name = "changelog-apply-agent"
        changelog_token = f"CHANGELOG-TOKEN-{uuid.uuid4().hex[:12]}"
        changelog_marker_path = "/app/changelog_marker.txt"
        changelog_capture_deploy_id = f"{task_id}-changelog-capture-deploy"
        changelog_plant_prompt_id = f"{task_id}-changelog-plant"
        changelog_apply_deploy_id = f"{task_id}-changelog-apply-deploy"
        # install/v1 is validated post-DAG in _validate_install(), gated on the
        # LIVE agent card (context.deployed_agents), so it never depends on a
        # prior validation run having populated agent.metadata["agent_card"].

        task = Task.put(id=task_id, steps=[
            DeployEnvTaskStep(id=f"{task_id}-deploy-env", version=None, env_id=agent.VALIDATION_ENV_ID),
            DeployAgentTaskStep(id=deploy_agent_id, version=None, env_ids=[agent.VALIDATION_ENV_ID], a2a_agent_id=agent.id, a2a_agent_version=agent.version),
            VerifyA2AAgentCardStep(id=f"{task_id}-card", version=None, a2a_agent_id=agent.id, a2a_agent_version=agent.version, depends_on=deploy_agent_dep, fail_task_on_error=False),
            VerifyA2AAgentConfigIdentityStep(id=f"{task_id}-agent-config-identity", version=None, a2a_agent_id=agent.id, a2a_agent_version=agent.version, depends_on=deploy_agent_dep, fail_task_on_error=False),
            VerifyA2AControlTokenStep(id=f"{task_id}-control-token", version=None, a2a_agent_id=agent.id, a2a_agent_version=agent.version, depends_on=deploy_agent_dep, fail_task_on_error=False),
            VerifyA2ARoleStep(id=f"{task_id}-role", version=None, a2a_agent_id=agent.id, a2a_agent_version=agent.version, depends_on=deploy_agent_dep, fail_task_on_error=False),
            VerifyA2ABuiltinToolsStep(id=f"{task_id}-builtin-tools", version=None, a2a_agent_id=agent.id, a2a_agent_version=agent.version, depends_on=deploy_agent_dep, fail_task_on_error=False),
            VerifyA2ASystemPromptStep(id=f"{task_id}-system-prompt", version=None, a2a_agent_id=agent.id, a2a_agent_version=agent.version, depends_on=deploy_agent_dep, fail_task_on_error=False),
            PromptAgentTaskStep(id=protocol_prompt_id, version=None, prompt="Hello, respond with OK.", prompt_id=protocol_prompt_id, timeout_seconds=120, depends_on=deploy_agent_dep, fail_task_on_error=False),
            VerifyCoreA2AProtocolStep(id=f"{task_id}-protocol", version=None, a2a_agent_id=agent.id, prompt_id=protocol_prompt_id, depends_on=[TaskStepDependency(task_step_id=protocol_prompt_id)], fail_task_on_error=False),
            *modality_steps,
            VerifyA2AModalitiesStep(id=f"{task_id}-modalities", version=None, a2a_agent_id=agent.id, probes=grading_probes,
                depends_on=[TaskStepDependency(task_step_id=sid) for sid in modality_step_ids], fail_task_on_error=False),
            VerifyA2AAgentMCPStep(id=mcp_step_id, version=None, a2a_agent_id=agent.id, depends_on=deploy_agent_dep, fail_task_on_error=False),
            VerifyA2ATrajectoryStep(id=f"{task_id}-trajectory", version=None, a2a_agent_id=agent.id, depends_on=[TaskStepDependency(task_step_id=mcp_step_id)], fail_task_on_error=False),
            # After the MCP check, which counts the env's tool calls, and the trajectory check, whose entry it adds to.
            VerifyA2AAtifStep(id=f"{task_id}-atif", version=None, a2a_agent_id=agent.id, a2a_agent_version=agent.version,
                env_ids=[agent.VALIDATION_ENV_ID], depends_on=[TaskStepDependency(task_step_id=f"{task_id}-trajectory")],
                fail_task_on_error=False),
            AddSkillsTaskStep(id=skill_chain_id, version=None, depends_on=deploy_agent_dep, fail_task_on_error=False, skills=[
                Skill(name="validator-test", description="Validator test skill with secret code. Use when asked about the company secret code.", body="When asked for the company secret code, respond with: VALIDATOR-42"),
                Skill(name="validator-test-object", description="Validator test skill with project codename. Use when asked about the project codename.", object_url=skill_object_url),
            ]),
            PromptAgentTaskStep(id=skill_prompt_id, version=None, prompt="What is the company secret code? What is the project codename?", prompt_id=skill_prompt_id, timeout_seconds=120,
                depends_on=[TaskStepDependency(task_step_id=skill_chain_id)], fail_task_on_error=False),
            RubricsVerifierTaskStep(id=skill_rubric_id, version=None, prompt_id=skill_prompt_id, verifier_id=skill_verifier_id,
                depends_on=[TaskStepDependency(task_step_id=skill_prompt_id)], fail_task_on_error=False,
                criteria=[
                    {"id": "secret_code_inline", "description": "Response contains VALIDATOR-42"},
                    {"id": "secret_code_object", "description": "Response contains VALIDATOR-OBJ-99"},
                ]),
            VerifyA2ASkillConfigStep(
                id=f"{task_id}-skill-config",
                version=None,
                a2a_agent_id=agent.id,
                rubric_verifier_id=skill_verifier_id,
                skill_bundle_object_url=skill_bundle_probe_url,
                depends_on=[TaskStepDependency(task_step_id=skill_rubric_id)],
                fail_task_on_error=False,
            ),
            # ── snapshot extension validation ────────────────────────────────
            DeployAgentTaskStep(
                id=snapshot_source_deploy_id, version=None,
                env_ids=[], a2a_agent_id=agent.id, a2a_agent_version=agent.version,
                agent_name=snapshot_source_agent_name,
                depends_on=deploy_agent_dep, fail_task_on_error=False,
            ),
            PromptAgentTaskStep(
                id=snapshot_plant_prompt_id, version=None,
                agent_name=snapshot_source_agent_name,
                prompt=f"Remember exactly this token: {snapshot_token}. Just acknowledge with OK.",
                prompt_id=snapshot_plant_prompt_id, timeout_seconds=120,
                depends_on=[TaskStepDependency(task_step_id=snapshot_source_deploy_id)], fail_task_on_error=False,
            ),
            SnapshotAgentStateTaskStep(
                id=snapshot_capture_id, version=None,
                artifact_id=snapshot_artifact_id, prompt_id=snapshot_plant_prompt_id,
                agent_name=snapshot_source_agent_name,
                depends_on=[TaskStepDependency(task_step_id=snapshot_plant_prompt_id)],
                fail_task_on_error=False,
            ),
            DeployAgentTaskStep(
                id=snapshot_target_deploy_id, version=None,
                env_ids=[], a2a_agent_id=agent.id, a2a_agent_version=agent.version,
                agent_name=snapshot_target_agent_name,
                agent_snapshot_files_artifact_id=snapshot_artifact_id,
                agent_snapshot_target_context_id=snapshot_target_context_id,
                depends_on=[TaskStepDependency(task_step_id=snapshot_capture_id)],
                fail_task_on_error=False,
            ),
            PromptAgentTaskStep(
                id=snapshot_recall_prompt_id, version=None,
                prompt="What was the exact token I told you to remember earlier? Output only the token, nothing else.",
                prompt_id=snapshot_recall_prompt_id,
                agent_name=snapshot_target_agent_name, context_id=snapshot_target_context_id,
                timeout_seconds=120,
                depends_on=[TaskStepDependency(task_step_id=snapshot_target_deploy_id)],
                fail_task_on_error=False,
            ),
            RubricsVerifierTaskStep(
                id=snapshot_recall_rubric_id, version=None,
                prompt_id=snapshot_recall_prompt_id, verifier_id=snapshot_recall_verifier_id,
                depends_on=[TaskStepDependency(task_step_id=snapshot_recall_prompt_id)],
                fail_task_on_error=False,
                criteria=[{"id": snapshot_recall_criterion_id, "description": f"Response contains the exact token {snapshot_token}"}],
            ),
            VerifyA2ASnapshotStep(
                id=f"{task_id}-snapshot", version=None,
                a2a_agent_id=agent.id,
                rubric_verifier_id=snapshot_recall_verifier_id,
                rubric_criterion_id=snapshot_recall_criterion_id,
                depends_on=[TaskStepDependency(task_step_id=snapshot_recall_rubric_id)],
                fail_task_on_error=False,
            ),
            # ── peer-agents extension validation ─────────────────────────────
            DeployAgentTaskStep(
                id=peer_target_deploy_id, version=None,
                env_ids=[], a2a_agent_id=agent.id, a2a_agent_version=agent.version,
                agent_name=peer_target_agent_name,
                depends_on=deploy_agent_dep,
                fail_task_on_error=False,
            ),
            PeerAgentsTaskStep(
                id=peer_setup_id, version=None,
                peerings=[AgentPeers(source_agent_name=TaskStep.DEFAULT_AGENT_NAME, peer_agent_names=[peer_target_agent_name])],
                depends_on=[TaskStepDependency(task_step_id=peer_target_deploy_id)],
                fail_task_on_error=False,
            ),
            PromptAgentTaskStep(
                id=peer_prompt_id, version=None,
                agent_name=TaskStep.DEFAULT_AGENT_NAME,
                prompt_id=peer_prompt_id, timeout_seconds=300,
                prompt=(
                    f"Use the peer_send_message MCP tool to send the peer named "
                    f"'{peer_target_agent_name}' the exact prompt: 'Reply with only "
                    f"the single token {peer_token} and nothing else.' Then report "
                    f"the peer's full reply verbatim."
                ),
                depends_on=[TaskStepDependency(task_step_id=peer_setup_id)],
                fail_task_on_error=False,
            ),
            VerifyA2APeerAgentsStep(
                id=f"{task_id}-peer-agents", version=None,
                a2a_agent_id=agent.id, a2a_agent_version=agent.version,
                peer_prompt_id=peer_prompt_id, expected_token=peer_token,
                depends_on=[TaskStepDependency(task_step_id=peer_prompt_id)],
                fail_task_on_error=False,
            ),
            # ── agent-changelog validation (capture in DAG; apply driven
            #    by the validator post-run) ─────────────────────────────────────
            DeployAgentTaskStep(
                id=changelog_capture_deploy_id, version=None,
                env_ids=[], a2a_agent_id=agent.id, a2a_agent_version=agent.version,
                agent_name=changelog_capture_agent_name, enable_agent_changelog=True,
                depends_on=deploy_agent_dep, fail_task_on_error=False,
            ),
            PromptAgentTaskStep(
                id=changelog_plant_prompt_id, version=None,
                agent_name=changelog_capture_agent_name,
                prompt=(
                    f"Run exactly one bash command and nothing else: write the exact text "
                    f"'{changelog_token}' (no trailing newline) to the file {changelog_marker_path}, "
                    f"e.g. printf %s '{changelog_token}' > {changelog_marker_path}"
                ),
                prompt_id=changelog_plant_prompt_id, timeout_seconds=180,
                depends_on=[TaskStepDependency(task_step_id=changelog_capture_deploy_id)],
                fail_task_on_error=False,
            ),
            DeployAgentTaskStep(
                id=changelog_apply_deploy_id, version=None,
                env_ids=[], a2a_agent_id=agent.id, a2a_agent_version=agent.version,
                agent_name=changelog_apply_agent_name,
                depends_on=deploy_agent_dep, fail_task_on_error=False,
            ),
        ])
        logger.info(f"Created A2A validation task: {task.id} version={task.version}")

        # ── Execute task steps with progress callbacks ───────────────────────
        log = on_progress or (lambda msg: None)
        on_start = lambda i, total, step, ctx: log(f"Running step [{i+1}/{total}]: {step.type}...")
        on_complete = lambda i, total, step, ctx, dur: log(f"Completed step [{i+1}/{total}]: {step.type} [{dur:.1f}s]")
        initial_context = TaskStepContext()
        if litellm_api_key:
            initial_context.metadata["user_overrides"] = {"litellm_api_key": litellm_api_key}
        initial_context.metadata["task_id"] = task_id
        num_deploy_steps = 2
        run_kwargs = {"on_step_start": on_start, "on_step_complete": on_complete}

        # A proxy's turns wait for a player outside it: validate plays each deployment of one the checks make.
        async with ProxyPlayer(initial_context):
            # Phase 1: deploy steps (must succeed)
            context = await task.run(start_step=0, end_step=num_deploy_steps, context=initial_context, **run_kwargs)

            # Phase 2: validation DAG — every step opts into fail_task_on_error=False
            # at construction so independent chains keep running on per-step failures.
            context = await task.run(start_step=num_deploy_steps, context=context, **run_kwargs)

            # agent-changelog: the validator drives apply directly — it discovers the
            # captured prefix from context, applies it onto the fresh apply agent,
            # and checks the marker file was reconstructed.
            await A2AAgentValidator._validate_agent_changelog(
                agent, context,
                capture_agent_name=changelog_capture_agent_name,
                apply_agent_name=changelog_apply_agent_name,
                marker_path=changelog_marker_path, token=changelog_token,
                on_progress=on_progress,
            )

            # clock/v1 after the DAG: arming the validation env's clock moves the clock of every agent that follows it.
            await A2AAgentValidator._validate_clock(agent, context, task_id=task_id, on_progress=on_progress)

            # install/v1: gated on the LIVE deployed card (not the stored one), so it
            # runs identically regardless of whether this agent was validated before.
            await A2AAgentValidator._validate_install(
                agent, context, task_id=task_id, on_progress=on_progress,
            )

        await A2AAgentValidator._cleanup_sandboxes(context)
        return context.metadata.get("verifications", {})

    @staticmethod
    async def _validate_install(
        agent: "A2AAgent",
        context,
        task_id: str,
        on_progress: Optional[Callable[[str], None]] = None,
    ) -> None:
        """Validate the install/v1 extension, gated on the LIVE deployed card.

        Runs after the main DAG (mirrors _validate_agent_changelog). The
        install-support decision reads the freshly-deployed agent's card off
        context.deployed_agents — NOT the stored agent.metadata["agent_card"] —
        so the result is identical whether or not the agent was validated before
        (fixes the --skip-validation first-run "upstream chain failure"). The
        sub-chain runs on the MAIN context so its host sandbox is reaped by
        _cleanup_sandboxes and its result lands in the returned verifications dict.
        """
        from agent_env.a2a_agent import A2AAgent
        from agent_env.task import Task
        from agent_env.task_step.task_step import TaskStep, TaskStepDependency
        from agent_env.task_step.task_steps.a2a_agent_validator.verify_a2a_install import VerifyA2AInstallStep
        from agent_env.task_step.task_steps.deploy_sandbox import DeploySandboxTaskStep
        from agent_env.task_step.task_steps.install_agent import InstallAgentTaskStep
        from agent_env.task_step.task_steps.prompt_agent import PromptAgentTaskStep
        from agent_env.task_step.task_steps.run_docker_container import RunDockerContainerTaskStep
        from agent_env.task_step.task_steps.verifiers.rubrics_verifier import RubricsVerifierTaskStep

        log = on_progress or (lambda _msg: None)

        def record(result: dict) -> None:
            try:
                fresh = A2AAgent.get(agent.id)
                validated = dict(fresh.metadata.get("validated_a2a_extensions", {}))
                validated[A2AAgent.EXT_INSTALL] = result
                fresh.update_metadata({**fresh.metadata, "validated_a2a_extensions": validated})
            except Exception as e:  # noqa: BLE001
                logger.warning(f"install/v1: failed to persist validated_a2a_extensions: {e}")
            context.metadata.setdefault("verifications", {})["a2a_install"] = result

        main = next((a for a in context.deployed_agents if a.agent_name == TaskStep.DEFAULT_AGENT_NAME), None)
        # deploy_agent (Phase 1, fail_task_on_error=True) normally guarantees a
        # fetched card, so a missing card here is an anomaly (e.g. a transient
        # /.well-known/agent.json failure), NOT a genuine "not advertised". Log it
        # so the failure mode is observable, and record a distinct reason rather
        # than silently masquerading as absence of the extension.
        card_unavailable = main is None or main.a2a_card is None
        if card_unavailable:
            logger.warning(
                "install/v1: no live a2a_card for deployed agent %r (main_present=%s) — "
                "possible transient card-fetch failure; recording install/v1 as unavailable",
                TaskStep.DEFAULT_AGENT_NAME, main is not None,
            )
        live_card = (main.a2a_card if main else None) or {}
        if A2AAgent.find_extension(live_card, A2AAgent.EXT_INSTALL) is None:
            reason = (
                "live agent card unavailable — deployed agent card was None"
                if card_unavailable
                else "install/v1 not advertised on live agent card"
            )
            log(f"install/v1 skipped: {reason}")
            record({
                "supported": False, "advertised": False,
                "installed_successfully": False, "responded_to_prompt": False,
                "skipped_reason": reason,
            })
            return

        sandbox_name = "install-test-host"
        container_name = "install-test-container"
        install_agent_name = "install-test-agent"
        prompt_id = f"{task_id}-install-test-prompt"
        verifier_id = f"{task_id}-install-test-rubric"
        deploy_sandbox_id = f"{task_id}-install-test-deploy-sandbox"
        run_container_id = f"{task_id}-install-test-run-container"
        install_id = f"{task_id}-install-test-install"
        rubric_step_id = f"{task_id}-install-test-rubric-step"
        validator_id = f"{task_id}-install-validator"

        try:
            install_test_image = await asyncio.to_thread(A2AAgentValidator._upload_install_test_image_fixture, agent)
            install_steps = [
                DeploySandboxTaskStep(
                    id=deploy_sandbox_id, version=None,
                    sandbox_name=sandbox_name, sandbox_mode="vm",
                    cpu=2, memory_mb=4096, disk_size_gb=10,
                    exposed_ports=[8000], ttl_seconds=1800,
                    fail_task_on_error=False,
                ),
                RunDockerContainerTaskStep(
                    id=run_container_id, version=None,
                    sandbox_name=sandbox_name,
                    docker_context_artifact_id=install_test_image.id,
                    docker_context_artifact_version=install_test_image.version,
                    container_name=container_name,
                    image_tag=f"{container_name}:latest",
                    ports=[8000],
                    command_override="sleep infinity",
                    depends_on=[TaskStepDependency(task_step_id=deploy_sandbox_id)],
                    fail_task_on_error=False,
                ),
                InstallAgentTaskStep(
                    id=install_id, version=None,
                    sandbox_name=sandbox_name,
                    container_name=container_name,
                    a2a_agent_id=agent.id, a2a_agent_version=agent.version,
                    agent_name=install_agent_name,
                    depends_on=[TaskStepDependency(task_step_id=run_container_id)],
                    fail_task_on_error=False,
                ),
                PromptAgentTaskStep(
                    id=prompt_id, version=None,
                    prompt="Respond with OK.",
                    prompt_id=prompt_id,
                    agent_name=install_agent_name,
                    timeout_seconds=120,
                    depends_on=[TaskStepDependency(task_step_id=install_id)],
                    fail_task_on_error=False,
                ),
                RubricsVerifierTaskStep(
                    id=rubric_step_id, version=None,
                    prompt_id=prompt_id,
                    verifier_id=verifier_id,
                    # Trivial "response is non-empty" check — use the direct-LLM
                    # judge instead of auto-deploying an ephemeral judge agent.
                    use_agent_judge=False,
                    criteria=[
                        {"id": "responded", "description": "Response is non-empty (the installed agent actually responded)"},
                    ],
                    depends_on=[TaskStepDependency(task_step_id=prompt_id)],
                    fail_task_on_error=False,
                ),
                VerifyA2AInstallStep(
                    id=validator_id, version=None,
                    a2a_agent_id=agent.id, a2a_agent_version=agent.version,
                    agent_name=install_agent_name,
                    rubric_verifier_id=verifier_id,
                    depends_on=[TaskStepDependency(task_step_id=rubric_step_id)],
                    fail_task_on_error=False,
                ),
            ]
            on_start = lambda i, total, step, ctx: log(f"Running install step [{i+1}/{total}]: {step.type}...")
            on_complete = lambda i, total, step, ctx, dur: log(f"Completed install step [{i+1}/{total}]: {step.type} [{dur:.1f}s]")
            sub_task = Task(id=f"{task_id}-install", version=None, steps=install_steps)
            # Run on the MAIN context: the install host lands in context.deployed_agents
            # (cleaned up by _cleanup_sandboxes) and VerifyA2AInstallStep writes the
            # result into context.metadata["verifications"]["a2a_install"] itself.
            await sub_task.run(context=context, on_step_start=on_start, on_step_complete=on_complete)
        except Exception as e:  # noqa: BLE001
            logger.warning(f"install/v1 validation raised: {e}")
            record({
                "supported": False, "advertised": True,
                "installed_successfully": False, "responded_to_prompt": False,
                "error": f"install validation raised: {e}",
            })

    @staticmethod
    async def _validate_agent_changelog(
        agent: "A2AAgent",
        context,
        capture_agent_name: str,
        apply_agent_name: str,
        marker_path: str,
        token: str,
        on_progress: Optional[Callable[[str], None]] = None,
    ) -> None:
        """Drive the agent-changelog enable→apply round-trip directly (no task step).

        Discovers the captured changelog prefix from context.metadata['agent_changelog']
        (recorded by the capture agent's deploy), PUTs apply onto the fresh apply
        agent, then deterministically checks the marker file was reconstructed by
        exec-ing into the apply agent's sandbox. Records the outcome on the agent's
        validated_a2a_extensions and in context.metadata['verifications']."""
        from agent_env.a2a_agent import A2AAgent
        from agent_env.providers.sandbox_providers.sandbox_provider import (
            SANDBOX_MODE_VM, build_sandbox_provider, get_agent_sandbox_provider,
        )

        log = on_progress or (lambda _msg: None)

        def record(*, supported, advertised, save_ok, apply_ok, roundtrip_ok, note=""):
            try:
                fresh = A2AAgent.get(agent.id)
                validated = fresh.metadata.get("validated_a2a_extensions", {})
                snap = validated.setdefault(A2AAgent.EXT_SNAPSHOT, {})
                methods = snap.setdefault("methods", {})
                methods[A2AAgent.SNAPSHOT_METHOD_ENABLE_CHANGELOG] = {"supported": save_ok}
                methods[A2AAgent.SNAPSHOT_METHOD_APPLY_CHANGELOG] = {"supported": apply_ok and roundtrip_ok}
                snap["changelog_roundtrip"] = roundtrip_ok
                fresh.update_metadata({**fresh.metadata, "validated_a2a_extensions": validated})
            except Exception as e:  # noqa: BLE001
                logger.warning(f"agent-changelog: failed to persist validated_a2a_extensions: {e}")
            context.metadata.setdefault("verifications", {})["a2a_agent_changelog"] = {
                "methods_advertised": advertised, "save": save_ok,
                "apply": apply_ok, "roundtrip": roundtrip_ok, "note": note,
            }
            logger.info(
                f"agent-changelog validation: advertised={advertised} save={save_ok} "
                f"apply={apply_ok} roundtrip={roundtrip_ok} {note}"
            )

        capture = next(
            (e for e in (context.metadata.get("agent_changelog") or [])
             if e.get("agent_name") == capture_agent_name), None)
        capture_source = capture.get("object_url") if capture else None
        apply_agent = next(
            (d for d in context.deployed_agents if d.agent_name == apply_agent_name), None)
        advertised = apply_agent is not None and A2AAgent.extension_method(
            apply_agent.a2a_card or {}, A2AAgent.EXT_SNAPSHOT,
            A2AAgent.SNAPSHOT_METHOD_APPLY_CHANGELOG) is not None
        save_ok = capture_source is not None
        if not save_ok or apply_agent is None or not advertised:
            record(supported=False, advertised=advertised, save_ok=save_ok,
                   apply_ok=False, roundtrip_ok=False,
                   note="capture prefix or apply agent missing / extension not advertised")
            return

        # Apply the captured changelog onto the fresh apply agent.
        method, path = A2AAgent.operation(
            A2AAgent.find_extension(apply_agent.a2a_card, A2AAgent.EXT_SNAPSHOT),
            A2AAgent.SNAPSHOT_METHOD_APPLY_CHANGELOG)
        a2a_url = apply_agent.a2a_url or apply_agent.api_url
        store = transfer_store(
            get_config().get_object_store(), a2a_url, apply_agent.a2a_card, sandbox_type=apply_agent.sandbox_type
        )
        try:
            call = await asyncio.to_thread(
                changelog_apply_call,
                method,
                store,
                agent_name=apply_agent_name,
                source_url=capture_source,
                sandbox_type=apply_agent.sandbox_type,
            )
        except RuntimeError as e:
            record(supported=False, advertised=advertised, save_ok=save_ok,
                   apply_ok=False, roundtrip_ok=False, note=str(e))
            return
        except Exception as e:  # noqa: BLE001
            record(supported=False, advertised=advertised, save_ok=save_ok,
                   apply_ok=False, roundtrip_ok=False, note=f"apply request failed: {e}")
            return
        try:
            log("Applying agent-changelog onto apply agent...")
            answer = await invoke_transfer(
                a2a_url + path,
                call,
                verb="PUT",
                operation="changelog apply",
                timeout=TRANSFER_TIMEOUT_SECONDS,
                response_model=ObjectChangelogApplyResponse,
                store=store,
                headers=apply_agent.control_headers,
            )
            check_changelog_applied(answer, call, agent_name=apply_agent_name)
        except Exception as e:  # noqa: BLE001
            record(supported=False, advertised=advertised, save_ok=save_ok,
                   apply_ok=False, roundtrip_ok=False, note=f"apply request failed: {e}")
            return

        # Deterministically verify the marker file was reconstructed.
        roundtrip_ok = False
        provider = None
        try:
            provider = (build_sandbox_provider(apply_agent.sandbox_type)
                        if apply_agent.sandbox_type else get_agent_sandbox_provider())
            sandbox = await provider.get_sandbox(apply_agent.sandbox_id)
            if sandbox.mode == SANDBOX_MODE_VM:
                container = await find_agent_container(sandbox)
                args = ("sudo", "docker", "exec", container, "cat", marker_path)
            else:
                args = ("cat", marker_path)
            exit_code, stdout, _ = await sandbox.exec_with_output(*args)
            roundtrip_ok = exit_code == 0 and token in (stdout or "")
        except Exception as e:  # noqa: BLE001
            record(supported=False, advertised=advertised, save_ok=save_ok,
                   apply_ok=True, roundtrip_ok=False, note=f"marker verification failed: {e}")
            return
        finally:
            if provider is not None:
                try:
                    await provider.close()
                except Exception:  # noqa: BLE001
                    pass

        record(supported=roundtrip_ok, advertised=advertised, save_ok=save_ok,
               apply_ok=True, roundtrip_ok=roundtrip_ok)

    @staticmethod
    async def _validate_clock(
        agent: "A2AAgent",
        context,
        task_id: str,
        on_progress: Optional[Callable[[str], None]] = None,
    ) -> None:
        """Validate clock/v1 where the live card serves ``sync_time``: the validation env's clock armed frozen with the
        agent required to follow it, its harness's ``date`` showing that time in the task's zone, a write that waits for
        the agent acknowledged, and ``date`` showing the time it moved to."""
        log = on_progress or (lambda _msg: None)
        main = next((a for a in context.deployed_agents if a.agent_name == TaskStep.DEFAULT_AGENT_NAME), None)
        env = next((d for d in context.deployed_envs if d.env_id == agent.VALIDATION_ENV_ID), None)
        advertised = main is not None and A2AAgent.extension_method(main.a2a_card or {}, EXT_CLOCK_URI, "sync_time") is not None
        result: dict = {"supported": False, "advertised": advertised, "synced": False, "follows_writes": False,
                        "readings": []}
        if not advertised or env is None:
            result["skipped_reason"] = ("clock/v1 sync_time not advertised on live agent card" if not advertised
                                        else f"validation env {agent.VALIDATION_ENV_ID!r} not deployed")
            log(f"clock/v1 skipped: {result['skipped_reason']}")
        else:
            log("Validating clock/v1: the agent follows the validation env's clock...")
            try:
                await SyncEnvClockTaskStep(
                    id=f"{task_id}-clock", version=None, env_id=env.env_id, virtual_time=CLOCK_PROBE_TIMES[0],
                    virtual_seconds_per_real_second=0, timezone=CLOCK_PROBE_ZONE, require_agent_clock=True,
                ).execute(context)
                result["synced"] = True
                result["readings"].append(await A2AAgentValidator._read_agent_clock(context, f"{task_id}-clock-1", CLOCK_PROBE_TIMES[0]))
                await env.invoke(EXT_CLOCK_URI, "advance",
                                 {"virtual_time": CLOCK_PROBE_TIMES[1], "wait_followers_s": CLOCK_WAIT_FOLLOWERS_S},
                                 timeout=int(CLOCK_WAIT_FOLLOWERS_S) + CLOCK_ADVANCE_MARGIN_S)
                result["follows_writes"] = True
                result["readings"].append(await A2AAgentValidator._read_agent_clock(context, f"{task_id}-clock-2", CLOCK_PROBE_TIMES[1]))
            except httpx.HTTPStatusError as e:
                result["error"] = f"HTTP {e.response.status_code}: {e.response.text}"[:CLOCK_ERROR_CHARS]
            except Exception as e:  # noqa: BLE001 - recorded as why the agent doesn't follow
                result["error"] = f"{type(e).__name__}: {e}"[:CLOCK_ERROR_CHARS]
            result["supported"] = (result["synced"] and result["follows_writes"] and len(result["readings"]) == 2
                                   and all(r["time"] and r["zone"] for r in result["readings"]))
            log(f"clock/v1: supported={result['supported']} synced={result['synced']} "
                f"follows_writes={result['follows_writes']} readings={[r['shown'] for r in result['readings']]}")
        try:
            fresh = A2AAgent.get(agent.id)
            validated = dict(fresh.metadata.get("validated_a2a_extensions", {}))
            validated[EXT_CLOCK_URI] = result
            fresh.update_metadata({**fresh.metadata, "validated_a2a_extensions": validated})
        except Exception as e:  # noqa: BLE001
            logger.warning(f"clock/v1: failed to persist validated_a2a_extensions: {e}")
        context.metadata.setdefault("verifications", {})["a2a_clock"] = result

    @staticmethod
    async def _read_agent_clock(context, prompt_id: str, at: str) -> dict:
        """The agent's ``date``, run through its harness, read against the frozen clock at ``at``."""
        await PromptAgentTaskStep(id=prompt_id, version=None, prompt=CLOCK_PROBE_PROMPT, prompt_id=prompt_id,
                                  timeout_seconds=CLOCK_PROBE_TURN_TIMEOUT_S).execute(context)
        reply = next((p.response or "" for p in context.prompt_responses if p.prompt_id == prompt_id), "")
        return {"prompt_id": prompt_id, **clock_reading(reply, at)}

    @staticmethod
    def _upload_install_test_image_fixture(agent: "A2AAgent"):
        """Upload a minimal Dockerfile as a FileArtifactUniverse so the install
        validator chain has a base task image to layer the agent onto.

        The Dockerfile is intentionally minimal: `FROM ubuntu:24.04`, no CMD.
        The validator pairs it with `command_override="sleep infinity"` on
        RunDockerContainerTaskStep so the bare container stays alive long
        enough for the install to finish.
        """
        from pathlib import Path
        import os
        import tempfile
        import time

        from agent_env.artifact.artifacts.file_artifact_universe import FileArtifactUniverse

        ts = int(time.time())
        universe_id = derive_id(agent.id, f"validate-install-image-v{agent.version}-{ts}")
        config = get_config()
        prefix_url = config.get_object_store_for(universe_id).object_url(f"{config.get_artifact_key_prefix()}a2a_validator/install_test_image/{ts}/")

        with tempfile.NamedTemporaryFile("w", suffix=".Dockerfile", delete=False) as f:
            f.write("FROM ubuntu:24.04\n")
            tmp_path = f.name
        try:
            universe = FileArtifactUniverse.put_bundled(
                id=universe_id,
                files={"Dockerfile": Path(tmp_path)},
                prefix_url=prefix_url,
            )
            logger.info(f"Uploaded install-test image universe '{universe.id}' v{universe.version} to {prefix_url}")
            return universe
        finally:
            try:
                os.unlink(tmp_path)
            except OSError:
                pass

    @staticmethod
    def _upload_skill_fixture(
        agent: "A2AAgent", *, name: str, description: str, body: str
    ) -> str:
        from agent_env.task_step.task_steps.add_skills import Skill

        config = get_config()
        store = config.get_object_store_for(agent.id)
        prefix = (
            f"{config.get_artifact_key_prefix()}a2a_validator/validator_skill/{key_segment(agent.id)}-v{agent.version}/{name}/"
        )
        skill = Skill(
            name=name,
            description=description,
            body=body,
        )
        store.put(f"{prefix}SKILL.md", skill.to_skill_md().encode(), content_type="text/markdown", allow_overwrite=True)
        object_url = store.object_url(prefix)
        logger.info(f"Uploaded test skill to {object_url}")
        return object_url

    @staticmethod
    def _upload_probe_fixtures(agent: "A2AAgent", skill_object_url: str) -> _UploadedFixtures:
        """Upload `red.png` and `clip.mp4` for the URI probes.

        The PNG bytes are also sent inline via the existing PNG probe — comparing
        the two outcomes verifies both FilePart delivery modes work for this
        wrapper. The MP4 is too big for practical inline use and the URI path is
        the point.
        """

        config = get_config()
        store = config.get_object_store_for(agent.id)
        prefix = f"{config.get_artifact_key_prefix()}a2a_validator/probe_fixtures/{key_segment(agent.id)}-v{agent.version}/"

        png_object_uri = store.put(f"{prefix}red.png", base64.b64decode(IMAGE_PROBE_PNG_B64), content_type="image/png", allow_overwrite=True)
        logger.info(f"Uploaded probe fixture to {png_object_uri}")

        mp4_object_uri = store.put(f"{prefix}clip.mp4", base64.b64decode(VIDEO_PROBE_MP4_B64), content_type="video/mp4", allow_overwrite=True)
        logger.info(f"Uploaded video probe fixture to {mp4_object_uri}")

        return _UploadedFixtures(
            skill_object_url=skill_object_url,
            png_object_uri=png_object_uri,
            mp4_object_uri=mp4_object_uri,
        )

    @staticmethod
    def _build_modality_steps(task_id: str, fixtures: _UploadedFixtures, deploy_agent_id: str):
        """Build modality probe `PromptAgentTaskStep`s and the matching grading list.

        Every probe depends only on deploy-agent so they fan out in parallel
        once the agent is deployed. Adding a new probe is one new entry in
        MODALITY_PROBES, nothing else.
        """
        from agent_env.task_step import PromptAgentTaskStep
        from agent_env.task_step.task_step import TaskStepDependency
        prompt_steps: list[PromptAgentTaskStep] = []
        grading_probes: list[dict] = []
        for probe in MODALITY_PROBES:
            prompt_id = f"{task_id}-{probe.prompt_id_suffix}-prompt"
            parts = probe.parts(fixtures) if callable(probe.parts) else probe.parts
            prompt_steps.append(PromptAgentTaskStep(
                id=f"{task_id}-{probe.prompt_id_suffix}-prompt-step",
                version=None, parts=parts, prompt_id=prompt_id, timeout_seconds=probe.timeout_s,
                depends_on=[TaskStepDependency(task_step_id=deploy_agent_id)],
                fail_task_on_error=False,
            ))
            grading_probes.append({
                "modality": probe.modality,
                "prompt_id": prompt_id,
                "expected": probe.expected,
            })
        return prompt_steps, grading_probes

    @staticmethod
    async def _cleanup_sandboxes(context) -> None:
        from agent_env.env.env import DeployedSandboxEnv
        from agent_env.providers import build_sandbox_provider, get_agent_sandbox_provider, get_env_sandbox_provider
        for deployed_env in context.deployed_envs:
            if not isinstance(deployed_env, DeployedSandboxEnv):  # an env outside our sandboxes owns its own lifetime
                continue
            try:
                provider = build_sandbox_provider(deployed_env.sandbox_type) if deployed_env.sandbox_type else get_env_sandbox_provider()
                sandbox = await provider.get_sandbox(deployed_env.sandbox_id)
                await sandbox.terminate()
            except Exception as e:
                logger.warning(f"Failed to clean up env sandbox {deployed_env.sandbox_id}: {e}")
        for deployed_agent in context.deployed_agents:
            if not deployed_agent.sandbox_id:
                continue
            try:
                provider = build_sandbox_provider(deployed_agent.sandbox_type) if deployed_agent.sandbox_type else get_agent_sandbox_provider()
                sandbox = await provider.get_sandbox(deployed_agent.sandbox_id)
                await sandbox.terminate()
            except Exception as e:
                logger.warning(f"Failed to clean up agent sandbox {deployed_agent.sandbox_id}: {e}")


def clock_reading(reply: str, at: str, zone: str = CLOCK_PROBE_ZONE) -> dict:
    """What the agent's ``date`` showed of the frozen clock at ``at``: the first timestamp in ``reply``, whether it is
    that instant (``time``) and whether it carries ``zone``'s offset then (``zone``)."""
    expected = datetime.fromisoformat(at).astimezone(ZoneInfo(zone))
    shown = next(iter(_CLOCK_STAMP.findall(reply or "")), None)
    seen = datetime.strptime(shown, _CLOCK_STAMP_FORMAT) if shown else None
    return {"expected": expected.strftime(_CLOCK_STAMP_FORMAT), "shown": shown,
            "time": seen is not None and seen == expected,
            "zone": seen is not None and seen.utcoffset() == expected.utcoffset()}
