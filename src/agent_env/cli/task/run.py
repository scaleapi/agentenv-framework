"""Run a stored task."""

import asyncio
import copy
import csv
import json
import os
import textwrap
import time
from uuid import uuid4

import click

from agent_env.bundle.requires import UnmetRequirements
from agent_env.cli._install_prompt import offer_to_install
from agent_env.cli.banner import print_banner
from agent_env.cli.task._checks import runnable_task
from agent_env.config.model import ModelRole, role_model_overrides, run_model
from agent_env.entity.pins import PINS_KEY
from agent_env.config.runtime import GATEWAY_OVERRIDE, SERVICE_DB_OVERRIDE, WEBSITE_BROWSER_OVERRIDE
from agent_env.cli import submitted_runs
from agent_env.cli.utils import judge_samples_option, min_judge_agreement_option
from agent_env.task_step.task_steps.verifiers.judge_utils import judge_samples as judge_samples_rule
from agent_env.cli.identity import get_agent_env_client_id
from agent_env.cli.teardown_output import echo_finish_teardown, echo_teardown, gone
from agent_env.cli.usage_output import cost_line, sources_line
from agent_env.providers.sandbox_providers.local_docker.provider import LocalSandbox
from agent_env.runner.runner import KEEP_KEY, RunStatus
from agent_env.store.ids import derive_id, fs_safe, is_local_id, validate_local_id
from agent_env.store.routing import run_scope
from agent_env.task.interrupts import Interrupts
from agent_env.task.store import get_task_instance_store, new_instance_id
from agent_env.task.teardown import TeardownReport, attempt_epoch, kind, record_teardown, teardown_run
from agent_env.task.usage.summary import summarize
from agent_env.task_step.context import TaskStepContext, read_dual_keyed
from agent_env.task_step.task_steps.deploy_agent import DeployAgentTaskStep
from agent_env.task_step.context_ops import build_context_update_ops
from agent_env.task_step.task_steps.collect_artifacts import CollectArtifactsTaskStep
from agent_env.task_step.task_steps import conversation_checkpoint as checkpoints
from agent_env.task_step.task_steps.prompt_agent import is_prompt_step


def _indent(text: str, prefix: str = "    ") -> str:
    """Indent each line of text."""
    return textwrap.indent(text, prefix)


def _format_env(env) -> str:
    from agent_env.env.env import DeployedGatewayEnv, DeployedSandboxEnv

    fronted = isinstance(env, DeployedGatewayEnv)  # a record without a gateway has none of its URLs
    lines = [
        "deployed-env:",
        f"  instance_id: {env.instance_id}",
        f"  env_id: {env.env_id}",
        f"  env_version: {env.env_version}",
        *([f"  gateway_url: {env.gateway_url}"] if fronted else []),
        f"  mcp_url: {env.mcp_url}",
        *([f"  db_web_gateway_url: {env.db_web_gateway_url}", f"  db_mcp_gateway_url: {env.db_mcp_gateway_url}"]
          if fronted else []),
    ]
    if isinstance(env, DeployedSandboxEnv):  # an env outside our sandboxes has no sandbox to name
        lines.append(f"  sandbox_id: {env.sandbox_id}")
        if env.sandbox_type:
            lines.append(f"  sandbox_type: {env.sandbox_type}")
    if fronted and env.vnc_url:
        lines.append(f"  vnc_url: {env.vnc_url}")
    return "\n".join(lines)


def _format_agent(agent) -> str:
    lines = [
        "deployed-agent:",
        f"  agent_name: {agent.agent_name}",
        f"  api_url: {agent.api_url}",
    ]
    if agent.a2a_url:
        lines.append(f"  a2a_url: {agent.a2a_url}")
    if agent.sandbox_id:
        lines.append(f"  sandbox_id: {agent.sandbox_id}")
    if agent.sandbox_type:
        lines.append(f"  sandbox_type: {agent.sandbox_type}")
    if agent.a2a_card:
        lines.append(f"  agent_card: {json.dumps(agent.a2a_card, indent=2)}")
    return "\n".join(lines)


def _format_tool_access_change(change: dict) -> str:
    state = change.get("role_state_after") or {}
    disabled = state.get("disabled") or []
    allowed = state.get("allowed") or []
    requested = change.get("tools_requested") or []
    lines = [
        "tool-access-change:",
        f"  env_id: {change.get('env_id')}",
        f"  action: {change.get('action')}",
        f"  role: {change.get('role')}",
        f"  tools_requested ({len(requested)}): {requested if len(requested) <= 5 else requested[:5] + ['...']}",
        f"  role_state_after.disabled ({len(disabled)}): {disabled if len(disabled) <= 5 else disabled[:5] + ['...']}",
        f"  role_state_after.allowed ({len(allowed)}): {allowed if len(allowed) <= 5 else allowed[:5] + ['...']}",
    ]
    return "\n".join(lines)


def _format_server_config_changes(changes: list[dict]) -> str:
    lines = [f"server-config-applied ({len(changes)}):"]
    for c in changes:
        lines.append(f"  service={c.get('service')} uri={c.get('uri')} args={c.get('args')}")
    return "\n".join(lines)


def _trajectory_turn_label(pr, turn: int | None) -> str:
    """Which turn a listed trajectory is, since the list skips turns that stored none: "turn k of n", with the wake on
    an always_on step, whose turns count its nudges too, so turn k needn't be wake k; "last available" for a response
    url the per-turn list lacks."""
    if turn is None:
        return "last available"
    label = f"turn {turn} of {len(pr.target_agent_per_turn_trajectory_object_urls or [])}"
    record = next(iter((pr.target_agent_per_turn_trajectories or [])[turn - 1:turn]), None)
    if record is None or record.get("wake") is None:
        return label
    return f"{label} ({'nudge after wake' if record.get('nudge') else 'wake'} {record['wake']})"


def _format_prompt_response(pr) -> str:
    indented_response = _indent(pr.response, "    ")
    lines = [
        "prompt-response:",
        f"  prompt_id: {pr.prompt_id}",
        "  response: |",
        indented_response,
    ]
    if pr.agent_trajectory_object_url:
        lines.append(f"  agent_trajectory_object_url: {pr.agent_trajectory_object_url}")
    if len(trajectories := pr.distinct_trajectory_object_urls()) > 1:
        lines.append(f"  trajectory_object_urls ({len(trajectories)}, in turn order):")
        lines.extend(f"    - {_trajectory_turn_label(pr, turn)}: {url}" for turn, url in trajectories)
    if pr.agent_trajectory_object_prefix:
        lines.append(f"  agent_trajectory_object_prefix: {pr.agent_trajectory_object_prefix}")
    if pr.agent_trajectory_file_path:
        lines.append(f"  agent_trajectory_file_path: {pr.agent_trajectory_file_path}")
    if pr.tool_call_count is not None:
        lines.append(f"  tool_call_count: {pr.tool_call_count}")
    return "\n".join(lines)


def _format_verification_results(results) -> str:
    indented = _indent(json.dumps(results, indent=2), "    ")
    lines = [
        "verification-results: |",
        indented,
    ]
    return "\n".join(lines)


def _format_snapshot_capture(snap: dict) -> str:
    lines = [
        "agent-snapshot:",
        f"  artifact_id: {snap.get('id')}",
        f"  artifact_version: {snap.get('version')}",
        f"  bundle_object_url: {snap.get('bundle_object_url') or snap.get('bundle_s3_url')}",
        f"  source_agent_name: {snap.get('source_agent_name')}",
        f"  source_context_id: {snap.get('source_context_id')}",
    ]
    return "\n".join(lines)


def _format_loaded_snapshot(load: dict) -> str:
    lines = [
        "loaded-snapshot:",
        f"  context_id: {load.get('context_id')}",
        f"  source_artifact_id: {load.get('source_artifact_id')}",
        f"  source_artifact_version: {load.get('source_artifact_version')}",
    ]
    return "\n".join(lines)


# Per-step output attribution via the step type + the `[-1]` trick.
#
# Invariant: every step that appends to context.deployed_envs / .deployed_agents
# / .prompt_responses does so as the final synchronous op in execute() — no
# await after the append. Under asyncio, that guarantees `context.<bucket>[-1]`
# at the moment on_step_complete fires is *this* step's item, even under DAG
# parallelism (no yield between the append and the callback in the same
# coroutine). Verifier output is duck-typed via `verifier_id`.
def _step_output_lines(step, context) -> list[str]:
    if step.type == "deploy_env" and context.deployed_envs:
        return [_format_env(context.deployed_envs[-1])]
    if isinstance(step, DeployAgentTaskStep):
        # By name: with deploys in parallel, the last one deployed may be another step's.
        agent = next((a for a in reversed(context.deployed_agents) if a.agent_name == step.agent_name), None)
        if agent is None:
            return []
        lines = [_format_agent(agent)]
        # If this deploy step also loaded a snapshot, surface its provenance.
        loaded = context.metadata.get("agent_loaded_snapshots") or []
        match = next(
            (e for e in reversed(loaded) if e.get("agent_name") == agent.agent_name),
            None,
        )
        if match:
            lines.append(_format_loaded_snapshot(match))
        return lines
    if is_prompt_step(step):
        # This step's own response: a step running alongside it may have added a later one.
        match = next((r for r in reversed(context.prompt_responses) if r.step_id == step.id), None)
        if match:
            return [_format_prompt_response(match)]
    if step.type == "snapshot_agent_state":
        snapshots = context.metadata.get("agent_snapshots") or []
        match = next((s for s in reversed(snapshots) if s.get("capture_step_id") == step.id), None)
        if match:
            return [_format_snapshot_capture(match)]
    if step.type == "modify_env_tool_access":
        changes = context.metadata.get("tool_access_changes") or []
        match = next((c for c in reversed(changes) if c.get("step_id") == step.id), None)
        if match:
            return [_format_tool_access_change(match)]
    if step.type == "apply_server_config":
        changes = [c for c in (context.metadata.get("server_config_changes") or []) if c.get("step_id") == step.id]
        if changes:
            return [_format_server_config_changes(changes)]
    vid = getattr(step, "verifier_id", None)
    if vid:
        vdata = context.metadata.get("verifications", {}).get(vid)
        if vdata:
            return _format_verifier_output(vid, vdata)
    return []


def _format_verifier_output(vid: str, vdata: dict) -> list[str]:
    lines: list[str] = []
    compact_url = read_dual_keyed(vdata, "compact_trajectory_s3_uri", "compact_trajectory_object_url")
    if compact_url:
        lines.append(f"compact_trajectory_object_url (verifier_id={vid}): {compact_url}")
    judge_url = read_dual_keyed(vdata, "judge_trajectory_s3_uri", "judge_trajectory_object_url")
    if judge_url:
        lines.append(f"judge_trajectory_object_url (verifier_id={vid}): {judge_url}")
    command = vdata.get("command")
    if command is not None:
        lines.append(f"command (verifier_id={vid}): {command}")
    exit_code = vdata.get("exit_code")
    if exit_code is not None:
        timed_out = vdata.get("timed_out", False)
        lines.append(f"exit_code (verifier_id={vid}): {exit_code} (timed_out={timed_out})")
    stdout_artifact = vdata.get("stdout_artifact")
    if stdout_artifact:
        lines.append(
            f"stdout_artifact (verifier_id={vid}): "
            f"{stdout_artifact.get('id')} v{stdout_artifact.get('version')} -> "
            f"{read_dual_keyed(stdout_artifact, 's3_url', 'object_url')}"
        )
    stdout_head = vdata.get("stdout_head")
    if stdout_head:
        lines.append(f"stdout_head (verifier_id={vid}):")
        for line in stdout_head.splitlines():
            lines.append(f"  {line}")
    stderr_artifact = vdata.get("stderr_artifact")
    if stderr_artifact:
        lines.append(
            f"stderr_artifact (verifier_id={vid}): "
            f"{stderr_artifact.get('id')} v{stderr_artifact.get('version')} -> "
            f"{read_dual_keyed(stderr_artifact, 's3_url', 'object_url')}"
        )
    stderr_head = vdata.get("stderr_head")
    if stderr_head:
        lines.append(f"stderr_head (verifier_id={vid}):")
        for line in stderr_head.splitlines():
            lines.append(f"  {line}")
    extracted = vdata.get("extracted_files")
    if extracted:
        lines.append(f"extracted_files (verifier_id={vid}):")
        for path, parsed in extracted.items():
            if isinstance(parsed, dict):
                lines.append(f"  {path}: {json.dumps(parsed, default=str)[:600]}")
            elif parsed is None:
                lines.append(f"  {path}: <unavailable>")
            else:
                lines.append(f"  {path}: {str(parsed)[:600]}")
    results = vdata.get("results")
    if results:
        lines.append(f"verification (verifier_id={vid}):")
        lines.append(_format_verification_results(results))
    score = vdata.get("score")
    if score is not None:
        lines.append(f"score (verifier_id={vid}): {score}")
    return lines


def _write_context(context, task_id, output_dir, prefix=""):
    """Write context JSON to output_dir and print the path."""
    os.makedirs(output_dir, exist_ok=True)
    filename = f"{fs_safe(task_id)}_{uuid4().hex[:8]}.json"
    output_path = os.path.join(output_dir, filename)
    with open(output_path, "w") as f:
        json.dump(context.to_safe_dict(), f, indent=2)
    click.echo(click.style(f"{prefix}Task context written to: {output_path}", fg="blue"))


def _stamp_agent_env_client_metadata(context_metadata: dict, client_id: str | None) -> None:
    if client_id:
        context_metadata.setdefault("agent_env_hub", {}).setdefault("caller", client_id)


def _kept(tagged_contexts) -> list:
    """Each run that still has sandboxes up, with them: what ``--keep`` held, and nothing a teardown took down."""
    kept = [(tag, context, TeardownReport.skipped(context).left) for tag, context in tagged_contexts]
    return [(tag, context, left) for tag, context, left in kept if left]


def _tear_down_kept(kept) -> None:
    """Tear down what the runs kept; a Ctrl-C stops it. Counts signals afresh, so the one that got here doesn't."""
    count = sum(len(left) for _, _, left in kept)
    click.echo(f"\nTearing down {count} {'sandbox' if count == 1 else 'sandboxes'} (Ctrl-C again to stop now)")
    epochs = [attempt_epoch(context.instance_id) for _, context, _ in kept]
    with Interrupts() as stopper:
        try:
            reports = stopper.run(stopper.stopping(teardown_run(context) for _, context, _ in kept))
        except asyncio.CancelledError:
            click.echo(click.style("Stopped the teardown; what it hadn't reached is still up.", fg="yellow"))
            reports = [TeardownReport.skipped(context) for _, context, _ in kept]
        else:
            for (tag, _, _), report in zip(kept, reports):
                echo_teardown(tag, report)
    contexts = [context for _, context, _ in kept]
    for context, report, epoch in zip(contexts, reports, epochs):
        if epoch is not None:
            record_teardown(context.instance_id, context, report, epoch)
    echo_finish_teardown([context.instance_id for context, report in zip(contexts, reports)
                          if context.instance_id and any(not gone(sandbox) for sandbox in report.still_up)])


def _settle_kept(tagged_contexts, interrupts: Interrupts, interrupted) -> None:
    """``--keep``'s end: hold what the runs left up until Ctrl-C, unless Ctrl-C already ended the runs, which tears
    down what the ones that finished first kept."""
    if interrupted is None:
        _hold(tagged_contexts, interrupts)
    elif kept := _kept(tagged_contexts):
        _tear_down_kept(kept)


_HOLD_POLL_SECONDS = 0.2  # how often a hold looks for the Ctrl-C that ends it


def _hold(tagged_contexts, interrupts: Interrupts) -> None:
    """Print what ``--keep`` left up, wait for Ctrl-C or SIGTERM, then tear it down; another one stops that."""
    kept = _kept(tagged_contexts)
    count = sum(len(left) for _, _, left in kept)
    if not count:
        click.echo("\nNothing to keep up: no run left a sandbox.")
        return
    click.echo("\nKept up:")
    for tag, _, left in kept:
        for sandbox in left:
            folder = LocalSandbox.find_work_dir(sandbox.sandbox_id) if sandbox.sandbox_type == "local" else None
            click.echo(f"  {f'{tag} ' if tag else ''}{sandbox.sandbox_id}  {kind(sandbox)}{f'  {folder}' if folder else ''}")
    noun = "sandbox" if count == 1 else "sandboxes"
    click.echo(f"\nHolding {count} {noun} up; Ctrl-C tears {'it' if count == 1 else 'them'} down.")
    while not interrupts.count:
        time.sleep(_HOLD_POLL_SECONDS)
    if interrupts.count > 1:
        return
    _tear_down_kept(kept)


def _ended(runs) -> list:
    """Each run that ended on its own, with its stored context: what ``--keep`` leaves this command to tear down. The
    runner tears a cancelled one down itself."""
    return [(run.tag, TaskStepContext.from_dict(run.instance.context)) for run in runs
            if run.done and run.record.status is not RunStatus.CANCELED and run.instance and run.instance.context]


def _stored(task, context: TaskStepContext) -> str:
    """A new instance holding ``context``, for the runner to continue a run from, recorded where the task's run records
    go. A write that fails raises: the run would otherwise continue from an empty context."""
    instance_id = new_instance_id(task.id)
    store = get_task_instance_store()
    with run_scope(task.id):
        store.upsert_instance(instance_id, task.id, task.version, len(task.steps), context.metadata["start_step"])
        store.seed_context(instance_id, build_context_update_ops(None, context))
    return instance_id


@click.command()
@click.option("--id", "task_id", required=True, help="Task id")
@click.option("--version", "task_version", default=None, type=int, help="Task version (defaults to latest)")
@click.option("--output-dir", default=None, type=click.Path(file_okay=False), help="Directory to write context JSON output")
@click.option("--k", "k", default=1, type=int, help="Number of parallel task runs")
@click.option("--agent-model", default=None, type=str, help="Override the model used by prompt_agent steps")
@click.option("--user-model", default=None, type=str, help="Override the model the user simulator runs on")
@click.option("--judge-model", default=None, type=str, help="Override the model rubrics_verifier judges grade with")
@judge_samples_option
@min_judge_agreement_option
@click.option("--agent-artifact-id", default=None, type=str, help="Override the agent image artifact for deploy_agent steps")
@click.option("--start-step", default=0, type=int, help="0-based step index to start execution from")
@click.option("--context-json", default=None, type=click.Path(exists=True, dir_okay=False), help="Path to a JSON file to seed the TaskStepContext")
@click.option("--litellm-api-key", default=None, type=str, help="Override LITELLM_API_KEY for this run; a secret:KEY or env:NAME reference is resolved where it is used")
@click.option("--judge-litellm-api-key", default=None, type=str, help="Override LITELLM_API_KEY used by rubrics_verifier judge agents (falls back to --litellm-api-key, then to config secret); a secret:KEY or env:NAME reference is resolved where it is used")
@click.option("--apply-trajectory-filter/--no-trajectory-filter", "apply_trajectory_filter", default=None, help="Force trajectory filtering on/off for rubrics_verifier (overrides the step's trajectory_filter setting)")
@click.option("--a2a-agent-id", default=None, type=str,
              help="Override A2A agent id for deploy_agent and install_agent steps; an agent other than the step's own runs at its latest version, never the step's pinned one (pin it with user_overrides.a2a_agent_version in --context-json); a user sim's agent keeps its own")
@click.option("--agent-sandbox", default=None,
              help="Override agent sandbox backend(s) for deploy_agent steps; comma-separated for fallback chain (e.g. 'modal,local')")
@click.option("--env-sandbox", default=None,
              help="Override env sandbox backend(s) for deploy_env steps; comma-separated for fallback chain (e.g. 'modal,local')")
@click.option("--gateway-env-id", default=None, type=str,
              help="Override default_gateway_env_id (required when --env-sandbox=modal until the default gateway image is rebuilt)")
@click.option("--service-db-env-id", default=None, type=str,
              help="Override default_service_db_env_id (on Modal its images must be in the configured image store)")
@click.option("--website-browser-env-id", default=None, type=str,
              help="Override default_website_browser_env_id, the browser a deploy with websites adds")
@click.option("--env-state-type", default=None, type=str,
              help="Override the env state type for deploy_env steps")
@click.option("--env-state-instance-id", default=None, type=str,
              help="Attach env to an existing EnvStateInstance")
@click.option("--checkpoint-turns", is_flag=True,
              help="Have each prompt_agent step write a checkpoint at turn boundaries (each agent's session, each "
                   "env's state and clock, the models it runs, the step's records), which --resume-from goes on from")
@click.option("--checkpoint-interval", default=None, type=click.FloatRange(min=0),
              help="With --checkpoint-turns, skip a turn boundary less than this many seconds after the last checkpoint "
                   "or the start of the conversation (default 900; 0 checkpoints every turn). Each checkpoint re-exports "
                   "the env's services whose data changed, which takes minutes on a large one")
@click.option("--resume-from", default=None, type=str,
              help="Go on with a conversation a run left unfinished, from its latest turn checkpoint: the checkpoint's "
                   "checkpoint.json url, the run's context JSON or --output-dir, or its instance id. The task runs on "
                   "fresh sandboxes, at the checkpoint's task version and the env and agent versions the run read; its "
                   "prompt_agent step restores the envs (checking each against the checkpoint), the agents' sessions "
                   "and its records, refuses to go on with anything it can't restore or another model, and goes on at "
                   "the next turn; grading reads the whole conversation. With --task-version, it goes on under that "
                   "version instead when all it changes is user sim lines (a post-turn hook's line or nudge) of the "
                   "resumed step not given by the checkpoint, and the verifiers after it; when the latest checkpoint "
                   "already gave such a line, the latest one before it that didn't")
@click.option("--keep", is_flag=True,
              help="Keep what a run deployed up when it ends, print it, and tear it down on Ctrl-C; while it holds, "
                   "another terminal can resume the run with --start-step and --context-json. Without it, each run "
                   "is torn down as it ends, as Ctrl-C mid-run always does.")
def run(task_id: str, task_version: int | None, output_dir: str | None, k: int, agent_model: str | None, user_model: str | None, judge_model: str | None, judge_samples: int | None, min_judge_agreement: float | None, agent_artifact_id: str | None, start_step: int, context_json: str | None, litellm_api_key: str | None, judge_litellm_api_key: str | None, apply_trajectory_filter: bool | None, a2a_agent_id: str | None, agent_sandbox: str | None, env_sandbox: str | None, gateway_env_id: str | None, service_db_env_id: str | None, website_browser_env_id: str | None, env_state_type: str | None, env_state_instance_id: str | None, checkpoint_turns: bool, checkpoint_interval: float | None, resume_from: str | None, keep: bool):
    """Run a task through the configured [runner] and follow it.

    Each run's sandboxes are torn down as it ends, passed or failed; its instance and context JSON stay.
    --keep holds them up until Ctrl-C instead. Ctrl-C or SIGTERM mid-run cancels the runs, which tears them down,
    and exits 130 (143 for SIGTERM); a second one stops waiting."""
    if k < 1:
        raise click.BadParameter("must be at least 1", param_hint="'--k'")
    resumed = None
    if resume_from:
        if k != 1:
            raise click.BadParameter("a resume goes on with one run", param_hint="'--k'")
        if start_step:
            raise click.BadParameter("a resume runs the task from its first step on fresh sandboxes",
                                     param_hint="'--start-step'")
        if context_json:
            raise click.BadParameter("a resume starts from the checkpoint, not a context", param_hint="'--context-json'")
        resumed = _checkpoint_to_resume(resume_from, task_id, task_version, agent_model)
        task_version = resumed["task_version"]
        agent_model = resumed["agent_model"]

    if output_dir is None:
        output_dir = f"/tmp/taskid={fs_safe(task_id)}-run{uuid4().hex[:6]}"
    if context_json:
        with open(context_json) as f:
            initial_context = TaskStepContext.from_dict(json.load(f))
        click.echo(f"Loaded context from {context_json}")
    else:
        initial_context = TaskStepContext()
    client_id = get_agent_env_client_id()
    _stamp_agent_env_client_metadata(initial_context.metadata, client_id)
    initial_context.metadata.setdefault("run_group_id", uuid4().hex)
    if litellm_api_key:
        initial_context.metadata.setdefault("user_overrides", {})["litellm_api_key"] = litellm_api_key
    if judge_litellm_api_key:
        initial_context.metadata.setdefault("user_overrides", {})["judge_litellm_api_key"] = judge_litellm_api_key
    if apply_trajectory_filter is not None:
        initial_context.metadata.setdefault("user_overrides", {})["apply_trajectory_filter"] = apply_trajectory_filter
    if a2a_agent_id:
        initial_context.metadata.setdefault("user_overrides", {})["a2a_agent_id"] = a2a_agent_id
    if models := role_model_overrides(user_model, judge_model):
        initial_context.metadata.setdefault("user_overrides", {}).update(models)
    if sampled := judge_samples_rule.overrides(judge_samples, min_judge_agreement):
        initial_context.metadata.setdefault("user_overrides", {}).update(sampled)
    if agent_sandbox:
        initial_context.metadata.setdefault("user_overrides", {})["agent_sandbox"] = agent_sandbox
    if env_sandbox:
        initial_context.metadata.setdefault("user_overrides", {})["env_sandbox"] = env_sandbox
    if env_state_type:
        initial_context.metadata.setdefault("user_overrides", {})["env_state_type"] = env_state_type
    if env_state_instance_id:
        initial_context.metadata.setdefault("user_overrides", {})["env_state_instance_id"] = env_state_instance_id
    if gateway_env_id:
        initial_context.metadata.setdefault("user_overrides", {})[GATEWAY_OVERRIDE] = gateway_env_id
    if service_db_env_id:
        initial_context.metadata.setdefault("user_overrides", {})[SERVICE_DB_OVERRIDE] = service_db_env_id
    if website_browser_env_id:
        initial_context.metadata.setdefault("user_overrides", {})[WEBSITE_BROWSER_OVERRIDE] = website_browser_env_id
    if resumed is not None:
        overrides = initial_context.metadata.setdefault("user_overrides", {})
        for key, value in resumed["user_overrides"].items():   # the dead run's, unless this command sets one
            overrides.setdefault(key, value)
        _check_resumed_models(resumed, overrides)
        if resumed.get("seed") is not None:
            initial_context.metadata.setdefault("seed", resumed["seed"])
        initial_context.metadata[checkpoints.RESUME_KEY] = resumed["resume"]
        click.echo(f"Resuming {resumed['resume']['step_id']} after turn {resumed['resume']['turn']} from "
                   f"{resumed['resume']['checkpoint_url']}")
    if checkpoint_turns:
        initial_context.metadata.setdefault("user_overrides", {})[checkpoints.CHECKPOINT_OVERRIDE] = True
    if checkpoint_interval is not None:
        initial_context.metadata.setdefault("user_overrides", {})[checkpoints.INTERVAL_OVERRIDE] = checkpoint_interval
    initial_context.metadata["start_step"] = start_step
    initial_context.metadata[KEEP_KEY] = keep
    initial_context.metadata["task_id"] = task_id

    click.echo(f"Fetching task: id={task_id} version={task_version or 'latest'}...")
    task = _runnable(task_id, task_version, initial_context.metadata)
    click.echo(f"Found task: id={task.id} version={task.version} steps={len(task.steps)}")
    initial_context.metadata["task_version"] = task.version
    if resumed is not None:
        _check_resumable(task, resumed["resume"]["step_id"])

    print_banner()

    tags = [f"[run {i}]" for i in range(1, k + 1)] if k > 1 else [""]
    submissions = [(tag, task, copy.deepcopy(initial_context.metadata),
                    _stored(task, initial_context) if context_json else None) for tag in tags]
    runs: list[submitted_runs.SubmittedRun] = []
    with Interrupts() as interrupts:
        try:
            submitted_runs.follow(interrupts, submissions, runs, agent_model=agent_model,
                                  agent_artifact_id=agent_artifact_id, step_lines=_step_output_lines if k == 1 else None)
        except Exception:
            if keep and (kept := _kept(_ended(runs))):
                _tear_down_kept(kept)
            raise
        interrupted = interrupts.signum if interrupts.count else None
        click.echo()
        unexported = False
        for run in runs:
            if run.instance is None or run.instance.context is None:
                continue
            context = TaskStepContext.from_dict(run.instance.context)
            prefix = f"{run.tag} " if run.tag else ""
            try:
                _write_context(context, task.id, output_dir, prefix=prefix)
            except OSError as e:
                unexported = True
                click.echo(click.style(f"{prefix}Couldn't write the run's context: {e}", fg="red"))
        completed = sum(run.completed for run in runs)
        if interrupted is not None:
            click.echo(click.style("Task cancelled." if k == 1 else f"{completed}/{k} runs completed.", fg="red"))
        elif completed == k and not unexported:
            click.echo(click.style("Task completed!" if k == 1 else f"All {k} runs completed!", fg="blue"))
        elif k > 1:
            click.echo(click.style(f"{completed}/{k} runs completed, {k - completed}/{k} failed.", fg="red"))
        _echo_usage(runs, k)
        if keep:
            _settle_kept(_ended(runs), interrupts, interrupted)
    if interrupted is not None:
        raise SystemExit(128 + interrupted)
    if completed < k or unexported:
        raise SystemExit(1)


def _checkpoint_to_resume(reference: str, task_id: str, task_version: int | None, agent_model: str | None) -> dict:
    """What a resume from the checkpoint ``reference`` names runs with: the checkpoint, the task version it was written
    under and the dead run's solver model override (refusing another version, or a solver model other than the one
    the conversation ran), its overrides, with the entity versions it read pinned, and its seed."""
    try:
        url = checkpoints.resolve(reference)
        record = checkpoints.read_json(url)
    except checkpoints.CheckpointNotFound as e:
        raise click.ClickException(str(e)) from None
    if record.get("format") != checkpoints.FORMAT:
        raise click.ClickException(f"{url} is not a conversation checkpoint this agent-env reads "
                                   f"({record.get('format')!r}, not {checkpoints.FORMAT!r})")
    if record.get("task_id") and record["task_id"] != task_id:
        raise click.ClickException(f"the checkpoint is of task {record['task_id']!r}, not {task_id!r}")
    version = record.get("task_version")
    task_changes = None
    if task_version is not None and version is not None and task_version != version:
        url, record, task_changes = _onto_version(reference, url, record, task_id, version, task_version)
    solver = ((record.get("models") or {}).get("solver") or {}).get("model")
    if agent_model and agent_model != (solver or record.get("agent_model")):
        raise click.ClickException(f"the conversation's solver ran {solver or record.get('agent_model')!r}; a resume "
                                   f"can't go on with {agent_model!r}")
    overrides = checkpoints.inherited_overrides(record)
    pins = copy.deepcopy(overrides.get(PINS_KEY) or {})
    for pinned_kind, versions in (record.get("pins") or {}).items():
        for entity_id, entity_version in versions.items():
            pins.setdefault(pinned_kind, {}).setdefault(entity_id, entity_version)
    if pins:
        overrides[PINS_KEY] = pins
    metadata = (record.get("context") or {}).get("metadata") or {}
    return {
        "task_version": task_version if task_version is not None else version,
        "agent_model": agent_model or record.get("agent_model"),
        "models": record.get("models") or {},
        "user_overrides": overrides,
        "seed": metadata.get("seed"),
        "resume": {"checkpoint_url": url, "step_id": record["step_id"], "turn": record["turn"],
                   "from_instance_id": record.get("instance_id"), "segment": int(record.get("segment") or 0) + 1,
                   "env_changes": record.get("env_changes_segments") or {},
                   **({"task_changes": task_changes} if task_changes is not None else {})},
    }


def _onto_version(reference: str, url: str, record: dict, task_id: str, version: int,
                  task_version: int) -> tuple[str, dict, dict]:
    """The checkpoint a resume under ``task_version`` of the task goes on from, its record, and what that version
    changes (``conversation_resume.task_changes``, which the step checks again): refused unless the new version changes
    nothing but the resumed step's user sim lines (``checkpoints.task_changes``) and the verifiers after it, and the
    checkpoint gave none of those lines yet. When it gave one and ``reference`` didn't name the checkpoint itself, the
    run's latest earlier checkpoint that gave none of them is taken instead."""
    from agent_env.store.base import NotFoundError
    from agent_env.task.lint import is_verifier
    from agent_env.task.task import Task

    try:
        old, new = Task.get(task_id, version), Task.get(task_id, task_version)
    except NotFoundError as e:
        raise click.ClickException(f"the checkpoint was written by version {version} of the task; a resume under "
                                   f"version {task_version} compares the two, and {e}") from None
    step_id = record["step_id"]
    lines, grading, refused = checkpoints.task_changes(old.to_dict(), new.to_dict(), step_id,
                                                       {step.id for step in new.steps if is_verifier(step)})
    if refused:
        raise click.ClickException(
            f"the checkpoint was written by version {version} of the task; a resume goes on under version "
            f"{task_version} only when it changes nothing but the user sim's lines in step {step_id!r}'s post-turn "
            f"hooks ({', '.join(sorted(checkpoints.USER_SIM_LINE_KEYS))}) and the verifiers after that step, and it "
            f"also changes: {'; '.join(refused)}")
    said = checkpoints.said_lines(record, lines)
    if said and not reference.rstrip("/").endswith(checkpoints.CHECKPOINT_FILE):
        for other in checkpoints.earlier_in_run(record):
            earlier = checkpoints.read_json(other)
            if (earlier.get("format") == checkpoints.FORMAT and earlier.get("task_version") == version
                    and earlier.get("step_id") == step_id and int(earlier.get("turn") or 0) >= 1
                    and not checkpoints.said_lines(earlier, lines)):
                click.echo(f"The checkpoint after turn {record['turn']} already gave the user sim the line(s) at "
                           f"{', '.join(line['path'] for line in said)}; resuming from the one after turn "
                           f"{earlier['turn']} instead")
                url, record, said = other, earlier, []
                break
    if said:
        raise click.ClickException(
            f"the checkpoint after turn {record['turn']} already gave the user sim the line(s) version {task_version} "
            f"rewords ({', '.join(line['path'] for line in said)}), and the conversation went on from them; pass the "
            "checkpoint.json url of an earlier checkpoint of the run, from before they were given"
            + ("" if reference.rstrip("/").endswith(checkpoints.CHECKPOINT_FILE) else
               " (the run wrote none that didn't give them)"))
    for line in lines:
        click.echo(f"Version {task_version} rewords {step_id}.{line['path']}, which the checkpoint hasn't given yet")
    for change in grading:
        click.echo(f"Version {task_version} changes verifier {change['step_id']!r} ({', '.join(change['paths'])}), "
                   "which grades the whole conversation once it ends")
    return url, record, {"from_version": version, "to_version": task_version, "lines": lines, "grading": grading}


def _check_resumed_models(resumed: dict, overrides: dict) -> None:
    """Refuse a resume whose user sim would run another model than the conversation's did; the step checks every
    setting again once it knows what each agent runs."""
    before = ((resumed.get("models") or {}).get("user_sim") or {}).get("model")
    now = run_model(ModelRole.USER_SIMULATOR, overrides)
    if before and now and before != now:
        raise click.ClickException(f"the conversation's user sim ran {before!r}; a resume can't go on with {now!r}")


#: Steps whose state a checkpoint can't keep, so a task that runs one isn't resumed.
_UNRESUMABLE_STEPS = frozenset({"register_env_triggers", "register_agent_triggers"})


def _check_resumable(task, step_id: str) -> None:
    """Refuse a resume of a task whose checkpointed step isn't a step of it, follows another prompting step (a resume
    runs every step before it again, and an earlier conversation would be had a second time), or that registers
    triggers, which would start over and fire again."""
    ids = [step.id for step in task.steps]
    if step_id not in ids:
        raise click.ClickException(f"task {task.id} v{task.version} has no step {step_id!r} to resume")
    earlier = [step.id for step in task.steps[:ids.index(step_id)] if is_prompt_step(step)]
    if earlier:
        raise click.ClickException(f"step {step_id!r} follows prompting step(s) {earlier}, which a resume would run "
                                   "again; only a task's first conversation can be resumed")
    triggers = [step.id for step in task.steps if step.type in _UNRESUMABLE_STEPS]
    if triggers:
        raise click.ClickException(f"task {task.id} v{task.version} registers triggers ({triggers}), whose state a "
                                   "checkpoint can't keep: resumed, they would start over and fire again")


def _echo_usage(runs, k: int) -> None:
    """Each run's cost by role and model from its ledger, the runs' total when there were several, and where the costs
    came from."""
    ledgers = [(run.tag, run.instance.usage if run.instance else []) for run in runs]
    for tag, ledger in ledgers:
        if cost := cost_line(summarize(ledger)):
            click.echo(f"{tag} {cost}" if tag else cost)
    total = summarize(entry for _, ledger in ledgers for entry in ledger)
    if k > 1 and (cost := cost_line(total, f"Cost over {k} runs", attempts=False)):
        click.echo(cost)
    if sources := sources_line(total):
        click.echo(sources)


def _runnable(task_id: str, task_version: int | None, metadata: dict):
    """The stored task, checked before the first step a run with ``metadata`` runs (``runnable_task``); a refusal for
    what it requires offers, in a terminal, to install it and run the command again."""
    try:
        return runnable_task(task_id, task_version, metadata, say=click.echo)
    except UnmetRequirements as e:
        offer_to_install(e)
        raise


def _seed_universe_id(task, seed: dict) -> str | None:
    """The universe a seed's runs collect into, so runs of one seed share it: derived from the task version and the
    seed's id, else its name. None leaves collect_artifacts to name it after the run."""
    seed_name = seed.get("id") or seed.get("name")
    return derive_id(task.id, f"v{task.version}-{seed_name}") if seed_name else None


@click.command("run-batch")
@click.option("--id", "task_id", required=True, help="Task id")
@click.option("--version", "task_version", default=None, type=int, help="Task version (defaults to latest)")
@click.option("--seeds", required=True, type=click.Path(exists=True, dir_okay=False), help="CSV file with one row per seed")
@click.option("--concurrency", default=5, type=click.IntRange(min=1), help="Max parallel task runs")
@click.option("--output-dir", default=None, type=click.Path(file_okay=False), help="Directory to write context JSON outputs")
@click.option("--agent-model", default=None, type=str, help="Override the model used by prompt_agent steps")
@click.option("--user-model", default=None, type=str, help="Override the model the user simulator runs on")
@click.option("--judge-model", default=None, type=str, help="Override the model rubrics_verifier judges grade with")
@judge_samples_option
@min_judge_agreement_option
@click.option("--agent-artifact-id", default=None, type=str, help="Override the agent image artifact for deploy_agent steps")
@click.option("--litellm-api-key", default=None, type=str, help="Override LITELLM_API_KEY for all runs; a secret:KEY or env:NAME reference is resolved where it is used")
@click.option("--judge-litellm-api-key", default=None, type=str, help="Override LITELLM_API_KEY used by rubrics_verifier judge agents; a secret:KEY or env:NAME reference is resolved where it is used")
@click.option("--apply-trajectory-filter/--no-trajectory-filter", "apply_trajectory_filter", default=None, help="Force trajectory filtering on/off for rubrics_verifier")
@click.option("--agent-sandbox", default=None,
              help="Override agent sandbox backend(s) for deploy_agent steps; comma-separated for fallback chain (e.g. 'modal,local')")
@click.option("--env-sandbox", default=None,
              help="Override env sandbox backend(s) for deploy_env steps; comma-separated for fallback chain (e.g. 'modal,local')")
@click.option("--env-state-type", default=None, type=str,
              help="Override the env state type for deploy_env steps")
@click.option("--env-state-instance-id", default=None, type=str,
              help="Attach env to an existing EnvStateInstance")
@click.option("--keep", is_flag=True,
              help="Keep what each run deployed up when it ends, print it, and tear it down on Ctrl-C. Without it, "
                   "each run is torn down as it ends, as Ctrl-C mid-batch always does.")
def run_batch(task_id: str, task_version: int | None, seeds: str, concurrency: int, output_dir: str | None, agent_model: str | None, user_model: str | None, judge_model: str | None, judge_samples: int | None, min_judge_agreement: float | None, agent_artifact_id: str | None, litellm_api_key: str | None, judge_litellm_api_key: str | None, apply_trajectory_filter: bool | None, agent_sandbox: str | None, env_sandbox: str | None, env_state_type: str | None, env_state_instance_id: str | None, keep: bool):
    """Run a task through the configured [runner] once per seed in a CSV file, and follow the runs.

    Each run's sandboxes are torn down as it ends; --keep holds them up until Ctrl-C instead. Ctrl-C or
    SIGTERM mid-batch cancels the runs, which tears them down, and exits 130 (143 for SIGTERM); a second one stops
    waiting.

    Each row in the CSV becomes a seed dict passed to the task via
    context.metadata["seed"]. Prompt templates with <placeholder> variables
    are rendered using the seed values before being sent to the agent.
    """
    if output_dir is None:
        output_dir = f"/tmp/taskid={fs_safe(task_id)}-batch{uuid4().hex[:6]}"

    # Read seeds from CSV
    with open(seeds, newline="") as f:
        reader = csv.DictReader(f)
        seed_rows = [row for row in reader if any(row.values())]

    click.echo(f"Loaded {len(seed_rows)} seeds from {seeds}")
    if not seed_rows:
        raise click.ClickException("No seeds found in CSV")

    metadata = {"run_group_id": uuid4().hex, "task_id": task_id, KEEP_KEY: keep}
    _stamp_agent_env_client_metadata(metadata, get_agent_env_client_id())
    given = {"litellm_api_key": litellm_api_key, "judge_litellm_api_key": judge_litellm_api_key,
             "apply_trajectory_filter": apply_trajectory_filter, "user_model": user_model, "judge_model": judge_model,
             "judge_samples": judge_samples, "min_judge_agreement": min_judge_agreement,
             "agent_sandbox": agent_sandbox, "env_sandbox": env_sandbox, "env_state_type": env_state_type,
             "env_state_instance_id": env_state_instance_id}
    if overrides := {key: value for key, value in given.items() if value is not None and value != ""}:
        metadata["user_overrides"] = overrides
    click.echo(f"Fetching task: id={task_id} version={task_version or 'latest'}...")
    task = _runnable(task_id, task_version, metadata)
    click.echo(f"Found task: id={task.id} version={task.version} steps={len(task.steps)}")
    suffixes = {step.universe_id_suffix or "" for step in task.steps if isinstance(step, CollectArtifactsTaskStep)}
    if is_local_id(task.id) and suffixes:
        for index, seed in enumerate(seed_rows, 1):
            universe_id = _seed_universe_id(task, seed)
            for suffix in sorted(suffixes) if universe_id else ():
                try:
                    validate_local_id(universe_id + suffix)
                except ValueError as e:
                    raise click.ClickException(f"seed {index} can't name an @local universe: {e}") from e
    click.echo(click.style(f"Running {len(seed_rows)} seeds with concurrency={concurrency}...", fg="blue"))
    click.echo()

    print_banner()


    submissions = []
    for index, seed in enumerate(seed_rows, 1):
        universe_id = _seed_universe_id(task, seed)
        seeded = {**copy.deepcopy(metadata), "seed": seed, **({"universe_id": universe_id} if universe_id else {})}
        tag = f"[seed {index}: {seed.get('name', seed.get('repo_url', f'seed-{index}'))[:50]}]"
        submissions.append((tag, task, seeded, None))
    runs: list[submitted_runs.SubmittedRun] = []
    with Interrupts() as interrupts:
        try:
            submitted_runs.follow(interrupts, submissions, runs, agent_model=agent_model,
                                  agent_artifact_id=agent_artifact_id, limit=concurrency)
        except Exception:
            if keep and (kept := _kept(_ended(runs))):
                _tear_down_kept(kept)
            raise
        interrupted = interrupts.signum if interrupts.count else None
        click.echo()
        unexported = False
        for index, run in enumerate(runs, 1):
            if run.instance is None or run.instance.context is None:
                continue
            try:
                _write_context(TaskStepContext.from_dict(run.instance.context), f"{task_id}-seed{index}", output_dir,
                               prefix=f"{run.tag} ")
            except OSError as e:
                unexported = True
                click.echo(click.style(f"{run.tag} Couldn't write the run's context: {e}", fg="red"))
        completed = sum(run.completed for run in runs)
        for run in runs:
            if not run.completed:
                click.echo(click.style(f"{run.tag} {run.outcome if run.done else 'CANCELLED'}", fg="red"))
        if completed < len(seed_rows):
            click.echo(click.style(f"{completed}/{len(seed_rows)} succeeded, "
                                   f"{len(seed_rows) - completed}/{len(seed_rows)} failed.", fg="red"))
        elif not unexported:
            click.echo(click.style(f"All {len(seed_rows)} seeds completed!", fg="blue"))
        if keep:
            _settle_kept(_ended(runs), interrupts, interrupted)
    if interrupted is not None:
        raise SystemExit(128 + interrupted)
    if completed < len(seed_rows) or unexported:
        raise SystemExit(1)
