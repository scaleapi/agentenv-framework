"""Deploy A2A agent task step."""
from __future__ import annotations

import asyncio
import logging
from collections.abc import Iterable, Mapping
from typing import Any, ClassVar, Optional

import httpx
from agentenv_protocol import client as protocol_v1
from agentenv_protocol.computer.card import COMPUTER
from agentenv_protocol.a2a_agent import (
    AGENT_CONFIG_V1,
    BuiltinTools,
    NamespaceChangelogEnableResponse,
    ObjectChangelogApplyResponse,
    ObjectSnapshotLoadResponse,
    card_request_accepts,
)
from jsonschema import Draft202012Validator
from jsonschema.exceptions import best_match

from agent_env.a2a_agent import protocol
from agent_env.a2a_agent.a2a_agent import A2AAgent, DEFAULT_A2A_PORT, unwritten_local_agent
from agent_env.artifact.artifacts.cli import CliArtifact
from agent_env.a2a_agent.object_transfer import (
    REPLY_TIMEOUT_SECONDS,
    TRANSFER_TIMEOUT_SECONDS,
    changelog_apply_call,
    changelog_enable_call,
    check_changelog_applied,
    invoke_transfer,
    snapshot_load_call,
)
from agent_env.a2a_agent.staging import StagedObjectStore, transfer_store
from agent_env.config import ConfigError, get_config
from agent_env.config.model import ModelRole, endpoint_host, run_api_key, run_endpoint
from agent_env.env.env import DeployedEnv, DeployedSandboxEnv, Env, require_gateway_url, website_child
from agent_env.env.envs.mcp_server import MCPServerEnv
from agent_env.env.envs.multi_env import MultiEnv
from agent_env.env.gateway import AGENT_ENV_ROLE_HEADER
from agent_env.env.gateway.constants import (
    AGENT_ENV_CLI_SERVICES_HEADER,
    DEFAULT_ROLE,
    EXT_CLI_INTERFACE_URI,
)
from agent_env.providers.sandbox_providers.local_docker.provider import host_url_for
from agent_env.providers.sandbox_providers.sandbox_provider import (
    SANDBOX_MODE_VM,
    reachable_url,
    sandbox_request_headers_for_url,
)
from agent_env.providers.sandbox_providers.sandbox import NetworkPolicy
from agent_env.task_step.context import DeployedAgent, StepContextError, TaskStepContext
from agent_env.entity.refs import EntityRef
from agent_env.entity.scopes import FieldScope
from agent_env.task_step.task_step import TaskStep, TaskStepDependency
from agent_env.task_step.task_steps.mcp_cli_builder.codegen import ROLE_ENV_VAR, VIA_ENV_VAR
from agent_env.task_step.task_steps.add_skills import _build_skill_for_installed_cli
from agent_env.attribution import deploy_attribution
from agent_env.store.base import NotFoundError
from agent_env.store.ids import is_local_id

logger = logging.getLogger(__name__)


def linked_sandbox_problem(sandbox_name: str, sandbox_mode: str, ports: Iterable[int | str]) -> str | None:
    """Why an agent can't be placed on the sandbox ``sandbox_name``, deployed in ``sandbox_mode`` with ``ports``
    reachable, or None when it can: only a VM can host another container, and the agent is reached on its A2A port."""
    if sandbox_mode != SANDBOX_MODE_VM:
        return (f"Cannot link agent to sandbox '{sandbox_name}' (mode={sandbox_mode!r}); only VM-mode sandboxes can "
                "host an additional agent container")
    if str(DEFAULT_A2A_PORT) not in {str(port) for port in ports}:
        return (f"Sandbox '{sandbox_name}' does not expose port {DEFAULT_A2A_PORT}; re-deploy DeploySandboxTaskStep "
                f"with exposed_ports=[{DEFAULT_A2A_PORT}]")
    return None


def _mcp_add_request(mcp_ext: dict) -> dict:
    """The request contract the card declares for mcp-config `add`."""
    request = mcp_ext.get("params", {}).get("methods", {}).get("add", {}).get("request", {})
    return request if isinstance(request, dict) else {}


def _mcp_add_body(mcp_ext: dict, url: str, headers: dict | None, card_name: str | None, role: str | None = None) -> dict:
    """Body for the agent's mcp-config `add`. The card name and the role header ride along only when the card's `add`
    takes them, judged on the exact field set sent; what an env does with the role is the env's business."""
    request = _mcp_add_request(mcp_ext)
    body: dict = {"url": url}
    if headers:
        body["headers"] = dict(headers)
    if card_name and card_request_accepts(request, ("url", "name")):
        body["name"] = card_name
    if role and card_request_accepts(request, {*body, "headers"}):
        body.setdefault("headers", {})[AGENT_ENV_ROLE_HEADER] = role
    return body


def _choose_mcp_url(agent, env) -> str:
    """The env's MCP URL, as reachable from wherever the agent runs. An env outside our sandboxes is at a URL this
    machine reaches."""
    url = env.mcp_url
    if not isinstance(env, DeployedSandboxEnv):
        return host_url_for(url, agent.sandbox_type)
    return reachable_url(url, from_sandbox_type=env.sandbox_type, to_sandbox_type=agent.sandbox_type)


def _mcp_children(env: DeployedEnv) -> list[protocol_v1.ChildEnv]:
    return [child for child in protocol_v1.children(env.environment_card or {})
            if not website_child(child) or child.find_extension(COMPUTER) is not None]


def live_mcp_url(env_id: str) -> str:
    """The MCP URL of an env that is referenced by id but never deployed here.

    Such an env is a pointer at a live endpoint: it exposes ``mcp_url`` and has no
    deployment to bind to.
    """
    url = getattr(Env.get(env_id), "mcp_url", None)
    if not isinstance(url, str) or not url.strip().startswith(("http://", "https://")):
        raise RuntimeError(
            f"Env '{env_id}' is not in context.deployed_envs; add a DeployEnvTaskStep "
            "for it, or reference an env that exposes a live http(s) 'mcp_url'."
        )
    return url.strip()


def _deploy_step_of(deployed_env: DeployedEnv) -> Optional[str]:
    return (deployed_env.metadata or {}).get("deploy_step_id")


def bound_deployment(
    context: TaskStepContext, env_id: str, *, env_step_id: Optional[str], step_id: str,
) -> Optional[DeployedEnv]:
    """The deployment of `env_id` that step `step_id` acts on, by `env_step_id`, or None if it isn't deployed here."""
    matches = [d for d in context.deployed_envs if d.env_id == env_id]
    if env_step_id is not None:
        # A filter, not a hint: an unmatched id is an error, never a substitute.
        # Envs with no deployments fall through to the caller's live-endpoint path.
        named = [d for d in matches if _deploy_step_of(d) == env_step_id]
        if matches and not named:
            raise RuntimeError(
                f"step '{step_id}': env_step_id '{env_step_id}' names no deployment of "
                f"env '{env_id}' (deployed by: {[_deploy_step_of(d) for d in matches]})"
            )
        matches = named
    if len(matches) > 1:
        raise RuntimeError(
            f"step '{step_id}': {len(matches)} deployments of env '{env_id}' "
            f"(deployed by: {[_deploy_step_of(d) for d in matches]}). Set env_step_id "
            "to the deploy_env step this step should act on."
        )
    return matches[0] if matches else None


def picks_another_agent(user_overrides: Mapping, stored_id: Optional[str]) -> bool:
    """Whether a run-wide ``a2a_agent_id`` names an agent other than the step's own, which the step's pinned version
    says nothing about."""
    picked = user_overrides.get("a2a_agent_id")
    if not picked or stored_id:
        return bool(picked) and picked != stored_id
    try:
        return picked != get_config().get_default_a2a_agent_id()
    except ConfigError:  # a pick needs no default agent, so an unreadable one must not fail the run
        return True


def _skill_fields(skill: dict) -> dict:
    """A ``skills`` entry as ``A2AAgent.register_skill`` arguments. ``content`` is an older name for
    ``skill_md``, and ``skill_s3_url`` and ``s3_uri`` for ``object_url``; ``skill_md`` is sent verbatim."""
    skill_md = skill.get("skill_md", skill.get("content"))
    return {
        "name": skill.get("name", ""),
        "description": skill.get("description", ""),
        "skill_md": skill_md,
        "object_url": (
            skill.get("object_url", skill.get("skill_s3_url", skill.get("s3_uri"))) if skill_md is None else None
        ),
    }



def _config_request(agent_config: dict | None) -> dict:
    """The ``set`` request description of a card's agent-config extension."""
    return ((agent_config or {}).get("params") or {}).get("methods", {}).get("set", {}).get("request", {})


def _check_builtin_tools(agent_config: dict | None, agent_name: str, selection: dict) -> None:
    """Refuse a selection of the agent's own tools that its card's agent-config extension can't take: it has no
    ``builtin_tools``, or its schema doesn't name a tool the selection does."""
    if (problem := _builtin_tools_problem(agent_config, selection)) is not None:
        raise RuntimeError(f"Agent '{agent_name}' {problem}")


def _check_peer_tools(agent_config: dict | None, agent_name: str) -> None:
    """Refuse to turn off the peer_agents tools of an agent whose card's agent-config extension can't take
    ``peer_tools``: it would keep them."""
    if "peer_tools" not in _config_request(agent_config).get("supported", []):
        raise RuntimeError(f"Agent '{agent_name}' cannot have its peer_agents tools turned off: its card's "
                           f"{AGENT_CONFIG_V1.uri} takes no 'peer_tools'")

class DeployAgentTaskStep(TaskStep):
    type: ClassVar[str] = "deploy_agent"
    entity_refs = (
        EntityRef.env("env_ids[]"),
        EntityRef.agent("a2a_agent_id", version_field="a2a_agent_version"),
        EntityRef.artifact(
            "agent_snapshot_files_artifact_id",
            version_field="agent_snapshot_files_artifact_version",
            artifact_type="file_artifact_universe",
        ),
    )
    # The agent changelog stays the task's: without it the agent starts fresh instead of from the earlier run's state,
    # and nothing left in the task says so.
    field_scopes = {**TaskStep.field_scopes, "a2a_agent_id": FieldScope.USER, "a2a_agent_version": FieldScope.USER,
                    "env_vars": FieldScope.USER, "sandbox_type": FieldScope.USER, "litellm_base_url": FieldScope.USER}
    # Whether a card that can't take the step's system prompt fails the step; off, it is skipped with a warning.
    system_prompt_required: ClassVar[bool] = False
    # The role the deployed agent's model calls play, whose run overrides name its endpoint and key.
    model_role: ClassVar[ModelRole] = ModelRole.SOLVER

    def __init__(
        self,
        id: str,
        version: Optional[int],
        env_ids: Optional[list[str | dict[str, str]]] = None,
        env_step_id: Optional[str] = None,
        a2a_agent_id: Optional[str] = None,
        a2a_agent_version: Optional[int] = None,
        agent_name: Optional[str] = None,
        agent_description: Optional[str] = None,
        env_vars: Optional[dict[str, str]] = None,
        skills: Optional[list[dict]] = None,
        system_prompt: Optional[str] = None,
        disk_size_gb: Optional[float] = None,
        litellm_base_url: Optional[str] = None,
        sandbox_type: Optional[str] = None,
        ttl_seconds: Optional[int] = None,
        cpu: Optional[float] = None,
        memory_mb: Optional[int] = None,
        agent_snapshot_files_artifact_id: Optional[str] = None,
        agent_snapshot_files_artifact_version: Optional[int] = None,
        agent_snapshot_target_context_id: Optional[str] = None,
        network_policy: Optional[dict] = None,
        role: Optional[str] = None,
        builtin_tools: Optional[dict] = None,
        peer_tools: Optional[bool] = None,
        web_tools: Optional[bool] = None,
        enable_agent_changelog: bool = False,
        agent_changelog_toolcall_position_exclusive: Optional[int] = None,
        sandbox_name: Optional[str] = None,
        enable_docker: bool = False,
        depends_on: Optional[list[TaskStepDependency]] = None,
        fail_task_on_error: bool = True,
        metadata: Optional[dict] = None,
        agent_changelog_object_url: Optional[str] = None,
    ):
        super().__init__(id, version, depends_on=depends_on, fail_task_on_error=fail_task_on_error)
        self.env_ids: list[str] = []
        self._env_interfaces: list[str | None] = []
        for entry in env_ids or []:
            if isinstance(entry, str):
                self.env_ids.append(entry)
                self._env_interfaces.append(None)
            elif (isinstance(entry, dict) and isinstance(entry.get("id"), str) and entry["id"]
                  and entry.get("interface") in ("mcp", "cli")):
                self.env_ids.append(entry["id"])
                self._env_interfaces.append(entry["interface"])
            else:
                raise ValueError(f'env_ids entries must be an id or {{"id": "<id>", "interface": "mcp"|"cli"}}, '
                                 f"not {entry!r}")
        self.env_step_id = env_step_id
        self.a2a_agent_id = a2a_agent_id
        self.a2a_agent_version = a2a_agent_version
        self.agent_name = agent_name or TaskStep.DEFAULT_AGENT_NAME
        self.agent_description = agent_description
        self.env_vars = env_vars or {}
        self.skills = skills or []
        self.system_prompt = system_prompt
        self.disk_size_gb = disk_size_gb
        self.litellm_base_url = litellm_base_url
        self.sandbox_type = sandbox_type
        self.ttl_seconds = ttl_seconds
        self.cpu = cpu
        self.memory_mb = memory_mb
        self.agent_snapshot_files_artifact_id = agent_snapshot_files_artifact_id
        self.agent_snapshot_files_artifact_version = agent_snapshot_files_artifact_version
        self.agent_snapshot_target_context_id = agent_snapshot_target_context_id
        self.metadata = metadata or {}
        self.network_policy = NetworkPolicy.from_dict(network_policy).to_dict() if network_policy else None
        self.role = role or None
        self.builtin_tools = (None if builtin_tools is None
                              else BuiltinTools[str].model_validate(builtin_tools).model_dump(exclude_none=True))
        # False: the agent gets no peer_agents MCP tools, so it can't message the task's other agents.
        if peer_tools is not None and not isinstance(peer_tools, bool):
            raise ValueError(f"peer_tools must be true or false, not {peer_tools!r}")
        self.peer_tools = peer_tools
        # False: the agent's own web search and fetch tools are off, whichever agent it is; its MCP tools stay.
        if web_tools is not None and not isinstance(web_tools, bool):
            raise ValueError(f"web_tools must be true or false, not {web_tools!r}")
        self.web_tools = web_tools
        self.enable_agent_changelog = enable_agent_changelog
        self.agent_changelog_object_url = agent_changelog_object_url
        self.agent_changelog_toolcall_position_exclusive = agent_changelog_toolcall_position_exclusive
        if (
            self.agent_changelog_toolcall_position_exclusive is not None
            and not self.agent_changelog_object_url
        ):
            raise ValueError(
                "agent_changelog_toolcall_position_exclusive requires agent_changelog_object_url"
            )
        self.sandbox_name = sandbox_name
        # Rootless Docker-in-Docker for the agent (not the VM socket); VM mode only.
        self.enable_docker = enable_docker

    def to_dict(self) -> dict:
        base = super().to_dict()
        base["env_ids"] = [env_id if interface is None else {"id": env_id, "interface": interface}
                           for env_id, interface in zip(self.env_ids, self._env_interfaces)]
        base["env_step_id"] = self.env_step_id
        base["a2a_agent_id"] = self.a2a_agent_id
        base["a2a_agent_version"] = self.a2a_agent_version
        base["agent_name"] = self.agent_name
        base["agent_description"] = self.agent_description
        base["env_vars"] = self.env_vars
        base["skills"] = self.skills
        base["system_prompt"] = self.system_prompt
        base["disk_size_gb"] = self.disk_size_gb
        base["litellm_base_url"] = self.litellm_base_url
        base["sandbox_type"] = self.sandbox_type
        base["ttl_seconds"] = self.ttl_seconds
        base["cpu"] = self.cpu
        base["memory_mb"] = self.memory_mb
        base["agent_snapshot_files_artifact_id"] = self.agent_snapshot_files_artifact_id
        base["agent_snapshot_files_artifact_version"] = self.agent_snapshot_files_artifact_version
        base["agent_snapshot_target_context_id"] = self.agent_snapshot_target_context_id
        base["metadata"] = self.metadata
        base["network_policy"] = self.network_policy
        base["role"] = self.role
        base["builtin_tools"] = self.builtin_tools
        base["peer_tools"] = self.peer_tools
        base["web_tools"] = self.web_tools
        base["enable_agent_changelog"] = self.enable_agent_changelog
        base["agent_changelog_object_url"] = self.agent_changelog_object_url
        base["agent_changelog_toolcall_position_exclusive"] = self.agent_changelog_toolcall_position_exclusive
        base["sandbox_name"] = self.sandbox_name
        base["enable_docker"] = self.enable_docker
        return base

    @classmethod
    def from_dict(cls, data: dict) -> DeployAgentTaskStep:
        return cls(
            **cls._base_from_dict(data),
            env_ids=data.get("env_ids"),
            env_step_id=data.get("env_step_id"),
            a2a_agent_id=data.get("a2a_agent_id"),
            a2a_agent_version=data.get("a2a_agent_version"),
            agent_name=data.get("agent_name"),
            agent_description=data.get("agent_description"),
            env_vars=data.get("env_vars"),
            skills=data.get("skills"),
            system_prompt=data.get("system_prompt"),
            disk_size_gb=data.get("disk_size_gb"),
            litellm_base_url=data.get("litellm_base_url"),
            sandbox_type=data.get("sandbox_type"),
            ttl_seconds=data.get("ttl_seconds"),
            cpu=data.get("cpu"),
            memory_mb=data.get("memory_mb"),
            agent_snapshot_files_artifact_id=data.get("agent_snapshot_files_artifact_id"),
            agent_snapshot_files_artifact_version=data.get("agent_snapshot_files_artifact_version"),
            agent_snapshot_target_context_id=data.get("agent_snapshot_target_context_id"),
            metadata=dict(data.get("metadata") or {}),
            network_policy=data.get("network_policy"),
            role=data.get("role"),
            builtin_tools=data.get("builtin_tools"),
            peer_tools=data.get("peer_tools"),
            web_tools=data.get("web_tools"),
            enable_agent_changelog=data.get("enable_agent_changelog", False),
            agent_changelog_object_url=data.get("agent_changelog_object_url"),
            agent_changelog_toolcall_position_exclusive=data.get("agent_changelog_toolcall_position_exclusive"),
            sandbox_name=data.get("sandbox_name"),
            enable_docker=data.get("enable_docker", False),
        )

    def run_fields(self, context: TaskStepContext) -> dict[str, Any]:
        fields = super().run_fields(context)
        fields["a2a_agent_id"], fields["a2a_agent_version"] = self._resolve_agent_ref(context)
        return fields

    def _resolve_agent_ref(self, context: TaskStepContext) -> tuple[str, Optional[int]]:
        """Agent id and version for this run: this step's ``step_overrides`` win over the run-wide override and the stored values; an overridden id takes the override's version (latest when unset), never the stored agent's pin."""
        step_overrides = self.step_param_overrides(context)
        user_overrides = context.metadata.get("user_overrides", {})
        if "a2a_agent_id" in step_overrides:
            return step_overrides["a2a_agent_id"], step_overrides.get("a2a_agent_version")
        agent_id = user_overrides.get("a2a_agent_id") or self.a2a_agent_id or get_config().get_default_a2a_agent_id()
        if "a2a_agent_version" in step_overrides:
            return agent_id, step_overrides["a2a_agent_version"]
        if "a2a_agent_version" in user_overrides:
            return agent_id, user_overrides["a2a_agent_version"]
        return agent_id, None if picks_another_agent(user_overrides, self.a2a_agent_id) else self.a2a_agent_version

    def _run_system_prompt(self, context: TaskStepContext) -> Optional[str]:
        """The system prompt this run sets on the agent: ``system_prompt`` with the run's ``<seed>`` placeholders
        filled in; None for none."""
        system_prompt = self.system_prompt
        seed = context.metadata.get("seed", {})
        if system_prompt is not None and seed:
            for key, value in seed.items():
                system_prompt = system_prompt.replace(f"<{key}>", str(value))
        return system_prompt

    def _system_prompt_refused(self, why: str, skipping: str) -> None:
        """The agent's card can't take the system prompt: fail the step when ``system_prompt_required``, else warn."""
        if self.system_prompt_required:
            raise RuntimeError(f"{why}, so {self.type} '{self.id}' can't set its system prompt")
        logger.warning(why + skipping)

    async def execute(self, context: TaskStepContext) -> TaskStepContext:
        # An agent is recorded in the context only once it is configured, so one that fails on the way there
        # (a snapshot or changelog that can't be loaded, say) is closed here, or no teardown would find it.
        deployed: list = []
        try:
            return await self._execute(context, deployed)
        except BaseException:
            for agent in deployed:
                await agent.close()
            raise

    async def _execute(self, context: TaskStepContext, deployed_agents: list) -> TaskStepContext:
        from agent_env.a2a_agent import A2AAgent
        from agent_env.providers.sandbox_providers.sandbox_provider import (
            build_sandbox_provider,
            get_sandbox_provider,
        )

        # Resolved before anything is provisioned so an unbound env fails before a sandbox exists.
        env_deployments = {
            env_id: bound_deployment(context, env_id, env_step_id=self.env_step_id, step_id=self.id)
            for env_id in self.env_ids
        }

        existing = next((a for a in context.deployed_agents if a.agent_name == self.agent_name), None)
        if existing is not None:
            raise StepContextError(f"Agent with name '{self.agent_name}' is already deployed")

        linked_sandbox = None
        if self.sandbox_name:
            ds = next((s for s in context.deployed_sandboxes if s.sandbox_name == self.sandbox_name), None)
            if ds is None:
                raise StepContextError(
                    f"Sandbox '{self.sandbox_name}' not found in context.deployed_sandboxes; "
                    f"deploy it with DeploySandboxTaskStep before this step"
                )
            if problem := linked_sandbox_problem(self.sandbox_name, ds.sandbox_mode, ds.tunnel_urls or ()):
                raise RuntimeError(problem)
            provider = (
                build_sandbox_provider(ds.sandbox_type) if ds.sandbox_type else get_sandbox_provider()
            )
            linked_sandbox = await provider.get_sandbox(ds.sandbox_id)
            logger.info(
                f"Linking agent '{self.agent_name}' to pre-existing sandbox "
                f"'{self.sandbox_name}' (sandbox_id={ds.sandbox_id}, type={ds.sandbox_type})"
            )

        config = get_config()
        user_overrides = context.metadata.get("user_overrides", {})
        a2a_agent_id, a2a_agent_version = self._resolve_agent_ref(context)
        try:
            agent = A2AAgent.get(a2a_agent_id, a2a_agent_version)
        except NotFoundError:
            if not is_local_id(a2a_agent_id):
                raise
            raise NotFoundError(unwritten_local_agent(a2a_agent_id, "a2a_agent_id")) from None
        requested_disk = user_overrides.get("agent_disk_size_gb") or self.disk_size_gb
        min_disk = agent.metadata.get("min_disk_size_gb")
        agent_disk_size_gb = max(requested_disk or 0, min_disk or 0) or None
        env_vars = {**(self.env_vars or {}), **self._model_endpoint(context)}
        default_env_vars = getattr(agent, "default_env_vars", {})
        # The step's own env_vars, then its role, then the agent's default: the order the agent's env gets them in.
        cli_role = (self.env_vars.get(ROLE_ENV_VAR) or self.role or default_env_vars.get(ROLE_ENV_VAR)
                    or DEFAULT_ROLE)
        if self.role is not None:
            env_vars.setdefault(ROLE_ENV_VAR, cli_role)

        resolved_sandbox_type = user_overrides.get("agent_sandbox") or self.sandbox_type
        deploy_kwargs = {"env_vars": env_vars if env_vars else None}
        if agent_disk_size_gb is not None:
            deploy_kwargs["disk_size_gb"] = agent_disk_size_gb
        if resolved_sandbox_type is not None:
            deploy_kwargs["sandbox_type"] = resolved_sandbox_type
        resolved_ttl = self._resolved_ttl_seconds(context)
        deploy_kwargs["ttl_seconds"] = resolved_ttl
        if self.cpu is not None:
            deploy_kwargs["cpu"] = self.cpu
        if self.memory_mb is not None:
            deploy_kwargs["memory"] = self.memory_mb
        deploy_kwargs["attribution"] = deploy_attribution(self, context)
        _policy_override = user_overrides.get("network_policy")
        resolved_policy = _policy_override if _policy_override is not None else self.network_policy
        if resolved_policy is not None:
            deploy_kwargs["network_policy"] = NetworkPolicy.from_dict(resolved_policy)
        if self.enable_docker:
            deploy_kwargs["enable_docker"] = True
        if linked_sandbox is not None:
            deploy_kwargs["sandbox"] = linked_sandbox
        deployed = await agent.deploy(**deploy_kwargs)
        deployed_agents.append(agent)
        a2a_url = deployed.a2a_url
        card = deployed.agent_card
        logger.info(f"A2A agent '{a2a_agent_id}' deployed at {a2a_url}")

        mcp_ext = A2AAgent.find_extension(card, A2AAgent.EXT_MCP_CONFIG)
        registrations: list[tuple[str, dict]] = []
        cli_installations: list[tuple[DeployedEnv, dict]] = []
        env_interfaces: dict[str, dict[str, str]] = {}
        for env_id, interface in zip(self.env_ids, self._env_interfaces):
            deployed_env = env_deployments[env_id]
            if deployed_env is not None:
                url = _choose_mcp_url(deployed, deployed_env)
                card_name = (deployed_env.environment_card or {}).get("name")
                if not card_name:
                    logger.warning(f"Env {env_id} has no env card name; the agent will pick its own MCP alias")
            else:
                url = host_url_for(live_mcp_url(env_id), deployed.sandbox_type)
                card_name = None
            endpoints = [(url, card_name, sandbox_request_headers_for_url(url))]
            cli_services = []
            names = [child.known_as for child in _mcp_children(deployed_env)] if deployed_env is not None else []
            env_interfaces[env_id] = {name: "mcp" for name in names or [card_name or env_id]}
            if interface == "cli":
                if deployed_env is None:
                    logger.info("Env %s has no deployment for CLI installation; falling back to MCP", env_id)
                else:
                    cli_refs, interfaces = self._cli_interfaces(deployed_env)
                    env_interfaces[env_id] = interfaces
                    cli_installations.extend((deployed_env, ref) for ref in cli_refs)
                    if "mcp" in interfaces.values() and mcp_ext is None:
                        raise StepContextError(f"Agent '{self.agent_name}' needs MCP configuration for env '{env_id}' fallback services")
                    if "cli" in interfaces.values() and mcp_ext is None:
                        logger.info("Agent %s has no MCP configuration; env %s's gateway tools are not registered",
                                    self.agent_name, env_id)
                        endpoints = []
                    elif "cli" in interfaces.values():
                        if protocol_v1.find_extension(deployed_env.environment_card or {}, EXT_CLI_INTERFACE_URI) is None:
                            raise StepContextError(f"Env '{env_id}' gateway does not support CLI interfaces; deploy an updated gateway")
                        cli_services = [name for name, selected in interfaces.items() if selected == "cli"]
            if mcp_ext:
                for url, name, headers in endpoints:
                    if cli_services:
                        headers = {**headers, AGENT_ENV_CLI_SERVICES_HEADER: ",".join(cli_services)}
                    body = _mcp_add_body(mcp_ext, url, headers, name, self.role)
                    if cli_services and not card_request_accepts(_mcp_add_request(mcp_ext), body):
                        raise StepContextError(f"Agent '{self.agent_name}' cannot carry MCP CLI-services headers for env '{env_id}'")
                    registrations.append((env_id, body))

        # One install per artifact, so every reference to it must agree on its version and gateway; and every CLI
        # lands in /opt/cli/<command_name>/, so two artifacts can't share a command name.
        cli_targets: dict[str, tuple[CliArtifact, str]] = {}
        command_owners: dict[str, str] = {}
        for deployed_env, cli_ref in cli_installations:
            gateway_url = reachable_url(require_gateway_url(deployed_env, "Installing a CliArtifact"),
                                        from_sandbox_type=deployed_env.sandbox_type, to_sandbox_type=deployed.sandbox_type)
            artifact = await asyncio.to_thread(CliArtifact.get, cli_ref["id"], cli_ref.get("version"))
            previous = cli_targets.get(artifact.id)
            if previous is not None and previous[0].version != artifact.version:
                raise StepContextError(f"CLI artifact '{artifact.id}' is needed at versions {previous[0].version} and "
                                       f"{artifact.version}; one agent installs one version of it")
            if previous is not None and previous[1] != gateway_url:
                raise StepContextError(f"CLI artifact '{artifact.id}' is needed against different gateways "
                                       f"('{previous[1]}' and '{gateway_url}'); one agent cannot install it for both envs")
            owner = command_owners.setdefault(artifact.command_name, artifact.id)
            if owner != artifact.id:
                raise StepContextError(f"CLI artifacts '{owner}' and '{artifact.id}' both install the command "
                                       f"'{artifact.command_name}'; one would overwrite the other")
            cli_targets[artifact.id] = (artifact, gateway_url)

        identity_payload: dict[str, str] = {"name": self.agent_name}
        if self.agent_description is not None:
            identity_payload["description"] = self.agent_description
        if self.role is not None:
            identity_payload["role"] = self.role
        agent_config = A2AAgent.find_extension(card, A2AAgent.EXT_AGENT_CONFIG)
        builtin_tools, web_off = _web_tools_from_selection(agent_config, self.builtin_tools)
        web_tools = False if web_off else self.web_tools
        if web_off:
            logger.warning(f"Agent '{self.agent_name}' doesn't name the web tools builtin_tools "
                           f"{self.builtin_tools} turns off; turning its own web tools off with web_tools instead")
        if builtin_tools is not None:
            # Before the first request to the agent, so an agent that would keep its own tools never runs the task.
            _check_builtin_tools(agent_config, self.agent_name, builtin_tools)
            identity_payload["builtin_tools"] = builtin_tools
        if self.peer_tools is not None:
            if not self.peer_tools:
                # Before the first request to the agent, as for builtin_tools.
                _check_peer_tools(agent_config, self.agent_name)
            identity_payload["peer_tools"] = self.peer_tools
        if web_tools is None and resolved_policy and NetworkPolicy.from_dict(resolved_policy).restricts_egress:
            # Hosted search reaches the model provider through the endpoint any such policy allows, so only the agent
            # can turn it off. Best effort: an agent that can't is deployed as it is, as before the policy had a say.
            if _takes_web_tools(agent_config):
                web_tools = False
            else:
                logger.warning(f"Agent '{self.agent_name}' keeps its own web tools under a network policy that "
                               f"restricts egress: its card's {AGENT_CONFIG_V1.uri} takes no 'web_tools'")
        if web_tools is not None:
            if not web_tools:
                # Before the first request to the agent, as for builtin_tools.
                _check_web_tools(agent_config, self.agent_name)
            identity_payload["web_tools"] = web_tools
        identity = A2AAgent.negotiate_agent_config(card, identity_payload)
        if self.role is not None:
            carried_by = [via for via, carried in (
                ("role headers on the MCP registrations",
                 any(body.get("headers", {}).get(AGENT_ENV_ROLE_HEADER) == self.role
                     for _, body in registrations)),
                (A2AAgent.EXT_AGENT_CONFIG, identity is not None and "role" in identity.fields),
                (ROLE_ENV_VAR + " on the installed CLIs", bool(cli_installations) and cli_role == self.role),
            ) if carried]
            if not carried_by:
                # Before the first request to the agent, so a role that cannot reach the env is never registered or recorded.
                raise RuntimeError(
                    f"Agent '{self.agent_name}' cannot carry role '{self.role}': its card takes neither 'headers' on "
                    f"{A2AAgent.EXT_MCP_CONFIG} add nor 'role' in {A2AAgent.EXT_AGENT_CONFIG}, "
                    f"so the role would never reach the env"
                )
            logger.info(f"Role '{self.role}' reaches '{self.agent_name}' through {' and '.join(carried_by)}")

        if registrations:
            endpoint = a2a_url + mcp_ext["params"]["endpoint"]
            async with httpx.AsyncClient() as client:
                for env_id, body in registrations:
                    logger.info(f"Registering MCP for env {env_id} via {body['url']}")
                    resp = await client.post(endpoint, json=body, headers=deployed.control_headers, timeout=180)
                    if resp.status_code >= 400:
                        logger.error(f"Failed to register MCP {env_id}: {resp.status_code} {resp.text}")
                    resp.raise_for_status()
                    logger.info(f"Registered MCP {env_id}: {resp.json()}")

        skill_ext = A2AAgent.find_extension(card, A2AAgent.EXT_SKILL_CONFIG)
        if skill_ext and self.skills:
            for skill in self.skills:
                result = await A2AAgent.register_skill(deployed, **_skill_fields(skill))
                logger.info(f"Registered skill: {result}")

        system_prompt = self._run_system_prompt(context)
        if system_prompt is not None:
            config_ext = A2AAgent.find_extension(card, A2AAgent.EXT_AGENT_CONFIG)
            if config_ext is None:
                self._system_prompt_refused(
                    f"Agent '{self.agent_name}' does not advertise {A2AAgent.EXT_AGENT_CONFIG}", " — skipping system_prompt")
            else:
                supported = (config_ext.get("params") or {}).get("methods", {}).get("set", {}).get("request", {}).get("supported", [])
                if "system_prompt" not in supported:
                    self._system_prompt_refused(
                        f"Agent '{self.agent_name}' does not list 'system_prompt' in supported agent-config fields",
                        " — skipping")
                else:
                    endpoint = a2a_url + (config_ext.get("params") or {}).get("endpoint", "/ext/agent-config")
                    await protocol.post_agent_config(endpoint, {"system_prompt": system_prompt},
                                                     headers=deployed.control_headers)
                    logger.info(f"Set system_prompt on agent '{self.agent_name}'")

        if identity is not None:
            await protocol.post_agent_config(a2a_url + identity.endpoint, identity.fields,
                                             headers=deployed.control_headers)
            card.update(identity.fields)
            logger.info(f"Stamped card identity on '{self.agent_name}': {sorted(identity.fields)}")

        default_model = config.resolve_model(ModelRole.SOLVER).model
        if default_model and not context.default_agent_model:
            context.default_agent_model = default_model
            logger.info(f"Set context.default_agent_model to '{default_model}'")

        if self.agent_snapshot_files_artifact_id:
            await self._load_snapshot(a2a_url, card, a2a_agent_id, context, sandbox_type=deployed.sandbox_type,
                                      headers=deployed.control_headers)

        if self.agent_changelog_object_url:
            await self._apply_agent_changelog(a2a_url, card, context, sandbox_type=deployed.sandbox_type,
                                              headers=deployed.control_headers)

        installed_clis = dict((context.metadata.get("installed_clis") or {}).get(self.agent_name) or {})
        for deployed_env, cli_ref in cli_installations:
            artifact, gateway_url = cli_targets[cli_ref["id"]]
            await self._install_env_cli(context, deployed, deployed_env, artifact, gateway_url, installed_clis, cli_role)

        if self.enable_agent_changelog:
            await self._configure_agent_changelog(
                a2a_url, card, context, expires_in=resolved_ttl, sandbox_type=deployed.sandbox_type,
                headers=deployed.control_headers,
            )

        context.deployed_agents.append(DeployedAgent(
            agent_name=self.agent_name,
            api_url=a2a_url,
            sandbox_id=deployed.sandbox_id,
            sandbox_type=deployed.sandbox_type,
            a2a_url=a2a_url,
            a2a_card=card,
            instance_id=deployed.instance_id,
            role=self.role,
            network_policy=deployed.network_policy,
            env_ids=list(self.env_ids),
            env_bindings={env_id: (d.metadata or {}).get("deploy_step_id")
                          for env_id, d in env_deployments.items() if d is not None},
            control_token=deployed.control_token,
            model_endpoint_host=endpoint_host(agent.model_base_url(env_vars, get_config())),
        ))
        # An agent deployed while a clock is armed follows it, as sync_env_clock had every agent then.
        from agent_env.a2a_agent.clock import follow_armed_clocks
        await follow_armed_clocks(context, context.deployed_agents[-1])
        if cli_installations:
            context.metadata.setdefault("installed_clis", {}).setdefault(self.agent_name, {}).update(installed_clis)
        context.metadata.setdefault("env_interfaces", {}).setdefault(self.agent_name, {}).update(env_interfaces)
        return context

    def _cli_interfaces(self, deployed_env: DeployedEnv) -> tuple[list[dict], dict[str, str]]:
        env = Env.get(deployed_env.env_id, deployed_env.env_version)
        servers = env.mcp_server_envs if isinstance(env, MultiEnv) else [env]
        cli_refs = list(env.metadata.get("cli_artifacts") or []) if isinstance(env, MultiEnv) else []
        interfaces = {}
        for server in servers:
            name = getattr(server, "environment_name", None) or (deployed_env.environment_card or {}).get("name") or env.id
            cli_ref = server.metadata.get("cli_artifact") if isinstance(server, MCPServerEnv) else None
            interfaces[name] = "cli" if cli_ref else "mcp"
            if cli_ref:
                cli_refs.append(cli_ref)
            else:
                logger.info("Env %s service %s has no CLI artifact; falling back to MCP", env.id, name)
        children = _mcp_children(deployed_env) if isinstance(env, MultiEnv) else []
        extra_children = [child for child in children if child.known_as not in interfaces]
        for child in extra_children:
            interfaces[child.known_as] = "mcp"
            logger.info("Env %s service %s has no CLI artifact; falling back to MCP", env.id, child.known_as)
        return cli_refs, interfaces

    async def _install_env_cli(self, context: TaskStepContext, agent, env: DeployedEnv, artifact: CliArtifact, gateway_url: str,
                               installed: dict[str, dict], role: str) -> None:
        if artifact.id in installed:
            return
        clock = next((c for c in reversed(context.metadata.get("clock_configurations") or [])
                      if c.get("env_id") == env.env_id and "env_get_time_url" in c
                      and c.get("deploy_step_id", (env.metadata or {}).get("deploy_step_id"))
                      == (env.metadata or {}).get("deploy_step_id")), {})
        cli_env_vars = {ROLE_ENV_VAR: role, VIA_ENV_VAR: "cli"}
        if clock.get("timezone"):
            cli_env_vars["AGENT_ENV_USER_TIMEZONE"] = clock["timezone"]
        install_path = await A2AAgent.install_cli(agent, artifact, gateway_url, env_vars=cli_env_vars)
        entry = {"version": artifact.version, "install_path": install_path, "command_name": artifact.command_name}
        await A2AAgent.add_skill(agent, await asyncio.to_thread(_build_skill_for_installed_cli, artifact.id, entry))
        installed[artifact.id] = entry
        logger.info("Installed CLI %s for agent %s", artifact.id, self.agent_name)

    def _model_endpoint(self, context: TaskStepContext) -> dict[str, str]:
        """The agent's ``LITELLM_API_KEY`` and ``LITELLM_BASE_URL`` in this run: this step's ``step_params`` over the
        run-wide overrides, so a trainer can point the solver alone at its own endpoint, and the base URL over the
        step's."""
        overrides = {**context.metadata.get("user_overrides", {}), **self.step_param_overrides(context)}
        endpoint = {}
        if api_key := run_api_key(self.model_role, overrides):
            endpoint["LITELLM_API_KEY"] = get_config().resolve_reference(api_key)
        if base_url := run_endpoint(self.model_role, overrides) or self.litellm_base_url:
            endpoint["LITELLM_BASE_URL"] = base_url
        return endpoint

    def _resolved_ttl_seconds(self, context: TaskStepContext) -> int:
        override = context.metadata.get("user_overrides", {}).get("ttl_seconds")
        if override is not None:
            return override
        if self.ttl_seconds is not None:
            return self.ttl_seconds
        return TaskStep.DEFAULT_TTL_SECONDS

    async def _configure_agent_changelog(
        self,
        a2a_url: str,
        card: dict,
        context: TaskStepContext,
        *,
        expires_in: int,
        sandbox_type: str | None,
        headers: Mapping[str, str],
    ) -> None:
        """Enable whole-writable-layer changelog capture via the snapshot enable-changelog method; records the derived prefix in context.metadata['agent_changelog']."""
        from agent_env.a2a_agent import A2AAgent

        snapshot_ext = A2AAgent.find_extension(card, A2AAgent.EXT_SNAPSHOT)
        method, path = A2AAgent.operation(snapshot_ext, A2AAgent.SNAPSHOT_METHOD_ENABLE_CHANGELOG)
        if method is None:
            raise RuntimeError(
                f"Agent '{self.agent_name}' does not support the snapshot "
                f"'{A2AAgent.SNAPSHOT_METHOD_ENABLE_CHANGELOG}' method; cannot enable_agent_changelog"
            )
        instance_id = (context.instance_id or "noinstance").replace("/", "_")
        agent_name = self.agent_name.replace("/", "_")
        config = get_config()
        store = transfer_store(config.get_object_store(), a2a_url, card, sandbox_type=sandbox_type)
        namespace_url = store.object_url(f"{config.get_artifact_key_prefix()}agent_changelog/{instance_id}/{agent_name}")
        call = await asyncio.to_thread(
            changelog_enable_call,
            method,
            store,
            agent_name=self.agent_name,
            namespace_url=namespace_url,
            expires_in=expires_in,
            sandbox_type=sandbox_type,
        )
        answer = await invoke_transfer(
            a2a_url + path,
            call,
            verb="POST",
            operation="changelog enable",
            timeout=REPLY_TIMEOUT_SECONDS,
            response_model=NamespaceChangelogEnableResponse,
            store=store,
            headers=headers,
        )
        entry = {
            "agent_name": self.agent_name,
            "roots": answer.roots,
            "transfer_mode": call.mode,
            "object_url": namespace_url,
        }
        if isinstance(store, StagedObjectStore):
            # The increments wait on the agent until they are drained into the store.
            entry["staging_url"] = store.namespaces[-1].staging_url
            entry["staging_max_object_bytes"] = store.namespaces[-1].max_object_bytes
        context.metadata.setdefault("agent_changelog", []).append(entry)
        logger.info(f"agent-changelog capture enabled on '{self.agent_name}': {namespace_url}")

    async def _apply_agent_changelog(
        self, a2a_url: str, card: dict, context: TaskStepContext, *, sandbox_type: str | None,
        headers: Mapping[str, str],
    ) -> None:
        """Rewind this fresh agent to a point in a source changelog (fs + conversation) via the snapshot apply-changelog method and resume."""
        from agent_env.a2a_agent import A2AAgent

        snapshot_ext = A2AAgent.find_extension(card, A2AAgent.EXT_SNAPSHOT)
        method, path = A2AAgent.operation(snapshot_ext, A2AAgent.SNAPSHOT_METHOD_APPLY_CHANGELOG)
        if method is None:
            raise RuntimeError(
                f"Agent '{self.agent_name}' does not support the snapshot "
                f"'{A2AAgent.SNAPSHOT_METHOD_APPLY_CHANGELOG}' method; cannot apply agent changelog"
            )
        store = transfer_store(get_config().get_object_store(), a2a_url, card, sandbox_type=sandbox_type)
        source_url = self.agent_changelog_object_url
        call = await asyncio.to_thread(
            changelog_apply_call,
            method,
            store,
            agent_name=self.agent_name,
            source_url=source_url,
            up_to_tool_call_exclusive=self.agent_changelog_toolcall_position_exclusive,
            resume_conversation=True,
            target_context_id=self.agent_snapshot_target_context_id,
            sandbox_type=sandbox_type,
        )
        answer = await invoke_transfer(
            a2a_url + path,
            call,
            verb="PUT",
            operation="changelog apply",
            timeout=TRANSFER_TIMEOUT_SECONDS,
            response_model=ObjectChangelogApplyResponse,
            store=store,
            headers=headers,
        )
        check_changelog_applied(answer, call, agent_name=self.agent_name)
        context_id = answer.context_id
        context.metadata.setdefault("agent_changelog_rewinds", []).append({
            "agent_name": self.agent_name,
            "context_id": context_id,
            "up_to_tool_call_exclusive": self.agent_changelog_toolcall_position_exclusive,
            "transfer_mode": call.mode,
            "object_url": source_url,
        })
        logger.info(
            f"agent-changelog applied onto '{self.agent_name}' from {source_url} "
            f"(position_exclusive={self.agent_changelog_toolcall_position_exclusive}, context_id={context_id})"
        )

    async def _load_snapshot(
        self,
        a2a_url: str,
        card: dict,
        a2a_agent_id: str,
        context: TaskStepContext,
        *,
        sandbox_type: str | None,
        headers: Mapping[str, str],
    ) -> None:
        """Restore a snapshot into the freshly-deployed agent via /ext/snapshot."""
        from agent_env.a2a_agent import A2AAgent
        from agent_env.artifact.artifacts.file_artifact_universe import FileArtifactUniverse

        snapshot_ext = A2AAgent.find_extension(card, A2AAgent.EXT_SNAPSHOT)
        if not snapshot_ext:
            raise RuntimeError(
                f"Cannot load snapshot: agent '{a2a_agent_id}' does not advertise "
                f"the snapshot extension ({A2AAgent.EXT_SNAPSHOT})"
            )
        universe = FileArtifactUniverse.get(
            self.agent_snapshot_files_artifact_id,
            self.agent_snapshot_files_artifact_version,
        )
        if not universe.bundle_object_url:
            raise RuntimeError(
                f"FileArtifactUniverse '{universe.id}' v{universe.version} has no bundle_object_url; "
                "snapshot universes must be created via put_existing or put_bundled"
            )
        load_method, load_path = A2AAgent.operation(snapshot_ext, "load")
        store = transfer_store(get_config().get_object_store(), a2a_url, card, sandbox_type=sandbox_type)
        call = await asyncio.to_thread(
            snapshot_load_call,
            load_method,
            store,
            agent_name=self.agent_name,
            bundle_url=universe.bundle_object_url,
            file_names=set((universe.file_artifact_refs or universe.file_artifact_ids or {}).keys()),
            target_context_id=self.agent_snapshot_target_context_id,
            sandbox_type=sandbox_type,
            state=A2AAgent.keeps_snapshot_state(card),
        )
        answer = await invoke_transfer(
            a2a_url + load_path,
            call,
            verb="PUT",
            operation="snapshot load",
            timeout=TRANSFER_TIMEOUT_SECONDS,
            response_model=ObjectSnapshotLoadResponse,
            store=store,
            headers=headers,
        )
        loaded_context_id = answer.context_id
        logger.info(
            f"Loaded snapshot universe={universe.id} v{universe.version} "
            f"into agent '{self.agent_name}' as context_id={loaded_context_id}"
        )
        if loaded_context_id:
            loaded = context.metadata.setdefault("agent_loaded_snapshots", [])
            loaded.append({
                "agent_name": self.agent_name,
                "context_id": loaded_context_id,
                "source_artifact_id": universe.id,
                "source_artifact_version": universe.version,
            })


# The built-in agents' web search and fetch tools, by their own names. A task written for one agent turns those off with
# builtin_tools; another agent deployed in its place can't take the names, so the step turns its web tools off with
# web_tools instead. Kept until tasks name web_tools themselves.
_OTHER_AGENTS_WEB_TOOLS = frozenset({
    "WebSearch", "WebFetch",                # Claude Code
    "web_search",                           # Codex, Grok Build, Muse Code
    "websearch", "webfetch",                # OpenCode
    "google_web_search", "web_fetch",       # Gemini CLI; web_fetch Muse Code's too
    "search_web", "read_url_content",       # Antigravity
    "x_search",                             # Grok Build
})


def _takes_web_tools(agent_config: dict | None) -> bool:
    """Whether the card's agent-config extension takes ``web_tools``."""
    return "web_tools" in _config_request(agent_config).get("supported", [])


def _check_web_tools(agent_config: dict | None, agent_name: str) -> None:
    """Refuse to turn off the web tools of an agent whose card's agent-config extension can't take ``web_tools``: it
    would keep them."""
    if not _takes_web_tools(agent_config):
        raise RuntimeError(f"Agent '{agent_name}' cannot have its web tools turned off: its card's "
                           f"{AGENT_CONFIG_V1.uri} takes no 'web_tools'")


def _web_tools_from_selection(agent_config: dict | None, selection: dict | None) -> tuple[dict | None, bool]:
    """A ``{"disable": [...]}`` selection the agent can't take only because it names other agents' web tools: the
    selection without those names (None when nothing is left) and True, so the step turns the agent's web tools off
    instead. Any other selection, None included, comes back unchanged with False, and is checked as written."""
    disable = (selection or {}).get("disable")
    if not isinstance(disable, list):
        return selection, False
    unknown = [name for name in disable if _builtin_tools_problem(agent_config, {"disable": [name]}) is not None]
    if not unknown or not set(unknown) <= _OTHER_AGENTS_WEB_TOOLS:
        return selection, False
    kept = [name for name in disable if name not in unknown]
    return ({"disable": kept} if kept else None), True


def _builtin_tools_problem(agent_config: dict | None, selection: dict) -> str | None:
    """Why the card's agent-config extension can't take a selection of the agent's own tools, worded to follow
    "Agent '<name>'", or None when it can."""
    request = _config_request(agent_config)
    if "builtin_tools" not in request.get("supported", []):
        return f"cannot have its own tools selected: its card's {AGENT_CONFIG_V1.uri} takes no 'builtin_tools'"
    schema = request.get("schema") or {}
    field = (schema.get("properties") or {}).get("builtin_tools")
    if field is not None:
        error = best_match(Draft202012Validator({**field, "$defs": schema.get("$defs", {})}).iter_errors(selection))
        if error is not None:
            return f"can't take builtin_tools {selection}: {error.message}"
    return None
