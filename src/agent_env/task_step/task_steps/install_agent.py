"""Install an A2A agent onto a running task container by executing the agent's install/v1 extension commands.

install_commands use `{name}` placeholders (Python str.format) for everything that
varies per install — container name, work dir, agent build context, A2A port, and
config-sourced creds. The runner resolves each declared `required_params` entry
via the registry below, `shlex.quote`s the value, and `cmd.format(**resolved)`s
each command before exec.

To add a new param: register it in `_build_param_resolvers` (and document what
it returns); the agent's extension declares it in `required_params` to opt in.

`optional_params` lists what an install takes only from a runner that has it, as an
environment variable of every install command rather than a placeholder, so a runner
that doesn't know it still installs the agent: `control_token` is exported as
`AGENTENV_CONTROL_TOKEN`, the token the agent's extension routes then take.
"""

from __future__ import annotations

import asyncio
import json
import logging
import shlex
from datetime import datetime, timezone
from typing import Any, Callable, ClassVar, NamedTuple, Optional

import httpx

from agent_env.a2a_agent import A2AAgent
from agent_env.a2a_agent.a2a_agent import TAKES_CREDENTIALS
from agent_env.artifact.artifacts.docker_image import DockerImageArtifact
from agent_env.config import ConfigError, get_config
from agent_env.config.model import ModelRole, check_header, endpoint_host
from agent_env.entity.scopes import FieldScope
from agent_env.env.envs.computer.utils.boot import control_token as new_control_token
from agent_env.providers.sandbox_providers.local_docker.provider import (
    LOCAL_TRUST_DIR,
    LOCAL_TRUST_ENV,
    host_url_for,
    local_grant_trust,
    trust_env,
)
from agent_env.store.base import NotFoundError
from agent_env.task_step.context import DeployedAgent, StepContextError, TaskStepContext
from agent_env.entity.refs import EntityRef
from agent_env.task_step.task_step import StepRole, TaskStep, TaskStepDependency
from agent_env.task_step.task_steps.deploy_agent import picks_another_agent
from agentenv_protocol.types import CONTROL_TOKEN_ENV

logger = logging.getLogger(__name__)

INSTALL_COMMANDS_KEY = "install_commands"
INSTALL_COMMANDS_HOST_KEY = "install_commands_host"
REQUIRED_PARAMS_KEY = "required_params"
REQUIRED_PARAMS_HOST_KEY = "required_params_host"
OPTIONAL_PARAMS_KEY = "optional_params"
OPTIONAL_PARAMS_HOST_KEY = "optional_params_host"
_RUN_KEY_HOW = "litellm_api_key in the run's overrides"
A2A_PORT_KEY = "a2a_port"
WORKDIR_HOST_KEY = "workdir_host"
USER_HOST_KEY = "user_host"
# The per-step param that installs this agent in place of the step's own, as an episode plays it through a proxy.
PROXY_PARAM = "proxy"
# Each agent image's read of its card's install/v1 extension, by the image artifact's id and version, under which the
# image never changes.
_INSTALL_EXTENSIONS: dict[tuple[str, Optional[int]], asyncio.Future] = {}


class HostPlace(NamedTuple):
    """Where an agent works on a VM's host, and as which user."""

    workdir: str
    user: str


def _install_problem(agent: A2AAgent) -> str | None:
    """Why ``agent`` can't be installed, or None: install/v1 copies the agent's source files from its image's build
    context, which an image registered by reference has none of."""
    if agent.docker_image_artifact.build_context_object_url:
        return None
    return (f"Agent {agent.id} v{agent.version} has no build_context_object_url on its docker_image_artifact; "
            "install/v1 needs the build context (agent source files) to install into the task container")


def _build_param_resolvers(
    *,
    container_name: Optional[str],
    work_dir: str,
    agent_ctx_tar: str,
    a2a_port: int,
    config,
    agent_name: str,
    workspace_dir: Optional[str] = None,
    litellm_api_key_override: Optional[str] = None,
    sandbox_type: Optional[str] = None,
    trust_lines: str = "",
    replaced: Optional[HostPlace] = None,
    model_headers: Optional[dict[str, str]] = None,
) -> dict[str, Callable[[], str]]:
    """Per-install registry: required_params name -> zero-arg resolver returning the raw value.

    Anything not in this registry is rejected at install time with a clear error,
    so an extension can't ask for a param the runner doesn't know how to source.
    """

    def _resolve_workspace_dir() -> str:
        # The agent's container working directory (e.g. a Harbor task's
        # `workdir`). Opt-in: an agent declares `workspace_dir` in
        # required_params and uses `{workspace_dir}` in its install_commands
        # (e.g. `docker exec -w {workspace_dir} ...`). Inert for agents that
        # don't, so existing agents are unaffected.
        if workspace_dir is None:
            raise KeyError(
                "agent declares required_param 'workspace_dir' but the InstallAgentTaskStep "
                "was constructed without one; pass workspace_dir=<container working directory>"
            )
        return workspace_dir

    def _replaced(field: str) -> str:
        if replaced is None:
            raise KeyError(
                f"agent declares required_param 'host_{field}', which only an install in another agent's place "
                f"(the step's `{PROXY_PARAM}` param) gives"
            )
        return getattr(replaced, field)

    def _resolve_litellm_api_key() -> str:
        if not litellm_api_key_override:
            return config.get_sandbox_litellm_api_key(_RUN_KEY_HOW)
        key = config.resolve_reference(litellm_api_key_override)
        config.refuse_kept_model_key([key], "litellm_api_key")
        return key

    def _resolve_container() -> str:
        if container_name is None:
            raise KeyError(
                "agent declares required_param 'container' but this is a host-mode install "
                "(InstallAgentTaskStep has no container_name)"
            )
        return container_name

    return {
        # Runner-supplied (from this step's own state)
        "container":      _resolve_container,
        "work_dir":       lambda: work_dir,
        "agent_ctx_tar":  lambda: agent_ctx_tar,
        "a2a_port":       lambda: str(a2a_port),
        "agent_name":     lambda: agent_name,
        "workspace_dir":  _resolve_workspace_dir,
        # Where the agent an install replaces works on the VM host, and as which user.
        "host_workdir":   lambda: _replaced("workdir"),
        "host_user":      lambda: _replaced("user"),
        # Config-sourced (from agent-env config)
        "litellm_api_key":   _resolve_litellm_api_key,
        "litellm_base_url":  lambda: host_url_for(config.get_litellm_base_url(), sandbox_type),
        # A JSON object: the step's model headers, else [model.headers], {} when neither is set.
        "litellm_extra_headers": lambda: json.dumps(
            model_headers or config.get_sandbox_model_headers(config.get_litellm_base_url())
        ),
        # KEY='VALUE' lines pointing TLS clients at the local transfer CA, which grants on a sandbox on this machine
        # need; empty elsewhere. Asking for it puts the CA's files where the lines point.
        "trust_env":         lambda: trust_lines,
    }


def _headers(value: Any, what: str) -> Optional[dict[str, str]]:
    """``value`` as model headers, header names to values HTTP can carry; None for none, as for an empty mapping, which
    leaves [model.headers] in place as an unset field does, so a bundle export that leaves the field out changes
    nothing."""
    if value is None:
        return None
    if not isinstance(value, dict) or not all(isinstance(k, str) and isinstance(v, str) for k, v in value.items()):
        raise ValueError(f"{what} must map header names to strings")
    for name, header in value.items():
        check_header(name, header, what)
    return dict(value) or None


def _installed_model_host(agent: A2AAgent) -> Optional[str]:
    """The host of the model endpoint an installed agent calls: the configured one, which its install commands take,
    and none for an agent that takes no credentials."""
    if not agent.metadata.get(TAKES_CREDENTIALS, True):
        return None
    try:
        return endpoint_host(get_config().get_litellm_base_url())
    except ConfigError:
        return None


class InstallAgentTaskStep(TaskStep):
    type: ClassVar[str] = "install_agent"
    step_role = StepRole.AGENT_SETUP
    entity_refs = (EntityRef.agent("a2a_agent_id", version_field="a2a_agent_version"),)
    field_scopes = {**TaskStep.field_scopes, "a2a_agent_id": FieldScope.USER, "a2a_agent_version": FieldScope.USER,
                    "model_headers": FieldScope.USER}

    def __init__(
        self,
        id: str,
        version: Optional[int],
        sandbox_name: str,
        container_name: Optional[str] = None,
        a2a_agent_id: Optional[str] = None,
        a2a_agent_version: Optional[int] = None,
        agent_name: str = TaskStep.DEFAULT_AGENT_NAME,
        a2a_port: Optional[int] = None,
        workspace_dir: Optional[str] = None,
        model_headers: Optional[dict[str, str]] = None,
        depends_on: Optional[list[TaskStepDependency]] = None,
        fail_task_on_error: bool = True,
    ):
        super().__init__(id, version, depends_on=depends_on, fail_task_on_error=fail_task_on_error)
        self.sandbox_name = sandbox_name
        self.container_name = container_name
        self.a2a_agent_id = a2a_agent_id
        self.a2a_agent_version = a2a_agent_version
        self.agent_name = agent_name
        self.a2a_port = a2a_port
        self.workspace_dir = workspace_dir
        # The headers the installed agent's model calls carry, in place of [model.headers]: what a deploy_agent
        # step's LITELLM_EXTRA_HEADERS env var is to its agent.
        self.model_headers = _headers(model_headers, f"install_agent '{id}': `model_headers`")

    def to_dict(self) -> dict:
        base = super().to_dict()
        base["sandbox_name"] = self.sandbox_name
        base["container_name"] = self.container_name
        base["a2a_agent_id"] = self.a2a_agent_id
        base["a2a_agent_version"] = self.a2a_agent_version
        base["agent_name"] = self.agent_name
        base["a2a_port"] = self.a2a_port
        base["workspace_dir"] = self.workspace_dir
        if self.model_headers is not None:
            base["model_headers"] = self.model_headers
        return base

    @classmethod
    def from_dict(cls, data: dict) -> InstallAgentTaskStep:
        return cls(
            **cls._base_from_dict(data),
            sandbox_name=data["sandbox_name"],
            container_name=data.get("container_name"),
            a2a_agent_id=data.get("a2a_agent_id"),
            a2a_agent_version=data.get("a2a_agent_version"),
            agent_name=data.get("agent_name", TaskStep.DEFAULT_AGENT_NAME),
            a2a_port=data.get("a2a_port"),
            workspace_dir=data.get("workspace_dir"),
            model_headers=data.get("model_headers"),
        )

    def preflight(self) -> list[str]:
        """An agent with no build context to install, reported at save instead. One the store can't give is left to the
        run, whose ``a2a_agent_id`` override can name another, so a task saved naming a placeholder still saves. A step
        naming no agent installs the configured default."""
        try:
            agent = A2AAgent.get(self.a2a_agent_id or get_config().get_default_a2a_agent_id(), self.a2a_agent_version)
        except (NotFoundError, ValueError, KeyError, TypeError):
            return []
        problem = _install_problem(agent)
        return [f"install_agent '{self.id}': {problem}"] if problem else []

    def run_fields(self, context: TaskStepContext) -> dict[str, Any]:
        fields = super().run_fields(context)
        fields["a2a_agent_id"], fields["a2a_agent_version"] = self._agent_ref(context)
        return fields

    def _model_headers(self, context: TaskStepContext) -> Optional[dict[str, str]]:
        """The model headers this run's agent carries: this step's ``step_params`` override, else the step's own; None
        for [model.headers]."""
        run = _headers(self.step_param_overrides(context).get("model_headers"),
                       f"install_agent '{self.id}': the run's `model_headers`")
        return run if run is not None else self.model_headers

    def _agent_ref(self, context: TaskStepContext) -> tuple[str, Optional[int]]:
        """The agent id and version this run installs: this step's ``step_params`` override names both, else the
        step's agent at the step's version, or another agent the run-wide ``a2a_agent_id`` names at the run-wide
        ``a2a_agent_version`` (latest when unset)."""
        step_overrides = self.step_param_overrides(context)
        if "a2a_agent_id" in step_overrides:
            return step_overrides["a2a_agent_id"], step_overrides.get("a2a_agent_version")
        # Honor `--a2a-agent-id` override (same pattern as DeployAgentTaskStep) — lets the
        # caller swap which agent gets installed without rewriting the task definition.
        user_overrides = context.metadata.get("user_overrides", {})
        if picks_another_agent(user_overrides, self.a2a_agent_id):
            return user_overrides["a2a_agent_id"], user_overrides.get("a2a_agent_version")
        return self.a2a_agent_id or get_config().get_default_a2a_agent_id(), self.a2a_agent_version

    async def execute(self, context: TaskStepContext) -> TaskStepContext:
        from agent_env.providers.sandbox_providers.sandbox_provider import (
            SANDBOX_MODE_VM,
            build_sandbox_provider,
            get_sandbox_provider,
        )
        from agent_env.config import ConfigError

        existing = next((a for a in context.deployed_agents if a.agent_name == self.agent_name), None)
        if existing is not None:
            raise StepContextError(f"Agent with name '{self.agent_name}' is already deployed")

        if self.container_name is not None:
            containers = context.metadata.get("deployed_docker_containers", [])
            container = next(
                (
                    c for c in containers
                    if c.get("container_name") == self.container_name
                    and c.get("sandbox_name") == self.sandbox_name
                ),
                None,
            )
            if container is None:
                raise RuntimeError(
                    f"Container '{self.container_name}' not found on sandbox '{self.sandbox_name}' in "
                    f"context.metadata['deployed_docker_containers']. Run RunDockerContainerTaskStep first."
                )

        ds = next((s for s in context.deployed_sandboxes if s.sandbox_name == self.sandbox_name), None)
        if ds is None:
            raise StepContextError(f"Sandbox '{self.sandbox_name}' not found in context.deployed_sandboxes")
        if ds.sandbox_mode != SANDBOX_MODE_VM:
            raise RuntimeError(
                f"InstallAgent requires a VM-mode sandbox; '{self.sandbox_name}' is mode={ds.sandbox_mode!r}"
            )

        provider = (
            build_sandbox_provider(ds.sandbox_type) if ds.sandbox_type else get_sandbox_provider()
        )
        sandbox = await provider.get_sandbox(ds.sandbox_id)

        user_overrides = context.metadata.get("user_overrides", {})
        named = A2AAgent.get(*self._agent_ref(context))
        if problem := _install_problem(named):
            raise RuntimeError(problem)
        proxy = self.step_param_overrides(context).get(PROXY_PARAM)
        replaced = await self._host_place_of(sandbox, named) if proxy and self.container_name is None else None
        agent = A2AAgent.get(proxy) if proxy else named
        if proxy and (problem := _install_problem(agent)):
            raise RuntimeError(problem)

        logger.info(f"Loading agent image {agent.docker_image_artifact.image_name} onto VM (needed to read agent card)...")
        await sandbox.load_docker_images([agent.docker_image_artifact])

        install_ext = await self._extract_install_extension(sandbox, agent.docker_image_artifact)
        params = install_ext.get("params") or {}
        host_mode = self.container_name is None
        commands_key = INSTALL_COMMANDS_HOST_KEY if host_mode else INSTALL_COMMANDS_KEY
        install_commands = params.get(commands_key)
        a2a_port = self.a2a_port or params.get(A2A_PORT_KEY)
        required_params = params.get(REQUIRED_PARAMS_HOST_KEY if host_mode else REQUIRED_PARAMS_KEY) or []
        optional_params = params.get(OPTIONAL_PARAMS_HOST_KEY if host_mode else OPTIONAL_PARAMS_KEY) or []
        if host_mode and not install_commands:
            raise RuntimeError(
                f"Agent {agent.id} v{agent.version} install/v1 params have no '{INSTALL_COMMANDS_HOST_KEY}'; "
                f"this agent does not support host-mode install (pass container_name for container mode)"
            )
        if not isinstance(install_commands, list) or not install_commands:
            raise RuntimeError(f"Agent {agent.id} v{agent.version} install/v1 params missing '{commands_key}' (list)")
        if not isinstance(a2a_port, int):
            raise RuntimeError(f"Agent {agent.id} v{agent.version} install/v1 params missing '{A2A_PORT_KEY}' (int) and the step has no a2a_port override")
        if not isinstance(required_params, list):
            raise RuntimeError(f"Agent {agent.id} v{agent.version} install/v1 params 'required_params' must be a list")
        if not isinstance(optional_params, list):
            raise RuntimeError(f"Agent {agent.id} v{agent.version} install/v1 params 'optional_params' must be a list")

        if not ds.tunnel_urls or str(a2a_port) not in ds.tunnel_urls:
            raise RuntimeError(
                f"Sandbox '{self.sandbox_name}' does not tunnel port {a2a_port} required by agent {agent.id}; "
                f"include exposed_ports=[{a2a_port}] on DeploySandboxTaskStep"
                + ("" if host_mode else f" and ports=[{a2a_port}] on RunDockerContainerTaskStep")
            )
        a2a_url = ds.tunnel_urls[str(a2a_port)]
        self._check_tunnel_collision(context, ds.sandbox_id, a2a_url, a2a_port)

        # Stage the agent build context onto the VM. The install_commands docker-cp from this dir.
        work_dir = f"/tmp/install-agent-{sandbox.scoped_name(self.agent_name)}"
        agent_ctx_tar = f"{work_dir}/agent-ctx.tar.gz"
        # Private, and made afresh: /tmp is shared, and a folder another user made in its place would hold the install.
        await sandbox.exec_script(f"rm -rf {shlex.quote(work_dir)} && mkdir -m 0700 {shlex.quote(work_dir)}")
        logger.info(f"Downloading agent build context {agent.docker_image_artifact.build_context_object_url} -> {agent_ctx_tar}")
        await sandbox.load_object_file(agent.docker_image_artifact.build_context_object_url, agent_ctx_tar)

        container = sandbox.scoped_name(self.container_name) if self.container_name else None
        trust_lines = await self._trust_lines(sandbox, container, work_dir) if "trust_env" in required_params else ""

        # Resolve each required_param via the registry, shlex.quote so str.format
        # substitution produces shell-safe tokens.
        resolvers = _build_param_resolvers(
            container_name=container,
            work_dir=work_dir,
            agent_ctx_tar=agent_ctx_tar,
            # On the host, the agent listens where the sandbox publishes its port, which is where its URL points.
            a2a_port=sandbox.host_port(a2a_port) if host_mode else a2a_port,
            config=get_config(),
            workspace_dir=self.workspace_dir,
            agent_name=self.agent_name,
            litellm_api_key_override=user_overrides.get("litellm_api_key"),
            # A host install on a local sandbox runs on this machine itself, not in a container.
            sandbox_type=None if host_mode else sandbox.type,
            trust_lines=trust_lines,
            replaced=replaced,
            model_headers=self._model_headers(context),
        )
        resolved: dict[str, str] = {}
        for name in required_params:
            if name not in resolvers:
                raise RuntimeError(
                    f"Agent {agent.id} declares required_params={name!r} but no resolver is registered "
                    f"in InstallAgentTaskStep._build_param_resolvers. Known params: {sorted(resolvers)}"
                )
            try:
                raw = resolvers[name]()
            except (KeyError, ConfigError) as e:
                raise RuntimeError(f"Failed to resolve required_param {name!r}: {e}") from e
            resolved[name] = shlex.quote(raw)

        control_token = new_control_token()
        exported = f"export {CONTROL_TOKEN_ENV}={shlex.quote(control_token)}\n" if "control_token" in optional_params else ""

        target = "the VM host" if host_mode else f"container '{self.container_name}'"
        logger.info(
            f"Running {len(install_commands)} install command(s) against {target} "
            f"on sandbox {ds.sandbox_id} (params resolved: {sorted(resolved)})"
        )
        for i, cmd in enumerate(install_commands, 1):
            try:
                formatted = cmd.format(**resolved)
            except KeyError as e:
                raise RuntimeError(
                    f"{commands_key}[{i-1}] references undeclared placeholder {{{e.args[0]}}}; "
                    f"add it to the extension's required_params"
                )
            # The template, not the command: resolved params carry the model key and headers.
            logger.info(f"  [{i}/{len(install_commands)}] {cmd.splitlines()[0][:140]}")
            await sandbox.exec_script(exported + formatted)
        if not host_mode:  # copied into the container; a host install may run from it
            await sandbox.exec_script(f"rm -rf {shlex.quote(work_dir)}")

        agent_card = await self._wait_for_agent_card(a2a_url)
        logger.info(f"Agent '{self.agent_name}' reachable at {a2a_url} (card name={agent_card.get('name')})")

        deployed = self._register_instance(agent, a2a_url, ds, agent_card, control_token)

        context.deployed_agents.append(DeployedAgent(
            agent_name=self.agent_name,
            api_url=a2a_url,
            sandbox_id=ds.sandbox_id,
            sandbox_type=ds.sandbox_type,
            a2a_url=a2a_url,
            a2a_card=agent_card,
            instance_id=deployed.instance_id,
            on_host=host_mode,
            installed_container=container,
            control_token=deployed.control_token,
            model_endpoint_host=_installed_model_host(agent),
        ))

        default_model = get_config().resolve_model(ModelRole.SOLVER, agent=agent.metadata.get("default_model")).model
        if default_model and not context.default_agent_model:
            context.default_agent_model = default_model
            logger.info(f"Set context.default_agent_model to '{default_model}'")

        return context

    @staticmethod
    async def _trust_lines(sandbox, container: Optional[str], work_dir: str) -> str:
        """The ``trust_env`` lines for an agent installed on ``sandbox``: on a sandbox on this machine, whose agents use
        the local transfer CA's grants, the CA's files are copied into ``container``, or onto the host under
        ``work_dir``, and the lines point there. Nothing elsewhere."""
        if not sandbox.ON_THIS_MACHINE or (trust_dir := await asyncio.to_thread(local_grant_trust)) is None:
            return ""
        if container is not None:
            await sandbox.copy_trust_dir_into_container(trust_dir, container, LOCAL_TRUST_DIR)
            env = LOCAL_TRUST_ENV
        else:
            directory = f"{work_dir}/trust"
            for path in sorted(trust_dir.iterdir()):
                await sandbox.write_host_file(await asyncio.to_thread(path.read_bytes), f"{directory}/{path.name}")
            env = trust_env(directory)
        return "".join(f"{name}={shlex.quote(value)}\n" for name, value in env.items())

    async def _host_place_of(self, sandbox, agent: A2AAgent) -> HostPlace:
        """Where ``agent``, which a proxy replaces, works on the VM host and as which user: its install/v1 params
        ``workdir_host`` and ``user_host``, templates of ``{agent_name}`` as its install commands are. In a container
        no place is read: the proxy works there as root in the container's working directory, as an agent does."""
        if sandbox.ON_THIS_MACHINE:
            raise RuntimeError(
                f"install_agent '{self.id}': a proxy isn't installed on a sandbox that runs on this machine, where "
                "its player's commands would run here; deploy the sandbox on a remote VM provider"
            )
        logger.info(f"Loading agent image {agent.docker_image_artifact.image_name} onto VM (to read where it works)...")
        await sandbox.load_docker_images([agent.docker_image_artifact])
        install_ext = await self._extract_install_extension(sandbox, agent.docker_image_artifact)
        params = install_ext.get("params") or {}
        workdir, user = params.get(WORKDIR_HOST_KEY), params.get(USER_HOST_KEY)
        if not all(isinstance(value, str) and value for value in (workdir, user)):
            raise RuntimeError(
                f"Agent {agent.id} v{agent.version} install/v1 params don't say where it works on the VM host: a "
                f"proxy installed in its place needs '{WORKDIR_HOST_KEY}' and '{USER_HOST_KEY}'"
            )
        return HostPlace(workdir.format(agent_name=self.agent_name), user.format(agent_name=self.agent_name))

    def _register_instance(self, agent, a2a_url: str, ds, agent_card: dict, control_token: str):
        """Register the installed agent in the instance store, same as A2AAgent.deploy(),
        so store-resolving consumers (AddSkillsTaskStep, the a2a-agent CLIs) can find it."""
        from agent_env.a2a_agent.a2a_agent import DeployedA2AAgent
        from agent_env.a2a_agent.store import get_a2a_agent_instance_store

        deployed = get_a2a_agent_instance_store().create_instance(
            DeployedA2AAgent(
                agent_id=agent.id,
                agent_version=agent.version,
                a2a_url=a2a_url,
                sandbox_id=ds.sandbox_id,
                agent_card=agent_card,
                sandbox_type=ds.sandbox_type,
                control_token=control_token,
            ),
            ttl_seconds=self._instance_ttl_seconds(ds),
        )
        logger.info(f"Registered installed agent '{self.agent_name}' as instance {deployed.instance_id}")
        return deployed

    @staticmethod
    def _instance_ttl_seconds(ds) -> int:
        # The installed agent lives exactly as long as its host sandbox, so mirror the
        # sandbox expiry when the context record carries one.
        if ds.expires_at_utc:
            try:
                expires = datetime.strptime(ds.expires_at_utc, "%Y-%m-%d %H:%M UTC").replace(tzinfo=timezone.utc)
                return max(60, int((expires - datetime.now(timezone.utc)).total_seconds()))
            except ValueError:
                pass
        return TaskStep.DEFAULT_TTL_SECONDS

    async def _extract_install_extension(self, sandbox, image: DockerImageArtifact) -> dict:
        """The install/v1 extension of the card ``image`` serves, read once in this process for each image artifact
        version: installs at once share one read, and one that failed, or ran on another event loop, is made again."""
        key = (image.id, image.version)
        read = _INSTALL_EXTENSIONS.get(key)
        if (read is None or read.get_loop() is not asyncio.get_running_loop()
                or (read.done() and (read.cancelled() or read.exception() is not None))):
            read = asyncio.ensure_future(self._read_install_extension(sandbox, image.image_name))
            _INSTALL_EXTENSIONS[key] = read
        return await asyncio.shield(read)

    @staticmethod
    async def _read_install_extension(sandbox, agent_image_name: str) -> dict:
        """Run the agent image briefly with --entrypoint python3 to dump its AGENT_CARD and find the install/v1 extension."""
        script = (
            "import sys, json; sys.path.insert(0, '/app'); "
            "from a2a_server import AGENT_CARD; "
            "print(json.dumps(AGENT_CARD.model_dump()))"
        )
        exit_code, stdout, stderr = await sandbox.exec_with_output(
            "sudo", "docker", "run", "--rm", "--entrypoint", "python3",
            agent_image_name, "-c", script,
        )
        if exit_code != 0:
            raise RuntimeError(f"Failed to extract AGENT_CARD from {agent_image_name}: {stderr or stdout}")
        try:
            card = json.loads(stdout)
        except json.JSONDecodeError as e:
            raise RuntimeError(f"Could not parse AGENT_CARD JSON from {agent_image_name}: {e}; stdout={stdout[:500]!r}")
        install_ext = A2AAgent.find_extension(card, A2AAgent.EXT_INSTALL)
        if install_ext is None:
            raise RuntimeError(
                f"Agent image {agent_image_name} does not declare {A2AAgent.EXT_INSTALL} on its card; "
                f"cannot use InstallAgentTaskStep with this agent"
            )
        return install_ext

    def _check_tunnel_collision(self, context: TaskStepContext, sandbox_id: Optional[str], a2a_url: str, a2a_port: int) -> None:
        # same sandbox + same port => identical tunnel URL
        for other in context.deployed_agents:
            if other.sandbox_id == sandbox_id and other.api_url == a2a_url:
                raise RuntimeError(f"Tunnel for port {a2a_port} ({a2a_url}) already serves deployed agent '{other.agent_name}' on sandbox {sandbox_id}; pass a distinct a2a_port on this step")

    async def _wait_for_agent_card(self, a2a_url: str, timeout_s: int = 300, poll_s: float = 0.5) -> dict:
        deadline = asyncio.get_event_loop().time() + timeout_s
        last_err: Exception | None = None
        async with httpx.AsyncClient() as client:
            while asyncio.get_event_loop().time() < deadline:
                try:
                    resp = await client.get(f"{a2a_url}/.well-known/agent.json", timeout=10)
                    if resp.status_code == 200:
                        return resp.json()
                except Exception as e:
                    last_err = e
                await asyncio.sleep(poll_s)
        raise RuntimeError(
            f"Agent card at {a2a_url}/.well-known/agent.json did not respond within {timeout_s}s "
            f"(last error: {type(last_err).__name__}: {last_err})"
        )
