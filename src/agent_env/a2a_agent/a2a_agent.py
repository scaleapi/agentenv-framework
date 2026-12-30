"""A2A Agent model for AgentEnv."""
from __future__ import annotations

import asyncio
import functools
import json
import logging
import posixpath
import shlex
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Callable, ClassVar, Optional

from agentenv_protocol import client as protocol_v1
from agentenv_protocol.a2a_agent import SNAPSHOT_STATE_PARAM, STANDARD_EXTENSIONS
from agentenv_protocol.types import CONTROL_TOKEN_ENV

from agent_env.config import get_config
from agent_env.config.errors import ConfigError
from agent_env.config.model import MODEL_HEADERS_ENV, no_key_for
from agent_env.entity.pins import note_read, pinned_version
from agent_env.entity.refs import EntityKind, EntityRef
from agent_env.plugins._bundles import installed_aliases
from agent_env.store.base import NotFoundError
from agent_env.providers.sandbox_providers.sandbox import (
    SANDBOX_LABEL,
    NetworkPolicy,
    NetworkPolicyUnsupportedError,
    port_bindings,
)
from agent_env.artifact.artifacts.cli import GATEWAY_ENV_FILE, SLOT_TOKEN_ENV_VAR
from agent_env.artifact.artifacts.docker_image import DockerImageArtifact
from agent_env.a2a_agent.object_transfer import (
    TRANSFER_TIMEOUT_SECONDS,
    invoke_transfer,
    skill_add_call,
)
from agent_env.a2a_agent.staging import transfer_store
from agent_env.providers.sandbox_providers.chained_sandbox_provider import skip_refusing
from agent_env.providers.sandbox_providers.deployed import deployed_on
from agent_env.providers.sandbox_providers.images import note_image, of_artifact
from agent_env.providers.sandbox_providers.local_docker.provider import (
    LOCAL_TRUST_ENV,
    local_grant_trust,
    remove_local_work_dir,
    start_trusting,
)
from agent_env.providers.sandbox_providers.sandbox_provider import (
    SANDBOX_MODE_VM,
    Accepts,
    SandboxProvider,
    all_sandbox_container_env,
    all_sandbox_url_rewrites,
)
from agent_env.attribution import Attribution
from agent_env.env.envs.computer.utils.boot import control_token as new_control_token

if TYPE_CHECKING:
    from agent_env.a2a_agent.store import A2AAgentQuery, A2AAgentStore
    from agent_env.bundle.authoring import AuthoringContext
    from agent_env.entity.export import ExportContext
    from agent_env.artifact import CliArtifact
    from agent_env.artifact.artifacts.file_artifact_universe import FileArtifactUniverse
    from agent_env.providers.sandbox_providers.sandbox import Sandbox
    from agent_env.task_step.task_steps.add_skills import Skill

logger = logging.getLogger(__name__)

DEFAULT_A2A_PORT = 8000
AGENT_CARD_TIMEOUT = 300

# Rootless (not the VM socket), so a container escape is an unprivileged VM user,
# not VM root. Digest-pinned because the sidecar runs --privileged.
_DIND_IMAGE = (
    "public.ecr.aws/docker/library/docker:27-dind-rootless"
    "@sha256:e2ac8e8f66ae21a060b0a8e3005c70f6ed9441aabf409434463d1f6eecd38026"
)
_DIND_CONTAINER = "agent-dind"
_DIND_NETWORK = "agent-docker-net"
_DIND_PORT = 2375
# Metadata an agent whose commands its player runs sets False: it is given no model endpoint, key or headers, whatever
# a deploy passes, and none of the object store's shared credentials.
TAKES_CREDENTIALS = "takes_credentials"
# How an agent sent to a URL other than the configured endpoint is given that URL's key.
AGENT_KEY_HOW = ("LITELLM_API_KEY in the step's env_vars or the agent's default_env_vars, or litellm_api_key in the "
                 "run's overrides or the step's step_params")
MODEL_CREDENTIALS_ENV = ("LITELLM_API_KEY", "LITELLM_BASE_URL", MODEL_HEADERS_ENV)


def unwritten_local_agent(agent_id: str, field: str) -> str:
    """Why a step can't deploy ``agent_id``, an ``@local`` agent the store doesn't hold, which its ``field`` names or,
    left unset, the configured default does: an ``agent-env run`` of a bundle writes one, and a step reads only the
    store."""
    return (f"there is no agent {agent_id!r} in the store: an @local agent is written by `agent-env run` of the bundle "
            f"that defines it or uses it, so run the task through that bundle, or point {field} or [agents] "
            "default_a2a_agent_id at an agent the store holds")


def _holds(store: A2AAgentStore, agent_id: str) -> bool:
    """Whether ``store`` has an agent of ``agent_id``, at any version."""
    try:
        store.get(agent_id)
    except NotFoundError:
        return False
    return True


# How long a cancelled deploy or close still waits for its sandbox's creation or teardown before giving up on it.
CANCELLED_WAIT_SECONDS = 120.0
# The creations and teardowns a cancelled deploy or close gave up waiting for, held until they finish: the event loop
# keeps only weak references to tasks.
_LATE: set[asyncio.Future] = set()


def _keep(task: asyncio.Future) -> asyncio.Future:
    _LATE.add(task)
    task.add_done_callback(_LATE.discard)
    return task


def _end_late(creating: asyncio.Future) -> None:
    """Tear down the sandbox a creation a cancelled deploy gave up waiting for made, once it made one."""
    if not creating.cancelled() and creating.exception() is None:
        _keep(asyncio.ensure_future(A2AAgent._end(creating.result())))


async def _through_cancels(task: asyncio.Future, *, cancelled: bool = False) -> bool:
    """Wait for ``task`` to finish even as the caller is cancelled, as often as it is, but no longer than
    ``CANCELLED_WAIT_SECONDS`` after the first cancel, so a hung creation or teardown can't make the caller uncancellable;
    whether it was cancelled. ``cancelled``: it already was, so the wait is bounded from now. ``task`` goes on either
    way."""
    loop = asyncio.get_running_loop()
    deadline: float | None = loop.time() + CANCELLED_WAIT_SECONDS if cancelled else None
    while not task.done():
        if deadline is not None and loop.time() >= deadline:
            break
        try:
            await asyncio.wait([task], timeout=None if deadline is None else deadline - loop.time())
        except asyncio.CancelledError:
            deadline = deadline if deadline is not None else loop.time() + CANCELLED_WAIT_SECONDS
    return deadline is not None


@dataclass
class DeployedA2AAgent:
    agent_id: str
    agent_version: int
    a2a_url: str
    sandbox_id: str
    agent_card: dict
    sandbox_type: str | None = None
    instance_id: str | None = None
    created_at_utc: str | None = None
    expires_at_utc: str | None = None
    network_policy: dict | None = None
    # The token the agent's extension routes take: agent-env holds it and gives no other agent.
    control_token: str | None = None

    @classmethod
    def from_dict(cls, data: dict) -> "DeployedA2AAgent":
        return cls(
            agent_id=data["agent_id"],
            agent_version=data["agent_version"],
            a2a_url=data["a2a_url"],
            sandbox_id=data["sandbox_id"],
            agent_card=data.get("agent_card") or {},
            sandbox_type=data.get("sandbox_type"),
            instance_id=data.get("instance_id"),
            created_at_utc=data.get("created_at_utc"),
            expires_at_utc=data.get("expires_at_utc"),
            network_policy=data.get("network_policy"),
            control_token=data.get("control_token"),
        )

    @property
    def control_headers(self) -> dict[str, str]:
        return protocol_v1.control_token_headers(self.control_token)


@dataclass(frozen=True)
class NegotiatedAgentConfig:
    endpoint: str
    fields: dict


class A2AAgent:
    type: ClassVar[str] = "a2a_agent"
    toml_refs: ClassVar[tuple[EntityRef, ...]] = (EntityRef.artifact("image", artifact_type="docker_image"),)
    toml_keys: ClassVar[dict[str, type]] = {"image": object, "default_env_vars": dict, "metadata": dict}
    # What an agent.toml's [metadata] may set: the types each key takes, and how a problem names them.
    toml_metadata: ClassVar[dict[str, tuple[tuple[type, ...], str]]] = {
        "default_model": ((str,), "a string"), "min_disk_size_gb": ((int, float), "a number"),
        TAKES_CREDENTIALS: ((bool,), "true or false"),
    }

    EXT_MCP_CONFIG: ClassVar[str] = "urn:agentenv:mcp-config/v1"
    EXT_CDP_CONFIG: ClassVar[str] = "urn:agentenv:cdp-config/v1"
    EXT_SKILL_CONFIG: ClassVar[str] = "urn:agentenv:skill-config/v1"
    EXT_TRAJECTORY: ClassVar[str] = "urn:agentenv:trajectory/v1"
    EXT_AGENT_CONFIG: ClassVar[str] = "urn:agentenv:agent-config/v1"
    EXT_SNAPSHOT: ClassVar[str] = "urn:agentenv:snapshot/v1"
    EXT_PEER_AGENTS: ClassVar[str] = "urn:agentenv:peer-agents/v1"
    EXT_INSTALL: ClassVar[str] = "urn:agentenv:install/v1"
    EXT_TOOLS: ClassVar[str] = "urn:agentenv:tools/v1"
    EXT_TRIGGERS: ClassVar[str] = "urn:agentenv:triggers/v1"

    # Whole-writable-layer changelog (capture + reconstruct) is exposed as two
    # methods on the snapshot extension, so capability is per-method via
    # extension_method() rather than a separate extension.
    SNAPSHOT_METHOD_ENABLE_CHANGELOG: ClassVar[str] = "enable-changelog"
    SNAPSHOT_METHOD_APPLY_CHANGELOG: ClassVar[str] = "apply-changelog"

    @staticmethod
    def accepts(sandbox_provider: SandboxProvider, *, sandbox_mode: str | None = None) -> Accepts:
        """The images an agent deploys from on ``sandbox_provider``: those its own sandboxes run (``create_sandbox``),
        or, placed on a VM sandbox a task deployed there (``sandbox_mode`` "vm"), any that VM loads."""
        if sandbox_mode == SANDBOX_MODE_VM:
            return Accepts.LOADABLE
        return sandbox_provider.SANDBOX_ACCEPTS

    @staticmethod
    def find_extension(card: dict, uri: str) -> dict | None:
        caps = card.get("capabilities") or {}
        for ext in caps.get("extensions", []):
            if ext.get("uri") == uri:
                return ext
        return None

    @staticmethod
    def keeps_snapshot_state(card: dict) -> bool:
        """Whether the agent's SDK keeps its own state, its atif/1 copy's turn counts, in each snapshot beside the
        agent's objects, as its card's snapshot extension says: an SDK from before it refuses the object."""
        snapshot = A2AAgent.find_extension(card, A2AAgent.EXT_SNAPSHOT) or {}
        return SNAPSHOT_STATE_PARAM in (snapshot.get("params") or {})

    @staticmethod
    def extension_method(card: dict, uri: str, method: str) -> dict | None:
        """Return an advertised extension method, or ``None`` if absent."""
        return A2AAgent.operation(A2AAgent.find_extension(card, uri), method)[0]

    @staticmethod
    def operation(extension: dict | None, name: str) -> tuple[dict | None, str | None]:
        """An advertised extension's ``name`` method (None when unlisted) and its endpoint path.

        As the protocol renders cards: a method's own endpoint wins; otherwise one the protocol
        serves at the extension's path uses the card's extension endpoint, and one it serves
        elsewhere uses the protocol's path for it."""
        if extension is None:
            return None, None
        config = extension.get("config") or extension.get("params") or {}
        method = (config.get("methods") or {}).get(name)
        if method and method.get("endpoint"):
            return method, method["endpoint"]
        definition = STANDARD_EXTENSIONS.get(extension.get("uri"))
        spec = next(
            (op for op in (definition.operations.values() if definition else ()) if op.name == name),
            None,
        )
        if spec is not None and spec.path != definition.endpoint:
            return method, spec.path
        return method, config.get("endpoint") or (spec.path if spec else None)

    @staticmethod
    def tool_settings(card: dict) -> dict:
        """The agent's own-tool selection, peer-tools and web-tools settings as deploy_agent stamped them on its card
        (``builtin_tools``, ``peer_tools``, ``web_tools``); only the ones set. Sent again with each conversation's
        config, so an agent that restarted since its deploy doesn't get its tools back."""
        return {k: card[k] for k in ("builtin_tools", "peer_tools", "web_tools") if card.get(k) is not None}

    @staticmethod
    def nullable_config_fields(card: dict) -> frozenset[str]:
        """The agent-config fields whose schema on the card takes null, the unset value of such a field: a step that
        leaves one unset sends null, so a value an earlier step set doesn't stay set on the agent."""
        ext = A2AAgent.find_extension(card, A2AAgent.EXT_AGENT_CONFIG) or {}
        request = (ext.get("params") or {}).get("methods", {}).get("set", {}).get("request", {})
        properties = (request.get("schema") or {}).get("properties") or {}
        return frozenset(name for name, schema in properties.items() if A2AAgent._takes_null(schema))

    @staticmethod
    def _takes_null(schema: dict) -> bool:
        kind = schema.get("type")
        return (kind == "null" or (isinstance(kind, list) and "null" in kind)
                or any(isinstance(option, dict) and A2AAgent._takes_null(option) for option in schema.get("anyOf") or ()))

    @staticmethod
    def negotiate_agent_config(card: dict, desired: dict) -> Optional[NegotiatedAgentConfig]:
        """Filter ``desired`` to the fields the card's agent-config extension accepts (capability negotiation)."""
        ext = A2AAgent.find_extension(card, A2AAgent.EXT_AGENT_CONFIG)
        if not ext:
            return None
        params = ext.get("params") or {}
        supported = params.get("methods", {}).get("set", {}).get("request", {}).get("supported", [])
        fields = {k: v for k, v in desired.items() if k in supported}
        if not fields:
            return None
        return NegotiatedAgentConfig(params.get("endpoint", "/ext/agent-config"), fields)

    @staticmethod
    async def add_skill(deployed: "DeployedA2AAgent", skill: "Skill") -> dict:
        """Validate ``skill`` and register it on the deployed agent."""
        A2AAgent._skill_extension(deployed)
        await asyncio.to_thread(skill.validate)
        if skill.skill_artifact_id is not None:
            from agent_env.artifact import SkillArtifact
            artifact = SkillArtifact.get(skill.skill_artifact_id, skill.skill_artifact_version)
            return await A2AAgent.register_skill(
                deployed,
                name=artifact.skill_name,
                description=artifact.description,
                object_url=artifact.skill_object_url,
            )
        if skill.object_url is not None:
            return await A2AAgent.register_skill(
                deployed, name=skill.name, description=skill.description, object_url=skill.object_url
            )
        return await A2AAgent.register_skill(
            deployed, name=skill.name, description=skill.description, skill_md=skill.to_skill_md()
        )

    @staticmethod
    async def register_skill(
        deployed: "DeployedA2AAgent",
        *,
        name: str,
        description: str,
        skill_md: str | None = None,
        object_url: str | None = None,
    ) -> dict:
        """Send one skill, as SKILL.md text inline or the objects under ``object_url`` as a
        bundle of read grants; returns the agent's answer."""
        add_method, add_path = A2AAgent.operation(A2AAgent._skill_extension(deployed), "add")
        store = transfer_store(
            get_config().get_object_store(), deployed.a2a_url, deployed.agent_card, sandbox_type=deployed.sandbox_type
        )
        call = await asyncio.to_thread(
            skill_add_call,
            add_method,
            store,
            name=name,
            description=description,
            skill_md=skill_md,
            object_url=object_url,
            sandbox_type=deployed.sandbox_type,
        )
        return await invoke_transfer(
            deployed.a2a_url + add_path,
            call,
            verb="POST",
            operation=f"skill add ({name})",
            timeout=TRANSFER_TIMEOUT_SECONDS,
            store=store,
            headers=deployed.control_headers,
        )

    @staticmethod
    def _skill_extension(deployed: "DeployedA2AAgent") -> dict:
        skill_ext = A2AAgent.find_extension(deployed.agent_card, A2AAgent.EXT_SKILL_CONFIG)
        if not skill_ext:
            raise RuntimeError(
                f"Deployed agent {deployed.instance_id or deployed.agent_id} does not advertise {A2AAgent.EXT_SKILL_CONFIG}"
            )
        return skill_ext

    @staticmethod
    async def install_cli(
        deployed: "DeployedA2AAgent", cli_artifact: "CliArtifact", gateway_url: str, container: str | None = None,
        on_host: bool = False, slot_token: str | None = None,
    ) -> str:
        """Install a CliArtifact bundle into the agent's filesystem at /opt/cli/<command>/, in ``container`` when
        install_agent put the agent in one, or on the VM host, ``on_host``, when it put it there. Writes a sidecar
        bin/.env with the gateway URL, and the door token of a gateway in a slot (``slot_token``), and chmod +x's
        the entrypoint. Idempotent. Returns the path to the entrypoint."""
        from agent_env.providers.sandbox_providers.sandbox import VmSandbox, into_container, stage_files_into_container
        from agent_env.providers.sandbox_providers.sandbox_provider import build_sandbox_provider, get_agent_sandbox_provider
        provider = build_sandbox_provider(deployed.sandbox_type) if deployed.sandbox_type else get_agent_sandbox_provider()
        sandbox = await provider.get_sandbox(deployed.sandbox_id)
        target_root = f"/opt/cli/{cli_artifact.command_name}"
        entrypoint_path = f"{target_root}/{cli_artifact.entrypoint}"
        env_dir = posixpath.dirname(entrypoint_path)
        env_file = f"AGENT_ENV_GATEWAY_URL={gateway_url}\n" + (f"{SLOT_TOKEN_ENV_VAR}={slot_token}\n" if slot_token else "")

        if on_host:
            await sandbox.write_host_file(env_file.encode(), f"{env_dir}/{GATEWAY_ENV_FILE}")
            await stage_files_into_container(
                sandbox, cli_artifact.get_cli_files().get_file_artifacts(), target_root, on_host=True)
            await sandbox.exec_script(f"chmod +x {shlex.quote(entrypoint_path)}")
            logger.info(f"Installed CliArtifact '{cli_artifact.id}' v{cli_artifact.version} on the host at {entrypoint_path}")
            return entrypoint_path

        # write .env first — write_file_from_text creates the parent dir; write_file_from_object does not.
        await sandbox.write_file_from_text(env_file, f"{env_dir}/{GATEWAY_ENV_FILE}",
                                           **into_container(container))

        for rel_path, file_artifact in cli_artifact.get_cli_files().get_file_artifacts().items():
            await sandbox.write_file_from_object(file_artifact.object_url, f"{target_root}/{rel_path}",
                                                 **into_container(container))

        if isinstance(sandbox, VmSandbox):
            await sandbox.exec_script(
                f"docker exec -u 0 {shlex.quote(container or sandbox.container_name)} chmod +x {shlex.quote(entrypoint_path)}")
        else:
            await sandbox.exec("chmod", "+x", entrypoint_path)

        logger.info(f"Installed CliArtifact '{cli_artifact.id}' v{cli_artifact.version} at {entrypoint_path}")
        return entrypoint_path

    @staticmethod
    async def load_file_artifact_universe(
        deployed: "DeployedA2AAgent",
        universe: "FileArtifactUniverse",
        destination_path: str,
        container: str | None = None,
        on_host: bool = False,
    ) -> dict[str, str]:
        """Stage every FileArtifact in `universe` into the agent sandbox under destination_path, in ``container`` when
        install_agent put the agent in one, or on the VM host, ``on_host``, when it put it there."""
        from agent_env.providers.sandbox_providers.sandbox import stage_files_into_container
        from agent_env.providers.sandbox_providers.sandbox_provider import build_sandbox_provider, get_agent_sandbox_provider

        destination = destination_path.rstrip("/") or "/"
        provider = build_sandbox_provider(deployed.sandbox_type) if deployed.sandbox_type else get_agent_sandbox_provider()
        sandbox = await provider.get_sandbox(deployed.sandbox_id)

        file_artifacts = universe.get_file_artifacts()
        if not file_artifacts:
            logger.warning(
                f"FileArtifactUniverse '{universe.id}' v{universe.version} has no files; nothing to load into agent"
            )
            return {}

        logger.info(
            f"Loading FileArtifactUniverse '{universe.id}' v{universe.version} "
            f"({len(file_artifacts)} file(s)) into agent at {destination}"
        )
        return await stage_files_into_container(sandbox, file_artifacts, destination, container, on_host=on_host)

    def __init__(
        self,
        id: str,
        version: Optional[int],
        docker_image_artifact: DockerImageArtifact,
        default_env_vars: dict[str, str] | None = None,
        metadata: dict[str, Any] | None = None,
    ):
        self.id = id
        self.version = version
        self.docker_image_artifact = docker_image_artifact
        self.default_env_vars = default_env_vars or {}
        self.metadata = metadata or {}
        self._sandbox: Sandbox | None = None
        self._owns_sandbox: bool = True

    def to_dict(self) -> dict:
        return {
            "id": self.id,
            "type": self.type,
            "version": self.version,
            "docker_image_artifact": {
                "id": self.docker_image_artifact.id,
                "version": self.docker_image_artifact.version,
                "type": self.docker_image_artifact.type,
            },
            "default_env_vars": self.default_env_vars,
            "metadata": self.metadata,
        }

    @classmethod
    def from_dict(cls, data: dict) -> A2AAgent:
        from agent_env.artifact import Artifact
        artifact_ref = data["docker_image_artifact"]
        docker_image_artifact = Artifact.get(artifact_ref["id"], version=artifact_ref["version"])
        metadata = data.get("metadata", {})
        # Migrate top-level fields from older documents into metadata
        for key in ("min_disk_size_gb", "default_model"):
            if key in data and data[key] is not None and key not in metadata:
                metadata[key] = data[key]
        return cls(
            id=data["id"], version=data.get("version"),
            docker_image_artifact=docker_image_artifact,
            default_env_vars=data.get("default_env_vars", {}),
            metadata=metadata,
        )

    @classmethod
    def from_toml(cls, data: dict[str, Any], ctx: AuthoringContext) -> A2AAgent:
        """Write the agent authored as ``data`` (its agent.toml, with ``image`` resolved to an image
        artifact's id) under ``ctx.id`` and return it. The card isn't authored: the image serves it."""
        fields = cls.accept_toml(data, ctx)
        return cls.put(id=ctx.id, docker_image_artifact=ctx.artifact(fields["image"], DockerImageArtifact),
                       default_env_vars=fields.get("default_env_vars"), metadata=fields.get("metadata"))

    def to_toml(self, out: ExportContext) -> dict[str, Any]:
        """The agent.toml of a folder this agent is built from, which ``from_toml`` reads back as it."""
        metadata = {key: value for key, value in self.metadata.items()
                    if key in self.toml_metadata and self._fits_toml_metadata(key, value)}
        if dropped := sorted(set(self.metadata) - set(metadata)):
            out.left_out("metadata", f"an agent.toml's [metadata] takes only {self._toml_metadata_keys()}, not "
                                     f"{', '.join(dropped)}")
        toml: dict[str, Any] = {"image": out.image(self.docker_image_artifact)}
        if self.default_env_vars:
            toml["default_env_vars"] = dict(self.default_env_vars)
        return {**toml, **({"metadata": metadata} if metadata else {})}

    @classmethod
    def accept_toml(cls, data: dict[str, Any], ctx: AuthoringContext) -> dict[str, Any]:
        """The keys of ``data``, an agent.toml, that an agent takes, each checked the way ``from_toml``
        needs it. Raises BundleError listing every problem."""
        fields, problems = ctx.accepted(data, **cls.toml_keys)
        values = [f"default_env_vars.{name} must be a string, not {value!r}"
                  for name, value in fields.get("default_env_vars", {}).items() if not isinstance(value, str)]
        for name, value in fields.get("metadata", {}).items():
            if name not in cls.toml_metadata:
                values.append(f"unknown [metadata] key {name!r}; an agent's [metadata] takes "
                              f"{cls._toml_metadata_keys()}")
                continue
            if not cls._fits_toml_metadata(name, value):
                values.append(f"metadata.{name} must be {cls.toml_metadata[name][1]}, not {value!r}")
        problems += [ctx.config_problem(problem) for problem in values]
        if problems:
            ctx.refuse(problems)
        return fields

    @classmethod
    def _toml_metadata_keys(cls) -> str:
        *rest, last = cls.toml_metadata
        return f"{', '.join(rest)} and {last}"

    @classmethod
    def _fits_toml_metadata(cls, name: str, value: Any) -> bool:
        """A bool is an int to ``isinstance``, so it fits only a key that takes one."""
        kinds = cls.toml_metadata[name][0]
        return isinstance(value, kinds) and (bool in kinds or not isinstance(value, bool))

    @classmethod
    def get(cls, id: str, version: Optional[int] = None) -> A2AAgent:
        """The agent ``id`` names: the store's agent of that id, else the agent an installed bundle gives the alias
        ``id``, which the store holds once a run of a bundle has used it. An alias takes no version, and a version the
        store's agent of that id lacks is missing. With no ``version``, the run's pin for ``id`` stands for it
        (``agent_env.entity.pins``). Raises NotFoundError."""
        from .store import get_a2a_agent_store
        store, asked = get_a2a_agent_store(), version
        version = pinned_version(EntityKind.AGENT, id, version)
        try:
            agent = store.get(id, version)
        except NotFoundError:
            if not isinstance(id, str) or id.startswith("@") or "/" in id:  # neither an alias nor close to one
                raise
            aliases = installed_aliases()
            named, refusal = aliases.target(id), aliases.refusal(id)
            if named is None and refusal is None:
                if version is None and (hint := aliases.hint(id)):
                    raise NotFoundError(f"there is no agent {id!r} in the store{hint}") from None
                raise
            if version is not None and _holds(store, id):
                raise
            if named is None:
                raise NotFoundError(refusal) from None
            if version is not None:
                raise NotFoundError(f"{id!r} is an alias of {named.target_id}, which comes with "
                                    f"{named.declared_by}, so it has no fixed version; drop the pin") from None
        else:
            note_read(EntityKind.AGENT, id, asked, agent)
            return agent
        try:
            agent = store.get(named.target_id)
        except NotFoundError:
            raise NotFoundError(f"{id!r} is an alias of {named.target_id}, which comes with {named.declared_by} and "
                                "isn't in the store yet: an `agent-env run` of a bundle that uses it writes it") from None
        note_read(EntityKind.AGENT, id, asked, agent, alias=True)
        return agent

    @classmethod
    def put(cls, **kwargs) -> A2AAgent:
        from .store import get_a2a_agent_store
        kwargs.setdefault("version", None)
        instance = cls(**kwargs)
        return get_a2a_agent_store().put_document(instance)

    @classmethod
    def query(cls) -> A2AAgentQuery:
        from .store import A2AAgentQuery, get_a2a_agent_store
        return A2AAgentQuery(get_a2a_agent_store())

    # The env validate gives the agent it checks: the alias of the mail-mcp example's env, which validate writes when
    # the store has no env of that id.
    VALIDATION_ENV_ID: ClassVar[str] = "mail"

    def update_metadata(self, new_metadata: dict[str, Any]) -> None:
        """Replace this agent's metadata in the database using compare-and-swap."""
        from .store import get_a2a_agent_store
        if self.version is None:
            raise ValueError("Cannot update metadata on an unsaved agent (version is None)")
        self.metadata = get_a2a_agent_store().update_metadata(self.id, self.version, self.metadata, new_metadata)

    async def validate(self, on_progress: Callable[[str], None] | None = None, litellm_api_key: str | None = None) -> dict:
        from agent_env.a2a_agent.validator import A2AAgentValidator
        return await A2AAgentValidator.validate(self, on_progress=on_progress, litellm_api_key=litellm_api_key)

    async def deploy(
        self,
        ttl_seconds: int = 7200,
        env_vars: dict[str, str] | None = None,
        a2a_port: int = DEFAULT_A2A_PORT,
        cpu: float = 1.0,
        memory: int = 8192,
        disk_size_gb: float | None = None,
        sandbox_type: str | None = None,
        sandbox: Sandbox | None = None,
        enable_docker: bool = False,
        network_policy: NetworkPolicy | None = None,
        *,
        attribution: Optional[Attribution] = None,
        credentials: bool = True,
    ) -> DeployedA2AAgent:
        """Deploy the agent on a sandbox of its own, or on ``sandbox``. ``credentials`` False gives it no model
        endpoint, key or headers and no shared store credentials, whatever its metadata or env say, as a conversion
        through its adapter needs (``offline``)."""
        from agent_env.providers.sandbox_providers.sandbox_provider import (
            build_sandbox_provider,
            get_agent_sandbox_provider,
        )

        attribution = dict(attribution or {})
        if disk_size_gb is None:
            disk_size_gb = float(self.metadata.get("min_disk_size_gb") or 10)

        config = get_config()
        provider = None if sandbox is not None else (
            build_sandbox_provider(sandbox_type) if sandbox_type else get_agent_sandbox_provider()
        )
        resolved_env = self._with_model_credentials(env_vars or {}, config, credentials=credentials)
        if "LITELLM_BASE_URL" in resolved_env:
            resolved_env["LITELLM_BASE_URL"] = (provider or sandbox).url_from_sandbox(resolved_env["LITELLM_BASE_URL"])

        merged_env = await asyncio.to_thread(self._build_merged_env, resolved_env, a2a_port, credentials=credentials)
        config.refuse_kept_model_key(merged_env.values(), f"Agent {self.id!r}")
        # Last, so no caller's env var stands in for it: the agent's extension routes take it from here on.
        control_token = new_control_token()
        merged_env[CONTROL_TOKEN_ENV] = control_token
        image = self.docker_image_artifact
        image_name = image.image_name
        if provider is None:
            # A container sandbox pulls nothing, so only an image that has to be built can't be what it runs.
            if sandbox.mode != SANDBOX_MODE_VM and image.context_only:
                raise ValueError(f"Can't deploy agent {self.id!r} on the container sandbox {sandbox.sandbox_id!r}, which "
                                 f"runs its own image, never the agent's: {image.id!r} v{image.version} is only a build "
                                 "context, which has to be built, not pulled")
        else:
            provider = skip_refusing(provider, functools.partial(self._refusal, image), what=f"agent {self.id!r}")

        try:
            if provider is not None:
                logger.info(f"Provisioning sandbox for A2A agent '{self.id}' via {type(provider).__name__}...")
                await provider.prepare_image(self.docker_image_artifact, attribution=attribution)
                creating = asyncio.ensure_future(provider.create_sandbox(
                    image_name=image_name, port=a2a_port, env=merged_env,
                    cpu=cpu, memory=memory, disk_size_gb=disk_size_gb, timeout=ttl_seconds,
                    attribution=attribution,
                    network_policy=network_policy,
                ))
                try:
                    self._sandbox = await asyncio.shield(creating)
                except asyncio.CancelledError:
                    # A container whose start is in flight outlives a cancel that doesn't wait for it, and its
                    # sandbox's teardown can't find it yet: wait for it, so the close below ends what it made.
                    await _through_cancels(creating, cancelled=True)
                    if not creating.done():
                        logger.warning(f"Agent {self.id!r}'s sandbox was still being created "
                                       f"{CANCELLED_WAIT_SECONDS:g}s after the deploy was cancelled; it's torn down "
                                       "once it's made, unless this process ends first")
                        _keep(creating).add_done_callback(_end_late)
                    elif not creating.cancelled() and creating.exception() is None:
                        self._sandbox = creating.result()
                    raise
                self._owns_sandbox = True
                logger.info(f"Sandbox created: {self._sandbox.sandbox_id} (mode={self._sandbox.mode})")
                if problem := provider.sandbox_problem(self._sandbox, image):
                    raise ValueError(problem)
            else:
                if network_policy is not None and network_policy.restricts_egress:
                    raise NetworkPolicyUnsupportedError(
                        f"network_policy={network_policy.mode.value!r} cannot be applied to a pre-existing "
                        f"sandbox {sandbox.sandbox_id!r}; deploy the agent on its own sandbox instead"
                    )
                self._sandbox = sandbox
                self._owns_sandbox = False
                logger.info(f"Using pre-existing sandbox {self._sandbox.sandbox_id} (mode={self._sandbox.mode}) for A2A agent '{self.id}'")

            if enable_docker and self._sandbox.mode != SANDBOX_MODE_VM:
                raise ValueError(
                    f"enable_docker=True requires a VM sandbox, but the agent sandbox mode "
                    f"is {self._sandbox.mode!r} (Docker-in-Docker is VM-only)"
                )

            if self._sandbox.mode == SANDBOX_MODE_VM:
                logger.info("Loading Docker image into VM...")
                await self._sandbox.load_docker_images([self.docker_image_artifact])
                logger.info("Starting A2A agent container...")
                await self._run_container(image_name, a2a_port, merged_env, enable_docker=enable_docker)

            a2a_url = self._sandbox.tunnel_urls.get(a2a_port)
            if not a2a_url:
                raise RuntimeError(f"No tunnel URL for port {a2a_port}")

            logger.info("Waiting for agent card...")
            agent_card = await self._wait_for_agent_card(a2a_url)
            # Before its instance is saved, so a cancel during the lookup closes the sandbox and saves nothing.
            await note_image(self._sandbox, "agent", of_artifact(image))

            deployed = DeployedA2AAgent(
                agent_id=self.id, agent_version=self.version,
                a2a_url=a2a_url, sandbox_id=self._sandbox.sandbox_id,
                agent_card=agent_card, sandbox_type=self._sandbox.type,
                network_policy=self._sandbox.network_policy.to_dict() if self._sandbox.network_policy else None,
                control_token=control_token,
            )
            from agent_env.a2a_agent.store import get_a2a_agent_instance_store
            deployed = get_a2a_agent_instance_store().create_instance(deployed, ttl_seconds)
            logger.info(f"A2A agent '{self.id}' deployed at {a2a_url} (instance={deployed.instance_id})")
            if self._owns_sandbox:
                deployed_on("agent", self.id, self._sandbox.sandbox_id, self._sandbox.type)
            return deployed
        except BaseException:  # a cancelled deploy closes its sandbox too
            await self.close()
            raise

    def _refusal(self, image: DockerImageArtifact, link: SandboxProvider) -> str | None:
        """Why ``link`` can't run ``image`` as this agent's own sandbox, as a clause on its name, or None when it can."""
        accepts = self.accepts(link)
        if problem := accepts.problem(image, on_this_machine=link.ON_THIS_MACHINE):
            how = "whose VMs can't run it" if accepts is Accepts.LOADABLE else "which runs an agent's image by name"
            return f"{how}: {problem}"
        return None

    def model_base_url(self, env_vars: dict[str, str], config) -> Optional[str]:
        """The model endpoint a deploy with ``env_vars`` gives this agent, by ``_with_model_credentials``'s rule:
        theirs, else its ``default_env_vars``', else the configured one; None for an agent that takes no credentials,
        which gets none, or with no endpoint configured."""
        if not self.metadata.get(TAKES_CREDENTIALS, True):
            return None
        for given in (env_vars, self.default_env_vars):
            if "LITELLM_BASE_URL" in given:
                return given["LITELLM_BASE_URL"]
        try:
            return config.get_litellm_base_url()
        except ConfigError:
            return None

    def _with_model_credentials(self, env_vars: dict[str, str], config, *, credentials: bool = True) -> dict[str, str]:
        """``env_vars`` with the model endpoint, key and headers each taken from config when neither they nor
        ``default_env_vars`` set it; for an agent that takes no credentials, with none of them, whatever set them. The
        configured key goes only with the configured endpoint: an agent sent elsewhere with no key of its own is
        refused before anything starts."""
        if not credentials or not self.metadata.get(TAKES_CREDENTIALS, True):
            return {name: value for name, value in env_vars.items() if name not in MODEL_CREDENTIALS_ENV}
        resolved_env = dict(env_vars)
        if "LITELLM_API_KEY" not in resolved_env and "LITELLM_API_KEY" not in self.default_env_vars:
            url = resolved_env.get("LITELLM_BASE_URL") or self.default_env_vars.get("LITELLM_BASE_URL")
            if url and not config.is_model_endpoint(url):
                raise ConfigError(f"Agent {self.id!r}: {no_key_for(url, AGENT_KEY_HOW)}")
            try:
                resolved_env["LITELLM_API_KEY"] = config.get_sandbox_litellm_api_key(AGENT_KEY_HOW)
            except ConfigError as e:
                raise ConfigError(f"Agent {self.id!r}: {e}") from None
        if "LITELLM_BASE_URL" not in resolved_env and "LITELLM_BASE_URL" not in self.default_env_vars:
            resolved_env["LITELLM_BASE_URL"] = config.get_litellm_base_url()
        if MODEL_HEADERS_ENV not in resolved_env and MODEL_HEADERS_ENV not in self.default_env_vars:
            headers = config.get_sandbox_model_headers(
                resolved_env.get("LITELLM_BASE_URL", self.default_env_vars.get("LITELLM_BASE_URL")))
            if headers:
                resolved_env[MODEL_HEADERS_ENV] = json.dumps(headers)
        return resolved_env

    def _build_merged_env(self, resolved_env: dict[str, str], a2a_port: int, *,
                          credentials: bool = True) -> dict[str, str]:
        merged_env = dict(self.default_env_vars)
        merged_env.update(resolved_env)
        merged_env["A2A_PORT"] = str(a2a_port)
        if not credentials:
            # The agent's own defaults may name a model endpoint too.
            merged_env = {name: value for name, value in merged_env.items() if name not in MODEL_CREDENTIALS_ENV}
        shared = get_config().get_object_store().shared_credentials_env()
        if credentials and self.metadata.get(TAKES_CREDENTIALS, True) and shared.keys().isdisjoint(merged_env):
            merged_env.update(shared)

        merged_env.update(all_sandbox_container_env())
        rewrites = all_sandbox_url_rewrites()
        if rewrites:
            merged_env["SANDBOX_URL_REWRITES"] = json.dumps(rewrites, sort_keys=True)
        return merged_env

    async def close(self) -> None:
        """Terminate the sandbox this agent deployed itself on, and remove its work folder when it ran on this machine:
        no run's teardown records it. A sandbox that won't terminate keeps its folder, so its teardown can be retried.
        A close that is cancelled finishes tearing down first, however often it's cancelled, for up to
        ``CANCELLED_WAIT_SECONDS``, and is cancelled after: a teardown stopped halfway would leave the sandbox running
        with nothing left to end it."""
        sandbox = self._sandbox
        self._sandbox = None
        if sandbox is None or not self._owns_sandbox:
            return
        ending = asyncio.ensure_future(self._end(sandbox))
        if await _through_cancels(ending):
            if not ending.done():
                logger.warning(f"Sandbox {sandbox.sandbox_id} ({sandbox.type}) was still being torn down "
                               f"{CANCELLED_WAIT_SECONDS:g}s after its close was cancelled; the teardown goes on, "
                               "unless this process ends first")
                _keep(ending)
            raise asyncio.CancelledError
        ending.result()

    @staticmethod
    async def _end(sandbox: "Sandbox") -> None:
        try:
            await sandbox.terminate()
        except Exception as e:
            logger.warning(f"Error terminating sandbox: {e}")
            return
        if sandbox.ON_THIS_MACHINE:
            try:
                await asyncio.to_thread(remove_local_work_dir, sandbox.sandbox_id)
            except OSError as e:
                logger.warning(f"Sandbox {sandbox.sandbox_id}'s work folder was not removed: {e}")

    async def _run_container(self, image_name: str, a2a_port: int, merged_env: dict[str, str], enable_docker: bool = False) -> None:
        # On a local VM sandbox the container runs on this host, so it is given the local CA as the provider's are.
        trust_dir = await asyncio.to_thread(local_grant_trust) if self._sandbox.ON_THIS_MACHINE else None
        agent_env = dict(merged_env) if trust_dir is None else {**LOCAL_TRUST_ENV, **merged_env}
        setup_script = ""
        network_flag = "".join(f"--add-host {entry} \\\n    " for entry in self._sandbox.extra_hosts)
        if enable_docker:
            logger.info("enable_docker: starting rootless Docker-in-Docker sidecar for the agent (no host socket)")
            dind, dind_network = self._sandbox.scoped_name(_DIND_CONTAINER), self._sandbox.scoped_name(_DIND_NETWORK)
            setup_script = self._dind_setup_script(dind, dind_network)
            network_flag += f"--network {dind_network} \\\n    "
            agent_env["DOCKER_HOST"] = f"tcp://{dind}:{_DIND_PORT}"

        env_flags = []
        for key, value in agent_env.items():
            escaped_value = value.replace("'", "'\\''")
            env_flags.append(f"-e {shlex.quote(key)}='{escaped_value}'")
        env_str = " \\\n    ".join(env_flags)
        publish = " ".join(
            f"-p {spec}" for spec in port_bindings(self._sandbox.host_ips, self._sandbox.host_port(a2a_port), a2a_port)
        )

        run_script = f"""#!/bin/bash
set -e
{setup_script}docker {"run -d" if trust_dir is None else "create"} \\
    --name {shlex.quote(self._sandbox.container_name)} \\
    --label {shlex.quote(f"{SANDBOX_LABEL}={self._sandbox.sandbox_id}")} \\
    {publish} \\
    {network_flag}{env_str} \\
    {shlex.quote(image_name)} > /dev/null
{"sleep 2" if trust_dir is None else ""}
"""
        await self._sandbox.exec_script(run_script)
        if trust_dir is not None:
            await start_trusting(self._sandbox, self._sandbox.container_name, trust_dir)
            await asyncio.sleep(2)

    def _dind_setup_script(self, container: str, network: str) -> str:
        # Constants become shell vars so the body stays a raw string (no f-string
        # brace escaping). TLS off is safe: the tcp endpoint is only reachable on
        # the VM-local bridge.
        env = (
            f"DIND_IMAGE={_DIND_IMAGE}\n"
            f"DIND_CONTAINER={container}\n"
            f"DIND_NETWORK={network}\n"
            f"DIND_LABEL={shlex.quote(f'{SANDBOX_LABEL}={self._sandbox.sandbox_id}')}\n"
            f"DIND_PORT={_DIND_PORT}\n"
        )
        return env + r"""docker network create --label "$DIND_LABEL" "$DIND_NETWORK" >/dev/null 2>&1 || true
docker rm -f "$DIND_CONTAINER" >/dev/null 2>&1 || true
docker run -d \
    --name "$DIND_CONTAINER" \
    --label "$DIND_LABEL" \
    --privileged \
    --network "$DIND_NETWORK" \
    -e DOCKER_TLS_CERTDIR="" \
    "$DIND_IMAGE" > /dev/null
echo "waiting for rootless docker daemon..."
for i in $(seq 1 60); do
    if docker exec "$DIND_CONTAINER" docker -H "tcp://localhost:$DIND_PORT" info >/dev/null 2>&1; then
        echo "rootless docker daemon ready"
        break
    fi
    if [ "$i" = "60" ]; then
        echo "rootless docker daemon did not become ready" >&2
        docker logs --tail 60 "$DIND_CONTAINER" >&2 2>&1 || true
        exit 1
    fi
    sleep 2
done
"""

    async def _wait_for_agent_card(self, base_url: str) -> dict:
        import httpx
        card_url = f"{base_url}/.well-known/agent.json"
        async with httpx.AsyncClient(timeout=2.0) as client:
            for i in range(AGENT_CARD_TIMEOUT):
                try:
                    resp = await client.get(card_url)
                    if resp.status_code == 200 and resp.text.strip():
                        card = resp.json()
                        logger.info(f"Agent card received: name={card.get('name')}")
                        return card
                except Exception:
                    pass
                if i > 0 and i % 10 == 0:
                    logger.info(f"Waiting for agent card... ({i}s)")
                await asyncio.sleep(1)
        raise RuntimeError(
            f"A2A agent '{self.id}' did not serve /.well-known/agent.json "
            f"within {AGENT_CARD_TIMEOUT}s"
        )
