from __future__ import annotations

import asyncio
import copy
import logging
import posixpath
import shlex
from abc import ABC
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, ClassVar, Optional, Self

from agentenv_protocol import client as protocol_v1
from agentenv_protocol.website import READY_TIMEOUT_S, WEBSITE_EXTENSION_URI, WEBSITE_READY_OP, WebsiteReadiness, env_readiness

from agent_env.entity.pins import note_read, pinned_version
from agent_env.entity.refs import EntityKind, EntityRef
from agent_env.plugins._bundles import ENV_ALIASES, installed_aliases
from agent_env.store.base import NotFoundError
from agent_env.store.routing import namespace_routing_enabled
from agent_env.utils.paths import validate_relative_filename

from .gateway import AGENT_ENV_ROLE_HEADER, AGENT_ENV_ROLE_TOKEN_HEADER, DEFAULT_ROLE, GatewayMode, role_token
from .door_headers import door_headers, slot_token_headers
from .gateway.console_session import LINK_DEFAULT_SECONDS, LINK_PARAM, ConsoleSession
from .gateway.constants import EXT_TRIGGERS_URI, WELL_KNOWN_PATH
from .store import get_env_store

logger = logging.getLogger(__name__)

# Default timeout for one invoke() call; above the class because a default argument needs it.
_EXTENSION_CALL_TIMEOUT_S = 30

if TYPE_CHECKING:
    from agent_env.bundle.authoring import AuthoringContext
    from agent_env.entity.export import ExportContext
    from .store import EnvQuery


class EnvCapabilityUnsupported(RuntimeError):
    """A deployed env's card does not offer a capability method its caller needs."""

    def __init__(self, capability: str, method: str, env_id: str, instance_id: Optional[str] = None,
                 environment_name: Optional[str] = None) -> None:
        self.capability = capability
        self.method = method
        self.env_id = env_id
        self.instance_id = instance_id
        self.environment_name = environment_name
        child = f" child env '{environment_name}'" if environment_name else ""
        super().__init__(f"env '{env_id}'{child} does not offer '{method}' on {capability}.")


class EnvNeedsGateway(RuntimeError):
    """A caller reaches an env through its gateway, and the env was deployed without one."""

    def __init__(self, what: str, env_id: Optional[str] = None) -> None:
        self.what = what
        self.env_id = env_id
        env = f"env '{env_id}'" if env_id else "this env"
        super().__init__(f"{what} needs a gateway; {env} was deployed without one")


class EnvNeedsSandbox(RuntimeError):
    """A caller acts on an env's sandbox, and the env runs outside agent-env's sandboxes."""

    def __init__(self, what: str, env_id: str) -> None:
        self.what = what
        self.env_id = env_id
        super().__init__(f"{what} needs a sandbox; env '{env_id}' runs outside agent-env's sandboxes")


def _holds(env_id: str) -> bool:
    """Whether the store has an env of ``env_id``, at any version."""
    try:
        get_env_store().get(env_id)
    except NotFoundError:
        return False
    return True


@dataclass(kw_only=True)
class DeployedEnv:
    """A deployed env: the env, its card, and the registry's bookkeeping. Each topology's subclass adds what it created."""

    env_id: str
    env_version: int
    # The provider that made the record, so the class it loads as (see from_dict); capabilities still come from the card.
    env_provider_type: Optional[str] = None
    environment_card_url: Optional[str] = None
    # The env card as last read, and when (ISO 8601, UTC); written at deploy from the readiness probe.
    environment_card: Optional[dict] = None
    environment_card_read_at_utc: Optional[str] = None
    # From the card whenever the record carries it (__post_init__); stored because readers of the JSON use them.
    mcp_url: Optional[str] = None
    mcp_server_name: Optional[str] = None
    # Set by the registry and the deploy step, never by a provider.
    metadata: Optional[dict] = None
    instance_id: Optional[str] = None
    created_at_utc: Optional[str] = None
    expires_at_utc: Optional[str] = None
    # The token the env's framework-only routes take, from the provider that booted it with it; None when they're open.
    control_token: Optional[str] = None

    def __post_init__(self) -> None:
        # Only older records lack their card: they keep the stored values.
        if self.environment_card and self.environment_card_url:
            self.mcp_url = _mcp_url(self.environment_url, self.environment_card)
            self.mcp_server_name = self.environment_card.get("name")

    @classmethod
    def from_dict(cls, data: dict) -> DeployedEnv:
        record_class = _record_class(data)
        return record_class(**record_class._fields_from(data))

    @property
    def environment_url(self) -> Optional[str]:
        """The env's address: its card URL without the well-known path; card paths join onto it."""
        return _environment_url(self.environment_card_url) if self.environment_card_url else None

    @property
    def control_headers(self) -> dict[str, str]:
        """What a call to the env's framework-only routes sends: its control token, when it has one."""
        return protocol_v1.control_headers(self.control_token)

    def role_headers(self, role: str) -> dict[str, str]:
        """What a call to the env as ``role`` sends: the role, and with a role other than the default one its token
        where the env requires role tokens."""
        return {AGENT_ENV_ROLE_HEADER: role}

    @property
    def control_grants(self) -> dict[Optional[str], dict[str, str]]:
        """The addresses under the env's that take a control token, each with the headers that carry it
        (``protocol_v1.authorized``): the env's own address, with ``control_headers``."""
        return {self.environment_url: self.control_headers}

    def control_headers_for(self, url: str) -> dict[str, str]:
        """What a call to ``url`` sends of a control token: the headers of the longest of ``control_grants`` that
        ``url`` is or is under, as a step's grant gives them, and none anywhere else, an override's address say."""
        return protocol_v1.granted_headers(url, self.control_grants)

    def door_headers_for(self, url: str) -> dict[str, str]:
        """The slot door's header of what a call to ``url`` sends (``door_headers``); none for an env not in a slot."""
        return door_headers(self.control_headers_for(url))

    def control_headers_or_grant(self, url: str) -> Optional[dict[str, str]]:
        """``control_headers_for(url)``, or None when the record gives ``url`` no token, which leaves the call to
        a run's grant (``protocol_v1.request_headers``)."""
        return self.control_headers_for(url) or None

    def supports(self, uri: str, method: str) -> bool:
        """Whether the stored env card offers `method` on the extension at `uri`; no network."""
        return protocol_v1.find_extension_method(self.environment_card or {}, uri, method) is not None

    def require(self, uri: str, method: str) -> None:
        if not self.supports(uri, method):
            raise EnvCapabilityUnsupported(uri, method, self.env_id, self.instance_id)

    def get_child_env_card(self, environment_name: str, *, mcp: Optional[bool] = None) -> Optional[dict]:
        """The card of the stored card's child env named `environment_name` (``child_env``), or None."""
        child = self.child_env(environment_name, mcp=mcp)
        return child.card if child is not None else None

    def child_env(self, environment_name: str, *, mcp: Optional[bool] = None) -> Optional[protocol_v1.ChildEnv]:
        """The stored card's child env named `environment_name`; a leaf card is its own only child env, and a composed
        card serving a data plane of its own, as a computer's driver fronting its apps does, is the one its own name
        reaches. Of several children of a composed card sharing the name, with `mcp`, only an MCP server's (True) or a
        website's (False, ``website_child``) is, so a website and an MCP server sharing a name are told apart. Raises
        ``AmbiguousChildError`` when several children still are: their urls tell them apart (``protocol_v1.child_at``)."""
        card = self.environment_card or {}
        composed = isinstance(card.get("children_environments"), list)
        if (not composed or protocol_v1.operations(card)) and card.get("name") == environment_name:
            return protocol_v1.ChildEnv(name=card.get("name"), url=card.get("url"), card=card)
        found = [child for child in protocol_v1.children(card) if child.known_as == environment_name]
        if len(found) > 1 and mcp is not None:
            found = [child for child in found if website_child(child) is not mcp]
        if len(found) > 1:
            raise protocol_v1.AmbiguousChildError(
                f"{len(found)} child envs of env '{self.env_id}' are named {environment_name!r} "
                f"({', '.join(str(child.url) for child in found)}); look one up by its url")
        return found[0] if found else None

    async def invoke(self, uri: str, method: str, params: Optional[dict] = None, *,
                     environment_name: Optional[str] = None, child: Optional[protocol_v1.ChildEnv] = None,
                     timeout: int = _EXTENSION_CALL_TIMEOUT_S) -> Any:
        """Call `method` on the extension at `uri` as the env card advertises it, or as a child env's card does: the
        `child` given, one of the card's (``protocol_v1.children``), else the one `environment_name` names
        (``child_env``)."""
        if child is not None:
            card = child.card
            environment_name = child.name
        else:
            card = self.environment_card if environment_name is None else self.get_child_env_card(environment_name)
        if card is None or not self.environment_url or (op := protocol_v1.find_extension_method(card, uri, method)) is None:
            raise EnvCapabilityUnsupported(uri, method, self.env_id, self.instance_id, environment_name)
        return await protocol_v1.invoke_extension(
            self.environment_url, card, uri, params, timeout, method=method,
            headers=self.control_headers_for(f"{self.environment_url.rstrip('/')}{op.get('endpoint') or ''}"))

    @property
    def lists_executor_calls(self) -> bool:
        """Whether the gateway serving the env's triggers, ours or one outside our sandboxes, lists the calls it makes
        to their executors (``executor_calls``), as its card says; one older than the list doesn't."""
        return self.supports(EXT_TRIGGERS_URI, "usage")

    async def executor_calls(self, *, wait_seconds: float = 0) -> Optional[ExecutorCalls]:
        """The calls the gateway serving the env's triggers has made to their executors so far. With ``wait_seconds``, a list with calls
        still being read, a late reply's included, is read again until none is, for at most that long, and the last
        list read stands when a later read fails. None when the gateway doesn't list them or its list couldn't be read;
        a failed read is logged, never raised."""
        if not self.lists_executor_calls:
            return None
        until = asyncio.get_running_loop().time() + wait_seconds
        try:
            report = await self.invoke(EXT_TRIGGERS_URI, "usage", timeout=EXECUTOR_CALLS_READ_TIMEOUT_S)
        except Exception as e:  # noqa: BLE001 - executor usage never fails a step or a teardown
            logger.warning("env %s's executor calls weren't read: %s", self.env_id, e)
            return None
        while report.get("reading") and asyncio.get_running_loop().time() < until:
            await asyncio.sleep(EXECUTOR_CALLS_POLL_S)
            try:
                report = await self.invoke(EXT_TRIGGERS_URI, "usage", timeout=EXECUTOR_CALLS_READ_TIMEOUT_S)
            except Exception as e:  # noqa: BLE001 - the last list read stands
                logger.warning("env %s's executor calls weren't read again, so its last read stands: %s", self.env_id, e)
                break
        return ExecutorCalls(boot=str(report.get("boot")), version=int(report.get("version") or 0),
                             calls=tuple(report.get("calls") or ()))

    async def readiness(self, timeout: float = READY_TIMEOUT_S) -> WebsiteReadiness:
        """Whether the env is ready, as the protocol determines a website env's health (``env_readiness``): every site
        its card, the stored one or, for a record without it, the card it serves now, advertises ``website/v1``'s
        ``ready`` on is asked, with the env's control headers, each within ``timeout``, and its problems are named
        after it. An env with no site serving ``ready``, as one of MCP servers alone or a computer, is ready with no
        problems. Raises ``EnvCapabilityUnsupported`` for a record with no card URL, which nothing can be asked at."""
        if not self.environment_url:
            raise EnvCapabilityUnsupported(WEBSITE_EXTENSION_URI, WEBSITE_READY_OP, self.env_id, self.instance_id)
        card = self.environment_card
        if card is None:
            card = await protocol_v1.get_card(self.environment_url, timeout=timeout,
                                              headers=self.door_headers_for(self.environment_url))
        return await env_readiness(self.environment_url, card, timeout=timeout, headers=self.control_headers)

    @classmethod
    def _fields_from(cls, data: dict) -> dict:
        return dict(
            env_id=data["env_id"],
            env_version=data["env_version"],
            env_provider_type=data.get("env_provider_type"),
            environment_card_url=data.get("environment_card_url"),
            environment_card=data.get("environment_card"),
            environment_card_read_at_utc=data.get("environment_card_read_at_utc"),
            mcp_url=data.get("mcp_url"),
            mcp_server_name=data.get("mcp_server_name"),
            metadata=data.get("metadata"),
            instance_id=data.get("instance_id"),
            created_at_utc=data.get("created_at_utc"),
            expires_at_utc=data.get("expires_at_utc"),
            control_token=data.get("control_token"),
        )


@dataclass(kw_only=True)
class DeployedSandboxEnv(DeployedEnv):
    """A deployed env running in our sandboxes: what restore, teardown and the reapers act on."""

    sandbox_id: str
    sandbox_type: Optional[str] = None
    sandbox_ids: dict[str, str | dict[str, str]] = field(default_factory=dict)

    @classmethod
    def _fields_from(cls, data: dict) -> dict:
        return {
            **super()._fields_from(data),
            "sandbox_id": data.get("sandbox_id"),
            "sandbox_type": data.get("sandbox_type"),
            "sandbox_ids": data.get("sandbox_ids") or {},
        }


#: How long one read of a gateway's executor calls may take, in seconds.
EXECUTOR_CALLS_READ_TIMEOUT_S = 15
#: How often a wait for executor calls still being read reads the list again, in seconds.
EXECUTOR_CALLS_POLL_S = 2


@dataclass(frozen=True)
class ExecutorCalls:
    """The calls a gateway made to its triggers' executors (``GET /triggers/usage``): each call's executor ``role`` and
    the ``usage`` its final message reported, as sent, None while it runs or when it reported none; under the gateway's
    own ``boot`` id, which tells a restarted gateway's list apart, and a ``version`` every change to the list raises."""

    boot: str
    version: int
    calls: tuple[dict, ...]


@dataclass(kw_only=True)
class DeployedGatewayEnv(DeployedSandboxEnv):
    """A deployed env fronted by a gateway: the gateway's URLs and mode, and the state store its deploy holds."""

    env_provider_type: Optional[str] = "gateway"
    gateway_url: str
    gateway_mode: str = GatewayMode.PERFORMANCE.value
    # Whether the gateway serves a role other than the default one only to a request that presents the role's token
    # (``role_headers``) or the control token.
    require_role_tokens: bool = False
    # pgweb's and db-mcp's direct URLs, which only a record an older deploy wrote carries; nothing writes them now.
    # Kept for one release so a consumer can still read an env deployed before then. Remove in the release after.
    db_web_url: Optional[str] = None
    db_mcp_url: Optional[str] = None
    # pgweb and db-mcp behind the gateway, which take the control token (``control_headers_for``); None when the deploy
    # renders no such console, has no control token, or its gateway doesn't guard and reach the console.
    db_web_gateway_url: Optional[str] = None
    db_mcp_gateway_url: Optional[str] = None
    website_frontend_urls: Optional[dict[str, str]] = None
    vnc_url: Optional[str] = None
    # Ids of the EnvStateInstance record(s) this deploy's state was provisioned into
    # (one today — one backend per deploy). The forward pointer deploy -> state store.
    env_state_instance_ids: list[str] = field(default_factory=list)
    # Each child env on a sandbox of its own, which the gateway fronts (a multi env's computers): its own deploy record,
    # by its environment name.
    child_envs: dict[str, dict] = field(default_factory=dict)
    # Where the gateway's stack lives when it is one slot of a VM other runs share (StackLayout.to_record); None for
    # the default stack, which has the VM to itself.
    stack_layout: Optional[dict] = None
    # The token the door of a slot's stack takes on every request to its addresses; None for the default stack.
    door_token: Optional[str] = None
    # For a slot, the shared box it is on and the id of this deploy's claim on it ({"box_id", "claim"}), which tells
    # this deploy apart from another its run makes into the same slot; None for the default stack.
    slot_claim: Optional[dict] = None

    @property
    def control_headers(self) -> dict[str, str]:
        """What a call to the env's framework-only routes sends: in a slot, the door's header too."""
        return {**self._door_header, **super().control_headers}

    @property
    def _door_header(self) -> dict[str, str]:
        return slot_token_headers(self.door_token)

    def role_headers(self, role: str) -> dict[str, str]:
        headers = super().role_headers(role)
        if self.require_role_tokens and self.control_token and role != DEFAULT_ROLE:
            headers[AGENT_ENV_ROLE_TOKEN_HEADER] = role_token(self.control_token, role)
        return headers

    @property
    def control_grants(self) -> dict[Optional[str], dict[str, str]]:
        """The gateway's address with its control token, and under it each child's /svc route with the child's own,
        which reaches the child through any gateway, one that would put a child's in place of its own or not. In a slot,
        each also takes the door's header, and so does the gateway's own address, pgweb's and db-mcp's ``/svc`` routes
        under it among them."""
        grants = {**super().control_grants,
                  **{f"{self.environment_url.rstrip('/')}/svc/{name}": {**self._door_header,
                                                                       **protocol_v1.control_headers(token)}
                     for name, record in self.child_envs.items()
                     if self.environment_url and (token := (record or {}).get("control_token"))}}
        if self._door_header and self.gateway_url:
            grants.setdefault(self.gateway_url.rstrip("/"), self.control_headers)
        return grants

    @classmethod
    def _fields_from(cls, data: dict) -> dict:
        return {
            **super()._fields_from(data),
            "env_provider_type": data.get("env_provider_type") or "gateway",
            "gateway_url": data.get("gateway_url"),
            "gateway_mode": data.get("gateway_mode", GatewayMode.PERFORMANCE.value),
            "require_role_tokens": bool(data.get("require_role_tokens")),
            "db_web_url": data.get("db_web_url"),
            "db_mcp_url": data.get("db_mcp_url"),
            "db_web_gateway_url": data.get("db_web_gateway_url"),
            "db_mcp_gateway_url": data.get("db_mcp_gateway_url"),
            "website_frontend_urls": data.get("website_frontend_urls"),
            "vnc_url": data.get("vnc_url"),
            "env_state_instance_ids": data.get("env_state_instance_ids") or [],
            "child_envs": data.get("child_envs") or {},
            "stack_layout": data.get("stack_layout"),
            "door_token": data.get("door_token"),
            "slot_claim": data.get("slot_claim"),
        }

    def pgweb_link(self, seconds: int = LINK_DEFAULT_SECONDS) -> Optional[str]:
        """A link that opens pgweb in a browser once, within ``seconds``, without the control token ever reaching the
        browser; None when the gateway serves no pgweb or the record holds no token."""
        if not self.db_web_gateway_url or not self.control_token:
            return None
        return f"{self.db_web_gateway_url}?{LINK_PARAM}={ConsoleSession(self.control_token).link(seconds)}"


@dataclass
class LoadEnvironmentUniverseArtifactResult:
    metadata_filepaths: dict[str, str] = field(default_factory=dict)
    # Which path the load actually took. A snapshot restore swaps a pre-ingested servicedb
    # image; a miss re-ingests every service over HTTP under a 600s per-service cap. The
    # two are comparable in wall-clock on a well-sized VM (measured ~4min vs ~3.5min on a
    # 13-service / ~8.7GB universe) -- what differs is the risk: only the re-ingest can
    # blow a timeout, and only it needs the CPU. Reported so callers can tell the two
    # apart, since otherwise an identical step silently costs minutes or fails.
    restored_from_snapshot: bool = False
    snapshot_db_image_artifact_id: str | None = None
    # Set only on the re-ingest path: whether a reusable snapshot was baked afterwards, so
    # the *next* load can restore instead. None means no bake was attempted.
    snapshot_baked: bool | None = None
    snapshot_bake_error: str | None = None


@dataclass
class LoadFileArtifactUniverseResult:
    """Records what was staged onto the env sandbox by load_file_artifact_universe."""

    destination_path: str
    files: dict[str, str] = field(default_factory=dict)  # filename -> absolute dest path


class Env(ABC):
    """Base class for all envs."""

    description: ClassVar[str]
    type: ClassVar[str] = "env"
    toml_refs: ClassVar[tuple[EntityRef, ...]] = ()
    env_provider_types: ClassVar[tuple[str, ...]] = ()

    def __init__(self, id: str, version: Optional[int], metadata: Optional[dict[str, Any]] = None):
        self.id: str = id
        self.version: Optional[int] = version
        self.metadata: dict[str, Any] = metadata or {}
        self._instance_id: Optional[str] = None

    @classmethod
    def get(cls, id: str, version: Optional[int] = None) -> "Env":
        """The env ``id`` names: the store's env of that id, else the env an installed bundle gives the alias ``id``,
        which the store holds once a run of a bundle has used it. The alias's env answers to the alias's id, as the
        store's env of that id would, so a run's records name the env its task names; ``version`` is its env's. An alias
        names its env only where namespace routing is on, as in the CLI. With no ``version``, the run's pin for ``id``
        stands for it (``agent_env.entity.pins``). Raises NotFoundError."""
        store, asked = get_env_store(), version
        version = pinned_version(EntityKind.ENV, id, version)
        try:
            env = store.get(id, version)
        except NotFoundError:
            if not isinstance(id, str) or id.startswith("@") or "/" in id:  # neither an alias nor close to one
                raise
            aliases = installed_aliases(table=ENV_ALIASES)
            named, refusal = aliases.target(id), aliases.refusal(id)
            if named is None and refusal is None:
                if version is None and (hint := aliases.hint(id)):
                    raise NotFoundError(f"there is no env {id!r} in the store{hint}") from None
                raise
            if version is not None and _holds(id):
                raise
            if named is None:
                raise NotFoundError(refusal) from None
        else:
            note_read(EntityKind.ENV, id, asked, env)
            return env
        if not namespace_routing_enabled():
            raise NotFoundError(f"{id!r} is an alias of {named.target_id}, which comes with {named.declared_by}, and "
                                "an alias names its env only with namespace routing on, as the CLI and "
                                "A2AAgent.validate turn it on")
        try:
            env = store.get(named.target_id, version)
        except NotFoundError:
            raise NotFoundError(f"{id!r} is an alias of {named.target_id}, which comes with {named.declared_by} and "
                                "isn't in the store yet: an `agent-env run` of a bundle that uses it writes it") from None
        env = copy.copy(env)
        env._stored_id, env.id = env.id, id
        note_read(EntityKind.ENV, id, asked, env, alias=True)
        return env

    @property
    def stored_id(self) -> str:
        """The id the store holds this env under: its own, or for an env ``get`` gave by an alias, the aliased env's."""
        return getattr(self, "_stored_id", None) or self.id

    @classmethod
    async def from_instance_id(cls, instance_id: str) -> "Env":
        from .store import get_env_instance_store
        deployed = get_env_instance_store().get(instance_id)
        env = cls.get(deployed.env_id, deployed.env_version)
        return await type(env).from_deployed_env(deployed)

    @classmethod
    def put(cls, **kwargs: Any) -> Self:
        from .store import get_env_store
        kwargs.setdefault("version", None)
        instance = cls(**kwargs)
        return get_env_store().put_document(instance)

    @classmethod
    def query(cls) -> "EnvQuery":
        from .store import EnvQuery, get_env_store
        return EnvQuery(get_env_store())

    def update_metadata(self, new_metadata: dict[str, Any]) -> None:
        """Replace this env's metadata in the database using compare-and-swap.

        The current in-memory metadata is used as the expected old value.
        On success, self.metadata is updated to new_metadata.

        Raises:
            ValueError: If the env has not been saved (version is None).
            ConcurrentModificationError: If metadata was modified since this env was loaded.
        """
        from .store import get_env_store
        if self.version is None:
            raise ValueError("Cannot update metadata on an unsaved env (version is None)")
        self.metadata = get_env_store().update_metadata(self.stored_id, self.version, self.metadata, new_metadata)

    def merge_metadata(self, updates: dict[str, Any], retries: int = 3) -> None:
        """Merge ``updates`` into this env's metadata, re-reading and retrying on a
        lost CAS. Use instead of ``update_metadata`` when writing one key of a doc
        another writer may be updating concurrently.
        """
        from agent_env.store.base import ConcurrentModificationError
        from .store import get_env_store
        if self.version is None:
            raise ValueError("Cannot update metadata on an unsaved env (version is None)")
        metadata = self.metadata
        for attempt in range(retries + 1):
            try:
                self.metadata = get_env_store().update_metadata(
                    self.stored_id, self.version, metadata, {**metadata, **updates}
                )
                return
            except ConcurrentModificationError:
                if attempt == retries:
                    raise
                metadata = Env.get(self.stored_id, self.version).metadata

    def to_dict(self) -> dict[str, Any]:
        return {"id": self.id, "type": self.type, "version": self.version, "metadata": self.metadata}

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "Env":
        raise NotImplementedError(f"{cls.__name__} must implement from_dict")

    @classmethod
    def from_toml(cls, data: dict[str, Any], ctx: AuthoringContext) -> "Env":
        """Write the env authored as ``data`` (its toml, with the keys ``toml_refs`` declares resolved
        to ids) under ``ctx.id`` and return it. The default reads ``data`` as ``from_dict`` reads a
        stored document; a type whose toml differs overrides this."""
        return get_env_store().put_document(cls.from_dict({**data, "id": ctx.id, "version": None}))

    def provider_toml(self, out: ExportContext, env_provider_type: str) -> dict:
        """The env.toml keys every env type writes: its provider, unless it's the gateway a toml defaults to."""
        if self.metadata:
            out.left_out("metadata", "an env.toml carries no metadata")
        return {} if env_provider_type == "gateway" else {"env_provider_type": env_provider_type}

    async def deploy(self, **kwargs) -> DeployedEnv:
        raise NotImplementedError(f"{type(self).__name__} must implement deploy()")

    def live_websites(self) -> list[dict]:
        """The live websites a deploy of it reaches the real sites of, as a run records them; none but a live website
        env's, or a multi env's that holds some."""
        return []

    def deploy_refusal(self, *, sandbox_type: Optional[str] = None, env_params: Optional[dict] = None,
                       child_envs: Optional[dict] = None, **options) -> Optional[str]:
        """Why deploy() would refuse these options before building anything, or None. A type that checks its options
        overrides this; one that doesn't takes no ``env_params``, and has no child envs to give ``child_envs``."""
        if env_params:
            return f"{self.type} envs take no env_params"
        return f"{self.type} envs have no child envs" if child_envs else None

    async def run_env_params(self, env_params: Optional[dict], deployed_envs: list[DeployedEnv]) -> Optional[dict]:
        """``env_params`` as a run's deploy_env passes them to deploy(), once the run has deployed ``deployed_envs``:
        as given, unless the type reads something of what the run deployed into them."""
        return env_params

    @classmethod
    async def from_deployed_env(cls, deployed: DeployedEnv) -> Self:
        """The env a running deployment serves, for its caller to drive. A type that can be
        deployed on its own overrides this; one deployed only inside another, or never, need not.
        An override takes ``deployed: DeployedEnv`` and narrows it with ``isinstance``.
        """
        raise NotImplementedError(f"{cls.__name__} cannot be rebuilt from a deployment")

    async def close(self) -> None:
        """Release what deploy() made. Teardown calls it on each env a run deployed before it terminates what's left by
        sandbox id; a type that can't close raises this."""
        raise NotImplementedError(f"{type(self).__name__} does not implement close()")

    async def reset(self, deployed: "DeployedEnv") -> None:
        """Return an already-deployed env to a clean between-tasks state.

        Base raises so the ``reset_env`` step treats it as unsupported; envs that
        can reset in place override this.
        """
        raise NotImplementedError(f"{type(self).__name__} does not support reset()")

    async def load_file_artifact_universe(
        self,
        file_artifact_universe: "Any",
        destination_path: Optional[str] = None,
    ) -> "LoadFileArtifactUniverseResult":
        """Stage every FileArtifact in `file_artifact_universe` onto this env's sandbox VM, or, for a sandbox that is
        the env's own container (a lone server's), into that container.

        Files land at ``<destination>/<filename>``. Nested relative paths
        (e.g. ``subdir/file.txt``) are supported — parent dirs are created
        as needed. A VM fetches each file directly from the object
        store through a signed URL where the store can sign one, so the bytes
        don't round-trip through this process.

        Default implementation uses ``self._sandbox`` (set by ``deploy()`` /
        ``from_deployed_env()`` on most env subclasses). Subclasses that
        manage several sandboxes, or none, should override.
        """
        from agent_env.providers.sandbox_providers.sandbox import stage_files_into_container  # providers import this module
        from agent_env.providers.sandbox_providers.sandbox_provider import SANDBOX_MODE_CONTAINER

        sandbox = getattr(self, "_sandbox", None)
        if sandbox is None:
            raise RuntimeError(
                f"{type(self).__name__} has no _sandbox attribute; either call "
                "deploy() / from_deployed_env() first or override "
                "load_file_artifact_universe in this env class"
            )

        destination = (destination_path or "/tmp/file_artifacts").rstrip("/") or "/"

        file_artifacts = file_artifact_universe.get_file_artifacts()
        if not file_artifacts:
            logger.warning(
                f"FileArtifactUniverse '{file_artifact_universe.id}' "
                f"v{file_artifact_universe.version} has no files; nothing to load"
            )
            return LoadFileArtifactUniverseResult(destination_path=destination, files={})

        total = len(file_artifacts)
        if sandbox.mode == SANDBOX_MODE_CONTAINER:
            logger.info(
                f"Loading FileArtifactUniverse '{file_artifact_universe.id}' "
                f"v{file_artifact_universe.version} ({total} file(s)) into the env's container at {destination}"
            )
            loaded = await stage_files_into_container(sandbox, file_artifacts, destination)
            return LoadFileArtifactUniverseResult(destination_path=destination, files=loaded)

        dirs_to_make = {destination}
        loaded: dict[str, str] = {}
        for filename in file_artifacts:
            validate_relative_filename(filename)
            dest_path = posixpath.join(destination, filename)
            parent = posixpath.dirname(dest_path)
            if parent:
                dirs_to_make.add(parent)
            loaded[filename] = dest_path

        mkdir_cmd = " && ".join(f"mkdir -p {shlex.quote(d)}" for d in sorted(dirs_to_make))
        await sandbox.exec_script(mkdir_cmd)

        logger.info(
            f"Loading FileArtifactUniverse '{file_artifact_universe.id}' "
            f"v{file_artifact_universe.version} ({total} file(s)) at {destination}"
        )
        for idx, (filename, file_artifact) in enumerate(file_artifacts.items(), 1):
            dest_path = loaded[filename]
            logger.info(f"  [{idx}/{total}] {file_artifact.object_url} -> {dest_path}")
            await sandbox.load_object_file(file_artifact.object_url, dest_path)

        logger.info(
            f"Loaded FileArtifactUniverse '{file_artifact_universe.id}' "
            f"v{file_artifact_universe.version}: {total} file(s) at {destination}"
        )
        return LoadFileArtifactUniverseResult(destination_path=destination, files=loaded)


def website_child(child: protocol_v1.ChildEnv) -> bool:
    """Whether a child env is a website: its card carries ``website/v1``, or, for a site serving none, its url is at a
    website's gateway route, ``/svc/{name}`` (an MCP server's is ``/svc/mcp-{name}``)."""
    route, url = f"/svc/{child.known_as}", (child.url or "").rstrip("/")
    return child.find_extension(WEBSITE_EXTENSION_URI) is not None or url == route or url.startswith(f"{route}/")


def gateway_url_of(deployed: Optional[DeployedEnv]) -> Optional[str]:
    """The gateway's URL, or None for a record without a gateway."""
    return deployed.gateway_url if isinstance(deployed, DeployedGatewayEnv) else None


def require_gateway_url(deployed: DeployedEnv, what: str) -> str:
    """The gateway's URL, or EnvNeedsGateway naming `what` for a record without a gateway."""
    if url := gateway_url_of(deployed):
        return url
    raise EnvNeedsGateway(what, deployed.env_id)


def require_sandbox(deployed: DeployedEnv, what: str) -> DeployedSandboxEnv:
    """The record of an env in one of agent-env's sandboxes, or EnvNeedsSandbox naming `what` for one outside them."""
    if isinstance(deployed, DeployedSandboxEnv):
        return deployed
    raise EnvNeedsSandbox(what, deployed.env_id)


def _environment_url(card_url: str) -> str:
    """The env's address: its card URL without the well-known path, where the protocol puts the card."""
    return card_url.removesuffix(WELL_KNOWN_PATH).rstrip("/")


def _mcp_url(url: str, card: dict) -> str:
    """The MCP endpoint the card declares, joined onto the env's URL with exactly one slash.

    Plain joining, not URL resolution: resolving "/mcp" would drop a path prefix such as a sandbox
    proxy's /sandbox/<id>, and resolving a relative path would replace the URL's last segment.
    """
    return f"{url.rstrip('/')}/{protocol_v1.mcp_path(card).lstrip('/')}"


def _record_class(data: dict) -> type[DeployedEnv]:
    """A stored record's class: its provider type's, else its shape's, so a record from before the type (or of one unknown here) keeps every field."""
    from agent_env.providers.env_providers.env_provider import record_class_for  # providers import this module

    provider_type = data.get("env_provider_type")
    record_class = record_class_for(provider_type)
    if record_class is not None:
        return record_class
    if any(data.get(name) for name in _GATEWAY_ONLY_FIELDS):
        return DeployedGatewayEnv
    # Every record from before the type ran in a sandbox; only a newer kernel's type can mean none.
    return DeployedSandboxEnv if data.get("sandbox_id") or not provider_type else DeployedEnv


# A record carrying any of these is a gateway's. Not gateway_mode: an older kernel writes its default into any record it round-trips.
_GATEWAY_ONLY_FIELDS = ("gateway_url", "db_web_url", "db_mcp_url", "db_web_gateway_url", "db_mcp_gateway_url",
                        "website_frontend_urls", "vnc_url", "env_state_instance_ids", "child_envs", "stack_layout",
                        "door_token", "slot_claim", "require_role_tokens")
