"""Data-plane wire protocol client (JSON-RPC) for servers implementing the AgentEnv protocol. A call to an env's
framework-only routes carries its control token: as the call's ``headers`` (``control_headers``), or, for code that
names none, from the grant it runs under (``authorized``)."""
from __future__ import annotations

import contextlib
import logging
import socket
from collections.abc import Iterator
from contextvars import ContextVar
from dataclasses import dataclass, field

import httpx

from .manifest import INTERFACE_MANIFEST_PATH
from .transfers import WriteNamespaceGrant, WriteObject
from .types import CONTROL_TOKEN_HEADER, INTAKE_EXTENSION_URI, MCP_PATH, MCP_TRANSPORT, METHOD_ADD, METHOD_GET, METHOD_RESET, RPC_PATH, WELL_KNOWN_PATH, AddDataResponse, GetDataResponse, Part, ResetDataResponse, DATA_OBJECTS_EXTENSION_URI, TRANSFERS_EXTENSION_URI

logger = logging.getLogger(__name__)

#: The headers that carry the control token of each env address the running code is granted, by address.
_GRANTS: ContextVar[dict[str, dict[str, str]]] = ContextVar("agentenv_control_grants", default={})


class ExtensionCallError(httpx.HTTPStatusError):
    """A non-2xx answer from an extension method, with the error fields the server sent. A body without them
    (a proxy's own error page, an older server) leaves ``code`` None and ``applied`` ``"unknown"``."""

    def __init__(self, response: httpx.Response) -> None:
        error = _error_fields(response)
        self.code: str | None = error.get("code")
        self.detail: str = error.get("message") or response.reason_phrase
        self.retryable: bool = bool(error.get("retryable", False))
        self.applied: str = error.get("applied", "unknown")
        self.hint: str | None = error.get("hint")
        super().__init__(f"{response.status_code} {self.code or 'error'}: {self.detail}", request=response.request, response=response)


def _error_fields(response: httpx.Response) -> dict:
    try:
        body = response.json()
    except ValueError:
        return {}
    error = body.get("error") if isinstance(body, dict) else None
    return error if isinstance(error, dict) else {}


def control_headers(token: str | None) -> dict[str, str]:
    """The headers that carry an env's control token to its framework-only routes; none without one. It goes as the
    bearer and again in ``CONTROL_TOKEN_HEADER``, which reaches the env through a front door that takes
    ``Authorization`` off every request (ARP's sandbox tunnels do)."""
    return {"Authorization": f"Bearer {token}", CONTROL_TOKEN_HEADER: token} if token else {}


def control_token_headers(token: str | None) -> dict[str, str]:
    """The header that carries an agent's control token to its extension routes; none without one."""
    return {CONTROL_TOKEN_HEADER: token} if token else {}


@contextlib.contextmanager
def authorized(grants: dict[str | None, dict[str, str]]) -> Iterator[None]:
    """Within it, a call to an address under one of ``grants``, an env's address and the headers that carry its
    control token (``control_headers``), sends those headers when the call names none of its own: how the steps
    agent-env runs, and the verifiers they call, reach an env's framework-only routes as written."""
    granted = _GRANTS.set({**_GRANTS.get(),
                           **{url.rstrip("/"): sent for url, sent in grants.items() if url and sent}})
    try:
        yield
    finally:
        _GRANTS.reset(granted)


def request_headers(url: str, headers: dict[str, str] | None = None) -> dict[str, str]:
    """What a call to ``url`` sends: ``headers`` when it names them, else the headers its grant gives
    (``authorized``), if any."""
    if headers is not None:
        return headers
    return granted_headers(url, _GRANTS.get())


def granted_headers(url: str, grants: dict[str | None, dict[str, str]]) -> dict[str, str]:
    """What ``grants``, env addresses and the headers that carry their control tokens, give a call to ``url``: those of
    the longest address it resolves to or under, as a child's route under its gateway's, and none anywhere else."""
    where = _resolved(url)
    if where is None:
        return {}
    longest, granted = -1, {}
    for base, sent in grants.items():
        address = _resolved(base) if base else None
        if address is not None and where[0] == address[0] and where[1][:len(address[1])] == address[1] \
                and len(address[1]) > longest:
            longest, granted = len(address[1]), sent
    return granted


def _resolved(url: str) -> tuple[tuple[str, str, int | None], list[str]] | None:
    """``url``'s origin and path segments as its server routes them, dot segments resolved; None for a relative url or
    one whose path still holds a dot segment once percent-decoded, which a server may resolve out of its address."""
    try:
        parsed = httpx.URL(url)
    except httpx.InvalidURL:
        return None
    segments = parsed.path.rstrip("/").split("/")
    if not parsed.is_absolute_url or any(segment in (".", "..") for segment in segments):
        return None
    return (parsed.scheme, parsed.host, parsed.port), segments


async def _rpc(base_url: str, method: str, params: dict, timeout: int, verify: bool,
               headers: dict[str, str] | None) -> dict:
    request = {"jsonrpc": "2.0", "id": 1, "method": method, "params": params}
    url = f"{base_url.rstrip('/')}{RPC_PATH}"
    async with httpx.AsyncClient(verify=verify) as client:
        response = await client.post(url, json=request, timeout=timeout, headers=request_headers(url, headers),
                                     extensions={"trace": _keepalive})
        response.raise_for_status()
        body = response.json()
    if "error" in body:
        error = body["error"]
        raise RuntimeError(f"{method} failed: {error.get('message')} ({error.get('data') or error.get('code')})")
    return body["result"]


async def reset_data(base_url: str, timeout: int = 30, verify: bool = True, *,
                     headers: dict[str, str] | None = None) -> ResetDataResponse:
    return ResetDataResponse.model_validate(await _rpc(base_url, METHOD_RESET, {}, timeout, verify, headers))


async def add_data(base_url: str, parts: list[Part], timeout: int = 120, verify: bool = True, *,
                   headers: dict[str, str] | None = None) -> AddDataResponse:
    params = {"parts": [p.model_dump(mode="json", exclude_none=True) for p in parts]}
    return AddDataResponse.model_validate(await _rpc(base_url, METHOD_ADD, params, timeout, verify, headers))


async def get_data(
    base_url: str,
    timeout: int = 30,
    verify: bool = True,
    *,
    write_namespace: WriteNamespaceGrant | None = None,
    write_object: WriteObject | None = None,
    paths: list[str] | None = None,
    headers: dict[str, str] | None = None,
) -> GetDataResponse:
    """`data/get`. A server advertising `DATA_OBJECTS_EXTENSION_URI` may be handed `write_namespace` to upload
    its export under, and one whose `TRANSFERS_EXTENSION_URI` lists the grant's kind `write_object` to upload
    it to; `uploaded_object_path` and `uploaded_object` read from the answer what it uploaded. `paths` names what
    a computer returns, relative to its user's home; an env that returns all of its data refuses them."""
    params = {}
    if write_namespace is not None:
        params["write_namespace"] = write_namespace.model_dump(mode="json", exclude_none=True)
    if write_object is not None:
        params["write_object"] = write_object.model_dump(mode="json", exclude_none=True)
    if paths is not None:
        params["paths"] = paths
    return GetDataResponse.model_validate(await _rpc(base_url, METHOD_GET, params, timeout, verify, headers))


def write_kinds(card: dict) -> frozenset[str]:
    """The write grant kinds a server's `data/get` takes: the names its `TRANSFERS_EXTENSION_URI` lists, else
    `http-post-policy` alone for a server advertising `DATA_OBJECTS_EXTENSION_URI`, else none."""
    if find_extension(card, TRANSFERS_EXTENSION_URI) is not None:
        params = extension_params(card, TRANSFERS_EXTENSION_URI)
        kinds = params.get("write") if isinstance(params, dict) else None
        return frozenset(kind for kind in kinds if isinstance(kind, str)) if isinstance(kinds, list) else frozenset()
    if find_extension(card, DATA_OBJECTS_EXTENSION_URI) is not None:
        return frozenset({"http-post-policy"})
    return frozenset()


async def get_card(base_url: str, timeout: int = 10, verify: bool = True, *,
                   headers: dict[str, str] | None = None) -> dict:
    """The env card at ``base_url``, read with ``headers`` alone: unlike an RPC, a card read takes nothing from a grant."""
    async with httpx.AsyncClient(verify=verify) as client:
        response = await client.get(f"{base_url.rstrip('/')}{WELL_KNOWN_PATH}", timeout=timeout, headers=headers)
        response.raise_for_status()
        return response.json()


async def supports_v1(base_url: str, verify: bool = True, *, headers: dict[str, str] | None = None) -> bool:
    try:
        await get_card(base_url, verify=verify, headers=headers)
        return True
    except httpx.HTTPStatusError as e:
        if e.response.status_code != 404:
            logger.warning(f"v1 probe {base_url}: unexpected {e.response.status_code}, treating as legacy")
        return False
    except Exception as e:
        logger.warning(f"v1 probe {base_url}: {type(e).__name__}, treating as legacy")
        return False


def find_extension(card: dict, uri: str) -> dict | None:
    """Return the EnvironmentCard extension advertised under `uri`, or None.

    Extensions live under `capabilities.extensions` (mirroring A2A's AgentCard). Tolerates a
    missing/null `capabilities` or `extensions` so legacy and no-extensions cards return None
    rather than raising.
    """
    for ext in (card.get("capabilities") or {}).get("extensions") or []:
        if ext.get("uri") == uri:
            return ext
    return None


def extension_params(card: dict, uri: str) -> dict:
    """Return the `params` of the extension at `uri`, or {} if absent or paramless."""
    ext = find_extension(card, uri)
    return (ext.get("params") or {}) if ext else {}


def find_extension_method(card: dict, uri: str, method: str) -> dict | None:
    """Return the method named `method` that the extension at `uri` advertises, or None.

    `method` names an entry of the extension's `params.methods`. The returned entry's own `method`
    key is its HTTP verb (POST unless advertised), and its `endpoint` is the method's own, else the
    extension's.
    """
    advertised = extension_params(card, uri)
    entry = (advertised.get("methods") or {}).get(method)
    if entry is None:
        return None
    return {**entry, "endpoint": entry.get("endpoint") or advertised.get("endpoint"), "method": (entry.get("method") or "POST").upper()}


def mcp_path(card: dict) -> str:
    """Return the path of the MCP endpoint a card declares, or `MCP_PATH` by convention.

    Paths are relative to the address the card was fetched from.
    """
    for interface in card.get("additionalInterfaces") or []:
        if interface.get("transport") == MCP_TRANSPORT and interface.get("url"):
            return interface["url"]
    return MCP_PATH


def intake_declaration(card: dict) -> dict | None:
    """Return the intake declaration advertised under `INTAKE_EXTENSION_URI`, or None.

    Distinct from `extension_params`: absence of the extension (or its `params`) returns None —
    "no claim", so consumers skip fit-checks — rather than `{}`, which would read as "declares an
    empty intake". Mirrors the `supports_v1` 404->legacy tolerance.
    """
    ext = find_extension(card, INTAKE_EXTENSION_URI)
    if not ext:
        return None
    params = ext.get("params")
    return params if params else None


def operations(card: dict) -> list[str] | None:
    """The data-plane methods a card declares it serves (``capabilities.operations``), or None when it declares none,
    as an older card doesn't."""
    return (card.get("capabilities") or {}).get("operations")


def find_tool(card: dict, name: str) -> dict | None:
    """Return the MCP tool advertised under `name`, or None.

    `capabilities.tools` is advertisement-only (invocation stays MCP). Tolerates a missing/null
    `capabilities` or `tools` so legacy and no-tools cards return None rather than raising.
    """
    for entry in (card.get("capabilities") or {}).get("tools") or []:
        if entry.get("name") == name:
            return entry
    return None


def serves(card: dict, method: str) -> bool | None:
    """Whether a card serves the data-plane ``method`` (``data/get`` say): True or False by its declared
    ``capabilities.operations``, or None when it declares none, as an older card doesn't, so the caller decides as it
    did before cards declared them (a probe, say)."""
    declared = operations(card)
    return None if declared is None else method in declared


@dataclass(frozen=True)
class ChildEnv:
    """One child env a composed card nests under ``children_environments``: its ``name`` and ``url`` as its card gives
    them, and that ``card``, which says what it offers. A composer roots each child's ``url`` (and its endpoints) at
    the route it serves the child at, so two children sharing a name have distinct urls; ``url`` is None for a child
    whose card names none. ``environment_name`` is the name the composer states the child is registered as, None
    from a composer that states none."""

    name: str | None
    url: str | None
    card: dict = field(hash=False, repr=False)
    environment_name: str | None = None

    @property
    def known_as(self) -> str | None:
        """The name a lookup finds the child by: the ``environment_name`` its composer states, else its card's
        ``name``, which an env built on this SDK serves its environment name as."""
        return self.environment_name or self.name

    @property
    def extensions(self) -> list[dict]:
        """The extensions the child's card advertises (``capabilities.extensions``)."""
        return list((self.card.get("capabilities") or {}).get("extensions") or [])

    @property
    def operations(self) -> list[str] | None:
        """The data-plane methods the child's card declares (``operations``), or None when it declares none."""
        return operations(self.card)

    def find_extension(self, uri: str) -> dict | None:
        """The extension the child's card advertises under ``uri``, or None (``find_extension``)."""
        return find_extension(self.card, uri)

    def serves(self, method: str) -> bool | None:
        """Whether the child's card serves the data-plane ``method``, None when it declares no operations (``serves``)."""
        return serves(self.card, method)

    def base_url(self, address: str) -> str:
        """Where the child's data plane is, its ``url`` without the RPC path, resolved against ``address``, the composed
        card's: a path joins onto it, a full URL stands alone, and a child naming no url is at ``address`` itself."""
        url = (self.url or RPC_PATH).removesuffix(RPC_PATH)
        return url if "://" in url else f"{address.rstrip('/')}{url}"


def children(card: dict) -> list[ChildEnv]:
    """Each child env a composed card nests under ``children_environments``, in its order; none for a leaf card, or
    one whose ``children_environments`` is missing or null. An entry that isn't an object is skipped."""
    return [ChildEnv(name=child.get("name"), url=child.get("url"), card=child,
                     environment_name=child.get("environment_name"))
            for child in card.get("children_environments") or [] if isinstance(child, dict)]


def child_at(card: dict, url: str) -> ChildEnv | None:
    """The child env of a composed card at ``url``: the one whose ``url`` is ``url``, or whose data plane is there
    (``url`` without the RPC path, ``/svc/mcp-slack`` for ``/svc/mcp-slack/agentenv`` say), a trailing slash aside;
    None when no child is. A composer serves each child at its own route, so this is the lookup two children sharing a
    name can't confuse."""
    wanted = url.rstrip("/")
    for child in children(card):
        if child.url is not None and wanted in (child.url.rstrip("/"), child.url.removesuffix(RPC_PATH).rstrip("/")):
            return child
    return None


class AmbiguousChildError(LookupError):
    """More than one child env of a composed card has the name asked for, so the name can't say which is meant."""


def child_named(card: dict, name: str) -> ChildEnv | None:
    """The one child env of a composed card known as ``name`` (``ChildEnv.known_as``), or None when none is; raises
    ``AmbiguousChildError`` when several are, as a website and an MCP server sharing a name are, which ``child_at``
    tells apart by their urls."""
    found = [child for child in children(card) if child.known_as == name]
    if len(found) > 1:
        raise AmbiguousChildError(f"{len(found)} child envs are named {name!r} ({', '.join(str(c.url) for c in found)}); "
                                  "look one up by its url")
    return found[0] if found else None


def find_child(card: dict, name: str) -> dict | None:
    """Return the nested child EnvironmentCard named `name`, or None.

    A composed card (e.g. a gateway fronting one or more MCP servers) nests each backing
    environment's card under `children_environments`, with that child's endpoints already
    rewritten to be reachable from the composed card's base_url. Callers resolve a service by
    name here, then use the child card with `find_extension`/`invoke_extension`. Tolerates a
    missing/null `children_environments` so single/leaf cards return None rather than raising.
    Two children sharing `name` return the first; `child_named` refuses that, and `child_at`
    finds a child by its url, which tells them apart. A child is known by the `environment_name`
    its composer states, else by its card's `name`.
    """
    for child in card.get("children_environments") or []:
        if isinstance(child, dict) and (child.get("environment_name") or child.get("name")) == name:
            return child
    return None


async def get_interface_manifest(base_url: str, interface: str, endpoint: str = INTERFACE_MANIFEST_PATH, timeout: int = 30, verify: bool = True, *,
                                 headers: dict[str, str] | None = None):
    """Fetch one interface's manifest from a server's manifest index endpoint.

    ``endpoint`` is the index path — pass the one advertised on the card under
    ``GET_INTERFACES_EXTENSION_URI`` (already gateway-rewritten) or leave the
    default when talking to a server directly. Mechanical by design: raises
    ``httpx.HTTPStatusError`` on a non-2xx response and ``ValueError`` on a
    non-JSON body; treating a 404 as "server opted out" is caller policy.
    """
    url = f"{base_url.rstrip('/')}{endpoint}/{interface}"
    async with httpx.AsyncClient(verify=verify) as client:
        response = await client.get(url, timeout=timeout, headers=request_headers(url, headers))
        response.raise_for_status()
        return response.json()


async def invoke_extension(base_url: str, card: dict, uri: str, params: dict | None = None, timeout: int = 30, verify: bool = True, *, method: str | None = None,
                           headers: dict[str, str] | None = None):
    """Invoke a card extension via its advertised REST endpoint.

    Reads the endpoint and HTTP verb of the extension method named `method` from the card, so the
    card alone is enough to invoke; without `method`, the first method listed. Returns the parsed
    JSON result; a non-2xx response raises `ExtensionCallError`.
    """
    ext = find_extension(card, uri)
    if ext is None:
        raise ValueError(f"extension not advertised on card: {uri}")
    advertised = ext.get("params") or {}
    name = method if method is not None else next(iter(advertised.get("methods") or {}), None)
    op = find_extension_method(card, uri, name) if name is not None else {"endpoint": advertised.get("endpoint"), "method": "POST"}
    if op is None:
        offered = ", ".join(advertised.get("methods") or {}) or "none"
        raise ValueError(f"extension {uri} does not advertise method {method!r} (advertises: {offered})")
    if not op["endpoint"]:
        raise ValueError(f"extension {uri} has no endpoint in params")
    url = f"{base_url.rstrip('/')}{op['endpoint']}"
    sent = request_headers(url, headers)
    async with httpx.AsyncClient(verify=verify) as client:
        if op["method"] == "GET":
            response = await client.get(url, params=params or {}, timeout=timeout, headers=sent)
        else:
            response = await client.request(op["method"], url, json=params or {}, timeout=timeout, headers=sent)
        if response.status_code >= 400:
            raise ExtensionCallError(response)
        return response.json()


_KEEPALIVE_IDLE_SECONDS = 30
_KEEPALIVE_PROBE_INTERVAL_SECONDS = 10
_KEEPALIVE_PROBE_COUNT = 3


async def _keepalive(event: str, info: dict) -> None:
    """Best-effort TCP keepalive on each connection the RPC opens, a proxy's included, so a reply the env takes
    minutes to send isn't lost to an idle drop. A setting the socket refuses is skipped."""
    if event != "connection.connect_tcp.complete" or (sock := info["return_value"].get_extra_info("socket")) is None:
        return
    idle = getattr(socket, "TCP_KEEPIDLE", getattr(socket, "TCP_KEEPALIVE", None))
    tuning = ((idle, _KEEPALIVE_IDLE_SECONDS),
              (getattr(socket, "TCP_KEEPINTVL", None), _KEEPALIVE_PROBE_INTERVAL_SECONDS),
              (getattr(socket, "TCP_KEEPCNT", None), _KEEPALIVE_PROBE_COUNT))
    options = [(socket.SOL_SOCKET, socket.SO_KEEPALIVE, 1)]
    options += [(socket.IPPROTO_TCP, option, value) for option, value in tuning if option is not None]
    for level, option, value in options:
        with contextlib.suppress(OSError):
            sock.setsockopt(level, option, value)
