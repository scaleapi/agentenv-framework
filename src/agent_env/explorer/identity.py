"""Who calls the explorer. A resolver turns each request into an ``Identity``, or None for a caller it can't name, which
the routes that need one answer 401. ``[explorer.identity]`` names the resolver as ``[runner]`` names a runner
(``impl = "module:Class"``, its ``config`` table handed to ``from_config``); without one, every caller is one local
person, whom ``[explorer.identity.config]`` may name. A route takes its caller from the resolver alone (``caller``),
never from a field of the request it serves."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from enum import StrEnum
from typing import TYPE_CHECKING, Optional, Self

from fastapi import HTTPException, Request

from agent_env.config import ConfigError, loader as config_loader, runtime

if TYPE_CHECKING:
    from agent_env.config.runtime import Config

LOCAL_RESOLVER = "agent_env.explorer.identity:LocalIdentityResolver"


class IdentityKind(StrEnum):
    PERSON = "person"
    SERVICE = "service"


@dataclass(frozen=True)
class Identity:
    """A caller: its ``id``, the ``tenant`` it belongs to, the ``groups`` it is a member of and its ``kind``."""

    id: str
    tenant: str
    groups: tuple[str, ...] = ()
    kind: IdentityKind = IdentityKind.PERSON

    def to_dict(self) -> dict:
        return {"id": self.id, "tenant": self.tenant, "groups": list(self.groups), "kind": str(self.kind)}


class IdentityResolver(ABC):
    """Names the caller of a request, as a deployment authenticates it."""

    @classmethod
    def from_config(cls, **config) -> Self:
        """Construct from the resolved ``[explorer.identity.config]`` table."""
        return cls(**config)

    @abstractmethod
    async def resolve(self, request: Request) -> Optional[Identity]:
        """The identity making ``request``; None when it presents none this resolver accepts."""


class LocalIdentityResolver(IdentityResolver):
    """Every caller is one person: the loopback explorer has one user, the one who runs it."""

    def __init__(self, id: str = "local", tenant: str = "local", groups: tuple[str, ...] | list[str] = ()) -> None:
        self.identity = Identity(id=id, tenant=tenant, groups=tuple(groups), kind=IdentityKind.PERSON)

    async def resolve(self, request: Request) -> Optional[Identity]:
        return self.identity


def load_identity_resolver(*, source: Config | None = None) -> IdentityResolver:
    """The resolver ``[explorer.identity]`` names, the local person when it names none."""
    config = source or runtime.get_config()
    section = {"impl": LOCAL_RESOLVER, **config.section("explorer", "identity")}
    if not isinstance(section.get("config", {}), dict):
        raise ConfigError(f"[explorer.identity] config must be a table, got {type(section['config']).__name__}")
    return config_loader.build_store(section, IdentityResolver,
                                     secret_resolver=lambda name: config.get_secret_store().get(name))


async def caller(request: Request) -> Identity:
    """The route dependency for a caller: the app's resolver's answer, or 401."""
    identity = await request.app.state.identity_resolver.resolve(request)
    if identity is None:
        raise HTTPException(status_code=401, detail="no identity: this request names no caller the explorer accepts")
    return identity
