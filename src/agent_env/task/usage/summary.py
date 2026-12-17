"""A run's usage for people to read: its ledger (``ledger``) summed by role, then by model. An entry with per-model rows
(``models``) splits along them; one without counts under its own model. Usage the map couldn't price is unpriced, never
$0, and makes the cost a lower bound, as a partial or a still running entry does; a cost priced on an assumed rate
(``cost_assumed``) makes it an upper bound, a lower one, or both, as the guess ``errs`` (``Assumed.errs_of``).
``to_dict`` gives a summary as JSON, the one shape every reader takes, with the ``bound`` word the CLI prints."""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import asdict, dataclass, field, fields
from enum import StrEnum
from functools import reduce
from typing import TYPE_CHECKING, Any

from agent_env.config.model import ModelRole
from agent_env.config.model_pricing import Assumed, Errs
from agent_env.task_step.usage import EXECUTOR_ROLE

if TYPE_CHECKING:
    from agent_env.task_step.usage import ModelEntry, UsageEntry

# The order roles are shown in; any other comes after them.
_ROLES = (*(role.value for role in ModelRole), EXECUTOR_ROLE)


class Bound(StrEnum):
    """What a cost figure is: the whole cost, a lower bound (some usage unpriced, partial or still running, or priced on
    a rate that errs low), an upper bound (some cost priced on an assumed rate that errs high), an estimate (both), or
    nothing priced."""

    EXACT = "exact"
    AT_LEAST = "at_least"
    AT_MOST = "at_most"
    ESTIMATED = "estimated"
    UNPRICED = "unpriced"


@dataclass
class Share:
    """One role's usage on one model: its tokens, each None when nothing counted it, and the cost of the part that was
    priced, with ``unpriced`` when some part had no cost and ``unpriced_reasons`` the reasons its entries gave (an
    entry may give none), ``assumed`` when some part's cost was priced on an assumed rate that errs high,
    ``assumed_low`` on one that errs low, and ``cost_assumed`` the rates, and ``partial`` when its counts fall short (a
    partial or a still running entry). The fields after ``partial`` came later, so a caller passing the earlier ones
    by position keeps working."""

    role: str
    model: str | None
    input_tokens: int | None = None
    output_tokens: int | None = None
    cost_usd: float | None = None
    unpriced: bool = False
    assumed: bool = False
    partial: bool = False
    cache_read_tokens: int | None = None
    cache_write_tokens: int | None = None
    unpriced_reasons: set[str] = field(default_factory=set)
    cost_assumed: set[str] = field(default_factory=set)
    assumed_low: bool = False

    @property
    def lower_bound(self) -> bool:
        return self.unpriced or self.partial or self.assumed_low

    @property
    def upper_bound(self) -> bool:
        return self.assumed

    @property
    def bound(self) -> Bound:
        return _bound(self.cost_usd, self.lower_bound, self.upper_bound)

    def to_dict(self) -> dict[str, Any]:
        return {**asdict(self), "bound": self.bound.value, "unpriced_reasons": sorted(self.unpriced_reasons),
                "cost_assumed": sorted(self.cost_assumed)}

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> Share:
        """A share from its JSON, as a stored summary keeps it; ``bound`` is derived, so it isn't read."""
        names = {f.name for f in fields(cls)}
        share = cls(**{key: value for key, value in data.items() if key in names})
        share.unpriced_reasons, share.cost_assumed = set(share.unpriced_reasons), set(share.cost_assumed)
        return share

    def add(self, part: UsageEntry | ModelEntry, partial: bool) -> None:
        self.input_tokens = _plus(self.input_tokens, part.get("input_tokens"))
        self.output_tokens = _plus(self.output_tokens, part.get("output_tokens"))
        self.cache_read_tokens = _plus(self.cache_read_tokens, part.get("cache_read_tokens"))
        self.cache_write_tokens = _plus(self.cache_write_tokens, part.get("cache_write_tokens"))
        if (cost := part.get("cost_usd")) is None:
            self.unpriced = True
            if reason := part.get("unpriced_reason"):
                self.unpriced_reasons.add(reason)
        else:
            self.cost_usd = (self.cost_usd or 0.0) + cost
            values = part.get("cost_assumed") or ()
            ways = [Assumed.errs_of(value) for value in values]
            self.assumed = self.assumed or any(Errs.HIGH in way for way in ways)
            self.assumed_low = self.assumed_low or any(Errs.LOW in way for way in ways)
            self.cost_assumed.update(values)
        self.partial = self.partial or partial


@dataclass(frozen=True)
class UsageSummary:
    """A ledger summed: its shares in role order, how many attempts it holds, and where its costs came from
    (``cost_source``). Its cost and bounds are its shares'."""

    shares: tuple[Share, ...]
    attempts: int
    sources: tuple[str, ...]

    @property
    def cost_usd(self) -> float | None:
        """The cost of everything priced; None when nothing was."""
        priced = [share.cost_usd for share in self.shares if share.cost_usd is not None]
        return sum(priced) if priced else None

    @property
    def lower_bound(self) -> bool:
        return any(share.lower_bound for share in self.shares)

    @property
    def upper_bound(self) -> bool:
        return any(share.upper_bound for share in self.shares)

    @property
    def bound(self) -> Bound:
        return _bound(self.cost_usd, self.lower_bound, self.upper_bound)

    @property
    def input_tokens(self) -> int | None:
        return reduce(_plus, (share.input_tokens for share in self.shares), None)

    @property
    def output_tokens(self) -> int | None:
        return reduce(_plus, (share.output_tokens for share in self.shares), None)

    def to_dict(self, attempts: bool = True) -> dict[str, Any]:
        """The summary as JSON: its cost and bound, token counts, attempts (null with ``attempts=False``, for a total
        over several runs), sources and shares in role order. Every key is always there; a figure nothing gave is
        null, never 0."""
        return {"cost_usd": self.cost_usd, "bound": self.bound.value, "input_tokens": self.input_tokens,
                "output_tokens": self.output_tokens, "attempts": self.attempts if attempts else None,
                "sources": list(self.sources), "shares": [share.to_dict() for share in self.shares]}

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> UsageSummary:
        """A summary from its JSON; a total over several runs, whose ``attempts`` is null, counts one."""
        return cls(shares=tuple(Share.from_dict(share) for share in data["shares"]), attempts=data.get("attempts") or 1,
                   sources=tuple(data.get("sources") or ()))


def summarize(ledger: Iterable[UsageEntry]) -> UsageSummary | None:
    """``ledger``'s entries summed by role and model; None when it has none. A task instance's ``usage`` gives a run's;
    several runs' together give their total, whose ``attempts`` counts attempt numbers, not the runs' attempts."""
    entries = list(ledger)
    if not entries:
        return None
    shares: dict[tuple[str, str | None], Share] = {}
    sources: set[str] = set()
    for entry in entries:
        partial = bool(entry.get("partial") or entry.get("running"))
        for model, part in model_parts(entry):
            shares.setdefault((entry["role"], model), Share(entry["role"], model)).add(part, partial)
            if part.get("cost_usd") is not None and part.get("cost_source"):
                sources.add(part["cost_source"])
    ordered = sorted(shares.values(), key=lambda share: (_rank(share.role), share.role, share.model or ""))
    numbered = {entry.get("attempt") for entry in entries if entry.get("attempt") is not None}
    return UsageSummary(shares=tuple(ordered), attempts=len(numbered) or 1,
                        sources=tuple(sorted(sources)))


def model_parts(entry: UsageEntry) -> list[tuple[str | None, UsageEntry | ModelEntry]]:
    """An entry's usage by model: its per-model rows, each under its own model or the entry's, else the entry itself."""
    if rows := entry.get("models"):
        return [(row.get("model") or entry.get("model"), row) for row in rows]
    return [(entry.get("model"), entry)]


def _bound(cost_usd: float | None, lower: bool, upper: bool) -> Bound:
    if cost_usd is None:
        return Bound.UNPRICED
    if lower and upper:
        return Bound.ESTIMATED
    if lower:
        return Bound.AT_LEAST
    return Bound.AT_MOST if upper else Bound.EXACT


def _rank(role: str) -> int:
    return _ROLES.index(role) if role in _ROLES else len(_ROLES)


def _plus(total: int | None, value: int | None) -> int | None:
    return total if value is None else (total or 0) + value
