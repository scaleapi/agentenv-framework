"""A price source for tests, built from ``[model_prices]`` as any is: the models and rates its config lists, each with its
service tiers' rates under ``service_tiers``, named ``source``; with ``fail``, every lookup raises, as a source whose
copy can't be read would. Changing ``models`` is the source refreshing, which its ``pinned`` copies don't see."""

from __future__ import annotations

from typing import Any, Optional

from agent_env.config.model_pricing import Listed, ModelPrice, PriceSource


def _rates(given: dict[str, Any]) -> ModelPrice:
    tiers = {name: _rates(rates) for name, rates in (given.get("service_tiers") or {}).items()}
    return ModelPrice(**{key: value for key, value in given.items() if key != "service_tiers"}, service_tiers=tiers)


class StubPrices(PriceSource):
    def __init__(self, models: dict[str, dict[str, Any]], source: str = "stub@1", fail: bool = False) -> None:
        self.models = {name: _rates(rates) for name, rates in models.items()}
        self.source = source
        self.fail = fail
        self.asked: list[str] = []

    def listed(self, model: str) -> Optional[Listed]:
        self.asked.append(model)
        if self.fail:
            raise RuntimeError("the stub's copy can't be read")
        rates = self.models.get(model)
        return Listed(rates, self.source) if rates is not None else None

    def pinned(self) -> StubPrices:
        copy = StubPrices({}, self.source, self.fail)
        copy.models, copy.asked = dict(self.models), self.asked
        return copy
