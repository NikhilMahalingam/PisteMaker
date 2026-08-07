"""Trading decisions built from model/market probability disagreement."""

from __future__ import annotations

from dataclasses import dataclass

from .ratings import clamp


@dataclass(frozen=True)
class TradeDecision:
    side: str
    edge: float
    full_kelly_fraction: float
    bankroll_fraction: float
    budget: float


class KellyAgent:
    """A fractional-Kelly binary market agent with conservative caps."""

    def __init__(
        self,
        fractional_kelly: float = 0.25,
        max_bankroll_fraction: float = 0.05,
        min_edge: float = 0.03,
        minimum_budget: float = 0.01,
    ) -> None:
        if not 0.0 < fractional_kelly <= 1.0:
            raise ValueError("fractional_kelly must be in (0, 1]")
        if not 0.0 < max_bankroll_fraction <= 1.0:
            raise ValueError("max_bankroll_fraction must be in (0, 1]")
        if not 0.0 <= min_edge < 1.0:
            raise ValueError("min_edge must be in [0, 1)")
        self.fractional_kelly = float(fractional_kelly)
        self.max_bankroll_fraction = float(max_bankroll_fraction)
        self.min_edge = float(min_edge)
        self.minimum_budget = float(minimum_budget)

    def decide(
        self,
        model_probability: float,
        market_probability: float,
        bankroll: float,
    ) -> TradeDecision | None:
        if bankroll <= 0:
            return None

        model_probability = clamp(model_probability)
        market_probability = clamp(market_probability)
        signed_edge = model_probability - market_probability
        if abs(signed_edge) < self.min_edge:
            return None

        if signed_edge > 0:
            side = "yes"
            full_kelly = signed_edge / (1.0 - market_probability)
        else:
            side = "no"
            full_kelly = -signed_edge / market_probability

        bankroll_fraction = min(
            full_kelly * self.fractional_kelly, self.max_bankroll_fraction
        )
        budget = bankroll * bankroll_fraction
        if budget < self.minimum_budget:
            return None
        return TradeDecision(
            side=side,
            edge=abs(signed_edge),
            full_kelly_fraction=full_kelly,
            bankroll_fraction=bankroll_fraction,
            budget=budget,
        )
