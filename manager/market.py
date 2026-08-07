"""A two-outcome logarithmic market scoring rule (LMSR) market."""

from __future__ import annotations

from dataclasses import dataclass
import math

from .ratings import clamp


@dataclass(frozen=True)
class Trade:
    side: str
    shares: float
    cost: float
    price_before: float
    price_after: float


class LMSRMarket:
    """Binary LMSR automated market maker.

    ``liquidity`` controls price impact: larger values make the market deeper.
    Shares and prices are dimensionless, while trade cost is in bankroll units.
    """

    def __init__(
        self,
        liquidity: float = 50.0,
        yes_shares: float = 0.0,
        no_shares: float = 0.0,
    ) -> None:
        if liquidity <= 0:
            raise ValueError("liquidity must be positive")
        self.liquidity = float(liquidity)
        self.yes_shares = float(yes_shares)
        self.no_shares = float(no_shares)

    @classmethod
    def from_probability(
        cls, probability_yes: float, liquidity: float = 50.0
    ) -> "LMSRMarket":
        probability_yes = clamp(probability_yes)
        log_odds = math.log(probability_yes / (1.0 - probability_yes))
        return cls(liquidity=liquidity, yes_shares=liquidity * log_odds)

    @staticmethod
    def _logsumexp(a: float, b: float) -> float:
        maximum = max(a, b)
        return maximum + math.log(math.exp(a - maximum) + math.exp(b - maximum))

    def cost(self, yes_shares: float | None = None, no_shares: float | None = None) -> float:
        yes = self.yes_shares if yes_shares is None else float(yes_shares)
        no = self.no_shares if no_shares is None else float(no_shares)
        return self.liquidity * self._logsumexp(
            yes / self.liquidity, no / self.liquidity
        )

    def price_yes(self) -> float:
        difference = (self.no_shares - self.yes_shares) / self.liquidity
        if difference >= 0:
            exp_negative = math.exp(-difference)
            return exp_negative / (1.0 + exp_negative)
        exp_positive = math.exp(difference)
        return 1.0 / (1.0 + exp_positive)

    def price_no(self) -> float:
        return 1.0 - self.price_yes()

    def prices(self) -> tuple[float, float]:
        yes = self.price_yes()
        return yes, 1.0 - yes

    def quote(self, side: str, shares: float) -> float:
        side = side.lower()
        if side not in {"yes", "no"}:
            raise ValueError("side must be 'yes' or 'no'")
        if shares < 0:
            raise ValueError("shares must be non-negative")

        before = self.cost()
        yes = self.yes_shares + shares if side == "yes" else self.yes_shares
        no = self.no_shares + shares if side == "no" else self.no_shares
        return self.cost(yes, no) - before

    def shares_to_price(self, side: str, target_price: float) -> float:
        """Return shares needed to move one side to a higher target price."""

        side = side.lower()
        if side not in {"yes", "no"}:
            raise ValueError("side must be 'yes' or 'no'")
        target_price = clamp(target_price)
        current_price = self.price_yes() if side == "yes" else self.price_no()
        if target_price <= current_price:
            return 0.0

        current_log_odds = math.log(current_price / (1.0 - current_price))
        target_log_odds = math.log(target_price / (1.0 - target_price))
        return self.liquidity * (target_log_odds - current_log_odds)

    def buy(self, side: str, shares: float) -> Trade:
        side = side.lower()
        price_before = self.price_yes() if side == "yes" else self.price_no()
        cost = self.quote(side, shares)
        if side == "yes":
            self.yes_shares += shares
            price_after = self.price_yes()
        else:
            self.no_shares += shares
            price_after = self.price_no()
        return Trade(side, shares, cost, price_before, price_after)

    def buy_for_budget(self, side: str, budget: float) -> Trade:
        """Buy the maximum shares whose LMSR cost equals ``budget``."""

        if budget <= 0:
            raise ValueError("budget must be positive")
        low = 0.0
        high = max(float(budget), self.liquidity)
        while self.quote(side, high) < budget:
            high *= 2.0
        for _ in range(80):
            midpoint = (low + high) / 2.0
            if self.quote(side, midpoint) < budget:
                low = midpoint
            else:
                high = midpoint
        return self.buy(side, (low + high) / 2.0)

    @staticmethod
    def settle(trade: Trade, yes_won: bool) -> float:
        winning_side = "yes" if yes_won else "no"
        payout = trade.shares if trade.side == winning_side else 0.0
        return payout - trade.cost
