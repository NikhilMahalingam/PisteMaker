"""Walk-forward evaluation and prediction-market backtesting."""

from __future__ import annotations

from dataclasses import dataclass
import math
import statistics
from typing import Iterable, Mapping, Sequence

from .agent import KellyAgent
from .calibration import brier_score, log_loss, reliability_table
from .market import LMSRMarket
from .ratings import Elo, RatingModel, clamp


@dataclass(frozen=True)
class Bout:
    fencer_a: str
    fencer_b: str
    a_won: bool
    market_probability: float = 0.5
    bout_id: str | None = None

    def __post_init__(self) -> None:
        if self.fencer_a == self.fencer_b:
            raise ValueError("a fencer cannot fence themselves")
        if not 0.0 <= self.market_probability <= 1.0:
            raise ValueError("market_probability must be between zero and one")


@dataclass(frozen=True)
class BoutResult:
    index: int
    bout: Bout
    model_probability: float
    side: str | None
    budget: float
    shares: float
    profit: float
    bankroll: float


@dataclass(frozen=True)
class BacktestResult:
    starting_bankroll: float
    ending_bankroll: float
    total_return: float
    sharpe_per_match: float
    max_drawdown: float
    num_trades: int
    brier: float
    log_loss: float
    calibration: list[dict[str, float | int | str]]
    bouts: list[BoutResult]

    def summary(self) -> dict[str, float | int]:
        return {
            "starting_bankroll": self.starting_bankroll,
            "ending_bankroll": self.ending_bankroll,
            "total_return": self.total_return,
            "sharpe_per_match": self.sharpe_per_match,
            "max_drawdown": self.max_drawdown,
            "num_trades": self.num_trades,
            "brier": self.brier,
            "log_loss": self.log_loss,
            "num_bouts": len(self.bouts),
        }


def _coerce_bout(record: Bout | Mapping[str, object] | Sequence[object]) -> Bout:
    if isinstance(record, Bout):
        return record
    if isinstance(record, Mapping):
        return Bout(
            fencer_a=str(record["fencer_a"]),
            fencer_b=str(record["fencer_b"]),
            a_won=bool(record["a_won"]),
            market_probability=float(record.get("market_probability", 0.5)),
            bout_id=(str(record["bout_id"]) if record.get("bout_id") is not None else None),
        )
    if len(record) not in {3, 4, 5}:
        raise ValueError("bout sequences need 3 to 5 values")
    values = list(record)
    if len(values) == 3:
        values.append(0.5)
    if len(values) == 4:
        values.append(None)
    return Bout(
        fencer_a=str(values[0]),
        fencer_b=str(values[1]),
        a_won=bool(values[2]),
        market_probability=float(values[3]),
        bout_id=str(values[4]) if values[4] is not None else None,
    )


def _max_drawdown(equity: list[float]) -> float:
    peak = equity[0]
    drawdown = 0.0
    for value in equity:
        peak = max(peak, value)
        if peak > 0:
            drawdown = min(drawdown, (value - peak) / peak)
    return drawdown


def walk_forward_backtest(
    matches: Iterable[Bout | Mapping[str, object] | Sequence[object]],
    model: RatingModel | None = None,
    agent: KellyAgent | None = None,
    starting_bankroll: float = 1000.0,
    market_liquidity: float = 50.0,
    calibration_bins: int = 10,
) -> BacktestResult:
    """Predict, trade, settle, then update the model for each historical bout.

    The ordering is deliberate: the current result is never available to the
    rating model until after its forecast has been recorded.
    """

    bouts = [_coerce_bout(match) for match in matches]
    if not bouts:
        raise ValueError("at least one bout is required")
    if starting_bankroll <= 0:
        raise ValueError("starting_bankroll must be positive")

    model = model or Elo()
    agent = agent or KellyAgent()
    bankroll = float(starting_bankroll)
    equity = [bankroll]
    returns: list[float] = []
    probabilities: list[float] = []
    outcomes: list[float] = []
    results: list[BoutResult] = []

    for index, bout in enumerate(bouts):
        probability = clamp(model.predict(bout.fencer_a, bout.fencer_b))
        probabilities.append(probability)
        outcomes.append(1.0 if bout.a_won else 0.0)
        before = bankroll
        side: str | None = None
        budget = shares = profit = 0.0

        decision = agent.decide(probability, bout.market_probability, bankroll)
        if decision is not None:
            market = LMSRMarket.from_probability(
                bout.market_probability, liquidity=market_liquidity
            )
            fair_side_probability = (
                probability if decision.side == "yes" else 1.0 - probability
            )
            # A fixed-odds Kelly stake can be too large for an LMSR curve. Never
            # push the marginal market price beyond the model's fair value.
            fair_value_shares = market.shares_to_price(
                decision.side, fair_side_probability
            )
            fair_value_budget = market.quote(decision.side, fair_value_shares)
            trade_budget = min(decision.budget, fair_value_budget)
            if trade_budget >= agent.minimum_budget:
                trade = market.buy_for_budget(decision.side, trade_budget)
                side = trade.side
                budget = trade.cost
                shares = trade.shares
                profit = market.settle(trade, bout.a_won)
                bankroll += profit

        period_return = (bankroll - before) / before
        returns.append(period_return)
        equity.append(bankroll)
        results.append(
            BoutResult(
                index=index,
                bout=bout,
                model_probability=probability,
                side=side,
                budget=budget,
                shares=shares,
                profit=profit,
                bankroll=bankroll,
            )
        )
        model.update(bout.fencer_a, bout.fencer_b, bout.a_won)

    mean_return = statistics.fmean(returns)
    volatility = statistics.pstdev(returns) if len(returns) > 1 else 0.0
    sharpe = mean_return / volatility if volatility > 0 else 0.0
    return BacktestResult(
        starting_bankroll=float(starting_bankroll),
        ending_bankroll=bankroll,
        total_return=bankroll / starting_bankroll - 1.0,
        sharpe_per_match=sharpe if math.isfinite(sharpe) else 0.0,
        max_drawdown=_max_drawdown(equity),
        num_trades=sum(result.side is not None for result in results),
        brier=brier_score(probabilities, outcomes),
        log_loss=log_loss(probabilities, outcomes),
        calibration=reliability_table(probabilities, outcomes, bins=calibration_bins),
        bouts=results,
    )
