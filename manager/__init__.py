"""Public API for the PisteMaker forecasting engine."""

from .ratings import Elo, Glicko2, Glicko2Player, RatingModel
from .calibration import brier_score, log_loss, reliability_table
from .market import LMSRMarket, Trade
from .agent import KellyAgent, TradeDecision
from .simulate import simulate_bracket
from .backtest import BacktestResult, Bout, BoutResult, walk_forward_backtest
from .pairing import PairingOptimizer

__all__ = [
    "BacktestResult",
    "Bout",
    "BoutResult",
    "Elo",
    "Glicko2",
    "Glicko2Player",
    "KellyAgent",
    "LMSRMarket",
    "PairingOptimizer",
    "RatingModel",
    "Trade",
    "TradeDecision",
    "brier_score",
    "log_loss",
    "reliability_table",
    "simulate_bracket",
    "walk_forward_backtest",
]
