"""Probability-quality metrics for fencing forecasts."""

from __future__ import annotations

import math
from typing import Iterable

from .ratings import clamp


def _paired_values(
    probabilities: Iterable[float], outcomes: Iterable[bool | int | float]
) -> tuple[list[float], list[float]]:
    predicted = [float(value) for value in probabilities]
    observed = [float(value) for value in outcomes]
    if len(predicted) != len(observed):
        raise ValueError("probabilities and outcomes must have the same length")
    if not predicted:
        raise ValueError("at least one prediction is required")
    if any(not 0.0 <= value <= 1.0 for value in predicted):
        raise ValueError("probabilities must be between zero and one")
    if any(value not in (0.0, 1.0) for value in observed):
        raise ValueError("outcomes must be binary")
    return predicted, observed


def brier_score(
    probabilities: Iterable[float], outcomes: Iterable[bool | int | float]
) -> float:
    """Return the mean squared error of probabilistic predictions."""

    predicted, observed = _paired_values(probabilities, outcomes)
    return sum((probability - outcome) ** 2 for probability, outcome in zip(predicted, observed)) / len(predicted)


def log_loss(
    probabilities: Iterable[float],
    outcomes: Iterable[bool | int | float],
    eps: float = 1e-12,
) -> float:
    """Return binary cross-entropy, clipping only for numerical stability."""

    predicted, observed = _paired_values(probabilities, outcomes)
    losses = []
    for probability, outcome in zip(predicted, observed):
        probability = clamp(probability, eps)
        losses.append(
            -(outcome * math.log(probability) + (1.0 - outcome) * math.log(1.0 - probability))
        )
    return sum(losses) / len(losses)


def reliability_table(
    probabilities: Iterable[float],
    outcomes: Iterable[bool | int | float],
    bins: int = 10,
) -> list[dict[str, float | int | str]]:
    """Group forecasts into equally spaced bins for calibration analysis."""

    if bins <= 0:
        raise ValueError("bins must be positive")
    predicted, observed = _paired_values(probabilities, outcomes)
    grouped: list[list[tuple[float, float]]] = [[] for _ in range(bins)]

    for probability, outcome in zip(predicted, observed):
        index = min(int(probability * bins), bins - 1)
        grouped[index].append((probability, outcome))

    table: list[dict[str, float | int | str]] = []
    for index, values in enumerate(grouped):
        lower = index / bins
        upper = (index + 1) / bins
        count = len(values)
        table.append(
            {
                "bin": f"[{lower:.1f}, {upper:.1f}{']' if index == bins - 1 else ')'}",
                "lower": lower,
                "upper": upper,
                "count": count,
                "average_prediction": (
                    sum(value[0] for value in values) / count if count else 0.0
                ),
                "actual_rate": (
                    sum(value[1] for value in values) / count if count else 0.0
                ),
            }
        )
    return table
