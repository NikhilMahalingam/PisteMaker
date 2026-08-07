"""Monte Carlo simulation for single-elimination fencing tournaments."""

from __future__ import annotations

from collections import Counter
import random
from typing import Iterable

from .ratings import RatingModel


def _simulate_once(
    entrants: list[str],
    model: RatingModel,
    generator: random.Random,
    shuffle: bool,
) -> str:
    bracket = entrants.copy()
    if shuffle:
        generator.shuffle(bracket)

    while len(bracket) > 1:
        next_round: list[str] = []
        for index in range(0, len(bracket), 2):
            if index + 1 == len(bracket):
                next_round.append(bracket[index])
                continue
            fencer_a = bracket[index]
            fencer_b = bracket[index + 1]
            winner = (
                fencer_a
                if generator.random() < model.predict(fencer_a, fencer_b)
                else fencer_b
            )
            next_round.append(winner)
        bracket = next_round
    return bracket[0]


def simulate_bracket(
    fencers: Iterable[str],
    model: RatingModel,
    iterations: int = 10_000,
    seed: int | None = None,
    shuffle: bool = False,
) -> dict[str, float]:
    """Estimate championship probabilities while leaving ratings unchanged."""

    entrants = list(fencers)
    if not entrants:
        raise ValueError("at least one fencer is required")
    if len(set(entrants)) != len(entrants):
        raise ValueError("fencer names must be unique")
    if iterations <= 0:
        raise ValueError("iterations must be positive")

    generator = random.Random(seed)
    champions = Counter(
        _simulate_once(entrants, model, generator, shuffle) for _ in range(iterations)
    )
    probabilities = {fencer: champions[fencer] / iterations for fencer in entrants}
    return dict(sorted(probabilities.items(), key=lambda item: (-item[1], item[0])))
