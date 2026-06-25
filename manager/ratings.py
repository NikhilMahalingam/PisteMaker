from dataclasses import dataclass
from collections import defaultdict
import math
import numpy as np


def clamp(p, eps=1e-9):
    return min(max(float(p), eps), 1.0 - eps)


class RatingModel:
    def predict(self, a: str, b: str) -> float:
        raise NotImplementedError

    def update(self, a: str, b: str, a_won: bool) -> None:
        raise NotImplementedError

    def rating(self, fencer: str):
        raise NotImplementedError


class Elo(RatingModel):
    def __init__(self, initial_rating=1500.0, k=32.0, scale=400.0):
        self.initial_rating = initial_rating
        self.k = k
        self.scale = scale
        self.ratings = defaultdict(lambda: initial_rating)

    def predict(self, a: str, b: str) -> float:
        ra = self.ratings[a]
        rb = self.ratings[b]
        p = 1.0 / (1.0 + 10.0 ** ((rb - ra) / self.scale))
        return clamp(p)

    def update(self, a: str, b: str, a_won: bool) -> None:
        p = self.predict(a, b)
        y = 1.0 if a_won else 0.0

        self.ratings[a] += self.k * (y - p)
        self.ratings[b] += self.k * ((1.0 - y) - (1.0 - p))

    def rating(self, fencer: str) -> float:
        return self.ratings[fencer]


@dataclass
class Glicko2Player:
    rating: float = 1500.0
    rd: float = 350.0
    volatility: float = 0.06


class Glicko2(RatingModel):
    """
    Boilerplate for Glicko-2.

    You should implement the full Glicko-2 update math here.

    Useful concepts:
    - rating: point estimate of skill
    - rd: rating deviation / uncertainty
    - volatility: how unstable a fencer's performance is
    """

    def __init__(
        self,
        initial_rating=1500.0,
        initial_rd=350.0,
        initial_volatility=0.06,
        tau=0.5,
    ):
        self.initial_rating = initial_rating
        self.initial_rd = initial_rd
        self.initial_volatility = initial_volatility
        self.tau = tau
        self.players = {}

    def get(self, fencer: str) -> Glicko2Player:
        if fencer not in self.players:
            self.players[fencer] = Glicko2Player(
                rating=self.initial_rating,
                rd=self.initial_rd,
                volatility=self.initial_volatility,
            )
        return self.players[fencer]

    def _g(self, rd: float) -> float:
        raise NotImplementedError("Implement Glicko-2 g(phi).")

    def _expected_score(self, rating_a: float, rating_b: float, rd_b: float) -> float:
        raise NotImplementedError("Implement Glicko-2 expected score.")

    def predict(self, a: str, b: str) -> float:
        pa = self.get(a)
        pb = self.get(b)

        # Simple temporary placeholder.
        # Replace with true Glicko-2 expected score.
        p = 1.0 / (1.0 + 10.0 ** ((pb.rating - pa.rating) / 400.0))
        return clamp(p)

    def update(self, a: str, b: str, a_won: bool) -> None:
        """
        Implement the Glicko-2 update.

        For each match:
        1. Convert ratings and RDs to Glicko-2 scale.
        2. Compute expected score.
        3. Compute estimated variance.
        4. Compute rating improvement delta.
        5. Update volatility.
        6. Update RD.
        7. Update rating.
        8. Convert back to ordinary rating scale.
        """
        raise NotImplementedError("Implement full Glicko-2 update.")

    def rating(self, fencer: str) -> Glicko2Player:
        return self.get(fencer)