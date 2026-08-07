"""Rating models used by PisteMaker.

Both implementations expose the same small predict/update interface so they can
be swapped into walk-forward evaluation without special-case code.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
import math


def clamp(probability: float, eps: float = 1e-9) -> float:
    """Keep a probability away from the singularities at zero and one."""

    return min(max(float(probability), eps), 1.0 - eps)


class RatingModel:
    """Protocol-like base class for sequential rating models."""

    def predict(self, a: str, b: str) -> float:
        raise NotImplementedError

    def update(self, a: str, b: str, a_won: bool) -> None:
        raise NotImplementedError

    def rating(self, fencer: str):
        raise NotImplementedError


class Elo(RatingModel):
    def __init__(
        self,
        initial_rating: float = 1500.0,
        k: float = 32.0,
        scale: float = 400.0,
    ) -> None:
        if k <= 0 or scale <= 0:
            raise ValueError("k and scale must be positive")

        self.initial_rating = float(initial_rating)
        self.k = float(k)
        self.scale = float(scale)
        self.ratings = defaultdict(lambda: self.initial_rating)

    def predict(self, a: str, b: str) -> float:
        rating_a = self.ratings[a]
        rating_b = self.ratings[b]
        probability = 1.0 / (1.0 + 10.0 ** ((rating_b - rating_a) / self.scale))
        return clamp(probability)

    def update(self, a: str, b: str, a_won: bool) -> None:
        probability = self.predict(a, b)
        score_a = 1.0 if a_won else 0.0
        change = self.k * (score_a - probability)
        self.ratings[a] += change
        self.ratings[b] -= change

    def rating(self, fencer: str) -> float:
        return self.ratings[fencer]


@dataclass
class Glicko2Player:
    rating: float = 1500.0
    rd: float = 350.0
    volatility: float = 0.06


class Glicko2(RatingModel):
    """A sequential implementation of the published Glicko-2 system.

    One fencing bout is treated as one rating period. Both competitors are
    updated from the same pre-bout state, which avoids an order advantage.
    """

    _SCALE = 173.7178

    def __init__(
        self,
        initial_rating: float = 1500.0,
        initial_rd: float = 350.0,
        initial_volatility: float = 0.06,
        tau: float = 0.5,
        convergence_tolerance: float = 1e-6,
    ) -> None:
        if initial_rd <= 0 or initial_volatility <= 0 or tau <= 0:
            raise ValueError("initial_rd, initial_volatility, and tau must be positive")

        self.initial_rating = float(initial_rating)
        self.initial_rd = float(initial_rd)
        self.initial_volatility = float(initial_volatility)
        self.tau = float(tau)
        self.convergence_tolerance = float(convergence_tolerance)
        self.players: dict[str, Glicko2Player] = {}

    def get(self, fencer: str) -> Glicko2Player:
        if fencer not in self.players:
            self.players[fencer] = Glicko2Player(
                rating=self.initial_rating,
                rd=self.initial_rd,
                volatility=self.initial_volatility,
            )
        return self.players[fencer]

    @classmethod
    def _to_glicko2_scale(cls, rating: float, rd: float) -> tuple[float, float]:
        return (rating - 1500.0) / cls._SCALE, rd / cls._SCALE

    @staticmethod
    def _g(phi: float) -> float:
        return 1.0 / math.sqrt(1.0 + 3.0 * phi * phi / (math.pi * math.pi))

    @classmethod
    def _expected_score(cls, mu: float, opponent_mu: float, opponent_phi: float) -> float:
        exponent = -cls._g(opponent_phi) * (mu - opponent_mu)
        if exponent >= 0:
            exp_negative = math.exp(-exponent)
            return exp_negative / (1.0 + exp_negative)
        exp_positive = math.exp(exponent)
        return 1.0 / (1.0 + exp_positive)

    def predict(self, a: str, b: str) -> float:
        player_a = self.get(a)
        player_b = self.get(b)
        mu_a, _ = self._to_glicko2_scale(player_a.rating, player_a.rd)
        mu_b, phi_b = self._to_glicko2_scale(player_b.rating, player_b.rd)
        return clamp(self._expected_score(mu_a, mu_b, phi_b))

    def _new_volatility(
        self,
        phi: float,
        volatility: float,
        variance: float,
        delta: float,
    ) -> float:
        alpha = math.log(volatility * volatility)
        delta_squared = delta * delta
        phi_squared = phi * phi

        def objective(x: float) -> float:
            exp_x = math.exp(x)
            numerator = exp_x * (delta_squared - phi_squared - variance - exp_x)
            denominator = 2.0 * (phi_squared + variance + exp_x) ** 2
            return numerator / denominator - (x - alpha) / (self.tau * self.tau)

        a = alpha
        if delta_squared > phi_squared + variance:
            b = math.log(delta_squared - phi_squared - variance)
        else:
            multiplier = 1
            b = alpha - multiplier * self.tau
            while objective(b) < 0.0:
                multiplier += 1
                b = alpha - multiplier * self.tau

        f_a = objective(a)
        f_b = objective(b)
        while abs(b - a) > self.convergence_tolerance:
            denominator = f_b - f_a
            if abs(denominator) < 1e-15:
                break
            c = a + (a - b) * f_a / denominator
            f_c = objective(c)
            if f_c * f_b <= 0.0:
                a, f_a = b, f_b
            else:
                f_a /= 2.0
            b, f_b = c, f_c

        return math.exp(a / 2.0)

    def _updated_player(
        self,
        player: Glicko2Player,
        opponent: Glicko2Player,
        score: float,
    ) -> Glicko2Player:
        mu, phi = self._to_glicko2_scale(player.rating, player.rd)
        opponent_mu, opponent_phi = self._to_glicko2_scale(
            opponent.rating, opponent.rd
        )
        g_value = self._g(opponent_phi)
        expected = self._expected_score(mu, opponent_mu, opponent_phi)
        variance = 1.0 / (g_value * g_value * expected * (1.0 - expected))
        delta = variance * g_value * (score - expected)
        volatility = self._new_volatility(phi, player.volatility, variance, delta)

        pre_rating_phi = math.sqrt(phi * phi + volatility * volatility)
        new_phi = 1.0 / math.sqrt(1.0 / (pre_rating_phi * pre_rating_phi) + 1.0 / variance)
        new_mu = mu + new_phi * new_phi * g_value * (score - expected)

        return Glicko2Player(
            rating=1500.0 + self._SCALE * new_mu,
            rd=self._SCALE * new_phi,
            volatility=volatility,
        )

    def update(self, a: str, b: str, a_won: bool) -> None:
        player_a = self.get(a)
        player_b = self.get(b)
        # Snapshot both records so the second update cannot see the first one.
        old_a = Glicko2Player(player_a.rating, player_a.rd, player_a.volatility)
        old_b = Glicko2Player(player_b.rating, player_b.rd, player_b.volatility)
        score_a = 1.0 if a_won else 0.0

        self.players[a] = self._updated_player(old_a, old_b, score_a)
        self.players[b] = self._updated_player(old_b, old_a, 1.0 - score_a)

    def rating(self, fencer: str) -> Glicko2Player:
        return self.get(fencer)
