from __future__ import annotations

import math
import unittest

from manager.agent import KellyAgent
from manager.backtest import Bout, walk_forward_backtest
from manager.calibration import brier_score, log_loss, reliability_table
from manager.market import LMSRMarket
from manager.pairing import (
    DirectedGraph,
    PairingOptimizer,
    bellman_ford,
    dijkstra,
    johnson_all_pairs_shortest_paths,
)
from manager.ratings import Elo, Glicko2, RatingModel
from manager.simulate import simulate_bracket


class CalibrationTests(unittest.TestCase):
    def test_metrics_and_reliability(self) -> None:
        probabilities = [0.1, 0.4, 0.8, 0.9]
        outcomes = [0, 0, 1, 1]
        self.assertAlmostEqual(brier_score(probabilities, outcomes), 0.055)
        self.assertLess(log_loss(probabilities, outcomes), 0.3)
        table = reliability_table(probabilities, outcomes, bins=5)
        self.assertEqual(sum(row["count"] for row in table), 4)

    def test_metrics_reject_misaligned_inputs(self) -> None:
        with self.assertRaises(ValueError):
            brier_score([0.5], [0, 1])


class RatingTests(unittest.TestCase):
    def test_elo_updates_are_zero_sum(self) -> None:
        model = Elo()
        model.update("A", "B", True)
        self.assertGreater(model.rating("A"), 1500)
        self.assertLess(model.rating("B"), 1500)
        self.assertAlmostEqual(model.rating("A") + model.rating("B"), 3000)

    def test_glicko_updates_both_players_from_pre_bout_state(self) -> None:
        model = Glicko2()
        self.assertAlmostEqual(model.predict("A", "B"), 0.5)
        model.update("A", "B", True)
        player_a = model.rating("A")
        player_b = model.rating("B")
        self.assertGreater(player_a.rating, 1500)
        self.assertLess(player_b.rating, 1500)
        self.assertAlmostEqual(player_a.rating + player_b.rating, 3000, places=6)
        self.assertLess(player_a.rd, 350)
        self.assertAlmostEqual(player_a.rd, player_b.rd, places=6)


class MarketTests(unittest.TestCase):
    def test_market_prices_and_budget_trade(self) -> None:
        market = LMSRMarket.from_probability(0.7, liquidity=40)
        self.assertAlmostEqual(sum(market.prices()), 1.0)
        self.assertAlmostEqual(market.price_yes(), 0.7, places=8)
        trade = market.buy_for_budget("yes", 10)
        self.assertAlmostEqual(trade.cost, 10, places=7)
        self.assertGreater(trade.price_after, trade.price_before)
        self.assertAlmostEqual(market.settle(trade, True), trade.shares - trade.cost)

    def test_market_can_quote_shares_to_a_target_price(self) -> None:
        market = LMSRMarket.from_probability(0.4, liquidity=25)
        shares = market.shares_to_price("yes", 0.65)
        market.buy("yes", shares)
        self.assertAlmostEqual(market.price_yes(), 0.65, places=8)

    def test_agent_chooses_both_sides(self) -> None:
        agent = KellyAgent(min_edge=0.01)
        self.assertEqual(agent.decide(0.7, 0.5, 1000).side, "yes")
        self.assertEqual(agent.decide(0.3, 0.5, 1000).side, "no")
        self.assertIsNone(agent.decide(0.505, 0.5, 1000))


class BacktestTests(unittest.TestCase):
    def test_walk_forward_prediction_happens_before_update(self) -> None:
        model = Elo(k=40)
        bouts = [
            Bout("A", "B", True, 0.4),
            Bout("A", "B", True, 0.4),
        ]
        result = walk_forward_backtest(bouts, model=model)
        self.assertAlmostEqual(result.bouts[0].model_probability, 0.5)
        self.assertGreater(result.bouts[1].model_probability, 0.5)
        self.assertEqual(result.num_trades, 2)
        self.assertEqual(len(result.calibration), 10)

    def test_sequence_records_are_supported(self) -> None:
        result = walk_forward_backtest([("A", "B", True), ("B", "A", False, 0.6)])
        self.assertEqual(len(result.bouts), 2)
        self.assertIsNone(result.bouts[0].bout.bout_id)


class FixedModel(RatingModel):
    def predict(self, a: str, b: str) -> float:
        return 0.95 if a == "Favorite" else 0.05

    def update(self, a: str, b: str, a_won: bool) -> None:
        return None

    def rating(self, fencer: str) -> float:
        return 0.0


class SimulationTests(unittest.TestCase):
    def test_simulation_probabilities_sum_to_one(self) -> None:
        odds = simulate_bracket(
            ["Favorite", "B", "C", "D"], FixedModel(), iterations=2000, seed=3
        )
        self.assertAlmostEqual(sum(odds.values()), 1.0)
        self.assertGreater(odds["Favorite"], 0.8)


class PairingTests(unittest.TestCase):
    def test_shortest_path_algorithms(self) -> None:
        graph = DirectedGraph()
        graph.add_edge("A", "B", 2)
        graph.add_edge("A", "C", 5)
        graph.add_edge("B", "C", 1)
        distances, _ = dijkstra(graph, "A")
        self.assertEqual(distances["C"], 3)

        negative = DirectedGraph()
        negative.add_edge("A", "B", 2)
        negative.add_edge("B", "C", -1)
        negative.add_edge("A", "C", 5)
        distances, _ = bellman_ford(negative, "A")
        self.assertEqual(distances["C"], 1)
        all_distances = johnson_all_pairs_shortest_paths(negative)
        self.assertAlmostEqual(all_distances["A"]["C"], 1)
        self.assertTrue(math.isinf(all_distances["C"]["A"]))

    def test_pairing_optimizer_avoids_an_expensive_rematch(self) -> None:
        fencers = ["A", "B", "C", "D"]
        ratings = {"A": 1500, "B": 1501, "C": 1600, "D": 1601}
        rematches = {frozenset(("A", "B")), frozenset(("C", "D"))}
        optimizer = PairingOptimizer(rematch_penalty=1000)
        pairs = optimizer.optimize_pairings(fencers, ratings, rematches)
        self.assertNotIn(frozenset(("A", "B")), {frozenset(pair) for pair in pairs})
        self.assertEqual({name for pair in pairs for name in pair}, set(fencers))


if __name__ == "__main__":
    unittest.main()
