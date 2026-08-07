"""Run a deterministic, end-to-end PisteMaker demonstration."""

from __future__ import annotations

import random

from manager import (
    Bout,
    Glicko2,
    KellyAgent,
    PairingOptimizer,
    simulate_bracket,
    walk_forward_backtest,
)


def win_probability(rating_a: float, rating_b: float) -> float:
    return 1.0 / (1.0 + 10.0 ** ((rating_b - rating_a) / 400.0))


def synthetic_bouts(count: int = 400, seed: int = 7) -> tuple[list[Bout], dict[str, float]]:
    generator = random.Random(seed)
    fencers = [f"Fencer_{index}" for index in range(1, 13)]
    true_ratings = {
        fencer: 1350.0 + index * 35.0 + generator.gauss(0.0, 30.0)
        for index, fencer in enumerate(fencers)
    }
    bouts: list[Bout] = []
    for index in range(count):
        fencer_a, fencer_b = generator.sample(fencers, 2)
        true_probability = win_probability(
            true_ratings[fencer_a], true_ratings[fencer_b]
        )
        # The synthetic market is informative but conservative and noisy, so a
        # well-trained rating model has genuine (but far from guaranteed) edges.
        market_probability = min(
            max(
                0.5 + 0.5 * (true_probability - 0.5) + generator.gauss(0.0, 0.10),
                0.05,
            ),
            0.95,
        )
        bouts.append(
            Bout(
                fencer_a=fencer_a,
                fencer_b=fencer_b,
                a_won=generator.random() < true_probability,
                market_probability=market_probability,
                bout_id=f"B{index + 1:04d}",
            )
        )
    return bouts, true_ratings


def print_calibration(rows: list[dict[str, float | int | str]]) -> None:
    print("bin          count   avg_pred   actual")
    for row in rows:
        if not row["count"]:
            continue
        print(
            f"{row['bin']:<12} {row['count']:>5}   "
            f"{row['average_prediction']:>8.3f}   {row['actual_rate']:>6.3f}"
        )


def main() -> None:
    bouts, _ = synthetic_bouts()
    model = Glicko2()
    result = walk_forward_backtest(
        bouts,
        model=model,
        agent=KellyAgent(fractional_kelly=0.2, max_bankroll_fraction=0.04),
    )

    print("PisteMaker — synthetic walk-forward demo")
    print("=" * 42)
    print("\nPrediction quality")
    print(f"Bouts:     {len(result.bouts)}")
    print(f"Brier:     {result.brier:.4f}")
    print(f"Log loss:  {result.log_loss:.4f}")
    print("\nReliability")
    print_calibration(result.calibration)

    print("\nMarket backtest")
    print(f"Starting bankroll: ${result.starting_bankroll:,.2f}")
    print(f"Ending bankroll:   ${result.ending_bankroll:,.2f}")
    print(f"Total return:      {result.total_return:>8.2%}")
    print(f"Sharpe per match:  {result.sharpe_per_match:>8.3f}")
    print(f"Maximum drawdown:  {result.max_drawdown:>8.2%}")
    print(f"Trades:            {result.num_trades:>8}")

    ranked = sorted(model.players, key=lambda name: model.rating(name).rating, reverse=True)
    finalists = ranked[:8]
    championship_odds = simulate_bracket(
        finalists, model, iterations=10_000, seed=17, shuffle=True
    )
    print("\nMonte Carlo championship odds")
    for fencer, probability in championship_odds.items():
        print(f"{fencer:<12} {probability:>7.2%}")

    ratings = {fencer: model.rating(fencer).rating for fencer in finalists}
    pairings = PairingOptimizer().optimize_pairings(finalists, ratings)
    print("\nBalanced opening pairings")
    for fencer_a, fencer_b in pairings:
        print(f"{fencer_a:<12} vs {fencer_b}")


if __name__ == "__main__":
    main()
