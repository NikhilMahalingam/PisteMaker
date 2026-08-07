# PisteMaker

PisteMaker is a fencing tournament forecasting engine. It learns fencer strength
from historical bouts, evaluates its probabilities without lookahead bias,
simulates a binary prediction market, and estimates tournament outcomes.

This first working milestone provides the Python domain engine that a future API
and React dashboard can call. It uses only the Python standard library.

## What works now

- Elo and Glicko-2 ratings with a shared `predict -> update` interface
- Walk-forward validation that predicts before revealing each result
- Brier score, binary log loss, and reliability tables
- Binary LMSR automated market maker with configurable liquidity
- Capped fractional-Kelly trading decisions
- P&L, return, per-match Sharpe ratio, and maximum drawdown tracking
- Monte Carlo single-elimination tournament simulation
- Dijkstra, Bellman-Ford, and Johnson all-pairs shortest paths
- Exact constrained pairing optimization for fields of up to 20 fencers
- Deterministic demo data and an automated test suite

## Run it

Python 3.10 or newer is recommended. No package installation is needed.

```bash
python demo.py
```

Run the tests with:

```bash
python -m unittest discover -s tests -v
```

The demo generates 400 synthetic bouts, performs a clean walk-forward backtest,
prints model-quality and market metrics, simulates 10,000 tournament brackets,
and generates balanced opening pairings.

## Core API

```python
from manager import Bout, Glicko2, KellyAgent, walk_forward_backtest

bouts = [
    Bout("Lee Kiefer", "Alice Volpi", True, market_probability=0.54),
    Bout("Alice Volpi", "Ysaora Thibus", False, market_probability=0.61),
]

result = walk_forward_backtest(
    bouts,
    model=Glicko2(),
    agent=KellyAgent(fractional_kelly=0.25),
)

print(result.summary())
print(result.calibration)
```

Each bout is processed in this order:

```text
forecast -> compare with market -> trade -> settle -> update rating
```

That ordering prevents the current result from leaking into its own prediction.

### Tournament simulation

```python
from manager import Elo, simulate_bracket

model = Elo()
# Train the model with model.update(...) before simulating.
odds = simulate_bracket(
    ["Fencer A", "Fencer B", "Fencer C", "Fencer D"],
    model,
    iterations=10_000,
    seed=42,
)
```

### Pairing optimization

```python
from manager import PairingOptimizer

ratings = {"A": 1510, "B": 1495, "C": 1600, "D": 1580}
previous = {frozenset(("A", "B"))}
clubs = {"A": "Metro", "B": "Metro", "C": "Salle", "D": "North"}

pairs = PairingOptimizer().optimize_pairings(
    list(ratings),
    ratings,
    previous_matches=previous,
    clubs=clubs,
)
```

The optimizer minimizes rating distance while applying penalties for rematches,
same-club bouts, and byes. It uses an exact general-matching dynamic program for
small fields; the graph utilities are available for larger flow-based extensions.

## Layout

```text
PisteMaker/
|-- demo.py
|-- manager/
|   |-- ratings.py       # Elo and Glicko-2
|   |-- calibration.py   # probability-quality metrics
|   |-- market.py        # LMSR market maker
|   |-- agent.py         # fractional-Kelly decisions
|   |-- backtest.py      # walk-forward evaluation and P&L
|   |-- simulate.py      # Monte Carlo brackets
|   `-- pairing.py       # shortest paths and constrained matching
`-- tests/
    `-- test_engine.py
```

## Next milestones

1. Add a versioned HTTP API for bout ingestion, forecasts, leaderboards, and
   simulation jobs.
2. Add Redis for cached rankings, queued Monte Carlo work, and live tournament
   state.
3. Build the React tournament console around the API: overview, ratings,
   bracket simulation, market lab, and pairing optimizer.
4. Add adapters for real tournament data, weapon-specific ratings, score margin,
   inactivity decay, and model-version tracking.

## Modeling caveats

Synthetic results are useful for software verification, not evidence of real
predictive or trading performance. Real fencing outcomes depend on weapon,
style, fatigue, injury, format, and data quality. Per-match Sharpe is not an
annualized financial Sharpe, and simulated profit does not imply future profit.
