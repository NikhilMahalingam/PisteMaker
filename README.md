# PisteMaker

PisteMaker is a from-scratch Python engine for fencing match prediction, probability calibration, prediction-market simulation, and Monte Carlo tournament forecasting.

The project treats fencer strength as a latent variable. It estimates skill from historical bouts, converts rating differences into win probabilities, checks whether those probabilities are calibrated, and then uses them as fair values inside a simulated prediction market.

The goal is to build a compact, interviewable quant-style system around fencing: forecasting, calibration, market making, Kelly sizing, walk-forward backtesting, and tournament simulation.

## Features

* Elo rating model for baseline win-probability prediction
* Glicko-2 rating model with rating deviation and uncertainty
* Walk-forward validation with no lookahead bias
* Brier score and log-loss evaluation
* Reliability tables for probability calibration
* LMSR automated market maker for binary prediction markets
* Kelly and fractional-Kelly trading agent
* Backtested P&L, Sharpe ratio, max drawdown, and trade statistics
* Monte Carlo bracket simulation for championship odds
* Optional graph-based pairing optimizer using Dijkstra, Johnson’s reweighting, and min-cost-flow ideas

## Project Structure

```text
piste-maker/
├── README.md
├── requirements.txt
├── demo.py
└── piste_maker/
    ├── __init__.py
    ├── ratings.py        # Elo + Glicko-2 from scratch
    ├── calibration.py    # Brier score, log-loss, reliability table
    ├── market.py         # LMSR automated market maker
    ├── agent.py          # Fair-value agent + Kelly sizing
    ├── simulate.py       # Monte Carlo single-elimination bracket simulation
    ├── backtest.py       # Walk-forward backtesting harness + synthetic data
    └── pairing.py        # Optional graph-based tournament pairing optimizer
```

## Installation

Clone the repository:

```bash
git clone https://github.com/your-username/piste-maker.git
cd piste-maker
```

Install dependencies:

```bash
pip install -r requirements.txt
```

The project is intentionally lightweight. The only required dependency is:

```text
numpy
```

## Quick Start

Run the demo:

```bash
python demo.py
```

The demo generates synthetic fencing match data, trains a rating model in walk-forward fashion, evaluates prediction quality, runs a simulated prediction-market backtest, and estimates championship probabilities with Monte Carlo simulation.

Example output:

```text
Prediction Metrics
------------------
N: 400
Brier: 0.21
Log loss: 0.61

Reliability Table
-----------------
bin          count   avg_pred   actual
[0.0, 0.1]   3       0.07       0.00
[0.1, 0.2]   12      0.16       0.18
...

Market Backtest
---------------
starting_bankroll 1000.0
ending_bankroll 1134.2
total_return 0.1342
sharpe_per_match 0.08
max_drawdown -0.11
num_trades 92

Monte Carlo Championship Odds
-----------------------------
Fencer_4 0.2217
Fencer_2 0.1845
Fencer_7 0.1392
...
```

## Core Modeling Idea

For each match, PisteMaker predicts:

```text
P(Fencer A beats Fencer B)
```

The rating model is updated only after the match result is observed. This creates a clean walk-forward setup:

```text
predict → observe result → update model
```

This is important because it avoids lookahead bias. The model never uses future information when making a prediction.

## Rating Models

### Elo

Elo is the baseline model. Each fencer has one rating value, and the difference between two ratings is converted into a win probability.

Elo is simple and interpretable, but it has limitations:

* It does not explicitly track uncertainty.
* It uses a fixed update size.
* It struggles with new or inactive fencers.

### Glicko-2

Glicko-2 extends Elo by adding:

* Rating
* Rating deviation
* Volatility

This makes the model more expressive because it tracks both estimated strength and uncertainty. A new fencer should have high uncertainty, while a fencer with many recent results should have lower uncertainty.

## Calibration

A model is not useful just because it outputs probabilities. Those probabilities should mean something.

If the model says a fencer wins with probability 70%, then over many similar predictions, that fencer should win about 70% of the time.

PisteMaker evaluates calibration using:

* Brier score
* Log-loss
* Reliability tables

This is one of the most important parts of the project. Calibration connects the fencing model to the same ideas used in forecasting, trading, betting markets, and risk systems.

## Prediction Market Simulation

PisteMaker includes a two-outcome LMSR market maker.

For each match, the market has two contracts:

```text
YES = Fencer A wins
NO  = Fencer B wins
```

The LMSR market maker quotes prices based on outstanding shares. Buying shares moves the price, creating a simple model of market impact and liquidity.

The model probability acts as fair value:

```text
edge = model probability - market probability
```

If the model thinks the market price is too low, the agent buys YES. If the model thinks the market price is too high, the agent buys NO.

## Kelly Sizing

The trading agent uses Kelly-style position sizing. Kelly sizing connects forecast confidence, market price, and bankroll growth.

The project uses fractional Kelly by default because full Kelly can be too aggressive and can lead to large drawdowns.

## Backtesting

The market backtest tracks:

* Ending bankroll
* Total return
* Number of trades
* Sharpe ratio per match
* Max drawdown
* Match-by-match returns

The backtest is intentionally simple, but it demonstrates the core quant workflow:

```text
forecast → compare to market → size trade → settle → evaluate P&L
```

## Monte Carlo Bracket Simulation

PisteMaker can simulate a full single-elimination tournament thousands of times using model-generated win probabilities.

This produces estimated championship odds for each fencer.

Example:

```text
Fencer_4: 22.17%
Fencer_2: 18.45%
Fencer_7: 13.92%
```

This is useful for tournament forecasting and can also feed into prediction markets on full-event outcomes.

## Pairing Optimizer

The optional `pairing.py` module is separate from the modeling and market-making core.

It is designed for graph-based tournament pairing, including:

* Dijkstra’s shortest path algorithm
* Johnson’s reweighting
* Bellman-Ford
* Min-cost-flow style pairing constraints

This part can optimize fencing matchups based on rating balance, club conflicts, rematches, pool strength, or other tournament constraints.

## Honest Caveats

PisteMaker is a toy research and engineering project, not a real trading system.

Important limitations:

* Synthetic market prices are not the same as real betting-market prices.
* Backtest results depend heavily on assumptions about liquidity, noise, and market behavior.
* Elo and Glicko-2 are useful but imperfect models of fencing skill.
* Real fencing results depend on weapon, style matchup, fatigue, injury, tournament format, and other factors not captured by the current model.
* Sharpe ratio per match is not equivalent to annualized financial Sharpe.
* A profitable simulated strategy does not imply a profitable real-world strategy.

## Interview Talking Points

This project is designed to be explainable in interviews.

Strong points to discuss:

* Why Elo is a useful baseline but limited
* Why Glicko-2 improves on Elo by modeling uncertainty
* Why calibration matters for probabilistic forecasting
* How Brier score and log-loss evaluate different aspects of prediction quality
* How walk-forward validation avoids lookahead bias
* How LMSR market making converts order flow into prices
* How Kelly sizing connects edge, risk, and bankroll growth
* Why fractional Kelly is safer than full Kelly
* How Monte Carlo simulation estimates tournament outcome distributions
* How graph algorithms can be used for tournament pairing optimization

## Future Improvements

Possible extensions:

* Implement full TrueSkill-style Bayesian inference
* Add real tournament data ingestion
* Add separate models by weapon: foil, epee, and saber
* Add time decay for older bouts
* Add margin-of-victory features from bout scores
* Add opponent-style or club-level features
* Plot reliability diagrams
* Add a Flask API and React dashboard
* Store match history in PostgreSQL or Supabase
* Deploy a lightweight web app for tournament analytics

## License

MIT License.
