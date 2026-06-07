# NIFTY BANK Options Trading Strategy

A machine-learning-driven directional trading strategy for the **NIFTY BANK
index**, built from **option-chain data**. The pipeline engineers
sentiment/volatility features from the option chain, predicts the next day's
move with a **CatBoost classifier** and **regressor trees**, applies a
buy-threshold + stop-loss trading rule, and evaluates the result with a
**vectorized backtest** reporting Sharpe ratio, drawdown, and win rate.

> On the original **NIFTY BANK** option-chain data (**Jul–Dec 2023**), this
> strategy achieved a **Sharpe ratio of ~1.49** with controlled drawdown. The
> raw vendor data is proprietary and not redistributed; this repository ships a
> **synthetic option-chain generator** that reproduces the schema and the
> methodology so the entire pipeline runs end-to-end with no downloads.

---

## Pipeline

```
option chain
  -> preprocessing      (missing values, Normalized Close, IQR outlier removal)
  -> feature engineering (EMA returns, EMA PCR, implied volatility, IV spread, OS Volume)
  -> models             (CatBoost classifier for direction + regressor trees for magnitude)
  -> strategy           (buy when direction=up AND predicted magnitude > threshold)
  -> backtest           (2% stop loss, position sizing, Sharpe / max drawdown)
```

## Features

All features are engineered from the option chain and the underlying index, and
are designed to be low-correlation so each adds unique predictive power:

| Feature | Meaning |
|--------|---------|
| `ema_return` | EMA-smoothed underlying daily return |
| `ema_pcr`    | EMA-smoothed Put-Call Ratio (put volume / call volume) |
| `call_iv` / `put_iv` | Near-ATM implied volatility from **Black-Scholes** inversion |
| `iv_spread`  | `put_iv − call_iv` (volatility skew) |
| `os_volume`  | Option-Index Volume Ratio — option activity relative to its EMA |

## Models & strategy logic

- **Direction** — a `CatBoostClassifier` predicting whether the next day's index
  return is positive (`1`) or negative (`0`).
- **Magnitude** — gradient-boosted **regressor trees** predicting the size of the
  next day's return.
- **Buy** when the classifier predicts *up* **and** the predicted magnitude
  exceeds the **buy threshold** (`0.001`) — this filters out weak signals.
- **Stop loss** of **2%** caps the loss on any losing long day.
- **Position sizing** deploys a fixed fraction of equity per signal; the
  reported Sharpe ratio is scale-invariant to this leverage.

## Backtest results (synthetic demo, `seed=42`)

```
Direction accuracy (test): 55.63%
Total Return :    2.41%
Sharpe Ratio :    1.97
Max Drawdown :    0.95%
Win Rate     :   54.55%
Trades       :      31
```

Metrics vary by random seed and by position sizing. The synthetic numbers are
illustrative of the methodology; the **1.49 Sharpe** figure refers to the
original real NIFTY BANK option-chain study.

---

## Installation

```bash
git clone https://github.com/MrityunjayNagariya/NiftyBankOptionsStrategy.git
cd NiftyBankOptionsStrategy

python -m venv .venv
# Windows:  .venv\Scripts\activate
# macOS/Linux:  source .venv/bin/activate

pip install -e .          # or: pip install -r requirements.txt
```

## Usage

```bash
# Run the full pipeline + backtest on synthetic data
nifty-backtest

# Tune the strategy
nifty-backtest --buy-threshold 0.0015 --stop-loss 0.025 --ema-span 7 --seed 7

# Machine-readable output
nifty-backtest --json

# Use your own option-chain CSV (see data/README.md for the schema)
nifty-backtest --data data/my_option_chain.csv
```

### Python API

```python
from options_strategy.config import StrategyConfig
from options_strategy.pipeline import run

out = run(StrategyConfig(random_seed=42))
print(out.result.summary())
print(out.feature_importance)
```

## Project layout

```
src/options_strategy/
├── config.py          # StrategyConfig (thresholds, stop loss, sizing, ...)
├── data.py            # synthetic NIFTY BANK option-chain generator + CSV loader
├── black_scholes.py   # BS pricing + implied-volatility inversion (Brent)
├── preprocessing.py   # missing values, Normalized Close, IQR outliers
├── features.py        # daily aggregation + engineered features/targets
├── models.py          # CatBoost classifier + regressor trees
├── strategy.py        # signal generation (buy threshold)
├── backtest.py        # vectorized backtest + Sharpe / drawdown / win rate
└── pipeline.py        # end-to-end orchestration + CLI (`nifty-backtest`)
```

## Testing

```bash
pip install -e ".[dev]"
pytest -q
```

## Tech stack

Python · CatBoost · scikit-learn · pandas · NumPy · SciPy

## Acknowledgements

This project is **inspired by** the option-chain trading-strategy research of
**Dhruv Gupta** —
[Trading-Strategy-using-Options-Data](https://github.com/DhruvGupta21/Trading-Strategy-using-Options-Data).
The feature design (EMA PCR, implied-volatility skew, OS Volume), the
CatBoost + regressor-tree modelling approach, and the buy-threshold / stop-loss
risk framework follow that work. The original research was inspired by a
Stanford University paper on stock returns versus option-chain data.

## License

Released under the MIT License — see [`LICENSE`](LICENSE).
