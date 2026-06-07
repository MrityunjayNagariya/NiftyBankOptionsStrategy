"""End-to-end pipeline and command-line entry point.

    raw/synthetic chain -> preprocess -> features -> time-split
        -> fit (CatBoost + regressor trees) -> signals -> backtest
"""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from typing import Optional

import pandas as pd
from sklearn.metrics import accuracy_score

from .config import StrategyConfig
from .data import load_or_generate
from .preprocessing import preprocess
from .features import build_features, FEATURE_COLUMNS
from .models import StrategyModels
from .strategy import generate_signals
from .backtest import run_backtest, BacktestResult


@dataclass
class PipelineOutput:
    result: BacktestResult
    test_accuracy: float
    feature_importance: pd.Series
    n_train: int
    n_test: int


def time_split(features: pd.DataFrame, train_fraction: float):
    """Chronological split - never shuffle time series."""
    n_train = int(len(features) * train_fraction)
    train = features.iloc[:n_train].reset_index(drop=True)
    test = features.iloc[n_train:].reset_index(drop=True)
    return train, test


def run(config: Optional[StrategyConfig] = None, data_path: Optional[str] = None) -> PipelineOutput:
    config = config or StrategyConfig()

    raw = load_or_generate(data_path, config)
    clean = preprocess(raw)
    features = build_features(clean, config)

    train, test = time_split(features, config.train_fraction)
    if len(train) < 10 or len(test) < 5:
        raise ValueError(
            f"Not enough data after feature engineering "
            f"(train={len(train)}, test={len(test)}). Provide more history."
        )

    models = StrategyModels(config).fit(train)

    signals = generate_signals(models, test, config)
    result = run_backtest(signals, config)

    test_acc = float(accuracy_score(test["y_class"], models.predict_direction(test)))

    return PipelineOutput(
        result=result,
        test_accuracy=test_acc,
        feature_importance=models.feature_importance(),
        n_train=len(train),
        n_test=len(test),
    )


def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="nifty-backtest",
        description="ML-driven NIFTY BANK options strategy: train models and run a vectorized backtest.",
    )
    p.add_argument("--data", help="Path to an option-chain CSV (defaults to synthetic generator)")
    p.add_argument("--seed", type=int, default=42, help="Random seed")
    p.add_argument("--buy-threshold", type=float, default=0.001, help="Min predicted return magnitude to enter")
    p.add_argument("--stop-loss", type=float, default=0.02, help="Per-trade stop loss (fraction)")
    p.add_argument("--ema-span", type=int, default=5, help="EMA span for smoothed features")
    p.add_argument("--train-fraction", type=float, default=0.7, help="Chronological train split fraction")
    p.add_argument("--risk-per-trade", type=float, default=0.10, help="Equity fraction deployed per signal")
    p.add_argument("--json", action="store_true", help="Emit metrics as JSON")
    return p


def main(argv: Optional[list] = None) -> int:
    args = _build_parser().parse_args(argv)
    config = StrategyConfig(
        random_seed=args.seed,
        buy_threshold=args.buy_threshold,
        stop_loss=args.stop_loss,
        ema_span=args.ema_span,
        train_fraction=args.train_fraction,
        risk_per_trade=args.risk_per_trade,
    )
    out = run(config, data_path=args.data)
    r = out.result

    if args.json:
        print(json.dumps(
            {
                "total_return": r.total_return,
                "sharpe": r.sharpe,
                "max_drawdown": r.max_drawdown,
                "win_rate": r.win_rate,
                "n_trades": r.n_trades,
                "n_long_days": r.n_long_days,
                "final_equity": r.final_equity,
                "test_accuracy": out.test_accuracy,
                "n_train": out.n_train,
                "n_test": out.n_test,
            },
            indent=2,
        ))
        return 0

    print("=" * 48)
    print(" NIFTY BANK Options Strategy - Backtest")
    print("=" * 48)
    print(f"Train days: {out.n_train}   Test days: {out.n_test}")
    print(f"Direction accuracy (test): {out.test_accuracy * 100:.2f}%\n")
    print(r.summary())
    print("\nFeature importance (direction model):")
    for name, val in out.feature_importance.items():
        print(f"  {name:12s} {val:6.2f}")
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
