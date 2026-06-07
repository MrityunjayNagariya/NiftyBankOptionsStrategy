import numpy as np
import pandas as pd

from options_strategy.config import StrategyConfig
from options_strategy.backtest import run_backtest
from options_strategy.pipeline import run


def _signals(sig, rets):
    return pd.DataFrame(
        {
            "date": pd.bdate_range("2024-01-01", periods=len(sig)),
            "signal": sig,
            "next_ret": rets,
        }
    )


def test_stop_loss_caps_loss():
    cfg = StrategyConfig(stop_loss=0.02, risk_per_trade=1.0)
    # One long day with a -10% move should be capped at -2%.
    res = run_backtest(_signals([1], [-0.10]), cfg)
    assert abs(res.total_return - (-0.02)) < 1e-9


def test_flat_days_have_no_effect():
    cfg = StrategyConfig(risk_per_trade=1.0)
    res = run_backtest(_signals([0, 0, 0], [0.05, -0.05, 0.03]), cfg)
    assert abs(res.total_return) < 1e-12
    assert res.n_trades == 0


def test_trade_counting():
    cfg = StrategyConfig()
    res = run_backtest(_signals([1, 1, 0, 1], [0.01, 0.01, -0.01, 0.01]), cfg)
    assert res.n_trades == 2        # two flat->long entries
    assert res.n_long_days == 3


def test_sharpe_positive_for_consistent_wins():
    cfg = StrategyConfig()
    rets = [0.012, 0.008, 0.015, 0.005, 0.011, 0.009, 0.013, 0.007] * 3
    res = run_backtest(_signals([1] * len(rets), rets), cfg)
    assert res.sharpe > 0


def test_pipeline_end_to_end_runs():
    out = run(StrategyConfig(random_seed=42))
    assert out.n_train > 50 and out.n_test > 20
    assert 0.0 <= out.test_accuracy <= 1.0
    assert np.isfinite(out.result.sharpe)
    assert abs(out.feature_importance.sum() - 100.0) < 1.0  # CatBoost importances ~100
