"""Trading-signal generation.

Combines the two models into entry signals per the reference logic:

    BUY  (go long for the next session) when
        - the CatBoost classifier predicts a positive next-day return, AND
        - the regressor-tree predicted magnitude exceeds ``buy_threshold``.
    Otherwise stay FLAT.

The 2% stop loss is enforced later, during the backtest, by capping a losing
long day's realised return at ``-stop_loss``.
"""

from __future__ import annotations

import pandas as pd

from .config import StrategyConfig
from .models import StrategyModels


def generate_signals(
    models: StrategyModels, frame: pd.DataFrame, config: StrategyConfig
) -> pd.DataFrame:
    out = frame[["date", "next_ret"]].copy().reset_index(drop=True)
    out["pred_dir"] = models.predict_direction(frame)
    out["pred_mag"] = models.predict_magnitude(frame)
    out["signal"] = (
        (out["pred_dir"] == 1) & (out["pred_mag"] > config.buy_threshold)
    ).astype(int)
    return out
