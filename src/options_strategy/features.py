"""Feature engineering from the option chain.

Aggregates the per-contract chain into a daily feature table and the prediction
targets. Features (all designed to be low-correlation, each adding unique
predictive power):

    * ema_return  - EMA-smoothed underlying daily return.
    * ema_pcr     - EMA-smoothed Put-Call Ratio (put volume / call volume).
    * call_iv     - average near-ATM implied volatility of calls.
    * put_iv      - average near-ATM implied volatility of puts.
    * iv_spread   - put_iv - call_iv (volatility skew).
    * os_volume   - Option-Index Volume Ratio: total option volume relative to
                    its own EMA (a measure of unusual option activity).

Targets:
    * y_class - 1 if the NEXT day's index return is positive, else 0.
    * y_reg   - the NEXT day's index return (magnitude regression target).
"""

from __future__ import annotations

from typing import List

import numpy as np
import pandas as pd

from .black_scholes import implied_volatility
from .config import StrategyConfig

FEATURE_COLUMNS: List[str] = [
    "ema_return", "ema_pcr", "call_iv", "put_iv", "iv_spread", "os_volume",
]


def _atm_iv(group: pd.DataFrame, option_type: str, rate: float, n_atm: int = 3) -> float:
    """Average implied volatility of the ``n_atm`` strikes nearest the money."""
    sub = group[group["option_type"] == option_type]
    if sub.empty:
        return np.nan
    spot = float(sub["underlying_close"].iloc[0])
    sub = sub.assign(_dist=(sub["strike"] - spot).abs()).nsmallest(n_atm, "_dist")
    ivs = []
    for _, row in sub.iterrows():
        T = max(float(row["days_to_expiry"]), 1) / 365.0
        iv = implied_volatility(
            price=float(row["close"]),
            spot=spot,
            strike=float(row["strike"]),
            time_to_expiry=T,
            rate=rate,
            option_type=option_type,
        )
        if iv is not None:
            ivs.append(iv)
    return float(np.mean(ivs)) if ivs else np.nan


def daily_aggregate(df: pd.DataFrame, config: StrategyConfig) -> pd.DataFrame:
    """Collapse the per-contract chain into one row per trading day."""
    records = []
    for date, group in df.groupby("date", sort=True):
        call_vol = group.loc[group["option_type"] == "CE", "volume"].sum()
        put_vol = group.loc[group["option_type"] == "PE", "volume"].sum()
        pcr = put_vol / call_vol if call_vol > 0 else np.nan
        records.append(
            {
                "date": date,
                "underlying_close": float(group["underlying_close"].iloc[0]),
                "pcr": pcr,
                "total_option_volume": float(call_vol + put_vol),
                "call_iv": _atm_iv(group, "CE", config.risk_free_rate),
                "put_iv": _atm_iv(group, "PE", config.risk_free_rate),
            }
        )
    daily = pd.DataFrame(records).sort_values("date").reset_index(drop=True)
    return daily


def build_features(df: pd.DataFrame, config: StrategyConfig) -> pd.DataFrame:
    """Return a daily DataFrame with engineered features and targets.

    The frame is time-ordered; rows with undefined features/targets (the warm-up
    period and the final day) are dropped.
    """
    daily = daily_aggregate(df, config)
    span = config.ema_span

    daily["ret"] = daily["underlying_close"].pct_change()
    daily["ema_return"] = daily["ret"].ewm(span=span, adjust=False).mean()
    daily["ema_pcr"] = daily["pcr"].ewm(span=span, adjust=False).mean()
    daily["iv_spread"] = daily["put_iv"] - daily["call_iv"]

    vol_ema = daily["total_option_volume"].ewm(span=span, adjust=False).mean()
    daily["os_volume"] = daily["total_option_volume"] / vol_ema

    # Next-day targets.
    daily["next_ret"] = daily["ret"].shift(-1)
    daily["y_reg"] = daily["next_ret"]
    daily["y_class"] = (daily["next_ret"] > 0).astype(int)

    feature_and_target = FEATURE_COLUMNS + ["y_reg", "y_class", "next_ret"]
    daily = daily.dropna(subset=feature_and_target).reset_index(drop=True)
    return daily
