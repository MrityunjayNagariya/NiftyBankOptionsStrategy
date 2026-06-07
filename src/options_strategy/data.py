"""Synthetic NIFTY BANK option-chain data.

Real vendor option-chain data is proprietary, so this module generates a
synthetic dataset that (a) matches the real schema and (b) contains a *learnable*
relationship between option-chain sentiment and the next day's index move, so
the full modelling + backtest pipeline can be exercised reproducibly.

Design (honest about being synthetic):
    * A latent AR(1) "sentiment" drives both the option chain (put-call ratio,
      volumes, IV skew) on day ``t`` AND the underlying return on day ``t+1``.
    * Therefore features engineered from day ``t`` carry genuine, noisy
      predictive power over the next day's direction - exactly the signal a
      real options-flow strategy tries to capture.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .black_scholes import bs_price
from .config import StrategyConfig


# Column schema (also documented in data/README.md).
COLUMNS = [
    "date", "option_type", "strike", "close", "open", "high", "low",
    "volume", "open_interest", "change_in_oi", "underlying_close", "days_to_expiry",
]


def generate_option_chain(
    n_days: int = 504,
    n_strikes: int = 9,
    strike_step: float = 100.0,
    start_index: float = 44000.0,
    base_vol: float = 0.35,
    seed: int = 42,
    missing_frac: float = 0.02,
    alpha: float = 0.0045,
    phi: float = 0.8,
    feature_noise: float = 2.2,
) -> pd.DataFrame:
    """Generate a synthetic per-contract option chain.

    Args:
        alpha: strength with which the latent sentiment predicts the next day's
            return (higher -> more predictable market).
        phi: AR(1) persistence of the latent sentiment.
        feature_noise: std of the observation noise added to the sentiment proxy
            that drives the option chain. Higher -> noisier features -> the
            models recover the true signal less perfectly (more realistic).

    Returns a tidy DataFrame with one row per (day, option_type, strike).
    """
    rng = np.random.default_rng(seed)

    # 1) Latent sentiment as a persistent AR(1) process. This TRUE sentiment
    #    drives next-day returns but is never observed directly.
    sentiment = np.zeros(n_days)
    for t in range(1, n_days):
        sentiment[t] = phi * sentiment[t - 1] + rng.normal(0, 1.0)

    # The option chain only reveals a NOISY proxy of the true sentiment, so the
    # engineered features are imperfect predictors (as in real markets).
    sent_obs = sentiment + rng.normal(0, feature_noise, size=n_days)

    # 2) Underlying path: tomorrow's return loads on today's TRUE sentiment.
    daily_drift = 0.0002
    underlying = np.zeros(n_days)
    underlying[0] = start_index
    daily_ret = np.zeros(n_days)
    for t in range(1, n_days):
        shock = rng.normal(0, base_vol / np.sqrt(252))
        daily_ret[t] = daily_drift + alpha * sentiment[t - 1] + shock
        underlying[t] = underlying[t - 1] * np.exp(daily_ret[t])

    # 3) Volatility regime (mildly time-varying) for option pricing.
    vol_regime = base_vol * (1.0 + 0.25 * np.abs(sent_obs) / (np.abs(sent_obs).max() + 1e-9))

    dates = pd.bdate_range("2023-07-03", periods=n_days)
    rows = []

    for t in range(n_days):
        spot = underlying[t]
        atm = round(spot / strike_step) * strike_step
        # Weekly-style expiry cycle: 1..5 days, looping.
        dte = int(5 - (t % 5))
        T = max(dte, 1) / 365.0

        # Option-chain sentiment signals are driven by the NOISY proxy.
        s = sent_obs[t]
        activity = 1.0 + 0.8 * abs(s)
        total_call_vol = 50_000 * activity * (1.0 + 0.22 * s)
        total_put_vol = 50_000 * activity * (1.0 - 0.22 * s)
        total_call_vol = max(total_call_vol, 1_000)
        total_put_vol = max(total_put_vol, 1_000)

        # IV skew: puts richer than calls; skew widens with bearish sentiment.
        call_iv = vol_regime[t] * (1.0 - 0.05 * s)
        put_iv = vol_regime[t] * (1.0 + 0.05 - 0.05 * s)

        offsets = np.arange(-(n_strikes // 2), n_strikes // 2 + 1)
        # Volume concentrated near ATM (Gaussian weights).
        weights = np.exp(-0.5 * (offsets / 2.5) ** 2)
        weights = weights / weights.sum()

        for w, off in zip(weights, offsets):
            strike = atm + off * strike_step
            if strike <= 0:
                continue
            for opt, iv, tot_vol in (
                ("CE", call_iv, total_call_vol),
                ("PE", put_iv, total_put_vol),
            ):
                price = bs_price(spot, strike, T, 0.07, iv, opt)
                # Add small multiplicative market noise to the quote.
                close = max(price * (1.0 + rng.normal(0, 0.01)), 0.05)
                hi = close * (1.0 + abs(rng.normal(0, 0.02)))
                lo = close * (1.0 - abs(rng.normal(0, 0.02)))
                op = lo + (hi - lo) * rng.random()
                volume = max(int(w * tot_vol * (0.8 + 0.4 * rng.random())), 0)
                oi = max(int(volume * (3 + 2 * rng.random())), 0)
                chg_oi = int(rng.normal(0, oi * 0.05 + 1))

                rows.append(
                    {
                        "date": dates[t],
                        "option_type": opt,
                        "strike": float(strike),
                        "close": round(close, 2),
                        "open": round(op, 2),
                        "high": round(hi, 2),
                        "low": round(lo, 2),
                        "volume": volume,
                        "open_interest": oi,
                        "change_in_oi": chg_oi,
                        "underlying_close": round(spot, 2),
                        "days_to_expiry": dte,
                    }
                )

    df = pd.DataFrame(rows, columns=COLUMNS)

    # 4) Inject realistic missing values to exercise preprocessing.
    if missing_frac > 0:
        n = len(df)
        for col in ("open", "high", "low"):
            idx = rng.choice(n, size=int(missing_frac * n), replace=False)
            df.loc[idx, col] = np.nan
        for col in ("volume", "open_interest", "change_in_oi"):
            idx = rng.choice(n, size=int(missing_frac * n), replace=False)
            df.loc[idx, col] = np.nan

    return df


def load_or_generate(path: str | None = None, config: StrategyConfig | None = None) -> pd.DataFrame:
    """Load a CSV option chain if ``path`` is given, else generate synthetic data."""
    if path:
        df = pd.read_csv(path, parse_dates=["date"])
        missing = set(COLUMNS) - set(df.columns)
        if missing:
            raise ValueError(f"CSV missing required columns: {sorted(missing)}")
        return df
    seed = config.random_seed if config else 42
    return generate_option_chain(seed=seed)
