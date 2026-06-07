"""Central configuration for the strategy and backtest."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass
class StrategyConfig:
    """All tunable parameters in one place.

    Defaults mirror the reference research project: a 0.001 buy threshold on
    predicted return magnitude and a 2% per-trade stop loss.
    """

    # -- feature engineering --
    ema_span: int = 5              # span for EMA-smoothed features
    risk_free_rate: float = 0.07   # annualised, for Black-Scholes & Sharpe (INR ~7%)

    # -- data split (time-ordered, no shuffling) --
    train_fraction: float = 0.7

    # -- strategy logic --
    buy_threshold: float = 0.001   # min predicted return magnitude to enter
    stop_loss: float = 0.02        # 2% stop loss per trade

    # -- risk management / position sizing --
    initial_capital: float = 1_000_000.0
    risk_per_trade: float = 0.10   # fraction of equity deployed per signal
    max_position_fraction: float = 1.0

    # -- backtest --
    trading_days_per_year: int = 252

    # -- reproducibility --
    random_seed: int = 42

    def __post_init__(self) -> None:
        if not 0 < self.train_fraction < 1:
            raise ValueError("train_fraction must be in (0, 1)")
        if self.stop_loss <= 0:
            raise ValueError("stop_loss must be positive")
        if self.ema_span < 1:
            raise ValueError("ema_span must be >= 1")
