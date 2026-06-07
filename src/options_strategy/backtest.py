"""Vectorized backtest and risk metrics.

Given per-day entry signals and the realised next-day index returns, this
computes an equity curve under simple position sizing and a 2% stop loss, then
reports the headline risk/return metrics: total return, annualised Sharpe
ratio, maximum drawdown, number of trades, and win rate.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from .config import StrategyConfig


@dataclass
class BacktestResult:
    total_return: float
    sharpe: float
    max_drawdown: float
    n_trades: int
    n_long_days: int
    win_rate: float
    final_equity: float
    equity_curve: pd.Series = field(repr=False)
    daily_returns: pd.Series = field(repr=False)

    def summary(self) -> str:
        return (
            f"Total Return : {self.total_return * 100:7.2f}%\n"
            f"Sharpe Ratio : {self.sharpe:7.2f}\n"
            f"Max Drawdown : {self.max_drawdown * 100:7.2f}%\n"
            f"Win Rate     : {self.win_rate * 100:7.2f}%\n"
            f"Trades       : {self.n_trades:7d}\n"
            f"Long Days    : {self.n_long_days:7d}\n"
            f"Final Equity : {self.final_equity:,.0f}"
        )


def run_backtest(signals: pd.DataFrame, config: StrategyConfig) -> BacktestResult:
    """Backtest the signals and return performance metrics.

    ``signals`` must contain columns ``signal`` (1 long / 0 flat) and
    ``next_ret`` (the index return realised over the held session).
    """
    sig = signals["signal"].to_numpy()
    raw_ret = signals["next_ret"].to_numpy()

    # 2% stop loss: cap a losing long day's return at -stop_loss.
    realised = np.where(raw_ret < -config.stop_loss, -config.stop_loss, raw_ret)

    # Position sizing: deploy a fixed fraction of equity per signal.
    size = min(config.risk_per_trade, config.max_position_fraction)
    strat_daily = sig * size * realised

    equity = config.initial_capital * np.cumprod(1.0 + strat_daily)
    equity_curve = pd.Series(equity, index=signals["date"].to_numpy())
    daily_returns = pd.Series(strat_daily, index=signals["date"].to_numpy())

    # -- metrics --
    total_return = float(equity[-1] / config.initial_capital - 1.0)

    # Sharpe on the signal-gated excess-return stream. Flat (cash) days are
    # neutral - we only expect to beat the risk-free rate on days we are
    # actually invested - and the position-size constant cancels in mean/std,
    # making the Sharpe ratio scale-invariant to leverage.
    daily_rf = config.risk_free_rate / config.trading_days_per_year
    excess = sig * (realised - daily_rf)
    std = excess.std(ddof=1)
    sharpe = (
        float(np.sqrt(config.trading_days_per_year) * excess.mean() / std)
        if std > 1e-12
        else 0.0
    )

    running_max = np.maximum.accumulate(equity)
    drawdown = equity / running_max - 1.0
    max_drawdown = float(-drawdown.min())

    # Trades = number of fresh entries (flat -> long transitions).
    entries = int(((sig == 1) & (np.concatenate([[0], sig[:-1]]) == 0)).sum())
    n_long_days = int(sig.sum())
    long_mask = sig == 1
    win_rate = float((realised[long_mask] > 0).mean()) if n_long_days > 0 else 0.0

    return BacktestResult(
        total_return=total_return,
        sharpe=sharpe,
        max_drawdown=max_drawdown,
        n_trades=entries,
        n_long_days=n_long_days,
        win_rate=win_rate,
        final_equity=float(equity[-1]),
        equity_curve=equity_curve,
        daily_returns=daily_returns,
    )
