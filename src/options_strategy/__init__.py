"""NIFTY BANK options trading strategy.

A machine-learning-driven directional strategy on the NIFTY BANK index built
from option-chain data. The pipeline:

    raw option chain
        -> preprocessing (missing values, normalized close, IQR outliers)
        -> feature engineering (EMA returns, EMA PCR, implied volatility,
           IV spread, OS Volume)
        -> models (CatBoost classifier for direction + regressor trees for
           return magnitude)
        -> strategy logic (buy threshold + stop loss)
        -> vectorized backtest (Sharpe, max drawdown, position sizing)

Inspired by the option-chain trading-strategy research project by
Dhruv Gupta (https://github.com/DhruvGupta21/Trading-Strategy-using-Options-Data).
"""

from .config import StrategyConfig
from .backtest import BacktestResult

__version__ = "0.1.0"

__all__ = ["StrategyConfig", "BacktestResult", "__version__"]
