"""Black-Scholes pricing and implied-volatility inversion.

Implied volatility (IV) is a core feature: it is the volatility that, plugged
into the Black-Scholes formula, reproduces the observed market option price.
We invert the formula numerically with Brent's method.
"""

from __future__ import annotations

import math
from typing import Optional

from scipy.optimize import brentq
from scipy.stats import norm


def bs_price(
    spot: float,
    strike: float,
    time_to_expiry: float,
    rate: float,
    sigma: float,
    option_type: str = "CE",
) -> float:
    """Black-Scholes price of a European option.

    Args:
        spot: underlying price (S).
        strike: strike price (K).
        time_to_expiry: time to expiry in years (T).
        rate: risk-free rate (r), annualised.
        sigma: volatility, annualised.
        option_type: "CE" for call, "PE" for put.
    """
    if time_to_expiry <= 0 or sigma <= 0 or spot <= 0 or strike <= 0:
        # Degenerate case -> intrinsic value.
        intrinsic = (spot - strike) if option_type == "CE" else (strike - spot)
        return max(intrinsic, 0.0)

    d1 = (math.log(spot / strike) + (rate + 0.5 * sigma * sigma) * time_to_expiry) / (
        sigma * math.sqrt(time_to_expiry)
    )
    d2 = d1 - sigma * math.sqrt(time_to_expiry)

    if option_type == "CE":
        return spot * norm.cdf(d1) - strike * math.exp(-rate * time_to_expiry) * norm.cdf(d2)
    elif option_type == "PE":
        return strike * math.exp(-rate * time_to_expiry) * norm.cdf(-d2) - spot * norm.cdf(-d1)
    raise ValueError(f"option_type must be 'CE' or 'PE', got {option_type!r}")


def implied_volatility(
    price: float,
    spot: float,
    strike: float,
    time_to_expiry: float,
    rate: float,
    option_type: str = "CE",
    lo: float = 1e-4,
    hi: float = 5.0,
) -> Optional[float]:
    """Invert Black-Scholes to recover implied volatility.

    Returns ``None`` when the price is outside the no-arbitrage bounds or the
    solver cannot bracket a root (e.g. price below intrinsic value).
    """
    if price <= 0 or time_to_expiry <= 0 or spot <= 0 or strike <= 0:
        return None

    # No-arbitrage intrinsic lower bound.
    intrinsic = (
        max(spot - strike * math.exp(-rate * time_to_expiry), 0.0)
        if option_type == "CE"
        else max(strike * math.exp(-rate * time_to_expiry) - spot, 0.0)
    )
    if price < intrinsic - 1e-6:
        return None

    def objective(sigma: float) -> float:
        return bs_price(spot, strike, time_to_expiry, rate, sigma, option_type) - price

    try:
        f_lo, f_hi = objective(lo), objective(hi)
        if f_lo * f_hi > 0:
            return None  # root not bracketed
        return float(brentq(objective, lo, hi, maxiter=100, xtol=1e-6))
    except (ValueError, RuntimeError):
        return None
