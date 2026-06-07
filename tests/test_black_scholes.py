import math

from options_strategy.black_scholes import bs_price, implied_volatility


def test_call_put_parity():
    S, K, T, r, sigma = 100, 100, 0.5, 0.07, 0.2
    call = bs_price(S, K, T, r, sigma, "CE")
    put = bs_price(S, K, T, r, sigma, "PE")
    # C - P = S - K e^{-rT}
    assert abs((call - put) - (S - K * math.exp(-r * T))) < 1e-6


def test_iv_round_trip():
    S, K, T, r, true_sigma = 44000, 44000, 5 / 365, 0.07, 0.18
    price = bs_price(S, K, T, r, true_sigma, "CE")
    iv = implied_volatility(price, S, K, T, r, "CE")
    assert iv is not None
    assert abs(iv - true_sigma) < 1e-3


def test_iv_returns_none_below_intrinsic():
    # Price below intrinsic value is impossible -> None.
    assert implied_volatility(0.01, 44000, 40000, 5 / 365, 0.07, "CE") is None


def test_price_nonnegative_and_intrinsic_floor():
    deep_itm = bs_price(120, 100, 1.0, 0.07, 0.2, "CE")
    assert deep_itm > 0
    assert bs_price(100, 100, 0, 0.07, 0.2, "CE") == 0.0
