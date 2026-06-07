import numpy as np
import pandas as pd

from options_strategy.preprocessing import (
    fill_missing,
    add_normalized_close,
    remove_iqr_outliers,
    preprocess,
)


def _df():
    return pd.DataFrame(
        {
            "close": [10.0, 20.0, 30.0, 1000.0],
            "open": [np.nan, 19.0, np.nan, 990.0],
            "high": [11.0, np.nan, 31.0, np.nan],
            "low": [9.0, 18.0, np.nan, 980.0],
            "volume": [100, np.nan, 300, 400],
            "open_interest": [np.nan, 200, 300, 400],
            "change_in_oi": [1, 2, np.nan, 4],
            "strike": [100.0, 100.0, 100.0, 100.0],
        }
    )


def test_fill_missing():
    out = fill_missing(_df())
    assert out["volume"].isna().sum() == 0
    assert out["open"].iloc[0] == out["close"].iloc[0]  # filled with close
    assert out["open_interest"].iloc[0] == 0


def test_normalized_close():
    out = add_normalized_close(_df())
    assert out["normalized_close"].iloc[0] == 10.0 / 100.0


def test_iqr_removes_outliers():
    df = add_normalized_close(fill_missing(_df()))
    clean, removed = remove_iqr_outliers(df)
    assert removed >= 1            # the 1000 close is an outlier
    assert len(clean) == len(df) - removed


def test_preprocess_pipeline():
    out = preprocess(_df())
    assert "normalized_close" in out.columns
    assert out.isna().sum().sum() == 0
