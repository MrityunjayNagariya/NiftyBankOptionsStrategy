import numpy as np

from options_strategy.config import StrategyConfig
from options_strategy.data import generate_option_chain, COLUMNS
from options_strategy.preprocessing import preprocess
from options_strategy.features import build_features, FEATURE_COLUMNS


def test_generator_schema_and_size():
    df = generate_option_chain(n_days=40, seed=1)
    assert list(df.columns) == COLUMNS
    assert set(df["option_type"]) == {"CE", "PE"}
    assert df["date"].nunique() == 40


def test_generator_injects_missing_values():
    df = generate_option_chain(n_days=40, seed=1, missing_frac=0.05)
    assert df[["open", "high", "low"]].isna().any().any()


def test_build_features_columns_and_targets():
    cfg = StrategyConfig()
    raw = generate_option_chain(n_days=120, seed=3)
    feats = build_features(preprocess(raw), cfg)
    for col in FEATURE_COLUMNS + ["y_class", "y_reg", "next_ret"]:
        assert col in feats.columns
    assert feats[FEATURE_COLUMNS].isna().sum().sum() == 0
    assert set(feats["y_class"].unique()).issubset({0, 1})


def test_features_are_time_ordered():
    cfg = StrategyConfig()
    feats = build_features(preprocess(generate_option_chain(n_days=120, seed=3)), cfg)
    dates = feats["date"].to_numpy()
    assert (np.diff(dates).astype("timedelta64[ns]") >= np.timedelta64(0)).all()
