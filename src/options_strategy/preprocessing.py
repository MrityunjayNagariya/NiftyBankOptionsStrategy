"""Cleaning and outlier handling for the raw option chain.

Mirrors the reference project's preprocessing:
    * fill volume / open interest / change-in-OI gaps with 0,
    * fill missing open/high/low with that contract's close,
    * add Normalized Close = close / strike,
    * remove outliers on Normalized Close via the IQR rule.
"""

from __future__ import annotations

import pandas as pd


def fill_missing(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    for col in ("volume", "open_interest", "change_in_oi"):
        if col in df.columns:
            df[col] = df[col].fillna(0)
    for col in ("open", "high", "low"):
        if col in df.columns:
            df[col] = df[col].fillna(df["close"])
    return df


def add_normalized_close(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["normalized_close"] = df["close"] / df["strike"]
    return df


def remove_iqr_outliers(df: pd.DataFrame, column: str = "normalized_close", k: float = 1.5):
    """Drop rows whose ``column`` falls outside [Q1 - k*IQR, Q3 + k*IQR].

    Returns (clean_df, n_removed).
    """
    q1 = df[column].quantile(0.25)
    q3 = df[column].quantile(0.75)
    iqr = q3 - q1
    lower, upper = q1 - k * iqr, q3 + k * iqr
    mask = (df[column] >= lower) & (df[column] <= upper)
    clean = df.loc[mask].reset_index(drop=True)
    return clean, int((~mask).sum())


def preprocess(df: pd.DataFrame) -> pd.DataFrame:
    """Run the full cleaning pipeline and return the cleaned option chain."""
    df = fill_missing(df)
    df = add_normalized_close(df)
    clean, _ = remove_iqr_outliers(df)
    return clean
