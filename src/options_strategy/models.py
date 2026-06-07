"""Predictive models.

Two models per the reference design:

    * Direction  - a CatBoost classifier predicting whether the next day's index
      return is positive (1) or negative (0).
    * Magnitude  - a regressor tree (gradient-boosted trees) predicting the size
      of the next day's return, used together with the ``buy_threshold`` to
      filter out weak signals.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingRegressor

from .config import StrategyConfig
from .features import FEATURE_COLUMNS


class StrategyModels:
    def __init__(self, config: StrategyConfig):
        self.config = config
        self.classifier = None
        self.regressor = None

    def fit(self, train: pd.DataFrame) -> "StrategyModels":
        from catboost import CatBoostClassifier  # imported here to keep import light

        X = train[FEATURE_COLUMNS].values
        y_class = train["y_class"].values
        y_reg = train["y_reg"].values

        self.classifier = CatBoostClassifier(
            iterations=300,
            depth=4,
            learning_rate=0.05,
            loss_function="Logloss",
            random_seed=self.config.random_seed,
            verbose=False,
        )
        self.classifier.fit(X, y_class)

        # "Regressor trees" for return magnitude.
        self.regressor = GradientBoostingRegressor(
            n_estimators=200,
            max_depth=3,
            learning_rate=0.05,
            random_state=self.config.random_seed,
        )
        self.regressor.fit(X, y_reg)
        return self

    def _check_fitted(self) -> None:
        if self.classifier is None or self.regressor is None:
            raise RuntimeError("Models are not fitted. Call fit() first.")

    def predict_direction(self, frame: pd.DataFrame) -> np.ndarray:
        self._check_fitted()
        return self.classifier.predict(frame[FEATURE_COLUMNS].values).astype(int).ravel()

    def predict_direction_proba(self, frame: pd.DataFrame) -> np.ndarray:
        self._check_fitted()
        return self.classifier.predict_proba(frame[FEATURE_COLUMNS].values)[:, 1]

    def predict_magnitude(self, frame: pd.DataFrame) -> np.ndarray:
        self._check_fitted()
        return self.regressor.predict(frame[FEATURE_COLUMNS].values)

    def feature_importance(self) -> pd.Series:
        self._check_fitted()
        return pd.Series(
            self.classifier.get_feature_importance(),
            index=FEATURE_COLUMNS,
        ).sort_values(ascending=False)
