from pathlib import Path
from typing import ClassVar, Self

import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression

from goldpred.features import V1_COLUMNS
from goldpred.models.base import Model


class V1LinearModel(Model):
    """The original assignment setup: linear regression of next close on 5 lagged closes."""

    name: ClassVar[str] = "v1_linear"
    feature_columns: ClassVar[list[str]] = V1_COLUMNS

    def __init__(self, est: LinearRegression | None = None) -> None:
        self.est = est

    def fit(self, train: pd.DataFrame, seed: int) -> Self:
        # next_close from the frame's own columns: shift(-1) would be wrong on a
        # non-contiguous (filtered) training frame.
        next_close = train["close"] * np.exp(train["target"])
        self.est = LinearRegression().fit(train[V1_COLUMNS], next_close)
        return self

    def predict(
        self, X: pd.DataFrame, history: pd.DataFrame | None = None
    ) -> np.ndarray:
        assert self.est is not None, "model is not fitted"
        pred_close = self.est.predict(X[V1_COLUMNS])
        return np.log(pred_close / X["close_lag_0"].to_numpy())

    def save(self, dir: Path) -> None:
        joblib.dump(self.est, dir / "model.joblib")

    @classmethod
    def load(cls, dir: Path) -> Self:
        return cls(joblib.load(dir / "model.joblib"))
