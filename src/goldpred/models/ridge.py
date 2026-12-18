from pathlib import Path
from typing import ClassVar, Self

import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from goldpred.features import FEATURE_COLUMNS
from goldpred.models.base import Model


class RidgeModel(Model):
    name: ClassVar[str] = "ridge"
    feature_columns: ClassVar[list[str]] = FEATURE_COLUMNS

    def __init__(self, est: Pipeline | None = None) -> None:
        self.est = est

    def fit(self, train: pd.DataFrame, seed: int) -> Self:
        self.est = Pipeline([("scale", StandardScaler()), ("ridge", Ridge(alpha=1.0))])
        self.est.fit(train[FEATURE_COLUMNS], train["target"])
        return self

    def predict(
        self, X: pd.DataFrame, history: pd.DataFrame | None = None
    ) -> np.ndarray:
        assert self.est is not None, "model is not fitted"
        return self.est.predict(X[FEATURE_COLUMNS])

    def hyperparameters(self) -> dict:
        assert self.est is not None, "model is not fitted"
        return {"alpha": self.est.named_steps["ridge"].alpha}

    def save(self, dir: Path) -> None:
        joblib.dump(self.est, dir / "model.joblib")

    @classmethod
    def load(cls, dir: Path) -> Self:
        return cls(joblib.load(dir / "model.joblib"))
