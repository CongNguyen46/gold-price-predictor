from pathlib import Path
from typing import ClassVar, Self

import joblib
import numpy as np
import pandas as pd
from lightgbm import LGBMRegressor

from goldpred.features import FEATURE_COLUMNS
from goldpred.models.base import Model


class LgbmModel(Model):
    name: ClassVar[str] = "lgbm"

    def __init__(self, est: LGBMRegressor | None = None) -> None:
        self.est = est

    def fit(self, train: pd.DataFrame, seed: int) -> Self:
        self.est = LGBMRegressor(
            n_estimators=300,
            learning_rate=0.03,
            num_leaves=15,
            random_state=seed,
            verbose=-1,
        )
        self.est.fit(train[FEATURE_COLUMNS], train["target"])
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        assert self.est is not None, "model is not fitted"
        return self.est.predict(X[FEATURE_COLUMNS])

    def save(self, dir: Path) -> None:
        joblib.dump(self.est, dir / "model.joblib")

    @classmethod
    def load(cls, dir: Path) -> Self:
        return cls(joblib.load(dir / "model.joblib"))
