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
    feature_columns: ClassVar[list[str]] = FEATURE_COLUMNS

    def __init__(self, est: LGBMRegressor | None = None) -> None:
        self.est = est

    def fit(self, train: pd.DataFrame, seed: int) -> Self:
        self.est = LGBMRegressor(
            n_estimators=300,
            learning_rate=0.03,
            num_leaves=15,
            random_state=seed,
            deterministic=True,
            force_row_wise=True,
            n_jobs=1,
            verbose=-1,
        )
        self.est.fit(train[FEATURE_COLUMNS], train["target"])
        return self

    def predict(
        self, X: pd.DataFrame, history: pd.DataFrame | None = None
    ) -> np.ndarray:
        assert self.est is not None, "model is not fitted"
        return self.est.predict(X[FEATURE_COLUMNS])

    def hyperparameters(self) -> dict:
        assert self.est is not None, "model is not fitted"
        params = self.est.get_params()
        keys = (
            "n_estimators",
            "learning_rate",
            "num_leaves",
            "deterministic",
            "force_row_wise",
            "n_jobs",
        )
        return {k: params[k] for k in keys}

    def save(self, dir: Path) -> None:
        joblib.dump(self.est, dir / "model.joblib")

    @classmethod
    def load(cls, dir: Path) -> Self:
        return cls(joblib.load(dir / "model.joblib"))
