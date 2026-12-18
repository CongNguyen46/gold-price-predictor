import json
from pathlib import Path
from typing import ClassVar, Self

import numpy as np
import pandas as pd

from goldpred.models.base import Model


class NaiveModel(Model):
    """Always predicts a zero log return (random-walk baseline)."""

    name: ClassVar[str] = "naive"

    def fit(self, train: pd.DataFrame, seed: int) -> Self:
        return self

    def predict(
        self, X: pd.DataFrame, history: pd.DataFrame | None = None
    ) -> np.ndarray:
        return np.zeros(len(X))

    def save(self, dir: Path) -> None:
        (dir / "params.json").write_text(json.dumps({}))

    @classmethod
    def load(cls, dir: Path) -> Self:
        return cls()
