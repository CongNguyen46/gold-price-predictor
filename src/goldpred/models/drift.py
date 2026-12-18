import json
from pathlib import Path
from typing import ClassVar, Self

import numpy as np
import pandas as pd

from goldpred.models.base import Model


class DriftModel(Model):
    """Predicts the mean training log return."""

    name: ClassVar[str] = "drift"

    def __init__(self, drift: float = 0.0) -> None:
        self.drift = drift

    def fit(self, train: pd.DataFrame, seed: int) -> Self:
        self.drift = float(train["target"].mean())
        return self

    def predict(
        self, X: pd.DataFrame, history: pd.DataFrame | None = None
    ) -> np.ndarray:
        return np.full(len(X), self.drift)

    def save(self, dir: Path) -> None:
        (dir / "params.json").write_text(json.dumps({"drift": self.drift}))

    @classmethod
    def load(cls, dir: Path) -> Self:
        return cls(json.loads((dir / "params.json").read_text())["drift"])
