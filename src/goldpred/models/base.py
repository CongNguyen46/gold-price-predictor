"""Common interface for all forecasting models."""

from abc import ABC, abstractmethod
from pathlib import Path
from typing import ClassVar, Self

import numpy as np
import pandas as pd


class Model(ABC):
    name: ClassVar[str]
    feature_columns: ClassVar[list[str]] = []

    def hyperparameters(self) -> dict:
        """Hyperparameters of the fitted model, recorded in meta.json."""
        return {}

    @abstractmethod
    def fit(self, train: pd.DataFrame, seed: int) -> Self:
        """Fit on rows that all have a non-NaN `target`."""

    @abstractmethod
    def predict(
        self, X: pd.DataFrame, history: pd.DataFrame | None = None
    ) -> np.ndarray:
        """Predicted next-day log returns, one per row.

        `history` holds feature rows (no `target`) dated strictly before
        `X.index[0]`, in time order, for sequence models; others ignore it.
        """

    @abstractmethod
    def save(self, dir: Path) -> None: ...

    @classmethod
    @abstractmethod
    def load(cls, dir: Path) -> Self: ...
