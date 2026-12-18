"""One-layer LSTM over the last `window` days of features.

Leakage rules (v1 fit its scaler on the whole series; this does not):
- the feature scaler and the target mean/std are fit on the training rows only;
- the window ending at row i covers rows i-window+1 .. i and is labelled target[i];
- validation is the latest windows in time order, training uses only earlier ones;
- predict builds each window from `history` and X rows up to the predicted row,
  never from a later X row, and never reads a `target` column.
"""

import copy
import json
import math
from pathlib import Path
from typing import ClassVar, Self

import joblib
import numpy as np
import pandas as pd
import torch
from numpy.lib.stride_tricks import sliding_window_view
from sklearn.preprocessing import StandardScaler
from torch import nn

from goldpred.features import FEATURE_COLUMNS
from goldpred.models.base import Model

MIN_EXTRA_ROWS = 10


class _Net(nn.Module):
    def __init__(self, n_features: int, hidden: int) -> None:
        super().__init__()
        self.lstm = nn.LSTM(n_features, hidden, batch_first=True)
        self.head = nn.Linear(hidden, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out, _ = self.lstm(x)
        return self.head(out[:, -1, :]).squeeze(-1)


def _deterministic() -> None:
    torch.use_deterministic_algorithms(True)
    torch.set_num_threads(1)


def _windows(values: np.ndarray, window: int) -> np.ndarray:
    """(n, f) rows -> (n - window + 1, window, f); window k ends at row k + window - 1."""
    w = sliding_window_view(values, window, axis=0)  # (n_w, f, window)
    return np.ascontiguousarray(w.transpose(0, 2, 1), dtype=np.float32)


class LstmModel(Model):
    name: ClassVar[str] = "lstm"
    feature_columns: ClassVar[list[str]] = FEATURE_COLUMNS

    def __init__(
        self,
        window: int = 30,
        hidden: int = 32,
        max_epochs: int = 50,
        patience: int = 5,
        batch_size: int = 64,
        lr: float = 1e-3,
        val_fraction: float = 0.1,
    ) -> None:
        self.window = window
        self.hidden = hidden
        self.max_epochs = max_epochs
        self.patience = patience
        self.batch_size = batch_size
        self.lr = lr
        self.val_fraction = val_fraction
        self.net: _Net | None = None

    def _params(self) -> dict:
        return {
            "window": self.window,
            "hidden": self.hidden,
            "max_epochs": self.max_epochs,
            "patience": self.patience,
            "batch_size": self.batch_size,
            "lr": self.lr,
            "val_fraction": self.val_fraction,
        }

    def fit(self, train: pd.DataFrame, seed: int) -> Self:
        if len(train) < self.window + MIN_EXTRA_ROWS:
            raise ValueError(
                f"LSTM needs at least window + {MIN_EXTRA_ROWS} = "
                f"{self.window + MIN_EXTRA_ROWS} training rows to form windows, "
                f"got {len(train)}"
            )
        _deterministic()
        torch.manual_seed(seed)
        gen = torch.Generator().manual_seed(seed)

        # Preprocessing is fit on the training rows only.
        self.scaler = StandardScaler().fit(train[FEATURE_COLUMNS].to_numpy())
        target = train["target"].to_numpy(dtype=float)
        self.target_mean = float(target.mean())
        self.target_std = float(target.std())
        if self.target_std == 0.0:
            self.target_std = 1.0

        x = self.scaler.transform(train[FEATURE_COLUMNS].to_numpy())
        windows = _windows(x, self.window)
        labels = ((target - self.target_mean) / self.target_std)[self.window - 1 :]
        n_windows = len(windows)

        # Validation = the latest windows in time order; training = the earlier ones.
        self.n_val_windows = math.ceil(self.val_fraction * n_windows)
        self.n_train_windows = n_windows - self.n_val_windows
        if self.n_val_windows < 1 or self.n_train_windows < 1:
            raise ValueError(
                f"val_fraction={self.val_fraction} leaves no training or validation "
                f"windows out of {n_windows}"
            )
        first_end = self.window - 1
        self.train_end = train.index[first_end + self.n_train_windows - 1]
        self.val_start = train.index[first_end + self.n_train_windows]

        xt = torch.from_numpy(windows)
        yt = torch.from_numpy(labels.astype(np.float32))
        x_tr, y_tr = xt[: self.n_train_windows], yt[: self.n_train_windows]
        self._x_val, self._y_val = (
            xt[self.n_train_windows :],
            yt[self.n_train_windows :],
        )

        self.net = _Net(len(FEATURE_COLUMNS), self.hidden)
        opt = torch.optim.Adam(self.net.parameters(), lr=self.lr)
        loss_fn = nn.MSELoss()

        best_loss = math.inf
        best_state = copy.deepcopy(self.net.state_dict())
        bad_epochs = 0
        epochs = 0
        for _ in range(self.max_epochs):
            epochs += 1
            self.net.train()
            order = torch.randperm(self.n_train_windows, generator=gen)
            for start in range(0, self.n_train_windows, self.batch_size):
                idx = order[start : start + self.batch_size]
                opt.zero_grad()
                loss = loss_fn(self.net(x_tr[idx]), y_tr[idx])
                loss.backward()
                opt.step()
            val_loss = self._val_loss()
            if val_loss < best_loss:
                best_loss = val_loss
                best_state = copy.deepcopy(self.net.state_dict())
                bad_epochs = 0
            else:
                bad_epochs += 1
                if bad_epochs >= self.patience:
                    break

        self.net.load_state_dict(best_state)
        self.net.eval()
        self.epochs_trained = epochs
        self.best_val_loss = float(best_loss)
        return self

    def _val_loss(self) -> float:
        """MSE on the validation windows, in standardised target units."""
        assert self.net is not None, "model is not fitted"
        self.net.eval()
        with torch.no_grad():
            pred = self.net(self._x_val)
            return float(nn.functional.mse_loss(pred, self._y_val))

    def predict(
        self, X: pd.DataFrame, history: pd.DataFrame | None = None
    ) -> np.ndarray:
        assert self.net is not None, "model is not fitted"
        need = self.window - 1
        if history is None or len(history) < need:
            got = 0 if history is None else len(history)
            raise ValueError(
                f"LSTM predict needs at least window - 1 = {need} history rows "
                f"before X, got {got}"
            )
        if len(X) == 0:
            return np.empty(0, dtype=float)
        if len(history) and history.index[-1] >= X.index[0]:
            raise ValueError("history must be dated strictly before X.index[0]")
        _deterministic()

        past = history[FEATURE_COLUMNS].iloc[len(history) - need :]
        rows = np.concatenate(
            [past.to_numpy(dtype=float), X[FEATURE_COLUMNS].to_numpy(dtype=float)]
        )
        # Window k ends at X row k, so no window ever reaches a later X row.
        windows = _windows(self.scaler.transform(rows), self.window)
        self.net.eval()
        # One window per forward pass: batched float32 kernels round differently with
        # batch size, and this keeps a 1-row live forecast bit-identical to the
        # backtest's value for the same window.
        with torch.no_grad():
            out = np.array(
                [float(self.net(torch.from_numpy(w[None]))[0]) for w in windows]
            )
        return out * self.target_std + self.target_mean

    def hyperparameters(self) -> dict:
        assert self.net is not None, "model is not fitted"
        return {
            **self._params(),
            "epochs_trained": self.epochs_trained,
            "best_val_loss": self.best_val_loss,
        }

    def save(self, dir: Path) -> None:
        assert self.net is not None, "model is not fitted"
        torch.save(self.net.state_dict(), dir / "model.pt")
        joblib.dump(
            {
                "scaler": self.scaler,
                "target_mean": self.target_mean,
                "target_std": self.target_std,
            },
            dir / "scaler.joblib",
        )
        params = {
            **self._params(),
            "n_features": len(FEATURE_COLUMNS),
            "epochs_trained": self.epochs_trained,
            "best_val_loss": self.best_val_loss,
        }
        (dir / "params.json").write_text(json.dumps(params, indent=2))

    @classmethod
    def load(cls, dir: Path) -> Self:
        params = json.loads((dir / "params.json").read_text())
        n_features = params.pop("n_features")
        if n_features != len(FEATURE_COLUMNS):
            raise ValueError(
                f"saved LSTM was trained with n_features={n_features} but the code "
                f"has {len(FEATURE_COLUMNS)} features; retrain the models"
            )
        epochs_trained = params.pop("epochs_trained")
        best_val_loss = params.pop("best_val_loss")
        m = cls(**params)
        m.epochs_trained = epochs_trained
        m.best_val_loss = best_val_loss
        # joblib, like every other model here: it only loads this repo's own models/.
        stats = joblib.load(dir / "scaler.joblib")
        m.scaler = stats["scaler"]
        m.target_mean = stats["target_mean"]
        m.target_std = stats["target_std"]
        m.net = _Net(n_features, m.hidden)
        m.net.load_state_dict(torch.load(dir / "model.pt", weights_only=True))
        m.net.eval()
        return m
