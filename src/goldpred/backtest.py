"""Expanding-window walk-forward backtest."""

from collections.abc import Mapping

import numpy as np
import pandas as pd

from goldpred.config import Config
from goldpred.metrics import PRED_COLUMNS
from goldpred.models import REGISTRY, Model


def walk_forward(
    features: pd.DataFrame,
    cfg: Config,
    registry: Mapping[str, type[Model]] = REGISTRY,
) -> pd.DataFrame:
    """Refit every `refit_every` test days on rows strictly before the block start."""
    bt = cfg.backtest
    if bt.refit_every < 1:
        raise ValueError(f"backtest.refit_every must be >= 1, got {bt.refit_every}")
    labelled = features.dropna(subset=["target"])
    test_dates = labelled.index[labelled.index >= pd.Timestamp(bt.test_start)]
    if len(test_dates) == 0:
        raise ValueError(
            f"No test dates: backtest.test_start={bt.test_start} is after the last "
            "feature row with a target"
        )
    n_train = int((labelled.index < test_dates[0]).sum())
    if n_train < bt.min_train_rows:
        raise ValueError(
            f"Only {n_train} training rows before test_start={bt.test_start}; "
            f"backtest.min_train_rows is {bt.min_train_rows}"
        )

    frames: list[pd.DataFrame] = []
    for i in range(0, len(test_dates), bt.refit_every):
        block = test_dates[i : i + bt.refit_every]
        start = block[0]
        train = labelled[labelled.index < start]
        X = labelled.loc[block]
        history = features[features.index < start].drop(columns="target")
        for name in cfg.models:
            model = registry[name]().fit(train, cfg.seed)
            pred = np.asarray(
                model.predict(X.drop(columns="target"), history), dtype=float
            )
            last_close = X["close_lag_0"].to_numpy(dtype=float)
            actual = X["target"].to_numpy(dtype=float)
            frames.append(
                pd.DataFrame(
                    {
                        "date": [d.date().isoformat() for d in block],
                        "model": name,
                        "refit_date": start.date().isoformat(),
                        "last_close": last_close,
                        "pred_return": pred,
                        "actual_return": actual,
                        "pred_price": last_close * np.exp(pred),
                        "actual_price": last_close * np.exp(actual),
                    }
                )
            )
    out = pd.concat(frames, ignore_index=True)
    return out.sort_values(["date", "model"], kind="stable").reset_index(drop=True)[
        PRED_COLUMNS
    ]
