import dataclasses
import itertools
from typing import ClassVar

import numpy as np
import pandas as pd
import pytest
from conftest import make_prices

from goldpred.backtest import walk_forward
from goldpred.config import BacktestConfig, Config
from goldpred.features import build_features
from goldpred.metrics import PRED_COLUMNS
from goldpred.models import REGISTRY
from goldpred.models.base import Model
from goldpred.models.lstm import LstmModel

CFG = Config(
    gold_ticker="GC=F",
    exog={},
    start="2022-01-01",
    horizon=1,
    seed=0,
    headline_model="ridge",
    models=["naive", "drift", "ridge"],
    backtest=BacktestConfig(
        test_start="2022-09-01", refit_every=21, min_train_rows=100
    ),
)


@pytest.fixture(scope="module")
def features() -> pd.DataFrame:
    return build_features(make_prices(300))


def _test_dates(features: pd.DataFrame, start: str = "2022-09-01"):
    return features[(features.index >= start) & features["target"].notna()].index


def test_blocks_and_rows(features):
    p = walk_forward(features, CFG)
    assert list(p.columns) == PRED_COLUMNS
    dates = _test_dates(features)
    assert list(p["date"].unique()) == [d.date().isoformat() for d in dates]
    assert p.groupby("model").size().to_dict() == {m: len(dates) for m in CFG.models}
    refits = sorted(p["refit_date"].unique())
    assert refits == [d.date().isoformat() for d in dates[::21]]
    assert p.equals(p.sort_values(["date", "model"]).reset_index(drop=True))


class SpyModel(Model):
    name = "spy"
    fits: ClassVar[list[tuple[pd.Timestamp, int, bool]]] = []
    predicts: ClassVar[list[pd.Timestamp]] = []
    histories: ClassVar[list[pd.Timestamp]] = []

    def fit(self, train, seed):
        SpyModel.fits.append(
            (train.index.max(), len(train), bool(train["target"].notna().all()))
        )
        return self

    def predict(self, X, history=None):
        assert "target" not in X.columns, "target leaked into predict"
        assert history is not None and len(history) > 0
        assert "target" not in history.columns, "target leaked into history"
        assert history.index.max() < X.index.min()
        SpyModel.predicts.append(X.index.min())
        SpyModel.histories.append(history.index.max())
        return np.zeros(len(X))

    def save(self, dir): ...

    @classmethod
    def load(cls, dir): ...


def test_no_training_row_on_or_after_block_start(features):
    SpyModel.fits, SpyModel.predicts, SpyModel.histories = [], [], []
    cfg = Config(**{**CFG.__dict__, "models": ["spy"]})
    walk_forward(features, cfg, registry={"spy": SpyModel})
    for first_pred, hist_end in zip(SpyModel.predicts, SpyModel.histories, strict=True):
        # History ends at the row right before the block start.
        assert hist_end == features.index[features.index < first_pred][-1]
    assert len(SpyModel.fits) == len(SpyModel.predicts) > 1
    for (max_train, _, all_target), first_pred in zip(
        SpyModel.fits, SpyModel.predicts, strict=True
    ):
        assert max_train < first_pred
        assert all_target
    sizes = [n for _, n, _ in SpyModel.fits]
    assert all(b > a for a, b in itertools.pairwise(sizes))


def test_prices_and_returns_are_consistent(features):
    p = walk_forward(features, CFG)
    d = pd.to_datetime(p["date"])
    np.testing.assert_array_equal(
        p["actual_return"].to_numpy(), features.loc[d, "target"].to_numpy()
    )
    np.testing.assert_array_equal(
        p["last_close"].to_numpy(), features.loc[d, "close_lag_0"].to_numpy()
    )
    np.testing.assert_allclose(
        p["pred_price"], p["last_close"] * np.exp(p["pred_return"])
    )
    np.testing.assert_allclose(
        p["actual_price"], p["last_close"] * np.exp(p["actual_return"])
    )
    assert (p.loc[p["model"] == "naive", "pred_return"] == 0).all()


def test_future_rows_do_not_change_earlier_predictions(features):
    base = walk_forward(features, CFG)
    third = sorted(base["refit_date"].unique())[2]
    altered = features.copy()
    later = altered.index > pd.Timestamp(third)
    altered.loc[later, :] = altered.loc[later, :] * 1.7
    other = walk_forward(altered, CFG)
    pd.testing.assert_frame_equal(
        base[base["date"] < third].reset_index(drop=True),
        other[other["date"] < third].reset_index(drop=True),
    )


def test_too_little_history_raises(features):
    cfg = Config(
        **{
            **CFG.__dict__,
            "backtest": BacktestConfig(test_start="2022-09-01", min_train_rows=10_000),
        }
    )
    with pytest.raises(ValueError, match="min_train_rows"):
        walk_forward(features, cfg)


def test_empty_test_period_raises(features):
    cfg = Config(
        **{
            **CFG.__dict__,
            "backtest": BacktestConfig(test_start="2030-01-01", min_train_rows=100),
        }
    )
    with pytest.raises(ValueError, match="test_start"):
        walk_forward(features, cfg)


def test_deterministic(features):
    pd.testing.assert_frame_equal(
        walk_forward(features, CFG), walk_forward(features, CFG)
    )


def test_default_registry_has_models():
    assert set(CFG.models) <= set(REGISTRY)


def test_walk_forward_with_tiny_lstm(features):
    class Tiny(LstmModel):
        def __init__(self, **kw):
            super().__init__(
                **{**kw, "window": 5, "hidden": 4, "max_epochs": 2, "patience": 1, "batch_size": 32}
            )

    registry = {"naive": REGISTRY["naive"], "lstm": Tiny}
    cfg = dataclasses.replace(CFG, models=["naive", "lstm"])
    p = walk_forward(features, cfg, registry)
    n = len(_test_dates(features))
    counts = p.groupby("model").size().to_dict()
    assert counts == {"naive": n, "lstm": n}
    assert np.isfinite(p["pred_return"]).all()
    pd.testing.assert_frame_equal(p, walk_forward(features, cfg, registry))
