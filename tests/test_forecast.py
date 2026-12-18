import math
from datetime import UTC, datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from conftest import make_prices

from goldpred.calendar import next_session
from goldpred.config import Config
from goldpred.features import build_features
from goldpred.forecast import make_forecast_rows
from goldpred.forecast_log import LOG_COLUMNS, append_rows, read_log, verify_chain
from goldpred.models import Model
from goldpred.train import load_models, train_all

CFG = Config(
    gold_ticker="GC=F",
    exog={},
    start="2022-01-01",
    horizon=1,
    seed=7,
    headline_model="ridge",
    models=["naive", "drift", "v1_linear", "ridge", "lgbm"],
)
RUN = datetime(2026, 12, 17, 22, 41, 5, tzinfo=UTC)


def _setup(tmp_path: Path, cfg: Config = CFG, n: int = 300):
    feats = build_features(make_prices(n))
    train_all(feats, cfg, tmp_path, "abc123")
    return feats, load_models(tmp_path, cfg.models)


def test_one_row_per_model_from_last_row(tmp_path: Path):
    feats, models = _setup(tmp_path)
    rows = make_forecast_rows(feats, models, CFG, RUN, "abc123")
    assert [r["model"] for r in rows] == CFG.models
    last = feats.index[-1]
    for r in rows:
        assert set(r) == set(LOG_COLUMNS) - {"prev_hash", "row_hash"}
        assert r["as_of_date"] == last.date().isoformat()
        assert r["run_utc"] == "2026-12-17T22:41:05Z"
        assert r["horizon"] == "1"
        assert r["git_sha"] == "abc123"
        assert r["model_version"] == models[r["model"]][1]["trained_through"]
        assert r["last_close"] == f"{feats['close'].iloc[-1]:.4f}"


def test_friday_targets_monday(tmp_path: Path):
    feats, models = _setup(tmp_path)
    feats = feats.copy()
    # Re-date so the last row is Friday 2026-12-18 (no holiday on Monday 12-21).
    # The synthetic history's own last Friday, 2023-02-17, is followed by
    # Presidents' Day, so it would correctly target Tuesday instead.
    feats.index = pd.bdate_range(end="2026-12-18", periods=len(feats), name="Date")
    rows = make_forecast_rows(feats, models, CFG, RUN, "abc123")
    assert pd.Timestamp(rows[0]["as_of_date"]).weekday() == 4
    assert pd.Timestamp(rows[0]["target_date"]).weekday() == 0
    assert (
        pd.Timestamp(rows[0]["target_date"]) - pd.Timestamp(rows[0]["as_of_date"])
    ).days == 3


def test_horizon_uses_business_days(tmp_path: Path):
    cfg = Config(**{**CFG.__dict__, "horizon": 5})
    feats, models = _setup(tmp_path, cfg)
    rows = make_forecast_rows(feats, models, cfg, RUN, "abc123")
    assert rows[0]["horizon"] == "5"
    expected = next_session(feats.index[-1].date(), 5)
    assert rows[0]["target_date"] == expected.isoformat()


def test_target_date_skips_exchange_holidays(tmp_path: Path):
    feats, models = _setup(tmp_path)
    feats = feats.copy()
    # Re-date the history so the last row is Thursday 2026-12-24.
    feats.index = pd.bdate_range(end="2026-12-24", periods=len(feats), name="Date")
    rows = make_forecast_rows(feats, models, CFG, RUN, "abc123")
    assert rows[0]["as_of_date"] == "2026-12-24"
    assert rows[0]["target_date"] == "2026-12-28"


def test_pred_price_matches_return(tmp_path: Path):
    feats, models = _setup(tmp_path)
    for r in make_forecast_rows(feats, models, CFG, RUN, "abc123"):
        assert r["pred_return"] == f"{float(r['pred_return']):.8f}"
        expected = float(r["last_close"]) * math.exp(float(r["pred_return"]))
        assert abs(float(r["pred_price"]) - expected) < 0.01


def test_rows_are_accepted_by_append_rows(tmp_path: Path):
    feats, models = _setup(tmp_path / "m")
    rows = make_forecast_rows(feats, models, CFG, RUN, "abc123")
    log = tmp_path / "log.csv"
    assert append_rows(log, rows) == len(models)
    verify_chain(read_log(log))


class _Stub(Model):
    def __init__(self, value: float) -> None:
        self.value = value

    def fit(self, train, seed):
        return self

    def predict(self, X, history=None):
        return np.full(len(X), self.value)

    def save(self, dir):
        pass

    @classmethod
    def load(cls, dir):
        return cls(0.0)


def test_non_finite_prediction_raises(tmp_path: Path):
    feats, models = _setup(tmp_path)
    models = {**models, "bad": (_Stub(float("nan")), {"trained_through": "x"})}
    with pytest.raises(ValueError, match="non-finite forecast for bad"):
        make_forecast_rows(feats, models, CFG, RUN, "abc123")
    models["bad"] = (_Stub(float("inf")), {"trained_through": "x"})
    with pytest.raises(ValueError, match="non-finite forecast for bad"):
        make_forecast_rows(feats, models, CFG, RUN, "abc123")


def test_run_utc_converted_from_offset(tmp_path: Path):
    feats, models = _setup(tmp_path)
    run = datetime(2026, 12, 18, 5, 41, 5, tzinfo=timezone(timedelta(hours=7)))
    rows = make_forecast_rows(feats, models, CFG, run, "abc123")
    assert rows[0]["run_utc"] == "2026-12-17T22:41:05Z"


def test_naive_run_utc_rejected(tmp_path: Path):
    feats, models = _setup(tmp_path)
    with pytest.raises(ValueError, match="timezone-aware"):
        make_forecast_rows(feats, models, CFG, datetime(2026, 12, 17), "abc123")


def test_pred_price_exact_format(tmp_path: Path):
    feats, _ = _setup(tmp_path)
    models = {"stub": (_Stub(0.123456789), {"trained_through": "x"})}
    (r,) = make_forecast_rows(feats, models, CFG, RUN, "abc123")
    last_close = float(feats["close"].iloc[-1])
    assert r["pred_return"] == "0.12345679"
    assert r["pred_price"] == f"{last_close * math.exp(0.123456789):.4f}"


class _Recorder(_Stub):
    def predict(self, X, history=None):
        self.X, self.history = X, history
        return super().predict(X, history)


def test_history_is_prior_rows_and_x_is_last_row_without_target(tmp_path: Path):
    feats, _ = _setup(tmp_path)
    rec = _Recorder(0.01)
    make_forecast_rows(feats, {"rec": (rec, {"trained_through": "x"})}, CFG, RUN, "a")
    pd.testing.assert_frame_equal(rec.history, feats.iloc[:-1].drop(columns="target"))
    pd.testing.assert_frame_equal(rec.X, feats.iloc[[-1]].drop(columns="target"))
