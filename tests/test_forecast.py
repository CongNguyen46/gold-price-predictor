import math
from datetime import UTC, datetime
from pathlib import Path

import pandas as pd
from conftest import make_prices

from goldpred.config import Config
from goldpred.features import build_features
from goldpred.forecast import make_forecast_rows
from goldpred.forecast_log import LOG_COLUMNS, append_rows, read_log, verify_chain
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
    feats = feats.iloc[:-1]
    while feats.index[-1].weekday() != 4:
        feats = feats.iloc[:-1]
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
    expected = feats.index[-1] + pd.offsets.BDay(5)
    assert rows[0]["target_date"] == expected.date().isoformat()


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
