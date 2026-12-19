import math

import pandas as pd
import pytest

from goldpred.forecast_log import LOG_COLUMNS
from goldpred.score import (
    SCORE_COLUMNS,
    SUMMARY_COLUMNS,
    score_forecasts,
    summarise_scores,
)


def _log(rows):
    recs = []
    for as_of, target, model, pred_return, pred_price, last_close in rows:
        recs.append(
            {
                "run_utc": "2026-01-01T00:00:00Z",
                "as_of_date": as_of,
                "target_date": target,
                "horizon": "1",
                "model": model,
                "model_version": "v1",
                "pred_return": pred_return,
                "pred_price": pred_price,
                "last_close": last_close,
                "git_sha": "abc",
                "prev_hash": "",
                "row_hash": "",
            }
        )
    return pd.DataFrame(recs, columns=LOG_COLUMNS, dtype=str)


def _prices(data):
    idx = pd.DatetimeIndex(list(data), name="Date")
    return pd.DataFrame({"close": [float(v) for v in data.values()]}, index=idx)


def test_actual_is_first_close_after_as_of_across_holiday():
    log = _log([("2026-12-24", "2026-12-25", "ridge", "0.01", "101.0", "100.0")])
    prices = _prices({"2026-12-24": 100.0, "2026-12-26": 102.0, "2026-12-28": 110.0})
    out = score_forecasts(log, prices)
    assert len(out) == 1
    assert out.loc[0, "actual_date"] == pd.Timestamp("2026-12-26")
    assert out.loc[0, "actual_price"] == 102.0


def test_unscored_when_no_later_close():
    log = _log([("2026-12-24", "2026-12-25", "ridge", "0.01", "101.0", "100.0")])
    prices = _prices({"2026-12-23": 99.0, "2026-12-24": 100.0})
    out = score_forecasts(log, prices)
    assert out.empty
    assert list(out.columns) == SCORE_COLUMNS


def test_empty_log_scores_to_empty_frames():
    log = pd.DataFrame(columns=LOG_COLUMNS, dtype=str)
    prices = _prices({"2026-12-24": 100.0})
    scores = score_forecasts(log, prices)
    assert scores.empty and list(scores.columns) == SCORE_COLUMNS
    summary = summarise_scores(scores)
    assert summary.empty and list(summary.columns) == SUMMARY_COLUMNS


def test_naive_ratio_is_one_and_hit_rate_nan():
    log = _log(
        [
            ("2026-01-05", "2026-01-06", "naive", "0.0", "100.0", "100.0"),
            ("2026-01-06", "2026-01-07", "naive", "0.0", "101.0", "101.0"),
        ]
    )
    prices = _prices({"2026-01-05": 100.0, "2026-01-06": 101.0, "2026-01-07": 103.0})
    summary = summarise_scores(score_forecasts(log, prices)).set_index("model")
    assert summary.loc["naive", "mae_ratio_vs_naive"] == pytest.approx(1.0)
    assert math.isnan(summary.loc["naive", "hit_rate"])


def test_metrics_match_hand_computed():
    log = _log(
        [
            ("2026-01-05", "2026-01-06", "naive", "0.0", "100.0", "100.0"),
            ("2026-01-06", "2026-01-07", "naive", "0.0", "104.0", "104.0"),
            ("2026-01-05", "2026-01-06", "ridge", "0.02", "102.0", "100.0"),
            ("2026-01-06", "2026-01-07", "ridge", "-0.01", "103.0", "104.0"),
        ]
    )
    prices = _prices({"2026-01-05": 100.0, "2026-01-06": 104.0, "2026-01-07": 105.0})
    scores = score_forecasts(log, prices)
    assert len(scores) == 4
    r = scores[(scores.model == "ridge")].sort_values("as_of_date").reset_index(drop=True)
    # day 1: actual 104 vs pred 102 -> err 2, hit (up/up); day 2: actual 105 vs 103 -> err 2, miss
    assert r["abs_error"].tolist() == pytest.approx([2.0, 2.0])
    assert r["pct_error"].tolist() == pytest.approx([2 / 104, 2 / 105])
    assert r["direction_hit"].tolist() == [1.0, 0.0]
    s = summarise_scores(scores).set_index("model")
    assert s.loc["ridge", "n"] == 2
    assert s.loc["ridge", "mae"] == pytest.approx(2.0)
    assert s.loc["ridge", "rmse"] == pytest.approx(2.0)
    assert s.loc["ridge", "mape"] == pytest.approx((2 / 104 + 2 / 105) / 2 * 100)
    assert s.loc["ridge", "hit_rate"] == pytest.approx(0.5)
    # naive abs errors: 4 and 1 -> MAE 2.5; ratio = 2.0 / 2.5
    assert s.loc["naive", "mae"] == pytest.approx(2.5)
    assert s.loc["ridge", "mae_ratio_vs_naive"] == pytest.approx(0.8)
    assert list(summarise_scores(scores)["model"]) == ["ridge", "naive"]


def _dates(n):
    days = pd.bdate_range("2026-01-05", periods=n + 1)
    return [(days[i].date().isoformat(), days[i + 1].date().isoformat()) for i in range(n)]


def _rows(model, dates, err):
    """Forecasts off by ``err`` against flat prices of 100."""
    return [(a, t, model, "0.01", str(100.0 + err), "100.0") for a, t in dates]


def _flat_prices(dates):
    days = sorted({d for pair in dates for d in pair})
    return _prices({d: 100.0 for d in days})


def test_summary_lists_short_records_last():
    dates = _dates(25)
    rows = (
        _rows("naive", dates, 5.0)
        + _rows("ridge", dates, 4.0)
        + _rows("fresh", dates[-2:], 0.1)
    )
    s = summarise_scores(score_forecasts(_log(rows), _flat_prices(dates)))
    assert list(s["model"]) == ["ridge", "naive", "fresh"]
    assert s.set_index("model").loc["fresh", "mae"] < 1.0  # smallest MAE, still last


def test_summary_orders_by_ratio_not_mae():
    dates = _dates(30)
    rows = (
        _rows("naive", dates[:25], 5.0)
        + _rows("b", dates, 4.0)  # ratio 0.8, MAE 4.0
        # a: ratio 0.9 on the dates naive has, plus 5 exact days naive lacks
        + _rows("a", dates[:25], 4.5)
        + _rows("a", dates[25:], 0.0)
    )
    s = summarise_scores(score_forecasts(_log(rows), _flat_prices(dates)))
    t = s.set_index("model")
    assert t.loc["a", "mae"] < t.loc["b", "mae"]
    assert list(s["model"]) == ["b", "a", "naive"]
