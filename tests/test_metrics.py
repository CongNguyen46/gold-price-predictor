import numpy as np
import pandas as pd
import pytest
import scipy.stats

from goldpred.metrics import (
    METRIC_COLUMNS,
    PRED_COLUMNS,
    diebold_mariano,
    metrics_table,
)


def _preds(rows):
    """rows: (date, model, last_close, pred_return, actual_return)."""
    recs = [
        {
            "date": pd.Timestamp(d),
            "model": m,
            "refit_date": pd.Timestamp("2020-01-01"),
            "last_close": lc,
            "pred_return": pr,
            "actual_return": ar,
            "pred_price": lc * np.exp(pr),
            "actual_price": lc * np.exp(ar),
        }
        for d, m, lc, pr, ar in rows
    ]
    return pd.DataFrame(recs, columns=PRED_COLUMNS)


def test_dm_matches_hand_computation():
    lm = np.array([1.0, 2.0, 3.0, 4.0])
    ln = np.array([2.0, 2.0, 2.0, 2.0])
    # d = [-1, 0, 1, 2], mean 0.5, gamma0 = 1.25, T = 4
    dm = 0.5 / np.sqrt(1.25 / 4)
    stat, p = diebold_mariano(lm, ln)
    assert stat == pytest.approx(dm * np.sqrt(3 / 4))
    assert p == pytest.approx(
        2 * (1 - scipy.stats.t.cdf(abs(dm * np.sqrt(3 / 4)), df=3))
    )


def test_dm_degenerate_cases_are_nan():
    assert all(np.isnan(diebold_mariano(np.ones(5), np.ones(5))))  # zero variance
    assert all(np.isnan(diebold_mariano(np.array([1.0]), np.array([2.0]))))  # T < 2


def test_metrics_table_hand_values():
    rows = []
    for d, ar in [("2024-01-02", 0.02), ("2024-01-03", -0.01)]:
        rows.append((d, "naive", 100.0, 0.0, ar))
        rows.append((d, "m", 100.0, 0.01, ar))
    out = metrics_table(_preds(rows))
    assert list(out.columns) == METRIC_COLUMNS
    m = out[out["model"] == "m"].iloc[0]
    p = 100 * np.exp(0.01)
    a = 100 * np.exp(np.array([0.02, -0.01]))
    err = np.abs(p - a)
    naive_err = np.abs(100.0 - a)
    assert m["n"] == 2
    assert m["mae"] == pytest.approx(err.mean())
    assert m["rmse"] == pytest.approx(np.sqrt((err**2).mean()))
    assert m["mape"] == pytest.approx((err / a).mean() * 100)
    assert m["hit_rate"] == pytest.approx(0.5)
    assert m["mae_ratio_vs_naive"] == pytest.approx(err.mean() / naive_err.mean())
    exp_stat, exp_p = diebold_mariano(err, naive_err)
    assert m["dm_stat"] == pytest.approx(exp_stat)
    assert m["dm_pvalue"] == pytest.approx(exp_p)
    n = out[out["model"] == "naive"].iloc[0]
    assert n["n"] == 2
    assert np.isnan(n["hit_rate"])
    assert np.isnan(n["mae_ratio_vs_naive"])
    assert np.isnan(n["dm_stat"]) and np.isnan(n["dm_pvalue"])


def test_metrics_table_ratio_uses_only_dates_naive_has():
    rows = [
        ("2024-01-02", "naive", 100.0, 0.0, 0.01),
        ("2024-01-03", "naive", 100.0, 0.0, 0.01),
        ("2024-01-02", "m", 100.0, 0.005, 0.01),
        ("2024-01-03", "m", 100.0, 0.005, 0.01),
        ("2024-01-04", "m", 100.0, 0.5, 0.01),  # naive lacks this date
    ]
    out = metrics_table(_preds(rows))
    m = out[out["model"] == "m"].iloc[0]
    a = 100 * np.exp(0.01)
    shared_ratio = abs(100 * np.exp(0.005) - a) / abs(100.0 - a)
    assert m["n"] == 3
    assert m["mae_ratio_vs_naive"] == pytest.approx(shared_ratio)


def test_metrics_table_without_naive_gives_nan_ratio_and_dm():
    out = metrics_table(_preds([("2024-01-02", "m", 100.0, 0.01, 0.02)]))
    assert np.isnan(out.iloc[0]["mae_ratio_vs_naive"])
    assert np.isnan(out.iloc[0]["dm_stat"])


def test_metrics_table_sorted_by_mae_then_name():
    rows = []
    for d in ["2024-01-02", "2024-01-03"]:
        rows.append((d, "naive", 100.0, 0.0, 0.01))
        rows.append((d, "b", 100.0, 0.009, 0.01))
        rows.append((d, "a", 100.0, 0.009, 0.01))  # ties with b
        rows.append((d, "c", 100.0, 0.01, 0.01))  # best
    out = metrics_table(_preds(rows))
    assert list(out["model"]) == ["c", "a", "b", "naive"]


def test_with_target_dates_uses_next_distinct_date_and_drops_last():
    import pandas as pd

    from goldpred.metrics import with_target_dates

    d = pd.to_datetime(["2026-12-01", "2026-12-02", "2026-12-04"])
    preds = pd.DataFrame({"date": list(d) * 2, "model": ["a"] * 3 + ["b"] * 3})
    out = with_target_dates(preds)
    assert len(out) == 4
    assert list(out["target"].drop_duplicates()) == list(d[1:])
    assert out["date"].max() == d[1]
