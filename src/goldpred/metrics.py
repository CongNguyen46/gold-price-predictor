"""Backtest metrics on the price scale, plus a Diebold-Mariano test against naive."""

import itertools

import numpy as np
import pandas as pd
from scipy import stats

PRED_COLUMNS = [
    "date",
    "model",
    "refit_date",
    "last_close",
    "pred_return",
    "actual_return",
    "pred_price",
    "actual_price",
]
METRIC_COLUMNS = [
    "model",
    "n",
    "mae",
    "rmse",
    "mape",
    "hit_rate",
    "mae_ratio_vs_naive",
    "dm_stat",
    "dm_pvalue",
]

_NAIVE = "naive"


def diebold_mariano(
    loss_model: np.ndarray, loss_naive: np.ndarray
) -> tuple[float, float]:
    """Diebold-Mariano test (h=1) with the Harvey-Leybourne-Newbold correction.

    ``d = loss_model - loss_naive``; a negative statistic means the model has the
    lower loss. Returns ``(stat, two_sided_pvalue)`` from a Student t with T-1
    degrees of freedom, or ``(nan, nan)`` when T < 2 or the differential has no
    variance.
    """
    d = np.asarray(loss_model, dtype=float) - np.asarray(loss_naive, dtype=float)
    t = len(d)
    if t < 2:
        return np.nan, np.nan
    gamma0 = float(np.mean((d - d.mean()) ** 2))
    if gamma0 == 0:
        return np.nan, np.nan
    stat = float(d.mean() / np.sqrt(gamma0 / t) * np.sqrt((t - 1) / t))
    return stat, float(2 * stats.t.sf(abs(stat), df=t - 1))


def metrics_table(preds: pd.DataFrame) -> pd.DataFrame:
    """Per-model metrics from walk-forward predictions, sorted by MAE then name.

    ``mape`` is in percent. ``hit_rate`` excludes rows with ``pred_return == 0``
    (NaN if none remain). ``mae_ratio_vs_naive`` and the DM test use only the
    dates both the model and naive have, and are NaN for naive itself or when
    naive is absent.
    """
    naive_err = None
    naive = preds[preds["model"] == _NAIVE]
    if not naive.empty:
        naive_err = (naive["pred_price"] - naive["actual_price"]).abs()
        naive_err.index = naive["date"]
    rows = []
    for model, g in preds.groupby("model", sort=False):
        err = (g["pred_price"] - g["actual_price"]).abs()
        ratio = dm_stat = dm_p = np.nan
        if model != _NAIVE and naive_err is not None:
            err_by_date = err.copy()
            err_by_date.index = g["date"]
            common = err_by_date.index.intersection(naive_err.index)
            if len(common):
                e_m = err_by_date.loc[common].to_numpy()
                e_n = naive_err.loc[common].to_numpy()
                if e_n.mean():
                    ratio = e_m.mean() / e_n.mean()
                dm_stat, dm_p = diebold_mariano(e_m, e_n)
        scored = g[g["pred_return"] != 0]
        hit = (
            (np.sign(scored["pred_return"]) == np.sign(scored["actual_return"])).mean()
            if len(scored)
            else np.nan
        )
        rows.append(
            {
                "model": model,
                "n": len(g),
                "mae": err.mean(),
                "rmse": float(np.sqrt((err**2).mean())),
                "mape": (err / g["actual_price"]).mean() * 100,
                "hit_rate": hit,
                "mae_ratio_vs_naive": ratio,
                "dm_stat": dm_stat,
                "dm_pvalue": dm_p,
            }
        )
    return (
        pd.DataFrame(rows, columns=METRIC_COLUMNS)
        .sort_values(["mae", "model"])
        .reset_index(drop=True)
    )


def with_target_dates(preds: pd.DataFrame) -> pd.DataFrame:
    """Add `target`: the trading day each backtest row forecasts.

    `date` in the backtest predictions is the as-of date; the row forecasts the
    next trading day, which is the next distinct date in the file. The last
    date has no known successor, so its rows are dropped.
    """
    dates = sorted(preds["date"].unique())
    nxt = dict(itertools.pairwise(dates))
    out = preds.assign(target=preds["date"].map(nxt))
    return out[out["target"].notna()]
