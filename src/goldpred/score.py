"""Score logged forecasts against realised closes."""

import numpy as np
import pandas as pd

SCORE_COLUMNS = [
    "as_of_date",
    "target_date",
    "model",
    "pred_price",
    "actual_date",
    "actual_price",
    "abs_error",
    "pct_error",
    "direction_hit",
]
SUMMARY_COLUMNS = [
    "model",
    "n",
    "mae",
    "rmse",
    "mape",
    "mae_ratio_vs_naive",
    "hit_rate",
]

RATIO_COLUMNS = ["as_of_date", "model", "n", "ratio"]

_NAIVE = "naive"
MIN_SCORED_DAYS = 20


def _empty_scores() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "as_of_date": pd.Series(dtype="datetime64[ns]"),
            "target_date": pd.Series(dtype="datetime64[ns]"),
            "model": pd.Series(dtype=object),
            "pred_price": pd.Series(dtype=float),
            "actual_date": pd.Series(dtype="datetime64[ns]"),
            "actual_price": pd.Series(dtype=float),
            "abs_error": pd.Series(dtype=float),
            "pct_error": pd.Series(dtype=float),
            "direction_hit": pd.Series(dtype=float),
        },
        columns=SCORE_COLUMNS,
    )


def score_forecasts(log: pd.DataFrame, prices: pd.DataFrame) -> pd.DataFrame:
    """Score each logged forecast against the first close strictly after its as_of_date.

    Forecasts with no such close yet are excluded. Duplicate (as_of_date, model,
    horizon) rows are all kept. ``pct_error`` is ``abs_error / actual_price`` as a
    fraction. ``direction_hit`` is 1.0/0.0 comparing sign(pred_return) with
    sign(ln(actual_price / last_close)), and NaN when pred_return == 0.
    """
    if log.empty:
        return _empty_scores()
    closes = prices["close"].sort_index()
    as_of = pd.to_datetime(log["as_of_date"]).to_numpy()
    pos = closes.index.searchsorted(as_of, side="right")
    found = pos < len(closes)
    if not found.any():
        return _empty_scores()
    sel = log[found]
    pos = pos[found]
    actual_price = closes.to_numpy(dtype=float)[pos]
    pred_price = sel["pred_price"].astype(float).to_numpy()
    pred_return = sel["pred_return"].astype(float).to_numpy()
    last_close = sel["last_close"].astype(float).to_numpy()
    abs_error = np.abs(pred_price - actual_price)
    actual_return = np.log(actual_price / last_close)
    hit = (np.sign(pred_return) == np.sign(actual_return)).astype(float)
    hit[pred_return == 0] = np.nan
    out = pd.DataFrame(
        {
            "as_of_date": pd.to_datetime(sel["as_of_date"]).to_numpy(),
            "target_date": pd.to_datetime(sel["target_date"]).to_numpy(),
            "model": sel["model"].to_numpy(),
            "pred_price": pred_price,
            "actual_date": closes.index[pos].to_numpy(),
            "actual_price": actual_price,
            "abs_error": abs_error,
            "pct_error": abs_error / actual_price,
            "direction_hit": hit,
        },
        columns=SCORE_COLUMNS,
    )
    return out.reset_index(drop=True)


def summarise_scores(scores: pd.DataFrame) -> pd.DataFrame:
    """Per-model metrics, ordered by MAE ratio vs naive (lower is better).

    Models with fewer than ``MIN_SCORED_DAYS`` scored days, then models with no
    ratio, are listed last; ties break on model name.

    ``mape`` is the mean of ``pct_error`` times 100 (percent). ``mae_ratio_vs_naive``
    is model MAE / naive MAE over the as_of_dates scored for both (NaN if the naive
    model has none). ``hit_rate`` ignores NaN directions (NaN if all are NaN).
    """
    if scores.empty:
        return pd.DataFrame(columns=SUMMARY_COLUMNS)
    naive = scores[scores["model"] == _NAIVE]
    rows = []
    for model, g in scores.groupby("model", sort=False):
        ratio = np.nan
        if not naive.empty:
            common = set(g["as_of_date"]) & set(naive["as_of_date"])
            if common:
                naive_mae = naive[naive["as_of_date"].isin(common)]["abs_error"].mean()
                model_mae = g[g["as_of_date"].isin(common)]["abs_error"].mean()
                ratio = model_mae / naive_mae if naive_mae else np.nan
        hits = g["direction_hit"].dropna()
        rows.append(
            {
                "model": model,
                "n": len(g),
                "mae": g["abs_error"].mean(),
                "rmse": float(np.sqrt((g["abs_error"] ** 2).mean())),
                "mape": g["pct_error"].mean() * 100,
                "mae_ratio_vs_naive": ratio,
                "hit_rate": hits.mean() if len(hits) else np.nan,
            }
        )
    out = pd.DataFrame(rows, columns=SUMMARY_COLUMNS)
    ratio = out["mae_ratio_vs_naive"]
    key = pd.DataFrame(
        {
            "short": out["n"] < MIN_SCORED_DAYS,
            "no_ratio": ratio.isna(),
            "ratio": ratio.fillna(0.0),
            "model": out["model"],
        }
    )
    order = key.sort_values(["short", "no_ratio", "ratio", "model"]).index
    return out.loc[order].reset_index(drop=True)


def live_ratio_series(scores: pd.DataFrame) -> pd.DataFrame:
    """Running MAE ratio vs naive for each non-naive model.

    Over the as_of_dates both the model and naive have scored, in date order,
    ``ratio`` is the cumulative model abs error over the cumulative naive abs
    error and ``n`` is the running count. Empty when there is no naive record.
    """
    empty = pd.DataFrame(columns=RATIO_COLUMNS)
    if scores.empty or _NAIVE not in set(scores["model"]):
        return empty
    by_day = scores.groupby(["model", "as_of_date"])["abs_error"].mean()
    naive = by_day.loc[_NAIVE]
    parts = []
    for model in sorted(set(scores["model"]) - {_NAIVE}):
        err = by_day.loc[model]
        days = err.index.intersection(naive.index).sort_values()
        if len(days) == 0:
            continue
        ratio = err.loc[days].cumsum() / naive.loc[days].cumsum()
        parts.append(
            pd.DataFrame(
                {
                    "as_of_date": days,
                    "model": model,
                    "n": range(1, len(days) + 1),
                    "ratio": ratio.to_numpy(dtype=float),
                }
            )
        )
    if not parts:
        return empty
    return pd.concat(parts, ignore_index=True)[RATIO_COLUMNS]
