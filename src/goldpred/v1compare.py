"""Re-run v1 (the 2025 assignment) on its own data, and set v2 beside it.

v1 fit a linear regression on the last 5 closes with an 80/20 chronological
split and reported MAPE 0.85%. Here the same model is re-run on v1's committed
CSV and scored against the naive "tomorrow = today" forecast on the same days,
then v2's walk-forward predictions are scored on the days they share with v1's
test period.
"""

import itertools
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression

from goldpred.report import _clean

V1_LINEAR_REPORTED = {"mae": 25.70, "rmse": 34.47, "mape": 0.85}
V1_LSTM_REPORTED = {"notebook": 45.6, "report": 51.4}

V1_LABEL = "v1 linear regression (re-run)"
NAIVE_LABEL = "naive (tomorrow = today)"
LAGS = 5
LSTM_WINDOW = 30
NO_V2 = "The v2 rows appear after the next backtest run."
_REQUIRED = ("test", "v1_rows", "v1_lstm", "v2_rows")
_TABLE_HEAD = "| Model | Days | MAE | RMSE | MAPE | MAE vs naive |\n|---|---:|---:|---:|---:|---:|"


def load_v1_close(path: Path) -> pd.Series:
    """Closes from v1's yfinance CSV, which has a 3-row header."""
    names = ["Date", "Close", "High", "Low", "Open", "Volume"]
    df = pd.read_csv(path, skiprows=3, names=names, parse_dates=["Date"])
    close = df.set_index("Date")["Close"].astype(float)
    close.index.name = None
    close.name = "close"
    return close


def v1_linear_split(close: pd.Series):
    """(X_train, X_test, y_train, y_test) exactly as v1 built them."""
    X = pd.DataFrame({f"lag_{k}": close.shift(k) for k in range(1, LAGS + 1)})
    ok = X.notna().all(axis=1)
    X, y = X[ok], close[ok]
    split = int(len(X) * 0.8)
    return X.iloc[:split], X.iloc[split:], y.iloc[:split], y.iloc[split:]


def v1_lstm_test_dates(close: pd.Series, window: int = LSTM_WINDOW) -> pd.DatetimeIndex:
    n = len(close) - window
    s = int(n * 0.8)
    return close.index[window + s :]


def _metrics(actual: pd.Series, pred: pd.Series) -> dict:
    err = (actual - pred).to_numpy(dtype=float)
    return {
        "days": len(err),
        "mae": float(np.mean(np.abs(err))),
        "rmse": float(np.sqrt(np.mean(err**2))),
        "mape": float(np.mean(np.abs(err) / actual.to_numpy(dtype=float)) * 100),
    }


def _iso(ts) -> str:
    return pd.Timestamp(ts).date().isoformat()


def _with_targets(preds: pd.DataFrame) -> pd.DataFrame:
    """Add `target`: the trading day each row forecasts.

    `date` in the backtest predictions is the as-of date; the row forecasts the
    next trading day, which is the next distinct date in the file. The last
    date has no known successor, so its rows are dropped.
    """
    dates = pd.Series(sorted(preds["date"].unique()))
    nxt = dict(itertools.pairwise(dates))
    out = preds.assign(target=preds["date"].map(nxt))
    return out[out["target"].notna()]


def _v2_rows(preds: pd.DataFrame | None, test_dates: pd.DatetimeIndex) -> list[dict]:
    if preds is None or preds.empty:
        return []
    p = _with_targets(preds)
    p = p[p["target"].isin(test_dates)]
    by_model = {m: g.set_index("target") for m, g in p.groupby("model")}
    naive = by_model.get("naive")
    if naive is None:
        return []
    rows = []
    for model, g in by_model.items():
        common = g.index.intersection(naive.index)
        if len(common) == 0:
            continue
        m = _metrics(g.loc[common, "actual_price"], g.loc[common, "pred_price"])
        n = _metrics(naive.loc[common, "actual_price"], naive.loc[common, "pred_price"])
        rows.append({"model": model, **m, "ratio": m["mae"] / n["mae"]})
    return sorted(rows, key=lambda r: (r["ratio"], r["model"]))


def _price_revision(
    preds: pd.DataFrame | None, close: pd.Series, test_dates: pd.DatetimeIndex
) -> dict | None:
    """Compare v1's close on the first test day T with v2's close on T.

    v2's close on T is `last_close` of the row whose as-of date is T.
    """
    if preds is None:
        return None
    naive = preds[(preds["model"] == "naive") & preds["date"].isin(test_dates)]
    if naive.empty:
        return None
    first = naive.sort_values("date").iloc[0]
    v1_close, v2_close = float(close[first["date"]]), float(first["last_close"])
    if abs(v1_close - v2_close) < 0.005:
        return None
    return {"date": _iso(first["date"]), "v1_close": v1_close, "v2_close": v2_close}


def compare_v1(close: pd.Series, preds: pd.DataFrame | None) -> dict:
    X_train, X_test, y_train, y_test = v1_linear_split(close)
    pred = pd.Series(
        LinearRegression().fit(X_train, y_train).predict(X_test), index=y_test.index
    )
    lin = _metrics(y_test, pred)
    nai = _metrics(y_test, X_test["lag_1"])
    v1_rows = [
        {
            "model": "v1_linear",
            "label": V1_LABEL,
            **lin,
            "ratio": lin["mae"] / nai["mae"],
        },
        {"model": "naive", "label": NAIVE_LABEL, **nai, "ratio": 1.0},
    ]
    dates = y_test.index

    ld = v1_lstm_test_dates(close)
    prev = close.shift(1).loc[ld]
    naive_mae = _metrics(close.loc[ld], prev)["mae"]
    lstm = {
        "start": _iso(ld[0]),
        "end": _iso(ld[-1]),
        "days": len(ld),
        "naive_mae": naive_mae,
        "reported_notebook": V1_LSTM_REPORTED["notebook"],
        "reported_report": V1_LSTM_REPORTED["report"],
        "ratio_notebook": V1_LSTM_REPORTED["notebook"] / naive_mae,
        "ratio_report": V1_LSTM_REPORTED["report"] / naive_mae,
    }
    return {
        "v1_data": {
            "start": _iso(close.index[0]),
            "end": _iso(close.index[-1]),
            "rows": len(close),
        },
        "test": {"start": _iso(dates[0]), "end": _iso(dates[-1]), "days": len(dates)},
        "v1_rows": v1_rows,
        "v1_lstm": lstm,
        "v2_rows": _v2_rows(preds, dates),
        "price_revision": _price_revision(preds, close, dates),
    }


TABLE_COLUMNS = ["Model", "Days", "MAE", "RMSE", "MAPE", "MAE vs naive"]
V2_INTRO = "v2 models on the same days, from the walk-forward backtest:"


def _cells(name: str, r: dict) -> list[str]:
    return [
        name,
        str(r["days"]),
        f"{r['mae']:.2f}",
        f"{r['rmse']:.2f}",
        f"{r['mape']:.3f}%",
        f"{r['ratio']:.3f}",
    ]


def _row(name: str, r: dict) -> str:
    return "| " + " | ".join(_cells(name, r)) + " |"


def intro_sentence(result: dict) -> str:
    t = result["test"]
    rep = V1_LINEAR_REPORTED
    return (
        f"v1 (the 2025 assignment) reported MAE ${rep['mae']:.2f} and MAPE "
        f"{rep['mape']:.2f}% for linear regression on the last 5 closes. Re-run "
        f"on v1's own data and split (test {t['start']} to {t['end']}, "
        f"{t['days']} days):"
    )


def verdict_sentence(result: dict) -> str:
    r = result["v1_rows"][0]["ratio"]
    return (
        f"v1's model was {abs(r - 1) * 100:.1f}% {'worse' if r > 1 else 'better'} "
        "than simply repeating the previous close."
    )


def lstm_sentence(result: dict) -> str:
    lstm = result["v1_lstm"]
    return (
        f"v1's LSTM reported MAE ${lstm['reported_notebook']} (notebook) and "
        f"${lstm['reported_report']} (report): {lstm['ratio_notebook']:.2f}× and "
        f"{lstm['ratio_report']:.2f}× naive's MAE over its test window "
        f"({lstm['start']} to {lstm['end']}, {lstm['days']} days). It was unseeded "
        "and is not re-run here."
    )


def revision_sentence(rev: dict) -> str:
    return (
        f"Yahoo has since revised its GC=F history ({rev['date']} close: "
        f"${rev['v1_close']:,.2f} in v1's download, "
        f"${rev['v2_close']:,.2f} today), so v2's dollar errors are on "
        'different prices; compare the "MAE vs naive" column, which each '
        "row computes against naive on the same data."
    )


def section_view(result: dict) -> dict:
    """The v1 -> v2 section as plain strings, for the dashboard to lay out."""
    rev = result.get("price_revision")
    return {
        "intro": intro_sentence(result),
        "columns": TABLE_COLUMNS,
        "v1_rows": [_cells(x["label"], x) for x in result["v1_rows"]],
        "verdict": verdict_sentence(result),
        "lstm": lstm_sentence(result),
        "v2_intro": V2_INTRO,
        "v2_rows": [_cells(x["model"], x) for x in result["v2_rows"]],
        "no_v2": NO_V2,
        "revision": revision_sentence(rev) if rev else "",
    }


def render_v1_section(result: dict) -> str:
    out = [
        intro_sentence(result),
        "",
        _TABLE_HEAD,
        *(_row(x["label"], x) for x in result["v1_rows"]),
        "",
        verdict_sentence(result),
        "",
        lstm_sentence(result),
        "",
    ]
    if result["v2_rows"]:
        out += [
            V2_INTRO,
            "",
            _TABLE_HEAD,
            *(_row(x["model"], x) for x in result["v2_rows"]),
        ]
    else:
        out.append(NO_V2)
    rev = result.get("price_revision")
    if rev:
        out += ["", revision_sentence(rev)]
    return "\n".join(out)


def write_v1_report(result: dict, out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    text = json.dumps(_clean(result), indent=2, sort_keys=True, allow_nan=False)
    (out_dir / "comparison.json").write_text(text + "\n", encoding="utf-8")
    md = "# v1 → v2 comparison\n\n" + render_v1_section(_clean(result)) + "\n"
    (out_dir / "comparison.md").write_text(md, encoding="utf-8")


def load_v1_report(path: Path) -> dict | None:
    if not path.exists():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, UnicodeDecodeError) as exc:
        raise ValueError(f"{path} is not valid JSON: {exc}") from exc
    if not isinstance(data, dict) or any(k not in data for k in _REQUIRED):
        raise ValueError(f"{path} is missing one of {', '.join(_REQUIRED)}")
    return data
